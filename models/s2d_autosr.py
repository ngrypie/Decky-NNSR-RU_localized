#!/usr/bin/env python3
"""S2D-AutoSR: Hardware-Bandwidth-Co-Designed Rational Space-to-Depth Upscaler for AMD XDNA 2.

Key Architectural Innovations:
1. Lossless SpaceToDepth(r_down) shrinks spatial grid by r_down^2 (4x for 540p & 720p) so
   intermediate feature tiles fit 100% inside XDNA 2's 4 MB MemTile L2 SRAM without LPDDR5X spills.
2. Structural Re-parameterization (RepConv3x3 + ReLU) delivers multi-branch training capacity
   while exporting to a ZERO-branch pure sequential Conv3x3+ReLU chain for peak AIE2P efficiency.
3. Exact integer rational DepthToSpace(r_up) eliminates fractional Resize operators on the NPU:
   - 540p -> 1080p (2.0x = 4/2): SpaceToDepth(2) [480x270] -> DepthToSpace(4) [1920x1080]
   - 720p -> 1080p (1.5x = 3/2): SpaceToDepth(2) [640x360] -> DepthToSpace(3) [1920x1080]
   - 900p -> 1080p (1.2x = 6/5):
       * mode="direct": SpaceToDepth(5) [320x180] -> DepthToSpace(6) [1920x1080] (100% NPU integer)
       * mode="hybrid": SpaceToDepth(2) [800x450] -> DepthToSpace(2) [1600x900] -> Vulkan Lanczos/Bicubic composite
4. Bounded symmetric residual head (-residual_limit..+residual_limit, default 0.25) + flat-DC stability prevents INT8 banding/overshoot.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.colorspace import rgb_to_ycbcr_bt709, ycbcr_to_rgb_bt709
from models.rep_blocks import RepConv3x3, RepDBB5x5, RepDBBECB3x3


def space_to_depth(x: torch.Tensor, r: int, explicit_permute: bool = False) -> torch.Tensor:
    if not explicit_permute:
        return F.pixel_unshuffle(x, r)
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // r, r, w // r, r)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.reshape(b, c * r * r, h // r, w // r)


def catmull_rom_5tap_torch(x: torch.Tensor, thw: Tuple[int, int]) -> torch.Tensor:
    """Bit-exact PyTorch replica of Radeon 890M Vulkan shader sample_catmull_rom_5tap_slot
    (Catmull-Rom a=-0.5, 5 HW-bilinear taps normalized by w_sum, clamp_to_edge border padding).
    """
    dst_h, dst_w = int(thw[0]), int(thw[1])
    b, _c, src_h, src_w = x.shape
    device, dtype = x.device, x.dtype

    cx = (torch.arange(dst_w, device=device, dtype=torch.float32) + 0.5) / float(dst_w)
    cy = (torch.arange(dst_h, device=device, dtype=torch.float32) + 0.5) / float(dst_h)
    sx = cx * float(src_w)
    sy = cy * float(src_h)
    tc1_x = torch.floor(sx - 0.5) + 0.5
    tc1_y = torch.floor(sy - 0.5) + 0.5
    fx = sx - tc1_x
    fy = sy - tc1_y

    def _cr_weights(f: torch.Tensor):
        f2 = f * f
        f3 = f2 * f
        w0 = f2 - 0.5 * (f3 + f)
        w1 = 1.5 * f3 - 2.5 * f2 + 1.0
        w3 = 0.5 * (f3 - f2)
        w2 = 1.0 - w0 - w1 - w3
        return w0, w1, w2, w3

    w0x, w1x, w2x, w3x = _cr_weights(fx)
    w0y, w1y, w2y, w3y = _cr_weights(fy)
    w12x = w1x + w2x
    w12y = w1y + w2y

    # Convert [0, 1] Vulkan UV to [-1, 1] grid_sample coords (align_corners=False)
    to_g = lambda uv: uv * 2.0 - 1.0
    gx0 = to_g((tc1_x - 1.0) / float(src_w))
    gx3 = to_g((tc1_x + 2.0) / float(src_w))
    gx12 = to_g((tc1_x + w2x / w12x) / float(src_w))

    gy0 = to_g((tc1_y - 1.0) / float(src_h))
    gy3 = to_g((tc1_y + 2.0) / float(src_h))
    gy12 = to_g((tc1_y + w2y / w12y) / float(src_h))

    xf = x.float()

    def _sample(gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        g = torch.stack(
            [gx.view(1, 1, dst_w).expand(b, dst_h, dst_w), gy.view(1, dst_h, 1).expand(b, dst_h, dst_w)],
            dim=-1,
        )
        return F.grid_sample(xf, g, mode="bilinear", padding_mode="border", align_corners=False)

    wt_t = (w12x.view(1, 1, 1, dst_w) * w0y.view(1, 1, dst_h, 1))
    wt_l = (w0x.view(1, 1, 1, dst_w) * w12y.view(1, 1, dst_h, 1))
    wt_c = (w12x.view(1, 1, 1, dst_w) * w12y.view(1, 1, dst_h, 1))
    wt_r = (w3x.view(1, 1, 1, dst_w) * w12y.view(1, 1, dst_h, 1))
    wt_b = (w12x.view(1, 1, 1, dst_w) * w3y.view(1, 1, dst_h, 1))

    num = (
        _sample(gx12, gy0) * wt_t
        + _sample(gx0, gy12) * wt_l
        + _sample(gx12, gy12) * wt_c
        + _sample(gx3, gy12) * wt_r
        + _sample(gx12, gy3) * wt_b
    )
    w_sum = wt_t + wt_l + wt_c + wt_r + wt_b
    return torch.clamp(num / w_sum, 0.0, 1.0).to(dtype)


def depth_to_space(x: torch.Tensor, r: int, explicit_permute: bool = False) -> torch.Tensor:
    if not explicit_permute:
        return F.pixel_shuffle(x, r)
    b, c, h, w = x.shape
    oc = c // (r * r)
    x = x.reshape(b, oc, r, r, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    return x.reshape(b, oc, h * r, w * r)


class S2DPureConvWrapper(nn.Module):
    """Exports pure Conv+ReLU+Clip subgraph [1, C*r_down^2, H_lr, W_lr] -> [1, C*r_up^2, H_lr, W_lr]
    with ZERO DepthToSpace/Resize ops for 100% XDNA 2 AIE2P NPU execution.
    """

    def __init__(self, model: "S2D_AutoSR"):
        super().__init__()
        self.model = model

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        f = self.model.stem(x_s2d)
        for blk in self.model.body:
            f = blk(f)
        out = self.model.head(f)
        return torch.clamp(out, -self.model.residual_limit, self.model.residual_limit)


class S2D_AutoSR(nn.Module):
    def __init__(
        self,
        scale_key: str = "720p",
        channels: int = 48,
        num_layers: int = 8,
        luma_only: bool = False,
        x900_mode: str = "direct",  # "direct" (S2D(5)->D2S(6)) or "hybrid" (S2D(2)->D2S(2)+resize)
        residual_limit: float = 0.25,
        explicit_permute: bool = False,
        base_mode: str = "bicubic",
        use_asym: bool = False,
        block_type: str = "rep3x3",
        last_block_type: Optional[str] = None,
        bottleneck_k5: bool = False,
        deploy: bool = False,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.channels = channels
        self.num_layers = num_layers
        self.luma_only = luma_only
        self.x900_mode = x900_mode
        self.in_c = 1 if luma_only else 3
        self.residual_limit = residual_limit
        self.explicit_permute = explicit_permute
        self.base_mode = base_mode
        self.use_asym = use_asym
        self.block_type = block_type
        self.bottleneck_k5 = bottleneck_k5
        self.deploy = deploy

        if last_block_type is not None:
            eff_last = last_block_type
        elif bottleneck_k5:
            eff_last = "repdbb5x5" if block_type.lower().startswith("repdbb") else "conv5x5"
        else:
            eff_last = block_type
        self.last_block_type = eff_last

        if scale_key == "540p":
            self.r_down, self.r_up = 2, 4
        elif scale_key == "720p":
            self.r_down, self.r_up = 2, 3
        elif scale_key == "900p":
            if x900_mode == "direct":
                self.r_down, self.r_up = 5, 6
            elif x900_mode == "hybrid":
                self.r_down, self.r_up = 2, 2
            else:
                raise ValueError(f"Unknown x900_mode: {x900_mode}")
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        s2d_in_c = self.in_c * (self.r_down ** 2)
        d2s_out_c = self.in_c * (self.r_up ** 2)

        # For r_down=5 (75 input channels for RGB), a 1x1 projection stem keeps MACs ultra-low
        if self.r_down >= 5:
            self.stem = nn.Sequential(nn.Conv2d(s2d_in_c, channels, 1, bias=True), nn.ReLU(inplace=True))
        else:
            self.stem = self._make_rep_block(s2d_in_c, channels, self.block_type)

        self.body = nn.ModuleList(
            [
                self._make_rep_block(
                    channels,
                    channels,
                    eff_last if i == (num_layers - 1) else self.block_type,
                )
                for i in range(num_layers)
            ]
        )
        self.head = nn.Conv2d(channels, d2s_out_c, 3, padding=1, bias=True)

        # Near-zero residual initialization so epoch 0 starts cleanly at the base upscaler
        nn.init.normal_(self.head.weight, mean=0.0, std=0.004)
        nn.init.zeros_(self.head.bias)

    def _make_rep_block(self, ic: int, oc: int, btype: str) -> nn.Module:
        bt = btype.lower()
        if bt == "rep3x3":
            return RepConv3x3(ic, oc, act=True, deploy=self.deploy, use_asym=self.use_asym)
        if bt in ("repdbb", "repdbb3x3", "repdbbecb3x3"):
            return RepDBBECB3x3(ic, oc, act=True, deploy=self.deploy)
        if bt == "repdbb5x5":
            return RepDBB5x5(ic, oc, act=True, deploy=self.deploy)
        if bt == "conv5x5":
            return nn.Sequential(nn.Conv2d(ic, oc, 5, padding=2, bias=True), nn.ReLU(inplace=True))
        if bt == "plain3x3":
            return nn.Sequential(nn.Conv2d(ic, oc, 3, padding=1, bias=True), nn.ReLU(inplace=True))
        raise ValueError(f"Unknown block_type: {btype!r}")

    def fuse_for_deploy(self) -> "S2D_AutoSR":
        if hasattr(self.stem, "fuse_for_deploy"):
            self.stem.fuse_for_deploy()
        for blk in self.body:
            if hasattr(blk, "fuse_for_deploy"):
                blk.fuse_for_deploy()
        self.deploy = True
        return self

    def export_core(self) -> S2DPureConvWrapper:
        self.fuse_for_deploy()
        return S2DPureConvWrapper(self)

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def forward_npu_core(self, x_s2d: torch.Tensor) -> torch.Tensor:
        """Pure NPU-native subgraph: takes pre-packed SpaceToDepth tensor (from Gamescope shader)
        and outputs bounded HR residual via pure Conv+ReLU+DepthToSpace (ZERO Resize ops!).
        """
        f = self.stem(x_s2d)
        for blk in self.body:
            f = blk(f)
        out = self.head(f)
        out = depth_to_space(out, self.r_up, explicit_permute=self.explicit_permute)
        return torch.clamp(out, -self.residual_limit, self.residual_limit)

    def forward_residual(self, x_in: torch.Tensor) -> torch.Tensor:
        s2d = space_to_depth(x_in, self.r_down, explicit_permute=self.explicit_permute)
        res = self.forward_npu_core(s2d)
        if self.scale_key == "900p" and self.x900_mode == "hybrid":
            res = F.interpolate(res, size=self._target_hw(x_in), mode="bilinear", align_corners=False)
        return res

    def _base_upscale(self, x: torch.Tensor, thw: Tuple[int, int]) -> torch.Tensor:
        if self.base_mode == "bilinear":
            return F.interpolate(x, size=thw, mode="bilinear", align_corners=False)
        if self.base_mode == "catmull_rom_5tap":
            return catmull_rom_5tap_torch(x, thw)
        return torch.clamp(F.interpolate(x, size=thw, mode="bicubic", align_corners=False), 0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thw = self._target_hw(x)
        if self.luma_only:
            ycbcr = rgb_to_ycbcr_bt709(x)
            y = ycbcr[:, 0:1]
            cbcr = ycbcr[:, 1:3]
            y_base = self._base_upscale(y, thw)
            cbcr_up = F.interpolate(cbcr, size=thw, mode="bilinear", align_corners=False)
            y_out = torch.clamp(y_base + self.forward_residual(y), 0.0, 1.0)
            return torch.clamp(ycbcr_to_rgb_bt709(torch.cat([y_out, cbcr_up], dim=1)), 0.0, 1.0)
        if self.scale_key == "900p" and self.x900_mode == "hybrid":
            # Detail-enhance at 900p first, then composite to 1080p
            s2d = space_to_depth(x, self.r_down, explicit_permute=self.explicit_permute)
            res_900 = self.forward_npu_core(s2d)
            enhanced_900 = torch.clamp(x + res_900, 0.0, 1.0)
            return self._base_upscale(enhanced_900, thw)
        base = self._base_upscale(x, thw)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)

    def forward_with_features(self, x: torch.Tensor):
        """Return (pred_hr, [4 intermediate S2D feature maps]) for multi-level distillation."""
        thw = self._target_hw(x)
        s2d = space_to_depth(x, self.r_down, explicit_permute=self.explicit_permute)
        f = self.stem(s2d)
        n = len(self.body)
        if n >= 4:
            feats = []
            tap_indices = {max(0, n // 4 - 1), max(0, n // 2 - 1), max(0, (3 * n) // 4 - 1), n - 1}
            for i, blk in enumerate(self.body):
                f = blk(f)
                if i in tap_indices:
                    feats.append(f)
        else:
            stages = [f]
            for blk in self.body:
                f = blk(f)
                stages.append(f)
            m = len(stages)
            feats = [stages[round(k * (m - 1) / 3)] for k in range(4)]
        out = depth_to_space(self.head(f), self.r_up, explicit_permute=self.explicit_permute)
        res = torch.clamp(out, -self.residual_limit, self.residual_limit)
        base = self._base_upscale(x, thw)
        return torch.clamp(base + res, 0.0, 1.0), feats
