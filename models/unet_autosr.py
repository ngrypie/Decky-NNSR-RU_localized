#!/usr/bin/env python3
"""UNet-AutoSR: Multi-Scale Hardware-Co-Designed AutoSR Architecture for AMD XDNA 2 (aie2p).

Hardware-co-designed around XDNA 2's 6x8 AIE2P array and 4 MB MemTile L2 SRAM:
  - L0 (640x360, after shader SpaceToDepth(2)) stays thin (e.g. 32ch) so high-res bandwidth is low.
  - L1 (320x180, 4x fewer pixels), L2 (160x90, 16x fewer pixels), and optional L3 (80x45, 64x fewer pixels)
    scale channels up in multiples of 32 (64/96/128/192/256) while keeping feature maps inside MemTile L2.
  - Exposes the exact same outer NPU contract as S2D_AutoSR:
      FP32 NCHW core: [B, 12, 360, 640] -> [B, 27, 360, 640] (bounded [-residual_limit, +residual_limit])
      Full model:     [B, 3, 720, 1280] -> [B, 3, 1080, 1920] (Catmull-Rom 5-tap base + D2S(3) residual)
  - Supports collapsible RepConv3x3 / custom RepDBB/RepECB blocks via block_type or block_factory.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import rep_blocks
from models.colorspace import rgb_to_ycbcr_bt709, ycbcr_to_rgb_bt709
from models.rep_blocks import RepConv3x3, RepDBB5x5, RepDBBECB3x3
from models.s2d_autosr import catmull_rom_5tap_torch, depth_to_space, space_to_depth


_VALID_DOWN_MODES = ("conv_s2", "s2d_conv")
_VALID_UP_MODES = (
    "d2s",
    "d2s_1x1",
    "deconv_k2",
    "deconv_k4",
    "nearest",
    "nearest_1x1",
    "pre_nearest",
    "pre_nearest_1x1",
)
_VALID_SKIP_MODES = ("concat", "concat_1x1", "add", "none")
_VALID_GATE_MODES = ("none", "hardsigmoid_spatial", "clip01_spatial", "se_channel")


class UNetPureConvWrapper(nn.Module):
    """Pure NPU subgraph wrapper matching S2DPureConvWrapper contract (NO DepthToSpace(3)).

    Input:  x_s2d [B, 12, 360, 640] FP32 NCHW (for 720p RGB)
    Output: packed_residual [B, 27, 360, 640] FP32 NCHW clamped to [-residual_limit, +residual_limit]
    """

    def __init__(self, model: "UNet_AutoSR"):
        super().__init__()
        self.model = model

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        out = self.model.forward_core(x_s2d)
        return torch.clamp(out, -self.model.residual_limit, self.model.residual_limit)


class _S2DDownsample(nn.Module):
    """Downsample 2x via SpaceToDepth(2) followed by 1x1 Conv + ReLU."""

    def __init__(self, in_c: int, out_c: int, explicit_permute: bool = False):
        super().__init__()
        self.explicit_permute = explicit_permute
        self.proj = nn.Sequential(
            nn.Conv2d(in_c * 4, out_c, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(space_to_depth(x, 2, explicit_permute=self.explicit_permute))


class _D2SUpsample(nn.Module):
    """Upsample 2x via Conv(k=3 or k=1) + ReLU followed by DepthToSpace(2)."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, explicit_permute: bool = False):
        super().__init__()
        self.explicit_permute = explicit_permute
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c * 4, kernel_size=kernel_size, padding=pad, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depth_to_space(self.conv(x), 2, explicit_permute=self.explicit_permute)


class _NearestUpsample(nn.Module):
    """Upsample 2x via F.interpolate(nearest) followed by Conv(k=3 or k=1) + ReLU."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=pad, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(up)


class _PreNearestUpsample(nn.Module):
    """Upsample 2x via Conv(k=3 or k=1) + ReLU followed by F.interpolate(nearest).

    Compresses channels at the lower spatial scale before 2x expansion so L0
    stays <= 257.2 KB (<= 512 KB XDNA 2 MemTile column) with 4x fewer upsample MACs.
    """

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 1):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=pad, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(self.conv(x), scale_factor=2, mode="nearest")


class UNet_AutoSR(nn.Module):
    """Multi-scale 3- or 4-level U-Net Super-Resolution model for XDNA 2 NPU."""

    def __init__(
        self,
        scale_key: str = "720p",
        channel_schedule: Tuple[int, ...] = (32, 64, 128),
        enc_blocks: Tuple[int, ...] = (1, 1, 2),
        dec_blocks: Tuple[int, ...] = (1, 1),
        down_mode: str = "conv_s2",
        up_mode: str = "nearest",
        skip_mode: str = "concat",
        l0_skip_mode: Optional[str] = None,
        block_type: str = "rep3x3",
        gate_mode: str = "none",
        luma_only: bool = False,
        residual_limit: float = 0.25,
        explicit_permute: bool = False,
        base_mode: str = "catmull_rom_5tap",
        use_asym: bool = False,
        deploy: bool = False,
        block_factory: Optional[Callable[[int, int, bool, bool], nn.Module]] = None,
        bot_block_type: Optional[str] = None,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.channel_schedule = tuple(int(c) for c in channel_schedule)
        self.channels = int(self.channel_schedule[0])
        self.num_levels = len(self.channel_schedule)
        self.enc_blocks = tuple(int(b) for b in enc_blocks)
        self.dec_blocks = tuple(int(b) for b in dec_blocks)
        self.down_mode = down_mode
        self.up_mode = up_mode
        self.skip_mode = skip_mode
        self.l0_skip_mode = l0_skip_mode
        self.block_type = block_type
        self.bot_block_type = bot_block_type
        self.gate_mode = gate_mode
        self.luma_only = luma_only
        self.in_c = 1 if luma_only else 3
        self.residual_limit = float(residual_limit)
        self.explicit_permute = explicit_permute
        self.base_mode = base_mode
        self.use_asym = use_asym
        self.deploy = deploy
        self.block_factory = block_factory

        if self.num_levels not in (3, 4):
            raise ValueError(f"channel_schedule must have 3 or 4 levels, got {self.channel_schedule}")
        if any(c <= 0 or (c % 32) != 0 for c in self.channel_schedule):
            raise ValueError(f"All channels must be positive multiples of 32, got {self.channel_schedule}")
        if len(self.enc_blocks) != self.num_levels or any(b < 1 for b in self.enc_blocks):
            raise ValueError(f"enc_blocks must match channel_schedule length and be >=1, got {self.enc_blocks}")
        if len(self.dec_blocks) != self.num_levels - 1 or any(b < 1 for b in self.dec_blocks):
            raise ValueError(f"dec_blocks must have length {self.num_levels - 1} and be >=1, got {self.dec_blocks}")
        if down_mode not in _VALID_DOWN_MODES:
            raise ValueError(f"Unsupported down_mode={down_mode!r}; expected one of {_VALID_DOWN_MODES}")
        if up_mode not in _VALID_UP_MODES:
            raise ValueError(f"Unsupported up_mode={up_mode!r}; expected one of {_VALID_UP_MODES}")
        if skip_mode not in _VALID_SKIP_MODES:
            raise ValueError(f"Unsupported skip_mode={skip_mode!r}; expected one of {_VALID_SKIP_MODES}")
        if l0_skip_mode is not None and l0_skip_mode not in _VALID_SKIP_MODES:
            raise ValueError(f"Unsupported l0_skip_mode={l0_skip_mode!r}; expected one of {_VALID_SKIP_MODES}")
        if gate_mode not in _VALID_GATE_MODES:
            raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected one of {_VALID_GATE_MODES}")

        if scale_key == "540p":
            self.r_down, self.r_up = 2, 4
        elif scale_key == "720p":
            self.r_down, self.r_up = 2, 3
        elif scale_key == "900p":
            self.r_down, self.r_up = 5, 6
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        self.s2d_in_c = self.in_c * (self.r_down ** 2)
        self.d2s_out_c = self.in_c * (self.r_up ** 2)

        # Encoder stages (L0 .. L_{n-2}) and Bottleneck (L_{n-1})
        self.encoders = nn.ModuleList()
        for lvl in range(self.num_levels - 1):
            c_out = self.channel_schedule[lvl]
            c_in = self.s2d_in_c if lvl == 0 else c_out
            stage_blks = [self._make_block(c_in, c_out, act=True)]
            for _ in range(self.enc_blocks[lvl] - 1):
                stage_blks.append(self._make_block(c_out, c_out, act=True))
            self.encoders.append(nn.Sequential(*stage_blks))

        self.downs = nn.ModuleList(
            [
                self._make_down(self.channel_schedule[lvl], self.channel_schedule[lvl + 1])
                for lvl in range(self.num_levels - 1)
            ]
        )

        c_bot = self.channel_schedule[-1]
        self.bottleneck = nn.Sequential(
            *[
                self._make_block(c_bot, c_bot, act=True, btype=self.bot_block_type)
                for _ in range(self.enc_blocks[-1])
            ]
        )

        # Optional bottleneck gate
        if gate_mode == "hardsigmoid_spatial":
            self.bot_gate_conv = nn.Conv2d(c_bot, c_bot, kernel_size=1, padding=0, bias=True)
            self.bot_gate_act = nn.Hardsigmoid()
        elif gate_mode == "clip01_spatial":
            self.bot_gate_conv = nn.Conv2d(c_bot, c_bot, kernel_size=1, padding=0, bias=True)
        elif gate_mode == "se_channel":
            se_mid = max(32, c_bot // 4)
            self.se_fc1 = nn.Conv2d(c_bot, se_mid, kernel_size=1, padding=0, bias=True)
            self.se_fc2 = nn.Conv2d(se_mid, c_bot, kernel_size=1, padding=0, bias=True)
            self.se_hs = nn.Hardsigmoid()

        # Decoder stages indexed by target level lvl in [0 .. num_levels - 2]
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.level_skip_modes: List[str] = []
        for lvl in range(self.num_levels - 1):
            c_lo = self.channel_schedule[lvl]
            c_hi = self.channel_schedule[lvl + 1]
            self.ups.append(self._make_up(c_hi, c_lo))

            sm = self.l0_skip_mode if (lvl == 0 and self.l0_skip_mode is not None) else self.skip_mode
            self.level_skip_modes.append(sm)

            n_dec = self.dec_blocks[lvl]
            dec_layers: List[nn.Module] = []
            if sm == "concat":
                dec_layers.append(self._make_block(c_lo * 2, c_lo, act=True))
                for _ in range(n_dec - 1):
                    dec_layers.append(self._make_block(c_lo, c_lo, act=True))
            elif sm == "concat_1x1":
                dec_layers.append(
                    nn.Sequential(
                        nn.Conv2d(c_lo * 2, c_lo, kernel_size=1, padding=0, bias=True),
                        nn.ReLU(inplace=True),
                    )
                )
                for _ in range(n_dec - 1):
                    dec_layers.append(self._make_block(c_lo, c_lo, act=True))
            elif sm in ("add", "none"):
                for _ in range(n_dec):
                    dec_layers.append(self._make_block(c_lo, c_lo, act=True))
            self.decoders.append(nn.Sequential(*dec_layers))

        self.head = nn.Conv2d(self.channel_schedule[0], self.d2s_out_c, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.004)
        nn.init.zeros_(self.head.bias)

    def _make_block(
        self,
        ic: int,
        oc: int,
        act: bool = True,
        btype: Optional[str] = None,
    ) -> nn.Module:
        bt = btype or self.block_type
        bt_low = bt.lower()
        if self.block_factory is not None and btype is None:
            return self.block_factory(ic, oc, act, self.deploy)
        if bt_low == "rep3x3":
            return RepConv3x3(ic, oc, act=act, deploy=self.deploy, use_asym=self.use_asym)
        if bt_low in ("repdbb", "repdbb3x3", "repdbbecb3x3"):
            return RepDBBECB3x3(ic, oc, act=act, deploy=self.deploy)
        if bt_low == "repdbb5x5":
            return RepDBB5x5(ic, oc, act=act, deploy=self.deploy)
        if bt_low == "plain3x3":
            return nn.Sequential(
                nn.Conv2d(ic, oc, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True) if act else nn.Identity(),
            )
        if bt_low == "conv5x5":
            return nn.Sequential(
                nn.Conv2d(ic, oc, kernel_size=5, padding=2, bias=True),
                nn.ReLU(inplace=True) if act else nn.Identity(),
            )
        if bt_low == "dilated2":
            return nn.Sequential(
                nn.Conv2d(ic, oc, kernel_size=3, padding=2, dilation=2, bias=True),
                nn.ReLU(inplace=True) if act else nn.Identity(),
            )
        if hasattr(rep_blocks, bt):
            cls = getattr(rep_blocks, bt)
            try:
                return cls(ic, oc, act=act, deploy=self.deploy)
            except TypeError:
                return cls(ic, oc, act=act)
        raise ValueError(f"Unknown block_type: {bt!r}")

    def _make_down(self, in_c: int, out_c: int) -> nn.Module:
        if self.down_mode == "conv_s2":
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=True),
                nn.ReLU(inplace=True),
            )
        return _S2DDownsample(in_c, out_c, explicit_permute=self.explicit_permute)

    def _make_up(self, in_c: int, out_c: int) -> nn.Module:
        if self.up_mode == "d2s":
            return _D2SUpsample(in_c, out_c, kernel_size=3, explicit_permute=self.explicit_permute)
        if self.up_mode == "d2s_1x1":
            return _D2SUpsample(in_c, out_c, kernel_size=1, explicit_permute=self.explicit_permute)
        if self.up_mode == "deconv_k2":
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0, bias=True),
                nn.ReLU(inplace=True),
            )
        if self.up_mode == "deconv_k4":
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=True),
                nn.ReLU(inplace=True),
            )
        if self.up_mode == "nearest":
            return _NearestUpsample(in_c, out_c, kernel_size=3)
        if self.up_mode == "nearest_1x1":
            return _NearestUpsample(in_c, out_c, kernel_size=1)
        if self.up_mode == "pre_nearest":
            return _PreNearestUpsample(in_c, out_c, kernel_size=3)
        if self.up_mode == "pre_nearest_1x1":
            return _PreNearestUpsample(in_c, out_c, kernel_size=1)
        raise ValueError(f"Unsupported up_mode: {self.up_mode!r}")

    def _apply_gate(self, f: torch.Tensor) -> torch.Tensor:
        if self.gate_mode == "none":
            return f
        if self.gate_mode == "hardsigmoid_spatial":
            return f * self.bot_gate_act(self.bot_gate_conv(f))
        if self.gate_mode == "clip01_spatial":
            return f * torch.clamp(self.bot_gate_conv(f) + 0.5, 0.0, 1.0)
        if self.gate_mode == "se_channel":
            w = self.se_hs(self.se_fc2(F.relu(self.se_fc1(F.adaptive_avg_pool2d(f, 1)))))
            return f * w
        return f

    def fuse_for_deploy(self) -> "UNet_AutoSR":
        for m in self.modules():
            if m is not self and hasattr(m, "fuse_for_deploy"):
                m.fuse_for_deploy()
        self.deploy = True
        return self

    def export_core(self) -> UNetPureConvWrapper:
        self.fuse_for_deploy()
        return UNetPureConvWrapper(self)

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def _forward_core_with_taps(self, x_s2d: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        mult = 1 << (self.num_levels - 1)
        orig_h, orig_w = x_s2d.shape[-2], x_s2d.shape[-1]
        pad_h = (mult - orig_h % mult) % mult
        pad_w = (mult - orig_w % mult) % mult
        if pad_h > 0 or pad_w > 0:
            x_s2d = F.pad(x_s2d, (0, pad_w, 0, pad_h), mode="replicate")

        skips: List[torch.Tensor] = []
        f = x_s2d
        for lvl in range(self.num_levels - 1):
            f = self.encoders[lvl](f)
            skips.append(f)
            f = self.downs[lvl](f)

        f = self.bottleneck(f)
        f = self._apply_gate(f)
        bot_feat = f

        dec_l0 = f
        for lvl in range(self.num_levels - 2, -1, -1):
            up = self.ups[lvl](f)
            sm = self.level_skip_modes[lvl]
            if sm in ("concat", "concat_1x1"):
                merged = torch.cat([up, skips[lvl]], dim=1)
            elif sm == "add":
                merged = up + skips[lvl]
            else:
                merged = up
            f = self.decoders[lvl](merged)
            if lvl == 0:
                dec_l0 = f

        out = self.head(f)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :orig_h, :orig_w]
            skips[0] = skips[0][:, :, :orig_h, :orig_w]
            dec_l0 = dec_l0[:, :, :orig_h, :orig_w]
        taps = [skips[0], skips[1], bot_feat, dec_l0]
        return out, taps

    def forward_core(self, x_s2d: torch.Tensor) -> torch.Tensor:
        out, _ = self._forward_core_with_taps(x_s2d)
        return out

    def forward_npu_core(self, x_s2d: torch.Tensor) -> torch.Tensor:
        out = torch.clamp(self.forward_core(x_s2d), -self.residual_limit, self.residual_limit)
        return depth_to_space(out, self.r_up, explicit_permute=self.explicit_permute)

    def forward_residual(self, x_in: torch.Tensor) -> torch.Tensor:
        s2d = space_to_depth(x_in, self.r_down, explicit_permute=self.explicit_permute)
        return self.forward_npu_core(s2d)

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
        base = self._base_upscale(x, thw)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        thw = self._target_hw(x)
        if self.luma_only:
            ycbcr = rgb_to_ycbcr_bt709(x)
            y = ycbcr[:, 0:1]
            cbcr = ycbcr[:, 1:3]
            s2d = space_to_depth(y, self.r_down, explicit_permute=self.explicit_permute)
            raw_out, taps = self._forward_core_with_taps(s2d)
            res = depth_to_space(
                torch.clamp(raw_out, -self.residual_limit, self.residual_limit),
                self.r_up,
                explicit_permute=self.explicit_permute,
            )
            y_base = self._base_upscale(y, thw)
            cbcr_up = F.interpolate(cbcr, size=thw, mode="bilinear", align_corners=False)
            y_out = torch.clamp(y_base + res, 0.0, 1.0)
            return torch.clamp(ycbcr_to_rgb_bt709(torch.cat([y_out, cbcr_up], dim=1)), 0.0, 1.0), taps
        s2d = space_to_depth(x, self.r_down, explicit_permute=self.explicit_permute)
        raw_out, taps = self._forward_core_with_taps(s2d)
        res = depth_to_space(
            torch.clamp(raw_out, -self.residual_limit, self.residual_limit),
            self.r_up,
            explicit_permute=self.explicit_permute,
        )
        base = self._base_upscale(x, thw)
        return torch.clamp(base + res, 0.0, 1.0), taps

    def _block_rf_delta(self, btype: Optional[str] = None, blk: Optional[nn.Module] = None) -> int:
        if blk is not None and hasattr(blk, "rf_delta"):
            return int(getattr(blk, "rf_delta"))
        bt = (btype or self.block_type).lower()
        if bt in ("rep3x3", "plain3x3", "repdbb", "repdbb3x3", "repdbbecb3x3"):
            return 2
        if bt in ("conv5x5", "repdbb5x5"):
            return 4
        if bt == "dilated2":
            return 4
        return 2

    def estimate_receptive_field(self) -> Dict[str, int]:
        rf = 1
        jump = 1
        # Encoder + downsample path
        for lvl in range(self.num_levels - 1):
            for blk in self.encoders[lvl]:
                rf += self._block_rf_delta(blk=blk) * jump
            if self.down_mode == "conv_s2":
                rf += 2 * jump
            else:  # s2d_conv: 2x2 patch + 1x1 conv
                rf += 1 * jump
            jump *= 2

        # Bottleneck
        for blk in self.bottleneck:
            rf += self._block_rf_delta(btype=self.bot_block_type, blk=blk) * jump

        # Upsample + decoder path
        for lvl in range(self.num_levels - 2, -1, -1):
            if self.up_mode == "d2s":
                rf += 2 * jump
                jump //= 2
            elif self.up_mode == "d2s_1x1":
                jump //= 2
            elif self.up_mode == "deconv_k2":
                jump //= 2
            elif self.up_mode == "deconv_k4":
                rf += 1 * jump
                jump //= 2
            elif self.up_mode == "nearest":
                jump //= 2
                rf += 2 * jump
            elif self.up_mode == "nearest_1x1":
                jump //= 2
            elif self.up_mode == "pre_nearest":
                rf += 2 * jump
                jump //= 2
            elif self.up_mode == "pre_nearest_1x1":
                jump //= 2

            sm = self.level_skip_modes[lvl]
            dec_layers = list(self.decoders[lvl])
            conv_blks = dec_layers[1:] if sm == "concat_1x1" else dec_layers
            for blk in conv_blks:
                rf += self._block_rf_delta(blk=blk) * jump

        # Head 3x3 at L0 (jump == 1)
        rf += 2 * jump
        return {
            "rf_core_px": int(rf),
            "rf_720p_px": int(rf * self.r_down),
        }

    def profile_complexity(self, input_hw: Tuple[int, int] = (720, 1280)) -> Dict[str, object]:
        """Exact params, Conv2d + ConvTranspose2d GMACs, MemTile L2 SRAM stats, and RF."""
        m = copy.deepcopy(self).cpu().eval()
        m.fuse_for_deploy()

        total_params = sum(p.numel() for p in m.parameters())
        macs_total = 0
        peak_act_elems = 0
        peak_in_act_elems = 0
        cum_act_rw_elems = 0
        op_counts: Dict[str, int] = {}
        conv_layers: List[Dict[str, object]] = []
        hooks = []

        def make_hook(name: str, mod: nn.Module):
            def hook(_mod, inp, out):
                nonlocal macs_total, peak_act_elems, peak_in_act_elems, cum_act_rw_elems
                tname = type(mod).__name__
                op_counts[tname] = op_counts.get(tname, 0) + 1
                if isinstance(out, torch.Tensor):
                    out_elems = out.numel()
                    peak_act_elems = max(peak_act_elems, out_elems)
                    in_t = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None
                    in_elems = in_t.numel() if in_t is not None else 0
                    peak_in_act_elems = max(peak_in_act_elems, in_elems)
                    if isinstance(mod, nn.Conv2d):
                        b, oc, oh, ow = out.shape
                        ic = mod.in_channels // mod.groups
                        kh, kw = mod.kernel_size
                        layer_macs = int(b * oc * oh * ow * ic * kh * kw)
                        macs_total += layer_macs
                        cum_act_rw_elems += in_elems + out_elems
                        conv_layers.append({
                            "name": name,
                            "op": "Conv2d",
                            "in_ch": mod.in_channels,
                            "out_ch": oc,
                            "kernel": list(mod.kernel_size),
                            "stride": list(mod.stride),
                            "out_hw": [oh, ow],
                            "gmacs": round(layer_macs / 1e9, 4),
                            "act_mb_int8": round(out_elems / (1024 ** 2), 3),
                            "in_act_mb_int8": round(in_elems / (1024 ** 2), 3),
                        })
                    elif isinstance(mod, nn.ConvTranspose2d) and in_t is not None:
                        b, ic, ih, iw = in_t.shape
                        _, oc, oh, ow = out.shape
                        kh, kw = mod.kernel_size
                        layer_macs = int(b * (ic // mod.groups) * ih * iw * oc * kh * kw)
                        macs_total += layer_macs
                        cum_act_rw_elems += in_elems + out_elems
                        conv_layers.append({
                            "name": name,
                            "op": "ConvTranspose2d",
                            "in_ch": mod.in_channels,
                            "out_ch": oc,
                            "kernel": list(mod.kernel_size),
                            "stride": list(mod.stride),
                            "out_hw": [oh, ow],
                            "gmacs": round(layer_macs / 1e9, 4),
                            "act_mb_int8": round(out_elems / (1024 ** 2), 3),
                            "in_act_mb_int8": round(in_elems / (1024 ** 2), 3),
                        })
            return hook

        core_wrapper = UNetPureConvWrapper(m).eval()
        for name, mod in core_wrapper.named_modules():
            if len(list(mod.children())) == 0:
                hooks.append(mod.register_forward_hook(make_hook(name, mod)))

        in_h, in_w = int(input_hw[0]), int(input_hw[1])
        core_h, core_w = in_h // m.r_down, in_w // m.r_down
        x_s2d = torch.zeros(1, m.s2d_in_c, core_h, core_w, dtype=torch.float32)
        with torch.no_grad():
            y_core = core_wrapper(x_s2d)

        for h in hooks:
            h.remove()

        peak_layer = max(conv_layers, key=lambda d: max(d["act_mb_int8"], d["in_act_mb_int8"])) if conv_layers else None
        tile_l2_kb = 0.0
        fits_memtile_l2 = False
        if peak_layer:
            oh, ow = peak_layer["out_hw"]
            ch_peak = max(int(peak_layer["out_ch"]), int(peak_layer["in_ch"]))
            th = (oh // 8) + 4
            tw = (ow // 8) + 4
            tile_l2_kb = round((2 * th * tw * ch_peak) / 1024.0, 1)
            fits_memtile_l2 = tile_l2_kb <= 512.0

        gmacs = macs_total / 1e9
        rf = m.estimate_receptive_field()
        return {
            "core_input_shape": [1, m.s2d_in_c, core_h, core_w],
            "core_output_shape": list(y_core.shape),
            "params": int(total_params),
            "params_k": round(total_params / 1e3, 2),
            "gmacs": round(gmacs, 3),
            "gops": round(2.0 * gmacs, 3),
            "peak_act_mb_int8": round(max(peak_act_elems, peak_in_act_elems) / (1024 ** 2), 3),
            "peak_out_act_mb_int8": round(peak_act_elems / (1024 ** 2), 3),
            "untiled_dram_rw_mb_int8": round(cum_act_rw_elems / (1024 ** 2), 2),
            "tile_8x8_pingpong_kb_int8": tile_l2_kb,
            "fits_single_512kb_memtile": fits_memtile_l2,
            "rf_core_px": rf["rf_core_px"],
            "rf_720p_px": rf["rf_720p_px"],
            "op_counts": op_counts,
            "num_conv_layers": len(conv_layers),
        }


UNET_PRESETS: Dict[str, Dict[str, object]] = {
    # Canonical right-sized UNet-Perf presets (~300K-450K params, MemTile-resident 257.2 KB L0)
    "unet_perf_3lvl_c32_32_96_pre3x3": {
        "channel_schedule": (32, 32, 96),
        "enc_blocks": (1, 1, 2),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_3lvl_c32_32_128_pre1x1": {
        "channel_schedule": (32, 32, 128),
        "enc_blocks": (1, 1, 2),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_3lvl_c32_32_128_dil2_pre1x1": {
        "channel_schedule": (32, 32, 128),
        "enc_blocks": (1, 1, 2),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "bot_block_type": "dilated2",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_3lvl_c32_32_128_pre3x3": {
        "channel_schedule": (32, 32, 128),
        "enc_blocks": (1, 1, 2),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_3lvl_c32_32_160_b111_dil2_pre1x1": {
        "channel_schedule": (32, 32, 160),
        "enc_blocks": (1, 1, 1),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "bot_block_type": "dilated2",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_3lvl_c32_32_160_b111_pre3x3": {
        "channel_schedule": (32, 32, 160),
        "enc_blocks": (1, 1, 1),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_perf_4lvl_c32_32_64_128_b1111_pre1x1": {
        "channel_schedule": (32, 32, 64, 128),
        "enc_blocks": (1, 1, 1, 1),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    # Canonical right-sized UNet-Quality presets (~600K-1.5M params, 170-234px RF, MemTile-resident 257.2 KB L0)
    "unet_qual_4lvl_c32_32_64_160_pre1x1": {
        "channel_schedule": (32, 32, 64, 160),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_96_128_pre1x1": {
        "channel_schedule": (32, 32, 96, 128),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_96_160_pre1x1": {
        "channel_schedule": (32, 32, 96, 160),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_96_160_pre3x3": {
        "channel_schedule": (32, 32, 96, 160),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest",
        "skip_mode": "add",
        "l0_skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_96_160_cataddL0": {
        "channel_schedule": (32, 32, 96, 160),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "concat",
        "l0_skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_128_160_pre1x1": {
        "channel_schedule": (32, 32, 128, 160),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_qual_4lvl_c32_32_128_192_pre1x1": {
        "channel_schedule": (32, 32, 128, 192),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "pre_nearest_1x1",
        "skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    # M2B reference presets (retained for comparison & power-wall benchmarking)
    "unet_m2b_3lvl_604k": {
        "channel_schedule": (32, 64, 128),
        "enc_blocks": (1, 1, 2),
        "dec_blocks": (1, 1),
        "down_mode": "conv_s2",
        "up_mode": "nearest",
        "skip_mode": "concat",
        "l0_skip_mode": "concat_1x1",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
    "unet_m2b_4lvl_2332k": {
        "channel_schedule": (32, 64, 128, 256),
        "enc_blocks": (1, 1, 2, 2),
        "dec_blocks": (1, 1, 1),
        "down_mode": "conv_s2",
        "up_mode": "nearest_1x1",
        "skip_mode": "concat",
        "l0_skip_mode": "add",
        "block_type": "rep3x3",
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    },
}

# Canonical M3B HIL-verified aliases for downstream M4 training
UNET_PRESETS["unet_perf"] = dict(UNET_PRESETS["unet_perf_4lvl_c32_32_64_128_b1111_pre1x1"])
UNET_PRESETS["unet_quality"] = dict(UNET_PRESETS["unet_qual_4lvl_c32_32_128_192_pre1x1"])
UNET_PRESETS["unet_qual_4lvl_c32_32_96_160_pre3x3_add"] = dict(UNET_PRESETS["unet_qual_4lvl_c32_32_96_160_pre3x3"])

# M4 RepDBBECB3x3 UNet variants (same deploy architecture & NPU latency, stronger multi-branch training)
UNET_PRESETS["unet_perf_repdbb"] = {**UNET_PRESETS["unet_perf"], "block_type": "repdbbecb3x3"}
UNET_PRESETS["unet_quality_repdbb"] = {**UNET_PRESETS["unet_quality"], "block_type": "repdbbecb3x3"}
UNET_PRESETS["unet_qual_4lvl_c32_32_96_160_pre3x3_repdbb"] = {
    **UNET_PRESETS["unet_qual_4lvl_c32_32_96_160_pre3x3"],
    "block_type": "repdbbecb3x3",
}


def build_unet_preset(name: str, scale_key: str = "720p", **overrides) -> UNet_AutoSR:
    """Build a canonical UNet_AutoSR configuration by preset name."""
    if name not in UNET_PRESETS:
        raise ValueError(f"Unknown UNet preset {name!r}; expected one of {sorted(UNET_PRESETS)}")
    cfg = dict(UNET_PRESETS[name])
    cfg["scale_key"] = scale_key
    cfg.update(overrides)
    return UNet_AutoSR(**cfg)
