#!/usr/bin/env python3
"""NAFGameTeacher: GPU-only high-capacity multi-tap NAFNet Teacher for 720p/540p/900p Gaming SR.

Co-designed for offline training/distillation on AMD Radeon RX 9070 XT (BF16 AMP):
1. Operates in SpaceToDepth(r_down) space (`[B, C, H/2, W/2]` at 720p) so all 4 intermediate taps
   returned by `forward_with_features(x)` align spatially with `S2D_AutoSR` and `RFDN_Game`.
2. LayerNorm2d computes mean/variance in FP32 for BF16 stability; NAFSRBlock uses DWConv5x5 +
   SimpleGate + Simplified Channel Attention (SCA) + zero-initialized beta/gamma residual gates.
3. Multi-tap fusion + PixelShuffle(r_up) + HRRefiner predicts bounded HR residuals over
   bit-exact `catmull_rom_5tap_torch` (or bicubic/bilinear) base upscaling.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.s2d_autosr import catmull_rom_5tap_torch, space_to_depth


class LayerNorm2d(nn.Module):
    """Channel-wise 2D LayerNorm computing mean/var in FP32 for BF16 safety."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = xf.var(dim=1, keepdim=True, unbiased=False)
        normed = (xf - mean) / torch.sqrt(var + self.eps)
        y = normed.to(x.dtype)
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    """Parameter-free channel gating: splits channels in half and multiplies elementwise."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFSRBlock(nn.Module):
    """Nonlinear Activation Free SR block with DWConv + SimpleGate + SCA + FFN."""

    def __init__(self, c: int = 128, dw_k: int = 5):
        super().__init__()
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, c * 2, kernel_size=1, bias=True)
        self.dwconv = nn.Conv2d(
            c * 2,
            c * 2,
            kernel_size=dw_k,
            padding=dw_k // 2,
            groups=c * 2,
            bias=True,
        )
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(c)
        self.ffn_in = nn.Conv2d(c, c * 2, kernel_size=1, bias=True)
        self.ffn_out = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.sg(self.dwconv(self.conv1(y)))
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        y2 = self.sg(self.ffn_in(self.norm2(x)))
        y2 = self.ffn_out(y2)
        return x + y2 * self.gamma


class NAFGameTeacher(nn.Module):
    """High-capacity GPU-only NAFNet Teacher (~2.54M params @ C=128, B=16, dw_k=5)."""

    def __init__(
        self,
        scale_key: str = "720p",
        channels: int = 128,
        num_blocks: int = 16,
        hr_channels: int = 32,
        base_mode: str = "catmull_rom_5tap",
        residual_limit: float = 0.5,
        dw_k: int = 5,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.hr_channels = int(hr_channels)
        self.base_mode = base_mode
        self.residual_limit = float(residual_limit)
        self.dw_k = int(dw_k)

        if scale_key == "540p":
            self.r_down, self.r_up = 2, 4
        elif scale_key == "720p":
            self.r_down, self.r_up = 2, 3
        elif scale_key == "900p":
            self.r_down, self.r_up = 5, 6
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        in_c = 3 * (self.r_down ** 2)
        k_stem = 3 if self.r_down <= 2 else 1
        self.stem = nn.Conv2d(in_c, self.channels, kernel_size=k_stem, padding=k_stem // 2, bias=True)
        self.blocks = nn.ModuleList([NAFSRBlock(self.channels, dw_k=self.dw_k) for _ in range(self.num_blocks)])

        self._tap_indices: List[int] = [
            max(0, min(self.num_blocks - 1, round((k + 1) * self.num_blocks / 4) - 1))
            for k in range(4)
        ]

        self.fuse_1x1 = nn.Conv2d(self.channels * 4, self.channels, kernel_size=1, bias=True)
        self.fuse_3x3 = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1, bias=True)

        self.up_conv = nn.Conv2d(self.channels, self.hr_channels * (self.r_up ** 2), kernel_size=3, padding=1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(self.r_up)
        self.hr_refiner = nn.Sequential(
            nn.Conv2d(self.hr_channels, self.hr_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(self.hr_channels, 3, kernel_size=3, padding=1, bias=True),
        )
        nn.init.normal_(self.hr_refiner[-1].weight, mean=0.0, std=0.004)
        nn.init.zeros_(self.hr_refiner[-1].bias)

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def _base_upscale(self, x: torch.Tensor, thw: Tuple[int, int]) -> torch.Tensor:
        if self.base_mode == "bilinear":
            return F.interpolate(x, size=thw, mode="bilinear", align_corners=False)
        if self.base_mode == "catmull_rom_5tap":
            return catmull_rom_5tap_torch(x, thw)
        return torch.clamp(F.interpolate(x, size=thw, mode="bicubic", align_corners=False), 0.0, 1.0)

    def _forward_core(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        s = space_to_depth(x, self.r_down, explicit_permute=False)
        f0 = self.stem(s)
        f = f0
        stage_outs: List[torch.Tensor] = []
        for blk in self.blocks:
            f = blk(f)
            stage_outs.append(f)
        taps = [stage_outs[idx] for idx in self._tap_indices]
        fused = self.fuse_3x3(self.fuse_1x1(torch.cat(taps, dim=1))) + f0
        hr_feat = self.pixel_shuffle(self.up_conv(fused))
        res = self.hr_refiner(hr_feat)
        res = torch.clamp(res, -self.residual_limit, self.residual_limit)
        return res, taps

    def forward_residual(self, x: torch.Tensor) -> torch.Tensor:
        res, _ = self._forward_core(x)
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thw = self._target_hw(x)
        base = self._base_upscale(x, thw)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return (pred_hr, [4 intermediate S2D feature maps]) for multi-level distillation."""
        thw = self._target_hw(x)
        base = self._base_upscale(x, thw)
        res, taps = self._forward_core(x)
        return torch.clamp(base + res, 0.0, 1.0), taps
