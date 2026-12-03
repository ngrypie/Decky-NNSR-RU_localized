#!/usr/bin/env python3
"""RepGameSR: Full-LR-resolution Structural Re-parameterizable Residual CNN (Flat-LR baseline)."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.colorspace import rgb_to_ycbcr_bt709, ycbcr_to_rgb_bt709
from models.rep_blocks import RepConv3x3


class RepGameSR(nn.Module):
    """Flat-LR-resolution Re-parameterizable CNN.

    Serves as a direct controlled comparison against S2D_AutoSR: same RepConv3x3+ReLU
    building blocks, but operating at full LR resolution (e.g. 1280x720) to quantify
    the exact quality vs SRAM/MACs/bandwidth trade-off on XDNA 2.
    """

    def __init__(
        self,
        scale_key: str = "720p",
        channels: int = 32,
        num_layers: int = 6,
        luma_only: bool = True,
        residual_scale: float = 0.5,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.channels = channels
        self.num_layers = num_layers
        self.luma_only = luma_only
        self.in_c = 1 if luma_only else 3
        self.residual_scale = residual_scale

        self.stem = RepConv3x3(self.in_c, channels, act=True)
        self.body = nn.ModuleList([RepConv3x3(channels, channels, act=True) for _ in range(num_layers)])

        if scale_key == "540p":
            self.tail = nn.Conv2d(channels, self.in_c * 4, 3, padding=1)
            self.up = nn.PixelShuffle(2)
            self.pre_down = None
        elif scale_key == "720p":
            # Down-stride 2 only at tail -> exact PixelShuffle(3) to 1.5x
            self.pre_down = nn.Sequential(
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                nn.ReLU(inplace=True),
            )
            self.tail = nn.Conv2d(channels, self.in_c * 9, 3, padding=1)
            self.up = nn.PixelShuffle(3)
        elif scale_key == "900p":
            self.pre_down = None
            self.tail = nn.Conv2d(channels, self.in_c, 3, padding=1)
            self.up = nn.Identity()
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        nn.init.normal_(self.tail.weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.tail.bias)

    def fuse_for_deploy(self) -> "RepGameSR":
        self.stem.fuse_for_deploy()
        for blk in self.body:
            blk.fuse_for_deploy()
        return self

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def forward_residual(self, x_in: torch.Tensor) -> torch.Tensor:
        f = self.stem(x_in)
        for blk in self.body:
            f = blk(f)
        if self.pre_down is not None:
            f = self.pre_down(f)
        res = self.up(self.tail(f))
        if self.scale_key == "900p":
            res = F.interpolate(res, size=self._target_hw(x_in), mode="bilinear", align_corners=False)
        return torch.clamp(res, -self.residual_scale, self.residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thw = self._target_hw(x)
        if self.luma_only:
            ycbcr = rgb_to_ycbcr_bt709(x)
            y = ycbcr[:, 0:1]
            cbcr = ycbcr[:, 1:3]
            y_base = F.interpolate(y, size=thw, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            cbcr_up = F.interpolate(cbcr, size=thw, mode="bilinear", align_corners=False)
            y_out = torch.clamp(y_base + self.forward_residual(y), 0.0, 1.0)
            return torch.clamp(ycbcr_to_rgb_bt709(torch.cat([y_out, cbcr_up], dim=1)), 0.0, 1.0)
        base = F.interpolate(x, size=thw, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)
