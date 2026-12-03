#!/usr/bin/env python3
"""FSRCNN-Game: Lightweight LR feature extraction baseline with global residual skip."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.colorspace import rgb_to_ycbcr_bt709, ycbcr_to_rgb_bt709


class FSRCNN_Game(nn.Module):
    """Lightweight FSRCNN baseline adapted for gaming super-resolution (540p/720p/900p -> 1080p)."""

    def __init__(
        self,
        scale_key: str = "720p",
        d: int = 32,
        s: int = 12,
        m: int = 4,
        luma_only: bool = True,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.luma_only = luma_only
        in_c = 1 if luma_only else 3
        self.in_c = in_c

        self.feature = nn.Sequential(
            nn.Conv2d(in_c, d, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(d, s, 1),
            nn.ReLU(inplace=True),
        )
        mapping = []
        for _ in range(m):
            mapping.extend([nn.Conv2d(s, s, 3, padding=1), nn.ReLU(inplace=True)])
        self.mapping = nn.Sequential(*mapping)
        self.expand = nn.Sequential(nn.Conv2d(s, d, 1), nn.ReLU(inplace=True))

        if scale_key == "540p":
            self.head = nn.Sequential(nn.Conv2d(d, in_c * 4, 3, padding=1), nn.PixelShuffle(2))
            self.head_mode = "x2"
        elif scale_key == "720p":
            # Stride-2 -> PixelShuffle(3) exact 1.5x head
            self.head = nn.Sequential(
                nn.Conv2d(d, d, 3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(d, in_c * 9, 3, padding=1),
                nn.PixelShuffle(3),
            )
            self.head_mode = "x1.5"
        elif scale_key == "900p":
            # Residual enhancement at 900p + bilinear resize to 1080p
            self.head = nn.Conv2d(d, in_c, 3, padding=1)
            self.head_mode = "x1.2"
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        # Zero-init final conv for clean residual start
        last_conv = self.head[-2] if isinstance(self.head, nn.Sequential) else self.head
        nn.init.zeros_(last_conv.weight)
        nn.init.zeros_(last_conv.bias)

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def forward_residual(self, x_in: torch.Tensor) -> torch.Tensor:
        feat = self.expand(self.mapping(self.feature(x_in)))
        res = self.head(feat)
        if self.head_mode == "x1.2":
            res = F.interpolate(res, size=self._target_hw(x_in), mode="bilinear", align_corners=False)
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thw = self._target_hw(x)
        if self.luma_only:
            ycbcr = rgb_to_ycbcr_bt709(x)
            y = ycbcr[:, 0:1]
            cbcr = ycbcr[:, 1:3]
            y_base = F.interpolate(y, size=thw, mode="bilinear", align_corners=False)
            cbcr_up = F.interpolate(cbcr, size=thw, mode="bilinear", align_corners=False)
            y_out = torch.clamp(y_base + self.forward_residual(y), 0.0, 1.0)
            return torch.clamp(ycbcr_to_rgb_bt709(torch.cat([y_out, cbcr_up], dim=1)), 0.0, 1.0)
        base = F.interpolate(x, size=thw, mode="bilinear", align_corners=False)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)
