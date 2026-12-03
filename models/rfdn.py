#!/usr/bin/env python3
"""RFDN-Game: Residual Feature Distillation Network with Edge Spatial Attention (ESA).

Serves as our high-capacity multi-branch CNN reference (and optional distillation teacher)
to measure the upper quality bound relative to NPU-optimal straight-line S2D-AutoSR.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESA(nn.Module):
    """Enhanced Spatial Attention from RFDN (Liu et al., ECCVW 2020)."""

    def __init__(self, n_feats: int):
        super().__init__()
        f = n_feats // 4
        self.conv1 = nn.Conv2d(n_feats, f, 1)
        self.conv_f = nn.Conv2d(f, f, 1)
        self.conv_max = nn.Conv2d(f, f, 3, padding=1)
        self.conv2 = nn.Conv2d(f, f, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(f, f, 3, padding=1)
        self.conv3_ = nn.Conv2d(f, f, 3, padding=1)
        self.conv4 = nn.Conv2d(f, n_feats, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = F.max_pool2d(c1, kernel_size=7, stride=3, padding=3)
        v_range = self.relu(self.conv_max(v_max))
        c3 = self.relu(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = F.interpolate(c3, size=(x.size(2), x.size(3)), mode="bilinear", align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)
        return x * m


class RFDB(nn.Module):
    """Residual Feature Distillation Block."""

    def __init__(self, in_channels: int):
        super().__init__()
        dc = in_channels // 2
        self.c1_d = nn.Conv2d(in_channels, dc, 1)
        self.c1_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c2_d = nn.Conv2d(in_channels, dc, 1)
        self.c2_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c3_d = nn.Conv2d(in_channels, dc, 1)
        self.c3_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c4 = nn.Conv2d(in_channels, dc, 3, padding=1)
        self.act = nn.LeakyReLU(0.05, inplace=True)
        self.c5 = nn.Conv2d(dc * 4, in_channels, 1)
        self.esa = ESA(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.act(self.c1_d(x))
        r1 = self.act(self.c1_r(x) + x)
        d2 = self.act(self.c2_d(r1))
        r2 = self.act(self.c2_r(r1) + r1)
        d3 = self.act(self.c3_d(r2))
        r3 = self.act(self.c3_r(r2) + r2)
        r4 = self.act(self.c4(r3))
        out = self.c5(torch.cat([d1, d2, d3, r4], dim=1))
        return self.esa(out) + x


class RFDN_Game(nn.Module):
    """RFDN operating in SpaceToDepth(2) space or LR space for direct high-capacity comparison."""

    def __init__(
        self,
        scale_key: str = "720p",
        channels: int = 48,
        num_blocks: int = 4,
        use_s2d: bool = True,
    ):
        super().__init__()
        self.scale_key = scale_key
        self.channels = channels
        self.num_blocks = num_blocks
        self.use_s2d = use_s2d

        if scale_key == "540p":
            self.r_down, self.r_up = (2, 4) if use_s2d else (1, 2)
        elif scale_key == "720p":
            self.r_down, self.r_up = 2, 3
        elif scale_key == "900p":
            self.r_down, self.r_up = 5, 6
        else:
            raise ValueError(f"Unsupported scale_key: {scale_key}")

        in_c = 3 * (self.r_down ** 2)
        out_c = 3 * (self.r_up ** 2)
        self.fea_conv = nn.Conv2d(in_c, channels, 3 if self.r_down <= 2 else 1, padding=1 if self.r_down <= 2 else 0)
        self.blocks = nn.ModuleList([RFDB(channels) for _ in range(num_blocks)])
        self.c_fuse = nn.Sequential(
            nn.Conv2d(channels * num_blocks, channels, 1),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.lr_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.head = nn.Conv2d(channels, out_c, 3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.004)
        nn.init.zeros_(self.head.bias)

    def _target_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if self.scale_key == "540p":
            return h * 2, w * 2
        if self.scale_key == "720p":
            return (h * 3) // 2, (w * 3) // 2
        return (h * 6) // 5, (w * 6) // 5

    def forward_residual(self, x: torch.Tensor) -> torch.Tensor:
        s = F.pixel_unshuffle(x, self.r_down) if self.r_down > 1 else x
        f0 = self.fea_conv(s)
        outs = []
        f = f0
        for blk in self.blocks:
            f = blk(f)
            outs.append(f)
        fused = self.lr_conv(self.c_fuse(torch.cat(outs, dim=1))) + f0
        res = F.pixel_shuffle(self.head(fused), self.r_up)
        return torch.clamp(res, -0.5, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thw = self._target_hw(x)
        base = torch.clamp(F.interpolate(x, size=thw, mode="bicubic", align_corners=False), 0.0, 1.0)
        return torch.clamp(base + self.forward_residual(x), 0.0, 1.0)

    def forward_with_features(self, x: torch.Tensor):
        """Return (pred_hr, [4 intermediate S2D feature maps]) for multi-level distillation."""
        thw = self._target_hw(x)
        s = F.pixel_unshuffle(x, self.r_down) if self.r_down > 1 else x
        f0 = self.fea_conv(s)
        outs = []
        f = f0
        for blk in self.blocks:
            f = blk(f)
            outs.append(f)
        fused = self.lr_conv(self.c_fuse(torch.cat(outs, dim=1))) + f0
        res = torch.clamp(F.pixel_shuffle(self.head(fused), self.r_up), -0.5, 0.5)
        base = torch.clamp(F.interpolate(x, size=thw, mode="bicubic", align_corners=False), 0.0, 1.0)
        pred = torch.clamp(base + res, 0.0, 1.0)
        n = len(outs)
        taps = [outs[0], outs[n // 2], outs[-1], fused]
        return pred, taps
