#!/usr/bin/env python3
"""Differentiable BT.709 RGB <-> YCbCr color space utilities."""

import torch


def rgb_to_ycbcr_bt709(rgb: torch.Tensor) -> torch.Tensor:
    """Convert (B, 3, H, W) RGB in [0, 1] to Y in [0, 1], Cb/Cr in [-0.5, 0.5]."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb_bt709(ycbcr: torch.Tensor) -> torch.Tensor:
    """Convert (B, 3, H, W) BT.709 YCbCr back to RGB in [0, 1]."""
    y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
    r = y + 1.5748 * cr
    g = y - 0.187324 * cb - 0.468124 * cr
    b = y + 1.8556 * cb
    return torch.cat([r, g, b], dim=1)
