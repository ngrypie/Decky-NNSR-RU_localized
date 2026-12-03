#!/usr/bin/env python3
"""Classical upscalers and a verified PyTorch GPU port of AMD FidelityFX Super Resolution 1.0
(EASU 12-tap directional elliptical kernel + RCAS 5-tap robust contrast-adaptive sharpening),
following AMD's official MIT ffx_fsr1.h specification.
"""

from typing import Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpolateBaseline(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        if self.mode == "nearest":
            return F.interpolate(x, size=target_hw, mode="nearest")
        elif self.mode == "bilinear":
            return F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        elif self.mode == "bicubic":
            return torch.clamp(F.interpolate(x, size=target_hw, mode="bicubic", align_corners=False), 0.0, 1.0)
        raise ValueError(f"Unknown mode: {self.mode}")


class Lanczos3Baseline(nn.Module):
    """Exact separable Lanczos-3 resampling implemented cleanly on PyTorch GPU/CPU."""

    def __init__(self):
        super().__init__()
        self._weight_cache = {}

    @staticmethod
    def _lanczos3(x: torch.Tensor) -> torch.Tensor:
        ax = x.abs()
        pix = math.pi * ax
        sinc1 = torch.where(ax < 1e-7, torch.ones_like(ax), torch.sin(pix) / pix.clamp_min(1e-7))
        sinc3 = torch.where(ax < 1e-7, torch.ones_like(ax), torch.sin(pix / 3.0) / (pix / 3.0).clamp_min(1e-7))
        return torch.where(ax < 3.0, sinc1 * sinc3, torch.zeros_like(ax))

    def _get_1d_weights(self, in_n: int, out_n: int, device: torch.device):
        key = (in_n, out_n, device)
        if key in self._weight_cache:
            return self._weight_cache[key]
        scale = in_n / float(out_n)
        # Pixel center mapping matching graphics/OpenCV/Gamescope convention
        coords = (torch.arange(out_n, device=device, dtype=torch.float32) + 0.5) * scale - 0.5
        base = torch.floor(coords).long()
        offsets = torch.arange(-2, 4, device=device, dtype=torch.long)  # 6 taps for a=3
        idx = (base[:, None] + offsets[None, :]).clamp(0, in_n - 1)
        dist = coords[:, None] - (base[:, None] + offsets[None, :]).float()
        w = self._lanczos3(dist)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        self._weight_cache[key] = (idx, w)
        return idx, w

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        out_h, out_w = target_hw
        b, c, in_h, in_w = x.shape
        x_f = x.float()

        # Horizontal pass
        idx_x, w_x = self._get_1d_weights(in_w, out_w, x.device)
        # Gather along W: (B, C, in_h, out_w, 6)
        gathered_x = x_f[:, :, :, idx_x]
        mid = (gathered_x * w_x[None, None, None, :, :]).sum(dim=-1)

        # Vertical pass
        idx_y, w_y = self._get_1d_weights(in_h, out_h, x.device)
        gathered_y = mid[:, :, idx_y, :]  # (B, C, out_h, 6, out_w)
        out = (gathered_y * w_y[None, None, :, :, None]).sum(dim=3)
        return torch.clamp(out, 0.0, 1.0).to(x.dtype)


class FSR1Upscaler(nn.Module):
    """Faithful vectorized PyTorch port of AMD FidelityFX Super Resolution 1.0 (EASU + RCAS).

    Reference: GPUOpen-Effects/FidelityFX-FSR & ValveSoftware/gamescope src/shaders/ffx_fsr1.h (MIT).
    - EASU: 12-tap cross footprint, 4-quadrant luma gradient direction & anisotropy length,
            rotated elliptical Lanczos-2 negative-lobe kernel, clamped to inner 2x2 min/max.
    - RCAS: 5-tap cross robust contrast-adaptive sharpening with anti-ringing limit.
    """

    def __init__(self, rcas_stops: float = 0.2, enable_rcas: bool = True):
        super().__init__()
        self.rcas_stops = float(rcas_stops)
        self.enable_rcas = bool(enable_rcas)

    @staticmethod
    def _luma(rgb: torch.Tensor) -> torch.Tensor:
        # AMD ffx_fsr1.h approximate luma: 0.5*R + G + 0.5*B (normalized by 0.5 -> 0.25R + 0.5G + 0.25B)
        return 0.25 * rgb[:, 0] + 0.5 * rgb[:, 1] + 0.25 * rgb[:, 2]

    @staticmethod
    def _easu_set(
        dir_x: torch.Tensor,
        dir_y: torch.Tensor,
        len_acc: torch.Tensor,
        w: torch.Tensor,
        l_a: torch.Tensor,
        l_b: torch.Tensor,
        l_c: torch.Tensor,
        l_d: torch.Tensor,
        l_e: torch.Tensor,
    ):
        # FsrEasuSetF from AMD ffx_fsr1.h
        dc = l_d - l_c
        cb = l_c - l_b
        len_x = torch.maximum(dc.abs(), cb.abs()).clamp_min(1e-6)
        dir_x = dir_x + (l_d - l_b) * w
        len_x = torch.clamp((l_d - l_b).abs() / len_x, 0.0, 1.0)
        len_x = len_x * len_x

        ec = l_e - l_c
        ca = l_c - l_a
        len_y = torch.maximum(ec.abs(), ca.abs()).clamp_min(1e-6)
        dir_y = dir_y + (l_e - l_a) * w
        len_y = torch.clamp((l_e - l_a).abs() / len_y, 0.0, 1.0)
        len_y = len_y * len_y

        len_acc = len_acc + (len_x + len_y) * w
        return dir_x, dir_y, len_acc

    @staticmethod
    def _easu_tap(
        a_c: torch.Tensor,
        a_w: torch.Tensor,
        off_x: torch.Tensor,
        off_y: torch.Tensor,
        dir_x: torch.Tensor,
        dir_y: torch.Tensor,
        len_x: torch.Tensor,
        len_y: torch.Tensor,
        lob: torch.Tensor,
        clp: torch.Tensor,
        color: torch.Tensor,
    ):
        # Rotate offset by edge direction and scale by anisotropic length
        v_x = off_x * dir_x + off_y * dir_y
        v_y = off_x * (-dir_y) + off_y * dir_x
        v_x = v_x * len_x
        v_y = v_y * len_y
        d2 = torch.minimum(v_x * v_x + v_y * v_y, clp)
        # Fast Lanczos-2 approximation from ffx_fsr1.h: ((2/5 * d2 - 1)^2 - (1 - 2/5))^2 * (lob * d2 - 1)^2
        wb = 0.4 * d2 - 1.0
        wa = lob * d2 - 1.0
        wb = wb * wb
        wa = wa * wa
        wb = 1.5625 * wb - 0.5625
        w = wb * wa
        a_c = a_c + color * w[:, None, :, :]
        a_w = a_w + w
        return a_c, a_w

    def easu(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        out_h, out_w = target_hw
        b, c, in_h, in_w = x.shape
        x_f = x.float()
        dev = x.device

        # Input sample coordinates matching FsrEasuCon
        py = (torch.arange(out_h, device=dev, dtype=torch.float32) + 0.5) * (in_h / float(out_h)) - 0.5
        px = (torch.arange(out_w, device=dev, dtype=torch.float32) + 0.5) * (in_w / float(out_w)) - 0.5
        fy = torch.floor(py)
        fx = torch.floor(px)
        sub_y = (py - fy)[None, :, None]  # (1, H, 1)
        sub_x = (px - fx)[None, None, :]  # (1, 1, W)

        iy = fy.long()
        ix = fx.long()

        def sample(dx: int, dy: int) -> torch.Tensor:
            sy = (iy + dy).clamp(0, in_h - 1)
            sx = (ix + dx).clamp(0, in_w - 1)
            return x_f[:, :, sy, :][:, :, :, sx]

        # 12-tap cross layout:
        #       b c
        #     e f g h
        #     i j k l
        #       n o
        t_b = sample(0, -1)
        t_c = sample(1, -1)
        t_e = sample(-1, 0)
        t_f = sample(0, 0)
        t_g = sample(1, 0)
        t_h = sample(2, 0)
        t_i = sample(-1, 1)
        t_j = sample(0, 1)
        t_k = sample(1, 1)
        t_l = sample(2, 1)
        t_n = sample(0, 2)
        t_o = sample(1, 2)

        l_b, l_c = self._luma(t_b), self._luma(t_c)
        l_e, l_f, l_g, l_h = self._luma(t_e), self._luma(t_f), self._luma(t_g), self._luma(t_h)
        l_i, l_j, l_k, l_l = self._luma(t_i), self._luma(t_j), self._luma(t_k), self._luma(t_l)
        l_n, l_o = self._luma(t_n), self._luma(t_o)

        dir_x = torch.zeros((b, out_h, out_w), device=dev, dtype=torch.float32)
        dir_y = torch.zeros_like(dir_x)
        len_acc = torch.zeros_like(dir_x)

        dir_x, dir_y, len_acc = self._easu_set(dir_x, dir_y, len_acc, (1.0 - sub_x) * (1.0 - sub_y), l_b, l_e, l_f, l_g, l_j)
        dir_x, dir_y, len_acc = self._easu_set(dir_x, dir_y, len_acc, sub_x * (1.0 - sub_y), l_c, l_f, l_g, l_h, l_k)
        dir_x, dir_y, len_acc = self._easu_set(dir_x, dir_y, len_acc, (1.0 - sub_x) * sub_y, l_f, l_i, l_j, l_k, l_n)
        dir_x, dir_y, len_acc = self._easu_set(dir_x, dir_y, len_acc, sub_x * sub_y, l_g, l_j, l_k, l_l, l_o)

        dir2 = dir_x * dir_x + dir_y * dir_y
        zro = dir2 < (1.0 / 32768.0)
        dir_x = torch.where(zro, torch.ones_like(dir_x), dir_x)
        dir_y = torch.where(zro, torch.zeros_like(dir_y), dir_y)
        dir2 = torch.where(zro, torch.ones_like(dir2), dir2)
        inv_len = torch.rsqrt(dir2)
        dir_x = dir_x * inv_len
        dir_y = dir_y * inv_len

        len_acc = len_acc * 0.5
        len_acc = len_acc * len_acc
        stretch = (dir_x * dir_x + dir_y * dir_y) / torch.maximum(dir_x.abs(), dir_y.abs()).clamp_min(1e-6)
        len_x = 1.0 + (stretch - 1.0) * len_acc
        len_y = 1.0 - 0.5 * len_acc
        lob = 0.5 + ((0.25 - 0.04) - 0.5) * len_acc
        clp = 1.0 / lob

        a_c = torch.zeros((b, c, out_h, out_w), device=dev, dtype=torch.float32)
        a_w = torch.zeros((b, out_h, out_w), device=dev, dtype=torch.float32)

        taps = [
            (0.0, -1.0, t_b), (1.0, -1.0, t_c),
            (-1.0, 0.0, t_e), (0.0, 0.0, t_f), (1.0, 0.0, t_g), (2.0, 0.0, t_h),
            (-1.0, 1.0, t_i), (0.0, 1.0, t_j), (1.0, 1.0, t_k), (2.0, 1.0, t_l),
            (0.0, 2.0, t_n), (1.0, 2.0, t_o),
        ]
        for tx, ty, col in taps:
            a_c, a_w = self._easu_tap(a_c, a_w, tx - sub_x, ty - sub_y, dir_x, dir_y, len_x, len_y, lob, clp, col)

        out = a_c / a_w[:, None, :, :].clamp_min(1e-6)

        # Anti-ringing clamp to inner 4 taps (f, g, j, k)
        min4 = torch.minimum(torch.minimum(t_f, t_g), torch.minimum(t_j, t_k))
        max4 = torch.maximum(torch.maximum(t_f, t_g), torch.maximum(t_j, t_k))
        out = torch.clamp(out, min4, max4)
        return torch.clamp(out, 0.0, 1.0)

    def rcas(self, x: torch.Tensor) -> torch.Tensor:
        # FsrRcasF 5-tap cross filter from AMD ffx_fsr1.h
        xp = F.pad(x.float(), (1, 1, 1, 1), mode="replicate")
        b = xp[:, :, 0:-2, 1:-1]
        d = xp[:, :, 1:-1, 0:-2]
        e = xp[:, :, 1:-1, 1:-1]
        f = xp[:, :, 1:-1, 2:]
        h = xp[:, :, 2:, 1:-1]

        lb, ld, le, lf, lh = self._luma(b), self._luma(d), self._luma(e), self._luma(f), self._luma(h)

        # Noise detection from ffx_fsr1.h
        nz = 0.25 * (lb + ld + lf + lh) - le
        max_l = torch.maximum(torch.maximum(torch.maximum(lb, ld), torch.maximum(lf, lh)), le)
        min_l = torch.minimum(torch.minimum(torch.minimum(lb, ld), torch.minimum(lf, lh)), le)
        nz = torch.clamp(nz.abs() / (max_l - min_l).clamp_min(1e-6), 0.0, 1.0)
        nz = -0.5 * nz + 1.0

        mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
        mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
        mn4_e = torch.minimum(mn4, e)
        mx4_e = torch.maximum(mx4, e)

        hit_min = mn4_e / (4.0 * mx4_e).clamp_min(1e-6)
        hit_max = (1.0 - mx4_e) / (4.0 * mn4_e - 4.0).clamp_max(-1e-6)
        lobe_rgb = torch.maximum(-hit_min, hit_max)
        # Take max across channels (conservative anti-ringing)
        lobe = lobe_rgb.amax(dim=1)
        rcas_limit = 0.25 - (1.0 / 16.0)
        lobe = torch.clamp(lobe, -rcas_limit, 0.0)
        sharp_scale = 2.0 ** (-self.rcas_stops)
        w = lobe * sharp_scale * nz
        w4 = w[:, None, :, :]
        out = (w4 * (b + d + f + h) + e) / (4.0 * w4 + 1.0).clamp_min(1e-6)
        return torch.clamp(out, 0.0, 1.0)

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        out = self.easu(x, target_hw)
        if self.enable_rcas:
            out = self.rcas(out)
        return out.to(x.dtype)
