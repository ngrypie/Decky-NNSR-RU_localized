#!/usr/bin/env python3
"""Composite Gaming-Aware Super-Resolution Loss.

Designed specifically for system-wide Linux gaming upscaling (3D + 2D Pixel-Art RPG + HUD/Text):
1. Charbonnier Loss: smooth L1 pixel reconstruction without L2 blur.
2. Edge-Weighted Sobel Gradient Loss: sharpens 3D geometry, HUD text, and 2D pixel-art outlines
   while avoiding halo ringing.
3. 2D FFT Spectral Loss: preserves high-frequency textures (foliage, brick, pixel grids).
4. Flat-Patch DC Stability Loss: forces zero residual drift on flat uniform regions (skyboxes,
   dark UI boxes) to guarantee 0.0 flat-surface spread under INT8 quantization.
5. Temporal Consistency Loss: on consecutive frame pairs (t, t+1), penalizes spurious high-frequency
   temporal flicker on static HUD & slow-motion camera pans without needing motion vectors at inference!
6. Local-Extrema Anti-Ringing Loss (v3): suppresses halo overshoot around crisp game edges & text.
7. 3-Level Laplacian Pyramid L1 (v3): multi-scale structural detail fidelity.
8. Lazy Frozen VGG16 Perceptual Loss (v3 Stage-2): optional mild perceptual refinement (`w_vgg > 0`).
"""

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGPerceptualLoss(nn.Module):
    """Frozen VGG16 features[:16] (relu1_2, relu2_2, relu3_3) perceptual L1 loss."""

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.slice1 = features[:4].eval()
        self.slice2 = features[4:9].eval()
        self.slice3 = features[9:16].eval()
        for m in (self.slice1, self.slice2, self.slice3):
            for p in m.parameters():
                p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=pred.device, dtype=pred.dtype)
        std = self.std.to(device=pred.device, dtype=pred.dtype)
        p = (pred - mean) / std
        with torch.no_grad():
            t = (target.to(pred.dtype) - mean) / std
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        for s in (self.slice1, self.slice2, self.slice3):
            p = s(p)
            with torch.no_grad():
                t = s(t)
            loss = loss + F.l1_loss(p.float(), t.float())
        return loss / 3.0


class GamingSRLoss(nn.Module):
    def __init__(
        self,
        mode: str = "full",  # "l1", "full", or "full_v3"
        w_grad: float = 0.25,
        w_fft: Optional[float] = None,
        w_dc: float = 0.15,
        w_temp: float = 0.20,
        w_ring: Optional[float] = None,
        w_pyr: Optional[float] = None,
        w_vgg: float = 0.0,
        fft_band_weighted: Optional[bool] = None,
        eps: float = 1e-3,
    ):
        super().__init__()
        if mode not in ("l1", "full", "full_v3"):
            raise ValueError(f"Unsupported GamingSRLoss mode: {mode!r}")
        self.mode = mode
        self.w_grad = float(w_grad)
        self.w_dc = float(w_dc)
        self.w_temp = float(w_temp)
        self.w_vgg = float(w_vgg)
        self.eps = float(eps)

        if mode == "full_v3":
            self.w_fft = 0.06 if w_fft is None else float(w_fft)
            self.w_ring = 0.15 if w_ring is None else float(w_ring)
            self.w_pyr = 0.15 if w_pyr is None else float(w_pyr)
            self.fft_band_weighted = True if fft_band_weighted is None else bool(fft_band_weighted)
        else:
            self.w_fft = 0.05 if w_fft is None else float(w_fft)
            self.w_ring = 0.0 if w_ring is None else float(w_ring)
            self.w_pyr = 0.0 if w_pyr is None else float(w_pyr)
            self.fft_band_weighted = False if fft_band_weighted is None else bool(fft_band_weighted)

        self._fft_weight_cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
        self.vgg: Optional[VGGPerceptualLoss] = VGGPerceptualLoss() if (mode != "l1" and self.w_vgg > 0.0) else None

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = kx.t().contiguous()
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _charbonnier(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()

    def _sobel_grad_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        px = F.conv2d(p, self.sobel_x, padding=1, groups=3)
        py = F.conv2d(p, self.sobel_y, padding=1, groups=3)
        tx = F.conv2d(t, self.sobel_x, padding=1, groups=3)
        ty = F.conv2d(t, self.sobel_y, padding=1, groups=3)
        # Emphasize high-contrast edges (HUD text & crisp 2D pixel-art boundaries)
        edge_mag = torch.sqrt(tx * tx + ty * ty + 1e-6)
        weight = 1.0 + 1.5 * torch.clamp(edge_mag * 2.5, 0.0, 1.0)
        return (weight * ((px - tx).abs() + (py - ty).abs())).mean()

    def _get_fft_weight(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device.type, device.index)
        if key not in self._fft_weight_cache:
            fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=torch.float32)[:, None]
            fx = torch.fft.rfftfreq(w, d=1.0, device=device, dtype=torch.float32)[None, :]
            r = torch.sqrt(fx * fx + fy * fy) / math.sqrt(0.5 * 0.5 + 0.5 * 0.5)
            r = torch.clamp(r, 0.0, 1.0)
            weight = (1.0 + 1.5 * (r ** 1.2)).unsqueeze(0).unsqueeze(0)
            self._fft_weight_cache[key] = weight
        return self._fft_weight_cache[key]

    def _fft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        if not self.fft_band_weighted:
            return F.l1_loss(pf.abs(), tf.abs())
        w = self._get_fft_weight(pred.shape[-2], pred.shape[-1], pred.device)
        return (
            0.7 * F.l1_loss(w * pf.abs(), w * tf.abs())
            + 0.3 * (w * (pf.real - tf.real)).abs().mean()
            + 0.3 * (w * (pf.imag - tf.imag)).abs().mean()
        )

    def _anti_ringing_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        t_max = F.max_pool2d(t, kernel_size=3, stride=1, padding=1)
        t_min = -F.max_pool2d(-t, kernel_size=3, stride=1, padding=1)
        margin = 2.0 / 255.0
        return (F.relu(p - t_max - margin) + F.relu(t_min - p - margin)).mean()

    def _lap_pyr_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        for w in (0.5, 0.3, 0.2):
            dp = F.avg_pool2d(p, kernel_size=2, stride=2)
            dt = F.avg_pool2d(t, kernel_size=2, stride=2)
            up_p = F.interpolate(dp, size=p.shape[-2:], mode="bilinear", align_corners=False)
            up_t = F.interpolate(dt, size=t.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + w * F.l1_loss(p - up_p, t - up_t)
            p, t = dp, dt
        return loss

    def _flat_dc_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Identify uniform 8x8 blocks (local variance < 1e-4 -> sky, UI box interiors, dark dungeon walls)
        p = pred.float()
        t = target.float()
        mean_t = F.avg_pool2d(t, kernel_size=8, stride=8)
        mean_t2 = F.avg_pool2d(t * t, kernel_size=8, stride=8)
        var_t = (mean_t2 - mean_t * mean_t).clamp_min(0.0)
        flat_mask = (var_t < 1.5e-4).float()
        if flat_mask.sum() < 1.0:
            return torch.zeros((), device=pred.device, dtype=torch.float32)
        mean_p = F.avg_pool2d(p, kernel_size=8, stride=8)
        dc_err = ((mean_p - mean_t).abs() * flat_mask).sum() / flat_mask.sum().clamp_min(1.0)
        # Also penalize pixel-level variance inside flat blocks (anti-checkerboard/anti-banding)
        mean_p2 = F.avg_pool2d(p * p, kernel_size=8, stride=8)
        var_p = (mean_p2 - mean_p * mean_p).clamp_min(0.0)
        spread_err = (torch.sqrt(var_p + 1e-3) * flat_mask).sum() / flat_mask.sum().clamp_min(1.0)
        return dc_err + 0.5 * spread_err

    def _temporal_loss(
        self,
        pred_t0: torch.Tensor,
        pred_t1: torch.Tensor,
        hr_t0: torch.Tensor,
        hr_t1: torch.Tensor,
        has_temp: torch.Tensor,
    ) -> torch.Tensor:
        mask_b = has_temp.bool()
        if not mask_b.any():
            return torch.zeros((), device=pred_t0.device, dtype=torch.float32)
        p0, p1 = pred_t0[mask_b].float(), pred_t1[mask_b].float()
        h0, h1 = hr_t0[mask_b].float(), hr_t1[mask_b].float()
        gt_diff = h1 - h0
        pred_diff = p1 - p0
        # Weight static HUD & slow-panning regions (|gt_diff| < 0.15) most heavily
        motion_w = torch.exp(-8.0 * gt_diff.abs())
        return (motion_w * (pred_diff - gt_diff).abs()).mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_next: torch.Tensor | None = None,
        target_next: torch.Tensor | None = None,
        has_temp: torch.Tensor | None = None,
    ):
        if self.mode == "l1":
            l1 = F.l1_loss(pred.float(), target.float())
            return l1, {"l1": float(l1.detach())}

        l_charb = self._charbonnier(pred.float(), target.float())
        l_grad = self._sobel_grad_loss(pred, target)
        l_fft = self._fft_loss(pred, target)
        l_dc = self._flat_dc_loss(pred, target)
        total = l_charb + self.w_grad * l_grad + self.w_fft * l_fft + self.w_dc * l_dc

        parts = {
            "charb": float(l_charb.detach()),
            "grad": float(l_grad.detach()),
            "fft": float(l_fft.detach()),
            "dc": float(l_dc.detach()),
        }
        if self.w_ring > 0.0:
            l_ring = self._anti_ringing_loss(pred, target)
            total = total + self.w_ring * l_ring
            parts["ring"] = float(l_ring.detach())
        if self.w_pyr > 0.0:
            l_pyr = self._lap_pyr_loss(pred, target)
            total = total + self.w_pyr * l_pyr
            parts["pyr"] = float(l_pyr.detach())
        if self.vgg is not None and self.w_vgg > 0.0:
            l_vgg = self.vgg(pred, target)
            total = total + self.w_vgg * l_vgg
            parts["vgg"] = float(l_vgg.detach())
        if pred_next is not None and target_next is not None and has_temp is not None and self.w_temp > 0:
            l_temp = self._temporal_loss(pred, pred_next, target, target_next, has_temp)
            total = total + self.w_temp * l_temp
            parts["temp"] = float(l_temp.detach())
        return total, parts
