#!/usr/bin/env python3
"""Fused-Graph Power-of-Two Quantization-Aware Fine-Tuning (PoT-QAT) + Teacher KD for AMD XDNA 2 XINT8.

Exact match to AMD Quark XINT8 (per_channel=False, PowerOfTwoMethod.MinMSE, ActivationSymmetric=True,
INT8 weights + INT8 biases + symmetric QUInt8 zp=128 ReLU activations + u8io input/output bounds):
  1. Loads trained S2D-AutoSR student and fuses RepConv3x3(use_asym=True) BEFORE QAT so fake-quant
     operates on the exact deployed single-branch Conv2d weights & biases.
  2. Aligns base upscaler to bit-exact Vulkan 5-tap Catmull-Rom (catmull_rom_5tap_torch).
  3. Applies per-tensor MinMSE Power-of-Two STE fake-quantization on:
     - s2d_input (fixed scale = 2^-7, [-128, 127])
     - Every Conv2d weight (INT8 MinMSE PoT with hard STE clamp, frozen for final 500 steps)
     - Every Conv2d bias (INT8 MinMSE PoT)
     - Every post-ReLU activation (symmetric [0, 127*s] EMA-smoothed MinMSE PoT with hard STE clamp, frozen final 500 steps)
     - Head output packed_residual (fixed scale = 2^-8, [-128, 127] matching u8io vaip_neg_clip_stripped=True)
  4. Distills from frozen rfdn_pro_720p_v2 teacher with elevated flat-DC protection (w_dc=0.30) and EMA.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.gaming_sr_dataset import CachedPatchSRDataset, DiverseValDataset, FullFrameEvalDataset
from models import build_model
from models.s2d_autosr import S2D_AutoSR, depth_to_space, space_to_depth
from models.unet_autosr import (
    UNet_AutoSR,
    _D2SUpsample,
    _NearestUpsample,
    _PreNearestUpsample,
    _S2DDownsample,
)
from training.distill_720p import (
    compute_act_range_loss,
    compute_weight_range_loss,
    spatial_attention_transfer_loss,
)
from training.losses import GamingSRLoss
from training.train import ModelEMA, evaluate_validation


def _find_minmse_pot_scale(
    x: torch.Tensor, qmin: int, qmax: int, e_min: int = -11, e_max: int = -1
) -> float:
    """1D grid search over power-of-two scales 2^e minimizing quantization MSE (matches Quark MinMSE)."""
    xf = x.detach().float()
    best_s = 2.0 ** (-6)
    best_mse = float("inf")
    for e in range(e_min, e_max + 1):
        s = float(2.0 ** e)
        q = torch.clamp(torch.round(xf / s), qmin, qmax)
        mse = float(((q * s - xf) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_s = s
    return best_s


def _hard_ste_quant(x: torch.Tensor, scale: float, qmin: int, qmax: int) -> torch.Tensor:
    """STE with zero gradient outside [qmin*scale, qmax*scale] so outliers shrink cleanly into grid."""
    lo = float(qmin) * scale
    hi = float(qmax) * scale
    x_clamped = torch.clamp(x, lo, hi)
    q = torch.clamp(torch.round(x_clamped / scale), qmin, qmax) * scale
    return x_clamped + (q - x_clamped).detach()


class MinMSEPoTFakeQuant(nn.Module):
    def __init__(
        self,
        qmin: int = -128,
        qmax: int = 127,
        fixed_scale: float | None = None,
        e_min: int = -10,
        e_max: int = -2,
        ema_decay: float = 0.0,
    ):
        super().__init__()
        self.qmin = int(qmin)
        self.qmax = int(qmax)
        self.fixed_scale = fixed_scale
        self.e_min = int(e_min)
        self.e_max = int(e_max)
        self.ema_decay = float(ema_decay)
        self.register_buffer("scale", torch.tensor(fixed_scale if fixed_scale is not None else 2.0 ** (-6), dtype=torch.float32))
        self.register_buffer("ema_scale", torch.tensor(fixed_scale if fixed_scale is not None else 2.0 ** (-6), dtype=torch.float32))
        self._initialized = fixed_scale is not None
        self.frozen = fixed_scale is not None

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor) -> None:
        if self.frozen or self.fixed_scale is not None:
            return
        s = _find_minmse_pot_scale(x, self.qmin, self.qmax, self.e_min, self.e_max)
        if not self._initialized or self.ema_decay <= 0.0:
            self.ema_scale.fill_(s)
            self.scale.fill_(s)
            self._initialized = True
        else:
            ema_val = self.ema_decay * float(self.ema_scale.item()) + (1.0 - self.ema_decay) * s
            self.ema_scale.fill_(ema_val)
            # Snap EMA scale to nearest power-of-two in [2^e_min, 2^e_max]
            e = max(self.e_min, min(self.e_max, int(round(math.log2(max(ema_val, 1e-8))))))
            self.scale.fill_(float(2.0 ** e))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._initialized:
            self.calibrate(x)
        return _hard_ste_quant(x, float(self.scale.item()), self.qmin, self.qmax)


class QATConvBlock(nn.Module):
    """Wraps a deploy-fused Conv2d (+ optional ReLU) with Quark XINT8-exact W/B/A PoT fake-quant."""

    def __init__(
        self,
        conv: nn.Conv2d,
        has_relu: bool,
        is_head: bool = False,
        fixed_head_scale: float | None = None,
        act_e_min: int = -9,
    ):
        super().__init__()
        self.conv = conv
        self.has_relu = has_relu
        self.is_head = is_head
        self.wq = MinMSEPoTFakeQuant(qmin=-128, qmax=127, e_min=-10, e_max=-3, ema_decay=0.0)
        self.bq = MinMSEPoTFakeQuant(qmin=-128, qmax=127, e_min=-11, e_max=-3, ema_decay=0.0)
        if has_relu:
            # Quark XINT8 ActivationSymmetric=True (QUInt8 zp=128) -> ReLU outputs use [0, 127*s]
            self.aq = MinMSEPoTFakeQuant(qmin=0, qmax=127, e_min=int(act_e_min), e_max=-3, ema_decay=0.8)
        elif is_head:
            # Exact u8io output quantization: e.g. 0.5 -> 2^-8, 0.25 -> 2^-9 (0.001953125), zp=128
            head_s = float(fixed_head_scale) if fixed_head_scale is not None else 2.0 ** (-8)
            self.aq = MinMSEPoTFakeQuant(qmin=-128, qmax=127, fixed_scale=head_s)
        else:
            self.aq = None

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        self.wq.calibrate(self.conv.weight)
        if self.conv.bias is not None:
            self.bq.calibrate(self.conv.bias)
        wq = self.wq(self.conv.weight)
        bq = self.bq(self.conv.bias) if self.conv.bias is not None else None
        y = F.conv2d(x, wq, bq, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        if self.has_relu:
            y = F.relu(y)
        if self.aq is not None:
            self.aq.calibrate(y)
            y = self.aq(y)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self.wq(self.conv.weight)
        bq = self.bq(self.conv.bias) if self.conv.bias is not None else None
        y = F.conv2d(x, wq, bq, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        if self.has_relu:
            y = F.relu(y)
        if self.aq is not None:
            y = self.aq(y)
        return y


def _extract_conv_and_relu(mod: nn.Module) -> Tuple[nn.Conv2d, bool]:
    """Extract (Conv2d, has_relu) from a fused RepBlock, Sequential(Conv2d, ReLU), or bare Conv2d."""
    if hasattr(mod, "fused_conv") and mod.fused_conv is not None:
        has_relu = not isinstance(getattr(mod, "act", None), nn.Identity)
        return mod.fused_conv, has_relu
    if isinstance(mod, nn.Sequential):
        conv = None
        has_relu = False
        for sub in mod:
            if isinstance(sub, nn.Conv2d):
                conv = sub
            elif isinstance(sub, nn.ReLU):
                has_relu = True
        if conv is not None:
            return conv, has_relu
    if isinstance(mod, nn.Conv2d):
        return mod, False
    raise ValueError(f"Unsupported module for QAT wrapping: {type(mod).__name__}. Did you call fuse_for_deploy()?")


class QATConvTransposeBlock(nn.Module):
    """Wraps ConvTranspose2d (+ optional ReLU) with Quark XINT8-exact W/B/A PoT fake-quant."""

    def __init__(self, deconv: nn.ConvTranspose2d, has_relu: bool, act_e_min: int = -9):
        super().__init__()
        self.deconv = deconv
        self.has_relu = has_relu
        self.wq = MinMSEPoTFakeQuant(qmin=-128, qmax=127, e_min=-10, e_max=-3, ema_decay=0.0)
        self.bq = MinMSEPoTFakeQuant(qmin=-128, qmax=127, e_min=-11, e_max=-3, ema_decay=0.0)
        self.aq = MinMSEPoTFakeQuant(qmin=0, qmax=127, e_min=int(act_e_min), e_max=-3, ema_decay=0.8) if has_relu else None

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        self.wq.calibrate(self.deconv.weight)
        if self.deconv.bias is not None:
            self.bq.calibrate(self.deconv.bias)
        wq = self.wq(self.deconv.weight)
        bq = self.bq(self.deconv.bias) if self.deconv.bias is not None else None
        y = F.conv_transpose2d(
            x, wq, bq, self.deconv.stride, self.deconv.padding,
            self.deconv.output_padding, self.deconv.groups, self.deconv.dilation,
        )
        if self.has_relu:
            y = F.relu(y)
        if self.aq is not None:
            self.aq.calibrate(y)
            y = self.aq(y)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self.wq(self.deconv.weight)
        bq = self.bq(self.deconv.bias) if self.deconv.bias is not None else None
        y = F.conv_transpose2d(
            x, wq, bq, self.deconv.stride, self.deconv.padding,
            self.deconv.output_padding, self.deconv.groups, self.deconv.dilation,
        )
        if self.has_relu:
            y = F.relu(y)
        if self.aq is not None:
            y = self.aq(y)
        return y


def _wrap_sequential_blocks(seq: nn.Sequential, act_e_min: int) -> nn.Module:
    """Wrap a Sequential of RepBlocks or [Conv2d, ReLU] into QATConvBlock(s)."""
    children = list(seq.children())
    if len(children) <= 2 and any(isinstance(c, nn.Conv2d) for c in children):
        conv, has_relu = _extract_conv_and_relu(seq)
        return QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min)
    wrapped: List[nn.Module] = []
    for sub in children:
        conv, has_relu = _extract_conv_and_relu(sub)
        wrapped.append(QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min))
    return nn.Sequential(*wrapped)


class _QATS2DDownsample(nn.Module):
    def __init__(self, mod: _S2DDownsample, act_e_min: int):
        super().__init__()
        self.explicit_permute = mod.explicit_permute
        conv, has_relu = _extract_conv_and_relu(mod.proj)
        self.proj_q = QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min)

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_q.calibrate_all(space_to_depth(x, 2, explicit_permute=self.explicit_permute))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_q(space_to_depth(x, 2, explicit_permute=self.explicit_permute))


class _QATPreNearestUpsample(nn.Module):
    def __init__(self, mod: _PreNearestUpsample, act_e_min: int):
        super().__init__()
        conv, has_relu = _extract_conv_and_relu(mod.conv)
        self.conv_q = QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min)

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(self.conv_q.calibrate_all(x), scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(self.conv_q(x), scale_factor=2, mode="nearest")


class _QATNearestUpsample(nn.Module):
    def __init__(self, mod: _NearestUpsample, act_e_min: int):
        super().__init__()
        conv, has_relu = _extract_conv_and_relu(mod.conv)
        self.conv_q = QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min)

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_q.calibrate_all(F.interpolate(x, scale_factor=2, mode="nearest"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_q(F.interpolate(x, scale_factor=2, mode="nearest"))


class _QATD2SUpsample(nn.Module):
    def __init__(self, mod: _D2SUpsample, act_e_min: int):
        super().__init__()
        self.explicit_permute = mod.explicit_permute
        conv, has_relu = _extract_conv_and_relu(mod.conv)
        self.conv_q = QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min)

    def calibrate_all(self, x: torch.Tensor) -> torch.Tensor:
        return depth_to_space(self.conv_q.calibrate_all(x), 2, explicit_permute=self.explicit_permute)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depth_to_space(self.conv_q(x), 2, explicit_permute=self.explicit_permute)


class QATS2DAutoSR(nn.Module):
    """QAT wrapper around a deploy-fused S2D_AutoSR model matching Quark XINT8 u8io bit-for-bit."""

    def __init__(self, base_model: S2D_AutoSR, act_e_min: int = -9):
        super().__init__()
        self.base_model = base_model
        res_lim = max(float(base_model.residual_limit), 1e-6)
        head_scale = 2.0 ** round(math.log2(res_lim / 128.0))
        self.in_q = MinMSEPoTFakeQuant(qmin=-128, qmax=127, fixed_scale=2.0 ** (-7))
        stem_conv, stem_relu = _extract_conv_and_relu(base_model.stem)
        self.stem_q = QATConvBlock(stem_conv, has_relu=stem_relu, act_e_min=act_e_min)
        body_blocks = []
        for blk in base_model.body:
            bconv, brelu = _extract_conv_and_relu(blk)
            body_blocks.append(QATConvBlock(bconv, has_relu=brelu, act_e_min=act_e_min))
        self.body_q = nn.ModuleList(body_blocks)
        self.head_q = QATConvBlock(base_model.head, has_relu=False, is_head=True, fixed_head_scale=head_scale)

    def set_scales_frozen(self, frozen: bool) -> None:
        for m in self.modules():
            if isinstance(m, MinMSEPoTFakeQuant) and m.fixed_scale is None:
                m.frozen = frozen

    @torch.no_grad()
    def calibrate_batch(self, lr: torch.Tensor) -> None:
        s2d = space_to_depth(lr, self.base_model.r_down, explicit_permute=self.base_model.explicit_permute)
        f = self.in_q(s2d)
        f = self.stem_q.calibrate_all(f)
        for blk in self.body_q:
            f = blk.calibrate_all(f)
        _ = self.head_q.calibrate_all(f)

    def forward_with_features(self, x: torch.Tensor):
        thw = self.base_model._target_hw(x)
        s2d = space_to_depth(x, self.base_model.r_down, explicit_permute=self.base_model.explicit_permute)
        f = self.in_q(s2d)
        f = self.stem_q(f)
        n = len(self.body_q)
        if n >= 4:
            feats: List[torch.Tensor] = []
            tap_indices = {max(0, n // 4 - 1), max(0, n // 2 - 1), max(0, (3 * n) // 4 - 1), n - 1}
            for i, blk in enumerate(self.body_q):
                f = blk(f)
                if i in tap_indices:
                    feats.append(f)
        else:
            stages: List[torch.Tensor] = [f]
            for blk in self.body_q:
                f = blk(f)
                stages.append(f)
            m = len(stages)
            feats = [stages[round(k * (m - 1) / 3)] for k in range(4)]
        out = depth_to_space(self.head_q(f), self.base_model.r_up, explicit_permute=self.base_model.explicit_permute)
        res = torch.clamp(out, -self.base_model.residual_limit, self.base_model.residual_limit)
        base = self.base_model._base_upscale(x, thw)
        return torch.clamp(base + res, 0.0, 1.0), feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred, _ = self.forward_with_features(x)
        return pred


def _run_qat_module(mod: nn.Module, x: torch.Tensor, calibrate: bool = False) -> torch.Tensor:
    if not calibrate:
        return mod(x)
    if isinstance(mod, nn.Sequential):
        for sub in mod:
            x = _run_qat_module(sub, x, calibrate=True)
        return x
    if hasattr(mod, "calibrate_all"):
        return mod.calibrate_all(x)
    return mod(x)


class QATUNetAutoSR(nn.Module):
    """QAT wrapper around a deploy-fused UNet_AutoSR model matching Quark XINT8 u8io."""

    def __init__(self, base_model: UNet_AutoSR, act_e_min: int = -9):
        super().__init__()
        self.base_model = base_model
        res_lim = max(float(base_model.residual_limit), 1e-6)
        head_scale = 2.0 ** round(math.log2(res_lim / 128.0))
        self.in_q = MinMSEPoTFakeQuant(qmin=-128, qmax=127, fixed_scale=2.0 ** (-7))

        self.encoders_q = nn.ModuleList([_wrap_sequential_blocks(enc, act_e_min) for enc in base_model.encoders])

        downs_q: List[nn.Module] = []
        for d in base_model.downs:
            if isinstance(d, _S2DDownsample):
                downs_q.append(_QATS2DDownsample(d, act_e_min))
            else:
                conv, has_relu = _extract_conv_and_relu(d)
                downs_q.append(QATConvBlock(conv, has_relu=has_relu, act_e_min=act_e_min))
        self.downs_q = nn.ModuleList(downs_q)

        self.bottleneck_q = _wrap_sequential_blocks(base_model.bottleneck, act_e_min)

        ups_q: List[nn.Module] = []
        for u in base_model.ups:
            if isinstance(u, _PreNearestUpsample):
                ups_q.append(_QATPreNearestUpsample(u, act_e_min))
            elif isinstance(u, _NearestUpsample):
                ups_q.append(_QATNearestUpsample(u, act_e_min))
            elif isinstance(u, _D2SUpsample):
                ups_q.append(_QATD2SUpsample(u, act_e_min))
            elif isinstance(u, nn.Sequential) and any(isinstance(c, nn.ConvTranspose2d) for c in u):
                deconv = next(c for c in u if isinstance(c, nn.ConvTranspose2d))
                has_relu = any(isinstance(c, nn.ReLU) for c in u)
                ups_q.append(QATConvTransposeBlock(deconv, has_relu=has_relu, act_e_min=act_e_min))
            else:
                raise ValueError(f"Unsupported UNet upsample module for QAT: {type(u).__name__}")
        self.ups_q = nn.ModuleList(ups_q)

        skip_merge_q: List[nn.Module] = []
        for lvl in range(base_model.num_levels - 1):
            sm = base_model.level_skip_modes[lvl]
            if sm in ("add", "concat", "concat_1x1"):
                # Both upsampled feature and encoder skip are post-ReLU (>= 0); Quark ActivationSymmetric uses zp=128 [0, 127*s]
                skip_merge_q.append(MinMSEPoTFakeQuant(qmin=0, qmax=127, e_min=int(act_e_min), e_max=-3, ema_decay=0.8))
            else:
                skip_merge_q.append(nn.Identity())
        self.skip_merge_q = nn.ModuleList(skip_merge_q)

        self.decoders_q = nn.ModuleList([_wrap_sequential_blocks(dec, act_e_min) for dec in base_model.decoders])
        self.head_q = QATConvBlock(base_model.head, has_relu=False, is_head=True, fixed_head_scale=head_scale)

    def set_scales_frozen(self, frozen: bool) -> None:
        for m in self.modules():
            if isinstance(m, MinMSEPoTFakeQuant) and m.fixed_scale is None:
                m.frozen = frozen

    def _forward_core_with_taps(self, x_s2d: torch.Tensor, calibrate: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        mult = 1 << (self.base_model.num_levels - 1)
        orig_h, orig_w = x_s2d.shape[-2], x_s2d.shape[-1]
        pad_h = (mult - orig_h % mult) % mult
        pad_w = (mult - orig_w % mult) % mult
        if pad_h > 0 or pad_w > 0:
            x_s2d = F.pad(x_s2d, (0, pad_w, 0, pad_h), mode="replicate")

        f = self.in_q(x_s2d)
        skips: List[torch.Tensor] = []
        for lvl in range(self.base_model.num_levels - 1):
            f = _run_qat_module(self.encoders_q[lvl], f, calibrate=calibrate)
            skips.append(f)
            f = _run_qat_module(self.downs_q[lvl], f, calibrate=calibrate)

        f = _run_qat_module(self.bottleneck_q, f, calibrate=calibrate)
        f = self.base_model._apply_gate(f)
        bot_feat = f

        dec_l0 = f
        for lvl in range(self.base_model.num_levels - 2, -1, -1):
            up = _run_qat_module(self.ups_q[lvl], f, calibrate=calibrate)
            sm = self.base_model.level_skip_modes[lvl]
            if sm in ("concat", "concat_1x1"):
                merged = torch.cat([up, skips[lvl]], dim=1)
            elif sm == "add":
                merged = up + skips[lvl]
            else:
                merged = up
            sq = self.skip_merge_q[lvl]
            if isinstance(sq, MinMSEPoTFakeQuant):
                if calibrate:
                    sq.calibrate(merged)
                merged = sq(merged)
            f = _run_qat_module(self.decoders_q[lvl], merged, calibrate=calibrate)
            if lvl == 0:
                dec_l0 = f

        out = _run_qat_module(self.head_q, f, calibrate=calibrate)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :orig_h, :orig_w]
            skips[0] = skips[0][:, :, :orig_h, :orig_w]
            dec_l0 = dec_l0[:, :, :orig_h, :orig_w]
        taps = [skips[0], skips[1], bot_feat, dec_l0]
        return out, taps

    @torch.no_grad()
    def calibrate_batch(self, lr: torch.Tensor) -> None:
        s2d = space_to_depth(lr, self.base_model.r_down, explicit_permute=self.base_model.explicit_permute)
        self._forward_core_with_taps(s2d, calibrate=True)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        thw = self.base_model._target_hw(x)
        s2d = space_to_depth(x, self.base_model.r_down, explicit_permute=self.base_model.explicit_permute)
        raw_out, taps = self._forward_core_with_taps(s2d, calibrate=False)
        res = depth_to_space(
            torch.clamp(raw_out, -self.base_model.residual_limit, self.base_model.residual_limit),
            self.base_model.r_up,
            explicit_permute=self.base_model.explicit_permute,
        )
        base = self.base_model._base_upscale(x, thw)
        return torch.clamp(base + res, 0.0, 1.0), taps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred, _ = self.forward_with_features(x)
        return pred


def build_qat_model(base_model: nn.Module, act_e_min: int = -9) -> nn.Module:
    if isinstance(base_model, UNet_AutoSR):
        return QATUNetAutoSR(base_model, act_e_min=act_e_min)
    if isinstance(base_model, S2D_AutoSR):
        return QATS2DAutoSR(base_model, act_e_min=act_e_min)
    raise TypeError(f"Unsupported model type for PoT-QAT: {type(base_model).__name__}")


def main():
    _repo_root = Path(__file__).resolve().parent.parent
    _default_cache = (
        Path(rf"\\wsl.localhost\Ubuntu-24.04\home\{os.environ.get('USER', 'user')}\.cache\autosr_fastcache_v2")
        if os.name == "nt"
        else Path.home() / ".cache" / "autosr_fastcache_v2"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--teacher-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--export-run-name", type=str, required=True, help="cfg['run_name'] written into checkpoint for export_onnx.py")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--freeze-last-steps", type=int, default=750)
    parser.add_argument("--calib-every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prob-3d", type=float, default=0.92)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--act-e-min", type=int, default=-9)
    parser.add_argument("--residual-limit", type=float, default=None, help="Override residual_limit; defaults to cfg.get('residual_limit', 0.5) for legacy compat.")
    parser.add_argument("--w-gt", type=float, default=0.55)
    parser.add_argument("--w-kd-out", type=float, default=0.45)
    parser.add_argument("--w-at", type=float, default=0.10)
    parser.add_argument("--w-kd-2d", type=float, default=0.0, help="KD weight multiplier on domain==1 (2D RPG); 0.0 = GT-only on 2D RPG.")
    parser.add_argument("--loss-mode", type=str, default="full", choices=["full", "full_v3", "l1"])
    parser.add_argument("--w-reg-w", type=float, default=0.0)
    parser.add_argument("--w-reg-act", type=float, default=0.0)
    parser.add_argument("--reg-w-limit", type=float, default=0.92)
    parser.add_argument("--reg-act-limit", type=float, default=1.85)
    parser.add_argument("--only-3d-temporal", action="store_true", help="Restrict temporal pairs to first half (legacy fastcache_v2 compat).")
    parser.add_argument("--val-3d-weight", type=float, default=0.85)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-root", type=Path, default=_default_cache)
    parser.add_argument("--manifest-dir", type=Path, default=_repo_root / "datasets" / "manifests")
    parser.add_argument("--val-manifest", type=Path, default=None, help="Optional standalone diverse val manifest JSON.")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load & fuse student BEFORE QAT, and align base upscaler to Vulkan 5-tap Catmull-Rom!
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    scale = cfg["scale"]
    res_lim = float(args.residual_limit) if args.residual_limit is not None else float(cfg.get("residual_limit", 0.5))
    student = build_model(cfg["model"], scale_key=scale)
    is_fused = bool(cfg.get("deploy_fused", False)) or any("fused_conv" in k for k in ckpt["ema"].keys())
    if is_fused:
        student.fuse_for_deploy()
        student.load_state_dict(ckpt["ema"])
    else:
        student.load_state_dict(ckpt["ema"])
        student.fuse_for_deploy()
    student.base_mode = "catmull_rom_5tap"
    student.residual_limit = res_lim

    qat_model = build_qat_model(student, act_e_min=args.act_e_min).to(device)
    print(
        f"[PoT-QAT cfg] model={cfg['model']} ({type(qat_model).__name__}) | residual_limit={student.residual_limit} "
        f"| head_q.aq={float(qat_model.head_q.aq.scale.item()):.9g} | act_e_min={args.act_e_min} "
        f"| loss_mode={args.loss_mode} | w_gt={args.w_gt} w_kd_out={args.w_kd_out} w_at={args.w_at} w_kd_2d={args.w_kd_2d}",
        flush=True,
    )
    ema = ModelEMA(qat_model, decay=0.998)

    # Load frozen teacher
    t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    t_cfg = t_ckpt["config"]
    teacher = build_model(t_cfg["model"], scale_key=scale).to(device)
    if hasattr(teacher, "base_mode"):
        teacher.base_mode = t_cfg.get("base_mode", teacher.base_mode)
    if hasattr(teacher, "residual_limit"):
        teacher.residual_limit = float(t_cfg.get("residual_limit", 0.5))
    teacher.load_state_dict(t_ckpt["ema"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    use_temporal = args.loss_mode in ("full", "full_v3")
    train_ds = CachedPatchSRDataset(
        args.cache_root,
        scale,
        augment=True,
        temporal_prob=0.15 if use_temporal else 0.0,
        only_3d_temporal=bool(args.only_3d_temporal),
    )
    if args.prob_3d > 0.0:
        d = train_ds.domains
        n0 = max(1, int((d == 0).sum()))
        n1 = max(1, int((d == 1).sum()))
        w = np.where(d == 0, args.prob_3d / n0, (1.0 - args.prob_3d) / n1)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(w).double(), num_samples=len(train_ds), replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )
        print(
            f"[sampler] 3D-Priority WeightedRandomSampler: prob_3d={args.prob_3d:.2f} (3D={n0}, 2D={n1}), only_3d_temporal={bool(args.only_3d_temporal)}",
            flush=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )

    if args.val_manifest is not None:
        val_ds = DiverseValDataset(args.val_manifest, scale_key=scale)
    else:
        val_ds = torch.utils.data.ConcatDataset([
            FullFrameEvalDataset(args.manifest_dir, "val", scale, domain="3d_game", max_samples=20),
            FullFrameEvalDataset(args.manifest_dir, "val", scale, domain="2d_rpg", max_samples=12),
        ])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers))

    if args.loss_mode == "full_v3":
        loss_fn = GamingSRLoss(mode="full_v3", w_grad=0.25, w_dc=0.30, w_temp=0.20).to(device)
    elif args.loss_mode == "l1":
        loss_fn = GamingSRLoss(mode="l1").to(device)
    else:
        loss_fn = GamingSRLoss(mode="full", w_grad=0.25, w_fft=0.05, w_dc=0.30, w_temp=0.20).to(device)
    opt = torch.optim.AdamW(qat_model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-6)

    # Initial MinMSE PoT scale calibration on first batch
    first_batch = next(iter(train_loader))
    qat_model.calibrate_batch(first_batch["lr"].to(device))
    ema.ema.load_state_dict(qat_model.state_dict())

    vm0 = evaluate_validation(ema.ema, val_loader, device, torch.float32)
    print(
        f"[PoT-QAT init] {args.export_run_name} | val_3D={vm0['val_psnr_3d']:.3f} dB | val_2D={vm0['val_psnr_2d']:.3f} dB",
        flush=True,
    )

    step = 0
    best_score = -1.0
    freeze_step = max(1, args.steps - args.freeze_last_steps)
    scales_frozen = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_log = time.time()
    loss_acc = 0.0
    n_acc = 0

    while step < args.steps:
        qat_model.train()
        for batch in train_loader:
            if step >= args.steps:
                break
            lr_img = batch["lr"].to(device, non_blocking=True)
            hr_img = batch["hr"].to(device, non_blocking=True)
            lr_next = batch["lr_next"].to(device, non_blocking=True)
            hr_next = batch["hr_next"].to(device, non_blocking=True)
            has_t = batch["has_temp"].to(device, non_blocking=True)
            domain = batch.get("domain")
            if domain is not None:
                domain = domain.to(device, non_blocking=True)
                kd_w = torch.where(
                    domain == 0,
                    torch.ones(domain.shape[0], device=device, dtype=torch.float32),
                    torch.full((domain.shape[0],), float(args.w_kd_2d), device=device, dtype=torch.float32),
                )
            else:
                kd_w = torch.ones(lr_img.shape[0], device=device, dtype=torch.float32)

            if step >= freeze_step and not scales_frozen:
                qat_model.set_scales_frozen(True)
                scales_frozen = True
                print(f"  [PoT-QAT step {step}] Froze all MinMSE PoT scales for final {args.freeze_last_steps} steps", flush=True)
            elif not scales_frozen and (step % args.calib_every == 0):
                qat_model.calibrate_batch(lr_img)

            opt.zero_grad(set_to_none=True)
            # Run QAT strictly in FP32 for exact STE rounding
            s_pred, s_feats = qat_model.forward_with_features(lr_img)
            with torch.no_grad():
                t_pred, t_feats = teacher.forward_with_features(lr_img)

            pred_t1 = None
            if use_temporal and has_t.any():
                idx_t = torch.nonzero(has_t, as_tuple=False).squeeze(1)
                pred_t1_sub = qat_model(lr_next[idx_t])
                pred_t1 = s_pred.detach().clone()
                pred_t1[idx_t] = pred_t1_sub

            sup_loss, _ = loss_fn(s_pred, hr_img, pred_t1, hr_next, has_t)
            kw4 = kd_w.view(-1, 1, 1, 1)
            diff_out = s_pred.float() - t_pred.float()
            kd_pix = (torch.sqrt(diff_out * diff_out + loss_fn.eps * loss_fn.eps) * kw4).mean()
            px = F.conv2d(s_pred.float(), loss_fn.sobel_x, padding=1, groups=3)
            py = F.conv2d(s_pred.float(), loss_fn.sobel_y, padding=1, groups=3)
            tx = F.conv2d(t_pred.float(), loss_fn.sobel_x, padding=1, groups=3)
            ty = F.conv2d(t_pred.float(), loss_fn.sobel_y, padding=1, groups=3)
            edge_mag = torch.sqrt(tx * tx + ty * ty + 1e-6)
            ew = 1.0 + 1.5 * torch.clamp(edge_mag * 2.5, 0.0, 1.0)
            kd_edge = (ew * ((px - tx).abs() + (py - ty).abs()) * kw4).mean()
            kd_out = kd_pix + 0.25 * kd_edge

            kd_at = torch.zeros((), device=device)
            n_taps = min(len(s_feats), len(t_feats))
            for i in range(n_taps):
                kd_at = kd_at + spatial_attention_transfer_loss(s_feats[i], t_feats[i], sample_weights=kd_w)
            if n_taps > 0:
                kd_at = kd_at / float(n_taps)

            loss = args.w_gt * sup_loss + args.w_kd_out * kd_out + args.w_at * kd_at
            if args.w_reg_w > 0.0:
                loss = loss + float(args.w_reg_w) * compute_weight_range_loss(qat_model.base_model, w_limit=args.reg_w_limit)
            if args.w_reg_act > 0.0:
                loss = loss + float(args.w_reg_act) * compute_act_range_loss(s_feats, act_limit=args.reg_act_limit, device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(qat_model)
            # Keep EMA's calibrated PoT scale buffers synced with live model
            for (k_ema, b_ema), (_, b_live) in zip(ema.ema.named_buffers(), qat_model.named_buffers()):
                if "scale" in k_ema:
                    b_ema.copy_(b_live)

            step += 1
            loss_acc += float(loss.item())
            n_acc += 1

            if step % 250 == 0 or step == args.steps:
                dt = max(time.time() - t_log, 1e-6)
                ips = n_acc / dt
                print(
                    f"  [PoT-QAT step {step}/{args.steps}] loss={loss_acc/max(1,n_acc):.5f} | lr={sched.get_last_lr()[0]:.2e} | {ips:.2f} it/s",
                    flush=True,
                )
                loss_acc, n_acc, t_log = 0.0, 0, time.time()

            if step % args.val_every == 0 or step == args.steps:
                vm = evaluate_validation(ema.ema, val_loader, device, torch.float32)
                score = args.val_3d_weight * vm["val_psnr_3d"] + (1.0 - args.val_3d_weight) * vm["val_psnr_2d"]
                print(
                    f"  [VAL step {step}] 3D={vm['val_psnr_3d']:.3f} dB | 2D={vm['val_psnr_2d']:.3f} dB | SCORE={score:.3f} dB",
                    flush=True,
                )
                save_cfg = dict(cfg)
                save_cfg["run_name"] = args.export_run_name
                save_cfg["qat_from"] = str(args.ckpt)
                save_cfg["qat_steps"] = step
                save_cfg["deploy_fused"] = True
                save_cfg["base_mode"] = "catmull_rom_5tap"
                save_cfg["residual_limit"] = float(student.residual_limit)
                save_cfg["act_e_min"] = int(args.act_e_min)
                save_cfg["loss_mode"] = args.loss_mode
                save_cfg["w_kd_2d"] = float(args.w_kd_2d)
                save_cfg["val_manifest"] = str(args.val_manifest) if args.val_manifest is not None else None
                payload = {
                    "step": step,
                    "best_val": max(best_score, score),
                    "model": qat_model.base_model.state_dict(),
                    "ema": ema.ema.base_model.state_dict(),
                    "config": save_cfg,
                }
                torch.save(payload, args.out_dir / "last.pt")
                if score > best_score:
                    best_score = score
                    payload["best_val"] = best_score
                    torch.save(payload, args.out_dir / "best.pt")
                    (args.out_dir / "config.json").write_text(json.dumps(save_cfg, indent=2) + "\n")

    # Log final calibrated PoT scales for auditability
    scales_log = {}
    for name, mod in qat_model.named_modules():
        if isinstance(mod, MinMSEPoTFakeQuant):
            scales_log[name] = float(mod.scale.item())
    (args.out_dir / "qat_scales.json").write_text(json.dumps(scales_log, indent=2) + "\n")
    print(f"[PoT-QAT DONE] {args.export_run_name} in {time.time()-t0:.1f}s | best_val={best_score:.3f} dB -> {args.out_dir / 'best.pt'}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os._exit(0)


if __name__ == "__main__":
    main()
