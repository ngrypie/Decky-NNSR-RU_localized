#!/usr/bin/env python3
"""M4A: CPU Quark XINT8 Export & Live XAX HIL Pre-Screening for S2D-AutoSR.

Builds non-degenerate Quark XINT8 NHWC u8io.onnx probes purely on CPU (no RX 9070 XT
GPU usage) across:
  1. Wide-shallow & intermediate S2D shapes (C64B1, C32B5, C32B6, C64B3, C96B1, C96B2)
     plus canonical references (C32B4, C64B2, C64B4).
  2. 1-subgraph enhancements (se_channel_gate with 32-ch alignment + 16-ch control,
     dilated2, conv5x5, hardsigmoid_spatial 3x3->1 and 1x1->C) on C64B2, C64B3, C64B1.

Screens on physical XAX with strict pre/post hygiene and 25W TDP budget analysis:
  - Pass 1: AUTOSR_ORT_PROFILE=1 + npu_ort_engine.bin bench (1 DPU subgraph, 0 CPU ops)
  - Pass 2: Shared F8 stress (gpu_stress_vulkan + stress-ng) + inline gamescope 60Hz & 120Hz
  - Pass 3: Full scripts/run_xax_concurrent_stress.py --no-bypass on top finalists
  - Pass 4: Optional autosr-unified-live E2E smoke on tier winners

Privacy: Never embeds private IPs, usernames, or passwords; pass --host or set AUTOSR_XAX_HOST.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.export_onnx import _export_and_verify
from deployment.quantize_npu import build_calibration_tensors_from_manifest, quantize_and_verify
from deployment.strip_io_qdq import strip_outer_qdq
from models.s2d_autosr import S2D_AutoSR


class S2DEnhancedProbe(nn.Module):
    """Local deploy-fused S2D-AutoSR probe wrapper with optional 1-subgraph enhancements.

    Exposes unclamped forward_core(x_s2d) for head calibration and clamped forward(x_s2d)
    for ONNX pureconv export ([1, 12, 360, 640] -> [1, 27, 360, 640]).
    """

    def __init__(
        self,
        channels: int,
        num_layers: int,
        enhancement: str = "none",
        se_mid: Optional[int] = None,
        use_asym: bool = True,
        residual_limit: float = 0.25,
        base_mode: str = "catmull_rom_5tap",
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.enhancement = str(enhancement)

        base = S2D_AutoSR(
            scale_key="720p",
            channels=self.channels,
            num_layers=self.num_layers,
            luma_only=False,
            residual_limit=residual_limit,
            base_mode=base_mode,
            use_asym=use_asym,
        ).fuse_for_deploy()

        if self.enhancement == "dilated2":
            if len(base.body) < 1:
                raise ValueError("dilated2 requires num_layers >= 1")
            base.body[-1] = nn.Sequential(
                nn.Conv2d(self.channels, self.channels, 3, padding=2, dilation=2, bias=True),
                nn.ReLU(inplace=True),
            )
        elif self.enhancement == "conv5x5":
            if len(base.body) < 1:
                raise ValueError("conv5x5 requires num_layers >= 1")
            base.body[-1] = nn.Sequential(
                nn.Conv2d(self.channels, self.channels, 5, padding=2, bias=True),
                nn.ReLU(inplace=True),
            )

        self.base = base
        self.se_mid = 0
        if self.enhancement == "se_channel_gate":
            self.se_mid = int(se_mid) if se_mid is not None else max(32, self.channels // 4)
            self.se_fc1 = nn.Conv2d(self.channels, self.se_mid, 1, bias=True)
            self.se_fc2 = nn.Conv2d(self.se_mid, self.channels, 1, bias=True)
            self.se_hs = nn.Hardsigmoid()
        elif self.enhancement == "hardsigmoid_spatial_3x3_1ch":
            self.sp_conv = nn.Conv2d(self.channels, 1, 3, padding=1, bias=True)
            self.sp_hs = nn.Hardsigmoid()
        elif self.enhancement == "hardsigmoid_spatial_1x1_c":
            self.sp_conv = nn.Conv2d(self.channels, self.channels, 1, bias=True)
            self.sp_hs = nn.Hardsigmoid()
        elif self.enhancement not in ("none", "dilated2", "conv5x5"):
            raise ValueError(f"Unsupported enhancement: {self.enhancement}")

    def forward_core(self, x_s2d: torch.Tensor) -> torch.Tensor:
        f = self.base.stem(x_s2d)
        for blk in self.base.body:
            f = blk(f)
        if self.enhancement == "se_channel_gate":
            w = F.adaptive_avg_pool2d(f, 1)
            w = F.relu(self.se_fc1(w))
            w = self.se_hs(self.se_fc2(w))
            f = f * w
        elif self.enhancement in ("hardsigmoid_spatial_3x3_1ch", "hardsigmoid_spatial_1x1_c"):
            f = f * self.sp_hs(self.sp_conv(f))
        return self.base.head(f)

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        out = self.forward_core(x_s2d)
        return torch.clamp(out, -self.base.residual_limit, self.base.residual_limit)


def topo_sort_onnx(onnx_path: Path) -> None:
    """Kahn topological sort on ONNX graph nodes (fixes Quark HardSigmoid DPU rewrite ordering)."""
    model = onnx.load(str(onnx_path))
    graph = model.graph
    nodes = list(graph.node)
    if len(nodes) <= 1:
        return

    producer: Dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    in_deg = [0] * len(nodes)
    adj: List[List[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents = set()
        for inp in node.input:
            if inp and inp in producer:
                p = producer[inp]
                if p != idx and p not in seen_parents:
                    seen_parents.add(p)
                    adj[p].append(idx)
                    in_deg[idx] += 1

    q = deque(i for i, d in enumerate(in_deg) if d == 0)
    ordered = []
    while q:
        u = q.popleft()
        ordered.append(nodes[u])
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(ordered) != len(nodes):
        raise RuntimeError(f"Cycle detected during ONNX topo_sort for {onnx_path}")

    del graph.node[:]
    graph.node.extend(ordered)
    onnx.save(model, str(onnx_path))


@torch.no_grad()
def init_nondegenerate_gaussian_and_calibrate_head(
    probe_mod: S2DEnhancedProbe,
    x_cal: torch.Tensor,
    seed: int,
    target_absmax: float = 0.22,
) -> float:
    """Initialize all conv layers with non-zero Gaussian weights and calibrate head to target_absmax."""
    head_mod = probe_mod.base.head
    g = torch.Generator()
    g.manual_seed(seed)
    for m in probe_mod.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            if m is head_mod:
                m.weight.normal_(mean=0.0, std=0.035, generator=g)
                if m.bias is not None:
                    m.bias.normal_(mean=0.0, std=0.002, generator=g)
            else:
                kh, kw = m.kernel_size
                fan_in = max(1, (m.in_channels // m.groups) * kh * kw)
                std = min(0.05, max(0.03, 1.0 / math.sqrt(float(fan_in))))
                m.weight.normal_(mean=0.0, std=std, generator=g)
                if m.bias is not None:
                    m.bias.normal_(mean=0.002, std=0.003, generator=g)

    raw = probe_mod.forward_core(x_cal)
    q999 = float(np.quantile(raw.abs().cpu().numpy(), 0.999))
    if q999 > 1e-8:
        scale_factor = target_absmax / q999
        head_mod.weight.mul_(scale_factor)
        if head_mod.bias is not None:
            head_mod.bias.mul_(scale_factor)
    return q999


def profile_s2d_probe(probe_mod: S2DEnhancedProbe) -> Dict[str, Any]:
    """Measure exact Params, Conv2d GMACs, RF, peak activation MB, DRAM RW MB, and 8x8 MemTile KB."""
    m = copy.deepcopy(probe_mod).cpu().eval()
    total_params = sum(p.numel() for p in m.parameters())
    macs_total = 0
    peak_act_elems = 0
    peak_in_act_elems = 0
    cum_act_rw_elems = 0
    conv_layers: List[Dict[str, Any]] = []
    hooks = []

    core_hw: Optional[Tuple[int, int]] = None

    def make_hook(name: str, mod: nn.Module):
        def hook(_mod, inp, out):
            nonlocal macs_total, peak_act_elems, peak_in_act_elems, cum_act_rw_elems, core_hw
            if isinstance(out, torch.Tensor):
                out_elems = out.numel()
                peak_act_elems = max(peak_act_elems, out_elems)
                in_t = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None
                in_elems = in_t.numel() if in_t is not None else 0
                peak_in_act_elems = max(peak_in_act_elems, in_elems)
                if isinstance(mod, nn.Conv2d):
                    b, oc, oh, ow = out.shape
                    if core_hw is None:
                        core_hw = (int(oh), int(ow))
                    ic = mod.in_channels // mod.groups
                    kh, kw = mod.kernel_size
                    layer_macs = int(b * oc * oh * ow * ic * kh * kw)
                    macs_total += layer_macs
                    cum_act_rw_elems += in_elems + out_elems
                    conv_layers.append({
                        "name": name,
                        "in_ch": mod.in_channels,
                        "out_ch": oc,
                        "out_hw": [oh, ow],
                        "act_mb_int8": round(out_elems / (1024 ** 2), 3),
                        "in_act_mb_int8": round(in_elems / (1024 ** 2), 3),
                    })
        return hook

    for name, mod in m.named_modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(make_hook(name, mod)))

    x_s2d = torch.zeros(1, 12, 360, 640, dtype=torch.float32)
    with torch.no_grad():
        _ = m(x_s2d)

    for h in hooks:
        h.remove()

    oh_core, ow_core = core_hw if core_hw is not None else (360, 640)
    f_elems = m.channels * oh_core * ow_core
    elem_rw_elems = 0
    if m.enhancement == "se_channel_gate":
        # F.adaptive_avg_pool2d(f, 1): read f [1,C,H,W] + write w [1,C,1,1]
        # Elementwise Mul (f * w): read f [1,C,H,W] + read w [1,C,1,1] + write f_out [1,C,H,W]
        elem_rw_elems = (f_elems + m.channels) + (f_elems + m.channels + f_elems)
    elif m.enhancement == "hardsigmoid_spatial_3x3_1ch":
        # Elementwise Mul (f * mask): read f [1,C,H,W] + read mask [1,1,H,W] + write f_out [1,C,H,W]
        elem_rw_elems = f_elems + (oh_core * ow_core) + f_elems
    elif m.enhancement == "hardsigmoid_spatial_1x1_c":
        # Elementwise Mul (f * mask): read f [1,C,H,W] + read mask [1,C,H,W] + write f_out [1,C,H,W]
        elem_rw_elems = f_elems + f_elems + f_elems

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

    # Local spatial receptive field on [360, 640] S2D core (r_down = 2 -> rf_720p_px = rf_core_px * 2)
    rf_core = 1 + 2  # stem 3x3
    num_body = m.num_layers
    if m.enhancement in ("dilated2", "conv5x5"):
        rf_core += 2 * max(0, num_body - 1) + 4
    else:
        rf_core += 2 * num_body
    if m.enhancement == "hardsigmoid_spatial_3x3_1ch":
        rf_core += 2
    rf_core += 2  # head 3x3

    gmacs = macs_total / 1e9
    conv_dram_rw_mb = round(cum_act_rw_elems / (1024 ** 2), 2)
    elem_dram_rw_mb = round(elem_rw_elems / (1024 ** 2), 2)
    total_dram_rw_mb = round((cum_act_rw_elems + elem_rw_elems) / (1024 ** 2), 2)
    return {
        "params": int(total_params),
        "params_k": round(total_params / 1e3, 2),
        "gmacs": round(gmacs, 3),
        "rf_core_px": int(rf_core),
        "rf_720p_px": int(rf_core * 2),
        "peak_act_mb_int8": round(max(peak_act_elems, peak_in_act_elems) / (1024 ** 2), 3),
        "untiled_dram_rw_mb_int8": conv_dram_rw_mb,
        "elementwise_dram_rw_mb_int8": elem_dram_rw_mb,
        "total_untiled_dram_rw_mb_int8": total_dram_rw_mb,
        "tile_8x8_pingpong_kb_int8": tile_l2_kb,
        "fits_single_512kb_memtile": fits_memtile_l2,
    }


def prepare_calib_subset(calib_manifest: Path, out_path: Path, max_calib: int) -> Path:
    raw_cal = json.loads(calib_manifest.read_text())
    items = raw_cal.get("items", [])
    if max_calib > 0 and len(items) > max_calib:
        idxs = np.linspace(0, len(items) - 1, max_calib, dtype=int)
        sub_cal = dict(raw_cal)
        sub_cal["items"] = [items[int(i)] for i in idxs]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sub_cal, indent=2) + "\n")
        return out_path
    return calib_manifest


def get_candidate_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        # Shape Sweep + Canonical References
        {
            "name": "s2d_c32b4",
            "group": "shape_sweep",
            "tier_target": "Perf_Ref",
            "kwargs": {"channels": 32, "num_layers": 4, "enhancement": "none"},
        },
        {
            "name": "s2d_c64b1",
            "group": "shape_sweep",
            "tier_target": "Perf",
            "kwargs": {"channels": 64, "num_layers": 1, "enhancement": "none"},
        },
        {
            "name": "s2d_c32b5",
            "group": "shape_sweep",
            "tier_target": "Perf",
            "kwargs": {"channels": 32, "num_layers": 5, "enhancement": "none"},
        },
        {
            "name": "s2d_c32b6",
            "group": "shape_sweep",
            "tier_target": "Perf",
            "kwargs": {"channels": 32, "num_layers": 6, "enhancement": "none"},
        },
        {
            "name": "s2d_c64b2",
            "group": "shape_sweep",
            "tier_target": "Balanced_Ref",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "none"},
        },
        {
            "name": "s2d_c64b3",
            "group": "shape_sweep",
            "tier_target": "Balanced_Quality",
            "kwargs": {"channels": 64, "num_layers": 3, "enhancement": "none"},
        },
        {
            "name": "s2d_c64b4",
            "group": "shape_sweep",
            "tier_target": "Quality_Ref_XAX60",
            "kwargs": {"channels": 64, "num_layers": 4, "enhancement": "none"},
        },
        {
            "name": "s2d_c96b1",
            "group": "shape_sweep",
            "tier_target": "Quality_WideShallow",
            "kwargs": {"channels": 96, "num_layers": 1, "enhancement": "none"},
        },
        {
            "name": "s2d_c96b2",
            "group": "shape_sweep",
            "tier_target": "Quality_WideShallow",
            "kwargs": {"channels": 96, "num_layers": 2, "enhancement": "none"},
        },
        # 1-Subgraph Enhancements on C=64, B=2
        {
            "name": "c64b2_se_aligned32",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "se_channel_gate", "se_mid": 32},
        },
        {
            "name": "c64b2_se_div4_16ch",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement_Control16ch",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "se_channel_gate", "se_mid": 16},
        },
        {
            "name": "c64b2_dilated2",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "dilated2"},
        },
        {
            "name": "c64b2_conv5x5",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "conv5x5"},
        },
        {
            "name": "c64b2_hs_spatial_3x3_1ch",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "hardsigmoid_spatial_3x3_1ch"},
        },
        {
            "name": "c64b2_hs_spatial_1x1_c",
            "group": "enhancement_c64b2",
            "tier_target": "Enhancement_Fallback1x1",
            "kwargs": {"channels": 64, "num_layers": 2, "enhancement": "hardsigmoid_spatial_1x1_c"},
        },
        # 1-Subgraph Enhancements on C=64, B=3
        {
            "name": "c64b3_se_aligned32",
            "group": "enhancement_c64b3",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 3, "enhancement": "se_channel_gate", "se_mid": 32},
        },
        {
            "name": "c64b3_dilated2",
            "group": "enhancement_c64b3",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 3, "enhancement": "dilated2"},
        },
        {
            "name": "c64b3_conv5x5",
            "group": "enhancement_c64b3",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 3, "enhancement": "conv5x5"},
        },
        {
            "name": "c64b3_hs_spatial_3x3_1ch",
            "group": "enhancement_c64b3",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 3, "enhancement": "hardsigmoid_spatial_3x3_1ch"},
        },
        # 1-Subgraph Enhancements on C=64, B=1
        {
            "name": "c64b1_se_aligned32",
            "group": "enhancement_c64b1",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 1, "enhancement": "se_channel_gate", "se_mid": 32},
        },
        {
            "name": "c64b1_dilated2",
            "group": "enhancement_c64b1",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 1, "enhancement": "dilated2"},
        },
        {
            "name": "c64b1_conv5x5",
            "group": "enhancement_c64b1",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 1, "enhancement": "conv5x5"},
        },
        {
            "name": "c64b1_hs_spatial_3x3_1ch",
            "group": "enhancement_c64b1",
            "tier_target": "Enhancement",
            "kwargs": {"channels": 64, "num_layers": 1, "enhancement": "hardsigmoid_spatial_3x3_1ch"},
        },
    ]
    return specs


def export_quantize_verify_probe(
    spec: Dict[str, Any],
    probe_dir: Path,
    calib_manifest_sub: Path,
    x_cal: torch.Tensor,
    seed: int,
) -> Dict[str, Any]:
    name = spec["name"]
    kw = dict(spec["kwargs"])
    probe_mod = S2DEnhancedProbe(
        channels=kw["channels"],
        num_layers=kw["num_layers"],
        enhancement=kw.get("enhancement", "none"),
        se_mid=kw.get("se_mid"),
        use_asym=True,
        residual_limit=0.25,
        base_mode="catmull_rom_5tap",
    ).eval()

    raw_q999 = init_nondegenerate_gaussian_and_calibrate_head(
        probe_mod, x_cal, seed=seed, target_absmax=0.22
    )
    comp = profile_s2d_probe(probe_mod)

    fp32_dir = probe_dir / "fp32"
    xint8_dir = probe_dir / "xint8"
    u8io_dir = probe_dir / "u8io"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    xint8_dir.mkdir(parents=True, exist_ok=True)
    u8io_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = fp32_dir / f"{name}_fp32.onnx"
    xint8_path = xint8_dir / f"{name}_xint8.onnx"
    u8io_path = u8io_dir / f"{name}_nhwc_u8io.onnx"

    _export_and_verify(probe_mod, x_cal, fp32_path, "s2d_input", "packed_residual", opset=17)
    quantize_and_verify(
        fp32_onnx=fp32_path,
        out_onnx=xint8_path,
        scale_key="720p",
        manifest_dir=REPO_ROOT / "datasets/manifests",
        golden_npz=None,
        calib_manifest=calib_manifest_sub,
        no_cle=True,
    )
    topo_sort_onnx(xint8_path)
    meta = strip_outer_qdq(xint8_path, u8io_path, nhwc=True)

    io_json_path = u8io_path.with_suffix(".io_quant.json")
    assert io_json_path.exists(), f"Missing {io_json_path}"

    out_q = meta.get("output_quant", {})
    in_q = meta.get("input_quant", {})
    assert abs(float(out_q.get("scale", 0.0)) - (2.0 ** -9)) < 1e-9, (
        f"{name}: output_quant.scale={out_q.get('scale')} != 2^-9"
    )
    assert int(out_q.get("zero_point", -1)) == 128, f"{name}: output zp={out_q.get('zero_point')} != 128"
    assert out_q.get("vaip_neg_clip_stripped") is True, f"{name}: vaip_neg_clip_stripped != True"

    om = onnx.load(str(u8io_path))
    onnx.checker.check_model(om)
    in_shape = [d.dim_value for d in om.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in om.graph.output[0].type.tensor_type.shape.dim]
    assert in_shape == [1, 360, 640, 12], f"{name}: bad NHWC in_shape={in_shape}"
    assert out_shape == [1, 360, 640, 27], f"{name}: bad NHWC out_shape={out_shape}"
    assert om.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert om.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8

    clip_nodes = [n for n in om.graph.node if n.op_type == "Clip"]
    assert len(clip_nodes) == 0, f"{name}: unexpected Clip nodes: {len(clip_nodes)}"

    used_inputs = {inp for n in om.graph.node for inp in n.input} | {o.name for o in om.graph.output}
    unused_inits = [init.name for init in om.graph.initializer if init.name not in used_inputs]
    assert len(unused_inits) == 0, f"{name}: unused initializers={len(unused_inits)}"

    sess = ort.InferenceSession(str(u8io_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed + 99)
    dummy_u8 = rng.integers(0, 256, size=(1, 360, 640, 12), dtype=np.uint8)
    ort_out = sess.run(None, {sess.get_inputs()[0].name: dummy_u8})[0]
    ort_std = float(ort_out.astype(np.float32).std())
    assert ort_std > 5.0, f"{name}: degenerate ORT CPU output std={ort_std:.3f}"

    size_kb = round(u8io_path.stat().st_size / 1024.0, 2)
    assert size_kb < 1024.0, f"{name}: probe size {size_kb} KB exceeds 1024 KB limit"

    ops_present = sorted({n.op_type for n in om.graph.node})
    cfg = {
        "channels": kw["channels"],
        "num_layers": kw["num_layers"],
        "use_asym": True,
        "enhancement": kw.get("enhancement", "none"),
        "residual_limit": 0.25,
        "base_mode": "catmull_rom_5tap",
    }
    if "se_mid" in kw:
        cfg["se_mid"] = kw["se_mid"]

    return {
        "name": name,
        "group": spec["group"],
        "tier_target": spec["tier_target"],
        "config": cfg,
        **comp,
        "size_kb": size_kb,
        "raw_head_q999_pre_cal": round(raw_q999, 5),
        "ort_cpu_out_std": round(ort_std, 2),
        "onnx_ops": ops_present,
        "clip_count": len(clip_nodes),
        "unused_initializers": len(unused_inits),
        "input_quant": in_q,
        "output_quant": out_q,
        "u8io_onnx": str(u8io_path),
        "io_quant_json": str(io_json_path),
        "u8io_filename": u8io_path.name,
        "io_quant_filename": io_json_path.name,
    }


REMOTE_PREFLIGHT_AND_SCREEN = r'''
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "Linux-Auto-SR"
BIN_DIR = ROOT / "bin"
TMP_HIL = ROOT / "tmp_hil"
MODELS_DIR = TMP_HIL / "models"
VAIP_CACHE = TMP_HIL / "vaip_cache"
RESULTS_DIR = ROOT / "results"
TEST_PPM = ROOT / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
SHADER_DIR = ROOT / "repo/deployment/gamescope/shaders"


def read_text(p):
    try:
        return Path(p).read_text().strip()
    except Exception:
        return ""


def daemon_env():
    env = os.environ.copy()
    env["AUTOSR_ROOT"] = str(ROOT)
    env["XILINX_XRT"] = f"{ROOT}/native_sdk/xrt"
    env["AUTOSR_VAIP_CONFIG"] = f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
    env["LD_LIBRARY_PATH"] = (
        f"{ROOT}/native_sdk/ryzenai/deployment/lib:"
        f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:"
        f"{ROOT}/native_sdk/xrt/lib:"
        f"{ROOT}/native_sdk/deps_lib"
    )
    return env


def check_npu_power_mode():
    env = daemon_env()
    p = subprocess.run(
        [f"{ROOT}/native_sdk/xrt/bin/unwrapped/xrt-smi", "examine", "--report", "all"],
        env=env,
        capture_output=True,
        text=True,
    )
    m = re.search(r"Power Mode\s*:\s*(\S+)", p.stdout)
    return m.group(1) if m else "unknown"


def assert_hygiene(stage: str):
    pod = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True)
    if pod.stdout.strip():
        raise RuntimeError(f"[{stage}] podman ps -q is NOT empty: {pod.stdout.strip()}")
    dpm = read_text("/sys/class/drm/card1/device/power_dpm_force_performance_level")
    if dpm != "auto":
        raise RuntimeError(f"[{stage}] GPU DPM is {dpm!r}, expected 'auto'")
    npu_mode = check_npu_power_mode()
    if npu_mode != "default":
        raise RuntimeError(f"[{stage}] NPU Power Mode is {npu_mode!r}, expected 'default'")
    return {"podman_empty": True, "gpu_dpm": dpm, "npu_power_mode": npu_mode}


def parse_ort_profiles():
    files = sorted(glob.glob(str(RESULTS_DIR / "ort_profile*.json")))
    dpu_subgraphs = set()
    cpu_ops = []
    for fpath in files:
        try:
            events = json.loads(Path(fpath).read_text())
        except Exception:
            continue
        for ev in events:
            if not isinstance(ev, dict) or ev.get("cat") != "Node":
                continue
            args = ev.get("args", {})
            prov = args.get("provider", "")
            op = args.get("op_name", "")
            name = ev.get("name", "")
            if prov == "VitisAIExecutionProvider":
                dpu_subgraphs.add(name)
            elif prov == "CPUExecutionProvider":
                cpu_ops.append((op, name))
    for fpath in files:
        try:
            os.unlink(fpath)
        except OSError:
            pass
    return len(dpu_subgraphs), sorted(dpu_subgraphs), len(cpu_ops), [f"{op}:{nm}" for op, nm in cpu_ops[:12]]


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def parse_trace_jitter(path: Path):
    if not path.exists():
        return 0.0
    dts = []
    for line in path.read_text().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 2:
            fid = int(parts[0])
            dt = float(parts[1])
            if fid > 1 and 0.0 < dt < 2000.0:
                dts.append(dt)
    dts.sort()
    if len(dts) < 3:
        return 0.0
    return round(max(0.0, percentile(dts, 0.99) - percentile(dts, 0.50)), 3)


def run_pass2_sweep(item, mpath, sock_p, tel_p, trace_p, live_cfg_p, dlog_p, denv, target_fps, n_frames):
    for f in (sock_p, tel_p, trace_p):
        try:
            os.unlink(f)
        except FileNotFoundError:
            pass

    with open(dlog_p, "w+") as dlog_f:
        dproc = subprocess.Popen(
            [str(BIN_DIR / "autosr_dmabuf_daemon.bin"), "--model", str(mpath), "--cache-dir", str(VAIP_CACHE), "--sock", str(sock_p)],
            stdout=dlog_f, stderr=subprocess.STDOUT, env=denv,
        )
        try:
            for _ in range(150):
                if sock_p.exists():
                    break
                if dproc.poll() is not None:
                    dlog_f.flush()
                    raise RuntimeError(f"Daemon exited early for {item['name']}:\n" + dlog_p.read_text())
                time.sleep(0.1)
            if not sock_p.exists():
                raise RuntimeError(f"Timed out waiting for daemon socket for {item['name']}")

            env_gs = os.environ.copy()
            env_gs["ENABLE_GAMESCOPE_WSI"] = "1"
            env_gs["LINUX_AUTOSR_RENDER_RES"] = "1280x720"
            env_gs["LINUX_AUTOSR_SHADER_DIR"] = str(SHADER_DIR)
            env_gs["LINUX_AUTOSR_SOCK"] = str(sock_p)
            env_gs["LINUX_AUTOSR_LIVE_CFG"] = str(live_cfg_p)
            env_gs["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel_p)
            env_gs["LINUX_AUTOSR_FRAME_TRACE_PATH"] = str(trace_p)
            env_gs["LINUX_AUTOSR_SYNC"] = "0"
            env_gs["LINUX_AUTOSR_ENABLE"] = "1"
            env_gs.pop("LINUX_AUTOSR_DISABLE", None)

            cmd = [
                "/usr/bin/gamescope", "--backend", "headless",
                "-w", "1920", "-h", "1080", "-W", "1920", "-H", "1080", "-r", "120",
                "--",
                "env",
                "ENABLE_GAMESCOPE_WSI=1",
                "LINUX_AUTOSR_RENDER_RES=1280x720",
                f"LINUX_AUTOSR_SHADER_DIR={SHADER_DIR}",
                f"LINUX_AUTOSR_SOCK={sock_p}",
                f"LINUX_AUTOSR_LIVE_CFG={live_cfg_p}",
                f"LINUX_AUTOSR_TELEMETRY_PATH={tel_p}",
                f"LINUX_AUTOSR_FRAME_TRACE_PATH={trace_p}",
                "LINUX_AUTOSR_SYNC=0",
                "LINUX_AUTOSR_ENABLE=1",
                str(BIN_DIR / "vk_swapchain_test_app"),
                "--pipelined", "--win-720p", "--rgb10a2", "--srgb",
                "--target-fps", str(target_fps), "--present-mode", "fifo",
                str(TEST_PPM), str(n_frames),
            ]
            aproc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env_gs)
            busies = []
            t0 = time.time()
            while aproc.poll() is None:
                if time.time() - t0 > 35.0:
                    aproc.kill()
                    raise RuntimeError(f"Gamescope timeout on {item['name']} @ {target_fps}Hz")
                v = read_text("/sys/class/drm/card1/device/gpu_busy_percent")
                if v.isdigit():
                    busies.append(int(v))
                time.sleep(0.1)
            app_out, _ = aproc.communicate()
            for _ in range(20):
                dlog_f.flush()
                if "Client detached after" in dlog_p.read_text():
                    break
                time.sleep(0.1)
        finally:
            dproc.terminate()
            try:
                dproc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                dproc.kill()

    dtxt = dlog_p.read_text()
    dm = re.findall(r"Client detached after (\d+) frames \(avg ([0-9.]+) ms/frame, p50=([0-9.]+), p95=([0-9.]+), p99=([0-9.]+) ms\)", dtxt)
    am = re.search(r"\[APP\] Summary: frames=(\d+) elapsed_s=([0-9.]+) avg_fps=([0-9.]+)", app_out)
    lm = re.search(r"NPU_frames=(\d+)", app_out)
    npu_frames = int(lm.group(1)) if lm else 0
    c_mean = float(dm[-1][1]) if dm else 0.0
    c_p50 = float(dm[-1][2]) if dm else 0.0
    c_p95 = float(dm[-1][3]) if dm else 0.0
    c_p99 = float(dm[-1][4]) if dm else 0.0
    c_fps = round(float(am.group(3)), 2) if am else 0.0
    jitter = parse_trace_jitter(trace_p)
    if c_mean <= 0.0 or npu_frames == 0:
        raise RuntimeError(f"Pass 2 ({target_fps}Hz) did not engage NPU for {item['name']}:\n{dtxt}\n{app_out[-400:]}")
    out = {
        "npu_mean_ms": round(c_mean, 3),
        "npu_p50_ms": round(c_p50, 3),
        "npu_p95_ms": round(c_p95, 3),
        "npu_p99_ms": round(c_p99, 3),
        "app_fps": c_fps,
        "npu_frames": npu_frames,
        "p99_jitter_ms": jitter,
        "gpu_busy_mean": round(statistics.mean(busies), 1) if busies else 0.0,
    }
    if target_fps == 60:
        out["duty_60hz_pct"] = round(c_mean / 16.6667 * 100.0, 1)
    return out


def main():
    manifest = json.loads(sys.argv[1])

    pg = subprocess.run(
        ["pgrep", "-af", "npu_ort_engine|autosr_unified_live|autosr-unified-live|gpu_stress_vulkan|stress-ng|gamescope"],
        capture_output=True,
        text=True,
    )
    if pg.stdout.strip():
        raise RuntimeError(f"Competing job already active on XAX:\n{pg.stdout.strip()}")

    VAIP_CACHE.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
        os.unlink(f)

    was_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
    if was_active:
        subprocess.run(["systemctl", "--user", "stop", "linux-autosr-daemon.service"], check=False)
        time.sleep(0.5)

    pre_hygiene = assert_hygiene("pre_hil")
    denv = daemon_env()
    results = []
    gpu_proc = None
    cpu_proc = None

    copy_keys = (
        "name", "group", "tier_target", "config", "params", "params_k", "gmacs",
        "rf_core_px", "rf_720p_px", "peak_act_mb_int8", "untiled_dram_rw_mb_int8",
        "elementwise_dram_rw_mb_int8", "total_untiled_dram_rw_mb_int8",
        "tile_8x8_pingpong_kb_int8", "fits_single_512kb_memtile", "size_kb",
        "raw_head_q999_pre_cal", "ort_cpu_out_std", "onnx_ops", "clip_count",
        "unused_initializers", "input_quant", "output_quant", "u8io_filename",
    )

    try:
        # Pass 1: Idle bench + AUTOSR_ORT_PROFILE=1 subgraph & CPU-fallback gate
        for item in manifest:
            mpath = MODELS_DIR / item["u8io_filename"]
            out_json = TMP_HIL / f"{item['name']}_idle.json"
            env_p1 = denv.copy()
            env_p1["AUTOSR_ORT_PROFILE"] = "1"
            p = subprocess.run(
                [str(BIN_DIR / "npu_ort_engine.bin"), "bench", str(mpath), str(VAIP_CACHE), str(out_json), "60"],
                env=env_p1,
                capture_output=True,
                text=True,
            )
            dpu_cnt, dpu_names, cpu_cnt, cpu_sample = parse_ort_profiles()
            base_row = {k: item[k] for k in copy_keys}
            if p.returncode != 0:
                row = {
                    **base_row,
                    "dpu_subgraph_count": dpu_cnt,
                    "dpu_subgraphs": dpu_names,
                    "cpu_fallback_ops": cpu_cnt,
                    "cpu_fallback_sample": cpu_sample,
                    "gate_passed": False,
                    "error": (p.stderr or p.stdout)[-400:],
                }
                results.append(row)
                sys.stderr.write(f"  [Pass1 FAIL] {item['name']} rc={p.returncode}\n")
                sys.stderr.flush()
                continue

            idle_data = json.loads(out_json.read_text())
            gate_ok = (dpu_cnt == 1 and cpu_cnt == 0 and bool(idle_data.get("vitisai_ep_active")))
            row = {
                **base_row,
                "dpu_subgraph_count": dpu_cnt,
                "dpu_subgraphs": dpu_names,
                "cpu_fallback_ops": cpu_cnt,
                "cpu_fallback_sample": cpu_sample,
                "gate_passed": gate_ok,
                "idle_mean_ms": round(float(idle_data["mean_ms"]), 3),
                "idle_p50_ms": round(float(idle_data["p50_ms"]), 3),
                "idle_p95_ms": round(float(idle_data["p95_ms"]), 3),
                "idle_p99_ms": round(float(idle_data["p99_ms"]), 3),
            }
            results.append(row)
            sys.stderr.write(
                f"  [Pass1] {item['name']:28s} | dpu_sg={dpu_cnt} cpu_ops={cpu_cnt} gate={gate_ok} | "
                f"idle_mean={row['idle_mean_ms']:6.2f}ms\n"
            )
            sys.stderr.flush()

        # Pass 2: Shared F8 Concurrent Stress (60Hz 180f + 120Hz 240f) for Pass-1 gated models
        gated = [(row, item) for row, item in zip(results, manifest) if row.get("gate_passed")]
        if gated:
            env_g = os.environ.copy()
            env_g["LINUX_AUTOSR_DISABLE"] = "1"
            gpu_proc = subprocess.Popen(
                [str(BIN_DIR / "gpu_stress_vulkan"), "--iters", "32", "--batch", "2", "--duty-sleep-us", "1500", "--duration", "600.0", "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_g,
            )
            cpu_proc = subprocess.Popen(
                ["/usr/bin/stress-ng", "--cpu", "12", "--cpu-method", "matrixprod", "--vm", "2", "--vm-bytes", "256M", "--timeout", "600s", "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            time.sleep(1.0)

            sock_p = TMP_HIL / "hil.sock"
            tel_p = TMP_HIL / "tel.json"
            trace_p = TMP_HIL / "trace.csv"
            live_cfg_p = TMP_HIL / "live.cfg"
            dlog_p = TMP_HIL / "daemon.log"
            live_cfg_p.write_text(
                "enabled=1\n"
                "res_gain=1.000\n"
                "sharpness=0.000\n"
                "pacing_mode=auto\n"
                "show_overlay=0\n"
                "capture_id=0\n"
            )

            for row, item in gated:
                if not (gpu_proc.poll() is None and cpu_proc.poll() is None):
                    raise RuntimeError(
                        f"Pass-2 background stressors exited before {item['name']} "
                        f"(gpu_rc={gpu_proc.poll()}, cpu_rc={cpu_proc.poll()})"
                    )
                mpath = MODELS_DIR / item["u8io_filename"]
                f8_60 = run_pass2_sweep(item, mpath, sock_p, tel_p, trace_p, live_cfg_p, dlog_p, denv, 60, 180)
                if not (gpu_proc.poll() is None and cpu_proc.poll() is None):
                    raise RuntimeError(
                        f"Pass-2 background stressors exited mid-candidate before 120Hz for {item['name']} "
                        f"(gpu_rc={gpu_proc.poll()}, cpu_rc={cpu_proc.poll()})"
                    )
                f8_120 = run_pass2_sweep(item, mpath, sock_p, tel_p, trace_p, live_cfg_p, dlog_p, denv, 120, 240)
                if not (gpu_proc.poll() is None and cpu_proc.poll() is None):
                    raise RuntimeError(
                        f"Pass-2 background stressors exited during 120Hz for {item['name']} "
                        f"(gpu_rc={gpu_proc.poll()}, cpu_rc={cpu_proc.poll()})"
                    )
                row["f8_60hz"] = f8_60
                row["f8_120hz"] = f8_120
                row["params_per_ms"] = round(row["params_k"] / f8_60["npu_mean_ms"], 2) if f8_60["npu_mean_ms"] > 0 else 0.0
                sys.stderr.write(
                    f"  [Pass2] {item['name']:28s} | 60Hz={f8_60['npu_mean_ms']:5.2f}ms ({f8_60['duty_60hz_pct']:4.1f}% fps={f8_60['app_fps']:5.1f}) | "
                    f"120Hz={f8_120['npu_mean_ms']:5.2f}ms (fps={f8_120['app_fps']:5.1f})\n"
                )
                sys.stderr.flush()
    finally:
        for p in (gpu_proc, cpu_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        subprocess.run(["pkill", "-f", "gpu_stress_vulkan|stress-ng|vk_swapchain_test_app"], check=False)
        for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
            try:
                os.unlink(f)
            except OSError:
                pass
        if was_active:
            subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)

    print(json.dumps({"pre_hygiene": pre_hygiene, "was_active": was_active, "rows": results}, indent=2))


main()
'''


REMOTE_UNIFIED_SMOKE = r'''
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "Linux-Auto-SR"
TMP_HIL = ROOT / "tmp_hil"
MODELS_DIR = TMP_HIL / "models"
VAIP_CACHE = TMP_HIL / "vaip_cache"
SHADER_DIR = ROOT / "repo/deployment/gamescope/shaders"
TEST_PPM = ROOT / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"

model_filename = sys.argv[1]
mpath = MODELS_DIR / model_filename
out_json = TMP_HIL / f"{Path(model_filename).stem}_unified.json"

was_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
if was_active:
    subprocess.run(["systemctl", "--user", "stop", "linux-autosr-daemon.service"], check=False)

try:
    p = subprocess.run(
        [
            str(ROOT / "bin/autosr-unified-live"),
            "--model", str(mpath),
            "--pre-spv", str(SHADER_DIR / "cs_autosr_pre_s2d_u8.comp.spv"),
            "--comp-spv", str(SHADER_DIR / "cs_autosr_composite_u8_d2s.comp.spv"),
            "--in-ppm", str(TEST_PPM),
            "--warmup", "10",
            "--iters", "60",
            "--cache-dir", str(VAIP_CACHE),
            "--out-json", str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"autosr-unified-live failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")
    data = json.loads(out_json.read_text())
    verify_lines = [ln.strip() for ln in p.stdout.splitlines() if "[VERIFY" in ln or "[QUANT]" in ln]
    m_non128 = re.search(r"non128=(\d+)", p.stdout)
    data["verify_lines"] = verify_lines
    data["verify_non128"] = int(m_non128.group(1)) if m_non128 else -1
    print(json.dumps(data, indent=2))
finally:
    if was_active:
        subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)
'''


def ssh_run(host: str, cmd: str, stdin_text: Optional[str] = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, cmd],
        input=stdin_text,
        text=True,
        capture_output=True,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if check and proc.returncode != 0:
        raise RuntimeError(f"SSH command failed (rc={proc.returncode}): {cmd}\n{proc.stdout}\n{proc.stderr}")
    return proc


def snapshot_remote_vaip_cache(host: str) -> List[str]:
    p = ssh_run(host, "ls -1 ~/Linux-Auto-SR/runtime/vaip_cache 2>/dev/null || true")
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def cleanup_remote_xax(host: str, orig_vaip_entries: Optional[List[str]] = None) -> Dict[str, Any]:
    cleanup_py = r'''
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path.home() / "Linux-Auto-SR"
orig_entries = set(json.loads(sys.argv[1]))

subprocess.run(["pkill", "-f", "gpu_stress_vulkan|stress-ng|vk_swapchain_test_app"], check=False)
shutil.rmtree(ROOT / "tmp_hil", ignore_errors=True)
for pat in (
    str(ROOT / "results/ort_profile*.json"),
    "/tmp/f8_*",
    "/tmp/autosr_f8_stress.sock",
):
    for f in glob.glob(pat):
        try:
            os.unlink(f)
        except OSError:
            pass

vaip_dir = ROOT / "runtime/vaip_cache"
pruned = []
if orig_entries is not None and vaip_dir.exists():
    for entry in vaip_dir.iterdir():
        if entry.name not in orig_entries:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            pruned.append(entry.name)

subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)
time.sleep(1.5)
daemon_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
pod = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True).stdout.strip()
dpm = Path("/sys/class/drm/card1/device/power_dpm_force_performance_level").read_text().strip()

env = os.environ.copy()
env["XILINX_XRT"] = f"{ROOT}/native_sdk/xrt"
env["LD_LIBRARY_PATH"] = f"{ROOT}/native_sdk/xrt/lib:{ROOT}/native_sdk/deps_lib"
xrt = subprocess.run(
    [f"{ROOT}/native_sdk/xrt/bin/unwrapped/xrt-smi", "examine", "--report", "all"],
    env=env, capture_output=True, text=True,
)
m = re.search(r"Power Mode\s*:\s*(\S+)", xrt.stdout)
npu_mode = m.group(1) if m else "unknown"

print(json.dumps({
    "daemon_active": daemon_active,
    "podman_empty": (pod == ""),
    "gpu_dpm": dpm,
    "npu_power_mode": npu_mode,
    "pruned_runtime_vaip_entries": pruned,
}, indent=2))
'''
    p = ssh_run(
        host,
        f"python3 - {shlex.quote(json.dumps(orig_vaip_entries or []))}",
        stdin_text=cleanup_py,
        check=True,
    )
    return json.loads(p.stdout)


def upload_and_screen_on_xax(host: str, exported_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    ssh_run(host, "mkdir -p ~/Linux-Auto-SR/tmp_hil/models ~/Linux-Auto-SR/tmp_hil/vaip_cache")
    sync_files: List[str] = []
    for item in exported_items:
        sync_files.append(item["u8io_onnx"])
        sync_files.append(item["io_quant_json"])
    subprocess.run(
        ["rsync", "-az", *sync_files, f"{host}:~/Linux-Auto-SR/tmp_hil/models/"],
        check=True,
    )
    proc = ssh_run(
        host,
        f"python3 - {shlex.quote(json.dumps(exported_items))}",
        stdin_text=REMOTE_PREFLIGHT_AND_SCREEN,
        check=True,
    )
    return json.loads(proc.stdout)


def _extract_full_f8_summary(f8_data: Dict[str, Any]) -> Dict[str, Any]:
    cases = f8_data.get("cases", [])
    by_target = {
        (c.get("target_fps"), c.get("present_mode_req")): c
        for c in cases
        if c.get("autosr_on") is True
    }
    c60 = by_target.get((60, "fifo"), {})
    c120 = by_target.get((120, "fifo"), {})
    cmail = by_target.get((0, "mailbox"), {})
    npu60 = float(c60.get("daemon_npu", {}).get("npu_mean_ms", 0.0))
    return {
        "full_f8_60hz_npu_mean_ms": round(npu60, 3),
        "full_f8_60hz_npu_p99_ms": round(float(c60.get("daemon_npu", {}).get("npu_p99_ms", 0.0)), 3),
        "full_f8_60hz_app_fps": round(float(c60.get("app_fps", 0.0)), 2),
        "full_f8_60hz_duty_pct": round(npu60 / 16.6667 * 100.0, 1) if npu60 > 0.0 else 0.0,
        "full_f8_120hz_npu_mean_ms": round(float(c120.get("daemon_npu", {}).get("npu_mean_ms", 0.0)), 3),
        "full_f8_120hz_app_fps": round(float(c120.get("app_fps", 0.0)), 2),
        "full_f8_mailbox_fps": round(float(cmail.get("app_fps", 0.0)), 2),
    }


def select_pass3_finalists(rows: List[Dict[str, Any]], verify_top_k: int, full_f8_all: bool) -> List[Dict[str, Any]]:
    gated = [r for r in rows if r.get("gate_passed") and r.get("f8_60hz", {}).get("npu_mean_ms", 0.0) > 0.0]
    if full_f8_all:
        return gated

    by_name = {r["name"]: r for r in gated}
    priority_shapes = [
        "s2d_c32b4", "s2d_c64b1", "s2d_c32b5", "s2d_c32b6",
        "s2d_c64b2", "s2d_c64b3", "s2d_c64b4", "s2d_c96b1", "s2d_c96b2",
    ]
    chosen: List[Dict[str, Any]] = []
    seen = set()

    for nm in priority_shapes:
        if nm in by_name and len(chosen) < verify_top_k:
            chosen.append(by_name[nm])
            seen.add(nm)

    # Next prioritize top 25W-eligible enhancements across C64B1/C64B2/C64B3
    enh_pool = [
        r for r in gated
        if r["name"] not in seen and r["group"].startswith("enhancement_")
    ]
    enh_priority_rank = {
        "conv5x5": 4,
        "dilated2": 3,
        "se_channel_gate": 2,
        "hardsigmoid_spatial_3x3_1ch": 1,
    }
    enh_pool.sort(
        key=lambda r: (
            r["f8_60hz"]["npu_mean_ms"] <= 11.8 and r["f8_60hz"]["app_fps"] >= 59.0,
            enh_priority_rank.get(r["config"]["enhancement"], 0),
            r["config"].get("se_mid", 32) == 32,
            -r["f8_60hz"]["npu_mean_ms"],
            r["params_k"],
        ),
        reverse=True,
    )
    for r in enh_pool:
        if len(chosen) >= verify_top_k:
            break
        chosen.append(r)
        seen.add(r["name"])

    # Fill any remaining slots with remaining gated candidates
    rem = [r for r in gated if r["name"] not in seen]
    rem.sort(key=lambda r: (r["f8_60hz"]["npu_mean_ms"] <= 11.8, -r["f8_60hz"]["npu_mean_ms"]), reverse=True)
    for r in rem:
        if len(chosen) >= verify_top_k:
            break
        chosen.append(r)
        seen.add(r["name"])

    return chosen


def _tier_provenance(r: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not r:
        return None
    flags = r.get("tdp_25w_flags", {})
    return {
        "name": r["name"],
        "effective_60hz_ms": r.get("effective_60hz_ms"),
        "effective_60hz_source": r.get("effective_60hz_source"),
        "full_f8_verified": bool(r.get("full_f8_verified")),
        "duty_60hz_pct": r.get("effective_60hz_duty_pct"),
        "params_k": r.get("params_k"),
        "gmacs": r.get("gmacs"),
        "untiled_dram_rw_mb_int8": r.get("untiled_dram_rw_mb_int8"),
        "elementwise_dram_rw_mb_int8": r.get("elementwise_dram_rw_mb_int8"),
        "total_untiled_dram_rw_mb_int8": r.get("total_untiled_dram_rw_mb_int8"),
        "within_strict_11_0ms": bool(flags.get("within_strict_11_0ms")),
        "within_11_8ms_ceiling": bool(flags.get("within_11_8ms_ceiling")),
        "budget_classification": r.get("budget_classification"),
    }


def evaluate_25w_budget_and_tiers(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    for r in rows:
        total_dram = float(r.get("total_untiled_dram_rw_mb_int8", r.get("untiled_dram_rw_mb_int8", 999.0)))
        if not r.get("gate_passed"):
            r["effective_60hz_source"] = "none"
            r["full_f8_verified"] = False
            r["budget_classification"] = "gate_failed"
            r["tdp_25w_flags"] = {
                "within_strict_11_0ms": False,
                "within_11_8ms_ceiling": False,
                "duty_within_65pct": False,
                "duty_within_70pct": False,
                "low_dram_rw_below_100mb": bool(total_dram < 100.0),
                "passes_25w_budget": False,
                "budget_classification": "gate_failed",
            }
            continue

        f8_60 = r.get("f8_60hz", {})
        has_full_f8 = (
            r.get("full_f8_60hz_npu_mean_ms") is not None
            and float(r.get("full_f8_60hz_npu_mean_ms") or 0.0) > 0.0
        )
        eff_src = "full_f8" if has_full_f8 else "pass2"
        eff_ms = float(r["full_f8_60hz_npu_mean_ms"]) if has_full_f8 else float(f8_60.get("npu_mean_ms") or 0.0)
        eff_fps = float(r.get("full_f8_60hz_app_fps") or 0.0) if has_full_f8 else float(f8_60.get("app_fps") or 0.0)
        eff_duty = round(eff_ms / 16.6667 * 100.0, 1) if eff_ms > 0.0 else 0.0
        if eff_ms > 0.0:
            r["params_per_ms"] = round(r["params_k"] / eff_ms, 2)

        within_11_0 = (0.0 < eff_ms <= 11.0)
        within_11_8 = (0.0 < eff_ms <= 11.8)
        duty_65 = (0.0 < eff_duty <= 65.0)
        duty_70 = (0.0 < eff_duty <= 70.0)
        low_dram = (total_dram < 100.0)
        passes = bool(within_11_8 and duty_70 and eff_fps >= 59.0)
        if within_11_0 and duty_70 and eff_fps >= 59.0:
            budget_cls = "strict_11_0ms"
        elif passes:
            budget_cls = "ceiling_11_8ms"
        else:
            budget_cls = "exceeds_25w_budget"

        r["effective_60hz_ms"] = round(eff_ms, 3)
        r["effective_60hz_source"] = eff_src
        r["full_f8_verified"] = has_full_f8
        r["effective_60hz_duty_pct"] = eff_duty
        r["budget_classification"] = budget_cls
        r["tdp_25w_flags"] = {
            "within_strict_11_0ms": within_11_0,
            "within_11_8ms_ceiling": within_11_8,
            "duty_within_65pct": duty_65,
            "duty_within_70pct": duty_70,
            "low_dram_rw_below_100mb": low_dram,
            "passes_25w_budget": passes,
            "budget_classification": budget_cls,
        }

    eligible = [r for r in rows if r.get("tdp_25w_flags", {}).get("passes_25w_budget")]
    verified_eligible = [r for r in eligible if r.get("full_f8_verified")] or eligible

    # Perf tier: <= 9.0 ms (or <= 9.5 ms fallback), prioritizing low DRAM RW and highest capacity under <= 8.5-9.0ms
    perf_pool = [r for r in verified_eligible if r.get("effective_60hz_ms", 999.0) <= 9.0] or verified_eligible
    perf_pick = max(
        perf_pool,
        key=lambda r: (
            r.get("effective_60hz_ms", 999.0) <= 8.5,
            r.get("tdp_25w_flags", {}).get("low_dram_rw_below_100mb", False),
            r.get("params_k", 0.0),
            -r.get("effective_60hz_ms", 999.0),
        ),
    ) if perf_pool else None

    # Balanced tier: <= 10.5 ms and distinct from Perf if possible, prioritizing low DRAM RW + capacity/RF
    bal_pool = [
        r for r in verified_eligible
        if r.get("effective_60hz_ms", 999.0) <= 10.5
        and (perf_pick is None or r["name"] != perf_pick["name"])
    ] or [r for r in verified_eligible if perf_pick is None or r["name"] != perf_pick["name"]] or verified_eligible
    bal_pick = max(
        bal_pool,
        key=lambda r: (
            r.get("tdp_25w_flags", {}).get("within_strict_11_0ms", False),
            r.get("tdp_25w_flags", {}).get("low_dram_rw_below_100mb", False),
            r.get("params_k", 0.0),
            r.get("rf_720p_px", 0),
            -r.get("effective_60hz_ms", 999.0),
        ),
    ) if bal_pool else None

    # Quality tier: <= 11.8 ms (prefer <= 11.0 ms strict if comparable), max params_k + rf_720p_px
    qual_pool = [
        r for r in verified_eligible
        if r["name"] not in {x["name"] for x in (perf_pick, bal_pick) if x is not None}
    ] or verified_eligible
    qual_pick = max(
        qual_pool,
        key=lambda r: (
            r.get("tdp_25w_flags", {}).get("within_strict_11_0ms", False),
            r.get("params_k", 0.0),
            r.get("rf_720p_px", 0),
            -r.get("total_untiled_dram_rw_mb_int8", r.get("untiled_dram_rw_mb_int8", 999.0)),
            -r.get("effective_60hz_ms", 999.0),
        ),
    ) if qual_pool else None

    strict_qual_pool = [r for r in qual_pool if r.get("tdp_25w_flags", {}).get("within_strict_11_0ms")]
    qual_strict_ref = max(
        strict_qual_pool,
        key=lambda r: (
            r.get("params_k", 0.0),
            r.get("rf_720p_px", 0),
            -r.get("total_untiled_dram_rw_mb_int8", r.get("untiled_dram_rw_mb_int8", 999.0)),
            -r.get("effective_60hz_ms", 999.0),
        ),
    ) if strict_qual_pool else None

    ceiling_qual_pool = [
        r for r in qual_pool
        if r.get("budget_classification") == "ceiling_11_8ms"
    ]
    qual_ceiling_ref = max(
        ceiling_qual_pool,
        key=lambda r: (
            r.get("params_k", 0.0),
            r.get("rf_720p_px", 0),
            -r.get("total_untiled_dram_rw_mb_int8", r.get("untiled_dram_rw_mb_int8", 999.0)),
            -r.get("effective_60hz_ms", 999.0),
        ),
    ) if ceiling_qual_pool else None

    verified_enh = [
        r["name"] for r in rows
        if r["group"].startswith("enhancement_") and r.get("gate_passed")
    ]
    rejected_or_spilling = []
    for r in rows:
        if not r.get("gate_passed"):
            rejected_or_spilling.append({
                "name": r["name"],
                "reason": f"gate_failed(dpu_sg={r.get('dpu_subgraph_count')}, cpu_ops={r.get('cpu_fallback_ops')})",
            })
        elif not r.get("tdp_25w_flags", {}).get("passes_25w_budget"):
            rejected_or_spilling.append({
                "name": r["name"],
                "reason": f"exceeds_25w_budget({r.get('effective_60hz_ms')}ms, {r.get('effective_60hz_duty_pct')}%, src={r.get('effective_60hz_source')})",
            })

    by_row = {r["name"]: r for r in rows if r.get("gate_passed")}
    winners_dict: Dict[str, Optional[Dict[str, Any]]] = {
        "s2d_perf": perf_pick,
        "s2d_balanced": bal_pick,
        "s2d_quality": qual_pick,
    }
    if "s2d_c64b3" in by_row and (qual_pick is None or qual_pick["name"] != "s2d_c64b3"):
        winners_dict["s2d_c64b3_strict_ref"] = by_row["s2d_c64b3"]
    if (
        "c64b3_conv5x5" in by_row
        and by_row["c64b3_conv5x5"].get("tdp_25w_flags", {}).get("passes_25w_budget")
        and (qual_pick is None or qual_pick["name"] != "c64b3_conv5x5")
    ):
        winners_dict["c64b3_conv5x5_ceiling_ref"] = by_row["c64b3_conv5x5"]

    return {
        "s2d_perf": perf_pick["name"] if perf_pick else None,
        "s2d_balanced": bal_pick["name"] if bal_pick else None,
        "s2d_quality": qual_pick["name"] if qual_pick else None,
        "provenance": {
            "s2d_perf": _tier_provenance(perf_pick),
            "s2d_balanced": _tier_provenance(bal_pick),
            "s2d_quality": _tier_provenance(qual_pick),
            "s2d_quality_strict_11_0ms": _tier_provenance(qual_strict_ref),
            "s2d_quality_ceiling_11_8ms": _tier_provenance(qual_ceiling_ref),
        },
        "verified_1subgraph_enhancements": verified_enh,
        "rejected_or_budget_spilling": rejected_or_spilling,
        "_winners_dict": winners_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU Quark XINT8 Export & XAX HIL Pre-Screening for S2D-AutoSR.")
    parser.add_argument("--host", default=os.environ.get("AUTOSR_XAX_HOST", ""), help="SSH target user@host (or set AUTOSR_XAX_HOST)")
    parser.add_argument("--export-only", action="store_true", help="Export and verify ONNX/Quark probes on CPU only")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/ally_x_hardware/hil_s2d_screen.json")
    parser.add_argument("--probe-dir", type=Path, default=REPO_ROOT / "deployment/onnx/hil_s2d_probes")
    parser.add_argument("--calib-manifest", type=Path, default=REPO_ROOT / "datasets/manifests_v2/calib_720p_diverse.json")
    parser.add_argument("--max-calib", type=int, default=8)
    parser.add_argument("--verify-top-k", type=int, default=16, help="Number of finalists to verify via full run_xax_concurrent_stress.py")
    parser.add_argument("--full-f8-all", action="store_true", help="Run full run_xax_concurrent_stress.py on all Pass-1 gated candidates")
    parser.add_argument("--unified-smoke", action="store_true", help="Run autosr-unified-live E2E check on top tier winners")
    parser.add_argument("--keep-probes", action="store_true", help="Retain deployment/onnx/hil_s2d_probes/ (default: delete before exit)")
    args = parser.parse_args()

    if not args.export_only and not args.host:
        raise SystemExit("ERROR: --host or AUTOSR_XAX_HOST env var is required unless --export-only is set.")

    exported: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    pre_hygiene: Dict[str, Any] = {}
    post_hygiene: Dict[str, Any] = {}
    finalist_f8_full: Dict[str, Any] = {}
    unified_checks: Dict[str, Any] = {}
    tier_recs: Dict[str, Any] = {}

    orig_vaip_entries: Optional[List[str]] = None
    remote_home = ""

    try:
        calib_sub = prepare_calib_subset(
            args.calib_manifest,
            args.probe_dir / f"calib_probe_{args.max_calib}.json",
            args.max_calib,
        )
        x_cal_np = build_calibration_tensors_from_manifest(calib_sub, r_down=2, luma_only=False)[0]
        x_cal = torch.from_numpy(x_cal_np).float()

        print("[Stage 0] Exporting & Quark XINT8 quantizing S2D shape & enhancement probes on CPU...")
        specs = get_candidate_specs()
        for idx, spec in enumerate(specs):
            info = export_quantize_verify_probe(spec, args.probe_dir, calib_sub, x_cal, seed=5000 + idx)
            exported.append(info)
            print(
                f"  [Export] {info['name']:28s} | {info['params_k']:6.2f}K | "
                f"{info['gmacs']:6.3f} GMACs | RF={info['rf_720p_px']:2d}px | "
                f"tile={info['tile_8x8_pingpong_kb_int8']:5.1f}KB | dram={info['untiled_dram_rw_mb_int8']:6.2f}MB | "
                f"{info['size_kb']:5.1f}KB | std={info['ort_cpu_out_std']:5.1f}"
            )

        if not args.export_only:
            orig_vaip_entries = snapshot_remote_vaip_cache(args.host)
            remote_home = ssh_run(args.host, "echo $HOME").stdout.strip()

            print("[Stage 1+2] Uploading probes & running XAX Pass 1 (ORT profile gate) + Pass 2 (F8 60Hz/120Hz)...")
            res = upload_and_screen_on_xax(args.host, exported)
            pre_hygiene = res["pre_hygiene"]
            rows = res["rows"]

            by_name = {item["name"]: item for item in exported}
            finalists = select_pass3_finalists(rows, args.verify_top_k, args.full_f8_all)
            print(f"[Stage 3] Running full run_xax_concurrent_stress.py --no-bypass on {len(finalists)} finalists...")
            for f_row in finalists:
                f_name = f_row["name"]
                f_item = by_name[f_name]
                remote_model = f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{f_item['u8io_filename']}"
                f8_tmp_json = args.probe_dir / f"{f_name}_f8_full.json"
                print(f"  [Pass3] {f_name}...")
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/run_xax_concurrent_stress.py"),
                        "--host", args.host,
                        "--model", remote_model,
                        "--no-bypass",
                        "--out-json", str(f8_tmp_json),
                    ],
                    check=True,
                )
                f8_data = json.loads(f8_tmp_json.read_text())
                f8_tmp_json.unlink(missing_ok=True)
                finalist_f8_full[f_name] = f8_data
                f_row.update(_extract_full_f8_summary(f8_data))

            tier_recs = evaluate_25w_budget_and_tiers(rows)
            winners_dict = tier_recs.pop("_winners_dict", {})

            if args.unified_smoke:
                seen_u = set()
                for tier_label, w_row in winners_dict.items():
                    if not w_row or w_row["name"] in seen_u:
                        continue
                    w_name = w_row["name"]
                    seen_u.add(w_name)
                    w_item = by_name[w_name]
                    print(f"[Stage 4] Running autosr-unified-live E2E smoke check on {tier_label} ({w_name})...")
                    u_proc = ssh_run(
                        args.host,
                        f"python3 - {shlex.quote(w_item['u8io_filename'])}",
                        stdin_text=REMOTE_UNIFIED_SMOKE,
                        check=True,
                    )
                    u_data = json.loads(u_proc.stdout)
                    assert u_data.get("vitisai_ep_active") is True, f"{w_name}: vitisai_ep_active != true"
                    assert abs(float(u_data.get("out_scale", 0.0)) - float(w_item["output_quant"]["scale"])) < 1e-6
                    assert int(u_data.get("verify_non128", 0)) > 0, f"{w_name}: degenerate unified out_u8"
                    unified_checks[tier_label] = {"model": w_name, **u_data}
    finally:
        if not args.export_only and orig_vaip_entries is not None:
            post_hygiene = cleanup_remote_xax(args.host, orig_vaip_entries)
        if not args.keep_probes:
            shutil.rmtree(args.probe_dir, ignore_errors=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": "export_only_s2d",
            "candidates": exported,
        }
    else:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": "live_xax_hil_s2d",
            "tdp_budget_policy": {
                "target_tdp_w": 25,
                "strict_f8_60hz_max_ms": 11.0,
                "ceiling_f8_60hz_max_ms": 11.8,
                "strict_duty_60hz_max_pct": 65.0,
                "ceiling_duty_60hz_max_pct": 70.0,
                "reference_c64b4_dram_rw_mb": 149.19,
            },
            "pre_hygiene": pre_hygiene,
            "post_hygiene": post_hygiene,
            "candidates": rows,
            "tier_recommendations": tier_recs,
            "finalist_f8_full_stress": finalist_f8_full,
            "unified_live_e2e_checks": unified_checks,
        }

    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Done] Wrote S2D HIL results -> {args.out_json}")


if __name__ == "__main__":
    main()
