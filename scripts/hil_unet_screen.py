#!/usr/bin/env python3
"""M2B: CPU Quark XINT8 Export & Live XAX HIL Screening for UNet-AutoSR.

Runs PyTorch -> ONNX FP32 -> AMD Quark XINT8 -> Kahn topo-sort -> NHWC u8io strip
purely on CPU (no RX 9070 XT GPU collision), then screens Part A (downsample, upsample,
skip connections, and high-value NPU ops) and Part B (UNet-Perf & UNet-Quality scale tiers)
live on physical ROG Xbox Ally X (XAX) with strict pre/post hygiene and cleanup.

Privacy: Never embeds private IPs or passwords; pass --host or set AUTOSR_XAX_HOST.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.export_onnx import _export_and_verify
from deployment.quantize_npu import build_calibration_tensors_from_manifest, quantize_and_verify
from deployment.strip_io_qdq import strip_outer_qdq
from models.unet_autosr import UNet_AutoSR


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
    pure_mod: nn.Module,
    head_mod: nn.Conv2d,
    x_cal: torch.Tensor,
    seed: int,
    target_absmax: float = 0.22,
) -> float:
    """Initialize all conv layers with non-zero Gaussian weights and calibrate head to target_absmax."""
    g = torch.Generator()
    g.manual_seed(seed)
    for m in pure_mod.modules():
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

    raw = pure_mod.model.forward_core(x_cal)
    q999 = float(np.quantile(raw.abs().cpu().numpy(), 0.999))
    if q999 > 1e-8:
        scale_factor = target_absmax / q999
        head_mod.weight.mul_(scale_factor)
        if head_mod.bias is not None:
            head_mod.bias.mul_(scale_factor)
    return q999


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


def export_quantize_verify_probe(
    spec: Dict[str, Any],
    probe_dir: Path,
    calib_manifest_sub: Path,
    x_cal: torch.Tensor,
    seed: int,
) -> Dict[str, Any]:
    name = spec["name"]
    kw = dict(spec["kwargs"])
    net = UNet_AutoSR(**kw).eval()
    comp = net.profile_complexity((720, 1280))
    net.fuse_for_deploy()
    pure_mod = net.export_core().eval()
    raw_q999 = init_nondegenerate_gaussian_and_calibrate_head(pure_mod, net.head, x_cal, seed=seed, target_absmax=0.22)

    fp32_dir = probe_dir / "fp32"
    xint8_dir = probe_dir / "xint8"
    u8io_dir = probe_dir / "u8io"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    xint8_dir.mkdir(parents=True, exist_ok=True)
    u8io_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = fp32_dir / f"{name}_fp32.onnx"
    xint8_path = xint8_dir / f"{name}_xint8.onnx"
    u8io_path = u8io_dir / f"{name}_nhwc_u8io.onnx"

    _export_and_verify(pure_mod, x_cal, fp32_path, "s2d_input", "packed_residual", opset=17)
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
    if kw.get("gate_mode", "none") != "clip01_spatial":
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
    assert size_kb < 3072.0, f"{name}: probe size {size_kb} KB exceeds 3072 KB limit"

    ops_present = sorted({n.op_type for n in om.graph.node})
    return {
        "name": name,
        "part": spec["part"],
        "tier_target": spec.get("tier_target", "op_probe"),
        "config": kw,
        "params": comp["params"],
        "params_k": comp["params_k"],
        "gmacs": comp["gmacs"],
        "rf_core_px": comp["rf_core_px"],
        "rf_720p_px": comp["rf_720p_px"],
        "peak_act_mb_int8": comp["peak_act_mb_int8"],
        "peak_out_act_mb_int8": comp["peak_out_act_mb_int8"],
        "tile_8x8_pingpong_kb_int8": comp["tile_8x8_pingpong_kb_int8"],
        "fits_single_512kb_memtile": comp["fits_single_512kb_memtile"],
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


def get_part_a_specs() -> List[Dict[str, Any]]:
    base_kw = dict(
        scale_key="720p",
        channel_schedule=(32, 64, 128),
        enc_blocks=(1, 1, 2),
        dec_blocks=(1, 1),
        residual_limit=0.25,
        base_mode="catmull_rom_5tap",
    )
    specs = [
        # Downsample / Upsample / Skip Matrix
        {
            "name": "hil_unet_op_conv_d2s_cat",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "concat"},
        },
        {
            "name": "hil_unet_op_s2d_d2s_cat",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "s2d_conv", "up_mode": "d2s", "skip_mode": "concat"},
        },
        {
            "name": "hil_unet_op_conv_deconvk2_cat",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "deconv_k2", "skip_mode": "concat"},
        },
        {
            "name": "hil_unet_op_conv_deconvk4_cat",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "deconv_k4", "skip_mode": "concat"},
        },
        {
            "name": "hil_unet_op_conv_nearest_cat",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "nearest", "skip_mode": "concat"},
        },
        {
            "name": "hil_unet_op_conv_d2s_cat1x1L0",
            "part": "part_a_ops",
            "kwargs": {
                **base_kw,
                "down_mode": "conv_s2",
                "up_mode": "d2s",
                "skip_mode": "concat",
                "l0_skip_mode": "concat_1x1",
            },
        },
        {
            "name": "hil_unet_op_conv_d2s_add",
            "part": "part_a_ops",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add"},
        },
        # High-value NPU op probes (isolated against op_conv_d2s_add baseline)
        {
            "name": "hil_unet_op_conv5x5_bot",
            "part": "part_a_highval",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add", "bot_block_type": "conv5x5"},
        },
        {
            "name": "hil_unet_op_dilated2_bot",
            "part": "part_a_highval",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add", "bot_block_type": "dilated2"},
        },
        {
            "name": "hil_unet_op_hardsigmoid_gate",
            "part": "part_a_highval",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add", "gate_mode": "hardsigmoid_spatial"},
        },
        {
            "name": "hil_unet_op_clip01_gate",
            "part": "part_a_highval",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add", "gate_mode": "clip01_spatial"},
        },
        {
            "name": "hil_unet_op_se_channel_gate",
            "part": "part_a_highval",
            "kwargs": {**base_kw, "down_mode": "conv_s2", "up_mode": "d2s", "skip_mode": "add", "gate_mode": "se_channel"},
        },
    ]
    return specs


def build_part_b_specs(part_a_rows: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Build Part B UNet-Perf & UNet-Quality specs using Part A's verified 1-subgraph, 0-CPU-op primitives."""
    allowed_ups = {"d2s", "d2s_1x1", "nearest", "nearest_1x1", "deconv_k2", "deconv_k4"}
    best_down = "conv_s2"
    best_l0_skip = "concat_1x1"

    if part_a_rows:
        by_name = {r["name"]: r for r in part_a_rows}

        def passed(name: str) -> bool:
            r = by_name.get(name)
            return bool(r and r.get("dpu_subgraph_count") == 1 and r.get("cpu_fallback_ops") == 0)

        allowed_ups = set()
        if passed("hil_unet_op_conv_d2s_cat") or passed("hil_unet_op_conv_d2s_add"):
            allowed_ups.update({"d2s", "d2s_1x1"})
        if passed("hil_unet_op_conv_nearest_cat"):
            allowed_ups.update({"nearest", "nearest_1x1"})
        if passed("hil_unet_op_conv_deconvk2_cat"):
            allowed_ups.add("deconv_k2")
        if passed("hil_unet_op_conv_deconvk4_cat"):
            allowed_ups.add("deconv_k4")
        if not allowed_ups:
            allowed_ups = {"d2s", "d2s_1x1"}

        if passed("hil_unet_op_s2d_d2s_cat") and passed("hil_unet_op_conv_d2s_cat"):
            ms_s2d = by_name["hil_unet_op_s2d_d2s_cat"].get("concurrent_mean_ms") or 999.0
            ms_conv = by_name["hil_unet_op_conv_d2s_cat"].get("concurrent_mean_ms") or 999.0
            if ms_s2d + 0.15 < ms_conv:
                best_down = "s2d_conv"

        # Prefer L0 add if L0 concat shows significant MemTile spill vs concat_1x1
        if passed("hil_unet_op_conv_d2s_add") and passed("hil_unet_op_conv_d2s_cat1x1L0"):
            ms_add = by_name["hil_unet_op_conv_d2s_add"].get("concurrent_mean_ms") or 999.0
            ms_cat1x1 = by_name["hil_unet_op_conv_d2s_cat1x1L0"].get("concurrent_mean_ms") or 999.0
            if ms_add + 0.4 < ms_cat1x1:
                best_l0_skip = "add"

    common = dict(scale_key="720p", down_mode=best_down, residual_limit=0.25, base_mode="catmull_rom_5tap")
    raw_candidates: List[Dict[str, Any]] = [
        # UNet-Perf candidates (~6 - 8.5 ms F8 target, >=400K params, MemTile-resident L0 add)
        {
            "name": "hil_unet_perf_3lvl_near1x1_add",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 1),
                "dec_blocks": (1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_3lvl_near1x1_b2_add",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_3lvl_near1x1_cat_addL0",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "concat",
                "l0_skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_3lvl_near_addL0",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 1),
                "dec_blocks": (1, 1),
                "up_mode": "nearest",
                "skip_mode": "concat",
                "l0_skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_3lvl_near_add",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "nearest",
                "skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_4lvl_near1x1_add",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 96, 128),
                "enc_blocks": (1, 1, 1, 1),
                "dec_blocks": (1, 1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "hil_unet_perf_4lvl_near1x1_catL0opt",
            "part": "part_b_tiers",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128, 192),
                "enc_blocks": (1, 1, 1, 1),
                "dec_blocks": (1, 1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "concat",
                "l0_skip_mode": best_l0_skip,
            },
        },
        # UNet-Quality candidates (~11 - 13.5 ms F8 target, 600K - 2.3M params)
        {
            "name": "hil_unet_qual_3lvl_near_cat1x1L0",
            "part": "part_b_tiers",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "nearest",
                "skip_mode": "concat",
                "l0_skip_mode": "concat_1x1",
            },
        },
        {
            "name": "hil_unet_qual_4lvl_256_near1x1_addL0",
            "part": "part_b_tiers",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128, 256),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "concat",
                "l0_skip_mode": best_l0_skip,
            },
        },
        {
            "name": "hil_unet_qual_4lvl_256_near1x1_cat1x1L0",
            "part": "part_b_tiers",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128, 256),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "concat",
                "l0_skip_mode": "concat_1x1",
            },
        },
        {
            "name": "hil_unet_qual_4lvl_near_catL0opt",
            "part": "part_b_tiers",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128, 192),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "nearest",
                "skip_mode": "concat",
                "l0_skip_mode": best_l0_skip,
            },
        },
        {
            "name": "hil_unet_qual_4lvl_d2s_catL0opt",
            "part": "part_b_tiers",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 96, 128),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "d2s",
                "skip_mode": "concat",
                "l0_skip_mode": best_l0_skip,
            },
        },
    ]

    filtered = [c for c in raw_candidates if c["kwargs"]["up_mode"] in allowed_ups]
    if not filtered:
        filtered = raw_candidates
    return filtered


def build_rightsized_specs() -> List[Dict[str, Any]]:
    """Build M3B right-sized UNet-Perf (~300-450K) & UNet-Quality (~600K-1.5M) screening matrix.

    All candidates keep L0 at 32ch with MemTile-resident skip/upsample (<= 257.2 KB <= 512 KB).
    """
    common = dict(
        scale_key="720p",
        down_mode="conv_s2",
        residual_limit=0.25,
        base_mode="catmull_rom_5tap",
    )
    return [
        # UNet-Perf candidates (~279K - 427K params, targeting ~6.5 - 8.5 ms Full F8, <50% duty @ 60Hz)
        {
            "name": "rs_perf_3lvl_32_32_96_b112_pre3x3_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_128_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_128_dil2_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
                "bot_block_type": "dilated2",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_128_pre3x3_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_128_near1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128),
                "enc_blocks": (1, 1, 2),
                "dec_blocks": (1, 1),
                "up_mode": "nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_3lvl_32_64_128_b1_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 64, 128),
                "enc_blocks": (1, 1, 1),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_160_b111_dil2_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 160),
                "enc_blocks": (1, 1, 1),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
                "bot_block_type": "dilated2",
            },
        },
        {
            "name": "rs_perf_3lvl_32_32_160_b111_pre3x3_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 160),
                "enc_blocks": (1, 1, 1),
                "dec_blocks": (1, 1),
                "up_mode": "pre_nearest",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_perf_4lvl_32_32_64_128_b1111_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Perf",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 64, 128),
                "enc_blocks": (1, 1, 1, 1),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        # UNet-Quality candidates (~744K - 1.44M params, targeting ~9.5 - 11.8 ms Full F8, 170-234px RF)
        {
            "name": "rs_qual_4lvl_32_32_64_160_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 64, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_96_128_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96, 128),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_96_160_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_96_160_dil2_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
                "bot_block_type": "dilated2",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_96_160_pre1x1_cataddL0",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "concat",
                "l0_skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_96_160_pre3x3_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 96, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_128_160_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128, 160),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
        {
            "name": "rs_qual_4lvl_32_32_128_192_pre1x1_add",
            "part": "rightsized",
            "tier_target": "UNet-Quality",
            "kwargs": {
                **common,
                "channel_schedule": (32, 32, 128, 192),
                "enc_blocks": (1, 1, 2, 2),
                "dec_blocks": (1, 1, 1),
                "up_mode": "pre_nearest_1x1",
                "skip_mode": "add",
            },
        },
    ]


REMOTE_PREFLIGHT_AND_SCREEN = r'''
import glob
import json
import os
import re
import shutil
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


def main():
    manifest = json.loads(sys.argv[1])

    # Pre-flight: abort if another benchmark/stress job is active
    pg = subprocess.run(
        ["pgrep", "-af", "npu_ort_engine|autosr_unified_live|gpu_stress_vulkan|stress-ng|gamescope"],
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
            if p.returncode != 0:
                row = {
                    **{k: item[k] for k in ("name", "part", "tier_target", "params", "params_k", "gmacs", "rf_core_px", "rf_720p_px", "size_kb", "tile_8x8_pingpong_kb_int8", "fits_single_512kb_memtile", "peak_act_mb_int8")},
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
                **{k: item[k] for k in ("name", "part", "tier_target", "params", "params_k", "gmacs", "rf_core_px", "rf_720p_px", "size_kb", "tile_8x8_pingpong_kb_int8", "fits_single_512kb_memtile", "peak_act_mb_int8")},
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
                f"  [Pass1] {item['name']:36s} | dpu_sg={dpu_cnt} cpu_ops={cpu_cnt} gate={gate_ok} | "
                f"idle_mean={row['idle_mean_ms']:6.2f}ms\n"
            )
            sys.stderr.flush()

        # Pass 2: F8 Concurrent Stress (60Hz) for candidates passing Pass 1 gate
        gated = [(row, item) for row, item in zip(results, manifest) if row.get("gate_passed")]
        if gated:
            env_g = os.environ.copy()
            env_g["LINUX_AUTOSR_DISABLE"] = "1"
            gpu_proc = subprocess.Popen(
                [str(BIN_DIR / "gpu_stress_vulkan"), "--iters", "32", "--batch", "2", "--duty-sleep-us", "1500", "--duration", "360.0", "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_g,
            )
            cpu_proc = subprocess.Popen(
                ["/usr/bin/stress-ng", "--cpu", "12", "--cpu-method", "matrixprod", "--vm", "2", "--vm-bytes", "256M", "--timeout", "360s", "--quiet"],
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
                mpath = MODELS_DIR / item["u8io_filename"]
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
                            "--target-fps", "60", "--present-mode", "fifo",
                            str(TEST_PPM), "180",
                        ]
                        aproc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env_gs)
                        busies = []
                        t0 = time.time()
                        while aproc.poll() is None:
                            if time.time() - t0 > 35.0:
                                aproc.kill()
                                raise RuntimeError(f"Gamescope timeout on {item['name']}")
                            v = read_text("/sys/class/drm/card1/device/gpu_busy_percent")
                            if v.isdigit():
                                busies.append(int(v))
                            time.sleep(0.1)
                        app_out, _ = aproc.communicate()
                        # Wait briefly for daemon to process client POLLHUP and flush Client detached stats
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
                row["npu_frames"] = npu_frames
                row["concurrent_mean_ms"] = round(c_mean, 3)
                row["concurrent_p50_ms"] = round(c_p50, 3)
                row["concurrent_p95_ms"] = round(c_p95, 3)
                row["concurrent_p99_ms"] = round(c_p99, 3)
                row["params_per_ms"] = round(row["params_k"] / c_mean, 3) if c_mean > 0.0 else 0.0
                row["concurrent_fps"] = c_fps
                row["p99_jitter_ms"] = jitter
                row["gpu_busy_mean"] = round(statistics.mean(busies), 1) if busies else 0.0
                if c_mean <= 0.0 or npu_frames == 0:
                    raise RuntimeError(f"Pass 2 did not engage NPU for {item['name']} (npu_frames={npu_frames}, c_mean={c_mean}):\n{dtxt}\n{app_out[-400:]}")
                sys.stderr.write(
                    f"  [Pass2] {item['name']:36s} | conc={c_mean:6.2f}ms p95={c_p95:6.2f}ms | "
                    f"fps={c_fps:5.2f} | npu_f={npu_frames} | params/ms={row['params_per_ms']:6.2f}\n"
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


def select_tier_winners(rows: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Select M2B UNet-Perf and UNet-Quality winners from Part B HIL screening rows."""
    eligible = [r for r in rows if r.get("gate_passed") and r.get("concurrent_mean_ms", 0.0) > 0.0]

    perf_pool = [
        r for r in eligible
        if r.get("params_k", 0.0) >= 400.0 and r.get("concurrent_fps", 0.0) >= 59.0
    ]
    if not perf_pool:
        perf_pool = [r for r in eligible if r.get("tier_target") == "UNet-Perf"] or eligible

    perf_under_floor = [r for r in perf_pool if float(r["concurrent_mean_ms"]) <= 8.5]
    if perf_under_floor:
        perf_winner = max(
            perf_under_floor,
            key=lambda r: (float(r.get("params_k", 0.0)), -float(r["concurrent_mean_ms"])),
        )
    elif perf_pool:
        perf_winner = min(
            perf_pool,
            key=lambda r: (float(r["concurrent_mean_ms"]), -float(r.get("params_k", 0.0))),
        )
    else:
        perf_winner = None

    rem = [r for r in eligible if perf_winner is None or r.get("name") != perf_winner.get("name")]
    qual_pool = [
        r for r in rem
        if float(r["concurrent_mean_ms"]) <= 13.5 and float(r.get("concurrent_fps", 0.0)) >= 59.5
    ]
    if qual_pool:
        qual_winner = max(
            qual_pool,
            key=lambda r: (
                float(r.get("params_k", 0.0)),
                int(r.get("rf_720p_px", 0)),
                -float(r["concurrent_mean_ms"]),
            ),
        )
    else:
        qual_fallback = [r for r in rem if r.get("tier_target") == "UNet-Quality"] or rem
        qual_winner = (
            min(
                qual_fallback,
                key=lambda r: (float(r["concurrent_mean_ms"]), -float(r.get("params_k", 0.0))),
            )
            if qual_fallback
            else None
        )

    return {"UNet-Perf": perf_winner, "UNet-Quality": qual_winner}


def rank_rightsized_candidates(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rank right-sized UNet-Perf and UNet-Quality candidates (Pass-2 or Full-F8 enriched)."""
    eligible = [r for r in rows if r.get("gate_passed") and r.get("concurrent_mean_ms", 0.0) > 0.0]

    def _perf_key(r: Dict[str, Any]) -> Tuple[Any, ...]:
        f8_ms = r.get("full_f8_60hz_npu_mean_ms")
        has_f8 = (f8_ms is not None and f8_ms > 0.0)
        eff_ms = float(f8_ms) if has_f8 else float(r["concurrent_mean_ms"])
        in_target = (eff_ms <= 8.5)
        in_param_band = (300.0 <= r["params_k"] <= 450.0)
        good_rf = (r["rf_720p_px"] >= 58)
        if in_target and has_f8:
            return (True, True, in_param_band, good_rf, r["params_k"], -eff_ms)
        return (False, has_f8, in_param_band, good_rf, -eff_ms, r["params_k"])

    perf_pool = [
        r for r in eligible
        if 270.0 <= r["params_k"] <= 450.0 and r.get("concurrent_fps", 0.0) >= 59.0
    ]
    if not perf_pool:
        perf_pool = [r for r in eligible if r.get("tier_target") == "UNet-Perf"]
    perf_ranked = sorted(perf_pool, key=_perf_key, reverse=True)
    perf_winner = perf_ranked[0] if perf_ranked else None

    def _qual_key(r: Dict[str, Any]) -> Tuple[Any, ...]:
        f8_ms = r.get("full_f8_60hz_npu_mean_ms")
        has_f8 = (f8_ms is not None and f8_ms > 0.0)
        eff_ms = float(f8_ms) if has_f8 else float(r["concurrent_mean_ms"])
        in_target = (eff_ms <= 11.8)
        good_rf = (r["rf_720p_px"] >= 140)
        return (in_target, has_f8, good_rf, r["params_k"], r["rf_720p_px"], -eff_ms)

    qual_pool = [
        r for r in eligible
        if 600.0 <= r["params_k"] <= 1500.0
        and r.get("concurrent_fps", 0.0) >= 59.5
        and (perf_winner is None or r["name"] != perf_winner["name"])
    ]
    if not qual_pool:
        qual_pool = [
            r for r in eligible
            if r.get("tier_target") == "UNet-Quality"
            and (perf_winner is None or r["name"] != perf_winner["name"])
        ]
    qual_ranked = sorted(qual_pool, key=_qual_key, reverse=True)
    return perf_ranked, qual_ranked


def select_rightsized_winners(rows: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    perf_ranked, qual_ranked = rank_rightsized_candidates(rows)
    perf_winner = perf_ranked[0] if perf_ranked else None
    qual_winner = next(
        (r for r in qual_ranked if perf_winner is None or r["name"] != perf_winner["name"]),
        None,
    )
    return {"UNet-Perf": perf_winner, "UNet-Quality": qual_winner}


def cleanup_local_probes(
    probe_dir: Path,
    winner_names: List[str],
    keep_probes: bool,
    preserve_names: Optional[List[str]] = None,
    max_keep_kb: int = 1024,
) -> None:
    if keep_probes:
        return
    for sub in ("fp32", "xint8"):
        shutil.rmtree(probe_dir / sub, ignore_errors=True)
    keep_stems = list(winner_names) + list(preserve_names or [])
    u8io_dir = probe_dir / "u8io"
    if u8io_dir.exists():
        for f in u8io_dir.iterdir():
            stem_match = any(f.name.startswith(w) for w in keep_stems)
            is_oversized_onnx = f.suffix == ".onnx" and f.stat().st_size > max_keep_kb * 1024
            if not stem_match or is_oversized_onnx:
                f.unlink(missing_ok=True)


def _extract_full_f8_summary(f8_data: Dict[str, Any]) -> Dict[str, float]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU Quark XINT8 Export & XAX HIL Screening for UNet-AutoSR.")
    parser.add_argument("--host", default=os.environ.get("AUTOSR_XAX_HOST", ""), help="SSH target user@host (or set AUTOSR_XAX_HOST)")
    parser.add_argument("--export-only", action="store_true", help="Export and verify ONNX/Quark probes on CPU only")
    parser.add_argument("--part", choices=("all", "ops", "tiers", "rightsized"), default="all")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--probe-dir", type=Path, default=REPO_ROOT / "deployment/onnx/hil_unet_probes")
    parser.add_argument("--calib-manifest", type=Path, default=REPO_ROOT / "datasets/manifests_v2/calib_720p_diverse.json")
    parser.add_argument("--max-calib", type=int, default=8)
    parser.add_argument("--max-keep-kb", type=int, default=None)
    parser.add_argument("--preserve-probes", nargs="*", default=None)
    parser.add_argument("--verify-top-k", type=int, default=None)
    parser.add_argument("--keep-probes", action="store_true")
    args = parser.parse_args()

    if args.out_json is None:
        args.out_json = (
            REPO_ROOT / "results/ally_x_hardware/hil_unet_rightsized.json"
            if args.part == "rightsized"
            else REPO_ROOT / "results/ally_x_hardware/hil_unet_screen.json"
        )
    if args.max_keep_kb is None:
        args.max_keep_kb = 1800 if args.part == "rightsized" else 1024
    if args.preserve_probes is None:
        args.preserve_probes = ["hil_unet_qual_3lvl_near_cat1x1L0"] if args.part == "rightsized" else []
    if args.verify_top_k is None:
        args.verify_top_k = 2 if args.part == "rightsized" else 1

    if not args.export_only and not args.host:
        raise SystemExit("ERROR: --host or AUTOSR_XAX_HOST env var is required unless --export-only is set.")

    calib_sub = prepare_calib_subset(args.calib_manifest, args.probe_dir / f"calib_probe_{args.max_calib}.json", args.max_calib)
    x_cal_np = build_calibration_tensors_from_manifest(calib_sub, r_down=2, luma_only=False)[0]
    x_cal = torch.from_numpy(x_cal_np).float()

    part_a_exported: List[Dict[str, Any]] = []
    part_b_exported: List[Dict[str, Any]] = []
    part_a_rows: List[Dict[str, Any]] = []
    part_b_rows: List[Dict[str, Any]] = []
    winners: Dict[str, Optional[Dict[str, Any]]] = {"UNet-Perf": None, "UNet-Quality": None}
    winner_f8_full: Dict[str, Any] = {}
    finalist_f8_full: Dict[str, Any] = {}
    winner_unified: Dict[str, Any] = {}
    pre_hygiene: Dict[str, Any] = {}
    post_hygiene: Dict[str, Any] = {}

    orig_vaip_entries: Optional[List[str]] = None
    remote_home = ""
    if not args.export_only:
        orig_vaip_entries = snapshot_remote_vaip_cache(args.host)
        remote_home = ssh_run(args.host, "echo $HOME").stdout.strip()

    try:
        # Phase 1: Part A (Ops, Skip, High-Value NPU Ops)
        if args.part in ("all", "ops"):
            print("[Phase 1] Exporting Part A UNet op/skip/high-value probes on CPU...")
            for idx, spec in enumerate(get_part_a_specs()):
                info = export_quantize_verify_probe(spec, args.probe_dir, calib_sub, x_cal, seed=2000 + idx)
                part_a_exported.append(info)
                print(
                    f"  [Export A] {info['name']:34s} | {info['params_k']:7.2f}K | "
                    f"{info['gmacs']:6.3f} GMACs | {info['size_kb']:6.1f} KB | "
                    f"out_std={info['ort_cpu_out_std']:5.2f} | scale={info['output_quant']['scale']}"
                )

            if not args.export_only:
                print("[Phase 1] Running Part A live XAX HIL screening...")
                res_a = upload_and_screen_on_xax(args.host, part_a_exported)
                pre_hygiene = res_a["pre_hygiene"]
                part_a_rows = res_a["rows"]

        # Phase 2: Part B / Rightsized UNet-Perf & UNet-Quality Scale Matrix
        if args.part in ("all", "tiers", "rightsized"):
            if args.part == "rightsized":
                print("[Phase 2] Exporting M3B Right-Sized UNet-Perf & UNet-Quality probes on CPU...")
                part_b_specs = build_rightsized_specs()
                seed_base = 4000
            else:
                print("[Phase 2] Exporting Part B UNet-Perf & UNet-Quality probes on CPU...")
                part_b_specs = build_part_b_specs(part_a_rows if part_a_rows else None)
                seed_base = 3000

            for idx, spec in enumerate(part_b_specs):
                info = export_quantize_verify_probe(spec, args.probe_dir, calib_sub, x_cal, seed=seed_base + idx)
                part_b_exported.append(info)
                print(
                    f"  [Export {'RS' if args.part == 'rightsized' else 'B'}] {info['name']:42s} | {info['params_k']:7.2f}K | "
                    f"{info['gmacs']:6.3f} GMACs | RF={info['rf_720p_px']:3d}px | "
                    f"tile={info['tile_8x8_pingpong_kb_int8']:5.1f}KB (fit512={info['fits_single_512kb_memtile']}) | {info['size_kb']:6.1f} KB"
                )

            if not args.export_only:
                print("[Phase 2] Running live XAX HIL screening...")
                res_b = upload_and_screen_on_xax(args.host, part_b_exported)
                if not pre_hygiene:
                    pre_hygiene = res_b["pre_hygiene"]
                part_b_rows = res_b["rows"]

                b_by_name = {item["name"]: item for item in part_b_exported}
                if args.part == "rightsized":
                    perf_ranked, qual_ranked = rank_rightsized_candidates(part_b_rows)
                    finalists: List[Tuple[str, Dict[str, Any]]] = []
                    seen_names = set()
                    for r in perf_ranked[: max(1, args.verify_top_k)]:
                        if r["name"] not in seen_names:
                            finalists.append(("UNet-Perf", r))
                            seen_names.add(r["name"])
                    for r in qual_ranked[: max(1, args.verify_top_k)]:
                        if r["name"] not in seen_names:
                            finalists.append(("UNet-Quality", r))
                            seen_names.add(r["name"])

                    for tier_hint, f_row in finalists:
                        f_name = f_row["name"]
                        f_item = b_by_name[f_name]
                        remote_model = f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{f_item['u8io_filename']}"
                        f8_tmp_json = args.probe_dir / f"{f_name}_f8_full.json"
                        print(f"[Phase 3] Running full run_xax_concurrent_stress.py on {tier_hint} finalist ({f_name})...")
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

                    winners = select_rightsized_winners(part_b_rows)
                else:
                    winners = select_tier_winners(part_b_rows)

                for tier_label, w_row in winners.items():
                    if not w_row:
                        continue
                    w_name = w_row["name"]
                    w_item = b_by_name[w_name]
                    remote_model = f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{w_item['u8io_filename']}"

                    if w_name in finalist_f8_full:
                        winner_f8_full[tier_label] = finalist_f8_full[w_name]
                    else:
                        f8_tmp_json = args.probe_dir / f"{w_name}_f8_full.json"
                        print(f"[Phase 3] Running full run_xax_concurrent_stress.py on {tier_label} ({w_name})...")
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
                        winner_f8_full[tier_label] = f8_data
                        w_row.update(_extract_full_f8_summary(f8_data))

                    print(f"[Phase 3] Running autosr-unified-live E2E smoke check on {tier_label} ({w_name})...")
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
                    winner_unified[tier_label] = u_data
    finally:
        if not args.export_only:
            post_hygiene = cleanup_remote_xax(args.host, orig_vaip_entries)

    if args.export_only:
        output_payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": f"export_only_{args.part}",
            "part_a_exported": part_a_exported,
            "part_b_exported": part_b_exported,
        }
    else:
        winner_names = [w["name"] for w in winners.values() if w is not None]
        cleanup_local_probes(
            args.probe_dir,
            winner_names,
            args.keep_probes,
            preserve_names=args.preserve_probes,
            max_keep_kb=args.max_keep_kb,
        )

        # Build clean MemTile L2 SRAM table + co-design insights
        memtile_table = []
        for hw_label, h_px, w_px, ch_list in [
            ("L0_core", 360, 640, [32, 64]),
            ("L1", 180, 320, [32, 64, 128, 192]),
            ("L2", 90, 160, [64, 128, 192, 256]),
            ("L3", 45, 80, [128, 192, 256]),
        ]:
            for ch in ch_list:
                full_mb = round((h_px * w_px * ch) / (1024.0 ** 2), 3)
                tile_kb = round((2 * ((h_px // 8) + 4) * ((w_px // 8) + 4) * ch) / 1024.0, 1)
                memtile_table.append({
                    "stage": hw_label,
                    "core_hw": f"{w_px}x{h_px}",
                    "channels": ch,
                    "full_frame_int8_mb": full_mb,
                    "fits_4mb_full": full_mb <= 4.0,
                    "tile_8x8_pingpong_kb": tile_kb,
                    "fits_512kb_col": tile_kb <= 512.0,
                })

        if args.part == "rightsized":
            def _duty(ms: float) -> float:
                return round(ms / 16.6667 * 100.0, 1)

            rightsizing_comparison = [
                {"model": "S2D_C32B4_r025_m2", "family": "S2D", "params_k": 48.28, "gmacs": 11.081, "rf_720p_px": 30, "f8_60hz_npu_ms": 9.12, "duty_60hz_pct": _duty(9.12)},
                {"model": "S2D_C64B2_r025_m2", "family": "S2D", "params_k": 96.41, "gmacs": 22.163, "rf_720p_px": 22, "f8_60hz_npu_ms": 9.41, "duty_60hz_pct": _duty(9.41)},
                {"model": "S2D_XAX60_r025_m2", "family": "S2D", "params_k": 170.27, "gmacs": 39.150, "rf_720p_px": 30, "f8_60hz_npu_ms": 12.68, "duty_60hz_pct": _duty(12.68)},
                {"model": "M2B_UNet_604K", "family": "UNet_M2B", "params_k": 603.87, "gmacs": 24.293, "rf_720p_px": 82, "f8_60hz_npu_ms": 11.67, "duty_60hz_pct": _duty(11.67)},
                {"model": "M2B_UNet_2332K", "family": "UNet_M2B", "params_k": 2332.38, "gmacs": 28.422, "rf_720p_px": 170, "f8_60hz_npu_ms": 13.94, "duty_60hz_pct": _duty(13.94)},
            ]
            for tier_label, w_row in winners.items():
                if not w_row:
                    continue
                ms = float(w_row.get("full_f8_60hz_npu_mean_ms") or w_row.get("concurrent_mean_ms") or 0.0)
                rightsizing_comparison.append({
                    "model": w_row["name"],
                    "family": f"UNet_M3B_{tier_label}",
                    "params_k": w_row["params_k"],
                    "gmacs": w_row["gmacs"],
                    "rf_720p_px": w_row["rf_720p_px"],
                    "f8_60hz_npu_ms": round(ms, 3),
                    "duty_60hz_pct": _duty(ms),
                })

            output_payload = {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "mode": "live_xax_hil_rightsized",
                "pre_hygiene": pre_hygiene,
                "post_hygiene": post_hygiene,
                "rightsized_candidates": part_b_rows,
                "winners": winners,
                "finalist_f8_full_stress": finalist_f8_full,
                "winner_f8_full_stress": winner_f8_full,
                "winner_unified_live_e2e": winner_unified,
                "rightsizing_comparison": rightsizing_comparison,
                "memtile_l2_sram_table": memtile_table,
                "export_metadata": {
                    "rightsized": [
                        {k: v for k, v in d.items() if k not in ("u8io_onnx", "io_quant_json")}
                        for d in part_b_exported
                    ],
                },
            }
        else:
            output_payload = {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "mode": "live_xax_hil",
                "pre_hygiene": pre_hygiene,
                "post_hygiene": post_hygiene,
                "part_a_op_probes": part_a_rows,
                "part_b_tier_candidates": part_b_rows,
                "winners": winners,
                "winner_f8_full_stress": winner_f8_full,
                "winner_unified_live_e2e": winner_unified,
                "memtile_l2_sram_table": memtile_table,
                "export_metadata": {
                    "part_a": [{k: v for k, v in d.items() if k not in ("u8io_onnx", "io_quant_json")} for d in part_a_exported],
                    "part_b": [{k: v for k, v in d.items() if k not in ("u8io_onnx", "io_quant_json")} for d in part_b_exported],
                },
                "codesign_insights_890m_xdna2": [
                    "Radeon 890M pre/composite shaders offload SpaceToDepth(2) and DepthToSpace(3) + Catmull-Rom 5-tap base at <0.4 ms GPU time, leaving XDNA 2 dedicated to bounded 2^-9 INT8 residual synthesis.",
                    "Keeping L0 (640x360) thin at 32ch with L0 concat_1x1 or add avoids the 64ch 514.5 KB 8x8 tile spill cliff, while pushing capacity to L2 (160x90) and L3 (80x45) keeps tensors inside XDNA 2's 4 MB MemTile L2 SRAM.",
                    "Channels aligned to multiples of 32 (32/64/96/128/192/256) maximize AIE2P 6x8 array vector utilization and deliver multi-hundred-K to >1M parameter budgets with 60-226px 720p receptive field inside 60Hz concurrency budgets.",
                ],
            }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output_payload, indent=2) + "\n")
    print(f"[DONE] Saved HIL screening report -> {args.out_json}")


if __name__ == "__main__":
    main()
