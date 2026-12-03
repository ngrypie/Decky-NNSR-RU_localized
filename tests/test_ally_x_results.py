#!/usr/bin/env python3
"""Verification tests for exported ONNX u8io models, workstation evaluation metrics,
and physical ROG Xbox Ally X (Bazzite + Radeon 890M + AMD XDNA 2 NPU) hardware benchmarks.
"""

import csv
import json
from pathlib import Path
import onnx
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ALLY_DIR = RESULTS / "ally_x_hardware"
U8_DIR = ROOT / "deployment" / "onnx" / "npu_u8io"


def test_u8io_onnx_models_and_metadata():
    expected = [
        "s2d_nano_rgb_540p_pureconv_xint8_u8io.onnx",
        "s2d_balanced_rgb_540p_pureconv_xint8_u8io.onnx",
        "s2d_nano_y_720p_pureconv_xint8_u8io.onnx",
        "s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx",
        "s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx",
        "s2d_pro_rgb_720p_pureconv_xint8_u8io.onnx",
        "repgamesr_flat_y_720p_pureconv_xint8_u8io.onnx",
        "s2d_balanced_direct_900p_pureconv_xint8_u8io.onnx",
        "s2d_balanced_hybrid_900p_pureconv_xint8_u8io.onnx",
    ]
    for fname in expected:
        p = U8_DIR / fname
        assert p.exists(), f"Missing u8io ONNX: {p}"
        m = onnx.load(str(p))
        onnx.checker.check_model(m)
        assert m.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
        assert m.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
        # Ensure VAIP negative Clip bug was stripped
        clip_nodes = [n for n in m.graph.node if n.op_type == "Clip"]
        assert len(clip_nodes) == 0, f"Unexpected Clip node remaining in {fname}"
        meta_path = p.with_suffix(".io_quant.json")
        assert meta_path.exists(), f"Missing metadata: {meta_path}"
        meta = json.loads(meta_path.read_text())
        assert meta["input_quant"]["scale"] > 0
        assert meta["output_quant"]["scale"] > 0
        assert meta["output_quant"].get("vaip_neg_clip_stripped") is True


def test_workstation_metrics_beat_fsr1():
    csv_path = RESULTS / "metrics_summary.csv"
    assert csv_path.exists(), "Missing results/metrics_summary.csv"
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["scale"], r["name"]): r for r in rows}

    for scale, flagship, min_gain in (
        ("720p", "s2d_balanced_rgb_720p", 2.0),
        ("540p", "s2d_balanced_rgb_540p", 1.5),
        ("900p", "s2d_balanced_direct_900p", 0.5),
    ):
        assert (scale, flagship) in by_key, f"Missing {scale}/{flagship} in metrics_summary.csv"
        assert (scale, "baseline_fsr1_easu_rcas") in by_key, f"Missing {scale}/baseline_fsr1_easu_rcas"
        ours = float(by_key[(scale, flagship)]["psnr_avg"])
        fsr1 = float(by_key[(scale, "baseline_fsr1_easu_rcas")]["psnr_avg"])
        assert ours > fsr1 + min_gain, f"{flagship} ({ours:.2f} dB) must beat FSR 1.0 ({fsr1:.2f} dB) by >{min_gain} dB"


def test_ally_x_hardware_latency_and_gpu_budget():
    checks = [
        ("unified_e2e_trained_s2d_nano_rgb_540p.json", 180.0, 6.0),
        ("unified_e2e_trained_s2d_balanced_rgb_540p.json", 120.0, 6.0),
        ("unified_e2e_trained_s2d_nano_y_720p.json", 200.0, 6.0),
        ("unified_e2e_trained_s2d_nano_rgb_720p.json", 120.0, 6.0),
        ("unified_e2e_trained_s2d_balanced_rgb_720p.json", 60.0, 6.0),
        ("unified_e2e_trained_s2d_pro_rgb_720p.json", 60.0, 6.0),
        ("unified_e2e_trained_s2d_balanced_direct_900p.json", 120.0, 16.0),
    ]
    for fname, min_fps, max_gpu_pct in checks:
        p = ALLY_DIR / fname
        assert p.exists(), f"Missing Ally X benchmark JSON: {p}"
        d = json.loads(p.read_text())
        assert d["vitisai_ep_active"] is True
        assert d["async_3slot"]["sustained_fps"] >= min_fps, f"{fname} FPS below {min_fps}"
        assert d["async_3slot"]["gpu_budget_pct_at_60fps"] < max_gpu_pct, f"{fname} GPU budget > {max_gpu_pct}%"


def test_ally_x_hw_render_quality_and_gamescope_layer():
    qpath = ALLY_DIR / "hw_render_quality.json"
    assert qpath.exists(), "Missing hw_render_quality.json"
    q = json.loads(qpath.read_text())
    renders = {r["file"]: r for r in q["ally_x_hw_renders"]}
    assert "allyx_s2d_balanced_rgb_720p_2d_1080p.png" in renders
    r2d = renders["allyx_s2d_balanced_rgb_720p_2d_1080p.png"]
    assert r2d["delta_vs_fsr1_db"] > 2.5, f"Expected > +2.5 dB vs FSR 1.0 on physical Ally X, got {r2d}"

    glog = ALLY_DIR / "gamescope_vklayer_live.log"
    assert glog.exists(), "Missing gamescope_vklayer_live.log"
    txt = glog.read_text()
    assert "[VK_LAYER_LINUX_autosr] Active on VkInstance" in txt
    assert "presented 90 frames" in txt


def test_v2_qat_u8io_models_and_471_benchmark():
    for fname in (
        "s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx",
        "s2d_nano_rgb_720p_v2_pureconv_xint8_u8io.onnx",
    ):
        p = U8_DIR / fname
        assert p.exists(), f"Missing v2 u8io ONNX: {p}"
        m = onnx.load(str(p))
        onnx.checker.check_model(m)
        assert m.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
        assert m.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
        in_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        out_shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
        assert in_shape == [1, 360, 640, 12], f"Expected NHWC [1, 360, 640, 12] in {fname}, got {in_shape}"
        assert out_shape == [1, 360, 640, 27], f"Expected NHWC [1, 360, 640, 27] in {fname}, got {out_shape}"
        assert len([n for n in m.graph.node if n.op_type == "Clip"]) == 0
        used_inputs = {inp for n in m.graph.node for inp in n.input} | {o.name for o in m.graph.output}
        unused_inits = [init.name for init in m.graph.initializer if init.name not in used_inputs]
        assert len(unused_inits) == 0, f"Unused initializers in {fname}: {unused_inits}"
        meta = json.loads(p.with_suffix(".io_quant.json").read_text())
        assert meta.get("layout") == "NHWC", f"Expected layout=NHWC in {fname} .io_quant.json, got {meta}"
        assert meta["output_quant"].get("vaip_neg_clip_stripped") is True

    bpath = RESULTS / "metrics_720p_large_benchmark.json"
    assert bpath.exists(), "Missing 471-frame unseen benchmark JSON"
    b = json.loads(bpath.read_text())
    assert b["total_unseen_frames"] == 471
    bal = b["results"]["s2d_balanced_v2_xint8"]
    nano = b["results"]["s2d_nano_v2_xint8"]
    fsr = b["results"]["AMD_FSR1_EASU_RCAS"]
    assert bal["unseen_srgd_ue5"]["psnr_rgb"] >= 41.5
    assert bal["unseen_srgd_ue5"]["flat_dc_mae_255"] <= 0.075
    for cat in (
        "unseen_srgd_ue5",
        "unseen_aaa_multi_no_aa",
        "unseen_aaa_multi_taa",
        "unseen_3d_hud_text",
        "unseen_2d_rpg",
    ):
        assert bal[cat]["psnr_rgb"] > nano[cat]["psnr_rgb"], f"Balanced v2 must beat Nano v2 on {cat}"
        assert bal[cat]["psnr_rgb"] > fsr[cat]["psnr_rgb"] + 0.5, f"Balanced v2 must beat FSR1 on {cat}"


def test_ally_x_v2_native_silicon_wg_zen5c_and_gamescope_pacing():
    bal_u = json.loads((ALLY_DIR / "unified_native_balanced_720p_v2.json").read_text())
    nano_u = json.loads((ALLY_DIR / "unified_native_nano_720p_v2.json").read_text())
    assert bal_u["vitisai_ep_active"] is True and bal_u["async_3slot"]["sustained_fps"] >= 70.0
    assert bal_u["async_3slot"]["gpu_budget_pct_at_60fps"] < 5.5
    assert nano_u["vitisai_ep_active"] is True and nano_u["async_3slot"]["sustained_fps"] >= 140.0

    wg = json.loads((ALLY_DIR / "wg_tuning_ab.json").read_text())
    assert wg["pixel_parity"]["wg16_vs_wg8_s0_max_abs_diff"] == 0
    assert wg["pixel_parity"]["wg16_vs_wg8_s15_max_abs_diff"] == 0
    assert wg["winning_wg"] == 16
    assert wg["summary_us"]["balanced_wg16_s0_mg0"]["comp_p50_us"] < wg["summary_us"]["balanced_wg8_s0_mg0"]["comp_p50_us"]

    z5c = json.loads((ALLY_DIR / "zen5c_pinning_ab.json").read_text())
    assert z5c["bal_pin"]["pinned_zen5c_cpus"] is not None
    assert z5c["bal_pin"]["daemon_avg_ms"] <= z5c["bal_nopin"]["daemon_avg_ms"] * 1.03
    assert z5c["nano_pin"]["daemon_avg_ms"] <= z5c["nano_nopin"]["daemon_avg_ms"] * 1.03

    gs = json.loads((ALLY_DIR / "gamescope_pacing_sweep.json").read_text())
    assert gs["balanced"]["45fps"]["over_fps_motion_gate"] is False
    assert gs["balanced"]["60fps"]["over_fps_motion_gate"] is False
    assert gs["balanced"]["90fps"]["over_fps_motion_gate"] is True
    assert gs["balanced"]["120fps"]["over_fps_motion_gate"] is True
    assert gs["balanced"]["120fps"]["p99_jitter_ms"] < 1.0
    for fps_k in ("45fps", "60fps", "90fps", "120fps"):
        assert gs["nano"][fps_k]["over_fps_motion_gate"] is False
        assert gs["nano"][fps_k]["skipped_pre_frames"] == 0

    e2e = json.loads((ALLY_DIR / "vklayer_e2e_verification.json").read_text())
    assert e2e["srgb_color_accuracy"]["srgb_pipelined_vs_gt_psnr_db"] >= 45.0
    assert e2e["srgb_color_accuracy"]["srgb_sync_vs_unified_max_abs_diff"] == 0
    assert e2e["live_decky_controls"]["bypass_npu_frames_delta"] == 0
    assert e2e["live_decky_controls"]["bypass_total_frames_delta"] >= 20
    assert e2e["live_decky_controls"]["reconnected_logged"] is True
    assert e2e["live_decky_controls"]["stage3_reconnected_nano"]["last_npu_ms"] < 8.0

    gs_sw = json.loads((ALLY_DIR / "gain_sharpness_sweep.json").read_text())
    for tag in ("test_srgd_ue5", "test_aaa_taa", "test_3d_hud"):
        assert len(gs_sw[tag]["grid"]) == 12
        def_row = [r for r in gs_sw[tag]["grid"] if r["res_gain"] == 1.0 and r["sharpness"] == 0.0][0]
        assert def_row["psnr_db"] > gs_sw[tag]["fsr1_baseline_psnr_db"]


def test_m3_hil_nas_xax60_u8io_and_concurrent_stress():
    p = U8_DIR / "s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx"
    assert p.exists(), f"Missing XAX60 u8io ONNX: {p}"
    assert p.stat().st_size < 1024 * 1024
    m = onnx.load(str(p))
    onnx.checker.check_model(m)
    assert m.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert m.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim] == [1, 360, 640, 12]
    assert [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim] == [1, 360, 640, 27]
    assert len([n for n in m.graph.node if n.op_type == "Clip"]) == 0
    used_inputs = {inp for n in m.graph.node for inp in n.input} | {o.name for o in m.graph.output}
    assert [init.name for init in m.graph.initializer if init.name not in used_inputs] == []
    meta = json.loads(p.with_suffix(".io_quant.json").read_text())
    assert meta.get("layout") == "NHWC"
    assert meta["output_quant"].get("vaip_neg_clip_stripped") is True

    hil = json.loads((ALLY_DIR / "xax_hil_nas_sweep.json").read_text())
    assert hil["selected_model"] == "hil_c64_b4"
    assert len(hil["candidates"]) >= 12
    sel = [c for c in hil["candidates"] if c.get("pareto_selected")]
    assert len(sel) == 1 and sel[0]["dpu_subgraph_count"] == 1 and sel[0]["cpu_fallback_ops"] == 0

    b = json.loads((RESULTS / "metrics_720p_large_benchmark.json").read_text())
    xax60 = b["results"]["s2d_xax60_xint8"]
    nano = b["results"]["s2d_nano_v2_xint8"]
    fsr = b["results"]["AMD_FSR1_EASU_RCAS"]
    assert xax60["mean_3d_psnr"] > nano["mean_3d_psnr"]
    assert xax60["mean_3d_psnr"] > fsr["mean_3d_psnr"] + 1.5

    f8 = json.loads((ALLY_DIR / "f8_stress_xax60.json").read_text())
    assert f8["pre_hygiene"]["podman_empty"] is True
    assert f8["post_hygiene"]["podman_empty"] is True
    assert f8["post_hygiene"]["gpu_dpm"] == "auto"
    c60 = [c for c in f8["cases"] if c["target_fps"] == 60 and c["autosr_on"]][0]
    assert c60["daemon_npu"]["npu_mean_ms"] <= 14.5
    assert c60["submits_per_frame"] == 1.0
    assert c60["trace"]["trace_reused_without_motion_gate"] == 0


