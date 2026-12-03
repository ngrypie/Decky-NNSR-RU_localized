#!/usr/bin/env python3
"""Automated verification tests for exported ONNX, Quark XINT8, offline XDNA 2 npu2 binaries, and Gamescope SPIR-V shaders."""

import json
from pathlib import Path
import numpy as np
import onnx
import pytest

REPO = Path("/mnt/d/Bazzite-NPU")


def test_gamescope_spirv_shaders_exist_and_valid():
    for name in (
        "cs_autosr_pre_s2d.comp.spv",
        "cs_autosr_composite.comp.spv",
        "cs_autosr_pre_s2d_u8.comp.spv",
        "cs_autosr_composite_u8_d2s.comp.spv",
        "cs_autosr_composite_u8_d2s_r10a2.comp.spv",
    ):
        p = REPO / "deployment" / "gamescope" / "shaders" / name
        assert p.exists(), f"Missing compiled SPIR-V shader: {p}"
        data = p.read_bytes()
        assert len(data) > 512
        # SPIR-V little-endian magic number 0x07230203
        assert data[:4] == b"\x03\x02\x23\x07", f"Invalid SPIR-V magic in {p}"


def test_nhwc_u8io_conversion_and_infer_input_spec(tmp_path: Path):
    import onnxruntime as ort
    from deployment.quantize_npu import infer_input_spec
    from deployment.strip_io_qdq import convert_u8io_to_nhwc, strip_outer_qdq

    # infer_input_spec handles both NCHW and NHWC 4D shapes
    assert infer_input_spec([1, 12, 360, 640], "720p") == (2, False)
    assert infer_input_spec([1, 360, 640, 12], "720p") == (2, False)
    assert infer_input_spec([1, 360, 640, 4], "720p") == (2, True)

    src_xint8 = REPO / "deployment" / "onnx" / "npu_u8io" / "s2d_nano_rgb_720p_v2_pureconv_xint8.onnx"
    if not src_xint8.exists():
        pytest.skip("v2 nano xint8 source ONNX not present")

    out_nchw = tmp_path / "nano_nchw_u8io.onnx"
    out_nhwc = tmp_path / "nano_nhwc_u8io.onnx"
    meta_nchw = strip_outer_qdq(src_xint8, out_nchw, nhwc=False)
    meta_nhwc = strip_outer_qdq(src_xint8, out_nhwc, nhwc=True)
    assert meta_nchw["layout"] == "NCHW"
    assert meta_nhwc["layout"] == "NHWC"

    m_nhwc = onnx.load(str(out_nhwc))
    assert [d.dim_value for d in m_nhwc.graph.input[0].type.tensor_type.shape.dim] == [1, 360, 640, 12]
    assert [d.dim_value for d in m_nhwc.graph.output[0].type.tensor_type.shape.dim] == [1, 360, 640, 27]

    # Idempotency check
    _, changed_again = convert_u8io_to_nhwc(m_nhwc)
    assert changed_again is False

    # Bit-exact CPU ORT parity between NCHW and NHWC u8io
    rng = np.random.default_rng(7)
    x_nchw = rng.integers(0, 256, size=(1, 12, 360, 640), dtype=np.uint8)
    x_nhwc = np.ascontiguousarray(np.transpose(x_nchw, (0, 2, 3, 1)))
    y_nchw = ort.InferenceSession(str(out_nchw), providers=["CPUExecutionProvider"]).run(None, {"s2d_input": x_nchw})[0]
    y_nhwc = ort.InferenceSession(str(out_nhwc), providers=["CPUExecutionProvider"]).run(None, {"s2d_input": x_nhwc})[0]
    assert np.array_equal(y_nhwc, np.transpose(y_nchw, (0, 2, 3, 1)))


def test_offline_xdna2_npu2_iron_artifacts():
    art = REPO / "deployment" / "compile_xdna2" / "artifacts"
    assert (art / "autosr_conv3x3_relu_i8.o").exists()
    elf = art / "autosr_stage_npu2.elf"
    pdi = art / "main.pdi"
    insts = art / "insts.bin"
    assert elf.exists() and elf.read_bytes()[:4] == b"\x7fELF"
    assert pdi.exists() and pdi.stat().st_size > 1000
    assert insts.exists() and insts.stat().st_size > 100
    summary = json.loads((art / "compile_summary.json").read_text())
    assert summary["compiled_offline_without_npu"] is True


def test_native_dmabuf_benchmark_binary():
    b = REPO / "deployment" / "native_bench" / "build" / "vk_dmabuf_npu_bench"
    assert b.exists() and b.stat().st_size > 10000


def test_exported_onnx_and_xint8_models():
    onnx_dir = REPO / "deployment" / "onnx"
    fp32_models = sorted(onnx_dir.glob("*_fp32.onnx"))
    xint8_models = sorted(onnx_dir.glob("*_xint8.onnx"))
    if not fp32_models:
        pytest.skip("ONNX models not yet exported")
    assert len(fp32_models) >= 3
    assert len(xint8_models) >= 3

    for p in fp32_models + xint8_models:
        m = onnx.load(str(p))
        onnx.checker.check_model(m)
        ops = {n.op_type for n in m.graph.node}
        assert "Conv" in ops
        if "unet" not in p.name.lower():
            assert "Resize" not in ops, f"Unexpected Resize op in pure-NPU model {p.name}"
        if "xint8" in p.name:
            assert "QuantizeLinear" in ops and "DequantizeLinear" in ops, f"Missing QDQ nodes in {p.name}"


def test_golden_test_vectors():
    vec_dir = REPO / "deployment" / "test_vectors"
    vecs = sorted(vec_dir.glob("*_golden.npz"))
    if not vecs:
        pytest.skip("Golden test vectors not yet generated")
    for vp in vecs:
        d = np.load(vp)
        for key in ("lr_3d", "s2d_3d", "fp32_res_3d", "hr_3d", "lr_2d", "s2d_2d", "fp32_res_2d", "hr_2d"):
            assert key in d, f"Missing key {key} in {vp.name}"
            assert np.isfinite(d[key]).all()


def test_export_onnx_restores_legacy_05_and_025_residual_limit(tmp_path: Path):
    import torch
    from deployment.export_onnx import export_run
    from models import build_model

    for label, cfg_extra, exp_limit in [
        ("legacy_no_key", {}, 0.5),
        ("m2_025", {"residual_limit": 0.25, "base_mode": "catmull_rom_5tap"}, 0.25),
    ]:
        m = build_model("s2d_autosr_nano_c32b4_rgb", scale_key="720p", residual_limit=exp_limit).fuse_for_deploy()
        ckpt_p = tmp_path / f"{label}.pt"
        cfg = {
            "run_name": f"test_{label}",
            "model": "s2d_autosr_nano_c32b4_rgb",
            "scale": "720p",
            "deploy_fused": True,
            **cfg_extra,
        }
        torch.save({"step": 1, "ema": m.state_dict(), "config": cfg}, ckpt_p)
        res = export_run(
            ckpt_p,
            tmp_path / "onnx",
            tmp_path / "vecs",
            REPO / "datasets" / "manifests",
        )
        pure_info = [e for e in res["exports"] if e["kind"] == "npu_pureconv"][0]
        om = onnx.load(pure_info["onnx_path"])
        clip_nodes = [n for n in om.graph.node if n.op_type == "Clip"]
        assert len(clip_nodes) == 1
        # Check Clip min/max constant/initializer values
        init_map = {init.name: onnx.numpy_helper.to_array(init) for init in om.graph.initializer}
        for n in om.graph.node:
            if n.op_type == "Constant" and n.output:
                for attr in n.attribute:
                    if attr.name == "value":
                        init_map[n.output[0]] = onnx.numpy_helper.to_array(attr.t)
        cmin = float(init_map[clip_nodes[0].input[1]])
        cmax = float(init_map[clip_nodes[0].input[2]])
        assert cmin == pytest.approx(-exp_limit)
        assert cmax == pytest.approx(exp_limit)


def test_export_onnx_unet_and_repdbb_s2d_k5(tmp_path: Path):
    import torch
    from deployment.export_onnx import export_run
    from models import build_model

    for model_name, expect_resize in [
        ("unet_perf_repdbb", True),
        ("s2d_c64b2_k5_repdbb_rgb", False),
    ]:
        m = build_model(model_name, scale_key="720p", residual_limit=0.25, base_mode="catmull_rom_5tap").fuse_for_deploy()
        ckpt_p = tmp_path / f"{model_name}.pt"
        cfg = {
            "run_name": f"test_{model_name}",
            "model": model_name,
            "scale": "720p",
            "deploy_fused": True,
            "residual_limit": 0.25,
            "base_mode": "catmull_rom_5tap",
        }
        torch.save({"step": 1, "ema": m.state_dict(), "config": cfg}, ckpt_p)
        res = export_run(
            ckpt_p,
            tmp_path / "onnx",
            tmp_path / "vecs",
            REPO / "datasets" / "manifests",
        )
        pure_info = [e for e in res["exports"] if e["kind"] == "npu_pureconv"][0]
        om = onnx.load(pure_info["onnx_path"])
        onnx.checker.check_model(om)
        ops = {n.op_type for n in om.graph.node}
        assert ("Resize" in ops) is expect_resize
        clip_nodes = [n for n in om.graph.node if n.op_type == "Clip"]
        assert len(clip_nodes) == 1
        d = np.load(pure_info["golden_npz"])
        for key in ("lr_3d", "s2d_3d", "fp32_res_3d", "hr_3d", "lr_2d", "s2d_2d", "fp32_res_2d", "hr_2d"):
            assert key in d and np.isfinite(d[key]).all()
