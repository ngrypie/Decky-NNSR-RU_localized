#!/usr/bin/env python3
"""Unit tests for candidate neural models, RepConv deploy fusion equivalence, and FSR 1 baseline."""

import copy
import pytest
import torch

from models import build_model
from models.baselines import FSR1Upscaler, InterpolateBaseline, Lanczos3Baseline
from models.complexity import profile_model_complexity


@pytest.mark.parametrize("scale_key,lr_hw", [("540p", (540, 960)), ("720p", (720, 1280)), ("900p", (900, 1600))])
def test_baselines_exact_1080p(scale_key, lr_hw):
    x = torch.rand(1, 3, lr_hw[0] // 4, lr_hw[1] // 4)
    thw = (1080 // 4, 1920 // 4)
    for m in [
        InterpolateBaseline("nearest"),
        InterpolateBaseline("bilinear"),
        InterpolateBaseline("bicubic"),
        Lanczos3Baseline(),
        FSR1Upscaler(rcas_stops=0.2, enable_rcas=True),
    ]:
        y = m(x, thw)
        assert y.shape == (1, 3, thw[0], thw[1])
        assert torch.isfinite(y).all()
        assert float(y.min()) >= -1e-5 and float(y.max()) <= 1.0 + 1e-5


@pytest.mark.parametrize(
    "model_name,scale_key,lr_hw",
    [
        ("fsrcnn_game_y", "720p", (64, 64)),
        ("repgamesr_small_y", "720p", (64, 64)),
        ("s2d_autosr_nano_y", "720p", (64, 64)),
        ("s2d_autosr_nano_rgb", "720p", (64, 64)),
        ("s2d_autosr_balanced_rgb", "720p", (64, 64)),
        ("s2d_autosr_xax60_rgb", "720p", (64, 64)),
        ("s2d_autosr_c32b10_rgb", "720p", (64, 64)),
        ("s2d_autosr_c64b5_rgb", "720p", (64, 64)),
        ("s2d_autosr_c64b6_rgb", "720p", (64, 64)),
        ("s2d_autosr_pro_rgb", "720p", (64, 64)),
        ("rfdn_game_rgb", "720p", (64, 64)),
        ("naf_teacher", "720p", (64, 64)),
        ("naf_teacher_dw3", "720p", (64, 64)),
        ("s2d_autosr_balanced_rgb", "540p", (64, 64)),
        ("s2d_autosr_balanced_rgb", "900p", (80, 80)),
        ("s2d_autosr_balanced_hybrid", "900p", (80, 80)),
    ],
)
def test_model_shapes_and_rep_fusion(model_name, scale_key, lr_hw):
    torch.manual_seed(0)
    m = build_model(model_name, scale_key=scale_key).eval()
    x = torch.rand(1, 3, lr_hw[0], lr_hw[1])
    with torch.no_grad():
        y_train = m(x)

    exp_h = {"540p": lr_hw[0] * 2, "720p": (lr_hw[0] * 3) // 2, "900p": (lr_hw[0] * 6) // 5}[scale_key]
    exp_w = {"540p": lr_hw[1] * 2, "720p": (lr_hw[1] * 3) // 2, "900p": (lr_hw[1] * 6) // 5}[scale_key]
    assert y_train.shape == (1, 3, exp_h, exp_w)
    assert torch.isfinite(y_train).all()

    if hasattr(m, "fuse_for_deploy"):
        m_dep = copy.deepcopy(m).fuse_for_deploy().eval()
        with torch.no_grad():
            y_dep = m_dep(x)
        max_diff = float((y_train - y_dep).abs().max())
        assert max_diff < 1e-4, f"RepConv fusion mismatch for {model_name}: max_diff={max_diff}"


def test_complexity_profiler_bandwidth_advantage():
    flat = build_model("repgamesr_small_y", scale_key="720p")
    s2d = build_model("s2d_autosr_nano_rgb", scale_key="720p")
    c_flat = profile_model_complexity(flat, (1, 3, 720, 1280))
    c_s2d = profile_model_complexity(s2d, (1, 3, 720, 1280))
    # S2D(2) cuts spatial resolution 4x -> strictly lower GMACs and peak INT8 activation footprint
    assert c_s2d["gmacs"] < c_flat["gmacs"] * 0.5
    assert c_s2d["peak_act_mb_int8"] < c_flat["peak_act_mb_int8"] * 0.5


def test_residual_limit_default_and_legacy_checkpoint_restore(tmp_path):
    from pathlib import Path
    from training.qat_finetune import QATS2DAutoSR

    m_new = build_model("s2d_autosr_c64b5_rgb", scale_key="720p")
    assert m_new.residual_limit == 0.25

    m_b6 = build_model("s2d_autosr_c64b6_rgb", scale_key="720p")
    assert m_b6.residual_limit == 0.25

    m_32b10 = build_model("s2d_autosr_c32b10_rgb", scale_key="720p")
    assert m_32b10.residual_limit == 0.25

    # QAT head_q.aq scale matches residual_limit (0.25 -> 2^-9, 0.5 -> 2^-8)
    m_025 = copy.deepcopy(m_new).fuse_for_deploy()
    q_025 = QATS2DAutoSR(m_025, act_e_min=-9)
    assert float(q_025.head_q.aq.scale.item()) == pytest.approx(2.0 ** (-9))
    assert q_025.stem_q.aq.e_min == -9

    m_050 = build_model("s2d_autosr_c64b5_rgb", scale_key="720p", residual_limit=0.5).fuse_for_deploy()
    q_050 = QATS2DAutoSR(m_050, act_e_min=-8)
    assert float(q_050.head_q.aq.scale.item()) == pytest.approx(2.0 ** (-8))
    assert q_050.stem_q.aq.e_min == -8

    # Legacy checkpoint without 'residual_limit' in config restores to 0.5
    import importlib.util
    from pathlib import Path

    legacy_ckpt_dir = Path(__file__).resolve().parents[1] / "checkpoints" / "s2d_nano_c64b2_rgb_720p_qat" / "best.pt"
    if legacy_ckpt_dir.exists():
        ck = torch.load(legacy_ckpt_dir, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        assert "residual_limit" not in cfg
        restored = build_model(cfg["model"], scale_key=cfg["scale"])
        restored.residual_limit = float(cfg.get("residual_limit", 0.5))
        restored.fuse_for_deploy()
        restored.load_state_dict(ck["ema"])
        assert restored.residual_limit == 0.5

    if importlib.util.find_spec("lpips") is not None:
        from benchmarks.evaluate_720p_large import load_fp32_model

        if legacy_ckpt_dir.exists():
            assert load_fp32_model(legacy_ckpt_dir, torch.device("cpu")).residual_limit == 0.5

        synth_m = build_model("s2d_autosr_nano_c32b4_rgb", scale_key="720p", residual_limit=0.5).fuse_for_deploy()
        synth_p = tmp_path / "legacy_best.pt"
        torch.save(
            {
                "step": 1,
                "ema": synth_m.state_dict(),
                "config": {"run_name": "legacy_test", "model": "s2d_autosr_nano_c32b4_rgb", "scale": "720p", "deploy_fused": True},
            },
            synth_p,
        )
        assert load_fp32_model(synth_p, torch.device("cpu")).residual_limit == 0.5

        synth_025 = build_model("s2d_autosr_c64b5_rgb", scale_key="720p", residual_limit=0.25).fuse_for_deploy()
        synth_p2 = tmp_path / "m2_best.pt"
        torch.save(
            {
                "step": 1,
                "ema": synth_025.state_dict(),
                "config": {
                    "run_name": "m2_test",
                    "model": "s2d_autosr_c64b5_rgb",
                    "scale": "720p",
                    "deploy_fused": True,
                    "base_mode": "catmull_rom_5tap",
                    "residual_limit": 0.25,
                },
            },
            synth_p2,
        )
        restored_025 = load_fp32_model(synth_p2, torch.device("cpu"))
        assert restored_025.residual_limit == 0.25
        assert restored_025.base_mode == "catmull_rom_5tap"


def test_naf_teacher_forward_features_and_bf16_ln(tmp_path):
    import importlib.util
    from models.naf_teacher import LayerNorm2d

    m = build_model("naf_teacher", scale_key="720p").eval()
    assert m.channels == 128
    assert m.base_mode == "catmull_rom_5tap"
    assert m.residual_limit == 0.5
    n_params = sum(p.numel() for p in m.parameters())
    assert 2_400_000 < n_params < 2_700_000

    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        pred = m(x)
        pred_f, taps = m.forward_with_features(x)
        res = m.forward_residual(x)

    assert pred.shape == (1, 3, 96, 96)
    assert pred_f.shape == (1, 3, 96, 96)
    assert res.shape == (1, 3, 96, 96)
    assert torch.isfinite(pred).all() and torch.isfinite(pred_f).all()
    assert float(pred.min()) >= 0.0 and float(pred.max()) <= 1.0
    assert float(res.abs().max()) <= m.residual_limit + 1e-6
    assert torch.allclose(pred, pred_f, atol=1e-5)
    assert len(taps) == 4
    for t in taps:
        assert t.shape == (1, 128, 32, 32)
        assert torch.isfinite(t).all()

    m_dw3 = build_model("naf_teacher_dw3", scale_key="720p").eval()
    assert m_dw3.dw_k == 3
    with torch.no_grad():
        p3, taps3 = m_dw3.forward_with_features(x)
    assert p3.shape == (1, 3, 96, 96)
    assert all(t.shape == (1, 128, 32, 32) for t in taps3)

    ln = LayerNorm2d(16).to(torch.bfloat16)
    xb = torch.randn(2, 16, 8, 8, dtype=torch.bfloat16)
    yb = ln(xb)
    assert yb.dtype == torch.bfloat16
    assert yb.shape == xb.shape
    assert torch.isfinite(yb).all()

    if importlib.util.find_spec("lpips") is not None:
        from benchmarks.evaluate_720p_large import load_fp32_model

        ck_p = tmp_path / "naf_teacher_best.pt"
        torch.save(
            {
                "step": 1,
                "ema": m.state_dict(),
                "config": {
                    "run_name": "naf_test",
                    "model": "naf_teacher",
                    "scale": "720p",
                    "base_mode": "catmull_rom_5tap",
                    "residual_limit": 0.5,
                },
            },
            ck_p,
        )
        restored = load_fp32_model(ck_p, torch.device("cpu"))
        assert restored.base_mode == "catmull_rom_5tap"
        assert restored.residual_limit == 0.5
        with torch.no_grad():
            assert torch.allclose(restored(x), pred, atol=1e-5)


def test_gaming_sr_loss_full_v3_and_backward_compat():
    from training.losses import GamingSRLoss

    loss_l1 = GamingSRLoss(mode="l1")
    loss_v2 = GamingSRLoss(mode="full")
    loss_v3 = GamingSRLoss(mode="full_v3")

    assert loss_v2.w_fft == pytest.approx(0.05)
    assert loss_v2.w_ring == 0.0 and loss_v2.w_pyr == 0.0 and not loss_v2.fft_band_weighted
    assert loss_v3.w_fft == pytest.approx(0.06)
    assert loss_v3.w_ring == pytest.approx(0.15)
    assert loss_v3.w_pyr == pytest.approx(0.15)
    assert loss_v3.fft_band_weighted is True
    assert loss_v3.vgg is None

    pred = torch.rand(2, 3, 64, 64, requires_grad=True)
    target = torch.rand(2, 3, 64, 64)
    pred_next = torch.rand(2, 3, 64, 64, requires_grad=True)
    target_next = torch.rand(2, 3, 64, 64)
    has_temp = torch.tensor([1, 0], dtype=torch.uint8)

    l1_tot, l1_parts = loss_l1(pred, target)
    assert set(l1_parts.keys()) == {"l1"} and torch.isfinite(l1_tot)

    v2_tot, v2_parts = loss_v2(pred, target, pred_next, target_next, has_temp)
    assert set(v2_parts.keys()) == {"charb", "grad", "fft", "dc", "temp"}
    assert torch.isfinite(v2_tot) and float(v2_tot.detach()) > 0.0

    v3_tot, v3_parts = loss_v3(pred, target, pred_next, target_next, has_temp)
    assert set(v3_parts.keys()) == {"charb", "grad", "fft", "dc", "ring", "pyr", "temp"}
    assert torch.isfinite(v3_tot) and float(v3_tot.detach()) > 0.0

    v3_tot.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum()) > 0.0


def test_repdbb_ecb_3x3_and_5x5_fusion_and_differentiable_weights():
    from models.rep_blocks import RepConv3x3, RepDBB5x5, RepDBBECB3x3

    torch.manual_seed(17)
    for cls, exp_rf in [(RepConv3x3, 2), (RepDBBECB3x3, 2), (RepDBB5x5, 4)]:
        for ic, oc in [(12, 64), (64, 64)]:
            m = cls(ic, oc, act=True).eval()
            assert m.rf_delta == exp_rf
            if cls is not RepConv3x3 and ic == oc:
                assert torch.allclose(m.gamma.detach(), torch.full((oc,), 0.5))

            x = torch.randn(2, ic, 16, 16)
            with torch.no_grad():
                y_train = m(x)
            m_dep = copy.deepcopy(m).fuse_for_deploy().eval()
            assert m_dep.deploy is True
            assert hasattr(m_dep, "fused_conv")
            with torch.no_grad():
                y_deploy = m_dep(x)
            diff = float((y_train - y_deploy).abs().max())
            assert diff < 1e-5, f"{cls.__name__} ({ic}->{oc}) fusion diff={diff}"

            # Differentiable get_fused_weight must match fused_conv.weight and backprop into all weight/scale/gamma params
            w_diff_able = m.get_fused_weight()
            assert float((w_diff_able - m_dep.fused_conv.weight).abs().max()) < 1e-6
            m.train()
            m.get_fused_weight().pow(2).mean().backward()
            for pname, p in m.named_parameters():
                if not pname.endswith("bias"):
                    assert p.grad is not None, f"Missing grad on {cls.__name__}.{pname}"


def test_m4_s2d_and_unet_registry_param_counts_and_fusion():
    from models import list_models

    names = list_models()
    assert "s2d_c64b2_k5_repdbb_rgb" in names
    assert "unet_perf_repdbb" in names
    assert "unet_quality_repdbb" in names

    expected_s2d_params = {
        "s2d_c64b1_rgb": 59483,
        "s2d_c64b1_repdbb_rgb": 59483,
        "s2d_autosr_nano_c32b4_rgb": 48283,
        "s2d_c32b4_repdbb_rgb": 48283,
        "s2d_autosr_nano_c64b2_rgb": 96411,
        "s2d_c64b2_repdbb_rgb": 96411,
        "s2d_c64b2_k5_rgb": 161947,
        "s2d_c64b2_k5_repdbb_rgb": 161947,
        "s2d_c64b3_rgb": 133339,
        "s2d_c64b3_repdbb_rgb": 133339,
        "s2d_c64b3_k5_rgb": 198875,
        "s2d_c64b3_k5_repdbb_rgb": 198875,
    }
    expected_unet_params = {
        "unet_perf": 373467,
        "unet_perf_repdbb": 373467,
        "unet_quality": 1443227,
        "unet_quality_repdbb": 1443227,
        "unet_qual_4lvl_c32_32_96_160_pre3x3": 1099931,
        "unet_qual_4lvl_c32_32_96_160_pre3x3_repdbb": 1099931,
    }

    torch.manual_seed(3)
    x = torch.rand(1, 3, 64, 64)
    x_s2d = torch.rand(1, 12, 32, 32)
    for mname, exp_p in {**expected_s2d_params, **expected_unet_params}.items():
        m = build_model(mname, scale_key="720p").eval()
        c = profile_model_complexity(m, (1, 3, 720, 1280))
        assert c["params"] == exp_p, f"{mname}: expected {exp_p}, got {c['params']}"
        with torch.no_grad():
            y_train = m(x)
        m_dep = copy.deepcopy(m).fuse_for_deploy().eval()
        with torch.no_grad():
            y_dep = m_dep(x)
        assert float((y_train - y_dep).abs().max()) < 1e-4
        core = copy.deepcopy(m).export_core().eval()
        with torch.no_grad():
            y_core = core(x_s2d)
        assert y_core.shape == (1, 27, 32, 32)
        assert float(y_core.abs().max()) <= m.residual_limit + 1e-6


def test_qat_unet_and_s2d_k5_plus_distill_multiscale_adapters():
    from training.distill_720p import (
        build_multiscale_adapters,
        compute_act_range_loss,
        compute_distill_feature_losses,
        compute_weight_range_loss,
    )
    from training.qat_finetune import QATS2DAutoSR, QATUNetAutoSR, build_qat_model

    teacher = build_model("naf_teacher", scale_key="720p").eval()
    lr = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        _, t_feats = teacher.forward_with_features(lr)

    for mname, exp_qat_cls in [
        ("s2d_c64b2_k5_rgb", QATS2DAutoSR),
        ("s2d_c64b2_k5_repdbb_rgb", QATS2DAutoSR),
        ("unet_perf_repdbb", QATUNetAutoSR),
    ]:
        m = build_model(mname, scale_key="720p", residual_limit=0.25)
        adapters = build_multiscale_adapters(m, teacher.channels, torch.device("cpu"))
        s_pred, s_feats = m.forward_with_features(lr)
        domain = torch.tensor([0, 1], dtype=torch.uint8)
        kd_w = torch.where(domain == 0, torch.ones(2), torch.zeros(2))
        l_at, l_feat = compute_distill_feature_losses(s_feats, t_feats, adapters, sample_weights=kd_w)
        l_rw = compute_weight_range_loss(m, w_limit=0.92)
        l_ra = compute_act_range_loss(s_feats, act_limit=1.85)
        tot = s_pred.mean() + l_at + l_feat + l_rw + l_ra
        assert torch.isfinite(tot)
        tot.backward()

        m_fused = copy.deepcopy(m).fuse_for_deploy()
        qm = build_qat_model(m_fused, act_e_min=-9)
        assert isinstance(qm, exp_qat_cls)
        assert float(qm.head_q.aq.scale.item()) == pytest.approx(2.0 ** (-9))
        qm.calibrate_batch(lr)
        q_pred, q_feats = qm.forward_with_features(lr)
        assert q_pred.shape == (2, 3, 96, 96)
        assert len(q_feats) == 4
        q_pred.mean().backward()
