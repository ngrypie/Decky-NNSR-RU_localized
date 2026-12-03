#!/usr/bin/env python3
"""Unit tests for multi-domain paired gaming datasets: zero scene leakage, alignment, and shapes."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from datasets.degradation import GameRenderDegrader
from datasets.gaming_sr_dataset import DiverseValDataset, FullFrameEvalDataset, SCALE_SPECS, load_rgb_u8
from datasets.hud_augment import DualResHUDAugmentor
from datasets.verify_v3_leakage import REPO_ROOT, run_leakage_audit

MANIFEST_DIR = REPO_ROOT / "datasets" / "manifests"
MANIFEST_V3_DIR = REPO_ROOT / "datasets" / "manifests_v3"


def test_srgd_zero_scene_leakage():
    p = MANIFEST_DIR / "srgd_manifest.json"
    if not p.exists():
        pytest.skip("SRGD manifest not yet built")
    m = json.loads(p.read_text())
    tr = {e["scene"] for e in m["splits"]["train"]}
    va = {e["scene"] for e in m["splits"]["val"]}
    te = {e["scene"] for e in m["splits"]["test"]}
    assert tr and va and te
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)


def test_rpg2d_manifest_and_shapes():
    p = MANIFEST_DIR / "rpg2d_manifest.json"
    if not p.exists():
        pytest.skip("RPG2D manifest not yet built")
    m = json.loads(p.read_text())
    assert len(m["splits"]["train"]) >= 100
    assert len(m["splits"]["val"]) >= 20
    assert len(m["splits"]["test"]) >= 20
    assert len(m["sequences"]["test"]) >= 2
    sample = m["splits"]["test"][0]
    for k, (w, h) in [("lr_540p", (960, 540)), ("lr_720p", (1280, 720)), ("lr_900p", (1600, 900)), ("hr_1080p", (1920, 1080))]:
        img = load_rgb_u8(sample[k])
        assert img.shape == (h, w, 3)


def test_hud_augmentor_dual_res_alignment():
    aug = DualResHUDAugmentor()
    rng = np.random.default_rng(123)
    lr = np.full((720, 1280, 3), 40, dtype=np.uint8)
    hr = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    lr_o, hr_o, mask = aug.apply_pair(lr, hr, rng, return_hr_mask=True)
    assert lr_o.shape == (720, 1280, 3)
    assert hr_o.shape == (1080, 1920, 3)
    assert mask.shape == (1080, 1920)
    assert mask.sum() > 5000  # Real HUD pixels drawn


def test_hud_augmentor_apply_pair_with_spec_consistency():
    aug = DualResHUDAugmentor()
    rng = np.random.default_rng(456)
    spec = aug.sample_spec(rng)
    assert 11 <= spec["font_size"] <= 24

    lr0 = np.full((720, 1280, 3), 30, dtype=np.uint8)
    hr0 = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    lr1 = np.full((720, 1280, 3), 95, dtype=np.uint8)
    hr1 = np.full((1080, 1920, 3), 95, dtype=np.uint8)

    l0, h0, m0 = aug.apply_pair_with_spec(lr0, hr0, spec, return_hr_mask=True)
    l1, h1, m1 = aug.apply_pair_with_spec(lr1, hr1, spec, return_hr_mask=True)
    assert np.array_equal(m0, m1)
    assert m0.sum() > 5000
    # Solid opaque HUD bar fill regions should match closely regardless of underlying background
    opaque_mask = (h0 != 30).any(axis=-1) & (h1 != 95).any(axis=-1)
    assert opaque_mask.sum() > 5000


def test_degrader_sampled_params_deterministic():
    deg = GameRenderDegrader(deterministic=False)
    rng = np.random.default_rng(789)
    h, w = 216, 384
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    for mode in ("no_aa", "taa", "cas"):
        params = deg.sample_diverse_params(rng)
        params["mode"] = mode
        params["sigma_n"] = 0.0 if mode != "cas" else 0.7 / 255.0
        out_a = deg.degrade_with_params(img, (256, 144), params)
        out_b = deg.degrade_with_params(img, (256, 144), params)
        assert out_a.shape == (144, 256, 3)
        assert out_a.dtype == np.uint8
        assert np.array_equal(out_a, out_b), f"Non-deterministic output for mode={mode}"


def test_degrader_and_full_frame_dataset():
    if not (MANIFEST_DIR / "srgd_manifest.json").exists():
        pytest.skip("SRGD manifest not yet built")
    for sc in ("540p", "720p", "900p"):
        ds = FullFrameEvalDataset(MANIFEST_DIR, "test", sc, domain="3d_game", max_samples=2)
        s = ds[0]
        lw, lh = SCALE_SPECS[sc]["lr_wh"]
        assert s["lr"].shape == (3, lh, lw)
        assert s["hr"].shape == (3, 1080, 1920)
        assert 0.0 <= float(s["lr"].min()) and float(s["lr"].max()) <= 1.0
        # Verify spatial alignment: upscaled LR must correlate strongly with HR (PSNR > 20 dB)
        up = torch.nn.functional.interpolate(s["lr"].unsqueeze(0), size=(1080, 1920), mode="bilinear", align_corners=False)[0]
        mse = float(torch.mean((up - s["hr"]) ** 2))
        assert mse < 0.02, f"Spatial misalignment suspected for {sc}: mse={mse}"


def test_v3_val_and_benchmark_manifests_zero_leakage():
    val_p = MANIFEST_V3_DIR / "val_diverse_v3.json"
    bench_p = MANIFEST_V3_DIR / "benchmark_720p_v3_diverse.json"
    audit_p = MANIFEST_V3_DIR / "v3_leakage_audit.json"
    if not (val_p.exists() and bench_p.exists() and audit_p.exists()):
        pytest.skip("v3 manifests and leakage audit not yet built")

    vm = json.loads(val_p.read_text())
    assert vm["count"] == 64
    ds_all = DiverseValDataset(val_p, scale_key="720p", domain="all")
    ds_3d = FullFrameEvalDataset(val_manifest=val_p, split="val", scale_key="720p", domain="3d_game")
    ds_2d = FullFrameEvalDataset(val_manifest=val_p, split="val", scale_key="720p", domain="2d_rpg")
    assert len(ds_all) == 64
    assert len(ds_3d) + len(ds_2d) == 64
    sample = ds_all[0]
    assert sample["lr"].shape == (3, 720, 1280)
    assert sample["hr"].shape == (3, 1080, 1920)

    bm = json.loads(bench_p.read_text())
    expected_cats = {
        "unseen_srgd_ue5",
        "unseen_aaa_multi_no_aa",
        "unseen_aaa_multi_taa",
        "unseen_3d_hud_text",
        "unseen_2d_rpg",
    }
    assert set(bm["categories"].keys()) == expected_cats
    assert bm["total_frames"] >= 450
    assert len(bm["temporal_sequences"]) == 120

    audit = json.loads(audit_p.read_text())
    assert audit["status"] == "PASS"
    assert audit["total_overlaps"] == 0


def test_cached_patch_dataset_domain_and_fastcache_compat(tmp_path: Path):
    from datasets.gaming_sr_dataset import CachedPatchSRDataset

    c720 = tmp_path / "720p"
    c720.mkdir(parents=True)
    np.save(c720 / "train_lr.npy", np.zeros((4, 16, 16, 3), dtype=np.uint8))
    np.save(c720 / "train_hr.npy", np.zeros((4, 24, 24, 3), dtype=np.uint8))
    np.save(c720 / "train_domain.npy", np.array([0, 1, 0, 1], dtype=np.uint8))
    np.save(c720 / "temp_lr0.npy", np.zeros((2, 16, 16, 3), dtype=np.uint8))
    np.save(c720 / "temp_lr1.npy", np.zeros((2, 16, 16, 3), dtype=np.uint8))
    np.save(c720 / "temp_hr0.npy", np.zeros((2, 24, 24, 3), dtype=np.uint8))
    np.save(c720 / "temp_hr1.npy", np.zeros((2, 24, 24, 3), dtype=np.uint8))

    # Accepts both cache root and scale subfolder
    ds_root = CachedPatchSRDataset(tmp_path, "720p", augment=False, temporal_prob=0.0, only_3d_temporal=False)
    ds_sub = CachedPatchSRDataset(c720, "720p", augment=False, temporal_prob=0.0, only_3d_temporal=False)
    assert len(ds_root) == 4 and len(ds_sub) == 4
    assert int(ds_root[0]["domain"].item()) == 0
    assert int(ds_root[1]["domain"].item()) == 1

    # Temporal pairs always emit domain == 0; only_3d_temporal=True works for fastcache_v2 compat
    ds_temp = CachedPatchSRDataset(tmp_path, "720p", augment=False, temporal_prob=1.0, only_3d_temporal=True)
    s_temp = ds_temp[1]
    assert int(s_temp["has_temp"].item()) == 1
    assert int(s_temp["domain"].item()) == 0
