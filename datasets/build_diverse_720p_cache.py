#!/usr/bin/env python3
"""Build multi-engine 720p -> 1080p v2 training patch cache (56,000 high-entropy patches + 3,000 temporal pairs),
strict zero-leakage 471-frame unseen 1080p benchmark manifest (+ 120 temporal pairs),
and 64-frame diverse 3D-calibrated Quark XINT8 calibration manifest.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import time
from pathlib import Path
from typing import List, Set, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from datasets.degradation import GameRenderDegrader
from datasets.hud_augment import DualResHUDAugmentor

REPO = Path("/mnt/d/Bazzite-NPU")
RAW_V2 = REPO / "datasets" / "raw_v2"
OLD_MANIFESTS = REPO / "datasets" / "manifests"
OUT_CACHE = (Path.home() / ".cache/autosr_fastcache_v2/720p")
OUT_MANIFESTS = REPO / "datasets" / "manifests_v2"
OUT_BENCH_DIR = REPO / "datasets" / "unseen_bench_720p_v2"
OUT_CALIB_DIR = REPO / "datasets" / "calib_720p_v2"

LR_P, HR_P = 128, 192
LR_WH = (1280, 720)
HR_WH = (1920, 1080)

# STRICT ZERO-LEAKAGE SPLIT: Prey + NFS_Payback + SuperScale shard 5 + GameIR Town05 test are NEVER used in training!
KIM_TRAIN_GAMES = [
    "The_Ascent",
    "RE4",
    "Hardspace_Shipbreaker",
    "The_Outer_Worlds",
    "SOTTR",
    "Metro_Exodus",
    "Dead_Space_2023",
]
KIM_STYLIZED_GAMES = ["The_Ascent", "Hardspace_Shipbreaker", "The_Outer_Worlds"]
KIM_TEST_GAMES = ["Prey", "NFS_Payback"]


def load_rgb_path(p: Path) -> np.ndarray:
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_parquet_img(cell) -> np.ndarray:
    if isinstance(cell, dict):
        b = cell.get("bytes")
    else:
        b = cell
    arr = np.frombuffer(b, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.array(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


def resize_to_1080p_cover(img: np.ndarray) -> np.ndarray:
    """Resize/crop any high-res frame to crisp 1920x1080 without distortion."""
    h, w = img.shape[:2]
    if (w, h) == HR_WH:
        return img
    scale = max(HR_WH[0] / float(w), HR_WH[1] / float(h))
    nw = max(HR_WH[0], int(round(w * scale)))
    nh = max(HR_WH[1], int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    y0 = (nh - HR_WH[1]) // 2
    x0 = (nw - HR_WH[0]) // 2
    return resized[y0 : y0 + HR_WH[1], x0 : x0 + HR_WH[0]]


def grad_energy(patch_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.abs(gx) + np.abs(gy)))


def pick_high_entropy_crop(img: np.ndarray, crop_sz: int, rng: np.random.Generator, n_cands: int = 5) -> np.ndarray:
    h, w = img.shape[:2]
    if h < crop_sz or w < crop_sz:
        scale = max(crop_sz / float(h), crop_sz / float(w)) * 1.05
        img = cv2.resize(img, (int(math.ceil(w * scale)), int(math.ceil(h * scale))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    best_patch = None
    best_score = -1.0
    for _ in range(n_cands):
        y = int(rng.integers(0, h - crop_sz + 1))
        x = int(rng.integers(0, w - crop_sz + 1))
        cand = img[y : y + crop_sz, x : x + crop_sz]
        sc = grad_energy(cand)
        if sc > best_score:
            best_score = sc
            best_patch = cand
    return best_patch


def list_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def collect_parquet_hr_bytes(
    pq_paths: List[Path], col_name: str, exclude_source_ids: Set[int] | None = None
) -> List[bytes]:
    blobs: List[bytes] = []
    for p in pq_paths:
        cols = [col_name]
        if exclude_source_ids:
            cols.append("source_id")
        table = pq.read_table(p, columns=cols)
        col = table[col_name].to_pylist()
        sids = table["source_id"].to_pylist() if exclude_source_ids else None
        for idx, item in enumerate(col):
            if sids is not None and int(sids[idx]) in exclude_source_ids:
                continue
            if isinstance(item, dict) and item.get("bytes"):
                blobs.append(item["bytes"])
            elif isinstance(item, (bytes, bytearray)):
                blobs.append(bytes(item))
    return blobs


def collect_parquet_source_ids(pq_paths: List[Path]) -> Set[int]:
    sids: Set[int] = set()
    for p in pq_paths:
        table = pq.read_table(p, columns=["source_id"])
        for s in table["source_id"].to_pylist():
            sids.add(int(s))
    return sids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests-only", action="store_true", help="Rebuild benchmark & calib manifests only (keep existing 56K cache)")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force full 56K training patch cache rebuild")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(2026)
    degrader = GameRenderDegrader(deterministic=False)
    det_degrader = GameRenderDegrader(deterministic=True)
    hud_aug = DualResHUDAugmentor()

    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    OUT_MANIFESTS.mkdir(parents=True, exist_ok=True)
    OUT_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CALIB_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Discover strict train vs unseen test pools (ZERO LEAKAGE!)
    # ------------------------------------------------------------------
    srgd = json.loads((OLD_MANIFESTS / "srgd_manifest.json").read_text())
    rpg2d = json.loads((OLD_MANIFESTS / "rpg2d_manifest.json").read_text())

    srgd_train_paths = [Path(e["hr_1080p"]) for e in srgd["splits"]["train"]]
    srgd_test_entries = srgd["splits"]["test"]
    rpg_train_entries = rpg2d["splits"]["train"]
    rpg_test_entries = rpg2d["splits"]["test"]

    kim_train_paths: List[Path] = []
    kim_stylized_paths: List[Path] = []
    for g in KIM_TRAIN_GAMES:
        imgs = list_images(RAW_V2 / "kim_8k_aaa" / g)
        kim_train_paths.extend(imgs)
        if g in KIM_STYLIZED_GAMES:
            kim_stylized_paths.extend(imgs)

    kim_prey_paths = list_images(RAW_V2 / "kim_8k_aaa" / "Prey")
    kim_nfs_paths = list_images(RAW_V2 / "kim_8k_aaa" / "NFS_Payback")
    zovda_4k_paths = list_images(RAW_V2 / "zovda_4k_benchmark") if (RAW_V2 / "zovda_4k_benchmark").exists() else []

    gameir_train_paths = list_images(RAW_V2 / "gameir_sr" / "train")
    gameir_test_paths = list_images(RAW_V2 / "gameir_sr" / "test")

    ss_all = sorted((RAW_V2 / "kim_superscale" / "data").glob("*.parquet"))
    ss_train_pqs = ss_all[:5]   # shards 0..4 strictly for train (native 192x192 patches from 512x512!)
    ss_test_pqs = ss_all[5:6]   # shard 5 filtered strictly by source_id not in train (zero boundary leakage!)
    ss_train_sids = collect_parquet_source_ids(ss_train_pqs) if ss_train_pqs else set()
    lsdir_pqs = sorted((RAW_V2 / "lsdir_natural" / "data").glob("*.parquet"))

    print(
        f"[pools] kim_train={len(kim_train_paths)}, kim_stylized={len(kim_stylized_paths)}, "
        f"kim_test=(Prey:{len(kim_prey_paths)}, NFS:{len(kim_nfs_paths)}, Zovda4K:{len(zovda_4k_paths)}), "
        f"gameir_train={len(gameir_train_paths)}, gameir_test={len(gameir_test_paths)}, "
        f"srgd_train={len(srgd_train_paths)}, srgd_test={len(srgd_test_entries)}, "
        f"rpg_train={len(rpg_train_entries)}, rpg_test={len(rpg_test_entries)}",
        flush=True,
    )

    need_cache = args.rebuild_cache or (not args.manifests_only and not (OUT_CACHE / "meta.json").exists())
    ss_train_blobs = collect_parquet_hr_bytes(ss_train_pqs, "hr") if need_cache else []
    ss_test_blobs = collect_parquet_hr_bytes(ss_test_pqs, "hr", exclude_source_ids=ss_train_sids) if need_cache else []
    lsdir_blobs = collect_parquet_hr_bytes(lsdir_pqs, "image") if need_cache else []
    if need_cache:
        print(f"[parquet] SuperScale train={len(ss_train_blobs)}, test(strict sid>{max(ss_train_sids)})={len(ss_test_blobs)}, LSDIR={len(lsdir_blobs)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Build 471-frame STRICTLY UNSEEN, 100% NATIVE >=1080p benchmark + 120 temporal pairs
    #    ZERO SuperScale 512x512 upscaled synthetic GT, ZERO source_id=88 boundary leakage!
    # ------------------------------------------------------------------
    print("=== [1/3] Materializing 471-frame native >=1080p unseen benchmark + 120 temporal pairs ===", flush=True)
    # Remove any legacy SuperScale 512->1080p synthetic files & stale HUD frames referencing them
    for sub in ("aaa_no_aa", "aaa_taa"):
        for kind in ("hr_1080p", "lr_720p"):
            d = OUT_BENCH_DIR / sub / kind
            if d.exists():
                for old_p in d.glob("superscale5_*.png"):
                    old_p.unlink()
    if (OUT_BENCH_DIR / "hud_3d").exists():
        for kind in ("hr_1080p", "lr_720p", "mask_1080p"):
            d = OUT_BENCH_DIR / "hud_3d" / kind
            if d.exists():
                for old_p in d.glob("hud_aaa_*.png"):
                    old_p.unlink()

    bench_no_aa = []
    bench_taa = []
    bench_hud = []

    def _load_native_ge1080p(p: Path) -> np.ndarray:
        raw = load_rgb_path(p)
        assert raw.shape[0] >= HR_WH[1] and raw.shape[1] >= HR_WH[0], (
            f"Refusing <1080p benchmark frame {p} ({raw.shape[1]}x{raw.shape[0]})!"
        )
        return resize_to_1080p_cover(raw)

    def _save_bench_frame(img_1080: np.ndarray, subdir: str, name: str, source: str, mode: str, overwrite: bool = False) -> dict:
        d_hr = OUT_BENCH_DIR / subdir / "hr_1080p"
        d_lr = OUT_BENCH_DIR / subdir / "lr_720p"
        d_hr.mkdir(parents=True, exist_ok=True)
        d_lr.mkdir(parents=True, exist_ok=True)
        hr_p = d_hr / f"{name}.png"
        lr_p = d_lr / f"{name}.png"
        if overwrite or not hr_p.exists():
            cv2.imwrite(str(hr_p), cv2.cvtColor(img_1080, cv2.COLOR_RGB2BGR))
        if overwrite or not lr_p.exists():
            lr_720 = det_degrader.degrade_taa_fixed(img_1080, LR_WH, sigma=0.55) if mode == "taa" else det_degrader.degrade(img_1080, LR_WH)
            cv2.imwrite(str(lr_p), cv2.cvtColor(lr_720, cv2.COLOR_RGB2BGR))
        return {"id": name, "source": source, "mode": mode, "hr_1080p": str(hr_p), "lr_720p": str(lr_p)}

    # Disjoint native >=1440p/4K/8K pools:
    # Unseen AAA No-AA (80 frames): 30 Prey_8K + 9 NFS_Payback_8K + Zovda_4K (up to 15) + GameIR_Town05_1440p (rest to 80)
    # Unseen AAA TAA   (60 frames): 29 Prey_8K (disjoint!) + Zovda_4K (disjoint, up to 10) + GameIR_Town05_1440p (disjoint, rest to 60)
    # Note: GameIR Town05 indices 0..60 are reserved for temporal_sequences; single-frame benchmark uses indices >= 65!
    n_prey_noaa = min(30, len(kim_prey_paths) // 2)
    prey_idx_noaa = np.linspace(0, len(kim_prey_paths) - 1, n_prey_noaa, dtype=int).tolist()
    prey_rem = [k for k in range(len(kim_prey_paths)) if k not in set(prey_idx_noaa)]
    prey_idx_taa = [prey_rem[k] for k in np.linspace(0, len(prey_rem) - 1, min(29, len(prey_rem)), dtype=int)]

    n_zov_noaa = min(15, len(zovda_4k_paths) // 2)
    zov_idx_noaa = np.linspace(0, len(zovda_4k_paths) - 1, n_zov_noaa, dtype=int).tolist() if n_zov_noaa > 0 else []
    zov_rem = [k for k in range(len(zovda_4k_paths)) if k not in set(zov_idx_noaa)]
    n_zov_taa = min(10, len(zov_rem))
    zov_idx_taa = [zov_rem[k] for k in np.linspace(0, len(zov_rem) - 1, n_zov_taa, dtype=int)] if n_zov_taa > 0 else []

    gi_single_pool = list(range(65, len(gameir_test_paths)))
    n_gi_noaa = 80 - (len(prey_idx_noaa) + min(9, len(kim_nfs_paths)) + len(zov_idx_noaa))
    gi_noaa_pos = np.linspace(0, len(gi_single_pool) - 1, n_gi_noaa, dtype=int).tolist()
    gi_idx_noaa = [gi_single_pool[p] for p in gi_noaa_pos]
    gi_rem_pool = [g for g in gi_single_pool if g not in set(gi_idx_noaa)]
    n_gi_taa = 60 - (len(prey_idx_taa) + len(zov_idx_taa))
    gi_idx_taa = [gi_rem_pool[p] for p in np.linspace(0, len(gi_rem_pool) - 1, n_gi_taa, dtype=int)]

    for i, idx in enumerate(prey_idx_noaa):
        bench_no_aa.append(_save_bench_frame(_load_native_ge1080p(kim_prey_paths[idx]), "aaa_no_aa", f"prey_noaa_{i:03d}", "Prey_8K", "no_aa", overwrite=True))
    for i, p in enumerate(kim_nfs_paths[:9]):
        bench_no_aa.append(_save_bench_frame(_load_native_ge1080p(p), "aaa_no_aa", f"nfs_noaa_{i:03d}", "NFS_Payback_8K", "no_aa", overwrite=True))
    for i, idx in enumerate(zov_idx_noaa):
        bench_no_aa.append(_save_bench_frame(_load_native_ge1080p(zovda_4k_paths[idx]), "aaa_no_aa", f"zovda_cp2077_noaa_{i:03d}", "Cyberpunk_4K", "no_aa", overwrite=True))
    for i, idx in enumerate(gi_idx_noaa):
        bench_no_aa.append(_save_bench_frame(_load_native_ge1080p(gameir_test_paths[idx]), "aaa_no_aa", f"gameir_town05_noaa_{i:03d}", "GameIR_Town05", "no_aa", overwrite=True))
    assert len(bench_no_aa) == 80, f"Expected 80 No-AA frames, got {len(bench_no_aa)}"

    for i, idx in enumerate(prey_idx_taa):
        bench_taa.append(_save_bench_frame(_load_native_ge1080p(kim_prey_paths[idx]), "aaa_taa", f"prey_taa_{i:03d}", "Prey_8K_TAA", "taa", overwrite=True))
    for i, idx in enumerate(zov_idx_taa):
        bench_taa.append(_save_bench_frame(_load_native_ge1080p(zovda_4k_paths[idx]), "aaa_taa", f"zovda_cp2077_taa_{i:03d}", "Cyberpunk_4K_TAA", "taa", overwrite=True))
    for i, idx in enumerate(gi_idx_taa):
        bench_taa.append(_save_bench_frame(_load_native_ge1080p(gameir_test_paths[idx]), "aaa_taa", f"gameir_town05_taa_{i:03d}", "GameIR_Town05_TAA", "taa", overwrite=True))
    assert len(bench_taa) == 60, f"Expected 60 TAA frames, got {len(bench_taa)}"

    # Unseen 3D + HUD/Text (64 frames): 32 unseen SRGD test + 32 unseen AAA with crisp dual-res HUD + mask
    hud_rng = np.random.default_rng(7777)
    d_hud_hr = OUT_BENCH_DIR / "hud_3d" / "hr_1080p"
    d_hud_lr = OUT_BENCH_DIR / "hud_3d" / "lr_720p"
    d_hud_m = OUT_BENCH_DIR / "hud_3d" / "mask_1080p"
    d_hud_hr.mkdir(parents=True, exist_ok=True)
    d_hud_lr.mkdir(parents=True, exist_ok=True)
    d_hud_m.mkdir(parents=True, exist_ok=True)

    srgd_hud_idx = np.linspace(0, len(srgd_test_entries) - 1, 32, dtype=int)
    hud_sources: List[Tuple[str, str, np.ndarray]] = []
    for i, idx in enumerate(srgd_hud_idx):
        hud_sources.append((f"hud_srgd_{i:03d}", "SRGD_HUD", load_rgb_path(Path(srgd_test_entries[idx]["hr_1080p"]))))
    for i in range(32):
        ref = bench_no_aa[(i * 2) % len(bench_no_aa)]
        hud_sources.append((f"hud_aaa_{i:03d}", f"{ref['source']}_HUD", load_rgb_path(Path(ref["hr_1080p"]))))

    for name, src_tag, hr_base in hud_sources:
        hr_p = d_hud_hr / f"{name}.png"
        lr_p = d_hud_lr / f"{name}.png"
        m_p = d_hud_m / f"{name}.png"
        if not (hr_p.exists() and lr_p.exists() and m_p.exists()):
            lr_base = det_degrader.degrade(hr_base, LR_WH)
            lr_h, hr_h, mask = hud_aug.apply_pair(lr_base, hr_base, hud_rng, return_hr_mask=True)
            cv2.imwrite(str(hr_p), cv2.cvtColor(hr_h, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(lr_p), cv2.cvtColor(lr_h, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(m_p), (mask * 255).astype(np.uint8))
        bench_hud.append({"id": name, "source": src_tag, "hr_1080p": str(hr_p), "lr_720p": str(lr_p), "hud_mask": str(m_p)})

    # 120 unseen consecutive temporal pairs (60 SRGD test + 60 GameIR Town05 test)
    temp_pairs = []
    # Group SRGD test by scene
    by_scene = {}
    for e in srgd_test_entries:
        by_scene.setdefault(e["scene"], []).append(e)
    for sc, items in sorted(by_scene.items()):
        items = sorted(items, key=lambda x: int(x["seq_index"]))
        for k in range(len(items) - 1):
            if len(temp_pairs) >= 60:
                break
            temp_pairs.append({
                "source": f"SRGD_{sc}",
                "hr0": items[k]["hr_1080p"],
                "hr1": items[k + 1]["hr_1080p"],
            })
        if len(temp_pairs) >= 60:
            break
    # 60 consecutive GameIR Town05 1080p pairs
    d_gi_t = OUT_BENCH_DIR / "temp_gameir_1080p"
    d_gi_t.mkdir(parents=True, exist_ok=True)
    for k in range(60):
        p0, p1 = gameir_test_paths[k], gameir_test_paths[k + 1]
        o0, o1 = d_gi_t / f"town05_{k:04d}.png", d_gi_t / f"town05_{k+1:04d}.png"
        if not o0.exists():
            cv2.imwrite(str(o0), cv2.cvtColor(resize_to_1080p_cover(load_rgb_path(p0)), cv2.COLOR_RGB2BGR))
        if not o1.exists():
            cv2.imwrite(str(o1), cv2.cvtColor(resize_to_1080p_cover(load_rgb_path(p1)), cv2.COLOR_RGB2BGR))
        temp_pairs.append({"source": "GameIR_Town05", "hr0": str(o0), "hr1": str(o1)})

    bench_manifest = {
        "version": "v2_large_unseen_720p",
        "total_frames": len(srgd_test_entries) + len(bench_no_aa) + len(bench_taa) + len(bench_hud) + len(rpg_test_entries),
        "total_temporal_pairs": len(temp_pairs),
        "leakage_policy": "Prey_8K, NFS_Payback_8K, Cyberpunk_4K, GameIR_Town05_1440p, SRGD_test, and Kenney_2D_test are strictly >=1080p native and strictly excluded from training and calibration (zero SuperScale 512px frames in benchmark or calib).",
        "categories": {
            "unseen_srgd_ue5": [{"id": f"srgd_{e['scene']}_{e['frame_id']}", "source": f"SRGD_{e['scene']}", "hr_1080p": e["hr_1080p"]} for e in srgd_test_entries],
            "unseen_aaa_multi_no_aa": bench_no_aa,
            "unseen_aaa_multi_taa": bench_taa,
            "unseen_3d_hud_text": bench_hud,
            "unseen_2d_rpg": [{"id": e["frame_id"], "source": e["scene"], "hr_1080p": e["hr_1080p"], "lr_720p": e["lr_720p"]} for e in rpg_test_entries],
        },
        "temporal_sequences": temp_pairs,
    }
    (OUT_MANIFESTS / "benchmark_720p_large.json").write_text(json.dumps(bench_manifest, indent=2) + "\n")
    print(f"[ok] benchmark_720p_large.json written: {bench_manifest['total_frames']} unseen 1080p frames + {len(temp_pairs)} temporal pairs", flush=True)

    # ------------------------------------------------------------------
    # 3. Build 64-frame diverse 3D Quark XINT8 calibration manifest (TRAIN POOL ONLY, 100% native >=1080p, 92.2% 3D)
    # ------------------------------------------------------------------
    print("=== [2/3] Building 64-frame native >=1080p Quark XINT8 calibration set (train pool only) ===", flush=True)
    if OUT_CALIB_DIR.exists():
        for old_p in OUT_CALIB_DIR.glob("calib_*.png"):
            old_p.unlink()
    calib_items = []
    calib_rng = np.random.default_rng(4242)

    def _add_calib(img_1080: np.ndarray, tag: str, domain: str, use_taa: bool = False, with_hud: bool = False) -> None:
        idx = len(calib_items)
        lr_p = OUT_CALIB_DIR / f"calib_{idx:03d}_{tag}.png"
        lr = det_degrader.degrade_taa_fixed(img_1080, LR_WH, sigma=0.55) if use_taa else det_degrader.degrade(img_1080, LR_WH)
        if with_hud:
            lr, _, _ = hud_aug.apply_pair(lr, img_1080, calib_rng, return_hr_mask=False)
        cv2.imwrite(str(lr_p), cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
        calib_items.append({"lr_720p": str(lr_p), "domain": domain, "tag": tag})

    # 30 Kim2091 7-game 8K train AAA + 12 SRGD 1080p train + 12 GameIR Town01 1440p train + 5 3D+HUD + 5 Kenney 2D = 64
    for i, idx in enumerate(np.linspace(0, len(kim_train_paths) - 1, 30, dtype=int)):
        _add_calib(_load_native_ge1080p(kim_train_paths[idx]), f"kim_{i:02d}", "3d_aaa", use_taa=(i % 3 == 0))
    for i, idx in enumerate(np.linspace(0, len(srgd_train_paths) - 1, 12, dtype=int)):
        _add_calib(_load_native_ge1080p(srgd_train_paths[idx]), f"srgd_{i:02d}", "3d_ue5", use_taa=(i % 4 == 0))
    for i, idx in enumerate(np.linspace(0, len(gameir_train_paths) - 1, 12, dtype=int)):
        _add_calib(_load_native_ge1080p(gameir_train_paths[idx]), f"gameir_{i:02d}", "3d_gameir", use_taa=(i % 3 == 0))
    for i, idx in enumerate(np.linspace(0, len(kim_train_paths) - 1, 5, dtype=int)):
        _add_calib(_load_native_ge1080p(kim_train_paths[idx]), f"hud_{i:02d}", "3d_hud", with_hud=True)
    for i, idx in enumerate(np.linspace(0, len(rpg_train_entries) - 1, 5, dtype=int)):
        p_lr = OUT_CALIB_DIR / f"calib_{len(calib_items):03d}_rpg_{i:02d}.png"
        img = load_rgb_path(Path(rpg_train_entries[idx]["lr_720p"]))
        cv2.imwrite(str(p_lr), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        calib_items.append({"lr_720p": str(p_lr), "domain": "2d_rpg", "tag": f"rpg_{i:02d}"})

    assert len(calib_items) == 64
    (OUT_MANIFESTS / "calib_720p_diverse.json").write_text(json.dumps({"count": 64, "ratio_3d": 59 / 64.0, "items": calib_items}, indent=2) + "\n")
    print("[ok] calib_720p_diverse.json written: 64 native >=1080p frames (59 diverse 3D + 5 2D = 92.2% 3D)", flush=True)

    if not need_cache:
        print(f"=== Manifests rebuilt cleanly in {time.time() - t0:.1f}s (reusing existing 56K patch cache in {OUT_CACHE}) ===", flush=True)
        return

    # ------------------------------------------------------------------
    # 4. Build 56,000 high-entropy training patches + 3,000 temporal pairs into ext4 mmap .npy
    # ------------------------------------------------------------------
    N_TOTAL = 56000
    N_TEMP = 3000
    print(f"=== [3/3] Building {N_TOTAL} high-entropy patches + {N_TEMP} temporal pairs in {OUT_CACHE} ===", flush=True)

    lr_mm = np.lib.format.open_memmap(OUT_CACHE / "train_lr.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL, LR_P, LR_P, 3))
    hr_mm = np.lib.format.open_memmap(OUT_CACHE / "train_hr.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL, HR_P, HR_P, 3))
    dom_mm = np.lib.format.open_memmap(OUT_CACHE / "train_domain.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL,))

    cursor = 0

    def _emit_patches_from_img(img: np.ndarray, n_patches: int, domain_id: int, multi_scale: bool = True) -> None:
        nonlocal cursor
        # Downscale 8K/4K sources to realistic 1080p/1440p object scales before cropping 192x192
        scales = [HR_WH, (2560, 1440)] if (multi_scale and img.shape[1] >= 2560) else [None]
        views = []
        for s in scales:
            if s is None:
                views.append(img)
            else:
                views.append(cv2.resize(img, s, interpolation=cv2.INTER_AREA))
        for _ in range(n_patches):
            v = views[int(rng.integers(0, len(views)))]
            hr_p = pick_high_entropy_crop(v, HR_P, rng, n_cands=4)
            lr_p = degrader.degrade_diverse(hr_p, (LR_P, LR_P), rng)
            lr_mm[cursor] = lr_p
            hr_mm[cursor] = hr_p
            dom_mm[cursor] = domain_id
            cursor += 1

    # (a) 19,600 (35%) Multi-engine AAA: 14,000 from 653 Kim2091 7 train games + 5,600 from 2,400 SuperScale shards 0..4
    t_s = time.time()
    n_kim_aaa = 14000
    per_img_base = n_kim_aaa // len(kim_train_paths)
    rem = n_kim_aaa - per_img_base * len(kim_train_paths)
    for i, p in enumerate(kim_train_paths):
        cnt = per_img_base + (1 if i < rem else 0)
        _emit_patches_from_img(load_rgb_path(p), cnt, domain_id=0, multi_scale=True)
        if (i + 1) % 100 == 0:
            print(f"  [AAA Kim 7-game] {i+1}/{len(kim_train_paths)} imgs -> cursor={cursor}", flush=True)

    n_ss_aaa = 5600
    ss_order = rng.permutation(len(ss_train_blobs))
    ss_per = max(1, math.ceil(n_ss_aaa / len(ss_train_blobs)))
    emitted_ss = 0
    for idx in ss_order:
        if emitted_ss >= n_ss_aaa:
            break
        take = min(ss_per, n_ss_aaa - emitted_ss)
        _emit_patches_from_img(decode_parquet_img(ss_train_blobs[idx]), take, domain_id=0, multi_scale=False)
        emitted_ss += take
    print(f"  [ok] Bucket 1 (Multi-Engine AAA 35%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # (b) 12,320 (22%) SRGD UE5 train (6,160) + GameIR-SR train (6,160)
    t_s = time.time()
    n_srgd = 6160
    p_base = n_srgd // len(srgd_train_paths)
    rem = n_srgd - p_base * len(srgd_train_paths)
    for i, p in enumerate(srgd_train_paths):
        _emit_patches_from_img(load_rgb_path(p), p_base + (1 if i < rem else 0), domain_id=0, multi_scale=False)

    n_gameir = 6160
    p_base = n_gameir // len(gameir_train_paths)
    rem = n_gameir - p_base * len(gameir_train_paths)
    for i, p in enumerate(gameir_train_paths):
        _emit_patches_from_img(resize_to_1080p_cover(load_rgb_path(p)), p_base + (1 if i < rem else 0), domain_id=0, multi_scale=False)
    print(f"  [ok] Bucket 2 (SRGD UE5 + GameIR 22%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # (c) 8,400 (15%) 3D AAA/UE5 + sharp synthetic dual-resolution HUD/Text/Minimap/Crosshair
    t_s = time.time()
    n_hud = 8400
    hud_frames_needed = 420  # 20 patches per HUD-composited 1080p frame (14 on HUD + 6 background)
    hud_pool = kim_train_paths + srgd_train_paths + gameir_train_paths
    hud_picks = rng.choice(len(hud_pool), size=hud_frames_needed, replace=False)
    for f_i, idx in enumerate(hud_picks):
        hr_base = resize_to_1080p_cover(load_rgb_path(hud_pool[idx]))
        lr_base = degrader.degrade_diverse(hr_base, LR_WH, rng)
        lr_h, hr_h, mask = hud_aug.apply_pair(lr_base, hr_base, rng, return_hr_mask=True)
        ys, xs = np.where(mask > 0)
        for p_k in range(20):
            if p_k < 14 and len(ys) > 0:
                sel = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[sel]), int(xs[sel])
                # Align LR/HR patch origin strictly to multiples of 3 in HR (= multiples of 2 in LR) for exact 3/2 grid alignment!
                ly = int(np.clip((cy // 3) * 2 - LR_P // 2, 0, LR_WH[1] - LR_P))
                lx = int(np.clip((cx // 3) * 2 - LR_P // 2, 0, LR_WH[0] - LR_P))
                ly = (ly // 2) * 2
                lx = (lx // 2) * 2
            else:
                ly = int(rng.integers(0, (LR_WH[1] - LR_P) // 2 + 1)) * 2
                lx = int(rng.integers(0, (LR_WH[0] - LR_P) // 2 + 1)) * 2
            hy = (ly // 2) * 3
            hx = (lx // 2) * 3
            lr_mm[cursor] = lr_h[ly : ly + LR_P, lx : lx + LR_P]
            hr_mm[cursor] = hr_h[hy : hy + HR_P, hx : hx + HR_P]
            dom_mm[cursor] = 0
            cursor += 1
    print(f"  [ok] Bucket 3 (3D + Dual-Res HUD/Text 15%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # (d) 5,600 (10%) Stylized / high-contrast sci-fi 3D (The_Ascent, Hardspace_Shipbreaker, The_Outer_Worlds)
    t_s = time.time()
    n_styl = 5600
    p_base = n_styl // len(kim_stylized_paths)
    rem = n_styl - p_base * len(kim_stylized_paths)
    for i, p in enumerate(kim_stylized_paths):
        _emit_patches_from_img(load_rgb_path(p), p_base + (1 if i < rem else 0), domain_id=0, multi_scale=True)
    print(f"  [ok] Bucket 4 (Stylized/Sci-Fi 3D 10%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # (e) 5,600 (10%) LSDIR natural micro-textures
    t_s = time.time()
    n_lsdir = 5600
    p_base = n_lsdir // len(lsdir_blobs)
    rem = n_lsdir - p_base * len(lsdir_blobs)
    for i, blob in enumerate(lsdir_blobs):
        _emit_patches_from_img(decode_parquet_img(blob), p_base + (1 if i < rem else 0), domain_id=0, multi_scale=False)
    print(f"  [ok] Bucket 5 (LSDIR Natural Prior 10%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # (f) 4,480 (8%) Kenney 2D Pixel-Art RPG step-edge regularizer (exact paired lr_720p & hr_1080p!)
    t_s = time.time()
    n_2d = N_TOTAL - cursor
    assert n_2d == 4480, f"Expected 4480 2D patches, got {n_2d}"
    p_base = n_2d // len(rpg_train_entries)
    rem = n_2d - p_base * len(rpg_train_entries)
    for i, e in enumerate(rpg_train_entries):
        cnt = p_base + (1 if i < rem else 0)
        lr_full = load_rgb_path(Path(e["lr_720p"]))
        hr_full = load_rgb_path(Path(e["hr_1080p"]))
        for _ in range(cnt):
            ly = int(rng.integers(0, (LR_WH[1] - LR_P) // 2 + 1)) * 2
            lx = int(rng.integers(0, (LR_WH[0] - LR_P) // 2 + 1)) * 2
            hy = (ly // 2) * 3
            hx = (lx // 2) * 3
            lr_mm[cursor] = lr_full[ly : ly + LR_P, lx : lx + LR_P]
            hr_mm[cursor] = hr_full[hy : hy + HR_P, hx : hx + HR_P]
            dom_mm[cursor] = 1
            cursor += 1
    assert cursor == N_TOTAL, f"Patch count mismatch: {cursor} != {N_TOTAL}"
    lr_mm.flush(); hr_mm.flush(); dom_mm.flush()
    print(f"  [ok] Bucket 6 (Kenney 2D RPG 8%): cursor={cursor}/{N_TOTAL} in {time.time()-t_s:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 5. Build 3,000 3D/AAA/HUD temporal pairs (suppress 1080p edge shimmer!)
    # ------------------------------------------------------------------
    t_s = time.time()
    tlr0 = np.lib.format.open_memmap(OUT_CACHE / "temp_lr0.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, LR_P, LR_P, 3))
    tlr1 = np.lib.format.open_memmap(OUT_CACHE / "temp_lr1.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, LR_P, LR_P, 3))
    thr0 = np.lib.format.open_memmap(OUT_CACHE / "temp_hr0.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, HR_P, HR_P, 3))
    thr1 = np.lib.format.open_memmap(OUT_CACHE / "temp_hr1.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, HR_P, HR_P, 3))

    tcur = 0
    # 1,500 consecutive SRGD train + GameIR train sequence pairs
    seq_pairs: List[Tuple[Path, Path]] = []
    srgd_tr_by_sc = {}
    for e in srgd["splits"]["train"]:
        srgd_tr_by_sc.setdefault(e["scene"], []).append(e)
    for sc, items in sorted(srgd_tr_by_sc.items()):
        items = sorted(items, key=lambda x: int(x["seq_index"]))
        for k in range(len(items) - 1):
            seq_pairs.append((Path(items[k]["hr_1080p"]), Path(items[k + 1]["hr_1080p"])))
    for k in range(0, len(gameir_train_paths) - 1, 2):
        seq_pairs.append((gameir_train_paths[k], gameir_train_paths[k + 1]))

    pair_picks = rng.choice(len(seq_pairs), size=300, replace=False)
    for idx in pair_picks:
        p0, p1 = seq_pairs[idx]
        h0 = resize_to_1080p_cover(load_rgb_path(p0))
        h1 = resize_to_1080p_cover(load_rgb_path(p1))
        for _ in range(5):
            y = int(rng.integers(0, HR_WH[1] - HR_P + 1))
            x = int(rng.integers(0, HR_WH[0] - HR_P + 1))
            c0 = h0[y : y + HR_P, x : x + HR_P]
            c1 = h1[y : y + HR_P, x : x + HR_P]
            thr0[tcur] = c0
            thr1[tcur] = c1
            tlr0[tcur] = degrader.degrade_diverse(c0, (LR_P, LR_P), rng)
            tlr1[tcur] = degrader.degrade_diverse(c1, (LR_P, LR_P), rng)
            tcur += 1

    # 1,500 sub-pixel / 3px camera-pan pairs on Kim2091 7-game AAA train frames
    aaa_picks = rng.choice(len(kim_train_paths), size=300, replace=False)
    for idx in aaa_picks:
        img = resize_to_1080p_cover(load_rgb_path(kim_train_paths[idx]))
        for _ in range(5):
            dy = int(rng.choice([-6, -3, 0, 3, 6]))
            dx = int(rng.choice([-6, -3, 3, 6]))
            y = int(rng.integers(8, HR_WH[1] - HR_P - 8))
            x = int(rng.integers(8, HR_WH[0] - HR_P - 8))
            c0 = img[y : y + HR_P, x : x + HR_P]
            c1 = img[y + dy : y + dy + HR_P, x + dx : x + dx + HR_P]
            thr0[tcur] = c0
            thr1[tcur] = c1
            tlr0[tcur] = degrader.degrade_diverse(c0, (LR_P, LR_P), rng)
            tlr1[tcur] = degrader.degrade_diverse(c1, (LR_P, LR_P), rng)
            tcur += 1

    assert tcur == N_TEMP
    tlr0.flush(); tlr1.flush(); thr0.flush(); thr1.flush()

    meta = {
        "version": "v2_diverse_720p",
        "n_train": N_TOTAL,
        "n_domain_3d": int((dom_mm == 0).sum()),
        "n_domain_2d": int((dom_mm == 1).sum()),
        "n_temporal": N_TEMP,
        "lr_patch": LR_P,
        "hr_patch": HR_P,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_CACHE / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== DONE: {meta} ===", flush=True)


if __name__ == "__main__":
    main()
