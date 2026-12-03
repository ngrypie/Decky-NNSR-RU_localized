#!/usr/bin/env python3
"""Build v3 strictly held-out benchmark & validation manifests, verify 0 leakage,
and construct D:/autosr_fastcache_v3/720p (128,000 hard-mined patches + 6,000 temporal pairs).

NEVER modifies datasets/manifests_v2/benchmark_720p_large.json or datasets/build_diverse_720p_cache.py.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None
from PIL import Image

from datasets.degradation import GameRenderDegrader
from datasets.hud_augment import DualResHUDAugmentor
from datasets.rpg2d_generator import (
    discover_pack_tiles,
    render_viewport_pair,
    render_world_canvas,
    sample_ui_spec,
)
from datasets.verify_v3_leakage import REPO_ROOT, run_leakage_audit

RAW_V2 = REPO_ROOT / "datasets" / "raw_v2"
OLD_MANIFESTS = REPO_ROOT / "datasets" / "manifests"
OUT_MANIFESTS = REPO_ROOT / "datasets" / "manifests_v3"
OUT_BENCH_DIR = REPO_ROOT / "datasets" / "unseen_bench_720p_v3"
OUT_VAL_DIR = REPO_ROOT / "datasets" / "val_720p_v3"
OUT_CACHE = (
    Path(r"D:\autosr_fastcache_v3\720p")
    if os.name == "nt"
    else Path("/mnt/d/autosr_fastcache_v3/720p")
)

LR_P, HR_P = 128, 192
LR_WH = (1280, 720)
HR_WH = (1920, 1080)

# Strictly partitioned Kim 8K games:
# - v2 bench holds out Prey, NFS_Payback
# - v3 bench holds out Ghostwire_Tokyo
# - v3 train uses ONLY the remaining 9 games
KIM_V3_TRAIN_GAMES = [
    "The_Ascent",
    "RE4",
    "Hardspace_Shipbreaker",
    "The_Outer_Worlds",
    "SOTTR",
    "Metro_Exodus",
    "Dead_Space_2023",
    "BF1",
    "Dying_Light_2",
]

# Unused Kenney 2D packs for v3 unseen_2d_rpg (strictly disjoint from rpg2d_generator PACK_SPLITS train/val/test)
V3_UNUSED_KENNEY_PACKS = [
    "Pixel Line Platformer",
    "Monochrome RPG Tileset",
    "Platformer Pack Medieval",
    "RTS Medieval (Pixel)",
    "Pico-8 City",
]


def to_wsl_path(p: str | Path) -> str:
    s = str(p).replace("\\", "/")
    if len(s) >= 3 and s[1:3] == ":/":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def from_wsl_path(p: str | Path) -> Path:
    s = str(p)
    if os.name == "nt" and s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
        return Path(f"{s[5].upper()}:{s[6:]}")
    return Path(s)


def load_rgb_path(p: str | Path) -> np.ndarray:
    rp = from_wsl_path(p)
    bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.array(Image.open(rp).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_parquet_img(cell) -> np.ndarray:
    b = cell.get("bytes") if isinstance(cell, dict) else cell
    arr = np.frombuffer(b, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.array(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


def resize_to_1080p_cover(img: np.ndarray, target_wh: Tuple[int, int] = HR_WH) -> np.ndarray:
    tw, th = target_wh
    h, w = img.shape[:2]
    if (w, h) == (tw, th):
        return img
    scale = max(tw / float(w), th / float(h))
    nw = max(tw, int(round(w * scale)))
    nh = max(th, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    y0 = (nh - th) // 2
    x0 = (nw - tw) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw]


def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def filter_non_flat(paths: List[Path], min_std: float = 4.0) -> List[Path]:
    def _is_ok(p: Path) -> bool:
        bgr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return bgr is not None and float(np.std(bgr)) >= min_std

    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=8) as ex:
        flags = list(ex.map(_is_ok, paths))
    return [p for p, ok in zip(paths, flags) if ok]


def patch_score(patch_rgb: np.ndarray) -> Tuple[float, float]:
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = float(np.mean(np.abs(gx) + np.abs(gy)))
    lap = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))))
    return 0.6 * sobel + 0.4 * lap, sobel


def pick_hard_mined_crop(
    img: np.ndarray,
    crop_sz: int,
    rng: np.random.Generator,
    n_cands: int = 16,
    min_sobel: float = 6.0,
    flat_dc_only: bool = False,
) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if h < crop_sz or w < crop_sz:
        scale = max(crop_sz / float(h), crop_sz / float(w)) * 1.05
        img = cv2.resize(img, (int(math.ceil(w * scale)), int(math.ceil(h * scale))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]

    if flat_dc_only:
        best_patch = None
        best_sobel = 1e9
        for _ in range(n_cands):
            y = int(rng.integers(0, h - crop_sz + 1))
            x = int(rng.integers(0, w - crop_sz + 1))
            cand = img[y : y + crop_sz, x : x + crop_sz]
            _, sob = patch_score(cand)
            if sob < best_sobel:
                best_sobel = sob
                best_patch = cand
        return best_patch, best_sobel

    best_valid_patch = None
    best_valid_score = -1.0
    best_any_patch = None
    best_any_score = -1.0
    best_any_sobel = 0.0
    best_valid_sobel = 0.0

    for _ in range(n_cands):
        y = int(rng.integers(0, h - crop_sz + 1))
        x = int(rng.integers(0, w - crop_sz + 1))
        cand = img[y : y + crop_sz, x : x + crop_sz]
        sc, sob = patch_score(cand)
        if sc > best_any_score:
            best_any_score = sc
            best_any_patch = cand
            best_any_sobel = sob
        if sob >= min_sobel and sc > best_valid_score:
            best_valid_score = sc
            best_valid_patch = cand
            best_valid_sobel = sob

    if best_valid_patch is not None:
        return best_valid_patch, best_valid_sobel
    return best_any_patch, best_any_sobel


def identify_grip_source_ids(ss_pqs: List[Path], grip_paths: List[Path], cache_json: Path) -> Set[int]:
    """Identify all SuperScale parquet source_ids belonging to `originals/hr/grip` via template matching."""
    if cache_json.exists():
        data = json.loads(cache_json.read_text())
        return set(int(x) for x in data.get("grip_source_ids", []))
    if not ss_pqs or not grip_paths:
        return set()

    print(f"[superscale] Matching {len(grip_paths)} grip originals against SuperScale parquet source_ids ...", flush=True)
    # Extract 1 representative 512x512 tile per unique source_id across all shards
    rep_tiles: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for pq_p in ss_pqs:
        tbl = pq.read_table(pq_p, columns=["source_id", "hr"])
        for sid, cell in zip(tbl["source_id"].to_pylist(), tbl["hr"].to_pylist()):
            sid_i = int(sid)
            if sid_i not in rep_tiles:
                b = cell.get("bytes") if isinstance(cell, dict) else cell
                arr = np.frombuffer(b, dtype=np.uint8)
                g = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if g is not None:
                    t128 = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
                    t64 = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
                    rep_tiles[sid_i] = (t64, t128)

    from concurrent.futures import ThreadPoolExecutor

    def _load_grip(gp: Path):
        g = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        gh, gw = g.shape[:2]
        g_4k_quarter = cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA)
        g_native_quarter = cv2.resize(g, (max(128, gw // 4), max(128, gh // 4)), interpolation=cv2.INTER_AREA)
        return (gp.name, g_4k_quarter, g_native_quarter)

    with ThreadPoolExecutor(max_workers=8) as ex:
        grip_pyr = [x for x in ex.map(_load_grip, grip_paths) if x is not None]

    grip_sids: Set[int] = set()
    best_matches: List[dict] = []
    for name, g_4k_q, g_nat_q in grip_pyr:
        for sid_i, (_, t128) in rep_tiles.items():
            if sid_i in grip_sids:
                continue
            sc = max(
                float(cv2.matchTemplate(g_4k_q, t128, cv2.TM_CCOEFF_NORMED).max()),
                float(cv2.matchTemplate(g_nat_q, t128, cv2.TM_CCOEFF_NORMED).max()),
            )
            if sc >= 0.92:
                grip_sids.add(sid_i)
                best_matches.append({"sid": sid_i, "grip_file": name, "score": round(sc, 4)})

    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps({
        "n_unique_sids": len(rep_tiles),
        "grip_source_ids": sorted(grip_sids),
        "matches": best_matches,
    }, indent=2) + "\n")
    print(f"[superscale] Identified {len(grip_sids)} grip source_ids out of {len(rep_tiles)} unique source_ids: {sorted(grip_sids)}", flush=True)
    return grip_sids


def build_v3_manifests(
    grip_sids: Set[int],
    overwrite_assets: bool = False,
) -> Tuple[dict, dict, dict]:
    """Build val_diverse_v3.json (64), benchmark_720p_v3_diverse.json (~480 + 120 temp), and v3_train_sources.json."""
    OUT_MANIFESTS.mkdir(parents=True, exist_ok=True)
    OUT_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_VAL_DIR.mkdir(parents=True, exist_ok=True)

    det_degrader = GameRenderDegrader(deterministic=True)
    hud_aug = DualResHUDAugmentor()

    srgd = json.loads((OLD_MANIFESTS / "srgd_manifest.json").read_text())
    rpg2d = json.loads((OLD_MANIFESTS / "rpg2d_manifest.json").read_text())

    # ------------------------------------------------------------------
    # Discover disjoint source pools
    # ------------------------------------------------------------------
    ghostwire_paths = filter_non_flat(list_images(RAW_V2 / "kim_8k_aaa" / "Ghostwire_Tokyo"))
    grip_paths = filter_non_flat(list_images(RAW_V2 / "kim_superscale" / "originals" / "hr" / "grip"))
    zovda_paths = filter_non_flat(list_images(RAW_V2 / "zovda_4k_benchmark"))

    # Hold out entire GameIR dynamic_town07 (1,119 frames, seqs 00..18) strictly from train for v3_val & v3_bench!
    # Also exclude Town05 (v2_bench) completely so v2_bench, v3_train, v3_val, and v3_bench share 0 towns!
    gi_t07_all = filter_non_flat([
        p for p in list_images(RAW_V2 / "gameir_sr" / "train")
        if "dynamic_town07" in p.name.lower()
    ])
    gi_val_paths = [p for p in gi_t07_all if p.name.split("__")[2] in ("00", "01")]
    gi_val_paths = [gi_val_paths[int(i)] for i in np.linspace(0, len(gi_val_paths) - 1, min(14, len(gi_val_paths)), dtype=int)]
    gi_temp_pool = [p for p in gi_t07_all if p.name.split("__")[2] in ("02", "03")]
    gi_single_pool = [p for p in gi_t07_all if p.name.split("__")[2] not in ("00", "01", "02", "03")]

    print(
        f"[v3-eval-pools] Ghostwire={len(ghostwire_paths)}, Grip={len(grip_paths)}, Zovda={len(zovda_paths)}, "
        f"GameIR_Town07(val={len(gi_val_paths)}, temp={len(gi_temp_pool)}, single={len(gi_single_pool)})",
        flush=True,
    )

    # Split Grip contiguously: first 14 for v3_val, remaining (~35) for v3_bench
    n_grip_val = min(14, len(grip_paths) // 3)
    grip_val_paths = grip_paths[:n_grip_val]
    grip_bench_paths = grip_paths[n_grip_val:]

    # Split Zovda cleanly if available
    zov_val_paths = zovda_paths[: len(zovda_paths) // 2]
    zov_bench_paths = zovda_paths[len(zovda_paths) // 2 :]

    # ------------------------------------------------------------------
    # 1. Build val_diverse_v3.json (64 held-out validation frames)
    # ------------------------------------------------------------------
    print("=== [1/3] Materializing val_diverse_v3.json (64 held-out frames) ===", flush=True)
    val_entries: List[dict] = []
    val_hud_rng = np.random.default_rng(3030)
    (OUT_VAL_DIR / "hr_1080p").mkdir(parents=True, exist_ok=True)
    (OUT_VAL_DIR / "lr_720p").mkdir(parents=True, exist_ok=True)
    (OUT_VAL_DIR / "mask_1080p").mkdir(parents=True, exist_ok=True)

    def _add_val_3d(src_img: np.ndarray, vid: str, scene: str, mode: str, with_hud: bool = False, orig_hr_path: str | None = None) -> None:
        lr_p = OUT_VAL_DIR / "lr_720p" / f"{vid}.png"
        hr_p = OUT_VAL_DIR / "hr_1080p" / f"{vid}.png"
        m_p = OUT_VAL_DIR / "mask_1080p" / f"{vid}.png"
        hr_1080 = resize_to_1080p_cover(src_img)
        lr_720 = det_degrader.degrade_taa_fixed(hr_1080, LR_WH, sigma=0.55) if mode == "taa" else det_degrader.degrade(hr_1080, LR_WH)
        if with_hud:
            lr_720, hr_1080, mask = hud_aug.apply_pair(lr_720, hr_1080, val_hud_rng, return_hr_mask=True)
            if overwrite_assets or not hr_p.exists():
                cv2.imwrite(str(hr_p), cv2.cvtColor(hr_1080, cv2.COLOR_RGB2BGR))
            if overwrite_assets or not lr_p.exists():
                cv2.imwrite(str(lr_p), cv2.cvtColor(lr_720, cv2.COLOR_RGB2BGR))
            if overwrite_assets or not m_p.exists():
                cv2.imwrite(str(m_p), (mask * 255).astype(np.uint8))
            val_entries.append({
                "id": vid,
                "frame_id": vid,
                "domain": "3d_game",
                "scene": scene,
                "mode": mode,
                "hr_1080p": to_wsl_path(hr_p),
                "lr_720p": to_wsl_path(lr_p),
                "hud_mask": to_wsl_path(m_p),
            })
        else:
            if orig_hr_path is None:
                if overwrite_assets or not hr_p.exists():
                    cv2.imwrite(str(hr_p), cv2.cvtColor(hr_1080, cv2.COLOR_RGB2BGR))
                hr_ref = to_wsl_path(hr_p)
            else:
                hr_ref = to_wsl_path(orig_hr_path)
            if overwrite_assets or not lr_p.exists():
                cv2.imwrite(str(lr_p), cv2.cvtColor(lr_720, cv2.COLOR_RGB2BGR))
            val_entries.append({
                "id": vid,
                "frame_id": vid,
                "domain": "3d_game",
                "scene": scene,
                "mode": mode,
                "hr_1080p": hr_ref,
                "lr_720p": to_wsl_path(lr_p),
            })

    srgd_val = srgd["splits"]["val"]  # 80 SunTemple frames
    rpg_val = rpg2d["splits"]["val"]  # 80 Kenney 2D val frames

    n_zov_v = min(10, len(zov_val_paths))
    n_grip_v = len(grip_val_paths)  # 14
    n_gi_v = len(gi_val_paths)  # 14
    n_rpg_v = 12
    n_srgd_v = 64 - (n_zov_v + n_grip_v + n_gi_v + n_rpg_v)  # 24

    for i, idx in enumerate(np.linspace(0, len(srgd_val) - 1, n_srgd_v, dtype=int)):
        e = srgd_val[int(idx)]
        mode = "taa" if (i % 4 == 1) else "no_aa"
        with_hud = (i % 6 == 0)
        _add_val_3d(load_rgb_path(e["hr_1080p"]), f"val_srgd_{i:02d}", f"SRGD_{e['scene']}", mode, with_hud=with_hud, orig_hr_path=None if with_hud else e["hr_1080p"])

    for i, p in enumerate(zov_val_paths[:n_zov_v]):
        mode = "taa" if (i % 3 == 1) else "no_aa"
        _add_val_3d(load_rgb_path(p), f"val_zovda_{i:02d}", "Zovda_4K_Val", mode, with_hud=(i < 2))

    for i, p in enumerate(grip_val_paths):
        mode = "taa" if (i % 3 == 1) else "no_aa"
        _add_val_3d(load_rgb_path(p), f"val_grip_{i:02d}", "SuperScale_GRIP_Val", mode, with_hud=(i < 2))

    for i, p in enumerate(gi_val_paths):
        mode = "taa" if (i % 4 == 2) else "no_aa"
        _add_val_3d(load_rgb_path(p), f"val_gi_{i:02d}", "GameIR_Town07_Val", mode, with_hud=(i < 2))

    for i, idx in enumerate(np.linspace(0, len(rpg_val) - 1, n_rpg_v, dtype=int)):
        e = rpg_val[int(idx)]
        val_entries.append({
            "id": e["frame_id"],
            "frame_id": e["frame_id"],
            "domain": "2d_rpg",
            "scene": e["scene"],
            "hr_1080p": to_wsl_path(e["hr_1080p"]),
            "lr_720p": to_wsl_path(e["lr_720p"]),
        })

    assert len(val_entries) == 64, f"Expected 64 val frames, got {len(val_entries)}"
    val_manifest = {
        "version": "v3_val_diverse_720p",
        "count": len(val_entries),
        "leakage_policy": "Strictly disjoint from v2 benchmark, v3 benchmark, and v3 training sources.",
        "splits": {"val": val_entries},
    }
    (OUT_MANIFESTS / "val_diverse_v3.json").write_text(json.dumps(val_manifest, indent=2) + "\n")
    print(f"[ok] val_diverse_v3.json written: {len(val_entries)} frames", flush=True)

    # ------------------------------------------------------------------
    # 2. Build benchmark_720p_v3_diverse.json (460 frames + 120 temporal pairs)
    # ------------------------------------------------------------------
    print("=== [2/3] Materializing benchmark_720p_v3_diverse.json (460 frames + 120 temporal pairs) ===", flush=True)

    def _save_bench_frame(img_raw: np.ndarray, subdir: str, name: str, source: str, mode: str) -> dict:
        d_hr = OUT_BENCH_DIR / subdir / "hr_1080p"
        d_lr = OUT_BENCH_DIR / subdir / "lr_720p"
        d_hr.mkdir(parents=True, exist_ok=True)
        d_lr.mkdir(parents=True, exist_ok=True)
        hr_p = d_hr / f"{name}.png"
        lr_p = d_lr / f"{name}.png"
        hr_1080 = resize_to_1080p_cover(img_raw)
        if overwrite_assets or not hr_p.exists():
            cv2.imwrite(str(hr_p), cv2.cvtColor(hr_1080, cv2.COLOR_RGB2BGR))
        if overwrite_assets or not lr_p.exists():
            lr_720 = det_degrader.degrade_taa_fixed(hr_1080, LR_WH, sigma=0.55) if mode == "taa" else det_degrader.degrade(hr_1080, LR_WH)
            cv2.imwrite(str(lr_p), cv2.cvtColor(lr_720, cv2.COLOR_RGB2BGR))
        return {
            "id": name,
            "source": source,
            "mode": mode,
            "hr_1080p": to_wsl_path(hr_p),
            "lr_720p": to_wsl_path(lr_p),
        }

    # Partition gi_single_pool (Town07 seqs 04..18, ~880 frames) uniformly into:
    # - 100 frames for unseen_srgd_ue5 (GameIR UE4 deferred render)
    # - 38 frames for unseen_aaa_multi_no_aa
    # - 32 frames for unseen_aaa_multi_taa
    gi_picked = [gi_single_pool[int(i)] for i in np.linspace(0, len(gi_single_pool) - 1, 170, dtype=int)]
    gi_ue5_paths = gi_picked[:100]
    gi_noaa_paths = gi_picked[100:138]
    gi_taa_paths = gi_picked[138:170]

    # Category 1: unseen_srgd_ue5 (100 frames)
    cat_ue5: List[dict] = []
    d_ue_hr = OUT_BENCH_DIR / "ue4_town07" / "hr_1080p"
    d_ue_hr.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(gi_ue5_paths):
        hp = d_ue_hr / f"gi_ue4_t07_{i:03d}.png"
        if overwrite_assets or not hp.exists():
            cv2.imwrite(str(hp), cv2.cvtColor(resize_to_1080p_cover(load_rgb_path(p)), cv2.COLOR_RGB2BGR))
        cat_ue5.append({"id": f"gi_ue4_t07_{i:03d}", "source": "GameIR_Town07_UE4", "hr_1080p": to_wsl_path(hp)})

    # Partition Ghostwire_Tokyo into no_aa (40) vs taa (35) vs temp_pan (rem 28)
    gw_noaa_idx = set(np.linspace(0, len(ghostwire_paths) - 1, min(40, len(ghostwire_paths) // 2), dtype=int).tolist())
    gw_rem_idx = [i for i in range(len(ghostwire_paths)) if i not in gw_noaa_idx]
    gw_taa_idx = set([gw_rem_idx[int(k)] for k in np.linspace(0, len(gw_rem_idx) - 1, min(35, len(gw_rem_idx)), dtype=int)])
    gw_noaa_paths = [ghostwire_paths[i] for i in sorted(gw_noaa_idx)]
    gw_taa_paths = [ghostwire_paths[i] for i in sorted(gw_taa_idx)]

    # Partition Grip bench (35) into no_aa (22) vs taa (13)
    grip_noaa_cnt = min(22, (len(grip_bench_paths) * 2) // 3)
    grip_noaa_paths = grip_bench_paths[:grip_noaa_cnt]
    grip_taa_paths = grip_bench_paths[grip_noaa_cnt:]

    n_zov_b_noaa = min(5, len(zov_bench_paths))
    n_zov_b_taa = len(zov_bench_paths) - n_zov_b_noaa

    # Category 2: unseen_aaa_multi_no_aa (100 frames)
    cat_noaa: List[dict] = []
    for i, p in enumerate(gw_noaa_paths):
        cat_noaa.append(_save_bench_frame(load_rgb_path(p), "aaa_no_aa", f"gw_noaa_{i:03d}", "Ghostwire_Tokyo_8K", "no_aa"))
    for i, p in enumerate(grip_noaa_paths):
        cat_noaa.append(_save_bench_frame(load_rgb_path(p), "aaa_no_aa", f"grip_noaa_{i:03d}", "SuperScale_GRIP_8K", "no_aa"))
    for i, p in enumerate(zov_bench_paths[:n_zov_b_noaa]):
        cat_noaa.append(_save_bench_frame(load_rgb_path(p), "aaa_no_aa", f"zovda_noaa_{i:03d}", "Zovda_4K", "no_aa"))
    for i, p in enumerate(gi_noaa_paths):
        cat_noaa.append(_save_bench_frame(load_rgb_path(p), "aaa_no_aa", f"gameir_v3_noaa_{i:03d}", "GameIR_Town07", "no_aa"))

    # Category 3: unseen_aaa_multi_taa (80 frames)
    cat_taa: List[dict] = []
    for i, p in enumerate(gw_taa_paths):
        cat_taa.append(_save_bench_frame(load_rgb_path(p), "aaa_taa", f"gw_taa_{i:03d}", "Ghostwire_Tokyo_8K_TAA", "taa"))
    for i, p in enumerate(grip_taa_paths):
        cat_taa.append(_save_bench_frame(load_rgb_path(p), "aaa_taa", f"grip_taa_{i:03d}", "SuperScale_GRIP_8K_TAA", "taa"))
    for i, p in enumerate(zov_bench_paths[n_zov_b_noaa:]):
        cat_taa.append(_save_bench_frame(load_rgb_path(p), "aaa_taa", f"zovda_taa_{i:03d}", "Zovda_4K_TAA", "taa"))
    for i, p in enumerate(gi_taa_paths):
        cat_taa.append(_save_bench_frame(load_rgb_path(p), "aaa_taa", f"gameir_v3_taa_{i:03d}", "GameIR_Town07_TAA", "taa"))

    # Category 4: unseen_3d_hud_text (80 frames over held-out v3 bench frames)
    cat_hud: List[dict] = []
    hud_rng = np.random.default_rng(8888)
    d_hud_hr = OUT_BENCH_DIR / "hud_3d" / "hr_1080p"
    d_hud_lr = OUT_BENCH_DIR / "hud_3d" / "lr_720p"
    d_hud_m = OUT_BENCH_DIR / "hud_3d" / "mask_1080p"
    d_hud_hr.mkdir(parents=True, exist_ok=True)
    d_hud_lr.mkdir(parents=True, exist_ok=True)
    d_hud_m.mkdir(parents=True, exist_ok=True)

    hud_src_refs: List[Tuple[str, str, str]] = []
    for i in range(32):
        r = cat_noaa[i % len(gw_noaa_paths)]
        hud_src_refs.append((f"hud_v3_gw_{i:03d}", "Ghostwire_Tokyo_8K_HUD", r["hr_1080p"]))
    for i in range(16):
        r = cat_noaa[len(gw_noaa_paths) + (i % max(1, len(grip_noaa_paths)))]
        hud_src_refs.append((f"hud_v3_grip_{i:03d}", "SuperScale_GRIP_HUD", r["hr_1080p"]))
    for i in range(32):
        r = cat_ue5[(i * 3) % len(cat_ue5)]
        hud_src_refs.append((f"hud_v3_gi_{i:03d}", "GameIR_Town07_HUD", r["hr_1080p"]))

    for name, src_tag, hr_path in hud_src_refs:
        hp = d_hud_hr / f"{name}.png"
        lp = d_hud_lr / f"{name}.png"
        mp = d_hud_m / f"{name}.png"
        if overwrite_assets or not (hp.exists() and lp.exists() and mp.exists()):
            hr_base = load_rgb_path(hr_path)
            lr_base = det_degrader.degrade(hr_base, LR_WH)
            lr_h, hr_h, mask = hud_aug.apply_pair(lr_base, hr_base, hud_rng, return_hr_mask=True)
            cv2.imwrite(str(hp), cv2.cvtColor(hr_h, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(lp), cv2.cvtColor(lr_h, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mp), (mask * 255).astype(np.uint8))
        cat_hud.append({
            "id": name,
            "source": src_tag,
            "hr_1080p": to_wsl_path(hp),
            "lr_720p": to_wsl_path(lp),
            "hud_mask": to_wsl_path(mp),
        })

    # Category 5: unseen_2d_rpg (fill to 480 total unseen frames from completely unused Kenney 2D packs)
    n_2d_bench = max(100, 480 - (len(cat_ue5) + len(cat_noaa) + len(cat_taa) + len(cat_hud)))
    cat_2d: List[dict] = []
    kenney_dir = REPO_ROOT / "datasets" / "kenney_raw"
    d_2d_hr = OUT_BENCH_DIR / "rpg_2d_v3" / "hr_1080p"
    d_2d_lr = OUT_BENCH_DIR / "rpg_2d_v3" / "lr_720p"
    d_2d_hr.mkdir(parents=True, exist_ok=True)
    d_2d_lr.mkdir(parents=True, exist_ok=True)
    rpg_rng = np.random.default_rng(9090)
    v_canvases = [(320, 180), (480, 270), (640, 360)]
    f_modes = ["nearest", "bilinear", "box"]

    terrain, sprites = discover_pack_tiles(kenney_dir, V3_UNUSED_KENNEY_PACKS)
    for i in range(n_2d_bench):
        hp = d_2d_hr / f"rpg_v3_{i:04d}.png"
        lp = d_2d_lr / f"rpg_v3_{i:04d}.png"
        if overwrite_assets or not (hp.exists() and lp.exists()):
            vwh = v_canvases[int(rpg_rng.integers(0, len(v_canvases)))]
            fmode = f_modes[int(rpg_rng.integers(0, len(f_modes)))]
            world, ents = render_world_canvas(terrain, sprites, 64, 40, rpg_rng)
            cx = float(rpg_rng.uniform(0, world.width - vwh[0]))
            cy = float(rpg_rng.uniform(0, world.height - vwh[1]))
            ui = sample_ui_spec(rpg_rng)
            pair = render_viewport_pair(world, ents, cx, cy, vwh, ui, fmode)
            cv2.imwrite(str(hp), cv2.cvtColor(pair["hr_1080p"], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(lp), cv2.cvtColor(pair["lr_720p"], cv2.COLOR_RGB2BGR))
        cat_2d.append({
            "id": f"rpg_v3_{i:04d}",
            "source": f"v3_unseen_pack_{i % len(V3_UNUSED_KENNEY_PACKS)}",
            "hr_1080p": to_wsl_path(hp),
            "lr_720p": to_wsl_path(lp),
        })

    # Temporal sequences (120 pairs): 60 consecutive GameIR test_v3 + 60 Ghostwire 3px/6px pan pairs
    temp_seqs: List[dict] = []
    d_gi_t = OUT_BENCH_DIR / "temp_gameir_v3_1080p"
    d_gw_t = OUT_BENCH_DIR / "temp_ghostwire_pan_1080p"
    d_gi_t.mkdir(parents=True, exist_ok=True)
    d_gw_t.mkdir(parents=True, exist_ok=True)

    # Group gi_temp_pool by sequence prefix so consecutive pairs belong to same shot
    gi_by_seq: Dict[str, List[Path]] = {}
    for p in gi_temp_pool:
        parts = p.name.split("__")
        seq_key = "__".join(parts[:2]) if len(parts) >= 2 else "seq"
        gi_by_seq.setdefault(seq_key, []).append(p)
    for sk,plist in sorted(gi_by_seq.items()):
        plist = sorted(plist)
        for k in range(len(plist) - 1):
            if len(temp_seqs) >= 60:
                break
            o0 = d_gi_t / f"gi_{len(temp_seqs):03d}_0.png"
            o1 = d_gi_t / f"gi_{len(temp_seqs):03d}_1.png"
            if overwrite_assets or not (o0.exists() and o1.exists()):
                cv2.imwrite(str(o0), cv2.cvtColor(resize_to_1080p_cover(load_rgb_path(plist[k])), cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(o1), cv2.cvtColor(resize_to_1080p_cover(load_rgb_path(plist[k + 1])), cv2.COLOR_RGB2BGR))
            temp_seqs.append({"source": f"GameIR_Town07_{sk}", "hr0": to_wsl_path(o0), "hr1": to_wsl_path(o1)})
        if len(temp_seqs) >= 60:
            break

    pan_rng = np.random.default_rng(5151)
    gw_pan_pool = [ghostwire_paths[i] for i in range(len(ghostwire_paths)) if i not in gw_noaa_idx and i not in gw_taa_idx]
    if len(gw_pan_pool) < 60:
        gw_pan_pool = ghostwire_paths
    for k in range(120 - len(temp_seqs)):
        p = gw_pan_pool[k % len(gw_pan_pool)]
        o0 = d_gw_t / f"gw_pan_{k:03d}_0.png"
        o1 = d_gw_t / f"gw_pan_{k:03d}_1.png"
        if overwrite_assets or not (o0.exists() and o1.exists()):
            big = resize_to_1080p_cover(load_rgb_path(p), (1936, 1096))
            dx = int(pan_rng.choice([-6, -3, 3, 6]))
            dy = int(pan_rng.choice([-6, -3, 0, 3, 6]))
            h0 = big[8 : 8 + 1080, 8 : 8 + 1920]
            h1 = big[8 + dy : 8 + dy + 1080, 8 + dx : 8 + dx + 1920]
            cv2.imwrite(str(o0), cv2.cvtColor(h0, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(o1), cv2.cvtColor(h1, cv2.COLOR_RGB2BGR))
        temp_seqs.append({"source": "Ghostwire_Tokyo_Pan", "hr0": to_wsl_path(o0), "hr1": to_wsl_path(o1)})

    bench_v3 = {
        "version": "v3_diverse_unseen_720p",
        "total_frames": len(cat_ue5) + len(cat_noaa) + len(cat_taa) + len(cat_hud) + len(cat_2d),
        "total_temporal_pairs": len(temp_seqs),
        "leakage_policy": (
            "Strictly disjoint from v2 benchmark (Prey/NFS_Payback/Town05/SRGD_test/Kenney_test), "
            "v3 training sources (fastcache_v3), and val_diverse_v3.json; verified via canonical path, "
            "SHA-256, SuperScale grip source_id exclusion, and 64-bit dHash/pHash."
        ),
        "categories": {
            "unseen_srgd_ue5": cat_ue5,
            "unseen_aaa_multi_no_aa": cat_noaa,
            "unseen_aaa_multi_taa": cat_taa,
            "unseen_3d_hud_text": cat_hud,
            "unseen_2d_rpg": cat_2d,
        },
        "temporal_sequences": temp_seqs,
    }
    (OUT_MANIFESTS / "benchmark_720p_v3_diverse.json").write_text(json.dumps(bench_v3, indent=2) + "\n")
    print(
        f"[ok] benchmark_720p_v3_diverse.json written: {bench_v3['total_frames']} frames "
        f"({ {k: len(v) for k, v in bench_v3['categories'].items()} }) + {len(temp_seqs)} temporal pairs",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Record exact v3_train_sources.json for leakage audit
    # ------------------------------------------------------------------
    train_paths: List[str] = []
    for g in KIM_V3_TRAIN_GAMES:
        train_paths.extend(to_wsl_path(p) for p in list_images(RAW_V2 / "kim_8k_aaa" / g))
    for g in ("the_witcher_3", "shadow_of_the_tomb_raider"):
        train_paths.extend(to_wsl_path(p) for p in list_images(RAW_V2 / "kim_superscale" / "originals" / "hr" / g))
    train_paths.extend(to_wsl_path(p) for p in list_images(RAW_V2 / "gameir_sr" / "train") if "town07" not in p.name.lower())

    train_paths.extend(to_wsl_path(e["hr_1080p"]) for e in srgd["splits"]["train"])
    for e in rpg2d["splits"]["train"]:
        train_paths.append(to_wsl_path(e["hr_1080p"]))
        train_paths.append(to_wsl_path(e["lr_720p"]))

    train_src_manifest = {
        "version": "v3_train_sources",
        "excluded_superscale_sids": sorted(grip_sids),
        "paths": sorted(set(train_paths)),
    }
    (OUT_MANIFESTS / "v3_train_sources.json").write_text(json.dumps(train_src_manifest, indent=2) + "\n")
    return val_manifest, bench_v3, train_src_manifest


def collect_parquet_hr_bytes(pq_paths: List[Path], col_name: str, exclude_source_ids: Set[int] | None = None) -> List[bytes]:
    blobs: List[bytes] = []
    for p in pq_paths:
        cols = [col_name] + (["source_id"] if exclude_source_ids is not None else [])
        tbl = pq.read_table(p, columns=cols)
        col = tbl[col_name].to_pylist()
        sids = tbl["source_id"].to_pylist() if exclude_source_ids is not None else None
        for idx, item in enumerate(col):
            if sids is not None and int(sids[idx]) in exclude_source_ids:
                continue
            b = item.get("bytes") if isinstance(item, dict) else item
            if b:
                blobs.append(bytes(b))
    return blobs


def build_fastcache_v3(grip_sids: Set[int], parquet_tmp: Path | None = None) -> None:
    t0 = time.time()
    rng = np.random.default_rng(2027)
    degrader = GameRenderDegrader(deterministic=False)
    hud_aug = DualResHUDAugmentor()

    OUT_CACHE.mkdir(parents=True, exist_ok=True)
    srgd = json.loads((OLD_MANIFESTS / "srgd_manifest.json").read_text())
    rpg2d = json.loads((OLD_MANIFESTS / "rpg2d_manifest.json").read_text())

    srgd_train_paths = [from_wsl_path(e["hr_1080p"]) for e in srgd["splits"]["train"]]
    rpg_train_entries = rpg2d["splits"]["train"]

    kim_train_paths: List[Path] = []
    for g in KIM_V3_TRAIN_GAMES:
        kim_train_paths.extend(list_images(RAW_V2 / "kim_8k_aaa" / g))

    ss_orig_train_paths: List[Path] = []
    for g in ("the_witcher_3", "shadow_of_the_tomb_raider"):
        ss_orig_train_paths.extend(list_images(RAW_V2 / "kim_superscale" / "originals" / "hr" / g))

    gameir_train_paths = [p for p in list_images(RAW_V2 / "gameir_sr" / "train") if "town07" not in p.name.lower()]

    if parquet_tmp is not None and (parquet_tmp / "ss_blobs.pkl").exists() and (parquet_tmp / "lsdir_blobs.pkl").exists():
        import pickle
        with open(parquet_tmp / "ss_blobs.pkl", "rb") as f:
            ss_train_blobs = pickle.load(f)
        with open(parquet_tmp / "lsdir_blobs.pkl", "rb") as f:
            lsdir_blobs = pickle.load(f)
    else:
        assert pq is not None, "pyarrow required unless --parquet-tmp is provided"
        ss_pqs = sorted((RAW_V2 / "kim_superscale" / "data").glob("*.parquet"))[:5]
        lsdir_pqs = sorted((RAW_V2 / "lsdir_natural" / "data").glob("*.parquet"))
        ss_train_blobs = collect_parquet_hr_bytes(ss_pqs, "hr", exclude_source_ids=grip_sids)
        lsdir_blobs = collect_parquet_hr_bytes(lsdir_pqs, "image")

    print(
        f"[cache-v3-pools] kim_8k={len(kim_train_paths)}, ss_orig={len(ss_orig_train_paths)}, "
        f"ss_blobs={len(ss_train_blobs)} (excl sids={sorted(grip_sids)}), "
        f"srgd={len(srgd_train_paths)}, gameir={len(gameir_train_paths)}, "
        f"lsdir={len(lsdir_blobs)}, rpg2d={len(rpg_train_entries)}",
        flush=True,
    )

    N_TOTAL = 128000
    N_TEMP = 6000
    lr_mm = np.lib.format.open_memmap(OUT_CACHE / "train_lr.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL, LR_P, LR_P, 3))
    hr_mm = np.lib.format.open_memmap(OUT_CACHE / "train_hr.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL, HR_P, HR_P, 3))
    dom_mm = np.lib.format.open_memmap(OUT_CACHE / "train_domain.npy", mode="w+", dtype=np.uint8, shape=(N_TOTAL,))

    cursor = 0
    n_ge6 = 0
    n_lt4 = 0

    def _emit_from_img(
        img: np.ndarray,
        n_patches: int,
        domain_id: int,
        multi_scale: bool = True,
        flat_dc_only: bool = False,
    ) -> None:
        nonlocal cursor, n_ge6, n_lt4
        if multi_scale and img.shape[1] >= 3840:
            scales = [HR_WH, (2560, 1440), (3840, 2160)]
        elif multi_scale and img.shape[1] >= 2560:
            scales = [HR_WH, (2560, 1440)]
        else:
            scales = [None]
        views = [img if s is None else cv2.resize(img, s, interpolation=cv2.INTER_AREA) for s in scales]
        for _ in range(n_patches):
            v = views[int(rng.integers(0, len(views)))]
            hr_p, sob = pick_hard_mined_crop(v, HR_P, rng, n_cands=16, min_sobel=6.0, flat_dc_only=flat_dc_only)
            if sob >= 6.0:
                n_ge6 += 1
            if sob < 4.0:
                n_lt4 += 1
            lr_p = degrader.degrade_diverse(hr_p, (LR_P, LR_P), rng)
            lr_mm[cursor] = lr_p
            hr_mm[cursor] = hr_p
            dom_mm[cursor] = domain_id
            cursor += 1

    # Bucket 1 (42% = 53,760): 9-game Kim 8K (35,000) + SuperScale shards 0..4 (9,760) + SuperScale orig tw3/sottr (9,000)
    t_s = time.time()
    n_kim = 35000
    base, rem = divmod(n_kim, len(kim_train_paths))
    for i, p in enumerate(kim_train_paths):
        _emit_from_img(load_rgb_path(p), base + (1 if i < rem else 0), domain_id=0, multi_scale=True)
        if (i + 1) % 200 == 0:
            print(f"  [Bucket 1 Kim8K] {i+1}/{len(kim_train_paths)} -> cursor={cursor}", flush=True)

    n_ss_blob = 9760
    ss_order = rng.permutation(len(ss_train_blobs))
    per_ss = max(1, math.ceil(n_ss_blob / len(ss_train_blobs)))
    em_ss = 0
    for idx in ss_order:
        if em_ss >= n_ss_blob:
            break
        take = min(per_ss, n_ss_blob - em_ss)
        _emit_from_img(decode_parquet_img(ss_train_blobs[int(idx)]), take, domain_id=0, multi_scale=False)
        em_ss += take

    n_ss_orig = 9000
    base, rem = divmod(n_ss_orig, len(ss_orig_train_paths))
    for i, p in enumerate(ss_orig_train_paths):
        _emit_from_img(load_rgb_path(p), base + (1 if i < rem else 0), domain_id=0, multi_scale=True)
    print(f"  [ok] Bucket 1 (8K AAA + SuperScale 42%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # Bucket 2 (20% = 25,600): UE4/UE5 (SRGD train 8,600 + GameIR train 17,000)
    t_s = time.time()
    for paths, total_n in [(srgd_train_paths, 8600), (gameir_train_paths, 17000)]:
        base, rem = divmod(total_n, len(paths))
        for i, p in enumerate(paths):
            cnt = base + (1 if i < rem else 0)
            if cnt > 0:
                img = load_rgb_path(p)
                if img.shape[1] > 1920:
                    img = resize_to_1080p_cover(img)
                _emit_from_img(img, cnt, domain_id=0, multi_scale=False)
    print(f"  [ok] Bucket 2 (UE4/UE5 20%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # Bucket 3 (16% = 20,480): 3D + DualResHUD (1,024 frames x 20 patches: 16 HUD + 4 bg)
    t_s = time.time()
    hud_frames = 1024
    hud_pool = kim_train_paths + ss_orig_train_paths + srgd_train_paths + gameir_train_paths
    hud_picks = rng.choice(len(hud_pool), size=hud_frames, replace=(len(hud_pool) < hud_frames))
    for idx in hud_picks:
        hr_base = resize_to_1080p_cover(load_rgb_path(hud_pool[int(idx)]))
        lr_base = degrader.degrade_diverse(hr_base, LR_WH, rng)
        lr_h, hr_h, mask = hud_aug.apply_pair(lr_base, hr_base, rng, return_hr_mask=True)
        ys, xs = np.where(mask > 0)
        for pk in range(20):
            if pk < 16 and len(ys) > 0:
                sel = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[sel]), int(xs[sel])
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
    print(f"  [ok] Bucket 3 (3D + DualResHUD 16%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # Bucket 4 (10% = 12,800): LSDIR shards 0..19
    t_s = time.time()
    n_lsdir = 12800
    ls_order = rng.permutation(len(lsdir_blobs))
    per_ls = max(1, math.ceil(n_lsdir / len(lsdir_blobs)))
    em_ls = 0
    for idx in ls_order:
        if em_ls >= n_lsdir:
            break
        take = min(per_ls, n_lsdir - em_ls)
        _emit_from_img(decode_parquet_img(lsdir_blobs[int(idx)]), take, domain_id=0, multi_scale=False)
        em_ls += take
    print(f"  [ok] Bucket 4 (LSDIR 10%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # Bucket 5 (7% = 8,960): Kenney 2D RPG train (domain_id=1)
    t_s = time.time()
    n_2d = 8960
    base, rem = divmod(n_2d, len(rpg_train_entries))
    for i, e in enumerate(rpg_train_entries):
        cnt = base + (1 if i < rem else 0)
        lr_full = load_rgb_path(e["lr_720p"])
        hr_full = load_rgb_path(e["hr_1080p"])
        for _ in range(cnt):
            ly = int(rng.integers(0, (LR_WH[1] - LR_P) // 2 + 1)) * 2
            lx = int(rng.integers(0, (LR_WH[0] - LR_P) // 2 + 1)) * 2
            hy = (ly // 2) * 3
            hx = (lx // 2) * 3
            lr_mm[cursor] = lr_full[ly : ly + LR_P, lx : lx + LR_P]
            hr_mm[cursor] = hr_full[hy : hy + HR_P, hx : hx + HR_P]
            dom_mm[cursor] = 1
            cursor += 1
    print(f"  [ok] Bucket 5 (Kenney 2D 7%): cursor={cursor} in {time.time()-t_s:.1f}s", flush=True)

    # Bucket 6 (5% = 6,400): Dedicated Flat-DC bucket (sobel < 4.0)
    t_s = time.time()
    n_flat = N_TOTAL - cursor
    assert n_flat == 6400, f"Expected 6400 flat-DC patches, got {n_flat}"
    flat_pool = kim_train_paths + srgd_train_paths + gameir_train_paths
    flat_order = rng.permutation(len(flat_pool))
    f_idx = 0
    while cursor < N_TOTAL:
        img = resize_to_1080p_cover(load_rgb_path(flat_pool[int(flat_order[f_idx % len(flat_order)])]))
        f_idx += 1
        # Try up to 4 candidate crops of size HR_P seeking sobel < 4.0; accept up to 8 per frame if smooth
        emitted_here = 0
        for _ in range(24):
            if cursor >= N_TOTAL or emitted_here >= 8:
                break
            hr_p, sob = pick_hard_mined_crop(img, HR_P, rng, n_cands=16, flat_dc_only=True)
            if sob < 4.0 or f_idx > len(flat_order) * 2:
                if sob < 4.0:
                    n_lt4 += 1
                lr_mm[cursor] = degrader.degrade_diverse(hr_p, (LR_P, LR_P), rng)
                hr_mm[cursor] = hr_p
                dom_mm[cursor] = 0
                cursor += 1
                emitted_here += 1
    assert cursor == N_TOTAL, f"Patch count mismatch: {cursor} != {N_TOTAL}"
    lr_mm.flush(); hr_mm.flush(); dom_mm.flush()
    print(f"  [ok] Bucket 6 (Flat-DC 5%): cursor={cursor}/{N_TOTAL} in {time.time()-t_s:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Build 6,000 Temporal Pairs (shared params + 50% static HUD jitter)
    # ------------------------------------------------------------------
    t_s = time.time()
    tlr0 = np.lib.format.open_memmap(OUT_CACHE / "temp_lr0.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, LR_P, LR_P, 3))
    tlr1 = np.lib.format.open_memmap(OUT_CACHE / "temp_lr1.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, LR_P, LR_P, 3))
    thr0 = np.lib.format.open_memmap(OUT_CACHE / "temp_hr0.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, HR_P, HR_P, 3))
    thr1 = np.lib.format.open_memmap(OUT_CACHE / "temp_hr1.npy", mode="w+", dtype=np.uint8, shape=(N_TEMP, HR_P, HR_P, 3))

    seq_pairs: List[Tuple[Path, Path]] = []
    srgd_tr_by_sc: Dict[str, List[dict]] = {}
    for e in srgd["splits"]["train"]:
        srgd_tr_by_sc.setdefault(e["scene"], []).append(e)
    for sc, items in sorted(srgd_tr_by_sc.items()):
        items = sorted(items, key=lambda x: int(x["seq_index"]))
        for k in range(len(items) - 1):
            seq_pairs.append((from_wsl_path(items[k]["hr_1080p"]), from_wsl_path(items[k + 1]["hr_1080p"])))

    gi_by_seq: Dict[str, List[Path]] = {}
    for p in gameir_train_paths:
        parts = p.name.split("__")
        sk = "__".join(parts[:2]) if len(parts) >= 2 else p.parent.name
        gi_by_seq.setdefault(sk, []).append(p)
    for sk, plist in sorted(gi_by_seq.items()):
        plist = sorted(plist)
        for k in range(len(plist) - 1):
            seq_pairs.append((plist[k], plist[k + 1]))

    tcur = 0
    n_hud_temp = 0

    def _emit_temp_pair_from_1080(h0: np.ndarray, h1: np.ndarray, with_hud: bool) -> None:
        nonlocal tcur, n_hud_temp
        params = degrader.sample_diverse_params(rng, p_noaa=0.35, p_taa=0.45)
        params["sigma_n"] = 0.0  # deterministic temporal degradation without synthetic random grain
        l0 = degrader.degrade_with_params(h0, LR_WH, params)
        l1 = degrader.degrade_with_params(h1, LR_WH, params)
        hr_mask = None
        if with_hud:
            spec = hud_aug.sample_spec(rng)
            l0, h0, hr_mask = hud_aug.apply_pair_with_spec(l0, h0, spec, return_hr_mask=True)
            l1, h1, _ = hud_aug.apply_pair_with_spec(l1, h1, spec, return_hr_mask=False)
            n_hud_temp += 1

        if with_hud and hr_mask is not None and rng.random() < 0.80:
            ys, xs = np.where(hr_mask > 0)
            if len(ys) > 0:
                sel = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[sel]), int(xs[sel])
                ly = int(np.clip((cy // 3) * 2 - LR_P // 2, 0, LR_WH[1] - LR_P))
                lx = int(np.clip((cx // 3) * 2 - LR_P // 2, 0, LR_WH[0] - LR_P))
                ly = (ly // 2) * 2
                lx = (lx // 2) * 2
            else:
                ly = int(rng.integers(0, (LR_WH[1] - LR_P) // 2 + 1)) * 2
                lx = int(rng.integers(0, (LR_WH[0] - LR_P) // 2 + 1)) * 2
        else:
            ly = int(rng.integers(0, (LR_WH[1] - LR_P) // 2 + 1)) * 2
            lx = int(rng.integers(0, (LR_WH[0] - LR_P) // 2 + 1)) * 2

        hy = (ly // 2) * 3
        hx = (lx // 2) * 3
        tlr0[tcur] = l0[ly : ly + LR_P, lx : lx + LR_P]
        tlr1[tcur] = l1[ly : ly + LR_P, lx : lx + LR_P]
        thr0[tcur] = h0[hy : hy + HR_P, hx : hx + HR_P]
        thr1[tcur] = h1[hy : hy + HR_P, hx : hx + HR_P]
        tcur += 1

    # 3,000 consecutive sequence pairs (600 pairs x 5 crops, 50% with static HUD)
    seq_picks = rng.choice(len(seq_pairs), size=600, replace=(len(seq_pairs) < 600))
    for i, idx in enumerate(seq_picks):
        p0, p1 = seq_pairs[int(idx)]
        h0 = resize_to_1080p_cover(load_rgb_path(p0))
        h1 = resize_to_1080p_cover(load_rgb_path(p1))
        for j in range(5):
            with_hud = ((i * 5 + j) % 2 == 0)
            _emit_temp_pair_from_1080(h0, h1, with_hud=with_hud)

    # 3,000 camera-pan pairs (600 frames x 5 crops, 50% with static HUD)
    pan_pool = kim_train_paths + ss_orig_train_paths + gameir_train_paths
    pan_picks = rng.choice(len(pan_pool), size=600, replace=(len(pan_pool) < 600))
    for i, idx in enumerate(pan_picks):
        big = resize_to_1080p_cover(load_rgb_path(pan_pool[int(idx)]), (1936, 1096))
        h0 = big[8 : 8 + 1080, 8 : 8 + 1920]
        for j in range(5):
            dy = int(rng.choice([-6, -3, 0, 3, 6]))
            dx = int(rng.choice([-6, -3, 3, 6]))
            h1 = big[8 + dy : 8 + dy + 1080, 8 + dx : 8 + dx + 1920]
            with_hud = ((i * 5 + j) % 2 == 0)
            _emit_temp_pair_from_1080(h0, h1, with_hud=with_hud)

    assert tcur == N_TEMP, f"Temporal count mismatch: {tcur} != {N_TEMP}"
    tlr0.flush(); tlr1.flush(); thr0.flush(); thr1.flush()

    meta = {
        "version": "v3_diverse_720p",
        "n_train": N_TOTAL,
        "n_domain_3d": int((dom_mm == 0).sum()),
        "n_domain_2d": int((dom_mm == 1).sum()),
        "n_temporal": N_TEMP,
        "n_temporal_with_hud": n_hud_temp,
        "n_patches_sobel_ge_6": n_ge6,
        "n_patches_sobel_lt_4": n_lt4,
        "lr_patch": LR_P,
        "hr_patch": HR_P,
        "excluded_superscale_grip_sids": sorted(grip_sids),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_CACHE / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== FASTCACHE V3 DONE: {meta} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--overwrite-assets", action="store_true")
    parser.add_argument("--parquet-tmp", type=Path, default=None)
    args = parser.parse_args()

    ss_pqs = sorted((RAW_V2 / "kim_superscale" / "data").glob("*.parquet"))
    grip_paths = list_images(RAW_V2 / "kim_superscale" / "originals" / "hr" / "grip")
    grip_sids = identify_grip_source_ids(
        ss_pqs, grip_paths, OUT_MANIFESTS / "superscale_grip_sids.json"
    )
    pq_recs_path = (args.parquet_tmp / "parquet_recs.json") if args.parquet_tmp is not None else None

    if not args.cache_only:
        build_v3_manifests(grip_sids, overwrite_assets=args.overwrite_assets)
        print("=== Running pre-cache leakage audit (MUST pass with 0 overlaps) ===", flush=True)
        audit = run_leakage_audit(
            repo_root=REPO_ROOT,
            max_dist=6,
            include_parquet_blobs=True,
            out_path=OUT_MANIFESTS / "v3_leakage_audit.json",
            parquet_recs_path=pq_recs_path,
        )
        print(f"[leakage-audit] status={audit['status']}, total_overlaps={audit['total_overlaps']}", flush=True)
        assert audit["total_overlaps"] == 0, f"Leakage detected! Check {OUT_MANIFESTS / 'v3_leakage_audit.json'}"

    if not args.manifests_only:
        audit_p = OUT_MANIFESTS / "v3_leakage_audit.json"
        assert audit_p.exists(), "Run without --cache-only first so v3_leakage_audit.json is verified!"
        pre_audit = json.loads(audit_p.read_text())
        assert pre_audit["total_overlaps"] == 0, "Refusing to build fastcache_v3 with non-zero leakage!"
        build_fastcache_v3(grip_sids, parquet_tmp=args.parquet_tmp)
        # Re-run leakage audit after cache build as final verification
        audit = run_leakage_audit(
            repo_root=REPO_ROOT,
            max_dist=6,
            include_parquet_blobs=True,
            out_path=OUT_MANIFESTS / "v3_leakage_audit.json",
            parquet_recs_path=pq_recs_path,
        )
        assert audit["total_overlaps"] == 0, "Post-cache leakage audit failed!"
        print("[ok] Post-cache leakage audit PASS (0 overlaps)", flush=True)


if __name__ == "__main__":
    main()
