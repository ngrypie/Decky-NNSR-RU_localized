#!/usr/bin/env python3
"""Pre-extract balanced aligned training patch caches onto fast local ext4 (/tmp/autosr_fastcache)
so RX 9070 XT GPU training is compute-saturated rather than WSL2 9P I/O bound.
"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
from tqdm import tqdm

from datasets.degradation import GameRenderDegrader
from datasets.gaming_sr_dataset import SCALE_SPECS, load_rgb_u8
from datasets.hud_augment import DualResHUDAugmentor


def _crop_aligned_pair(
    lr: np.ndarray,
    hr: np.ndarray,
    lr_patch: int,
    hr_patch: int,
    rng: np.random.Generator,
    prefer_hud_region: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    lh, lw = lr.shape[:2]
    hh, hw = hr.shape[:2]

    # Compute rational grid step so LR crop top-left maps EXACTLY to integer HR coordinates
    # 540p->1080p (2x): step_lr=1, step_hr=2
    # 720p->1080p (3/2): step_lr=2, step_hr=3
    # 900p->1080p (6/5): step_lr=5, step_hr=6
    if hh * 1 == lh * 2:
        step_lr, step_hr = 1, 2
    elif hh * 2 == lh * 3:
        step_lr, step_hr = 2, 3
    elif hh * 5 == lh * 6:
        step_lr, step_hr = 5, 6
    else:
        raise ValueError(f"Unsupported rational ratio: {lw}x{lh} -> {hw}x{hh}")

    max_gx = (lw - lr_patch) // step_lr
    max_gy = (lh - lr_patch) // step_lr

    if prefer_hud_region and rng.random() < 0.7:
        # Bias toward HUD regions: top-left bars, top-right minimap, bottom subtitle/dialogue box
        zone = int(rng.integers(0, 3))
        if zone == 0:
            gx = int(rng.integers(0, max(1, max_gx // 4)))
            gy = int(rng.integers(0, max(1, max_gy // 4)))
        elif zone == 1:
            gx = int(rng.integers(max(0, 3 * max_gx // 4), max_gx + 1))
            gy = int(rng.integers(0, max(1, max_gy // 4)))
        else:
            gx = int(rng.integers(max(0, max_gx // 5), max(1, 4 * max_gx // 5)))
            gy = int(rng.integers(max(0, 3 * max_gy // 4), max_gy + 1))
    else:
        gx = int(rng.integers(0, max_gx + 1))
        gy = int(rng.integers(0, max_gy + 1))

    lx, ly = gx * step_lr, gy * step_lr
    hx, hy = gx * step_hr, gy * step_hr
    return (
        lr[ly:ly + lr_patch, lx:lx + lr_patch],
        hr[hy:hy + hr_patch, hx:hx + hr_patch],
    )


def build_cache_for_scale(
    manifest_dir: Path,
    cache_root: Path,
    scale_key: str,
    n_3d_patches: int,
    n_2d_patches: int,
    n_temp_pairs: int,
    seed: int,
) -> None:
    spec = SCALE_SPECS[scale_key]
    lr_p, hr_p = spec["lr_patch"], spec["hr_patch"]
    out_dir = cache_root / scale_key
    if (out_dir / ".done").exists():
        print(f"[skip] Patch cache already built for {scale_key} at {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    srgd = json.loads((manifest_dir / "srgd_manifest.json").read_text())["splits"]["train"]
    rpg_data = json.loads((manifest_dir / "rpg2d_manifest.json").read_text())
    rpg_train = rpg_data["splits"]["train"]
    rpg_seqs = rpg_data["sequences"]["train"]

    rng = np.random.default_rng(seed + hash(scale_key) % 10000)
    degrader = GameRenderDegrader(deterministic=False)
    hud_aug = DualResHUDAugmentor()

    total_n = n_3d_patches + n_2d_patches
    lr_arr = np.empty((total_n, lr_p, lr_p, 3), dtype=np.uint8)
    hr_arr = np.empty((total_n, hr_p, hr_p, 3), dtype=np.uint8)
    dom_arr = np.empty((total_n,), dtype=np.uint8)  # 0=3D, 1=2D_RPG

    idx = 0
    # 1. Sample 3D SRGD frames (extract multiple patches per loaded frame for fast build)
    patches_per_frame = 16
    n_3d_frames = max(1, (n_3d_patches + patches_per_frame - 1) // patches_per_frame)
    frame_indices = rng.choice(len(srgd), size=n_3d_frames, replace=(n_3d_frames > len(srgd)))

    print(f"[{scale_key}] Extracting {n_3d_patches} 3D game patches (+40% dual-res HUD)...")
    for fi in tqdm(frame_indices, desc=f"{scale_key}-3D"):
        e = srgd[int(fi)]
        hr = load_rgb_u8(e["hr_1080p"])
        if scale_key == "540p" and "lr_540p" in e:
            lr = load_rgb_u8(e["lr_540p"])
        else:
            lr = degrader.degrade(hr, spec["lr_wh"], rng=rng)

        apply_hud = bool(rng.random() < 0.45)
        if apply_hud:
            lr, hr, _ = hud_aug.apply_pair(lr, hr, rng)

        for k in range(patches_per_frame):
            if idx >= n_3d_patches:
                break
            lp, hp = _crop_aligned_pair(lr, hr, lr_p, hr_p, rng, prefer_hud_region=(apply_hud and k < 6))
            lr_arr[idx] = lp
            hr_arr[idx] = hp
            dom_arr[idx] = 0
            idx += 1

    # 2. Sample 2D Pixel-Art RPG frames
    n_2d_frames = max(1, (n_2d_patches + patches_per_frame - 1) // patches_per_frame)
    rpg_indices = rng.choice(len(rpg_train), size=n_2d_frames, replace=(n_2d_frames > len(rpg_train)))
    print(f"[{scale_key}] Extracting {n_2d_patches} 2D Pixel-Art RPG patches...")
    for fi in tqdm(rpg_indices, desc=f"{scale_key}-2D"):
        e = rpg_train[int(fi)]
        hr = load_rgb_u8(e["hr_1080p"])
        lr = load_rgb_u8(e[f"lr_{scale_key}"])
        for k in range(patches_per_frame):
            if idx >= total_n:
                break
            lp, hp = _crop_aligned_pair(lr, hr, lr_p, hr_p, rng, prefer_hud_region=(k < 4))
            lr_arr[idx] = lp
            hr_arr[idx] = hp
            dom_arr[idx] = 1
            idx += 1

    # Shuffle combined patches
    perm = rng.permutation(total_n)
    np.save(out_dir / "train_lr.npy", lr_arr[perm])
    np.save(out_dir / "train_hr.npy", hr_arr[perm])
    np.save(out_dir / "train_domain.npy", dom_arr[perm])

    # 3. Extract consecutive temporal frame-pair patches (50% 3D SRGD contiguous frames, 50% 2D RPG sequences)
    print(f"[{scale_key}] Extracting {n_temp_pairs} temporal consecutive frame pairs...")
    t_lr0 = np.empty((n_temp_pairs, lr_p, lr_p, 3), dtype=np.uint8)
    t_lr1 = np.empty((n_temp_pairs, lr_p, lr_p, 3), dtype=np.uint8)
    t_hr0 = np.empty((n_temp_pairs, hr_p, hr_p, 3), dtype=np.uint8)
    t_hr1 = np.empty((n_temp_pairs, hr_p, hr_p, 3), dtype=np.uint8)

    # Find consecutive SRGD pairs in same scene
    srgd_pairs = [
        (srgd[i], srgd[i + 1])
        for i in range(len(srgd) - 1)
        if srgd[i]["scene"] == srgd[i + 1]["scene"] and srgd[i + 1]["seq_index"] == srgd[i]["seq_index"] + 1
    ]
    rpg_pairs = [
        (seq[t], seq[t + 1])
        for seq in rpg_seqs
        for t in range(len(seq) - 1)
    ]

    t_idx = 0
    per_pair = 8
    # Half from 3D, half from 2D RPG
    for is_2d, pool, target in [(False, srgd_pairs, n_temp_pairs // 2), (True, rpg_pairs, n_temp_pairs)]:
        while t_idx < target and pool:
            a, b = pool[int(rng.integers(0, len(pool)))]
            hr0 = load_rgb_u8(a["hr_1080p"])
            hr1 = load_rgb_u8(b["hr_1080p"])
            if is_2d:
                lr0 = load_rgb_u8(a[f"lr_{scale_key}"])
                lr1 = load_rgb_u8(b[f"lr_{scale_key}"])
            elif scale_key == "540p":
                lr0 = load_rgb_u8(a["lr_540p"])
                lr1 = load_rgb_u8(b["lr_540p"])
            else:
                lr0 = degrader.degrade(hr0, spec["lr_wh"])
                lr1 = degrader.degrade(hr1, spec["lr_wh"])

            # Apply identical static HUD on 30% of 3D pairs to teach rock-solid static HUD stability
            if not is_2d and rng.random() < 0.35:
                hud_spec = hud_aug.sample_spec(rng)
                from datasets.hud_augment import _draw_hud_at_scale
                lsc = lr0.shape[0] / 1080.0
                lr0, _ = _draw_hud_at_scale(lr0, hud_spec, lsc)
                lr1, _ = _draw_hud_at_scale(lr1, hud_spec, lsc)
                hr0, _ = _draw_hud_at_scale(hr0, hud_spec, 1.0)
                hr1, _ = _draw_hud_at_scale(hr1, hud_spec, 1.0)

            lh, lw = lr0.shape[:2]
            hh, hw = hr0.shape[:2]
            step_lr, step_hr = (1, 2) if scale_key == "540p" else ((2, 3) if scale_key == "720p" else (5, 6))
            max_gx = (lw - lr_p) // step_lr
            max_gy = (lh - lr_p) // step_lr
            for _ in range(per_pair):
                if t_idx >= target:
                    break
                gx = int(rng.integers(0, max_gx + 1))
                gy = int(rng.integers(0, max_gy + 1))
                lx, ly = gx * step_lr, gy * step_lr
                hx, hy = gx * step_hr, gy * step_hr
                t_lr0[t_idx] = lr0[ly:ly + lr_p, lx:lx + lr_p]
                t_lr1[t_idx] = lr1[ly:ly + lr_p, lx:lx + lr_p]
                t_hr0[t_idx] = hr0[hy:hy + hr_p, hx:hx + hr_p]
                t_hr1[t_idx] = hr1[hy:hy + hr_p, hx:hx + hr_p]
                t_idx += 1

    np.save(out_dir / "temp_lr0.npy", t_lr0[:t_idx])
    np.save(out_dir / "temp_lr1.npy", t_lr1[:t_idx])
    np.save(out_dir / "temp_hr0.npy", t_hr0[:t_idx])
    np.save(out_dir / "temp_hr1.npy", t_hr1[:t_idx])
    (out_dir / ".done").write_text("ok\n")
    print(f"[done] Cached {scale_key}: {total_n} patches + {t_idx} temporal pairs at {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets/manifests"))
    parser.add_argument("--cache-root", type=Path, default=(Path.home() / ".cache/autosr_fastcache"))
    parser.add_argument("--scales", nargs="+", default=["720p", "540p", "900p"])
    parser.add_argument("--n-3d", type=int, default=6400)
    parser.add_argument("--n-2d", type=int, default=5600)
    parser.add_argument("--n-temp", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for sc in args.scales:
        build_cache_for_scale(args.manifest_dir, args.cache_root, sc, args.n_3d, args.n_2d, args.n_temp, args.seed)


if __name__ == "__main__":
    main()
