#!/usr/bin/env python3
"""Download & extract the multi-engine diverse 720p -> 1080p gaming SR dataset into datasets/raw_v2.

Zero XAX/handheld access — 100% local workstation download.
Sources (all verified un-gated on Hugging Face):
  1. Zovda/dm0017-4k-game-screenshot-samples (20 4K Cyberpunk screenshots: .png + .jpeg)
  2. danjacobellis/LSDIR (20 parquet shards: ~8,700 sharp natural micro-texture images)
  3. Kim2091/SuperScale (6 parquet shards + originals/hr/{the_witcher_3,grip,shadow_of_the_tomb_raider})
  4. LLLebin/GameIR (GameIR-SR: train 000000..000015 + test 000000 + test_v3 000001..000002)
  5. Kim2091/8k-video-game-dataset (12 AAA games incl. BF1, Dying_Light_2, Ghostwire_Tokyo)
  6. ericphann/video-game-super-resolution (stride-sampled training-hr / validation-hr / test-hr)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Iterable, List, Tuple

from huggingface_hub import HfApi, hf_hub_download
import numpy as np

RAW_ROOT = Path(__file__).resolve().parent / "raw_v2"
RAW_ROOT.mkdir(parents=True, exist_ok=True)


KIM_AAA_ARCHIVES = [
    "NFS Payback.7z",            # 0.32 GB - Frostbite racing / asphalt
    "The Ascent.7z",             # 1.28 GB - UE4 cyberpunk neon isometric
    "RE4.7z",                    # 1.54 GB - RE Engine dark village / foliage
    "Hardspace_Shipbreaker.7z",  # 1.93 GB - Unity industrial / sharp UI-like edges
    "Prey.7z",                   # 2.21 GB - CryEngine sci-fi glass/metal (HELD-OUT v2 TEST GAME!)
    "The Outer Worlds.7z",       # 3.57 GB - Vibrant stylized sci-fi
    "SOTTR.7z",                  # 4.38 GB - Foundation Engine dense jungle/water
    "Metro Exodus.7z",           # 5.31 GB - 4A Engine RTGI / foliage / snow
    "Dead_Space_2023.7z",        # 7.01 GB - Frostbite dark metallic / volumetric fog
    "BF1.7z",                    # 7.88 GB - Frostbite WWI terrain/foliage/architecture (v3 TRAIN)
    "Dying_Light_2.7z",          # 13.27 GB - C-Engine urban rooftops/foliage/lighting (v3 TRAIN)
    "Ghostwire_Tokyo.7z",        # 7.70 GB - UE4 Tokyo rain/neon/reflections (HELD-OUT v3 TEST GAME!)
]

SUPERSCALE_SHARDS = [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)]

GAMEIR_TARS: List[Tuple[str, str]] = (
    [("train", f"full_dataset/train/GameIR-SR/GameIR-SR-{i:06d}.tar") for i in range(16)]
    + [("test", "full_dataset/test/GameIR-SR/GameIR-SR-000000.tar")]
    + [("test_v3", f"full_dataset/test/GameIR-SR/GameIR-SR-{i:06d}.tar") for i in (1, 2)]
)

LSDIR_SHARDS = [f"data/train-{i:05d}-of-00195.parquet" for i in range(20)]


def _clean_stale_hf_locks(folder: Path) -> None:
    if not folder.exists():
        return
    for pat in ("*.lock", "*.incomplete"):
        for p in folder.rglob(pat):
            try:
                p.unlink()
            except OSError:
                pass


def _download_hf(repo_id: str, filename: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 5):
        try:
            p = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(local_dir),
            )
            return Path(p)
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
                raise RuntimeError(f"Gated/unauthorized {repo_id}/{filename}: {exc}") from exc
            print(f"[WARN] Download failed ({attempt}/4) {repo_id}/{filename}: {exc}", flush=True)
            _clean_stale_hf_locks(local_dir / ".cache")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {repo_id}/{filename} after 4 attempts")


def _cleanup_hf_cache_dir(base_dir: Path) -> None:
    for sub in (base_dir / ".cache", base_dir / "archives" / ".cache", base_dir / "archives" / "full_dataset"):
        if sub.exists():
            shutil.rmtree(sub, ignore_errors=True)
    arch_dir = base_dir / "archives"
    if arch_dir.exists() and not any(arch_dir.iterdir()):
        shutil.rmtree(arch_dir, ignore_errors=True)


def download_zovda_cyberpunk() -> None:
    dst = RAW_ROOT / "zovda_4k_benchmark"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)
    api = HfApi()
    info = api.dataset_info("Zovda/dm0017-4k-game-screenshot-samples")
    imgs = sorted([
        s.rfilename for s in info.siblings
        if s.rfilename.lower().endswith((".png", ".jpeg", ".jpg"))
    ])
    done = dst / ".done"
    existing = [f for f in imgs if (dst / f).exists() and (dst / f).stat().st_size > 0]
    if done.exists() and len(existing) == len(imgs) and len(imgs) > 0:
        print(f"[skip] Zovda 4K benchmark already complete ({len(existing)}/{len(imgs)})", flush=True)
        return
    print(f"=== [1/6] Downloading Zovda/dm0017-4k-game-screenshot-samples ({len(imgs)} 4K screenshots) ===", flush=True)
    for fn in imgs:
        target = dst / fn
        if target.exists() and target.stat().st_size > 0:
            continue
        _download_hf("Zovda/dm0017-4k-game-screenshot-samples", fn, dst)
    _cleanup_hf_cache_dir(dst)
    existing = [f for f in imgs if (dst / f).exists() and (dst / f).stat().st_size > 0]
    assert len(existing) == len(imgs), f"Zovda incomplete: {len(existing)}/{len(imgs)}"
    done.write_text(f"ok {len(existing)}\n")
    print(f"[ok] Zovda 4K benchmark: {len(existing)} images", flush=True)


def download_lsdir() -> None:
    dst = RAW_ROOT / "lsdir_natural"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)
    missing = [fn for fn in LSDIR_SHARDS if not ((dst / fn).exists() and (dst / fn).stat().st_size > 0)]
    if not missing:
        print(f"[skip] LSDIR all {len(LSDIR_SHARDS)} shards already downloaded", flush=True)
        return
    print(f"=== [2/6] Downloading danjacobellis/LSDIR ({len(missing)}/{len(LSDIR_SHARDS)} shards) ===", flush=True)
    for idx, fn in enumerate(missing, 1):
        _download_hf("danjacobellis/LSDIR", fn, dst)
        if idx % 5 == 0 or idx == len(missing):
            print(f"  [lsdir] {idx}/{len(missing)} new shards downloaded", flush=True)
    _cleanup_hf_cache_dir(dst)
    (dst / ".done").write_text(f"ok {len(LSDIR_SHARDS)}\n")
    print(f"[ok] LSDIR {len(LSDIR_SHARDS)} shards ready", flush=True)


def download_superscale(include_originals: bool = True, max_workers: int = 6) -> None:
    dst = RAW_ROOT / "kim_superscale"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)

    missing_shards = [fn for fn in SUPERSCALE_SHARDS if not ((dst / fn).exists() and (dst / fn).stat().st_size > 0)]
    if missing_shards:
        print(f"=== [3/6] Downloading Kim2091/SuperScale ({len(missing_shards)} shards) ===", flush=True)
        for fn in missing_shards:
            _download_hf("Kim2091/SuperScale", fn, dst)
    else:
        print(f"[skip] Kim2091/SuperScale all {len(SUPERSCALE_SHARDS)} parquet shards present", flush=True)

    if include_originals:
        api = HfApi()
        tree = api.list_repo_tree(
            "Kim2091/SuperScale",
            path_in_repo="originals/hr",
            repo_type="dataset",
            recursive=True,
        )
        orig_files = sorted([
            item.path for item in tree
            if getattr(item, "path", "").lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ])
        missing_orig = [fn for fn in orig_files if not ((dst / fn).exists() and (dst / fn).stat().st_size > 0)]
        if not missing_orig:
            print(f"[skip] Kim2091/SuperScale originals/hr already complete ({len(orig_files)} files)", flush=True)
        else:
            print(f"=== [3b/6] Downloading Kim2091/SuperScale originals/hr ({len(missing_orig)}/{len(orig_files)} PNGs) ===", flush=True)
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_download_hf, "Kim2091/SuperScale", fn, dst): fn for fn in missing_orig}
                for fut in as_completed(futs):
                    fut.result()
                    done_cnt += 1
                    if done_cnt % 25 == 0 or done_cnt == len(missing_orig):
                        print(f"  [superscale-orig] {done_cnt}/{len(missing_orig)} downloaded", flush=True)
            (dst / "originals" / ".done").write_text(f"ok {len(orig_files)}\n")

    _cleanup_hf_cache_dir(dst)
    (dst / ".done").write_text("ok\n")
    print("[ok] Kim2091/SuperScale ready", flush=True)


def download_gameir_sr() -> None:
    dst = RAW_ROOT / "gameir_sr"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)

    pending: List[Tuple[str, str, Path, Path]] = []
    for split, fn in GAMEIR_TARS:
        tar_stem = Path(fn).stem
        out_dir = dst / split / tar_stem
        mark = out_dir / ".extracted"
        if mark.exists() and any(out_dir.glob("*.png")):
            continue
        pending.append((split, fn, out_dir, mark))

    if not pending:
        print(f"[skip] LLLebin/GameIR all {len(GAMEIR_TARS)} tar splits already extracted", flush=True)
        return

    print(f"=== [4/6] Downloading & Extracting LLLebin/GameIR ({len(pending)}/{len(GAMEIR_TARS)} tars) ===", flush=True)
    for split, fn, out_dir, mark in pending:
        t0 = time.time()
        tar_path = _download_hf("LLLebin/GameIR", fn, dst / "archives")
        out_dir.mkdir(parents=True, exist_ok=True)
        extracted = 0
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".rgb.png"):
                    if "/1440p/" in member.name or "1440p" in member.name:
                        safe_name = member.name.lstrip("/").replace("/", "__")
                        target = out_dir / safe_name
                        with tf.extractfile(member) as src_f, open(target, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        extracted += 1
        assert extracted > 0, f"No 1440p .rgb.png frames extracted from {fn}"
        mark.write_text(f"ok {extracted}\n")
        try:
            tar_path.unlink()
        except OSError:
            pass
        _cleanup_hf_cache_dir(dst)
        print(f"  [extracted] {split}/{Path(fn).name} -> {extracted} 1440p RGB frames in {time.time()-t0:.1f}s", flush=True)

    (dst / ".done").write_text(f"ok {len(GAMEIR_TARS)}\n")


def _extract_7z(archive_path: Path, out_dir: Path) -> None:
    try:
        import py7zr
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=out_dir)
        return
    except Exception as exc:
        print(f"  [warn] py7zr extraction fallback to 7z ({exc})", flush=True)
    seven_z = shutil.which("7z") or shutil.which("7za") or ("/usr/bin/7z" if Path("/usr/bin/7z").exists() else None)
    if seven_z:
        subprocess.run(
            [seven_z, "x", "-y", f"-o{out_dir}", str(archive_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return
    raise RuntimeError(f"Failed to extract {archive_path}")


def download_kim_8k_aaa() -> None:
    dst = RAW_ROOT / "kim_8k_aaa"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)

    pending: List[Tuple[str, str, Path, Path]] = []
    for arch in KIM_AAA_ARCHIVES:
        slug = arch.replace(".7z", "").replace(" ", "_")
        game_dir = dst / slug
        mark = game_dir / ".extracted"
        if mark.exists() and any(game_dir.rglob("*.png")):
            continue
        if mark.exists():
            imgs = [f for f in game_dir.rglob("*") if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            if imgs:
                continue
        pending.append((arch, slug, game_dir, mark))

    if not pending:
        print(f"[skip] Kim2091/8k-video-game-dataset all {len(KIM_AAA_ARCHIVES)} games already extracted", flush=True)
        return

    print(f"=== [5/6] Downloading & Extracting Kim2091/8k-video-game-dataset ({len(pending)}/{len(KIM_AAA_ARCHIVES)} archives) ===", flush=True)
    for arch, slug, game_dir, mark in pending:
        t0 = time.time()
        print(f"  [dl] Downloading {arch} ...", flush=True)
        p = _download_hf("Kim2091/8k-video-game-dataset", arch, dst / "archives")
        if game_dir.exists():
            shutil.rmtree(game_dir, ignore_errors=True)
        game_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [extract] {arch} -> {game_dir} ...", flush=True)
        _extract_7z(p, game_dir)
        imgs = [f for f in game_dir.rglob("*") if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        assert len(imgs) > 0, f"No images extracted from {arch}!"
        mark.write_text(f"ok {len(imgs)}\n")
        try:
            p.unlink()
        except OSError:
            pass
        _cleanup_hf_cache_dir(dst)
        print(f"  [ok] {slug}: {len(imgs)} ultra-res images in {time.time()-t0:.1f}s", flush=True)

    (dst / ".done").write_text(f"ok {len(KIM_AAA_ARCHIVES)}\n")


def _stride_select(items: List[str], n: int) -> List[str]:
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, n, dtype=int)
    seen = set()
    out: List[str] = []
    for i in idx:
        if int(i) not in seen:
            seen.add(int(i))
            out.append(items[int(i)])
    return out


def download_ericphann_vgsr(
    n_train: int = 4000,
    n_val: int = 80,
    n_test: int = 160,
    max_workers: int = 8,
) -> None:
    repo = "ericphann/video-game-super-resolution"
    dst = RAW_ROOT / "ericphann_vgsr"
    dst.mkdir(parents=True, exist_ok=True)
    _clean_stale_hf_locks(dst)

    splits = [
        ("train", "training-hr", n_train),
        ("val", "validation-hr", n_val),
        ("test", "test-hr", n_test),
    ]
    api = HfApi()
    for local_split, remote_dir, target_n in splits:
        split_dir = dst / local_split
        remote_local_dir = dst / remote_dir
        mark = split_dir / ".done"
        files_json = split_dir / "files.json"
        split_dir.mkdir(parents=True, exist_ok=True)
        if mark.exists() and files_json.exists():
            recorded = [Path(x) for x in json.loads(files_json.read_text())]
            if len(recorded) >= target_n and all(p.exists() and p.stat().st_size > 0 for p in recorded[:target_n]):
                print(f"[skip] ericphann/{remote_dir} already has {len(recorded)} >= {target_n} frames", flush=True)
                continue

        tree = api.list_repo_tree(repo, path_in_repo=remote_dir, repo_type="dataset", recursive=True)
        all_imgs = sorted([
            item.path for item in tree
            if getattr(item, "path", "").lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        chosen = _stride_select(all_imgs, target_n)
        missing = [fn for fn in chosen if not ((dst / fn).exists() and (dst / fn).stat().st_size > 0)]

        if missing:
            print(f"=== [6/6] Downloading ericphann/{remote_dir}: {len(missing)}/{len(chosen)} frames (of {len(all_imgs)} total) ===", flush=True)
            t0 = time.time()
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_download_hf, repo, fn, dst): fn for fn in missing}
                for fut in as_completed(futs):
                    fut.result()
                    done_cnt += 1
                    if done_cnt % 250 == 0 or done_cnt == len(missing):
                        print(f"  [ericphann/{local_split}] {done_cnt}/{len(missing)} downloaded ({time.time()-t0:.1f}s)", flush=True)
        else:
            t0 = time.time()

        downloaded_files = [dst / fn for fn in chosen if (dst / fn).exists() and (dst / fn).stat().st_size > 0]
        assert len(downloaded_files) == len(chosen), f"ericphann/{remote_dir} incomplete: {len(downloaded_files)}/{len(chosen)}"
        files_json.write_text(json.dumps([str(p) for p in downloaded_files], indent=2) + "\n")
        mark.write_text(f"ok {len(downloaded_files)}\n")
        _cleanup_hf_cache_dir(dst)
        print(f"  [ok] ericphann/{local_split} ({remote_local_dir}): {len(downloaded_files)} frames in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["zovda", "lsdir", "superscale", "gameir", "kim8k", "ericphann"],
        choices=["zovda", "lsdir", "superscale", "gameir", "kim8k", "ericphann"],
    )
    parser.add_argument("--ericphann-train", type=int, default=4000)
    parser.add_argument("--ericphann-val", type=int, default=80)
    parser.add_argument("--ericphann-test", type=int, default=160)
    parser.add_argument("--skip-superscale-originals", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t_all = time.time()
    src_set = set(args.sources)
    if "zovda" in src_set:
        try:
            download_zovda_cyberpunk()
        except Exception as exc:
            _clean_stale_hf_locks(RAW_ROOT / "zovda_4k_benchmark")
            _cleanup_hf_cache_dir(RAW_ROOT / "zovda_4k_benchmark")
            print(f"[WARN] Zovda 4K Cyberpunk optional download skipped (gated/unavailable): {exc}", flush=True)
    if "lsdir" in src_set:
        download_lsdir()
    if "superscale" in src_set:
        download_superscale(include_originals=not args.skip_superscale_originals, max_workers=args.workers)
    if "gameir" in src_set:
        download_gameir_sr()
    if "kim8k" in src_set:
        download_kim_8k_aaa()
    if "ericphann" in src_set:
        download_ericphann_vgsr(
            n_train=args.ericphann_train,
            n_val=args.ericphann_val,
            n_test=args.ericphann_test,
            max_workers=args.workers,
        )

    summary = {"elapsed_sec": round(time.time() - t_all, 1), "root": str(RAW_ROOT), "sources": sorted(src_set)}
    (RAW_ROOT / "download_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== ALL MULTI-ENGINE 720p DATASETS DOWNLOADED IN {summary['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
