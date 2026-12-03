#!/usr/bin/env python3
"""Download and verify genuinely paired 3D Unreal Engine scenes from epishchik/SRGD (Apache-2.0)."""

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image

HF_BASE = "https://huggingface.co/datasets/epishchik/SRGD/resolve/main/data/GameEngineData"

SCENE_SPLITS: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("ActionRPG", "train"),
        ("StylizedRendering", "train"),
        ("ParticleEffects", "train"),
        ("SubwaySequencer", "train"),
        ("MLDeformerSample", "train"),
    ],
    "val": [
        ("SunTemple", "val"),
    ],
    "test": [
        ("RealisticRendering", "val"),
        ("ASCTeuthisan", "val"),
    ],
}


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        print(f"[skip] Already downloaded: {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dst}")
    if shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "-x", "8",
            "-s", "8",
            "-k", "2M",
            "--file-allocation=none",
            "--continue=true",
            "--auto-file-renaming=false",
            "-d", str(dst.parent),
            "-o", dst.name,
            url,
        ]
    else:
        cmd = ["curl", "-L", "-C", "-", "-o", str(dst), url]
    subprocess.run(cmd, check=True)


def safe_extract_tar(archive: Path, out_dir: Path) -> None:
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[skip] Already extracted: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] Auditing & extracting {archive.name} -> {out_dir}")
    out_resolved = out_dir.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            target = (out_dir / m.name).resolve()
            if not str(target).startswith(str(out_resolved)):
                raise RuntimeError(f"Unsafe tar path detected in {archive}: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Refusing symlink/hardlink in {archive}: {m.name}")
        tf.extractall(out_dir, filter="data")
    marker.write_text("ok\n")


def find_images_by_stem(root: Path) -> Dict[str, Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    found = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            found[p.stem] = p
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets"))
    parser.add_argument("--max-train-per-scene", type=int, default=450, help="Cap frames per train scene to keep balance")
    parser.add_argument("--max-eval-per-scene", type=int, default=80, help="Cap frames per val/test scene")
    args = parser.parse_args()

    raw_dir = args.data_root / "raw" / "srgd"
    ext_dir = args.data_root / "srgd_extracted"
    manifest_dir = args.data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": "epishchik/SRGD (GameEngineData)",
        "license": "Apache-2.0",
        "source_url": "https://huggingface.co/datasets/epishchik/SRGD",
        "splits": {"train": [], "val": [], "test": []},
        "scene_summary": {},
    }

    for split_name, scene_list in SCENE_SPLITS.items():
        for scene, part in scene_list:
            for res in ("540p", "1080p"):
                fname = f"{part}-{res}.tar.gz"
                url = f"{HF_BASE}/{scene}/{fname}"
                arc_path = raw_dir / scene / fname
                download_file(url, arc_path)
                safe_extract_tar(arc_path, ext_dir / scene / f"{part}-{res}")

            imgs_540 = find_images_by_stem(ext_dir / scene / f"{part}-540p")
            imgs_1080 = find_images_by_stem(ext_dir / scene / f"{part}-1080p")
            common = sorted(set(imgs_540.keys()) & set(imgs_1080.keys()))
            if not common:
                raise RuntimeError(f"No matching 540p/1080p pairs in {scene}/{part}!")

            # Verify first pair dimensions
            with Image.open(imgs_540[common[0]]) as im540, Image.open(imgs_1080[common[0]]) as im1080:
                w540, h540 = im540.size
                w1080, h1080 = im1080.size
            assert (w540, h540) == (960, 540), f"Unexpected 540p size in {scene}: {(w540, h540)}"
            assert (w1080, h1080) == (1920, 1080), f"Unexpected 1080p size in {scene}: {(w1080, h1080)}"

            cap = args.max_train_per_scene if split_name == "train" else args.max_eval_per_scene
            # Subsample evenly while preserving contiguous temporal chunks of 8 frames
            if len(common) > cap:
                # Keep contiguous sequences of 10 frames distributed across the clip
                chunk_len = 10
                num_chunks = max(1, cap // chunk_len)
                stride = max(chunk_len, (len(common) - chunk_len) // max(1, num_chunks))
                selected = []
                for start in range(0, len(common) - chunk_len + 1, stride):
                    selected.extend(common[start:start + chunk_len])
                    if len(selected) >= cap:
                        break
                common = selected[:cap]

            entries = []
            for idx, stem in enumerate(common):
                entries.append({
                    "domain": "3d_game",
                    "scene": scene,
                    "frame_id": stem,
                    "seq_index": idx,
                    "lr_540p": str(imgs_540[stem]),
                    "hr_1080p": str(imgs_1080[stem]),
                })
            manifest["splits"][split_name].extend(entries)
            manifest["scene_summary"][f"{split_name}/{scene}"] = {
                "selected_pairs": len(entries),
                "lr_size": [w540, h540],
                "hr_size": [w1080, h1080],
            }
            print(f"[verified] {split_name}/{scene}: {len(entries)} paired frames (960x540 <-> 1920x1080)")

    # Verify strict zero scene leakage
    train_scenes = {e["scene"] for e in manifest["splits"]["train"]}
    val_scenes = {e["scene"] for e in manifest["splits"]["val"]}
    test_scenes = {e["scene"] for e in manifest["splits"]["test"]}
    assert train_scenes.isdisjoint(val_scenes)
    assert train_scenes.isdisjoint(test_scenes)
    assert val_scenes.isdisjoint(test_scenes)

    out_manifest = manifest_dir / "srgd_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] Wrote {out_manifest}: train={len(manifest['splits']['train'])}, val={len(manifest['splits']['val'])}, test={len(manifest['splits']['test'])}")


if __name__ == "__main__":
    main()
