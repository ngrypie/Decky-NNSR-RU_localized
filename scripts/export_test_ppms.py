#!/usr/bin/env python3
"""Export real held-out 3D UE5 and 2D Pixel-Art RPG test frames as binary P6 PPMs
for hardware-rendered 1080p verification on the physical ROG Xbox Ally X (Radeon 890M + XDNA 2).
"""

from pathlib import Path
import numpy as np
from PIL import Image
from datasets.gaming_sr_dataset import FullFrameEvalDataset


def save_ppm(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgb_u8.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(rgb_u8).tobytes())


def main():
    manifest_dir = Path("/mnt/d/Bazzite-NPU/datasets/manifests")
    out_dir = Path("/mnt/d/Bazzite-NPU/deployment/test_frames")
    out_dir.mkdir(parents=True, exist_ok=True)

    for scale in ("720p", "540p", "900p"):
        for domain in ("3d_game", "2d_rpg"):
            ds = FullFrameEvalDataset(manifest_dir, "test", scale, domain=domain, max_samples=2)
            sample = ds[0]
            lr_u8 = np.clip(np.rint(sample["lr"].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
            hr_u8 = np.clip(np.rint(sample["hr"].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
            save_ppm(out_dir / f"test_{domain}_{scale}_lr.ppm", lr_u8)
            if scale == "720p":
                Image.fromarray(hr_u8).save(out_dir / f"test_{domain}_1080p_gt.png")
            print(f"[saved] test_{domain}_{scale}_lr.ppm ({lr_u8.shape[1]}x{lr_u8.shape[0]})")


if __name__ == "__main__":
    main()
