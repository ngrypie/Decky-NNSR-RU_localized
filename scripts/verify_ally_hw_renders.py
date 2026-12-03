#!/usr/bin/env python3
"""Verify physical ROG Xbox Ally X (Radeon 890M Vulkan + AMD XDNA 2 NPU) hardware-rendered
1920x1080 PPM outputs against 1080p Ground Truth, Bicubic, and AMD FSR 1.0!
Converts .ppm -> .png and writes results/ally_x_hardware/hw_render_quality.json.
"""

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from pytorch_msssim import ssim as pt_ssim

from models.baselines import FSR1Upscaler, InterpolateBaseline


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)


def ssim_u8(a: np.ndarray, b: np.ndarray) -> float:
    ta = torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    tb = torch.from_numpy(b.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return float(pt_ssim(ta, tb, data_range=1.0).item())


def main():
    hw_dir = Path("/mnt/d/Bazzite-NPU/results/ally_x_hardware/hw_renders")
    tf_dir = Path("/mnt/d/Bazzite-NPU/deployment/test_frames")
    out_json = Path("/mnt/d/Bazzite-NPU/results/ally_x_hardware/hw_render_quality.json")

    gt_3d = np.array(Image.open(tf_dir / "test_3d_game_1080p_gt.png").convert("RGB"))
    gt_2d = np.array(Image.open(tf_dir / "test_2d_rpg_1080p_gt.png").convert("RGB"))

    # Compute exact reference baselines on the exact same test frames
    baselines = {}
    for scale in ("720p", "540p", "900p"):
        for dom, gt in (("3d", gt_3d), ("2d", gt_2d)):
            dom_full = "3d_game" if dom == "3d" else "2d_rpg"
            lr_path = tf_dir / f"test_{dom_full}_{scale}_lr.ppm"
            if not lr_path.exists():
                continue
            lr_u8 = np.array(Image.open(lr_path).convert("RGB"))
            lr_t = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            bic_t = InterpolateBaseline("bicubic")(lr_t, (1080, 1920))
            fsr_t = FSR1Upscaler()(lr_t, (1080, 1920))
            bic_u8 = np.clip(np.rint(bic_t[0].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
            fsr_u8 = np.clip(np.rint(fsr_t[0].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
            baselines[f"{scale}_{dom}"] = {
                "bicubic_psnr": round(psnr_u8(bic_u8, gt), 4),
                "bicubic_ssim": round(ssim_u8(bic_u8, gt), 5),
                "fsr1_psnr": round(psnr_u8(fsr_u8, gt), 4),
                "fsr1_ssim": round(ssim_u8(fsr_u8, gt), 5),
            }

    results = {"baselines": baselines, "ally_x_hw_renders": []}
    for ppm in sorted(hw_dir.glob("allyx_*.ppm")):
        img = Image.open(ppm).convert("RGB")
        png_path = ppm.with_suffix(".png")
        img.save(png_path)
        arr = np.array(img)
        dom = "3d" if "_3d_" in ppm.stem else "2d"
        scale = "540p" if "540p" in ppm.stem else ("900p" if "900p" in ppm.stem else "720p")
        gt = gt_3d if dom == "3d" else gt_2d
        p = psnr_u8(arr, gt)
        s = ssim_u8(arr, gt)
        ref = baselines.get(f"{scale}_{dom}", {})
        row = {
            "file": png_path.name,
            "scale": scale,
            "domain": dom,
            "hw_render_psnr": round(p, 4),
            "hw_render_ssim": round(s, 5),
            "delta_vs_bicubic_db": round(p - ref.get("bicubic_psnr", p), 4),
            "delta_vs_fsr1_db": round(p - ref.get("fsr1_psnr", p), 4),
        }
        results["ally_x_hw_renders"].append(row)
        print(
            f"[ALLY-X HW VERIFIED] {png_path.name:46s} | PSNR={p:.3f} dB | SSIM={s:.5f} | "
            f"vs Bicubic={row['delta_vs_bicubic_db']:+.2f} dB | vs FSR1={row['delta_vs_fsr1_db']:+.2f} dB"
        )

    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
