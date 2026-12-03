#!/usr/bin/env python3
"""Generate annotated side-by-side comparison grids with 4x zoom crops and Pareto plots."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from datasets.gaming_sr_dataset import FullFrameEvalDataset
from models import build_model
from models.baselines import FSR1Upscaler, InterpolateBaseline, Lanczos3Baseline

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.squeeze(0).detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def _find_interesting_crop(hr_u8: np.ndarray, crop_sz: int = 128, hud_mask: np.ndarray | None = None) -> Tuple[int, int]:
    """Select a high-detail or HUD-rich crop coordinate deterministically."""
    h, w = hr_u8.shape[:2]
    if hud_mask is not None and hud_mask.sum() > 200:
        ys, xs = np.where(hud_mask > 0)
        # Focus on top-left HUD bar or bottom subtitle text
        sel = ys < 240
        if sel.sum() < 100:
            sel = ys > 780
        if sel.sum() > 50:
            cy = int(np.median(ys[sel]))
            cx = int(np.median(xs[sel]))
            x0 = max(0, min(w - crop_sz, cx - crop_sz // 2))
            y0 = max(0, min(h - crop_sz, cy - crop_sz // 2))
            return x0, y0
    # Compute local gradient energy to find richest texture/sprite crop
    gray = hr_u8.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    best_score, best_xy = -1.0, (w // 2 - crop_sz // 2, h // 2 - crop_sz // 2)
    for y in range(64, h - crop_sz - 64, 64):
        for x in range(64, w - crop_sz - 64, 64):
            sc = float(grad[y:y + crop_sz, x:x + crop_sz].mean())
            if sc > best_score:
                best_score = sc
                best_xy = (x, y)
    return best_xy


def save_comparison_grid(
    panels: List[Tuple[str, np.ndarray]],
    crop_xy: Tuple[int, int],
    crop_sz: int,
    out_path: Path,
    title: str,
) -> None:
    """Create a 2-row grid of 4x zoomed crops with crisp labels and PSNR annotations."""
    x0, y0 = crop_xy
    zoom = 3
    tile_w = crop_sz * zoom
    tile_h = crop_sz * zoom
    header_h = 34
    pad = 8
    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols

    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = 46 + rows * (tile_h + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype(FONT_PATH, 20)
        f_lbl = ImageFont.truetype(FONT_PATH, 16)
    except OSError:
        f_title = f_lbl = ImageFont.load_default()

    draw.text((pad, 12), title, fill=(240, 244, 255), font=f_title)

    for idx, (label, img_u8) in enumerate(panels):
        r, c = divmod(idx, cols)
        px = pad + c * (tile_w + pad)
        py = 46 + r * (tile_h + header_h + pad)
        crop = img_u8[y0:y0 + crop_sz, x0:x0 + crop_sz]
        zoomed = Image.fromarray(crop).resize((tile_w, tile_h), resample=Image.Resampling.NEAREST)
        canvas.paste(zoomed, (px, py + header_h))
        draw.rectangle([px, py, px + tile_w, py + header_h - 2], fill=(32, 36, 48))
        draw.text((px + 8, py + 7), label, fill=(245, 248, 255), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[visual] Saved {out_path}")


def generate_pareto_plots(metrics_json: Path, out_dir: Path) -> None:
    if not metrics_json.exists():
        return
    rows = json.loads(metrics_json.read_text())
    r720 = [r for r in rows if r["scale"] == "720p"]
    if not r720:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. PSNR vs GMACs for 720p -> 1080p neural models (with FSR1 horizontal reference line)
    fsr_row = next((r for r in r720 if "fsr1" in r["name"]), None)
    bic_row = next((r for r in r720 if "bicubic" in r["name"]), None)
    neural = [r for r in r720 if r["gmacs"] > 0]

    if neural:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
        for r in neural:
            color = "#2563eb" if "s2d" in r["name"] else ("#dc2626" if "repgamesr" in r["name"] else "#16a34a")
            ax1.scatter(r["gmacs"], r["psnr_avg"], s=90, color=color, zorder=4)
            ax1.annotate(r["name"].replace("_720p", ""), (r["gmacs"], r["psnr_avg"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
            ax2.scatter(r["peak_act_mb_int8"], r["psnr_avg"], s=90, color=color, zorder=4)
            ax2.annotate(r["name"].replace("_720p", ""), (r["peak_act_mb_int8"], r["psnr_avg"]), xytext=(6, 4), textcoords="offset points", fontsize=8)

        for ax in (ax1, ax2):
            if fsr_row:
                ax.axhline(fsr_row["psnr_avg"], color="#f59e0b", linestyle="--", label=f"FSR 1.0 ({fsr_row['psnr_avg']:.2f} dB)")
            if bic_row:
                ax.axhline(bic_row["psnr_avg"], color="#6b7280", linestyle=":", label=f"Bicubic ({bic_row['psnr_avg']:.2f} dB)")
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Avg Held-Out PSNR (3D + 2D RPG) [dB]")
            ax.legend(fontsize=8)

        ax1.set_xlabel("Compute per 1080p Frame (GMACs)")
        ax1.set_title("720p -> 1080p Quality vs Compute (GMACs)")
        ax2.set_xlabel("Peak Activation Tensor Size (MB in INT8)")
        ax2.axvline(4.0, color="#7c3aed", linestyle="-.", alpha=0.7, label="XDNA 2 Total L2 (4 MB)")
        ax2.set_title("720p -> 1080p Quality vs Peak SRAM/Bandwidth")
        ax2.legend(fontsize=8)

        plt.tight_layout()
        p = out_dir / "pareto_720p_quality_vs_hw.png"
        plt.savefig(p)
        plt.close(fig)
        print(f"[plot] Saved {p}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets/manifests"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/mnt/d/Bazzite-NPU/checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/results"))
    parser.add_argument("--scale", type=str, default="720p")
    parser.add_argument("--model-run", type=str, required=True, help="Best trained checkpoint run name to visualize")
    parser.add_argument("--xint8-onnx", type=Path, default=None, help="Optional Quark XINT8 ONNX model to include in comparison")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt_root / args.model_run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], scale_key=args.scale)
    if hasattr(model, "base_mode"):
        model.base_mode = cfg.get("base_mode", model.base_mode)
    if hasattr(model, "residual_limit"):
        model.residual_limit = float(cfg.get("residual_limit", 0.5))
    model.load_state_dict(ckpt["ema"])
    if hasattr(model, "fuse_for_deploy"):
        model.fuse_for_deploy()
    model = model.to(device).eval()

    ort_sess = None
    if args.xint8_onnx and args.xint8_onnx.exists():
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(args.xint8_onnx), providers=["CPUExecutionProvider"])

    thw = (1080, 1920)
    b_near = InterpolateBaseline("nearest").to(device)
    b_bil = InterpolateBaseline("bilinear").to(device)
    b_bic = InterpolateBaseline("bicubic").to(device)
    b_lanc = Lanczos3Baseline().to(device)
    b_fsr = FSR1Upscaler(rcas_stops=0.2, enable_rcas=True).to(device)

    domains = [
        ("3d_game", "3D Unseen Game Scene (Fine Geometry & Textures)", False),
        ("hud_stress", "3D Game + Dual-Res HUD & Crisp Small Text", True),
        ("2d_rpg", "2D Pixel-Art RPG Unseen Biome (Sprites & Dialogue)", False),
    ]

    for dom, title, use_hud in domains:
        ds = FullFrameEvalDataset(args.manifest_dir, "test", args.scale, domain=dom, max_samples=6)
        sample = ds[min(2, len(ds) - 1)]
        lr = sample["lr"].unsqueeze(0).to(device)
        hr_u8 = _tensor_to_u8(sample["hr"].unsqueeze(0))
        hmask = sample["hud_mask"].numpy() if use_hud else None

        with torch.no_grad():
            imgs = [
                ("Nearest", _tensor_to_u8(b_near(lr, thw))),
                ("Bilinear", _tensor_to_u8(b_bil(lr, thw))),
                ("Bicubic", _tensor_to_u8(b_bic(lr, thw))),
                ("Lanczos3", _tensor_to_u8(b_lanc(lr, thw))),
                ("AMD FSR 1.0", _tensor_to_u8(b_fsr(lr, thw))),
                (f"Ours FP32 ({args.model_run})", _tensor_to_u8(model(lr))),
            ]
            if ort_sess is not None:
                inp_name = ort_sess.get_inputs()[0].name
                x_np = lr.cpu().numpy().astype(np.float32)
                # Handle NPU-core residual ONNX vs full ONNX cleanly
                if ort_sess.get_inputs()[0].shape[1] != 3:
                    # Pre-packed S2D core residual model
                    from models.s2d_autosr import space_to_depth
                    s2d = space_to_depth(lr, model.r_down, explicit_permute=model.explicit_permute).cpu().numpy().astype(np.float32)
                    res_q = torch.from_numpy(ort_sess.run(None, {inp_name: s2d})[0]).to(device)
                    base = b_bic(lr, thw)
                    out_q = torch.clamp(base + res_q, 0.0, 1.0)
                    imgs.append(("Ours XINT8 (Quark)", _tensor_to_u8(out_q)))
                else:
                    out_q = torch.from_numpy(ort_sess.run(None, {inp_name: x_np})[0])
                    imgs.append(("Ours XINT8 (Quark)", _tensor_to_u8(out_q)))
            imgs.append(("Ground Truth 1080p", hr_u8))

        crop_xy = _find_interesting_crop(hr_u8, crop_sz=128, hud_mask=hmask)
        save_comparison_grid(
            imgs,
            crop_xy=crop_xy,
            crop_sz=128,
            out_path=args.results_dir / "comparisons" / f"compare_{args.scale}_{dom}.png",
            title=f"{args.scale} -> 1080p | {title} | {sample['scene']}/{sample['frame_id']}",
        )

    generate_pareto_plots(args.results_dir / "metrics_detailed.json", args.results_dir / "plots")


if __name__ == "__main__":
    main()
