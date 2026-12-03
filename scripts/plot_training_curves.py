#!/usr/bin/env python3
"""Plot training loss and held-out validation PSNR curves across all trained runs."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ckpt_root = Path("/mnt/d/Bazzite-NPU/checkpoints")
    out_dir = Path("/mnt/d/Bazzite-NPU/results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    for run_dir in sorted(ckpt_root.iterdir()):
        log_f = run_dir / "train_log.jsonl"
        if not log_f.exists():
            continue
        if not run_dir.name.endswith("_720p"):
            continue
        steps_l, losses = [], []
        steps_v, vals = [], []
        for line in log_f.read_text().splitlines():
            rec = json.loads(line)
            if "loss" in rec:
                steps_l.append(rec["step"])
                losses.append(rec["loss"])
            if "val_psnr_avg" in rec:
                steps_v.append(rec["step"])
                vals.append(rec["val_psnr_avg"])
        lbl = run_dir.name.replace("_720p", "")
        if steps_l:
            ax1.plot(steps_l, losses, label=lbl, linewidth=1.6)
        if steps_v:
            ax2.plot(steps_v, vals, marker="o", label=lbl, linewidth=1.8)

    ax1.set_title("720p -> 1080p Training Loss Convergence (RX 9070 XT)")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Composite Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("720p -> 1080p Unseen Validation PSNR (3D SunTemple + 2D TinyDungeon)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Validation Avg PSNR (dB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_p = out_dir / "training_curves_720p.png"
    plt.savefig(out_p)
    plt.close(fig)
    print(f"[plot] Saved {out_p}")


if __name__ == "__main__":
    main()
