#!/usr/bin/env python3
"""Plot Hardware Pareto Frontier: Held-Out Gaming PSNR vs Real Measured ROG Xbox Ally X
(AMD Ryzen AI Z2 Extreme XDNA 2 NPU + Radeon 890M) E2E Latency (ms) & Sustained FPS.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    res_dir = Path("/mnt/d/Bazzite-NPU/results")
    ally_dir = res_dir / "ally_x_hardware"
    out_path = res_dir / "plots" / "ally_x_pareto_fps_psnr.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((res_dir / "metrics_detailed.json").read_text())
    m720 = {r["name"]: r for r in metrics if r["scale"] == "720p"}

    # Gather real measured ROG Xbox Ally X latencies for 720p models
    hw_points = []
    specs = [
        ("s2d_nano_y_720p", "S2D-AutoSR Nano-Y\n(720p, Y-only)", ally_dir / "unified_e2e_trained_s2d_nano_y_720p.json", "#0ea5e9", "o"),
        ("s2d_nano_rgb_720p", "S2D-AutoSR Nano-RGB\n(720p, C=32 L=6)", ally_dir / "unified_e2e_trained_s2d_nano_rgb_720p.json", "#2563eb", "o"),
        ("s2d_balanced_rgb_720p", "S2D-AutoSR Balanced\n(Flagship, C=48 L=8)", ally_dir / "unified_e2e_trained_s2d_balanced_rgb_720p.json", "#1d4ed8", "*"),
        ("s2d_pro_rgb_720p", "S2D-AutoSR Pro\n(C=64 L=10)", ally_dir / "unified_e2e_trained_s2d_pro_rgb_720p.json", "#4f46e5", "D"),
        ("repgamesr_flat_y_720p", "RepGameSR Flat-720p\n(SRAM Spill Control)", ally_dir / "npu_bench_trained_repgamesr_flat_y_720p_u8io.json", "#dc2626", "X"),
    ]
    for key, label, jpath, color, marker in specs:
        if key not in m720 or not jpath.exists():
            continue
        d = json.loads(jpath.read_text())
        if "async_3slot" in d:
            ms = float(d["async_3slot"]["frame_ms"]["p50"])
            fps = float(d["async_3slot"]["sustained_fps"])
        else:
            ms = float(d["p50_ms"])
            fps = float(d["sustained_fps"])
        hw_points.append({
            "key": key,
            "label": label,
            "ms": ms,
            "fps": fps,
            "psnr_avg": float(m720[key]["psnr_avg"]),
            "psnr_2d": float(m720[key]["psnr_2d"]),
            "psnr_3d": float(m720[key]["psnr_3d"]),
            "color": color,
            "marker": marker,
        })

    fsr = m720.get("baseline_fsr1_easu_rcas")
    bic = m720.get("baseline_bicubic")
    lan = m720.get("baseline_lanczos3")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    fig.suptitle(
        "Linux Auto SR — Real Measured ROG Xbox Ally X (XDNA 2 NPU + Radeon 890M) Pareto Frontier (720p → 1080p)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    for ax, ykey, ylabel in (
        (ax1, "psnr_avg", "Held-Out Test Avg PSNR (3D UE5 + 2D RPG) [dB]"),
        (ax2, "psnr_2d", "Held-Out 2D Pixel-Art RPG PSNR [dB]"),
    ):
        ax.axvline(16.67, color="#16a34a", linestyle="--", linewidth=1.6, label="60 FPS Budget (16.67 ms)")
        ax.axvline(8.33, color="#059669", linestyle=":", linewidth=1.3, label="120 FPS Budget (8.33 ms)")
        if fsr:
            ref_k = "psnr_avg" if ykey == "psnr_avg" else "psnr_2d"
            ax.axhline(fsr[ref_k], color="#ea580c", linestyle="-.", linewidth=1.4, label=f"AMD FSR 1.0 ({fsr[ref_k]:.2f} dB)")
        if bic:
            ref_k = "psnr_avg" if ykey == "psnr_avg" else "psnr_2d"
            ax.axhline(bic[ref_k], color="#64748b", linestyle=":", linewidth=1.2, label=f"Bicubic ({bic[ref_k]:.2f} dB)")
        if lan:
            ref_k = "psnr_avg" if ykey == "psnr_avg" else "psnr_2d"
            ax.axhline(lan[ref_k], color="#94a3b8", linestyle="--", linewidth=1.0, label=f"Lanczos-3 ({lan[ref_k]:.2f} dB)")

        for pt in hw_points:
            sz = 230 if pt["marker"] == "*" else 115
            ax.scatter(pt["ms"], pt[ykey], s=sz, c=pt["color"], marker=pt["marker"], edgecolors="black", linewidths=0.8, zorder=5)
            dx = -0.3 if pt["ms"] > 13.5 else 0.3
            ha = "right" if pt["ms"] > 13.5 else "left"
            dy = 0.25 if "Nano-Y" not in pt["label"] else -0.55
            ax.annotate(
                f"{pt['label']}\n{pt['ms']:.2f} ms ({pt['fps']:.0f} FPS)",
                (pt["ms"], pt[ykey]),
                xytext=(dx * 12, dy * 18),
                textcoords="offset points",
                fontsize=8.2,
                ha=ha,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=pt["color"], alpha=0.88),
            )

        ax.set_xlabel("Real Measured ROG Xbox Ally X Frame Time [ms] (lower is faster)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(3.0, 18.2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
