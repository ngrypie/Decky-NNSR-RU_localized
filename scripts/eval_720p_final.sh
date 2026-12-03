#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/d/Bazzite-NPU"
source "${REPO}/env/activate_rocm.sh"
export PYTHONPATH="${REPO}"
PY="${HOME}/.venvs/autosr-rocm/bin/python"

echo "=== [1/3] Writing xint8_vs_fp32_metrics.csv & metrics_720p_kd_comparison.csv ==="
"${PY}" - <<'PYEOF'
import csv, io, json
from pathlib import Path

xrows = json.loads(Path("/mnt/d/Bazzite-NPU/results/xint8_vs_fp32_metrics.json").read_text())
buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=list(xrows[0].keys()))
w.writeheader()
w.writerows(xrows)
Path("/mnt/d/Bazzite-NPU/results/xint8_vs_fp32_metrics.csv").write_text(buf.getvalue())
print("[saved] xint8_vs_fp32_metrics.csv", len(xrows), "rows")
for r in sorted([x for x in xrows if x["scale"] == "720p"], key=lambda x: x["name"]):
    print(f"  {r['name']:44s} | {r['precision']:5s} | {r['onnx_kb']:6.1f}KB | 3D={r['psnr_3d']:.2f}dB (LPIPS={r['lpips_3d']:.4f}) | 2D={r['psnr_2d']:.2f}dB | HUD={r['hud_roi_psnr']:.2f}dB | DC={r['flat_dc_mae_255']:.3f}")

rows = json.loads(Path("/mnt/d/Bazzite-NPU/results/metrics_detailed.json").read_text())
r720 = [r for r in rows if r["scale"] == "720p"]
r720.sort(key=lambda r: r["psnr_3d"], reverse=True)
buf2 = io.StringIO()
w2 = csv.DictWriter(buf2, fieldnames=list(r720[0].keys()))
w2.writeheader()
w2.writerows(r720)
Path("/mnt/d/Bazzite-NPU/results/metrics_720p_kd_comparison.csv").write_text(buf2.getvalue())
print("\n[saved] metrics_720p_kd_comparison.csv", len(r720), "rows")
for r in r720:
    print(f"  {r['name']:28s} | 3D={r['psnr_3d']:.2f}dB (LPIPS={r['lpips_3d']:.4f}) | 2D={r['psnr_2d']:.2f}dB | HUD={r['hud_roi_psnr']:.2f}dB | Temp={r['temp_flicker_avg']:.3f} | Params={r['params_k']:.1f}K")
PYEOF

echo "=== [2/3] Generating Updated 720p 4x Zoomed Visual Comparison Grids & Pareto Plot ==="
"${PY}" "${REPO}/benchmarks/generate_visuals.py" \
  --scale 720p \
  --model-run s2d_balanced_rgb_720p_3d \
  --xint8-onnx "${REPO}/deployment/onnx/s2d_balanced_rgb_720p_3d_npucore_xint8.onnx"

cp -f "${REPO}/results/comparisons/compare_720p_3d_game.png" "${REPO}/results/comparisons/compare_720p_kd_3d_game.png"
cp -f "${REPO}/results/comparisons/compare_720p_hud_stress.png" "${REPO}/results/comparisons/compare_720p_kd_hud_stress.png"
cp -f "${REPO}/results/comparisons/compare_720p_2d_rpg.png" "${REPO}/results/comparisons/compare_720p_kd_2d_rpg.png"

echo "=== [3/3] Running Full pytest Suite ==="
${HOME}/.venvs/autosr-rocm/bin/pytest -v "${REPO}/tests/"
