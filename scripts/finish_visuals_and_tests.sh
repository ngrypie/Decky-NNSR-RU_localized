#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/d/Bazzite-NPU
PY=${HOME}/.venvs/autosr-rocm/bin/python
ONNX=/mnt/d/Bazzite-NPU/deployment/onnx

echo "=== [1/4] Generating 4x Zoom Visual Comparison Grids (720p, 540p, 900p) ==="
${PY} /mnt/d/Bazzite-NPU/benchmarks/generate_visuals.py \
  --scale 720p --model-run s2d_balanced_rgb_720p \
  --xint8-onnx ${ONNX}/s2d_balanced_rgb_720p_npucore_xint8.onnx

${PY} /mnt/d/Bazzite-NPU/benchmarks/generate_visuals.py \
  --scale 540p --model-run s2d_balanced_rgb_540p \
  --xint8-onnx ${ONNX}/s2d_balanced_rgb_540p_npucore_xint8.onnx

${PY} /mnt/d/Bazzite-NPU/benchmarks/generate_visuals.py \
  --scale 900p --model-run s2d_balanced_direct_900p \
  --xint8-onnx ${ONNX}/s2d_balanced_direct_900p_npucore_xint8.onnx

echo "=== [2/4] Generating ROG Xbox Ally X Hardware Pareto Plot ==="
${PY} /mnt/d/Bazzite-NPU/scripts/plot_ally_x_pareto.py

echo "=== [3/4] Printing All Final Measured Tables ==="
echo "--- metrics_summary.csv ---"
cat /mnt/d/Bazzite-NPU/results/metrics_summary.csv
echo ""
echo "--- xint8_vs_fp32_metrics.csv ---"
cat /mnt/d/Bazzite-NPU/results/xint8_vs_fp32_metrics.csv
echo ""
echo "--- ALLY X HARDWARE BENCHMARKS ---"
${PY} - <<'PYEOF'
import json
from pathlib import Path
ally = Path("/mnt/d/Bazzite-NPU/results/ally_x_hardware")
for p in sorted(ally.glob("unified_e2e_trained_*.json")) + sorted(ally.glob("npu_bench_trained_*.json")):
    d = json.loads(p.read_text())
    if "async_3slot" in d:
        s = d["sync_0delay"]
        a = d["async_3slot"]
        print(f"{p.stem:48s} | SYNC={s['e2e_ms']['p50']:6.2f}ms ({s['sustained_fps']:5.1f}FPS) [pre={s['gpu_pre_u8_us']['p50']:5.1f}us npu={s['xdna2_npu_ms']['p50']:5.2f}ms comp={s['gpu_comp_u8_d2s_us']['p50']:5.1f}us] | ASYNC={a['frame_ms']['p50']:6.2f}ms ({a['sustained_fps']:5.1f}FPS, GPU={a['gpu_budget_pct_at_60fps']:.2f}%)")
    else:
        print(f"{p.stem:48s} | NPU-ONLY p50={d['p50_ms']:6.2f}ms ({d['sustained_fps']:5.1f}FPS)")
PYEOF

echo "=== [4/4] Running Full Pytest Suite ==="
${HOME}/.venvs/autosr-rocm/bin/pytest -v /mnt/d/Bazzite-NPU/tests/
