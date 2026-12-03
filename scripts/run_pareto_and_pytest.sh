#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/d/Bazzite-NPU
PY=${HOME}/.venvs/autosr-rocm/bin/python

echo "=== [1/3] Generating ROG Xbox Ally X Hardware Pareto Plot ==="
${PY} /mnt/d/Bazzite-NPU/scripts/plot_ally_x_pareto.py

echo "=== [2/3] All Real Measured ROG Xbox Ally X (XDNA 2 + Radeon 890M) Latencies ==="
${PY} - <<'PYEOF'
import json
from pathlib import Path
ally = Path("/mnt/d/Bazzite-NPU/results/ally_x_hardware")
for p in sorted(ally.glob("unified_e2e_trained_*.json")) + sorted(ally.glob("npu_bench_trained_*.json")):
    d = json.loads(p.read_text())
    if "async_3slot" in d:
        s = d["sync_0delay"]
        a = d["async_3slot"]
        print(f"{p.stem:46s} | SYNC={s['e2e_ms']['p50']:6.2f}ms ({s['sustained_fps']:5.1f}FPS) [pre={s['gpu_pre_u8_us']['p50']:5.1f}us npu={s['xdna2_npu_ms']['p50']:5.2f}ms comp={s['gpu_comp_u8_d2s_us']['p50']:5.1f}us] | ASYNC={a['frame_ms']['p50']:6.2f}ms ({a['sustained_fps']:5.1f}FPS, GPU={a['gpu_budget_pct_at_60fps']:.2f}%)")
    else:
        print(f"{p.stem:46s} | NPU-ONLY p50={d['p50_ms']:6.2f}ms ({d['sustained_fps']:5.1f}FPS)")
PYEOF

echo "=== [3/3] Running Full Pytest Suite ==="
${HOME}/.venvs/autosr-rocm/bin/pytest -v /mnt/d/Bazzite-NPU/tests/

echo "=== Cleaning tiny ssh test file from ${HOME} on Bazzite ==="
ssh -o BatchMode=yes user@bazzite-handheld "rm -f ${HOME}/rsync-demo-from-wsl.txt && ls -d ${HOME}/Linux-Auto-SR"
