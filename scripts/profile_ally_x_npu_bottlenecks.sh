#!/usr/bin/env bash
set -euo pipefail
BASE="${HOME}/Linux-Auto-SR"
REPO="${BASE}/repo"
RES="${BASE}/results"
CACHE="${BASE}/runtime/vaip_cache"
RUN_DIR="${BASE}/run"
source /opt/xilinx/xrt/setup.sh
source "${BASE}/runtime/activate_allyx_npu.sh"
export XILINX_XRT="/opt/xilinx/xrt"
export RYZEN_AI_INSTALLATION_PATH="/opt/amd/ryzenai/1.9.0"
export XLNX_ENABLE_CACHE=1

echo "=== [1] Existing 6 NPU Benchmark Results on Z2 Extreme ==="
for f in "${RES}"/npu_bench_*.json; do
  [ -f "$f" ] && echo "--- $(basename "$f") ---" && cat "$f"
done

echo ""
echo "=== [2] XDNA 2 NPU Clocks & Power Mode ==="
xrt-smi examine --report all 2>&1 | grep -iE "Power|Clock|HCLK|AIE|Mode|Turbo|Perf|MHz|Watt|Topology|FW" | head -n 30 || true

echo ""
echo "=== [3] Rebuilding npu_ort_engine with ORT Profiler + UINT8/INT8 Direct I/O ==="
cmake --build "${BASE}/build/gfx_pipeline"

echo ""
echo "=== [4] Exact ORT Operator Profiling (NPU vs CPU Quant/Dequant/Transpose Breakdown) ==="
rm -f "${RES}"/ort_profile*.json
AUTOSR_ORT_PROFILE=1 "${BASE}/build/gfx_pipeline/npu_ort_engine" bench \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_nano_720p_pureconv_xint8.onnx" \
  "${CACHE}" "" 20
PROF="$(ls -t "${RES}"/ort_profile*.json | head -n 1)"
python3 - "$PROF" <<'PY'
import json, sys
from collections import defaultdict
data = json.load(open(sys.argv[1]))
by_op = defaultdict(list)
for e in data:
    if e.get("cat") == "Node":
        op = e.get("args", {}).get("op_name", "?")
        prov = e.get("args", {}).get("provider", "?")
        by_op[(prov, op)].append(e["dur"] / 1000.0)
print("Per-Node Mean Latency (ms) across last 15 runs:")
tot = 0.0
for (prov, op), vals in sorted(by_op.items(), key=lambda kv: -sum(kv[1][-15:])/max(1,len(kv[1][-15:]))):
    sub = vals[-15:]
    m = sum(sub) / len(sub)
    tot += m
    print(f"  {prov:28s} | {op:24s} | mean={m:7.3f} ms (calls={len(vals)})")
print(f"  TOTAL summed node time = {tot:.3f} ms")
PY

echo ""
echo "=== [5] Running LIVE Zero-Copy Radeon 890M + XDNA 2 NPU 3-Slot Async Graphics Pipeline ==="
DAEMON_MODEL="${REPO}/deployment/onnx/early_bringup/early_s2d_nano_720p_pureconv_xint8.onnx"
rm -f "${RUN_DIR}/autosr_shm_ring"
"${BASE}/build/gfx_pipeline/npu_ort_engine" daemon "${DAEMON_MODEL}" "${CACHE}" "${RES}/e2e_npu_daemon_stats.json" 0 "${RUN_DIR}/autosr_shm_ring" &
DAEMON_PID=$!
trap "kill ${DAEMON_PID} 2>/dev/null || true" EXIT

# Wait cleanly until daemon creates the shared ring file
for i in $(seq 1 100); do
  [ -f "${RUN_DIR}/autosr_shm_ring" ] && break
  sleep 0.1
done

radv_enable_unified_heap_on_apu=false "${BASE}/build/gfx_pipeline/autosr_e2e_vulkan_host" \
  "${RUN_DIR}/autosr_shm_ring" \
  "${REPO}/deployment/gamescope/shaders" \
  "" \
  "${RES}/hw_e2e_1080p.ppm" \
  "${RES}/e2e_gfx_npu_pipeline.json" \
  240

kill "${DAEMON_PID}" 2>/dev/null || true
wait "${DAEMON_PID}" 2>/dev/null || true
cat "${RES}/e2e_gfx_npu_pipeline.json"
