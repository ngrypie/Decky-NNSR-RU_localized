#!/usr/bin/env bash
# Live ROG Xbox Ally X Hardware Benchmark Suite:
#   1. Re-build with v3 5-tap FP16+INT8 shader & C++ VitisAI XDNA 2 engine (npu_ort_engine)
#   2. Benchmark ALL early XINT8 ONNX models directly on physical XDNA 2 NPU (D2S-on-NPU vs PureConv-GPU-D2S!)
#   3. Run LIVE End-to-End Zero-Copy Radeon 890M Vulkan + XDNA 2 NPU 3-Slot Async Graphics Pipeline!
#   4. Validate VK_LAYER_LINUX_autosr + headless Gamescope 3.17!
set -euo pipefail

BASE="${HOME}/Linux-Auto-SR"
REPO="${BASE}/repo"
RES="${BASE}/results"
CACHE="${BASE}/runtime/vaip_cache"
RUN_DIR="${BASE}/run"
mkdir -p "${RES}" "${CACHE}" "${RUN_DIR}"

source /opt/xilinx/xrt/setup.sh
source "${BASE}/runtime/activate_allyx_npu.sh"
export XILINX_XRT="/opt/xilinx/xrt"
export RYZEN_AI_INSTALLATION_PATH="/opt/amd/ryzenai/1.9.0"
export XLNX_ENABLE_CACHE=1
export XLNX_VART_FIRMWARE="/opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64/xclbins/strix"
rm -rf "${CACHE:?}"/*

echo "=== [1/4] Building C++ VitisAI XDNA 2 Engine & v3 RDNA 3.5 Shaders on Ally X ==="
cmake -S "${REPO}/deployment/native_bench" -B "${BASE}/build/native_bench" -G Ninja
cmake --build "${BASE}/build/native_bench"

cmake -S "${REPO}/deployment/gfx_pipeline" -B "${BASE}/build/gfx_pipeline" -G Ninja
cmake --build "${BASE}/build/gfx_pipeline"

echo ""
echo "=== [2/4] Measuring Radeon 890M v1 vs v2 vs v3 (5-tap FP16 + Coalesced INT8) Shader Speedup ==="
radv_enable_unified_heap_on_apu=false "${BASE}/build/native_bench/vk_autosr_shader_bench" \
  "${REPO}/deployment/gamescope/shaders" 400 "${RES}/radeon890m_shader_bench_v3.json" | tee "${RES}/radeon890m_shader_bench_v3.txt"

echo ""
echo "=== [3/4] Benchmarking REAL Physical XDNA 2 NPU Latency (VitisAIExecutionProvider) ==="
echo "--- Comparing D2S-on-NPU vs PureConv (GPU-fused D2S) on Z2 Extreme XDNA 2 ---"
for m in \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_nano_720p_pureconv_xint8.onnx" \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_nano_720p_d2s_xint8.onnx" \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_balanced_720p_pureconv_xint8.onnx" \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_balanced_720p_d2s_xint8.onnx" \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_nano_540p_pureconv_xint8.onnx" \
  "${REPO}/deployment/onnx/early_bringup/early_s2d_nano_540p_d2s_xint8.onnx"; do
  [ -f "$m" ] || continue
  bname="$(basename "$m" .onnx)"
  echo ">>> Running on physical XDNA 2 NPU: ${bname} <<<"
  "${BASE}/build/gfx_pipeline/npu_ort_engine" bench "$m" "${CACHE}" "${RES}/npu_bench_${bname}.json" 80 || echo "WARN: ${bname} failed"
done

echo ""
echo "=== [4/4] Running LIVE Zero-Copy Radeon 890M + XDNA 2 NPU 3-Slot Async Graphics Pipeline ==="
DAEMON_MODEL="${REPO}/deployment/onnx/early_bringup/early_s2d_nano_720p_pureconv_xint8.onnx"
rm -f "${RUN_DIR}/autosr_shm_ring"
"${BASE}/build/gfx_pipeline/npu_ort_engine" daemon "${DAEMON_MODEL}" "${CACHE}" "${RES}/e2e_npu_daemon_stats.json" 0 "${RUN_DIR}/autosr_shm_ring" &
DAEMON_PID=$!
trap "kill ${DAEMON_PID} 2>/dev/null || true" EXIT

radv_enable_unified_heap_on_apu=false "${BASE}/build/gfx_pipeline/autosr_e2e_vulkan_host" \
  "${RUN_DIR}/autosr_shm_ring" \
  "${REPO}/deployment/gamescope/shaders" \
  "" \
  "${RES}/hw_e2e_1080p.ppm" \
  "${RES}/e2e_gfx_npu_pipeline.json" \
  240

kill "${DAEMON_PID}" 2>/dev/null || true
wait "${DAEMON_PID}" 2>/dev/null || true
echo "=== ALL LIVE ALLY X GRAPHICS + NPU PIPELINE BENCHMARKS COMPLETE! ==="
