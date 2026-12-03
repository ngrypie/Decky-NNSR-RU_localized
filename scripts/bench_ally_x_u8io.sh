#!/usr/bin/env bash
set -euo pipefail
BASE="${HOME}/Linux-Auto-SR"
REPO="${BASE}/repo"
RES="${BASE}/results"
CACHE="${BASE}/runtime/vaip_cache_u8"
mkdir -p "${CACHE}" "${RES}"

source /opt/xilinx/xrt/setup.sh
source "${BASE}/runtime/activate_allyx_npu.sh"
export XILINX_XRT="/opt/xilinx/xrt"
export RYZEN_AI_INSTALLATION_PATH="/opt/amd/ryzenai/1.9.0"
export XLNX_ENABLE_CACHE=1

echo "=== [1/2] Benchmarking Native UINT8-I/O (Zero-CPU-Q/DQ) Models on Physical XDNA 2 NPU ==="
for m in "${REPO}"/deployment/onnx/early_bringup/*_u8io.onnx; do
  [ -f "$m" ] || continue
  bname="$(basename "$m" .onnx)"
  echo ">>> Running U8-IO on physical XDNA 2 NPU: ${bname} <<<"
  "${BASE}/build/gfx_pipeline/npu_ort_engine" bench "$m" "${CACHE}" "${RES}/npu_bench_${bname}.json" 150 || echo "WARN: ${bname} failed"
done

echo ""
echo "=== [2/2] Testing NPU Power Mode (performance / turbo) if permitted ==="
xrt-smi configure --device 0000:65:00.1 --pmode turbo 2>&1 || xrt-smi configure --device 0000:65:00.1 --pmode performance 2>&1 || true
xrt-smi examine --report all 2>&1 | grep -iE "Power Mode|Clock|HCLK|AIE" | head -n 10 || true
for m in "${REPO}"/deployment/onnx/early_bringup/early_s2d_nano_720p_pureconv_xint8_u8io.onnx \
         "${REPO}"/deployment/onnx/early_bringup/early_s2d_nano_540p_pureconv_xint8_u8io.onnx \
         "${REPO}"/deployment/onnx/early_bringup/early_s2d_balanced_720p_pureconv_xint8_u8io.onnx; do
  [ -f "$m" ] || continue
  bname="$(basename "$m" .onnx)"
  echo ">>> Turbo/Perf mode bench: ${bname} <<<"
  "${BASE}/build/gfx_pipeline/npu_ort_engine" bench "$m" "${CACHE}" "${RES}/npu_bench_${bname}_turbo.json" 150 || true
done
