#!/usr/bin/env bash
# Step 3 on ROG Xbox Ally X: Run real XDNA 2 NPU inference latency, accuracy & Vulkan/DMA-BUF benchmarks.
set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
OUT_DIR="${REPO_DIR}/results/ally_x_hardware"
mkdir -p "${OUT_DIR}"

echo "=== [1/3] Running Vulkan <-> Staging & amdxdna DMA-BUF Transfer Benchmark ==="
cmake -S "${REPO_DIR}/deployment/native_bench" -B "${REPO_DIR}/deployment/native_bench/build_allyx" -G Ninja
cmake --build "${REPO_DIR}/deployment/native_bench/build_allyx"

echo "--- Default RADV heap ---"
"${REPO_DIR}/deployment/native_bench/build_allyx/vk_dmabuf_npu_bench" 300 | tee "${OUT_DIR}/vk_dmabuf_default.txt"

echo "--- With radv_enable_unified_heap_on_apu=false (CPU-cached staging test) ---"
radv_enable_unified_heap_on_apu=false "${REPO_DIR}/deployment/native_bench/build_allyx/vk_dmabuf_npu_bench" 300 | tee "${OUT_DIR}/vk_dmabuf_uncached_fix.txt"

echo ""
echo "=== [2/3] Running Standalone XINT8 ONNX Benchmarks on XDNA 2 NPU ==="
for model in "${REPO_DIR}"/deployment/onnx/*_xint8.onnx; do
  [ -f "${model}" ] || continue
  base="$(basename "${model}" .onnx)"
  echo "Benchmarking ${base} ..."
  python3 "${REPO_DIR}/benchmarks/npu_standalone_bench.py" \
    --onnx "${model}" \
    --warmup 15 \
    --iters 200 \
    --out-json "${OUT_DIR}/${base}_bench.json"
done

echo ""
echo "=== [3/3] Done! All Ally X hardware results saved under ${OUT_DIR} ==="
