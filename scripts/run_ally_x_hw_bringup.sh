#!/usr/bin/env bash
# Live ROG Xbox Ally X Hardware Bring-Up:
# 1. XRT examine + Ryzen AI 1.9 quicktest inspection
# 2. Live Radeon 890M (RADV STRIX1) Vulkan v1 vs v2 FP16 5-tap shader timestamp benchmark + VK_EXT_external_memory_host zero-copy check
# 3. Live RADV <-> /dev/accel/accel0 DMA-BUF PRIME zero-copy & unified heap test
# 4. Live physical XDNA 2 NPU execution of our offline-compiled MLIR-AIE IRON kernel (bit-exact INT8 check!)
set -euo pipefail

BASE="${HOME}/Linux-Auto-SR"
REPO="${BASE}/repo"
RES="${BASE}/results"
mkdir -p "${RES}" "${BASE}/build/native_bench" "${BASE}/build/gfx_pipeline" "${BASE}/vulkan_layer" "${BASE}/bin"

source "${BASE}/runtime/activate_allyx_npu.sh"

echo "=== [1/5] xrt-smi examine & Ryzen AI 1.9 quicktest inspection ==="
cat "${RES}/xrt_smi_examine.txt" || true
echo "--- quicktest.py ---"
head -n 60 /opt/amd/ryzenai/1.9.0/quicktest/quicktest.py || true
echo "--- python packages in /opt/amd/ryzenai ---"
find /opt/amd/ryzenai/1.9.0 -maxdepth 4 \( -name '*onnxruntime*' -o -name '*.whl' -o -name 'site-packages' \) | head -n 30

echo ""
echo "=== [2/5] Building native Vulkan/DMA-BUF/Shader/E2E benchmarks & Vulkan Layer on Ally X ==="
cmake -S "${REPO}/deployment/native_bench" -B "${BASE}/build/native_bench" -G Ninja
cmake --build "${BASE}/build/native_bench"

cmake -S "${REPO}/deployment/gfx_pipeline" -B "${BASE}/build/gfx_pipeline" -G Ninja
cmake --build "${BASE}/build/gfx_pipeline"

cmake -S "${REPO}/deployment/vulkan_layer" -B "${BASE}/build/vulkan_layer" -G Ninja
cmake --build "${BASE}/build/vulkan_layer"
cp -f "${BASE}/build/vulkan_layer/libVkLayer_linux_autosr.so" "${BASE}/vulkan_layer/"
cp -f "${REPO}/deployment/vulkan_layer/VkLayer_linux_autosr.json" "${BASE}/vulkan_layer/"
cp -f "${REPO}/deployment/bazzite/autosr-launch.sh" "${BASE}/bin/autosr-launch"
chmod +x "${BASE}/bin/autosr-launch"

echo ""
echo "=== [3/5] Running LIVE Radeon 890M (RADV STRIX1) <-> /dev/accel/accel0 Buffer & DMA-BUF Bench ==="
echo "--- Default RADV heap ---"
"${BASE}/build/native_bench/vk_dmabuf_npu_bench" 300 | tee "${RES}/vk_dmabuf_default.txt"
echo "--- With radv_enable_unified_heap_on_apu=false ---"
radv_enable_unified_heap_on_apu=false "${BASE}/build/native_bench/vk_dmabuf_npu_bench" 300 | tee "${RES}/vk_dmabuf_cached_fix.txt"

echo ""
echo "=== [4/5] Running LIVE Radeon 890M Hardware VkQueryPool Shader Optimization Benchmark (v1 vs v2) ==="
radv_enable_unified_heap_on_apu=false "${BASE}/build/native_bench/vk_autosr_shader_bench" \
  "${REPO}/deployment/gamescope/shaders" 400 "${RES}/radeon890m_shader_bench.json" | tee "${RES}/radeon890m_shader_bench.txt"

echo ""
echo "=== [5/5] Running LIVE Physical XDNA 2 NPU Execution of Offline-Compiled MLIR-AIE IRON Kernel ==="
python "${REPO}/deployment/compile_xdna2/run_iron_on_npu.py" \
  --artifacts-dir "${REPO}/deployment/compile_xdna2/artifacts" \
  --out-json "${RES}/iron_npu2_hw_bench.json" || echo "IRON runner exited non-zero (inspect API output above)"
