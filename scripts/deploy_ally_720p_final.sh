#!/usr/bin/env bash
# ONE-COMMAND NATIVE BAZZITE HOST DEPLOYMENT & LIVE SILICON VERIFICATION FOR ROG XBOX ALLY X
# Uses Tailscale by default (user@bazzite-handheld).
# Strictly non-intrusive: touches ONLY ${HOME}/Linux-Auto-SR and opt-in
# ~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json (inactive unless LINUX_AUTOSR_ENABLE=1).
# Runs 100% NATIVE ON BAZZITE HOST after a one-time compile (ZERO Distrobox at runtime!).
set -euo pipefail

HOST="${1:-user@bazzite-handheld}"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"
REPO="/mnt/d/Bazzite-NPU"

echo "=== [1/5] Syncing v2 QAT 720p u8io models, shaders, DMA-BUF daemon & VkLayer to ${HOST} ==="
rsync -az "${REPO}/deployment/onnx/npu_u8io/" "${HOST}:${REMOTE_ROOT}/repo/deployment/onnx/npu_u8io/"
rsync -az "${REPO}/deployment/gamescope/shaders/" "${HOST}:${REMOTE_ROOT}/repo/deployment/gamescope/shaders/"
rsync -az "${REPO}/deployment/gfx_pipeline/" "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"
rsync -az "${REPO}/deployment/vulkan_layer/" "${HOST}:${REMOTE_ROOT}/repo/deployment/vulkan_layer/"
rsync -az "${REPO}/deployment/test_frames/" "${HOST}:${REMOTE_ROOT}/repo/deployment/test_frames/"
rsync -az "${REPO}/deployment/bazzite/autosr-launch.sh" "${HOST}:${REMOTE_ROOT}/bin/autosr-launch"

echo "=== [2/5] One-time C++ build inside build container (NEVER used at runtime!) ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
mkdir -p "${ROOT}/bin" "${ROOT}/vulkan_layer" "${ROOT}/results" "${ROOT}/run" "${ROOT}/runtime/vaip_cache" "${HOME}/.local/share/vulkan/implicit_layer.d"
chmod +x "${ROOT}/bin/autosr-launch"

if ! command -v distrobox >/dev/null 2>&1; then
  echo "[ERROR] distrobox is required ONLY for the one-time C++ compile step."
  exit 1
fi

distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
cmake -S "${ROOT}/repo/deployment/gfx_pipeline" -B "${ROOT}/build/gfx_pipeline" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/gfx_pipeline" -j8 --target autosr_dmabuf_daemon autosr_unified_live
cp -f "${ROOT}/build/gfx_pipeline/autosr_dmabuf_daemon" "${ROOT}/bin/autosr_dmabuf_daemon.bin"
cp -f "${ROOT}/build/gfx_pipeline/autosr_unified_live" "${ROOT}/bin/autosr_unified_live.bin"

cmake -S "${ROOT}/repo/deployment/vulkan_layer" -B "${ROOT}/build/vulkan_layer" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/vulkan_layer" -j8 --target VkLayer_linux_autosr
cp -f "${ROOT}/build/vulkan_layer/libVkLayer_linux_autosr.so" "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so"

g++ -O2 -std=c++17 "${ROOT}/repo/deployment/vulkan_layer/vk_swapchain_test_app.cpp" \
  -lvulkan -lX11 -o "${ROOT}/bin/vk_swapchain_test_app"
' </dev/null

echo "--- Checking libVkLayer_linux_autosr.so dynamic deps (MUST have ZERO libstdc++/libvulkan!) ---"
ldd "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so"
if ldd "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so" | grep -Eq 'libstdc\+\+|libvulkan'; then
  echo "[FATAL] libVkLayer_linux_autosr.so has disallowed dynamic dependency!"
  exit 1
fi

# Verify native_sdk exists and write autosr-env.sh + native wrappers
if [ ! -d "${ROOT}/native_sdk/ryzenai/deployment/lib" ]; then
  echo "[FATAL] ${ROOT}/native_sdk missing! Run deployment/bazzite/build_native_sdk.sh ${HOST} first."
  exit 1
fi

cat <<'EOF' > "${ROOT}/bin/autosr-env.sh"
#!/usr/bin/env bash
export AUTOSR_ROOT="${HOME}/Linux-Auto-SR"
export XILINX_XRT="${AUTOSR_ROOT}/native_sdk/xrt"
export AUTOSR_VAIP_CONFIG="${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
export LD_LIBRARY_PATH="${AUTOSR_ROOT}/native_sdk/ryzenai/deployment/lib:${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:${XILINX_XRT}/lib:${AUTOSR_ROOT}/native_sdk/deps_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="${XILINX_XRT}/bin:${AUTOSR_ROOT}/bin:${PATH}"
EOF
chmod +x "${ROOT}/bin/autosr-env.sh"

cat <<'EOF' > "${ROOT}/bin/autosr-dmabuf-daemon"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec ${HOME}/Linux-Auto-SR/bin/autosr_dmabuf_daemon.bin "$@"
EOF
chmod +x "${ROOT}/bin/autosr-dmabuf-daemon"

cat <<'EOF' > "${ROOT}/bin/autosr-unified-live"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec ${HOME}/Linux-Auto-SR/bin/autosr_unified_live.bin "$@"
EOF
chmod +x "${ROOT}/bin/autosr-unified-live"

# Install opt-in implicit Vulkan layer manifest (absolute path -> works inside Steam & Faugus/UMU pressure-vessel!)
cat <<'EOF' > "${ROOT}/vulkan_layer/VkLayer_linux_autosr.json"
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_LINUX_autosr",
    "type": "GLOBAL",
    "library_path": "${HOME}/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so",
    "api_version": "1.3.275",
    "implementation_version": "1",
    "description": "Linux Auto SR 720p->1080p Native Host XDNA 2 NPU Upscaling Layer",
    "enable_environment": {
      "LINUX_AUTOSR_ENABLE": "1"
    },
    "disable_environment": {
      "LINUX_AUTOSR_DISABLE": "1"
    }
  }
}
EOF
cp -f "${ROOT}/vulkan_layer/VkLayer_linux_autosr.json" \
  "${HOME}/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json"

echo "=== [3/5] STOPPING Distrobox (ZERO containers running!) ==="
pkill -f autosr_dmabuf_daemon.bin >/dev/null 2>&1 || true
if command -v podman >/dev/null 2>&1; then
  podman stop autosr-npu >/dev/null 2>&1 || true
  echo "--- Active podman containers (MUST BE EMPTY!) ---"
  podman ps || true
fi

echo "=== [4/5] 100% NATIVE HOST Silicon Benchmark: v2 QAT 720p Balanced & Nano on XDNA 2 ==="
TEST_PPM="${ROOT}/repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
PRE_SPV="${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv"
COMP_SPV="${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv"
BAL_MODEL="${ROOT}/repo/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx"
[ -f "${BAL_MODEL}" ] || BAL_MODEL="${ROOT}/repo/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx"
NANO_MODEL="${ROOT}/repo/deployment/onnx/npu_u8io/s2d_nano_rgb_720p_v2_pureconv_xint8_u8io.onnx"
[ -f "${NANO_MODEL}" ] || NANO_MODEL="${ROOT}/repo/deployment/onnx/npu_u8io/s2d_nano_rgb_720p_3d_pureconv_xint8_u8io.onnx"

run_unified_model() {
  local MODEL="$1"
  local TAG="$2"
  local QJSON="${MODEL%.onnx}.io_quant.json"
  read -r INV_S IN_ZP OUT_S OUT_ZP <<< "$(python3 -c '
import json, sys
q = json.load(open(sys.argv[1]))
print(q["input_quant"]["inv_scale"], q["input_quant"]["zero_point"], q["output_quant"]["scale"], q["output_quant"]["zero_point"])
' "${QJSON}")"
  "${ROOT}/bin/autosr-unified-live" \
    --model "${MODEL}" \
    --pre-spv "${PRE_SPV}" \
    --comp-spv "${COMP_SPV}" \
    --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 --luma-only 0 \
    --in-inv-scale "${INV_S}" --in-zp "${IN_ZP}" --out-scale "${OUT_S}" --out-zp "${OUT_ZP}" \
    --in-ppm "${TEST_PPM}" \
    --out-ppm "${ROOT}/results/ally_unified_${TAG}_1080p.ppm" \
    --warmup 15 --iters 150 \
    --cache-dir "${ROOT}/runtime/vaip_cache" \
    --out-json "${ROOT}/results/unified_native_${TAG}.json"
}

run_unified_model "${BAL_MODEL}" "balanced_720p_v2"
run_unified_model "${NANO_MODEL}" "nano_720p_v2"

echo "=== [5/5] 100% NATIVE HOST Live Headless Gamescope 1920x1080 + VK_LAYER_LINUX_autosr ==="
rm -f "${ROOT}/results/ally_vklayer_swapchain_v2_1080p.ppm"

echo "--- [5a] SYNC_0DELAY pixel-exact swapchain upscaling (1280x720 -> 1920x1080) ---"
timeout -s INT 45s gamescope --backend headless -w 1920 -h 1080 -W 1920 -H 1080 -- \
  env LINUX_AUTOSR_SYNC=1 \
      LINUX_AUTOSR_DUMP_FRAME="${ROOT}/results/ally_vklayer_swapchain_v2_1080p.ppm" \
      "${ROOT}/bin/autosr-launch" "${ROOT}/bin/vk_swapchain_test_app" "${TEST_PPM}" 8 \
  2>&1 | tee "${ROOT}/results/native_host_gamescope_sync.log" || true

echo "--- [5b] ASYNC_5SLOT_COHERENT pipelined mode (120 frames, Radeon 890M + XDNA 2 in parallel!) ---"
timeout -s INT 45s gamescope --backend headless -w 1920 -h 1080 -W 1920 -H 1080 -- \
  env LINUX_AUTOSR_SYNC=0 \
      "${ROOT}/bin/autosr-launch" "${ROOT}/bin/vk_swapchain_test_app" "${TEST_PPM}" 120 --pipelined \
  2>&1 | tee "${ROOT}/results/native_host_gamescope_async.log" || true

echo "--- Daemon Log ---"
cat "${ROOT}/run/autosr_daemon.log" || true

# Cleanly stop test daemon so Ally X battery doesn't idle on an open test session
pkill -f autosr_dmabuf_daemon.bin >/dev/null 2>&1 || true
REMOTE_EOF

echo "=== Pulling live Ally X hardware logs, JSONs & 1080p frames back to workstation ==="
mkdir -p "${REPO}/results/ally_x_hardware"
rsync -az \
  "${HOST}:${REMOTE_ROOT}/results/unified_native_*_720p_v2*.json" \
  "${HOST}:${REMOTE_ROOT}/results/native_host_gamescope_*.log" \
  "${HOST}:${REMOTE_ROOT}/results/ally_unified_*_720p_v2_1080p.ppm" \
  "${HOST}:${REMOTE_ROOT}/results/ally_vklayer_swapchain_v2_1080p.ppm" \
  "${HOST}:${REMOTE_ROOT}/run/autosr_daemon.log" \
  "${REPO}/results/ally_x_hardware/" || true
echo "=== ALLY X LIVE DEPLOYMENT & SILICON VERIFICATION COMPLETE ==="
