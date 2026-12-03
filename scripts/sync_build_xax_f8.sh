#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-user@bazzite-handheld}"
REMOTE="${HOME}/Linux-Auto-SR"
REPO="/mnt/d/Bazzite-NPU"

echo "=== [1/3] Compiling vk_swapchain_test_app in WSL2 (static libstdc++/libgcc) ==="
BUILD_DIR="${HOME}/.cache/autosr_build"
mkdir -p "${BUILD_DIR}"
g++ -O2 -std=c++17 -static-libstdc++ -static-libgcc \
  "${REPO}/deployment/vulkan_layer/vk_swapchain_test_app.cpp" \
  -lvulkan -lX11 -o "${BUILD_DIR}/vk_swapchain_test_app"

echo "=== [2/3] Syncing updated F8 sources & vk_swapchain_test_app to ${HOST} ==="
rsync -az "${REPO}/scripts/gpu_stress_vulkan.cpp" "${REPO}/scripts/gpu_stress_spirv.h" "${HOST}:${REMOTE}/repo/scripts/"
rsync -az "${REPO}/deployment/vulkan_layer/" "${HOST}:${REMOTE}/repo/deployment/vulkan_layer/"
rsync -az "${REPO}/deployment/gfx_pipeline/" "${HOST}:${REMOTE}/repo/deployment/gfx_pipeline/"
rsync -az "${BUILD_DIR}/vk_swapchain_test_app" "${HOST}:${REMOTE}/bin/vk_swapchain_test_app"

echo "=== [3/3] Building gpu_stress_vulkan (host native) and updated daemon/VkLayer on XAX ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
chmod +x "${ROOT}/bin/vk_swapchain_test_app"

# 1. Host-native container-free build of gpu_stress_vulkan
/usr/bin/g++ -O2 -std=c++17 "${ROOT}/repo/scripts/gpu_stress_vulkan.cpp" -ldl -lpthread -o "${ROOT}/bin/gpu_stress_vulkan"
ls -lh "${ROOT}/bin/gpu_stress_vulkan" "${ROOT}/bin/vk_swapchain_test_app"

# 2. Rebuild updated C++ targets in autosr-npu distrobox, then IMMEDIATELY stop all containers!
distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
cmake -S "${ROOT}/repo/deployment/gfx_pipeline" -B "${ROOT}/build/gfx_pipeline" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/gfx_pipeline" -j8 --target autosr_dmabuf_daemon
cp -f "${ROOT}/build/gfx_pipeline/autosr_dmabuf_daemon" "${ROOT}/bin/autosr_dmabuf_daemon.bin"

cmake -S "${ROOT}/repo/deployment/vulkan_layer" -B "${ROOT}/build/vulkan_layer" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/vulkan_layer" -j8 --target VkLayer_linux_autosr
cp -f "${ROOT}/build/vulkan_layer/libVkLayer_linux_autosr.so" "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so"
' </dev/null

podman stop --all || true
POD_Q="$(podman ps -q)"
echo "podman ps -q = [${POD_Q}]"
test -z "${POD_Q}"
if ldd "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so" | grep -Eq 'libstdc\+\+|libvulkan'; then
  echo "[ERROR] Disallowed dynamic dependency in libVkLayer_linux_autosr.so!"
  exit 1
fi
echo "--- vk_swapchain_test_app ldd ---"
ldd "${ROOT}/bin/vk_swapchain_test_app"
echo "All XAX binaries built cleanly and container-free verified!"
EOF
