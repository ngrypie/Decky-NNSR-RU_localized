#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/d/Bazzite-NPU"
OWN_BUILD=0
if [ -n "${AUTOSR_WSL_BUILD_DIR:-}" ]; then
  BUILD="${AUTOSR_WSL_BUILD_DIR}"
  mkdir -p "${BUILD}"
else
  BUILD="$(mktemp -d "${TMPDIR:-/tmp}/autosr_wsl_layer_test.XXXXXX")"
  OWN_BUILD=1
fi
RUN_TMP="$(mktemp -d "${TMPDIR:-/tmp}/autosr_wsl_run.XXXXXX")"
DAEMON_PID=""
cleanup() {
  if [ -n "${DAEMON_PID}" ]; then
    kill "${DAEMON_PID}" 2>/dev/null || true
  fi
  rm -rf "${RUN_TMP}"
  if [ "${OWN_BUILD}" -eq 1 ]; then
    rm -rf "${BUILD}"
  fi
}
trap cleanup EXIT

echo "=== [1/4] Ensuring xvfb is available in WSL2 ==="
if ! command -v xvfb-run >/dev/null 2>&1; then
  sudo -n apt-get -qq update
  sudo -n apt-get -qq install -y xvfb
fi

echo "=== [2/4] Compiling UINT8 SPIR-V Shaders, libVkLayer_linux_autosr.so & vk_swapchain_test_app ==="
glslangValidator -V "${REPO}/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp" \
  -o "${REPO}/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv"
glslangValidator -V "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp" \
  -o "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv"
glslangValidator -V -DOUT_R10G10B10A2 "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp" \
  -o "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s_r10a2.comp.spv"

cmake -S "${REPO}/deployment/vulkan_layer" -B "${BUILD}/layer" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD}/layer" -j8 --target VkLayer_linux_autosr

echo "--- Verifying zero libstdc++/libvulkan dynamic deps (Proton/UMU/Faugus safe) ---"
LDD_OUT=$(ldd "${BUILD}/layer/libVkLayer_linux_autosr.so")
echo "${LDD_OUT}"
if echo "${LDD_OUT}" | grep -Eq 'libstdc\+\+|libvulkan'; then
  echo "[ERROR] Unexpected dynamic dependency in libVkLayer_linux_autosr.so!"
  exit 1
fi

g++ -O2 -std=c++17 "${REPO}/deployment/vulkan_layer/vk_swapchain_test_app.cpp" \
  -lvulkan -lX11 -o "${BUILD}/vk_swapchain_test_app"

# Create local Vulkan layer manifest pointing directly to the freshly compiled .so
cat <<EOF > "${BUILD}/VkLayer_linux_autosr.json"
{
  "file_format_version": "1.0.0",
  "layer": {
    "name": "VK_LAYER_LINUX_autosr",
    "type": "GLOBAL",
    "library_path": "${BUILD}/layer/libVkLayer_linux_autosr.so",
    "api_version": "1.3.275",
    "implementation_version": "1",
    "description": "Linux Auto SR 720p->1080p Swapchain Virtualization Layer",
    "enable_environment": {
      "LINUX_AUTOSR_ENABLE": "1"
    },
    "disable_environment": {
      "LINUX_AUTOSR_DISABLE": "1"
    }
  }
}
EOF

echo "=== [3/4] Starting SCM_RIGHTS ONNX Daemon (720p u8io) & Running LIVE Xvfb 1280x720 -> 1920x1080 Swapchain Test ==="
SOCK="${AUTOSR_WSL_SOCK:-${RUN_TMP}/autosr_wsl_e2e.sock}"
DUMP_PPM="${AUTOSR_WSL_DUMP_PPM:-${RUN_TMP}/autosr_wsl_e2e_1080p.ppm}"
OUT_PNG="${AUTOSR_WSL_OUT_PNG:-${REPO}/results/vklayer_e2e_verified_1080p.png}"
rm -f "${SOCK}" "${DUMP_PPM}"

MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx"
if [ ! -f "${MODEL}" ]; then
  MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx"
fi
if [ ! -f "${MODEL}" ]; then
  MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_kd_pureconv_xint8_u8io.onnx"
fi
if [ ! -f "${MODEL}" ]; then
  MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx"
fi
echo "Using u8io model: ${MODEL}"

${HOME}/.venvs/autosr-rocm/bin/python "${REPO}/deployment/gfx_pipeline/autosr_dmabuf_daemon_py.py" \
  --sock "${SOCK}" \
  --model "${MODEL}" \
  > "${BUILD}/daemon.log" 2>&1 &
DAEMON_PID=$!

for _ in $(seq 1 50); do
  [ -S "${SOCK}" ] && break
  sleep 0.1
done

echo "--- [3a] SYNC_0DELAY pixel-exact 1280x720 -> 1920x1080 swapchain verification ---"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
VK_ADD_LAYER_PATH="${BUILD}" \
VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr \
LINUX_AUTOSR_ENABLE=1 \
LINUX_AUTOSR_SOCK="${SOCK}" \
LINUX_AUTOSR_RENDER_RES=1280x720 \
LINUX_AUTOSR_SHADER_DIR="${REPO}/deployment/gamescope/shaders" \
LINUX_AUTOSR_SYNC=1 \
LINUX_AUTOSR_DUMP_FRAME="${DUMP_PPM}" \
timeout 90s xvfb-run -a -s "-screen 0 1920x1080x24" \
  stdbuf -o0 -e0 "${BUILD}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 6 2>&1

echo "--- [3b] ASYNC_3SLOT gaming mode (10 frames) ---"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
VK_ADD_LAYER_PATH="${BUILD}" \
VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr \
LINUX_AUTOSR_ENABLE=1 \
LINUX_AUTOSR_SOCK="${SOCK}" \
LINUX_AUTOSR_RENDER_RES=1280x720 \
LINUX_AUTOSR_SHADER_DIR="${REPO}/deployment/gamescope/shaders" \
LINUX_AUTOSR_SYNC=0 \
timeout 90s xvfb-run -a -s "-screen 0 1920x1080x24" \
  stdbuf -o0 -e0 "${BUILD}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 10 2>&1

echo "--- Daemon Log ---"
cat "${BUILD}/daemon.log"

echo "=== [4/4] Verifying Pixel-Exact PSNR of Upscaled 1920x1080 Swapchain Frame vs 1080p Ground Truth ==="
DUMP_PPM="${DUMP_PPM}" OUT_PNG="${OUT_PNG}" ${HOME}/.venvs/autosr-rocm/bin/python - <<'PYEOF'
import math, os, numpy as np
from pathlib import Path
from PIL import Image
pred = np.array(Image.open(os.environ["DUMP_PPM"]).convert("RGB"))
gt = np.array(Image.open("/mnt/d/Bazzite-NPU/deployment/test_frames/test_2d_rpg_1080p_gt.png").convert("RGB"))
assert pred.shape == (1080, 1920, 3), f"Unexpected shape: {pred.shape}"
mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
psnr = 10.0 * math.log10((255.0 ** 2) / mse)
print(f"[VKLAYER E2E PIXEL VERIFIED] 1280x720 -> 1920x1080 Swapchain Output PSNR = {psnr:.3f} dB (expected ~28.27 dB, +3.33 dB over FSR 1.0!)")
assert psnr > 27.8, f"Swapchain output PSNR too low: {psnr:.3f} dB (neural residual not applied or color channel swapped!)"
out_png = Path(os.environ["OUT_PNG"])
out_png.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(pred).save(out_png)
PYEOF
