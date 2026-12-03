#!/usr/bin/env bash
# Before-Refactor (HEAD 3-slot) vs After-Refactor (5-Slot + SLOT_RETIRING)
# Official VK_LAYER_KHRONOS_validation proof with:
#   - Thread-Safety Validation ON
#   - Synchronization Validation ON (explicitly enabled via vk_layer_settings.txt)
#   - VK_LAYER_KHRONOS_validation positioned BELOW VK_LAYER_LINUX_autosr (driver side!)
set -euo pipefail

REPO="/mnt/d/Bazzite-NPU"
WORK="/tmp/autosr_val_test"
rm -rf "${WORK}"
mkdir -p "${WORK}/old_src/shaders" "${WORK}/old_build" "${WORK}/new_build" "${REPO}/results"

echo "=== [1/4] Ensuring vulkan-validationlayers is installed in WSL2 ==="
if [ ! -f /usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json ]; then
  sudo -n apt-get -qq update
  sudo -n apt-get -qq install -y vulkan-validationlayers
fi
ls -l /usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json

cat <<'EOF' > "${WORK}/vk_layer_settings.txt"
khronos_validation.validate_sync = true
khronos_validation.thread_safety = true
khronos_validation.validate_core = true
khronos_validation.report_flags = error,warn
khronos_validation.enable_message_limit = false
EOF

SOCK="${WORK}/autosr_val.sock"
MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx"
[ -f "${MODEL}" ] || MODEL="${REPO}/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx"

${HOME}/.venvs/autosr-rocm/bin/python "${REPO}/deployment/gfx_pipeline/autosr_dmabuf_daemon_py.py" \
  --sock "${SOCK}" \
  --model "${MODEL}" \
  > "${WORK}/daemon.log" 2>&1 &
DAEMON_PID=$!
trap 'kill ${DAEMON_PID} 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do [ -S "${SOCK}" ] && break; sleep 0.1; done

echo "=== [2/4] Building & Validating PRE-REFACTOR (HEAD 643a19a 3-slot) under VK_LAYER_KHRONOS_validation ==="
cd "${REPO}"
git show HEAD:deployment/gfx_pipeline/autosr_ipc.h > "${WORK}/old_src/autosr_ipc.h"
git show HEAD:deployment/vulkan_layer/vk_layer_linux_autosr.cpp > "${WORK}/old_src/vk_layer_linux_autosr.cpp"
# Minimal loader-dispatch-table shim ONLY so HEAD 3-slot runs past Frame 0 when VK_LAYER_KHRONOS_validation sits below it
${HOME}/.venvs/autosr-rocm/bin/python - <<'PYEOF'
from pathlib import Path
p = Path("/tmp/autosr_val_test/old_src/vk_layer_linux_autosr.cpp")
s = p.read_text()
s = s.replace(
    "PFN_vkGetDeviceProcAddr next_gdpa = nullptr;",
    "PFN_vkGetDeviceProcAddr next_gdpa = nullptr;\n    PFN_vkSetDeviceLoaderData set_ld = nullptr;"
)
s = s.replace(
    "dd.next_gdpa = next_gdpa;",
    """dd.next_gdpa = next_gdpa;
    for (auto* ci = reinterpret_cast<const VkLayerDeviceCreateInfo*>(pCreateInfo->pNext); ci; ci = reinterpret_cast<const VkLayerDeviceCreateInfo*>(ci->pNext)) {
        if (ci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ci->function == VK_LOADER_DATA_CALLBACK) { dd.set_ld = ci->u.pfnSetDeviceLoaderData; break; }
    }"""
)
s = s.replace(
    "if (dd.alloc_cmds(dd.device, &cbai, st->cmds_sync2.data()) != VK_SUCCESS) return false;",
    """if (dd.alloc_cmds(dd.device, &cbai, st->cmds_sync2.data()) != VK_SUCCESS) return false;
    if (dd.set_ld) { for (auto c : st->cmds) dd.set_ld(dd.device, c); for (auto c : st->cmds_sync2) dd.set_ld(dd.device, c); }"""
)
p.write_text(s)
PYEOF
git show HEAD:deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp > "${WORK}/old_src/shaders/cs_autosr_pre_s2d_u8.comp"
git show HEAD:deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp > "${WORK}/old_src/shaders/cs_autosr_composite_u8_d2s.comp"
glslangValidator -V "${WORK}/old_src/shaders/cs_autosr_pre_s2d_u8.comp" -o "${WORK}/old_src/shaders/cs_autosr_pre_s2d_u8.comp.spv" >/dev/null
glslangValidator -V "${WORK}/old_src/shaders/cs_autosr_composite_u8_d2s.comp" -o "${WORK}/old_src/shaders/cs_autosr_composite_u8_d2s.comp.spv" >/dev/null

g++ -O2 -std=c++17 -fPIC -shared -I"${WORK}/old_src" \
  "${WORK}/old_src/vk_layer_linux_autosr.cpp" \
  -Wl,-Bsymbolic -static-libstdc++ -static-libgcc -lpthread \
  -o "${WORK}/old_build/libVkLayer_linux_autosr.so"

g++ -O2 -std=c++17 "${REPO}/deployment/vulkan_layer/vk_swapchain_test_app.cpp" \
  -lvulkan -lX11 -o "${WORK}/vk_swapchain_test_app"

cat <<EOF > "${WORK}/old_build/VkLayer_linux_autosr.json"
{
  "file_format_version": "1.0.0",
  "layer": {
    "name": "VK_LAYER_LINUX_autosr",
    "type": "GLOBAL",
    "library_path": "${WORK}/old_build/libVkLayer_linux_autosr.so",
    "api_version": "1.3.275",
    "implementation_version": "1",
    "description": "Pre-refactor 3-slot layer"
  }
}
EOF

BEFORE_LOG="${REPO}/results/validation_before_refactor.log"
set +e
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
VK_ADD_LAYER_PATH="${WORK}/old_build" \
VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr:VK_LAYER_KHRONOS_validation \
VK_LAYER_SETTINGS_PATH="${WORK}/vk_layer_settings.txt" \
VK_LOADER_DEBUG=layer \
LINUX_AUTOSR_ENABLE=1 \
LINUX_AUTOSR_SOCK="${SOCK}" \
LINUX_AUTOSR_RENDER_RES=1280x720 \
LINUX_AUTOSR_SHADER_DIR="${WORK}/old_src/shaders" \
LINUX_AUTOSR_SYNC=0 \
timeout 60s xvfb-run -a -s "-screen 0 1920x1080x24" \
  stdbuf -o0 -e0 "${WORK}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 25 \
  > "${BEFORE_LOG}" 2>&1
set -e
echo "--- PRE-REFACTOR validation summary ---"
grep -E "Insert instance layer|VUID-|SYNC-HAZARD|THREADING|Validation Error" "${BEFORE_LOG}" | head -n 40 || true
echo "BEFORE error count: $(grep -cE 'VUID-|SYNC-HAZARD|Validation Error|THREADING' "${BEFORE_LOG}" || true)"

echo "=== [3/4] Building & Validating POST-REFACTOR (5-Slot + SLOT_RETIRING + Hybrid Motion Gate + RCAS) ==="
glslangValidator -V "${REPO}/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp" \
  -o "${REPO}/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv" >/dev/null
glslangValidator -V "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp" \
  -o "${REPO}/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv" >/dev/null

cmake -S "${REPO}/deployment/vulkan_layer" -B "${WORK}/new_build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "${WORK}/new_build" -j8 --target VkLayer_linux_autosr

cat <<EOF > "${WORK}/new_build/VkLayer_linux_autosr.json"
{
  "file_format_version": "1.0.0",
  "layer": {
    "name": "VK_LAYER_LINUX_autosr",
    "type": "GLOBAL",
    "library_path": "${WORK}/new_build/libVkLayer_linux_autosr.so",
    "api_version": "1.3.275",
    "implementation_version": "1",
    "description": "Post-refactor 5-slot RETIRING layer"
  }
}
EOF

AFTER_LOG="${REPO}/results/validation_after_refactor.log"
CFG="${WORK}/live.cfg"
printf "enabled=1\nres_gain=1.000\nsharpness=0.250\npacing_mode=auto\nshow_overlay=1\ncapture_id=0\n" > "${CFG}"

set +e
{
  echo "=== [3a] ASYNC_5SLOT_COHERENT (30 frames) under VK_LAYER_KHRONOS_validation (validate_sync=true, thread_safety=true) ==="
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  VK_ADD_LAYER_PATH="${WORK}/new_build" \
  VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr:VK_LAYER_KHRONOS_validation \
  VK_LAYER_SETTINGS_PATH="${WORK}/vk_layer_settings.txt" \
  VK_LOADER_DEBUG=layer \
  LINUX_AUTOSR_ENABLE=1 \
  LINUX_AUTOSR_SOCK="${SOCK}" \
  LINUX_AUTOSR_RENDER_RES=1280x720 \
  LINUX_AUTOSR_SHADER_DIR="${REPO}/deployment/gamescope/shaders" \
  LINUX_AUTOSR_LIVE_CFG="${CFG}" \
  LINUX_AUTOSR_SYNC=0 \
  timeout 60s xvfb-run -a -s "-screen 0 1920x1080x24" \
    stdbuf -o0 -e0 "${WORK}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 30 2>&1

  echo "=== [3b] SYNC_0DELAY (6 frames) under VK_LAYER_KHRONOS_validation ==="
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  VK_ADD_LAYER_PATH="${WORK}/new_build" \
  VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr:VK_LAYER_KHRONOS_validation \
  VK_LAYER_SETTINGS_PATH="${WORK}/vk_layer_settings.txt" \
  LINUX_AUTOSR_ENABLE=1 \
  LINUX_AUTOSR_SOCK="${SOCK}" \
  LINUX_AUTOSR_RENDER_RES=1280x720 \
  LINUX_AUTOSR_SHADER_DIR="${REPO}/deployment/gamescope/shaders" \
  LINUX_AUTOSR_LIVE_CFG="${CFG}" \
  LINUX_AUTOSR_SYNC=1 \
  timeout 60s xvfb-run -a -s "-screen 0 1920x1080x24" \
    stdbuf -o0 -e0 "${WORK}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 6 2>&1

  echo "=== [3c] ZERO-NPU BYPASS (enabled=0, 6 frames) under VK_LAYER_KHRONOS_validation ==="
  printf "enabled=0\nres_gain=1.000\nsharpness=0.250\npacing_mode=auto\nshow_overlay=1\ncapture_id=0\n" > "${CFG}"
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  VK_ADD_LAYER_PATH="${WORK}/new_build" \
  VK_INSTANCE_LAYERS=VK_LAYER_LINUX_autosr:VK_LAYER_KHRONOS_validation \
  VK_LAYER_SETTINGS_PATH="${WORK}/vk_layer_settings.txt" \
  LINUX_AUTOSR_ENABLE=1 \
  LINUX_AUTOSR_SOCK="${SOCK}" \
  LINUX_AUTOSR_RENDER_RES=1280x720 \
  LINUX_AUTOSR_SHADER_DIR="${REPO}/deployment/gamescope/shaders" \
  LINUX_AUTOSR_LIVE_CFG="${CFG}" \
  LINUX_AUTOSR_SYNC=0 \
  timeout 60s xvfb-run -a -s "-screen 0 1920x1080x24" \
    stdbuf -o0 -e0 "${WORK}/vk_swapchain_test_app" "${REPO}/deployment/test_frames/test_2d_rpg_720p_lr.ppm" 6 2>&1
} > "${AFTER_LOG}" 2>&1
set -e

echo "=== [4/4] POST-REFACTOR validation summary ==="
grep -E "Insert instance layer|VUID-|SYNC-HAZARD|THREADING|Validation Error" "${AFTER_LOG}" | head -n 40 || true
echo "AFTER error count: $(grep -cE 'VUID-|SYNC-HAZARD|Validation Error|THREADING' "${AFTER_LOG}" || true)"
