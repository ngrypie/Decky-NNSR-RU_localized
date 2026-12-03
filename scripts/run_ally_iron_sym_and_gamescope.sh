#!/usr/bin/env bash
set -euo pipefail

HOST="user@bazzite-handheld"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -u
ROOT="${HOME}/Linux-Auto-SR"

echo "=== [1/2] Inspecting ELF kernel symbols & running IRON kernel on XDNA 2 ==="
distrobox enter autosr-npu -- bash -lc '
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
ELF=${HOME}/Linux-Auto-SR/repo/deployment/compile_xdna2/artifacts/autosr_stage_npu2.elf
readelf -s "$ELF" 2>/dev/null | head -n 40 || true
readelf -S "$ELF" 2>/dev/null | head -n 30 || true
python3 -c "
import pyxrt
dev = pyxrt.device(0)
elf = pyxrt.elf(\"$ELF\")
print(\"elf methods:\", [m for m in dir(elf) if not m.startswith(\"_\")])
ctx = pyxrt.hw_context(dev, elf)
for name in [\"MLIR_AIE:sequence\", \"MLIR_AIE:main\", \"main:sequence\", \"aie_runtime\", \"npu_sequence\", \"autosr_stage_npu2\", \"\"]:
    try:
        k = pyxrt.ext.kernel(ctx, name)
        print(\"SUCCESS kernel name:\", repr(name))
        break
    except Exception as e:
        print(\"try\", repr(name), \"->\", e)
"
' </dev/null

echo ""
echo "=== [2/2] Live Host Bazzite Gamescope Headless + VK_LAYER_LINUX_autosr Verification ==="
{
  echo "--- Host ldd check on libVkLayer_linux_autosr.so ---"
  ldd "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so" 2>&1 || true
  echo "--- Available host Vulkan tools ---"
  which gamescope vkcube vulkaninfo vkcube-wayland 2>&1 || true
  echo "--- Direct host vulkaninfo with autosr-launch ---"
  "${ROOT}/bin/autosr-launch" vulkaninfo --summary 2>&1 | grep -E "VK_LAYER_LINUX_autosr|deviceName|driverInfo|apiVersion|GPU0" || true
  echo "--- Live Gamescope Headless 720p -> 1080p + autosr-launch ---"
  if command -v vkcube >/dev/null 2>&1; then
    timeout -s INT 4s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- "${ROOT}/bin/autosr-launch" vkcube --c 60 2>&1 || true
  else
    timeout -s INT 5s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- "${ROOT}/bin/autosr-launch" vulkaninfo --summary 2>&1 | tail -n 35 || true
  fi
} | tee "${ROOT}/results/gamescope_vklayer_live.log"
REMOTE_EOF
