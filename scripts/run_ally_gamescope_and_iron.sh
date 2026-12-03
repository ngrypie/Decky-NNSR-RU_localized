#!/usr/bin/env bash
set -euo pipefail

HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

rsync -az /mnt/d/Bazzite-NPU/deployment/compile_xdna2/run_iron_on_npu.py "${HOST}:${REMOTE_ROOT}/repo/deployment/compile_xdna2/"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -u
ROOT="${HOME}/Linux-Auto-SR"

echo "=== [1/2] Executing MLIR-AIE 1.4.5 IRON Full-ELF Kernel on Physical XDNA 2 NPU (/dev/accel/accel0) ==="
distrobox enter autosr-npu -- bash -lc '
set -e
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
python3 -c "import numpy" 2>/dev/null || (sudo apt-get -qq update && sudo apt-get -qq install -y python3-numpy)
python3 ${HOME}/Linux-Auto-SR/repo/deployment/compile_xdna2/run_iron_on_npu.py \
  --artifacts-dir ${HOME}/Linux-Auto-SR/repo/deployment/compile_xdna2/artifacts \
  --n-tiles 8 --iters 500 \
  --out-json ${HOME}/Linux-Auto-SR/results/iron_npu2_hw_bench.json
' || echo "[WARN] IRON ELF run exited non-zero (see above)"

echo ""
echo "=== [2/2] Live Host Bazzite Gamescope Headless + VK_LAYER_LINUX_autosr Verification ==="
{
  echo "--- Host ldd check on libVkLayer_linux_autosr.so ---"
  ldd "${ROOT}/vulkan_layer/libVkLayer_linux_autosr.so" 2>&1 || true
  echo "--- Available host Vulkan tools ---"
  which gamescope vkcube vulkaninfo vkcube-wayland 2>&1 || true
  echo "--- Direct host vulkaninfo with autosr-launch (verifying VK_LAYER_LINUX_autosr loads on Bazzite host!) ---"
  "${ROOT}/bin/autosr-launch" vulkaninfo --summary 2>&1 | grep -E "VK_LAYER_LINUX_autosr|deviceName|driverInfo|apiVersion|GPU0" || true
  echo "--- Live Gamescope Headless 720p -> 1080p + autosr-launch ---"
  if command -v vkcube >/dev/null 2>&1; then
    timeout -s INT 4s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- "${ROOT}/bin/autosr-launch" vkcube --c 60 2>&1 || true
  else
    timeout -s INT 5s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- "${ROOT}/bin/autosr-launch" vulkaninfo --summary 2>&1 | tail -n 35 || true
  fi
} | tee "${ROOT}/results/gamescope_vklayer_live.log"
REMOTE_EOF
