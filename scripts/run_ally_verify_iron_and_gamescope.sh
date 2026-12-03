#!/usr/bin/env bash
set -euo pipefail

HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

rsync -az /mnt/d/Bazzite-NPU/deployment/compile_xdna2/run_iron_on_npu.py "${HOST}:${REMOTE_ROOT}/repo/deployment/compile_xdna2/"
rsync -az /mnt/d/Bazzite-NPU/deployment/bazzite/autosr-launch.sh "${HOST}:${REMOTE_ROOT}/bin/autosr-launch"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
chmod +x "${ROOT}/bin/autosr-launch"

echo "=== [1/2] Running Bit-Exact MLIR-AIE 1.4.5 IRON Kernel on Physical XDNA 2 Silicon ==="
distrobox enter autosr-npu -- bash -lc '
set -e
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
python3 ${HOME}/Linux-Auto-SR/repo/deployment/compile_xdna2/run_iron_on_npu.py \
  --artifacts-dir ${HOME}/Linux-Auto-SR/repo/deployment/compile_xdna2/artifacts \
  --n-tiles 8 --iters 500 \
  --out-json ${HOME}/Linux-Auto-SR/results/iron_npu2_hw_bench.json
' </dev/null || echo "[WARN] IRON run exited non-zero"

echo ""
echo "=== [2/2] Running LIVE Host Bazzite Gamescope 720p->1080p + VK_LAYER_LINUX_autosr + vkcube ==="
timeout -s INT 6s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- \
  "${ROOT}/bin/autosr-launch" vkcube --c 90 2>&1 | tee "${ROOT}/results/gamescope_vklayer_live.log" | grep -E "VK_LAYER_LINUX_autosr|Gamescope WSI|Selected GPU|swapchain|Primary child" || true
REMOTE_EOF
