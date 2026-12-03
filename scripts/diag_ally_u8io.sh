#!/usr/bin/env bash
set -euo pipefail
HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"
rsync -az /mnt/d/Bazzite-NPU/deployment/gfx_pipeline/autosr_unified_live.cpp "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:${LD_LIBRARY_PATH:-}
ROOT=${HOME}/Linux-Auto-SR
cmake --build ${ROOT}/build/gfx_pipeline -j8 --target autosr_unified_live
${ROOT}/build/gfx_pipeline/autosr_unified_live \
  --model ${ROOT}/repo/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx \
  --pre-spv ${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv ${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 --luma-only 0 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.00390625 --out-zp 128.0 \
  --in-ppm ${ROOT}/repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm \
  --warmup 2 --iters 3 --out-json /tmp/diag.json
' </dev/null
REMOTE_EOF
