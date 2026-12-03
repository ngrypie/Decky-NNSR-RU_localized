#!/usr/bin/env bash
set -euo pipefail

HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

echo "=== [1/3] Syncing UINT8 shaders & unified engine to ROG Xbox Ally X ==="
rsync -az /mnt/d/Bazzite-NPU/deployment/gamescope/shaders/ "${HOST}:${REMOTE_ROOT}/repo/deployment/gamescope/shaders/"
rsync -az /mnt/d/Bazzite-NPU/deployment/gfx_pipeline/ "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"

echo "=== [2/3] Compiling shaders & building autosr_unified_live inside autosr-npu distrobox ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
distrobox enter autosr-npu -- bash -lc "
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:\${LD_LIBRARY_PATH:-}

SHADERS=${ROOT}/repo/deployment/gamescope/shaders
glslangValidator -V \${SHADERS}/cs_autosr_pre_s2d_u8.comp -o \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv
glslangValidator -V \${SHADERS}/cs_autosr_composite_u8_d2s.comp -o \${SHADERS}/cs_autosr_composite_u8_d2s.comp.spv
echo '[OK] Compiled UINT8 SPIR-V compute shaders'

BUILD=${ROOT}/build/gfx_pipeline
mkdir -p \${BUILD}
cmake -S ${ROOT}/repo/deployment/gfx_pipeline -B \${BUILD} -DCMAKE_BUILD_TYPE=Release
cmake --build \${BUILD} -j8 --target autosr_unified_live
echo '[OK] Built autosr_unified_live'

BIN=\${BUILD}/autosr_unified_live
MODELS=${ROOT}/repo/deployment/onnx/early_bringup
RES=${ROOT}/results
CACHE=${ROOT}/runtime/vaip_cache

echo '=== [3/3] Running LIVE Zero-Copy Radeon 890M + XDNA 2 E2E Benchmarks ==='
\${BIN} \
  --model \${MODELS}/early_s2d_nano_540p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s.comp.spv \
  --src-w 960 --src-h 540 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 4 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_early_s2d_nano_540p_u8io.json

\${BIN} \
  --model \${MODELS}/early_s2d_nano_720p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s.comp.spv \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_early_s2d_nano_720p_u8io.json

\${BIN} \
  --model \${MODELS}/early_s2d_balanced_720p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s.comp.spv \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_early_s2d_balanced_720p_u8io.json
"
REMOTE_EOF
