#!/usr/bin/env bash
set -euo pipefail

HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

echo "=== [1/3] Syncing shaders & unified engine to ROG Xbox Ally X ==="
rsync -az /mnt/d/Bazzite-NPU/deployment/gamescope/shaders/ "${HOST}:${REMOTE_ROOT}/repo/deployment/gamescope/shaders/"
rsync -az /mnt/d/Bazzite-NPU/deployment/gfx_pipeline/ "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"

echo "=== [2/3] Building & Benchmarking Coalesced Tile-Per-LR-Cell Composite Shader on Radeon 890M + XDNA 2 ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
distrobox enter autosr-npu -- bash -lc "
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:\${LD_LIBRARY_PATH:-}

SHADERS=${ROOT}/repo/deployment/gamescope/shaders
glslangValidator -V \${SHADERS}/cs_autosr_composite_u8_d2s_opt.comp -o \${SHADERS}/cs_autosr_composite_u8_d2s_opt.comp.spv

BUILD=${ROOT}/build/gfx_pipeline
cmake --build \${BUILD} -j8 --target autosr_unified_live
BIN=\${BUILD}/autosr_unified_live
MODELS=${ROOT}/repo/deployment/onnx/early_bringup
RES=${ROOT}/results
CACHE=${ROOT}/runtime/vaip_cache

\${BIN} \
  --model \${MODELS}/early_s2d_nano_540p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s_opt.comp.spv --comp-lr-dispatch \
  --src-w 960 --src-h 540 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 4 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_opt_early_s2d_nano_540p_u8io.json

\${BIN} \
  --model \${MODELS}/early_s2d_nano_720p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s_opt.comp.spv --comp-lr-dispatch \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_opt_early_s2d_nano_720p_u8io.json

\${BIN} \
  --model \${MODELS}/early_s2d_balanced_720p_pureconv_xint8_u8io.onnx \
  --pre-spv \${SHADERS}/cs_autosr_pre_s2d_u8.comp.spv \
  --comp-spv \${SHADERS}/cs_autosr_composite_u8_d2s_opt.comp.spv --comp-lr-dispatch \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 \
  --in-inv-scale 128.0 --in-zp 128.0 --out-scale 0.0078125 --out-zp 128.0 \
  --warmup 15 --iters 150 --cache-dir \${CACHE} \
  --out-json \${RES}/unified_e2e_opt_early_s2d_balanced_720p_u8io.json

echo '=== Inspecting pyxrt & xclbinutil for IRON NPU execution ==='
python3 -c 'import pyxrt; print(\"pyxrt:\", [a for a in dir(pyxrt) if not a.startswith(\"_\")]); print(\"ext:\", dir(pyxrt.ext) if hasattr(pyxrt, \"ext\") else \"none\")'
ls -la /opt/xilinx/xrt/bin/ | head -n 20
"

echo "=== [3/3] Testing Host Bazzite Gamescope Headless + VK_LAYER_LINUX_autosr ==="
{
  echo "--- Host ldd check on libVkLayer_linux_autosr.so ---"
  ldd ${HOME}/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so || true
  echo "--- Checking available host Vulkan clients ---"
  which gamescope vkcube vulkaninfo vkcube-wayland 2>&1 || true
  echo "--- Running gamescope --backend headless with autosr-launch ---"
  if command -v vkcube >/dev/null 2>&1; then
    timeout -s INT 4s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- ${HOME}/Linux-Auto-SR/bin/autosr-launch vkcube --c 60 2>&1 || true
  elif command -v vulkaninfo >/dev/null 2>&1; then
    timeout -s INT 4s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- ${HOME}/Linux-Auto-SR/bin/autosr-launch vulkaninfo --summary 2>&1 || true
  else
    timeout -s INT 4s gamescope --backend headless -w 1280 -h 720 -W 1920 -H 1080 -- ${HOME}/Linux-Auto-SR/bin/autosr-launch bash -lc "env | grep -E 'VK_|WAYLAND|DISPLAY|LINUX_AUTOSR'" 2>&1 || true
  fi
} | tee ${HOME}/Linux-Auto-SR/results/gamescope_vklayer_live.log
REMOTE_EOF
