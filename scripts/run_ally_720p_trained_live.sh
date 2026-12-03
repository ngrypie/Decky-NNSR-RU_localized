#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/mnt/d/Bazzite-NPU
PY_NPU=${HOME}/.venvs/autosr-npu/bin/python
ONNX_DIR=/mnt/d/Bazzite-NPU/deployment/onnx
HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

echo "=== [1/4] Summary of Quark XINT8 quantization accuracy (720p trained models) ==="
for f in /mnt/d/Bazzite-NPU/results/quant_*_720p_pureconv.json; do
  echo "--- $(basename "$f") ---"
  cat "$f"
done

echo "=== [2/4] Stripping outer Q/DQ -> deployment/onnx/npu_u8io/ ==="
mkdir -p ${ONNX_DIR}/npu_u8io
${PY_NPU} /mnt/d/Bazzite-NPU/deployment/strip_io_qdq.py \
  ${ONNX_DIR}/pureconv/s2d_nano_y_720p_pureconv_xint8.onnx \
  ${ONNX_DIR}/pureconv/s2d_nano_rgb_720p_pureconv_xint8.onnx \
  ${ONNX_DIR}/pureconv/s2d_balanced_rgb_720p_pureconv_xint8.onnx \
  ${ONNX_DIR}/pureconv/repgamesr_flat_y_720p_pureconv_xint8.onnx

mv -f ${ONNX_DIR}/pureconv/*_u8io.onnx ${ONNX_DIR}/npu_u8io/
mv -f ${ONNX_DIR}/pureconv/*_u8io*.io_quant.json ${ONNX_DIR}/npu_u8io/

echo "=== [3/4] Syncing trained 720p u8io models, unified engine & real game PPMs to ROG Xbox Ally X ==="
rm -f ${ONNX_DIR}/npu_u8io/test_noclip_u8io.onnx
rsync -az --delete ${ONNX_DIR}/npu_u8io/ "${HOST}:${REMOTE_ROOT}/repo/deployment/onnx/npu_u8io/"
rsync -az /mnt/d/Bazzite-NPU/deployment/gfx_pipeline/autosr_unified_live.cpp "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"
rsync -az /mnt/d/Bazzite-NPU/deployment/test_frames/ "${HOST}:${REMOTE_ROOT}/repo/deployment/test_frames/"

echo "=== [4/4] Running LIVE ROG Xbox Ally X Benchmarks + Real 1080p Hardware Rendering ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
rm -rf "${ROOT}/runtime/vaip_cache"/*
distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:${LD_LIBRARY_PATH:-}

ROOT=${HOME}/Linux-Auto-SR
cmake --build ${ROOT}/build/gfx_pipeline -j8 --target autosr_unified_live
U8DIR=${ROOT}/repo/deployment/onnx/npu_u8io
SHADERS=${ROOT}/repo/deployment/gamescope/shaders
FRAMES=${ROOT}/repo/deployment/test_frames
BIN_UNI=${ROOT}/build/gfx_pipeline/autosr_unified_live
BIN_ORT=${ROOT}/build/gfx_pipeline/npu_ort_engine
RES=${ROOT}/results
CACHE=${ROOT}/runtime/vaip_cache
mkdir -p ${RES}/hw_renders

# 1. Flat-720p RepGameSR SRAM-spill vs S2D-AutoSR SRAM-fit silicon NPU showdown!
echo ">>> [SILICON SHOWDOWN] repgamesr_flat_y_720p (1280x720 flat activations!) <<<"
${BIN_ORT} bench \
  ${U8DIR}/repgamesr_flat_y_720p_pureconv_xint8_u8io.onnx \
  ${CACHE} ${RES}/npu_bench_trained_repgamesr_flat_y_720p_u8io.json 100

# 2. Full Zero-Copy Vulkan + XDNA 2 E2E Benchmark + Real 1920x1080 Hardware Renders!
python3 - <<PYEOF
import json, subprocess
from pathlib import Path

root = Path("${HOME}/Linux-Auto-SR")
u8dir = root / "repo/deployment/onnx/npu_u8io"
shaders = root / "repo/deployment/gamescope/shaders"
frames = root / "repo/deployment/test_frames"
res = root / "results"
bin_uni = str(root / "build/gfx_pipeline/autosr_unified_live")

runs = [
    ("s2d_nano_y_720p", 1280, 720, 2, 3, 1),
    ("s2d_nano_rgb_720p", 1280, 720, 2, 3, 0),
    ("s2d_balanced_rgb_720p", 1280, 720, 2, 3, 0),
]

for name, sw, sh, rd, ru, luma in runs:
    model = u8dir / f"{name}_pureconv_xint8_u8io.onnx"
    qjson = u8dir / f"{name}_pureconv_xint8_u8io.io_quant.json"
    if not qjson.exists():
        qjson = u8dir / f"{name}_pureconv_xint8_u8io.onnx.io_quant.json"
    qmeta = json.loads(qjson.read_text())
    inv_s = qmeta["input_quant"]["inv_scale"]
    in_zp = qmeta["input_quant"]["zero_point"]
    out_s = qmeta["output_quant"]["scale"]
    out_zp = qmeta["output_quant"]["zero_point"]

    # Benchmark + render 3D UE5 test frame on physical Radeon 890M + XDNA 2!
    cmd = [
        bin_uni,
        "--model", str(model),
        "--pre-spv", str(shaders / "cs_autosr_pre_s2d_u8.comp.spv"),
        "--comp-spv", str(shaders / "cs_autosr_composite_u8_d2s.comp.spv"),
        "--src-w", str(sw), "--src-h", str(sh), "--dst-w", "1920", "--dst-h", "1080",
        "--r-down", str(rd), "--r-up", str(ru), "--luma-only", str(luma),
        "--in-inv-scale", str(inv_s), "--in-zp", str(in_zp),
        "--out-scale", str(out_s), "--out-zp", str(out_zp),
        "--in-ppm", str(frames / "test_3d_game_720p_lr.ppm"),
        "--out-ppm", str(res / "hw_renders" / f"allyx_{name}_3d_1080p.ppm"),
        "--warmup", "15", "--iters", "150",
        "--cache-dir", str(root / "runtime/vaip_cache"),
        "--out-json", str(res / f"unified_e2e_trained_{name}.json"),
    ]
    subprocess.run(cmd, check=True)

    # Also render 2D Pixel-Art RPG test frame on physical Radeon 890M + XDNA 2!
    cmd2 = [
        bin_uni,
        "--model", str(model),
        "--pre-spv", str(shaders / "cs_autosr_pre_s2d_u8.comp.spv"),
        "--comp-spv", str(shaders / "cs_autosr_composite_u8_d2s.comp.spv"),
        "--src-w", str(sw), "--src-h", str(sh), "--dst-w", "1920", "--dst-h", "1080",
        "--r-down", str(rd), "--r-up", str(ru), "--luma-only", str(luma),
        "--in-inv-scale", str(inv_s), "--in-zp", str(in_zp),
        "--out-scale", str(out_s), "--out-zp", str(out_zp),
        "--in-ppm", str(frames / "test_2d_rpg_720p_lr.ppm"),
        "--out-ppm", str(res / "hw_renders" / f"allyx_{name}_2d_1080p.ppm"),
        "--warmup", "3", "--iters", "5",
        "--cache-dir", str(root / "runtime/vaip_cache"),
        "--out-json", str(res / f"unified_render2d_{name}.json"),
    ]
    subprocess.run(cmd2, check=True)
PYEOF
' </dev/null
REMOTE_EOF
