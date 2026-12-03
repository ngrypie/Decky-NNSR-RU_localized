#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/mnt/d/Bazzite-NPU
PY_ROCM=${HOME}/.venvs/autosr-rocm/bin/python
PY_NPU=${HOME}/.venvs/autosr-npu/bin/python
CKPT_DIR=/mnt/d/Bazzite-NPU/checkpoints
ONNX_DIR=/mnt/d/Bazzite-NPU/deployment/onnx
HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

echo "=== [STAGE 1/5] Workstation 12-Model + 5-Baseline Full Evaluation & Training Curves ==="
${PY_ROCM} -m benchmarks.evaluate --scales 720p 540p 900p --max-samples 24
${PY_ROCM} /mnt/d/Bazzite-NPU/scripts/plot_training_curves.py

echo "=== [STAGE 2/5] Exporting All 9 Deployment Models to FP32 ONNX (D2S + PureConv) ==="
${PY_ROCM} /mnt/d/Bazzite-NPU/deployment/export_onnx.py --ckpts \
  ${CKPT_DIR}/s2d_nano_rgb_540p/best.pt \
  ${CKPT_DIR}/s2d_balanced_rgb_540p/best.pt \
  ${CKPT_DIR}/s2d_nano_y_720p/best.pt \
  ${CKPT_DIR}/s2d_nano_rgb_720p/best.pt \
  ${CKPT_DIR}/s2d_balanced_rgb_720p/best.pt \
  ${CKPT_DIR}/s2d_pro_rgb_720p/best.pt \
  ${CKPT_DIR}/repgamesr_flat_y_720p/best.pt \
  ${CKPT_DIR}/s2d_balanced_direct_900p/best.pt \
  ${CKPT_DIR}/s2d_balanced_hybrid_900p/best.pt

echo "=== [STAGE 3/5] AMD Quark XINT8 Quantization & Native UINT8 u8io Stripping (540p & 900p) ==="
for pair in \
  "s2d_nano_rgb_540p:540p" \
  "s2d_balanced_rgb_540p:540p" \
  "s2d_balanced_direct_900p:900p" \
  "s2d_balanced_hybrid_900p:900p"
do
  run="${pair%%:*}"
  sc="${pair##*:}"
  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
    --fp32-onnx ${ONNX_DIR}/${run}_npucore_fp32.onnx \
    --out-onnx  ${ONNX_DIR}/${run}_npucore_xint8.onnx \
    --scale ${sc} --n-calib 24 \
    --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/${run}_golden.npz \
    --out-json /mnt/d/Bazzite-NPU/results/quant_${run}_npucore.json

  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
    --fp32-onnx ${ONNX_DIR}/pureconv/${run}_pureconv_fp32.onnx \
    --out-onnx  ${ONNX_DIR}/pureconv/${run}_pureconv_xint8.onnx \
    --scale ${sc} --n-calib 24 \
    --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/${run}_golden.npz \
    --out-json /mnt/d/Bazzite-NPU/results/quant_${run}_pureconv.json

  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/strip_io_qdq.py \
    ${ONNX_DIR}/pureconv/${run}_pureconv_xint8.onnx
done

mv -f ${ONNX_DIR}/pureconv/*_u8io.onnx ${ONNX_DIR}/npu_u8io/
mv -f ${ONNX_DIR}/pureconv/*_u8io*.io_quant.json ${ONNX_DIR}/npu_u8io/

echo "=== [STAGE 3b/5] Full Held-Out FP32 vs XINT8 ONNX Evaluation & Operator Compatibility Report ==="
${PY_ROCM} /mnt/d/Bazzite-NPU/benchmarks/eval_onnx_xint8.py --max-samples 12
${PY_ROCM} /mnt/d/Bazzite-NPU/deployment/operator_report.py

echo "=== [STAGE 4/5] Deploying 540p & 900p u8io Models & Running LIVE ROG Xbox Ally X Verification ==="
rsync -az ${ONNX_DIR}/npu_u8io/ "${HOST}:${REMOTE_ROOT}/repo/deployment/onnx/npu_u8io/"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:${LD_LIBRARY_PATH:-}

python3 - <<PYEOF
import json, subprocess
from pathlib import Path

root = Path("${HOME}/Linux-Auto-SR")
u8dir = root / "repo/deployment/onnx/npu_u8io"
shaders = root / "repo/deployment/gamescope/shaders"
frames = root / "repo/deployment/test_frames"
res = root / "results"
bin_uni = str(root / "build/gfx_pipeline/autosr_unified_live")
bin_ort = str(root / "build/gfx_pipeline/npu_ort_engine")

# 1. Unified Zero-Copy Vulkan + XDNA 2 E2E for 540p Nano, 540p Balanced, and 900p Direct!
runs = [
    ("s2d_nano_rgb_540p", "540p", 960, 540, 2, 4, 0),
    ("s2d_balanced_rgb_540p", "540p", 960, 540, 2, 4, 0),
    ("s2d_balanced_direct_900p", "900p", 1600, 900, 5, 6, 0),
]

for name, sc, sw, sh, rd, ru, luma in runs:
    model = u8dir / f"{name}_pureconv_xint8_u8io.onnx"
    qmeta = json.loads((u8dir / f"{name}_pureconv_xint8_u8io.io_quant.json").read_text())
    inv_s = qmeta["input_quant"]["inv_scale"]
    in_zp = qmeta["input_quant"]["zero_point"]
    out_s = qmeta["output_quant"]["scale"]
    out_zp = qmeta["output_quant"]["zero_point"]

    # Benchmark + render 3D UE5 frame
    subprocess.run([
        bin_uni, "--model", str(model),
        "--pre-spv", str(shaders / "cs_autosr_pre_s2d_u8.comp.spv"),
        "--comp-spv", str(shaders / "cs_autosr_composite_u8_d2s.comp.spv"),
        "--src-w", str(sw), "--src-h", str(sh), "--dst-w", "1920", "--dst-h", "1080",
        "--r-down", str(rd), "--r-up", str(ru), "--luma-only", str(luma),
        "--in-inv-scale", str(inv_s), "--in-zp", str(in_zp),
        "--out-scale", str(out_s), "--out-zp", str(out_zp),
        "--in-ppm", str(frames / f"test_3d_game_{sc}_lr.ppm"),
        "--out-ppm", str(res / "hw_renders" / f"allyx_{name}_3d_1080p.ppm"),
        "--warmup", "15", "--iters", "150",
        "--cache-dir", str(root / "runtime/vaip_cache"),
        "--out-json", str(res / f"unified_e2e_trained_{name}.json"),
    ], check=True)

    # Render 2D Pixel-Art RPG frame
    subprocess.run([
        bin_uni, "--model", str(model),
        "--pre-spv", str(shaders / "cs_autosr_pre_s2d_u8.comp.spv"),
        "--comp-spv", str(shaders / "cs_autosr_composite_u8_d2s.comp.spv"),
        "--src-w", str(sw), "--src-h", str(sh), "--dst-w", "1920", "--dst-h", "1080",
        "--r-down", str(rd), "--r-up", str(ru), "--luma-only", str(luma),
        "--in-inv-scale", str(inv_s), "--in-zp", str(in_zp),
        "--out-scale", str(out_s), "--out-zp", str(out_zp),
        "--in-ppm", str(frames / f"test_2d_rpg_{sc}_lr.ppm"),
        "--out-ppm", str(res / "hw_renders" / f"allyx_{name}_2d_1080p.ppm"),
        "--warmup", "3", "--iters", "5",
        "--cache-dir", str(root / "runtime/vaip_cache"),
        "--out-json", str(res / f"unified_render2d_{name}.json"),
    ], check=True)

# 2. Standalone XDNA 2 NPU benchmark for 900p Hybrid (outputs 1600x900 before final Vulkan Lanczos)
subprocess.run([
    bin_ort, "bench",
    str(u8dir / "s2d_balanced_hybrid_900p_pureconv_xint8_u8io.onnx"),
    str(root / "runtime/vaip_cache"),
    str(res / "npu_bench_trained_s2d_balanced_hybrid_900p_u8io.json"),
    "150",
], check=True)
PYEOF
' </dev/null

echo "--- Verifying clean Bazzite ${HOME} directory hygiene ---"
ls -la ${HOME}
REMOTE_EOF

echo "=== [STAGE 5/5] Pulling All Ally X Hardware Results, Scoring Renders, Visual Grids & Pareto Plot ==="
rsync -az "${HOST}:${REMOTE_ROOT}/results/" /mnt/d/Bazzite-NPU/results/ally_x_hardware/
${PY_ROCM} /mnt/d/Bazzite-NPU/scripts/verify_ally_hw_renders.py
${PY_ROCM} /mnt/d/Bazzite-NPU/benchmarks/generate_visuals.py
${PY_ROCM} /mnt/d/Bazzite-NPU/scripts/plot_ally_x_pareto.py
echo "[ALL 5 STAGES COMPLETE!]"
