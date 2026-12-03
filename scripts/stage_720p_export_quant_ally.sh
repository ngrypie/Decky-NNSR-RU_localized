#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/mnt/d/Bazzite-NPU
PY_ROCM=${HOME}/.venvs/autosr-rocm/bin/python
PY_NPU=${HOME}/.venvs/autosr-npu/bin/python
CKPT_DIR=/mnt/d/Bazzite-NPU/checkpoints
ONNX_DIR=/mnt/d/Bazzite-NPU/deployment/onnx

echo "=== [1/4] Copying iron_npu2_hw_bench.json to Ally X & generating real test PPMs ==="
scp -q /mnt/d/Bazzite-NPU/results/ally_x_hardware/iron_npu2_hw_bench.json user@bazzite-handheld:${HOME}/Linux-Auto-SR/results/
${PY_ROCM} /mnt/d/Bazzite-NPU/scripts/export_test_ppms.py

echo "=== [2/4] Exporting completed 720p trained checkpoints to FP32 ONNX (D2S + PureConv) ==="
${PY_ROCM} /mnt/d/Bazzite-NPU/deployment/export_onnx.py --ckpts \
  ${CKPT_DIR}/s2d_nano_y_720p/best.pt \
  ${CKPT_DIR}/s2d_nano_rgb_720p/best.pt \
  ${CKPT_DIR}/s2d_balanced_rgb_720p/best.pt \
  ${CKPT_DIR}/repgamesr_flat_y_720p/best.pt

echo "=== [3/4] Quantizing 720p trained models via AMD Quark 0.13 XINT8 (n_calib=32) ==="
for run in s2d_nano_y_720p s2d_nano_rgb_720p s2d_balanced_rgb_720p; do
  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
    --fp32-onnx ${ONNX_DIR}/${run}_npucore_fp32.onnx \
    --out-onnx  ${ONNX_DIR}/${run}_npucore_xint8.onnx \
    --scale 720p --n-calib 32 \
    --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/${run}_golden.npz \
    --out-json /mnt/d/Bazzite-NPU/results/quant_${run}_npucore.json

  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
    --fp32-onnx ${ONNX_DIR}/pureconv/${run}_pureconv_fp32.onnx \
    --out-onnx  ${ONNX_DIR}/pureconv/${run}_pureconv_xint8.onnx \
    --scale 720p --n-calib 32 \
    --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/${run}_golden.npz \
    --out-json /mnt/d/Bazzite-NPU/results/quant_${run}_pureconv.json
done

${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
  --fp32-onnx ${ONNX_DIR}/pureconv/repgamesr_flat_y_720p_pureconv_fp32.onnx \
  --out-onnx  ${ONNX_DIR}/pureconv/repgamesr_flat_y_720p_pureconv_xint8.onnx \
  --scale 720p --n-calib 32 \
  --out-json /mnt/d/Bazzite-NPU/results/quant_repgamesr_flat_y_720p_pureconv.json

echo "=== [4/4] Stripping outer Q/DQ nodes -> native UINT8 u8io NPU deployment graphs ==="
mkdir -p ${ONNX_DIR}/npu_u8io
for run in s2d_nano_y_720p s2d_nano_rgb_720p s2d_balanced_rgb_720p repgamesr_flat_y_720p; do
  ${PY_NPU} /mnt/d/Bazzite-NPU/deployment/strip_io_qdq.py \
    ${ONNX_DIR}/pureconv/${run}_pureconv_xint8.onnx \
    ${ONNX_DIR}/npu_u8io/${run}_pureconv_xint8_u8io.onnx
done
echo "[ALL DONE] Early 720p export + Quark XINT8 + u8io complete!"
