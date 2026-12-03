#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/d/Bazzite-NPU"
NPU_PY="${HOME}/.venvs/autosr-npu/bin/python3"
export PYTHONPATH="${REPO}"
cd "${REPO}"

echo "=== [1/3] Exporting NCHW FP32 PureConv + Golden Vectors (s2d_xax60_rgb_720p) ==="
"${NPU_PY}" deployment/export_onnx.py \
  --ckpts "${REPO}/checkpoints/s2d_xax60_rgb_720p_qat/best.pt" \
  --out-onnx-dir "${REPO}/deployment/onnx" \
  --test-vec-dir "${REPO}/deployment/test_vectors"

echo "=== [2/3] Quark XINT8 Quantization (64 diverse frames, --no-cle) ==="
"${NPU_PY}" deployment/quantize_npu.py \
  --fp32-onnx "${REPO}/deployment/onnx/pureconv/s2d_xax60_rgb_720p_pureconv_fp32.onnx" \
  --out-onnx "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8.onnx" \
  --scale 720p \
  --calib-manifest "${REPO}/datasets/manifests_v2/calib_720p_diverse.json" \
  --golden-npz "${REPO}/deployment/test_vectors/s2d_xax60_rgb_720p_golden.npz" \
  --preset XINT8 \
  --no-cle \
  --out-json "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8.json"

echo "=== [3/3] Stripping Outer QDQ -> Native NHWC u8io ONNX ==="
"${NPU_PY}" deployment/strip_io_qdq.py "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8.onnx"
ls -lh "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx" \
  "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.io_quant.json"
cat "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.io_quant.json"
