#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPU_PY="${AUTOSR_NPU_PY:-${HOME}/.venvs/autosr-npu/bin/python3}"
export PYTHONPATH="${REPO}"
cd "${REPO}"

for MODEL_BASE in s2d_nano_c64b2_rgb_720p s2d_nano_c32b4_rgb_720p; do
  echo "=== [1/3] Exporting NCHW FP32 PureConv + Golden Vectors (${MODEL_BASE}) ==="
  "${NPU_PY}" deployment/export_onnx.py \
    --ckpts "${REPO}/checkpoints/${MODEL_BASE}_qat/best.pt" \
    --out-onnx-dir "${REPO}/deployment/onnx" \
    --test-vec-dir "${REPO}/deployment/test_vectors"

  echo "=== [2/3] Quark XINT8 Quantization (${MODEL_BASE}, 64 diverse frames, --no-cle) ==="
  "${NPU_PY}" deployment/quantize_npu.py \
    --fp32-onnx "${REPO}/deployment/onnx/pureconv/${MODEL_BASE}_pureconv_fp32.onnx" \
    --out-onnx "${REPO}/deployment/onnx/npu_u8io/${MODEL_BASE}_pureconv_xint8.onnx" \
    --scale 720p \
    --calib-manifest "${REPO}/datasets/manifests_v2/calib_720p_diverse.json" \
    --golden-npz "${REPO}/deployment/test_vectors/${MODEL_BASE}_golden.npz" \
    --preset XINT8 \
    --no-cle \
    --out-json "${REPO}/deployment/onnx/npu_u8io/${MODEL_BASE}_pureconv_xint8.json"

  echo "=== [3/3] Stripping Outer QDQ -> Native NHWC u8io ONNX (${MODEL_BASE}) ==="
  "${NPU_PY}" deployment/strip_io_qdq.py "${REPO}/deployment/onnx/npu_u8io/${MODEL_BASE}_pureconv_xint8.onnx"
  ls -lh "${REPO}/deployment/onnx/npu_u8io/${MODEL_BASE}_pureconv_xint8_u8io.onnx" \
    "${REPO}/deployment/onnx/npu_u8io/${MODEL_BASE}_pureconv_xint8_u8io.io_quant.json"
done
