#!/usr/bin/env bash
# Train multi-engine 720p -> 1080p v2 Super-Teacher (rfdn_pro 1.02M), distill v2 Balanced (183K) & Nano (67K)
# students on 56,000 diverse multi-engine patches (No-AA + TAA + CAS + HUD + LSDIR + 2D),
# export pure-conv ONNX, calibrate AMD Quark XINT8 on 64 diverse 3D frames (92.2% 3D), and strip u8io!
set -euo pipefail

REPO="/mnt/d/Bazzite-NPU"
CACHE_V2="${HOME}/.cache/autosr_fastcache_v2"
CALIB_MANIFEST="${REPO}/datasets/manifests_v2/calib_720p_diverse.json"

source "${REPO}/env/activate_rocm.sh"
export PYTHONPATH="${REPO}"
cd "${REPO}"

echo "=== [1/5] Warm-starting 1.02M Super-Teacher rfdn_pro_720p_v2 (8,000 steps on 56K diverse multi-engine cache) ==="
python training/train.py \
  --run-name rfdn_pro_720p_v2 \
  --model rfdn_pro_rgb \
  --scale 720p \
  --loss-mode full \
  --steps 8000 \
  --batch-size 32 \
  --lr 4e-4 \
  --amp bf16 \
  --val-every 1000 \
  --val-3d-weight 0.90 \
  --init-ckpt "${REPO}/checkpoints/rfdn_pro_720p/best.pt" \
  --cache-root "${CACHE_V2}"

echo "=== [2/5] Distilling s2d_balanced_rgb_720p_v2 (183.2K deploy, 10,000 steps, 92% 3D/AAA/HUD + 8% 2D) ==="
python training/distill_720p.py \
  --run-name s2d_balanced_rgb_720p_v2 \
  --student-model s2d_autosr_balanced_rgb_v2 \
  --teacher-ckpt "${REPO}/checkpoints/rfdn_pro_720p_v2/best.pt" \
  --init-ckpt "${REPO}/checkpoints/s2d_balanced_rgb_720p_3d/best.pt" \
  --steps 10000 \
  --batch-size 32 \
  --lr 5e-4 \
  --val-every 1000 \
  --prob-3d 0.92 \
  --val-3d-weight 0.90 \
  --cache-root "${CACHE_V2}"

echo "=== [3/5] Distilling s2d_nano_rgb_720p_v2 (66.8K deploy, 8,000 steps, 92% 3D/AAA/HUD + 8% 2D) ==="
python training/distill_720p.py \
  --run-name s2d_nano_rgb_720p_v2 \
  --student-model s2d_autosr_nano_rgb_v2 \
  --teacher-ckpt "${REPO}/checkpoints/rfdn_pro_720p_v2/best.pt" \
  --init-ckpt "${REPO}/checkpoints/s2d_nano_rgb_720p_3d/best.pt" \
  --steps 8000 \
  --batch-size 32 \
  --lr 6e-4 \
  --val-every 1000 \
  --prob-3d 0.92 \
  --val-3d-weight 0.90 \
  --cache-root "${CACHE_V2}"

echo "=== [4/5] Exporting Fused Pure-Conv ONNX (s2d_{balanced,nano}_rgb_720p_v2) ==="
python deployment/export_onnx.py \
  --ckpts \
    "${REPO}/checkpoints/s2d_balanced_rgb_720p_v2/best.pt" \
    "${REPO}/checkpoints/s2d_nano_rgb_720p_v2/best.pt" \
  --out-onnx-dir "${REPO}/deployment/onnx" \
  --test-vec-dir "${REPO}/deployment/test_vectors"

echo "=== [5/5] Diverse-3D Quark XINT8 Quantization (64 frames, 92.2% 3D) & Native UINT8 u8io Strip ==="
NPU_PY="${HOME}/.venvs/autosr-npu/bin/python"
for RUN in s2d_balanced_rgb_720p_v2 s2d_nano_rgb_720p_v2; do
  FP32_ONNX="${REPO}/deployment/onnx/pureconv/${RUN}_pureconv_fp32.onnx"
  XINT8_ONNX="${REPO}/deployment/onnx/npu_u8io/${RUN}_pureconv_xint8.onnx"
  QJSON="${REPO}/deployment/onnx/npu_u8io/${RUN}_pureconv_xint8.json"
  GOLDEN="${REPO}/deployment/test_vectors/${RUN}_golden.npz"

  "${NPU_PY}" deployment/quantize_npu.py \
    --fp32-onnx "${FP32_ONNX}" \
    --out-onnx "${XINT8_ONNX}" \
    --scale 720p \
    --calib-manifest "${CALIB_MANIFEST}" \
    --golden-npz "${GOLDEN}" \
    --preset XINT8 \
    --out-json "${QJSON}"

  "${NPU_PY}" deployment/strip_io_qdq.py "${XINT8_ONNX}"
done

echo "=== ALL v2 MULTI-ENGINE 720p MODELS TRAINED, QUANTIZED & U8IO-STRIPPED ==="
