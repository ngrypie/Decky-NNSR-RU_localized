#!/usr/bin/env bash
set -euo pipefail
source /mnt/d/Bazzite-NPU/env/activate_rocm.sh
python /mnt/d/Bazzite-NPU/scripts/bootstrap_early_npu_model.py
deactivate

source /mnt/d/Bazzite-NPU/env/activate_npu.sh
for f in /mnt/d/Bazzite-NPU/deployment/onnx/early_bringup/*_720p_*_fp32.onnx; do
  out="${f/_fp32.onnx/_xint8.onnx}"
  python /mnt/d/Bazzite-NPU/deployment/quantize_npu.py --fp32-onnx "$f" --out-onnx "$out" --scale 720p --n-calib 8
done
for f in /mnt/d/Bazzite-NPU/deployment/onnx/early_bringup/*_540p_*_fp32.onnx; do
  out="${f/_fp32.onnx/_xint8.onnx}"
  python /mnt/d/Bazzite-NPU/deployment/quantize_npu.py --fp32-onnx "$f" --out-onnx "$out" --scale 540p --n-calib 8
done
ls -lh /mnt/d/Bazzite-NPU/deployment/onnx/early_bringup/
