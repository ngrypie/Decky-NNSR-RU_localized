#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/d/Bazzite-NPU"
source "${REPO}/env/activate_rocm.sh"
export PYTHONPATH="${REPO}"

echo "=== [1/3] Exporting s2d_balanced_rgb_720p_3d & s2d_nano_rgb_720p_3d to FP32 ONNX (npucore + pureconv) ==="
${HOME}/.venvs/autosr-rocm/bin/python "${REPO}/deployment/export_onnx.py" \
  --ckpts \
    "${REPO}/checkpoints/s2d_balanced_rgb_720p_3d/best.pt" \
    "${REPO}/checkpoints/s2d_nano_rgb_720p_3d/best.pt"

echo "=== [2/3] 3D-Calibrated AMD Quark 0.13 XINT8 Quantization (n_calib=32, ratio_3d=0.875) ==="
NPU_PY="${HOME}/.venvs/autosr-npu/bin/python"

"${NPU_PY}" "${REPO}/deployment/quantize_npu.py" \
  --fp32-onnx "${REPO}/deployment/onnx/s2d_balanced_rgb_720p_3d_npucore_fp32.onnx" \
  --out-onnx "${REPO}/deployment/onnx/s2d_balanced_rgb_720p_3d_npucore_xint8.onnx" \
  --scale 720p --n-calib 32 --ratio-3d 0.875 --preset XINT8 \
  --golden-npz "${REPO}/deployment/test_vectors/s2d_balanced_rgb_720p_3d_golden.npz" \
  --out-json "${REPO}/results/quant_s2d_balanced_rgb_720p_3d.json"

"${NPU_PY}" "${REPO}/deployment/quantize_npu.py" \
  --fp32-onnx "${REPO}/deployment/onnx/pureconv/s2d_balanced_rgb_720p_3d_pureconv_fp32.onnx" \
  --out-onnx "${REPO}/deployment/onnx/pureconv/s2d_balanced_rgb_720p_3d_pureconv_xint8.onnx" \
  --scale 720p --n-calib 32 --ratio-3d 0.875 --preset XINT8 \
  --golden-npz "${REPO}/deployment/test_vectors/s2d_balanced_rgb_720p_3d_golden.npz"

"${NPU_PY}" "${REPO}/deployment/quantize_npu.py" \
  --fp32-onnx "${REPO}/deployment/onnx/s2d_nano_rgb_720p_3d_npucore_fp32.onnx" \
  --out-onnx "${REPO}/deployment/onnx/s2d_nano_rgb_720p_3d_npucore_xint8.onnx" \
  --scale 720p --n-calib 32 --ratio-3d 0.875 --preset XINT8 \
  --golden-npz "${REPO}/deployment/test_vectors/s2d_nano_rgb_720p_3d_golden.npz" \
  --out-json "${REPO}/results/quant_s2d_nano_rgb_720p_3d.json"

"${NPU_PY}" "${REPO}/deployment/quantize_npu.py" \
  --fp32-onnx "${REPO}/deployment/onnx/pureconv/s2d_nano_rgb_720p_3d_pureconv_fp32.onnx" \
  --out-onnx "${REPO}/deployment/onnx/pureconv/s2d_nano_rgb_720p_3d_pureconv_xint8.onnx" \
  --scale 720p --n-calib 32 --ratio-3d 0.875 --preset XINT8 \
  --golden-npz "${REPO}/deployment/test_vectors/s2d_nano_rgb_720p_3d_golden.npz"

echo "=== [3/3] Stripping outer Q/DQ + VAIP negative-Clip -> deployment/onnx/npu_u8io/ ==="
"${NPU_PY}" "${REPO}/deployment/strip_io_qdq.py" \
  "${REPO}/deployment/onnx/pureconv/s2d_balanced_rgb_720p_3d_pureconv_xint8.onnx" \
  "${REPO}/deployment/onnx/pureconv/s2d_nano_rgb_720p_3d_pureconv_xint8.onnx"

mkdir -p "${REPO}/deployment/onnx/npu_u8io"
cp -f "${REPO}/deployment/onnx/pureconv/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx" "${REPO}/deployment/onnx/npu_u8io/"
cp -f "${REPO}/deployment/onnx/pureconv/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.io_quant.json" "${REPO}/deployment/onnx/npu_u8io/"
cp -f "${REPO}/deployment/onnx/pureconv/s2d_nano_rgb_720p_3d_pureconv_xint8_u8io.onnx" "${REPO}/deployment/onnx/npu_u8io/"
cp -f "${REPO}/deployment/onnx/pureconv/s2d_nano_rgb_720p_3d_pureconv_xint8_u8io.io_quant.json" "${REPO}/deployment/onnx/npu_u8io/"

"${NPU_PY}" - <<'PYEOF'
import json
from pathlib import Path
for name in ("s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.io_quant.json",
             "s2d_nano_rgb_720p_3d_pureconv_xint8_u8io.io_quant.json"):
    p = Path("/mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io") / name
    meta = json.loads(p.read_text())
    print(name, "->", json.dumps(meta))
    assert meta["input_quant"]["dtype"] == "uint8"
    assert meta["output_quant"]["dtype"] == "uint8"
    assert meta["output_quant"].get("vaip_neg_clip_stripped") is True, f"VAIP negative Clip not stripped in {name}!"
print("[U8IO 3D OK] Both 3D-prioritized 720p models stripped cleanly for XDNA 2 VAIP 1.9!")
PYEOF
