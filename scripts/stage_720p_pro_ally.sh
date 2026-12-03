#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/d/Bazzite-NPU
PY_ROCM=${HOME}/.venvs/autosr-rocm/bin/python
PY_NPU=${HOME}/.venvs/autosr-npu/bin/python
ONNX_DIR=/mnt/d/Bazzite-NPU/deployment/onnx
HOST="user@bazzite-handheld"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"

${PY_ROCM} /mnt/d/Bazzite-NPU/deployment/export_onnx.py --ckpts /mnt/d/Bazzite-NPU/checkpoints/s2d_pro_rgb_720p/best.pt
${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
  --fp32-onnx ${ONNX_DIR}/s2d_pro_rgb_720p_npucore_fp32.onnx \
  --out-onnx  ${ONNX_DIR}/s2d_pro_rgb_720p_npucore_xint8.onnx \
  --scale 720p --n-calib 24 \
  --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/s2d_pro_rgb_720p_golden.npz \
  --out-json /mnt/d/Bazzite-NPU/results/quant_s2d_pro_rgb_720p_npucore.json

${PY_NPU} /mnt/d/Bazzite-NPU/deployment/quantize_npu.py \
  --fp32-onnx ${ONNX_DIR}/pureconv/s2d_pro_rgb_720p_pureconv_fp32.onnx \
  --out-onnx  ${ONNX_DIR}/pureconv/s2d_pro_rgb_720p_pureconv_xint8.onnx \
  --scale 720p --n-calib 24 \
  --golden-npz /mnt/d/Bazzite-NPU/deployment/test_vectors/s2d_pro_rgb_720p_golden.npz \
  --out-json /mnt/d/Bazzite-NPU/results/quant_s2d_pro_rgb_720p_pureconv.json

${PY_NPU} /mnt/d/Bazzite-NPU/deployment/strip_io_qdq.py ${ONNX_DIR}/pureconv/s2d_pro_rgb_720p_pureconv_xint8.onnx
mv -f ${ONNX_DIR}/pureconv/s2d_pro_rgb_720p*_u8io.onnx ${ONNX_DIR}/npu_u8io/
mv -f ${ONNX_DIR}/pureconv/s2d_pro_rgb_720p*_u8io*.io_quant.json ${ONNX_DIR}/npu_u8io/
rsync -az ${ONNX_DIR}/npu_u8io/s2d_pro_rgb_720p* "${HOST}:${REMOTE_ROOT}/repo/deployment/onnx/npu_u8io/"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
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
qmeta = json.loads((u8dir / "s2d_pro_rgb_720p_pureconv_xint8_u8io.io_quant.json").read_text())
cmd = [
    str(root / "build/gfx_pipeline/autosr_unified_live"),
    "--model", str(u8dir / "s2d_pro_rgb_720p_pureconv_xint8_u8io.onnx"),
    "--pre-spv", str(root / "repo/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv"),
    "--comp-spv", str(root / "repo/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv"),
    "--src-w", "1280", "--src-h", "720", "--dst-w", "1920", "--dst-h", "1080",
    "--r-down", "2", "--r-up", "3", "--luma-only", "0",
    "--in-inv-scale", str(qmeta["input_quant"]["inv_scale"]),
    "--in-zp", str(qmeta["input_quant"]["zero_point"]),
    "--out-scale", str(qmeta["output_quant"]["scale"]),
    "--out-zp", str(qmeta["output_quant"]["zero_point"]),
    "--in-ppm", str(root / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"),
    "--out-ppm", str(root / "results/hw_renders/allyx_s2d_pro_rgb_720p_2d_1080p.ppm"),
    "--warmup", "10", "--iters", "100",
    "--cache-dir", str(root / "runtime/vaip_cache"),
    "--out-json", str(root / "results/unified_e2e_trained_s2d_pro_rgb_720p.json"),
]
subprocess.run(cmd, check=True)
PYEOF
' </dev/null
REMOTE_EOF
