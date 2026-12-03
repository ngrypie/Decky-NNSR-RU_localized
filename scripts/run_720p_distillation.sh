#!/usr/bin/env bash
set -euo pipefail

source /mnt/d/Bazzite-NPU/env/activate_rocm.sh
export PYTHONPATH=/mnt/d/Bazzite-NPU
PY=${HOME}/.venvs/autosr-rocm/bin/python

echo "=== [0/3] Verifying RX 9070 XT GPU & RepConv3x3(use_asym=True) analytic fusion < 1e-5 ==="
${PY} - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "CUDA/ROCm GPU not available! Check activate_rocm.sh!"
print(f"[GPU OK] {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
from models import build_model
from models.complexity import profile_model_complexity

for name in ("s2d_autosr_balanced_rgb_v2", "s2d_autosr_nano_rgb_v2"):
    m = build_model(name, scale_key="720p").eval()
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        y_train = m(x)
        m.fuse_for_deploy()
        y_deploy = m(x)
    diff = float((y_train - y_deploy).abs().max().item())
    c = profile_model_complexity(m, (1, 3, 720, 1280))
    print(f"[FUSE OK] {name:28s} | max_diff={diff:.2e} | deploy_params={c['params_k']}K | GMACs={c['gmacs']}")
    assert diff < 1e-5, f"Fusion mismatch: {diff}"
PYEOF

echo "=== [1/3] Training Super-Teacher rfdn_pro_720p (C=64, B=6, ~1.05M params, 6000 steps) ==="
${PY} -m training.train \
  --run-name rfdn_pro_720p --model rfdn_pro_rgb --scale 720p \
  --loss-mode full --steps 6000 --batch-size 24 --lr 1.0e-3 --amp bf16 --val-every 1500

# Pick the stronger teacher between rfdn_pro_720p and existing rfdn_rgb_720p
TEACHER_CKPT=$(${PY} - <<'PYEOF'
import json
from pathlib import Path
s1 = json.loads(Path("/mnt/d/Bazzite-NPU/checkpoints/rfdn_rgb_720p/summary.json").read_text())
s2 = json.loads(Path("/mnt/d/Bazzite-NPU/checkpoints/rfdn_pro_720p/summary.json").read_text())
b1 = float(s1.get("best_val_avg", 0.0))
b2 = float(s2.get("best_val_avg", 0.0))
best = "/mnt/d/Bazzite-NPU/checkpoints/rfdn_pro_720p/best.pt" if b2 >= b1 else "/mnt/d/Bazzite-NPU/checkpoints/rfdn_rgb_720p/best.pt"
print(best)
PYEOF
)
echo ">>> Selected Best Teacher: ${TEACHER_CKPT} <<<"

echo "=== [2/3] Multi-Level Knowledge Distillation -> s2d_balanced_rgb_720p_kd (183K deploy params, 14000 steps) ==="
${PY} -m training.distill_720p \
  --run-name s2d_balanced_rgb_720p_kd \
  --student-model s2d_autosr_balanced_rgb_v2 \
  --teacher-ckpt "${TEACHER_CKPT}" \
  --steps 14000 --batch-size 32 --lr 1.2e-3 --val-every 2000

echo "=== [3/3] Multi-Level Knowledge Distillation -> s2d_nano_rgb_720p_kd (67K deploy params, 10000 steps) ==="
${PY} -m training.distill_720p \
  --run-name s2d_nano_rgb_720p_kd \
  --student-model s2d_autosr_nano_rgb_v2 \
  --teacher-ckpt "${TEACHER_CKPT}" \
  --steps 10000 --batch-size 32 --lr 1.2e-3 --val-every 2000

echo "=== ALL 720p DISTILLATION RUNS COMPLETE! ==="
