#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/d/Bazzite-NPU"
source "${REPO}/env/activate_rocm.sh"
export PYTHONPATH="${REPO}"
PY="${HOME}/.venvs/autosr-rocm/bin/python"

"${PY}" -c "import torch; assert torch.cuda.is_available(), 'ROCm GPU unavailable!'; print('[GPU OK]', torch.cuda.get_device_name(0))"

echo "=== [1/2] 3D-Priority (90% 3D+HUD / 10% 2D) Distillation -> s2d_balanced_rgb_720p_3d (5000 steps) ==="
"${PY}" "${REPO}/training/distill_720p.py" \
  --run-name s2d_balanced_rgb_720p_3d \
  --student-model s2d_autosr_balanced_rgb_v2 \
  --init-ckpt "${REPO}/checkpoints/s2d_balanced_rgb_720p_kd/best.pt" \
  --teacher-ckpt "${REPO}/checkpoints/rfdn_pro_720p/best.pt" \
  --prob-3d 0.90 \
  --val-3d-weight 0.85 \
  --lr 3.5e-4 \
  --steps 5000 \
  --val-every 1000

echo "=== [2/2] 3D-Priority (90% 3D+HUD / 10% 2D) Distillation -> s2d_nano_rgb_720p_3d (4000 steps) ==="
"${PY}" "${REPO}/training/distill_720p.py" \
  --run-name s2d_nano_rgb_720p_3d \
  --student-model s2d_autosr_nano_rgb_v2 \
  --init-ckpt "${REPO}/checkpoints/s2d_nano_rgb_720p_kd/best.pt" \
  --teacher-ckpt "${REPO}/checkpoints/rfdn_pro_720p/best.pt" \
  --prob-3d 0.90 \
  --val-3d-weight 0.85 \
  --lr 3.5e-4 \
  --steps 4000 \
  --val-every 1000

echo "=== 3D-PRIORITY 720p DISTILLATION COMPLETE! ==="
