#!/usr/bin/env bash
# Overnight RX 9070 XT Multi-Architecture & Multi-Resolution Training Campaign for Linux Auto SR
set -euo pipefail

source /mnt/d/Bazzite-NPU/env/activate_rocm.sh
TRAIN_PY="/mnt/d/Bazzite-NPU/training/train.py"

run_exp() {
  local name="$1"
  local model="$2"
  local scale="$3"
  local loss="$4"
  local steps="$5"
  local bs="${6:-32}"
  if [ -f "/mnt/d/Bazzite-NPU/checkpoints/${name}/summary.json" ]; then
    echo "[SKIP] ${name} already completed."
    return 0
  fi
  echo "=================================================================="
  echo "[TRAIN] ${name} | model=${model} | scale=${scale} | loss=${loss} | steps=${steps} | bs=${bs}"
  echo "=================================================================="
  python "${TRAIN_PY}" \
    --run-name "${name}" \
    --model "${model}" \
    --scale "${scale}" \
    --loss-mode "${loss}" \
    --steps "${steps}" \
    --batch-size "${bs}" \
    --amp bf16 \
    --val-every 1000 \
    --resume
}

# --- Stage A: 720p -> 1080p (1.5x) Architecture, Color Space & Loss Study ---
run_exp "fsrcnn_720p"              "fsrcnn_game_y"           "720p" "full" 4000 32
run_exp "repgamesr_flat_y_720p"    "repgamesr_small_y"       "720p" "full" 4000 32
run_exp "s2d_nano_y_720p"          "s2d_autosr_nano_y"       "720p" "full" 4000 32
run_exp "s2d_nano_rgb_720p"        "s2d_autosr_nano_rgb"     "720p" "full" 4500 32
run_exp "s2d_balanced_l1_720p"     "s2d_autosr_balanced_rgb" "720p" "l1"   4500 32
run_exp "s2d_balanced_rgb_720p"    "s2d_autosr_balanced_rgb" "720p" "full" 6000 32
run_exp "s2d_pro_rgb_720p"         "s2d_autosr_pro_rgb"      "720p" "full" 5000 32
run_exp "rfdn_rgb_720p"            "rfdn_game_rgb"           "720p" "full" 4000 32

# --- Stage B: 540p -> 1080p (2.0x Native Paired!) & 900p -> 1080p (1.2x Direct vs Hybrid) ---
run_exp "s2d_nano_rgb_540p"        "s2d_autosr_nano_rgb"     "540p" "full" 4500 24
run_exp "s2d_balanced_rgb_540p"    "s2d_autosr_balanced_rgb" "540p" "full" 6000 24
run_exp "s2d_balanced_direct_900p" "s2d_autosr_balanced_rgb" "900p" "full" 5500 32
run_exp "s2d_balanced_hybrid_900p" "s2d_autosr_balanced_hybrid" "900p" "full" 4000 24

echo "=== ALL 12 TRAINING RUNS COMPLETE! ==="
