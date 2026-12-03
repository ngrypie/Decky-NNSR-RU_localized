#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/d/Bazzite-NPU"

if ! command -v 7zz >/dev/null 2>&1; then
  echo "=== Installing 7zip (ZSTD .7z support) & zstd in WSL2 ==="
  sudo -n apt-get -qq update
  sudo -n apt-get -qq install -y 7zip zstd
fi

# Ensure pyarrow / pandas available in autosr-rocm for reading SuperScale & LSDIR parquets
if ! ${HOME}/.venvs/autosr-rocm/bin/python -c "import pyarrow" 2>/dev/null; then
  echo "=== Installing pyarrow in autosr-rocm venv ==="
  ${HOME}/.venvs/autosr-rocm/bin/pip install -q pyarrow
fi

export PYTHONPATH="${REPO}"
export HF_HUB_ENABLE_HF_TRANSFER=0
${HOME}/.venvs/autosr-rocm/bin/python "${REPO}/datasets/download_diverse_720p.py"
