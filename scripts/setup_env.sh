#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/mnt/d/Bazzite-NPU"
ROCM_VENV="${HOME}/.venvs/autosr-rocm"
NPU_VENV="${HOME}/.venvs/autosr-npu"
ROCM_BASE_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1"

echo "=== [1/4] Installing Linux userspace dev/media tools (non-ROCm) ==="
sudo -n apt-get update -qq
sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  python3.12-venv aria2 ffmpeg build-essential cmake ninja-build pkg-config \
  libvulkan-dev vulkan-tools glslang-tools libdrm-dev fonts-dejavu-core

mkdir -p ${HOME}/.venvs

echo "=== [2/4] Setting up ROCm 7.2.1 PyTorch venv at ${ROCM_VENV} ==="
if [ ! -x "${ROCM_VENV}/bin/pip" ]; then
  rm -rf "${ROCM_VENV}"
  python3 -m venv "${ROCM_VENV}"
fi
source "${ROCM_VENV}/bin/activate"
pip install --upgrade pip wheel setuptools

# Install AMD ROCm 7.2.1 wheels matching /opt/rocm-7.2.1
if ! python -c "import torch; assert 'rocm' in torch.__version__" 2>/dev/null; then
  pip install \
    "${ROCM_BASE_URL}/torch-2.10.0%2Brocm7.2.1.lw.gitb07cec22-cp312-cp312-linux_x86_64.whl" \
    "${ROCM_BASE_URL}/torchvision-0.25.0%2Brocm7.2.1.git82df5f59-cp312-cp312-linux_x86_64.whl" \
    "${ROCM_BASE_URL}/triton-3.6.0%2Brocm7.2.1.gitba5c1517-cp312-cp312-linux_x86_64.whl"
fi

# Official AMD WSL2 HSA runtime fix: ensure torch uses WSL2 /opt/rocm-7.2.1/lib/libhsa-runtime64.so*
TORCH_LIB_DIR="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
echo "Checking TORCH_LIB_DIR=${TORCH_LIB_DIR} for bundled libhsa-runtime64.so*"
if ls "${TORCH_LIB_DIR}"/libhsa-runtime64.so* >/dev/null 2>&1; then
  echo "Replacing bundled libhsa-runtime64.so* with WSL2 /opt/rocm-7.2.1/lib/libhsa-runtime64.so*"
  rm -f "${TORCH_LIB_DIR}"/libhsa-runtime64.so*
  cp -a /opt/rocm-7.2.1/lib/libhsa-runtime64.so* "${TORCH_LIB_DIR}/"
fi

pip install --upgrade \
  "numpy<2.3" scipy pillow opencv-python-headless safetensors \
  onnx onnxruntime onnxscript lpips pytorch-msssim \
  matplotlib tqdm pyyaml pytest huggingface_hub

pip freeze > "${REPO_ROOT}/env/requirements-rocm-lock.txt"
deactivate

echo "=== [3/4] Setting up XDNA 2 NPU Quark + MLIR-AIE + Peano venv at ${NPU_VENV} ==="
if [ ! -d "${NPU_VENV}" ]; then
  python3 -m venv "${NPU_VENV}"
fi
source "${NPU_VENV}/bin/activate"
pip install --upgrade pip wheel setuptools
pip install "numpy<2.3" scipy pillow onnx onnxruntime amd-quark pytest

if ! python -c "import aie" 2>/dev/null; then
  pip install "https://github.com/Xilinx/mlir-aie/releases/download/v1.4.5/mlir_aie-1.4.5-cp312-cp312-manylinux_2_35_x86_64.whl"
fi

if ! python -c "import llvm_aie" 2>/dev/null; then
  PEANO_URL="$(python -c '
import urllib.request, json
req = urllib.request.Request("https://api.github.com/repos/Xilinx/llvm-aie/releases/latest", headers={"User-Agent": "Mozilla/5.0"})
d = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
cands = [a["browser_download_url"] for a in d.get("assets", []) if "manylinux" in a["name"] and a["name"].endswith(".whl")]
cands.sort()
print(cands[-1] if cands else "")
')"
  if [ -n "${PEANO_URL}" ]; then
    echo "Installing Peano wheel: ${PEANO_URL}"
    pip install "${PEANO_URL}"
  else
    echo "WARNING: Could not resolve llvm-aie nightly wheel URL"
  fi
fi

pip freeze > "${REPO_ROOT}/env/requirements-npu-lock.txt"
deactivate

echo "=== [4/4] Environment setup complete! ==="
