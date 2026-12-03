#!/usr/bin/env bash
# Provision isolated Distrobox container + AMD XRT 2.26 + AMD Ryzen AI 1.9.0 on ROG Xbox Ally X (Bazzite).
# Keeps ALL files cleanly inside ${HOME}/Linux-Auto-SR without touching Bazzite's immutable ostree rootfs!
set -euo pipefail

BASE="${HOME}/Linux-Auto-SR"
mkdir -p "${BASE}/distrobox_home" "${BASE}/downloads" "${BASE}/runtime" "${BASE}/repo" "${BASE}/results"

echo "=== [1/4] Creating Ubuntu 24.04 Distrobox 'autosr-npu' with /dev/accel/accel0 & /dev/dri ==="
if ! distrobox list | grep -qw "autosr-npu"; then
  distrobox create --yes --name autosr-npu --image docker.io/library/ubuntu:24.04 \
    --home "${BASE}/distrobox_home" \
    --additional-flags "--device /dev/accel/accel0 --device /dev/dri"
else
  echo "[skip] Distrobox 'autosr-npu' already exists."
fi

cat > "${BASE}/runtime/provision_inside_box.sh" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

BASE="${HOME}/Linux-Auto-SR"
DL="${BASE}/downloads"
RT="${BASE}/runtime"
RES="${BASE}/results"
AMD_URL="https://download.amd.com/opendownload/RyzenAI/1.9.0"

echo "=== [2/4] Installing build, Vulkan (RADV), DRM & Python packages inside autosr-npu ==="
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  build-essential cmake ninja-build pkg-config git curl wget aria2 unzip \
  python3 python3-venv python3-pip python3-dev \
  libvulkan-dev mesa-vulkan-drivers vulkan-tools glslang-tools libdrm-dev \
  libncurses6 libtinfo6 libboost-filesystem1.83.0 libboost-program-options1.83.0 \
  ocl-icd-libopencl1 uuid-dev pciutils

echo "=== [3/4] Downloading & installing AMD XRT 2.26 + amdxdna plugin (90 MB) ==="
mkdir -p "${DL}/xrt_pkg"
if [ ! -f "${DL}/RAI_1.9_Linux_NPU_XRT.zip" ]; then
  aria2c -x 8 -s 8 -k 2M --file-allocation=none --continue=true \
    -d "${DL}" -o "RAI_1.9_Linux_NPU_XRT.zip" \
    "${AMD_URL}/RAI_1.9_Linux_NPU_XRT.zip"
fi
unzip -oq "${DL}/RAI_1.9_Linux_NPU_XRT.zip" -d "${DL}/xrt_pkg"
ls -la "${DL}/xrt_pkg"

if [ ! -x /opt/xilinx/xrt/bin/xrt-smi ]; then
  BASE_DEB="$(find "${DL}/xrt_pkg" -name '*base*.deb' | head -n 1)"
  NPU_DEB="$(find "${DL}/xrt_pkg" -name '*npu*.deb' | head -n 1)"
  XDNA_DEB="$(find "${DL}/xrt_pkg" -name '*amdxdna*.deb' | head -n 1)"
  echo "Installing XRT debs: ${BASE_DEB} ${NPU_DEB} ${XDNA_DEB}"
  sudo dpkg -i "${BASE_DEB}" "${NPU_DEB}" "${XDNA_DEB}" || sudo DEBIAN_FRONTEND=noninteractive apt-get -f install -y
fi

echo "--- Verifying live /dev/accel/accel0 with xrt-smi examine ---"
/opt/xilinx/xrt/bin/xrt-smi examine | tee "${RES}/xrt_smi_examine.txt" || true

echo "=== [4/4] Downloading & installing AMD Ryzen AI 1.9.0 Linux Runtime (2.38 GB) ==="
if [ ! -f "${DL}/ryzen-ai-runtime_1.9.0-1_amd64.deb" ]; then
  aria2c -x 8 -s 8 -k 4M --file-allocation=none --continue=true \
    -d "${DL}" -o "ryzen-ai-runtime_1.9.0-1_amd64.deb" \
    "${AMD_URL}/ryzen-ai-runtime_1.9.0-1_amd64.deb"
fi

if [ ! -d /opt/amd/ryzenai/1.9.0 ]; then
  sudo dpkg -i "${DL}/ryzen-ai-runtime_1.9.0-1_amd64.deb" || sudo DEBIAN_FRONTEND=noninteractive apt-get -f install -y
fi

echo "--- Inspecting /opt/amd/ryzenai/1.9.0 layout ---"
find /opt/amd/ryzenai/1.9.0 -maxdepth 3 | tee "${RES}/ryzenai_layout.txt"

if [ ! -x "${RT}/venv/bin/python" ]; then
  python3 -m venv "${RT}/venv"
fi
source "${RT}/venv/bin/activate"
pip install --upgrade -q pip wheel setuptools
pip install -q "numpy<2.3" onnx pillow opencv-python-headless scipy

# Install bundled Ryzen AI ONNX Runtime VitisAI wheel(s) if present
WHLS="$(find /opt/amd/ryzenai/1.9.0 -name '*.whl' 2>/dev/null || true)"
if [ -n "${WHLS}" ]; then
  echo "Installing Ryzen AI wheels:"
  echo "${WHLS}"
  for w in ${WHLS}; do
    pip install --no-deps --force-reinstall "$w" || pip install "$w" || true
  done
else
  echo "No .whl found directly under /opt/amd/ryzenai/1.9.0; checking python libs..."
fi

cat > "${RT}/activate_allyx_npu.sh" <<'ACT'
#!/usr/bin/env bash
export XRT_HOME=/opt/xilinx/xrt
export RYZENAI_HOME=/opt/amd/ryzenai/1.9.0
export PATH="${XRT_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${RYZENAI_HOME}/deployment/lib:${XRT_HOME}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${XRT_HOME}/python:${HOME}/Linux-Auto-SR/repo:${PYTHONPATH:-}"
source ${HOME}/Linux-Auto-SR/runtime/venv/bin/activate
ACT
chmod +x "${RT}/activate_allyx_npu.sh"

source "${RT}/activate_allyx_npu.sh"
python -c '
import sys
print("Python:", sys.version)
try:
    import pyxrt
    print("pyxrt OK! devices:", pyxrt.get_device_count() if hasattr(pyxrt, "get_device_count") else dir(pyxrt)[:10])
except Exception as e:
    print("pyxrt check:", e)
try:
    import onnxruntime as ort
    print("ORT version:", ort.__version__, "providers:", ort.get_available_providers())
except Exception as e:
    print("ORT check:", e)
' | tee "${RES}/runtime_verify.txt"

echo "=== ROG Xbox Ally X Distrobox provisioning COMPLETE! ==="
INNER
chmod +x "${BASE}/runtime/provision_inside_box.sh"

distrobox enter autosr-npu -- bash "${BASE}/runtime/provision_inside_box.sh"
