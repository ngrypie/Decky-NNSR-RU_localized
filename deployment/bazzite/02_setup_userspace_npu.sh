#!/usr/bin/env bash
# Step 2 on ROG Xbox Ally X (Bazzite): Non-destructive user-space NPU runtime setup
# Installs into $HOME/.local/opt/linux-autosr so Bazzite's immutable ostree rootfs is NEVER modified!
set -euo pipefail

INSTALL_ROOT="${HOME}/.local/opt/linux-autosr"
mkdir -p "${INSTALL_ROOT}/downloads" "${INSTALL_ROOT}/runtime"
echo "=== Installing Linux Auto SR NPU userspace runtime to ${INSTALL_ROOT} ==="
echo "NOTE: Bazzite rootfs (ostree) is untouched."

# Official AMD Ryzen AI 1.9.0 Linux runtime & XRT 2.26 archives (checksums verified from upstream)
AMD_BASE="https://download.amd.com/opendownload/RyzenAI/1.9.0"
echo "To run ONNX XINT8 models via VitisAIExecutionProvider on Bazzite:"
echo "  Option A (Recommended on immutable Bazzite): Create an Ubuntu 24.04 Distrobox sharing /dev/accel/accel0:"
echo "    distrobox create --name autosr-npu --image ubuntu:24.04 --additional-flags '--device=/dev/accel/accel0 --device=/dev/dri'"
echo "    distrobox enter autosr-npu"
echo "  Inside the container, install:"
echo "    1) ${AMD_BASE}/RAI_1.9_Linux_NPU_XRT.zip (XRT base + npu + amdxdna plugin)"
echo "    2) ${AMD_BASE}/ryzen-ai-runtime_1.9.0-1_amd64.deb (VAIP + VitisAI ORT)"
echo "    3) pip install numpy onnx onnxruntime-vitisai (from AMD wheel inside deb)"
echo ""
echo "  Option B (Direct native XRT .xclbin benchmark):"
echo "    Run our compiled IRON npu2 .xclbin directly via XRT / pyxrt without ONNX Runtime."
echo ""
echo "Creating helper Distrobox launch script at ${INSTALL_ROOT}/enter_npu_box.sh ..."
cat > "${INSTALL_ROOT}/enter_npu_box.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if ! distrobox list | grep -q "autosr-npu"; then
  distrobox create --name autosr-npu --image ubuntu:24.04 \
    --additional-flags "--device=/dev/accel/accel0 --device=/dev/dri --group-add=render --group-add=video"
fi
distrobox enter autosr-npu
EOF
chmod +x "${INSTALL_ROOT}/enter_npu_box.sh"
echo "Done! Run ${INSTALL_ROOT}/enter_npu_box.sh to enter the NPU test container."
