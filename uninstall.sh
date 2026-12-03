#!/usr/bin/env bash
# Clean Uninstaller for Decky-NNSR (Linux Auto SR) on Bazzite Linux
set -euo pipefail

TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6 || echo "/home/${TARGET_USER}")"
BASE_DIR="${AUTOSR_BASE_DIR:-${TARGET_HOME}/Linux-Auto-SR}"

echo "=== Stopping linux-autosr-daemon.service ==="
systemctl --user stop linux-autosr-daemon.service 2>/dev/null || true
rm -f "${TARGET_HOME}/.config/systemd/user/linux-autosr-daemon.service"
systemctl --user daemon-reload 2>/dev/null || true
pkill -f "autosr_dmabuf_daemon" 2>/dev/null || true

echo "=== Removing implicit Vulkan layer manifest ==="
rm -f "${TARGET_HOME}/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json"

echo "=== Removing Decky Loader plugin ==="
if [ -d "${TARGET_HOME}/homebrew/plugins/linux-autosr" ]; then
  sudo rm -rf "${TARGET_HOME}/homebrew/plugins/linux-autosr"
  sudo systemctl restart plugin_loader 2>/dev/null || true
fi

echo "=== Removing optional one-time build container (if present) ==="
distrobox rm -f autosr-npu 2>/dev/null || true

echo "=== Removing ${BASE_DIR} ==="
rm -rf "${BASE_DIR}"

echo "Decky-NNSR cleanly uninstalled with zero rootfs residue."
