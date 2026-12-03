#!/usr/bin/env bash
# Step 1 on ROG Xbox Ally X (Bazzite Linux): Verify XDNA 2 NPU hardware, kernel driver, and permissions.
set -euo pipefail

echo "=== Linux Auto SR — ROG Xbox Ally X (Bazzite) NPU Verification ==="
echo "Kernel: $(uname -r)"
echo "OS: $(grep PRETTY_NAME /etc/os-release)"

echo ""
echo "--- [1] Checking PCI device 1022:17f0 (AMD XDNA 2 / Ryzen AI Z2 Extreme NPU) ---"
lspci -nn | grep -iE "1022:17f0|Signal processing|Neural|IPU|NPU" || echo "WARNING: PCI 1022:17f0 not found in lspci!"

echo ""
echo "--- [2] Checking amdxdna kernel driver ---"
if lsmod | grep -q amdxdna; then
  echo "OK: amdxdna kernel module is loaded."
else
  echo "amdxdna module not loaded yet. Attempting: sudo modprobe amdxdna"
  sudo modprobe amdxdna || echo "ERROR: modprobe amdxdna failed — check kernel >= 6.14 and linux-firmware!"
fi

echo ""
echo "--- [3] Checking /dev/accel/accel0 permissions ---"
if [ -e /dev/accel/accel0 ]; then
  ls -la /dev/accel/accel*
  if [ -r /dev/accel/accel0 ] && [ -w /dev/accel/accel0 ]; then
    echo "OK: Current user ($(id -un)) has R/W access to /dev/accel/accel0!"
  else
    echo "PERMISSION NEEDED: Run: sudo usermod -aG render $(id -un) && log out / reboot."
  fi
else
  echo "ERROR: /dev/accel/accel0 missing! Check: journalctl -k | grep -i xdna"
fi

echo ""
echo "--- [4] Checking XDNA 2 Firmware ---"
ls -lh /lib/firmware/amdnpu/17f0_*/ 2>/dev/null || echo "WARNING: /lib/firmware/amdnpu/17f0_* not found!"
