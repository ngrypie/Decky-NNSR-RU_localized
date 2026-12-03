#!/usr/bin/env bash
# Extract a 100% self-contained Native Bazzite Host XDNA 2 runtime into ${HOME}/Linux-Auto-SR/native_sdk/
# so NOTHING touches Distrobox or Bazzite's immutable rootfs at runtime!
set -euo pipefail

HOST="${1:-user@bazzite-handheld}"
REMOTE_ROOT="${HOME}/Linux-Auto-SR"
REPO="/mnt/d/Bazzite-NPU"

echo "=== [1/4] Syncing updated gfx_pipeline sources to ${HOST} ==="
rsync -az "${REPO}/deployment/gfx_pipeline/" "${HOST}:${REMOTE_ROOT}/repo/deployment/gfx_pipeline/"

echo "=== [2/4] Rebuilding native binaries & extracting native_sdk from build container ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
SDK="${ROOT}/native_sdk"
mkdir -p "${SDK}/xrt" "${SDK}/ryzenai" "${SDK}/deps_lib" "${ROOT}/bin" "${ROOT}/run" "${ROOT}/runtime/vaip_cache" "${ROOT}/results"

if ! command -v distrobox >/dev/null 2>&1; then
  echo "[ERROR] distrobox is required ONLY for the one-time native SDK extraction/compile step."
  exit 1
fi

distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
SDK="${ROOT}/native_sdk"

cmake -S "${ROOT}/repo/deployment/gfx_pipeline" -B "${ROOT}/build/gfx_pipeline" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/gfx_pipeline" -j8 --target autosr_unified_live autosr_dmabuf_daemon npu_ort_engine
cp -f "${ROOT}/build/gfx_pipeline/autosr_unified_live" "${ROOT}/bin/autosr_unified_live.bin"
cp -f "${ROOT}/build/gfx_pipeline/autosr_dmabuf_daemon" "${ROOT}/bin/autosr_dmabuf_daemon.bin"
cp -f "${ROOT}/build/gfx_pipeline/npu_ort_engine" "${ROOT}/bin/npu_ort_engine.bin"

# Copy runtime-only XRT & Ryzen AI 1.9 files into ${HOME}/Linux-Auto-SR/native_sdk
rsync -a --delete /opt/xilinx/xrt/bin "${SDK}/xrt/"
rsync -a --delete /opt/xilinx/xrt/lib "${SDK}/xrt/"
[ -d /opt/xilinx/xrt/amdxdna ] && rsync -a --delete /opt/xilinx/xrt/amdxdna "${SDK}/xrt/" || true
[ -d /opt/xilinx/xrt/share ] && rsync -a --delete /opt/xilinx/xrt/share "${SDK}/xrt/" || true

mkdir -p "${SDK}/ryzenai/deployment"
rsync -a --delete /opt/amd/ryzenai/1.9.0/deployment/lib "${SDK}/ryzenai/deployment/"
rsync -a --delete /opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64 "${SDK}/ryzenai/"

# Collect ALL non-core Ubuntu 24.04 userspace .so dependencies referenced by XRT + Ryzen AI + daemon
python3 - <<PYEOF
import os, re, shutil, subprocess
from pathlib import Path

sdk = Path("${HOME}/Linux-Auto-SR/native_sdk")
deps_dir = sdk / "deps_lib"
deps_dir.mkdir(parents=True, exist_ok=True)

HOST_CORE_PREFIXES = (
    "libc.so", "libm.so", "libdl.so", "libpthread.so", "librt.so", "libresolv.so",
    "ld-linux", "linux-vdso", "libstdc++.so", "libgcc_s.so", "libvulkan.so",
    "libdrm", "libX11", "libxcb", "libwayland", "libGL", "libEGL", "libgbm", "libudev",
)

def is_core(name: str) -> bool:
    return any(name.startswith(p) for p in HOST_CORE_PREFIXES)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{sdk}/ryzenai/deployment/lib:{sdk}/xrt/lib:{sdk}/ryzenai/voe-4.0-linux_x86_64:{deps_dir}"

targets = []
for base in (sdk / "xrt/lib", sdk / "xrt/bin/unwrapped", sdk / "ryzenai/deployment/lib", sdk / "ryzenai/voe-4.0-linux_x86_64"):
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file() and (".so" in p.name or os.access(p, os.X_OK)):
                targets.append(p)
targets.extend([
    Path("${HOME}/Linux-Auto-SR/bin/autosr_unified_live.bin"),
    Path("${HOME}/Linux-Auto-SR/bin/autosr_dmabuf_daemon.bin"),
    Path("${HOME}/Linux-Auto-SR/bin/npu_ort_engine.bin"),
])

copied = set()
for _pass in range(3):
    new_found = 0
    scan_list = list(targets) + list(deps_dir.glob("*.so*"))
    for t in scan_list:
        out = subprocess.run(["ldd", str(t)], env=env, capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.search(r"^\s*(\S+)\s*=>\s*(\S+)", line)
            if not m:
                continue
            soname, src = m.group(1), m.group(2)
            if src == "not" or not os.path.exists(src):
                continue
            if str(sdk) in src or is_core(soname):
                continue
            dst = deps_dir / soname
            if not dst.exists():
                shutil.copy2(os.path.realpath(src), dst)
                copied.add(soname)
                new_found += 1
    if new_found == 0:
        break

print(f"[native_sdk] Bundled {len(copied)} non-core userspace deps into {deps_dir}")
for n in sorted(copied):
    print("  +", n)
PYEOF
' </dev/null

echo "=== [3/4] Writing 100% Native Bazzite Host Wrappers in ${ROOT}/bin/ ==="
cat <<'EOF' > "${ROOT}/bin/autosr-env.sh"
#!/usr/bin/env bash
export AUTOSR_ROOT="${HOME}/Linux-Auto-SR"
export XILINX_XRT="${AUTOSR_ROOT}/native_sdk/xrt"
export AUTOSR_VAIP_CONFIG="${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
export LD_LIBRARY_PATH="${AUTOSR_ROOT}/native_sdk/ryzenai/deployment/lib:${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:${XILINX_XRT}/lib:${AUTOSR_ROOT}/native_sdk/deps_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="${XILINX_XRT}/bin:${AUTOSR_ROOT}/bin:${PATH}"
EOF
chmod +x "${ROOT}/bin/autosr-env.sh"

cat <<'EOF' > "${ROOT}/bin/autosr-xrt-smi"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec "${XILINX_XRT}/bin/unwrapped/xrt-smi" "$@"
EOF
chmod +x "${ROOT}/bin/autosr-xrt-smi"

cat <<'EOF' > "${ROOT}/bin/autosr-unified-live"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec ${HOME}/Linux-Auto-SR/bin/autosr_unified_live.bin "$@"
EOF
chmod +x "${ROOT}/bin/autosr-unified-live"

cat <<'EOF' > "${ROOT}/bin/autosr-dmabuf-daemon"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec ${HOME}/Linux-Auto-SR/bin/autosr_dmabuf_daemon.bin "$@"
EOF
chmod +x "${ROOT}/bin/autosr-dmabuf-daemon"

cat <<'EOF' > "${ROOT}/bin/autosr-npu-daemon"
#!/usr/bin/env bash
source ${HOME}/Linux-Auto-SR/bin/autosr-env.sh
exec ${HOME}/Linux-Auto-SR/bin/autosr_dmabuf_daemon.bin "$@"
EOF
chmod +x "${ROOT}/bin/autosr-npu-daemon"

echo "=== [4/4] STOPPING Distrobox & Verifying 100% NATIVE BAZZITE HOST Execution ==="
if command -v podman >/dev/null 2>&1; then
  podman stop autosr-npu >/dev/null 2>&1 || true
  echo "--- Active podman containers (MUST BE EMPTY!) ---"
  podman ps || true
fi
echo "--- Native Host ldd check on autosr_dmabuf_daemon.bin & autosr_unified_live.bin ---"
source "${ROOT}/bin/autosr-env.sh"
for _bin in "${ROOT}/bin/autosr_dmabuf_daemon.bin" "${ROOT}/bin/autosr_unified_live.bin"; do
  _ldd_out="$(ldd "${_bin}")"
  echo "${_ldd_out}" | grep -E "not found|onnxruntime|xrt|vulkan" || true
  if echo "${_ldd_out}" | grep -q "not found"; then
    echo "ERROR: Missing shared library dependency in ${_bin}!" >&2
    exit 1
  fi
done
echo "--- Native Host xrt-smi examine (ZERO Distrobox!) ---"
"${ROOT}/bin/autosr-xrt-smi" examine
REMOTE_EOF
echo "=== NATIVE BAZZITE HOST SDK READY ==="
