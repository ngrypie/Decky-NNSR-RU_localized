#!/usr/bin/env bash
# Decky-NNSR (Linux Auto SR) — One-Command Native Bazzite Installer
# Target: ROG Xbox Ally X & AMD Ryzen AI (XDNA 2 NPU + Radeon 890M) Handhelds on Bazzite Linux
#
# Usage on Bazzite Desktop / Terminal:
#   git clone https://github.com/nobrainmonkey/Decky-NNSR.git
#   cd Decky-NNSR && bash install.sh
#
# Runtime Hygiene:
#   - Zero modifications to Bazzite's immutable ostree rootfs (everything lives in ~/Linux-Auto-SR)
#   - Zero running Podman/Distrobox containers at runtime (podman ps is empty!)
#   - TDP-safe default automatic NPU DPM (~1-2W active, D3hot ~0W idle/bypass)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6 || echo "/home/${TARGET_USER}")"
BASE_DIR="${AUTOSR_BASE_DIR:-${TARGET_HOME}/Linux-Auto-SR}"
REPO_DST="${BASE_DIR}/repo"

echo "=================================================================="
echo " Установщик Decky-NNSR — супер-разрешение 720p -> 1080p на NPU AMD XDNA 2"
echo " Пользователь      : ${TARGET_USER}"
echo " Каталог установки : ${BASE_DIR}"
echo "=================================================================="

mkdir -p \
  "${BASE_DIR}/bin" \
  "${BASE_DIR}/run/per_game" \
  "${BASE_DIR}/vulkan_layer" \
  "${BASE_DIR}/runtime/vaip_cache" \
  "${BASE_DIR}/results" \
  "${BASE_DIR}/debug_captures" \
  "${TARGET_HOME}/.local/share/vulkan/implicit_layer.d"

# 1. Sync repository into ~/Linux-Auto-SR/repo if running from a separate clone directory
if [ "$(realpath "${SCRIPT_DIR}")" != "$(realpath -m "${REPO_DST}")" ]; then
  echo "=== [1/5] Синхронизация репозитория и обученных XINT8-весов в ${REPO_DST} ==="
  mkdir -p "${REPO_DST}"
  rsync -a --delete --exclude '.git' --exclude 'node_modules' "${SCRIPT_DIR}/" "${REPO_DST}/"
else
  echo "=== [1/5] Репозиторий уже находится в ${REPO_DST} ==="
fi

# 2. Install prebuilt libc.so.6-only Vulkan Swapchain Layer + Implicit Layer Manifest
echo "=== [2/5] Установка VK_LAYER_LINUX_autosr (zero-copy Vulkan-слой 720p -> 1080p) ==="
PREBUILT_SO="${REPO_DST}/prebuilt/linux-x86_64/libVkLayer_linux_autosr.so"
if [ -s "${PREBUILT_SO}" ]; then
  cp -f "${PREBUILT_SO}" "${BASE_DIR}/vulkan_layer/libVkLayer_linux_autosr.so"
  chmod 755 "${BASE_DIR}/vulkan_layer/libVkLayer_linux_autosr.so"
  # Drop stale warning file that may hold text written by a previous layer version
  rm -f "${BASE_DIR}/run/last_warning.txt"
else
  echo "[ОШИБКА] Отсутствует ${PREBUILT_SO}" >&2
  exit 1
fi

cat <<EOF > "${TARGET_HOME}/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json"
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_LINUX_autosr",
    "type": "GLOBAL",
    "library_path": "${BASE_DIR}/vulkan_layer/libVkLayer_linux_autosr.so",
    "api_version": "1.3.275",
    "implementation_version": "1",
    "description": "Decky-NNSR (Linux Auto SR) — AMD XDNA 2 NPU Zero-Copy Upscaling Vulkan Layer",
    "disable_environment": {
      "LINUX_AUTOSR_DISABLE": "1"
    }
  }
}
EOF

# 3. Build / Extract 100% Native Host XDNA 2 SDK & Daemon (Zero Runtime Containers!)
echo "=== [3/5] Проверка нативного XDNA 2 NPU SDK и демона на хосте ==="
SDK_DIR="${BASE_DIR}/native_sdk"
NEED_SDK_BUILD=0
if [ ! -x "${BASE_DIR}/bin/autosr_dmabuf_daemon.bin" ] || [ ! -d "${SDK_DIR}/ryzenai" ]; then
  NEED_SDK_BUILD=1
fi

if [ "${NEED_SDK_BUILD}" -eq 1 ]; then
  XRT_ZIP=""
  RAI_DEB=""
  for SEARCH_DIR in "${BASE_DIR}/downloads" "${TARGET_HOME}/Downloads" "${SCRIPT_DIR}"; do
    [ -z "${XRT_ZIP}" ] && [ -f "${SEARCH_DIR}/RAI_1.9_Linux_NPU_XRT.zip" ] && XRT_ZIP="${SEARCH_DIR}/RAI_1.9_Linux_NPU_XRT.zip" || true
    [ -z "${RAI_DEB}" ] && [ -f "${SEARCH_DIR}/ryzen-ai-runtime_1.9.0-1_amd64.deb" ] && RAI_DEB="${SEARCH_DIR}/ryzen-ai-runtime_1.9.0-1_amd64.deb" || true
  done

  if command -v distrobox >/dev/null 2>&1 && (distrobox list 2>/dev/null | grep -q "autosr-npu" || { [ -n "${XRT_ZIP}" ] && [ -n "${RAI_DEB}" ]; }); then
    echo "  -> Extracting self-contained Native Host XDNA 2 SDK via one-time build container..."
    if ! distrobox list 2>/dev/null | grep -q "autosr-npu"; then
      distrobox create --yes --name autosr-npu --image ubuntu:24.04 \
        --additional-flags "--device=/dev/accel/accel0 --device=/dev/dri --group-add=video"
    fi

    distrobox enter autosr-npu -- bash -lc "
      set -euo pipefail
      if [ ! -d /opt/amd/ryzenai/1.9.0 ] && [ -n '${XRT_ZIP}' ] && [ -n '${RAI_DEB}' ]; then
        sudo apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake ninja-build unzip libvulkan-dev glslang-tools libdrm-dev
        TMPD=\$(mktemp -d)
        unzip -q '${XRT_ZIP}' -d \"\${TMPD}\"
        echo \"ryzen-ai-runtime ryzen-ai-runtime/accepted-amd-eula boolean true\" | sudo debconf-set-selections
        sudo apt-get install -y \"\${TMPD}\"/*xrt*.deb \"${RAI_DEB}\"
        rm -rf \"\${TMPD}\"
      else
        sudo apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake libvulkan-dev
      fi

      mkdir -p '${SDK_DIR}/xrt' '${SDK_DIR}/ryzenai/deployment' '${SDK_DIR}/deps_lib'
      cmake -S '${REPO_DST}/deployment/gfx_pipeline' -B '${BASE_DIR}/build/gfx_pipeline' -DCMAKE_BUILD_TYPE=Release
      cmake --build '${BASE_DIR}/build/gfx_pipeline' -j\$(nproc) --target autosr_unified_live autosr_dmabuf_daemon npu_ort_engine
      cp -f '${BASE_DIR}/build/gfx_pipeline/autosr_unified_live' '${BASE_DIR}/bin/autosr_unified_live.bin'
      cp -f '${BASE_DIR}/build/gfx_pipeline/autosr_dmabuf_daemon' '${BASE_DIR}/bin/autosr_dmabuf_daemon.bin'
      cp -f '${BASE_DIR}/build/gfx_pipeline/npu_ort_engine' '${BASE_DIR}/bin/npu_ort_engine.bin'
      rm -rf '${BASE_DIR}/build'

      rsync -a --delete /opt/xilinx/xrt/bin '${SDK_DIR}/xrt/'
      rsync -a --delete /opt/xilinx/xrt/lib '${SDK_DIR}/xrt/'
      [ -d /opt/xilinx/xrt/amdxdna ] && rsync -a --delete /opt/xilinx/xrt/amdxdna '${SDK_DIR}/xrt/' || true
      [ -d /opt/xilinx/xrt/share ] && rsync -a --delete /opt/xilinx/xrt/share '${SDK_DIR}/xrt/' || true
      rsync -a --delete /opt/amd/ryzenai/1.9.0/deployment/lib '${SDK_DIR}/ryzenai/deployment/'
      rsync -a --delete /opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64 '${SDK_DIR}/ryzenai/'

      python3 - <<'PYEOF'
import os, re, shutil, subprocess
from pathlib import Path
base = Path('${BASE_DIR}')
sdk = base / 'native_sdk'
deps_dir = sdk / 'deps_lib'
deps_dir.mkdir(parents=True, exist_ok=True)
CORE = ('libc.so','libm.so','libdl.so','libpthread.so','librt.so','libresolv.so','ld-linux','linux-vdso','libstdc++.so','libgcc_s.so','libvulkan.so','libdrm','libX11','libxcb','libwayland','libGL','libEGL','libgbm','libudev')
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = f\"{sdk}/ryzenai/deployment/lib:{sdk}/xrt/lib:{sdk}/ryzenai/voe-4.0-linux_x86_64:{deps_dir}\"
targets = [p for b in (sdk/'xrt/lib', sdk/'xrt/bin/unwrapped', sdk/'ryzenai/deployment/lib', sdk/'ryzenai/voe-4.0-linux_x86_64') if b.exists() for p in b.rglob('*') if p.is_file() and ('.so' in p.name or os.access(p, os.X_OK))]
targets += [base/'bin/autosr_unified_live.bin', base/'bin/autosr_dmabuf_daemon.bin', base/'bin/npu_ort_engine.bin']
for _ in range(3):
    added = 0
    for t in list(targets) + list(deps_dir.glob('*.so*')):
        out = subprocess.run(['ldd', str(t)], env=env, capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.search(r'^\\s*(\\S+)\\s*=>\\s*(\\S+)', line)
            if m and m.group(2) != 'not' and os.path.exists(m.group(2)):
                soname, src = m.group(1), m.group(2)
                if str(sdk) not in src and not any(soname.startswith(p) for p in CORE):
                    dst = deps_dir / soname
                    if not dst.exists():
                        shutil.copy2(os.path.realpath(src), dst)
                        added += 1
    if added == 0:
        break
PYEOF
    " </dev/null

    # Immediately stop the build container so 0 containers run at runtime!
    podman stop autosr-npu >/dev/null 2>&1 || true
  else
    echo "  [ПРИМЕЧАНИЕ] Нативный SDK AMD Ryzen AI 1.9.0 ещё не развёрнут в ${SDK_DIR}."
    echo "         Чтобы включить аппаратное выполнение на NPU XDNA 2 при чистой установке Bazzite:"
    echo "         1) Скачайте официальные Linux-пакеты NPU AMD в ~/Downloads:"
    echo "            - RAI_1.9_Linux_NPU_XRT.zip"
    echo "            - ryzen-ai-runtime_1.9.0-1_amd64.deb"
    echo "         2) Запустите снова: bash ${REPO_DST}/install.sh"
  fi
fi

# 4. Write 100% Native Host Wrapper Scripts
echo "=== [4/5] Создание обёрток-загрузчиков нативного хоста в ${BASE_DIR}/bin ==="
cat <<EOF > "${BASE_DIR}/bin/autosr-env.sh"
#!/usr/bin/env bash
export AUTOSR_BASE_DIR="${BASE_DIR}"
export AUTOSR_ROOT="${BASE_DIR}"
export XILINX_XRT="\${AUTOSR_ROOT}/native_sdk/xrt"
export AUTOSR_VAIP_CONFIG="\${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
export LD_LIBRARY_PATH="\${AUTOSR_ROOT}/native_sdk/ryzenai/deployment/lib:\${AUTOSR_ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:\${XILINX_XRT}/lib:\${AUTOSR_ROOT}/native_sdk/deps_lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export PATH="\${XILINX_XRT}/bin:\${AUTOSR_ROOT}/bin:\${PATH}"
EOF
chmod +x "${BASE_DIR}/bin/autosr-env.sh"

cat <<EOF > "${BASE_DIR}/bin/autosr-xrt-smi"
#!/usr/bin/env bash
source "${BASE_DIR}/bin/autosr-env.sh"
exec "\${XILINX_XRT}/bin/unwrapped/xrt-smi" "\$@"
EOF
chmod +x "${BASE_DIR}/bin/autosr-xrt-smi"

cat <<EOF > "${BASE_DIR}/bin/autosr-unified-live"
#!/usr/bin/env bash
source "${BASE_DIR}/bin/autosr-env.sh"
exec "${BASE_DIR}/bin/autosr_unified_live.bin" "\$@"
EOF
chmod +x "${BASE_DIR}/bin/autosr-unified-live"

cat <<EOF > "${BASE_DIR}/bin/autosr-dmabuf-daemon"
#!/usr/bin/env bash
source "${BASE_DIR}/bin/autosr-env.sh"
exec "${BASE_DIR}/bin/autosr_dmabuf_daemon.bin" "\$@"
EOF
chmod +x "${BASE_DIR}/bin/autosr-dmabuf-daemon"

cp -f "${BASE_DIR}/bin/autosr-dmabuf-daemon" "${BASE_DIR}/bin/autosr-npu-daemon"
cp -f "${REPO_DST}/deployment/bazzite/autosr-launch.sh" "${BASE_DIR}/bin/autosr-launch"
chmod +x "${BASE_DIR}/bin/autosr-npu-daemon" "${BASE_DIR}/bin/autosr-launch"

if [ -x "${BASE_DIR}/bin/autosr_dmabuf_daemon.bin" ]; then
  mkdir -p "${TARGET_HOME}/.config/systemd/user"
  cat <<EOF > "${TARGET_HOME}/.config/systemd/user/linux-autosr-daemon.service"
[Unit]
Description=Decky-NNSR Native AMD XDNA 2 Zero-Copy NPU Daemon
After=default.target

[Service]
Type=simple
ExecStart=${BASE_DIR}/bin/autosr-dmabuf-daemon --profile quality --sock ${BASE_DIR}/run/autosr.sock
Restart=always
RestartSec=2
CPUWeight=1000
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload 2>/dev/null || true
  systemctl --user enable --now linux-autosr-daemon.service 2>/dev/null || true
fi

# 5. Install Pre-Built Decky Loader 3.x Plugin
echo "=== [5/5] Установка плагина меню быстрого доступа Decky Loader 3.x ==="
if [ -d "${TARGET_HOME}/homebrew" ]; then
  bash "${REPO_DST}/deployment/decky_plugin/install_local_decky.sh"
else
  echo "  [ПРИМЕЧАНИЕ] Decky Loader (~/homebrew) ещё не обнаружен. Сначала установите Decky Loader, затем выполните:"
  echo "         bash ${REPO_DST}/deployment/decky_plugin/install_local_decky.sh"
fi

echo ""
echo "=================================================================="
echo " Установка завершена!"
echo " - Откройте меню быстрого доступа Steam (...) -> Linux Auto SR"
echo " - Установите разрешение в игре 1280x720 (в окне или полноэкранном)"
echo " - Наслаждайтесь 60 FPS Quality (s2d_c64b2_m4) / 120Hz Perf (s2d_c64b1_m4) — супер-разрешение на NPU XDNA 2!"
echo "=================================================================="
