#!/usr/bin/env bash
# Install (and optionally build) the Linux Auto SR Decky Loader 3.x plugin on Bazzite Linux.
# Uses pre-built dist/index.js when present (zero Node/npm required on Bazzite!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6 || echo "/home/${TARGET_USER}")"
PLUGIN_ROOT="${TARGET_HOME}/homebrew/plugins"
PLUGIN_DST="${PLUGIN_ROOT}/linux-autosr"

if [ ! -s "${SCRIPT_DIR}/dist/index.js" ]; then
  echo "=== [1/3] Building Decky Loader 3.x frontend bundle (dist/index.js) ==="
  if command -v pnpm >/dev/null 2>&1; then
    (cd "${SCRIPT_DIR}" && pnpm install && pnpm run build)
  elif command -v npm >/dev/null 2>&1; then
    (cd "${SCRIPT_DIR}" && npm install && npm run build)
  else
    echo "[ERROR] dist/index.js missing and neither pnpm nor npm is installed." >&2
    exit 1
  fi
else
  echo "=== [1/3] Using pre-built Decky frontend bundle (dist/index.js) ==="
fi

echo "=== [2/3] Installing plugin files into ${PLUGIN_DST} ==="
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if [ -d "${PLUGIN_ROOT}" ] && [ ! -w "${PLUGIN_ROOT}" ]; then
    SUDO="sudo"
  elif [ -d "${PLUGIN_DST}" ] && [ ! -w "${PLUGIN_DST}" ]; then
    SUDO="sudo"
  fi
fi

${SUDO} mkdir -p "${PLUGIN_DST}/dist"
${SUDO} cp -f "${SCRIPT_DIR}/plugin.json" "${PLUGIN_DST}/"
${SUDO} cp -f "${SCRIPT_DIR}/package.json" "${PLUGIN_DST}/"
${SUDO} cp -f "${SCRIPT_DIR}/main.py" "${PLUGIN_DST}/"
${SUDO} cp -f "${SCRIPT_DIR}/LICENSE" "${PLUGIN_DST}/"
${SUDO} cp -f "${SCRIPT_DIR}/README.md" "${PLUGIN_DST}/"
${SUDO} cp -f "${SCRIPT_DIR}/dist/index.js" "${PLUGIN_DST}/dist/"

# Match Decky Loader exact ownership conventions (root:root dir & plugin.json, user-owned runtime files)
${SUDO} chown -R "${TARGET_USER}:${TARGET_USER}" "${PLUGIN_DST}"
${SUDO} chown root:root "${PLUGIN_DST}" "${PLUGIN_DST}/plugin.json"
${SUDO} chmod 755 "${PLUGIN_DST}" "${PLUGIN_DST}/dist"
${SUDO} chmod 644 "${PLUGIN_DST}/plugin.json" "${PLUGIN_DST}/package.json" "${PLUGIN_DST}/main.py" "${PLUGIN_DST}/LICENSE" "${PLUGIN_DST}/README.md" "${PLUGIN_DST}/dist/index.js"

echo "=== [3/3] Restarting Decky plugin_loader.service ==="
if systemctl is-active --quiet plugin_loader 2>/dev/null || systemctl list-unit-files plugin_loader.service >/dev/null 2>&1; then
  ${SUDO} systemctl restart plugin_loader
fi
echo "Installed Linux Auto SR into ${PLUGIN_DST}!"
