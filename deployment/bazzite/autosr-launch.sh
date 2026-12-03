#!/usr/bin/env bash
# Opt-in Native Bazzite Host Steam/Game Launcher for Linux Auto SR (720p -> 1080p)
# 100% NATIVE BAZZITE HOST — ZERO Distrobox at runtime, ZERO rootfs changes!
# All files live strictly inside $HOME/Linux-Auto-SR.
#
# Steam Launch Options:
#   $HOME/Linux-Auto-SR/bin/autosr-launch %command%
# Optional env vars:
#   LINUX_AUTOSR_PROFILE=quality|perf   (default: quality = s2d_c64b2_m4 9.56ms F8 60FPS; perf = s2d_c64b1_m4 8.35ms F8 / 120Hz)
#   LINUX_AUTOSR_RENDER_RES=1280x720    (set 'off' to disable virtualization)
set -euo pipefail

BASE="${AUTOSR_BASE_DIR:-${HOME}/Linux-Auto-SR}"
SOCK="${LINUX_AUTOSR_SOCK:-${BASE}/run/autosr.sock}"
PROFILE="${LINUX_AUTOSR_PROFILE:-quality}"
DAEMON_LOG="${BASE}/run/autosr_daemon.log"
PROFILE_FILE="${BASE}/run/daemon_profile"

mkdir -p "${BASE}/run" "${BASE}/runtime/vaip_cache"

# Auto-start (or restart if profile changed!) the 100% native Bazzite host XDNA 2 NPU daemon (ZERO Distrobox!)
NEED_START=0
if ! pgrep -f "autosr_dmabuf_daemon.bin" >/dev/null 2>&1; then
    NEED_START=1
elif [ ! -S "${SOCK}" ]; then
    NEED_START=1
elif [ -f "${PROFILE_FILE}" ] && [ "$(cat "${PROFILE_FILE}" 2>/dev/null || true)" != "${PROFILE}" ]; then
    pkill -f "autosr_dmabuf_daemon.bin" >/dev/null 2>&1 || true
    sleep 0.3
    NEED_START=1
fi

if [ "${NEED_START}" -eq 1 ]; then
    rm -f "${SOCK}"
    printf "%s\n" "${PROFILE}" > "${PROFILE_FILE}"
    nohup "${BASE}/bin/autosr-dmabuf-daemon" --profile "${PROFILE}" --sock "${SOCK}" \
        >"${DAEMON_LOG}" 2>&1 </dev/null &
    # Wait up to 25s for cold VAIP XCLBIN compile & race-free atomic socket rename
    for _ in $(seq 1 250); do
        [ -S "${SOCK}" ] && break
        sleep 0.1
    done
fi

# If installed as a user implicit Vulkan layer (recommended for Steam + Faugus/UMU pressure-vessel!),
# LINUX_AUTOSR_ENABLE=1 activates it ONCE automatically without setting VK_INSTANCE_LAYERS (avoids double-load!).
if [ ! -f "${HOME}/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json" ]; then
    export VK_ADD_LAYER_PATH="${BASE}/vulkan_layer:${VK_ADD_LAYER_PATH:-}"
    export VK_INSTANCE_LAYERS="VK_LAYER_LINUX_autosr${VK_INSTANCE_LAYERS:+:$VK_INSTANCE_LAYERS}"
fi
export LINUX_AUTOSR_ENABLE=1
export LINUX_AUTOSR_SOCK="${SOCK}"
export LINUX_AUTOSR_RENDER_RES="${LINUX_AUTOSR_RENDER_RES:-1280x720}"
export LINUX_AUTOSR_SHADER_DIR="${BASE}/repo/deployment/gamescope/shaders"

exec "$@"
