#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-user@bazzite-handheld}"
REMOTE="${HOME}/Linux-Auto-SR"
REPO="/mnt/d/Bazzite-NPU"

echo "=== [1/4] Syncing xax60 NHWC u8io.onnx, io_quant.json, and Decky main.py to ${HOST} ==="
rsync -az "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx" \
          "${REPO}/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.io_quant.json" \
          "${HOST}:${REMOTE}/repo/deployment/onnx/npu_u8io/"
rsync -az "${REPO}/deployment/decky_plugin/main.py" "${HOST}:${REMOTE}/repo/deployment/decky_plugin/main.py"
ssh -o BatchMode=yes "${HOST}" "cp -f ${REMOTE}/repo/deployment/decky_plugin/main.py ${HOME}/homebrew/plugins/linux-autosr/main.py 2>/dev/null || echo 'Note: Decky plugin dir requires sudo install_local_decky.sh in M4'"

echo "=== [2/4] Verifying VitisAI Single-Subgraph (AUTOSR_ORT_PROFILE=1) + Unified Live on XAX ==="
ssh -o BatchMode=yes "${HOST}" bash -s <<'EOF'
set -euo pipefail
ROOT="${HOME}/Linux-Auto-SR"
source "${ROOT}/bin/autosr-env.sh"

systemctl --user stop linux-autosr-daemon.service || true
rm -f "${ROOT}/results/ort_profile"*.json

MODEL="${ROOT}/repo/deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx"
QJSON="${MODEL%.onnx}.io_quant.json"
TEST_PPM="${ROOT}/repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
PRE_SPV="${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_pre_s2d_u8.comp.spv"
COMP_SPV="${ROOT}/repo/deployment/gamescope/shaders/cs_autosr_composite_u8_d2s.comp.spv"

AUTOSR_ORT_PROFILE=1 "${ROOT}/bin/npu_ort_engine.bin" bench "${MODEL}" "${ROOT}/runtime/vaip_cache" "${ROOT}/results/xax60_idle_bench.json" 100

python3 - <<'PYEOF'
import glob, json, os
from pathlib import Path
files = sorted(glob.glob("${HOME}/Linux-Auto-SR/results/ort_profile*.json"))
dpu_sgs, cpu_ops = set(), []
for f in files:
    for ev in json.loads(Path(f).read_text()):
        if isinstance(ev, dict) and ev.get("cat") == "Node":
            prov = ev.get("args", {}).get("provider", "")
            op = ev.get("args", {}).get("op_name", "")
            if prov == "VitisAIExecutionProvider":
                dpu_sgs.add(ev.get("name", ""))
            elif prov == "CPUExecutionProvider":
                cpu_ops.append((op, ev.get("name", "")))
    os.unlink(f)
print(f"[ORT PROFILE] dpu_subgraph_count={len(dpu_sgs)} ({sorted(dpu_sgs)}), cpu_fallback_ops={len(cpu_ops)} {cpu_ops[:5]}")
assert len(dpu_sgs) == 1, f"Expected 1 DPU subgraph, got {dpu_sgs}"
assert len(cpu_ops) == 0, f"Expected 0 CPU fallback ops, got {cpu_ops}"
PYEOF

read -r INV_S IN_ZP OUT_S OUT_ZP <<< "$(python3 -c '
import json, sys
q = json.load(open(sys.argv[1]))
print(q["input_quant"]["inv_scale"], q["input_quant"]["zero_point"], q["output_quant"]["scale"], q["output_quant"]["zero_point"])
' "${QJSON}")"

"${ROOT}/bin/autosr-unified-live" \
  --model "${MODEL}" \
  --pre-spv "${PRE_SPV}" \
  --comp-spv "${COMP_SPV}" \
  --src-w 1280 --src-h 720 --dst-w 1920 --dst-h 1080 --r-down 2 --r-up 3 --luma-only 0 \
  --in-inv-scale "${INV_S}" --in-zp "${IN_ZP}" --out-scale "${OUT_S}" --out-zp "${OUT_ZP}" \
  --in-ppm "${TEST_PPM}" \
  --out-ppm "${ROOT}/results/ally_unified_xax60_720p_1080p.ppm" \
  --warmup 15 --iters 150 \
  --cache-dir "${ROOT}/runtime/vaip_cache" \
  --out-json "${ROOT}/results/unified_native_xax60_720p.json"

echo "=== [3/4] Updating systemd service default profile to balanced (routes to xax60 flagship) & starting ==="
sed -i 's/--profile nano/--profile balanced/g' "${HOME}/.config/systemd/user/linux-autosr-daemon.service" || true
systemctl --user daemon-reload
systemctl --user start linux-autosr-daemon.service
sleep 2
cat "${ROOT}/run/autosr_daemon.log"
podman ps -q
EOF

echo "=== [4/4] Pulling xax60_idle_bench.json & unified_native_xax60_720p.json locally ==="
rsync -az "${HOST}:${REMOTE}/results/xax60_idle_bench.json" "${REPO}/results/ally_x_hardware/"
rsync -az "${HOST}:${REMOTE}/results/unified_native_xax60_720p.json" "${REPO}/results/ally_x_hardware/"
