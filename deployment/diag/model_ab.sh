#!/usr/bin/env bash
# model_ab.sh — масштаб ли потеря FPS от времени NPU: c64b1 (7.9мс) vs c64b2 (~9.5мс).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
UNIT="$HOME/.config/systemd/user/linux-autosr-daemon.service"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
M1="s2d_c64b1_m4_pureconv_xint8_u8io.onnx"
M2="s2d_c64b2_m4_pureconv_xint8_u8io.onnx"
cp "$UNIT" "$UNIT.bak_modelab"
restore() {
  cp "$UNIT.bak_modelab" "$UNIT"
  systemctl --user daemon-reload
  systemctl --user restart linux-autosr-daemon.service
  sleep 8
  echo "restored: $(systemctl --user is-active linux-autosr-daemon.service)"
}
trap restore EXIT

# игра должна быть с enabled=1
for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
  [ -f "$F" ] && sed -i "s/^enabled=.*/enabled=1/" "$F"
done
sleep 3

sed -i "s|$M1|$M2|" "$UNIT"
systemctl --user daemon-reload
systemctl --user restart linux-autosr-daemon.service
sleep 12
echo "model2_online=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('daemon_online'))")"
echo "npu_ms_now=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('last_npu_ms'))")"
python3 "$P" model_c64b2 45 2
echo "MODEL_AB_DONE"
