#!/usr/bin/env bash
# daemon_off_ab.sh — абляция: слой ВКЛ (enabled=1), демон NPU ОСТАНОВЛЕН.
# Мерьт стоимость GPU-работы слоя без NPU/IPC.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_752590.cfg"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
for F in "$CFG" "$PG"; do
  [ -f "$F" ] || continue
  sed -i "s/^enabled=.*/enabled=1/;s/^res_gain=.*/res_gain=1.5/;s/^pacing_mode=.*/pacing_mode=zero_lag/" "$F"
done
sleep 3
systemctl --user stop linux-autosr-daemon.service
sleep 6
echo "daemon_online=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('daemon_online'))")"
python3 "$P" daemonoff 40 2
systemctl --user start linux-autosr-daemon.service
sleep 8
echo "daemon_online=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('daemon_online'))")"
python3 "$P" daemonback 20 2
echo "DAEMON_OFF_AB_DONE"
