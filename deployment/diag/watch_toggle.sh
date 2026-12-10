#!/usr/bin/env bash
# watch_toggle.sh — проверить, что правка per-game cfg доходит до слоя.
# usage: watch_toggle.sh <0|1> [appid]
set -uo pipefail
V="${1:-0}"; APP="${2:-752590}"
RUN="$HOME/Linux-Auto-SR/run"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_$APP.cfg"
sed -i "s/^enabled=.*/enabled=$V/" "$CFG"
[ -f "$PG" ] && sed -i "s/^enabled=.*/enabled=$V/" "$PG"
for i in 1 2 3 4 5 6 7 8; do
  sleep 2
  C=$(grep '^enabled=' "$PG" 2>/dev/null | tr -d '\n')
  T=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('upscaling_enabled'))")
  F=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('fps'))")
  echo "t=$i pergame_cfg=$C telemetry_upscaling=$T fps=$F"
done
