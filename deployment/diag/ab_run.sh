#!/usr/bin/env bash
# ab_run.sh — A/B прогон: вкл/выкл апскейла с замерами частот и телеметрии.
# Правит И глобальный, И per-game cfg (per-game переопределяет глобальный).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_752590.cfg"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
set_enabled() {
  local v="$1"
  sed -i "s/^enabled=.*/enabled=$v/" "$CFG"
  [ -f "$PG" ] && sed -i "s/^enabled=.*/enabled=$v/" "$PG"
}
step() { # step <enabled> <label> <settle> <secs>
  set_enabled "$1"
  sleep "$3"
  python3 "$P" "$2" "$4" 2
}
step 1 on1 20 45
step 0 off1 20 45
step 1 on2 20 45
echo "AB_DONE"
