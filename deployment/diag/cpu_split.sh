#!/usr/bin/env bash
# cpu_split.sh — замер CPU% процессов в состояниях on/off (игра CPU-bound, проверяем конкуренцию).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_752590.cfg"
set_state() {
  local v="$1"
  for F in "$CFG" "$PG"; do
    [ -f "$F" ] || continue
    sed -i "s/^enabled=.*/enabled=$v/" "$F"
  done
  sleep 6
}
sample() { # sample <label> <secs>
  local label="$1" secs="$2"
  local f="$RUN/measurements/cpu_${label}_$(date +%H%M%S).txt"
  : > "$f"
  local end=$(( $(date +%s) + secs ))
  while [ "$(date +%s)" -lt "$end" ]; do
    top -b -n 1 | grep -E "APlague|autosr_dmabuf|mangoapp|gamescope|Xwayland|wineserver" >> "$f"
    echo "---" >> "$f"
    sleep 2
  done
  echo "SAVED $f"
}
set_state 1; sample on 24
set_state 0; sample off 24
set_state 1; sleep 4
echo CPU_SPLIT_DONE
