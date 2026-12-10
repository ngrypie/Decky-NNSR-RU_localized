#!/usr/bin/env bash
# cfgab.sh — конфигурационная абляция: меняет res_gain / pacing_mode / enabled и меряет.
# usage: cfgab.sh <label> <gain> <pacing> [secs]
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_752590.cfg"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
LABEL="$1"; GAIN="$2"; PACING="$3"; SECS="${4:-40}"
for F in "$CFG" "$PG"; do
  [ -f "$F" ] || continue
  sed -i "s/^enabled=.*/enabled=1/" "$F"
  sed -i "s/^res_gain=.*/res_gain=$GAIN/" "$F"
  sed -i "s/^pacing_mode=.*/pacing_mode=$PACING/" "$F"
done
sleep 15
python3 "$P" "$LABEL" "$SECS" 2
echo "CFGAB_DONE $LABEL gain=$GAIN pacing=$PACING"
