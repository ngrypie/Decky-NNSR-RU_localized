#!/usr/bin/env bash
# contention_ab.sh — замедляет ли САМА активность NPU чужой процесс?
# Игра с ВЫКЛ апскейлом (bypass) + фоновый NPU-load-client.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
B="$HOME/Linux-Auto-SR/build_tmp"
M="$RUN/measurements"

# 1. игра: апскейл ВЫКЛ
for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
  [ -f "$F" ] && sed -i "s/^enabled=.*/enabled=0/" "$F"
done
sleep 8
python3 "$P" cont_base 30 2

# 2. фоновая NPU-нагрузка (55с), замер игры + CPU демона внутри
"$B/npu_load_client" 55 > "$M/npu_load_out.txt" 2>&1 &
LOAD_PID=$!
sleep 6
# параллельно мэрим CPU% демона (развести NPU-конкуренцию vs CPU bounce-copy)
( end=$(( $(date +%s) + 40 )); : > "$M/daemon_cpu_load.txt"
  while [ "$(date +%s)" -lt "$end" ]; do
    DP=$(pgrep -f autosr_dmabuf_daemon.bin | head -1)
    [ -n "$DP" ] && top -b -n 1 -p "$DP" | tail -1 >> "$M/daemon_cpu_load.txt"
    sleep 2
  done ) &
CPUMON_PID=$!
python3 "$P" cont_load 40 2
wait "$LOAD_PID" 2>/dev/null
kill "$CPUMON_PID" 2>/dev/null
echo "=== NPU LOAD CLIENT ==="
cat "$M/npu_load_out.txt"
echo "=== DAEMON CPU during load ==="
awk '{print $9}' "$M/daemon_cpu_load.txt" | sort -n | uniq -c | tail -8

# 3. вернуть enabled=1
for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
  [ -f "$F" ] && sed -i "s/^enabled=.*/enabled=1/" "$F"
done
echo CONTENTION_AB_DONE
