#!/usr/bin/env bash
# daemon_nice_ab.sh — влияет ли CPU-приоритет демона (nice=-15 + spin) на FPS игры?
# 1) baseline on-замер; 2) renice всех потоков демона на +15; 3) повторный замер.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
CFG="$RUN/decky_live.cfg"
PG="$RUN/per_game/app_752590.cfg"
for F in "$CFG" "$PG"; do
  [ -f "$F" ] && sed -i "s/^enabled=.*/enabled=1/" "$F"
done
sleep 10

daemon_pid() { pgrep -f autosr_dmabuf_daemon.bin | head -1; }
renice_all() { # renice_all <nice>
  local n="$1"
  for round in 1 2 3; do
    local DP; DP=$(daemon_pid)
    [ -z "$DP" ] && return
    for tid in $(ls /proc/$DP/task 2>/dev/null); do
      echo 1111 | sudo -S -p "" renice -n "$n" -p "$tid" >/dev/null 2>&1
    done
    sleep 3
  done
}
cpu_sample() { # cpu_sample <label> — 3 замера /proc stat демона
  local DP; DP=$(daemon_pid)
  [ -z "$DP" ] && { echo "no daemon"; return; }
  local a b
  a=$(awk '{print $14+$15}' /proc/$DP/stat)
  sleep 2
  b=$(awk '{print $14+$15}' /proc/$DP/stat)
  echo "daemon_cpu_main_plus_all_threads_approx: delta_jiffies=$b-$a (2s)"
  # точнее: сумма по всем потокам
  local s1 s2
  s1=0; s2=0
  for tid in $(ls /proc/$DP/task); do
    s1=$((s1 + $(awk '{print $14+$15}' /proc/$DP/task/$tid/stat)))
  done
  sleep 2
  for tid in $(ls /proc/$DP/task); do
    s2=$((s2 + $(awk '{print $14+$15}' /proc/$DP/task/$tid/stat)))
  done
  echo "daemon_cpu_all_tids: $(( (s2 - s1) / 2 ))% of one core (jiffies/s /2 => %)"
}

echo "=== BASELINE (daemon nice=-15) ==="
cpu_sample base
python3 "$P" nice_base 40 2

echo "=== RENICE +15 ==="
renice_all 15
DP=$(daemon_pid)
echo "current nice values:"
for tid in $(ls /proc/$DP/task | head -6); do awk '{print $19}' /proc/$DP/task/$tid/stat; done | sort | uniq -c
cpu_sample reniced
python3 "$P" nice_renice 40 2

echo "=== RESTORE (restart daemon) ==="
systemctl --user restart linux-autosr-daemon.service
sleep 10
echo NICE_AB_DONE
