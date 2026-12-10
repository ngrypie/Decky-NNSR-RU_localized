#!/usr/bin/env bash
# smoke_all.sh — smoke-протокол слитой opt/all-сборки (duty × fold-snapshot × direct-composite).
# Пункты ревьюера: 2 (full-регрессия), 3 (half-стресс), 4 (3q+captures), 6 (daemon-offline), 5 (hot-switch через cfg).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"

set_mode() {
  local m="$1"
  for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
    [ -f "$F" ] || continue
    if grep -q "^npu_duty_mode=" "$F"; then
      sed -i "s/^npu_duty_mode=.*/npu_duty_mode=$m/" "$F"
    else
      echo "npu_duty_mode=$m" >> "$F"
    fi
  done
}
tel() { python3 -c "import json;d=json.load(open('$RUN/telemetry.json'));print(d.get('$1'))"; }
game_alive() { pgrep -fc 'A Plague Tale' 2>/dev/null || echo 0; }

echo "== 1) full: регрессия базового пути =="
set_mode full; sleep 6
tf=$(tel total_frames); pf=$(tel policy_skipped_frames)
python3 "$P" smoke_full 30 2
echo "FULL total_delta=$(( $(tel total_frames) - tf )) skipped_delta=$(( $(tel policy_skipped_frames) - pf )) (ожидаем skipped=0)"

echo "== 2) half: стресс policy-кадров =="
set_mode half; sleep 6
tf=$(tel total_frames); pf=$(tel policy_skipped_frames); sf=$(tel skipped_pre_frames)
python3 "$P" smoke_half 30 2
echo "HALF total_delta=$(( $(tel total_frames) - tf )) skipped_delta=$(( $(tel policy_skipped_frames) - pf )) skippedpre_delta=$(( $(tel skipped_pre_frames) - sf ))"

echo "== 3) daemon-offline при half =="
systemctl --user stop linux-autosr-daemon.service
sleep 12
echo "GAME_ALIVE_OFFLINE=$(game_alive) DAEMON_ONLINE=$(tel daemon_online)"
systemctl --user start linux-autosr-daemon.service
sleep 10
echo "GAME_ALIVE_AFTER=$(game_alive) DAEMON_ONLINE=$(tel daemon_online)"
python3 "$P" smoke_half_after 20 2

echo "== 4) 3q + captures (policy-кадры с direct-composite) =="
set_mode 3q; sleep 6
CAPDIR="$HOME/Linux-Auto-SR/debug_captures"
OUT="$RUN/measurements/smoke_captures"; mkdir -p "$OUT"
for i in 1 2 3 4; do
  id=$(grep "^capture_id=" "$RUN/decky_live.cfg" | cut -d= -f2); id=$((id + 1))
  sed -i "s/^capture_id=.*/capture_id=$id/" "$RUN/decky_live.cfg"
  sleep 2
  cp "$CAPDIR"/cap_${id}_*.ppm "$OUT/" 2>/dev/null || true
done
echo "CAPS=$(ls "$OUT" | wc -l)"

echo "== 5) возврат full + capture_id=1 =="
set_mode full
sed -i "s/^capture_id=.*/capture_id=1/" "$RUN/decky_live.cfg"
echo "GAME_ALIVE_END=$(game_alive) DUTY=$(tel npu_duty_mode)"
echo SMOKE_ALL_DONE
