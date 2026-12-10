#!/usr/bin/env bash
# smoke_gate.sh — проверка duty v2 + гейта по pacing-режиму.
# Окна: auto/100, auto/66, auto/50, coherent_1f/50 (гейт), zero_lag/50 (гейт), возврат auto/50.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"

set_mode() { # $1=pacing $2=duty — пишем в global и per-game cfg
  for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
    [ -f "$F" ] || continue
    for kv in "pacing_mode=$1" "npu_duty_mode=$2"; do
      k="${kv%%=*}"; v="${kv#*=}"
      if grep -q "^$k=" "$F"; then sed -i "s|^$k=.*|$k=$v|" "$F"; else echo "$kv" >> "$F"; fi
    done
  done
}
window() { # $1=label $2=pacing $3=duty
  set_mode "$2" "$3"; sleep 6
  local tf pf
  tf=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('total_frames',0))")
  pf=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('policy_skipped_frames',0))")
  python3 "$P" "$1" 30 2 >/dev/null 2>&1
  python3 - "$tf" "$pf" <<'PY'
import json, sys
tf0, pf0 = int(sys.argv[1]), int(sys.argv[2])
d = json.load(open('/home/deck/Linux-Auto-SR/run/telemetry.json'))
dt = d.get('total_frames', 0) - tf0
dp = d.get('policy_skipped_frames', 0) - pf0
share = (100.0 * dp / dt) if dt else 0.0
print(f"RESULT duty={d.get('npu_duty_mode')} fps={d.get('fps')} p50={d.get('p50_ms')} "
      f"skipped={dp}/{dt}={share:.1f}% daemon={d.get('daemon_online')}")
PY
}

echo "== гейт duty по pacing-режиму =="
window g_auto_100 auto 100
window g_auto_66 auto 66
window g_auto_50 auto 50
window g_coh_50 coherent_1f 50   # ожидаем skipped=0, duty="100"
window g_zl_50 zero_lag 50       # ожидаем skipped=0, duty="100"
set_mode auto 50                 # возврат к пользовательской конфигурации
echo "== возврат auto/50 =="
sleep 6
python3 -c "import json;d=json.load(open('$RUN/telemetry.json'));print('FINAL duty='+str(d.get('npu_duty_mode'))+' pacing='+str(d.get('pacing_mode')))"
echo "GAME_ALIVE=$(pgrep -x APlagueTaleInno | wc -l)"
echo SMOKE_GATE_DONE