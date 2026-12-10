#!/usr/bin/env bash
# smoke_gate2.sh — строгий прогон: верификация cfg внутри окна, детект перезаписей.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
LIVE="$RUN/decky_live.cfg"

set_mode() { # $1=pacing $2=duty
  for F in "$LIVE" "$RUN/per_game/app_752590.cfg"; do
    [ -f "$F" ] || continue
    for kv in "pacing_mode=$1" "npu_duty_mode=$2"; do
      k="${kv%%=*}"; v="${kv#*=}"
      if grep -q "^$k=" "$F"; then sed -i "s|^$k=.*|$k=$v|" "$F"; else echo "$kv" >> "$F"; fi
    done
  done
}
cfg_now() { grep -hE "^pacing_mode=|^npu_duty_mode=" "$LIVE" | tr '\n' ' '; }
cfg_mtime() { stat -c %Y "$LIVE"; }

window() { # $1=label $2=pacing $3=duty
  set_mode "$2" "$3"; sleep 5
  local c1 m1
  c1="$(cfg_now)"; m1="$(cfg_mtime)"
  local tf pf
  tf=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('total_frames',0))")
  pf=$(python3 -c "import json;print(json.load(open('$RUN/telemetry.json')).get('policy_skipped_frames',0))")
  python3 "$P" "$1" 30 2 >/dev/null 2>&1
  local c2 m2
  c2="$(cfg_now)"; m2="$(cfg_mtime)"
  python3 - "$tf" "$pf" "$c1" "$c2" "$m1" "$m2" <<'PY'
import json, sys
tf0, pf0 = int(sys.argv[1]), int(sys.argv[2])
c1, c2, m1, m2 = sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
d = json.load(open('/home/deck/Linux-Auto-SR/run/telemetry.json'))
dt = d.get('total_frames', 0) - tf0
dp = d.get('policy_skipped_frames', 0) - pf0
share = (100.0 * dp / dt) if dt else 0.0
overwritten = "ДА" if m2 != m1 or c1 != c2 else "нет"
print(f"RESULT duty_telem={d.get('npu_duty_mode')} pacing_telem={d.get('pacing_mode')} "
      f"fps={d.get('fps')} p50={d.get('p50_ms')} skipped={dp}/{dt}={share:.1f}% "
      f"cfg_start=[{c1.strip()}] cfg_end=[{c2.strip()}] cfg_перезаписан={overwritten}")
PY
}

echo "== строгий прогон гейта =="
window s_auto_100 auto 100
window s_auto_66 auto 66
window s_auto_50 auto 50
window s_coh_50 coherent_1f 50
window s_zl_50 zero_lag 50
set_mode auto 50
echo "FINAL_CFG=$(cfg_now) GAME_ALIVE=$(pgrep -x APlagueTaleInno | wc -l)"
echo SMOKE_GATE2_DONE