#!/usr/bin/env bash
# cleanup_after_diag.sh — вернуть конфиги в исходное состояние после диагностики.
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
sed -i "s/^pacing_mode=.*/pacing_mode=zero_lag/" "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"
sed -i "s/^capture_id=.*/capture_id=1/" "$RUN/decky_live.cfg"
rm -f "$HOME/.config/systemd/user/linux-autosr-daemon.service.bak_modelab"
systemctl --user daemon-reload
echo "UNIT_MODEL: $(grep -o 's2d_[a-z0-9_]*' <<< "$(grep ExecStart ~/.config/systemd/user/linux-autosr-daemon.service)" | head -1)"
echo "GLOBAL_CFG:"; cat "$RUN/decky_live.cfg"
echo "PERGAME_CFG:"; cat "$RUN/per_game/app_752590.cfg"
python3 - "$RUN/telemetry.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("TEL:", {k: d.get(k) for k in ("upscaling_enabled", "daemon_online", "fps", "pacing_mode", "res_gain")})
PY
