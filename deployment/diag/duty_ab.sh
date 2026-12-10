#!/usr/bin/env bash
# duty_ab.sh — A/B-прогон режимов npu_duty_mode (full/3q/half/full-контроль).
# Предусловия: новый слой задеплоен и игра перезапущена; новый плагин задеплоен
# (после его старта decky_live.cfg содержит npu_duty_mode=full).
# Переключение — правкой обоих cfg (per-game без ключа наследует глобальный).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
P="$HOME/Linux-Auto-SR/build_tmp/fps_probe.py"
M="$RUN/measurements"

set_mode() { # set_mode <full|3q|half|->   («-» = удалить ключ из обоих cfg)
  local m="$1"
  for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
    [ -f "$F" ] || continue
    if [ "$m" = "-" ]; then
      sed -i "/^npu_duty_mode=/d" "$F"
    else
      if grep -q "^npu_duty_mode=" "$F"; then
        sed -i "s/^npu_duty_mode=.*/npu_duty_mode=$m/" "$F"
      else
        echo "npu_duty_mode=$m" >> "$F"
      fi
    fi
  done
}

tel_field() { python3 -c "import json;d=json.load(open('$RUN/telemetry.json'));print(d.get('$1'))" 2>/dev/null; }

run_mode() { # run_mode <label> <mode>
  set_mode "$2"
  sleep 6
  local tf pf
  tf=$(tel_field total_frames); pf=$(tel_field policy_skipped_frames)
  python3 "$P" "duty_$1" 45 2
  local tf2 pf2
  tf2=$(tel_field total_frames); pf2=$(tel_field policy_skipped_frames)
  echo "MODE=$1 mode_in_cfg=$2 duty_field=$(tel_field npu_duty_mode) skipped_delta=$((pf2-pf)) total_delta=$((tf2-tf))"
  sleep 4
}

# контроль: ключ отсутствует -> дефолт full
run_mode nokey -
run_mode full full
run_mode 3q 3q
run_mode half half
run_mode full2 full
set_mode full   # оставить устройство в дефолтном состоянии
echo DUTY_AB_DONE
