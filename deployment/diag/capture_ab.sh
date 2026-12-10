#!/usr/bin/env bash
# capture_ab.sh — визуальный A/B качества: capture-пары в режимах full/3q/half
# на статичном меню + попиксельный diff PPM (numpy, если доступен).
# capture_id инкрементится в глобальном cfg (дамп только оттуда).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CAPDIR="$HOME/Linux-Auto-SR/debug_captures"
OUT="$RUN/measurements/capture_ab"
B="$HOME/Linux-Auto-SR/build_tmp"
mkdir -p "$OUT"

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

grab() { # grab <mode> <label> <count>
  local mode="$1" label="$2" n="$3"
  set_mode "$mode"
  sleep 6
  mkdir -p "$OUT/$label"
  local i id
  for i in $(seq 1 "$n"); do
    id=$(grep "^capture_id=" "$RUN/decky_live.cfg" | cut -d= -f2)
    id=$((id + 1))
    sed -i "s/^capture_id=.*/capture_id=$id/" "$RUN/decky_live.cfg"
    sleep 2
    cp "$CAPDIR"/cap_${id}_*.ppm "$OUT/$label/" 2>/dev/null || true
  done
  echo "$label: $(ls "$OUT/$label" | wc -l) files"
}

grab full full 6
grab 3q q3 6
grab half half 6

# Конвертация в PNG (для просмотра) + попиксельный diff full vs 3q/half
python3 - "$OUT" <<'PY'
import os, sys
out = sys.argv[1]
try:
    import numpy as np
except ImportError:
    np = None

def read_ppm(path):
    with open(path, 'rb') as f:
        data = f.read()
    # P6\n<w> <h>\n255\n
    parts = data.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    arr = np.frombuffer(parts[3][:w*h*3], dtype=np.uint8).reshape(h, w, 3).astype(np.int32)
    return arr

def diff(a_path, b_path):
    a, b = read_ppm(a_path), read_ppm(b_path)
    d = np.abs(a - b)
    mse = float((d.astype(np.float64) ** 2).mean())
    psnr = 10 * np.log10(255.0**2 / mse) if mse > 0 else 99.0
    return float(d.max()), psnr

if np is None:
    print("NUMPY_MISSING: diff пропущен, только PNG")
else:
    for label in ("q3", "half"):
        files = sorted(os.listdir(os.path.join(out, label)))
        fulls = sorted(os.listdir(os.path.join(out, "full")))
        print(f"== full vs {label} ==")
        for i in range(min(len(files), len(fulls))):
            fp = os.path.join(out, "full", fulls[i])
            lp = os.path.join(out, label, files[i])
            if "1080p_sr" not in files[i]:
                continue
            try:
                mx, psnr = diff(fp, lp)
                print(f"  {files[i]}: max_diff={mx} psnr={psnr:.2f} dB")
            except Exception as e:
                print(f"  {files[i]}: diff error {e}")

# PNG-конвертация
for label in ("full", "q3", "half"):
    d = os.path.join(out, label)
    for f in os.listdir(d):
        if f.endswith(".ppm"):
            os.system(f"python3 {B}/ppm2png.py '{d}/{f}' >/dev/null 2>&1")
print("CAPTURE_AB_PY_DONE")
PY
echo CAPTURE_AB_DONE
