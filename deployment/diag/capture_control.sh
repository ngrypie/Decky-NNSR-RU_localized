#!/usr/bin/env bash
# capture_control.sh — контроль: второй full-прогон capture + diff-матрица
# (full vs full2 — тот же режим; consecutive full — зерно игры между кадрами).
set -uo pipefail
RUN="$HOME/Linux-Auto-SR/run"
CAPDIR="$HOME/Linux-Auto-SR/debug_captures"
OUT="$RUN/measurements/capture_ab"
B="$HOME/Linux-Auto-SR/build_tmp"

# второй full-серий (ID продолжат с 19 → 20..25)
for F in "$RUN/decky_live.cfg" "$RUN/per_game/app_752590.cfg"; do
  grep -q "^npu_duty_mode=" "$F" && sed -i "s/^npu_duty_mode=.*/npu_duty_mode=full/" "$F"
done
sleep 5
mkdir -p "$OUT/full2"
for i in 1 2 3 4 5 6; do
  id=$(grep "^capture_id=" "$RUN/decky_live.cfg" | cut -d= -f2); id=$((id + 1))
  sed -i "s/^capture_id=.*/capture_id=$id/" "$RUN/decky_live.cfg"
  sleep 2
  cp "$CAPDIR"/cap_${id}_*.ppm "$OUT/full2/" 2>/dev/null || true
done
echo "full2: $(ls "$OUT/full2" | wc -l) files"

python3 - "$OUT" "$B" <<'PY'
import os, sys
import numpy as np
out, bdir = sys.argv[1], sys.argv[2]

def read_ppm(path):
    with open(path, 'rb') as f:
        data = f.read()
    parts = data.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3][:w*h*3], dtype=np.uint8).reshape(h, w, 3).astype(np.int32)

def psnr(a, b):
    d = np.abs(a - b)
    mse = float((d.astype(np.float64) ** 2).mean())
    return 10 * np.log10(255.0**2 / mse) if mse > 0 else 99.0, int(d.max())

def series(label):
    d = os.path.join(out, label)
    files = sorted([f for f in os.listdir(d) if "1080p_sr" in f],
                   key=lambda f: int(f.split('_')[1]))
    return files

def cmp_dirs(l1, l2):
    f1, f2 = series(l1), series(l2)
    res = []
    for a, b in zip(f1, f2):
        try:
            p, mx = psnr(read_ppm(os.path.join(out, l1, a)), read_ppm(os.path.join(out, l2, b)))
            res.append(p)
        except Exception as e:
            print(f"  err {a}/{b}: {e}")
    return res

for pair in (("full", "full2"), ("full", "q3"), ("full", "half"), ("q3", "half")):
    r = cmp_dirs(*pair)
    if r:
        print(f"{pair[0]} vs {pair[1]}: n={len(r)} psnr min/avg/max = {min(r):.2f}/{sum(r)/len(r):.2f}/{max(r):.2f} dB")

# consecutive full (внутри одного режима — зерно игры)
f = series("full")
r = []
for a, b in zip(f, f[1:]):
    p, _ = psnr(read_ppm(os.path.join(out, "full", a)), read_ppm(os.path.join(out, "full", b)))
    r.append(p)
print(f"full consecutive: n={len(r)} psnr avg = {sum(r)/max(len(r),1):.2f} dB")
print("CONTROL_DONE")
PY

# PNG-конвертация (исправленный вызов)
for label in full full2 q3 half; do
  for f in "$OUT/$label"/*1080p_sr.ppm; do
    [ -f "$f" ] && python3 "$B/ppm2png.py" "$f" >/dev/null 2>&1
  done
done
echo CONTROL_SCRIPT_DONE
