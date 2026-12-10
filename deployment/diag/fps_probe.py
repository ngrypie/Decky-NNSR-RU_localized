#!/usr/bin/env python3
"""fps_probe.py — сэмплирует телеметрию слоя + частоты/питание GPU в CSV.

usage: fps_probe.py <label> <seconds> [hz]
"""
import csv
import json
import os
import re
import sys
import time
from datetime import datetime

HOME = os.path.expanduser("~")
DRM = "/sys/class/drm/card1/device"
RUN = f"{HOME}/Linux-Auto-SR/run"
TEL = f"{RUN}/telemetry.json"
OUT_DIR = f"{RUN}/measurements"
MHZ = re.compile(r"(\d+)\s*Mhz", re.I)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def cur_mhz(name):
    """Частота текущего (отмеченного *) уровня.clock-ноды в МГц."""
    for line in read(f"{DRM}/{name}").splitlines():
        if "*" in line:
            m = MHZ.search(line)
            if m:
                return int(m.group(1))
    return ""


def tel():
    try:
        with open(TEL) as f:
            return json.load(f)
    except Exception:
        return {}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "probe"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
    hz = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/probe_{label}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pow_path = ""
    hwmon = os.path.join(DRM, "hwmon")
    if os.path.isdir(hwmon):
        for h in sorted(os.listdir(hwmon)):
            p = os.path.join(hwmon, h, "power1_average")
            if os.path.exists(p):
                pow_path = p
                break
    cols = ["ts", "sclk_mhz", "mclk_mhz", "socclk_mhz", "fclk_mhz", "gpu_mw",
            "cpu_mhz", "fps", "p50", "p95", "p99", "npu_ms", "upscaling", "active"]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        end = time.time() + secs
        while time.time() < end:
            t = tel()
            w.writerow([
                int(time.time()),
                cur_mhz("pp_dpm_sclk"), cur_mhz("pp_dpm_mclk"),
                cur_mhz("pp_dpm_socclk"), cur_mhz("pp_dpm_fclk"),
                read(pow_path), read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
                t.get("fps", ""), t.get("p50_ms", ""), t.get("p95_ms", ""),
                t.get("p99_ms", ""), t.get("last_npu_ms", ""),
                int(bool(t.get("upscaling_enabled"))), int(bool(t.get("active"))),
            ])
            fh.flush()
            time.sleep(1.0 / hz)
    print("SAVED:", out)


if __name__ == "__main__":
    main()
