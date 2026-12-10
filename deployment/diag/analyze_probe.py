#!/usr/bin/env python3
"""Анализ CSV-проб: сводка по условию + сравнение файлов.»"""
import csv
import glob
import os
import statistics
import sys

D = os.path.expanduser("~/Linux-Auto-SR/run/measurements")
NUM = ["sclk_mhz", "mclk_mhz", "socclk_mhz", "fclk_mhz", "gpu_mw",
       "cpu_mhz", "fps", "p50", "p95", "p99", "npu_ms"]


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def main():
    files = sorted(glob.glob(os.path.join(D, sys.argv[1] if len(sys.argv) > 1 else "probe_*.csv")))
    for p in files:
        rows = load(p)
        if not rows:
            continue
        base = os.path.basename(p).removeprefix("probe_").rsplit("_2", 1)[0]
        parts = []
        for k in NUM:
            v = []
            for r in rows:
                try:
                    v.append(float(r[k]))
                except (ValueError, KeyError):
                    pass
            if v:
                parts.append(f"{k}={statistics.mean(v):.2f}")
        up = sorted({r.get("upscaling", "?") for r in rows})
        print(f"== {base}  n={len(rows)} upscaling={up}")
        print("   " + "  ".join(parts))


if __name__ == "__main__":
    main()
