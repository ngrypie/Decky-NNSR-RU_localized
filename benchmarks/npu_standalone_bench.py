#!/usr/bin/env python3
"""Standalone XDNA 2 NPU / ONNX Runtime Inference & Golden-Vector Benchmark.

Runs on:
  - ROG Xbox Ally X (Bazzite + Ryzen AI 1.9 VitisAIExecutionProvider + /dev/accel/accel0)
  - Development Workstation (automatic fallback to CPUExecutionProvider for dry-run validation)
"""

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--golden-npz", type=Path, default=None)
    parser.add_argument("--vaip-config", type=Path, default=None, help="Optional Ryzen AI vaip_config.json")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/autosr_vaip_cache"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    has_accel = Path("/dev/accel/accel0").exists()
    avail = ort.get_available_providers()
    use_vaip = ("VitisAIExecutionProvider" in avail) and has_accel

    if use_vaip:
        opts = {
            "cacheDir": str(args.cache_dir),
            "cacheKey": args.onnx.stem,
            "target": "X2",
        }
        if args.vaip_config and args.vaip_config.exists():
            opts["config_file"] = str(args.vaip_config)
        providers = [("VitisAIExecutionProvider", opts), "CPUExecutionProvider"]
        mode = "XDNA2_VitisAI_NPU"
    else:
        providers = ["CPUExecutionProvider"]
        mode = "CPU_FALLBACK_NO_NPU"
        print(f"[INFO] /dev/accel/accel0 present={has_accel}, available_providers={avail} -> running CPU dry-run.")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(args.onnx), sess_options=sess_opts, providers=providers)
    active_providers = sess.get_providers()

    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]

    golden_mae = None
    if args.golden_npz and args.golden_npz.exists():
        g = np.load(args.golden_npz)
        x = g["s2d_3d"].astype(np.float32)
        ref = g["fp32_res_3d"].astype(np.float32)
        out = sess.run(None, {in_name: x})[0]
        golden_mae = float(np.mean(np.abs(out - ref)) * 255.0)
        print(f"[golden check] vs FP32 reference MAE = {golden_mae:.4f} / 255")
    else:
        x = np.random.rand(*in_shape).astype(np.float32)

    for _ in range(args.warmup):
        _ = sess.run(None, {in_name: x})

    times_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    res = {
        "onnx": str(args.onnx),
        "mode": mode,
        "active_providers": active_providers,
        "input_shape": in_shape,
        "warmup": args.warmup,
        "iters": args.iters,
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "est_fps": round(1000.0 / float(arr.mean()), 2),
        "golden_mae_vs_fp32_255": round(golden_mae, 4) if golden_mae is not None else None,
    }
    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
