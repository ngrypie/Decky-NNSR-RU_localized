#!/usr/bin/env python3
"""AMD Ryzen AI 1.9 VitisAIExecutionProvider (VAIP) Ahead-Of-Time Cache Compiler.

On the ROG Xbox Ally X (with Ryzen AI 1.9 + XRT + /dev/accel/accel0), this compiles
our Quark XINT8 ONNX models once into persistent NPU execution caches so Gamescope
or standalone inference launches in milliseconds with zero runtime compilation stutter.
"""

import argparse
import json
import time
from pathlib import Path
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/deployment/onnx"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/linux_autosr_vaip_cache"))
    parser.add_argument("--vaip-config", type=Path, default=None)
    args = parser.parse_args()

    avail = ort.get_available_providers()
    has_accel = Path("/dev/accel/accel0").exists()
    print(f"Available ORT providers: {avail} | /dev/accel/accel0 present: {has_accel}")

    if "VitisAIExecutionProvider" not in avail or not has_accel:
        print("[INFO] VitisAIExecutionProvider or /dev/accel/accel0 not available on this workstation.")
        print("       Run this script tomorrow on the ROG Xbox Ally X inside the Ryzen AI 1.9 environment.")
        return

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for onnx_path in sorted(args.onnx_dir.glob("*_xint8.onnx")):
        t0 = time.perf_counter()
        opts = {
            "cacheDir": str(args.cache_dir),
            "cacheKey": onnx_path.stem,
            "target": "X2",
        }
        if args.vaip_config and args.vaip_config.exists():
            opts["config_file"] = str(args.vaip_config)
        sess = ort.InferenceSession(str(onnx_path), providers=[("VitisAIExecutionProvider", opts), "CPUExecutionProvider"])
        dt = time.perf_counter() - t0
        results.append({
            "model": onnx_path.name,
            "compile_sec": round(dt, 2),
            "providers": sess.get_providers(),
            "cache_key": onnx_path.stem,
        })
        print(f"[compiled] {onnx_path.name} in {dt:.2f}s -> cache {args.cache_dir / onnx_path.stem}")

    (args.cache_dir / "vaip_compile_report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
