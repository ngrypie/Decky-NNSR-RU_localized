#!/usr/bin/env python3
"""Execute & verify our close-to-metal MLIR-AIE 1.4.5 + Peano compiled XDNA 2 (npu2 / aie2p)
INT8 Conv3x3+ReLU kernel directly on the ROG Xbox Ally X physical NPU (/dev/accel/accel0) via pyxrt!
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pyxrt


def cpu_ref_conv3x3_relu_i8(in_tiles: np.ndarray, weights: np.ndarray, shift: int = 7) -> np.ndarray:
    """Bit-exact CPU reference matching autosr_conv3x3_relu_i8.cc."""
    n_tiles = in_tiles.shape[0]
    in_r = in_tiles.reshape(n_tiles, 16, 16, 16).astype(np.int32)
    w_r = weights.reshape(16, 3, 3, 16).astype(np.int32)
    out = np.zeros((n_tiles, 16, 16, 16), dtype=np.int8)
    for t in range(n_tiles):
        padded = np.pad(in_r[t], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
        acc = np.zeros((16, 16, 16), dtype=np.int32)
        for ky in range(3):
            for kx in range(3):
                # (16,16,16) @ (16,16)^T
                patch = padded[ky:ky + 16, kx:kx + 16, :]
                wk = w_r[:, ky, kx, :]  # (OC, IC)
                acc += np.einsum("hwc,oc->hwo", patch, wk)
        acc = np.maximum(acc, 0) >> shift
        out[t] = np.clip(acc, 0, 127).astype(np.int8)
    return out.reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=(Path.home() / "Linux-Auto-SR/repo/deployment/compile_xdna2/artifacts"))
    parser.add_argument("--n-tiles", type=int, default=8)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--out-json", type=Path, default=(Path.home() / "Linux-Auto-SR/results/iron_npu2_hw_bench.json"))
    args = parser.parse_args()

    elf_path = args.artifacts_dir / "autosr_stage_npu2.elf"
    xclbin_path = args.artifacts_dir / "autosr_stage_npu2.xclbin"
    insts_path = args.artifacts_dir / "insts.bin"

    dev = pyxrt.device(0)
    print(f"[pyxrt] Opened device 0 on physical XDNA 2 NPU: {dev}")

    # Load full-ELF directly (supported in XRT 2.26+ for npu2!) or fallback to xclbin
    use_elf = elf_path.exists() and hasattr(pyxrt, "elf")
    print(f"[pyxrt] has pyxrt.elf={hasattr(pyxrt, 'elf')} | elf={elf_path.exists()} | xclbin={xclbin_path.exists()}")

    rng = np.random.default_rng(42)
    tile_elems = 16 * 16 * 16
    in_data = rng.integers(-64, 64, size=(args.n_tiles, tile_elems), dtype=np.int8)
    w_data = rng.integers(-32, 32, size=(16 * 9 * 16,), dtype=np.int8)
    ref_out = cpu_ref_conv3x3_relu_i8(in_data, w_data)

    if use_elf:
        elf = pyxrt.elf(str(elf_path))
        ctx = pyxrt.hw_context(dev, elf)
        # XRT 2.26+ uses pyxrt.ext.kernel + pyxrt.ext.bo for full-ELF NPU2 execution!
        kernel = None
        last_err = None
        for kname in ("main:sequence", "MLIR_AIE:sequence", "MLIR_AIE", "autosr_stage_npu2", "main"):
            try:
                kernel = pyxrt.ext.kernel(ctx, kname)
                print(f"[pyxrt.ext] Loaded ELF kernel: {kname}")
                break
            except Exception as e:
                last_err = e
        if kernel is None:
            raise RuntimeError(f"Failed to open ELF kernel via pyxrt.ext.kernel: {last_err}")

        bo_in = pyxrt.ext.bo(dev, in_data.nbytes)
        bo_w = pyxrt.ext.bo(dev, w_data.nbytes)
        bo_out = pyxrt.ext.bo(dev, ref_out.nbytes)

        bo_in.write(in_data.tobytes(), 0)
        bo_w.write(w_data.tobytes(), 0)
        bo_in.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        bo_w.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        # Single run first + inspect state & values
        run = kernel(bo_in, bo_w, bo_out)
        st = run.wait()
        bo_out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        hw_out = np.frombuffer(bo_out.read(ref_out.nbytes, 0), dtype=np.int8)
        max_diff = int(np.max(np.abs(hw_out.astype(np.int32) - ref_out.astype(np.int32))))
        print(f"[verify] run.wait()={st} | hw_out[:12]={hw_out[:12].tolist()} | ref[:12]={ref_out[:12].tolist()} | max_diff={max_diff}")
        # Warmup remaining
        for _ in range(9):
            r = kernel(bo_in, bo_w, bo_out)
            r.wait()
        bo_out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        hw_out = np.frombuffer(bo_out.read(ref_out.nbytes, 0), dtype=np.int8)
        max_diff = int(np.max(np.abs(hw_out.astype(np.int32) - ref_out.astype(np.int32))))
        print(f"[verify after 10 runs] max_diff={max_diff}")
        if max_diff != 0:
            # Also check if arg order or zero output
            print(f"[diag] hw_out nonzero={int(np.count_nonzero(hw_out))}/{hw_out.size}, ref nonzero={int(np.count_nonzero(ref_out))}/{ref_out.size}")
        assert max_diff == 0, f"Hardware NPU output mismatch: max_diff={max_diff}"

        # Benchmark hardware dispatch + execution latency
        times_us = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            run = kernel(bo_in, bo_w, bo_out)
            run.wait()
            times_us.append((time.perf_counter() - t0) * 1e6)

        arr = np.array(times_us)
        # 8 tiles x 16x16 pixels x 16 OC x 16 IC x 9 = 4.718592 MMACs
        mmacs = (args.n_tiles * 16 * 16 * 16 * 16 * 9) / 1e6
        res = {
            "mode": "pyxrt_full_elf_npu2",
            "n_tiles": args.n_tiles,
            "bit_exact_max_diff": max_diff,
            "mean_us": round(float(arr.mean()), 2),
            "p50_us": round(float(np.percentile(arr, 50)), 2),
            "p95_us": round(float(np.percentile(arr, 95)), 2),
            "p99_us": round(float(np.percentile(arr, 99)), 2),
            "mmacs_per_call": round(mmacs, 3),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        print("PHYSICAL XDNA 2 IRON KERNEL VERIFICATION PASSED (BIT-EXACT)!")
    else:
        raise RuntimeError("pyxrt.elf unavailable — check XRT 2.26 Python bindings or package .xclbin with xclbinutil")


if __name__ == "__main__":
    main()
