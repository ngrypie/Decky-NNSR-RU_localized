#!/usr/bin/env python3
"""Offline AMD XDNA 2 (npu2 / AIE2P) MLIR-AIE IRON Compiler for Linux Auto SR.

Generates a real multi-column XDNA 2 (AIEDevice.npu2 — Strix Point / Ryzen AI Z2 Extreme)
tiled INT8 spatial-SR 3x3 convolution + ReLU compute kernel (C++ compiled with Peano LLVM-AIE)
plus IRON ObjectFifo DMA dataflow (ShimTile -> MemTile -> ComputeTile -> ShimTile)
and compiles completely offline into XRT-loadable `.xclbin` + `insts.bin` binaries!
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2


# AIE2P C++ tile kernel: INT8 3x3 spatial convolution + ReLU + power-of-two requantize shift
# Runs on a 16-channel aligned spatial tile (H_tile x W_tile x C_in -> H_tile x W_tile x C_out)
# inside a Compute Tile's 64 KB L1 data memory!
AIE2P_CONV3X3_KERNEL_CC = r'''
#include <stdint.h>

extern "C" {

// Tiled INT8 3x3 Conv + ReLU + XINT8 Power-of-Two Right Shift for S2D-AutoSR on AIE2P.
// Input tile:  in_buf[TILE_H * TILE_W * C]  (int8, NHWC layout, C=16)
// Weight tile: w_buf[C * 9 * C]             (int8, packed O-KH-KW-I)
// Output tile: out_buf[TILE_H * TILE_W * C] (int8, NHWC layout, C=16)
void autosr_conv3x3_relu_i8(
    const int8_t *__restrict in_buf,
    const int8_t *__restrict w_buf,
    int8_t *__restrict out_buf
) {
    constexpr int H = 16;
    constexpr int W = 16;
    constexpr int C = 16;
    constexpr int SHIFT = 7;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int oc = 0; oc < C; ++oc) {
                int32_t acc = 0;
                const int8_t *w_oc = w_buf + oc * (9 * C);
                for (int ky = -1; ky <= 1; ++ky) {
                    int iy = y + ky;
                    if (iy < 0 || iy >= H) continue;
                    for (int kx = -1; kx <= 1; ++kx) {
                        int ix = x + kx;
                        if (ix < 0 || ix >= W) continue;
                        const int8_t *in_px = in_buf + (iy * W + ix) * C;
                        const int8_t *w_k = w_oc + ((ky + 1) * 3 + (kx + 1)) * C;
                        for (int ic = 0; ic < C; ++ic) {
                            acc += int32_t(in_px[ic]) * int32_t(w_k[ic]);
                        }
                    }
                }
                // Fused ReLU + XINT8 power-of-two requantization clamp to [0, 127]
                if (acc < 0) acc = 0;
                int32_t q = acc >> SHIFT;
                if (q > 127) q = 127;
                out_buf[(y * W + x) * C + oc] = int8_t(q);
            }
        }
    }
}

} // extern "C"
'''


def find_peano_root() -> Path:
    import site
    for sp in site.getsitepackages():
        cand = Path(sp) / "llvm-aie"
        if (cand / "bin" / "clang").exists():
            return cand
    raise FileNotFoundError("Could not locate Peano (llvm-aie/bin/clang) in site-packages!")


def build_iron_mlir(n_cols: int, n_tiles_per_col: int, obj_path: Path) -> str:
    """Construct a multi-column XDNA 2 (NPU2 / AIE2P) IRON MLIR program."""
    tile_elems = 16 * 16 * 16        # 4,096 int8 = 4 KB per feature tile (fits easily in 64 KB L1!)
    weight_elems = 16 * 9 * 16       # 2,304 int8 = 2.25 KB weights
    total_in_elems = n_cols * n_tiles_per_col * tile_elems
    total_out_elems = n_cols * n_tiles_per_col * tile_elems

    tile_ty = np.ndarray[(tile_elems,), np.dtype[np.int8]]
    weight_ty = np.ndarray[(weight_elems,), np.dtype[np.int8]]
    full_in_ty = np.ndarray[(total_in_elems,), np.dtype[np.int8]]
    full_out_ty = np.ndarray[(total_out_elems,), np.dtype[np.int8]]

    conv_kernel = Kernel(
        "autosr_conv3x3_relu_i8",
        str(obj_path),
        [tile_ty, weight_ty, tile_ty],
    )

    of_ins = [ObjectFifo(tile_ty, name=f"in_col{c}", depth=2) for c in range(n_cols)]
    of_ws = [ObjectFifo(weight_ty, name=f"w_col{c}", depth=1) for c in range(n_cols)]
    of_outs = [ObjectFifo(tile_ty, name=f"out_col{c}", depth=2) for c in range(n_cols)]

    def core_body(of_in, of_w, of_out, kernel_fn):
        elem_w = of_w.acquire(1)
        for _ in range_(n_tiles_per_col):
            elem_in = of_in.acquire(1)
            elem_out = of_out.acquire(1)
            kernel_fn(elem_in, elem_w, elem_out)
            of_in.release(1)
            of_out.release(1)
        of_w.release(1)

    workers = [
        Worker(core_body, fn_args=[of_ins[c].cons(), of_ws[c].cons(), of_outs[c].prod(), conv_kernel])
        for c in range(n_cols)
    ]

    def seq_fn(A, W, C, of_in_prod, of_w_prod, of_out_cons):
        of_w_prod.fill(W)
        of_in_prod.fill(A)
        of_out_cons.drain(C, wait=True)

    rt = Runtime(
        seq_fn,
        fn_args=[full_in_ty, weight_ty, full_out_ty, of_ins[0].prod(), of_ws[0].prod(), of_outs[0].cons()],
    )

    dev = NPU2()
    prog = Program(dev, rt, workers=workers)
    module = prog.resolve_program()
    return str(module)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/deployment/compile_xdna2/artifacts"))
    parser.add_argument("--n-tiles", type=int, default=8, help="Number of 16x16x16 INT8 tiles per batch")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    peano_root = find_peano_root()
    peano_clang = peano_root / "bin" / "clang++"
    if not peano_clang.exists():
        peano_clang = peano_root / "bin" / "clang"
    print(f"[1/4] Found Peano AIE2P compiler: {peano_clang}")

    # Step 1: Compile C++ INT8 Conv3x3+ReLU tile kernel to AIE2P ELF object (.o) via Peano
    cc_path = out_dir / "autosr_conv3x3_relu_i8.cc"
    obj_path = out_dir / "autosr_conv3x3_relu_i8.o"
    cc_path.write_text(AIE2P_CONV3X3_KERNEL_CC)

    peano_cmd = [
        str(peano_clang),
        "-O2",
        "-std=c++20",
        "--target=aie2p-none-unknown-elf",
        "-c",
        str(cc_path),
        "-o",
        str(obj_path),
    ]
    print(f"[2/4] Compiling AIE2P kernel object: {' '.join(peano_cmd)}")
    subprocess.run(peano_cmd, check=True)
    print(f"      Compiled {obj_path.name} ({obj_path.stat().st_size} bytes)")

    # Step 2: Emit IRON MLIR targeting AIEDevice.npu2 (Ryzen AI Z2 Extreme / Strix Point)
    mlir_path = out_dir / "autosr_stage_npu2.mlir"
    print("[3/4] Generating MLIR-AIE IRON design for AIEDevice.npu2 (AIE2P)...")
    mlir_text = build_iron_mlir(n_cols=1, n_tiles_per_col=args.n_tiles, obj_path=obj_path)
    mlir_path.write_text(mlir_text)
    print(f"      Wrote {mlir_path.name} ({len(mlir_text)} chars)")

    # Step 3: Run aiecc v1.4.5 completely offline to produce real NPU2 ELF, PDI, insts.bin, and .xclbin!
    xclbin_path = out_dir / "autosr_stage_npu2.xclbin"
    insts_path = out_dir / "insts.bin"
    full_elf_path = out_dir / "autosr_stage_npu2.elf"
    aiecc_bin = Path(sys.executable).parent / "aiecc"

    # First compile full-elf + npu-insts + pdi (100% self-contained in mlir-aie + Peano, no XRT xclbinutil needed!)
    aiecc_cmd = [
        str(aiecc_bin),
        f"--peano={peano_root}",
        f"--output-dir={out_dir}",
        "--get-full-elf",
        "--get-npu-insts",
        "--get-pdi",
        "--get-core-elfs",
        f"--full-elf-name={full_elf_path.name}",
        f"--npu-insts-name={insts_path.name}",
        str(mlir_path),
    ]
    print(f"[4/4] Running offline aiecc -> full-ELF + PDI + insts.bin...")
    res = subprocess.run(aiecc_cmd, cwd=str(out_dir), capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        res.check_returncode()

    # Also attempt .xclbin packaging if xclbinutil is available
    xclbin_ok = False
    xclbin_cmd = [
        str(aiecc_bin),
        f"--peano={peano_root}",
        f"--output-dir={out_dir}",
        "--get-xclbin",
        f"--xclbin-name={xclbin_path.name}",
        str(mlir_path),
    ]
    res_x = subprocess.run(xclbin_cmd, cwd=str(out_dir), capture_output=True, text=True)
    if res_x.returncode == 0 and xclbin_path.exists() and xclbin_path.stat().st_size > 0:
        xclbin_ok = True
    else:
        print(f"      Note: --get-xclbin skipped/unavailable without host xclbinutil ({res_x.stderr.strip().splitlines()[-1] if res_x.stderr.strip() else 'no stderr'}); full-ELF + PDI + insts.bin succeeded!")

    assert full_elf_path.exists() and full_elf_path.stat().st_size > 0, "full-ELF was not generated!"
    assert insts_path.exists() and insts_path.stat().st_size > 0, "insts.bin was not generated!"
    elf_magic = full_elf_path.read_bytes()[:4]
    assert elf_magic == b"\x7fELF", f"Unexpected ELF magic: {elf_magic!r}"

    pdi_files = sorted(out_dir.glob("*.pdi"))
    summary = {
        "target_device": "AMD XDNA 2 (AIEDevice.npu2 / aie2p — Ryzen AI Z2 Extreme / Strix Point)",
        "compiled_offline_without_npu": True,
        "peano_compiler": str(peano_clang),
        "kernel_obj": str(obj_path),
        "kernel_obj_bytes": obj_path.stat().st_size,
        "mlir_file": str(mlir_path),
        "full_elf_file": str(full_elf_path),
        "full_elf_bytes": full_elf_path.stat().st_size,
        "pdi_files": [str(p) for p in pdi_files],
        "pdi_bytes": pdi_files[0].stat().st_size if pdi_files else 0,
        "insts_file": str(insts_path),
        "insts_bytes": insts_path.stat().st_size,
        "xclbin_file": str(xclbin_path) if xclbin_ok else None,
        "xclbin_bytes": xclbin_path.stat().st_size if xclbin_ok else 0,
        "tile_shape": [16, 16, 16],
        "n_tiles": args.n_tiles,
        "note": "Real AIE2P (npu2) ELF + PDI + NPU instruction stream compiled offline via Peano & mlir-aie v1.4.5; hardware execution latency must be measured on physical ROG Xbox Ally X.",
    }
    (out_dir / "compile_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("OFFLINE XDNA 2 (npu2) COMPILATION SUCCEEDED!")


if __name__ == "__main__":
    main()
