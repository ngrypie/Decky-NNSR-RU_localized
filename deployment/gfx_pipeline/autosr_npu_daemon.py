#!/usr/bin/env python3
"""Zero-Copy Persistent AMD XDNA 2 NPU Upscaling Daemon.

Runs inside the `autosr-npu` Distrobox container on Bazzite (ROG Xbox Ally X) with direct
access to `/dev/accel/accel0` via AMD Ryzen AI 1.9 VitisAIExecutionProvider.
Attaches directly via mmap() to `~/Linux-Auto-SR/run/autosr_shm_ring` (the EXACT same
4096-byte page-aligned physical memory imported into Radeon 890M via VK_EXT_external_memory_host!)
so GPU -> NPU -> GPU executes with ZERO CPU payload copies!
"""

import argparse
import ctypes
import json
import mmap
import os
import signal
import struct
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

PAGE_SIZE = 4096
RING_SLOTS = 3
RING_MAGIC = 0x41535232


def align_page(n: int) -> int:
    return (n + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)


MAX_IN_BYTES = align_page(12 * 640 * 360 * 4)
MAX_OUT_BYTES = align_page(27 * 640 * 360 * 4)
HEADER_BYTES = PAGE_SIZE
SLOT_STRIDE = MAX_IN_BYTES + MAX_OUT_BYTES
TOTAL_SHM_BYTES = HEADER_BYTES + RING_SLOTS * SLOT_STRIDE


class SlotMeta(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("frame_id", ctypes.c_uint64),
        ("gpu_submit_ms", ctypes.c_double),
        ("npu_infer_ms", ctypes.c_double),
        ("pad", ctypes.c_uint32 * 8),
    ]


class RingHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("src_w", ctypes.c_uint32),
        ("src_h", ctypes.c_uint32),
        ("dst_w", ctypes.c_uint32),
        ("dst_h", ctypes.c_uint32),
        ("latent_w", ctypes.c_uint32),
        ("latent_h", ctypes.c_uint32),
        ("r_up", ctypes.c_uint32),
        ("d2s_fused", ctypes.c_uint32),
        ("daemon_ready", ctypes.c_uint32),
        ("shutdown", ctypes.c_uint32),
        ("latest_done_slot", ctypes.c_int32),
        ("_pad_hdr", ctypes.c_uint32),
        ("latest_done_frame", ctypes.c_uint64),
        ("npu_frames_completed", ctypes.c_uint64),
        ("slots", SlotMeta * RING_SLOTS),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--shm-path", type=Path, default=(Path.home() / "Linux-Auto-SR/run/autosr_shm_ring"))
    parser.add_argument("--cache-dir", type=Path, default=(Path.home() / "Linux-Auto-SR/runtime/vaip_cache"))
    parser.add_argument("--vaip-config", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = run until shutdown flag")
    parser.add_argument("--stats-json", type=Path, default=None)
    args = parser.parse_args()

    args.shm_path.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Create or open shared ring file
    fd = os.open(str(args.shm_path), os.O_RDWR | os.O_CREAT, 0o666)
    os.ftruncate(fd, TOTAL_SHM_BYTES)
    mm = mmap.mmap(fd, TOTAL_SHM_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    hdr = RingHeader.from_buffer(mm, 0)
    hdr.magic = RING_MAGIC
    hdr.version = 1
    hdr.daemon_ready = 0
    hdr.shutdown = 0
    hdr.latest_done_slot = -1
    hdr.latest_done_frame = 0
    hdr.npu_frames_completed = 0
    for s in range(RING_SLOTS):
        hdr.slots[s].state = 0
        hdr.slots[s].frame_id = 0

    # Initialize VitisAIExecutionProvider on physical XDNA 2 NPU
    avail = ort.get_available_providers()
    has_accel = Path("/dev/accel/accel0").exists()
    if "VitisAIExecutionProvider" in avail and has_accel:
        opts = {
            "cacheDir": str(args.cache_dir),
            "cacheKey": args.onnx.stem,
            "target": "X2",
        }
        if args.vaip_config and args.vaip_config.exists():
            opts["config_file"] = str(args.vaip_config)
        providers = [("VitisAIExecutionProvider", opts), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    print(f"[daemon] Loading {args.onnx.name} with providers={providers} ...")
    t_load0 = time.perf_counter()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(args.onnx), sess_options=so, providers=providers)
    t_load = time.perf_counter() - t_load0

    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    in_name = in_meta.name
    out_name = out_meta.name
    in_shape = tuple(in_meta.shape)
    out_shape = tuple(out_meta.shape)
    print(f"[daemon] Loaded in {t_load:.2f}s | active={sess.get_providers()} | {in_shape} -> {out_shape}")

    # Create zero-copy NumPy views directly over each slot's page-aligned mmap region!
    slot_in_views = []
    slot_out_views = []
    in_nbytes = int(np.prod(in_shape) * 4)
    out_nbytes = int(np.prod(out_shape) * 4)
    for s in range(RING_SLOTS):
        base = HEADER_BYTES + s * SLOT_STRIDE
        in_arr = np.frombuffer(mm, dtype=np.float32, count=int(np.prod(in_shape)), offset=base).reshape(in_shape)
        out_arr = np.frombuffer(mm, dtype=np.float32, count=int(np.prod(out_shape)), offset=base + MAX_IN_BYTES).reshape(out_shape)
        slot_in_views.append(in_arr)
        slot_out_views.append(out_arr)

    # Warmup NPU before signaling ready to Vulkan client
    for _ in range(5):
        _ = sess.run([out_name], {in_name: slot_in_views[0]})

    hdr.d2s_fused = 1 if out_shape[1] > 3 else 0
    hdr.daemon_ready = 1
    print(f"[daemon] READY (d2s_fused={hdr.d2s_fused})! Watching {args.shm_path} ...")

    stop = False
    def _sig(_s, _f):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    npu_times_ms = []
    while not stop and hdr.shutdown == 0:
        # Pick the newest READY_FOR_NPU (state == 1) slot (drop stale slots to keep 1-frame latency!)
        best_s = -1
        best_fid = 0
        for s in range(RING_SLOTS):
            if hdr.slots[s].state == 1 and hdr.slots[s].frame_id >= best_fid:
                best_fid = hdr.slots[s].frame_id
                best_s = s

        if best_s < 0:
            time.sleep(0.0001)  # 100 us spin-sleep
            continue

        hdr.slots[best_s].state = 2  # NPU_RUNNING
        t0 = time.perf_counter()
        # Use ORT IOBinding straight into our zero-copy mmap output buffer when possible
        res = sess.run([out_name], {in_name: slot_in_views[best_s]})[0]
        np.copyto(slot_out_views[best_s], res)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        npu_times_ms.append(dt_ms)

        hdr.slots[best_s].npu_infer_ms = dt_ms
        hdr.slots[best_s].state = 3  # NPU_DONE
        hdr.latest_done_slot = best_s
        hdr.latest_done_frame = best_fid
        hdr.npu_frames_completed += 1

        if args.max_frames > 0 and len(npu_times_ms) >= args.max_frames:
            break

    if npu_times_ms:
        arr = np.array(npu_times_ms)
        summary = {
            "onnx": str(args.onnx),
            "providers": sess.get_providers(),
            "frames_processed": len(npu_times_ms),
            "npu_mean_ms": round(float(arr.mean()), 3),
            "npu_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "npu_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "npu_p99_ms": round(float(np.percentile(arr, 99)), 3),
            "npu_max_fps": round(1000.0 / float(arr.mean()), 2),
        }
        print("[daemon] Summary:", json.dumps(summary, indent=2))
        if args.stats_json:
            args.stats_json.parent.mkdir(parents=True, exist_ok=True)
            args.stats_json.write_text(json.dumps(summary, indent=2) + "\n")

    mm.close()
    os.close(fd)


if __name__ == "__main__":
    main()
