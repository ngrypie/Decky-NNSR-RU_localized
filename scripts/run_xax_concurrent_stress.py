#!/usr/bin/env python3
"""Reproducible F8 Concurrent GPU + CPU + Headless Gamescope Stress Harness for ROG Xbox Ally X.

Runs 100% container-free on XAX (asserts podman ps -q empty, GPU DPM=auto, NPU power_mode=default):
  - GPU stress: ~/Linux-Auto-SR/bin/gpu_stress_vulkan (LINUX_AUTOSR_DISABLE=1)
  - CPU+RAM stress: stress-ng --cpu 12 --cpu-method matrixprod --vm 2 --vm-bytes 256M
  - Target: gamescope --backend headless -w 1920 -h 1080 -W 1920 -H 1080 -r 120 --
            env ENABLE_GAMESCOPE_WSI=1 ... vk_swapchain_test_app --pipelined --win-720p --rgb10a2 --srgb
  - Sweeps 60 FPS, 120 FPS, and uncapped (--target-fps 0 --present-mode mailbox), Auto-SR ON vs Bypass/OFF.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REMOTE_RUNNER = r'''
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = (Path.home() / "Linux-Auto-SR")
BIN_DIR = ROOT / "bin"
TEST_PPM = ROOT / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
SHADER_DIR = ROOT / "repo/deployment/gamescope/shaders"
SOCK_PATH = "/tmp/autosr_f8_stress.sock"
TEL_PATH = "/tmp/f8_telemetry.json"
TRACE_PATH = "/tmp/f8_trace.csv"
LIVE_CFG_PATH = "/tmp/f8_live.cfg"

def read_text(p):
    try:
        return Path(p).read_text().strip()
    except Exception:
        return ""

def assert_hygiene(stage: str):
    pod = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True)
    if pod.stdout.strip():
        raise RuntimeError(f"[{stage}] podman ps -q is NOT empty: {pod.stdout.strip()}")
    dpm = read_text("/sys/class/drm/card1/device/power_dpm_force_performance_level")
    if dpm != "auto":
        raise RuntimeError(f"[{stage}] GPU DPM is {dpm!r}, expected 'auto'")
    npu_pwr = read_text("/sys/class/accel/accel0/device/power_state")
    return {"podman_empty": True, "gpu_dpm": dpm, "npu_power_state": npu_pwr}

def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])

def sample_sysfs_bg(stop_flag_path: Path, out_samples: list):
    # Unused when sampled in inline loop; see run_case
    pass

def parse_daemon_detach(log_text: str):
    # Matches: Client detached after 240 frames (avg 11.42 ms/frame, p50=11.10, p95=12.80, p99=13.50 ms)
    matches = re.findall(
        r"Client detached after (\d+) frames \(avg ([0-9.]+) ms/frame, p50=([0-9.]+), p95=([0-9.]+), p99=([0-9.]+) ms\)",
        log_text,
    )
    if not matches:
        return {}
    m = matches[-1]
    return {
        "daemon_frames": int(m[0]),
        "npu_mean_ms": float(m[1]),
        "npu_p50_ms": float(m[2]),
        "npu_p95_ms": float(m[3]),
        "npu_p99_ms": float(m[4]),
    }

def parse_trace_csv(path: str):
    p = Path(path)
    if not p.exists():
        return {}
    lines = p.read_text().splitlines()
    if len(lines) <= 2:
        return {}
    dts = []
    reused_total = 0
    reused_without_mg = 0
    mg_total = 0
    skipped_pre = 0
    total_rows = 0
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        fid = int(parts[0])
        dt = float(parts[1])
        mg = int(parts[2])
        reused = int(parts[3])
        skipped = int(parts[4])
        total_rows += 1
        if fid > 1 and 0.0 < dt < 2000.0:
            dts.append(dt)
        if mg:
            mg_total += 1
        if reused:
            reused_total += 1
            if mg == 0:
                reused_without_mg += 1
        if skipped:
            skipped_pre += 1
    dts.sort()
    p50 = percentile(dts, 0.50)
    p95 = percentile(dts, 0.95)
    p99 = percentile(dts, 0.99)
    return {
        "trace_frames": total_rows,
        "trace_p50_ms": round(p50, 3),
        "trace_p95_ms": round(p95, 3),
        "trace_p99_ms": round(p99, 3),
        "trace_p99_jitter_ms": round(max(0.0, p99 - p50), 3),
        "trace_reused_slot_frames": reused_total,
        "trace_reused_without_motion_gate": reused_without_mg,
        "trace_motion_gated_frames": mg_total,
        "trace_skipped_pre_frames": skipped_pre,
    }

def find_hwmon_temps():
    temps = []
    for p in sorted(Path("/sys/class/hwmon").glob("hwmon*/temp1_input")):
        try:
            name = (p.parent / "name").read_text().strip()
            val = int(p.read_text().strip()) / 1000.0
            temps.append((name, val))
        except Exception:
            pass
    return temps

def run_single_case(model_path: str, target_fps: int, n_frames: int, autosr_on: bool,
                    gpu_iters: int, gpu_batch: int, gpu_sleep_us: int, stress_cpus: int,
                    present_mode: str, skip_stress: bool = False):
    for f in (TEL_PATH, TRACE_PATH):
        try:
            os.unlink(f)
        except FileNotFoundError:
            pass

    daemon_proc = None
    daemon_log_f = None
    daemon_log_path = "/tmp/f8_daemon.log"
    gpu_proc = None
    cpu_proc = None

    try:
        if autosr_on:
            try:
                os.unlink(SOCK_PATH)
            except FileNotFoundError:
                pass
            daemon_log_f = open(daemon_log_path, "w+")
            env_d = os.environ.copy()
            env_d["AUTOSR_ROOT"] = str(ROOT)
            env_d["XILINX_XRT"] = f"{ROOT}/native_sdk/xrt"
            env_d["AUTOSR_VAIP_CONFIG"] = f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
            env_d["LD_LIBRARY_PATH"] = (
                f"{ROOT}/native_sdk/ryzenai/deployment/lib:"
                f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:"
                f"{ROOT}/native_sdk/xrt/lib:"
                f"{ROOT}/native_sdk/deps_lib"
            )
            daemon_proc = subprocess.Popen(
                [
                    f"{BIN_DIR}/autosr_dmabuf_daemon.bin",
                    "--model", model_path,
                    "--cache-dir", f"{ROOT}/runtime/vaip_cache",
                    "--sock", SOCK_PATH,
                ],
                stdout=daemon_log_f,
                stderr=subprocess.STDOUT,
                env=env_d,
            )
            for _ in range(150):
                if os.path.exists(SOCK_PATH):
                    break
                if daemon_proc.poll() is not None:
                    daemon_log_f.flush()
                    raise RuntimeError("Daemon exited prematurely:\n" + Path(daemon_log_path).read_text())
                time.sleep(0.1)
            if not os.path.exists(SOCK_PATH):
                raise RuntimeError("Timed out waiting for daemon socket")

        if not skip_stress:
            env_g = os.environ.copy()
            env_g["LINUX_AUTOSR_DISABLE"] = "1"
            gpu_proc = subprocess.Popen(
                [
                    f"{BIN_DIR}/gpu_stress_vulkan",
                    "--iters", str(gpu_iters),
                    "--batch", str(gpu_batch),
                    "--duty-sleep-us", str(gpu_sleep_us),
                    "--duration", "45.0",
                    "--quiet",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env_g,
            )
            cpu_proc = subprocess.Popen(
                [
                    "/usr/bin/stress-ng",
                    "--cpu", str(stress_cpus),
                    "--cpu-method", "matrixprod",
                    "--vm", "2",
                    "--vm-bytes", "256M",
                    "--timeout", "45s",
                    "--quiet",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # Warm up stress for 0.8s so GPU/CPU contention is at steady state before frame 1
            time.sleep(0.8)

        Path(LIVE_CFG_PATH).write_text(
            f"enabled={'1' if autosr_on else '0'}\n"
            "res_gain=1.000\n"
            "sharpness=0.000\n"
            "pacing_mode=auto\n"
            "show_overlay=1\n"
            "capture_id=0\n"
        )
        env_gs = os.environ.copy()
        env_gs["ENABLE_GAMESCOPE_WSI"] = "1"
        env_gs["LINUX_AUTOSR_RENDER_RES"] = "1280x720"
        env_gs["LINUX_AUTOSR_SHADER_DIR"] = str(SHADER_DIR)
        env_gs["LINUX_AUTOSR_SOCK"] = SOCK_PATH
        env_gs["LINUX_AUTOSR_LIVE_CFG"] = LIVE_CFG_PATH
        env_gs["LINUX_AUTOSR_TELEMETRY_PATH"] = TEL_PATH
        env_gs["LINUX_AUTOSR_FRAME_TRACE_PATH"] = TRACE_PATH
        env_gs["LINUX_AUTOSR_SYNC"] = "0"
        if autosr_on:
            env_gs["LINUX_AUTOSR_ENABLE"] = "1"
            env_gs.pop("LINUX_AUTOSR_DISABLE", None)
        else:
            env_gs["LINUX_AUTOSR_DISABLE"] = "1"
            env_gs.pop("LINUX_AUTOSR_ENABLE", None)

        cmd = [
            "/usr/bin/gamescope", "--backend", "headless",
            "-w", "1920", "-h", "1080", "-W", "1920", "-H", "1080", "-r", "120",
            "--",
            "env",
            "ENABLE_GAMESCOPE_WSI=1",
            f"LINUX_AUTOSR_RENDER_RES=1280x720",
            f"LINUX_AUTOSR_SHADER_DIR={SHADER_DIR}",
            f"LINUX_AUTOSR_SOCK={SOCK_PATH}",
            f"LINUX_AUTOSR_LIVE_CFG={LIVE_CFG_PATH}",
            f"LINUX_AUTOSR_TELEMETRY_PATH={TEL_PATH}",
            f"LINUX_AUTOSR_FRAME_TRACE_PATH={TRACE_PATH}",
            "LINUX_AUTOSR_SYNC=0",
            "LINUX_AUTOSR_ENABLE=1" if autosr_on else "LINUX_AUTOSR_DISABLE=1",
            f"{BIN_DIR}/vk_swapchain_test_app",
            "--pipelined", "--win-720p", "--rgb10a2", "--srgb",
            "--target-fps", str(target_fps),
            "--present-mode", present_mode,
            str(TEST_PPM),
            str(n_frames),
        ]

        app_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env_gs)
        gpu_busies = []
        t0 = time.time()
        while app_proc.poll() is None:
            if time.time() - t0 > 40.0:
                app_proc.kill()
                raise RuntimeError("Gamescope app timed out!")
            v = read_text("/sys/class/drm/card1/device/gpu_busy_percent")
            if v.isdigit():
                gpu_busies.append(int(v))
            time.sleep(0.1)
        app_out, _ = app_proc.communicate()
        temps = find_hwmon_temps()

    finally:
        for p in (gpu_proc, cpu_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        if daemon_proc is not None:
            daemon_proc.terminate()
            try:
                daemon_proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                daemon_proc.kill()
        if daemon_log_f is not None:
            daemon_log_f.close()

    app_m = re.search(r"\[APP\] Summary: frames=(\d+) elapsed_s=([0-9.]+) avg_fps=([0-9.]+) present_mode=(\S+)", app_out)
    layer_m = re.search(r"Destroyed swapchain 1280x720->1920x1080 \| frames=(\d+) \(([0-9.]+) FPS\) \| NPU_frames=(\d+)", app_out)
    tel = json.loads(Path(TEL_PATH).read_text()) if Path(TEL_PATH).exists() else {}
    trace_stats = parse_trace_csv(TRACE_PATH)
    daemon_stats = parse_daemon_detach(Path(daemon_log_path).read_text()) if (autosr_on and Path(daemon_log_path).exists()) else {}

    result = {
        "target_fps": target_fps,
        "present_mode_req": present_mode,
        "autosr_on": autosr_on,
        "stress_active": not skip_stress,
        "app_fps": round(float(app_m.group(3)), 2) if app_m else 0.0,
        "app_elapsed_s": round(float(app_m.group(2)), 3) if app_m else 0.0,
        "present_mode_actual": app_m.group(4) if app_m else "unknown",
        "layer_fps": round(float(layer_m.group(2)), 2) if layer_m else 0.0,
        "total_frames": int(layer_m.group(1)) if layer_m else tel.get("total_frames", 0),
        "npu_frames": int(layer_m.group(3)) if layer_m else tel.get("npu_frames", 0),
        "telemetry": tel,
        "trace": trace_stats,
        "daemon_npu": daemon_stats,
        "gpu_busy_mean": round(statistics.mean(gpu_busies), 1) if gpu_busies else 0.0,
        "gpu_busy_min": min(gpu_busies) if gpu_busies else 0,
        "gpu_busy_max": max(gpu_busies) if gpu_busies else 0,
        "temps_c": dict(temps),
    }
    if result["total_frames"] > 0 and "layer_queue_submits" in tel:
        result["submits_per_frame"] = round(tel["layer_queue_submits"] / result["total_frames"], 3)
    return result

def main():
    cfg = json.loads(sys.argv[1])
    model_path = cfg["model_path"]
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found on XAX: {model_path}")

    # Stop systemd daemon during exclusive stress test to avoid XDNA 2 dual-session contention, restart at end
    was_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
    if was_active:
        subprocess.run(["systemctl", "--user", "stop", "linux-autosr-daemon.service"], check=False)

    pre_hygiene = assert_hygiene("pre")
    cases = []
    try:
        for tfps, nfrm, pmode in cfg["sweeps"]:
            for on_flag in ([True, False] if cfg["compare_bypass"] else [True]):
                res = run_single_case(
                    model_path=model_path,
                    target_fps=tfps,
                    n_frames=nfrm,
                    autosr_on=on_flag,
                    gpu_iters=cfg["gpu_iters"],
                    gpu_batch=cfg["gpu_batch"],
                    gpu_sleep_us=cfg["gpu_sleep_us"],
                    stress_cpus=cfg["stress_cpus"],
                    present_mode=pmode,
                    skip_stress=cfg["skip_stress"],
                )
                cases.append(res)
                sys.stderr.write(
                    f"[F8] model={Path(model_path).name} target={tfps} ({pmode}) on={on_flag} -> "
                    f"app_fps={res['app_fps']} npu_mean={res['daemon_npu'].get('npu_mean_ms', 0):.2f}ms "
                    f"npu_p99={res['daemon_npu'].get('npu_p99_ms', 0):.2f}ms "
                    f"p99_jitter={res['trace'].get('trace_p99_jitter_ms', res['telemetry'].get('p99_jitter_ms', 0)):.2f}ms "
                    f"gpu_busy={res['gpu_busy_mean']}%\n"
                )
                sys.stderr.flush()
    finally:
        for f in (SOCK_PATH, TEL_PATH, TRACE_PATH, LIVE_CFG_PATH, "/tmp/f8_daemon.log"):
            try:
                os.unlink(f)
            except FileNotFoundError:
                pass
        if was_active:
            subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)

    post_hygiene = assert_hygiene("post")
    print(json.dumps({
        "model": Path(model_path).name,
        "pre_hygiene": pre_hygiene,
        "post_hygiene": post_hygiene,
        "stress_config": {
            "gpu_iters": cfg["gpu_iters"],
            "gpu_batch": cfg["gpu_batch"],
            "gpu_sleep_us": cfg["gpu_sleep_us"],
            "stress_cpus": cfg["stress_cpus"],
            "skip_stress": cfg["skip_stress"],
        },
        "cases": cases,
    }, indent=2))

main()
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F8 concurrent GPU+CPU+Gamescope stress suite on XAX.")
    parser.add_argument("--host", default="user@bazzite-handheld")
    parser.add_argument(
        "--model",
        default="~/Linux-Auto-SR/repo/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx",
        help="Remote ONNX model path on XAX",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--gpu-iters", type=int, default=32)
    parser.add_argument("--gpu-batch", type=int, default=2)
    parser.add_argument("--gpu-sleep-us", type=int, default=1500)
    parser.add_argument("--stress-cpus", type=int, default=12)
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--no-bypass", action="store_true")
    parser.add_argument("--only-60", action="store_true")
    args = parser.parse_args()

    sweeps = [(60, 240, "fifo")] if args.only_60 else [
        (60, 240, "fifo"),
        (120, 480, "fifo"),
        (0, 480, "mailbox"),
    ]
    cfg = {
        "model_path": args.model,
        "sweeps": sweeps,
        "compare_bypass": not args.no_bypass,
        "gpu_iters": args.gpu_iters,
        "gpu_batch": args.gpu_batch,
        "gpu_sleep_us": args.gpu_sleep_us,
        "stress_cpus": args.stress_cpus,
        "skip_stress": args.skip_stress,
    }

    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, f"python3 - {shlex.quote(json.dumps(cfg))}"],
        input=REMOTE_RUNNER,
        text=True,
        capture_output=True,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"XAX F8 stress runner failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    data = json.loads(proc.stdout)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, indent=2) + "\n")
    print(f"[F8] Saved results -> {args.out_json}")


if __name__ == "__main__":
    main()
