#!/usr/bin/env python3
"""M3B Part 2: Non-Destructive XAX APU Power Wall Quantification Harness.

Measures steady-state APU Package Power (amdgpu PPT in W), GPU sclk (MHz),
GPU compute throughput (gpu_stress_vulkan est_alu GFLOP/s & dispatches/s),
Gamescope 60Hz pacing/FPS, and XDNA 2 NPU latency/duty-cycle across 5 regimes:
  1. Bypass (0% NPU) — bracketed at start & end
  2. Single-Scale S2D (s2d_c32b4_r025_m2, s2d_c64b2_r025_m2, s2d_xax60_r025_m2)
  3. Right-Sized UNet-Perf (~300K-450K)
  4. Right-Sized UNet-Quality (~600K-1.5M)
  5. Oversized 2.33M UNet probe (hil_unet_qual_4lvl_256_near1x1_addL0, transient)

Runs dual steady-state 60Hz workloads:
  - f8_60hz:        gpu_stress_vulkan --duty-sleep-us 1500 + stress-ng + 60Hz fifo
  - saturated_60hz: gpu_stress_vulkan --duty-sleep-us 0    + stress-ng + 60Hz fifo (pushes onto 35W PPT wall)

Privacy & Hygiene:
  - NEVER embeds private IPs or passwords; pass --host or set AUTOSR_XAX_HOST.
  - NEVER modifies TDP, GPU DPM (must stay 'auto'), or NPU Power Mode (must stay 'default').
  - Transiently generates 2.33M only in scratch tmpdir and cleans up local + remote tmp_hil/vaip_cache in finally.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REMOTE_POWER_WALL_RUNNER = r'''
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "Linux-Auto-SR"
BIN_DIR = ROOT / "bin"
TMP_HIL = ROOT / "tmp_hil"
VAIP_CACHE = TMP_HIL / "vaip_cache"
RESULTS_DIR = ROOT / "results"
TEST_PPM = ROOT / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
SHADER_DIR = ROOT / "repo/deployment/gamescope/shaders"

SOCK_PATH = "/tmp/pw_autosr.sock"
TEL_PATH = "/tmp/pw_telemetry.json"
TRACE_PATH = "/tmp/pw_trace.csv"
LIVE_CFG_PATH = "/tmp/pw_live.cfg"
DAEMON_LOG_PATH = "/tmp/pw_daemon.log"


def read_text(p):
    try:
        return Path(p).read_text().strip()
    except Exception:
        return ""


def read_int(p):
    txt = read_text(p)
    try:
        return int(txt)
    except Exception:
        return None


def daemon_env():
    env = os.environ.copy()
    env["AUTOSR_ROOT"] = str(ROOT)
    env["XILINX_XRT"] = f"{ROOT}/native_sdk/xrt"
    env["AUTOSR_VAIP_CONFIG"] = f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json"
    env["LD_LIBRARY_PATH"] = (
        f"{ROOT}/native_sdk/ryzenai/deployment/lib:"
        f"{ROOT}/native_sdk/ryzenai/voe-4.0-linux_x86_64:"
        f"{ROOT}/native_sdk/xrt/lib:"
        f"{ROOT}/native_sdk/deps_lib"
    )
    return env


def check_npu_power_mode():
    env = daemon_env()
    p = subprocess.run(
        [f"{ROOT}/native_sdk/xrt/bin/unwrapped/xrt-smi", "examine", "--report", "all"],
        env=env,
        capture_output=True,
        text=True,
    )
    m = re.search(r"Power Mode\s*:\s*(\S+)", p.stdout)
    return m.group(1) if m else "unknown"


def discover_sensors():
    # Find DRM device with gpu_busy_percent and power_dpm_force_performance_level
    drm_dev = None
    for cand in sorted(Path("/sys/class/drm").glob("card*/device")):
        if (cand / "gpu_busy_percent").exists() and (cand / "power_dpm_force_performance_level").exists():
            drm_dev = cand
            break
    if drm_dev is None:
        drm_dev = Path("/sys/class/drm/card1/device")

    hwmons = {}
    for hdir in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        nm = read_text(hdir / "name")
        if nm:
            hwmons.setdefault(nm, hdir)

    amdgpu_hw = hwmons.get("amdgpu")
    if amdgpu_hw is None:
        for hdir in sorted((drm_dev / "hwmon").glob("hwmon*")):
            amdgpu_hw = hdir
            break

    ppt_path = None
    if amdgpu_hw is not None:
        if (amdgpu_hw / "power1_average").exists():
            ppt_path = amdgpu_hw / "power1_average"
        elif (amdgpu_hw / "power1_input").exists():
            ppt_path = amdgpu_hw / "power1_input"

    sclk_path = (amdgpu_hw / "freq1_input") if (amdgpu_hw and (amdgpu_hw / "freq1_input").exists()) else None
    edge_temp_path = (amdgpu_hw / "temp1_input") if (amdgpu_hw and (amdgpu_hw / "temp1_input").exists()) else None

    k10_hw = hwmons.get("k10temp")
    tctl_path = (k10_hw / "temp1_input") if (k10_hw and (k10_hw / "temp1_input").exists()) else None

    acpitz_hw = hwmons.get("acpitz")
    acpitz_t1 = (acpitz_hw / "temp1_input") if (acpitz_hw and (acpitz_hw / "temp1_input").exists()) else None

    asus_hw = hwmons.get("asus")
    fan1_path = (asus_hw / "fan1_input") if (asus_hw and (asus_hw / "fan1_input").exists()) else None
    fan2_path = (asus_hw / "fan2_input") if (asus_hw and (asus_hw / "fan2_input").exists()) else None

    rapl_path = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    rapl_readable = False
    try:
        if rapl_path.exists():
            _ = rapl_path.read_text()
            rapl_readable = True
    except Exception:
        rapl_readable = False

    accel_pwr_path = Path("/sys/class/accel/accel0/device/power_state")

    return {
        "drm_dev": str(drm_dev),
        "gpu_dpm_path": str(drm_dev / "power_dpm_force_performance_level"),
        "gpu_busy_path": str(drm_dev / "gpu_busy_percent"),
        "pp_dpm_sclk_path": str(drm_dev / "pp_dpm_sclk"),
        "pp_dpm_mclk_path": str(drm_dev / "pp_dpm_mclk"),
        "pp_dpm_fclk_path": str(drm_dev / "pp_dpm_fclk"),
        "pp_dpm_socclk_path": str(drm_dev / "pp_dpm_socclk"),
        "apu_ppt_path": str(ppt_path) if ppt_path else None,
        "gpu_sclk_path": str(sclk_path) if sclk_path else None,
        "amdgpu_edge_temp_path": str(edge_temp_path) if edge_temp_path else None,
        "k10temp_tctl_path": str(tctl_path) if tctl_path else None,
        "acpitz_temp1_path": str(acpitz_t1) if acpitz_t1 else None,
        "fan1_path": str(fan1_path) if fan1_path else None,
        "fan2_path": str(fan2_path) if fan2_path else None,
        "npu_power_state_path": str(accel_pwr_path) if accel_pwr_path.exists() else None,
        "rapl_readable": rapl_readable,
    }


def snapshot_host_platform():
    dmi_name = read_text("/sys/class/dmi/id/product_name")
    dmi_ver = read_text("/sys/class/dmi/id/product_version")
    kernel = os.uname().release
    armoury_base = Path("/sys/class/firmware-attributes/asus-armoury/attributes")
    pl1 = read_int(armoury_base / "ppt_pl1_spl/current_value")
    pl2 = read_int(armoury_base / "ppt_pl2_sppt/current_value")
    pl3 = read_int(armoury_base / "ppt_pl3_fppt/current_value")
    ttp = read_text("/sys/devices/platform/asus-nb-wmi/throttle_thermal_policy")

    cpu0 = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    ac_online = read_int("/sys/class/power_supply/AC0/online")
    bat_status = read_text("/sys/class/power_supply/BAT0/status")
    bat_cap = read_int("/sys/class/power_supply/BAT0/capacity")

    return {
        "model": f"{dmi_name}_{dmi_ver}".strip("_") or "XAX",
        "kernel": kernel,
        "asus_armoury_ppt_w": {"pl1_spl": pl1, "pl2_sppt": pl2, "pl3_fppt": pl3},
        "throttle_thermal_policy": ttp,
        "cpu_governor": read_text(cpu0 / "scaling_governor"),
        "cpu_epp": read_text(cpu0 / "energy_performance_preference"),
        "cpu_boost": read_text("/sys/devices/system/cpu/cpufreq/boost"),
        "cpu_scaling_max_freq_khz": read_int(cpu0 / "scaling_max_freq"),
        "power_supply": {
            "ac_online": ac_online,
            "bat_status": bat_status,
            "bat_capacity": bat_cap,
        },
    }


def assert_hygiene(stage: str, sensors: dict):
    pod = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True)
    if pod.stdout.strip():
        raise RuntimeError(f"[{stage}] podman ps -q is NOT empty: {pod.stdout.strip()}")
    dpm = read_text(sensors["gpu_dpm_path"])
    if dpm != "auto":
        raise RuntimeError(f"[{stage}] GPU DPM is {dpm!r}, expected 'auto'")
    npu_mode = check_npu_power_mode()
    if npu_mode != "default":
        raise RuntimeError(f"[{stage}] NPU Power Mode is {npu_mode!r}, expected 'default'")
    return {"podman_empty": True, "gpu_dpm": dpm, "npu_power_mode": npu_mode}


def parse_active_dpm_mhz(txt: str):
    for line in txt.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)\s*Mhz", line, flags=re.IGNORECASE)
            if m:
                return int(m.group(1))
    return None


def sample_once(sensors: dict):
    ppt_uw = read_int(sensors["apu_ppt_path"]) if sensors["apu_ppt_path"] else None
    sclk_hz = read_int(sensors["gpu_sclk_path"]) if sensors["gpu_sclk_path"] else None
    busy = read_int(sensors["gpu_busy_path"])
    mclk = parse_active_dpm_mhz(read_text(sensors["pp_dpm_mclk_path"]))
    fclk = parse_active_dpm_mhz(read_text(sensors["pp_dpm_fclk_path"]))
    socclk = parse_active_dpm_mhz(read_text(sensors["pp_dpm_socclk_path"]))
    edge_mc = read_int(sensors["amdgpu_edge_temp_path"]) if sensors["amdgpu_edge_temp_path"] else None
    tctl_mc = read_int(sensors["k10temp_tctl_path"]) if sensors["k10temp_tctl_path"] else None
    fan1 = read_int(sensors["fan1_path"]) if sensors["fan1_path"] else None
    fan2 = read_int(sensors["fan2_path"]) if sensors["fan2_path"] else None
    npu_ps = read_text(sensors["npu_power_state_path"]) if sensors["npu_power_state_path"] else ""

    return {
        "ppt_w": (ppt_uw / 1e6) if ppt_uw is not None else None,
        "sclk_mhz": (sclk_hz / 1e6) if sclk_hz is not None else None,
        "gpu_busy_pct": busy,
        "mclk_mhz": mclk,
        "fclk_mhz": fclk,
        "socclk_mhz": socclk,
        "edge_c": (edge_mc / 1000.0) if edge_mc is not None else None,
        "tctl_c": (tctl_mc / 1000.0) if tctl_mc is not None else None,
        "fan1_rpm": fan1,
        "fan2_rpm": fan2,
        "npu_power_state": npu_ps,
    }


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def summarize_series(vals, digits=3):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(clean)
    return {
        "mean": round(statistics.mean(clean), digits),
        "p50": round(percentile(s, 0.50), digits),
        "p95": round(percentile(s, 0.95), digits),
        "min": round(s[0], digits),
        "max": round(s[-1], digits),
    }


def mode_or_mean(vals):
    clean = [v for v in vals if v is not None]
    if not clean:
        return 0
    try:
        return statistics.mode(clean)
    except Exception:
        return round(statistics.mean(clean))


def parse_trace_jitter(path: str):
    p = Path(path)
    if not p.exists():
        return 0.0
    dts = []
    for line in p.read_text().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 2:
            fid = int(parts[0])
            dt = float(parts[1])
            if fid > 1 and 0.0 < dt < 2000.0:
                dts.append(dt)
    dts.sort()
    if len(dts) < 3:
        return 0.0
    return round(max(0.0, percentile(dts, 0.99) - percentile(dts, 0.50)), 3)


def parse_daemon_detach(log_text: str):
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


def sample_idle_baseline(sensors: dict, duration_sec: float, sample_hz: int):
    interval = 1.0 / max(1, sample_hz)
    samples = []
    n = max(10, int(duration_sec * sample_hz))
    for _ in range(n):
        samples.append(sample_once(sensors))
        time.sleep(interval)
    return {
        "samples_count": len(samples),
        "apu_ppt_w": summarize_series([s["ppt_w"] for s in samples], 3),
        "gpu_sclk_mhz": summarize_series([s["sclk_mhz"] for s in samples], 1),
        "gpu_busy_pct": summarize_series([s["gpu_busy_pct"] for s in samples], 1),
        "temps_c": {
            "amdgpu_edge_mean": round(statistics.mean([s["edge_c"] for s in samples if s["edge_c"] is not None]), 2),
            "k10temp_tctl_mean": round(statistics.mean([s["tctl_c"] for s in samples if s["tctl_c"] is not None]), 2),
        },
        "fan_rpm_mean": {
            "fan1": round(statistics.mean([s["fan1_rpm"] for s in samples if s["fan1_rpm"] is not None]), 0) if any(s["fan1_rpm"] is not None for s in samples) else 0,
            "fan2": round(statistics.mean([s["fan2_rpm"] for s in samples if s["fan2_rpm"] is not None]), 0) if any(s["fan2_rpm"] is not None for s in samples) else 0,
        },
        "npu_power_state": mode_or_mean([s["npu_power_state"] for s in samples if s["npu_power_state"]]),
    }


def run_regime(
    regime_spec: dict,
    stress_cfg: dict,
    sensors: dict,
    denv: dict,
    warmup_sec: float,
    window_sec: float,
    sample_hz: int,
    ac_online_expected: int,
):
    autosr_on = bool(regime_spec["autosr_on"])
    model_path = regime_spec.get("remote_model_path", "")
    if autosr_on and not Path(model_path).exists():
        raise FileNotFoundError(f"Missing model on XAX: {model_path}")

    for f in (SOCK_PATH, TEL_PATH, TRACE_PATH, LIVE_CFG_PATH, DAEMON_LOG_PATH):
        try:
            os.unlink(f)
        except FileNotFoundError:
            pass

    daemon_proc = None
    daemon_log_f = None
    gpu_proc = None
    cpu_proc = None
    samples = []
    app_out = ""
    gpu_out = ""

    total_frames = max(120, int((warmup_sec + window_sec) * 60))
    stress_dur = int(warmup_sec + window_sec + 25.0)
    interval = 1.0 / max(1, sample_hz)

    try:
        if autosr_on:
            daemon_log_f = open(DAEMON_LOG_PATH, "w+")
            daemon_proc = subprocess.Popen(
                [
                    str(BIN_DIR / "autosr_dmabuf_daemon.bin"),
                    "--model", model_path,
                    "--cache-dir", str(VAIP_CACHE),
                    "--sock", SOCK_PATH,
                ],
                stdout=daemon_log_f,
                stderr=subprocess.STDOUT,
                env=denv,
            )
            for _ in range(450):
                if os.path.exists(SOCK_PATH):
                    break
                if daemon_proc.poll() is not None:
                    daemon_log_f.flush()
                    raise RuntimeError(f"Daemon exited early for {regime_spec['id']}:\n" + Path(DAEMON_LOG_PATH).read_text())
                time.sleep(0.1)
            if not os.path.exists(SOCK_PATH):
                raise RuntimeError(f"Timed out waiting for daemon socket for {regime_spec['id']}")

        env_g = os.environ.copy()
        env_g["LINUX_AUTOSR_DISABLE"] = "1"
        gpu_proc = subprocess.Popen(
            [
                str(BIN_DIR / "gpu_stress_vulkan"),
                "--iters", str(stress_cfg["gpu_iters"]),
                "--batch", str(stress_cfg["gpu_batch"]),
                "--duty-sleep-us", str(stress_cfg["gpu_sleep_us"]),
                "--duration", str(float(stress_dur)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env_g,
        )
        cpu_proc = subprocess.Popen(
            [
                "/usr/bin/stress-ng",
                "--cpu", str(stress_cfg["stress_cpus"]),
                "--cpu-method", "matrixprod",
                "--vm", "2",
                "--vm-bytes", "256M",
                "--timeout", f"{stress_dur}s",
                "--quiet",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)

        Path(LIVE_CFG_PATH).write_text(
            f"enabled={'1' if autosr_on else '0'}\n"
            "res_gain=1.000\n"
            "sharpness=0.000\n"
            "pacing_mode=auto\n"
            "show_overlay=0\n"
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
            "LINUX_AUTOSR_RENDER_RES=1280x720",
            f"LINUX_AUTOSR_SHADER_DIR={SHADER_DIR}",
            f"LINUX_AUTOSR_SOCK={SOCK_PATH}",
            f"LINUX_AUTOSR_LIVE_CFG={LIVE_CFG_PATH}",
            f"LINUX_AUTOSR_TELEMETRY_PATH={TEL_PATH}",
            f"LINUX_AUTOSR_FRAME_TRACE_PATH={TRACE_PATH}",
            "LINUX_AUTOSR_SYNC=0",
            "LINUX_AUTOSR_ENABLE=1" if autosr_on else "LINUX_AUTOSR_DISABLE=1",
            str(BIN_DIR / "vk_swapchain_test_app"),
            "--pipelined", "--win-720p", "--rgb10a2", "--srgb",
            "--target-fps", "60",
            "--present-mode", "fifo",
            str(TEST_PPM),
            str(total_frames),
        ]

        app_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env_gs)
        t_start = time.time()
        max_timeout = warmup_sec + window_sec + 35.0
        while app_proc.poll() is None:
            el = time.time() - t_start
            if el > max_timeout:
                app_proc.kill()
                raise RuntimeError(f"Gamescope timed out on {regime_spec['id']}")
            if el >= warmup_sec:
                samples.append(sample_once(sensors))
            time.sleep(interval)

        app_out, _ = app_proc.communicate()

        if gpu_proc is not None and gpu_proc.poll() is None:
            gpu_proc.terminate()
            try:
                gpu_out, _ = gpu_proc.communicate(timeout=4)
            except subprocess.TimeoutExpired:
                gpu_proc.kill()
                gpu_out, _ = gpu_proc.communicate()
        elif gpu_proc is not None:
            gpu_out, _ = gpu_proc.communicate()

        if cpu_proc is not None and cpu_proc.poll() is None:
            cpu_proc.terminate()
            try:
                cpu_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                cpu_proc.kill()

        if daemon_proc is not None:
            for _ in range(20):
                daemon_log_f.flush()
                if "Client detached after" in Path(DAEMON_LOG_PATH).read_text():
                    break
                time.sleep(0.1)
    finally:
        for p in (gpu_proc, cpu_proc):
            if p is not None and p.poll() is None:
                p.kill()
        if daemon_proc is not None:
            daemon_proc.terminate()
            try:
                daemon_proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                daemon_proc.kill()
        if daemon_log_f is not None:
            daemon_log_f.close()

    # Check AC power & DPM didn't change mid-run
    ac_now = read_int("/sys/class/power_supply/AC0/online")
    if ac_online_expected is not None and ac_now != ac_online_expected:
        raise RuntimeError(f"AC0/online changed mid-run ({ac_online_expected} -> {ac_now})")
    dpm_now = read_text(sensors["gpu_dpm_path"])
    if dpm_now != "auto":
        raise RuntimeError(f"GPU DPM changed mid-run to {dpm_now!r}")

    app_m = re.search(r"\[APP\] Summary: frames=(\d+) elapsed_s=([0-9.]+) avg_fps=([0-9.]+) present_mode=(\S+)", app_out)
    layer_m = re.search(r"Destroyed swapchain 1280x720->1920x1080 \| frames=(\d+) \(([0-9.]+) FPS\) \| NPU_frames=(\d+)", app_out)
    gpu_m = re.search(r"\[gpu_stress\] Finished: dispatches=(\d+) elapsed=([0-9.]+)s est_alu=([0-9.]+) GFLOP/s", gpu_out)

    tel = json.loads(Path(TEL_PATH).read_text()) if Path(TEL_PATH).exists() else {}
    trace_jitter = parse_trace_jitter(TRACE_PATH)
    daemon_stats = parse_daemon_detach(Path(DAEMON_LOG_PATH).read_text()) if (autosr_on and Path(DAEMON_LOG_PATH).exists()) else {}

    npu_frames = int(layer_m.group(3)) if layer_m else tel.get("npu_frames", 0)
    total_f = int(layer_m.group(1)) if layer_m else tel.get("total_frames", 0)
    npu_mean_ms = float(daemon_stats.get("npu_mean_ms", 0.0)) if autosr_on else 0.0
    if autosr_on and (npu_mean_ms <= 0.0 or npu_frames == 0):
        raise RuntimeError(f"NPU did not engage on {regime_spec['id']} (npu_frames={npu_frames}, npu_mean_ms={npu_mean_ms})")

    gpu_dispatches = int(gpu_m.group(1)) if gpu_m else 0
    gpu_elapsed = float(gpu_m.group(2)) if gpu_m else 0.0
    gpu_gflops = round(float(gpu_m.group(3)), 2) if gpu_m else 0.0
    gpu_disp_per_s = round(gpu_dispatches / gpu_elapsed, 2) if gpu_elapsed > 0.0 else 0.0

    edge_vals = [s["edge_c"] for s in samples if s["edge_c"] is not None]
    tctl_vals = [s["tctl_c"] for s in samples if s["tctl_c"] is not None]
    fan1_vals = [s["fan1_rpm"] for s in samples if s["fan1_rpm"] is not None]
    fan2_vals = [s["fan2_rpm"] for s in samples if s["fan2_rpm"] is not None]

    res = {
        "model": Path(model_path).name if autosr_on else "Bypass (0% NPU)",
        "family": regime_spec["family"],
        "tier": regime_spec["tier"],
        "params_k": regime_spec["params_k"],
        "autosr_on": autosr_on,
        "samples_count": len(samples),
        "apu_ppt_w": summarize_series([s["ppt_w"] for s in samples], 3),
        "gpu_sclk_mhz": summarize_series([s["sclk_mhz"] for s in samples], 1),
        "gpu_busy_pct": summarize_series([s["gpu_busy_pct"] for s in samples], 1),
        "gpu_mclk_mhz_mode": mode_or_mean([s["mclk_mhz"] for s in samples]),
        "gpu_fclk_mhz_mode": mode_or_mean([s["fclk_mhz"] for s in samples]),
        "gpu_socclk_mhz_mode": mode_or_mean([s["socclk_mhz"] for s in samples]),
        "gpu_est_alu_gflops": gpu_gflops,
        "gpu_dispatches": gpu_dispatches,
        "gpu_elapsed_s": round(gpu_elapsed, 3),
        "gpu_dispatches_per_sec": gpu_disp_per_s,
        "app_fps": round(float(app_m.group(3)), 2) if app_m else 0.0,
        "layer_fps": round(float(layer_m.group(2)), 2) if layer_m else 0.0,
        "trace_p99_jitter_ms": trace_jitter,
        "npu_frames": npu_frames,
        "total_frames": total_f,
        "npu_mean_ms": round(npu_mean_ms, 3),
        "npu_p50_ms": round(float(daemon_stats.get("npu_p50_ms", 0.0)), 3) if autosr_on else 0.0,
        "npu_p95_ms": round(float(daemon_stats.get("npu_p95_ms", 0.0)), 3) if autosr_on else 0.0,
        "npu_p99_ms": round(float(daemon_stats.get("npu_p99_ms", 0.0)), 3) if autosr_on else 0.0,
        "npu_duty_cycle_60hz_pct": round(npu_mean_ms / 16.6667 * 100.0, 2) if autosr_on else 0.0,
        "temps_c": {
            "amdgpu_edge_mean": round(statistics.mean(edge_vals), 2) if edge_vals else 0.0,
            "amdgpu_edge_end": round(edge_vals[-1], 2) if edge_vals else 0.0,
            "k10temp_tctl_mean": round(statistics.mean(tctl_vals), 2) if tctl_vals else 0.0,
        },
        "fan_rpm_mean": {
            "fan1": round(statistics.mean(fan1_vals), 0) if fan1_vals else 0.0,
            "fan2": round(statistics.mean(fan2_vals), 0) if fan2_vals else 0.0,
        },
        "npu_power_state": mode_or_mean([s["npu_power_state"] for s in samples if s["npu_power_state"]]),
    }

    sys.stderr.write(
        f"  [{stress_cfg['name']}] {regime_spec['id']:22s} | PPT={res['apu_ppt_w']['mean']:5.2f}W | "
        f"sclk={res['gpu_sclk_mhz']['mean']:6.1f}MHz | GPU={res['gpu_est_alu_gflops']:7.1f} GFLOP/s | "
        f"app={res['app_fps']:5.2f}fps | NPU={res['npu_mean_ms']:5.2f}ms ({res['npu_duty_cycle_60hz_pct']:4.1f}%)\n"
    )
    sys.stderr.flush()
    return res


def main():
    cfg = json.loads(sys.argv[1])

    pg = subprocess.run(
        ["pgrep", "-af", "npu_ort_engine|autosr_unified_live|gpu_stress_vulkan|stress-ng|gamescope"],
        capture_output=True,
        text=True,
    )
    if pg.stdout.strip():
        raise RuntimeError(f"Competing job already active on XAX:\n{pg.stdout.strip()}")

    VAIP_CACHE.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
        os.unlink(f)

    sensors = discover_sensors()
    host_platform = snapshot_host_platform()
    ac_online_expected = host_platform["power_supply"]["ac_online"]

    was_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
    if was_active:
        subprocess.run(["systemctl", "--user", "stop", "linux-autosr-daemon.service"], check=False)
        time.sleep(0.5)

    pre_hygiene = assert_hygiene("pre_power_wall", sensors)
    denv = daemon_env()
    idle_baseline = sample_idle_baseline(sensors, duration_sec=5.0, sample_hz=cfg["sample_hz"])
    sys.stderr.write(
        f"[Idle] PPT={idle_baseline['apu_ppt_w']['mean']:.2f}W | "
        f"sclk={idle_baseline['gpu_sclk_mhz']['mean']:.1f}MHz | "
        f"edge={idle_baseline['temps_c']['amdgpu_edge_mean']:.1f}C\n"
    )
    sys.stderr.flush()

    workloads_out = {}
    try:
        for wcfg in cfg["workloads"]:
            regimes_out = {}
            for idx, rspec in enumerate(cfg["regimes"]):
                if idx > 0:
                    time.sleep(cfg["cooldown_sec"])
                regimes_out[rspec["id"]] = run_regime(
                    regime_spec=rspec,
                    stress_cfg=wcfg,
                    sensors=sensors,
                    denv=denv,
                    warmup_sec=cfg["warmup_sec"],
                    window_sec=cfg["window_sec"],
                    sample_hz=cfg["sample_hz"],
                    ac_online_expected=ac_online_expected,
                )
            workloads_out[wcfg["name"]] = {
                "stress_config": {
                    "gpu_iters": wcfg["gpu_iters"],
                    "gpu_batch": wcfg["gpu_batch"],
                    "gpu_sleep_us": wcfg["gpu_sleep_us"],
                    "stress_cpus": wcfg["stress_cpus"],
                },
                "regimes": regimes_out,
            }
            time.sleep(cfg["cooldown_sec"])
    finally:
        for f in (SOCK_PATH, TEL_PATH, TRACE_PATH, LIVE_CFG_PATH, DAEMON_LOG_PATH):
            try:
                os.unlink(f)
            except FileNotFoundError:
                pass
        for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
            try:
                os.unlink(f)
            except OSError:
                pass
        if was_active:
            subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)
            time.sleep(1.0)

    post_hygiene = assert_hygiene("post_power_wall", sensors)
    post_hygiene["daemon_active"] = (
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
    )

    print(json.dumps({
        "host_platform": host_platform,
        "sensors_discovered": sensors,
        "pre_hygiene": pre_hygiene,
        "post_hygiene": post_hygiene,
        "idle_baseline": idle_baseline,
        "workloads": workloads_out,
    }, indent=2))


main()
'''


def ssh_run(host: str, cmd: str, stdin_text: Optional[str] = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, cmd],
        input=stdin_text,
        text=True,
        capture_output=True,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if check and proc.returncode != 0:
        raise RuntimeError(f"SSH command failed (rc={proc.returncode}): {cmd}\n{proc.stdout}\n{proc.stderr}")
    return proc


def snapshot_remote_vaip_cache(host: str) -> List[str]:
    p = ssh_run(host, "ls -1 ~/Linux-Auto-SR/runtime/vaip_cache 2>/dev/null || true")
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def cleanup_remote_xax(host: str, orig_vaip_entries: Optional[List[str]]) -> Dict[str, Any]:
    cleanup_py = r'''
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path.home() / "Linux-Auto-SR"
orig_entries = set(json.loads(sys.argv[1]))

subprocess.run(["pkill", "-f", "gpu_stress_vulkan|stress-ng|vk_swapchain_test_app"], check=False)
shutil.rmtree(ROOT / "tmp_hil", ignore_errors=True)
for pat in (
    str(ROOT / "results/ort_profile*.json"),
    "/tmp/pw_*",
    "/tmp/f8_*",
):
    for f in glob.glob(pat):
        try:
            os.unlink(f)
        except OSError:
            pass

vaip_dir = ROOT / "runtime/vaip_cache"
pruned = []
if vaip_dir.exists():
    for entry in vaip_dir.iterdir():
        if entry.name not in orig_entries:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            pruned.append(entry.name)

subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)
time.sleep(1.5)
daemon_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
pod = subprocess.run(["podman", "ps", "-q"], capture_output=True, text=True).stdout.strip()
dpm = Path("/sys/class/drm/card1/device/power_dpm_force_performance_level").read_text().strip()

env = os.environ.copy()
env["XILINX_XRT"] = f"{ROOT}/native_sdk/xrt"
env["LD_LIBRARY_PATH"] = f"{ROOT}/native_sdk/xrt/lib:{ROOT}/native_sdk/deps_lib"
xrt = subprocess.run(
    [f"{ROOT}/native_sdk/xrt/bin/unwrapped/xrt-smi", "examine", "--report", "all"],
    env=env, capture_output=True, text=True,
)
m = re.search(r"Power Mode\s*:\s*(\S+)", xrt.stdout)
npu_mode = m.group(1) if m else "unknown"

print(json.dumps({
    "daemon_active": daemon_active,
    "podman_empty": (pod == ""),
    "gpu_dpm": dpm,
    "npu_power_mode": npu_mode,
    "pruned_runtime_vaip_entries": pruned,
}, indent=2))
'''
    p = ssh_run(
        host,
        f"python3 - {shlex.quote(json.dumps(orig_vaip_entries or []))}",
        stdin_text=cleanup_py,
        check=True,
    )
    return json.loads(p.stdout)


def resolve_unet_winner_paths(
    rightsized_json: Path,
    unet_perf_arg: Optional[Path],
    unet_qual_arg: Optional[Path],
) -> Tuple[Tuple[Path, Optional[float], str], Tuple[Path, Optional[float], str]]:
    probe_u8io_dir = REPO_ROOT / "deployment/onnx/hil_unet_probes/u8io"
    rs_data = json.loads(rightsized_json.read_text()) if rightsized_json.exists() else {}
    winners = rs_data.get("winners", {})

    def _resolve(arg_p: Optional[Path], tier_key: str) -> Tuple[Path, Optional[float], str]:
        w = winners.get(tier_key) or {}
        w_name = w.get("name")
        winner_filename = f"{w_name}_nhwc_u8io.onnx" if w_name else None
        if arg_p is not None:
            p = arg_p if arg_p.is_absolute() else (REPO_ROOT / arg_p)
            if winner_filename is not None and p.name == winner_filename and w.get("params_k") is not None:
                params_k: Optional[float] = float(w["params_k"])
            else:
                params_k = None
            return p, params_k, p.name
        if not w_name:
            raise FileNotFoundError(f"Could not find {tier_key} winner in {rightsized_json}; pass --unet-perf/--unet-qual")
        p = probe_u8io_dir / f"{w_name}_nhwc_u8io.onnx"
        if not p.exists():
            raise FileNotFoundError(f"Winner ONNX not found: {p}")
        return p, float(w["params_k"]), w_name

    return (
        _resolve(unet_perf_arg, "UNet-Perf"),
        _resolve(unet_qual_arg, "UNet-Quality"),
    )


def get_s2d_exact_params_k() -> Dict[str, float]:
    from models import build_model
    out: Dict[str, float] = {}
    for key, mname in [
        ("s2d_perf", "s2d_autosr_nano_c32b4_rgb"),
        ("s2d_balanced", "s2d_autosr_nano_c64b2_rgb"),
        ("s2d_quality", "s2d_autosr_xax60_rgb"),
    ]:
        m = build_model(mname, scale_key="720p").fuse_for_deploy()
        out[key] = round(sum(p.numel() for p in m.parameters()) / 1e3, 2)
    return out


def generate_transient_233m_probe(tmp_dir: Path, calib_manifest: Path) -> Tuple[Path, Path, float]:
    from deployment.quantize_npu import build_calibration_tensors_from_manifest
    from scripts.hil_unet_screen import export_quantize_verify_probe, prepare_calib_subset

    calib_sub = prepare_calib_subset(calib_manifest, tmp_dir / "calib_probe_8.json", 8)
    x_cal_np = build_calibration_tensors_from_manifest(calib_sub, r_down=2, luma_only=False)[0]
    x_cal = torch.from_numpy(x_cal_np).float()

    spec = {
        "name": "hil_unet_qual_4lvl_256_near1x1_addL0",
        "part": "power_wall_transient",
        "tier_target": "UNet-Oversized-2.33M",
        "kwargs": {
            "scale_key": "720p",
            "channel_schedule": (32, 64, 128, 256),
            "enc_blocks": (1, 1, 2, 2),
            "dec_blocks": (1, 1, 1),
            "down_mode": "conv_s2",
            "up_mode": "nearest_1x1",
            "skip_mode": "concat",
            "l0_skip_mode": "add",
            "residual_limit": 0.25,
            "base_mode": "catmull_rom_5tap",
        },
    }
    info = export_quantize_verify_probe(spec, tmp_dir, calib_sub, x_cal, seed=3007)
    return Path(info["u8io_onnx"]), Path(info["io_quant_json"]), float(info["params_k"])


def compute_summary_and_deltas(workload_data: Dict[str, Any]) -> None:
    regimes = workload_data["regimes"]
    b_start = regimes.get("bypass_start")
    b_end = regimes.get("bypass_end")
    if b_start and b_end:
        ref_ppt = 0.5 * (b_start["apu_ppt_w"]["mean"] + b_end["apu_ppt_w"]["mean"])
        ref_sclk = 0.5 * (b_start["gpu_sclk_mhz"]["mean"] + b_end["gpu_sclk_mhz"]["mean"])
        ref_gflops = 0.5 * (b_start["gpu_est_alu_gflops"] + b_end["gpu_est_alu_gflops"])
        ref_disp = 0.5 * (b_start["gpu_dispatches_per_sec"] + b_end["gpu_dispatches_per_sec"])
        ref_fps = 0.5 * (b_start["app_fps"] + b_end["app_fps"])
        bypass_drift_w = round(b_end["apu_ppt_w"]["mean"] - b_start["apu_ppt_w"]["mean"], 3)
        bypass_drift_gflops = round(b_end["gpu_est_alu_gflops"] - b_start["gpu_est_alu_gflops"], 2)
    else:
        ref = b_start or b_end
        ref_ppt = ref["apu_ppt_w"]["mean"]
        ref_sclk = ref["gpu_sclk_mhz"]["mean"]
        ref_gflops = ref["gpu_est_alu_gflops"]
        ref_disp = ref["gpu_dispatches_per_sec"]
        ref_fps = ref["app_fps"]
        bypass_drift_w = 0.0
        bypass_drift_gflops = 0.0

    workload_data["bypass_reference"] = {
        "apu_ppt_w_mean": round(ref_ppt, 3),
        "gpu_sclk_mhz_mean": round(ref_sclk, 1),
        "gpu_est_alu_gflops": round(ref_gflops, 2),
        "gpu_dispatches_per_sec": round(ref_disp, 2),
        "app_fps": round(ref_fps, 2),
        "drift_end_minus_start_ppt_w": bypass_drift_w,
        "drift_end_minus_start_gflops": bypass_drift_gflops,
    }

    summary_table = []
    for r_id, r in regimes.items():
        d_ppt = round(r["apu_ppt_w"]["mean"] - ref_ppt, 3)
        d_sclk = round(r["gpu_sclk_mhz"]["mean"] - ref_sclk, 1)
        d_gflops = round(r["gpu_est_alu_gflops"] - ref_gflops, 2)
        d_gflops_pct = round((d_gflops / ref_gflops) * 100.0, 2) if ref_gflops > 0.0 else 0.0
        d_fps = round(r["app_fps"] - ref_fps, 2)
        r["deltas_vs_bypass"] = {
            "delta_apu_ppt_w": d_ppt,
            "delta_gpu_sclk_mhz": d_sclk,
            "delta_gpu_gflops": d_gflops,
            "delta_gpu_gflops_pct": d_gflops_pct,
            "delta_app_fps": d_fps,
        }
        summary_table.append({
            "regime": r_id,
            "family": r["family"],
            "tier": r["tier"],
            "params_k": r["params_k"],
            "apu_ppt_w_mean": r["apu_ppt_w"]["mean"],
            "delta_apu_ppt_w": d_ppt,
            "gpu_sclk_mhz_mean": r["gpu_sclk_mhz"]["mean"],
            "delta_gpu_sclk_mhz": d_sclk,
            "gpu_busy_mean_pct": r["gpu_busy_pct"]["mean"],
            "gpu_est_alu_gflops": r["gpu_est_alu_gflops"],
            "delta_gpu_gflops": d_gflops,
            "delta_gpu_gflops_pct": d_gflops_pct,
            "app_fps": r["app_fps"],
            "delta_app_fps": d_fps,
            "npu_mean_ms": r["npu_mean_ms"],
            "npu_p99_ms": r["npu_p99_ms"],
            "npu_duty_cycle_60hz_pct": r["npu_duty_cycle_60hz_pct"],
            "amdgpu_edge_c_mean": r["temps_c"]["amdgpu_edge_mean"],
        })
    workload_data["summary_table"] = summary_table

    savings = {}
    r_233m = regimes.get("unet_oversized_233m")
    if r_233m:
        for key, label in [("unet_perf", "unet_perf_vs_233m"), ("unet_quality", "unet_quality_vs_233m")]:
            r_rs = regimes.get(key)
            if r_rs:
                savings[label] = {
                    "saved_apu_w": round(r_233m["apu_ppt_w"]["mean"] - r_rs["apu_ppt_w"]["mean"], 3),
                    "saved_gpu_sclk_mhz": round(r_rs["gpu_sclk_mhz"]["mean"] - r_233m["gpu_sclk_mhz"]["mean"], 1),
                    "saved_gpu_gflops": round(r_rs["gpu_est_alu_gflops"] - r_233m["gpu_est_alu_gflops"], 2),
                    "saved_gpu_gflops_pct": round(
                        ((r_rs["gpu_est_alu_gflops"] - r_233m["gpu_est_alu_gflops"]) / r_233m["gpu_est_alu_gflops"]) * 100.0, 2
                    ) if r_233m["gpu_est_alu_gflops"] > 0.0 else 0.0,
                    "saved_npu_ms": round(r_233m["npu_mean_ms"] - r_rs["npu_mean_ms"], 3),
                    "saved_duty_cycle_pct": round(r_233m["npu_duty_cycle_60hz_pct"] - r_rs["npu_duty_cycle_60hz_pct"], 2),
                }
    workload_data["right_sizing_savings"] = savings


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantify XAX APU Power Wall across 5 AutoSR regimes.")
    parser.add_argument("--host", default=os.environ.get("AUTOSR_XAX_HOST", ""), help="SSH target user@host (or set AUTOSR_XAX_HOST)")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/ally_x_hardware/xax_apu_power_wall_analysis.json")
    parser.add_argument("--rightsized-json", type=Path, default=REPO_ROOT / "results/ally_x_hardware/hil_unet_rightsized.json")
    parser.add_argument("--unet-perf", type=Path, default=None, help="Path to UNet-Perf u8io.onnx")
    parser.add_argument("--unet-qual", type=Path, default=None, help="Path to UNet-Quality u8io.onnx")
    parser.add_argument("--calib-manifest", type=Path, default=REPO_ROOT / "datasets/manifests_v2/calib_720p_diverse.json")
    parser.add_argument("--include-233m", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-sec", type=float, default=3.0)
    parser.add_argument("--window-sec", type=float, default=12.0)
    parser.add_argument("--cooldown-sec", type=float, default=5.0)
    parser.add_argument("--sample-hz", type=int, default=10)
    parser.add_argument("--workload", choices=("both", "f8", "saturated"), default="both")
    parser.add_argument("--tmp-dir", type=Path, default=None, help="Local scratch directory for transient 2.33M export")
    args = parser.parse_args()

    if not args.host:
        raise SystemExit("ERROR: --host or AUTOSR_XAX_HOST env var is required.")

    (perf_onnx, perf_params_k, _), (qual_onnx, qual_params_k, _) = resolve_unet_winner_paths(
        args.rightsized_json, args.unet_perf, args.unet_qual
    )
    perf_io = perf_onnx.with_suffix(".io_quant.json")
    qual_io = qual_onnx.with_suffix(".io_quant.json")
    for p in (perf_onnx, perf_io, qual_onnx, qual_io):
        if not p.exists():
            raise FileNotFoundError(f"Missing required model/quant file: {p}")

    s2d_params = get_s2d_exact_params_k()
    orig_vaip_entries = snapshot_remote_vaip_cache(args.host)
    remote_home = ssh_run(args.host, "echo $HOME").stdout.strip()

    workloads_cfg = []
    if args.workload in ("both", "f8"):
        workloads_cfg.append({"name": "f8_60hz", "gpu_iters": 32, "gpu_batch": 2, "gpu_sleep_us": 1500, "stress_cpus": 12})
    if args.workload in ("both", "saturated"):
        workloads_cfg.append({"name": "saturated_60hz", "gpu_iters": 32, "gpu_batch": 2, "gpu_sleep_us": 0, "stress_cpus": 12})

    local_tmp_dir = (
        args.tmp_dir
        if args.tmp_dir is not None
        else (REPO_ROOT / "deployment/onnx/hil_unet_probes/.tmp_power_wall")
    )
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        upload_files = [str(perf_onnx), str(perf_io), str(qual_onnx), str(qual_io)]
        regimes_cfg: List[Dict[str, Any]] = [
            {"id": "bypass_start", "family": "Bypass", "tier": "bypass_0pct", "params_k": 0.0, "autosr_on": False},
            {
                "id": "s2d_perf",
                "family": "S2D",
                "tier": "perf",
                "params_k": s2d_params["s2d_perf"],
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/repo/deployment/onnx/npu_u8io/s2d_c32b4_r025_m2_pureconv_xint8_u8io.onnx",
            },
            {
                "id": "s2d_balanced",
                "family": "S2D",
                "tier": "balanced",
                "params_k": s2d_params["s2d_balanced"],
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/repo/deployment/onnx/npu_u8io/s2d_c64b2_r025_m2_pureconv_xint8_u8io.onnx",
            },
            {
                "id": "s2d_quality",
                "family": "S2D",
                "tier": "quality",
                "params_k": s2d_params["s2d_quality"],
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/repo/deployment/onnx/npu_u8io/s2d_xax60_r025_m2_pureconv_xint8_u8io.onnx",
            },
            {
                "id": "unet_perf",
                "family": "UNet_RightSized",
                "tier": "perf",
                "params_k": perf_params_k,
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{perf_onnx.name}",
            },
            {
                "id": "unet_quality",
                "family": "UNet_RightSized",
                "tier": "quality",
                "params_k": qual_params_k,
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{qual_onnx.name}",
            },
        ]

        if args.include_233m:
            print("[PowerWall] Generating transient 2.33M oversized UNet probe on CPU...")
            onnx_233m, io_233m, params_233m_k = generate_transient_233m_probe(local_tmp_dir, args.calib_manifest)
            upload_files.extend([str(onnx_233m), str(io_233m)])
            regimes_cfg.append({
                "id": "unet_oversized_233m",
                "family": "UNet_M2B_Oversized",
                "tier": "oversized_2.33M",
                "params_k": params_233m_k,
                "autosr_on": True,
                "remote_model_path": f"{remote_home}/Linux-Auto-SR/tmp_hil/models/{onnx_233m.name}",
            })

        regimes_cfg.append(
            {"id": "bypass_end", "family": "Bypass", "tier": "bypass_0pct", "params_k": 0.0, "autosr_on": False}
        )

        ssh_run(args.host, "mkdir -p ~/Linux-Auto-SR/tmp_hil/models ~/Linux-Auto-SR/tmp_hil/vaip_cache")
        subprocess.run(
            ["rsync", "-az", *upload_files, f"{args.host}:~/Linux-Auto-SR/tmp_hil/models/"],
            check=True,
        )

        run_cfg = {
            "warmup_sec": args.warmup_sec,
            "window_sec": args.window_sec,
            "cooldown_sec": args.cooldown_sec,
            "sample_hz": args.sample_hz,
            "workloads": workloads_cfg,
            "regimes": regimes_cfg,
        }
        print(f"[PowerWall] Running XAX steady-state power wall suite ({[w['name'] for w in workloads_cfg]})...")
        proc = ssh_run(
            args.host,
            f"python3 - {shlex.quote(json.dumps(run_cfg))}",
            stdin_text=REMOTE_POWER_WALL_RUNNER,
            check=True,
        )
        remote_res = json.loads(proc.stdout)
    finally:
        shutil.rmtree(local_tmp_dir, ignore_errors=True)
        post_cleanup_hygiene = cleanup_remote_xax(args.host, orig_vaip_entries)

    for wname, wdata in remote_res["workloads"].items():
        compute_summary_and_deltas(wdata)

    # Analytical battery-TDP (15W & 17W) headroom projection based on measured 35W AC deltas
    battery_projections = {}
    ref_wk = remote_res["workloads"].get("saturated_60hz") or remote_res["workloads"].get("f8_60hz")
    if ref_wk:
        for r_id, r in ref_wk["regimes"].items():
            if not r["autosr_on"]:
                continue
            d_w = max(0.0, float(r["deltas_vs_bypass"]["delta_apu_ppt_w"]))
            npu_ms = float(r["npu_mean_ms"])
            duty_60 = float(r["npu_duty_cycle_60hz_pct"])
            battery_projections[r_id] = {
                "measured_delta_apu_w": round(d_w, 3),
                "measured_npu_ms_60hz": npu_ms,
                "measured_duty_60hz_pct": duty_60,
                "share_of_15w_battery_pct": round((d_w / 15.0) * 100.0, 2),
                "share_of_17w_battery_pct": round((d_w / 17.0) * 100.0, 2),
                "margin_to_16_67ms_cliff_ms": round(16.6667 - npu_ms, 2),
            }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_platform": remote_res["host_platform"],
        "hygiene": {
            "pre": remote_res["pre_hygiene"],
            "post_runner": remote_res["post_hygiene"],
            "post_cleanup": post_cleanup_hygiene,
        },
        "sensors_discovered": remote_res["sensors_discovered"],
        "methodology": {
            "warmup_sec": args.warmup_sec,
            "steady_state_window_sec": args.window_sec,
            "cooldown_sec": args.cooldown_sec,
            "sample_hz": args.sample_hz,
            "target_fps": 60,
            "note": "No TDP/DPM modifications; gpu_dpm=auto, npu_power_mode=default, podman empty.",
        },
        "idle_baseline": remote_res["idle_baseline"],
        "workloads": remote_res["workloads"],
        "battery_15w_17w_analytical_projections": battery_projections,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[DONE] Saved XAX APU power wall analysis -> {args.out_json}")


if __name__ == "__main__":
    main()
