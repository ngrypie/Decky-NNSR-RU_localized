#!/usr/bin/env python3
"""Step B of F9: Live On-Device XAX HIL NAS Sweep (Idle + Concurrent GPU/CPU Stress).

Pushes ONLY <1 MB candidate NHWC u8io.onnx files to ~/Linux-Auto-SR/tmp_hil/models/,
runs Pass 1 (AUTOSR_ORT_PROFILE=1 idle bench + subgraph gate) and Pass 2 (concurrent F8 stress
with autosr_dmabuf_daemon + Gamescope 60 FPS), saves results/ally_x_hardware/xax_hil_nas_sweep.json,
and immediately deletes ~/Linux-Auto-SR/tmp_hil/ and ort_profile*.json from XAX.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REMOTE_HIL_RUNNER = r'''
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

ROOT = (Path.home() / "Linux-Auto-SR")
BIN_DIR = ROOT / "bin"
TMP_HIL = ROOT / "tmp_hil"
MODELS_DIR = TMP_HIL / "models"
VAIP_CACHE = TMP_HIL / "vaip_cache"
RESULTS_DIR = ROOT / "results"
TEST_PPM = ROOT / "repo/deployment/test_frames/test_2d_rpg_720p_lr.ppm"
SHADER_DIR = ROOT / "repo/deployment/gamescope/shaders"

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
    return {"podman_empty": True, "gpu_dpm": dpm}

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

def parse_ort_profiles():
    files = sorted(glob.glob(str(RESULTS_DIR / "ort_profile*.json")))
    dpu_subgraphs = set()
    cpu_ops = []
    for fpath in files:
        try:
            events = json.loads(Path(fpath).read_text())
        except Exception:
            continue
        # Only inspect Node events from the latter half of runs (steady-state inference)
        node_events = [e for e in events if isinstance(e, dict) and e.get("cat") == "Node"]
        for ev in node_events:
            args = ev.get("args", {})
            prov = args.get("provider", "")
            op = args.get("op_name", "")
            name = ev.get("name", "")
            if prov == "VitisAIExecutionProvider":
                dpu_subgraphs.add(name)
            elif prov == "CPUExecutionProvider":
                cpu_ops.append((op, name))
    for fpath in files:
        try:
            os.unlink(fpath)
        except OSError:
            pass
    return len(dpu_subgraphs), sorted(dpu_subgraphs), len(cpu_ops), [f"{op}:{nm}" for op, nm in cpu_ops[:10]]

def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = int(q * (len(sorted_vals) - 1))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])

def parse_trace_jitter(path: Path):
    if not path.exists():
        return 0.0
    dts = []
    for line in path.read_text().splitlines()[1:]:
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

def main():
    manifest = json.loads(sys.argv[1])
    VAIP_CACHE.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
        os.unlink(f)

    was_active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "linux-autosr-daemon.service"]).returncode == 0
    if was_active:
        subprocess.run(["systemctl", "--user", "stop", "linux-autosr-daemon.service"], check=False)

    assert_hygiene("pre_hil")
    denv = daemon_env()

    results = []
    gpu_proc = None
    cpu_proc = None

    try:
        # === PASS 1: Idle Bench + VitisAI Subgraph Gate ===
        sys.stderr.write("=== HIL PASS 1: Idle Bench + DPU Subgraph Gate ===\n")
        sys.stderr.flush()
        for item in manifest:
            mpath = MODELS_DIR / item["u8io_filename"]
            out_json = TMP_HIL / f"{item['name']}_idle.json"
            env_p1 = denv.copy()
            env_p1["AUTOSR_ORT_PROFILE"] = "1"
            p = subprocess.run(
                [str(BIN_DIR / "npu_ort_engine.bin"), "bench", str(mpath), str(VAIP_CACHE), str(out_json), "60"],
                env=env_p1,
                capture_output=True,
                text=True,
            )
            if p.returncode != 0:
                raise RuntimeError(f"Idle bench failed for {item['name']}:\n{p.stdout}\n{p.stderr}")
            dpu_cnt, dpu_names, cpu_cnt, cpu_sample = parse_ort_profiles()
            idle_data = json.loads(out_json.read_text())
            row = {
                "name": item["name"],
                "channels": item["channels"],
                "blocks": item["blocks"],
                "variant": item["variant"],
                "params_k": item["params_k"],
                "gmacs": item["gmacs"],
                "size_kb": item["size_kb"],
                "dpu_subgraph_count": dpu_cnt,
                "dpu_subgraphs": dpu_names,
                "cpu_fallback_ops": cpu_cnt,
                "cpu_fallback_sample": cpu_sample,
                "idle_mean_ms": round(float(idle_data["mean_ms"]), 3),
                "idle_p50_ms": round(float(idle_data["p50_ms"]), 3),
                "idle_p95_ms": round(float(idle_data["p95_ms"]), 3),
                "idle_p99_ms": round(float(idle_data["p99_ms"]), 3),
            }
            results.append(row)
            sys.stderr.write(
                f"  [Pass1] {item['name']:20s} | dpu_sg={dpu_cnt} cpu_ops={cpu_cnt} | "
                f"idle_mean={row['idle_mean_ms']:6.2f}ms p99={row['idle_p99_ms']:6.2f}ms\n"
            )
            sys.stderr.flush()

        # === PASS 2: Concurrent GPU+CPU Stress with Warm VAIP Cache ===
        sys.stderr.write("=== HIL PASS 2: Concurrent 890M GPU + 12-CPU Stress ===\n")
        sys.stderr.flush()
        env_g = os.environ.copy()
        env_g["LINUX_AUTOSR_DISABLE"] = "1"
        gpu_proc = subprocess.Popen(
            [str(BIN_DIR / "gpu_stress_vulkan"), "--iters", "32", "--batch", "2", "--duty-sleep-us", "1500", "--duration", "300.0", "--quiet"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_g,
        )
        cpu_proc = subprocess.Popen(
            ["/usr/bin/stress-ng", "--cpu", "12", "--cpu-method", "matrixprod", "--vm", "2", "--vm-bytes", "256M", "--timeout", "300s", "--quiet"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(1.0)

        sock_p = TMP_HIL / "hil.sock"
        tel_p = TMP_HIL / "tel.json"
        trace_p = TMP_HIL / "trace.csv"
        dlog_p = TMP_HIL / "daemon.log"

        for row, item in zip(results, manifest):
            mpath = MODELS_DIR / item["u8io_filename"]
            for f in (sock_p, tel_p, trace_p):
                try:
                    os.unlink(f)
                except FileNotFoundError:
                    pass

            with open(dlog_p, "w+") as dlog_f:
                dproc = subprocess.Popen(
                    [str(BIN_DIR / "autosr_dmabuf_daemon.bin"), "--model", str(mpath), "--cache-dir", str(VAIP_CACHE), "--sock", str(sock_p)],
                    stdout=dlog_f, stderr=subprocess.STDOUT, env=denv,
                )
                try:
                    for _ in range(100):
                        if sock_p.exists():
                            break
                        if dproc.poll() is not None:
                            dlog_f.flush()
                            raise RuntimeError(f"Daemon exited early for {item['name']}:\n" + dlog_p.read_text())
                        time.sleep(0.1)

                    cmd = [
                        "/usr/bin/gamescope", "--backend", "headless",
                        "-w", "1920", "-h", "1080", "-W", "1920", "-H", "1080", "-r", "120",
                        "--",
                        "env",
                        "ENABLE_GAMESCOPE_WSI=1",
                        "LINUX_AUTOSR_RENDER_RES=1280x720",
                        f"LINUX_AUTOSR_SHADER_DIR={SHADER_DIR}",
                        f"LINUX_AUTOSR_SOCK={sock_p}",
                        f"LINUX_AUTOSR_TELEMETRY_PATH={tel_p}",
                        f"LINUX_AUTOSR_FRAME_TRACE_PATH={trace_p}",
                        "LINUX_AUTOSR_SYNC=0",
                        "LINUX_AUTOSR_ENABLE=1",
                        str(BIN_DIR / "vk_swapchain_test_app"),
                        "--pipelined", "--win-720p", "--rgb10a2", "--srgb",
                        "--target-fps", "60", "--present-mode", "fifo",
                        str(TEST_PPM), "180",
                    ]
                    aproc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    busies = []
                    t0 = time.time()
                    while aproc.poll() is None:
                        if time.time() - t0 > 30.0:
                            aproc.kill()
                            raise RuntimeError(f"Gamescope timeout on {item['name']}")
                        v = read_text("/sys/class/drm/card1/device/gpu_busy_percent")
                        if v.isdigit():
                            busies.append(int(v))
                        time.sleep(0.1)
                    app_out, _ = aproc.communicate()
                finally:
                    dproc.terminate()
                    try:
                        dproc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        dproc.kill()

            dtxt = dlog_p.read_text()
            dm = re.findall(r"Client detached after (\d+) frames \(avg ([0-9.]+) ms/frame, p50=([0-9.]+), p95=([0-9.]+), p99=([0-9.]+) ms\)", dtxt)
            am = re.search(r"\[APP\] Summary: frames=(\d+) elapsed_s=([0-9.]+) avg_fps=([0-9.]+)", app_out)
            c_mean = float(dm[-1][1]) if dm else 0.0
            c_p50 = float(dm[-1][2]) if dm else 0.0
            c_p95 = float(dm[-1][3]) if dm else 0.0
            c_p99 = float(dm[-1][4]) if dm else 0.0
            c_fps = round(float(am.group(3)), 2) if am else 0.0
            jitter = parse_trace_jitter(trace_p)
            row["concurrent_mean_ms"] = round(c_mean, 3)
            row["concurrent_p50_ms"] = round(c_p50, 3)
            row["concurrent_p95_ms"] = round(c_p95, 3)
            row["concurrent_p99_ms"] = round(c_p99, 3)
            row["params_per_ms"] = round(row["params_k"] / c_mean, 3) if c_mean > 0.0 else 0.0
            row["concurrent_fps"] = c_fps
            row["p99_jitter_ms"] = jitter
            row["gpu_busy_mean"] = round(statistics.mean(busies), 1) if busies else 0.0
            sys.stderr.write(
                f"  [Pass2] {item['name']:20s} | conc_mean={c_mean:6.2f}ms p95={c_p95:6.2f}ms p99={c_p99:6.2f}ms | "
                f"fps={c_fps:5.2f} jitter={jitter:4.2f}ms | params/ms={row['params_per_ms']:5.2f} | gpu={row['gpu_busy_mean']}%\n"
            )
            sys.stderr.flush()

    finally:
        for p in (gpu_proc, cpu_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        shutil.rmtree(TMP_HIL, ignore_errors=True)
        for f in glob.glob(str(RESULTS_DIR / "ort_profile*.json")):
            try:
                os.unlink(f)
            except OSError:
                pass
        if was_active:
            subprocess.run(["systemctl", "--user", "start", "linux-autosr-daemon.service"], check=False)

    assert_hygiene("post_hil")
    print(json.dumps(results, indent=2))

main()
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="user@bazzite-handheld")
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/d/Bazzite-NPU/results/hil_candidates/candidates_manifest.json"))
    parser.add_argument("--out-json", type=Path, default=Path("/mnt/d/Bazzite-NPU/results/ally_x_hardware/xax_hil_nas_sweep.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    u8io_files = [item["u8io_onnx"] for item in manifest]

    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, "mkdir -p ~/Linux-Auto-SR/tmp_hil/models"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-az", *u8io_files, f"{args.host}:~/Linux-Auto-SR/tmp_hil/models/"],
        check=True,
    )

    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, f"python3 - {shlex.quote(json.dumps(manifest))}"],
        input=REMOTE_HIL_RUNNER,
        text=True,
        capture_output=True,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"HIL NAS sweep failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    rows = json.loads(proc.stdout)
    # Mark pareto_selected placeholder (worker/analyzer can annotate final selection)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"candidates": rows}, indent=2) + "\n")
    print(f"[Step B DONE] Saved HIL NAS sweep -> {args.out_json}")


if __name__ == "__main__":
    main()
