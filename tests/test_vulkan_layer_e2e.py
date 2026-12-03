"""End-to-end verification tests for:
1. RepConv3x3(use_asym=True) multi-branch analytic fusion (s2d_autosr_{balanced,nano}_rgb_v2).
2. VK_LAYER_LINUX_autosr container safety (zero libstdc++/libvulkan dynamic deps for Proton/UMU/Faugus).
3. Live 1280x720 -> 1920x1080 Vulkan swapchain virtualization + SCM_RIGHTS ONNX daemon pixel PSNR.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models import build_model
from models.complexity import profile_model_complexity

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def vklayer_build_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("autosr_wsl_layer_test")


@pytest.mark.parametrize(
    "model_name,expected_params_k,expected_gmacs",
    [
        ("s2d_autosr_balanced_rgb_v2", 183.19, 42.102),
        ("s2d_autosr_nano_rgb_v2", 66.78, 15.328),
    ],
)
def test_repconv_asym_analytic_fusion_exact(model_name: str, expected_params_k: float, expected_gmacs: float):
    torch.manual_seed(42)
    m = build_model(model_name, scale_key="720p").eval()
    x = torch.rand(1, 3, 120, 160)
    with torch.no_grad():
        y_train = m(x)
        _, feats = m.forward_with_features(x)
    assert len(feats) >= 2

    m.fuse_for_deploy()
    with torch.no_grad():
        y_deploy = m(x)
    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"{model_name} analytic fusion error too high: {max_diff:.2e}"

    c = profile_model_complexity(m, (1, 3, 720, 1280))
    assert abs(c["params_k"] - expected_params_k) < 0.05, f"Deploy params mismatch: {c['params_k']}"
    assert abs(c["gmacs"] - expected_gmacs) < 0.05, f"Deploy GMACs mismatch: {c['gmacs']}"


def test_vulkan_layer_720p_to_1080p_swapchain_e2e(vklayer_build_dir: Path, tmp_path: Path):
    if shutil.which("xvfb-run") is None or shutil.which("glslangValidator") is None:
        pytest.skip("xvfb-run or glslangValidator not installed in this environment")
    if not Path("/usr/share/vulkan/icd.d/lvp_icd.json").exists():
        pytest.skip("Mesa llvmpipe Vulkan ICD not installed")

    script = REPO / "scripts" / "test_vklayer_local_wsl.sh"
    assert script.exists()
    out_img = tmp_path / "vklayer_e2e_verified_1080p.png"
    env = os.environ.copy()
    env["AUTOSR_WSL_BUILD_DIR"] = str(vklayer_build_dir)
    env["AUTOSR_WSL_OUT_PNG"] = str(out_img)
    res = subprocess.run(
        ["bash", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"VK_LAYER_LINUX_autosr E2E failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[APP] SurfaceCapabilities currentExtent=1280x720" in res.stdout
    assert "[VK_LAYER_LINUX_autosr] ACTIVE 1280x720 -> 1920x1080" in res.stdout
    assert "NPU_daemon=ONLINE_XDNA2" in res.stdout
    assert "[VKLAYER E2E PIXEL VERIFIED]" in res.stdout

    # Verify Proton/UMU/Faugus container safety: zero dynamic libstdc++ or libvulkan dependency
    so_path = vklayer_build_dir / "layer" / "libVkLayer_linux_autosr.so"
    ldd_out = subprocess.check_output(["ldd", str(so_path)], text=True)
    assert "libstdc++" not in ldd_out
    assert "libvulkan" not in ldd_out

    # Verify dumped 1920x1080 image pixel PSNR directly
    gt_img = REPO / "deployment" / "test_frames" / "test_2d_rpg_1080p_gt.png"
    assert out_img.exists()
    pred = np.array(Image.open(out_img).convert("RGB"))
    gt = np.array(Image.open(gt_img).convert("RGB"))
    assert pred.shape == (1080, 1920, 3)
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    psnr = 10.0 * math.log10((255.0 ** 2) / mse)
    assert psnr > 27.8, f"Upscaled 1080p swapchain PSNR too low: {psnr:.3f} dB"


def test_vulkan_layer_zero_npu_bypass_overlay_telemetry_and_debug_capture(vklayer_build_dir: Path, tmp_path: Path):
    """Verify:
    1. True Zero-NPU Bypass (enabled=0 in decky_live.cfg) -> NPU_frames=0, clean linear present.
    2. On-Screen Performance Overlay (show_overlay=1) + Live Telemetry JSON + Live 720p/1080p Debug Capture.
    """
    build = vklayer_build_dir
    app_bin = build / "vk_swapchain_test_app"
    layer_so = build / "layer" / "libVkLayer_linux_autosr.so"
    if not app_bin.exists() or not layer_so.exists():
        pytest.skip("Run test_vulkan_layer_720p_to_1080p_swapchain_e2e first to build test binaries")
    if shutil.which("xvfb-run") is None or not Path("/usr/share/vulkan/icd.d/lvp_icd.json").exists():
        pytest.skip("xvfb-run or Mesa llvmpipe ICD unavailable")

    sock = tmp_path / "autosr_feat.sock"
    cfg = tmp_path / "decky_live.cfg"
    tel_bypass = tmp_path / "telemetry_bypass.json"
    tel_active = tmp_path / "telemetry_active.json"
    cap_dir = tmp_path / "debug_captures"

    model = REPO / "deployment" / "onnx" / "npu_u8io" / "s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx"
    if not model.exists():
        model = REPO / "deployment" / "onnx" / "npu_u8io" / "s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx"
    if not model.exists():
        model = REPO / "deployment" / "onnx" / "npu_u8io" / "s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx"

    daemon_proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO / "deployment" / "gfx_pipeline" / "autosr_dmabuf_daemon_py.py"),
            "--sock",
            str(sock),
            "--model",
            str(model),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(50):
            if sock.exists():
                break
            time.sleep(0.1)
        assert sock.exists(), "ONNX daemon failed to bind Unix socket"

        base_env = os.environ.copy()
        base_env.update(
            {
                "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json",
                "VK_ADD_LAYER_PATH": str(build),
                "VK_INSTANCE_LAYERS": "VK_LAYER_LINUX_autosr",
                "LINUX_AUTOSR_ENABLE": "1",
                "LINUX_AUTOSR_SOCK": str(sock),
                "LINUX_AUTOSR_RENDER_RES": "1280x720",
                "LINUX_AUTOSR_SHADER_DIR": str(REPO / "deployment" / "gamescope" / "shaders"),
                "LINUX_AUTOSR_SYNC": "1",
                "LINUX_AUTOSR_LIVE_CFG": str(cfg),
            }
        )

        # --- Case 1: True Zero-NPU Bypass (enabled=0) + On-Screen Overlay + Capture ---
        cfg.write_text("enabled=0\nres_gain=1.000\nsharpness=0.250\nshow_overlay=1\ncapture_id=3\n")
        env_bypass = base_env.copy()
        env_bypass["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel_bypass)
        env_bypass["LINUX_AUTOSR_CAPTURE_DIR"] = str(cap_dir)
        r_bypass = subprocess.run(
            [
                "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                str(app_bin), str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"), "5",
            ],
            env=env_bypass,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_bypass.returncode == 0, f"Bypass run failed:\n{r_bypass.stdout}\n{r_bypass.stderr}"
        assert "NPU_frames=0" in r_bypass.stdout, f"Expected TRUE ZERO-NPU BYPASS (NPU_frames=0), got:\n{r_bypass.stdout}"
        assert tel_bypass.exists(), "telemetry_bypass.json not written"
        tb = json.loads(tel_bypass.read_text())
        assert tb["upscaling_enabled"] is False
        assert tb["npu_frames"] == 0
        assert tb["total_frames"] == 5

        cap_b_lr = cap_dir / "cap_3_720p_lr.ppm"
        cap_b_sr = cap_dir / "cap_3_1080p_sr.ppm"
        assert cap_b_lr.exists() and cap_b_sr.exists(), f"Missing bypass debug capture pair in {cap_dir}"
        img_b_lr = np.array(Image.open(cap_b_lr).convert("RGB"))
        img_b_sr = np.array(Image.open(cap_b_sr).convert("RGB"))
        assert img_b_lr.shape == (720, 1280, 3)
        assert img_b_sr.shape == (1080, 1920, 3)
        bilin_ref = np.array(Image.fromarray(img_b_lr).resize((1920, 1080), Image.BILINEAR))
        osd_diff = float(np.abs(img_b_sr[16:40, 16:480].astype(np.float32) - bilin_ref[16:40, 16:480].astype(np.float32)).mean())
        body_diff = float(np.abs(img_b_sr[100:, :].astype(np.float32) - bilin_ref[100:, :].astype(np.float32)).mean())
        assert osd_diff > 10.0, f"OSD banner did not visibly render in top-left corner (mean diff={osd_diff:.2f})"
        assert body_diff < 2.5, f"Bypass blit deviated unexpectedly from linear upscale (body diff={body_diff:.2f})"

        # --- Case 2: Active + Fused LDS RCAS Sharpness + Live Telemetry + Clean 1080p SR Capture ---
        cfg.write_text("enabled=1\nres_gain=1.000\nsharpness=0.250\nshow_overlay=1\ncapture_id=7\n")
        env_active = base_env.copy()
        env_active["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel_active)
        env_active["LINUX_AUTOSR_CAPTURE_DIR"] = str(cap_dir)
        r_active = subprocess.run(
            [
                "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                str(app_bin), str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"), "5",
            ],
            env=env_active,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r_active.returncode == 0, f"Active overlay+capture run failed:\n{r_active.stdout}\n{r_active.stderr}"
        assert tel_active.exists(), "telemetry_active.json not written"
        ta = json.loads(tel_active.read_text())
        assert ta["upscaling_enabled"] is True
        assert ta["npu_frames"] >= 1
        assert ta["last_npu_ms"] > 0.0
        assert ta["total_frames"] == 5
        assert ta["p99_ms"] > 0.0
        assert abs(ta["sharpness"] - 0.25) < 1e-2
        assert ta["app_res"] == "1280x720"
        assert ta["out_res"] == "1920x1080"

        cap_lr = cap_dir / "cap_7_720p_lr.ppm"
        cap_sr = cap_dir / "cap_7_1080p_sr.ppm"
        assert cap_lr.exists() and cap_sr.exists(), f"Missing active debug capture pair in {cap_dir}"
        img_lr = np.array(Image.open(cap_lr).convert("RGB"))
        img_sr = np.array(Image.open(cap_sr).convert("RGB"))
        assert img_lr.shape == (720, 1280, 3)
        assert img_sr.shape == (1080, 1920, 3)

        gt = np.array(Image.open(REPO / "deployment" / "test_frames" / "test_2d_rpg_1080p_gt.png").convert("RGB"))
        mse = float(np.mean((img_sr.astype(np.float64) - gt.astype(np.float64)) ** 2))
        psnr = 10.0 * math.log10((255.0 ** 2) / mse)
        assert psnr > 27.5, f"Active + RCAS 0.25 capture PSNR too low: {psnr:.3f} dB"

        # --- Case 3: ASYNC_5SLOT_COHERENT 20-frame burst stress (zero deadlock/fence-race) ---
        tel_async = tmp_path / "telemetry_async.json"
        env_async = base_env.copy()
        env_async["LINUX_AUTOSR_SYNC"] = "0"
        env_async["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel_async)
        r_async = subprocess.run(
            [
                "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                str(app_bin), str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"), "20",
            ],
            env=env_async,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r_async.returncode == 0, f"ASYNC_5SLOT burst failed:\n{r_async.stdout}\n{r_async.stderr}"
        assert "ASYNC_5SLOT_COHERENT" in r_async.stdout
        assert "frames=20" in r_async.stdout
        assert tel_async.exists(), "telemetry_async.json not written"
        t_async = json.loads(tel_async.read_text())
        assert t_async["total_frames"] == 20
        assert 1 <= t_async["layer_queue_submits"] <= t_async["total_frames"], f"Expected <=1 submit/frame, got {t_async}"
        assert t_async["skipped_pre_frames"] > 0, f"Expected F5 Pre-Pass backpressure skips in 20-frame burst, got {t_async}"

        # --- Case 4: Official VK_LAYER_KHRONOS_validation BELOW VK_LAYER_LINUX_autosr ---
        # Stress-tests 3-frames-in-flight (--pipelined, NO per-frame vkQueueWaitIdle), _SRGB + MUTABLE_FORMAT (--srgb),
        # live oldSwapchain recreation (--recreate-midway), and vkGetInstanceProcAddr device hooks (--gipa-only)!
        if Path("/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json").exists():
            val_dir = tmp_path / "val_layer"
            val_dir.mkdir(parents=True, exist_ok=True)
            (val_dir / "VkLayer_linux_autosr.json").write_text(json.dumps({
                "file_format_version": "1.0.0",
                "layer": {
                    "name": "VK_LAYER_LINUX_autosr",
                    "type": "GLOBAL",
                    "library_path": str(layer_so),
                    "api_version": "1.3.275",
                    "implementation_version": "1",
                    "description": "Explicit layer for validation chain ordering",
                },
            }))
            settings_txt = tmp_path / "vk_layer_settings.txt"
            settings_txt.write_text(
                "khronos_validation.validate_sync = true\n"
                "khronos_validation.thread_safety = true\n"
                "khronos_validation.validate_core = true\n"
                "khronos_validation.report_flags = error,warn\n"
            )
            srgb_dump = tmp_path / "srgb_verified_1080p.ppm"
            cfg.write_text("enabled=1\nres_gain=1.000\nsharpness=0.000\nshow_overlay=0\ncapture_id=0\n")
            env_val = base_env.copy()
            env_val["VK_ADD_LAYER_PATH"] = str(val_dir)
            env_val["VK_INSTANCE_LAYERS"] = "VK_LAYER_LINUX_autosr:VK_LAYER_KHRONOS_validation"
            env_val["VK_LAYER_SETTINGS_PATH"] = str(settings_txt)
            env_val["VK_LOADER_DEBUG"] = "layer"
            env_val["LINUX_AUTOSR_SYNC"] = "0"
            env_val["LINUX_AUTOSR_DUMP_FRAME"] = str(srgb_dump)
            r_val = subprocess.run(
                [
                    "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                    str(app_bin), str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"), "30",
                    "--pipelined", "--srgb", "--recreate-midway", "--gipa-only",
                ],
                env=env_val,
                capture_output=True,
                text=True,
                timeout=120,
            )
            combined = r_val.stdout + "\n" + r_val.stderr
            (REPO / "results" / "validation_after_refactor.log").write_text(combined)
            assert r_val.returncode == 0, f"Validation run crashed:\n{combined[-2000:]}"
            assert "[APP] Live oldSwapchain recreation succeeded!" in combined
            # Verify VK_LAYER_LINUX_autosr sits ABOVE VK_LAYER_KHRONOS_validation (validation is on driver side!)
            pos_autosr = combined.find("VK_LAYER_LINUX_autosr\n")
            pos_val = combined.find("VK_LAYER_KHRONOS_validation\n", max(0, pos_autosr))
            assert pos_autosr >= 0 and pos_val > pos_autosr, "VK_LAYER_KHRONOS_validation must sit BELOW VK_LAYER_LINUX_autosr!"
            for bad_tok in ("VUID-", "SYNC-HAZARD", "THREADING", "Validation Error"):
                assert bad_tok not in combined, f"Khronos validation reported {bad_tok}:\n{combined[-3000:]}"

            # Verify _SRGB swapchain dump has ZERO double-gamma washout!
            if srgb_dump.exists():
                srgb_img = np.array(Image.open(srgb_dump).convert("RGB"))
                srgb_mse = float(np.mean((srgb_img.astype(np.float64) - gt.astype(np.float64)) ** 2))
                srgb_psnr = 10.0 * math.log10((255.0 ** 2) / srgb_mse)
                assert srgb_psnr > 27.5, f"_SRGB swapchain double-gamma regression! PSNR={srgb_psnr:.3f} dB"

        # --- Case 5: Live mid-run enabled 1 -> 0 -> 1 toggle + daemon restart auto-reconnect ---
        cfg.write_text("enabled=1\nres_gain=1.000\nsharpness=0.000\nshow_overlay=0\ncapture_id=0\n")
        tel_reconn = tmp_path / "telemetry_reconn.json"
        env_rc = base_env.copy()
        env_rc["LINUX_AUTOSR_SYNC"] = "0"
        env_rc["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel_reconn)
        app_proc = subprocess.Popen(
            [
                "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                str(app_bin), str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"), "50",
                "--pipelined", "--target-fps", "12",
            ],
            env=env_rc,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            time.sleep(1.0)
            cfg.write_text("enabled=0\nres_gain=1.000\nsharpness=0.000\nshow_overlay=0\ncapture_id=0\n")
            time.sleep(0.8)
            # Restart daemon mid-game while app is still running!
            daemon_proc.terminate()
            daemon_proc.wait(timeout=3)
            daemon_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO / "deployment" / "gfx_pipeline" / "autosr_dmabuf_daemon_py.py"),
                    "--sock", str(sock), "--model", str(model),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            for _ in range(50):
                if sock.exists():
                    break
                time.sleep(0.1)
            cfg.write_text("enabled=1\nres_gain=1.000\nsharpness=0.000\nshow_overlay=0\ncapture_id=0\n")
            out_rc, _ = app_proc.communicate(timeout=45)
            assert app_proc.returncode == 0, f"Reconnect test failed:\n{out_rc}"
            assert "Reconnected to native autosr-dmabuf-daemon!" in out_rc, f"Expected mid-game reconnect log:\n{out_rc}"
        finally:
            if app_proc.poll() is None:
                app_proc.kill()
    finally:
        daemon_proc.terminate()
        try:
            daemon_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            daemon_proc.kill()


def test_vulkan_layer_single_submit_backpressure_and_no_112_stutter(vklayer_build_dir: Path, tmp_path: Path):
    """Verify M2 F4/F5/F6 under backpressured NPU daemon:
    - Single vkQueueSubmit per frame (layer_queue_submits <= total_frames)
    - Backpressure-aware Pre-Pass skipping (skipped_pre_frames > 0)
    - Zero [1,1,2] reused-slot motion_gate_mode=0 frames (motion_gated_frames >= reused_slot_frames)
      in both pacing_mode=auto and pacing_mode=coherent_1f.
    """
    build = vklayer_build_dir
    app_bin = build / "vk_swapchain_test_app"
    layer_so = build / "layer" / "libVkLayer_linux_autosr.so"
    if not app_bin.exists() or not layer_so.exists():
        pytest.skip("Run test_vulkan_layer_720p_to_1080p_swapchain_e2e first to build test binaries")
    if shutil.which("xvfb-run") is None or not Path("/usr/share/vulkan/icd.d/lvp_icd.json").exists():
        pytest.skip("xvfb-run or Mesa llvmpipe ICD unavailable")

    sock = tmp_path / "autosr_m2_pacing.sock"
    cfg = tmp_path / "decky_live.cfg"
    model = REPO / "deployment" / "onnx" / "npu_u8io" / "s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx"
    if not model.exists():
        pytest.skip("Balanced u8io model not found")

    daemon_proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO / "deployment" / "gfx_pipeline" / "autosr_dmabuf_daemon_py.py"),
            "--sock",
            str(sock),
            "--model",
            str(model),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(50):
            if sock.exists():
                break
            time.sleep(0.1)
        assert sock.exists(), "ONNX daemon failed to bind Unix socket"

        base_env = os.environ.copy()
        base_env.update(
            {
                "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json",
                "VK_ADD_LAYER_PATH": str(build),
                "VK_INSTANCE_LAYERS": "VK_LAYER_LINUX_autosr",
                "LINUX_AUTOSR_ENABLE": "1",
                "LINUX_AUTOSR_SOCK": str(sock),
                "LINUX_AUTOSR_RENDER_RES": "1280x720",
                "LINUX_AUTOSR_SHADER_DIR": str(REPO / "deployment" / "gamescope" / "shaders"),
                "LINUX_AUTOSR_SYNC": "0",
                "LINUX_AUTOSR_LIVE_CFG": str(cfg),
            }
        )

        for pmode in ("auto", "coherent_1f"):
            tel = tmp_path / f"telemetry_{pmode}.json"
            cfg.write_text(
                f"enabled=1\nres_gain=1.000\nsharpness=0.000\npacing_mode={pmode}\nshow_overlay=0\ncapture_id=0\n"
            )
            env = base_env.copy()
            env["LINUX_AUTOSR_TELEMETRY_PATH"] = str(tel)
            r = subprocess.run(
                [
                    "xvfb-run", "-a", "-s", "-screen 0 1920x1080x24",
                    str(app_bin),
                    str(REPO / "deployment" / "test_frames" / "test_2d_rpg_720p_lr.ppm"),
                    "25", "--pipelined", "--target-fps", "25",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert r.returncode == 0, f"Backpressure pacing run ({pmode}) failed:\n{r.stdout}\n{r.stderr}"
            assert tel.exists(), f"Telemetry missing for {pmode}"
            data = json.loads(tel.read_text())
            assert data["total_frames"] == 25
            assert data["npu_frames"] >= 2, f"Expected >=2 NPU completions for {pmode}, got {data}"
            assert 1 <= data["layer_queue_submits"] <= data["total_frames"], (
                f"Expected <=1 vkQueueSubmit/frame for {pmode}, got {data}"
            )
            assert data["skipped_pre_frames"] > 0, (
                f"Expected F5 skipped_pre_frames > 0 under backpressure ({pmode}), got {data}"
            )
            assert data["reused_slot_frames"] > 0, (
                f"Expected reused_slot_frames > 0 under backpressure ({pmode}), got {data}"
            )
            assert data["motion_gated_frames"] >= data["reused_slot_frames"], (
                f"[1,1,2] stutter regression in {pmode}: motion_gated_frames={data['motion_gated_frames']} "
                f"< reused_slot_frames={data['reused_slot_frames']}"
            )
    finally:
        daemon_proc.terminate()
        try:
            daemon_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            daemon_proc.kill()
