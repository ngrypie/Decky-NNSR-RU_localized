"""Unit tests for the Decky Loader 3.x plugin backend (deployment/decky_plugin/main.py)
and live decky_live.cfg / implicit Vulkan layer manifest generation.
"""

import asyncio
import importlib.util
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DECKY_DIR = REPO / "deployment" / "decky_plugin"


def _load_plugin_cls():
    spec = importlib.util.spec_from_file_location("decky_autosr_main", DECKY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Plugin


def test_decky_plugin_metadata_and_frontend_files_exist():
    for fname in ("plugin.json", "package.json", "tsconfig.json", "rollup.config.js", "main.py", "src/index.tsx", "dist/index.js", "LICENSE", "install_local_decky.sh"):
        assert (DECKY_DIR / fname).exists(), f"Missing Decky plugin file: {fname}"
    assert (DECKY_DIR / "dist/index.js").stat().st_size > 1000, "dist/index.js appears empty"
    pmeta = json.loads((DECKY_DIR / "plugin.json").read_text())
    assert pmeta["name"] == "Linux Auto SR"
    assert pmeta["api_version"] == 1
    pkg = json.loads((DECKY_DIR / "package.json").read_text())
    assert "@decky/api" in pkg["dependencies"]
    assert "@decky/ui" in pkg["dependencies"]

    src_txt = (DECKY_DIR / "src/index.tsx").read_text(encoding="utf-8")
    dist_txt = (DECKY_DIR / "dist/index.js").read_text(encoding="utf-8")
    for label, txt in (("src/index.tsx", src_txt), ("dist/index.js", dist_txt)):
        assert "s2d_c64b2_m4" in txt, f"Expected 's2d_c64b2_m4' in {label}"
        assert "s2d_c64b1_m4" in txt, f"Expected 's2d_c64b1_m4' in {label}"
        assert "xax60" not in txt, f"Stale 'xax60' found in {label}"
        assert "XAX-60" not in txt, f"Stale 'XAX-60' found in {label}"
        assert "1.5s" not in txt, f"Stale '1.5s' pacing text found in {label}"


def test_decky_plugin_backend_state_live_cfg_and_implicit_manifest(tmp_path: Path):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    model_dir = base_dir / "repo" / "deployment" / "onnx" / "npu_u8io"
    model_dir.mkdir(parents=True)
    (model_dir / "s2d_c64b2_m4_pureconv_xint8_u8io.onnx").write_bytes(b"mock_q")
    (model_dir / "s2d_c64b1_m4_pureconv_xint8_u8io.onnx").write_bytes(b"mock_p")

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        await plugin._main()
        st = await plugin.get_state()
        assert st["enabled"] is True
        assert st["global_inject"] is True
        assert st["profile"] == "quality"
        assert st["sharpness"] == 0.0
        assert st["sock_path"] == str(base_dir / "run" / "autosr.sock")
        assert st["active_model"] == "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"

        # Default Decky mode is global zero-launch-arg (no enable_environment; non-game processes excluded in layer!)
        m_global = json.loads(plugin.implicit_layer_json.read_text())
        assert "enable_environment" not in m_global["layer"]
        assert m_global["layer"]["disable_environment"] == {"LINUX_AUTOSR_DISABLE": "1"}
        assert str(base_dir / "vulkan_layer" / "libVkLayer_linux_autosr.so") == m_global["layer"]["library_path"]

        # Switching global_inject off restores opt-in enable_environment
        st = await plugin.set_global_inject(False)
        assert st["global_inject"] is False
        m_optin = json.loads(plugin.implicit_layer_json.read_text())
        assert m_optin["layer"]["enable_environment"] == {"LINUX_AUTOSR_ENABLE": "1"}
        st = await plugin.set_global_inject(True)
        assert st["global_inject"] is True

        # Switch profile to perf & adjust live residual sharpness gain
        st = await plugin.set_profile("perf")
        assert st["profile"] == "perf"
        assert st["active_model"] == "s2d_c64b1_m4_pureconv_xint8_u8io.onnx"

        st = await plugin.set_res_gain(1.25)
        assert st["res_gain"] == 1.25
        st = await plugin.set_sharpness(0.45)
        assert st["sharpness"] == 0.45
        st = await plugin.set_pacing_mode("zero_lag")
        assert st["pacing_mode"] == "zero_lag"
        cfg_txt = plugin.cfg_path.read_text()
        assert "enabled=1" in cfg_txt
        assert "res_gain=1.250" in cfg_txt
        assert "sharpness=0.450" in cfg_txt
        assert "pacing_mode=zero_lag" in cfg_txt
        assert "profile=perf" in cfg_txt

        # Clamp out-of-range sharpness and disable cleanly
        st = await plugin.set_res_gain(9.9)
        assert st["res_gain"] == 1.5
        st = await plugin.set_enabled(False)
        assert st["enabled"] is False
        assert "enabled=0" in plugin.cfg_path.read_text()

        # Overlay, Debug Mode, Frame-Pair Capture & Live Telemetry
        st = await plugin.set_show_overlay(True)
        assert st["show_overlay"] is True
        assert "show_overlay=1" in plugin.cfg_path.read_text()

        st = await plugin.set_debug_mode(True)
        assert st["debug_mode"] is True
        assert plugin.capture_dir.exists()

        cap_res = await plugin.trigger_frame_capture()
        assert cap_res["ok"] is True
        assert cap_res["capture_id"] == 1
        assert "capture_id=1" in plugin.cfg_path.read_text()

        # Fresh telemetry.json should surface live status; stale should revert to STANDBY
        import time
        plugin.telemetry_path.write_text(json.dumps({
            "timestamp": time.time(),
            "active": True,
            "upscaling_enabled": True,
            "fps": 74.5,
            "last_npu_ms": 12.8,
            "app_res": "1280x720",
            "out_res": "1920x1080",
            "mem_mode": "DMA-BUF_ZERO_COPY",
            "frame_idx": 120,
            "npu_frames": 120,
        }))
        st = await plugin.get_state()
        assert st["telemetry"]["active"] is True
        assert st["telemetry"]["stale"] is False
        assert st["telemetry"]["fps"] == 74.5
        assert "Automatic DPM" in st["npu_power_policy"]

        plugin.telemetry_path.write_text(json.dumps({
            "timestamp": time.time() - 30.0,
            "active": True,
            "upscaling_enabled": True,
        }))
        st = await plugin.get_state()
        assert st["telemetry"]["active"] is False
        assert st["telemetry"]["stale"] is True

        # Switch back to quality and verify active_model resolution
        st = await plugin.set_profile("quality")
        assert st["active_model"] == "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"

    asyncio.run(_run())


def test_decky_lsfg_gamescope_wsi_conflict_detection_fix_and_restore(tmp_path: Path):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    user_home.mkdir(parents=True)
    lsfg_path = user_home / ".lsfg"
    orig_lsfg = (
        "#!/bin/sh\n# lsfg-vk-wrapper-format: 2\n"
        "case \"$appid\" in\n  3483510)\n"
        "    unset ENABLE_GAMESCOPE_WSI DISABLE_GAMESCOPE_WSI\n"
        "    ENABLE_GAMESCOPE_WSI=0\n    export ENABLE_GAMESCOPE_WSI\n    ;;\nesac\nexec \"$@\"\n"
    )
    lsfg_path.write_text(orig_lsfg)
    wa_dir = user_home / ".config" / "lsfg-vk"
    wa_dir.mkdir(parents=True)
    wa_path = wa_dir / "workarounds.json"
    orig_wa = {
        "version": 2,
        "apps": {
            "3483510": {
                "command_token_added": True,
                "non_steam": False,
                "state": {"disableGamescopeWsi": True, "disableHdr": True},
            }
        },
    }
    wa_path.write_text(json.dumps(orig_wa, indent=2) + "\n")

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        # Verify unset ENABLE_GAMESCOPE_WSI without =0 is ALSO detected as conflict!
        assert plugin._lsfg_script_strips_wsi("unset ENABLE_GAMESCOPE_WSI\nexec \"$@\"\n") is True
        st = await plugin.get_state()
        assert st["lsfg_conflict"]["has_conflict"] is True

        res = await plugin.fix_lsfg_gamescope_wsi()
        assert res["ok"] is True
        updated_lsfg = lsfg_path.read_text()
        assert "unset ENABLE_GAMESCOPE_WSI" not in updated_lsfg
        assert "ENABLE_GAMESCOPE_WSI=0" not in updated_lsfg
        assert (lsfg_path.stat().st_mode & 0o111) != 0
        wa_after = json.loads(wa_path.read_text())
        assert wa_after == {"version": 2, "apps": {}}

        st2 = await plugin.get_state()
        assert st2["lsfg_conflict"]["has_conflict"] is False
        assert st2["lsfg_conflict"]["can_restore"] is True

        # Round-trip restore back to exact original LSFG-VK workaround settings
        res_restore = await plugin.restore_lsfg_gamescope_wsi()
        assert res_restore["ok"] is True
        assert lsfg_path.read_text() == orig_lsfg
        assert json.loads(wa_path.read_text()) == orig_wa
        st3 = await plugin.get_state()
        assert st3["lsfg_conflict"]["has_conflict"] is True
        assert st3["lsfg_conflict"]["can_restore"] is False

    asyncio.run(_run())


def test_decky_per_game_profiles_and_reset_defaults(tmp_path: Path):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        await plugin._main()
        st = await plugin.get_state("3483510", "The Adventures of Elliot")
        assert st["current_app"]["app_id"] == "3483510"
        assert st["current_app"]["use_per_game"] is False

        # Enable per-game profile for AppID 3483510 and customize independently from global
        st = await plugin.set_use_per_game("3483510", "The Adventures of Elliot", True)
        assert st["current_app"]["use_per_game"] is True
        assert st["per_game_count"] == 1

        st = await plugin.set_sharpness(0.2, "3483510")
        st = await plugin.set_profile("perf", "3483510")
        st = await plugin.set_enabled(False, "3483510")
        assert st["sharpness"] == 0.2
        assert st["profile"] == "perf"
        assert st["enabled"] is False

        pg_cfg = (base_dir / "run" / "per_game" / "app_3483510.cfg").read_text()
        assert "enabled=0" in pg_cfg
        assert "sharpness=0.200" in pg_cfg
        assert "profile=perf" in pg_cfg

        # Global profile must remain untouched!
        st_global = await plugin.get_state()
        assert st_global["enabled"] is True
        assert st_global["profile"] == "quality"
        assert st_global["sharpness"] == 0.0

        # Reset plugin defaults clears per-game configs cleanly
        st_reset = await plugin.reset_plugin_defaults("3483510", "The Adventures of Elliot")
        assert st_reset["per_game_count"] == 0
        assert st_reset["current_app"]["use_per_game"] is False
        assert not (base_dir / "run" / "per_game" / "app_3483510.cfg").exists()

    asyncio.run(_run())


def test_decky_pruned_two_tier_profiles_and_legacy_migration(tmp_path: Path):
    import pytest
    spec = importlib.util.spec_from_file_location("decky_autosr_main", DECKY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.VALID_PROFILES == ("perf", "quality")

    Plugin = mod.Plugin
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    run_dir = base_dir / "run"
    run_dir.mkdir(parents=True)

    # Pre-seed legacy decky_state.json ("xax60" global + "nano"/"balanced" per_game)
    (run_dir / "decky_state.json").write_text(json.dumps({
        "enabled": False,
        "profile": "xax60",
        "per_game": {
            "3483510": {"enabled": True, "profile": "nano"},
            "1235140": {"enabled": True, "profile": "balanced"},
        },
    }))

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        st = await plugin.get_state()
        assert st["profile"] == "quality"
        assert st["enabled"] is False
        assert st["active_model"] == "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"

        st_pg1 = await plugin.get_state("3483510")
        assert st_pg1["profile"] == "perf"
        assert st_pg1["active_model"] == "s2d_c64b1_m4_pureconv_xint8_u8io.onnx"

        st_pg2 = await plugin.get_state("1235140")
        assert st_pg2["profile"] == "quality"
        assert st_pg2["active_model"] == "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"

        with pytest.raises(ValueError):
            await plugin.set_profile("xax60")
        with pytest.raises(ValueError):
            await plugin.set_profile("balanced")

        st = await plugin.set_profile("perf")
        assert st["profile"] == "perf"
        assert st["active_model"] == "s2d_c64b1_m4_pureconv_xint8_u8io.onnx"
        assert "profile=perf" in plugin.cfg_path.read_text()

        st = await plugin.set_profile("quality")
        assert st["profile"] == "quality"
        assert st["active_model"] == "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"
        assert "profile=quality" in plugin.cfg_path.read_text()

    asyncio.run(_run())


def test_decky_start_daemon_emits_cpuweight_and_profiles(tmp_path: Path, monkeypatch):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    daemon_bin = base_dir / "bin" / "autosr-dmabuf-daemon"
    daemon_bin.parent.mkdir(parents=True, exist_ok=True)
    daemon_bin.write_text("#!/bin/sh\nexit 0\n")
    daemon_bin.chmod(0o755)

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=True)
    systemd_calls = []

    def fake_user_systemd_run(args):
        systemd_calls.append(list(args))
        return subprocess.CompletedProcess(["systemctl", "--user", *args], 0, "", "")

    monkeypatch.setattr(plugin, "_stop_daemon", lambda: None)
    monkeypatch.setattr(plugin, "_user_systemd_run", fake_user_systemd_run)

    for prof in ("quality", "perf"):
        systemd_calls.clear()
        plugin._start_daemon(profile_override=prof)

        unit_path = user_home / ".config" / "systemd" / "user" / "linux-autosr-daemon.service"
        assert unit_path.exists()
        unit_txt = unit_path.read_text()
        assert "[Service]" in unit_txt
        assert "CPUWeight=1000\n" in unit_txt
        assert f"ExecStart={daemon_bin} --profile {prof} --sock {base_dir / 'run' / 'autosr.sock'}" in unit_txt
        assert "Type=simple\n" in unit_txt
        assert "Restart=on-failure\n" in unit_txt
        assert (base_dir / "run" / "daemon_profile").read_text().strip() == prof
        assert systemd_calls == [["daemon-reload"], ["restart", "linux-autosr-daemon.service"]]
