"""Unit tests for the Decky Loader 3.x plugin backend (deployment/decky_plugin/main.py)
and live decky_live.cfg / implicit Vulkan layer manifest generation.

Контракт: две модели (профили) quality/perf + pmode + установка xrt-smi в один клик.
"""

import asyncio
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DECKY_DIR = REPO / "deployment" / "decky_plugin"

DEFAULT_MODEL = "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"
PERF_MODEL = "s2d_c64b1_m4_pureconv_xint8_u8io.onnx"


def _decode_js_escapes(s: str) -> str:
    r"""Escape-последовательности \uXXXX / \xXX бандла -> символы.

    Компилятор TS в @decky/rollup выводит часть строк бандла в escaped-виде
    (например, «С» как \u0421), часть — литералами (08.12.2026).
    Проверки фронтенд-контракта к dist выполняем по декодированному тексту,
    иначе они зависят от детали кодировки сборки, а не от контракта.
    """
    s = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)
    s = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), s)
    return s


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
    assert "faugus" not in pmeta["publish"]["description"].lower()
    pkg = json.loads((DECKY_DIR / "package.json").read_text())
    assert "@decky/api" in pkg["dependencies"]
    assert "@decky/ui" in pkg["dependencies"]

    src_txt = (DECKY_DIR / "src/index.tsx").read_text(encoding="utf-8")
    # dist проверяем по декодированному тексту: TS-компилятор может выводить
    # строки и в \uXXXX-escaped-виде (см. _decode_js_escapes).
    dist_txt = _decode_js_escapes((DECKY_DIR / "dist/index.js").read_text(encoding="utf-8"))
    for label, txt in (("src/index.tsx", src_txt), ("dist/index.js", dist_txt)):
        # Текущий контракт: set_profile + pmode + one-click установка xrt-smi + 3 заголовка вкладок
        # (вкладка «Режим NPU» удалена 09.12.2026: статус применения больше не показывается,
        # ошибка применения — плашкой над слайдером NPU на вкладке «Главная»)
        assert "set_profile" in txt, f"Expected 'set_profile' in {label}"
        assert "set_npu_pmode" in txt, f"Expected 'set_npu_pmode' in {label}"
        assert "install_xrt_smi" in txt, f"Expected 'install_xrt_smi' in {label}"
        assert "get_xrt_install_status" in txt, f"Expected 'get_xrt_install_status' in {label}"
        assert "Главная" in txt, f"Expected tab title 'Главная' in {label}"
        assert "Модель" in txt, f"Expected tab title 'Модель' in {label}"
        assert "Режим NPU" not in txt, f"Stale 'Режим NPU' tab in {label}"
        assert "Применён режим" not in txt, f"Stale pmode success plate in {label}"
        assert "Ожидание применения" not in txt, f"Stale pmode idle plate in {label}"
        assert "Не удалось применить режим NPU" in txt, f"Missing pmode error plate in {label}"
        assert "Установить xrt-smi в один клик" in txt, f"Missing xrt-smi install button in {label}"
        assert "Обработка активна" not in txt, f"Stale 'Включить' toggle description in {label}"
        assert "Дополнительно" in txt, f"Expected tab title 'Дополнительно' in {label}"
        # Переименованный раздел мощности NPU (08.12.2026): «Профиль производительности NPU»
        assert "Профиль производительности NPU" in txt, f"Expected NPU perf-profile title in {label}"
        assert "Режим мощности NPU" not in txt, f"Stale 'Режим мощности NPU' title in {label}"
        # Убранная информация про усечение 2^-9 в заголовке профилей моделей
        assert "усечение 2^-9" not in txt, f"Stale truncation info in {label}"
        # Турбо некликабелен без сети: фронт читает ac_online и вешает disabled
        assert "ac_online" in txt, f"Expected 'ac_online' usage in {label}"
        # CSS-фиксы слайдеров (08.12.2026): кламп трека по колонке + слот значения
        assert "SliderControlPanelGroup" in txt, f"Missing slider clamp rule in {label}"
        assert "max-content" in txt, f"Missing slider value-slot rule in {label}"
        # Режимы выравнивания: слайдер из трёх остановок вместо трёх кнопок
        # (08.12.2026); старые подписи-кнопки удалены, новые есть
        assert "Auto: адаптивный режим" not in txt, f"Stale pacing button label in {label}"
        assert "Синхронизация" in txt, f"Missing pacing slider label in {label}"
        assert "(Neural Detail)" not in txt, f"Stale Neural Detail suffix in {label}"
        # Резкость: читаемая формулировка вместо «резкость против звона» (08.12.2026)
        assert "Резкость против звона" not in txt, f"Stale sharpness label in {label}"
        assert "Резкость изображения" in txt, f"Missing sharpness label in {label}"
        # NPU: слайдер переехал на вкладку «Главная», имена режимов — иконки (09.12.2026)
        assert "Мощность NPU" not in txt, f"Stale NPU slider label in {label}"
        assert "⚡" in txt, f"Missing NPU notch icons in {label}"
        assert "Масштабирование" in txt, f"Missing scaling section title in {label}"
        # Укрупнение иконок NPU: обёртка-класс + scoped-правило (09.12.2026)
        assert "autosr-npu-slider" in txt, f"Missing NPU slider icon wrapper in {label}"
        # Турбо: автовыбор при подключении питания — в описании режима (09.12.2026)
        assert "выбирается автоматически" in txt, f"Missing turbo auto-select note in {label}"
        # Плашка «Применяется для игры» убрана: тогл per-game вынесен над вкладками (09.12.2026)
        assert "Применяется для игры" not in txt, f"Stale scope plate in {label}"
        # Плашки/статус: border-box, иначе width:100% выступает за колонку вправо
        assert "boxSizing" in txt, f"Missing boxSizing fix in {label}"
        # Удалённые контракты должны оставаться удалёнными
        assert "faugus" not in txt.lower(), f"Stale Faugus reference in {label}"
        assert "configure_faugus_flatpak" not in txt, f"Stale Faugus callable in {label}"
        assert "set_model" not in txt, f"Stale 'set_model' in {label}"
        assert "available_models" not in txt, f"Stale 'available_models' in {label}"
        assert "1.5s" not in txt, f"Stale '1.5s' pacing text found in {label}"


def test_decky_plugin_backend_state_live_cfg_and_implicit_manifest(tmp_path: Path, monkeypatch):
    # Детерминированное отсутствие xrt-smi: PATH-поиск пуст; абсолютные кандидаты — во tmp_path.
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    model_dir = base_dir / "repo" / "deployment" / "onnx" / "npu_u8io"
    model_dir.mkdir(parents=True)
    (model_dir / DEFAULT_MODEL).write_bytes(b"mock_q")
    (model_dir / PERF_MODEL).write_bytes(b"mock_p")

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        await plugin._main()
        st = await plugin.get_state()
        assert st["enabled"] is True
        assert st["global_inject"] is True
        assert st["profile"] == "quality"
        assert st["active_model"] == DEFAULT_MODEL
        assert st["sharpness"] == 0.0
        assert st["sock_path"] == str(base_dir / "run" / "autosr.sock")

        # Удалённые поля не должны протекать в ответ
        assert "model" not in st
        assert "available_models" not in st
        assert "npu_power_policy" not in st
        assert "faugus_flatpak_installed" not in st
        assert "per_game" not in st

        # Контракт pmode с честной деградацией без xrt-smi
        assert st["npu_pmode"] == "default"
        assert st["npu_pmodes"] == ["default", "powersaver", "balanced", "performance", "turbo"]
        assert st["xrt_smi"]["available"] is False
        assert st["npu_pmode_applied"] == ""
        assert st["npu_pmode_error"] == ""

        # Дефолтный режим Decky — глобальный, без аргументов запуска
        m_global = json.loads(plugin.implicit_layer_json.read_text())
        assert "enable_environment" not in m_global["layer"]
        assert m_global["layer"]["disable_environment"] == {"LINUX_AUTOSR_DISABLE": "1"}
        assert str(base_dir / "vulkan_layer" / "libVkLayer_linux_autosr.so") == m_global["layer"]["library_path"]

        # Выключение global_inject возвращает opt-in enable_environment
        st = await plugin.set_global_inject(False)
        assert st["global_inject"] is False
        m_optin = json.loads(plugin.implicit_layer_json.read_text())
        assert m_optin["layer"]["enable_environment"] == {"LINUX_AUTOSR_ENABLE": "1"}
        st = await plugin.set_global_inject(True)
        assert st["global_inject"] is True

        # Переключение модели (профиля) и валидация: принимаются ТОЛЬКО quality/perf
        st = await plugin.set_profile("perf")
        assert st["profile"] == "perf"
        assert st["active_model"] == PERF_MODEL
        for bad in (
            "nano", "balanced", "xax60", "TURBO",
            DEFAULT_MODEL, PERF_MODEL,
            "../evil.onnx", "",
        ):
            with pytest.raises(ValueError):
                await plugin.set_profile(bad)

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
        # VK-слой не читает профиль из live-cfg; ключ туда не пишем
        assert "profile=" not in cfg_txt

        # Clamp вне диапазона и корректное выключение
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

        # Свежий telemetry.json -> живой статус; протухший -> STANDBY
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

        plugin.telemetry_path.write_text(json.dumps({
            "timestamp": time.time() - 30.0,
            "active": True,
            "upscaling_enabled": True,
        }))
        st = await plugin.get_state()
        assert st["telemetry"]["active"] is False
        assert st["telemetry"]["stale"] is True

        # Возврат к дефолтной модели и проверка резолва active_model
        st = await plugin.set_profile("quality")
        assert st["profile"] == "quality"
        assert st["active_model"] == DEFAULT_MODEL

        # Отсутствующий файл модели должен честно деградировать (без исключения, с флагом)
        (model_dir / DEFAULT_MODEL).unlink()
        st = await plugin.get_state()
        assert st["profile"] == "quality"
        assert st["model_file_missing"] is True
        (model_dir / DEFAULT_MODEL).write_bytes(b"mock_q")
        st = await plugin.get_state()
        assert st["model_file_missing"] is False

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
        # Проверка: unset ENABLE_GAMESCOPE_WSI без =0 ТАКЖЕ детектируется как конфликт!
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

        # Round-trip восстановление точных исходных настроек LSFG-VK
        res_restore = await plugin.restore_lsfg_gamescope_wsi()
        assert res_restore["ok"] is True
        assert lsfg_path.read_text() == orig_lsfg
        assert json.loads(wa_path.read_text()) == orig_wa
        st3 = await plugin.get_state()
        assert st3["lsfg_conflict"]["has_conflict"] is True
        assert st3["lsfg_conflict"]["can_restore"] is False

    asyncio.run(_run())


def test_decky_per_game_profiles_and_reset_defaults(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        await plugin._main()
        st = await plugin.get_state("3483510", "The Adventures of Elliot")
        assert st["current_app"]["app_id"] == "3483510"
        assert st["current_app"]["use_per_game"] is False

        # Включение индивидуальных настроек для AppID 3483510 независимо от глобальных
        st = await plugin.set_use_per_game("3483510", "The Adventures of Elliot", True)
        assert st["current_app"]["use_per_game"] is True
        assert st["per_game_count"] == 1

        st = await plugin.set_sharpness(0.2, "3483510")
        st = await plugin.set_profile("perf", "3483510")
        st = await plugin.set_enabled(False, "3483510")
        assert st["sharpness"] == 0.2
        assert st["profile"] == "perf"
        assert st["active_model"] == PERF_MODEL
        assert st["enabled"] is False

        pg_cfg = (base_dir / "run" / "per_game" / "app_3483510.cfg").read_text()
        assert "enabled=0" in pg_cfg
        assert "sharpness=0.200" in pg_cfg
        assert "profile=" not in pg_cfg

        # Пер-игровой pmode хранится в пер-игровой зоне; глобальная зона не тронута
        st = await plugin.set_npu_pmode("turbo", "3483510")
        assert st["npu_pmode"] == "turbo"
        assert plugin._state["per_game"]["3483510"]["npu_pmode"] == "turbo"
        with pytest.raises(ValueError):
            await plugin.set_npu_pmode("TURBO")
        with pytest.raises(ValueError):
            await plugin.set_npu_pmode("")

        # Глобальные значения должны остаться нетронутыми!
        st_global = await plugin.get_state()
        assert st_global["enabled"] is True
        assert st_global["profile"] == "quality"
        assert st_global["active_model"] == DEFAULT_MODEL
        assert st_global["npu_pmode"] == "default"
        assert st_global["sharpness"] == 0.0

        # Сброс к дефолтам чистит пер-игровые конфиги и восстанавливает profile/pmode
        st_reset = await plugin.reset_plugin_defaults("3483510", "The Adventures of Elliot")
        assert st_reset["per_game_count"] == 0
        assert st_reset["current_app"]["use_per_game"] is False
        assert not (base_dir / "run" / "per_game" / "app_3483510.cfg").exists()
        assert st_reset["profile"] == "quality"
        assert st_reset["active_model"] == DEFAULT_MODEL
        assert st_reset["npu_pmode"] == "default"

    asyncio.run(_run())


def test_decky_profile_migration_from_legacy_and_model_keys(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    spec = importlib.util.spec_from_file_location("decky_autosr_main", DECKY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.VALID_PROFILES == ("quality", "perf")
    assert mod.PROFILE_MODEL_FILE == {"quality": DEFAULT_MODEL, "perf": PERF_MODEL}
    assert mod.DEFAULT_MODEL == DEFAULT_MODEL
    assert mod.VALID_PMODES == ("default", "powersaver", "balanced", "performance", "turbo")

    Plugin = mod.Plugin
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    run_dir = base_dir / "run"
    run_dir.mkdir(parents=True)

    # Пред-сид: легаси decky_state.json («xax60» глобально + «nano»/«balanced» per_game)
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
        assert st["profile"] == "quality"      # xax60 -> quality
        assert st["active_model"] == DEFAULT_MODEL
        assert st["npu_pmode"] == "default"
        assert st["enabled"] is False
        assert "model" not in st               # ключ эпохи model не протекает

        st_pg1 = await plugin.get_state("3483510")
        assert st_pg1["profile"] == "perf"     # nano -> perf
        assert st_pg1["active_model"] == PERF_MODEL
        st_pg2 = await plugin.get_state("1235140")
        assert st_pg2["profile"] == "quality"  # balanced -> quality
        # В per_game-записях ключ model должен быть удалён миграцией
        assert "model" not in plugin._state["per_game"]["3483510"]
        # Легаси per-game записи НЕ должны получать досеянный npu_pmode (falls back к глобальному)
        assert "npu_pmode" not in plugin._state["per_game"]["3483510"]

        # Легаси-имена профилей больше не принимаются set_profile
        with pytest.raises(ValueError):
            await plugin.set_profile("xax60")
        with pytest.raises(ValueError):
            await plugin.set_profile("balanced")
        with pytest.raises(ValueError):
            await plugin.set_profile("nano")

        st = await plugin.set_profile("perf")
        assert st["profile"] == "perf"
        assert "profile=" not in plugin.cfg_path.read_text()

        st = await plugin.set_profile("quality")
        assert st["profile"] == "quality"

        # Миграция ключа «model» (эпоха 7-модельного whitelist): файл -> профиль
        plugin._save_state_and_live_cfg()
        state_txt = json.loads((run_dir / "decky_state.json").read_text())
        assert "model" not in state_txt
        (run_dir / "decky_state.json").write_text(json.dumps({
            "enabled": True,
            "model": "s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx",
            "per_game": {
                "1903340": {"enabled": True, "model": "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"},
            },
        }))
        plugin2 = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)
        st2 = await plugin2.get_state()
        assert st2["profile"] == "perf"        # s2d_nano* -> perf
        st2_pg = await plugin2.get_state("1903340")
        assert st2_pg["profile"] == "quality"  # s2d_c64b2* -> quality
        assert "model" not in st2

        # Миграция идемпотентна: новый Plugin поверх сохранённого состояния — no-op
        plugin2._save_state_and_live_cfg()
        plugin3 = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)
        st3 = await plugin3.get_state()
        assert st3["profile"] == "perf"
        assert st3["npu_pmode"] == "default"
        assert "model" not in st3

    asyncio.run(_run())


def test_decky_start_daemon_emits_model_and_fallback(tmp_path: Path, monkeypatch):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    daemon_bin = base_dir / "bin" / "autosr-dmabuf-daemon"
    daemon_bin.parent.mkdir(parents=True)
    daemon_bin.write_text("#!/bin/sh\nexit 0\n")
    daemon_bin.chmod(0o755)
    model_dir = base_dir / "repo" / "deployment" / "onnx" / "npu_u8io"
    model_dir.mkdir(parents=True)
    (model_dir / DEFAULT_MODEL).write_bytes(b"mock_q")
    (model_dir / PERF_MODEL).write_bytes(b"mock_p")

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=True)
    systemd_calls = []

    def fake_user_systemd_run(args):
        systemd_calls.append(list(args))
        return subprocess.CompletedProcess(["systemctl", "--user", *args], 0, "", "")

    monkeypatch.setattr(plugin, "_stop_daemon", lambda: None)
    monkeypatch.setattr(plugin, "_user_systemd_run", fake_user_systemd_run)

    unit_path = user_home / ".config" / "systemd" / "user" / "linux-autosr-daemon.service"
    sock = base_dir / "run" / "autosr.sock"

    # A: существующий файл модели -> явный --model, без --profile
    systemd_calls.clear()
    plugin._start_daemon(model_path=str(model_dir / DEFAULT_MODEL))

    assert unit_path.exists()
    unit_txt = unit_path.read_text()
    assert "[Service]" in unit_txt
    assert "CPUWeight=1000\n" in unit_txt
    assert f"ExecStart={daemon_bin} --model {model_dir / DEFAULT_MODEL} --sock {sock}" in unit_txt
    assert "--profile" not in unit_txt
    assert "Type=simple\n" in unit_txt
    assert "Restart=on-failure\n" in unit_txt
    assert (base_dir / "run" / "daemon_model").read_text().strip() == DEFAULT_MODEL
    assert (base_dir / "run" / "daemon_profile").read_text().strip() == "quality"
    assert systemd_calls == [["daemon-reload"], ["restart", "linux-autosr-daemon.service"]]

    # B: отсутствующий файл -> безопасный fallback --profile <family>, без --model
    systemd_calls.clear()
    plugin._start_daemon(model_path=str(model_dir / "s2d_missing.onnx"))
    unit_txt = unit_path.read_text()
    assert f"ExecStart={daemon_bin} --profile quality --sock {sock}" in unit_txt
    assert "--model" not in unit_txt
    assert (base_dir / "run" / "daemon_model").read_text().strip() == "s2d_missing.onnx"
    assert (base_dir / "run" / "daemon_profile").read_text().strip() == "quality"

    # C: отсутствующая модель семейства perf -> fallback --profile perf
    systemd_calls.clear()
    plugin._start_daemon(model_path=str(model_dir / "s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx"))
    unit_txt = unit_path.read_text()
    assert f"ExecStart={daemon_bin} --profile perf --sock {sock}" in unit_txt
    assert "--model" not in unit_txt
    assert (base_dir / "run" / "daemon_model").read_text().strip() == "s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx"
    assert (base_dir / "run" / "daemon_profile").read_text().strip() == "perf"


def test_decky_sync_daemon_to_effective(tmp_path: Path, monkeypatch):
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    run_dir = base_dir / "run"
    run_dir.mkdir(parents=True)

    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=True)
    start_calls = []
    monkeypatch.setattr(plugin, "_start_daemon", lambda model_path=None: start_calls.append(model_path))
    monkeypatch.setattr(plugin, "_is_daemon_running", lambda: True)

    # Маркер совпадает с эффективной моделью, демон жив -> без рестарта
    (run_dir / "daemon_model").write_text(PERF_MODEL + "\n")
    plugin._sync_daemon_to_effective(True, PERF_MODEL)
    assert start_calls == []

    # Маркер расходится с эффективной моделью -> рестарт с путём эффективной модели
    plugin._sync_daemon_to_effective(True, DEFAULT_MODEL)
    assert start_calls == [str(plugin.model_dir / DEFAULT_MODEL)]

    # Демон не запущен -> рестарт даже при совпадении маркера
    start_calls.clear()
    monkeypatch.setattr(plugin, "_is_daemon_running", lambda: False)
    plugin._sync_daemon_to_effective(True, DEFAULT_MODEL)
    assert len(start_calls) == 1

    # Супер-разрешение выключено -> никогда не рестартуем
    start_calls.clear()
    plugin._sync_daemon_to_effective(False, DEFAULT_MODEL)
    assert start_calls == []


def test_decky_xrt_install_status_without_script(tmp_path: Path, monkeypatch):
    """install_xrt_smi без инсталлятора на диске — честная ошибка, без исключений."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        st0 = await plugin.get_xrt_install_status()
        assert st0["running"] is False
        assert st0["progress"] == 0
        res = await plugin.install_xrt_smi()
        assert res["running"] is False
        assert "Инсталлятор XRT не найден" in res["message"]
        # Повторный вызов — та же честная ошибка (no crash)
        res2 = await plugin.install_xrt_smi()
        assert "Инсталлятор XRT не найден" in res2["message"]

    asyncio.run(_run())


def test_decky_ac_online_detection(tmp_path: Path, monkeypatch):
    """_read_ac_online: источник type=Mains → online 1/0; нет Mains / нет sysfs → None."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    spec = importlib.util.spec_from_file_location("decky_autosr_main", DECKY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    Plugin = mod.Plugin

    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    ps = tmp_path / "power_supply"
    ac = ps / "AC0"
    ac.mkdir(parents=True)
    (ac / "type").write_text("Mains\n")

    # Каталог sysfs отсутствует (не-Linux) → None
    monkeypatch.setattr(mod, "POWER_SUPPLY_DIR", tmp_path / "nonexistent")
    assert plugin._read_ac_online() is None

    monkeypatch.setattr(mod, "POWER_SUPPLY_DIR", ps)
    # Mains, online=1 → True
    (ac / "online").write_text("1\n")
    assert plugin._read_ac_online() is True
    # Mains, online=0 → False
    (ac / "online").write_text("0\n")
    assert plugin._read_ac_online() is False
    # Только батарея (нет источника Mains) → None
    (ac / "type").write_text("Battery\n")
    assert plugin._read_ac_online() is None

    # Контракт get_state: поле ac_online присутствует (bool|None)
    async def _run():
        await plugin._main()
        st = await plugin.get_state()
        assert "ac_online" in st
        assert st["ac_online"] is None or isinstance(st["ac_online"], bool)

    asyncio.run(_run())


def test_decky_turbo_auto_reset_offline(tmp_path: Path, monkeypatch):
    """Автосброс Турбо при отключении шнура (08.12.2026): глобальная область и
    per-game-область; при питание есть (True) или sysfs нет (None) — сброса нет."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    spec = importlib.util.spec_from_file_location("decky_autosr_main", DECKY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    Plugin = mod.Plugin
    plugin = Plugin(base_dir=tmp_path / "Linux-Auto-SR", user_home=tmp_path / "home",
                    manage_processes=False)

    # Глобальная область: turbo + без сети → performance, сохранено на диск
    plugin._state["npu_pmode"] = "turbo"
    cur_global = {"app_id": "", "use_per_game": False}
    assert plugin._reset_turbo_offline(cur_global, False) is True
    assert plugin._state["npu_pmode"] == "performance"
    saved = json.loads(plugin.state_path.read_text())
    assert saved["npu_pmode"] == "performance"

    # Питание есть / sysfs нет — сброса нет
    plugin._state["npu_pmode"] = "turbo"
    assert plugin._reset_turbo_offline(cur_global, True) is False
    assert plugin._state["npu_pmode"] == "turbo"
    assert plugin._reset_turbo_offline(cur_global, None) is False
    assert plugin._state["npu_pmode"] == "turbo"

    # Per-game: сбрасывается запись только текущей игры
    plugin._state["per_game"]["777"] = {"npu_pmode": "turbo"}
    plugin._state["per_game"]["888"] = {"npu_pmode": "turbo"}
    cur_pg = {"app_id": "777", "use_per_game": True}
    assert plugin._reset_turbo_offline(cur_pg, False) is True
    assert plugin._state["per_game"]["777"]["npu_pmode"] == "performance"
    assert plugin._state["per_game"]["888"]["npu_pmode"] == "turbo"

    # Интеграция get_state: без сети + turbo → в ответе performance
    plugin._state["per_game"]["777"] = {"npu_pmode": "turbo"}
    monkeypatch.setattr(plugin, "_read_ac_online", lambda: False)
    monkeypatch.setattr(
        plugin, "_detect_running_app",
        lambda *a, **kw: {"app_id": "777", "app_name": "X", "use_per_game": True},
    )

    async def _run():
        await plugin._main()
        st = await plugin.get_state(app_id="777")
        assert st["npu_pmode"] == "performance"
        assert st["ac_online"] is False

    asyncio.run(_run())


def test_decky_overlay_offset_clamp_and_live_cfg(tmp_path: Path, monkeypatch):
    """Размещение оверлея: кламп, live cfg и per-game зона (09.12.2026)."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    plugin = Plugin(base_dir=tmp_path / "Linux-Auto-SR", user_home=tmp_path / "home", manage_processes=False)

    async def _run():
        await plugin._main()
        st = await plugin.set_overlay_offset(100, 50)
        assert st["overlay_x"] == 100
        assert st["overlay_y"] == 50
        live = (plugin.run_dir / "decky_live.cfg").read_text()
        assert "overlay_x=100" in live
        assert "overlay_y=50" in live
        st = await plugin.set_overlay_offset(-5, 99999)
        assert st["overlay_x"] == 0
        assert st["overlay_y"] == 4096
        await plugin.set_use_per_game("3483510", "Elliot", True)
        st = await plugin.set_overlay_offset(200, 100, "3483510")
        assert plugin._state["per_game"]["3483510"]["overlay_x"] == 200
        assert plugin._state["overlay_x"] == 0
        pg_cfg = (plugin.run_dir / "per_game" / "app_3483510.cfg").read_text()
        assert "overlay_x=200" in pg_cfg
        assert "overlay_y=100" in pg_cfg

    asyncio.run(_run())


def test_decky_overlay_offset_persistence(tmp_path: Path, monkeypatch):
    """Глобальные смещения оверлея переживают перезагрузку состояния (ревью 09.12.2026)."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    base_dir = tmp_path / "Linux-Auto-SR"
    user_home = tmp_path / "home"
    plugin = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run():
        await plugin._main()
        await plugin.set_overlay_offset(300, 200)

    asyncio.run(_run())

    plugin2 = Plugin(base_dir=base_dir, user_home=user_home, manage_processes=False)

    async def _run2():
        await plugin2._main()
        st = await plugin2.get_state()
        assert st["overlay_x"] == 300
        assert st["overlay_y"] == 200

    asyncio.run(_run2())


def test_decky_pmode_apply_error_priority(tmp_path: Path, monkeypatch):
    """Настоящая причина драйвера важнее шума прямого фолбэка (09.12.2026):
    sudo-попытка даёт EINVAL со строкой «[xrt-smi] ERROR», прямой — EAGAIN
    «Resource temporarily unavailable»; в ответе обязана быть первая."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    plugin = Plugin(base_dir=tmp_path / "Linux-Auto-SR", user_home=tmp_path / "home", manage_processes=False)

    class _R:
        def __init__(self, rc: int, err: str) -> None:
            self.returncode = rc
            self.stderr = err
            self.stdout = ""

    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        if cmd[0] == "sudo":
            return _R(1, "[xrt-smi] ERROR: DRM_IOCTL_AMDXDNA_SET_STATE IOCTL failed (err=-22): Invalid argument\n")
        return _R(1, "Failed to mmap device: Resource temporarily unavailable\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    plugin._xrt_smi_cache = {"available": True, "path": "/xrt-smi", "error": ""}

    ok, err = plugin._apply_npu_pmode("performance")
    assert ok is False
    assert "err=-22" in err
    assert "unavailable" not in err
    assert calls[0][0] == "sudo"


def test_decky_turbo_ac_gate_and_auto_select(tmp_path: Path, monkeypatch):
    """Гейтинг Турбо по питанию (09.12.2026): от батареи выбор отбивается бэкендом,
    на событие «батарея → сеть» турбо выбирается автоматически, при отключении шнура
    автосбрасывается в performance."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    Plugin = _load_plugin_cls()
    plugin = Plugin(base_dir=tmp_path / "Linux-Auto-SR", user_home=tmp_path / "home", manage_processes=False)
    ac = {"v": None}
    monkeypatch.setattr(plugin, "_read_ac_online", lambda: ac["v"])

    async def _run():
        await plugin._main()
        # Первый poll при неизвестном статусе: автвыбор НЕ срабатывает (выбор пользователя)
        ac["v"] = True
        st = await plugin.get_state()
        assert st["npu_pmode"] == "default"
        # Отключение шнура: статус зафиксирован, pmode=default — сброс не нужен
        ac["v"] = False
        st = await plugin.get_state()
        assert st["ac_online"] is False
        # От батареи выбор турбо отбивается бэкендом (защита в глубину к UI-фильтру)
        with pytest.raises(ValueError):
            await plugin.set_npu_pmode("turbo")
        # Событие «батарея → сеть»: турбо выбирается автоматически
        ac["v"] = True
        st = await plugin.get_state()
        assert st["npu_pmode"] == "turbo"
        assert plugin._state["npu_pmode"] == "turbo"
        # Отключение шнура при турбо: автосброс в performance
        ac["v"] = False
        st = await plugin.get_state()
        assert st["npu_pmode"] == "performance"

    asyncio.run(_run())
