"""Decky Loader 3.x Python backend for Linux Auto SR (720p -> 1080p AMD XDNA 2 NPU).

Manages 100% NATIVE Bazzite host execution (ZERO Distrobox at runtime!):
  - Native host daemon via systemd --user (inherits ~2.2GB PAM LimitMEMLOCK & Restart=on-failure)
  - Live hot-reload config polled by VK_LAYER_LINUX_autosr:
      * Global:   ~/Linux-Auto-SR/run/decky_live.cfg
      * Per-game: ~/Linux-Auto-SR/run/per_game/app_<SteamAppId>.cfg
  - User implicit Vulkan layer manifest: ~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json
  - Reversible ~/.lsfg + ~/.config/lsfg-vk/workarounds.json Gamescope WSI conflict fixer & restorer
"""

from __future__ import annotations

import asyncio
import json
import os
import pwd
import re
try:
    import resource
except ImportError:  # Non-POSIX environments
    resource = None  # type: ignore
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import decky  # type: ignore
except ImportError:  # Local pytest / workstation import without Decky runtime
    class _FallbackDecky:
        class _Logger:
            def info(self, msg: str) -> None:
                print(f"[decky-autosr INFO] {msg}")

            def warning(self, msg: str) -> None:
                print(f"[decky-autosr WARN] {msg}")

            def error(self, msg: str) -> None:
                print(f"[decky-autosr ERROR] {msg}")

        logger = _Logger()
        DECKY_USER_HOME = str(Path.home())

    decky = _FallbackDecky()


DEFAULT_PROFILE = "quality"

# Плагин предлагает РОВНО ДВЕ модели (исходный набор: Quality и Perf).
# profile -> файл в model_dir; демон запускается с явным --model <путь>.
VALID_PROFILES: tuple = ("quality", "perf")
PROFILE_MODEL_FILE: Dict[str, str] = {
    "quality": "s2d_c64b2_m4_pureconv_xint8_u8io.onnx",
    "perf": "s2d_c64b1_m4_pureconv_xint8_u8io.onnx",
}
DEFAULT_MODEL = PROFILE_MODEL_FILE[DEFAULT_PROFILE]

# Легаси-профили (до разделения Quality/Perf) -> текущий набор (исходная _normalize_profile).
LEGACY_PROFILE_MAP: Dict[str, str] = {"nano": "perf", "balanced": "quality", "xax60": "quality"}

# Миграция с промежуточного ключа "model" (файл из временного 7-модельного whitelist) в profile:
MODEL_FILE_TO_PROFILE: Dict[str, str] = {v: k for k, v in PROFILE_MODEL_FILE.items()}
LEGACY_FILE_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("s2d_c64b1", "perf"),
    ("s2d_nano", "perf"),
    ("s2d_c64b2", "quality"),
    ("s2d_balanced", "quality"),
    ("s2d_xax60", "quality"),
)

VALID_PACING_MODES = ("auto", "coherent_1f", "zero_lag")
# Режимы доли кадров NPU (backend v2, 10.12.2026): процент кадров, апскеливаемых NPU.
# Процентные строки (порядок кортежа = порядок слайдера UI): "100" — каждый кадр; "66" — 2 из 3
# (пропуск fid%3==0); "50" — каждый 2-й кадр (пропуск fid%2==0). В layer маппится в коды 0/1/2
# (парсер слоя — ТОЧНОЕ строковое сравнение; легаси full/3q/half принимает ТОЛЬКО парсер слоя).
VALID_NPU_DUTY_MODES = ("100", "66", "50")
DEFAULT_NPU_DUTY_MODE = "100"
# Легаси-значения (плагин v1) -> текущие: миграция только в _load_state (10.12.2026).
LEGACY_NPU_DUTY_MODE_MAP: Dict[str, str] = {"full": "100", "3q": "66", "half": "50"}

PER_GAME_FIELDS = ("enabled", "profile", "pacing_mode", "res_gain",
                   "sharpness", "show_overlay", "overlay_x", "overlay_y", "npu_duty_mode")


def _normalize_profile(profile: Any) -> str:
    p = str(profile or "").strip().lower()
    p = LEGACY_PROFILE_MAP.get(p, p)
    return p if p in VALID_PROFILES else DEFAULT_PROFILE


def _profile_from_model_file(model: Any) -> Optional[str]:
    """Файл (эпоха промежуточного ключа model) -> profile; None если не распознан."""
    name = str(model or "").strip()
    if name in MODEL_FILE_TO_PROFILE:
        return MODEL_FILE_TO_PROFILE[name]
    for prefix, prof in LEGACY_FILE_PREFIXES:
        if name.startswith(prefix):
            return prof
    return None


# xrt-smi: кандидаты бинарника по порядку (спека §2.5); первый найденный — рабочий.
XRT_SMI_PROBE_TMO = 5.0        # сек, таймаут пробы «xrt-smi --version»
XRT_SMI_CMD_TMO = 10.0         # сек, таймаут команд «xrt-smi configure» (разовый сброс pmode)
XRT_SMI_RECACHE_S = 30.0       # TTL кэша пробы
# PATH для подпроцессов плагина: environ бэкенда Decky v4 «обнулён» (остаются лишь
# DECKY_*-переменные), поэтому PATH/LANG задаём явно (08.12.2026, «Рогалик»).
DEFAULT_SUBPROCESS_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# sysfs источников питания (статус питания AC, read-only для UI).
POWER_SUPPLY_DIR = Path("/sys/class/power_supply")
# Одноразовый сброс аппаратного pmode NPU в default (миграция с pmode-машины плагина v1):
# на устройстве может остаться не-default аппаратный pmode от старой версии; под капотом
# NPU теперь = режим по умолчанию. Маркер гарантирует РОВНО ОДНУ попытку; пишется при
# любом результате (успех или ошибка — best-effort, повторных попыток нет).
PMODE_DEFAULT_RESET_MARKER = ".pmode_default_reset_done"

# Установка xrt-smi в один клик: каноничный инсталлятор проекта (идемпотентный;
# ставит XRT 2.26 + Ryzen AI Runtime). Кандидаты ищутся в base_dir по порядку.
XRT_INSTALL_SCRIPT_CANDIDATES = (
    "repo/scripts/setup_ally_x_target.sh",
    "scripts/setup_ally_x_target.sh",
)
# Маркеры этапов «=== [N/4] ...» в выводе инсталлятора -> текст стадии для UI.
XRT_INSTALL_STAGES: Dict[int, str] = {
    1: "Подготовка контейнера autosr-npu (Distrobox)…",
    2: "Установка пакетов сборки и зависимостей…",
    3: "Скачивание и установка XRT 2.26 (xrt-smi, ~90 МБ)…",
    4: "Установка Ryzen AI Runtime 1.9 (~2.4 ГБ)…",
}
XRT_INSTALL_LOG_TAIL = 40      # сколько последних строк лога показывать в UI


def _default_global_state() -> Dict[str, Any]:
    return {
        "enabled": True,
        "global_inject": True,
        "profile": DEFAULT_PROFILE,
        "pacing_mode": "auto",
        "npu_duty_mode": DEFAULT_NPU_DUTY_MODE,
        "res_gain": 1.0,
        "sharpness": 0.0,
        "show_overlay": False,
        "overlay_x": 16,
        "overlay_y": 16,
        "debug_mode": False,
        "capture_id": 0,
        "per_game": {},
    }


class Plugin:
    def __init__(
        self,
        base_dir: Optional[Path] = None,
        user_home: Optional[Path] = None,
        manage_processes: bool = True,
    ) -> None:
        self.user_home = Path(
            user_home or os.environ.get("AUTOSR_USER_HOME") or getattr(decky, "DECKY_USER_HOME", str(Path.home()))
        )
        self.base_dir = Path(
            base_dir or os.environ.get("AUTOSR_BASE_DIR") or (self.user_home / "Linux-Auto-SR")
        )
        self.manage_processes = manage_processes

        self.run_dir = self.base_dir / "run"
        self.per_game_dir = self.run_dir / "per_game"
        self.cfg_path = self.run_dir / "decky_live.cfg"
        self.state_path = self.run_dir / "decky_state.json"
        self.telemetry_path = self.run_dir / "telemetry.json"
        self.warning_path = self.run_dir / "last_warning.txt"
        self.lsfg_backup_path = self.run_dir / "lsfg_workarounds_backup.json"
        self.capture_dir = self.base_dir / "debug_captures"
        self.daemon_bin = self.base_dir / "bin" / "autosr-dmabuf-daemon"
        self.daemon_log = self.run_dir / "autosr_daemon.log"
        self.layer_so = self.base_dir / "vulkan_layer" / "libVkLayer_linux_autosr.so"
        self.implicit_layer_json = (
            self.user_home / ".local" / "share" / "vulkan" / "implicit_layer.d" / "VkLayer_linux_autosr.json"
        )
        self.model_dir = self.base_dir / "repo" / "deployment" / "onnx" / "npu_u8io"

        # Resolve target desktop user (for defensive chown / privilege drop if PluginLoader runs as root)
        self.target_user = getattr(decky, "DECKY_USER", None) or os.environ.get("SUDO_USER") or ""
        self.target_uid = -1
        self.target_gid = -1
        if os.geteuid() == 0:
            if self.target_user:
                try:
                    pw = pwd.getpwnam(self.target_user)
                    self.target_uid, self.target_gid = pw.pw_uid, pw.pw_gid
                except KeyError:
                    pass
            if self.target_uid < 0 and self.user_home.exists():
                st_home = self.user_home.stat()
                if st_home.st_uid > 0:
                    self.target_uid, self.target_gid = st_home.st_uid, st_home.st_gid

        # xrt-smi runtime state (не персистится)
        self._xrt_smi_cache: Optional[Dict[str, Any]] = None
        self._xrt_smi_probe_ts: float = 0.0
        self._xrt_smi_last_logged: Optional[Dict[str, Any]] = None

        # Установка xrt-smi в один клик (фон; статус опрашивается RPC-ом get_xrt_install_status).
        # RLock: snapshot-методы вызываются и из-под захваченного замка (невозвратный Lock дал бы дедлок).
        self._xrt_install_lock = threading.RLock()
        self._xrt_install: Dict[str, Any] = {
            "running": False,
            "progress": 0,
            "stage": "",
            "message": "",
            "exit_code": None,
            "log_tail": [],
        }

        decky.logger.info(
            f"Linux Auto SR backend: user_home={self.user_home}, base_dir={self.base_dir}, "
            f"euid={os.geteuid()}, target_uid={self.target_uid}"
        )

        self._state: Dict[str, Any] = _default_global_state()
        self._daemon_proc: Optional[subprocess.Popen] = None
        self._load_state()

    def _chown_to_user(self, path: Path) -> None:
        if os.geteuid() == 0 and self.target_uid > 0:
            try:
                os.chown(path, self.target_uid, self.target_gid)
            except OSError:
                pass

    def _ensure_dir(self, path: Path) -> None:
        missing = []
        cur = path
        while not cur.exists() and cur != cur.parent:
            missing.append(cur)
            cur = cur.parent
        path.mkdir(parents=True, exist_ok=True)
        for d in reversed(missing):
            try:
                os.chmod(d, 0o755)
            except OSError:
                pass
            self._chown_to_user(d)

    def _resolve_sock_path(self) -> str:
        env_sock = os.environ.get("LINUX_AUTOSR_SOCK")
        if env_sock:
            return env_sock
        return str(self.run_dir / "autosr.sock")

    def _atomic_write_text(self, path: Path, text: str, mode: int = 0o644) -> None:
        self._ensure_dir(path.parent)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(text)
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
        self._chown_to_user(tmp)
        os.replace(tmp, path)

    def _load_state(self) -> None:
        """Загрузка состояния с идемпотентной безверсионной миграцией.

        Ключи-эпохи: «profile» (исходный), «model» (промежуточный, значения — имена файлов
        из временного 7-модельного whitelist). Оба сводятся к «profile» ∈ {quality, perf};
        ключ «model» в итоговое состояние НЕ попадает. npu_duty_mode: легаси-значения
        (full/3q/half) мигрируют в 100/66/50 с warning; невалидное глобальное значение ->
        дефолт + warning; невалидное per-game -> удаление ключа (эффект = наследование
        глобального, 10.12.2026). Ключ npu_pmode (эпоха pmode-машины плагина v1) удаляется
        из загруженного состояния и из per-game-записей — не должен персистится.
        """
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text())
                if not isinstance(loaded, dict):
                    raise ValueError("saved state is not a JSON object")
                for k in (
                    "enabled",
                    "global_inject",
                    "pacing_mode",
                    "res_gain",
                    "sharpness",
                    "show_overlay",
                    "debug_mode",
                    "capture_id",
                    "npu_duty_mode",
                ):
                    if k in loaded:
                        self._state[k] = loaded[k]
                # Смещения оверлея: int с клампом 0..4096 — битое/NULL-значение из
                # файла не должно ронять int(...) в get_state (ревью 09.12.2026).
                for k in ("overlay_x", "overlay_y"):
                    if k in loaded:
                        try:
                            self._state[k] = max(0, min(4096, int(loaded[k])))
                        except (TypeError, ValueError):
                            decky.logger.warning(
                                f"Bad saved value for {k}: {loaded[k]!r} — используется дефолт"
                            )
                # profile: текущий ключ; при его отсутствии — миграция из «model» или legacy-профиля
                raw_profile = loaded.get("profile")
                raw_model = loaded.get("model")
                if isinstance(raw_profile, str):
                    self._state["profile"] = _normalize_profile(raw_profile)
                    if raw_profile.lower() not in VALID_PROFILES:
                        decky.logger.warning(
                            f"Legacy profile '{raw_profile}' migrated to '{self._state['profile']}'"
                        )
                elif isinstance(raw_model, str):
                    migrated = _profile_from_model_file(raw_model)
                    if migrated is None:
                        decky.logger.warning(f"Unrecognized model '{raw_model}', fallback to default profile")
                    self._state["profile"] = migrated or DEFAULT_PROFILE
                    if migrated:
                        decky.logger.warning(f"Model '{raw_model}' migrated to profile '{migrated}'")
                else:
                    self._state["profile"] = DEFAULT_PROFILE
                # Одноразовая миграция: ключ npu_pmode (эпоха pmode-машины плагина v1)
                # удаляется и НЕ персистится (машина pmode удалена, NPU = режим по умолчанию).
                loaded.pop("npu_pmode", None)
                # npu_duty_mode: легаси full/3q/half -> 100/66/50 (миграция с warning);
                # невалидное не-легаси значение -> дефолт + warning (10.12.2026).
                duty = loaded.get("npu_duty_mode", DEFAULT_NPU_DUTY_MODE)
                if isinstance(duty, str) and duty in LEGACY_NPU_DUTY_MODE_MAP:
                    decky.logger.warning(
                        f"Legacy npu_duty_mode '{duty}' migrated to '{LEGACY_NPU_DUTY_MODE_MAP[duty]}'"
                    )
                    duty = LEGACY_NPU_DUTY_MODE_MAP[duty]
                if duty not in VALID_NPU_DUTY_MODES:
                    decky.logger.warning(
                        f"Bad npu_duty_mode in saved state: {duty!r} — используется '{DEFAULT_NPU_DUTY_MODE}'"
                    )
                    duty = DEFAULT_NPU_DUTY_MODE
                self._state["npu_duty_mode"] = duty
                if isinstance(loaded.get("per_game"), dict):
                    cleaned: Dict[str, Dict[str, Any]] = {}
                    for app_id, entry in loaded["per_game"].items():
                        if isinstance(entry, dict) and str(app_id).strip():
                            item = dict(entry)
                            legacy_profile = item.pop("profile", None)
                            item_model = item.pop("model", None)   # ключ «model» всегда удаляется
                            if isinstance(legacy_profile, str):
                                item["profile"] = _normalize_profile(legacy_profile)
                            elif isinstance(item_model, str):
                                migrated = _profile_from_model_file(item_model)
                                if migrated is None:
                                    decky.logger.warning(
                                        f"Unrecognized model '{item_model}' in per-game entry '{app_id}', "
                                        "fallback to global profile"
                                    )
                                    # нет распознанного значения -> ключ не добавляем (эффект = глобальный профиль)
                                else:
                                    item["profile"] = migrated
                            # нет ни profile, ни model -> ключ не добавлять (эффект = глобальный профиль, §0.4)
                            # Одноразовая миграция: ключ npu_pmode (эпоха плагина v1) удаляется
                            # из записи и НЕ персистится.
                            item.pop("npu_pmode", None)
                            # npu_duty_mode (10.12.2026): легаси full/3q/half мигрируют в
                            # 100/66/50 (с warning); невалидное не-легаси значение -> УДАЛИТЬ ключ
                            # (эффект = наследование глобального); default НЕ подставлять (иначе
                            # per-game жёстко переопределил бы глобальное значение). Нет ключа ->
                            # не досеивать (§0.4).
                            if "npu_duty_mode" in item:
                                pg_duty = item["npu_duty_mode"]
                                if isinstance(pg_duty, str) and pg_duty in LEGACY_NPU_DUTY_MODE_MAP:
                                    decky.logger.warning(
                                        f"Legacy npu_duty_mode {pg_duty!r} in per-game entry "
                                        f"'{app_id}' migrated to '{LEGACY_NPU_DUTY_MODE_MAP[pg_duty]}'"
                                    )
                                    item["npu_duty_mode"] = LEGACY_NPU_DUTY_MODE_MAP[pg_duty]
                                elif pg_duty not in VALID_NPU_DUTY_MODES:
                                    decky.logger.warning(
                                        f"Bad npu_duty_mode {pg_duty!r} in per-game entry "
                                        f"'{app_id}' — ключ удалён (наследуется глобальное значение)"
                                    )
                                    item.pop("npu_duty_mode")
                            cleaned[str(app_id).strip()] = item
                    self._state["per_game"] = cleaned
            except Exception as exc:
                decky.logger.warning(f"Failed to load saved Decky state: {exc}")

    @staticmethod
    def _format_live_cfg(cfg: Dict[str, Any], include_capture_id: bool = True) -> str:
        lines = [
            f"enabled={1 if cfg.get('enabled', True) else 0}",
            f"res_gain={float(cfg.get('res_gain', 1.0)):.3f}",
            f"sharpness={float(cfg.get('sharpness', 0.0)):.3f}",
            f"pacing_mode={cfg.get('pacing_mode', 'auto')}",
            f"show_overlay={1 if cfg.get('show_overlay', False) else 0}",
            f"overlay_x={int(cfg.get('overlay_x', 16))}",
            f"overlay_y={int(cfg.get('overlay_y', 16))}",
        ]
        # npu_duty_mode пишем ТОЛЬКО если ключ присутствует в cfg (§0.4): в глобальном state
        # он всегда есть (дефолт) -> пишется всегда; в per-game — только если явно задан
        # (иначе сломается наследование глобального значения).
        if "npu_duty_mode" in cfg:
            lines.append(f"npu_duty_mode={cfg['npu_duty_mode']}")
        if include_capture_id:
            lines.append(f"capture_id={int(cfg.get('capture_id', 0))}")
        return "\n".join(lines) + "\n"

    def _write_per_game_cfg_files(self) -> None:
        per_game: Dict[str, Dict[str, Any]] = self._state.get("per_game", {})
        if not per_game:
            if self.per_game_dir.exists():
                for p in self.per_game_dir.glob("*.cfg"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
            return

        self._ensure_dir(self.per_game_dir)
        expected = set()
        for app_id, pdata in per_game.items():
            safe_id = re.sub(r"[^a-zA-Z0-9._-]", "", str(app_id))
            if not safe_id:
                continue
            fname = f"exe_{safe_id[4:]}.cfg" if safe_id.startswith("exe_") else f"app_{safe_id}.cfg"
            expected.add(fname)
            self._atomic_write_text(self.per_game_dir / fname, self._format_live_cfg(pdata, include_capture_id=False))

        for p in self.per_game_dir.glob("*.cfg"):
            if p.name not in expected:
                try:
                    p.unlink()
                except OSError:
                    pass

    def _save_state_and_live_cfg(self) -> None:
        self._ensure_dir(self.run_dir)
        self._atomic_write_text(self.state_path, json.dumps(self._state, indent=2) + "\n")
        self._atomic_write_text(self.cfg_path, self._format_live_cfg(self._state, include_capture_id=True))
        self._write_per_game_cfg_files()

    def _read_live_telemetry(self) -> Dict[str, Any]:
        default_tel: Dict[str, Any] = {
            "active": False,
            "upscaling_enabled": False,
            "fps": 0.0,
            "last_npu_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "p99_jitter_ms": 0.0,
            "app_res": "0x0",
            "out_res": "0x0",
            "mem_mode": "STANDBY",
            "app_id": "",
            "exe_name": "",
            "frame_idx": 0,
            "npu_frames": 0,
            "npu_duty_mode": DEFAULT_NPU_DUTY_MODE,
            "policy_skipped_frames": 0,
            "stale": True,
        }
        if not self.telemetry_path.exists():
            return default_tel
        try:
            data = json.loads(self.telemetry_path.read_text())
            ts = float(data.get("timestamp", 0.0))
            fresh = (time.time() - ts) <= 5.0
            if not fresh:
                return default_tel
            default_tel.update(data)
            default_tel["frame_idx"] = int(data.get("total_frames", data.get("frame_idx", 0)))
            default_tel["active"] = bool(data.get("active", True))
            default_tel["stale"] = False
            return default_tel
        except Exception:
            return default_tel

    def _count_captures(self) -> int:
        if not self.capture_dir.exists():
            return 0
        return sum(1 for p in self.capture_dir.glob("cap_*_1080p_sr.ppm"))

    def _detect_running_app(
        self,
        hint_app_id: str = "",
        hint_app_name: str = "",
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tel = telemetry if telemetry is not None else self._read_live_telemetry()
        app_id = str(hint_app_id or "").strip()
        if app_id == "0":
            app_id = ""
        if not app_id and not tel.get("stale", True):
            tel_aid = str(tel.get("app_id", "")).strip()
            if tel_aid and tel_aid != "0":
                app_id = tel_aid
            elif tel.get("exe_name"):
                app_id = f"exe_{tel['exe_name']}"

        if not app_id and self.manage_processes:
            try:
                r = subprocess.run(["pgrep", "-af", "reaper SteamLaunch AppId="], capture_output=True, text=True)
                if r.returncode == 0:
                    m = re.search(r"AppId=([1-9][0-9]*)", r.stdout)
                    if m:
                        app_id = m.group(1)
            except Exception:
                pass

        per_game: Dict[str, Dict[str, Any]] = self._state.get("per_game", {})
        app_name = str(hint_app_name or "").strip()
        if not app_name and app_id and app_id in per_game:
            app_name = str(per_game[app_id].get("name", "")).strip()
        if not app_name and app_id and not tel.get("stale", True) and tel.get("exe_name"):
            app_name = str(tel["exe_name"])
        if not app_name and app_id:
            app_name = f"AppID {app_id}" if app_id.isdigit() else app_id

        return {
            "app_id": app_id,
            "app_name": app_name,
            "use_per_game": bool(app_id and app_id in per_game),
        }

    @staticmethod
    def _lsfg_script_strips_wsi(text: str) -> bool:
        has_zero = False
        has_unset = False
        has_one = False
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "ENABLE_GAMESCOPE_WSI=0" in stripped:
                has_zero = True
            if "ENABLE_GAMESCOPE_WSI=1" in stripped:
                has_one = True
            if "unset " in stripped and "ENABLE_GAMESCOPE_WSI" in stripped:
                has_unset = True
        return has_zero or (has_unset and not has_one)

    def _check_lsfg_wsi_conflict(self) -> Dict[str, Any]:
        has_lsfg_strip = False
        lsfg_path = self.user_home / ".lsfg"
        if lsfg_path.exists():
            try:
                has_lsfg_strip = self._lsfg_script_strips_wsi(lsfg_path.read_text(errors="ignore"))
            except OSError:
                pass

        has_workarounds_apps = False
        wa_path = self.user_home / ".config" / "lsfg-vk" / "workarounds.json"
        if wa_path.exists():
            try:
                data = json.loads(wa_path.read_text(errors="ignore"))
                if isinstance(data, dict):
                    if data.get("disableGamescopeWsi") is True:
                        has_workarounds_apps = True
                    apps = data.get("apps")
                    if isinstance(apps, dict) and len(apps) > 0:
                        has_workarounds_apps = True
            except Exception:
                pass

        warning_text = ""
        if self.warning_path.exists():
            try:
                warning_text = self.warning_path.read_text(errors="ignore").strip()
            except OSError:
                warning_text = ""

        can_restore = self.lsfg_backup_path.exists()
        if has_lsfg_strip or has_workarounds_apps or warning_text:
            if can_restore:
                default_message = (
                    "Decky LSFG-VK снова применил своё отключение ENABLE_GAMESCOPE_WSI — "
                    "плагин включает его при каждом включении или восстановлении LSFG для игры, "
                    "поэтому 720p-игры снова не получают супер-разрешение 1080p. "
                    "Нажмите кнопку ниже, чтобы снова снять ограничение "
                    "(резервная копия уже есть; изменение сохраняется после перезагрузки)."
                )
            else:
                default_message = (
                    "Обнаружен Decky LSFG-VK (~/.lsfg или workarounds.json), который отключает ENABLE_GAMESCOPE_WSI — "
                    "из-за этого 720p-игры не получают супер-разрешение 1080p. "
                    "Нажмите кнопку ниже, чтобы создать резервную копию и снять ограничение "
                    "(изменение сохраняется после перезагрузки; восстановление в один клик в любой момент)."
                )
            return {
                "has_conflict": True,
                "can_restore": can_restore,
                "message": warning_text or default_message,
            }
        return {"has_conflict": False, "can_restore": can_restore, "message": ""}

    def _write_implicit_layer_manifest(self, global_inject: bool) -> None:
        self.implicit_layer_json.parent.mkdir(parents=True, exist_ok=True)
        layer_obj: Dict[str, Any] = {
            "name": "VK_LAYER_LINUX_autosr",
            "type": "GLOBAL",
            "library_path": str(self.layer_so),
            "api_version": "1.3.275",
            "implementation_version": "1",
            "description": "Linux Auto SR 720p->1080p Native Host XDNA 2 NPU Upscaling Layer",
            "disable_environment": {
                "LINUX_AUTOSR_DISABLE": "1",
            },
        }
        if not global_inject:
            layer_obj["enable_environment"] = {"LINUX_AUTOSR_ENABLE": "1"}

        manifest = {
            "file_format_version": "1.2.0",
            "layer": layer_obj,
        }
        manifest_text = json.dumps(manifest, indent=2) + "\n"
        self._atomic_write_text(self.implicit_layer_json, manifest_text)

    def _user_systemd_run(self, args: List[str]) -> Optional[subprocess.CompletedProcess]:
        if not self.manage_processes or shutil.which("systemctl") is None:
            return None
        eff_uid = self.target_uid if (os.geteuid() == 0 and self.target_uid > 0) else os.getuid()
        eff_gid = self.target_gid if (os.geteuid() == 0 and self.target_gid > 0) else os.getgid()
        runtime_dir = Path(f"/run/user/{eff_uid}")
        if not (runtime_dir / "bus").exists():
            return None
        env = os.environ.copy()
        env["HOME"] = str(self.user_home)
        env["XDG_RUNTIME_DIR"] = str(runtime_dir)
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={runtime_dir}/bus"
        run_kwargs: Dict[str, Any] = {"capture_output": True, "text": True, "env": env}
        if os.geteuid() == 0 and self.target_uid > 0:
            run_kwargs["user"] = eff_uid
            run_kwargs["group"] = eff_gid
            env["USER"] = self.target_user or self.user_home.name or "bazzite"
        try:
            return subprocess.run(["systemctl", "--user", *args], **run_kwargs)
        except Exception as exc:
            decky.logger.warning(f"systemctl --user {' '.join(args)} failed: {exc}")
            return None

    def _is_daemon_running(self) -> bool:
        if self._daemon_proc is not None and self._daemon_proc.poll() is None:
            return True
        if not self.manage_processes:
            return False
        try:
            r = subprocess.run(["pgrep", "-f", r"^/.*/autosr_dmabuf_daemon\.bin"], capture_output=True)
            return r.returncode == 0
        except Exception:
            return False

    def _stop_daemon(self) -> None:
        if not self.manage_processes:
            return
        self._user_systemd_run(["stop", "linux-autosr-daemon.service"])
        if self._daemon_proc is not None and self._daemon_proc.poll() is None:
            self._daemon_proc.terminate()
            try:
                self._daemon_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._daemon_proc.kill()
        self._daemon_proc = None
        subprocess.run(["pkill", "-f", r"^/.*/autosr_dmabuf_daemon\.bin"], capture_output=True)

    def _find_xrt_smi(self) -> Optional[Path]:
        """4 кандидата бинарника xrt-smi по порядку (§A.1, спека §2.5); первый существующий — рабочий."""
        which_path = shutil.which("xrt-smi")
        candidates: List[Optional[Path]] = [
            Path(which_path) if which_path else None,
            self.base_dir / "bin" / "autosr-xrt-smi",
            Path("/opt/xilinx/xrt/bin/xrt-smi"),
            self.base_dir / "native_sdk" / "xrt" / "bin" / "unwrapped" / "xrt-smi",
        ]
        for cand in candidates:
            if cand is not None and cand.exists():
                return cand
        return None

    def _xrt_smi_env(self) -> Dict[str, str]:
        """Детерминированное окружение для подпроцессов xrt-smi.

        Decky v4 запускает бэкенды плагинов с «обнулённым» environ (остаются только
        DECKY_*-переменные; проверено на «Рогалике» 08.12.2026: /proc/<pid>/environ),
        поэтому на наследуемое окружение полагаться нельзя. Обёртка autosr-xrt-smi сама
        проставляет LD_LIBRARY_PATH/PATH (source autosr-env.sh), но:
          * shebang «#!/usr/bin/env bash» требует РАБОЧИЙ PATH для поиска bash;
          * HOME нужен XRT-библиотекам для конфигурации.
        """
        return {
            "HOME": str(self.user_home),
            "PATH": DEFAULT_SUBPROCESS_PATH,
            "LANG": "C.UTF-8",
        }

    def _read_ac_online(self) -> Optional[bool]:
        """Подключено ли питание от сети: «online» у источника type=Mains в
        POWER_SUPPLY_DIR (08.12.2026, «Рогалик»: AC0). None — источник не найден
        (не-Linux/нет sysfs): UI в этом случае не ограничивает выбор режимов."""
        try:
            entries = list(POWER_SUPPLY_DIR.iterdir())
        except OSError:
            return None
        for d in entries:
            try:
                if (d / "type").read_text().strip() != "Mains":
                    continue
                return (d / "online").read_text().strip() == "1"
            except OSError:
                continue
        return None

    def _probe_xrt_smi_attempt(
        self, cmd: List[str], env: Dict[str, str], bin_s: str
    ) -> Optional[Dict[str, Any]]:
        """Одна попытка пробы. None = транспортная ошибка (исполнение/PATH) — вызывающий
        переходит к следующей попытке. НИКОГДА не бросает."""
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=XRT_SMI_PROBE_TMO, env=env)
        except subprocess.TimeoutExpired:
            decky.logger.warning(f"xrt-smi probe: timeout, cmd={cmd!r}")
            return {"available": False, "path": bin_s, "error": "xrt-smi probe timeout"}
        except OSError as exc:
            # Например, «sudo» не найден — переходим к прямому вызову.
            decky.logger.warning(f"xrt-smi probe: transport error, cmd={cmd!r}: {exc}")
            return None
        if r.returncode == 0:
            return {"available": True, "path": bin_s, "error": ""}
        # Диагностика: ХВОСТ stderr — строка «[xrt-smi] ERROR» с настоящей причиной
        # находится в КОНЦЕ build-info блока «XRT build version: …».
        decky.logger.warning(
            f"xrt-smi probe: attempt rc={r.returncode}, cmd={cmd!r}, "
            f"stderr_tail={(r.stderr or '')[-400:]!r}, stdout_tail={(r.stdout or '')[-200:]!r}"
        )
        out = (r.stderr or r.stdout or "").strip()
        text = out.splitlines()[0] if out else f"xrt-smi exit code {r.returncode}"
        return {"available": False, "path": bin_s, "error": text[:200]}

    def _probe_xrt_smi(self, force: bool = False) -> Dict[str, Any]:
        """Проба доступности xrt-smi («--version», timeout 5с). Кэш TTL 30с. НИКОГДА не бросает.
        ВАЖНО: «list» в XRT 2.26.x — несуществующая команда (rc=1), проверено на устройстве
        (ROG Xbox Ally X, XRT 2.26.89); «--version» — лёгкая read-only проба с rc=0.

        Порядок попыток: «sudo -n» → прямой вызов (08.12.2026, «Рогалик»). Бэкенд наследует
        RLIMIT_MEMLOCK=8 MiB юнита загрузчика (дефолт systemd), чего не хватает на 64-MiB
        mmap устройства NPU («--version» опрашивает прошивку): прямой вызов → EAGAIN →
        ложное «xrt-smi недоступна». sudo даёт root + PAM-квоту (2 GiB memlock,
        /etc/security/limits.d «* memlock 2147484»); прямой вызов сработает, если юниту
        загрузчика задан достаточный LimitMEMLOCK."""
        if (
            not force
            and self._xrt_smi_cache is not None
            and (time.time() - self._xrt_smi_probe_ts) < XRT_SMI_RECACHE_S
        ):
            return self._xrt_smi_cache

        bin_path = self._find_xrt_smi()
        if bin_path is None:
            result: Dict[str, Any] = {
                "available": False,
                "path": "",
                "error": "xrt-smi not found in PATH or known locations",
            }
        else:
            env = self._xrt_smi_env()
            bin_s = str(bin_path)
            result = None
            for use_sudo in (True, False):
                cmd = (["sudo", "-n"] if use_sudo else []) + [bin_s, "--version"]
                result = self._probe_xrt_smi_attempt(cmd, env, bin_s)
                if result is None or result["available"]:
                    break
            if result is None:
                result = {"available": False, "path": bin_s, "error": "xrt-smi probe failed"}

        self._xrt_smi_cache = result
        self._xrt_smi_probe_ts = time.time()
        # Диагностика: логируем каждое ИЗМЕНЕНИЕ результата пробы (ранее «недоступна» в UI
        # не имела трассы в логах; 08.12.2026).
        if result != self._xrt_smi_last_logged:
            self._xrt_smi_last_logged = dict(result)
            decky.logger.info(
                f"xrt-smi probe: available={result['available']}, "
                f"path={result.get('path') or '-'}, error={result.get('error') or '-'}"
            )
        return result

    def _reset_pmode_default_once(self) -> None:
        """Разовый сброс аппаратного pmode NPU в default (миграция с плагина v1).

        На устройстве может остаться не-default аппаратный pmode от старой версии плагина
        (машина pmode удалена; под капотом NPU теперь = режим по умолчанию). Best-effort:
        «xrt-smi configure --pmode default» (порядок попыток «sudo -n» → прямой вызов,
        таймаут XRT_SMI_CMD_TMO). При ЛЮБОМ результате (успех или ошибка) пишется marker
        PMODE_DEFAULT_RESET_MARKER — повторных попыток нет; при ошибке — только warning.
        Вызывается из _main ДО _start_daemon через asyncio.to_thread (старт не блокирует;
        до запуска демона, т.к. активная hwctx-сессия демона блокирует смену pmode на
        уровне драйвера — см. комментарий в _main)."""
        marker = self.run_dir / PMODE_DEFAULT_RESET_MARKER
        if marker.exists():
            return
        ok = False
        err = ""
        bin_path = self._find_xrt_smi()
        if bin_path is None:
            err = "xrt-smi not found in PATH or known locations"
        else:
            env = self._xrt_smi_env()
            err = "xrt-smi configure --pmode default failed"
            for use_sudo in (True, False):
                cmd = (["sudo", "-n"] if use_sudo else []) + [str(bin_path), "configure", "--pmode", "default"]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=XRT_SMI_CMD_TMO, env=env)
                except subprocess.TimeoutExpired:
                    err = "xrt-smi configure --pmode default: timeout"
                    break
                except OSError as exc:
                    # Например, «sudo» не найден — пробуем прямой вызов.
                    err = f"xrt-smi configure --pmode default failed: {exc}"
                    continue
                if r.returncode == 0:
                    ok = True
                    break
                out = (r.stderr or r.stdout or "").strip()
                err = (out.splitlines()[-1] if out else f"xrt-smi exit code {r.returncode}")[:200]
        if ok:
            decky.logger.info("Разовый сброс pmode NPU -> default: применён")
        else:
            decky.logger.warning(f"Разовый сброс pmode NPU -> default не удался ({err}); продолжаем")
        # Маркер пишется при любом результате: сброс одноразовый (best-effort миграция).
        try:
            self._atomic_write_text(marker, "")
        except OSError as exc:
            decky.logger.warning(f"Не удалось записать marker сброса pmode {marker}: {exc}")

    def _start_daemon(self, model_path: Optional[str] = None) -> None:
        """Запуск демона: файл модели есть → --model <путь> --sock; файла нет → warning +
        fallback --profile <family> (демон выберет первую candidate-модель семейства) (§A.6)."""
        if not self.manage_processes:
            return
        if not self.daemon_bin.exists():
            decky.logger.warning(f"Native daemon binary not found yet: {self.daemon_bin}")
            return
        model_id = Path(model_path).name if model_path else self._resolve_effective_model()
        if model_path is None:
            model_path = str(self.model_dir / model_id)
        family = _profile_from_model_file(model_id) or DEFAULT_PROFILE
        self._stop_daemon()
        self._ensure_dir(self.run_dir)
        self._ensure_dir(self.base_dir / "runtime" / "vaip_cache")
        sock = self._resolve_sock_path()
        try:
            if os.path.exists(sock):
                os.unlink(sock)
        except OSError:
            pass

        if Path(model_path).is_file():
            daemon_args = ["--model", model_path, "--sock", sock]   # БЕЗ --profile
        else:
            decky.logger.warning(f"Model file not found: {model_path}; daemon falls back to --profile {family}")
            # безопасный fallback вместо цикла рестартов systemd (демон сам выберет модель семейства)
            daemon_args = ["--profile", family, "--sock", sock]

        # Primary launch path: systemd --user inherits PAM LimitMEMLOCK (~2.2 GB on Bazzite,
        # bypassing plugin_loader.service's 8 MiB MEMLOCK cap required by XDNA 2's 64 MiB MAP_LOCKED mmap!)
        unit_path = self.user_home / ".config" / "systemd" / "user" / "linux-autosr-daemon.service"
        unit_txt = (
            "[Unit]\n"
            "Description=Linux Auto SR Native Host XDNA 2 NPU Daemon\n\n"
            "[Service]\n"
            "Type=simple\n"
            f"Environment=HOME={self.user_home}\n"
            "CPUWeight=1000\n"
            f"ExecStart={self.daemon_bin} {' '.join(daemon_args)}\n"
            f"StandardOutput=truncate:{self.daemon_log}\n"
            "StandardError=inherit\n"
            "Restart=on-failure\n"
            "RestartSec=1\n"
        )
        self._atomic_write_text(unit_path, unit_txt, mode=0o644)
        self._user_systemd_run(["daemon-reload"])
        start_res = self._user_systemd_run(["restart", "linux-autosr-daemon.service"])
        if start_res is not None and start_res.returncode == 0:
            self._atomic_write_text(self.run_dir / "daemon_model", f"{model_id}\n")
            # compat-маркер: читается deployment/bazzite/autosr-launch.sh (техдолг §A.10.1)
            self._atomic_write_text(self.run_dir / "daemon_profile", f"{family}\n")
            decky.logger.info(
                f"Started native host autosr-dmabuf-daemon via systemd --user "
                f"(model={model_id}, family={family}, sock={sock})"
            )
            return

        if resource is not None and os.geteuid() == 0:
            try:
                resource.setrlimit(
                    resource.RLIMIT_MEMLOCK,
                    (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
                )
            except Exception as exc:
                decky.logger.warning(f"Failed to raise RLIMIT_MEMLOCK for XDNA 2 NPU: {exc}")
        popen_kwargs: Dict[str, Any] = {"start_new_session": True}
        env = os.environ.copy()
        env["HOME"] = str(self.user_home)
        if os.geteuid() == 0 and self.target_uid > 0:
            popen_kwargs["user"] = self.target_uid
            popen_kwargs["group"] = self.target_gid
            env["USER"] = self.target_user or self.user_home.name or "bazzite"
        popen_kwargs["env"] = env
        with open(self.daemon_log, "wb") as log_f:
            self._daemon_proc = subprocess.Popen(
                [str(self.daemon_bin), *daemon_args],
                stdout=log_f,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
        self._chown_to_user(self.daemon_log)
        self._atomic_write_text(self.run_dir / "daemon_model", f"{model_id}\n")
        self._atomic_write_text(self.run_dir / "daemon_profile", f"{family}\n")
        decky.logger.info(
            f"Started native host autosr-dmabuf-daemon (model={model_id}, family={family}, sock={sock})"
        )

    def _sync_daemon_to_effective(self, eff_enabled: bool, eff_model: str) -> None:
        if not self.manage_processes or not eff_enabled:
            return
        marker = ""
        dm = self.run_dir / "daemon_model"
        if dm.exists():
            try:
                marker = dm.read_text().strip()
            except OSError:
                marker = ""
        if (not self._is_daemon_running()) or (marker != eff_model):
            self._start_daemon(model_path=str(self.model_dir / eff_model))

    def _target_cfg(self, app_id: str = "") -> Dict[str, Any]:
        aid = str(app_id or "").strip()
        per_game = self._state.get("per_game", {})
        if aid and aid in per_game:
            return per_game[aid]
        return self._state

    def _resolve_effective_profile(self, app_id: str = "") -> str:
        """Эффективный профиль: пер-игровая запись -> глобальный -> default."""
        tgt = self._target_cfg(app_id)
        return _normalize_profile(tgt.get("profile") or self._state.get("profile") or DEFAULT_PROFILE)

    def _resolve_effective_model(self, app_id: str = "") -> str:
        """Имя файла эффективной модели (для явного --model демона и model_file_missing)."""
        return PROFILE_MODEL_FILE[self._resolve_effective_profile(app_id)]

    async def get_state(self, app_id: str = "", app_name: str = "") -> Dict[str, Any]:
        tel = self._read_live_telemetry()
        cur = self._detect_running_app(app_id, app_name, telemetry=tel)
        # Питание читаем один раз на poll для ответа (§0.5; read-only — без гейтинга и
        # автосбросов: pmode-машина плагина v1 удалена, 10.12.2026).
        ac_online = self._read_ac_online()
        eff = dict(self._state)
        if cur["use_per_game"]:
            pg = self._state["per_game"][cur["app_id"]]
            for k in PER_GAME_FIELDS:
                if k in pg:
                    eff[k] = pg[k]

        eff_profile = _normalize_profile(eff.get("profile") or DEFAULT_PROFILE)
        eff_model = PROFILE_MODEL_FILE[eff_profile]
        self._sync_daemon_to_effective(bool(eff["enabled"]), eff_model)
        # Ответ строится ЯВНО (без spread): внутренний per_game в ответ не попадает (§0.5)
        return {
            "enabled": bool(eff["enabled"]),
            "global_inject": bool(self._state["global_inject"]),
            "profile": eff_profile,
            "npu_duty_mode": str(eff.get("npu_duty_mode", DEFAULT_NPU_DUTY_MODE)),
            "pacing_mode": str(eff["pacing_mode"]),
            "res_gain": float(eff["res_gain"]),
            "sharpness": float(eff["sharpness"]),
            "show_overlay": bool(eff["show_overlay"]),
            "overlay_x": int(eff.get("overlay_x", 16)),
            "overlay_y": int(eff.get("overlay_y", 16)),
            "debug_mode": bool(self._state["debug_mode"]),
            "capture_id": int(self._state["capture_id"]),
            "current_app": cur,
            "per_game_count": len(self._state.get("per_game", {})),
            "daemon_running": self._is_daemon_running(),
            "sock_path": self._resolve_sock_path(),
            "launch_option": f"{self.base_dir}/bin/autosr-launch %command%",
            "active_model": eff_model,
            "model_file_missing": not (self.model_dir / eff_model).is_file(),
            "npu_duty_modes": list(VALID_NPU_DUTY_MODES),
            "ac_online": ac_online,
            "xrt_smi": self._probe_xrt_smi(),
            "telemetry": tel,
            "lsfg_conflict": self._check_lsfg_wsi_conflict(),
            "lsfg_present": (self.user_home / ".lsfg").exists()
            or (self.user_home / ".config" / "lsfg-vk" / "workarounds.json").exists(),
            "capture_dir": str(self.capture_dir),
            "capture_count": self._count_captures(),
        }

    async def set_use_per_game(self, app_id: str, app_name: str, use_per_game: bool) -> Dict[str, Any]:
        aid = str(app_id or "").strip()
        if not aid or aid == "0":
            return await self.get_state(app_id, app_name)
        per_game: Dict[str, Dict[str, Any]] = self._state.setdefault("per_game", {})
        if use_per_game:
            if aid not in per_game:
                # npu_duty_mode сознательно НЕ досеиваем: нет ключа -> наследуем глобальное
                # значение (§0.4).
                per_game[aid] = {
                    "name": str(app_name or f"AppID {aid}"),
                    "enabled": bool(self._state["enabled"]),
                    "profile": str(self._state["profile"]),
                    "pacing_mode": str(self._state["pacing_mode"]),
                    "res_gain": float(self._state["res_gain"]),
                    "sharpness": float(self._state["sharpness"]),
                    "show_overlay": bool(self._state["show_overlay"]),
                    "overlay_x": int(self._state.get("overlay_x", 16)),
                    "overlay_y": int(self._state.get("overlay_y", 16)),
                }
            elif app_name:
                per_game[aid]["name"] = str(app_name)
        else:
            per_game.pop(aid, None)
        self._save_state_and_live_cfg()
        return await self.get_state(aid, app_name)

    async def set_enabled(self, enabled: bool, app_id: str = "") -> Dict[str, Any]:
        tgt = self._target_cfg(app_id)
        tgt["enabled"] = bool(enabled)
        self._save_state_and_live_cfg()
        if tgt["enabled"] and not self._is_daemon_running():
            # Эффективная МОДЕЛЬ, не profile (§A.3)
            self._start_daemon(model_path=str(self.model_dir / self._resolve_effective_model(app_id)))
        return await self.get_state(app_id)

    async def set_global_inject(self, global_inject: bool) -> Dict[str, Any]:
        self._state["global_inject"] = bool(global_inject)
        self._write_implicit_layer_manifest(self._state["global_inject"])
        self._save_state_and_live_cfg()
        return await self.get_state()

    async def set_profile(self, profile: str, app_id: str = "") -> Dict[str, Any]:
        """Выбор одной из двух моделей: quality (s2d_c64b2_m4) / perf (s2d_c64b1_m4)."""
        if profile not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile '{profile}', expected one of {VALID_PROFILES}")
        tgt = self._target_cfg(app_id)
        tgt["profile"] = profile
        self._save_state_and_live_cfg()
        if tgt["enabled"]:
            # немедленный перезапуск демона с новой моделью (явный --model <путь>)
            self._start_daemon(model_path=str(self.model_dir / PROFILE_MODEL_FILE[profile]))
        return await self.get_state(app_id)

    async def set_res_gain(self, res_gain: float, app_id: str = "") -> Dict[str, Any]:
        clamped = max(0.0, min(1.5, float(res_gain)))
        tgt = self._target_cfg(app_id)
        tgt["res_gain"] = round(clamped, 2)
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_sharpness(self, sharpness: float, app_id: str = "") -> Dict[str, Any]:
        clamped = max(0.0, min(1.0, float(sharpness)))
        tgt = self._target_cfg(app_id)
        tgt["sharpness"] = round(clamped, 2)
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_pacing_mode(self, pacing_mode: str, app_id: str = "") -> Dict[str, Any]:
        if pacing_mode not in VALID_PACING_MODES:
            raise ValueError(f"Unsupported pacing_mode '{pacing_mode}', expected one of {VALID_PACING_MODES}")
        tgt = self._target_cfg(app_id)
        tgt["pacing_mode"] = pacing_mode
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_npu_duty_mode(self, mode: str, app_id: str = "") -> Dict[str, Any]:
        """Режим доли кадров NPU («100»/«66»/«50»): сокращение занятости NPU возвращает FPS
        (duty-закон: overhead ≈ 4.7 мс × duty). Смена режима — БЕЗ перезапуска демона и БЕЗ
        гейтинга: слой перечитывает значение из live cfg «на горячую» (атомик cfg_npu_duty_mode,
        housekeeping-поток); смена режима на лету ретайрита слотов не требует. Skip-кадры идут
        полным байпасом (presented-кадр = оригинальный кадр игры); первый кадр fid=1 получает
        джобу при любом режиме (1 % 3 != 0, 1 % 2 != 0)."""
        if mode not in VALID_NPU_DUTY_MODES:
            raise ValueError(f"Unsupported npu_duty_mode '{mode}', expected one of {VALID_NPU_DUTY_MODES}")
        tgt = self._target_cfg(app_id)
        tgt["npu_duty_mode"] = mode
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_show_overlay(self, show_overlay: bool, app_id: str = "") -> Dict[str, Any]:
        tgt = self._target_cfg(app_id)
        tgt["show_overlay"] = bool(show_overlay)
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_overlay_offset(self, overlay_x: int, overlay_y: int, app_id: str = "") -> Dict[str, Any]:
        # Смещения баннера оверлея от левого верхнего угла кадра, px (09.12.2026).
        # Клэмп 0..4096; Vulkan-слой дополнительно клампит по extent swapchain'а,
        # чтобы баннер не уходил за экран.
        tgt = self._target_cfg(app_id)
        tgt["overlay_x"] = max(0, min(4096, int(overlay_x)))
        tgt["overlay_y"] = max(0, min(4096, int(overlay_y)))
        self._save_state_and_live_cfg()
        return await self.get_state(app_id)

    async def set_debug_mode(self, debug_mode: bool) -> Dict[str, Any]:
        self._state["debug_mode"] = bool(debug_mode)
        if self._state["debug_mode"]:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        self._save_state_and_live_cfg()
        return await self.get_state()

    # ------------------------------------------------------------------
    # Установка xrt-smi в один клик (вкладка «Главная», секция «Масштабирование», если утилита отсутствует)
    # ------------------------------------------------------------------

    def _xrt_install_snapshot(self) -> Dict[str, Any]:
        with self._xrt_install_lock:
            snap = dict(self._xrt_install)
        snap["log_tail"] = list(snap.get("log_tail") or [])
        return snap

    async def get_xrt_install_status(self) -> Dict[str, Any]:
        """Статус фоновой установки xrt-smi (опрашивается фронтом ~1 раз/сек)."""
        return self._xrt_install_snapshot()

    async def install_xrt_smi(self) -> Dict[str, Any]:
        """Запуск каноничного инсталлятора проекта (XRT 2.26 + Ryzen AI Runtime) в фоне.

        Инсталлятор идемпотентен (пропускает уже установленное). Повторный вызов во время
        установки — no-op. Ограничение: если plugin_loader перезапущен во время установки,
        статус теряется (сам процесс-инсталлятор продолжает работать в своей сессии).
        """
        with self._xrt_install_lock:
            if self._xrt_install.get("running"):
                return self._xrt_install_snapshot()
            script = next(
                (
                    self.base_dir / rel
                    for rel in XRT_INSTALL_SCRIPT_CANDIDATES
                    if (self.base_dir / rel).is_file()
                ),
                None,
            )
            if script is None:
                msg = (
                    "Инсталлятор XRT не найден (ожидался "
                    + " или ".join(str(self.base_dir / rel) for rel in XRT_INSTALL_SCRIPT_CANDIDATES)
                    + "). Установите проект Linux Auto SR целиком через install.sh."
                )
                self._xrt_install.update(
                    {"running": False, "progress": 0, "stage": "", "message": msg,
                     "exit_code": None, "log_tail": []}
                )
                return self._xrt_install_snapshot()
            self._xrt_install.update(
                {"running": True, "progress": 0, "stage": "Запуск инсталлятора…",
                 "message": "", "exit_code": None, "log_tail": []}
            )
            threading.Thread(
                target=self._run_xrt_install, args=(script,), name="xrt-install", daemon=True
            ).start()
            return self._xrt_install_snapshot()

    def _run_xrt_install(self, script: Path) -> None:
        """Фоновое выполнение инсталлятора; прогресс — по маркерам этапов «=== [N/4]».

        PATH/LANG задаём явно: environ бэкенда Decky v4 «обнулён», а инсталлятору нужны
        distrobox/aria2c/unzip (08.12.2026)."""
        env = os.environ.copy()
        env["HOME"] = str(self.user_home)   # инсталлятор строит пути от ${HOME}
        env["USER"] = self.target_user or self.user_home.name or "deck"
        env["PATH"] = DEFAULT_SUBPROCESS_PATH
        env["LANG"] = "C.UTF-8"
        try:
            proc = subprocess.Popen(
                ["bash", str(script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                env=env,
            )
        except OSError as exc:
            with self._xrt_install_lock:
                self._xrt_install.update(
                    {"running": False, "progress": 0, "stage": "",
                     "message": f"Не удалось запустить инсталлятор: {exc}", "exit_code": None}
                )
            return
        decky.logger.info(f"xrt-smi install: started {script}")
        tail: List[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            tail.append(line)
            if len(tail) > XRT_INSTALL_LOG_TAIL:
                tail.pop(0)
            m = re.match(r"\s*===\s*\[(\d+)/(\d+)\]", line)
            if m:
                n, total = int(m.group(1)), max(int(m.group(2)), 1)
                prog = max(int(n * 100 / total) - 12, 1)   # начало этапа: ~13/38/63/88%
                stage = XRT_INSTALL_STAGES.get(n, f"Этап {n}/{total}: {line[:80]}")
                with self._xrt_install_lock:
                    self._xrt_install.update(
                        {"progress": prog, "stage": stage, "log_tail": list(tail)}
                    )
                continue
            if "COMPLETE" in line and "===" in line:
                with self._xrt_install_lock:
                    self._xrt_install.update({"progress": 99, "stage": "Завершение…", "log_tail": list(tail)})
        rc = proc.wait()
        if rc == 0:
            probe = self._probe_xrt_smi(force=True)
            if probe.get("available"):
                # (текст 10.12.2026: прежнее обещание «применяется режим мощности NPU»
                #  удалено — соответствующая машина удалена; xrt-smi нужна для разового
                #  сброса аппаратного режима в default и диагностики)
                msg = "xrt-smi успешно установлена!"
                prog, stg = 100, "Готово"
            else:
                msg = ("Инсталлятор завершён (rc=0), но xrt-smi всё ещё недоступна: "
                       + (probe.get("error") or "проба не пройдена"))
                prog, stg = 100, "Завершено с предупреждением"
        else:
            msg = f"Инсталлятор завершился с ошибкой (rc={rc}). Подробности — в логе ниже."
            prog, stg = 100, "Ошибка"
        with self._xrt_install_lock:
            self._xrt_install.update(
                {"running": False, "progress": prog, "stage": stg,
                 "message": msg, "exit_code": rc, "log_tail": tail}
            )
        decky.logger.info(f"xrt-smi install finished: rc={rc}, message={msg}")

    async def fix_lsfg_gamescope_wsi(self) -> Dict[str, Any]:
        """Back up original LSFG workarounds.json & ~/.lsfg, then neutralize both so decky-lsfg-vk never unsets ENABLE_GAMESCOPE_WSI."""
        bak: Dict[str, Any] = {}
        if self.lsfg_backup_path.exists():
            try:
                loaded = json.loads(self.lsfg_backup_path.read_text(errors="ignore"))
                if isinstance(loaded, dict):
                    bak = loaded
            except Exception:
                bak = {}

        workarounds_json = self.user_home / ".config" / "lsfg-vk" / "workarounds.json"
        if workarounds_json.exists():
            try:
                wa_raw = workarounds_json.read_text(errors="ignore")
                wa_data = json.loads(wa_raw)
                has_apps = isinstance(wa_data, dict) and (
                    wa_data.get("disableGamescopeWsi") is True
                    or (isinstance(wa_data.get("apps"), dict) and len(wa_data["apps"]) > 0)
                )
                if has_apps or "workarounds_raw" not in bak:
                    bak["workarounds_raw"] = wa_raw
                self._atomic_write_text(
                    workarounds_json,
                    json.dumps({"version": 2, "apps": {}}, indent=2) + "\n",
                    mode=0o644,
                )
            except Exception as exc:
                decky.logger.warning(f"Failed to update {workarounds_json}: {exc}")

        lsfg_path = self.user_home / ".lsfg"
        if lsfg_path.exists():
            lsfg_raw = lsfg_path.read_text(errors="ignore")
            if self._lsfg_script_strips_wsi(lsfg_raw) or "lsfg_raw" not in bak:
                bak["lsfg_raw"] = lsfg_raw
            clean_wrapper = '#!/bin/sh\n# lsfg-vk-wrapper-format: 2\n\nexec "$@"\n'
            self._atomic_write_text(lsfg_path, clean_wrapper, mode=0o755)

        if bak:
            self._atomic_write_text(
                self.lsfg_backup_path,
                json.dumps(bak, indent=2) + "\n",
                mode=0o644,
            )

        try:
            if self.warning_path.exists():
                self.warning_path.unlink()
        except OSError:
            pass

        return {
            "ok": True,
            "message": "Полная резервная копия создана: LSFG-VK больше не отключает Gamescope WSI, и это сохраняется после перезагрузки! Учтите: при следующем включении или восстановлении LSFG для игры плагин вернёт своё отключение — предупреждение появится снова, и достаточно будет нажать эту кнопку ещё раз. Вернуть всё как было можно кнопкой «Восстановить исходные настройки Decky LSFG-VK».",
        }

    async def restore_lsfg_gamescope_wsi(self) -> Dict[str, Any]:
        """Restore exact original workarounds.json and ~/.lsfg saved before neutralizing."""
        bak: Dict[str, Any] = {}
        if self.lsfg_backup_path.exists():
            try:
                loaded = json.loads(self.lsfg_backup_path.read_text(errors="ignore"))
                if isinstance(loaded, dict):
                    bak = loaded
            except Exception:
                bak = {}

        workarounds_json = self.user_home / ".config" / "lsfg-vk" / "workarounds.json"
        if isinstance(bak.get("workarounds_raw"), str) and bak["workarounds_raw"].strip():
            self._atomic_write_text(workarounds_json, bak["workarounds_raw"], mode=0o644)

        lsfg_path = self.user_home / ".lsfg"
        if isinstance(bak.get("lsfg_raw"), str) and bak["lsfg_raw"].strip():
            self._atomic_write_text(lsfg_path, bak["lsfg_raw"], mode=0o644)

        try:
            if self.lsfg_backup_path.exists():
                self.lsfg_backup_path.unlink()
        except OSError:
            pass

        return {
            "ok": True,
            "message": "Исходные workarounds.json и ~/.lsfg Decky LSFG-VK полностью восстановлены!",
        }

    async def reset_plugin_defaults(self, app_id: str = "", app_name: str = "") -> Dict[str, Any]:
        """Reset all Linux Auto SR global and per-game settings back to factory defaults."""
        prev_cap = int(self._state.get("capture_id", 0))
        self._state = _default_global_state()   # model=DEFAULT_MODEL, per_game={}, ...
        self._state["capture_id"] = prev_cap    # capture_id сохраняем (как и прежде)
        self._write_implicit_layer_manifest(bool(self._state["global_inject"]))
        # per_game пуст -> _write_per_game_cfg_files удалит все per_game/*.cfg
        self._save_state_and_live_cfg()
        if self._state["enabled"]:
            self._start_daemon()   # дефолтная модель (model_path=None -> глобальный state)
        return await self.get_state(app_id, app_name)

    async def trigger_frame_capture(self) -> Dict[str, Any]:
        """Request VK_LAYER_LINUX_autosr to dump one synchronized 720p LR + 1080p SR frame pair."""
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self._state["capture_id"] = int(self._state.get("capture_id", 0)) + 1
        self._save_state_and_live_cfg()
        return {
            "ok": True,
            "capture_id": self._state["capture_id"],
            "capture_dir": str(self.capture_dir),
            "capture_count": self._count_captures(),
            "message": f"Queued capture #{self._state['capture_id']} -> {self.capture_dir}",
        }

    async def _migrations(self) -> None:
        decky.logger.info("Linux Auto SR migrations complete")

    async def _main(self) -> None:
        self._save_state_and_live_cfg()
        self._write_implicit_layer_manifest(bool(self._state["global_inject"]))
        # Одноразовый сброс аппаратного pmode NPU -> default (миграция с pmode-машины плагина
        # v1): best-effort в отдельном потоке — старт не блокирует. ВАЖНО: строго ДО запуска
        # демона — демон держит активную hwctx-сессию, а драйвер отказывает в смене pmode при
        # активной сессии (прецедент v1: «Can not set turbo when there is active hwctx»);
        # маркер пишется при любом результате, поэтому неудачный сброс иначе не повторился бы.
        # Порядок проверен старой машиной v1: probe/применение pmode -> затем запуск демона.
        await asyncio.to_thread(self._reset_pmode_default_once)
        if self._state["enabled"]:
            self._start_daemon()
        decky.logger.info("Linux Auto SR Decky plugin initialized (720p -> 1080p XDNA 2 NPU, Per-Game & 10-bit SDR ready)")

    async def _unload(self) -> None:
        self._stop_daemon()
        decky.logger.info("Linux Auto SR Decky plugin unloaded")
