"""Decky Loader 3.x Python backend for Linux Auto SR (720p -> 1080p AMD XDNA 2 NPU).

Manages 100% NATIVE Bazzite host execution (ZERO Distrobox at runtime!):
  - Native host daemon via systemd --user (inherits ~2.2GB PAM LimitMEMLOCK & Restart=on-failure)
  - Live hot-reload config polled by VK_LAYER_LINUX_autosr:
      * Global:   ~/Linux-Auto-SR/run/decky_live.cfg
      * Per-game: ~/Linux-Auto-SR/run/per_game/app_<SteamAppId>.cfg
  - User implicit Vulkan layer manifest: ~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json
  - Reversible ~/.lsfg + ~/.config/lsfg-vk/workarounds.json Gamescope WSI conflict fixer & restorer

Контракт локализации ответов (LocalizedText): некоторые поля несут значение
{"ru": <русский текст>, "en": <английский текст>} вместо обычной строки:
  * get_state().lsfg_conflict.message (пустая строка — конфликта нет);
  * fix_lsfg_gamescope_wsi().message;
  * restore_lsfg_gamescope_wsi().message.
ru-значения байт-в-байт равны строкам до локализации. trigger_frame_capture().message
остаётся обычной строкой.
"""

from __future__ import annotations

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


# sysfs источников питания (статус питания AC, read-only для UI).
POWER_SUPPLY_DIR = Path("/sys/class/power_supply")
# Текст предупреждения, который Vulkan-слой пишет в run/last_warning.txt
# (vk_layer_linux_autosr.cpp, write_last_warning). Используется в
# _check_lsfg_wsi_conflict для сверки содержимого файла: если текст совпадает с этим
# литералом — возвращается пара {ru, en}; иначе {ru: text, en: text} (EN-пользователь
# увидит русский: произвольное предупреждение слоя бэкенд перевести не может —
# задокументированное ограничение).
GAMESCOPE_WSI_WARNING_RU = (
    "Gamescope WSI отключён (ENABLE_GAMESCOPE_WSI=0, напр. ~/.lsfg): "
    "720p не станет 1080p. Снимите ограничение кнопкой и перезапустите игру."
)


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
            if warning_text:
                # Слой сам записал предупреждение в last_warning.txt. Если текст совпадает
                # с известным C++-литералом (GAMESCOPE_WSI_WARNING_RU) — возвращаем пару
                # {ru, en}; иначе возвращаем {ru: text, en: text}: EN-пользователь увидит
                # русский (задокументированное ограничение — произвольный текст предупреждения
                # слоя бэкенд перевести не может).
                if warning_text == GAMESCOPE_WSI_WARNING_RU:
                    message: Dict[str, str] = {
                        "ru": warning_text,
                        "en": "Gamescope WSI is disabled (ENABLE_GAMESCOPE_WSI=0, e.g. by ~/.lsfg): "
                              "720p will not become 1080p. Lift the restriction with the button and restart the game.",
                    }
                else:
                    message = {"ru": warning_text, "en": warning_text}
            elif can_restore:
                message = {
                    "ru": (
                        "Decky LSFG-VK снова применил своё отключение ENABLE_GAMESCOPE_WSI — "
                        "плагин включает его при каждом включении или восстановлении LSFG для игры, "
                        "поэтому 720p-игры снова не получают супер-разрешение 1080p. "
                        "Нажмите кнопку ниже, чтобы снова снять ограничение "
                        "(резервная копия уже есть; изменение сохраняется после перезагрузки)."
                    ),
                    "en": (
                        "Decky LSFG-VK has once again disabled ENABLE_GAMESCOPE_WSI — "
                        "the plugin applies this disable every time LSFG is enabled or restored for a game, "
                        "so 720p games again miss the 1080p super-resolution. "
                        "Click the button below to lift the restriction again "
                        "(a backup already exists; the change persists after reboot)."
                    ),
                }
            else:
                message = {
                    "ru": (
                        "Обнаружен Decky LSFG-VK (~/.lsfg или workarounds.json), который отключает ENABLE_GAMESCOPE_WSI — "
                        "из-за этого 720p-игры не получают супер-разрешение 1080p. "
                        "Нажмите кнопку ниже, чтобы создать резервную копию и снять ограничение "
                        "(изменение сохраняется после перезагрузки; восстановление в один клик в любой момент)."
                    ),
                    "en": (
                        "Decky LSFG-VK detected (~/.lsfg or workarounds.json) disabling ENABLE_GAMESCOPE_WSI — "
                        "because of this, 720p games miss the 1080p super-resolution. "
                        "Click the button below to create a backup and lift the restriction "
                        "(the change persists after reboot; one-click restore at any time)."
                    ),
                }
            return {
                "has_conflict": True,
                "can_restore": can_restore,
                "message": message,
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
            "message": {
                "ru": "Полная резервная копия создана: LSFG-VK больше не отключает Gamescope WSI, и это сохраняется после перезагрузки! Учтите: при следующем включении или восстановлении LSFG для игры плагин вернёт своё отключение — предупреждение появится снова, и достаточно будет нажать эту кнопку ещё раз. Вернуть всё как было можно кнопкой «Восстановить исходные настройки Decky LSFG-VK».",
                "en": "Full backup created: LSFG-VK no longer disables Gamescope WSI, and this persists after reboot! Note: the next time LSFG is enabled or restored for a game, the plugin will re-apply its disable — the warning will reappear and you'll just need to click this button again. You can revert everything with the \"Restore Decky LSFG-VK original settings\" button.",
            },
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
            "message": {
                "ru": "Исходные workarounds.json и ~/.lsfg Decky LSFG-VK полностью восстановлены!",
                "en": "Decky LSFG-VK's original workarounds.json and ~/.lsfg have been fully restored!",
            },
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
        if self._state["enabled"]:
            self._start_daemon()
        decky.logger.info("Linux Auto SR Decky plugin initialized (720p -> 1080p XDNA 2 NPU, Per-Game & 10-bit SDR ready)")

    async def _unload(self) -> None:
        self._stop_daemon()
        decky.logger.info("Linux Auto SR Decky plugin unloaded")
