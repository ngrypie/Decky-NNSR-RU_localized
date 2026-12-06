"""Decky Loader 3.x Python backend for Linux Auto SR (720p -> 1080p AMD XDNA 2 NPU).

Manages 100% NATIVE Bazzite host execution (ZERO Distrobox at runtime!):
  - Native host daemon via systemd --user (inherits ~2.2GB PAM LimitMEMLOCK & Restart=on-failure)
  - Live hot-reload config polled by VK_LAYER_LINUX_autosr:
      * Global:   ~/Linux-Auto-SR/run/decky_live.cfg
      * Per-game: ~/Linux-Auto-SR/run/per_game/app_<SteamAppId>.cfg
  - User implicit Vulkan layer manifest: ~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json
  - Reversible ~/.lsfg + ~/.config/lsfg-vk/workarounds.json Gamescope WSI conflict fixer & restorer
  - One-click Faugus Launcher Flatpak socket override (Steam & Faugus UMU/Proton repack games)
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
from typing import Any, Dict, List, Optional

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


VALID_PROFILES = ("perf", "quality")
LEGACY_PROFILE_MAP = {
    "nano": "perf",
    "balanced": "quality",
    "xax60": "quality",
}
VALID_PACING_MODES = ("auto", "coherent_1f", "zero_lag")
PER_GAME_FIELDS = ("enabled", "profile", "pacing_mode", "res_gain", "sharpness", "show_overlay")
FAUGUS_FLATPAK_ID = "io.github.Faugus.faugus-launcher"


def _normalize_profile(profile: Any) -> str:
    p = str(profile or "").strip().lower()
    p = LEGACY_PROFILE_MAP.get(p, p)
    return p if p in VALID_PROFILES else "quality"


def _default_global_state() -> Dict[str, Any]:
    return {
        "enabled": True,
        "global_inject": True,
        "profile": "quality",
        "pacing_mode": "auto",
        "res_gain": 1.0,
        "sharpness": 0.0,
        "show_overlay": False,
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

    def _resolve_active_model(self, profile: str) -> str:
        norm = _normalize_profile(profile)
        if norm == "perf":
            return "s2d_c64b1_m4_pureconv_xint8_u8io.onnx"
        return "s2d_c64b2_m4_pureconv_xint8_u8io.onnx"

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text())
                for k in (
                    "enabled",
                    "global_inject",
                    "profile",
                    "pacing_mode",
                    "res_gain",
                    "sharpness",
                    "show_overlay",
                    "debug_mode",
                    "capture_id",
                ):
                    if k in loaded:
                        self._state[k] = loaded[k]
                self._state["profile"] = _normalize_profile(self._state.get("profile"))
                if isinstance(loaded.get("per_game"), dict):
                    cleaned: Dict[str, Dict[str, Any]] = {}
                    for app_id, entry in loaded["per_game"].items():
                        if isinstance(entry, dict) and str(app_id).strip():
                            item = dict(entry)
                            if "profile" in item:
                                item["profile"] = _normalize_profile(item["profile"])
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
            f"profile={_normalize_profile(cfg.get('profile', 'quality'))}",
            f"pacing_mode={cfg.get('pacing_mode', 'auto')}",
            f"show_overlay={1 if cfg.get('show_overlay', False) else 0}",
        ]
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
            return {
                "has_conflict": True,
                "can_restore": can_restore,
                "message": warning_text
                or "Обнаружен Decky LSFG-VK (~/.lsfg или workarounds.json), который очищает/отключает ENABLE_GAMESCOPE_WSI и не даёт 720p-играм получать супер-разрешение 1080p. Нажмите кнопку ниже, чтобы создать полную резервную копию и навсегда снять ограничение (изменение сохраняется после перезагрузки; восстановление в один клик в любой момент)!",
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
        faugus_app_root = self.user_home / ".var" / "app" / FAUGUS_FLATPAK_ID
        if faugus_app_root.exists():
            faugus_manifest = (
                faugus_app_root / "data" / "vulkan" / "implicit_layer.d" / "VkLayer_linux_autosr.json"
            )
            self._atomic_write_text(faugus_manifest, manifest_text)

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

    def _start_daemon(self, profile_override: Optional[str] = None) -> None:
        if not self.manage_processes:
            return
        if not self.daemon_bin.exists():
            decky.logger.warning(f"Native daemon binary not found yet: {self.daemon_bin}")
            return
        prof = profile_override if profile_override in VALID_PROFILES else str(self._state["profile"])
        self._stop_daemon()
        self._ensure_dir(self.run_dir)
        self._ensure_dir(self.base_dir / "runtime" / "vaip_cache")
        sock = self._resolve_sock_path()
        try:
            if os.path.exists(sock):
                os.unlink(sock)
        except OSError:
            pass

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
            f"ExecStart={self.daemon_bin} --profile {prof} --sock {sock}\n"
            f"StandardOutput=truncate:{self.daemon_log}\n"
            "StandardError=inherit\n"
            "Restart=on-failure\n"
            "RestartSec=1\n"
        )
        self._atomic_write_text(unit_path, unit_txt, mode=0o644)
        self._user_systemd_run(["daemon-reload"])
        start_res = self._user_systemd_run(["restart", "linux-autosr-daemon.service"])
        if start_res is not None and start_res.returncode == 0:
            self._atomic_write_text(self.run_dir / "daemon_profile", f"{prof}\n")
            decky.logger.info(
                f"Started native host autosr-dmabuf-daemon via systemd --user (profile={prof}, sock={sock})"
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
                [str(self.daemon_bin), "--profile", prof, "--sock", sock],
                stdout=log_f,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
        self._chown_to_user(self.daemon_log)
        self._atomic_write_text(self.run_dir / "daemon_profile", f"{prof}\n")
        decky.logger.info(f"Started native host autosr-dmabuf-daemon (profile={prof}, sock={sock})")

    def _sync_daemon_to_effective_profile(self, eff_enabled: bool, eff_profile: str) -> None:
        if not self.manage_processes or not eff_enabled:
            return
        cur_prof = ""
        dp = self.run_dir / "daemon_profile"
        if dp.exists():
            try:
                cur_prof = dp.read_text().strip()
            except OSError:
                cur_prof = ""
        if (not self._is_daemon_running()) or (cur_prof != eff_profile):
            self._start_daemon(profile_override=eff_profile)

    def _target_cfg(self, app_id: str = "") -> Dict[str, Any]:
        aid = str(app_id or "").strip()
        per_game = self._state.get("per_game", {})
        if aid and aid in per_game:
            return per_game[aid]
        return self._state

    async def get_state(self, app_id: str = "", app_name: str = "") -> Dict[str, Any]:
        tel = self._read_live_telemetry()
        cur = self._detect_running_app(app_id, app_name, telemetry=tel)
        eff = dict(self._state)
        if cur["use_per_game"]:
            pg = self._state["per_game"][cur["app_id"]]
            for k in PER_GAME_FIELDS:
                if k in pg:
                    eff[k] = pg[k]

        self._sync_daemon_to_effective_profile(bool(eff["enabled"]), str(eff["profile"]))
        return {
            **eff,
            "current_app": cur,
            "per_game_count": len(self._state.get("per_game", {})),
            "daemon_running": self._is_daemon_running(),
            "active_model": self._resolve_active_model(str(eff["profile"])),
            "sock_path": self._resolve_sock_path(),
            "launch_option": f"{self.base_dir}/bin/autosr-launch %command%",
            "faugus_flatpak_installed": shutil.which("flatpak") is not None,
            "telemetry": tel,
            "lsfg_conflict": self._check_lsfg_wsi_conflict(),
            "lsfg_present": (self.user_home / ".lsfg").exists()
            or (self.user_home / ".config" / "lsfg-vk" / "workarounds.json").exists(),
            "capture_dir": str(self.capture_dir),
            "capture_count": self._count_captures(),
            "npu_power_policy": "Automatic DPM (~1-2W, protects Radeon 890M shared TDP)",
        }

    async def set_use_per_game(self, app_id: str, app_name: str, use_per_game: bool) -> Dict[str, Any]:
        aid = str(app_id or "").strip()
        if not aid or aid == "0":
            return await self.get_state(app_id, app_name)
        per_game: Dict[str, Dict[str, Any]] = self._state.setdefault("per_game", {})
        if use_per_game:
            if aid not in per_game:
                per_game[aid] = {
                    "name": str(app_name or f"AppID {aid}"),
                    "enabled": bool(self._state["enabled"]),
                    "profile": str(self._state["profile"]),
                    "pacing_mode": str(self._state["pacing_mode"]),
                    "res_gain": float(self._state["res_gain"]),
                    "sharpness": float(self._state["sharpness"]),
                    "show_overlay": bool(self._state["show_overlay"]),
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
            self._start_daemon(profile_override=str(tgt["profile"]))
        return await self.get_state(app_id)

    async def set_global_inject(self, global_inject: bool) -> Dict[str, Any]:
        self._state["global_inject"] = bool(global_inject)
        self._write_implicit_layer_manifest(self._state["global_inject"])
        self._save_state_and_live_cfg()
        return await self.get_state()

    async def set_profile(self, profile: str, app_id: str = "") -> Dict[str, Any]:
        if profile not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile '{profile}', expected one of {VALID_PROFILES}")
        tgt = self._target_cfg(app_id)
        tgt["profile"] = profile
        self._save_state_and_live_cfg()
        if tgt["enabled"]:
            self._start_daemon(profile_override=profile)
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

    async def set_show_overlay(self, show_overlay: bool, app_id: str = "") -> Dict[str, Any]:
        tgt = self._target_cfg(app_id)
        tgt["show_overlay"] = bool(show_overlay)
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
            "message": "Полная резервная копия создана: LSFG-VK больше не отключает Gamescope WSI, и это сохраняется после перезагрузки! В любой момент можно вернуть всё как было кнопкой «Восстановить исходные настройки Decky LSFG-VK» внизу.",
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
            self._atomic_write_text(lsfg_path, bak["lsfg_raw"], mode=0o755)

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
        self._state = _default_global_state()
        self._state["capture_id"] = prev_cap
        self._write_implicit_layer_manifest(bool(self._state["global_inject"]))
        self._save_state_and_live_cfg()
        if self._state["enabled"]:
            self._start_daemon(profile_override=str(self._state["profile"]))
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

    async def configure_faugus_flatpak(self) -> Dict[str, Any]:
        """Grant Flatpak Faugus Launcher access to Linux-Auto-SR, RW socket/telemetry dir & implicit Vulkan layer."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "flatpak",
            "override",
            "--user",
            f"--filesystem={self.base_dir}:ro",
            f"--filesystem={self.run_dir}:rw",
            f"--filesystem={self.capture_dir}:create",
            "--filesystem=xdg-data/vulkan/implicit_layer.d:ro",
            "--filesystem=xdg-run/autosr.sock",
            FAUGUS_FLATPAK_ID,
        ]
        faugus_app_root = self.user_home / ".var" / "app" / FAUGUS_FLATPAK_ID
        if faugus_app_root.exists() and self.implicit_layer_json.exists():
            dst_manifest = faugus_app_root / "data" / "vulkan" / "implicit_layer.d" / "VkLayer_linux_autosr.json"
            self._atomic_write_text(dst_manifest, self.implicit_layer_json.read_text())
        if not self.manage_processes or shutil.which("flatpak") is None:
            return {"ok": False, "command": " ".join(cmd), "message": "flatpak CLI unavailable in this environment"}
        run_kwargs: Dict[str, Any] = {"capture_output": True, "text": True}
        env = os.environ.copy()
        env["HOME"] = str(self.user_home)
        env["XDG_DATA_HOME"] = str(self.user_home / ".local" / "share")
        if os.geteuid() == 0 and self.target_uid > 0:
            run_kwargs["user"] = self.target_uid
            run_kwargs["group"] = self.target_gid
        run_kwargs["env"] = env
        res = subprocess.run(cmd, **run_kwargs)
        return {
            "ok": res.returncode == 0,
            "command": " ".join(cmd),
            "message": (res.stdout + res.stderr).strip() or "Faugus Flatpak override applied!",
        }

    async def _migrations(self) -> None:
        decky.logger.info("Linux Auto SR migrations complete")

    async def _main(self) -> None:
        self._save_state_and_live_cfg()
        self._write_implicit_layer_manifest(bool(self._state["global_inject"]))
        faugus_app_root = self.user_home / ".var" / "app" / FAUGUS_FLATPAK_ID
        if self.manage_processes and faugus_app_root.exists():
            try:
                await self.configure_faugus_flatpak()
            except Exception as exc:
                decky.logger.warning(f"Auto Faugus Flatpak bridge skipped: {exc}")
        if self._state["enabled"]:
            self._start_daemon()
        decky.logger.info("Linux Auto SR Decky plugin initialized (720p -> 1080p XDNA 2 NPU, Per-Game & 10-bit SDR ready)")

    async def _unload(self) -> None:
        self._stop_daemon()
        decky.logger.info("Linux Auto SR Decky plugin unloaded")
