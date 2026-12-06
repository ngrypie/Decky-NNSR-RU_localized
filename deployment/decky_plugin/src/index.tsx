import { useEffect, useState, FC } from "react";
import { callable, definePlugin } from "@decky/api";
import {
  ButtonItem,
  PanelSection,
  PanelSectionRow,
  SliderField,
  ToggleField,
  staticClasses,
} from "@decky/ui";
import { FaMicrochip } from "react-icons/fa";

interface AutoSRTelemetry {
  active: boolean;
  upscaling_enabled: boolean;
  fps: number;
  last_npu_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  p99_jitter_ms: number;
  app_res: string;
  out_res: string;
  mem_mode: string;
  app_id?: string;
  exe_name?: string;
  frame_idx: number;
  npu_frames: number;
  stale: boolean;
}

interface CurrentAppInfo {
  app_id: string;
  app_name: string;
  use_per_game: boolean;
}

interface AutoSRState {
  enabled: boolean;
  global_inject: boolean;
  profile: "quality" | "perf";
  pacing_mode: "auto" | "coherent_1f" | "zero_lag";
  res_gain: number;
  sharpness: number;
  show_overlay: boolean;
  debug_mode: boolean;
  capture_id: number;
  current_app?: CurrentAppInfo;
  per_game_count?: number;
  daemon_running: boolean;
  active_model: string;
  sock_path: string;
  launch_option: string;
  faugus_flatpak_installed: boolean;
  telemetry: AutoSRTelemetry;
  lsfg_conflict?: {
    has_conflict: boolean;
    can_restore?: boolean;
    message: string;
  };
  lsfg_present?: boolean;
  capture_dir: string;
  capture_count: number;
  npu_power_policy: string;
}

interface ActionResult {
  ok: boolean;
  message: string;
  command?: string;
  capture_id?: number;
  capture_dir?: string;
  capture_count?: number;
}

const getState = callable<[app_id?: string, app_name?: string], AutoSRState>("get_state");
const setUsePerGame = callable<[app_id: string, app_name: string, use_per_game: boolean], AutoSRState>("set_use_per_game");
const setEnabled = callable<[enabled: boolean, app_id?: string], AutoSRState>("set_enabled");
const setGlobalInject = callable<[global_inject: boolean], AutoSRState>("set_global_inject");
const setProfile = callable<[profile: "quality" | "perf", app_id?: string], AutoSRState>("set_profile");
const setPacingMode = callable<[pacing_mode: "auto" | "coherent_1f" | "zero_lag", app_id?: string], AutoSRState>("set_pacing_mode");
const setResGain = callable<[res_gain: number, app_id?: string], AutoSRState>("set_res_gain");
const setSharpness = callable<[sharpness: number, app_id?: string], AutoSRState>("set_sharpness");
const setShowOverlay = callable<[show_overlay: boolean, app_id?: string], AutoSRState>("set_show_overlay");
const setDebugMode = callable<[debug_mode: boolean], AutoSRState>("set_debug_mode");
const triggerFrameCapture = callable<[], ActionResult>("trigger_frame_capture");
const configureFaugusFlatpak = callable<[], ActionResult>("configure_faugus_flatpak");
const fixLsfgGamescopeWsi = callable<[], ActionResult>("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable<[], ActionResult>("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable<[app_id?: string, app_name?: string], AutoSRState>("reset_plugin_defaults");

function readGamingModeRunningApp(): { appId: string; appName: string } {
  try {
    const running = typeof SteamUIStore !== "undefined" ? SteamUIStore?.MainRunningApp : undefined;
    if (running && running.appid) {
      return {
        appId: String(running.appid),
        appName: String(running.display_name || ""),
      };
    }
  } catch {
    // Ignore outside Steam Gaming Mode
  }
  return { appId: "", appName: "" };
}

const Content: FC = () => {
  const [st, setSt] = useState<AutoSRState | null>(null);
  const [faugusMsg, setFaugusMsg] = useState<string>("");
  const [captureMsg, setCaptureMsg] = useState<string>("");
  const [lsfgMsg, setLsfgMsg] = useState<string>("");
  const [resetMsg, setResetMsg] = useState<string>("");

  useEffect(() => {
    let alive = true;
    const poll = () => {
      const { appId, appName } = readGamingModeRunningApp();
      getState(appId, appName)
        .then((next) => {
          if (alive) setSt(next);
        })
        .catch(console.error);
    };
    poll();
    const timer = window.setInterval(poll, 1000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  if (!st) {
    return (
      <PanelSection title="Linux Auto SR (720p → 1080p)">
        <PanelSectionRow>Чтение статуса XDNA 2 NPU...</PanelSectionRow>
      </PanelSection>
    );
  }

  const curApp = st.current_app;
  const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
  const isQualityActive = st.profile !== "perf";
  const scopeTag = activeAppId
    ? `Область действия: только эта игра (${curApp?.app_name || activeAppId})`
    : "Область действия: глобальные настройки по умолчанию";

  const tel = st.telemetry;
  const statusPill = tel && tel.active && !tel.stale
    ? tel.upscaling_enabled
      ? {
          badge: "🟢 Супер-разрешение активно (ACTIVE)",
          color: "#2ee59d",
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • NPU ${(tel.last_npu_ms ?? 0).toFixed(1)} ms (${tel.mem_mode ?? "DMA-BUF"})`,
        }
      : {
          badge: "🟡 Обход с нулевым потреблением (0% NPU)",
          color: "#f5c542",
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • прямой проход без NPU`,
        }
    : {
        badge: st.daemon_running
          ? (st.global_inject ? "⚪ Готов к работе (без аргументов запуска)" : "⚪ Готов к работе (только с аргументом запуска)")
          : "⚪ Выключено (0% NPU)",
        color: "#a0a8b8",
        detail: st.daemon_running
          ? "Автоматический захват игры при разрешении 1280×720 в окне или эксклюзивном полноэкранном режиме (8-bit и UE5 10-bit SDR)"
          : "Демон NPU не запущен (нагрузка на NPU 0%)",
      };

  const refreshState = () => {
    const { appId, appName } = readGamingModeRunningApp();
    return getState(appId, appName).then(setSt);
  };

  return (
    <>
      {(st.lsfg_conflict?.has_conflict || lsfgMsg) && (
        <PanelSection title="⚠️ Совместимость LSFG-VK Gamescope WSI">
          <PanelSectionRow>
            <div
              style={{
                width: "100%",
                padding: "8px 10px",
                borderRadius: "6px",
                background: st.lsfg_conflict?.has_conflict
                  ? "rgba(255, 159, 67, 0.14)"
                  : "rgba(46, 229, 157, 0.12)",
                borderLeft: `4px solid ${st.lsfg_conflict?.has_conflict ? "#ff9f43" : "#2ee59d"}`,
                fontSize: "11px",
                lineHeight: 1.45,
                color: st.lsfg_conflict?.has_conflict ? "#ffd6a5" : "#c7f9e5",
              }}
            >
              {lsfgMsg || st.lsfg_conflict?.message}
            </div>
          </PanelSectionRow>
          {st.lsfg_conflict?.has_conflict && (
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description="Синхронно меняет workarounds.json и ~/.lsfg (настройка сохраняется после перезагрузки; восстановление в любой момент)"
                onClick={() => {
                  fixLsfgGamescopeWsi()
                    .then((res) => {
                      setLsfgMsg(res.message);
                      return refreshState();
                    })
                    .catch(console.error);
                }}
              >
                Снять ограничение Gamescope WSI для LSFG одним нажатием
              </ButtonItem>
            </PanelSectionRow>
          )}
        </PanelSection>
      )}

      <PanelSection title="Статус в реальном времени">
        <PanelSectionRow>
          <div
            style={{
              width: "100%",
              padding: "8px 10px",
              borderRadius: "6px",
              background: "rgba(255,255,255,0.06)",
              borderLeft: `4px solid ${statusPill.color}`,
            }}
          >
            <div style={{ fontWeight: 700, fontSize: "13px", color: statusPill.color }}>
              {statusPill.badge}
            </div>
            <div style={{ fontSize: "11px", opacity: 0.85, marginTop: "2px" }}>
              {statusPill.detail}
            </div>
          </div>
        </PanelSectionRow>
      </PanelSection>

      {curApp && curApp.app_id && (
        <PanelSection title="Индивидуальные настройки для каждой игры">
          <PanelSectionRow>
            <ToggleField
              label={`Использовать индивидуальные настройки для этой игры`}
              description={`${curApp.app_name || `AppID ${curApp.app_id}`} • ${curApp.use_per_game ? "включены отдельные параметры для этой игры" : "используются глобальные настройки"}`}
              checked={curApp.use_per_game}
              onChange={(val: boolean) => {
                setUsePerGame(curApp.app_id, curApp.app_name, val)
                  .then(setSt)
                  .catch(console.error);
              }}
            />
          </PanelSectionRow>
        </PanelSection>
      )}

      <PanelSection title="Супер-разрешение на XDNA 2 NPU (720p → 1080p)">
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.78, color: activeAppId ? "#74c0fc" : "#b8c0cc" }}>
            {scopeTag}
          </div>
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="Включить супер-разрешение Auto SR (XDNA 2 NPU)"
            description={
              st.enabled
                ? `Текущая модель: ${st.active_model}`
                : "Включён обход NPU с нулевым потреблением (0% загрузки; можно вернуть в любой момент)"
            }
            checked={st.enabled}
            onChange={(val: boolean) => {
              setEnabled(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="Глобальный режим без аргументов запуска (Steam и Faugus)"
            description="Не нужно прописывать %command%! Все 720p-игры автоматически получают супер-разрешение; интерфейс Steam и фоновые процессы исключаются"
            checked={st.global_inject}
            onChange={(val: boolean) => {
              setGlobalInject(val).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="Оверлей производительности в левом верхнем углу (OSD)"
            description="Показывает в левом верхнем углу статус ACTIVE/BYPASS, частоту кадров и время обработки на NPU"
            checked={st.show_overlay}
            onChange={(val: boolean) => {
              setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <SliderField
            label="Интенсивность AI-детализации (Neural Detail)"
            description="Интенсивность нейросетевого остатка XDNA 2 (0.0 = чистый Catmull-Rom, 1.0 = стандарт по умолчанию)"
            value={st.res_gain}
            min={0.0}
            max={1.5}
            step={0.05}
            showValue={true}
            onChange={(val: number) => {
              setSt({ ...st, res_gain: val });
              setResGain(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <SliderField
            label="Резкость против звона (CAS Sharpness)"
            description="По умолчанию 0.00 (чистый AI / экономия GPU); для AAA-игр с мыльной картинкой из-за TAA рекомендуется 0.15"
            value={st.sharpness}
            min={0.0}
            max={1.0}
            step={0.05}
            showValue={true}
            onChange={(val: number) => {
              setSt({ ...st, sharpness: val });
              setSharpness(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="Профили моделей NPU (M4, точное усечение 2^-9 • переключение на лету)">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="s2d_c64b2_m4 (96K C64B2 • остаток 2^-9) • 9.56ms F8 / загрузка 57.4% / 36.50 dB — лучшее качество (стабильные 60FPS)"
            onClick={() => setProfile("quality", activeAppId).then(setSt).catch(console.error)}
          >
            {isQualityActive ? "● Quality: s2d_c64b2_m4 — активна" : "Quality: s2d_c64b2_m4 (флагман по умолчанию, 60FPS)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="s2d_c64b1_m4 (59K C64B1 • минимальная пропускная способность 64.8MB) • 8.35ms F8 / загрузка 50.1% / 120Hz и 25W-энергосбережение"
            onClick={() => setProfile("perf", activeAppId).then(setSt).catch(console.error)}
          >
            {st.profile === "perf" ? "● Perf: s2d_c64b1_m4 — активна" : "Perf: s2d_c64b1_m4 (8.35ms F8 / 120Hz)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.75 }}>
            Политика энергопотребления: {st.npu_power_policy}
          </div>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="Асинхронное выравнивание кадров">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="Для новых слотов — строгое выравнивание за 1 кадр; для переиспользуемых — мгновенный переход на u_cur_lr с остаточным выравниванием по маске движения, устраняет рывки [1,1,2] (рекомендуется по умолчанию)"
            onClick={() => setPacingMode("auto", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "auto" ? "● Auto: адаптивный режим (рекомендуется)" : "Auto: адаптивный режим"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="Новые слоты — строгое выравнивание за 1 кадр из одного источника; переиспользуемые — мгновенное переключение на свежий u_cur_lr + выравнивание по маске движения (приоритет качества, без рывков)"
            onClick={() => setPacingMode("coherent_1f", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "coherent_1f" ? "● Строгое выравнивание за 1 кадр (качество)" : "Строгое выравнивание за 1 кадр (качество)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="Нулевая дополнительная задержка кадров + маска движения по размытой яркости (только для соревновательных FPS)"
            onClick={() => setPacingMode("zero_lag", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "zero_lag" ? "● Маска движения с нулевой задержкой (соревновательный FPS)" : "Маска движения с нулевой задержкой (соревновательный FPS)"}
          </ButtonItem>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="Отладка и захват кадров">
        <PanelSectionRow>
          <ToggleField
            label="Включить отладочный захват кадров и телеметрию времени кадра"
            description="Позволяет прямо в игре одним нажатием сохранять для сравнения оригинальный кадр 720p и кадр супер-разрешения 1080p, а также отслеживать P99-джиттер"
            checked={st.debug_mode}
            onChange={(val: boolean) => {
              setDebugMode(val).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        {st.debug_mode && (
          <>
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description={
                  captureMsg ||
                  `Сохранённых пар кадров: ${st.capture_count} • Папка: ${st.capture_dir}`
                }
                onClick={() => {
                  triggerFrameCapture()
                    .then((res) => {
                      setCaptureMsg(res.message);
                      return refreshState();
                    })
                    .catch(console.error);
                }}
              >
                Сделать сравнительный снимок 720p + 1080p
              </ButtonItem>
            </PanelSectionRow>
            <PanelSectionRow>
              <div style={{ fontSize: "11px", opacity: 0.8, fontFamily: "monospace", wordBreak: "break-all" }}>
                frame={tel.frame_idx ?? 0} npu={(tel.last_npu_ms ?? 0).toFixed(1)}ms P99={(tel.p99_ms ?? 0).toFixed(1)}ms (jitter {(tel.p99_jitter_ms ?? 0).toFixed(1)}ms) {tel.mem_mode ?? "STANDBY"}
              </div>
            </PanelSectionRow>
          </>
        )}
      </PanelSection>

      <PanelSection title="Восстановление и сброс">
        {(st.lsfg_present || st.lsfg_conflict?.can_restore) && (
          <PanelSectionRow>
            <ButtonItem
              layout="below"
              description={lsfgMsg || "Вернуть исходные настройки Decky LSFG-VK (восстановит workarounds.json и ENABLE_GAMESCOPE_WSI=0)"}
              onClick={() => {
                restoreLsfgGamescopeWsi()
                  .then((res) => {
                    setLsfgMsg(res.message);
                    return refreshState();
                  })
                  .catch(console.error);
              }}
            >
              Восстановить исходные настройки Decky LSFG-VK
            </ButtonItem>
          </PanelSectionRow>
        )}
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description={resetMsg || `Сбросить глобальные параметры и удалить все индивидуальные настройки (настроено игр: ${st.per_game_count ?? 0})`}
            onClick={() => {
              const { appId, appName } = readGamingModeRunningApp();
              resetPluginDefaults(appId, appName)
                .then((next) => {
                  setSt(next);
                  setResetMsg("Настройки Linux Auto SR сброшены к значениям по умолчанию!");
                })
                .catch(console.error);
            }}
          >
            Сбросить настройки Auto SR к значениям по умолчанию
          </ButtonItem>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="Мост Faugus Flatpak">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description={faugusMsg || "Обновить права Flatpak-версии Faugus Launcher (настраивается автоматически при запуске плагина)"}
            onClick={() => {
              configureFaugusFlatpak()
                .then((res) => setFaugusMsg(res.ok ? `OK: ${res.message}` : res.message))
                .catch(console.error);
            }}
          >
            Обновить zero-copy мост Faugus Flatpak
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.65, wordBreak: "break-all" }}>
            Глобальный режим без аргументов запуска включён; если выключите его, можно использовать ручной аргумент запуска: <code>{st.launch_option}</code>
          </div>
        </PanelSectionRow>
      </PanelSection>
    </>
  );
};

export default definePlugin(() => {
  return {
    name: "Linux Auto SR",
    titleView: <div className={staticClasses.Title}>Linux Auto SR (XDNA 2)</div>,
    content: <Content />,
    icon: <FaMicrochip />,
    onDismount() {},
  };
});
