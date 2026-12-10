import { useEffect, useState, FC, ReactNode, CSSProperties } from "react";
import { callable, definePlugin } from "@decky/api";
import {
  ButtonItem,
  PanelSection,
  PanelSectionRow,
  SliderField,
  Tabs,
  ToggleField,
  staticClasses,
} from "@decky/ui";
import type { Tab } from "@decky/ui";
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
  overlay_x?: number;
  overlay_y?: number;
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
  npu_pmode: string;
  pacing_mode: "auto" | "coherent_1f" | "zero_lag";
  res_gain: number;
  sharpness: number;
  show_overlay: boolean;
  overlay_x: number;
  overlay_y: number;
  debug_mode: boolean;
  capture_id: number;
  current_app?: CurrentAppInfo;
  per_game_count?: number;
  daemon_running: boolean;
  active_model: string;
  model_file_missing?: boolean;
  npu_pmodes: string[];
  npu_duty_mode?: string;
  npu_duty_modes?: string[];
  ac_online: boolean | null; // питание от сети (null — источник не найден)
  xrt_smi: { available: boolean; path: string; error: string };
  npu_pmode_applied: string;
  npu_pmode_error: string;
  sock_path: string;
  launch_option: string;
  telemetry: AutoSRTelemetry;
  lsfg_conflict?: {
    has_conflict: boolean;
    can_restore?: boolean;
    message: string;
  };
  lsfg_present?: boolean;
  capture_dir: string;
  capture_count: number;
}

// Статус фоновой установки xrt-smi (RPC get_xrt_install_status / install_xrt_smi).
interface XrtInstallStatus {
  running: boolean;
  progress: number;          // 0..100
  stage: string;             // человекочитаемая стадия (этап инсталлятора)
  message: string;           // итог (пусто, пока идёт установка)
  exit_code: number | null;
  log_tail: string[];        // последние строки вывода инсталлятора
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
const setNpuPmode = callable<[pmode: string, app_id?: string], AutoSRState>("set_npu_pmode");
const setNpuDutyMode = callable<[mode: string, app_id?: string], AutoSRState>("set_npu_duty_mode");
const setPacingMode = callable<[pacing_mode: "auto" | "coherent_1f" | "zero_lag", app_id?: string], AutoSRState>("set_pacing_mode");
const setResGain = callable<[res_gain: number, app_id?: string], AutoSRState>("set_res_gain");
const setSharpness = callable<[sharpness: number, app_id?: string], AutoSRState>("set_sharpness");
const setShowOverlay = callable<[show_overlay: boolean, app_id?: string], AutoSRState>("set_show_overlay");
const setOverlayOffset = callable<[overlay_x: number, overlay_y: number, app_id?: string], AutoSRState>("set_overlay_offset");
const setDebugMode = callable<[debug_mode: boolean], AutoSRState>("set_debug_mode");
const triggerFrameCapture = callable<[], ActionResult>("trigger_frame_capture");
const fixLsfgGamescopeWsi = callable<[], ActionResult>("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable<[], ActionResult>("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable<[app_id?: string, app_name?: string], AutoSRState>("reset_plugin_defaults");
const installXrtSmi = callable<[], XrtInstallStatus>("install_xrt_smi");
const getXrtInstallStatus = callable<[], XrtInstallStatus>("get_xrt_install_status");

// Две модели плагина. Упрощённые подписи (10.12.2026): внутренние имена файлов моделей
// и тех.характеристики в UI не показываются — только название профиля и диапазон FPS.
const MODEL_TAB_ITEMS: { id: "quality" | "perf"; title: string; description: string }[] = [
  {
    id: "quality",
    title: "Quality",
    description: "для 60 FPS",
  },
  {
    id: "perf",
    title: "Performance",
    description: "свыше 60 FPS",
  },
];

// Русские подписи режимов мощности NPU (статическая мапия; порядок списка задаёт бэкенд через st.npu_pmodes).
const PMODE_LABELS: Record<string, { label: string; description: string }> = {
  default:     { label: "По умолчанию",                  description: "Система сама управляет питанием NPU. Рекомендуется." },
  powersaver:  { label: "Экономия энергии",             description: "Минимальное потребление NPU; возможны снижение FPS и рост времени кадра." },
  balanced:    { label: "Сбалансированный",             description: "Баланс между производительностью NPU и энергопотреблением." },
  performance: { label: "Производительность",           description: "Максимальная производительность NPU; выше энергопотребление." },
  turbo:       { label: "Турбо",                        description: "Требует подключения к сети питания: от батареи недоступен, при подключении шнура выбирается автоматически. При применении кратко останавливает демон NPU: драйвер не переключает Турбо при активной сессии." },
};

// Короткие иконки остановок слайдера NPU (текстовые имена не умещались под
// треком, 09.12.2026): ⚙️ система, 🔋 экономия, ⚖️ баланс, 🚀 максимум, ⚡ турбо.
// Имя выбранного режима — в начале description слайдера.
const PMODE_NOTCH_LABELS: Record<string, string> = {
  default: "⚙️",
  powersaver: "🔋",
  balanced: "⚖️",
  performance: "🚀",
  turbo: "⚡",
};

// Режимы выравнивания кадров: ключи бэкенда стабильны (auto / coherent_1f /
// zero_lag, см. VALID_PACING_MODES), UI отображает их слайдером из трёх
// остановок; описание выбранного режима показывается под слайдером (08.12.2026).
// Формулировки — Plain language без терминологии демона (слоты, u_cur_lr).
const PACING_ORDER = ["auto", "coherent_1f", "zero_lag"] as const;
const PACING_MODE_LABELS: Record<string, { label: string; description: string }> = {
  auto: {
    label: "Авто",
    description:
      "Режим выбирается сам по ситуации: когда кадров хватает — точное выравнивание за один проход; при нехватке кадров или смене сцены — мгновенный переход к самому свежему кадру с доводкой по движению внутри кадра. Убирает рывки при смене сцен. Рекомендуется.",
  },
  coherent_1f: {
    label: "Синхронизация",
    description:
      "Приоритет качества картинки: каждый кадр выравнивается строго за один проход по свежему источнику — картинка цельная и стабильная. Нагрузка и задержка чуть выше, чем в режиме «Авто».",
  },
  zero_lag: {
    label: "Маска",
    description:
      "Приоритет минимальной задержки: кадр выводится сразу, не дожидаясь выравнивания; движущиеся участки доводятся маской движения по размытой яркости. Для соревновательных FPS, где задержка важнее стабильности картинки.",
  },
};

// Режимы доли кадров, апскеляемых NPU (ключ бэкенда npu_duty_mode: full / 3q / half,
// default full; порядок списка задаёт бэкенд через st.npu_duty_modes). Подписи —
// Plain language: что происходит с картинкой и FPS, без терминологии демона.
const DUTY_ORDER = ["full", "3q", "half"] as const;
const DUTY_LABELS: Record<string, { label: string; description: string }> = {
  full: {
    label: "Полный",
    description:
      "Каждый кадр обрабатывается нейросетью — максимальная детализация картинки. Базовая частота кадров. Рекомендуется.",
  },
  "3q": {
    label: "3 из 4",
    description:
      "Нейросеть обрабатывает 3 кадра из 4: каждый четвёртый кадр дорисовывается по предыдущему. Прибавка около 3–4 FPS. На спокойных и медленно движущихся сценах разница незаметна; в быстром движении детализация чуть ниже.",
  },
  half: {
    label: "Половинный",
    description:
      "Нейросеть обрабатывает каждый второй кадр, остальные дорисовываются по предыдущему. Прибавка около 7–8 FPS. На спокойных сценах незаметно; в быстром движении детализация заметно ниже.",
  },
};

type TabId = "work" | "model" | "advanced";

// Стиль плашек (дизайн §0): нейтральная база + цветовые варианты.
const plateBase: CSSProperties = {
  width: "100%",
  // border-box: иначе width:100% + padding + borderLeft выступают за правый
  // отступ колонки на 24px (замерено CDP 08.12.2026)
  boxSizing: "border-box",
  padding: "8px 10px",
  borderRadius: "6px",
  fontSize: "11px",
  lineHeight: 1.45,
};

const warnPlateStyle: CSSProperties = {
  ...plateBase,
  background: "rgba(255,159,67,0.14)",
  borderLeft: "4px solid #ff9f43",
  color: "#ffd6a5",
};

const WarnPlate: FC<{ children: ReactNode }> = ({ children }) => (
  <div style={warnPlateStyle}>{children}</div>
);

// Плашка ошибки применения pmode (09.12.2026): старая NPU-вкладка удалена,
// статус больше не показывается; над слайдером «Профиль производительности NPU»
// на вкладке «Главная» рендерится ТОЛЬКО ошибка (тот же WarnPlate, что и раньше).
// Успешное применение/ожидание/недоступность xrt-smi — молчим (недоступность
// покрывает подсказка-секция установки xrt-smi под слайдером).
const PmodeErrorPlate: FC<{ st: AutoSRState }> = ({ st }) => {
  if (!(st.xrt_smi.available && st.npu_pmode_error)) return null;
  return (
    <PanelSectionRow>
      <WarnPlate>
        ⚠️ Не удалось применить режим NPU: {st.npu_pmode_error}. Настройка сохранена — повторная попытка при следующем изменении.
      </WarnPlate>
    </PanelSectionRow>
  );
};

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
  const [tab, setTab] = useState<TabId>("work");
  const [captureMsg, setCaptureMsg] = useState<string>("");
  const [lsfgMsg, setLsfgMsg] = useState<string>("");
  const [resetMsg, setResetMsg] = useState<string>("");
  const [pendingProfileId, setPendingProfileId] = useState<string>("");
  const [install, setInstall] = useState<XrtInstallStatus | null>(null);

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

  // Статус установки xrt-smi: первичный fetch при открытии (восстановление после
  // перезахода в меню) + поллинг 1 раз/сек, пока установка идёт.
  useEffect(() => {
    let alive = true;
    let timer = 0;
    const fetchStatus = () => {
      getXrtInstallStatus()
        .then((s) => {
          if (alive) setInstall(s);
        })
        .catch(console.error);
    };
    fetchStatus();
    if (install?.running) {
      timer = window.setInterval(fetchStatus, 1000);
    }
    return () => {
      alive = false;
      if (timer) window.clearInterval(timer);
    };
  }, [install?.running]);

  // Сброс pendingProfileId выводится из полей poll (таймеров нет — дизайн §3.4, §8.7):
  // фаза 1 — ответ ещё не пришёл (st.profile !== pendingProfileId);
  // фаза 2 — демон перезапускается (daemon_running === false);
  // иначе — готово, плашка исчезает.
  useEffect(() => {
    if (!pendingProfileId || !st) return;
    if (st.profile !== pendingProfileId) return;
    if (!st.daemon_running) return;
    setPendingProfileId("");
  }, [pendingProfileId, st?.profile, st?.daemon_running]);

  if (!st) {
    return (
      <PanelSection title="Linux Auto SR (720p → 1080p)">
        <PanelSectionRow>Чтение статуса XDNA 2 NPU...</PanelSectionRow>
      </PanelSection>
    );
  }

  const curApp = st.current_app;
  const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
  // Тогл per-game показывается только при запущенной игре; над вкладками, поэтому
  // его высота вычитается из обёртки Tabs (см. autosr-tabs-wrap ниже).
  const showPerGameToggle = Boolean(curApp && curApp.app_id);
  // Режимы мощности NPU для слайдера (порядок задаёт бэкенд через st.npu_pmodes).
  // Турбо требует питания от сети: при явном «не в сети» остановка исключается из
  // слайдера — тот же гейтинг, что у старого disabled ButtonItem (08.12.2026 →
  // слайдер-схема 09.12.2026).
  const npuModes = st.npu_pmodes && st.npu_pmodes.length
    ? st.npu_pmodes
    : ["default", "powersaver", "balanced", "performance", "turbo"];
  const npuOrder = st.ac_online === false ? npuModes.filter((m) => m !== "turbo") : npuModes;
  const npuIdx = npuOrder.indexOf(st.npu_pmode);
  const npuValue = npuIdx >= 0 ? npuIdx : npuOrder.length - 1;
  const npuMeta = PMODE_LABELS[npuOrder[npuValue]];
  // Имя выбранного режима в начале description: индикаторы теперь иконки (09.12.2026).
  const npuDesc = npuMeta ? `${npuMeta.label}: ${npuMeta.description}` : undefined;

  // Режимы доли кадров NPU для слайдера (порядок задаёт бэкенд через st.npu_duty_modes);
  // гейт «старый бэкенд»: без npu_duty_mode в стейте слайдер не рисуется.
  const dutyModes: string[] = st.npu_duty_modes && st.npu_duty_modes.length ? st.npu_duty_modes : [...DUTY_ORDER];
  const dutyIdx = dutyModes.indexOf(st.npu_duty_mode ?? "");
  const dutyValue = dutyIdx >= 0 ? dutyIdx : 0; // неизвестное значение → «Полный» (защитный clamp)
  const dutyMeta = DUTY_LABELS[dutyModes[dutyValue]];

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

  const tabs: Tab[] = [
    {
      id: "work",
      title: "Главная",
      content: (
        <>
          <PanelSection title="Статус в реальном времени">
            <PanelSectionRow>
              <div
                style={{
                  width: "100%",
                  boxSizing: "border-box",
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

          <PanelSection title="Масштабирование">
            <PanelSectionRow>
              {/* Подпись у тогла убрана по требованию пользователя (09.12.2026):
                  в секции не должно быть дополнительных текстов. */}
              <ToggleField
                label="Включить"
                checked={st.enabled}
                onChange={(val: boolean) => {
                  setEnabled(val, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>

            <PanelSectionRow>
              {/* Слайдер из трёх остановок (ключи бэкенда — PACING_ORDER): перенесён
                  в секцию «Масштабирование» (09.12.2026); имена режимов на
                  индикаторах под треком. */}
              <SliderField
                label="Режим выравнивания"
                description={PACING_MODE_LABELS[st.pacing_mode].description}
                value={PACING_ORDER.indexOf(st.pacing_mode)}
                min={0}
                max={PACING_ORDER.length - 1}
                step={1}
                showValue={false}
                notchCount={3}
                notchTicksVisible={true}
                notchLabels={PACING_ORDER.map((m, i) => ({ notchIndex: i, label: PACING_MODE_LABELS[m].label }))}
                onChange={(val: number) => {
                  const mode = PACING_ORDER[Math.round(val)];
                  if (!mode || mode === st.pacing_mode) return;
                  setSt({ ...st, pacing_mode: mode });
                  setPacingMode(mode, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>

            <PmodeErrorPlate st={st} />

            <PanelSectionRow>
              {/* Слайдер профиля NPU — перенесён со старой NPU-вкладки (удалена
                  09.12.2026): имена режимов иконками (PMODE_NOTCH_LABELS), имя
                  выбранного — в начале description. Обёртка autosr-npu-slider —
                  под укрупнение иконок (CSS загрузчика делает их мелкими). */}
              <div className="autosr-npu-slider">
                <SliderField
                  label="Профиль производительности NPU"
                  description={npuDesc}
                  value={npuValue}
                  min={0}
                  max={npuOrder.length - 1}
                  step={1}
                  showValue={false}
                  notchCount={npuOrder.length}
                  notchTicksVisible={true}
                  notchLabels={npuOrder.map((m, i) => ({ notchIndex: i, label: PMODE_NOTCH_LABELS[m] || m }))}
                  onChange={(val: number) => {
                    const mode = npuOrder[Math.round(val)];
                    if (!mode || mode === st.npu_pmode) return;
                    setNpuPmode(mode, activeAppId).then(setSt).catch(console.error);
                  }}
                />
              </div>
            </PanelSectionRow>

            {st.npu_duty_mode !== undefined && (
              <PanelSectionRow>
                {/* Слайдер доли кадров NPU (npu_duty_mode: full / 3q / half) — пара к профилю
                    мощности NPU; текстовые нотчи, как у «Режим выравнивания» (10.12.2026). */}
                <SliderField
                  label="Обработка кадров NPU"
                  description={dutyMeta ? `${dutyMeta.label}: ${dutyMeta.description}` : undefined}
                  value={dutyValue}
                  min={0}
                  max={dutyModes.length - 1}
                  step={1}
                  showValue={false}
                  notchCount={dutyModes.length}
                  notchTicksVisible={true}
                  notchLabels={dutyModes.map((m, i) => ({ notchIndex: i, label: DUTY_LABELS[m]?.label ?? m }))}
                  onChange={(val: number) => {
                    const mode = dutyModes[Math.round(val)];
                    if (!mode || mode === st.npu_duty_mode) return;
                    const prev = st.npu_duty_mode;
                    setSt({ ...st, npu_duty_mode: mode });
                    setNpuDutyMode(mode, activeAppId)
                      .then(setSt)
                      .catch(() => { setSt({ ...st, npu_duty_mode: prev }); console.error("set_npu_duty_mode failed"); });
                  }}
                />
              </PanelSectionRow>
            )}

            {/* Установка xrt-smi — перенесена со старой NPU-вкладки (удалена
                (09.12.2026): видна только когда утилита недоступна, сразу под
                слайдерами NPU (выбор сохраняется, применится потом). */}
            {!st.xrt_smi.available && install?.running ? (
              <>
                <PanelSectionRow>
                  <div style={{ fontSize: "11px", opacity: 0.85, marginBottom: "4px" }}>
                    {install.stage || "Установка…"} — {install.progress}%
                  </div>
                </PanelSectionRow>
                <PanelSectionRow>
                  <div
                    style={{
                      width: "100%",
                      height: "8px",
                      borderRadius: "4px",
                      background: "rgba(255,255,255,0.08)",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${Math.min(Math.max(install.progress, 0), 100)}%`,
                        height: "100%",
                        background: "#74c0fc",
                        transition: "width 0.4s",
                      }}
                    />
                  </div>
                </PanelSectionRow>
                {install.log_tail.length > 0 && (
                  <PanelSectionRow>
                    <div
                      style={{
                        fontSize: "10px",
                        opacity: 0.7,
                        fontFamily: "monospace",
                        whiteSpace: "pre-wrap",
                        wordBreak: "break-all",
                        maxHeight: "90px",
                        overflow: "hidden",
                      }}
                    >
                      {install.log_tail.slice(-4).join("\n")}
                    </div>
                  </PanelSectionRow>
                )}
              </>
            ) : !st.xrt_smi.available ? (
              <>
                <PanelSectionRow>
                  <div style={{ fontSize: "11px", opacity: 0.75, marginBottom: "6px" }}>
                    xrt-smi не найдена на устройстве. Выбор сохраняется и применится автоматически,
                    когда утилита станет доступна; установка одним нажатием запускает штатный
                    инсталлятор проекта: XRT 2.26 (xrt-smi) + Ryzen AI Runtime. Займёт несколько
                    минут (зависит от скорости сети).
                  </div>
                </PanelSectionRow>
                <PanelSectionRow>
                  <ButtonItem
                    layout="below"
                    description={install?.message || "Скачивание и установка XRT 2.26 из официального источника AMD"}
                    onClick={() => {
                      installXrtSmi().then(setInstall).catch(console.error);
                    }}
                  >
                    Установить xrt-smi в один клик
                  </ButtonItem>
                </PanelSectionRow>
              </>
            ) : null}

            <PanelSectionRow>
              <SliderField
                label="Интенсивность AI-детализации"
                description="Интенсивность нейросетевой обработки. 0 = Catmull-Rom, 1 = по-умолчанию"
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
                label="Резкость изображения"
                description="Дополнительная резкость контуров после апскейла: убирает «мыльную» картинку (например, из-за сглаживания TAA). 0 — без резкости; 0.15 — рекомендуемое значение"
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

            <PanelSectionRow>
              <ToggleField
                label="Оверлей производительности"
                description="Показывает статус ACTIVE/BYPASS, частоту кадров и время обработки на NPU; положение баннера настраивается на вкладке «Дополнительно»"
                checked={st.show_overlay}
                onChange={(val: boolean) => {
                  setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>
          </PanelSection>
        </>
      ),
    },
    {
      id: "model",
      title: "Модель",
      content: (
        <>
          {/* Индикатор области действия per-game убран (09.12.2026): тогл индивидуальных
              настроек вынесен над вкладками, дублирующий индикатор не нужен. */}
          <PanelSection title="Модели">
            {st.model_file_missing && (
              <PanelSectionRow>
                <WarnPlate>
                  ⚠️ Файл выбранной модели отсутствует на диске — демон запустится с резервной моделью.
                </WarnPlate>
              </PanelSectionRow>
            )}
            {MODEL_TAB_ITEMS.map((m) => (
              <PanelSectionRow key={m.id}>
                <ButtonItem
                  layout="below"
                  description={m.description}
                  onClick={() => {
                    setPendingProfileId(m.id);
                    setProfile(m.id, activeAppId).then(setSt).catch(console.error);
                  }}
                >
                  {st.profile === m.id
                    ? `● ${m.title} — активна`
                    : m.title}
                </ButtonItem>
              </PanelSectionRow>
            ))}
            {pendingProfileId &&
              (st.profile !== pendingProfileId ? (
                <PanelSectionRow>
                  <WarnPlate>Сохранение выбора модели…</WarnPlate>
                </PanelSectionRow>
              ) : !st.daemon_running ? (
                <PanelSectionRow>
                  <WarnPlate>Перезапуск демона с новой моделью…</WarnPlate>
                </PanelSectionRow>
              ) : null)}
          </PanelSection>
        </>
      ),
    },
    {
      id: "advanced",
      title: "Дополнительно",
      content: (
        <>
          <PanelSection title="Размещение оверлея производительности">
            {/* Сопроводительный текст убран по требованию пользователя (09.12.2026);
                превью нет — смещается рабочий оверлей в игре (слой читает live cfg
                на каждом кадре). */}
            <PanelSectionRow>
              <SliderField
                label="Смещение по X"
                description="Отступ баннера от левого края кадра, px"
                value={st.overlay_x}
                min={0}
                max={1920}
                step={1}
                showValue={true}
                onChange={(val: number) => {
                  setSt({ ...st, overlay_x: val });
                  setOverlayOffset(val, st.overlay_y, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <SliderField
                label="Смещение по Y"
                description="Отступ баннера от верхнего края кадра, px"
                value={st.overlay_y}
                min={0}
                max={1200}
                step={1}
                showValue={true}
                onChange={(val: number) => {
                  setSt({ ...st, overlay_y: val });
                  setOverlayOffset(st.overlay_x, val, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>
          </PanelSection>

          <PanelSection title="Глобальный режим">
            <PanelSectionRow>
              <ToggleField
                label="Глобальный режим без аргументов запуска"
                description="Не нужно прописывать %command%! Все 720p-игры автоматически получают супер-разрешение; интерфейс Steam и фоновые процессы исключаются"
                checked={st.global_inject}
                onChange={(val: boolean) => {
                  setGlobalInject(val).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>
            {!st.global_inject && (
              <PanelSectionRow>
                <div style={{ fontSize: "11px", opacity: 0.65, wordBreak: "break-all" }}>
                  Глобальная инъекция выключена. Для ручной инъекции добавьте аргумент запуска: <code>{st.launch_option}</code>
                </div>
              </PanelSectionRow>
            )}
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

          {(st.lsfg_conflict?.has_conflict || st.lsfg_present || st.lsfg_conflict?.can_restore || lsfgMsg) && (
            <PanelSection
              title={st.lsfg_conflict?.has_conflict ? "⚠️ Совместимость LSFG-VK Gamescope WSI" : "Совместимость с LSFG-VK"}
            >
              {(st.lsfg_conflict?.has_conflict || lsfgMsg) && (
                <PanelSectionRow>
                  <div
                    style={{
                      width: "100%",
                      boxSizing: "border-box",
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
              )}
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
            </PanelSection>
          )}

          <PanelSection title="Восстановление и сброс">
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description={resetMsg || `Сбросить глобальные параметры, модель и режим NPU к значениям по умолчанию и удалить все индивидуальные настройки (настроено игр: ${st.per_game_count ?? 0})`}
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
        </>
      ),
    },
  ];

  return (
    <>
      {/* Тогл индивидуальных настроек — НАД вкладками (виден с любой вкладки;
          показывается только при запущенной игре, 08.12.2026). */}
      {curApp && curApp.app_id && (
        <PanelSection>
          <PanelSectionRow>
            <ToggleField
              label="Использовать индивидуальные настройки для этой игры"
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
      {/* Нативные Tabs (Steam UI — те же, что в библиотеке и в магазине Decky).
          Корень Tabs: min-height:100%, .TabContents: position:absolute — в QAM с
          автовысотой контейнера контент схлопывался (проверено на устройстве
          08.12.2026), поэтому обёртке задана ЯВНАЯ высота (вьюпорт минус
          TitleView/отступы QAM). Переопределения ._TabContentsScroll (стабильный
          литеральный класс компонента) убирают боковые поля 2.8vw (рассчитаны на
          полноэкранный режим); отступ сверху 58px сохранён — под строку вкладок.
          Структурный селектор для строки вкладок не зависит от хэшей CSS-модулей. */}
      <style>{`
        .autosr-tabs-wrap ._TabContentsScroll {
          padding-left: 12px;
          padding-right: 12px;
          padding-bottom: 24px;
        }
        .autosr-tabs-wrap > div > div:first-child {
          padding-left: 12px;
          padding-right: 12px;
        }
        /* Слайдеры (SliderField): CSS загрузчика задаёт строке слайдера явный
           min-width:270px, который в узкой колонке QAM (~244px) вылезает за
           пределы строки — трек «хвостом» торчал за фокус-плашкой и колонкой
           текста (проверено скриншотом CDP 08.12.2026)._clamp_ancestor по
           :has() + атрибутным селекторам возвращает ширину колонке. */
        .autosr-tabs-wrap div:has([class*="SliderControlPanelGroup"]),
        .autosr-tabs-wrap [class*="SliderControlPanelGroup"],
        .autosr-tabs-wrap [class*="SliderControl"] {
          min-width: 0 !important;
          max-width: 100% !important;
        }
        /* Слот значения (div[aria-hidden=true] > span с nowrap+overflow:hidden):
           после клампа строки слайдера по колонке слот сдавливался flex'ом до
           16px при scrollWidth 25px, и значение обрезалось («1.5» → «1.»);
           возвращаем слоту собственную ширину (замерено CDP 08.12.2026). */
        .autosr-tabs-wrap div[aria-hidden="true"]:has(> span) {
          flex-shrink: 0;
          min-width: max-content;
        }
        /* Иконки профиля NPU чуть крупнее: CSS загрузчика делает notch-подписи
           мелкими (10px, проверено в DOM 09.12.2026). Скоуп — только обёртка
           NPU-слайдера; внутри SliderControlPanelGroup текста, кроме иконок,
           нет (label/description/value — снаружи группы). */
        .autosr-npu-slider [class*="SliderControlPanelGroup"] div {
          font-size: 14px;
          line-height: 1.2;
        }
      `}</style>
      <div
        className="autosr-tabs-wrap"
        style={{
          // Явная высота (иначе Tabs схлопывается в QAM). При видимом тогле
          // per-game над вкладками вычитаем его высоту (~120px), чтобы тогл +
          // вкладки помещались в один экран без внешней прокрутки (08.12.2026).
          height: showPerGameToggle ? "calc(100vh - 240px)" : "calc(100vh - 120px)",
          position: "relative",
        }}
      >
        <Tabs tabs={tabs} activeTab={tab} onShowTab={(t: string) => setTab(t as TabId)} />
      </div>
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
