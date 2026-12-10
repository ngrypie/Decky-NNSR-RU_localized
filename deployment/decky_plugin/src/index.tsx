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
import { t, textOf, type MsgKey, type LocalizedText } from "./locales";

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
  npu_duty_mode?: string;
  npu_duty_modes?: string[];
  ac_online: boolean | null; // питание от сети (null — источник не найден)
  sock_path: string;
  launch_option: string;
  telemetry: AutoSRTelemetry;
  lsfg_conflict?: {
    has_conflict: boolean;
    can_restore?: boolean;
    message: string | LocalizedText;
  };
  lsfg_present?: boolean;
  capture_dir: string;
  capture_count: number;
}

interface ActionResult {
  ok: boolean;
  message: string;
  command?: string;
  capture_id?: number;
  capture_dir?: string;
  capture_count?: number;
}

// Ответ эндпоинтов LSFG fix/restore: message может прийти и обычной строкой
// (старый бэкенд), и объектом LocalizedText (новый бэкенд).
interface LsfgActionResult {
  ok: boolean;
  message: string | LocalizedText;
}

const getState = callable<[app_id?: string, app_name?: string], AutoSRState>("get_state");
const setUsePerGame = callable<[app_id: string, app_name: string, use_per_game: boolean], AutoSRState>("set_use_per_game");
const setEnabled = callable<[enabled: boolean, app_id?: string], AutoSRState>("set_enabled");
const setGlobalInject = callable<[global_inject: boolean], AutoSRState>("set_global_inject");
const setProfile = callable<[profile: "quality" | "perf", app_id?: string], AutoSRState>("set_profile");
const setNpuDutyMode = callable<[mode: string, app_id?: string], AutoSRState>("set_npu_duty_mode");
const setPacingMode = callable<[pacing_mode: "auto" | "coherent_1f" | "zero_lag", app_id?: string], AutoSRState>("set_pacing_mode");
const setResGain = callable<[res_gain: number, app_id?: string], AutoSRState>("set_res_gain");
const setSharpness = callable<[sharpness: number, app_id?: string], AutoSRState>("set_sharpness");
const setShowOverlay = callable<[show_overlay: boolean, app_id?: string], AutoSRState>("set_show_overlay");
const setOverlayOffset = callable<[overlay_x: number, overlay_y: number, app_id?: string], AutoSRState>("set_overlay_offset");
const setDebugMode = callable<[debug_mode: boolean], AutoSRState>("set_debug_mode");
const triggerFrameCapture = callable<[], ActionResult>("trigger_frame_capture");
const fixLsfgGamescopeWsi = callable<[], LsfgActionResult>("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable<[], LsfgActionResult>("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable<[app_id?: string, app_name?: string], AutoSRState>("reset_plugin_defaults");

// Две модели плагина. Упрощённые подписи (10.12.2026): внутренние имена файлов моделей
// и тех.характеристики в UI не показываются — только название профиля и диапазон FPS.
const MODEL_TAB_ITEMS: { id: "quality" | "perf"; title: string; descriptionKey: MsgKey }[] = [
  {
    id: "quality",
    title: "Quality",
    descriptionKey: "model.desc_quality",
  },
  {
    id: "perf",
    title: "Performance",
    descriptionKey: "model.desc_perf",
  },
];

// Режимы выравнивания кадров: ключи бэкенда стабильны (auto / coherent_1f /
// zero_lag, см. VALID_PACING_MODES), UI отображает их слайдером из трёх
// остановок; описание выбранного режима показывается под слайдером (08.12.2026).
// Формулировки — Plain language без терминологии демона (слоты, u_cur_lr).
// Подписи/описания берутся из i18n-словаря (locales.ts) хелперами ниже.
const PACING_ORDER = ["auto", "coherent_1f", "zero_lag"] as const;
type PacingMode = (typeof PACING_ORDER)[number];
const PACING_MODE_KEYS: Record<PacingMode, { label: MsgKey; description: MsgKey }> = {
  auto: {
    label: "pacing.label_auto",
    description: "pacing.desc_auto",
  },
  coherent_1f: {
    label: "pacing.label_coherent",
    description: "pacing.desc_coherent",
  },
  zero_lag: {
    label: "pacing.label_mask",
    description: "pacing.desc_mask",
  },
};

// Хелперы резолвят подпись/описание при рендере (t читает локаль модуля).
const pacingLabel = (mode: PacingMode): string => t(PACING_MODE_KEYS[mode].label);
const pacingDescription = (mode: PacingMode): string => t(PACING_MODE_KEYS[mode].description);

// Режимы доли кадров, апскеляемых NPU (ключ бэкенда npu_duty_mode: "100" / "66" / "50",
// порядок списка задаёт бэкенд через st.npu_duty_modes). Ключи — проценты кадров,
// идущих через NPU. Подписи — Plain language: что происходит с картинкой, без
// терминологии демона. Проценты (label) НЕ локализуемы; описания — в i18n.
const DUTY_ORDER = ["100", "66", "50"] as const;
const DUTY_LABELS: Record<string, { label: string; descriptionKey: MsgKey }> = {
  "100": {
    label: "100%",
    descriptionKey: "duty.desc_100",
  },
  "66": {
    label: "66%",
    descriptionKey: "duty.desc_66",
  },
  "50": {
    label: "50%",
    descriptionKey: "duty.desc_50",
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
  // Сообщение LSFG хранится СЫРЫМ значением бэкенда (строка или LocalizedText)
  // и рендерится через textOf().
  const [lsfgMsg, setLsfgMsg] = useState<string | LocalizedText>("");
  const [resetMsg, setResetMsg] = useState<string>("");
  const [pendingProfileId, setPendingProfileId] = useState<string>("");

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
        <PanelSectionRow>{t("loading.status")}</PanelSectionRow>
      </PanelSection>
    );
  }

  const curApp = st.current_app;
  const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
  // Тогл per-game показывается только при запущенной игре; над вкладками, поэтому
  // его высота вычитается из обёртки Tabs (см. autosr-tabs-wrap ниже).
  const showPerGameToggle = Boolean(curApp && curApp.app_id);

  // Режимы доли кадров NPU для слайдера (порядок задаёт бэкенд через st.npu_duty_modes);
  // гейт «старый бэкенд»: без npu_duty_mode в стейте слайдер не рисуется.
  const dutyModes: string[] = st.npu_duty_modes && st.npu_duty_modes.length ? st.npu_duty_modes : [...DUTY_ORDER];
  const dutyIdx = dutyModes.indexOf(st.npu_duty_mode ?? "");
  const dutyValue = dutyIdx >= 0 ? dutyIdx : 0; // неизвестное значение → «100%» (защитный clamp)
  const dutyMeta = DUTY_LABELS[dutyModes[dutyValue]];
  // Пропуск кадров работает только в автоматическом режиме выравнивания: вне
  // «auto» все кадры апскелируются NPU (100%), поэтому слайдер duty НЕ РЕНДЕРИТСЯ
  // вовсе (защита в глубину живёт в слое демона; настройка не сбрасывается).
  const dutyLocked = st.pacing_mode !== "auto";

  const tel = st.telemetry;
  const statusPill = tel && tel.active && !tel.stale
    ? tel.upscaling_enabled
      ? {
          badge: t("status.badge_active"),
          color: "#2ee59d",
          // Детализация телеметрии — инлайн-шаблон, одинаков в обеих локалях.
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • NPU ${(tel.last_npu_ms ?? 0).toFixed(1)} ms (${tel.mem_mode ?? "DMA-BUF"})`,
        }
      : {
          badge: t("status.badge_bypass"),
          color: "#f5c542",
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • ${t("status.detail_bypass")}`,
        }
    : {
        badge: st.daemon_running
          ? (st.global_inject ? t("status.badge_ready_global") : t("status.badge_ready_launch"))
          : t("status.badge_off"),
        color: "#a0a8b8",
        detail: st.daemon_running
          ? t("status.detail_ready")
          : t("status.detail_off"),
      };

  const refreshState = () => {
    const { appId, appName } = readGamingModeRunningApp();
    return getState(appId, appName).then(setSt);
  };

  const tabs: Tab[] = [
    {
      id: "work",
      title: t("tabs.home"),
      content: (
        <>
          <PanelSection title={t("sections.status")}>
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

          <PanelSection title={t("sections.upscaling")}>
            <PanelSectionRow>
              {/* Подпись у тогла убрана по требованию пользователя (09.12.2026):
                  в секции не должно быть дополнительных текстов. */}
              <ToggleField
                label={t("toggles.enable")}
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
                label={t("sliders.pacing_mode")}
                description={pacingDescription(st.pacing_mode)}
                value={PACING_ORDER.indexOf(st.pacing_mode)}
                min={0}
                max={PACING_ORDER.length - 1}
                step={1}
                showValue={false}
                notchCount={3}
                notchTicksVisible={true}
                notchLabels={PACING_ORDER.map((m, i) => ({ notchIndex: i, label: pacingLabel(m) }))}
                onChange={(val: number) => {
                  const mode = PACING_ORDER[Math.round(val)];
                  if (!mode || mode === st.pacing_mode) return;
                  setSt({ ...st, pacing_mode: mode });
                  setPacingMode(mode, activeAppId).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>

            {st.npu_duty_mode !== undefined && !dutyLocked && (
              <PanelSectionRow>
                {/* Слайдер доли кадров NPU (npu_duty_mode: "100" / "66" / "50") —
                    нотчи-проценты, как у «Режим выравнивания» (10.12.2026).
                    Рендерится ТОЛЬКО в «auto»: пропуск кадров работает только в
                    автоматическом режиме выравнивания (в остальных режимах слой
                    принудительно апскелирует все кадры — 100%). Настройка не
                    сбрасывается — при возврате в «auto» слайдер вернётся с
                    прежним значением st.npu_duty_mode. */}
                <SliderField
                  label={t("sliders.npu_frames")}
                  description={dutyMeta ? `${dutyMeta.label}: ${t(dutyMeta.descriptionKey)}` : undefined}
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

            <PanelSectionRow>
              <SliderField
                label={t("sliders.detail_strength")}
                description={t("sliders.detail_strength_desc")}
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
                label={t("sliders.sharpness")}
                description={t("sliders.sharpness_desc")}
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
                label={t("toggles.overlay")}
                description={t("toggles.overlay_desc")}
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
      title: t("tabs.model"),
      content: (
        <>
          {/* Индикатор области действия per-game убран (09.12.2026): тогл индивидуальных
              настроек вынесен над вкладками, дублирующий индикатор не нужен. */}
          <PanelSection title={t("sections.models")}>
            {st.model_file_missing && (
              <PanelSectionRow>
                <WarnPlate>
                  {t("model.file_missing")}
                </WarnPlate>
              </PanelSectionRow>
            )}
            {MODEL_TAB_ITEMS.map((m) => (
              <PanelSectionRow key={m.id}>
                <ButtonItem
                  layout="below"
                  description={t(m.descriptionKey)}
                  onClick={() => {
                    setPendingProfileId(m.id);
                    setProfile(m.id, activeAppId).then(setSt).catch(console.error);
                  }}
                >
                  {st.profile === m.id
                    ? t("model.active", { title: m.title })
                    : m.title}
                </ButtonItem>
              </PanelSectionRow>
            ))}
            {pendingProfileId &&
              (st.profile !== pendingProfileId ? (
                <PanelSectionRow>
                  <WarnPlate>{t("model.saving")}</WarnPlate>
                </PanelSectionRow>
              ) : !st.daemon_running ? (
                <PanelSectionRow>
                  <WarnPlate>{t("model.restarting")}</WarnPlate>
                </PanelSectionRow>
              ) : null)}
          </PanelSection>
        </>
      ),
    },
    {
      id: "advanced",
      title: t("tabs.advanced"),
      content: (
        <>
          <PanelSection title={t("sections.overlay_placement")}>
            {/* Сопроводительный текст убран по требованию пользователя (09.12.2026);
                превью нет — смещается рабочий оверлей в игре (слой читает live cfg
                на каждом кадре). */}
            <PanelSectionRow>
              <SliderField
                label={t("sliders.offset_x")}
                description={t("sliders.offset_x_desc")}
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
                label={t("sliders.offset_y")}
                description={t("sliders.offset_y_desc")}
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

          <PanelSection title={t("sections.global_mode")}>
            <PanelSectionRow>
              <ToggleField
                label={t("toggles.global_inject")}
                description={t("toggles.global_inject_desc")}
                checked={st.global_inject}
                onChange={(val: boolean) => {
                  setGlobalInject(val).then(setSt).catch(console.error);
                }}
              />
            </PanelSectionRow>
            {!st.global_inject && (
              <PanelSectionRow>
                <div style={{ fontSize: "11px", opacity: 0.65, wordBreak: "break-all" }}>
                  {/* launch_option — техническая строка бэкенда, не локализуется */}
                  {t("global.inject_hint")} <code>{st.launch_option}</code>
                </div>
              </PanelSectionRow>
            )}
          </PanelSection>

          <PanelSection title={t("sections.debug_capture")}>
            <PanelSectionRow>
              <ToggleField
                label={t("toggles.debug_capture")}
                description={t("toggles.debug_capture_desc")}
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
                      t("capture.saved", { count: st.capture_count, dir: st.capture_dir })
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
                    {t("capture.shoot")}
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
              title={st.lsfg_conflict?.has_conflict ? t("lsfg.title_conflict") : t("lsfg.title")}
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
                    {textOf(lsfgMsg) || textOf(st.lsfg_conflict?.message)}
                  </div>
                </PanelSectionRow>
              )}
              {st.lsfg_conflict?.has_conflict && (
                <PanelSectionRow>
                  <ButtonItem
                    layout="below"
                    description={t("lsfg.fix_desc")}
                    onClick={() => {
                      fixLsfgGamescopeWsi()
                        .then((res) => {
                          setLsfgMsg(res.message);
                          return refreshState();
                        })
                        .catch(console.error);
                    }}
                  >
                    {t("lsfg.fix")}
                  </ButtonItem>
                </PanelSectionRow>
              )}
              {(st.lsfg_present || st.lsfg_conflict?.can_restore) && (
                <PanelSectionRow>
                  <ButtonItem
                    layout="below"
                    description={textOf(lsfgMsg) || t("lsfg.restore_desc")}
                    onClick={() => {
                      restoreLsfgGamescopeWsi()
                        .then((res) => {
                          setLsfgMsg(res.message);
                          return refreshState();
                        })
                        .catch(console.error);
                    }}
                  >
                    {t("lsfg.restore")}
                  </ButtonItem>
                </PanelSectionRow>
              )}
            </PanelSection>
          )}

          <PanelSection title={t("sections.reset")}>
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description={resetMsg || t("reset.desc", { count: st.per_game_count ?? 0 })}
                onClick={() => {
                  const { appId, appName } = readGamingModeRunningApp();
                  resetPluginDefaults(appId, appName)
                    .then((next) => {
                      setSt(next);
                      // Фронтенд-сообщение (не бэкенд): переводим через t().
                      setResetMsg(t("reset.done"));
                    })
                    .catch(console.error);
                }}
              >
                {t("reset.button")}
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
              label={t("per_game.label")}
              description={t("per_game.desc", {
                app: curApp.app_name || `AppID ${curApp.app_id}`,
                state: curApp.use_per_game ? t("per_game.desc_on") : t("per_game.desc_off"),
              })}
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
