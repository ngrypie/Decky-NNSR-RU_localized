const manifest = {"name":"Linux Auto SR"};
const API_VERSION = 2;
const internalAPIConnection = window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit;
if (!internalAPIConnection) {
    throw new Error('[@decky/api]: Failed to connect to the loader as as the loader API was not initialized. This is likely a bug in Decky Loader.');
}
let api;
try {
    api = internalAPIConnection.connect(API_VERSION, manifest.name);
}
catch {
    api = internalAPIConnection.connect(1, manifest.name);
    console.warn(`[@decky/api] Requested API version ${API_VERSION} but the running loader only supports version 1. Some features may not work.`);
}
if (api._version != API_VERSION) {
    console.warn(`[@decky/api] Requested API version ${API_VERSION} but the running loader only supports version ${api._version}. Some features may not work.`);
}
const callable = api.callable;
const definePlugin = (fn) => {
    return (...args) => {
        return fn(...args);
    };
};

var DefaultContext = {
  color: undefined,
  size: undefined,
  className: undefined,
  style: undefined,
  attr: undefined
};
var IconContext = SP_REACT.createContext && /*#__PURE__*/SP_REACT.createContext(DefaultContext);

var _excluded = ["attr", "size", "title"];
function _objectWithoutProperties(e, t) { if (null == e) return {}; var o, r, i = _objectWithoutPropertiesLoose(e, t); if (Object.getOwnPropertySymbols) { var n = Object.getOwnPropertySymbols(e); for (r = 0; r < n.length; r++) o = n[r], -1 === t.indexOf(o) && {}.propertyIsEnumerable.call(e, o) && (i[o] = e[o]); } return i; }
function _objectWithoutPropertiesLoose(r, e) { if (null == r) return {}; var t = {}; for (var n in r) if ({}.hasOwnProperty.call(r, n)) { if (-1 !== e.indexOf(n)) continue; t[n] = r[n]; } return t; }
function _extends() { return _extends = Object.assign ? Object.assign.bind() : function (n) { for (var e = 1; e < arguments.length; e++) { var t = arguments[e]; for (var r in t) ({}).hasOwnProperty.call(t, r) && (n[r] = t[r]); } return n; }, _extends.apply(null, arguments); }
function ownKeys(e, r) { var t = Object.keys(e); if (Object.getOwnPropertySymbols) { var o = Object.getOwnPropertySymbols(e); r && (o = o.filter(function (r) { return Object.getOwnPropertyDescriptor(e, r).enumerable; })), t.push.apply(t, o); } return t; }
function _objectSpread(e) { for (var r = 1; r < arguments.length; r++) { var t = null != arguments[r] ? arguments[r] : {}; r % 2 ? ownKeys(Object(t), true).forEach(function (r) { _defineProperty(e, r, t[r]); }) : Object.getOwnPropertyDescriptors ? Object.defineProperties(e, Object.getOwnPropertyDescriptors(t)) : ownKeys(Object(t)).forEach(function (r) { Object.defineProperty(e, r, Object.getOwnPropertyDescriptor(t, r)); }); } return e; }
function _defineProperty(e, r, t) { return (r = _toPropertyKey(r)) in e ? Object.defineProperty(e, r, { value: t, enumerable: true, configurable: true, writable: true }) : e[r] = t, e; }
function _toPropertyKey(t) { var i = _toPrimitive(t, "string"); return "symbol" == typeof i ? i : i + ""; }
function _toPrimitive(t, r) { if ("object" != typeof t || !t) return t; var e = t[Symbol.toPrimitive]; if (void 0 !== e) { var i = e.call(t, r); if ("object" != typeof i) return i; throw new TypeError("@@toPrimitive must return a primitive value."); } return ("string" === r ? String : Number)(t); }
function Tree2Element(tree) {
  return tree && tree.map((node, i) => /*#__PURE__*/SP_REACT.createElement(node.tag, _objectSpread({
    key: i
  }, node.attr), Tree2Element(node.child)));
}
function GenIcon(data) {
  return props => /*#__PURE__*/SP_REACT.createElement(IconBase, _extends({
    attr: _objectSpread({}, data.attr)
  }, props), Tree2Element(data.child));
}
function IconBase(props) {
  var elem = conf => {
    var attr = props.attr,
      size = props.size,
      title = props.title,
      svgProps = _objectWithoutProperties(props, _excluded);
    var computedSize = size || conf.size || "1em";
    var className;
    if (conf.className) className = conf.className;
    if (props.className) className = (className ? className + " " : "") + props.className;
    return /*#__PURE__*/SP_REACT.createElement("svg", _extends({
      stroke: "currentColor",
      fill: "currentColor",
      strokeWidth: "0"
    }, conf.attr, attr, svgProps, {
      className: className,
      style: _objectSpread(_objectSpread({
        color: props.color || conf.color
      }, conf.style), props.style),
      height: computedSize,
      width: computedSize,
      xmlns: "http://www.w3.org/2000/svg"
    }), title && /*#__PURE__*/SP_REACT.createElement("title", null, title), props.children);
  };
  return IconContext !== undefined ? /*#__PURE__*/SP_REACT.createElement(IconContext.Consumer, null, conf => elem(conf)) : elem(DefaultContext);
}

// THIS FILE IS AUTO GENERATED
function FaMicrochip (props) {
  return GenIcon({"attr":{"viewBox":"0 0 512 512"},"child":[{"tag":"path","attr":{"d":"M416 48v416c0 26.51-21.49 48-48 48H144c-26.51 0-48-21.49-48-48V48c0-26.51 21.49-48 48-48h224c26.51 0 48 21.49 48 48zm96 58v12a6 6 0 0 1-6 6h-18v6a6 6 0 0 1-6 6h-42V88h42a6 6 0 0 1 6 6v6h18a6 6 0 0 1 6 6zm0 96v12a6 6 0 0 1-6 6h-18v6a6 6 0 0 1-6 6h-42v-48h42a6 6 0 0 1 6 6v6h18a6 6 0 0 1 6 6zm0 96v12a6 6 0 0 1-6 6h-18v6a6 6 0 0 1-6 6h-42v-48h42a6 6 0 0 1 6 6v6h18a6 6 0 0 1 6 6zm0 96v12a6 6 0 0 1-6 6h-18v6a6 6 0 0 1-6 6h-42v-48h42a6 6 0 0 1 6 6v6h18a6 6 0 0 1 6 6zM30 376h42v48H30a6 6 0 0 1-6-6v-6H6a6 6 0 0 1-6-6v-12a6 6 0 0 1 6-6h18v-6a6 6 0 0 1 6-6zm0-96h42v48H30a6 6 0 0 1-6-6v-6H6a6 6 0 0 1-6-6v-12a6 6 0 0 1 6-6h18v-6a6 6 0 0 1 6-6zm0-96h42v48H30a6 6 0 0 1-6-6v-6H6a6 6 0 0 1-6-6v-12a6 6 0 0 1 6-6h18v-6a6 6 0 0 1 6-6zm0-96h42v48H30a6 6 0 0 1-6-6v-6H6a6 6 0 0 1-6-6v-12a6 6 0 0 1 6-6h18v-6a6 6 0 0 1 6-6z"},"child":[]}]})(props);
}

const getState = callable("get_state");
const setUsePerGame = callable("set_use_per_game");
const setEnabled = callable("set_enabled");
const setGlobalInject = callable("set_global_inject");
const setProfile = callable("set_profile");
const setNpuPmode = callable("set_npu_pmode");
const setNpuDutyMode = callable("set_npu_duty_mode");
const setPacingMode = callable("set_pacing_mode");
const setResGain = callable("set_res_gain");
const setSharpness = callable("set_sharpness");
const setShowOverlay = callable("set_show_overlay");
const setOverlayOffset = callable("set_overlay_offset");
const setDebugMode = callable("set_debug_mode");
const triggerFrameCapture = callable("trigger_frame_capture");
const fixLsfgGamescopeWsi = callable("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable("reset_plugin_defaults");
const installXrtSmi = callable("install_xrt_smi");
const getXrtInstallStatus = callable("get_xrt_install_status");
// Две модели плагина. Упрощённые подписи (10.12.2026): внутренние имена файлов моделей
// и тех.характеристики в UI не показываются — только название профиля и диапазон FPS.
const MODEL_TAB_ITEMS = [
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
const PMODE_LABELS = {
    default: { label: "По умолчанию", description: "Система сама управляет питанием NPU. Рекомендуется." },
    powersaver: { label: "Экономия энергии", description: "Минимальное потребление NPU; возможны снижение FPS и рост времени кадра." },
    balanced: { label: "Сбалансированный", description: "Баланс между производительностью NPU и энергопотреблением." },
    performance: { label: "Производительность", description: "Максимальная производительность NPU; выше энергопотребление." },
    turbo: { label: "Турбо", description: "Требует подключения к сети питания: от батареи недоступен, при подключении шнура выбирается автоматически. При применении кратко останавливает демон NPU: драйвер не переключает Турбо при активной сессии." },
};
// Короткие иконки остановок слайдера NPU (текстовые имена не умещались под
// треком, 09.12.2026): ⚙️ система, 🔋 экономия, ⚖️ баланс, 🚀 максимум, ⚡ турбо.
// Имя выбранного режима — в начале description слайдера.
const PMODE_NOTCH_LABELS = {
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
const PACING_ORDER = ["auto", "coherent_1f", "zero_lag"];
const PACING_MODE_LABELS = {
    auto: {
        label: "Авто",
        description: "Режим выбирается сам по ситуации: когда кадров хватает — точное выравнивание за один проход; при нехватке кадров или смене сцены — мгновенный переход к самому свежему кадру с доводкой по движению внутри кадра. Убирает рывки при смене сцен. Рекомендуется.",
    },
    coherent_1f: {
        label: "Синхронизация",
        description: "Приоритет качества картинки: каждый кадр выравнивается строго за один проход по свежему источнику — картинка цельная и стабильная. Нагрузка и задержка чуть выше, чем в режиме «Авто».",
    },
    zero_lag: {
        label: "Маска",
        description: "Приоритет минимальной задержки: кадр выводится сразу, не дожидаясь выравнивания; движущиеся участки доводятся маской движения по размытой яркости. Для соревновательных FPS, где задержка важнее стабильности картинки.",
    },
};
// Режимы доли кадров, апскеляемых NPU (ключ бэкенда npu_duty_mode: full / 3q / half,
// default full; порядок списка задаёт бэкенд через st.npu_duty_modes). Подписи —
// Plain language: что происходит с картинкой и FPS, без терминологии демона.
const DUTY_ORDER = ["full", "3q", "half"];
const DUTY_LABELS = {
    full: {
        label: "Полный",
        description: "Каждый кадр обрабатывается нейросетью — максимальная детализация картинки. Базовая частота кадров. Рекомендуется.",
    },
    "3q": {
        label: "3 из 4",
        description: "Нейросеть обрабатывает 3 кадра из 4: каждый четвёртый кадр дорисовывается по предыдущему. Прибавка около 3–4 FPS. На спокойных и медленно движущихся сценах разница незаметна; в быстром движении детализация чуть ниже.",
    },
    half: {
        label: "Половинный",
        description: "Нейросеть обрабатывает каждый второй кадр, остальные дорисовываются по предыдущему. Прибавка около 7–8 FPS. На спокойных сценах незаметно; в быстром движении детализация заметно ниже.",
    },
};
// Стиль плашек (дизайн §0): нейтральная база + цветовые варианты.
const plateBase = {
    width: "100%",
    // border-box: иначе width:100% + padding + borderLeft выступают за правый
    // отступ колонки на 24px (замерено CDP 08.12.2026)
    boxSizing: "border-box",
    padding: "8px 10px",
    borderRadius: "6px",
    fontSize: "11px",
    lineHeight: 1.45,
};
const warnPlateStyle = {
    ...plateBase,
    background: "rgba(255,159,67,0.14)",
    borderLeft: "4px solid #ff9f43",
    color: "#ffd6a5",
};
const WarnPlate = ({ children }) => (window.SP_REACT.createElement("div", { style: warnPlateStyle }, children));
// Плашка ошибки применения pmode (09.12.2026): старая NPU-вкладка удалена,
// статус больше не показывается; над слайдером «Профиль производительности NPU»
// на вкладке «Главная» рендерится ТОЛЬКО ошибка (тот же WarnPlate, что и раньше).
// Успешное применение/ожидание/недоступность xrt-smi — молчим (недоступность
// покрывает подсказка-секция установки xrt-smi под слайдером).
const PmodeErrorPlate = ({ st }) => {
    if (!(st.xrt_smi.available && st.npu_pmode_error))
        return null;
    return (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
        window.SP_REACT.createElement(WarnPlate, null,
            "\u26A0\uFE0F \u041D\u0435 \u0443\u0434\u0430\u043B\u043E\u0441\u044C \u043F\u0440\u0438\u043C\u0435\u043D\u0438\u0442\u044C \u0440\u0435\u0436\u0438\u043C NPU: ",
            st.npu_pmode_error,
            ". \u041D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0430 \u0441\u043E\u0445\u0440\u0430\u043D\u0435\u043D\u0430 \u2014 \u043F\u043E\u0432\u0442\u043E\u0440\u043D\u0430\u044F \u043F\u043E\u043F\u044B\u0442\u043A\u0430 \u043F\u0440\u0438 \u0441\u043B\u0435\u0434\u0443\u044E\u0449\u0435\u043C \u0438\u0437\u043C\u0435\u043D\u0435\u043D\u0438\u0438.")));
};
function readGamingModeRunningApp() {
    try {
        const running = typeof SteamUIStore !== "undefined" ? SteamUIStore?.MainRunningApp : undefined;
        if (running && running.appid) {
            return {
                appId: String(running.appid),
                appName: String(running.display_name || ""),
            };
        }
    }
    catch {
        // Ignore outside Steam Gaming Mode
    }
    return { appId: "", appName: "" };
}
const Content = () => {
    const [st, setSt] = SP_REACT.useState(null);
    const [tab, setTab] = SP_REACT.useState("work");
    const [captureMsg, setCaptureMsg] = SP_REACT.useState("");
    const [lsfgMsg, setLsfgMsg] = SP_REACT.useState("");
    const [resetMsg, setResetMsg] = SP_REACT.useState("");
    const [pendingProfileId, setPendingProfileId] = SP_REACT.useState("");
    const [install, setInstall] = SP_REACT.useState(null);
    SP_REACT.useEffect(() => {
        let alive = true;
        const poll = () => {
            const { appId, appName } = readGamingModeRunningApp();
            getState(appId, appName)
                .then((next) => {
                if (alive)
                    setSt(next);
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
    SP_REACT.useEffect(() => {
        let alive = true;
        let timer = 0;
        const fetchStatus = () => {
            getXrtInstallStatus()
                .then((s) => {
                if (alive)
                    setInstall(s);
            })
                .catch(console.error);
        };
        fetchStatus();
        if (install?.running) {
            timer = window.setInterval(fetchStatus, 1000);
        }
        return () => {
            alive = false;
            if (timer)
                window.clearInterval(timer);
        };
    }, [install?.running]);
    // Сброс pendingProfileId выводится из полей poll (таймеров нет — дизайн §3.4, §8.7):
    // фаза 1 — ответ ещё не пришёл (st.profile !== pendingProfileId);
    // фаза 2 — демон перезапускается (daemon_running === false);
    // иначе — готово, плашка исчезает.
    SP_REACT.useEffect(() => {
        if (!pendingProfileId || !st)
            return;
        if (st.profile !== pendingProfileId)
            return;
        if (!st.daemon_running)
            return;
        setPendingProfileId("");
    }, [pendingProfileId, st?.profile, st?.daemon_running]);
    if (!st) {
        return (window.SP_REACT.createElement(DFL.PanelSection, { title: "Linux Auto SR (720p \u2192 1080p)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null, "\u0427\u0442\u0435\u043D\u0438\u0435 \u0441\u0442\u0430\u0442\u0443\u0441\u0430 XDNA 2 NPU...")));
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
    const dutyModes = st.npu_duty_modes && st.npu_duty_modes.length ? st.npu_duty_modes : [...DUTY_ORDER];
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
    const tabs = [
        {
            id: "work",
            title: "Главная",
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0421\u0442\u0430\u0442\u0443\u0441 \u0432 \u0440\u0435\u0430\u043B\u044C\u043D\u043E\u043C \u0432\u0440\u0435\u043C\u0435\u043D\u0438" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement("div", { style: {
                                width: "100%",
                                boxSizing: "border-box",
                                padding: "8px 10px",
                                borderRadius: "6px",
                                background: "rgba(255,255,255,0.06)",
                                borderLeft: `4px solid ${statusPill.color}`,
                            } },
                            window.SP_REACT.createElement("div", { style: { fontWeight: 700, fontSize: "13px", color: statusPill.color } }, statusPill.badge),
                            window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.85, marginTop: "2px" } }, statusPill.detail)))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u041C\u0430\u0441\u0448\u0442\u0430\u0431\u0438\u0440\u043E\u0432\u0430\u043D\u0438\u0435" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0412\u043A\u043B\u044E\u0447\u0438\u0442\u044C", checked: st.enabled, onChange: (val) => {
                                setEnabled(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u0420\u0435\u0436\u0438\u043C \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u044F", description: PACING_MODE_LABELS[st.pacing_mode].description, value: PACING_ORDER.indexOf(st.pacing_mode), min: 0, max: PACING_ORDER.length - 1, step: 1, showValue: false, notchCount: 3, notchTicksVisible: true, notchLabels: PACING_ORDER.map((m, i) => ({ notchIndex: i, label: PACING_MODE_LABELS[m].label })), onChange: (val) => {
                                const mode = PACING_ORDER[Math.round(val)];
                                if (!mode || mode === st.pacing_mode)
                                    return;
                                setSt({ ...st, pacing_mode: mode });
                                setPacingMode(mode, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(PmodeErrorPlate, { st: st }),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement("div", { className: "autosr-npu-slider" },
                            window.SP_REACT.createElement(DFL.SliderField, { label: "\u041F\u0440\u043E\u0444\u0438\u043B\u044C \u043F\u0440\u043E\u0438\u0437\u0432\u043E\u0434\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0441\u0442\u0438 NPU", description: npuDesc, value: npuValue, min: 0, max: npuOrder.length - 1, step: 1, showValue: false, notchCount: npuOrder.length, notchTicksVisible: true, notchLabels: npuOrder.map((m, i) => ({ notchIndex: i, label: PMODE_NOTCH_LABELS[m] || m })), onChange: (val) => {
                                    const mode = npuOrder[Math.round(val)];
                                    if (!mode || mode === st.npu_pmode)
                                        return;
                                    setNpuPmode(mode, activeAppId).then(setSt).catch(console.error);
                                } }))),
                    st.npu_duty_mode !== undefined && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u041E\u0431\u0440\u0430\u0431\u043E\u0442\u043A\u0430 \u043A\u0430\u0434\u0440\u043E\u0432 NPU", description: dutyMeta ? `${dutyMeta.label}: ${dutyMeta.description}` : undefined, value: dutyValue, min: 0, max: dutyModes.length - 1, step: 1, showValue: false, notchCount: dutyModes.length, notchTicksVisible: true, notchLabels: dutyModes.map((m, i) => ({ notchIndex: i, label: DUTY_LABELS[m]?.label ?? m })), onChange: (val) => {
                                const mode = dutyModes[Math.round(val)];
                                if (!mode || mode === st.npu_duty_mode)
                                    return;
                                const prev = st.npu_duty_mode;
                                setSt({ ...st, npu_duty_mode: mode });
                                setNpuDutyMode(mode, activeAppId)
                                    .then(setSt)
                                    .catch(() => { setSt({ ...st, npu_duty_mode: prev }); console.error("set_npu_duty_mode failed"); });
                            } }))),
                    !st.xrt_smi.available && install?.running ? (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.85, marginBottom: "4px" } },
                                install.stage || "Установка…",
                                " \u2014 ",
                                install.progress,
                                "%")),
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement("div", { style: {
                                    width: "100%",
                                    height: "8px",
                                    borderRadius: "4px",
                                    background: "rgba(255,255,255,0.08)",
                                    overflow: "hidden",
                                } },
                                window.SP_REACT.createElement("div", { style: {
                                        width: `${Math.min(Math.max(install.progress, 0), 100)}%`,
                                        height: "100%",
                                        background: "#74c0fc",
                                        transition: "width 0.4s",
                                    } }))),
                        install.log_tail.length > 0 && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement("div", { style: {
                                    fontSize: "10px",
                                    opacity: 0.7,
                                    fontFamily: "monospace",
                                    whiteSpace: "pre-wrap",
                                    wordBreak: "break-all",
                                    maxHeight: "90px",
                                    overflow: "hidden",
                                } }, install.log_tail.slice(-4).join("\n")))))) : !st.xrt_smi.available ? (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.75, marginBottom: "6px" } }, "xrt-smi \u043D\u0435 \u043D\u0430\u0439\u0434\u0435\u043D\u0430 \u043D\u0430 \u0443\u0441\u0442\u0440\u043E\u0439\u0441\u0442\u0432\u0435. \u0412\u044B\u0431\u043E\u0440 \u0441\u043E\u0445\u0440\u0430\u043D\u044F\u0435\u0442\u0441\u044F \u0438 \u043F\u0440\u0438\u043C\u0435\u043D\u0438\u0442\u0441\u044F \u0430\u0432\u0442\u043E\u043C\u0430\u0442\u0438\u0447\u0435\u0441\u043A\u0438, \u043A\u043E\u0433\u0434\u0430 \u0443\u0442\u0438\u043B\u0438\u0442\u0430 \u0441\u0442\u0430\u043D\u0435\u0442 \u0434\u043E\u0441\u0442\u0443\u043F\u043D\u0430; \u0443\u0441\u0442\u0430\u043D\u043E\u0432\u043A\u0430 \u043E\u0434\u043D\u0438\u043C \u043D\u0430\u0436\u0430\u0442\u0438\u0435\u043C \u0437\u0430\u043F\u0443\u0441\u043A\u0430\u0435\u0442 \u0448\u0442\u0430\u0442\u043D\u044B\u0439 \u0438\u043D\u0441\u0442\u0430\u043B\u043B\u044F\u0442\u043E\u0440 \u043F\u0440\u043E\u0435\u043A\u0442\u0430: XRT 2.26 (xrt-smi) + Ryzen AI Runtime. \u0417\u0430\u0439\u043C\u0451\u0442 \u043D\u0435\u0441\u043A\u043E\u043B\u044C\u043A\u043E \u043C\u0438\u043D\u0443\u0442 (\u0437\u0430\u0432\u0438\u0441\u0438\u0442 \u043E\u0442 \u0441\u043A\u043E\u0440\u043E\u0441\u0442\u0438 \u0441\u0435\u0442\u0438).")),
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: install?.message || "Скачивание и установка XRT 2.26 из официального источника AMD", onClick: () => {
                                    installXrtSmi().then(setInstall).catch(console.error);
                                } }, "\u0423\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C xrt-smi \u0432 \u043E\u0434\u0438\u043D \u043A\u043B\u0438\u043A")))) : null,
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u0418\u043D\u0442\u0435\u043D\u0441\u0438\u0432\u043D\u043E\u0441\u0442\u044C AI-\u0434\u0435\u0442\u0430\u043B\u0438\u0437\u0430\u0446\u0438\u0438", description: "\u0418\u043D\u0442\u0435\u043D\u0441\u0438\u0432\u043D\u043E\u0441\u0442\u044C \u043D\u0435\u0439\u0440\u043E\u0441\u0435\u0442\u0435\u0432\u043E\u0439 \u043E\u0431\u0440\u0430\u0431\u043E\u0442\u043A\u0438. 0 = Catmull-Rom, 1 = \u043F\u043E-\u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E", value: st.res_gain, min: 0.0, max: 1.5, step: 0.05, showValue: true, onChange: (val) => {
                                setSt({ ...st, res_gain: val });
                                setResGain(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u0420\u0435\u0437\u043A\u043E\u0441\u0442\u044C \u0438\u0437\u043E\u0431\u0440\u0430\u0436\u0435\u043D\u0438\u044F", description: "\u0414\u043E\u043F\u043E\u043B\u043D\u0438\u0442\u0435\u043B\u044C\u043D\u0430\u044F \u0440\u0435\u0437\u043A\u043E\u0441\u0442\u044C \u043A\u043E\u043D\u0442\u0443\u0440\u043E\u0432 \u043F\u043E\u0441\u043B\u0435 \u0430\u043F\u0441\u043A\u0435\u0439\u043B\u0430: \u0443\u0431\u0438\u0440\u0430\u0435\u0442 \u00AB\u043C\u044B\u043B\u044C\u043D\u0443\u044E\u00BB \u043A\u0430\u0440\u0442\u0438\u043D\u043A\u0443 (\u043D\u0430\u043F\u0440\u0438\u043C\u0435\u0440, \u0438\u0437-\u0437\u0430 \u0441\u0433\u043B\u0430\u0436\u0438\u0432\u0430\u043D\u0438\u044F TAA). 0 \u2014 \u0431\u0435\u0437 \u0440\u0435\u0437\u043A\u043E\u0441\u0442\u0438; 0.15 \u2014 \u0440\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0443\u0435\u043C\u043E\u0435 \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u0435", value: st.sharpness, min: 0.0, max: 1.0, step: 0.05, showValue: true, onChange: (val) => {
                                setSt({ ...st, sharpness: val });
                                setSharpness(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: "\u041E\u0432\u0435\u0440\u043B\u0435\u0439 \u043F\u0440\u043E\u0438\u0437\u0432\u043E\u0434\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0441\u0442\u0438", description: "\u041F\u043E\u043A\u0430\u0437\u044B\u0432\u0430\u0435\u0442 \u0441\u0442\u0430\u0442\u0443\u0441 ACTIVE/BYPASS, \u0447\u0430\u0441\u0442\u043E\u0442\u0443 \u043A\u0430\u0434\u0440\u043E\u0432 \u0438 \u0432\u0440\u0435\u043C\u044F \u043E\u0431\u0440\u0430\u0431\u043E\u0442\u043A\u0438 \u043D\u0430 NPU; \u043F\u043E\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u0431\u0430\u043D\u043D\u0435\u0440\u0430 \u043D\u0430\u0441\u0442\u0440\u0430\u0438\u0432\u0430\u0435\u0442\u0441\u044F \u043D\u0430 \u0432\u043A\u043B\u0430\u0434\u043A\u0435 \u00AB\u0414\u043E\u043F\u043E\u043B\u043D\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u00BB", checked: st.show_overlay, onChange: (val) => {
                                setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
                            } }))))),
        },
        {
            id: "model",
            title: "Модель",
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u041C\u043E\u0434\u0435\u043B\u0438" },
                    st.model_file_missing && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(WarnPlate, null, "\u26A0\uFE0F \u0424\u0430\u0439\u043B \u0432\u044B\u0431\u0440\u0430\u043D\u043D\u043E\u0439 \u043C\u043E\u0434\u0435\u043B\u0438 \u043E\u0442\u0441\u0443\u0442\u0441\u0442\u0432\u0443\u0435\u0442 \u043D\u0430 \u0434\u0438\u0441\u043A\u0435 \u2014 \u0434\u0435\u043C\u043E\u043D \u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0441\u044F \u0441 \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u043E\u0439 \u043C\u043E\u0434\u0435\u043B\u044C\u044E."))),
                    MODEL_TAB_ITEMS.map((m) => (window.SP_REACT.createElement(DFL.PanelSectionRow, { key: m.id },
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: m.description, onClick: () => {
                                setPendingProfileId(m.id);
                                setProfile(m.id, activeAppId).then(setSt).catch(console.error);
                            } }, st.profile === m.id
                            ? `● ${m.title} — активна`
                            : m.title)))),
                    pendingProfileId &&
                        (st.profile !== pendingProfileId ? (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(WarnPlate, null, "\u0421\u043E\u0445\u0440\u0430\u043D\u0435\u043D\u0438\u0435 \u0432\u044B\u0431\u043E\u0440\u0430 \u043C\u043E\u0434\u0435\u043B\u0438\u2026"))) : !st.daemon_running ? (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(WarnPlate, null, "\u041F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u043A \u0434\u0435\u043C\u043E\u043D\u0430 \u0441 \u043D\u043E\u0432\u043E\u0439 \u043C\u043E\u0434\u0435\u043B\u044C\u044E\u2026"))) : null)))),
        },
        {
            id: "advanced",
            title: "Дополнительно",
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0420\u0430\u0437\u043C\u0435\u0449\u0435\u043D\u0438\u0435 \u043E\u0432\u0435\u0440\u043B\u0435\u044F \u043F\u0440\u043E\u0438\u0437\u0432\u043E\u0434\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0441\u0442\u0438" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u0421\u043C\u0435\u0449\u0435\u043D\u0438\u0435 \u043F\u043E X", description: "\u041E\u0442\u0441\u0442\u0443\u043F \u0431\u0430\u043D\u043D\u0435\u0440\u0430 \u043E\u0442 \u043B\u0435\u0432\u043E\u0433\u043E \u043A\u0440\u0430\u044F \u043A\u0430\u0434\u0440\u0430, px", value: st.overlay_x, min: 0, max: 1920, step: 1, showValue: true, onChange: (val) => {
                                setSt({ ...st, overlay_x: val });
                                setOverlayOffset(val, st.overlay_y, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: "\u0421\u043C\u0435\u0449\u0435\u043D\u0438\u0435 \u043F\u043E Y", description: "\u041E\u0442\u0441\u0442\u0443\u043F \u0431\u0430\u043D\u043D\u0435\u0440\u0430 \u043E\u0442 \u0432\u0435\u0440\u0445\u043D\u0435\u0433\u043E \u043A\u0440\u0430\u044F \u043A\u0430\u0434\u0440\u0430, px", value: st.overlay_y, min: 0, max: 1200, step: 1, showValue: true, onChange: (val) => {
                                setSt({ ...st, overlay_y: val });
                                setOverlayOffset(st.overlay_x, val, activeAppId).then(setSt).catch(console.error);
                            } }))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0413\u043B\u043E\u0431\u0430\u043B\u044C\u043D\u044B\u0439 \u0440\u0435\u0436\u0438\u043C" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0413\u043B\u043E\u0431\u0430\u043B\u044C\u043D\u044B\u0439 \u0440\u0435\u0436\u0438\u043C \u0431\u0435\u0437 \u0430\u0440\u0433\u0443\u043C\u0435\u043D\u0442\u043E\u0432 \u0437\u0430\u043F\u0443\u0441\u043A\u0430", description: "\u041D\u0435 \u043D\u0443\u0436\u043D\u043E \u043F\u0440\u043E\u043F\u0438\u0441\u044B\u0432\u0430\u0442\u044C %command%! \u0412\u0441\u0435 720p-\u0438\u0433\u0440\u044B \u0430\u0432\u0442\u043E\u043C\u0430\u0442\u0438\u0447\u0435\u0441\u043A\u0438 \u043F\u043E\u043B\u0443\u0447\u0430\u044E\u0442 \u0441\u0443\u043F\u0435\u0440-\u0440\u0430\u0437\u0440\u0435\u0448\u0435\u043D\u0438\u0435; \u0438\u043D\u0442\u0435\u0440\u0444\u0435\u0439\u0441 Steam \u0438 \u0444\u043E\u043D\u043E\u0432\u044B\u0435 \u043F\u0440\u043E\u0446\u0435\u0441\u0441\u044B \u0438\u0441\u043A\u043B\u044E\u0447\u0430\u044E\u0442\u0441\u044F", checked: st.global_inject, onChange: (val) => {
                                setGlobalInject(val).then(setSt).catch(console.error);
                            } })),
                    !st.global_inject && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.65, wordBreak: "break-all" } },
                            "\u0413\u043B\u043E\u0431\u0430\u043B\u044C\u043D\u0430\u044F \u0438\u043D\u044A\u0435\u043A\u0446\u0438\u044F \u0432\u044B\u043A\u043B\u044E\u0447\u0435\u043D\u0430. \u0414\u043B\u044F \u0440\u0443\u0447\u043D\u043E\u0439 \u0438\u043D\u044A\u0435\u043A\u0446\u0438\u0438 \u0434\u043E\u0431\u0430\u0432\u044C\u0442\u0435 \u0430\u0440\u0433\u0443\u043C\u0435\u043D\u0442 \u0437\u0430\u043F\u0443\u0441\u043A\u0430: ",
                            window.SP_REACT.createElement("code", null, st.launch_option))))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u041E\u0442\u043B\u0430\u0434\u043A\u0430 \u0438 \u0437\u0430\u0445\u0432\u0430\u0442 \u043A\u0430\u0434\u0440\u043E\u0432" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0412\u043A\u043B\u044E\u0447\u0438\u0442\u044C \u043E\u0442\u043B\u0430\u0434\u043E\u0447\u043D\u044B\u0439 \u0437\u0430\u0445\u0432\u0430\u0442 \u043A\u0430\u0434\u0440\u043E\u0432 \u0438 \u0442\u0435\u043B\u0435\u043C\u0435\u0442\u0440\u0438\u044E \u0432\u0440\u0435\u043C\u0435\u043D\u0438 \u043A\u0430\u0434\u0440\u0430", description: "\u041F\u043E\u0437\u0432\u043E\u043B\u044F\u0435\u0442 \u043F\u0440\u044F\u043C\u043E \u0432 \u0438\u0433\u0440\u0435 \u043E\u0434\u043D\u0438\u043C \u043D\u0430\u0436\u0430\u0442\u0438\u0435\u043C \u0441\u043E\u0445\u0440\u0430\u043D\u044F\u0442\u044C \u0434\u043B\u044F \u0441\u0440\u0430\u0432\u043D\u0435\u043D\u0438\u044F \u043E\u0440\u0438\u0433\u0438\u043D\u0430\u043B\u044C\u043D\u044B\u0439 \u043A\u0430\u0434\u0440 720p \u0438 \u043A\u0430\u0434\u0440 \u0441\u0443\u043F\u0435\u0440-\u0440\u0430\u0437\u0440\u0435\u0448\u0435\u043D\u0438\u044F 1080p, \u0430 \u0442\u0430\u043A\u0436\u0435 \u043E\u0442\u0441\u043B\u0435\u0436\u0438\u0432\u0430\u0442\u044C P99-\u0434\u0436\u0438\u0442\u0442\u0435\u0440", checked: st.debug_mode, onChange: (val) => {
                                setDebugMode(val).then(setSt).catch(console.error);
                            } })),
                    st.debug_mode && (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: captureMsg ||
                                    `Сохранённых пар кадров: ${st.capture_count} • Папка: ${st.capture_dir}`, onClick: () => {
                                    triggerFrameCapture()
                                        .then((res) => {
                                        setCaptureMsg(res.message);
                                        return refreshState();
                                    })
                                        .catch(console.error);
                                } }, "\u0421\u0434\u0435\u043B\u0430\u0442\u044C \u0441\u0440\u0430\u0432\u043D\u0438\u0442\u0435\u043B\u044C\u043D\u044B\u0439 \u0441\u043D\u0438\u043C\u043E\u043A 720p + 1080p")),
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.8, fontFamily: "monospace", wordBreak: "break-all" } },
                                "frame=",
                                tel.frame_idx ?? 0,
                                " npu=",
                                (tel.last_npu_ms ?? 0).toFixed(1),
                                "ms P99=",
                                (tel.p99_ms ?? 0).toFixed(1),
                                "ms (jitter ",
                                (tel.p99_jitter_ms ?? 0).toFixed(1),
                                "ms) ",
                                tel.mem_mode ?? "STANDBY"))))),
                (st.lsfg_conflict?.has_conflict || st.lsfg_present || st.lsfg_conflict?.can_restore || lsfgMsg) && (window.SP_REACT.createElement(DFL.PanelSection, { title: st.lsfg_conflict?.has_conflict ? "⚠️ Совместимость LSFG-VK Gamescope WSI" : "Совместимость с LSFG-VK" },
                    (st.lsfg_conflict?.has_conflict || lsfgMsg) && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement("div", { style: {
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
                            } }, lsfgMsg || st.lsfg_conflict?.message))),
                    st.lsfg_conflict?.has_conflict && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u0421\u0438\u043D\u0445\u0440\u043E\u043D\u043D\u043E \u043C\u0435\u043D\u044F\u0435\u0442 workarounds.json \u0438 ~/.lsfg (\u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0430 \u0441\u043E\u0445\u0440\u0430\u043D\u044F\u0435\u0442\u0441\u044F \u043F\u043E\u0441\u043B\u0435 \u043F\u0435\u0440\u0435\u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0438; \u0432\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0432 \u043B\u044E\u0431\u043E\u0439 \u043C\u043E\u043C\u0435\u043D\u0442)", onClick: () => {
                                fixLsfgGamescopeWsi()
                                    .then((res) => {
                                    setLsfgMsg(res.message);
                                    return refreshState();
                                })
                                    .catch(console.error);
                            } }, "\u0421\u043D\u044F\u0442\u044C \u043E\u0433\u0440\u0430\u043D\u0438\u0447\u0435\u043D\u0438\u0435 Gamescope WSI \u0434\u043B\u044F LSFG \u043E\u0434\u043D\u0438\u043C \u043D\u0430\u0436\u0430\u0442\u0438\u0435\u043C"))),
                    (st.lsfg_present || st.lsfg_conflict?.can_restore) && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: lsfgMsg || "Вернуть исходные настройки Decky LSFG-VK (восстановит workarounds.json и ENABLE_GAMESCOPE_WSI=0)", onClick: () => {
                                restoreLsfgGamescopeWsi()
                                    .then((res) => {
                                    setLsfgMsg(res.message);
                                    return refreshState();
                                })
                                    .catch(console.error);
                            } }, "\u0412\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C \u0438\u0441\u0445\u043E\u0434\u043D\u044B\u0435 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 Decky LSFG-VK"))))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0412\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0438 \u0441\u0431\u0440\u043E\u0441" },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: resetMsg || `Сбросить глобальные параметры, модель и режим NPU к значениям по умолчанию и удалить все индивидуальные настройки (настроено игр: ${st.per_game_count ?? 0})`, onClick: () => {
                                const { appId, appName } = readGamingModeRunningApp();
                                resetPluginDefaults(appId, appName)
                                    .then((next) => {
                                    setSt(next);
                                    setResetMsg("Настройки Linux Auto SR сброшены к значениям по умолчанию!");
                                })
                                    .catch(console.error);
                            } }, "\u0421\u0431\u0440\u043E\u0441\u0438\u0442\u044C \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 Auto SR \u043A \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u044F\u043C \u043F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E"))))),
        },
    ];
    return (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
        curApp && curApp.app_id && (window.SP_REACT.createElement(DFL.PanelSection, null,
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0418\u0441\u043F\u043E\u043B\u044C\u0437\u043E\u0432\u0430\u0442\u044C \u0438\u043D\u0434\u0438\u0432\u0438\u0434\u0443\u0430\u043B\u044C\u043D\u044B\u0435 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 \u0434\u043B\u044F \u044D\u0442\u043E\u0439 \u0438\u0433\u0440\u044B", description: `${curApp.app_name || `AppID ${curApp.app_id}`} • ${curApp.use_per_game ? "включены отдельные параметры для этой игры" : "используются глобальные настройки"}`, checked: curApp.use_per_game, onChange: (val) => {
                        setUsePerGame(curApp.app_id, curApp.app_name, val)
                            .then(setSt)
                            .catch(console.error);
                    } })))),
        window.SP_REACT.createElement("style", null, `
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
      `),
        window.SP_REACT.createElement("div", { className: "autosr-tabs-wrap", style: {
                // Явная высота (иначе Tabs схлопывается в QAM). При видимом тогле
                // per-game над вкладками вычитаем его высоту (~120px), чтобы тогл +
                // вкладки помещались в один экран без внешней прокрутки (08.12.2026).
                height: showPerGameToggle ? "calc(100vh - 240px)" : "calc(100vh - 120px)",
                position: "relative",
            } },
            window.SP_REACT.createElement(DFL.Tabs, { tabs: tabs, activeTab: tab, onShowTab: (t) => setTab(t) }))));
};
var index = definePlugin(() => {
    return {
        name: "Linux Auto SR",
        titleView: window.SP_REACT.createElement("div", { className: DFL.staticClasses.Title }, "Linux Auto SR (XDNA 2)"),
        content: window.SP_REACT.createElement(Content, null),
        icon: window.SP_REACT.createElement(FaMicrochip, null),
        onDismount() { },
    };
});

export { index as default };
//# sourceMappingURL=index.js.map
