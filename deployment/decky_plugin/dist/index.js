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
const setPacingMode = callable("set_pacing_mode");
const setResGain = callable("set_res_gain");
const setSharpness = callable("set_sharpness");
const setShowOverlay = callable("set_show_overlay");
const setDebugMode = callable("set_debug_mode");
const triggerFrameCapture = callable("trigger_frame_capture");
const configureFaugusFlatpak = callable("configure_faugus_flatpak");
const fixLsfgGamescopeWsi = callable("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable("reset_plugin_defaults");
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
    const [faugusMsg, setFaugusMsg] = SP_REACT.useState("");
    const [captureMsg, setCaptureMsg] = SP_REACT.useState("");
    const [lsfgMsg, setLsfgMsg] = SP_REACT.useState("");
    const [resetMsg, setResetMsg] = SP_REACT.useState("");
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
    if (!st) {
        return (window.SP_REACT.createElement(DFL.PanelSection, { title: "Linux Auto SR (720p \u2192 1080p)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null, "\u0427\u0442\u0435\u043D\u0438\u0435 \u0441\u0442\u0430\u0442\u0443\u0441\u0430 XDNA 2 NPU...")));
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
    return (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
        (st.lsfg_conflict?.has_conflict || lsfgMsg) && (window.SP_REACT.createElement(DFL.PanelSection, { title: "\u26A0\uFE0F \u0421\u043E\u0432\u043C\u0435\u0441\u0442\u0438\u043C\u043E\u0441\u0442\u044C LSFG-VK Gamescope WSI" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: {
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
                    } }, lsfgMsg || st.lsfg_conflict?.message)),
            st.lsfg_conflict?.has_conflict && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u0421\u0438\u043D\u0445\u0440\u043E\u043D\u043D\u043E \u043C\u0435\u043D\u044F\u0435\u0442 workarounds.json \u0438 ~/.lsfg (\u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0430 \u0441\u043E\u0445\u0440\u0430\u043D\u044F\u0435\u0442\u0441\u044F \u043F\u043E\u0441\u043B\u0435 \u043F\u0435\u0440\u0435\u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0438; \u0432\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0432 \u043B\u044E\u0431\u043E\u0439 \u043C\u043E\u043C\u0435\u043D\u0442)", onClick: () => {
                        fixLsfgGamescopeWsi()
                            .then((res) => {
                            setLsfgMsg(res.message);
                            return refreshState();
                        })
                            .catch(console.error);
                    } }, "\u0421\u043D\u044F\u0442\u044C \u043E\u0433\u0440\u0430\u043D\u0438\u0447\u0435\u043D\u0438\u0435 Gamescope WSI \u0434\u043B\u044F LSFG \u043E\u0434\u043D\u0438\u043C \u043D\u0430\u0436\u0430\u0442\u0438\u0435\u043C"))))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0421\u0442\u0430\u0442\u0443\u0441 \u0432 \u0440\u0435\u0430\u043B\u044C\u043D\u043E\u043C \u0432\u0440\u0435\u043C\u0435\u043D\u0438" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: {
                        width: "100%",
                        padding: "8px 10px",
                        borderRadius: "6px",
                        background: "rgba(255,255,255,0.06)",
                        borderLeft: `4px solid ${statusPill.color}`,
                    } },
                    window.SP_REACT.createElement("div", { style: { fontWeight: 700, fontSize: "13px", color: statusPill.color } }, statusPill.badge),
                    window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.85, marginTop: "2px" } }, statusPill.detail)))),
        curApp && curApp.app_id && (window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0418\u043D\u0434\u0438\u0432\u0438\u0434\u0443\u0430\u043B\u044C\u043D\u044B\u0435 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 \u0434\u043B\u044F \u043A\u0430\u0436\u0434\u043E\u0439 \u0438\u0433\u0440\u044B" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: `Использовать индивидуальные настройки для этой игры`, description: `${curApp.app_name || `AppID ${curApp.app_id}`} • ${curApp.use_per_game ? "включены отдельные параметры для этой игры" : "используются глобальные настройки"}`, checked: curApp.use_per_game, onChange: (val) => {
                        setUsePerGame(curApp.app_id, curApp.app_name, val)
                            .then(setSt)
                            .catch(console.error);
                    } })))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0421\u0443\u043F\u0435\u0440-\u0440\u0430\u0437\u0440\u0435\u0448\u0435\u043D\u0438\u0435 \u043D\u0430 XDNA 2 NPU (720p \u2192 1080p)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.78, color: activeAppId ? "#74c0fc" : "#b8c0cc" } }, scopeTag)),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0412\u043A\u043B\u044E\u0447\u0438\u0442\u044C \u0441\u0443\u043F\u0435\u0440-\u0440\u0430\u0437\u0440\u0435\u0448\u0435\u043D\u0438\u0435 Auto SR (XDNA 2 NPU)", description: st.enabled
                        ? `Текущая модель: ${st.active_model}`
                        : "Включён обход NPU с нулевым потреблением (0% загрузки; можно вернуть в любой момент)", checked: st.enabled, onChange: (val) => {
                        setEnabled(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u0413\u043B\u043E\u0431\u0430\u043B\u044C\u043D\u044B\u0439 \u0440\u0435\u0436\u0438\u043C \u0431\u0435\u0437 \u0430\u0440\u0433\u0443\u043C\u0435\u043D\u0442\u043E\u0432 \u0437\u0430\u043F\u0443\u0441\u043A\u0430 (Steam \u0438 Faugus)", description: "\u041D\u0435 \u043D\u0443\u0436\u043D\u043E \u043F\u0440\u043E\u043F\u0438\u0441\u044B\u0432\u0430\u0442\u044C %command%! \u0412\u0441\u0435 720p-\u0438\u0433\u0440\u044B \u0430\u0432\u0442\u043E\u043C\u0430\u0442\u0438\u0447\u0435\u0441\u043A\u0438 \u043F\u043E\u043B\u0443\u0447\u0430\u044E\u0442 \u0441\u0443\u043F\u0435\u0440-\u0440\u0430\u0437\u0440\u0435\u0448\u0435\u043D\u0438\u0435; \u0438\u043D\u0442\u0435\u0440\u0444\u0435\u0439\u0441 Steam \u0438 \u0444\u043E\u043D\u043E\u0432\u044B\u0435 \u043F\u0440\u043E\u0446\u0435\u0441\u0441\u044B \u0438\u0441\u043A\u043B\u044E\u0447\u0430\u044E\u0442\u0441\u044F", checked: st.global_inject, onChange: (val) => {
                        setGlobalInject(val).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u041E\u0432\u0435\u0440\u043B\u0435\u0439 \u043F\u0440\u043E\u0438\u0437\u0432\u043E\u0434\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0441\u0442\u0438 \u0432 \u043B\u0435\u0432\u043E\u043C \u0432\u0435\u0440\u0445\u043D\u0435\u043C \u0443\u0433\u043B\u0443 (OSD)", description: "\u041F\u043E\u043A\u0430\u0437\u044B\u0432\u0430\u0435\u0442 \u0432 \u043B\u0435\u0432\u043E\u043C \u0432\u0435\u0440\u0445\u043D\u0435\u043C \u0443\u0433\u043B\u0443 \u0441\u0442\u0430\u0442\u0443\u0441 ACTIVE/BYPASS, \u0447\u0430\u0441\u0442\u043E\u0442\u0443 \u043A\u0430\u0434\u0440\u043E\u0432 \u0438 \u0432\u0440\u0435\u043C\u044F \u043E\u0431\u0440\u0430\u0431\u043E\u0442\u043A\u0438 \u043D\u0430 NPU", checked: st.show_overlay, onChange: (val) => {
                        setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.SliderField, { label: "\u0418\u043D\u0442\u0435\u043D\u0441\u0438\u0432\u043D\u043E\u0441\u0442\u044C AI-\u0434\u0435\u0442\u0430\u043B\u0438\u0437\u0430\u0446\u0438\u0438 (Neural Detail)", description: "\u0418\u043D\u0442\u0435\u043D\u0441\u0438\u0432\u043D\u043E\u0441\u0442\u044C \u043D\u0435\u0439\u0440\u043E\u0441\u0435\u0442\u0435\u0432\u043E\u0433\u043E \u043E\u0441\u0442\u0430\u0442\u043A\u0430 XDNA 2 (0.0 = \u0447\u0438\u0441\u0442\u044B\u0439 Catmull-Rom, 1.0 = \u0441\u0442\u0430\u043D\u0434\u0430\u0440\u0442 \u043F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E)", value: st.res_gain, min: 0.0, max: 1.5, step: 0.05, showValue: true, onChange: (val) => {
                        setSt({ ...st, res_gain: val });
                        setResGain(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.SliderField, { label: "\u0420\u0435\u0437\u043A\u043E\u0441\u0442\u044C \u043F\u0440\u043E\u0442\u0438\u0432 \u0437\u0432\u043E\u043D\u0430 (CAS Sharpness)", description: "\u041F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E 0.00 (\u0447\u0438\u0441\u0442\u044B\u0439 AI / \u044D\u043A\u043E\u043D\u043E\u043C\u0438\u044F GPU); \u0434\u043B\u044F AAA-\u0438\u0433\u0440 \u0441 \u043C\u044B\u043B\u044C\u043D\u043E\u0439 \u043A\u0430\u0440\u0442\u0438\u043D\u043A\u043E\u0439 \u0438\u0437-\u0437\u0430 TAA \u0440\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0443\u0435\u0442\u0441\u044F 0.15", value: st.sharpness, min: 0.0, max: 1.0, step: 0.05, showValue: true, onChange: (val) => {
                        setSt({ ...st, sharpness: val });
                        setSharpness(val, activeAppId).then(setSt).catch(console.error);
                    } }))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u041F\u0440\u043E\u0444\u0438\u043B\u0438 \u043C\u043E\u0434\u0435\u043B\u0435\u0439 NPU (M4, \u0442\u043E\u0447\u043D\u043E\u0435 \u0443\u0441\u0435\u0447\u0435\u043D\u0438\u0435 2^-9 \u2022 \u043F\u0435\u0440\u0435\u043A\u043B\u044E\u0447\u0435\u043D\u0438\u0435 \u043D\u0430 \u043B\u0435\u0442\u0443)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "s2d_c64b2_m4 (96K C64B2 \u2022 \u043E\u0441\u0442\u0430\u0442\u043E\u043A 2^-9) \u2022 9.56ms F8 / \u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0430 57.4% / 36.50 dB \u2014 \u043B\u0443\u0447\u0448\u0435\u0435 \u043A\u0430\u0447\u0435\u0441\u0442\u0432\u043E (\u0441\u0442\u0430\u0431\u0438\u043B\u044C\u043D\u044B\u0435 60FPS)", onClick: () => setProfile("quality", activeAppId).then(setSt).catch(console.error) }, isQualityActive ? "● Quality: s2d_c64b2_m4 — активна" : "Quality: s2d_c64b2_m4 (флагман по умолчанию, 60FPS)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "s2d_c64b1_m4 (59K C64B1 \u2022 \u043C\u0438\u043D\u0438\u043C\u0430\u043B\u044C\u043D\u0430\u044F \u043F\u0440\u043E\u043F\u0443\u0441\u043A\u043D\u0430\u044F \u0441\u043F\u043E\u0441\u043E\u0431\u043D\u043E\u0441\u0442\u044C 64.8MB) \u2022 8.35ms F8 / \u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0430 50.1% / 120Hz \u0438 25W-\u044D\u043D\u0435\u0440\u0433\u043E\u0441\u0431\u0435\u0440\u0435\u0436\u0435\u043D\u0438\u0435", onClick: () => setProfile("perf", activeAppId).then(setSt).catch(console.error) }, st.profile === "perf" ? "● Perf: s2d_c64b1_m4 — активна" : "Perf: s2d_c64b1_m4 (8.35ms F8 / 120Hz)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.75 } },
                    "\u041F\u043E\u043B\u0438\u0442\u0438\u043A\u0430 \u044D\u043D\u0435\u0440\u0433\u043E\u043F\u043E\u0442\u0440\u0435\u0431\u043B\u0435\u043D\u0438\u044F: ",
                    st.npu_power_policy))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0410\u0441\u0438\u043D\u0445\u0440\u043E\u043D\u043D\u043E\u0435 \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435 \u043A\u0430\u0434\u0440\u043E\u0432" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u0414\u043B\u044F \u043D\u043E\u0432\u044B\u0445 \u0441\u043B\u043E\u0442\u043E\u0432 \u2014 \u0441\u0442\u0440\u043E\u0433\u043E\u0435 \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435 \u0437\u0430 1 \u043A\u0430\u0434\u0440; \u0434\u043B\u044F \u043F\u0435\u0440\u0435\u0438\u0441\u043F\u043E\u043B\u044C\u0437\u0443\u0435\u043C\u044B\u0445 \u2014 \u043C\u0433\u043D\u043E\u0432\u0435\u043D\u043D\u044B\u0439 \u043F\u0435\u0440\u0435\u0445\u043E\u0434 \u043D\u0430 u_cur_lr \u0441 \u043E\u0441\u0442\u0430\u0442\u043E\u0447\u043D\u044B\u043C \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435\u043C \u043F\u043E \u043C\u0430\u0441\u043A\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F, \u0443\u0441\u0442\u0440\u0430\u043D\u044F\u0435\u0442 \u0440\u044B\u0432\u043A\u0438 [1,1,2] (\u0440\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0443\u0435\u0442\u0441\u044F \u043F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E)", onClick: () => setPacingMode("auto", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "auto" ? "● Auto: адаптивный режим (рекомендуется)" : "Auto: адаптивный режим")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u041D\u043E\u0432\u044B\u0435 \u0441\u043B\u043E\u0442\u044B \u2014 \u0441\u0442\u0440\u043E\u0433\u043E\u0435 \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435 \u0437\u0430 1 \u043A\u0430\u0434\u0440 \u0438\u0437 \u043E\u0434\u043D\u043E\u0433\u043E \u0438\u0441\u0442\u043E\u0447\u043D\u0438\u043A\u0430; \u043F\u0435\u0440\u0435\u0438\u0441\u043F\u043E\u043B\u044C\u0437\u0443\u0435\u043C\u044B\u0435 \u2014 \u043C\u0433\u043D\u043E\u0432\u0435\u043D\u043D\u043E\u0435 \u043F\u0435\u0440\u0435\u043A\u043B\u044E\u0447\u0435\u043D\u0438\u0435 \u043D\u0430 \u0441\u0432\u0435\u0436\u0438\u0439 u_cur_lr + \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435 \u043F\u043E \u043C\u0430\u0441\u043A\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F (\u043F\u0440\u0438\u043E\u0440\u0438\u0442\u0435\u0442 \u043A\u0430\u0447\u0435\u0441\u0442\u0432\u0430, \u0431\u0435\u0437 \u0440\u044B\u0432\u043A\u043E\u0432)", onClick: () => setPacingMode("coherent_1f", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "coherent_1f" ? "● Строгое выравнивание за 1 кадр (качество)" : "Строгое выравнивание за 1 кадр (качество)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u041D\u0443\u043B\u0435\u0432\u0430\u044F \u0434\u043E\u043F\u043E\u043B\u043D\u0438\u0442\u0435\u043B\u044C\u043D\u0430\u044F \u0437\u0430\u0434\u0435\u0440\u0436\u043A\u0430 \u043A\u0430\u0434\u0440\u043E\u0432 + \u043C\u0430\u0441\u043A\u0430 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F \u043F\u043E \u0440\u0430\u0437\u043C\u044B\u0442\u043E\u0439 \u044F\u0440\u043A\u043E\u0441\u0442\u0438 (\u0442\u043E\u043B\u044C\u043A\u043E \u0434\u043B\u044F \u0441\u043E\u0440\u0435\u0432\u043D\u043E\u0432\u0430\u0442\u0435\u043B\u044C\u043D\u044B\u0445 FPS)", onClick: () => setPacingMode("zero_lag", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "zero_lag" ? "● Маска движения с нулевой задержкой (соревновательный FPS)" : "Маска движения с нулевой задержкой (соревновательный FPS)"))),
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
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u0412\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0438 \u0441\u0431\u0440\u043E\u0441" },
            (st.lsfg_present || st.lsfg_conflict?.can_restore) && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: lsfgMsg || "Вернуть исходные настройки Decky LSFG-VK (восстановит workarounds.json и ENABLE_GAMESCOPE_WSI=0)", onClick: () => {
                        restoreLsfgGamescopeWsi()
                            .then((res) => {
                            setLsfgMsg(res.message);
                            return refreshState();
                        })
                            .catch(console.error);
                    } }, "\u0412\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C \u0438\u0441\u0445\u043E\u0434\u043D\u044B\u0435 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 Decky LSFG-VK"))),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: resetMsg || `Сбросить глобальные параметры и удалить все индивидуальные настройки (настроено игр: ${st.per_game_count ?? 0})`, onClick: () => {
                        const { appId, appName } = readGamingModeRunningApp();
                        resetPluginDefaults(appId, appName)
                            .then((next) => {
                            setSt(next);
                            setResetMsg("Настройки Linux Auto SR сброшены к значениям по умолчанию!");
                        })
                            .catch(console.error);
                    } }, "\u0421\u0431\u0440\u043E\u0441\u0438\u0442\u044C \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 Auto SR \u043A \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u044F\u043C \u043F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E"))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u041C\u043E\u0441\u0442 Faugus Flatpak" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: faugusMsg || "Обновить права Flatpak-версии Faugus Launcher (настраивается автоматически при запуске плагина)", onClick: () => {
                        configureFaugusFlatpak()
                            .then((res) => setFaugusMsg(res.ok ? `OK: ${res.message}` : res.message))
                            .catch(console.error);
                    } }, "\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C zero-copy \u043C\u043E\u0441\u0442 Faugus Flatpak")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.65, wordBreak: "break-all" } },
                    "\u0413\u043B\u043E\u0431\u0430\u043B\u044C\u043D\u044B\u0439 \u0440\u0435\u0436\u0438\u043C \u0431\u0435\u0437 \u0430\u0440\u0433\u0443\u043C\u0435\u043D\u0442\u043E\u0432 \u0437\u0430\u043F\u0443\u0441\u043A\u0430 \u0432\u043A\u043B\u044E\u0447\u0451\u043D; \u0435\u0441\u043B\u0438 \u0432\u044B\u043A\u043B\u044E\u0447\u0438\u0442\u0435 \u0435\u0433\u043E, \u043C\u043E\u0436\u043D\u043E \u0438\u0441\u043F\u043E\u043B\u044C\u0437\u043E\u0432\u0430\u0442\u044C \u0440\u0443\u0447\u043D\u043E\u0439 \u0430\u0440\u0433\u0443\u043C\u0435\u043D\u0442 \u0437\u0430\u043F\u0443\u0441\u043A\u0430: ",
                    window.SP_REACT.createElement("code", null, st.launch_option))))));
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
