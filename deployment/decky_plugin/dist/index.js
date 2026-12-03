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
            window.SP_REACT.createElement(DFL.PanelSectionRow, null, "\u6B63\u5728\u8BFB\u53D6 XDNA 2 NPU \u72B6\u6001...")));
    }
    const curApp = st.current_app;
    const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
    const isQualityActive = st.profile !== "perf";
    const scopeTag = activeAppId
        ? `当前作用范围：本游戏专属 (${curApp?.app_name || activeAppId})`
        : "当前作用范围：全局默认配置";
    const tel = st.telemetry;
    const statusPill = tel && tel.active && !tel.stale
        ? tel.upscaling_enabled
            ? {
                badge: "🟢 超分运行中 (ACTIVE)",
                color: "#2ee59d",
                detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • NPU ${(tel.last_npu_ms ?? 0).toFixed(1)} ms (${tel.mem_mode ?? "DMA-BUF"})`,
            }
            : {
                badge: "🟡 零功耗旁路 (0% NPU)",
                color: "#f5c542",
                detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • 真零 NPU 直通`,
            }
        : {
            badge: st.daemon_running
                ? (st.global_inject ? "⚪ 待机就绪 (免启动项已开启)" : "⚪ 待机就绪 (仅手动启动项)")
                : "⚪ 已关闭 (0% NPU)",
            color: "#a0a8b8",
            detail: st.daemon_running
                ? "游戏内分辨率设为 1280×720（窗口或独占全屏，支持 8-bit & UE5 10-bit SDR）自动接管"
                : "NPU 守护进程未运行（0% NPU 负载）",
        };
    const refreshState = () => {
        const { appId, appName } = readGamingModeRunningApp();
        return getState(appId, appName).then(setSt);
    };
    return (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
        (st.lsfg_conflict?.has_conflict || lsfgMsg) && (window.SP_REACT.createElement(DFL.PanelSection, { title: "\u26A0\uFE0F LSFG-VK Gamescope WSI \u517C\u5BB9\u6027" },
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
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u540C\u6B65\u4FEE\u6539 workarounds.json \u4E0E ~/.lsfg\uFF08\u91CD\u542F\u4E0D\u518D\u53CD\u5F39\uFF0C\u968F\u65F6\u53EF\u6062\u590D\uFF09", onClick: () => {
                        fixLsfgGamescopeWsi()
                            .then((res) => {
                            setLsfgMsg(res.message);
                            return refreshState();
                        })
                            .catch(console.error);
                    } }, "\u4E00\u952E\u89E3\u9664 LSFG \u7684 Gamescope WSI \u9650\u5236"))))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u5B9E\u65F6\u72B6\u6001 (Live Status)" },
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
        curApp && curApp.app_id && (window.SP_REACT.createElement(DFL.PanelSection, { title: "\u6309\u6E38\u620F\u72EC\u7ACB\u914D\u7F6E (Gaming Mode Per-Game)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: `使用按游戏独立配置`, description: `${curApp.app_name || `AppID ${curApp.app_id}`} • ${curApp.use_per_game ? "已启用本游戏专属参数" : "当前跟随全局默认"}`, checked: curApp.use_per_game, onChange: (val) => {
                        setUsePerGame(curApp.app_id, curApp.app_name, val)
                            .then(setSt)
                            .catch(console.error);
                    } })))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "XDNA 2 NPU \u8D85\u5206 (720p \u2192 1080p)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.78, color: activeAppId ? "#74c0fc" : "#b8c0cc" } }, scopeTag)),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u5F00\u542F Auto SR \u8D85\u5206 (XDNA 2 NPU)", description: st.enabled
                        ? `当前模型: ${st.active_model}`
                        : "已切入真零 NPU 旁路（0% NPU 占用，随时秒开恢复）", checked: st.enabled, onChange: (val) => {
                        setEnabled(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u514D\u542F\u52A8\u9879\u5168\u5C40\u751F\u6548 (Steam & Faugus)", description: "\u65E0\u9700\u586B\u4EFB\u4F55 %command%\uFF01\u6240\u6709 720p \u6E38\u620F\u81EA\u52A8\u8D85\u5206\uFF0C\u81EA\u52A8\u6392\u9664 Steam \u754C\u9762\u4E0E\u540E\u53F0\u8FDB\u7A0B", checked: st.global_inject, onChange: (val) => {
                        setGlobalInject(val).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u5DE6\u4E0A\u89D2\u6027\u80FD\u60AC\u6D6E\u7A97 (OSD)", description: "\u5728\u753B\u9762\u5DE6\u4E0A\u89D2\u663E\u793A ACTIVE/BYPASS \u72B6\u6001\u3001\u5E27\u7387\u4E0E NPU \u8017\u65F6", checked: st.show_overlay, onChange: (val) => {
                        setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.SliderField, { label: "AI \u7EC6\u8282\u91CD\u5EFA\u5F3A\u5EA6 (Neural Detail)", description: "XDNA 2 \u795E\u7ECF\u6B8B\u5DEE\u5F3A\u5EA6\uFF080.0 = \u7EAF Catmull-Rom\uFF0C1.0 = \u6807\u51C6\u9ED8\u8BA4\uFF09", value: st.res_gain, min: 0.0, max: 1.5, step: 0.05, showValue: true, onChange: (val) => {
                        setSt({ ...st, res_gain: val });
                        setResGain(val, activeAppId).then(setSt).catch(console.error);
                    } })),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.SliderField, { label: "\u6297\u632F\u94C3\u9510\u5316 (CAS Sharpness)", description: "\u9ED8\u8BA4 0.00\uFF08\u7EAF\u51C0 AI / \u7701 GPU\uFF09\uFF1BTAA \u504F\u7CCA 3A \u6E38\u620F\u5EFA\u8BAE\u8C03\u81F3 0.15", value: st.sharpness, min: 0.0, max: 1.0, step: 0.05, showValue: true, onChange: (val) => {
                        setSt({ ...st, sharpness: val });
                        setSharpness(val, activeAppId).then(setSt).catch(console.error);
                    } }))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "NPU \u6A21\u578B\u65B9\u6848 (M4 2^-9 \u7CBE\u51C6\u526A\u679D \u2022 \u652F\u6301\u5C40\u5185\u70ED\u5207\u6362)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "s2d_c64b2_m4 (96K C64B2 \u2022 2^-9 \u6B8B\u5DEE) \u2022 9.56ms F8 / 57.4% \u8D1F\u8F7D / 36.50 dB \u753B\u8D28\u6700\u4F18 (\u7A33 60FPS)", onClick: () => setProfile("quality", activeAppId).then(setSt).catch(console.error) }, isQualityActive ? "● Quality: s2d_c64b2_m4 — 当前启用" : "Quality: s2d_c64b2_m4 (默认旗舰 60FPS)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "s2d_c64b1_m4 (59K C64B1 \u2022 64.8MB \u6700\u4F4E\u5E26\u5BBD) \u2022 8.35ms F8 / 50.1% \u8D1F\u8F7D / 120Hz \u9AD8\u5237 & 25W \u7701\u7535", onClick: () => setProfile("perf", activeAppId).then(setSt).catch(console.error) }, st.profile === "perf" ? "● Perf: s2d_c64b1_m4 — 当前启用" : "Perf: s2d_c64b1_m4 (8.35ms F8 / 120Hz)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.75 } },
                    "\u529F\u8017\u7B56\u7565: ",
                    st.npu_power_policy))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u5F02\u6B65\u5E27\u5BF9\u9F50\u6A21\u5F0F (Async Pacing)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u65B0\u69FD\u4F4D\u5230\u8FBE\u65F6\u8D70 1 \u5E27\u4E25\u683C\u5BF9\u9F50\uFF1B\u590D\u7528\u69FD\u4F4D\u5F53\u5E27\u7ACB\u5373\u5207 u_cur_lr \u8FD0\u52A8\u63A9\u7801\u6B8B\u5DEE\u5BF9\u9F50\uFF0C\u6D88\u9664 [1,1,2] \u5361\u987F\uFF08\u9ED8\u8BA4\u63A8\u8350\uFF09", onClick: () => setPacingMode("auto", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "auto" ? "● Auto 智能双模 (推荐)" : "Auto 智能双模")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u65B0\u69FD\u4F4D\u4E25\u683C 1 \u5E27\u540C\u6E90\u5BF9\u9F50\uFF0C\u590D\u7528\u69FD\u4F4D\u5F53\u5E27\u5373\u65F6\u5207\u6362\u6700\u65B0 u_cur_lr + \u8FD0\u52A8\u63A9\u7801\u5BF9\u9F50\uFF08\u753B\u8D28\u4F18\u5148\u4E14\u65E0\u5361\u987F\uFF09", onClick: () => setPacingMode("coherent_1f", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "coherent_1f" ? "● 1帧严格对齐 (画质优先)" : "1帧严格对齐 (画质优先)")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: "\u96F6\u989D\u5916\u5E27\u5EF6\u8FDF + \u6A21\u7CCA\u4EAE\u5EA6\u8FD0\u52A8\u63A9\u7801\uFF08\u7ADE\u6280 FPS \u4E13\u7528\uFF09", onClick: () => setPacingMode("zero_lag", activeAppId).then(setSt).catch(console.error) }, st.pacing_mode === "zero_lag" ? "● 零延迟运动掩码 (竞技)" : "零延迟运动掩码 (竞技)"))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u8C03\u8BD5\u4E0E\u6293\u56FE (Debug Mode)" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: "\u5F00\u542F\u8C03\u8BD5\u6293\u56FE\u4E0E\u5E27\u65F6\u95F4\u9065\u6D4B", description: "\u652F\u6301\u5C40\u5185\u4E00\u952E\u6293\u62CD 720p \u539F\u56FE + 1080p \u8D85\u5206\u56FE\u5BF9\u6BD4\u5E76\u67E5\u770B P99 \u6296\u52A8", checked: st.debug_mode, onChange: (val) => {
                        setDebugMode(val).then(setSt).catch(console.error);
                    } })),
            st.debug_mode && (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                    window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: captureMsg ||
                            `已保存帧对: ${st.capture_count} • 目录: ${st.capture_dir}`, onClick: () => {
                            triggerFrameCapture()
                                .then((res) => {
                                setCaptureMsg(res.message);
                                return refreshState();
                            })
                                .catch(console.error);
                        } }, "\u6293\u62CD\u5F53\u524D 720p + 1080p \u5BF9\u6BD4\u5E27\u5BF9")),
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
        window.SP_REACT.createElement(DFL.PanelSection, { title: "\u6062\u590D\u4E0E\u91CD\u7F6E (Restore & Reset)" },
            (st.lsfg_present || st.lsfg_conflict?.can_restore) && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: lsfgMsg || "切回 Decky LSFG-VK 原始设置（还原 workarounds.json 与 ENABLE_GAMESCOPE_WSI=0）", onClick: () => {
                        restoreLsfgGamescopeWsi()
                            .then((res) => {
                            setLsfgMsg(res.message);
                            return refreshState();
                        })
                            .catch(console.error);
                    } }, "\u6062\u590D Decky LSFG-VK \u539F\u59CB\u8BBE\u7F6E"))),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: resetMsg || `重置全局参数并清空所有按游戏独立配置（当前已保存 ${st.per_game_count ?? 0} 个游戏）`, onClick: () => {
                        const { appId, appName } = readGamingModeRunningApp();
                        resetPluginDefaults(appId, appName)
                            .then((next) => {
                            setSt(next);
                            setResetMsg("已恢复 Linux Auto SR 默认设置！");
                        })
                            .catch(console.error);
                    } }, "\u6062\u590D Auto SR \u9ED8\u8BA4\u8BBE\u7F6E"))),
        window.SP_REACT.createElement(DFL.PanelSection, { title: "Faugus Flatpak \u6865\u63A5" },
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: faugusMsg || "刷新 Flatpak 版 Faugus Launcher 权限（插件启动时已自动配置）", onClick: () => {
                        configureFaugusFlatpak()
                            .then((res) => setFaugusMsg(res.ok ? `OK: ${res.message}` : res.message))
                            .catch(console.error);
                    } }, "\u5237\u65B0 Faugus Flatpak \u96F6\u62F7\u8D1D\u6865\u63A5")),
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.65, wordBreak: "break-all" } },
                    "\u5168\u5C40\u514D\u542F\u52A8\u9879\u5DF2\u542F\u7528\uFF1B\u82E5\u5173\u95ED\u5168\u5C40\u6A21\u5F0F\uFF0C\u53EF\u9009\u624B\u52A8\u542F\u52A8\u9879\uFF1A",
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
