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

// i18n-каркас плагина Linux Auto SR (контракт архитектора, 11.12.2026).
//
// Принципы:
// - EN-словарь — источник истины по составу ключей (`as const` → literal-типы);
//   `ru` объявлен как `Record<MsgKey, string>`, поэтому пропуск ключа в ru
//   ловится компилятором.
// - Локаль определяется ОДИН раз на загрузку модуля (без реактивности):
//   Steam Deck перезаходит в меню плагина при смене языка — повторный
//   resolve не нужен.
// - НЕ локализуется: бренд «Linux Auto SR» / «Linux Auto SR (XDNA 2)», имена
//   моделей Quality/Performance, проценты нотчей («100%/66%/50%»), launch_option,
//   техническая телеметрия (frame=/npu=/P99), AppID-префикс.
// - Числа в интерполяции форматтируются ВЫЗЫВАЮЩЕЙ СТОРОНОЙ до t()
//   (напр. toFixed); t() только подставляет {name} через String(v).
const en = {
    // Загрузка состояния
    "loading.status": "Reading XDNA 2 NPU status...",
    // Вкладки
    "tabs.home": "Home",
    "tabs.model": "Model",
    "tabs.advanced": "Advanced",
    // Заголовки секций
    "sections.status": "Real-time Status",
    "sections.upscaling": "Upscaling",
    "sections.models": "Models",
    "sections.overlay_placement": "Performance Overlay Placement",
    "sections.global_mode": "Global Mode",
    "sections.debug_capture": "Debug & Frame Capture",
    "sections.reset": "Restore & Reset",
    // Статус-пилюля (бейджи и детализация; строка телеметрии — инлайн без ключа)
    "status.badge_active": "🟢 Super-Resolution Active (ACTIVE)",
    "status.badge_bypass": "🟡 Zero-Consumption Bypass (0% NPU)",
    "status.badge_ready_global": "⚪ Ready (no launch option)",
    "status.badge_ready_launch": "⚪ Ready (launch option required)",
    "status.badge_off": "⚪ Off (0% NPU)",
    "status.detail_ready": "Automatic game capture at 1280×720 in windowed or exclusive fullscreen (8-bit and UE5 10-bit SDR)",
    "status.detail_off": "NPU daemon is not running (NPU load 0%)",
    "status.detail_bypass": "direct pass-through without NPU",
    // Тоглы
    "toggles.enable": "Enable",
    "toggles.overlay": "Performance Overlay",
    "toggles.overlay_desc": "Shows ACTIVE/BYPASS status, frame rate and NPU processing time; the banner position is configured on the Advanced tab",
    "toggles.global_inject": "Global Mode Without Launch Options",
    "toggles.global_inject_desc": "No need to write %command%! All 720p games automatically get super-resolution; the Steam UI and background processes are excluded",
    "toggles.debug_capture": "Enable debug frame capture and frame-time telemetry",
    "toggles.debug_capture_desc": "Lets you save the original 720p frame and the 1080p super-resolution frame side by side with a single press in-game, and track P99 jitter",
    // Слайдеры
    "sliders.pacing_mode": "Pacing Mode",
    "sliders.npu_frames": "NPU Frame Processing",
    "sliders.detail_strength": "AI Detail Strength",
    "sliders.detail_strength_desc": "Strength of the neural-network processing. 0 = Catmull-Rom, 1 = default",
    "sliders.sharpness": "Image Sharpness",
    "sliders.sharpness_desc": "Extra edge sharpening after upscaling: removes the smeared look (e.g. caused by TAA smoothing). 0 = no sharpening; 0.15 = recommended value",
    "sliders.offset_x": "X Offset",
    "sliders.offset_x_desc": "Banner offset from the left edge of the frame, px",
    "sliders.offset_y": "Y Offset",
    "sliders.offset_y_desc": "Banner offset from the top edge of the frame, px",
    // Режимы выравнивания (подписи нотчей + описания)
    "pacing.label_auto": "Auto",
    "pacing.desc_auto": "The mode is chosen automatically: when there are enough frames — precise one-pass alignment; when frames run short or the scene changes — an instant jump to the freshest frame with in-frame motion-based cleanup. Removes stutter on scene changes. Recommended.",
    "pacing.label_coherent": "Sync",
    "pacing.desc_coherent": "Picture quality first: every frame is aligned strictly in a single pass against the freshest source — the image stays coherent and stable. Load and latency are slightly higher than in Auto mode.",
    "pacing.label_mask": "Mask",
    "pacing.desc_mask": "Minimum latency first: the frame is shown immediately, without waiting for alignment; moving areas are cleaned up with a motion mask derived from blurred luminance. For competitive FPS, where latency matters more than image stability.",
    // Режимы доли кадров NPU (label — проценты, без ключей)
    "duty.desc_100": "All frames go through NPU upscaling. Maximum quality.",
    "duty.desc_66": "Every 3rd frame is skipped. Barely affects the quality of the visible image and slightly increases FPS.",
    "duty.desc_50": "Only half of the incoming frames are processed. Image quality drops and becomes less temporally stable, but upscaling costs are reduced.",
    // Вкладка «Модель»
    "model.desc_quality": "For 60 FPS",
    "model.desc_perf": "Above 60 FPS",
    "model.file_missing": "⚠️ The selected model file is missing from disk — the daemon will start with the backup model.",
    "model.active": "● {title} — active",
    "model.saving": "Saving model selection...",
    "model.restarting": "Restarting the daemon with the new model...",
    // Тогл per-game (над вкладками)
    "per_game.label": "Use custom settings for this game",
    "per_game.desc": "{app} • {state}",
    "per_game.desc_on": "custom settings are enabled for this game",
    "per_game.desc_off": "global settings are used",
    // Отладка и захват кадров
    "capture.saved": "Saved frame pairs: {count} • Folder: {dir}",
    "capture.shoot": "Take a comparison shot 720p + 1080p",
    // LSFG-VK
    "lsfg.title": "LSFG-VK Compatibility",
    "lsfg.title_conflict": "⚠️ LSFG-VK Gamescope WSI Compatibility",
    "lsfg.fix": "Remove the Gamescope WSI restriction for LSFG with one click",
    "lsfg.fix_desc": "Changes workarounds.json and ~/.lsfg together (the setting survives reboots; you can restore it at any time)",
    "lsfg.restore": "Restore the original Decky LSFG-VK settings",
    "lsfg.restore_desc": "Restore the original Decky LSFG-VK settings (restores workarounds.json and ENABLE_GAMESCOPE_WSI=0)",
    // Восстановление и сброс
    "reset.desc": "Reset global settings and the model to defaults and delete all per-game settings (games configured: {count})",
    "reset.done": "Linux Auto SR settings have been reset to defaults!",
    "reset.button": "Reset Auto SR settings to defaults",
    // Глобальный режим: подсказка про ручной запуск
    "global.inject_hint": "Global injection is off. To inject manually, add this launch option:",
};
const ru = {
    "loading.status": "Чтение статуса XDNA 2 NPU...",
    "tabs.home": "Главная",
    "tabs.model": "Модель",
    "tabs.advanced": "Дополнительно",
    "sections.status": "Статус в реальном времени",
    "sections.upscaling": "Масштабирование",
    "sections.models": "Модели",
    "sections.overlay_placement": "Размещение оверлея производительности",
    "sections.global_mode": "Глобальный режим",
    "sections.debug_capture": "Отладка и захват кадров",
    "sections.reset": "Восстановление и сброс",
    "status.badge_active": "🟢 Супер-разрешение активно (ACTIVE)",
    "status.badge_bypass": "🟡 Обход с нулевым потреблением (0% NPU)",
    "status.badge_ready_global": "⚪ Готов к работе (без аргументов запуска)",
    "status.badge_ready_launch": "⚪ Готов к работе (только с аргументом запуска)",
    "status.badge_off": "⚪ Выключено (0% NPU)",
    "status.detail_ready": "Автоматический захват игры при разрешении 1280×720 в окне или эксклюзивном полноэкранном режиме (8-bit и UE5 10-bit SDR)",
    "status.detail_off": "Демон NPU не запущен (нагрузка на NPU 0%)",
    "status.detail_bypass": "прямой проход без NPU",
    "toggles.enable": "Включить",
    "toggles.overlay": "Оверлей производительности",
    "toggles.overlay_desc": "Показывает статус ACTIVE/BYPASS, частоту кадров и время обработки на NPU; положение баннера настраивается на вкладке «Дополнительно»",
    "toggles.global_inject": "Глобальный режим без аргументов запуска",
    "toggles.global_inject_desc": "Не нужно прописывать %command%! Все 720p-игры автоматически получают супер-разрешение; интерфейс Steam и фоновые процессы исключаются",
    "toggles.debug_capture": "Включить отладочный захват кадров и телеметрию времени кадра",
    "toggles.debug_capture_desc": "Позволяет прямо в игре одним нажатием сохранять для сравнения оригинальный кадр 720p и кадр супер-разрешения 1080p, а также отслеживать P99-джиттер",
    "sliders.pacing_mode": "Режим выравнивания",
    "sliders.npu_frames": "Обработка кадров NPU",
    "sliders.detail_strength": "Интенсивность AI-детализации",
    "sliders.detail_strength_desc": "Интенсивность нейросетевой обработки. 0 = Catmull-Rom, 1 = по-умолчанию",
    "sliders.sharpness": "Резкость изображения",
    "sliders.sharpness_desc": "Дополнительная резкость контуров после апскейла: убирает «мыльную» картинку (например, из-за сглаживания TAA). 0 — без резкости; 0.15 — рекомендуемое значение",
    "sliders.offset_x": "Смещение по X",
    "sliders.offset_x_desc": "Отступ баннера от левого края кадра, px",
    "sliders.offset_y": "Смещение по Y",
    "sliders.offset_y_desc": "Отступ баннера от верхнего края кадра, px",
    "pacing.label_auto": "Авто",
    "pacing.desc_auto": "Режим выбирается сам по ситуации: когда кадров хватает — точное выравнивание за один проход; при нехватке кадров или смене сцены — мгновенный переход к самому свежему кадру с доводкой по движению внутри кадра. Убирает рывки при смене сцен. Рекомендуется.",
    "pacing.label_coherent": "Синхронизация",
    "pacing.desc_coherent": "Приоритет качества картинки: каждый кадр выравнивается строго за один проход по свежему источнику — картинка цельная и стабильная. Нагрузка и задержка чуть выше, чем в режиме «Авто».",
    "pacing.label_mask": "Маска",
    "pacing.desc_mask": "Приоритет минимальной задержки: кадр выводится сразу, не дожидаясь выравнивания; движущиеся участки доводятся маской движения по размытой яркости. Для соревновательных FPS, где задержка важнее стабильности картинки.",
    "duty.desc_100": "Все кадры подвергаются NPU-апскейлу. Максимальное качество.",
    "duty.desc_66": "Каждый 3-й кадр не обрабатывается. Практически не влияет на качество видимого изображения и слегка увеличивает FPS.",
    "duty.desc_50": "Из полученных кадров обрабатывается лишь половина. Качество изображения снизится и станет менее темпорально стабильным, но затраты на апскейл снизятся.",
    "model.desc_quality": "для 60 FPS",
    "model.desc_perf": "свыше 60 FPS",
    "model.file_missing": "⚠️ Файл выбранной модели отсутствует на диске — демон запустится с резервной моделью.",
    "model.active": "● {title} — активна",
    "model.saving": "Сохранение выбора модели…",
    "model.restarting": "Перезапуск демона с новой моделью…",
    "per_game.label": "Использовать индивидуальные настройки для этой игры",
    "per_game.desc": "{app} • {state}",
    "per_game.desc_on": "включены отдельные параметры для этой игры",
    "per_game.desc_off": "используются глобальные настройки",
    "capture.saved": "Сохранённых пар кадров: {count} • Папка: {dir}",
    "capture.shoot": "Сделать сравнительный снимок 720p + 1080p",
    "lsfg.title": "Совместимость с LSFG-VK",
    "lsfg.title_conflict": "⚠️ Совместимость LSFG-VK Gamescope WSI",
    "lsfg.fix": "Снять ограничение Gamescope WSI для LSFG одним нажатием",
    "lsfg.fix_desc": "Синхронно меняет workarounds.json и ~/.lsfg (настройка сохраняется после перезагрузки; восстановление в любой момент)",
    "lsfg.restore": "Восстановить исходные настройки Decky LSFG-VK",
    "lsfg.restore_desc": "Вернуть исходные настройки Decky LSFG-VK (восстановит workarounds.json и ENABLE_GAMESCOPE_WSI=0)",
    "reset.desc": "Сбросить глобальные параметры и модель к значениям по умолчанию и удалить все индивидуальные настройки (настроено игр: {count})",
    "reset.done": "Настройки Linux Auto SR сброшены к значениям по умолчанию!",
    "reset.button": "Сбросить настройки Auto SR к значениям по умолчанию",
    "global.inject_hint": "Глобальная инъекция выключена. Для ручной инъекции добавьте аргумент запуска:",
};
// Локаль резолвится один раз на модуль (см. заголовок файла).
const locale = resolveLocale();
// Первая непустая запись решает: тег, начинающийся с «ru», → "ru";
// любое другое непустое значение → "en" (стоп, дальше не идём).
function localeFromTag(tag) {
    if (typeof tag !== "string")
        return null;
    if (!tag.trim())
        return null;
    return /^\s*ru/i.test(tag) ? "ru" : "en";
}
function resolveLocale() {
    // 1. Steam/Decky: LocalizationManager.GetPreferredLocales() (typeof-гейт +
    //    try/catch: вне Gaming Mode менеджера может не быть).
    try {
        const wm = window;
        const lm = wm.LocalizationManager;
        if (lm && typeof lm.GetPreferredLocales === "function") {
            const preferred = lm.GetPreferredLocales();
            if (Array.isArray(preferred)) {
                for (const tag of preferred) {
                    const picked = localeFromTag(tag);
                    if (picked)
                        return picked;
                }
            }
        }
    }
    catch {
        // Менеджер недоступен — падаем на navigator.
    }
    // 2. CEF/браузер: первый предпочтительный язык (пустой languages[0] →
    //    navigator.language, localeFromTag вернёт null для пустых тегов).
    const picked = localeFromTag(navigator.languages?.[0]) ?? localeFromTag(navigator.language);
    if (picked)
        return picked;
    // 3. Fallback.
    return "en";
}
// Перевод строки по ключу. vars подставляются как {name} → String(v);
// числа вызывающая сторона форматтирует заранее (напр. toFixed).
// Замена — split/join: эквивалент replaceAll, но доступен при lib ES2020
// (target проекта; tsconfig вне зоны i18n-задачи).
function t(key, vars) {
    const template = (locale === "ru" ? ru[key] : en[key]) ?? en[key] ?? key;
    if (!vars)
        return template;
    let result = template;
    for (const [name, value] of Object.entries(vars)) {
        result = result.split(`{${name}}`).join(String(value));
    }
    return result;
}
// Приведение сообщения бэкенда к строке:
// - null/undefined → "" (секция не рендерится);
// - строка → как есть (старый бэкенд, пустые строки);
// - объект с ru И en (обе — строки) → вариант текущей локали
//   (в en-локали пустой en → ru); форма без обоих полей-строк → "";
// - любая иная форма → "" (graceful).
function textOf(value) {
    if (value == null)
        return "";
    if (typeof value === "string")
        return value;
    if (typeof value === "object" && typeof value.ru === "string" && typeof value.en === "string") {
        return locale === "ru" ? value.ru : value.en || value.ru;
    }
    return "";
}

const getState = callable("get_state");
const setUsePerGame = callable("set_use_per_game");
const setEnabled = callable("set_enabled");
const setGlobalInject = callable("set_global_inject");
const setProfile = callable("set_profile");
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
// Две модели плагина. Упрощённые подписи (10.12.2026): внутренние имена файлов моделей
// и тех.характеристики в UI не показываются — только название профиля и диапазон FPS.
const MODEL_TAB_ITEMS = [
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
const PACING_ORDER = ["auto", "coherent_1f", "zero_lag"];
const PACING_MODE_KEYS = {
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
const pacingLabel = (mode) => t(PACING_MODE_KEYS[mode].label);
const pacingDescription = (mode) => t(PACING_MODE_KEYS[mode].description);
// Режимы доли кадров, апскеляемых NPU (ключ бэкенда npu_duty_mode: "100" / "66" / "50",
// порядок списка задаёт бэкенд через st.npu_duty_modes). Ключи — проценты кадров,
// идущих через NPU. Подписи — Plain language: что происходит с картинкой, без
// терминологии демона. Проценты (label) НЕ локализуемы; описания — в i18n.
const DUTY_ORDER = ["100", "66", "50"];
const DUTY_LABELS = {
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
    // Сообщение LSFG хранится СЫРЫМ значением бэкенда (строка или LocalizedText)
    // и рендерится через textOf().
    const [lsfgMsg, setLsfgMsg] = SP_REACT.useState("");
    const [resetMsg, setResetMsg] = SP_REACT.useState("");
    const [pendingProfileId, setPendingProfileId] = SP_REACT.useState("");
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
            window.SP_REACT.createElement(DFL.PanelSectionRow, null, t("loading.status"))));
    }
    const curApp = st.current_app;
    const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
    // Тогл per-game показывается только при запущенной игре; над вкладками, поэтому
    // его высота вычитается из обёртки Tabs (см. autosr-tabs-wrap ниже).
    const showPerGameToggle = Boolean(curApp && curApp.app_id);
    // Режимы доли кадров NPU для слайдера (порядок задаёт бэкенд через st.npu_duty_modes);
    // гейт «старый бэкенд»: без npu_duty_mode в стейте слайдер не рисуется.
    const dutyModes = st.npu_duty_modes && st.npu_duty_modes.length ? st.npu_duty_modes : [...DUTY_ORDER];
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
    const tabs = [
        {
            id: "work",
            title: t("tabs.home"),
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.status") },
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
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.upscaling") },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: t("toggles.enable"), checked: st.enabled, onChange: (val) => {
                                setEnabled(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.pacing_mode"), description: pacingDescription(st.pacing_mode), value: PACING_ORDER.indexOf(st.pacing_mode), min: 0, max: PACING_ORDER.length - 1, step: 1, showValue: false, notchCount: 3, notchTicksVisible: true, notchLabels: PACING_ORDER.map((m, i) => ({ notchIndex: i, label: pacingLabel(m) })), onChange: (val) => {
                                const mode = PACING_ORDER[Math.round(val)];
                                if (!mode || mode === st.pacing_mode)
                                    return;
                                setSt({ ...st, pacing_mode: mode });
                                setPacingMode(mode, activeAppId).then(setSt).catch(console.error);
                            } })),
                    st.npu_duty_mode !== undefined && !dutyLocked && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.npu_frames"), description: dutyMeta ? `${dutyMeta.label}: ${t(dutyMeta.descriptionKey)}` : undefined, value: dutyValue, min: 0, max: dutyModes.length - 1, step: 1, showValue: false, notchCount: dutyModes.length, notchTicksVisible: true, notchLabels: dutyModes.map((m, i) => ({ notchIndex: i, label: DUTY_LABELS[m]?.label ?? m })), onChange: (val) => {
                                const mode = dutyModes[Math.round(val)];
                                if (!mode || mode === st.npu_duty_mode)
                                    return;
                                const prev = st.npu_duty_mode;
                                setSt({ ...st, npu_duty_mode: mode });
                                setNpuDutyMode(mode, activeAppId)
                                    .then(setSt)
                                    .catch(() => { setSt({ ...st, npu_duty_mode: prev }); console.error("set_npu_duty_mode failed"); });
                            } }))),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.detail_strength"), description: t("sliders.detail_strength_desc"), value: st.res_gain, min: 0.0, max: 1.5, step: 0.05, showValue: true, onChange: (val) => {
                                setSt({ ...st, res_gain: val });
                                setResGain(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.sharpness"), description: t("sliders.sharpness_desc"), value: st.sharpness, min: 0.0, max: 1.0, step: 0.05, showValue: true, onChange: (val) => {
                                setSt({ ...st, sharpness: val });
                                setSharpness(val, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: t("toggles.overlay"), description: t("toggles.overlay_desc"), checked: st.show_overlay, onChange: (val) => {
                                setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
                            } }))))),
        },
        {
            id: "model",
            title: t("tabs.model"),
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.models") },
                    st.model_file_missing && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(WarnPlate, null, t("model.file_missing")))),
                    MODEL_TAB_ITEMS.map((m) => (window.SP_REACT.createElement(DFL.PanelSectionRow, { key: m.id },
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: t(m.descriptionKey), onClick: () => {
                                setPendingProfileId(m.id);
                                setProfile(m.id, activeAppId).then(setSt).catch(console.error);
                            } }, st.profile === m.id
                            ? t("model.active", { title: m.title })
                            : m.title)))),
                    pendingProfileId &&
                        (st.profile !== pendingProfileId ? (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(WarnPlate, null, t("model.saving")))) : !st.daemon_running ? (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(WarnPlate, null, t("model.restarting")))) : null)))),
        },
        {
            id: "advanced",
            title: t("tabs.advanced"),
            content: (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.overlay_placement") },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.offset_x"), description: t("sliders.offset_x_desc"), value: st.overlay_x, min: 0, max: 1920, step: 1, showValue: true, onChange: (val) => {
                                setSt({ ...st, overlay_x: val });
                                setOverlayOffset(val, st.overlay_y, activeAppId).then(setSt).catch(console.error);
                            } })),
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.SliderField, { label: t("sliders.offset_y"), description: t("sliders.offset_y_desc"), value: st.overlay_y, min: 0, max: 1200, step: 1, showValue: true, onChange: (val) => {
                                setSt({ ...st, overlay_y: val });
                                setOverlayOffset(st.overlay_x, val, activeAppId).then(setSt).catch(console.error);
                            } }))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.global_mode") },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: t("toggles.global_inject"), description: t("toggles.global_inject_desc"), checked: st.global_inject, onChange: (val) => {
                                setGlobalInject(val).then(setSt).catch(console.error);
                            } })),
                    !st.global_inject && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement("div", { style: { fontSize: "11px", opacity: 0.65, wordBreak: "break-all" } },
                            t("global.inject_hint"),
                            " ",
                            window.SP_REACT.createElement("code", null, st.launch_option))))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.debug_capture") },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ToggleField, { label: t("toggles.debug_capture"), description: t("toggles.debug_capture_desc"), checked: st.debug_mode, onChange: (val) => {
                                setDebugMode(val).then(setSt).catch(console.error);
                            } })),
                    st.debug_mode && (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
                        window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                            window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: captureMsg ||
                                    t("capture.saved", { count: st.capture_count, dir: st.capture_dir }), onClick: () => {
                                    triggerFrameCapture()
                                        .then((res) => {
                                        setCaptureMsg(res.message);
                                        return refreshState();
                                    })
                                        .catch(console.error);
                                } }, t("capture.shoot"))),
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
                (st.lsfg_conflict?.has_conflict || st.lsfg_present || st.lsfg_conflict?.can_restore || lsfgMsg) && (window.SP_REACT.createElement(DFL.PanelSection, { title: st.lsfg_conflict?.has_conflict ? t("lsfg.title_conflict") : t("lsfg.title") },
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
                            } }, textOf(lsfgMsg) || textOf(st.lsfg_conflict?.message)))),
                    st.lsfg_conflict?.has_conflict && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: t("lsfg.fix_desc"), onClick: () => {
                                fixLsfgGamescopeWsi()
                                    .then((res) => {
                                    setLsfgMsg(res.message);
                                    return refreshState();
                                })
                                    .catch(console.error);
                            } }, t("lsfg.fix")))),
                    (st.lsfg_present || st.lsfg_conflict?.can_restore) && (window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: textOf(lsfgMsg) || t("lsfg.restore_desc"), onClick: () => {
                                restoreLsfgGamescopeWsi()
                                    .then((res) => {
                                    setLsfgMsg(res.message);
                                    return refreshState();
                                })
                                    .catch(console.error);
                            } }, t("lsfg.restore")))))),
                window.SP_REACT.createElement(DFL.PanelSection, { title: t("sections.reset") },
                    window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                        window.SP_REACT.createElement(DFL.ButtonItem, { layout: "below", description: resetMsg || t("reset.desc", { count: st.per_game_count ?? 0 }), onClick: () => {
                                const { appId, appName } = readGamingModeRunningApp();
                                resetPluginDefaults(appId, appName)
                                    .then((next) => {
                                    setSt(next);
                                    // Фронтенд-сообщение (не бэкенд): переводим через t().
                                    setResetMsg(t("reset.done"));
                                })
                                    .catch(console.error);
                            } }, t("reset.button")))))),
        },
    ];
    return (window.SP_REACT.createElement(window.SP_REACT.Fragment, null,
        curApp && curApp.app_id && (window.SP_REACT.createElement(DFL.PanelSection, null,
            window.SP_REACT.createElement(DFL.PanelSectionRow, null,
                window.SP_REACT.createElement(DFL.ToggleField, { label: t("per_game.label"), description: t("per_game.desc", {
                        app: curApp.app_name || `AppID ${curApp.app_id}`,
                        state: curApp.use_per_game ? t("per_game.desc_on") : t("per_game.desc_off"),
                    }), checked: curApp.use_per_game, onChange: (val) => {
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
