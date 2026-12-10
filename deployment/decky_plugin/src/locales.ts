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

export type Locale = "ru" | "en";

// Локализуемый текст от бэкенда: сообщение может прийти и обычной строкой
// (старый бэкенд), и объектом с вариантами ru/en (новый бэкенд).
export interface LocalizedText {
  ru: string;
  en: string;
}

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
  "status.detail_ready":
    "Automatic game capture at 1280×720 in windowed or exclusive fullscreen (8-bit and UE5 10-bit SDR)",
  "status.detail_off": "NPU daemon is not running (NPU load 0%)",
  "status.detail_bypass": "direct pass-through without NPU",

  // Тоглы
  "toggles.enable": "Enable",
  "toggles.overlay": "Performance Overlay",
  "toggles.overlay_desc":
    "Shows ACTIVE/BYPASS status, frame rate and NPU processing time; the banner position is configured on the Advanced tab",
  "toggles.global_inject": "Global Mode Without Launch Options",
  "toggles.global_inject_desc":
    "No need to write %command%! All 720p games automatically get super-resolution; the Steam UI and background processes are excluded",
  "toggles.debug_capture": "Enable debug frame capture and frame-time telemetry",
  "toggles.debug_capture_desc":
    "Lets you save the original 720p frame and the 1080p super-resolution frame side by side with a single press in-game, and track P99 jitter",

  // Слайдеры
  "sliders.pacing_mode": "Pacing Mode",
  "sliders.npu_frames": "NPU Frame Processing",
  "sliders.detail_strength": "AI Detail Strength",
  "sliders.detail_strength_desc":
    "Strength of the neural-network processing. 0 = Catmull-Rom, 1 = default",
  "sliders.sharpness": "Image Sharpness",
  "sliders.sharpness_desc":
    "Extra edge sharpening after upscaling: removes the smeared look (e.g. caused by TAA smoothing). 0 = no sharpening; 0.15 = recommended value",
  "sliders.offset_x": "X Offset",
  "sliders.offset_x_desc": "Banner offset from the left edge of the frame, px",
  "sliders.offset_y": "Y Offset",
  "sliders.offset_y_desc": "Banner offset from the top edge of the frame, px",

  // Режимы выравнивания (подписи нотчей + описания)
  "pacing.label_auto": "Auto",
  "pacing.desc_auto":
    "The mode is chosen automatically: when there are enough frames — precise one-pass alignment; when frames run short or the scene changes — an instant jump to the freshest frame with in-frame motion-based cleanup. Removes stutter on scene changes. Recommended.",
  "pacing.label_coherent": "Sync",
  "pacing.desc_coherent":
    "Picture quality first: every frame is aligned strictly in a single pass against the freshest source — the image stays coherent and stable. Load and latency are slightly higher than in Auto mode.",
  "pacing.label_mask": "Mask",
  "pacing.desc_mask":
    "Minimum latency first: the frame is shown immediately, without waiting for alignment; moving areas are cleaned up with a motion mask derived from blurred luminance. For competitive FPS, where latency matters more than image stability.",

  // Режимы доли кадров NPU (label — проценты, без ключей)
  "duty.desc_100": "All frames go through NPU upscaling. Maximum quality.",
  "duty.desc_66":
    "Every 3rd frame is skipped. Barely affects the quality of the visible image and slightly increases FPS.",
  "duty.desc_50":
    "Only half of the incoming frames are processed. Image quality drops and becomes less temporally stable, but upscaling costs are reduced.",

  // Вкладка «Модель»
  "model.desc_quality": "For 60 FPS",
  "model.desc_perf": "Above 60 FPS",
  "model.file_missing":
    "⚠️ The selected model file is missing from disk — the daemon will start with the backup model.",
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
  "lsfg.fix_desc":
    "Changes workarounds.json and ~/.lsfg together (the setting survives reboots; you can restore it at any time)",
  "lsfg.restore": "Restore the original Decky LSFG-VK settings",
  "lsfg.restore_desc":
    "Restore the original Decky LSFG-VK settings (restores workarounds.json and ENABLE_GAMESCOPE_WSI=0)",

  // Восстановление и сброс
  "reset.desc":
    "Reset global settings and the model to defaults and delete all per-game settings (games configured: {count})",
  "reset.done": "Linux Auto SR settings have been reset to defaults!",
  "reset.button": "Reset Auto SR settings to defaults",

  // Глобальный режим: подсказка про ручной запуск
  "global.inject_hint":
    "Global injection is off. To inject manually, add this launch option:",
} as const;

export type MsgKey = keyof typeof en;

const ru: Record<MsgKey, string> = {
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
  "status.detail_ready":
    "Автоматический захват игры при разрешении 1280×720 в окне или эксклюзивном полноэкранном режиме (8-bit и UE5 10-bit SDR)",
  "status.detail_off": "Демон NPU не запущен (нагрузка на NPU 0%)",
  "status.detail_bypass": "прямой проход без NPU",

  "toggles.enable": "Включить",
  "toggles.overlay": "Оверлей производительности",
  "toggles.overlay_desc":
    "Показывает статус ACTIVE/BYPASS, частоту кадров и время обработки на NPU; положение баннера настраивается на вкладке «Дополнительно»",
  "toggles.global_inject": "Глобальный режим без аргументов запуска",
  "toggles.global_inject_desc":
    "Не нужно прописывать %command%! Все 720p-игры автоматически получают супер-разрешение; интерфейс Steam и фоновые процессы исключаются",
  "toggles.debug_capture":
    "Включить отладочный захват кадров и телеметрию времени кадра",
  "toggles.debug_capture_desc":
    "Позволяет прямо в игре одним нажатием сохранять для сравнения оригинальный кадр 720p и кадр супер-разрешения 1080p, а также отслеживать P99-джиттер",

  "sliders.pacing_mode": "Режим выравнивания",
  "sliders.npu_frames": "Обработка кадров NPU",
  "sliders.detail_strength": "Интенсивность AI-детализации",
  "sliders.detail_strength_desc":
    "Интенсивность нейросетевой обработки. 0 = Catmull-Rom, 1 = по-умолчанию",
  "sliders.sharpness": "Резкость изображения",
  "sliders.sharpness_desc":
    "Дополнительная резкость контуров после апскейла: убирает «мыльную» картинку (например, из-за сглаживания TAA). 0 — без резкости; 0.15 — рекомендуемое значение",
  "sliders.offset_x": "Смещение по X",
  "sliders.offset_x_desc": "Отступ баннера от левого края кадра, px",
  "sliders.offset_y": "Смещение по Y",
  "sliders.offset_y_desc": "Отступ баннера от верхнего края кадра, px",

  "pacing.label_auto": "Авто",
  "pacing.desc_auto":
    "Режим выбирается сам по ситуации: когда кадров хватает — точное выравнивание за один проход; при нехватке кадров или смене сцены — мгновенный переход к самому свежему кадру с доводкой по движению внутри кадра. Убирает рывки при смене сцен. Рекомендуется.",
  "pacing.label_coherent": "Синхронизация",
  "pacing.desc_coherent":
    "Приоритет качества картинки: каждый кадр выравнивается строго за один проход по свежему источнику — картинка цельная и стабильная. Нагрузка и задержка чуть выше, чем в режиме «Авто».",
  "pacing.label_mask": "Маска",
  "pacing.desc_mask":
    "Приоритет минимальной задержки: кадр выводится сразу, не дожидаясь выравнивания; движущиеся участки доводятся маской движения по размытой яркости. Для соревновательных FPS, где задержка важнее стабильности картинки.",

  "duty.desc_100": "Все кадры подвергаются NPU-апскейлу. Максимальное качество.",
  "duty.desc_66":
    "Каждый 3-й кадр не обрабатывается. Практически не влияет на качество видимого изображения и слегка увеличивает FPS.",
  "duty.desc_50":
    "Из полученных кадров обрабатывается лишь половина. Качество изображения снизится и станет менее темпорально стабильным, но затраты на апскейл снизятся.",

  "model.desc_quality": "для 60 FPS",
  "model.desc_perf": "свыше 60 FPS",
  "model.file_missing":
    "⚠️ Файл выбранной модели отсутствует на диске — демон запустится с резервной моделью.",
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
  "lsfg.fix_desc":
    "Синхронно меняет workarounds.json и ~/.lsfg (настройка сохраняется после перезагрузки; восстановление в любой момент)",
  "lsfg.restore": "Восстановить исходные настройки Decky LSFG-VK",
  "lsfg.restore_desc":
    "Вернуть исходные настройки Decky LSFG-VK (восстановит workarounds.json и ENABLE_GAMESCOPE_WSI=0)",

  "reset.desc":
    "Сбросить глобальные параметры и модель к значениям по умолчанию и удалить все индивидуальные настройки (настроено игр: {count})",
  "reset.done": "Настройки Linux Auto SR сброшены к значениям по умолчанию!",
  "reset.button": "Сбросить настройки Auto SR к значениям по умолчанию",

  "global.inject_hint":
    "Глобальная инъекция выключена. Для ручной инъекции добавьте аргумент запуска:",
};

// Локаль резолвится один раз на модуль (см. заголовок файла).
export const locale: Locale = resolveLocale();

// Первая непустая запись решает: тег, начинающийся с «ru», → "ru";
// любое другое непустое значение → "en" (стоп, дальше не идём).
function localeFromTag(tag: unknown): Locale | null {
  if (typeof tag !== "string") return null;
  if (!tag.trim()) return null;
  return /^\s*ru/i.test(tag) ? "ru" : "en";
}

function resolveLocale(): Locale {
  // 1. Steam/Decky: LocalizationManager.GetPreferredLocales() (typeof-гейт +
  //    try/catch: вне Gaming Mode менеджера может не быть).
  try {
    const wm = window as unknown as {
      LocalizationManager?: { GetPreferredLocales?: () => unknown };
    };
    const lm = wm.LocalizationManager;
    if (lm && typeof lm.GetPreferredLocales === "function") {
      const preferred = lm.GetPreferredLocales();
      if (Array.isArray(preferred)) {
        for (const tag of preferred) {
          const picked = localeFromTag(tag);
          if (picked) return picked;
        }
      }
    }
  } catch {
    // Менеджер недоступен — падаем на navigator.
  }
  // 2. CEF/браузер: первый предпочтительный язык (пустой languages[0] →
  //    navigator.language, localeFromTag вернёт null для пустых тегов).
  const picked = localeFromTag(navigator.languages?.[0]) ?? localeFromTag(navigator.language);
  if (picked) return picked;
  // 3. Fallback.
  return "en";
}

// Перевод строки по ключу. vars подставляются как {name} → String(v);
// числа вызывающая сторона форматтирует заранее (напр. toFixed).
// Замена — split/join: эквивалент replaceAll, но доступен при lib ES2020
// (target проекта; tsconfig вне зоны i18n-задачи).
export function t(key: MsgKey, vars?: Record<string, string | number>): string {
  const template = (locale === "ru" ? ru[key] : en[key]) ?? en[key] ?? key;
  if (!vars) return template;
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
export function textOf(value: string | LocalizedText | null | undefined): string {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "object" && typeof value.ru === "string" && typeof value.en === "string") {
    return locale === "ru" ? value.ru : value.en || value.ru;
  }
  return "";
}
