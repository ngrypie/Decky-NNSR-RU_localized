# RESEARCH: падение 10–15 FPS при включении NPU-апскейла (Decky-NNSR / Linux Auto SR)

> Дата: 10.12.2026. Стадия: аналитика (только чтение + внешний research).
> Устройство: ROG Xbox Ally X, Ryzen AI Z2 Extreme (Zen5+Zen5c, Radeon 890M, XDNA2 NPU 50 TOPS).
> Симптом: −10–15 FPS при включении апскейла; общее потребление не растёт (CPU +1–1.5 Вт); падение одинаково при TDP 13/25/35 Вт; GPU-оптимизации (direct composite, fold snapshot, compute-queue) дали ~0 по FPS.

---

## 1. Что нашлось внешне (со ссылками)

### 1.1 Windows Auto SR — та же проблема на том же чипе (Ryzen Z2 Extreme)

Пользовательское утверждение подтверждается: у Microsoft Auto SR (Windows, NPU-апскейл, тот же чип Z2 Extreme в ROG Xbox Ally X) падение FPS при включении задокументировано множеством независимых источников.

1. **Видеотест «Auto SR on ROG XBOX ALLY X Has a Big Problem» (май 2026)** — самый подробный разбор «под капотом» на том же чипе.
   https://www.youtube.com/watch?v=oDW0gzMhA2k
   Ключевые наблюдения (6 игр × 17 Вт и 35 Вт, замеры FPS/frame time/CPU clock/GPU clock/NPU usage/NPU power/SoC current/CPU wait):
   - Cyberpunk 2077 @ 17 Вт: включение Auto SR опускает FPS **ниже нативных 900p примерно на 15 FPS** и хуже FSR Quality на ~25 FPS; Auto SR оказался хуже даже нативных 1080p.
   - **CPU clock при включении Auto SR «почти застрял» на ~2200 МГц** (−300–400 МГц против других конфигураций), **GPU clock ~800 МГц** (−200–300 МГц) при 17 Вт.
   - При 35 Вт разрыв **не исчезает**: Cyberpunk — FSR Quality ~80 FPS, 900p без SR ~75, натив 1080p ~63, **Auto SR ~58** (разрыв ~20 FPS к лучшему); GPU clock Auto SR ~2200–2250 МГц против 2500–2700 МГц у остальных.
   - Forza Horizon 5: **−50% производительности** при включении Auto SR (оба TDP); GPU clock проседает до 1500–1800 МГц при 35 Вт против стабильных ~2650 МГц.
   - **NPU сам по себе потребления почти не добавляет**: ~0.5–1 Вт (clock 1150–1800 МГц, usage 80–100%).
   - **SoC current прыгает с ~2–3 А до 6 А (17 Вт) и до 10–14 А (35 Вт)** — в 3–6 раз; SoC power до ~13.5 Вт. Автор делает вывод: Auto SR грузит не только NPU, а всю SoC-фабрику вокруг него (движение кадров GPU→память→NPU→выходной тракт), и это отъедает headroom у CPU/GPU.
   - **CPU wait time** (время ожидания CPU): 0.5 мс в norm-конфигурациях → **спайки 3.5 мс (17 Вт) и среднее 6–8 мс (35 Вт, FH5)** при Auto SR.
   - FPS/watt падает: ~1.7 при Auto SR против ~2.1–2.5 у остальных (35 Вт).
   - Версии автора (явно помечены как гипотезы): общий power budget; задержки NPU в кадровом конвейере; особенности координации NPU↔остальной APU.

2. **PCWorld, hands-on (май 2026)** — https://www.pcworld.com/article/3130847/hands-on-windows-dlss-rival-isnt-ready-to-save-handheld-gaming.html
   - Borderlands 3 (35 Вт, docked): натив 1080p — 57 FPS, натив 720p — 68 FPS, **Auto SR 720p — 62 FPS** (−6 FPS против 720p native).
   - Shadow of the Tomb Raider: 1080p — 46, 720p — 68, **Auto SR — 58**.
   - Cyberpunk 2077: 1080p — 41, 720p — 63, **Auto SR — 54** (vs FSR2.1 50, FSR3 53).
   - Т.е. Auto SR стабильно отнимает ~6–14 FPS у 720p-native на том же чипе.

3. **Reddit r/ROGAlly — «Auto SR game megathread»** — https://www.reddit.com/r/ROGAlly/comments/1t0f86i/auto_sr_game_megathread/
   - u/critoprito: «It really does decrease the fps by at least 10 frames»; Cyberpunk: натив ~45 FPS, 900p даёт прирост, но «when i turn on auto sr … the fps goes down to 45 fps»; Apex Legends — «tanked the performance».
   - **Цифра «−10 FPS» практически дословно совпадает с нашим симптомом (−10–15 FPS).**

4. **Reddit r/XboxAlly — «AutoSR on ROG Ally — not worth it (so far)»** — https://www.reddit.com/r/XboxAlly/comments/1t0m1j6/autosr_on_rog_ally_not_worth_it_so_far/
   - The Outer Worlds 2, High: 720p native ~53 FPS, **720p+AutoSR ~39 FPS (−14 FPS)**, FSR3 ~45, XeSS ~43. Замечен «~60 FPS cap».

5. **Reddit r/XboxAlly — «AutoSR negative impact»** — https://www.reddit.com/r/XboxAlly/comments/1t15vli/autosr_negative_impact/
   - Lies of P, Frostpunk, Cyberpunk — у всех трёх Auto SR снизил FPS.

6. **Reddit r/AMDLaptops — «Why Auto SR underperforms on AMD based devices compared to ARM Snapdragon X Elite?»** — https://www.reddit.com/r/AMDLaptops/comments/1uc3l9a/
   - Трейд существует (deep-dive на Ryzen AI 7 350 / Radeon 860M / XDNA2), но **содержимое трéда извлечь не удалось** (Reddit блокирует fetch) — помечаю как «найден, детали не получены».

7. **Позиция Microsoft** —
   - Devblog (апр 2026): https://devblogs.microsoft.com/directx/autosrpreview/ — заявлено, что NPU-модель запускается «в параллели с GPU», даёт «entire extra frame of time», «essentially no frame time overhead … in exchange for a frame of latency». **Эмпирика (п.п. 1–5) это не подтверждает**: overhead есть и он виден в frame time/clocks.
   - Support: https://support.microsoft.com/en-us/windows/ai/ai-features/automatic-super-resolution — Quality mode «supports up to 75 FPS», Performance mode «up to 120 FPS» — т.е. **пропускная способность NPU-конвейера ограничена сверху** (косвенно: NPU throughput — реальное ограничение).
   - heise (ноя 2026): https://www.heise.de/en/news/Auto-SR-Microsoft-s-AI-upscaler-now-works-in-handheld-mode-on-Xbox-Ally-X-11520711.html — Microsoft сама признаёт, что «performance may not be optimal in handheld mode».
   - GametechPlanet (ноя 2026): https://gametechplanet.com/articles/xbox-ally-x-auto-sr-update-quality-vs-performance — «every time I turn Auto SR off I gain anywhere from 4 to 6 FPS … it draws power away from your GPU and CPU».
   - NoobFeed (ноя 2026): https://www.noobfeed.com/hardware/xbox-rog-ally-x-amd-auto-sr-update — Gears E-Day: native 720p ~40–43 FPS, Auto SR ~37–38 (−10%); вывод: «upscaling adds cost and impacts total system resources».

8. **Notebookcheck / ETA Prime** — https://www.notebookcheck.net/Auto-SR-NPU-image-upscaling-shines-on-ROG-Xbox-Ally-X-looks-set-to-supercharge-handheld-consoles-in-general.1288734.0.html
   - «Auto SR does have an FPS penalty»; интерпретация: NPU берёт энергию из TDP-бюджета → «reduced clock frequencies on both the iGPU and the CPU on the Ryzen Z2 Extreme operating at a 35 W TDP».

### 1.2Linux-аналоги (тот же класс задач: NPU-SR на Z2 Extreme/Strix Point)

9. **Decky-FrameGen-Hub (davnozdu)** — https://github.com/davnozdu/Decky-FrameGen-Hub
   - Decky-плагин для SteamOS/CachyOS handheld с «Ryzen AI NPU-SR» на Z2 Extreme/Strix Point (`AIE2P`), VitisAI/XRT — **та же связка, что у нас**.
   - Показательно, что они явно борются с теми же болями:/release notesmention «Zero-Stall Present (`present_npu_wait_ms ≈ 0.001 ms`)», «moved … worker threads off the main CPU core so they do not interrupt the game» (у проекта-родственника Vela), фиксы «micro-stutters during NPU waits», «FPS limit restoration on service shutdown», bilinear-fallback при недоступности NPU.
   - Их модели: ~6.4–8.8 мс на 720p→1080p — сопоставимо с нашим perf 8.35 мс.

10. **Vela (zrprod9-cmyk)** — https://github.com/zrprod9-cmyk/vela (Snapdragon/Hexagon NPU, но класс проблем тот же)
    - Release notes 0.19–0.20: «removed occasional micro-stutters during NPU waits», «moved background worker threads off the main CPU core so they do not interrupt the game», «cut memory traffic by over a third … lowering NPU frame times and improving FPS». Подтверждает: (i) NPU-wait/потоки-воркеры — известная проблема; (ii) memory traffic NPU заметен для FPS.

11. GitHub-issues оригинального репозитория **nobrainmonkey/Decky-NNSR** по падению FPS — **не найдено** (поиск issues не дал релевантных обсуждений; возможно, их нет или поиск не покрыт). Habr/VKB/Discord-пересказы по конкретно этому проекту — **не найдено**.

### 1.3 XDNA2 / NPU на Ryzen AI: память, латентность, overhead

12. **coryebert.com — «AMD XDNA2 NPU Backend» (llama.cpp на NPU Strix Point, фазы 9–11)** — https://coryebert.com/OllamaAMDNPU/xdna-npu/phase11.html и https://coryebert.com/OllamaAMDNPU/xdna-npu/research-survey.html
    - **«The NPU shares DRAM bandwidth with the CPU and iGPU — it has no dedicated memory channel»** — прямое подтверждение contention-модели за память (наша гипотеза (c) физически возможна).
    - Per-dispatch структура overhead (их matmul-задача): bo_a DMA 280 мкс (24%), bo_b sync 134 мкс (12%), kernel 733 мкс (63%), readback 5 мкс. Вывод: для их workload NPU compute-bound, но **DMA/sync-компоненты XRT-конвейера значимы (доля ~36%)**.
    - Single NPU dispatch overhead-bound **~0.3 мс** (независимо подтверждается в п.13).
    - XRT `runlist` не гарантирует hardware-параллелизм dispatch на XDNA2.
    - Оговорка: это LLM-workload (matmul), не SR-свёртка; цифры overhead-а — ориентир, не перенос 1:1.

13. **muchdevsuchcode — «Running real inference on the AMD Strix Halo NPU … zero-copy»** — https://muchdevsuchcode.github.io/halo/WRITEUP.html
    - Strix Halo (родственная архитектура, gfx1151/aie2p): NPU/CPU/iGPU делят unified LPDDR5X; zero-copy GPU↔NPU через shared host memory работает; DMABUF-export из amdxdna не импортируется ROCm.
    - «a single NPU dispatch is overhead-bound (~0.3 ms)»; C++-мост XRT: ~1 мс/dispatch — «XRT/HW latency, not Python».
    - Вывод автора: ценность NPU — параллелизм и power, а не пиковая производительность.

14. **Про power management NPU на Ryzen AI 300** — https://www.hwcooling.net/en/mobile-zen-5-is-here-ryzen-ai-300-strix-point-soc-detailed/
    - XDNA2: 32 tiles, 50–55 TOPS INT8, «2× power efficiency», возможность частичного suspend блоков. Прямых данных о механизме распределения power budget между NPU и GPU/CPU на уровне firmware — **не найдено** (AMD это не документирует публично; вывод из видеотеста п.1 — эмпирический, не спецификационный).

### 1.4 Почему потребление НЕ растёт, а FPS падает (вопрос 4 задачи)

Прямых публикаций «power management XDNA2 отъедает boost у GPU» на уровне документации AMD — **не найдено**. Эмпирическая картина собрана из п.1.1 (видеотест) и п.1.1.8 (notebookcheck):
- NPU сам потребляет ~0.5–1.8 Вт — этого мало, чтобы объяснить −10–15 FPS напрямую.
- Одновременно **SoC currentрастёт в 3–6 раз** (2–3 А → 6–14 А) и SoC power до ~7–13.5 Вт — т.е. нагрузка идёт на фабрику/interconnect/память вокруг NPU, а не на сам NPU.
- При фиксированном TDP (13/25/35 Вт — пользователь проверил все три, разрыв не меняется) **CPU/GPU clocks падают** — это и есть механизм «потребление не растёт, FPS падает»: бюджет перераспределяется, а суммарный потолок тот же.
- Т.е. наблюдение пользователя «потребление не меняется» НЕ опровергает power/clock-гипотезу, а подтверждает её: TDP — жёсткий потолок, внутри него происходит переливание в сторону SoC-фабрики/NPU за счёт частот CPU/GPU.

---

## 2. Ключевые цифры и факты

### Внешние (Windows Auto SR, чип Z2 Extreme)

| Факт | Значение | Источник |
|---|---|---|
| Потеря FPS при включении NPU-SR | −6…−15 FPS (типично −10) | п.1.1: 1,2,3,4,8 |
| NPU power | ~0.5–1.8 Вт, clock 1150–1800 МГц | видеотест (п.1.1) |
| SoC current | 2–3 А → 6 А (17 Вт), → 10–14 А (35 Вт) | видеотест |
| SoC power | до ~7–13.5 Вт при Auto SR | видеотест |
| CPU clock | −200–400 МГц (застревание ~2200 МГц при 17 Вт) | видеотест |
| GPU clock | −200–300 МГц (17 Вт); 2200 vs 2500–2700 МГц (35 Вт); в FH5 до 1500–1800 против 2650 | видеотест |
| Разрыв сохраняется при 35 Вт | да (~20 FPS в Cyberpunk) | видеотест |
| CPU wait | 0.5 мс → 3.5–8 мс | видеотест |
|FPS/watt | ~1.7 против 2.1–2.5 | видеотест |
| Microsoft: overhead «essentially none» | опровергнуто эмпирикой | devblog vs видеотест/Reddit |
| Лимиты пропускной способности NPU | Quality ≤75 FPS, Performance ≤120 FPS | support.microsoft.com |

### Локальные (наше устройство, из логов/телеметрии/кода/README/EXPERIMENTS)

| Факт | Значение | Источник |
|---|---|---|
| NPU round-trip под нагрузкой | avg 8.55 мс, p50 8.47, p95 9.68, p99 10.41 | лог демона (сессия 9277 кадров) |
| Telemetry последней сессии | fps 52.4, p50_ms 18.91, p95 21.65, p99 24.62, last_npu_ms 11.01 | run/telemetry.json |
| NPU round-trip / интервал кадра | 8.55 / 18.91 ≈ **45% кадрового бюджета** | расчёт |
| README (эталон, XAX F8 60Hz) | perf 8.35 мс (50.1%), quality 9.56 мс (57.4%); idle 3.77–4.71 мс | README.md:15–16, 81–82 |
| 120Hz VRR | perf 8.14 мс, 464/480 кадров в реальном времени | README.md:16 |
| GPU-работа слоя на кадре | pre 111–152 мкс + comp 473–625 мкс (+copy) ≈ **0.6–0.8 мс** | EXPERIMENTS.md:142–148 |
| Ожидаемый «честный» бюджет слоя | ~1 мс GPU + ~8.5 мс NPU (async) | расчёт |
| Фактический прирост интервала кадра | ~3–4 мс (18.91 против ожидаемых ~15–16 мс baseline) | расчёт из telemetry + симптома −10–15 FPS |
| Пин демона | **все** TID (main + ORT + XRT) на E-ядра Zen5c (индексы 3–15), «pinned 2 thread(s)» | autosr_dmabuf_daemon.cpp:171–258 |
| Воркер NPU в процессе gamescope | отдельный поток, блокирующий `send_all/recv_all` на каждый кадр (unix socket), не запинен | vk_layer_linux_autosr.cpp:1111–1138, 1160–1290 |
| Present НЕ блокируется на NPU того же кадра | async-конвейер: слот публикуется воркером в READY; при отсутствии ready — composite с `use_cur_only` | vk_layer_linux_autosr.cpp:2925–2954 |
| zero_lag | gate=1 всегда; composite исполняется каждый кадр | vk_layer_linux_autosr.cpp:2937–2938 |
| NPU занят почти на каждом кадре | npu_frames 9277/9286, motion_gated 9281/9286 | telemetry |
| CPU +1–1.5 Вт (MangoHud) | Consistent с воркером/IPC/XRT-опросом на CPU | наблюдение пользователя |

**Ключевое арифметическое наблюдение:** GPU-часть слоя ≈ 0.6–0.8 мс и уже оптимизирована до ~0.3–0.7 мс выигрыша (вчерашняя работа) — это НЕ объясняет −3–4 мс интервала кадра. Zначит, источник — вне Vulkan-очереди: CPU/планировщик/частоты/память/SoC-фабрика. Это согласуется с всей внешней картиной (п.1.1).

---

## 3. Гипотезы

Обозначения: H1–H7. «Исправимость» — можно ли программно (на нашей стороне: слой/демон/конфиг), с учётом того, что часть механизмов на стороне firmware/AMD.

| # | Гипотеза | Механизм | Как проверить на устройстве | Исправимость | Вероятность |
|---|---|---|---|---|---|
| **H1** | **Перераспределение power/clock при активной NPU-фабрике** | TDP — жёсткий потолок; активность NPU+DMA+SoC-фабрики (SoC current ×3–6 по внешним данным) заставляет power-manager сбрасывать boost CPU/GPU. Суммарное потребление не растёт (потолок тот же), FPS падает. Одинаковость при 13/25/35 Вт объясняется тем, что это не «дефицит бюджета», а поведение DPM/PP при активном NPU-трафике (внешний видеотест: разрыв сохраняется и при 35 Вт) | A/B с включённым/выключенным апскейлом, логировать **частоты**: MangoHud (`gpu_core_clock`, `cpu_avg_freq`, `cpu_power_gpu_power`) или `/sys/class/drm/card0/device/pp_dpm_sclk`, `pp_dpm_mclk`, `amdgpu_pp_dpm_counters`;采样 1 Гц в одной и той же сцене. Сравнить также `mem clk` (иногда память переключает P-state). На каждом TDP (13/25/35) | Частично: можно попробовать зафиксировать GPU-частоту (`/sys/class/drm/card0/device/power_dpm_force_performance_level` = manual + `pp_dpm_sclk`), поднять TDP-потолок (уже проверено — не помогает), проверить `amdgpu` параметры. Если подтвердится — это ограничение платформы, программно лечится только обходными путями (lock clocks) | **Высокая** (прямое совпадение с внешними данными на том же чипе) |
| **H2** | **CPU-конкуренция: воркер слоя + IPC + XRT-потоки против игровых потоков** | В процессе gamescope живёт NPU-воркер с блокирующим recv на каждый кадр (+1–1.5 Вт CPU по MangoHud); демон с ORT/XRT-потоками запинен на E-ядра 3–15; если планировщик садит на E-ядра/те же ядра потоки gamescope/DXVK/игры — получаем задержки и джиттер. Внешний аналог: «CPU wait» 0.5→3.5–8 мс у Windows Auto SR; проекты-аналоги явно выносят воркеры с игровых ядер | `pidstat -t -p $(pgrep gamescope) 1` и `top -H` — какие потоки gamescope/DXVK/воркер грузятся и на каких ядрах; `perf sched record`/`perf sched latency` — задержки планирования; эксперимент: `taskset`/affinity игры+gamescope только на P-ядра (или, наоборот, воркер+демон на P-ядра) и замер FPS; замер `context-switches` в `/proc/<pid>/status` до/после | Да: запинить воркер слоя на отдельное ядро/ядра, исключить E-ядра для игрового потока, уменьшить пробуждения на кадр (batching/epoll вместо blocking-цикла) | **Средне-высокая** |
| **H3** | **NPU round-trip 8.5 мс содержит существенную не-NPU составляющую (IPC+ORT+XRT+планирование E-ядер), а сам NPU не успевает за темпом кадра в пиках** | p95 9.68 / p99 10.41 мс при интервале кадра 18.9 мс — запас есть, но при просадках FPS (21.65 p95 frame)+NPU-wait+E-core jitter слоты голодают → composite с `use_cur_only`/переиспользование слотов → артефакты пейсинга. Внешне: single dispatch XRT ~0.3–1 мс overhead; у аналогов «micro-stutters during NPU waits» | Разложить 8.5 мс: (а) чистое NPU-время — прогнать `benchmarks/npu_standalone_bench.py` / `deployment/native_bench` на устройстве без Vulkan-слоя; (б) IPC+обвязка = round-trip − чистое NPU. Смотреть internal-тайминги демона (если есть пер-стейдж лог: submit→done). correlates: fps vs last_npu_ms в telemetry по сессиям | Да: уменьшить overhead (runlist/батчинг, меньше sync-точек XRT, epoll-воркер); если чистое NPU-время ~8 мс — только более лёгкая модель (у аналогов 6.4–6.8 мс модели дают +8 FPS в тяжёлых сценах) | **Средняя** |
| **H4** | **Contention за память/LLC между NPU-DMA и iGPU** | NPU на каждый кадр читает ~64.8 МБ весов + ~9 МБ I/O ≈ 74 МБ за 8.5 мс ≈ **~8.7 ГБ/с** — само по себе мало для LPDDR5X (~120 ГБ/с пик), но: (i) unified memory без выделенного канала у NPU (внешний источник п.1.2.12); (ii) DMA-трафик вытесняет рабочие наборы iGPU из system cache/L2; (iii) p95/p99 NPU-времени могут расти именно от memory-конкуренции с игрой | (а) A/B по профилям: perf (8.35 мс) vs quality (9.56) vs nano-модель (5.9 мс, EXPERIMENTS) — если падение FPS **масштабируется** вместе с NPU-временем/трафиком → в пользу memory/NPU-throughput; если падение фиксировано (~10–15 FPS) при любом профиле → против, в пользу H1/H2. (б) счётчики памяти: `perf stat -e` amd umc-события или `rocm-smi`/`/sys/class/drm/card0/device/mem_info_*`; (в) «dummy-NPU» тест: гонять NPU-нагрузку в фоне при запущенной, но не отображаемой игре и мерить её FPS | Частично: меньше трафик (compact-модели, вес-кэш на NPU — у аналогов «cut memory traffic by over a third»); layout/tiling под bank-конфликты — сложно | **Средняя** |
| **H5** | **Влияние gamescope/compositor: виртуализация 720p + present-путь + VRR** | Слой виртуализует свопчейн в 720p, gamescope композитит и выводит 1080p; возможны лишний кадр латентности/иной present mode/иной pacing, чем в bypass-режиме. Внешний аналог: «~60 FPS cap» у Windows Auto SR (p.1.1.4) | (а) A/B: слой загружен, апскейл выключен (`cfg_enabled=0`, bypass-путь — он сохраняет виртуализацию 720p и copy hr→real, но не гоняет NPU/pre/comp) vs полный конвейер — изолирует «layer-остов» от «NPU-части»; (б) логи gamescope (`--verbose`, frame timing), смена present mode/VRR (`GAMESCOPE_...`), 60 vs 120 Гц; (в) сравнить fps bypass vs native 720p без слоя | Да, если найден конкретный机制 (present mode, fps limit, gamescope-настройки) | **Низко-средняя** (вчерашняя работа уже трогала этот путь и дала ~0) |
| **H6** | **Overhead самого IPC/VitisAI/XRT (не NPU inference) на critical path кадра** | Частный случай H3, но стоит отдельно: blocking `recv_all`-воркер + unix socket + ORT session run + XRT dispatch на E-ядрах. Внешние оценки XRT-латентности: 0.3–1 мс/dispatch (п.1.2.12–13); у нас round-trip 8.5 против README-эталона 8.35 (perf) — расхождение небольшое, т.е. **суммарный overhead, вероятно, ~0.2–1 мс, но с хвостами p99** | Пер-стейдж тайминги в демоне (submit → ORT run start/end → recv); сравнить `last_npu_ms` (client-side) с internal NPU-временем демона; прогнать standalone-bench и вычесть | Да: батчинг, runlist, epoll, вынос IPC с игровых ядер | **Средняя** (пересекается с H3) |
| **H7** | **Троттлинг NPU/SoC по температуре или power-state при длительной нагрузке** | 9277 кадров ≈ 3 минуты непрерывной NPU-нагрузки; posible переход NPU/фабрики в другой power-state → рост p95/p99 NPU-времени по сессии | Логировать `last_npu_ms`/p50/p95 во времени (теlemetry пишется атомарно — достаточно скрипта-опроса 1 Гц + timestamp); сравнить начало и конец сессии;温度/`k10temp` | Ограничено; лечится duty-cycling NPU (motion-gate уже есть, но в zero_lag gate=1 всегда — **можно попробовать auto/coherent_1f режимы** как дешёвый тест: если падение FPS уменьшится при gate<1 → NPU-нагрузка действительно в 원인) | **Низкая** (но дёшево проверить) |

**Сводный приоритет:** H1 (высокая) → H2 (средне-высокая) → H3/H6 (средняя, один план проверок) → H4 (средняя, тестируется дёшево через смену профиля) → H7 (низкая, но тривиальный тест через смену pacing_mode) → H5 (низкая).

Важное замечание по (a) из ТЗ («NPU на critical path кадра»): **в чистом виде опровергнута кодом** — async-воркер, present не ждёт NPU того же кадра (vk_layer_linux_autosr.cpp:2925–2954, 3256–3433; при отсутствии READY-слота composite идёт с `use_cur_only`). Но «мягкая» версия остаётся в силе: NPU-латентность 8.5 мс при интервале кадра ~19 мс и хвосты p99 10.4 мс + голодание слотов влияют на пейсинг и на то, сколько реальных NPU-результатов используется (в нашей сессии 9277/9286 — почти все, т.е. конвейер успевал; это аргумент против «жёсткого» critical path и в пользу внешних факторов H1/H2).

---

## 4. Что уже опровергнуто эмпирически

1. **«GPU-сторона (копирования, очередь, трафик) — узкое место» — опровергнуто.** Direct composite / fold snapshot / compute-queue: выигрыш по FPS ≈ 0, «время апскейла» на оверлее 5.5 мс против 6–6.5 мс. Подтверждается расчётом: GPU-работа слоя ≈ 0.6–0.8 мс/кадр (EXPERIMENTS.md:142–148), а прирост интервала кадра ~3–4 мс.
2. **«Не хватает power-бюджета как таковой (поднять TDP — поможет)» — опровергнуто пользователем:** падение одинаково при 13/25/35 Вт. Это НЕ опровергает H1 (перераспределение внутри фиксированного потолка / поведение DPM при активном NPU), но опровергает наивную версию «просто дайте больше watts».
3. **«Present ждёт NPU-результат того же кадра (жёсткий critical path)» — опровергнуто кодом:** async-конвейер с 5 слотами, READY-публикация воркером, fallback `use_cur_only` (см. выше).
4. **«NPU не успевает пропускать кадры» — опровергнуто телеметрией:** npu_frames 9277/9286 ≈ 99.9% кадров обработаны, reused_slot не доминирует; round-trip 8.5 мс < интервала 18.9 мс.
5. External: **заявление Microsoft «essentially no frame time overhead» — опровергнуто** независимыми замерами на том же чипе (видеотест п.1.1, Reddit-треды).

---

## 5. Приоритетный план проверок на устройстве

Все проверки — A/B в одной и той же игре/сцене, по 2–3 минуты, с логом. Фиксировать: FPS, p50/p95/p99 frame, last_npu_ms, частоты, потребление.

### Шаг 1 (самый информативный, ~30 мин): частоты и power-состояния — тест H1
- MangoHud с включённым `gpu_core_clock`, `cpu_avg_freq` (или `cpu_tctl/temp`), `cpu_power`, `gpu_power`, `mem_info` — если доступны; либо скрипт-опрос `/sys/class/drm/card0/device/pp_dpm_sclk`, `pp_dpm_mclk`, `/proc/cpuinfo` 1 Гц.
- Прогнать: (1) апскейл ВЫКЛ, (2) апскейл ВКЛ, при 25 Вт (серединка). Затем повторить ключевой прогон при 13 и 35 Вт.
- Критерий: если при ВКЛ GPU/CPU clock системно ниже на 200–400 МГц (как во внешнем видеотесте) — H1 подтверждена; если частоты одинаковы — H1 отпадает, приоритет уходит H2/H3.
- Быстрый добивающий тест H1: `power_dpm_force_performance_level=manual` + фиксация sclk/mclk на максимум-доступном, повторить прогон.

### Шаг 2 (дёшево, ~15 мин): профиль/NPU-время — тест H4/H7
- Прогнать одну и ту же сцену с `profile=perf` (8.35 мс) и `profile=quality` (9.56 мс), и, если есть, с самой лёгкой доступной моделью.
- Критерий: падение FPS масштабируется с NPU-временем → в сторону H4/NPU-throughput; падение константно (~10–15 FPS) при любом профиле → внешний фактор (H1/H2).
- Параллельно: сменить `pacing_mode=zero_lag` → `auto` (gate начнёт выключаться на fresh-кадрах, NPU-нагрузка упадёт). Если FPS восстановится частично — вклад вносит именно непрерывная NPU-нагрузка (H4/H7), а не сам факт наличия слоя.

### Шаг 3: потоки и ядра — тест H2
- `pidstat -t -p $(pgrep -f gamescope) 1` + `top -H`: увидеть загрузку воркер-потока слоя и DXVK-потоков, их ядра.
- Проверить, не сидят ли игровые потоки на E-ядрах 3–15 (куда запинен демон со всеми ORT/XRT-потоками).
- Эксперимент A:affinity gamescope+игрового процесса только на P-ядра → замер FPS.
- Эксперимент B: демон без пининга (или пининг воркера слоя на P-ядро) → замер FPS.
- Критерий: изменение FPS/джиттера при перестановке ядер → H2 подтверждена; программно исправляется (affinity-политика слоя/демона).

### Шаг 4: разложить 8.5 мс round-trip — тест H3/H6
- Запустить `benchmarks/npu_standalone_bench.py` (или native_bench) на устройстве: чистое NPU-время модели perf без Vulkan/IPC.
- Сравнить: standalone NPU vs round-trip демона (8.5 мс) vs client-side `last_npu_ms`. Разница = IPC+ORT/XRT-обвязка.
- Если internal-тайминги демона не пишутся — добавить их в лог (отдельная задача на core, вне рамки этого исследования).

### Шаг 5 (контроль, если шаги 1–4 не дали ясности): bypass-сравнение — тест H5
- (1) слой загружен, апскейл выкл (bypass: виртуализация 720p + copy, без NPU/pre/comp); (2) полный конвейер; (3) игра без слоя (натив 720p через gamescope).
- Разница (2)−(1) = «NPU-часть»; (1)−(3) = «остов слоя» (виртуализация/present/copy). Это точно локализирует, в какой половине конвейера живут потерянные 3–4 мс.

### Ожидаемый итог
Наиболее вероятная комбинация: **H1 (перераспределение частот при активном NPU/SoC-трафике) + H2 (CPU-конкуренция воркера/демона)**, с вкладом H3/H6 (overhead XRT/IPC) в хвостах p95/p99. Все три — проверяемые за один вечер на устройстве; ни одна не требует изменения кода слоя для самой диагностики (кроме, возможно, детальных таймингов демона в шаге 4).

---

## Приложения: источники

- https://www.youtube.com/watch?v=oDW0gzMhA2k — «Auto SR on ROG XBOX ALLY X Has a Big Problem» (май 2026, Z2 Extreme, 17/35 Вт, clocks/NPU/SoC-метрики)
- https://www.pcworld.com/article/3130847/hands-on-windows-dlss-rival-isnt-ready-to-save-handheld-gaming.html — PCWorld hands-on Auto SR
- https://devblogs.microsoft.com/directx/autosrpreview/ — Microsoft devblog (заявление об отсутствии overhead)
- https://support.microsoft.com/en-us/windows/ai/ai-features/automatic-super-resolution — требования/лимиты Auto SR
- https://www.heise.de/en/news/Auto-SR-Microsoft-s-AI-upscaler-now-works-in-handheld-mode-on-Xbox-Ally-X-11520711.html — heise (признание Microsoft о неоптимальности)
- https://gametechplanet.com/articles/xbox-ally-x-auto-sr-update-quality-vs-performance — тест Quality vs Performance (25 Вт)
- https://www.noobfeed.com/hardware/xbox-rog-ally-x-amd-auto-sr-update — тест Gears E-Day
- https://www.notebookcheck.net/Auto-SR-NPU-image-upscaling-shines-on-ROG-Xbox-Ally-X-looks-set-to-supercharge-handheld-consoles-in-general.1288734.0.html — ETA Prime + интерпретация TDP
- https://www.reddit.com/r/ROGAlly/comments/1t0f86i/auto_sr_game_megathread/ — «−10 FPS» и др.
- https://www.reddit.com/r/XboxAlly/comments/1t0m1j6/autosr_on_rog_ally_not_worth_it_so_far/ — Outer Worlds 2: 53→39 FPS
- https://www.reddit.com/r/XboxAlly/comments/1t15vli/autosr_negative_impact/ — негатив в 3 играх
- https://www.reddit.com/r/AMDLaptops/comments/1uc3l9a/ — deep-dive на Ryzen AI 7 350 (содержимое не извлечено)
- https://coryebert.com/OllamaAMDNPU/xdna-npu/phase11.html, https://coryebert.com/OllamaAMDNPU/xdna-npu/research-survey.html — XDNA2: shared DRAM bandwidth, dispatch overhead
- https://muchdevsuchcode.github.io/halo/WRITEUP.html — Strix Halo NPU: ~0.3 мс dispatch overhead, zero-copy
- https://www.hwcooling.net/en/mobile-zen-5-is-here-ryzen-ai-300-strix-point-soc-detailed/ — XDNA2 specs
- https://github.com/davnozdu/Decky-FrameGen-Hub — Linux NPU-SR на Z2 Extreme (аналогичный стек)
- https://github.com/zrprod9-cmyk/vela — release notes про NPU-wait stutter / worker threads / memory traffic

Локальные источники: README.md (строки 15–16, 81–82), EXPERIMENTS.md (строки 140–150), docs/ARCH_fps_optimization.md, deployment/vulkan_layer/vk_layer_linux_autosr.cpp (регионы 1111–1138, 1160–1290, 2880–2956, 3256–3433), deployment/gfx_pipeline/autosr_dmabuf_daemon.cpp (строки 171–258, 687–701), логи/телеметрия сессии от 10.12.2026 (приведены в ТЗ задачи).
