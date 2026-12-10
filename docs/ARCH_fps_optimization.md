# ARCH: валидация SPEC_fps_optimization и контракты реализации для веток opt/{direct-composite, fold-snapshot, compute-queue} + opt/all

> **Стадия:** `architect` (последняя безопасная проверка перед допуском core-агентов к коду).
> **Входы:** `docs/SPEC_fps_optimization.md` (531 строка, прочитана полностью); `deployment/vulkan_layer/vk_layer_linux_autosr.cpp` (3615 строк, все критичные регионы прочитаны точечно); `deployment/gfx_pipeline/autosr_ipc.h`; шейдеры `cs_autosr_pre_s2d_u8.comp` и `cs_autosr_composite_u8_d2s.comp` (прочитаны полностью); спецификация Vulkan (docs.vulkan.org — refpages VkImageViewCreateInfo, chapters formats/images/resources/features, appendix spirvenv) — проверена по официальным источникам.
> **База:** `main` @ `69ff3f0` (clean). Ветки и worktree (проверено `git worktree list`, все на `69ff3f0`, коммитов нет): `opt/direct-composite` → `/Users/sergey/pet_projects/nnsr-wt/direct-composite`; `opt/fold-snapshot` → `…/fold-snapshot`; `opt/compute-queue` → `…/compute-queue`; `opt/all` → `…/all`.
> **Статус документа:** не коммитить до решения пользователя по форме прямой записи (§0.2, §2.1) — единственного открытого решения.

**Терминология (жёсткое требование пользователя).** В SPEC методы обозначены числовыми индексами; в этом документе и во всех дальнейших артефактах (контракты, сообщения коммитов, коммуникация) используются **только описательные имена и ссылки на секции SPEC**:

- **«прямая запись в образ показа» (direct-composite)** — SPEC §4, ветка `opt/direct-composite`;
- **«снимок внутри pre-pass» (fold-snapshot)** — SPEC §6, ветка `opt/fold-snapshot`;
- **«вынос на compute-очередь» (compute-queue)** — SPEC §7, ветка `opt/compute-queue`;
- **метод аппаратного blit на гейтированных кадрах (SPEC §5) — ОТКЛОНЁН пользователем** (решение от 09.12.2026, §0.2): ни ветки, ни компонентов в `opt/all`, ни сопутствующей идеи «пропускать pre-pass и NPU-submit на кадрах, чей результат не отображается», ни временного счётчика `blit_frames` в scope нет. Ограничение пользователя: отображаемая картинка не должна меняться — «работать должно так же, как и раньше»; цель по FPS требует, чтобы полный конвейер продолжал работать на каждом кадре.

**Вердикт одной строкой:** «вынос на compute-очередь» подтверждён с одним исправлением sharing-матрицы; «снимок внутри pre-pass» подтверждён с тремя обязательными исправлениями (иначе нелегальные view и тихий отказ инициализации); **прямая запись в образ показа в форме SPEC §3 п.2/§4.2 нелегальна по спецификации Vulkan (VUID-VkImageViewCreateInfo-image-01586)** — контракт переписан под строгий легальный гейт (открытое решение §2.1); все три метода проверены на pacing-mode-агностичность (все три режима должны оставаться корректными — подтверждено, §1.5).

---

## 0. Резюме

### 0.1 Результаты валидации дизайна (кратко)

1. **Прямая запись в образ показа — критический дефект предпосылки (открытое решение, §2.1).** SPEC §3 п.2 и §4.2 утверждают, что view формата `R8G8B8A8_UNORM`/`R32_UINT` над swapchain-образом легален **без** `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` «по Format Compatibility Classes». Это неверно: по актуальному тексту VUID-VkImageViewCreateInfo-image-01586 «If image was not created with the VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT flag, format must be identical to the format used to create image»; классы совместимости (VUID-…-image-01583) и format list (VUID-VkImageViewCreateInfo-pNext-01585) применяются **только** при выставленном MUTABLE_FORMAT (а сам format list требует этот флаг по тексту VkImageFormatListCreateInfo). Swapchain-образы создаёт WSI без MUTABLE_FORMAT (приложения, такие как DXVK, не запрашивают `VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT`; слой не может добавить этот флаг — в `VkSwapchainCreateInfoKHR` нет поля для него). Вывод: **метод в исходной форме всегда бы падал в fallback на тестовом устройстве**. Контракт §3.1 переписан: строгий гейт «прямая запись только при `app_format == VK_FORMAT_R8G8B8A8_UNORM`» (единственная парадигма, гарантированная спецификацией: идентичный view + шейдерное объявление `rgba8`, точно совпадающее со строкой таблицы SPIR-V Image Format Compatibility). Все остальные форматы (B8G8R8A8_*, A8B8G8R8_*, *_SRGB, 10-bit) — hr-intermediate путь (сегодняшнее поведение).
2. **«Снимок внутри pre-pass» — подтверждён, три исправления обязательны** (§3.2): (a) `virt_imgs`/`slot_lr_imgs` должны создаваться **всегда** с `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` и формат-листом, расширяемым до `{unorm_equivalent, srgb_equivalent, R32_UINT}` (иначе R32_UINT-view нелегален при `need_mutable == false` — нормальный случай для 8-bit UNORM-приложения); (b) descriptor pool (`cpp:1582–1588`) должен быть пересчитан под +2 STORAGE_IMAGE на каждый pre-set (иначе `alloc_ds` падает → `init_upscaling_resources` возвращает false → **тихий** откат на нативный 720p — самый опасный failure-режим ветки, почти невидимый в telemetry); (c) fold-шейдер обязан выполнять snapshot-store **до** существующего guard-а строки 35.
3. **«Вынос на compute-очередь» — подтверждён, одно исправление sharing-матрицы** (§3.3): SPEC §7.3 предлагает `slot_lr_imgs` как «EXCLUSIVE {1}». EXCLUSIVE-sharing не имеет списка семейств (queueFamilyIndexCount должен быть 0), а initial ownership определяется **первым фактическим использованием** («Upon creation, such resources are not owned by any queue family; ownership is implicitly acquired upon first use within a queue» — resources.html, Sharing Mode). Mid-session fallback (ошибка submit A → offload выключен) вернёт работу на очередь игры; EXCLUSIVE-образ, «присвоенный» compute-семьёй, отравится (poison) без ownership-transfer. Исправление: `slot_lr_imgs` → **CONCURRENT {graphics_qf, offload_qf}**; итоговая матрица: все три layer-owned типа образов (virt/slot_lr/hr) — CONCURRENT.
4. **Метод SPEC §5 (аппаратный blit) отклонён пользователем** — из документа исключены: его контракт, все его компоненты в плане integration, сопутствующий пропуск pre/NPU и счётчик `blit_frames`. Её отсутствие не создаёт дефектов в оставшихся трёх методах: они ортогональны гейтингу и не содержат mode-dependent поведения (§1.5).
5. **Pacing-mode-агностичность всех трёх методов — проверена** (§1.5): ни один из методов не читает `pacing_mode` и не меняет state machine слотов/гейтинга; все три режима (`auto`, `coherent_1f`, `zero_lag`) остаются корректными по построению — требование пользователя выполнено. Протокол измерений: zero_lag основной (конфиг пользователя), дополнительные прогоны opt/all в `auto` и `coherent_1f` (ручное тестирование пользователем; qa/test-writer не запускаются).
6. **Синхронизация:** все barrier-последовательности «до/после» сверены с кодом и спецификацией; единый вывод — **все записи в `real_imgs` (WSI, EXCLUSIVE, семья игры) остаются на очереди игры**; compute-семейство (family 1) трогает только layer-owned образы (virt/hr/slot_lr/in/out). Это инвариант INV-1 (§1.6), его нельзя нарушать ни в одной ветке.
7. **Спека содержит три фактические ошибки/пробела** (предпосылка прямой записи — п.1; MUTABLE/format-list/pool у снимка — п.2; «EXCLUSIVE {1}» у compute-queue — п.3). Исправления incorporation-ы в контракты §3.1–§3.3; аналитику пересылать не обязательно, если пользователь примет вариант A (§2.1).

### 0.2 Решения пользователя

**Отклонено (решение от 09.12.2026, supersede SPEC §10.1/§10.2/§10.9):** метод аппаратного blit на гейтированных кадрах (SPEC §5) — лишён смысла, картинка не должна меняться; сопутствующий пропуск pre-pass + NPU-submit на «неотображаемых» кадрах тоже вне scope (экономит NPU-power, но не FPS; конвейер обязан работать на каждом кадре); счётчик `blit_frames` вне scope (существовал только для наблюдаемости отклонённого метода). Scope = **ровно три оптимизации + integration в opt/all**.

**Подтверждено пользователем (09.12.2026):**

| Решение | Значение |
|---|---|
| Тестовый GPU | iGPU 890M as-is — единственный GPU проекта; любые прочие GPU-конфигурации не рассматриваются и в документах проекта не упоминаются (AGENTS.md уже очищен) |
| Прямая запись × compute-queue | при активном offload прямая запись деградирует до hr-intermediate (WSI-образы трогать с compute-семьи нельзя) — правило сохранено (§4.2) |
| Пороги приёмки | informational; решение по каждой ветке пользователь принимает вручную по данным A/B |
| Compute-queue в opt/all | исключить, если автономный A/B покажет регрессию p50 > 0.1 мс (§4.3) |
| 10-bit acceptance | покрытия `vk_swapchain_test_app --rgb10a2` достаточно; финальное слово за пользователем |
| Pacing-режимы | все три режима (`auto`/`coherent_1f`/`zero_lag`) обязаны оставаться корректными; три оптимизации pacing-mode-агностичны (§1.5). Протокол: zero_lag основной + прогоны opt/all в auto и coherent_1f; тестирование вручную пользователем |
| Ветки | переименованы без числовых кодов: `opt/direct-composite`, `opt/fold-snapshot`, `opt/compute-queue`, `opt/all`; blit-ветка удалена; worktree пересозданы, все на `69ff3f0`, коммитов нет (проверено) |

**Единственное открытое решение — форма прямой записи в образ показа (§2.1):** вариант A (строгий гейт `R8G8B8A8_UNORM`, рекомендуется) / вариант B (A + расширение на `B8G8R8A8_UNORM` после empirical-подтверждения) / вариант C (метод отложен до переработки аналитиком). **Если решение не принято до старта — core-агент прямой записи стартует с вариантом A**: он валиден при любом исходе (вариант B — последующая итерация одной строки гейта; вариант C — ветка просто не мёржится в opt/all).
---

## 1. Валидация дизайна (file:line evidence)

### 1.1 Верифицированная карта кода (сверена чтением 09.12.2026)

Все ссылки проверены напрямую против `deployment/vulkan_layer/vk_layer_linux_autosr.cpp`; дрейфа строк относительно SPEC не обнаружено.

| Регион | Строки | Ключевые факты |
|---|---|---|
| Константы LR/HR/S2D | 50–57 | 1280×720 / 1920×1080 / 640×360; IN_SLOT 2.76 MB, OUT_SLOT 6.22 MB |
| `PrePushConsts` / `CompPushConsts` | 59–66 / 68–86 | 24 B / 64 B + `static_assert` |
| `is_10bit_sdr_format` | 96–99 | `A2B10G10R10_UNORM_PACK32`, `A2R10G10B10_UNORM_PACK32` |
| `is_supported_sdr_format` | 101–109 | 8 форматов: B8G8R8A8_{UNORM,SRGB}, R8G8B8A8_{UNORM,SRGB}, A8B8G8R8_{UNORM,SRGB}_PACK32 + 10-bit |
| `is_srgb_format` / `is_bgra_format` | 111–115 / 117–121 | BGRA: B8G8R8A8_{UNORM,SRGB}, A2R10G10B10 (не A2B10G10R10!) |
| `unorm_equivalent`/`srgb_equivalent` | 123–135 | пары для format list |
| `find_host_cached_coherent_mem_type` | 453–471 | WB snooped GTT (диагноз SPEC §0 принят) |
| `SwapchainState` | 473–659 | `FenceEntry` 533–541; пул fence `img_count+RING_SLOTS` 542, 1640; slot enum 551; cfg-атомики 586–594; `dt_ring` 612–616 |
| Telemetry writer | 848–940 | JSON в `run/telemetry.json` (перечень полей — SPEC §2.4) |
| Async NPU worker | 1160–1290 | fence-wait 1223–1238 (никогда не продолжает по VK_TIMEOUT); release `worker_owns` 1240–1247; publish READY 1277–1286; reconnect 1209–1218 / 1259–1276 |
| `alloc_swapchain_command_pool` | 1292–1315 | пул на заданной qf; `set_device_loader_data` 1310–1313 |
| `init_upscaling_resources` | 1317–1701 | детализация ниже |
| `destroy_upscaling_resources` | 1703–1760 | hr-цикл 1743–1747 пустобезопасен |
| `dump_image_ppm` / `dump_bypass_sr_ppm` | 1762–1860 / 1862–1960+ | bypass-dump: blit virt→временный HR + OSD, не требует TRANSFER_SRC на real |
| `shader_path` | 324–332 | `LINUX_AUTOSR_SHADER_DIR` или `~/Linux-Auto-SR/repo/deployment/gamescope/shaders` |
| `want_720p_virtualize` | 219–225 | виртуализация безусловна (без проверки cfg_enabled) |
| `hooked_CreateDevice` | 2120–2303 | `mod_ci` — shallow copy `*pCreateInfo` 2185; паттерн vector для массива extensions; выбор `compute_qf` 2213–2232; проверка ошибки `next_create` 2189–2193 (точка retry-каскада compute-queue) |
| `hooked_CreateSwapchainKHR` | ~2380–2510 | `should_upscale` 2427–2432 (требует `is_supported_sdr_format` + `SRGB_NONLINEAR`); `real_ci` 2434–2438 (`\|= TRANSFER_DST` 2437); create 2440; fallback-каскад 2441–2444; init-failure → recreate 720p native 2466–2479 |
| `hooked_GetSwapchainImagesKHR` | 2514–2537 | игре отдаются `virt_imgs` |
| `hooked_QueuePresentKHR` | 2583–3510 | см. таблицу ниже |

Детализация `hooked_QueuePresentKHR` (все регионы проверены):

| Регион | Строки | Факт |
|---|---|---|
| present_qf/qflags | 2614–2615 | из `g_queues` либо дефолт GRAPHICS\|COMPUTE |
| realloc пула при смене qf | 2616–2645 | `device_wait_idle` + сброс slot/fence/READY-состояний + `slot_lr_init_done=false` + новый пул на present_qf |
| live cfg snapshot | 2651–2658 | `live_enabled`, `live_res_gain`, `live_sharpness`, `pacing_mode`, `show_overlay`, `capture_id`, `swizzle_bgra` |
| retire/poll fence | 2748–2834 | вкл. **блокирующий** `wait_fences` на fence того же idx 2790–2792; `min_inflight_fid` 2829–2834 |
| OSD slice | 2836–2839 | `render_osd_banner_slice` только после retire fence предыдущего idx |
| `record_osd_copy` | 2841–2865 | лямбда: barrier real `TRANSFER_DST→TRANSFER_DST` + `copy_buf_to_img`; **ожидает real в TRANSFER_DST** |
| `acquire_fence_locked` | 2867–2878 | первый Entry, не занятый ни одним из трёх ownership-флагов |
| slot capture | 2899–2923 | FREE→GPU_PRE при `is_online && pending_slot<0`; `skipped_pre_frames++` при `s_write<0` (2920–2923) |
| gate | 2925–2954 | `has_ready` → gate по pacing (zero_lag: **всегда 1**, 2937–2938; coherent_1f: 2939–2940; auto: 2941–2943); `!has_ready` → `use_cur_only_ds=true`, gate=1 (2950–2954) |
| frame trace push | 2957–2961 | CSV-строка |
| wait-stages stack | 2976–2986 | стек на 16, overflow — член state (zero per-frame alloc) |
| grids | 2972–2974 | pre 10×23, comp 120×68 |
| bypass-путь (`enabled=0`) | 2992–3106 | graphics: blit 2997–3031; compute-only fallback: comp+copy через hr 3032–3085 (blit здесь намеренно избегается); submit 3088–3106 |
| sync-путь (`LINUX_AUTOSR_SYNC=1`) | 3107–3255 | два submit с блокирующим fence-wait; отладочный |
| **ASYNC-путь (production)** | 3256–3433 | пошагово ниже |
| dump/capture | 3435–3477 | `wait_img_fence_for_dump` 3435–3450; dump_hr при `frame_used_npu` 3452–3456; capture 3458–3477 (ветка hr 3470–3472, bypass-dump 3473–3475) |
| present | 3479–3482 | `mod_pi` wait на `present_sems[idx]` |
| OUT_OF_DATE swallow | 3483–3504 | gamescope 720p override |
| `present_sem_dirty` | 3505–3508 | пересоздание семафора при отказе WSI |

ASYNC-путь по шагам (вся запись в **один** command buffer `cmds[idx]` и **один** submit на очереди игры):

| # | Операция | Строки |
|---|---|---|
| 0 | одноразовый init-barrier slot_lr → `SHADER_READ_ONLY` | 3266–3278 |
| 1 | barrier `cp_pre`: virt `PRESENT_SRC→TRANSFER_SRC`, slot_lr[s_write] `SHADER_READ_ONLY→TRANSFER_DST` | 3284–3297 |
| 2 | `copyImage` virt→slot_lr (snapshot, 7.37 MB) | 3299–3304 |
| 3 | barrier `to_comp`: virt→`SHADER_READ_ONLY`, slot_lr→`SHADER_READ_ONLY`, hr `UNDEFINED→GENERAL`, membar out_buf HOST_WRITE→SHADER_READ | 3307–3322 |
| 4 | dispatch pre (10×23) → `in_buf[s_write]` | 3324–3328 |
| 4' | ветка `s_write<0` (голодание слота/демон офлайн): barrier `init_skip` virt→`SHADER_READ_ONLY` + hr→`GENERAL` | 3329–3344 |
| 5 | dispatch comp (120×68, **безусловно каждый кадр**) → `hr_imgs[idx]` | 3346–3351 |
| 6 | barrier `pre_cp`: membar in_buf SHADER_WRITE→HOST_READ (при s_write≥0) + hr `GENERAL→TRANSFER_SRC` + real `UNDEFINED→TRANSFER_DST` | 3354–3370 |
| 7 | `copyImage` hr→real (16.59 MB, **безусловно каждый кадр**) | 3372–3377 |
| 8 | OSD (опц.) | 3378 |
| 9 | barrier `post_cp`: real `TRANSFER_DST→PRESENT_SRC`, virt `SHADER_READ_ONLY→PRESENT_SRC` | 3380–3391 |
| 10 | submit (wait game-sem 3395–3397, signal `present_sems[idx]` 3400–3401, fence 3402–3403) | 3394–3403 |
| 11 | publish `pending_slot` воркеру (при s_write≥0) | 3406–3432 |

Ресурсы (init_upscaling_resources): virt 1344–1380 (usage `orig|SAMPLED|TRANSFER_SRC` 1357; sharing копируется с apps-CI 1358–1362; MUTABLE_FORMAT + format list **только при `need_mutable`** 1338–1349, список `{unorm_eq, srgb_eq}` 1340–1342); slot_lr 1382–1417 (usage `TRANSFER_DST|SAMPLED` 1399, EXCLUSIVE 1400); hr 1419–1451 (usage `STORAGE|TRANSFER_SRC|TRANSFER_DST` 1433; формат `R32_UINT`/`R8G8B8A8_UNORM` 1420); ring-буферы 1453–1526 (DMA-BUF zero-copy, memfd-fallback); sampler 1536–1542; `pre_dsl` 2 bindings 1544–1551; `comp_dsl` 4 bindings 1552–1561; pipeline-фабрика 1563–1578; **descriptor pool 1580–1589**: maxSets `total_pairs*2+img_count`, CIS `total_pairs*3+img_count*2`, SB `total_pairs*2+img_count`, **SI `total_pairs+img_count`**; descriptor writes: pre 1609–1613, comp 1615–1621, cur_only 1624–1634; пул команд на `dd.compute_qf` 1638; fence-пул 1640–1648; `present_sems` 1650–1655.

### 1.2 Верификация синхронизационной модели (требование «rigorous on sync»)

Проверенные утверждения, на которых стоят все три контракта:

1. **Единая очередь записи в real.** Весь production-путь (async 3256–3433, sync 3107–3255, bypass 2992–3106) пишет в `real_imgs[idx]` только на очереди игры (`queue` — та, что вызвала present; `present_qf` 2614). Все barrier-ы на real используют `VK_QUEUE_FAMILY_IGNORED` (нет ownership-transfer). `real_imgs` — WSI-образы, EXCLUSIVE на present-семье. **Следствие:** любая запись в real с compute-семьи (family 1) запрещена без ownership-transfer, а для WSI-образов он считается небезопасным (SPEC §3 п.6, §7.3) → инвариант INV-1 (§1.6).
2. **Порядок «игра → слой» гарантирован wait-семафорами** `pPresentInfo->pWaitSemaphores` (3395–3397) со stage-mask COMPUTE|TRANSFER (2980). Layer-барьеры могут полагаться на то, что рендер игры завершён и образы в ожидаемых layouts (empirically: virt входит в барьер 3287 как `PRESENT_SRC` — production-код на этом работает).
3. **Порядок «слой → следующий кадр» гарантирован fence-пулом и watermark `min_inflight_fid`** (2748–2834, 2829–2834): блокирующий wait на fence того же idx (2790–2792) перед переиспользованием `cmds[idx]`/`present_sems[idx]`/osd-слайса; slot-retirement по `slot_used_until_fid < min_inflight_fid` (2900–2906). **Следствие для compute-queue:** два fence на кадр (F_off/F_pres) должны раздельно питать воркер (F_off) и retire/dump (F_pres); watermark-логика не меняется, но `img_fence_idx` обязан отслеживать F_pres.
4. **Воркер NPU** ждёт fence pre-pass (1223–1238) и **никогда** не продолжает по VK_TIMEOUT; release `worker_owns` до `run_daemon_slot` (1240–1247); publish READY (1277–1286). **Следствие для compute-queue:** wait переезжает на F_off (очередь family 1); fence device-scoped, cross-queue wait легален.
5. **Одноразовый init slot_lr** (3266–3278) выполняется в том же cmd-buffer, что и кадр; флаг `slot_lr_init_done` сбрасывается при realloc пула (2643). **Следствие для compute-queue:** init-barrier должен выполняться в submit A (первый кадр, который его запишет), флаг — тот же.
6. **Семафоры present** пересоздаются при отказе WSI (`present_sem_dirty` 3505–3508, retire 2740–2746). Compute-queue добавляет параллельный массив `S_off[idx]` (cross-queue wait на binary semaphore легален; при отказе submit A — fallback-путь, §3.3.5).
7. **Zero per-frame heap allocations** — конвенция слоя (стек wait-stages 2976–2986 — образец). Все новые структуры (векторы семейств, два fence-индекса, raw-views) — члены `SwapchainState`/`DeviceData`, аллоцируются на init/создание свопчейна, не на кадр.

### 1.3 Факты спецификации Vulkan, верифицированные по официальным источникам

| # | Факт | Источник (проверено 09.12.2026) | Где используется |
|---|---|---|---|
| F1 | Без `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` формат view **идентичен** формату образа: VUID-VkImageViewCreateInfo-image-01586. С MUTABLE_FORMAT — совместим по Format Compatibility Classes: VUID-…-image-01583. При наличии `VkImageFormatListCreateInfo` (viewFormatCount≠0) — формат view входит в список: VUID-VkImageViewCreateInfo-pNext-01585; сам format list требует MUTABLE_FORMAT (текст структуры) | docs.vulkan.org refpages VkImageViewCreateInfo / VkImageFormatListCreateInfo | прямая запись (блокер предпосылки), снимок (исправление MUTABLE/list) |
| F2 | Format Compatibility Classes: 32-битный блок (4 B/texel) объединяет `R8G8B8A8_*`, `B8G8R8A8_*`, `A8B8G8R8_*_PACK32`, `A2R10G10B10_*`, `A2B10G10R10_*`, `R16G16_*`, `R32_UINT/SINT/SFLOAT` и т.п. — класс-утверждение SPEC §3 п.2 **верно**, но применимо только с MUTABLE_FORMAT (F1) | formats.html, «Format Compatibility Classes», Table 9 | снимок (R32_UINT-view на virt/slot легален **при** MUTABLE+list) |
| F3 | SPIR-V Image Format Compatibility: `Rgba8` ↔ только `R8G8B8A8_UNORM` (+SNORM/UINT/SINT); `Rgb10A2` ↔ `A2B10G10R10_UNORM_PACK32`; `R32ui` ↔ `R32_UINT`. `B8G8R8A8_*`/`A8B8G8R8_*` в таблице **отсутствуют** | appendix spirvenv.html, «Image Format Compatibility» | прямая запись (гейт варианта A/B), проверка существующих пар hr/comp |
| F4 | EXCLUSIVE-sharing: «Upon creation, such resources are not owned by any queue family; ownership is implicitly acquired upon first use within a queue»; смена семьи без ownership-transfer → contents become **poison** (если maintenance9 не enabled) | resources.html, «Sharing Mode» | compute-queue (исправление slot_lr → CONCURRENT) |
| F5 | `vkCmdBlitImage` — только QUEUE_GRAPHICS; `vkCmdCopyImage` — COMPUTE/GRAPHICS/TRANSFER | Command Properties vkCmdBlitImage; существующий compute-only fallback (3032–3085) уже избегает blit | compute-queue: blit в её теле не появляется (метод SPEC §5 отклонён); факт остаётся ограничением для существующего bypass-пути |
| F6 | sRGB-конверсия (Texel Encode/Decode) привязана к формату **view** при sampling (empirically: UNORM-view на sRGB-образе даёт сырые байты — на этом стоит production-качество сегодня); integer-форматы (R32_UINT) конверсии не имеют в принципе | images.html + empirical-доказательство (production) | снимок (snapshot через r32ui формат-агностичен), прямая запись (гейт исключает sRGB-форматы → вопрос снят) |
| F7 | Cross-queue wait binary-семафора легален с любой семьи того же device; ownership-transfer EXCLUSIVE-образа между семьями легален, но для WSI-образов небезопасен | spec (semaphore/sharing), SPEC §3 п.6 | compute-queue (submit A wait на game-sem; S_off) |

Шейдерные факты (прочитаны полностью): pre-pass — binding 0 `sampler2D u_src_lr`, 1 `writeonly SSBO`; fast path `r==2 && luma_only` строки 40–59 (4 S2D-пикселя/поток, 2×2 `texelFetch`, `quant_u8` 26–29); guard строка 35 (`gx >= w_u32 || y_lr >= 360 → return`) — **fold-шейдер обязан ставить snapshot-store раньше этого guard-а**. Composite — bindings 0/1/2/3 (slot sampler, NPU SSBO, writeonly storage `rgba8`/`r32ui` под `OUT_R10G10B10A2`, строки 14–18, cur sampler); `motion_gate_mode` 0/1 (130–153); `store_hr_pixel` 198–207 (swizzle 199; r10a2-паковка 200–203); RCAS fast path 214–220; early-return 216/238 (полное покрытие кадра сеткой 120×68 — обоснование `UNDEFINED` для прямой записи).

### 1.4 Прямая запись в образ показа — валидация (блокер предпосылки; переписанный дизайн)

**Что утверждал SPEC:** §3 п.2 + §4.2 — view `R8G8B8A8_UNORM`/`R32_UINT` над swapchain-образом легален без MUTABLE_FORMAT по классам совместимости; §4.3 — перепривязка binding 2 composite на `real_views[i]`, отказ от `hr_imgs`, каскад usage.

**Вердикт:** предпосылка **неверна** (F1). Детали:

1. `real_imgs` создаёт WSI внутри `vkCreateSwapchainKHR` (слой вызывает `dd.create_swapchain` на `real_ci`, cpp:2440). Флаги создания образов определяет WSI-реализация; приложение не может передать `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` для swapchain-образов (в `VkSwapchainCreateInfoKHR` нет такого флага; связанное поле `flags` с `VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_BIT` выставляют **приложения**, а DXVK/VKD3D/gamescope его не используют, и слой не вправе выставлять его произвольно — это сменило бы семантику, которую приложение ожидает от WSI). RADV на 890M swapchain-образы без MUTABLE_FORMAT не создаёт.
2. Следовательно по F1 единственный легальный view на `real_imgs[i]` — формат, **идентичный** `app_format`. SPEC-пара «`R32_UINT`-view над 10-bit swapchain» легальна только если `app_format == R32_UINT` — что невозможно (WSI не выдаёт 32-bit integer swapchain-форматы; `is_supported_sdr_format` 101–109 его не содержит). **10-bit прямая запись мертва in principle.** 8-bit прямая возможна только при `app_format`, ровно совпадающем с форматом view.
3. Пара «объявление `rgba8` в шейдере + view `B8G8R8A8_UNORM`»: view **легален** (идентичен образу, F1), но сама пара «объявление+view» вне таблицы F3 (`Rgba8` ↔ только `R8G8B8A8_UNORM`). Строгая спецификационная трактовка (conformance-note в appendix spirvenv: драйверы, прошедшие conformance 1.3.9.0+, обязаны следовать таблице) делает такую пару не гарантированной; empirical RADV её, вероятно, поддерживает (широкий формат-охват GFX1150), но это **не** тот уровень достоверности, на который можно проектировать production-путь без empirical-подтверждения на устройстве. Это и есть вариант B из §2.1.
4. Утверждение SPEC §4.2 о «байт-идентичности» (swizzle_bgra + r10a2-паковка) проверено и **верно по существу** (те же байты, что сегодня пишет шейдер в hr и копирует в real), но оно не решает вопроса легальности: идентичность байт не легализует view.
5. sRGB-вопрос (применяется ли Texel-Encode-конверсия при storage-записи в sRGB-образ) для переписанного дизайна **снят**: гейт варианта A допускает только `R8G8B8A8_UNORM` (не sRGB) → конверсии нет по определению (F6); sRGB-форматы уходят в hr-fallback, где поведение сегодняшнее.

**Что из SPEC §4.3 остаётся в силе** (после исправления предпосылки): каскад usage `| STORAGE` с fallback-ступенями (п.1), `real_views` с формат-гейтом (п.2), barrier-трансформации async/sync/bypass-путей (пп.3–5), адаптация dump/capture (п.6), destroy (п.7). Всё перенесено в контракт §3.1 с уточнениями (track-флаг «какая ступень каскада удалась», чтобы не создавать STORAGE-view на образе без STORAGE-usage; capture-адаптация).

**Ожидаемый выигрыш:** SPEC §4.5 (~0.3–0.7 мс) принят как оценка; **на тестовом устройстве фактический выигрыш зависит от `app_format`** (§2.2, empirical-проба обязательна в первом же прогоне ветки).

### 1.5 Снимок внутри pre-pass и вынос на compute-очередь — валидация

**Снимок внутри pre-pass (SPEC §6): подтверждён с тремя исправлениями** (§0.1 п.2): (a) MUTABLE_FORMAT+format-list **всегда** для virt/slot + `R32_UINT` в списке — иначе при 8-bit UNORM-приложении (`need_mutable=false`, 1338–1339) R32_UINT-view нелегален (F1); совместимость R32_UINT с 4-байтным классом — F2; (b) descriptor pool 1582–1589: pre-сеты получают +2 STORAGE_IMAGE каждый → счётчик `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` должен стать `3*total_pairs + img_count` (иначе `alloc_ds` → false → тихий откат всего апскейла на нативный 720p через 2466–2479); (c) fold-шейдер: snapshot-store до guard-а строки 35; grid 80×45 (16×16 local size); push constants без изменений (24 B, `static_assert` не ломается). Дополнительно верифицировано: snapshot через `imageLoad`/`imageStore` R32_UINT формат-агностичен (F6) → byte-identity с `copyImage` по построению (те же 4 байта на texel, те же координаты, mip=1/layer=1); sampling virt в `GENERAL` легален; `comp_ds_cur_only` (fallback при `s_write<0`) не зависит от slot_lr и не меняется; barrier-последовательность SPEC §6.4 корректна (srcAccess slot_lr = 0 легально: state machine гарантирует, что слот FREE только после retire всех его прошлых использований — та же логика, что в сегодняшнем cp_pre 3291).

**Вынос на compute-очередь (SPEC §7): подтверждён с исправлением sharing-матрицы** (§0.1 п.3, F4). Дополнительно верифицировано: (a) точка retry-каскада — `next_create` + проверка ошибки 2189–2193, паттерн расширения массива через локальный vector (как extensions); `mod_ci` — shallow copy 2185, значит `queueCreateInfos` нужно расширить отдельным vector'ом, живущим до конца вызова `next_create`; (b) два пула команд: `pool_present` (сегодня на `dd.compute_qf`, 1638; realloc при смене present_qf 2616–2645) + `pool_offload` (на offload_qf; realloc не требуется — offload_qf неизменна на сессию device); (c) fence-пул удваивается (1640–1648), `acquire_fence_locked` (2867–2878) берёт **два** Entry под тем же мьютексом; F_off → `pending_fence_idx`/воркер, F_pres → `img_fence_idx`/retire/dump; (d) воркер: wait переносится на F_off с сохранением правила «никогда не продолжать по VK_TIMEOUT» (1223–1238) и release-логики 1240–1247; reconnect-логика (1209–1218, 1259–1276) не зависит от очереди и не меняется; (e) sync-режим и bypass-путь под offload **не** переводятся (offload только async-путь); (f) `layer_queue_submits` ×2 — контрольная метрика; (g) отказ submit A в рантайме → offload выключается на сессию + fallback на сегодняшний одно-submit путь (код fallback-ветки сохраняется — компромисс §6.3); (h) честная оценка выигрыша SPEC §7.1 (−0.2…+1.5 мс) принята; ветка — самая рискованная, acceptance по §3.3.6.

**Pacing-mode-агностичность всех трёх методов (требование пользователя, проверено по коду):**

| Механизм | Код | Влияние трёх методов |
|---|---|---|
| `zero_lag`: gate=1 всегда | 2937–2938 | composite/pre/copy исполняются **каждый кадр** (gate лишь масштабирует residual через `w_mot` в шейдере 137–149). Ни один из трёх методов не читает `pacing_mode` и не пропускает кадры → поведение идентично auto по структуре конвейера |
| `coherent_1f`: gate по свежести слота | 2939–2940 | то же |
| `auto`: gate по fresh/lockstep/over-FPS | 2941–2943 | то же |
| Ветка `!has_ready` (голодание/демон офлайн) | 2950–2954 | `use_cur_only_ds` + gate=1; composite исполняется; все три метода работают поверх этого без изменений (снимок: init_skip-ветка не тронута; compute-queue: submit A исполняет comp с `comp_ds_cur_only` — легально, virt CONCURRENT) |
| State machine слотов (FREE/GPU_PRE/NPU_BUSY/READY/RETIRING) | 2880–2956, 551 | не изменяется ни одним из трёх методов; compute-queue удваивает только fence-пул (pacing-независимо) |

**Вывод:** три оптимизации не вносят mode-dependent изменений поведения; все три pacing-режима остаются корректными по построению. Требование пользователя «работать должно так же, как и раньше» (в части отображаемого конвейера) выполнено: отображаемый кадр производится тем же полным конвейером (pre → NPU → composite → copy/запись) на каждом кадре в каждом режиме.

### 1.6 Инварианты, обязательные для всех веток (основа reviewer-checklist)

- **INV-1.** Запись в `real_imgs` — только на очереди игры (семья present). Compute-семейство (family 1) не трогает real-образы ни записью, ни ownership-transfer. Формулировка в силе и при пересмотренном критерии §3.3.1 п.1 (rev. 09.12.2026): даже если compute-семья используется приложением (ход 2), все записи слоя в real выполняются только в submit B на очереди игры; real_imgs приложению не видны (игра recebe `virt_imgs`), поэтому его операции на очередях этой семьи их не касаются.
- **INV-2.** Zero per-frame heap allocations в `hooked_QueuePresentKHR` (все новые поля — члены state, аллок на init/создание свопчейна).
- **INV-3.** Single TU, C++17, `-Wall` clean, динамические зависимости только libdl/pthread (флаги сборки SPEC §9.2 / CMakeLists.txt).
- **INV-4.** Никаких runtime-флагов: каждая ветка — ровно один always-on метод; «вкл/выкл» compute-queue = capability-detection + fallback (SPEC §8.2 в части структуры веток).
- **INV-5.** Каждый новый barrier сохраняет существующую sync-структуру кадра (wait-semaphores → запись → signal present_sems → fence retire); любые изменения layout-переходов симметричны (каждый образ входит и выходит из каждого layout-состояния легально).
- **INV-6.** Failure-пути graceful: любая ошибка создания ресурсов/submit → сегодняшнее поведение (fallback/hr-путь/pass-through), без крашей и без «тихих» полурежимов (исключение-ловушка: descriptor-pool у снимка — см. §3.2 шаг 5, явная диагностика).
- **INV-7.** Decky-плагин (`deployment/decky_plugin/`) вне объёма; telemetry-совместимость additive (новые поля не ломают readers с неизвестными полями).
- **INV-8.** Capture/dump-инструментарий остаётся работоспособным на каждой ветке (прямая запись: чтение real; остальные: без изменений семантики).

---

## 2. Прямая запись в образ показа: варианты переработки и открытое решение

### 2.1 Варианты

| Option | Гейт прямой записи | Спецификация | Эмпирика на 890M | Риск |
|---|---|---|---|---|
| **A (рекомендуется)** | `app_format == VK_FORMAT_R8G8B8A8_UNORM` **и** `arrayLayers == 1` **и** offload не активен; всё остальное → hr-путь | Полный conform: идентичный view (F1) + `rgba8`-объявление = точное совпадение со строкой таблицы (F3); UNORM → нет sRGB-конверсии (F6) | Если gamescope/DXVK даёт `R8G8B8A8_UNORM` — direct активен, выигрыш 0.3–0.7 мс; если `B8G8R8A8_*` — direct **никогда** не активируется, ветка = no-op + instrumentation | Минимальный; выигрыш может оказаться нулевым на тестовом стенде (см. §2.2) |
| B | A + `VK_FORMAT_B8G8R8A8_UNORM` (identical-view легален; пара «rgba8-объявление + BGRA-view + `swizzle_bgra=1`» вне таблицы F3) | View-легальность полная (F1); storage-пара «объявление+view» не гарантирована таблицей (conformance-note) | На RADV вероятно работает (широкий формат-охват GFX1150); **обязательно**: validation-прогон (§9.5) + capture-diff против hr-пути (байт-идентичность по построению swizzle) | Средний: на conformant-драйвере теоретически неопределённая storage-пара; компенсируется тем, что ветка always-on только на устройстве пользователя |
| C | Метод отложен; аналитик перерабатывает SPEC §4 | — | — | Потеря ветки в первой итерации; opt/all = снимок + compute-queue |

**Рекомендация:** A как baseline-реализация + **in-branch empirical-проба**: ветка direct-composite логирует фактический `app_format` и решение direct/fallback при каждом создании свопчейна (одна строка stderr, конвенция слоя `[VK_LAYER_LINUX_autosr]`). Если прогон покажет `B8G8R8A8_UNORM` — пользователь принимает решение о расширении гейта до B (правка одной функции-гейта, остальной контракт не меняется). Это превращает открытое решение в итеративный empirical-шаг без риска для остальных веток.

### 2.2 Почему empirical-проба обязательна

Формат свопчейна, который приложение запрашивает у WSI под gamescope 720p-override, зависит от stacks-версий (gamescope/DXVK/Mesa) и **не зафиксирован** в SPEC. `is_supported_sdr_format` (101–109) допускает 8 форматов; вариант A покрывает ровно один из них. Без лога формата результат A/B ветки direct-composite неинтерпретируем («нулевой выигрыш» = «direct не активировался» vs «активировался, но выигрыш в шуме»).

---

## 3. Контракты реализации по веткам

Общие правила для всех контрактов: ветка = worktree `/Users/sergey/pet_projects/nnsr-wt/<branch>` (уже на `69ff3f0`, коммитов нет); один squash-коммит поверх `main`; сообщение коммита ссылается на SPEC-секцию и этот документ по **описательному имени** (например, `opt(fold-snapshot): снимок внутри pre-pass (SPEC §6; ARCH §3.2)`); production-история `main` не трогается до финального решения пользователя. Сборка/деплой/замер — по SPEC §9.2–§9.7 и `~/Linux-Auto-SR/build_tmp/*.sh` на устройстве, локальный оркестратор — `/Users/sergey/pet_projects/nnsr-wt/deploy_branch.sh <branch-suffix>`.

### 3.1 Контракт «прямая запись в образ показа» (direct-composite) — ветка `opt/direct-composite`, SPEC §4

**Статус:** исполним **после решения по форме прямой записи** (§2.1). Контракт написан под вариант A; вариант B = добавление одного формата в гейт (шаг 2). Core-агент может стартовать с вариантом A сразу (валиден при любом исходе).

**Цель:** убрать шаг 7 async-пути (`copyImage` hr→real, cpp:3372–3377, 16.59 MB) — composite-шейдер пишет 1080p напрямую в view swapchain-образа. Ожидаемый выигрыш 0.3–0.7 мс/кадр (SPEC §4.5), **при активном direct-режиме**.

**Изменения структур данных:**

- `SwapchainState` (регион 473–659): добавить `std::vector<VkImageView> real_views;` (размер `img_count`, по умолчанию все `VK_NULL_HANDLE`), `bool direct_dst = false;`, `bool real_has_storage_usage = false;`.
- `DeviceData`: без изменений (в варианте A). В opt/all (слияние с compute-queue) — условие гейта дополняется `!dd.offload_enabled` (§4.2).

**Изменения в коде (порядок = порядок правок в файле):**

1. **`hooked_CreateSwapchainKHR`, каскад создания (2434–2444).** Сегодня: `real_ci.imageUsage |= TRANSFER_DST` (2437) → create (2440) → при ошибке pass-through (2441–2444). Стать:
   - (a) попытка с `real_ci.imageUsage |= TRANSFER_DST | STORAGE`; успех → локальный флаг `storage_ok = true`;
   - (b) при неудаче — сегодняшняя попытка `|= TRANSFER_DST` alone;
   - (c) при неудаче — pass-through `*pCreateInfo` (сегодняшняя ступень 2443).
   - После создания `st` (2447+) записать `st->real_has_storage_usage = storage_ok && should_upscale;`.
   - **Инвариант:** ступени (b)/(c) воспроизводят сегодняшнее поведение 1:1 — регрессия при отказе WSI в STORAGE-usage невозможна.
2. **`init_upscaling_resources` (1317–1701), гейт direct.** После получения `real_imgs` (1328–1331):
   - `direct_eligible = st->real_has_storage_usage && orig_ci->imageFormat == VK_FORMAT_R8G8B8A8_UNORM && (orig_ci->imageArrayLayers == 0 || orig_ci->imageArrayLayers == 1) && !offload_active` (в standalone-ветке последний конъюнкт отсутствует — offload не существует; в opt/all добавляется `!dd.offload_enabled && !st->offload_runtime_disabled`; **вариант B** добавляет `|| orig_ci->imageFormat == VK_FORMAT_B8G8R8A8_UNORM` сюда — единственная правка, меняющая покрытие);
   - Если eligible: создать `real_views[i]` (`format = R8G8B8A8_UNORM` — для варианта B: `= orig_ci->imageFormat`, т.е. идентичный образу; `viewType = 2D`; `usage = STORAGE`; `subresourceRange = {COLOR, 0, 1, 0, 1}`) для всех `img_count`. **Любой** отказ создания → `direct_dst = false` (cleanup уже созданных, fallback на hr-путь, INV-6).
   - Иначе `direct_dst = false` — поведение как сегодня.
   - **Запрещено:** создавать view любого отличного от формата образа формата (F1/VUID-image-01586); создавать STORAGE-view на образе, созданном без STORAGE-usage (ступени (b)/(c) каскада) — именно для этого `real_has_storage_usage`.
3. **Пропуск hr-аллокации при `direct_dst`.** Регион 1419–1451 (`hr_imgs/hr_views/hr_mems`) не выполняется; векторы остаются пустыми (destroy-цикл 1743–1747 пустобезопасен — проверено).
4. **Descriptor binding 2.** В регионе 1595–1635 переменная `img_dst` (1597) при `direct_dst` = `{VK_NULL_HANDLE, real_views[i], GENERAL}` вместо `hr_views[i]`. Запись в `comp_ds[i][s]` binding 2 (1618) и `comp_ds_cur_only[i]` binding 2 (1631) уже использует `img_dst` — отдельных правок нет. **Размер descriptor pool не меняется** (то же число SI-дескрипторов).
5. **Async-путь (3256–3433), при `direct_dst`:**
   - Barrier `to_comp` (3307–3322): третий элемент (hr `UNDEFINED→GENERAL`) заменяется на **real[idx] `UNDEFINED→GENERAL`** (`dstAccess = SHADER_WRITE`). `UNDEFINED` легален: полная перезапись кадра сеткой 120×68×16 = 1920×1088 ≥ 1920×1080 с early-return на границах (шейдер 216/238) — обоснование из SPEC §4.3 п.3 проверено. Остальные два элемента (virt, slot_lr) и membar out_buf — без изменений.
   - Composite dispatch (3346–3351) — без изменений (binding 2 уже = real view).
   - Barrier `pre_cp` (3354–3370): при `direct_dst` — (i) membar in_buf `SHADER_WRITE→HOST_READ` при `s_write >= 0` (как сегодня 3362–3366); (ii) при `show_overlay`: real `GENERAL→TRANSFER_DST` (нужно для `record_osd_copy`, который ожидает TRANSFER_DST — 2843–2848); (iii) **без** hr-элемента, **без** перехода real из UNDEFINED (он уже GENERAL).
   - `copyImage` hr→real (3372–3377) — **пропускается**. `record_osd_copy` (3378) — без изменений.
   - Barrier `post_cp` (3380–3391): real `→PRESENT_SRC`, srcLayout = `TRANSFER_DST` при `show_overlay` (srcAccess `TRANSFER_WRITE`) иначе `GENERAL` (srcAccess `SHADER_WRITE`); virt-элемент без изменений.
   - Итог: −1 copy-команда, −2 layout-перехода real, −1 barrier-элемент; wait/signal/fence-структура submit (3394–3403) не меняется (INV-5).
6. **Sync-путь (3107–3255), при `direct_dst`:** `hr_gen`-барьер (3197–3201) → real `UNDEFINED→GENERAL`; `pre_cp` (3208–3216) → только при `show_overlay` real `GENERAL→TRANSFER_DST`; copy (3218–3223) пропускается; `post_cp` (3226–3237) srcLayout условный (как в async). Sync-режим отладочный, но консистентность держим (дёшево).
7. **Bypass compute-only fallback (3032–3085), при `direct_dst`:** `pre_b` hr-элемент (3040–3044) → real `UNDEFINED→GENERAL`; copy (3065–3070) пропускается; `post_b` (3073–3085) real srcLayout условный. Bypass graphics-ветка (blit, 2997–3031) — **без изменений** (blit не зависит от назначения composite).
8. **Dump/capture (3435–3477), при `direct_dst`:** `dump_hr_image_ppm` (вызов 3454; функция 1762+) читает `real_imgs[idx]` стартовым layout `PRESENT_SRC` (после post_cp; `dump_image_ppm` уже параметризован стартовым layout и 10-bit интерпретацией); capture-ветка 3470–3472: `dump_image_ppm(dd, queue, *st, real_imgs[idx], PRESENT_SRC, HR_W, HR_H, app_format, p_sr)` вместо hr-варианта. Ветка 3473–3475 (bypass-dump) не меняется. **Инвариант INV-8:** тулинг верификации качества остаётся рабочим — это основа capture-diff acceptance.
9. **`destroy_upscaling_resources` (1703–1760):** destroy `real_views` (real_imgs не трогать — они WSI-owned, destroy не layer'у); hr-цикл пустобезопасен.
10. **Инструментальная строка (empirical-проба §2.2):** при создании свопчейна (регион 2456–2460) лог `stderr`: `app_format=%d direct_dst=%d real_storage=%d` (одна строка, конвенция `[VK_LAYER_LINUX_autosr]`). Телеметрию не трогаем.

**Barrier-последовательности «до → после» (async-путь, ядро кадра):**

| Этап | Сегодня | Прямая запись (direct) |
|---|---|---|
| to_comp | virt→SRO, slot→SRO, hr UNDEF→GENERAL, membar | virt→SRO, slot→SRO, **real UNDEF→GENERAL**, membar |
| dispatch comp | →hr | →**real view** |
| pre_cp | membar + hr GEN→TSRC + real UNDEF→TDST | membar (+ при OSD: real GEN→TDST) |
| copy | hr→real (16.59 MB) | **—** |
| post_cp | real TDST→PRESRC, virt SRO→PRESRC | real (TDST\|GEN)→PRESRC, virt SRO→PRESRC |

**Error/fallback paths:** WSI отказал в STORAGE-usage → ступень (b)/(c), `real_has_storage_usage=false` → hr-путь (сегодняшнее поведение); view-создание упало → `direct_dst=false` + cleanup + hr-путь; формат не из гейта → hr-путь; `arrayLayers>1` → hr-путь; в opt/all при активном offload → hr-путь (деградация, подтверждённое правило §4.2).

**Acceptance criteria (informational — решает пользователь по A/B):**

1. Сборка на устройстве по SPEC §9.2 — `-Wall` без warnings.
2. Формат-проба: лог из шага 10 зафиксирован в run-log (какой формат у свопчейна APTI; активен ли direct).
3. Функционально: апскейл активен (telemetry `active=true`, `npu_frames` растёт, `app_res=1280x720`, `out_res=1920x1080`); capture-diff main vs ветка на фиксированных точках — **0 байтовых отличий** (байт-идентичность по построению: тот же шейдер, та же квантизация, отсутствие копирующего преобразования; sRGB-вопрос снят гейтом UNORM).
4. Матрица `vk_swapchain_test_app`: `--srgb`, `--rgb10a2`, `--recreate-midway`, `--pipelined` — зелёная; при 10-bit/sRGB/BGRA-форматах test-app direct **ожидаемо не активен** (fallback) — корректное поведение варианта A, фиксировать в run-log, не баг.
5. Validation layer (`VK_LAYER_KHRONOS_validation`, SPEC §9.5): ноль ошибок, атрибутируемых слою.
6. Производительность (APTI, zero_lag, ≥5 мин steady-state, ≥2 прогона, SPEC §9.4): при активном direct — p50-улучшение ≥ 0.2 мс (порог informational); при неактивном direct (формат вне гейта) — нейтраль (ветка = no-op + лог).
7. Стабильность: alt-tab ×10, resize, daemon-reconnect ×3, 30-мин сессия — без крашей/зависаний; swapchain recreate не роняет `real_views` (destroy/recreate-циклы чистые).

**Manual test steps:** (1) собрать/задеплоить по §9.2; (2) запустить APTI, доиграть до steady-state, снять лог формата; (3) capture main и ветки в одинаковых точках → diff; (4) прогон матрицы test-app; (5) validation-прогон; (6) A/B p50 по §9.4; (7) стресс-прогон §9.5.

**Риски:** WSI-каскад (компенсирован ступенями); DCC-метаданные real-образов при storage-записи (RADV обрабатывает; real никогда не рендерится игрой — только записью слоя; validation-прогон подтверждает); gamescope OUT_OF_DATE-логика (3483–3504) не тронута; нулевой выигрыш при формате вне гейта (известный, приемлемо — вариант B как итерация 2).

### 3.2 Контракт «снимок внутри pre-pass» (fold-snapshot) — ветка `opt/fold-snapshot`, SPEC §6

**Статус:** исполним сразу (три исправления SPEC incorporation-ы: MUTABLE/format-list, descriptor pool, порядок guard в шейдере — §0.1 п.2).

**Цель:** убрать отдельный `vkCmdCopyImage` virt→slot_lr (3299–3304, 7.37 MB + 2 layout-перехода + barrier `cp_pre`): folded pre-pass сам записывает snapshot сырыми u32-битами через storage-изображения. Ожидаемый выигрыш ~0.1–0.3 мс/кадр (SPEC §6.6); качество **байт-в-байт идентично** (r32ui путь формат-агностичен, F6).

#### 3.2.1 Требования к исходнику шейдера (новый файл)

Новый файл `deployment/gamescope/shaders/cs_autosr_pre_s2d_u8_fold.comp` (база — существующий `cs_autosr_pre_s2d_u8.comp`, читается исполнителем целиком; on-place правка базы **запрещена** — main-шейдер остаётся эталоном для diff):

1. **Bindings (set=0):**
   - 0: `layout(binding = 0) uniform sampler2D u_src_lr;` — как сегодня (UNORM-view virt, S2D-квантование через `texelFetch`);
   - 1: `layout(binding = 1, writeonly) buffer u_npu_in { uint data[]; };` — как сегодня (S2D-упаковка в `in_buf`);
   - 2: `layout(binding = 2) writeonly uniform highp uimage2D u_snap_dst;` — приёмник snapshot (slot_lr raw);
   - 3: `layout(binding = 3) uniform highp uimage2D u_src_raw;` — сырые биты virt-образа (источник snapshot, loadable).
   Формат-квалификатор объявлений bindings 2–3: `layout(r32ui)` (точное совпадение с таблицей SPIR-V Image Format Compatibility, F3: `R32ui` ↔ `R32_UINT`).
2. **Grid:** `local_size_x = 16, local_size_y = 16, local_size_z = 1`; dispatch 80×45 WG = ровно 1280×720 потоков (SPEC §6.2). Push constants — **существующие `PrePushConsts` (24 B), без изменений** (`static_assert` в cpp:59–66 не ломается).
3. **Структура main (критично — исправление §0.1 п.2c):**
   - вычислить `(x, y) = gl_GlobalInvocationID.xy`;
   - **сначала snapshot (все 921 600 потоков):** `imageStore(u_snap_dst, ivec2(x, y), imageLoad(u_src_raw, ivec2(x, y)));` — **до** существующего guard-а строки 35 (`gx >= w_u32 || y_lr >= 360 → return`); guard переносится/переформулируется так, чтобы он завершал S2D-секцию, а не выходил из потока до snapshot-store;
   - **затем S2D-секция** только при `x < 160 && y < 360` (160×360 потоков × 4 S2D-пикселя = 640×360 — ровно S2D-сетка): существующая логика fast path `r == 2 && luma_only` (строки 40–59 базы: 2×2 `texelFetch`, `quant_u8` 26–29, коалесцированные stores) — **без изменений semantics**;
   - defensive bounds-check для snapshot (`x < LR_W && y < LR_H`) опционален (grid точный), но при наличии — до imageLoad.
4. **Формат-агностичность:** r32ui load/store не имеет sRGB/float-семантики (F6) → один .spv покрывает 8-bit/10-bit/sRGB/UNORM; отдельного 10-bit-варианта fold-шейдера **не требуется** (SPEC §9.2 шаг 4).
5. **Запреты:** не менять bindings 0/1 и S2D-математику (иначе ломается byte-identity NPU-входа); не добавлять push-константы; не вводить defines/варианты компиляции.

#### 3.2.2 Компиляция на устройстве и требование к .spv в git

- **Команда компиляции (на устройстве, паттерн `scripts/test_vklayer_local_wsl.sh:33–38`):**
  `glslangValidator -V --target-env vulkan1.2 cs_autosr_pre_s2d_u8_fold.comp -o cs_autosr_pre_s2d_u8_fold.comp.spv`
  (glslangValidator на устройстве доступен; final .spv должен быть собран этой же командой, что и остальные .spv репозитория).
- **ТРЕБОВАНИЕ COMMIT:** ветка обязана содержать в git **оба** файла: `cs_autosr_pre_s2d_u8_fold.comp` (исходник) и `cs_autosr_pre_s2d_u8_fold.comp.spv` (артефакт). Конвенция репозитория проверена: все существующие шейдеры закоммичены парами `.comp` + `.comp.spv` (`git ls-files deployment/gamescope/shaders/`). Деплой: .spv scp-ится отдельно в `~/Linux-Auto-SR/repo/deployment/gamescope/shaders/` (слой грузит по `shader_path`, cpp:324–332; SPEC §9.2 шаг 4; бэкап оригиналов .spv обязателен).
- **Имя файла в коде:** `init_upscaling_resources` (1319) грузит `shader_path("cs_autosr_pre_s2d_u8_fold.comp.spv")` — always-on замена (INV-4: никаких runtime-флагов/env-переключений шейдера).

#### 3.2.3 Изменения в коде слоя

1. **`virt_imgs` (создание 1344–1364):**
   - `ici.usage` (1357): добавить `VK_IMAGE_USAGE_STORAGE_BIT` (итог: `orig_ci->imageUsage | SAMPLED | TRANSFER_SRC | STORAGE`);
   - **MUTABLE_FORMAT всегда** (исправление §0.1 п.2a): `ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` unconditional (сегодня — только при `need_mutable`, 1338–1349); `ici.pNext = &fmt_list` всегда (при `dd.has_image_format_list`);
   - `fmt_list` (1340–1342) расширить до `{unorm_equivalent(f), srgb_equivalent(f), VK_FORMAT_R32_UINT}` с дедупликацией (при `unorm_eq == srgb_eq` — 2 уникальных; R32_UINT ни с чем не совпадает → итог 3 или 2 записи). **Проверка VU:** формат самого образа (`orig_ci->imageFormat`) обязан входить в список — он равен `unorm_equivalent` или `srgb_equivalent` по построению хелперов 123–135 ✓.
2. **`slot_lr_imgs` (создание 1382–1417):** те же три правки (usage += STORAGE к 1399; MUTABLE+list всегда; формат образа slot_lr тот же, что у virt — R32_UINT-view совместим по 32-битному классу, F2).
3. **Новые views** (рядом с существующими 1374–1379 / slot-views): `virt_raw_views[i]` и `slot_lr_raw_views[s]` — `format = VK_FORMAT_R32_UINT`, `usage = VK_IMAGE_USAGE_STORAGE_BIT`, `viewType = 2D`, `subresourceRange = {COLOR, 0, 1, 0, 1}`. Члены `SwapchainState`: два вектора `VkImageView`. Отказ создания → `return false` (graceful native fallback 2466–2479) + stderr WARN с именем ресурса.
4. **`pre_dsl` (1544–1551):** 4 bindings: `{0, COMBINED_IMAGE_SAMPLER}, {1, STORAGE_BUFFER}, {2, STORAGE_IMAGE}, {3, STORAGE_IMAGE}` (stage COMPUTE).
5. **Descriptor pool (1582–1589) — исправление §0.1 п.2b (обязательно):** счётчик `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` сегодня `total_pairs + img_count` (1585); fold-пре-сеты добавляют по 2 SI каждый → новый счётчик **`3*total_pairs + img_count`**. `maxSets` (1588) и счётчики CIS/SB — без изменений. **Явная диагностика:** при неуспехе `create_dpool`/`alloc_ds` (1602) — stderr WARN «descriptor pool/alloc failed (fold-snapshot sizing?)» перед `return false` (иначе failure-режим тихий: INV-6).
6. **Запись `pre_ds[i][s]` (1609–1613):** два новых `VkWriteDescriptorSet`: binding 2 = `{VK_NULL_HANDLE, slot_lr_raw_views[s], GENERAL}`, binding 3 = `{VK_NULL_HANDLE, virt_raw_views[i], GENERAL}`, тип `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`; массив writes 2→4, `update_ds(dd.device, 4, ...)`.
7. **Загрузка шейдера (1319):** имя файла → `cs_autosr_pre_s2d_u8_fold.comp.spv` (missing-файл → существующий graceful fallback 1322–1326; деплой-процедура гарантирует наличие, §3.2.2).
8. **Grid (2973):** `pre_gx = (LR_W + 15) / 16; pre_gy = (LR_H + 15) / 16;` → 80×45 (сегодня вычисляется от `ack_snap.lr_w/lr_h` = S2D-размеры 640×360 → 10×23). Использовать константы `LR_W`/`LR_H` (50–51), не ack-снапшот (snapshot grid привязан к разрешению virt-образа, а не к S2D).
9. **Barrier-перестройка async-пути (SPEC §6.4):**
   - **Barrier 1 (объединяет cp_pre 3284–3297 + to_comp 3307–3322; заменяет их обе):** virt[idx] `PRESENT_SRC→GENERAL` (dstAccess `SHADER_READ` — **архитекторская поправка к SPEC:** virt в fold-проходе только читается (sampling + imageLoad), `SHADER_WRITE` не выставлять; srcAccess 0 — обосновано game-семафором, как сегодня 3286); slot_lr[s_write] `SHADER_READ_ONLY→GENERAL` (dstAccess `SHADER_WRITE`; srcAccess 0 — легально по state machine: слот FREE только после retire всех прошлых использований, та же логика что в сегодняшнем cp_pre 3291); hr[idx] `UNDEFINED→GENERAL` (`SHADER_WRITE`); membar out_buf `HOST_WRITE→SHADER_READ` (3280/3321–3322 — переносится целиком). Stages: src `COMPUTE|TRANSFER|HOST` → dst `COMPUTE`.
   - **Удалить:** barrier `cp_pre` и snapshot-copy (3299–3304) как отдельные сущности (копию заменяет imageStore внутри dispatch).
   - **Dispatch fold-pre** (grid 80×45, `pre_ds[idx][s_write]`) — на месте сегодняшнего 3324–3328.
   - **Barrier 2 (новый, между pre и composite — обязателен):** slot_lr[s_write] `GENERAL→SHADER_READ_ONLY` (`SHADER_WRITE→SHADER_READ`), stages `COMPUTE→COMPUTE`. Причина: composite сэмплит snapshot через `slot_lr_views[s]` (descriptor layout `SHADER_READ_ONLY`, 1605).
   - Composite dispatch (3346–3351) — без изменений (binding 0 slot в `SHADER_READ_ONLY` ✓; binding 3 virt в `GENERAL` — sampling из GENERAL легален ✓).
   - Ветка `init_skip` (3329–3344) — **без изменений** (virt→`SHADER_READ_ONLY`, hr→`GENERAL`; slot не задействован; `comp_ds_cur_only` не зависит от slot_lr).
   - Одноразовый init slot_lr (3266–3278) — без изменений (`SHADER_READ_ONLY`).
   - `pre_cp` (3354–3370) — без изменений (hr `GENERAL→TRANSFER_SRC`, real `UNDEFINED→TRANSFER_DST`, membar in_buf).
   - `post_cp` (3380–3391): virt-элемент — srcLayout **`GENERAL`** (вместо `SHADER_READ_ONLY`), srcAccess `SHADER_READ` (composite сэмплил virt; записи в virt не было) → `PRESENT_SRC`; real-элемент без изменений.
10. **Sync-путь (3107–3255) — обязательное зеркало** (shared pre_pipe/pre_ds/pipelines делают неполную правку недопустимой): barrier `copy_pre` (3126–3139) заменить на объединённый (virt `PRESENT_SRC→GENERAL` SHADER_READ; slot_lr[s_pre] `SHADER_READ_ONLY→GENERAL` SHADER_WRITE); copy (3141–3146) удалить; dispatch pre (3160–3163) — без изменений (grid уже общий); в начале c2 (перед/вместе с mb_in 3196–3201) добавить barrier slot_lr `GENERAL→SHADER_READ_ONLY` (COMPUTE→COMPUTE); остальное sync-пути (hr_gen 3197–3201, pre_cp 3208–3216, copy 3218–3223, post_cp 3226–3237) — без изменений. Sync-режим отладочный, но обязан оставаться валидным (INV-6).
11. **Bypass-путь (2992–3106), capture/dump (3435–3477):** без изменений (bypass не трогает slot_lr/pre; capture читает virt/hr как сегодня).
12. **`destroy_upscaling_resources` (1703–1760):** destroy новых views рядом с существующими циклами.
13. **Telemetry:** без новых счётчиков (ветка перформансная, не наблюдаемая; существующие счётчики/trace-колонки семантику не меняют).

**Barrier-последовательности «до → после» (async, s_write≥0):**

| Сегодня | Снимок внутри pre-pass |
|---|---|
| cp_pre (2 образа) → copy 7.37 MB → to_comp (3 образа + membar) → pre (10×23) → comp → pre_cp → copy 16.59 MB → post_cp | **Barrier 1** (virt→GENERAL, slot→GENERAL, hr→GENERAL, membar) → **fold-pre (80×45, snapshot+ S2D одним dispatch)** → **Barrier 2** (slot→SHADER_READ_ONLY) → comp → pre_cp → copy 16.59 MB → post_cp |

Итог: −1 copy-команда, −2 layout-перехода (virt/slot_lr), 4 barrier-группы как сегодня (объединённая + новая между pre/comp), +3.69 MB записи, слитой в существующий dispatch.

**Error/fallback paths:** отказ создания образа/view/pool/DSL/pipeline → `init_upscaling_resources` false → graceful recreate 720p native (2466–2479) + WARN (шаг 5); missing .spv → fallback 1322–1326; на устройстве ветка без .spv = апскейл выключен — деплой-чеклист SPEC §9.2 шаг 4 обязателен.

**Acceptance criteria (informational — решает пользователь по A/B):**

1. Компиляция fold-шейдера на устройстве без errors/warnings; .spv закоммичен (пары `.comp`+`.spv`, конвенция репо).
2. **Capture-diff = 0 байт**: `LINUX_AUTOSR_CAPTURE_DIR` main vs ветка на фиксированных точках — 1080p-кадры байт-идентичны (snapshot по построению r32ui-identity; S2D-логика не менялась).
3. Матрица test-app: `--rgb10a2` зелёный (r32ui путь формат-агностичен — ключевая проверка), `--srgb`, `--pipelined`, `--recreate-midway`; validation layer — ноль ошибок, атрибутируемых слою.
4. Производительность (APTI, zero_lag, SPEC §9.4): p50 ≥ +0.05 мс либо нейтраль ±0.1 мс (шум — SPEC §6.6 честно предупреждает: на APTI выигрыш может утонуть; ценность ветки — в opt/all).
5. Стабильность SPEC §9.5 полностью (вкл. daemon-reconnect: init_skip-ветка не тронута; 30 мин; alt-tab/resize).

**Manual test steps:** (1) компиляция .comp на устройстве; (2) сборка слоя (SPEC §9.2) + scp .spv (бэкап оригиналов); (3) APTI zero_lag прогон + capture-diff; (4) test-app матрица + validation; (5) стресс SPEC §9.5; (6) p50 A/B ≥2 прогона.

**Риски:** (a) семантика нового шейдера — компенсация: capture-diff 0 байт + validation; (b) virt в `GENERAL` между кадрами (игра рендерит в virt со своим layout-менеджментом) — RADV уже проявляет лояльность в production (слои-барьеры 3287/3386 работают сегодня), validation-прогон подтверждает; (c) увеличенный grid 80×45: 87.5% потоков делают только snapshot-store — bandwidth-bound, divergent-кода внутри warp нет (SPEC §6.5); (d) ошибка sizing pool → тихий fallback — компенсировано шагами 5/6 (WARN + точный счётчик); (e) sync-путь — обязательное зеркало (шаг 10), иначе невалидное состояние при `LINUX_AUTOSR_SYNC=1`.

**Эратум по итогам ревью (09.12.2026, ветка opt/fold-snapshot; обязательно для merge в opt/all):** формулировка шага 9 «binding 3 virt в `GENERAL` — sampling из `GENERAL` легален» покрывает только допустимость самого доступа (layout входит в список допустимых для CIS), но правило «Image Layout Matching Rules» дополнительно требует **точного соответствия** layout'а дескриптора фактическому layout'у образа (VUID-vkCmdDispatch-imageLayout-00344; единственное исключение — depth/stencil single-aspect; исключения для `GENERAL` нет). Следствия для fold-ветки (реализованы в ветке): (1) `pre_ds` binding 0 объявляется с layout `GENERAL` (pre_ds биндится только в fold-ветке, где virt = GENERAL); (2) в Barrier 2 добавляется элемент virt `GENERAL→SHADER_READ_ONLY` (тот же вызов, COMPUTE→COMPUTE) — composite сэмплит virt из SRO, существующие SRO-дескрипторы comp_ds/comp_ds_cur_only совпадают во всех комбинациях; (3) `post_cp` async и sync — безусловный virt `SHADER_READ_ONLY→PRESENT_SRC`; (4) sync-зеркало: тот же virt-элемент в c2-барьере. Переходы virt на кадр: PRESENT_SRC→GENERAL→SRO→PRESENT_SRC (3 перехода, как на main); выигрыш метода (удаление copy + cp_pre) сохраняется. Также: raw-views virt/slot_lr создаются с `usage = VK_IMAGE_USAGE_STORAGE_BIT` (шаг 3 буквально). **Правило для merger'а:** при слиянии opt/all объединённый Barrier 2 обязан включать virt-элемент GENERAL→SRO; формулировка контракта §3.3.4 про «structure 3282–3351 без изменений» в opt/all относится к standalone-видy, в merged-коде секция снимка — из §3.2 с эратумом.

### 3.3 Контракт «вынос на compute-очередь» (compute-queue) — ветка `opt/compute-queue`, SPEC §7

**Статус:** исполним сразу; самая рискованная ветка (SPEC §7.1: ожидаемый диапазон −0.2…+1.5 мс/кадр; на полностью GPU-bound задаче — около нуля). В opt/all включается по подтверждённому правилу исключения (§4.3).

**Rev. 09.12.2026 (эмпирическое опровержение допущения дизайна).** Ветка реализована и закоммичена (`45035c2`, ревью пройдено), но на целевом стеке («Рогалик», APTI «Рогалик», DX11/DXVK через gamescope WSI) вынос не включается — оптимизация no-op. Причина: допущение §3.3.1 п.1 «compute-семья приложением не используется» неверно для DXVK-игр — `enableQueues()` (`src/dxvk/dxvk_device_info.cpp`, doitsujin/dxvk) всегда включает compute-семью как transfer-очередь: transfer-семья = первая с флагами `(G|C|T)==T` (не найдена) → fallback `transfer = computeQueue` = f1, `enableQueue(transfer)` добавляет f1 с `queueCount = index + 1 = 1`; очередь реально используется (`dxvk_adapter.cpp`: `deviceQueues.transfer = getDeviceQueue(...)` — transfer-операции DXVK). Диагностика на устройстве: `hooked_CreateDevice` видит device с двумя семьями (`app_qis=2 fam0 fam1`; раскладка f0=G|C|T|S ×1, f1=C|T|S ×4, f2=VIDEO_DECODE, f3=VIDEO_ENCODE, f4=S), скан по старому правилу отсевает f1 как «используемую приложением» → `offload disabled: no dedicated compute queue family`. Это не баг реализации (код честно исполняет критерий) — опровергнуто допущение SPEC §1.1 (приложение использует только fam0): **вынос был невозможен для любой DXVK-игры на этом устройстве**. Критерий пересмотрен на двухходовой (§3.3.1 п.1); механизм хода 2 — расширение копии QI приложения — продиктован спецификацией: добавить второй QI той же семьи нелегально (VUID-VkDeviceCreateInfo-queueFamilyIndex-02802 — уникальность комбинации `(queueFamilyIndex, flags)`; VUID-VkDeviceQueueCreateInfo-queueCount-00382 — предел `queueCount`). Инварианты INV-1 (§1.6), sharing-матрица (§3.3.2), retry-каскад (§3.3.1 п.3), правило исключения (§4.3) и acceptance-пороги не изменены.

**Цель:** снять pre-pass + snapshot + composite (~32 MB трафика, 2 dispatch'а) с present-очереди игры на собственную compute-очередь слоя (family 1: 4×`COMPUTE|TRANSFER` — либо dedicated-семья, не используемая приложением, либо следующая свободная очередь семьи, уже используемой приложением; очередь слоя всегда отдельна от всех очередей приложения, но на уровне семьи может быть с ней разделена), разделив кадр на два submit (A — offload-очередь; B — очередь игры: hr→real copy + OSD + present-зависимости). Метод pacing-mode-агностичен: гейтированные кадры любого режима выполняются полным конвейером в submit A (пропусков pre/NPU нет — решение пользователя от 09.12.2026).

#### 3.3.1 Capability detection и создание очереди (hooked_CreateDevice, 2120–2303)

1. **Выбор compute-семьи — двухходовой критерий (rev. 09.12.2026).** Среди семей physical device (flags и `queueCount` каждой семьи регистрируются слоем в `hooked_GetPhysicalDeviceQueueFamilyProperties`) — семья `f`, где `(flags & COMPUTE) && (flags & TRANSFER)`:
   - **Ход 1 (dedicated-семья, нулевая конкуренция — сегодняшнее поведение):** `f` **не входит** в список `pCreateInfo->pQueueCreateInfos` приложения (список доступен до 2185). Offload-очередь — индекс 0. На тестовом устройстве (iGPU 890M — единственный GPU проекта) для стека, не включающего compute-семью, это family 1 (SPEC §1.1).
   - **Ход 2 (семья, общая с приложением, со свободной очередью — обязателен для DXVK-игр):** если ход 1 ничего не нашёл — `f` **входит** в список приложения, имеет для неё QI с `flags == 0` и `idx_app < physical queueCount`, где `idx_app` = сумма `queueCount` QI приложения по семье `f` (число уже созданных для семьи очередей = следующий свободный индекс). Offload-очередь — индекс `idx_app`. На целевом стеке это family 1: приложение (DXVK) запросило 1 очередь из 4, `1 < 4` — критерий выполнен; graphics-семья f0 приложения в ход 2 выпадает автоматически (physical `queueCount` = 1, `idx_app` = 1, условие `1 < 1` ложно).
   - **Почему ход 2 расширяет копию QI приложения, а не добавляет второй QI той же семьи:** VUID-VkDeviceCreateInfo-queueFamilyIndex-02802 требует уникальности комбинации `(queueFamilyIndex, flags)` внутри `pQueueCreateInfos` — QI `(f, flags=0)` при уже существующем от приложения нелегален (ошибка validation; драйвер вправе отказать в `vkCreateDevice`); спецификация также не гарантирует порядок присвоения queue-индексов между несколькими QI одной семьи. Одиночный QI на семью делает индексацию детерминированной: её очереди — индексы 0..`queueCount`−1 (VUID-vkGetDeviceQueue-queueIndex-00385), новая очередь — последняя, `idx_app`. Условие `idx_app < physical queueCount` — это в точности легальность расширенного `queueCount = idx_app + 1 ≤ physical queueCount` (VUID-VkDeviceQueueCreateInfo-queueCount-00382); если приложение запросило все очереди семьи — ход 2 для неё невозможен.
   - Раскладка семейств (flags, `queueCount`, `idx_app`, выбранная семья и индекс) фиксируется в run-log; при нескольких подходящих семьях берётся первая в физическом порядке (детерминированный обход). Крайний случай: если единственная подходящая семья — graphics-семья приложения, ход 2 для неё также легален (offload-очередь — отдельный индекс той же семьи; sharing-матрица дедуплицируется до одной семьи), но выигрыш от разнесения submit'ов не гарантирован — такой выбор помечается в run-log и покрывается measured-отбором (§4.3). Никаких пользовательских флагов (INV-4): on/off = capability detection; если ни один ход не нашёл семью — расширение не выполняется, `offload_enabled=false`.
2. **Расширение `mod_ci` (shallow copy 2185):** локальный `std::vector<VkDeviceQueueCreateInfo> ext_qis` = копия app-списка (память приложения не мутируется); далее в зависимости от хода:
   - **Ход 1:** добавляется `{queueFamilyIndex=offload_qf, queueCount=1, pQueuePriorities=[0.5f]}` — явный нейтральный приоритет на стеке (`nullptr` легален только при включённой feature maintenance12 — VUID-VkDeviceQueueCreateInfo-maintenance12-12535; слой и приложение её не включают). 0.5f: submit B зависит от submit A через S_off — слишком низкий приоритет offload-очереди мог бы её голодить (Queue Priority: «an implementation may allow a higher-priority queue to starve a lower-priority queue»);
   - **Ход 2:** в `ext_qis` находится копия QI приложения для семьи `offload_qf` (`flags == 0`) и в ней: `queueCount += 1`; `pQueuePriorities` → локальный вектор из `queueCount + 1` элементов = приоритеты приложения (без изменений — очереди приложения сохраняют свои приоритеты) + `0.5f` для новой очереди. Массив приоритетов обязан содержать ровно `queueCount` элементов (VUID-VkDeviceQueueCreateInfo-pQueuePriorities-parameter; значения 0..1 — VUID-VkDeviceQueueCreateInfo-pQueuePriorities-00383); массив приоритетов приложения — память приложения, поэтому копируется, а не расширяется на месте. Вектор приоритетов живёт до возврата `next_create` (тот же scope, что и `ext_qis`; CreateDevice — не per-frame, INV-2 не нарушается).
   - `mod_ci.queueFamilyIndexCount` = `ext_qis.size()`; `mod_ci.pQueueCreateInfos = ext_qis.data()`. Векторы обязаны жить до возврата `next_create` (локальная область — ок). Паттерн — тот же, что для вектора extensions (существующий код 2185–2193).
   - Если у QI приложения выбранной семьи `pQueuePriorities == NULL` (возможно только при maintenance12) — ход 2 для этой семьи не выполняется (расширить приоритеты легально нельзя, не подменяя имплицитные значения очередей приложения); если другая семья критерию не соответствует — `offload_enabled = false` (capability detection, INV-4).
3. **Retry-каскад (точка 2189–2193):** `next_create` с расширенным списком; при любом error → retry с `mod_ci`, в котором восстановлены ИСХОДНЫЕ `queueCreateInfoCount`/`pQueueCreateInfos` приложения (extensions слоя сохраняются — иначе `dd.has_dmabuf_export/has_image_format_list` рассогласуются с фактическим device; формулировка исправлена по итогам ревью ветки compute-queue, 09.12.2026); при повторной ошибке → pass-through с исходной `pCreateInfo` (сегодняшнее поведение) → `dd.offload_enabled = false`. Если dedicated-семьи нет — расширение не выполняется вовсе, `offload_enabled=false`. Никаких пользовательских флагов (INV-4): on/off = capability detection.
4. **После успешного создания device:** `dd.get_device_queue(device, offload_qf, offload_idx, &dd.offload_queue)`, где `offload_idx` — вычисленный индекс: **ход 1 → 0** (единственная очередь семьи в device), **ход 2 → `idx_app`** (сумма `queueCount` приложения по семье = индекс свободной очереди: единственный QI семьи создаётся одним `vkCreateDevice` с `queueCount = idx_app + 1`, его очереди индексируются 0..`idx_app` — приложение использует 0..`idx_app`−1, слой — `idx_app`). Новые поля `DeviceData`: `bool offload_enabled`, `uint32_t offload_qf`, `uint32_t offload_idx`, `VkQueue offload_queue`. **В `g_queues` не регистрировать** (эта очередь никогда не presents). Одноразовый stderr-лог: `offload enabled qf=%u idx=%u` либо `offload disabled: <причина>` (причина теперь различает: «нет семьи COMPUTE|TRANSFER» / «семья есть, но все её очереди заняты приложением (`idx_app == physical queueCount`)» / «приоритеты QI = NULL при maintenance12»).
5. **Риск-нода:** (a) некоторые драйверы/игры чувствительны к доп. семьям/очередям на device — acceptance SPEC §9.5 + полный прогон игры (SPEC §7.2 п.5); (b) **конкуренция за аппаратуру семейства в ходу 2:** offload-очередь — отдельный `VkQueue`-handle, но той же физической семьи `f`, queues которой может реально использовать приложение (на целевом стеке DXVK исполняет transfer-операции на f1 queue 0). Конкуренция не по handle-ам (разные индексы → разные очереди, INV-1 и sharing-матрица не нарушаются: запись в real — только submit B на очереди игры), а за вычислительные ресурсы семьи (COMPUTE/TRANSFER-движки): две активные очереди одной семьи делят аппаратные ресурсы и могут конкурировать за execution time / пропускную способность. Влияние — только эмпирически (A/B p50); отбор остаётся measured (правило p50 > 0.1 мс → исключить ветку из opt/all, §4.3 — решение пользователя, не менять). Ход 1 (dedicated-семья, нулевая конкуренция) по-прежнему в приоритете: ход 2 — это fallback, когда dedicated-семьи нет.

#### 3.3.2 Sharing-матрица (init_upscaling_resources; исправление SPEC §7.3 — F4)

| Образ | Сегодня | compute-queue | Обоснование |
|---|---|---|---|
| `virt_imgs[i]` | копируется sharing apps-CI (1358–1362), обычно EXCLUSIVE family 0 | **CONCURRENT {gfx_qf, offload_qf}** | игра рендерит (семья graphics), слой читает (family 1); ownership-transfer каждый кадр дороже выигрыша |
| `slot_lr_imgs[s]` | EXCLUSIVE (1400) | **CONCURRENT {gfx_qf, offload_qf}** — **исправление SPEC** («EXCLUSIVE {1}» неосуществим: у EXCLUSIVE нет списка семейств, а initial ownership = implicit acquisition при первом использовании; mid-session fallback вернул бы работу на family 0 → poison без transfer) | трогается слоём (family 1), но fallback-путь — family 0 |
| `hr_imgs[i]` | EXCLUSIVE (1434) | **CONCURRENT {gfx_qf, offload_qf}** | composite (family 1) пишет; hr→real copy (family 0) читает |
| `real_imgs[i]` | WSI, EXCLUSIVE, семья игры | **без изменений** | INV-1: WSI-образы не трогать с family 1 |
| `in_buf`/`out_buf`/`osd_buf` | EXCLUSIVE, HOST_CACHED GTT | **без изменений** | host-visible; точка синхронизации — fence-wait воркера + submit A/B |

- `gfx_qf` — семья app-очереди с `GRAPHICS`-флагом (из `pQueueCreateInfos` приложения; fallback — первая семья app-списка). Хранить в `SwapchainState` как `uint32_t concurrent_families[2]` (или vector с дедупликацией) — **стабильное хранилище указателей для `pQueueFamilyIndices`** (нельзя указывать на стек/временный vector; член state, аллок на init — INV-2).
- Если apps-CI уже был CONCURRENT со своим списком — взять **union** app-списка + `offload_qf` (не подменять список приложения).
- Создание: `ici.sharingMode = VK_SHARING_MODE_CONCURRENT; ici.queueFamilyIndexCount = 2; ici.pQueueFamilyIndices = st->concurrent_families;` для virt (1358–1362), slot_lr (1400), hr (1434) — только при `dd.offload_enabled`.

#### 3.3.3 Ресурсы: пулы, семафоры, fences

1. **Два command pool:** `pool_present` — существующий (1638 на `dd.compute_qf`; realloc при смене present_qf 2616–2645 — логика не меняется); `pool_offload` — новый: функция-зеркало `alloc_swapchain_command_pool` (1292–1315, включая `set_device_loader_data` 1310–1313) на `offload_qf`; new members: `VkCommandPool pool_offload; std::vector<VkCommandBuffer> cmds_off;` (img_count). Аллоцируется только при `offload_enabled`; при смене present_qf (2616–2645) **не пересоздаётся** (offload_qf неизменна на сессию device), но общий state-reset блока (slot/fence/READY, `slot_lr_init_done=false`) применяется как сегодня.
2. **Семафоры `S_off[idx]`:** массив из `img_count` бинарных семафоров, создаётся параллельно `present_sems` (1650–1655) при `offload_enabled`. Cross-queue wait легален (F7).
3. **Fence-пул удваивается:** размер `2×(img_count + RING_SLOTS)` (1640–1648). `acquire_fence_locked` (2867–2878) берёт **два** Entry под тем же мьютексом (2893–2923): `fidx_pres` (флаг `present_owns` — retire/dump, как сегодня) и `fidx_off` (флаг `pending_owns` — handoff воркеру через `pending_fence_idx`, существующая логика release 1240–1247). Исчерпание любого из двух — graceful как сегодня при `fidx<0` (submit без fence, без retire-трекинга) + WARN.
4. **Воркер (1160–1290):** ожидание pre-pass-fence (1223–1238) переносится с единого frame-fence на **F_off** (`pending_fence_idx`); правило «никогда не продолжать по VK_TIMEOUT» и release-логика 1240–1247 — без изменений; publish READY (1277–1286) и reconnect (1209–1218, 1259–1276) не зависят от очереди — без изменений.
5. **Retire-логика (2748–2834):** не меняется — отслеживает `img_fence_idx` (теперь = F_pres) и `min_inflight_fid` (2829–2834); блокирующий wait того же idx (2790–2792) остаётся на F_pres (present-порядок).
6. **Dump (3435–3450):** `wait_img_fence_for_dump` использует `img_fence_idx` → F_pres → wait завершённого submit B; hr в `TRANSFER_SRC` (pre_cp submit B) — семантика capture не меняется.

#### 3.3.4 Тело кадра: два submit (async-путь 3256–3433, при `offload_enabled && !sync_mode`)

**Submit A — offload-очередь (`dd.offload_queue`), cmd = `cmds_off[idx]` из `pool_offload`:**

- wait: те же game wait-семафоры `pPresentInfo->pWaitSemaphores` / `ws_cnt` / `wait_stages_ptr` (2976–2986, 3395–3397) — cross-family wait бинарного семафора легален (F7);
- одноразовый init-barrier slot_lr (3266–3278) — **переносится сюда** (первое family-1 использование; флаг `slot_lr_init_done` тот же);
- barrier-секция snapshot/pre/comp — **сегодняшняя структура 3282–3351 без изменений по sequence** (cp_pre → copy virt→slot → to_comp + membar → pre dispatch → comp dispatch), но записывается в cmd-buffer family 1. (В opt/all при слиянии со «снимком внутри pre-pass» — объединённый barrier 1 + fold-pre + barrier 2 из контракта §3.2; standalone-ветка сохраняет сегодняшние layouts.) Гейтированные кадры (любой pacing-режим) исполняются этим же полным конвейером — веток по гейту нет;
- ветка `s_write<0` (голодание): init_skip-структура (3329–3344) записывается в submit A как сегодня;
- signal: `S_off[idx]`; fence: `F_off` (`fidx_off`, `pending_owns=true`).

**Submit B — очередь игры (`queue`), cmd = `cmds[idx]` из `pool_present`:**

- wait: `S_off[idx]` (один семафор, stage-mask `COMPUTE|TRANSFER`);
- barrier `pre_cp` (3354–3370: membar in_buf `SHADER_WRITE→HOST_READ` + hr `GENERAL→TRANSFER_SRC` + real `UNDEFINED→TRANSFER_DST`) — family 0; memory-зависимость по in_buf/hr гарантирована wait-на-S_off (binary semaphore signal/wait даёт execution + memory dependency между submit'ами);
- `copyImage` hr→real (3372–3377) — **family 0, INV-1 не нарушается**;
- OSD (3378, `record_osd_copy` — real в TRANSFER_DST ✓);
- barrier `post_cp` (3380–3391: real `TRANSFER_DST→PRESENT_SRC`; virt — srcLayout по состоянию после submit A: standalone = `SHADER_READ_ONLY` (итог to_comp 3307–3311), в opt/all после слияния со «снимком» = `GENERAL`);
- signal: `present_sems[idx]` (3400–3401); fence: `F_pres` (`fidx_pres`; `img_fence_idx[idx] = fidx_pres; img_submitted_fid[idx] = fid` — 3408–3409).

**Publish/pending:** блок 3406–3432 зеркалируется: при успехе submit A — `pending_slot = s_write; pending_fence_idx = fidx_off; pending_owns = true; worker_cv.notify_one()` (3411–3422); при успехе обоих — как сегодня; при ошибке любого — fallback-секция (ниже). `layer_queue_submits` инкрементится **дважды** на кадр (контрольная метрика SPEC §9.4: ×2 при активном offload).

#### 3.3.5 Error/fallback paths

1. **Ошибка submit A в рантайме** (любой `sub_res != VK_SUCCESS`): stderr WARN; `offload_runtime_disabled = true` (новый `std::atomic<bool>` в `SwapchainState`, регион 586–594 — решение на сессию свопчейна; `DeviceData` не мутировать: он копия) → **fallback на сегодняшний одно-submit путь** (существующая запись 3256–3433 сохраняется в коде как fallback-ветка — компромисс §6.3); семафор/fence-букинг fallback-ветки = сегодняшняя логика (3406–3432).
2. **Ошибка submit B:** сегодняшняя обработка (3423–3432: release fence, RETIRING слота); кадр теряется так же, как сегодня теряется failed-submit кадр (WSI/present-логика не меняется).
3. **Отказ создания ресурсов offload** (pool/semaphore на init): offload выключается на свопчейн (`offload_runtime_disabled=true`), путь = сегодняшний single-submit (INV-6). Падение всего init из-за offload-ресурсов **недопустимо**.
4. **Sync-режим (`LINUX_AUTOSR_SYNC=1`):** offload не применяется (guard `!sync_mode`); sync-путь 3107–3255 без изменений.
5. **Bypass-путь (`enabled=0`, 2992–3106):** без изменений (blit/copy на очереди игры; offload не применяется).
6. **Смена present_qf (2616–2645):** существующий full-retire + realloc `pool_present`; `pool_offload`/`cmds_off` переживают (offload_qf константна); state-reset блока применяется целиком (slot/fence/READY/`slot_lr_init_done`) — как сегодня.

#### 3.3.6 Инварианты синхронизации (checklist для reviewer)

- S_A: запись в real только в submit B (family 0) — INV-1.
- S_B: F_off signal-нут **после** всех записей in_buf/out_buf/hr в submit A (program order cmd-buffer + submit semantics); wait F_off воркером до `run_daemon_slot` (даже при VK_TIMEOUT — не продолжать).
- S_C: submit B wait-на-S_off до любого чтения hr/in_buf; present ждёт `present_sems[idx]` (signal submit B) — present-порядок не изменился.
- S_D: retire/dump по F_pres; watermark `min_inflight_fid` (2829–2834) считает F_pres-fences — семантика slot-retirement не изменилась.
- S_E: все barrier real-образов — `VK_QUEUE_FAMILY_IGNORED` (ownership не трогаем); virt/slot/hr — CONCURRENT, ownership-transfer не нужен.
- S_F: zero per-frame heap alloc (новые векторы/флаги — члены state).

**Acceptance criteria (informational — решает пользователь по A/B; правило исключения §4.3):**

1. Сборка `-Wall` clean; лог `offload enabled qf=%u idx=%u` (на целевом стеке — `qf=1 idx=1`, ход 2; или корректная причина отключения) в run-log.
2. **Байт-идентичность:** capture-diff main vs ветка = 0 байт (те же шейдеры, те же данные, тот же порядок; SPEC §7.6).
3. Offload активен: `layer_queue_submits ≈ 2 × число present` (SPEC §9.4 sanity) либо корректно disabled (fallback) без крашей.
4. Производительность (APTI, zero_lag, SPEC §9.4, ≥2 прогона): p50-улучшение ≥ 0.3 мс **или** нейтраль (регрессия ≤ 0.1 мс) при доказанной стабильности — данные для решения по исключению из opt/all (§4.3).
5. Матрица test-app (`--rgb10a2`, `--srgb`, `--pipelined`, `--recreate-midway`) + validation layer — ноль ошибок, атрибутируемых слою (focus: cross-queue sync, layout-переходы CONCURRENT-образов).
6. Стабильность SPEC §9.5 полностью + фокус: daemon-reconnect посреди рана ×3 (воркер/F_off-логика), 30 мин сессии (fence-пул не исчерпывается: 2×(img_count+RING_SLOTS)), alt-tab/resize (realloc-блок 2616–2645 с offload-состоянием).

**Manual test steps:** (1) деплой; (2) APTI zero_lag прогон + проверка `layer_queue_submits` ×2 в telemetry; (3) capture-diff vs main; (4) test-app матрица + validation; (5) daemon-reconnect ×3 посреди рана; (6) стресс SPEC §9.5 + 30 мин; (7) p50 A/B ≥2 прогона; (8) при регрессии > 0.1 мс — зафиксировать для исключения из opt/all (§4.3).

**Риски:** (a) драйвер отказывает в расширенном `queueCreateInfos` — retry-каскад §3.3.1 п.3 → offload disabled, поведение = сегодняшнее; (b) cross-queue sync баги (corruption/зависание) — минимальная двухsubmit-структура, validation-прогон, fallback-ветка; (c) CONCURRENT sharing на RADV — только layer-owned образы, WSI не трогаем; (d) +1 submit/+1 семафор на кадр = ~10–40 µs CPU — измеримо A/B; (e) исчерпание fence-пула — удвоенный размер + graceful при `fidx<0`; (f) gamescope/Proton чувствительность к доп. семьям — низкий риск (WSI использует только свои очереди), полный прогон SPEC §9.5; (g) конкуренция за аппаратуру семейства в ходу 2 (DXVK-transfer'ы на f1 queue 0 против submit A на f1 queue 1) — честная цена пересмотра критерия (§3.3.1 п.5b): величина измеряется только A/B (§4.3), корректность гарантирована раздельными handle'ами очередей, двухsubmit-структурой (§3.3.4) и CONCURRENT-sharing (§3.3.2).

---

## 4. План integration в `opt/all` (обновлён решением пользователя от 09.12.2026)

### 4.1 Порядок слияния и приоритеты (адаптация SPEC §8.3 без отклонённого blit-метода)

Порядок (от наименее инвазивного к наиболее инвазивному), каждый merge = merge-коммит в `opt/all` (ветка существует на `69ff3f0`):

1. `opt/fold-snapshot` — локальная правка (шейдер + snapshot-секция + barrier'ы async/sync).
2. `opt/direct-composite` — назначение composite + удаление copy; текстуально пересекается со «снимком» в barrier-регионе.
3. `opt/compute-queue` — реструктуризация submit/очередей; видит финальное тело кадра.

**Приоритет разрешения конфликтов в `hooked_QueuePresentKHR` (сверху вниз):**

1. **compute-queue** — внешний слой: выбор очереди и топология submit A/B. При конфликте с назначением прямой записи побеждает compute-queue (прямая запись деградирует до hr — §4.2).
2. **fold-snapshot** — snapshot/pre-pass секция: folded pre вместо copy; объединённый barrier 1 + barrier 2.
3. **direct-composite** — composite-секция: `direct_dst` при легальности гейта (§3.1 шаг 2, включая `!offload_active`) и выключенном offload; иначе hr-intermediate + copy внутри submit B.

Правило текстовых конфликтов: позднее вливаемая ветка адаптируется к ранее влитой в своей зоне; при семантическом конфликте — приоритет выше; **любой merge, изменивший barrier-структуру, обязан пройти сборку `-Wall` clean + validation-прогон (SPEC §9.5) до следующего слияния**.

### 4.2 Логика деградации прямой записи (direct-composite × compute-queue — подтверждённое правило пользователя)

В merged-коде гейт прямой записи (§3.1 шаг 2) дополняется: `&& !dd.offload_enabled && !st->offload_runtime_disabled`. Обоснование: direct-запись пишет в `real_views` (WSI-образ, EXCLUSIVE на present-семье, INV-1); composite при активном offload исполняется на family 1 → писать в WSI-образ не может. При активном offload прямая запись автоматически деградирует до hr-intermediate (copy hr→real внутри submit B) — **без явного флага, без ветвления поведения пользователя**: `direct_dst=false` есть частный случай сегодняшнего fallback-гейта. Последствие для ожиданий: **при работающем offload прямая запись в opt/all дремлет** (её выигрыш 0.3–0.7 мс не получается); при исключённом compute-queue (§4.3) — активна.

### 4.3 Правило исключения compute-queue (подтверждено пользователем)

Если автономный A/B ветки compute-queue покажет регрессию p50 > 0.1 мс (относительно main, SPEC §9.4/§9.6) — compute-queue **исключается** из финального merge: `opt/all` = fold-snapshot + direct-composite (ветка остаётся в истории как эксперимент). Если включается — opt/all наследует её риск-профиль и acceptance (§3.3.6) целиком.

### 4.4 Зоны конфликтов и кто побеждает (рабочая шпаргалка merger'у)

| Регион cpp | Конфликтующие ветки | Разрешение |
|---|---|---|
| async-путь 3256–3433 (тело кадра) | все 3 | compute-queue-разрезка на submit A/B (внешний слой) → внутри: fold-snapshot barrier-секция → direct-composite назначение/copy-пропуск |
| init: создание образов 1344–1451 | direct-composite (real_views, пропуск hr), fold-snapshot (MUTABLE/list/usage/views), compute-queue (sharing) | юнион всех трёх: usage+flags+sharing независимы; real_views только у direct-composite; raw-views только у fold-snapshot |
| descriptor pool/DSL 1544–1589 | fold-snapshot (pre_dsl 4 bindings, SI-счётчик), direct-composite (img_dst → real_views) | fold-snapshot: размер пула/DSL; direct-composite: только переменная `img_dst` (1597) |
| present-проlogue 2614–2645 | compute-queue (pool_offload, state-reset) | compute-queue-логика + сброс offload-состояния |
| slot capture/gate 2899–2954 | compute-queue (два fence в acquire) | compute-queue; state machine слотов и гейтинг не изменяются (pacing-агностичность, §1.5) |
| worker 1160–1290 | compute-queue (F_off) | compute-queue |
| sync-путь 3107–3255 | fold-snapshot, direct-composite | fold-snapshot-зеркало (шаг 10 §3.2) + direct-composite-правила (оба независимы секционно) |
| capture/dump 3435–3477 | direct-composite (real вместо hr) | direct-composite-адаптация; остальные — без изменений |
| telemetry 848–940 | — (счётчик `blit_frames` вне scope — метод отклонён) | без изменений |
| CreateDevice 2120–2303 | compute-queue | только compute-queue |
| CreateSwapchain 2434–2444 | direct-composite (usage-каскад) | только direct-composite |

### 4.5 Acceptance opt/all (SPEC §9.6, informational)

1. Юнион функциональных критериев всех включённых веток; capture-diff компонент «снимок» и «прямая запись» = 0 байт.
2. Производительность: zero_lag основной прогон; **обязательные дополнительные прогоны opt/all в `auto` и `coherent_1f`** (подтверждённое требование: все три pacing-режима остаются корректными); sanity счётчиков (SPEC §9.4): `layer_queue_submits` ×2 (compute-queue, если включён), `npu_frames/total_frames` соответствует режиму.
3. Стабильность SPEC §9.5 полностью (все сценарии на merged-сборке, во всех трёх pacing-режимах — не менее краткого прогона).
4. Прогон матрицы test-app + validation layer на merged-сборке.

### 4.6 Ожидаемая итоговая конфигурация (честные ожидания)

- **compute-queue включён (offload активен):** выигрыш ≈ «снимок» (~0.1–0.3 мс) + эффект co-scheduling compute-queue (−0.2…+1.5 мс, эмпирика); прямая запись дремлет (§4.2).
- **compute-queue исключён (§4.3):** выигрыш ≈ «снимок» + «прямая запись» (~0.3–0.7 мс при активном direct-гейте) = ~0.4–1.0 мс при zero_lag.
- **Важно для ожиданий пользователя:** отклонённый blit-метод (SPEC §5) был единственным рычагом порядка ~1.0–2.0 мс на gated-кадрах; без него детерминированный выигрыш трёх оставшихся методов меньше замера ΔX≈2.09 мс (ON p50 13.81 / OFF 11.72 мс). Оставшиеся методы не меняют отображаемую картинку (требование пользователя) — это осознанный размен «качество/скорость», зафиксированный решением от 09.12.2026.

---

## 5. Валидация параллелизации и план для core-агентов

### 5.1 Параллельно ли 3 core-агента? — Да

- Все 3 ветки — независимые одно-методные изменения над **одной базой** `69ff3f0`; worktree-каталоги существуют и чисты (проверено `git worktree list` 09.12.2026: `/Users/sergey/pet_projects/nnsr-wt/{direct-composite,fold-snapshot,compute-queue,all}` все на `69ff3f0`, коммитов нет). Рантайм-состояния не пересекаются: каждая ветка деплоится и измеряется отдельно.
- **Условие для ветки direct-composite:** формально ждёт решения по форме прямой записи (§2.1). Рекомендация: запустить агента сразу с вариантом A (строгий гейт) — он валиден при любом исходе; вариант B — последующая итерация одной строки; вариант C — ветка просто не мёржится в opt/all.
- Единственный общий ресурс — устройство (одна измерительная сессия за раз): device-прогоны координируются оркестратором последовательно (`deploy_branch.sh <branch-suffix>`); на стороне рабочей станции агенты не мешают друг друга (разные worktree).
- Модель/reasoning по AGENTS.md §2: core-агенты — `<модель оркестратора>#low`; каждому передаётся: этот документ (его контракт §3.x + §1 evidence + INV-1…INV-8), SPEC (со ссылкой на исправления §0.1 — аналитик не перезапускается, исправления incorporation-ы в контракты), путь к worktree, конвенция коммита (§5.2).

### 5.2 Коммиты

- Каждая ветка = **один squash-коммит** поверх `main`: сообщение по описательному имени, например:
  - `opt(direct-composite): прямая запись в образ показа (SPEC §4; ARCH §3.1)`
  - `opt(fold-snapshot): снимок внутри pre-pass (SPEC §6; ARCH §3.2)`
  - `opt(compute-queue): вынос на compute-очередь (SPEC §7; ARCH §3.3)`
- fold-snapshot: в коммит входят оба шейдер-файла (`.comp` + `.comp.spv`, конвенция репо проверена).
- Никаких изменений в `deployment/decky_plugin/` (INV-7), никаких runtime-флагов (INV-4), production-история `main` не трогается до финального решения пользователя.

### 5.3 Порядок работ и ревью (по решению пользователя: reviewer на каждую ветку)

1. Три core-агента стартуют параллельно (direct-composite — с вариантом A).
2. По завершении каждой ветки — **отдельный reviewer на ветку** (checklist ниже; итерации исправлений по AGENTS.md §2, не более 3).
3. После ревью всех трёх веток — integration в `opt/all` (§4.1) merger'ом, затем финальное ревью merged-сборки.
4. Device-прогоны (A/B, матрицы) — пользователь вручную, в порядке SPEC §9.4: main → fold-snapshot → direct-composite → compute-queue → all (×3 pacing-режима для all) → контрольный main.

### 5.4 Reviewer checklist

**Общие (все ветки):**
- [ ] INV-1…INV-8 (§1.6) выполнены; записи в real только на очереди игры; zero per-frame alloc; `-Wall` clean; single TU; без новых динамических зависимостей.
- [ ] Нет runtime-флагов/env-переключений метода; failure-пути graceful (INV-6) с наблюдаемостью (WARN-логи).
- [ ] Правки не съехали: line-ref'ы контрактов даны на базе `69ff3f0`; исполнитель сверял якоря перед правкой.
- [ ] Телеметрия additive-совместима; decky-плагин не тронут; поведение всех трёх pacing-режимов не изменилось (pacing-агностичность, §1.5).
- [ ] Сборка на устройстве по SPEC §9.2 без warnings; деплой/откат по §9.2 (бэкапы `.so.bak-<branch>`).

**Пер-веточные ключевые проверки:**
- [ ] **direct-composite:** гейт = идентичный формат образа (F1); STORAGE-view только на образе со STORAGE-usage (`real_has_storage_usage`); каскад usage (a)/(b)/(c) воспроизводит сегодняшнее поведение; capture-diff = 0; лог формата в run-log; 10-bit/sRGB/BGRA → fallback (для варианта A).
- [ ] **fold-snapshot:** MUTABLE+format-list **всегда** + R32_UINT в списке (virt и slot); SI-счётчик pool = `3*total_pairs + img_count`; snapshot-store **до** guard-а; grid 80×45 от `LR_W/LR_H`; barrier 2 (slot GENERAL→SHADER_READ_ONLY) между pre и comp; sync-путь — зеркало; `.comp`+`.spv` в git; capture-diff = 0.
- [ ] **compute-queue:** retry-каскад CreateDevice; sharing CONCURRENT для virt/slot/hr (не EXCLUSIVE{1}!); real/buffers не тронуты; два fence на кадр (F_off→воркер, F_pres→retire/dump); S_off wait в submit B до чтения hr; fallback одно-submit путь сохранён и достижим; `layer_queue_submits` ×2; sync/bypass без offload.

**Integration (opt/all):**
- [ ] Порядок слияния §4.1 и приоритеты соблюдены; каждый merge прошёл build+validation до следующего;
- [ ] Зоны конфликтов §4.4 слиты без потери логики любой ветки; деградация прямой записи при offload (§4.2) работает; правило исключения compute-queue (§4.3) применено по данным A/B;
- [ ] Acceptance §4.5 выполнен, включая прогоны в auto и coherent_1f.

### 5.5 Что НЕ параллелится и почему

- Test-writer/qa — не запускаются (решение пользователя: всё ручное тестирование выполняет пользователь; AGENTS.md §2 — опциональные стадии).
- Device-измерения — последовательно (одно устройство); порядок §5.3 п.4.
- Решение по форме прямой записи (§2.1) — пользователь; не внутри core-агента.

---

## 6. Известные компромиссы (AGENTS.md §1: где / корневая причина / почему нельзя уйти / будущий путь)

1. **Прямая запись ограничена spec-guaranteed гейтом `R8G8B8A8_UNORM`** (на тестовом стенде может оказаться no-op).
   - *Где:* ветка `opt/direct-composite`, гейт в `init_upscaling_resources` (контракт §3.1 шаг 2).
   - *Корневая причина:* VUID-VkImageViewCreateInfo-image-01586 (идентичный формат без MUTABLE_FORMAT) + WSI-образы swapchain создаются без MUTABLE_FORMAT, флаг неотъёмлем из слоя + таблица SPIR-V Image Format Compatibility: `Rgba8` ↔ только `R8G8B8A8_UNORM` (F1/F3).
   - *Почему нельзя уйти сейчас:* любая иная легальная конфигурация view (BGRA-view + rgba8-объявление) вне таблицы совместимости — не guaranteed спецификацией; слой не может создать WSI-образы сам.
   - *Будущий путь:* вариант B (расширение гейта на `B8G8R8A8_UNORM`) после empirical-подтверждения на RADV + validation + capture-diff (итерация 2 той же ветки); далее — exportable/imagefd-схема или WSI с подтверждённой поддержкой mutable/CONCURRENT swapchain-образов.
2. **compute-queue хранит fallback одно-submit путь → дублирование тела async-пути в одной ветке.**
   - *Где:* ветка `opt/compute-queue`, fallback-ветка recording (контракт §3.3.5 п.1).
   - *Корневая причина:* graceful degradation без runtime-флагов (INV-4): рантайм-отказ submit A не должен убивать апскейл; capability detection на CreateDevice неполон.
   - *Почему нельзя уйти сейчас:* без fallback единственная реакция на сбой offload-очереди — потеря кадра/апскейла; дублирование ограничено одной областью кода и исчезает вместе с ветвью compute-queue.
   - *Будущий путь:* удалить fallback после production-проверки compute-queue либо оставить как постоянный capability-fallback (решение пользователя по судьбе веток).
3. **Прямая запись дремлет при активном offload (compute-queue × direct-composite в opt/all).**
   - *Где:* merged-гейт `direct_dst` (§4.2).
   - *Корневая причина:* WSI-образы real EXCLUSIVE на present-семье (INV-1); composite при offload на family 1.
   - *Почему нельзя уйти сейчас:* CONCURRENT-sharing для WSI-образов небезопасен/не определён для WSI-реализаций.
   - *Будущий путь:* будущий путь прямой записи из п.1 (imagefd/export) либо исключение compute-queue из opt/all по правилу §4.3 — тогда прямая запись активна.
4. **fold-snapshot grid 80×45: ~87.5% потоков делают только snapshot-store.**
   - *Где:* fold-шейдер, §3.2.1 п.2–3.
   - *Корневая причина:* единый grid = один dispatch, точное покрытие 1280×720 без divergent-ветвлений внутри warp-критичного S2D-кода.
   - *Почему нельзя уйти сейчас:* двухуровневый grid потребовал бы wave-specialization или второго dispatch (вернул бы barrier, который метод убирает).
   - *Будущий путь:* при профиль-доказательстве bandwidth-bound-ности — wave-specialized kernel или отдельный tiny snapshot-pass.
5. **Отклонённый blit-метод (SPEC §5) был единственным рычагом ~1.0–2.0 мс на gated-кадрах.**
   - *Где:* решение пользователя от 09.12.2026 (§0.2); раздел ожиданий §4.6.
   - *Корневая причина:* требование «отображаемая картинка не должна меняться» исключает замену composite дешёвым blit на гейтированных кадрах.
   - *Почему нельзя уйти сейчас:* это продуктовое решение пользователя, не техническое ограничение.
   - *Будущий путь:* если целевые FPS не будут достигнуты тремя методами — вернуться к продуктовому обсуждению семантики гейтинга (отдельный SPEC-цикл), не нарушая текущего решения.

**Процессная заметка (не компромисс кода):** SPEC содержит три фактические ошибки/пробела (предпосылка прямой записи §3 п.2/§4.2; MUTABLE/format-list/pool у снимка §6.3; «EXCLUSIVE {1}» у compute-queue §7.3). Все три исправлены в контрактах §3.1–§3.3; SPEC-документ остаётся историческим артефактом аналитика, авторитетным для core-агентов является этот документ (§3.x + §1). Метод SPEC §5 исключён из scope решением пользователя — это не ошибка аналитика, а продуктовый выбор.

---

## 7. Что пользователь должен знать до старта core-агентов

1. **Единственное открытое решение — форма прямой записи (§2.1).** Все три core-агента могут стартовать немедленно: direct-composite — с вариантом A (валиден при любом исходе).
2. **Прямая запись может показать нулевой выигрыш на тестовом стенде** — это не баг, а следствие VUID-image-01586: direct активируется только если свопчейн APTI окажется `R8G8B8A8_UNORM`. Ветка логирует фактический формат при первом же запуске — по этому логу принимается решение о варианте B.
3. **Снимок внутри pre-pass без исправлений был бы тихонько мёртв** (descriptor pool undersized → init fail → native 720p fallback без явной причины). В контракт включены пересчёт пула + WARN-диагностика; reviewer проверяет (§5.4).
4. **compute-queue — самая рискованная ветка** (ожидаемый диапазон −0.2…+1.5 мс; на GPU-bound задаче — около нуля). Действует правило исключения: регрессия p50 > 0.1 мс в автономном A/B → исключение из opt/all (§4.3).
5. **Ожидания по FPS — честно (§4.6):** без blit-метода детерминированный выигрыш трёх методов ~0.4–1.0 мс (compute-queue исключён) или «снимок + co-scheduling compute-queue» (включён, прямая запись дремлет). Замеренный разрыв ΔX≈2.09 мс может не закрыться полностью — это размен за стабильность картинки по вашему решению.
6. **Все три pacing-режима проверены на агностичность (§1.5):** оптимизации не меняют поведение `auto`/`coherent_1f`/`zero_lag`; opt/all дополнительно прогоняется в auto и coherent_1f.
7. **Устройство — один ресурс на всех:** измерительные сессии идут последовательно (порядок §5.3 п.4); оркестратор — `deploy_branch.sh <branch-suffix>`.
8. **Пороги приёмки — informational:** финальное решение по каждой ветке вы принимаете вручную по данным A/B.
9. **Состояние репозитория:** документ не закоммичен; production-код не изменялся; `main` @ `69ff3f0` clean; ветки `opt/{direct-composite,fold-snapshot,compute-queue,all}` переименованы, worktree пересозданы, все на базе, коммитов нет. Decky-плагин вне объёма. test-writer/qa не запускаются — всё ручное тестирование выполняет пользователь (матрицы SPEC §9.5 и manual test steps в каждом контракте).

---

## Приложение A. Сборка, деплой, измерение (сводка для core-агентов)

- **Сборка слоя на устройстве** (SPEC §9.2 шаг 3; флаги по `deployment/vulkan_layer/CMakeLists.txt`):
  `g++ -std=c++17 -O3 -Wall -fPIC -shared -fvisibility=hidden -I~/Linux-Auto-SR/repo/deployment/gfx_pipeline ~/Linux-Auto-SR/repo/deployment/vulkan_layer/vk_layer_linux_autosr.cpp -o ~/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so -ldl -lpthread -Wl,-Bsymbolic -static-libstdc++ -static-libgcc`
- **Компиляция шейдера fold-snapshot** (на устройстве; §3.2.2):
  `glslangValidator -V --target-env vulkan1.2 cs_autosr_pre_s2d_u8_fold.comp -o cs_autosr_pre_s2d_u8_fold.comp.spv`
- **Доступ к устройству:** `sshpass -p 1111 ssh deck@xboxallyx.local`; login-shell fish → команды оборачивать `ssh deck@xboxallyx.local "bash -c '...'"`; scp без `~` в путях (AGENTS.md §4).
- **Скрипты на устройстве:** `~/Linux-Auto-SR/build_tmp/{build_layer.sh, deploy_layer.sh, deploy_shaders.sh, measure_window.sh, snap_measure.sh}`; локальный оркестратор: `/Users/sergey/pet_projects/nnsr-wt/deploy_branch.sh <branch-suffix>`.
- **Шейдер-путь слоя:** `LINUX_AUTOSR_SHADER_DIR` или `~/Linux-Auto-SR/repo/deployment/gamescope/shaders` (cpp:324–332); бэкап оригиналов `.spv` перед заменой (fold-snapshot).
- **Замер:** telemetry `~/Linux-Auto-SR/run/telemetry.json` (steady-state средние p50/p95/fps за окно, warmup ≥60 с, окно ≥5 мин, ≥2 прогона, SPEC §9.4); frame-trace CSV через `LINUX_AUTOSR_FRAME_TRACE_PATH`; capture через `LINUX_AUTOSR_CAPTURE_DIR`; матрица стабильности — `vk_swapchain_test_app` + `VK_LAYER_KHRONOS_validation` (SPEC §9.5).
- **Измеренный ground truth (база для ожиданий):** ON = 72.1 FPS, p50 13.81 / p95 15.23 мс; OFF = 83.8 FPS, p50 11.72 / p95 13.23 мс; ΔX ≈ 2.09 мс, uniform additive. Устройство: ROG Xbox Ally X, iGPU 890M (GFX1150) — единственный GPU проекта; family 0 = 1 очередь `GRAPHICS|COMPUTE|TRANSFER|SPARSE`, family 1 = 4 очереди `COMPUTE|TRANSFER|SPARSE_BINDING`. Игра: A Plague Tale: Innocence (752590), DX11/DXVK, 8-bit SDR, gamescope. Конфиг: `zero_lag`, `res_gain=1.5` global / 1.0 per-game, `sharpness=0`, модель демона `s2d_c64b1` (~4.7–6.2 мс async).
- **Верифицированные источники спецификации (09.12.2026):** docs.vulkan.org — refpages `VkImageViewCreateInfo` (VUID-image-01583/01586, pNext-01585), `VkImageFormatListCreateInfo`; chapters `formats` (Format Compatibility Classes, Table 9), `images` (Texel Decode/Encode), `resources` (Sharing Mode — implicit acquisition/poison), `features`; appendix `spirvenv` (Image Format Compatibility table). Локальные копии скачанных страниц: `/private/var/folders/hs/668xdkmj3yz02vdsfqn6yzcr0000gp/T/opencode/vk_*.html`.

---

*Конец документа ARCH. Стадия `architect` завершена: дизайн провалидирован, контракты самодостаточны для core-агентов, единственное открытое решение — форма прямой записи (§2.1). Документ не коммитить до решения пользователя.*
