# SPEC: оптимизация per-frame GPU overhead слоя VK_LAYER_LINUX_autosr

> **Статус:** рабочий документ стадии `analyst`. Не коммитить в production-историю до решения пользователя.
> **База:** `main` @ `69ff3f0` (clean). Все строки кода проверены чтением файлов 09.12.2026.
> **Целевое устройство:** ROG Xbox Ally X (CachyOS Handheld, iGPU Radeon 890M / RADV GFX1150, XDNA2 NPU, демон `linux-autosr-daemon.service`, модель `perf` = `s2d_c64b1`, конфиг пользователя `pacing_mode=zero_lag`, `res_gain=1.5`).
> **Главный файл:** `deployment/vulkan_layer/vk_layer_linux_autosr.cpp` (3615 строк, single TU; включает `deployment/gfx_pipeline/autosr_ipc.h`).

---

## 0. Аннотация

Пользователь сообщает: при включённом апскейлере игра теряет 10–20 FPS; потеря растёт с ростом FPS; MangoHud не показывает перераспределения power/TDP (CPU-ватты не изменились, суммарное потребление почти идентично вкл/выкл). Диагноз (принят как факт, не пересматривается): стоимость — фиксированное аддитивное время X ≈ 1.5–3 мс последовательной GPU-работы, сабмитимой на present-очереди игры внутри `hooked_QueuePresentKHR` до present; present ждёт её по семафору. Потребление плоское, т.к. работа — короткие всплески. Это не vsync-stepping, не насыщение NPU, не uncached host-memory чтение (ринг-буферы используют WB snooped GTT — `find_host_cached_coherent_mem_type`, строки 453–471).

Спецификация описывает четыре изолированные оптимизации (M1–M4), ветки `opt/m1-direct-composite`, `opt/m2-gated-blit`, `opt/m3-fold-snapshot`, `opt/m4-compute-queue` и объединяющую `opt/all`, протокол измерений на A Plague Tale: Innocence, структуру веток и открытые вопросы.

---

## 1. Контекст и принятые факты

### 1.1 Факты устройства (проверены на устройстве 09.12.2026, по брифу задачи)

- iGPU имеет **отдельное compute-only семейство очередей**: family 0 = 1 очередь (`GRAPHICS|COMPUTE|TRANSFER|SPARSE`), family 1 = 4 очереди (`COMPUTE|TRANSFER|SPARSE_BINDING`). Offload работы слоя на compute-only очередь технически возможен.
- Слой задеплоен: `~/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so`; манифест `~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json` указывает на него.
- Сборка на устройстве возможна **без cmake**, одной командой g++ (см. §9.2); `~/Linux-Auto-SR/repo` на устройстве — не git-репозиторий (plain mirror), исходники scp-ятся.
- Демон NPU: systemd user-service `linux-autosr-daemon.service`, активен, сокет `~/Linux-Auto-SR/run/autosr.sock`.
- Тестовая игра: A Plague Tale: Innocence (`~/.local/share/Steam/steamapps/common/A Plague Tale Innocence`).
- Локальный репозиторий (Mac): `/Users/sergey/pet_projects/Decky-NNSR-RU_localized`, `main` @ `69ff3f0`, clean.

### 1.2 Ключевые константы (проверено в коде)

| Константа | Значение | Код |
|---|---|---|
| `LR_W×LR_H` | 1280×720 | cpp:50–51 |
| `HR_W×HR_H` | 1920×1080 | cpp:52–53 |
| `S2D_W×S2D_H` | 640×360 | cpp:54–55 |
| `IN_SLOT_BYTES` | 12·640·360 = **2 764 800 B (2.76 MB)** | cpp:56 |
| `OUT_SLOT_BYTES` | 27·640·360 = **6 220 800 B (6.22 MB)** | cpp:57 |
| `RING_SLOTS` | 5 | autosr_ipc.h:102 |
| `CompPushConsts` | 64 B, `static_assert` | cpp:68–86 |
| `PrePushConsts` | 24 B | cpp:59–66 |

### 1.3 Коррекции к брифу задачи (выявлены при чтении кода)

1. **Grid pre-pass — не «~21×46»**. Фактически (cpp:2973): `pre_gx = ((640>>2)+15)/16 = 10`, `pre_gy = (360+15)/16 = 23` → **10×23 = 230 workgroup'ов** (58 880 потоков).
2. **Запись pre-pass в `in_buf` — не «~4.6 MB»**, а `IN_SLOT_BYTES` = **2.76 MB** (cpp:56). Чтение при этом — полный кадр 720p = 3.69 MB (`texelFetch` 2×2 на S2D-пиксель).
3. **Barrier'ов в async-пути — 4 на кадр** (+1 одноразовая инициализация slot_lr), а не «~5–6»: cpp:3296 (`cp_pre`), 3321 (`to_comp` + memory barrier), 3364/3368 (`pre_cp` + memory barrier), 3390 (`post_cp`); одноразовая инициализация slot_lr — cpp:3266–3278.
4. Grid composite подтверждён: 120×68 = **8160 WG** = 2 088 960 потоков (cpp:2974).
5. Файл — 3615 строк (не ~3700); `hooked_QueuePresentKHR` начинается на **cpp:2583** (async-ветка — 3256–3433, submit — 3403).

---

## 2. Текущее состояние: анатомия кадра (проверенная карта кода)

### 2.1 Async-путь `hooked_QueuePresentKHR` (production-путь, cpp:3256–3433)

Весь код ниже исполняется на **очереди игры** (`queue` — та, на которой вызван present; `present_qf` из `g_queues`, cpp:2614). Единственный `vkQueueSubmit` — cpp:3403; present (cpp:3479–3482) ждёт `present_sems[idx]`, который сигналит этот submit.

Пошагово на кадр (ветка `s_write >= 0`, т.е. Ring-слот свободен и демон онлайн):

| # | Операция | Код | Трафик / заметки |
|---|---|---|---|
| 0 | (одноразово) init-barrier всех slot_lr → `SHADER_READ_ONLY` | cpp:3266–3278 | — |
| 1 | Barrier `cp_pre`: virt[idx] `PRESENT_SRC→TRANSFER_SRC`, slot_lr[s_write] `SHADER_READ_ONLY→TRANSFER_DST` | cpp:3284–3297 | 2 образа |
| 2 | `vkCmdCopyImage` virt[idx] → slot_lr[s_write] («snapshot» для temporal-ссылки composite) | cpp:3299–3304 | **3.69 MB read + 3.69 MB write = 7.37 MB** |
| 3 | Barrier `to_comp`: virt→`SHADER_READ_ONLY`, slot_lr→`SHADER_READ_ONLY`, hr[idx]→`GENERAL`, memory barrier HOST_WRITE→SHADER_READ (out_buf) | cpp:3307–3322 | 3 образа + membar |
| 4 | Dispatch `pre_pipe` (10×23 WG): читает 720p (binding 0), пишет S2D-упаковку в `in_buf[s_write]` (HOST_CACHED GTT) | cpp:3324–3328 | 3.69 MB read + **2.76 MB write** |
| 5 | Dispatch `comp_pipe` (120×68 WG, **безусловно каждый кадр**): reads NPU residual из `out_buf[s_comp]` (HOST_CACHED), текущий 720p (binding 3), snapshot slot_lr (binding 0); пишет 1080p в `hr_imgs[idx]` | cpp:3346–3351 | ~6.22 MB read (out_buf) + ~7.4 MB texture reads + **8.29 MB write** |
| 6 | Barrier `pre_cp`: in_buf membar SHADER_WRITE→HOST_READ + hr[idx]→`TRANSFER_SRC`, real[idx]→`TRANSFER_DST` | cpp:3354–3370 | 2 образа + membar |
| 7 | `vkCmdCopyImage` hr[idx] → real[idx] (**безусловно каждый кадр**) | cpp:3372–3377 | **8.29 MB read + 8.29 MB write = 16.59 MB** |
| 8 | (опц.) OSD: barrier + `vkCmdCopyBufferToImage` osd_buf→real[idx] | cpp:2841–2865, 3378 | 44.5 KB (при `show_overlay`) |
| 9 | Barrier `post_cp`: real[idx]→`PRESENT_SRC`, virt[idx]→`PRESENT_SRC` | cpp:3380–3391 | 2 образа |
| 10 | `vkQueueSubmit` (wait на game-semaphores, signal `present_sems[idx]`, fence из пула) | cpp:3394–3403 | — |

При `s_write < 0` (слот голодает / демон офлайн): шаги 1–4 заменяются на barrier `init_skip` (cpp:3329–3344), composite и copy hr→real выполняются так же; счётчик `skipped_pre_frames` (cpp:2920–2923).

**Суммарный трафик на кадр (gate=1, без OSD): ≈ 48–50 MB** (7.37 + 6.45 + ~18 + 16.59). Весь этот трафик и все 4 barrier'а — на critical path present-очереди игры.

### 2.2 Семантика шейдеров (проверено по исходникам)

**`cs_autosr_composite_u8_d2s.comp`** (deployment/gamescope/shaders/):
- Bindings: 0 = `u_slot_lr` (sampler2D, snapshot), 1 = `u_npu_out` (readonly SSBO, UINT8 S2D residual), 2 = `u_dst_hr` (writeonly storage image: `rgba8` либо `r32ui` под `#ifdef OUT_R10G10B10A2`), 3 = `u_cur_lr` (sampler2D, текущий кадр).
- Push constants `CompPushConsts` (64 B), в т.ч. `motion_gate_mode` (строка 36 комментария + cpp:83): **0** = coherent 1-frame (base = 5-tap Catmull-Rom из `u_slot_lr` + полный NPU residual, строки 151–153); **1** = zero-lag/gated (base = 5-tap Catmull-Rom из `u_cur_lr` + 8 luma-тапов (4×`u_cur_lr` + 4×`u_slot_lr`, строки 137–146), per-pixel `w_mot = 1 - smoothstep(0.035, 0.16, |l_cur - l_slot|)`, residual масштабируется `gain *= w_mot` (строка 149)).
- RCAS-шарпение (строки 214–264) — только при `rcas_sharpness > 0.001`; при умолчанию 0 — uniform fast path без LDS (строки 215–220). **У пользователя sharpness=0 → fast path.**
- 10-bit: `store_hr_pixel` (строки 198–207) под `OUT_R10G10B10A2` пакует 10-битные значения в `uvec4(packed,0,0,0)` и пишет через `r32ui`-binding. **Исходник .comp для r10a2 существует** — это тот же `cs_autosr_composite_u8_d2s.comp`, компилируемый с `-DOUT_R10G10B10A2` (см. `scripts/test_vklayer_local_wsl.sh:37–38`); в `shaders/` лежит только его `.spv` (`cs_autosr_composite_u8_d2s_r10a2.comp.spv`). Выбор — cpp:1320–1321.

**`cs_autosr_pre_s2d_u8.comp`**:
- Bindings: 0 = `u_src_lr` (sampler2D, virt-образ через UNORM-view), 1 = `u_npu_in` (writeonly SSBO).
- Fast path r=2 RGB (строки 40–59): каждый поток обрабатывает 4 горизонтальных S2D-пикселя, читает 2×2-блоки `texelFetch`, квантует в UINT8 (`quant_u8`, строки 26–29), коалесцированные 32-bit stores.
- `texelFetch` по sampler2D с UNORM-view sRGB-образа возвращает «сырые» байты без гамма-конверсии — это важно для M3 (byte-identity snapshot).

**Гриды** (cpp:2972–2974): pre — 10×23; comp — 120×68.

### 2.3 Ресурсы, владение и sharing mode (init_upscaling_resources, cpp:1317–1701)

| Ресурс | Создание | usage | sharingMode / семья | Память |
|---|---|---|---|---|
| `virt_imgs[i]` (1280×720, отдаются игре вместо swapchain images) | cpp:1333–1380 | `orig_ci->imageUsage \| SAMPLED \| TRANSFER_SRC` (cpp:1357); MUTABLE_FORMAT + format list при sRGB/mutable (cpp:1338–1348) | копирует `orig_ci->imageSharingMode` (cpp:1358–1362); обычно EXCLUSIVE, неявно family 0 | DEVICE_LOCAL (cpp:1368) |
| `slot_lr_imgs[s]` (5× 720p snapshot) | cpp:1382–1417 | `TRANSFER_DST \| SAMPLED` (cpp:1399) | **EXCLUSIVE, без индексов семейств → неявно family 0** (cpp:1400) | DEVICE_LOCAL (cpp:1405) |
| `hr_imgs[i]` (1080p intermediate) | cpp:1419–1451 | `STORAGE \| TRANSFER_SRC \| TRANSFER_DST` (cpp:1433); формат `R32_UINT` (10-bit) либо `R8G8B8A8_UNORM` (8-bit) (cpp:1420) | EXCLUSIVE, family 0 (cpp:1434) | DEVICE_LOCAL (cpp:1439) |
| `real_imgs[i]` (настоящие swapchain images 1920×1080) | создаёт WSI в `hooked_CreateSwapchainKHR` (cpp:2434–2440); `real_ci.imageUsage \|= TRANSFER_DST` (cpp:2437) | от приложения + TRANSFER_DST | **владеет WSI/present-семьёй игры (family 0, EXCLUSIVE)** | — |
| `in_buf`/`out_buf` (5-slot ring) | cpp:1453–1526 | STORAGE\|TRANSFER_SRC\|TRANSFER_DST | EXCLUSIVE | **HOST_CACHED GTT, DMA-BUF zero-copy** (`find_host_cached_coherent_mem_type`, cpp:453–471; выбор cpp:1471) |
| `osd_buf` | cpp:1672–1693 | TRANSFER_SRC | EXCLUSIVE | HOST_CACHED |

Descriptor sets (cpp:1580–1635): `pre_ds[i][s]` — binding 0 = virt_views[i] (`SHADER_READ_ONLY`), binding 1 = in_buf slot s. `comp_ds[i][s]` — binding 0 = slot_lr_views[s], 1 = out_buf slot s, 2 = hr_views[i] (`GENERAL`), 3 = virt_views[i]. `comp_ds_cur_only[i]` (cpp:1624–1634) — virt_views[i] на binding 0 **и** 3 (fallback при `s_write<0 && !ready`).

Командные буферы: пул на `dd.compute_qf` (cpp:1638; `alloc_swapchain_command_pool` cpp:1292–1315), `cmds[idx]` + `cmds_sync2[idx]`. При `present_qf != cmd_pool_qf` — полный retire + пересоздание пула на `present_qf` (cpp:2616–2645).

### 2.4 Синхронизация и state machine

- **Pacing** (cpp:2937–2948): `pacing_mode` из live cfg (cpp:589, парсинг cpp:978–983): 0=auto (`gate=1` при stale-слоте / не lockstep / `over_fps_active`), 1=coherent_1f (`gate=1` при stale), 2=zero_lag (**`gate=1` всегда**). `over_fps_active` — гистерезис 1.5 с / 2.0 с относительно `npu_fps` (cpp:2703–2731).
- **Slot state machine** (cpp:2880–2956; enum cpp:551: `SLOT_FREE/GPU_PRE/NPU_BUSY/READY/RETIRING`): захват `s_write` из FREE при `is_online && pending_slot<0` (cpp:2907–2919); retirement RETIRING→FREE по `slot_used_until_fid[s] < min_inflight_fid` (cpp:2900–2906); `min_inflight_fid` — точный watermark по активным image-fence (cpp:2829–2834).
- **Fence pool** (cpp:533–544, 1640–1648): `FenceEntry{fence, fid, signaled, needs_reset, present_owns, pending_owns, worker_owns}`; размер `img_count + RING_SLOTS`; захват — `acquire_fence_locked` (cpp:2867–2878). Retire предыдущего fence idx + non-blocking poll остальных — cpp:2748–2834 (в т.ч. **блокирующий `wait_fences` на fence того же idx** — cpp:2790–2792).
- **Async NPU worker** (cpp:1160–1290): ждёт `pending_slot`; ждёт fence pre-pass (`wait_fences`, cpp:1223–1238, НИКОГДА не продолжает по VK_TIMEOUT); releases `worker_owns` до `run_daemon_slot` (cpp:1240–1247); publishes `SLOT_READY` + `ready_slot`/`ready_npu_seq` (cpp:1277–1286); при ошибке сокета — retire всех слотов + авто-reconnect c троттлингом 0.9 с (cpp:1259–1276, 1209–1218).
- **Present-семафоры**: `present_sems[idx]` (cpp:1650–1655); при отказе WSI (`pres < 0`) — `present_sem_dirty[idx]`, пересоздание при retire (cpp:2740–2746, 3505–3508).
- **Gamescope OUT_OF_DATE** (cpp:3483–3504): при `gamescope_720p_override` (cpp:479, 2453–2455) слой periodically проверяет, что окно всё ещё 720p, и при подтверждении гасит `VK_ERROR_OUT_OF_DATE_KHR`.
- **Bypass-путь** (`enabled=0`, cpp:2992–3106): на graphics-очереди — `vkCmdBlitImage` virt→real (cpp:2997–3031) + OSD; на compute-only present-очереди — fallback `comp_pipe` + `vkCmdCopyImage` через hr_imgs (cpp:3032–3085). **Этот путь уже является «прямой direct-composite через blit»** — референс для M1/M2.
- **Sync-режим** (`LINUX_AUTOSR_SYNC=1`, cpp:3107–3255): два submit с блокирующим fence-wait — отладочный путь; в оптимизациях не участвует (см. §8).
- **Telemetry** (cpp:848–940): атомарный JSON в `~/Linux-Auto-SR/run/telemetry.json`; поля: `active, upscaling_enabled, daemon_online, show_overlay, overlay_x/y, app_res, out_res, fps, last_npu_ms, p50_ms, p95_ms, p99_ms, p99_jitter_ms, npu_frames, total_frames, skipped_pre_frames, layer_queue_submits, motion_gated_frames, coherent_1f_frames, reused_slot_frames, pacing_mode, over_fps_motion_gate, res_gain, sharpness, mem_mode, app_id, exe_name, timestamp`. Перцентили — по rolling-окну 120 present-интервалов (`dt_ring`, cpp:612–615, 815–846), пересчёт housekeeping-потоком каждые 250 мс (cpp:1024–1043). `dt_ms` — интервал между соседними вызовами present-хука (cpp:2688–2693), т.е. **end-to-end время кадра, включая работу слоя**.
- **Frame trace** (опц., `LINUX_AUTOSR_FRAME_TRACE_PATH`): CSV `fid,dt_ms,motion_gate_mode,reused_slot,skipped_pre` (cpp:639–648, push cpp:2957–2961, запись при destroy swapchain cpp:2554–2566, лимит 65536 строк).
- **Decky-плагин** (`deployment/decky_plugin/main.py`, 1450 строк): валидные pacing-режимы `("auto","coherent_1f","zero_lag")` (main.py:75), запись live cfg (main.py:355), чтение telemetry с freshness-порогом 5 с (main.py:398–431).

---

## 3. Vulkan-ограничения, верифицированные по спецификации (основа для M1/M3)

Проверено по Vulkan spec (registry.khronos.org, 09.12.2026) — эти факты опираются на текст спеки, а не на догадки:

1. **`vkCmdCopyImage` требует только size-compatible форматы** (VUID-vkCmdCopyImage-srcImage-01548: «…the VkFormat of each of srcImage and dstImage must be size-compatible»). Поэтому текущий код легален: `R8G8B8A8_UNORM → B8G8R8A8_UNORM` и `R32_UINT → A2B10G10R10_UNORM_PACK32` — оба 4 B/texel, копия byte-identical («zero-gamma copy»).
2. **Format Compatibility Classes (спека §58.1.8, Table 85):** все 32-битные uncompressed color-форматы образуют **один класс совместимости**: `R8G8B8A8_*`, `B8G8R8A8_*`, `A8B8G8R8_*_PACK32`, `A2R10G10B10_*`, `A2B10G10R10_*`, `R32_UINT` и т.п. View-формат, совместимый с форматом образа, допустим **без** `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` (правило VkImageViewCreateInfo: «Otherwise, format must be compatible with the format of image»). → **Над swapchain-образом любого из поддерживаемых форматов легально создать view формата `R8G8B8A8_UNORM` (8-bit) или `R32_UINT` (10-bit) с usage STORAGE.**
3. **Storage image** (спека §15.1.1 + VkWriteDescriptorSet VU): view должен быть создан с `VK_IMAGE_USAGE_STORAGE_BIT` (VUID-VkWriteDescriptorSet-descriptorType-00339); format features view — `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` (VUID-VkImageViewCreateInfo-usage-02275); layout — `GENERAL` (или `SHARED_PRESENT`); identity swizzle (VUID-…-00336). Явного запрета на sRGB-образы нет, но мы всегда создаём UNORM/R32_UINT view — семаантика «сырых байт» сохраняется.
4. **`vkCmdBlitImage` поддерживается только на `VK_QUEUE_GRAPHICS_BIT`** (Command Properties в мануале команды). → **Blit нельзя записывать в command buffer пула compute-only семейства** (критично для M2×M4 и для существующего compute-only fallback cpp:3032–3085). `vkCmdCopyImage` — на COMPUTE/GRAPHICS/TRANSFER (VUID-…-cmdpool-cmdpool).
5. LINEAR-blit требует `VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT` у srcImage (VUID-vkCmdBlitImage-filter-02001) — virt-образы создаются с LINEAR sampler-ом и на GFX1150 это assured; existing bypass-путь (cpp:3012–3018) уже доказывает работоспособность на устройстве.
6. Cross-queue wait на бинарный семафор легален с любой очереди/семьи того же device; ownership transfer exclusive-образа между семействами — легален, но для WSI swapchain images **небезопасен** (см. M4/M1×M4).

---

## 4. M1 — «direct composite»: composite пишет напрямую в swapchain image

### 4.1 Идея

Убрать шаг 7 (§2.1): `vkCmdCopyImage` hr→real (16.59 MB трафика + 2 layout-перехода + barrier). Composite-шейдер пишет 1080p **непосредственно в view образа `real_imgs[idx]`**. Побочный эффект: `hr_imgs` для direct-свопчейна вообще не нужны (−8.3 MB VRAM на образ; при 3 образах — 25 MB).

### 4.2 Ключевая находка: формат view-проблема решается без MUTABLE_FORMAT

Спека §3 п.2: view формата `R8G8B8A8_UNORM` (8-bit) или `R32_UINT` (10-bit) надswapchain-образом любого поддерживаемого формата легален по Format Compatibility Classes (один 32-битный класс), **без** требования MUTABLE_FORMAT к swapchain-образу. Это устраняет главный риск (DXVK/VKD3D/gamescope могут не запрашивать mutable format + format list).

- **8-bit SDR:** view `R8G8B8A8_UNORM`, usage `STORAGE`; используется **существующий** `cs_autosr_composite_u8_d2s.comp.spv` (binding 2 = `rgba8`), `swizzle_bgra` (cpp:2658, шейдер строки 198–199) обеспечивает правильный порядок байт для B8G8R8A8/A8B8G8R8. Запись через UNORM-view sRGB-образа = «сырые байты»; presentation применяет sRGB EOTF — **байт-в-байт идентично** сегодняшнему пути (shader-запись в hr RGBA8 + byte-copy).
- **10-bit SDR:** view `R32_UINT`, usage `STORAGE`; используется **существующий** `cs_autosr_composite_u8_d2s_r10a2.comp.spv` (binding 2 = `r32ui`, паковка 10 бит в u32 — шейдер строки 200–203). Byte-identity с текущим `R32_UINT → A2*B10G10R10` copy-трюком сохраняется.
- **Новых шейдеров M1 не требует** — только новые view + перепривязка descriptor'ов. (Альтернатива с упаковкой 8-bit через r32ui отброшена: лишний float→u8 раундинг и новая компиляция.)

### 4.3 Изменения в коде (ветка `opt/m1-direct-composite`)

Все правки — в `deployment/vulkan_layer/vk_layer_linux_autosr.cpp`:

1. **`hooked_CreateSwapchainKHR` (cpp:2434–2444):** к `real_ci.imageUsage` добавить `VK_IMAGE_USAGE_STORAGE_BIT` (рядом с существующим `|= TRANSFER_DST_BIT`, cpp:2437). Каскад отказов расширить: (a) попытка с `usage | TRANSFER_DST | STORAGE`; (b) при неудаче — сегодняшняя попытка `usage | TRANSFER_DST` (copy-путь); (c) при неудаче — сегодняшняя попытка без модификаций (pass-through, cpp:2441–2444).
2. **`init_upscaling_resources` (cpp:1317–1701):** после получения `real_imgs` (cpp:1328–1331) — попытка создать per-image views `real_views[i]`:
   - формат: `ten_bit ? VK_FORMAT_R32_UINT : VK_FORMAT_R8G8B8A8_UNORM`;
   - `usage = VK_IMAGE_USAGE_STORAGE_BIT`;
   - `subresourceRange = {COLOR, 0, mipLevels=1, 0, arrayLayers}`;
   - предварительная проверка: `vkGetPhysicalDeviceFormatProperties` (или FormatProperties2) для выбранного формата — `optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`; если нет — direct-режим выключается для этого свопчейна.
   - **Условие включения direct для свопчейна** (`st->direct_dst = true`): все views созданы; `orig_ci->imageArrayLayers == 1`; формат из `is_supported_sdr_format` (cpp:101–109); `VK_IMAGE_LAYOUT`-потребления совместимы ( GENERAL — да). При любом отказе — `direct_dst=false`, поведение как сегодня (fallback, без регресса).
   - Если `direct_dst`: **не аллоцировать `hr_imgs/hr_views/hr_mems`** (cpp:1419–1451 пропускается); descriptor'ы `comp_ds[i][s]` и `comp_ds_cur_only[i]` (cpp:1615–1634) биндят binding 2 на `real_views[i]` (layout `GENERAL`) вместо `hr_views[i]`.
3. **Async-путь (cpp:3256–3433), при `direct_dst`:**
   - Barrier `to_comp` (cpp:3307–3322): вместо перехода hr→GENERAL — переход **real[idx]: `UNDEFINED→GENERAL`** (dstAccess `SHADER_WRITE`). `UNDEFINED` легален (полное перезаписывание кадра: grid 120×68 покрывает 1920×1088 ≥ 1920×1080, шейдер early-return на x≥dst_w||y≥dst_h — строки 216, 238) и избегает cost чтения старого содержимого; синхронизационная структура не меняется (те же wait-semaphores + retire fence того же idx, cpp:2790–2792) — риск corruption при scanout не добавляется.
   - Composite dispatch (cpp:3346–3351) — без изменений (binding 2 уже указывает на real view).
   - Barrier `pre_cp` (cpp:3354–3370): для direct — только memory barrier in_buf (при `s_write>=0`) + при `show_overlay` переход real `GENERAL→TRANSFER_DST` для OSD-копии; **`vkCmdCopyImage` hr→real (cpp:3372–3377) пропускается**.
   - Barrier `post_cp` (cpp:3380–3391): real `TRANSFER_DST` (или `GENERAL`, если OSD выключен) `→PRESENT_SRC`; virt — как сегодня.
   - Итог: −1 barrier, −2 layout-перехода real, −16.59 MB трафика.
4. **Sync-путь (cpp:3107–3255):** аналогичные правки (c2-барьеры cpp:3196–3237): hr_gen → real `UNDEFINED→GENERAL`; copy hr→real (cpp:3218–3223) пропускается при `direct_dst`. Sync-режим — отладочный, но правка дёшева и держит путь консистентным.
5. **Bypass-путь (cpp:2992–3106):** graphics-ветка (blit) не меняется. Compute-only fallback (cpp:3032–3085): при `direct_dst` barrier hr→GENERAL (cpp:3040–3044) заменяется на real `UNDEFINED→GENERAL`, copy hr→real (cpp:3065–3070) пропускается (binding 2 уже = real view).
6. **Dump/capture (cpp:3435–3477):** при `direct_dst` `dump_hr_image_ppm`/capture-ветка (cpp:3470–3475) читают **`real_imgs[idx]`** (layout `PRESENT_SRC`; `dump_image_ppm` уже умеет стартовый layout и 10-bit интерпретацию — cpp:1762–1860). Это сохраняет инструмент верификации качества (важно для acceptance §4.6).
7. **`destroy_upscaling_resources` (cpp:1703–1760):** destroy `real_views` (если созданы); hr-цикл (cpp:1743–1747) уже безопасен при пустых векторах.

### 4.4 Риски и митигации

| Риск | Severity | Митигация |
|---|---|---|
| WSI отказывает в `STORAGE` usage у swapchain images | Средняя | Каскад (a)→(b)→(c) из §4.3 п.1; при (b) — сегодняшнее поведение |
| Формат-фичи `STORAGE_IMAGE_BIT` отсутствуют для R8G8B8A8_UNORM/R32_UINT | Низкая (на GFX1150 assured) | Проверка FormatProperties при init → fallback на copy-путь |
| sRGB-семантика: запись через UNORM-view в sRGB-образ | Низкая | Байт-identity с текущим copy-путём по построению; acceptance — capture-diff (§4.6) |
| gamescope WSI / OUT_OF_DATE | Низкая | Логика cpp:3483–3504 не трогается; direct-запись не меняет present-последовательность |
| DCC-метаданные real-образов | Низкая | real-образы никогда не рендерятся игрой (только запись слоем) → DCC нет; storage-запись RADV обрабатывает |
| arrayLayers > 1 | Низкая | Условие `arrayLayers==1` для direct; иначе fallback |
| Валидация (layout/usage) | — | Acceptance: прогон `vk_swapchain_test_app` с `VK_LAYER_KHRONOS_validation` (§9.5) |

### 4.5 Ожидаемый выигрыш

Убирается 16.59 MB трафика + 2 перехода layout + 1 barrier + сам copy-команда с её frontend-расходами. Оценка: **~0.3–0.7 мс/кадр** (copy на unified memory ~100–200 GB/s effective → 0.08–0.17 мс «чистой» DRAM-фазы + drain/barrier/frontend-оверхед; верхняя граница — если copy на RADV executing как отдельный dispatch). Подтвердить A/B (§9).

### 4.6 Влияние на качество и acceptance

- **Качество: байт-в-байт идентично** текущему пути (те же шейдер-записи, те же байты, отсутствие копирующего преобразования). Acceptance: capture-diff (PPT/PPM через `LINUX_AUTOSR_CAPTURE_DIR`) main vs opt/m1 на фиксированном кадре — 0 отличий байт (или ≤1 LSB, если раундинг view-пути вдруг разойдётся — чего по построению быть не должно).
- **Функционально:** апскейлер активируется (telemetry: `active=true`, `npu_frames` растёт, `daemon_online=true`, `app_res=1280x720`, `out_res=1920x1080`); 8-bit SDR — корректный вывод; **10-bit:** A Plague Tale — 8-bit (DX11/DXVK); 10-bit-путь (UE5 `RGB10A2`) покрывается `vk_swapchain_test_app --rgb10a2` (§9.5), отдельной игры не требует.
- **Производительность:** p50 frame-time delta на APTI ≥ 0.2 мс (см. §9.6 пороги).
- **Стабильность:** без зависаний/крашей при swapchain recreation (alt-tab, resize), daemon reconnect, 30+ мин сессия; `vk_swapchain_test_app` матрица (`--srgb`, `--rgb10a2`, `--recreate-midway`, `--pipelined`) — зелёная.

---

## 5. M2 — «cheap gated path»: hardware blit на gated-кадрах

### 5.1 Идея и критичное взаимодействие с zero_lag

На кадрах с `eff_motion_gate==1` заменить полный composite dispatch + hr-copy на дешёвый hardware `vkCmdBlitImage` 720p→1080p linear (virt→real напрямую, как в существующем bypass-пути cpp:2997–3031).

**Критично:** при `pacing_mode=zero_lag` (текущий конфиг пользователя) `eff_motion_gate=1` **на каждом кадре** (cpp:2937–2938). Значит M2 при zero_lag снимает NPU-residual с **всего** изображения — это продуктовый tradeoff, а не бесплатный выигрыш: картинка становится чистым bilinear-апскейлом (мягче, чем Catmull-Rom + motion-gated residual; без RCAS). При `pacing_mode=auto` blit применяется только к gated-кадрам (over-FPS / stale-слот), где residual и так degraded (stale/reused) — потеря качества минимальна и локализована.

### 5.2 Определение поведения (решение analyst; альтернативы — в §10)

**Ветка `opt/m2-gated-blit`, always-on (без runtime-флагов, по правилу пайплайна):**

1. **Гейтированные кадры (`eff_motion_gate==1`):** записывается blit virt[idx]→real[idx] (linear) вместо composite+copy. Требуется `present_qflags & VK_QUEUE_GRAPHICS_BIT` (спека §3 п.4: blit только на graphics); если present-очередь compute-only — fallback на сегодняшний dispatch+copy-путь (без регресса).
2. **Slot state machine и NPU-конвейер НЕ трогаются** на гейтированных кадрах: `s_write` захватывается, pre-pass диспатчится, NPU-job сабмитится. Это сохраняет работоспособность `auto`-режима (иначе — тупик: coherent-кадр требует ready-слот, ready-слот требует pre-pass, pre-pass запускается только на не-gated кадрах → после первого over-FPS эпизода авто-режим никогда не восстановится).
3. **Исключение — `pacing_mode==zero_lag`:** при M2+zero_lag residual никогда не отображается (все кадры гейтированы → все blit). Поэтому на гейтированных кадрах при zero_lag **pre-pass и сабмит NPU-job также пропускаются** (слот не захватывается, `pending_slot` не выставляется, worker простаивает). Это (a) экономит NPU-power (иначе демон жёг бы ~50–96% загрузки ради неиспользуемого вывода), (b) эквивалентно сегодняшнему bypass-поведению `enabled=0` — проверенному production-пути. Под auto-режимом это исключение не срабатывает (гейд- кадры чередуются с coherent-кадрами).
4. **`res_gain` инертен на blit-кадрах** (у blit нет gain-параметра). Telemetry-поле `res_gain` продолжает отражать cfg — документировать в отчёте пользователю.
5. **Счётчики:** `motion_gated_frames` инкрементируется как сегодня; `skipped_pre_frames` на намеренно пропущенных (zero_lag) pre-pass **не** инкрементируется (счётчик означает «голодание», а не плановый пропуск); `reused_slot_frames`/`coherent_1f_frames` — без изменений. (Опционально, additive: новый счётчик `blit_frames` — на усмотрение architect'а, не обязательно.)
6. **`frame_used_npu`** (cpp:3258) на blit-кадрах = false → dump-путь (cpp:3452) их пропускает — корректно.

### 5.3 Изменения в коде

- Async-путь (cpp:3256–3433): ветка «если `eff_motion_gate==1` и graphics-очередь» → запись blit-секции по образцу bypass-пути (cpp:2997–3031): barrier virt `PRESENT_SRC→TRANSFER_SRC` + real `UNDEFINED→TRANSFER_DST`, `vkCmdBlitImage` (линейный), OSD-копия (cpp:3019), barrier обратно в `PRESENT_SRC`. Composite/hr-copy для этого кадра не записываются.
- Захват слота / pre-pass (cpp:2899–2923): пропуск при `eff_motion_gate==1 && pacing_mode==zero_lag` (и `s_write` остаётся −1 → ветка `init_skip` не нужна, т.к. composite тоже пропускается).
- Bypass-путь и sync-режим — без изменений.

### 5.4 Риски

| Риск | Митигация |
|---|---|
| Quality-regression при zero_lag (bilinear вместо NPU) | Это суть ветки; измерить + скриншоты; решение пользователя (§10 п.1). При auto — потеря минимальна |
| Blit на compute-only present-очереди (не легален) | Guard `present_qflags & GRAPHICS`; иначе fallback dispatch+copy |
| sRGB-blit (фильтрация в sRGB-пространстве) | Сегодняшний bypass-путь (cpp:3012–3018) уже blit-ит sRGB→sRGB в production —empirically ок на RADV |
| Пропуск pre-pass при zero_lag ломает «теплый» NPU-конвейер | Worker простаивает; при переключении на auto (live cfg) слоты снова захватываются — state machine это позволяет (FREE-слоты есть) |

### 5.5 Ожидаемый выигрыш и качество

- **zero_lag (все кадры гейтированы):** убирается composite dispatch (~0.5–1.2 мс) + hr-copy (~0.3–0.7 мс) + pre-pass (~0.15–0.35 мс) + NPU-job; остаётся blit (~0.1–0.3 мс). Итого **~1.0–2.0 мс/кадр** (соответствует оценке брифа «~1–2 мс»). Это почти весь X → основная надежда вернуть 10–20 FPS.
- **auto:** выигрыш только на гейтированных кадрах; под over-FPS — все кадры.
- **Качество:** bilinear-only. Визуально мягче текущей zero_lag-картинки (особенно UI/текстуры в статике, где сегодня работает residual). Решается пользователем после A/B.

---

## 6. M3 — «fold snapshot into pre-pass»: убрать отдельный virt→slot_lr copy

### 6.1 Идея

Сегодня snapshot 720p делается отдельным `vkCmdCopyImage` (cpp:3299–3304, 7.37 MB + 2 перехода layout). Pre-pass уже читает весь 720p кадр — пусть он же запишет snapshot. Убирается copy-команда, 2 перехода layout и barrier `cp_pre`; добавляется один barrier между pre и composite (storage-write → sampled-read).

### 6.2 Дизайн нового pre-pass-шейдера (вариант «fold»)

Новый исходник `cs_autosr_pre_s2d_u8_fold.comp` (в ветке — можно править `cs_autosr_pre_s2d_u8.comp` on-place, т.к. ветка — отдельное состояние дерева; компиляция `glslangValidator -V`, см. §9.2):

- **Bindings:** 0 = `u_src_lr` (sampler2D, UNORM-view virt — как сегодня, для S2D-квантования); 1 = `u_npu_in` (writeonly SSBO — как сегодня); **2 = `u_snap_dst` (writeonly storage image, `r32ui`)**; **3 = `u_src_raw` (storage image, `r32ui`, loadable)** — сырые биты virt-образа.
- **Snapshot через r32ui load/store = байт-в-байт идентично copy** (сырые u32-биты, без float-раундинга — снимает риск ±1 LSB при 8/10-бит и sRGB-NonNull): `imageStore(u_snap_dst, pos, imageLoad(u_src_raw, pos))`. Работает uniformly для 8-bit и 10-bit, sRGB и UNORM (формат-агностично).
- **Единый grid 80×45 WG** (1280×720 потоков = 921 600 — ровно): каждый поток пишет snapshot в `(gx, y)`; S2D-часть выполняется только при `gx < 160 && y < 360` (как сегодня: 4 S2D-пикселя на поток). S2D-логика (fast path r=2, строки 40–59) — без изменений.
- **Push constants** — сегодняшние `PrePushConsts` (24 B) + ничего не добавлять (snapshot не требует параметров). `static_assert` не ломается.

### 6.3 Изменения в ресурсах и descriptor'ах

- `virt_imgs`: usage += `VK_IMAGE_USAGE_STORAGE_BIT` (cpp:1357 — слой-владелец, безопасно).
- `slot_lr_imgs`: usage += `VK_IMAGE_USAGE_STORAGE_BIT` (cpp:1399).
- Новые views: `virt_raw_views[i]` (формат `R32_UINT`, usage STORAGE) и `slot_lr_raw_views[s]` (`R32_UINT`, usage STORAGE) — легальность по Format Compatibility Classes (§3 п.2; 32-битный класс).
- `pre_dsl` (cpp:1544–1551): расширить до 4 bindings (0 sampler2D, 1 SSBO, 2 storage image, 3 storage image). `pre_ds[i][s]`: binding 2 = slot_lr_raw_views[s] (`GENERAL`), binding 3 = virt_raw_views[i] (`GENERAL`).
- **Одноразовая инициализация slot_lr** (cpp:3266–3278): layout остаётся `SHADER_READ_ONLY` (composite читает как sampler); per-frame переход slot_lr[s_write] `SHADER_READ_ONLY→GENERAL` в первом barrier'е.

### 6.4 Изменения в barrier'ах (async-путь)

Сегодня: `cp_pre` (cpp:3284–3297) + `to_comp` (cpp:3307–3322). Станет:

1. **Barrier 1 (объединённый):** virt[idx] `PRESENT_SRC→GENERAL` (dstAccess `SHADER_READ|SHADER_WRITE`; srcAccess 0 — upорядочен game-semaphore'ом, как сегодня cpp:3286); slot_lr[s_write] `SHADER_READ_ONLY→GENERAL` (`SHADER_WRITE`); hr[idx] `UNDEFINED→GENERAL`; memory barrier HOST_WRITE→SHADER_READ (out_buf). *(Заменяет cp_pre + to_comp; virt в GENERAL легально и для texelFetch-S2D, и для imageLoad-снапшота.)*
2. **Dispatch fold-pre-pass** (grid 80×45).
3. **Barrier 2 (новый, между pre и composite):** slot_lr[s_write] `GENERAL→SHADER_READ_ONLY` (`SHADER_WRITE→SHADER_READ`). *(Обязателен: composite сэмплит snapshot.)*
4. Composite dispatch — без изменений.
5. `pre_cp`/`post_cp` — без изменений (1080p copy остаётся; его убирает M1, не M3).

Итог: 4 barrier'а на кадр (как сегодня), но −1 команда copy, −2 перехода layout virt/slot_lr, +3.69 MB записи, слитой в существующий dispatch.

### 6.5 Риски

| Риск | Митигация |
|---|---|
| Новый шейдер — ошибка компиляции/семантики | Компиляция `glslangValidator` до деплоя (§9.2); acceptance — capture-diff vs main (snapshot байт-identical по построению r32ui) |
| GENERAL-layout virt при рендере игрой между кадрами | RADV переносит layout сам (сегодня virt уже переходит `SHADER_READ_ONLY`↔`PRESENT_SRC` слой-барьерами cpp:3287/3386 — leniency RADV уже используется production-кодом); acceptance — validation-прогон (§9.5) |
| Единый grid 80×45 тяжелее сегодняшних 10×23 | Потоки вне S2D-диапазона делают только snapshot-store; нет divergent-ветвлений внутри warp-критичного кода; чистая пропускная способность |
| 10-bit/sRGB | r32ui raw-путь формат-агностичен — по построению ок; validation-прогон |
| Взаимодействие с M2/M4 | §8 (совместим: pre-pass остаётся на своём месте; при M4 — на compute-очереди) |

### 6.6 Ожидаемый выигрыш и качество

Убирается 7.37 MB copy + 2 перехода; добавляется 3.69 MB записи (слитой в dispatch, который уже читает эти текстэлы) + 1 barrier + более крупный grid. Оценка: **~0.1–0.3 мс/кадр** (соответствует оценке брифа). **Качество: байт-в-байт идентично** (r32ui snapshot). Отдельно на APTI выигрыш может утонуть в шуме (см. §9.4) — ценность ветки прежде всего в связке opt/all.

---

## 7. M4 — «compute-queue offload»: работа слоя на compute-only очереди

### 7.1 Обоснование и честная оценка

Устройство имеет family 1 = 4×`COMPUTE|TRANSFER` очереди (§1.1). Идея: снять с present-очереди игры часть работы слоя (pre-pass + composite), выполнив её на очереди слоя в family 1, чтобы (a) разгрузить critical path present и (b) дать возможность co-scheduling работы слоя кадра N с рендером кадра N+1 (RDNA допускает одновременное исполнение очередей разных семейств на разных CU).

**Честная оценка (важно для ожиданий пользователя):** на single-iGPU graphics- и compute-очереди делят одни и те же CU; выигрыш — не «бесплатный параллелизм», а (1) снятие pre/snapshot-работы с present-critical path и (2) potential co-scheduling, если игра умеет забегать вперёд (acquire кадра N+1 до завершения present N). На полностью GPU-bound игре выигрыш может быть близким к нулю; добавочный sync-оверхед (доп. submit + cross-queue семафор) — риск небольшой регрессии. Это **самая рискованная и наименее предсказуемая** ветка; её ценность — архитектурная (развязка present-очереди от работы слоя) и эмпирическая (измерение). Ожидаемый диапазон: **от −0.2 до +1.5 мс/кадр**; принимать по факту A/B.

### 7.2 Создание очереди слоя (hooked_CreateDevice, cpp:2120–2303)

1. После вычисления `dd.compute_qf` из app-queueCreateInfos (cpp:2213–2232) — найти **dedicated compute-only семью**: `qf != все семьи, на которых app создал очереди`, flags содержат `COMPUTE` (и `TRANSFER`). На устройстве это family 1.
2. Расширить `mod_ci` (cpp:2185): добавить `VkDeviceQueueCreateInfo{queueFamilyIndex=compute_only_qf, queueCount=1}` в список `queueCreateInfos` (app-список уже копируется в `mod_ci` — расширить его, не подменяя).
3. Если dedicated-семьи нет либо `next_create` с расширенным списком вернул ошибку — retry с исходным `pCreateInfo` и **отключить offload** (`dd.offload_enabled=false`) → поведение как сегодня (graceful degradation, не флаг пользователя, а capability-detection).
4. После создания device: `dd.get_device_queue(device, compute_only_qf, 0, &dd.offload_queue)`; новые поля `DeviceData`: `offload_enabled`, `offload_qf`, `offload_queue`. В `g_queues` не регистрировать (эта очередь никогда не presents).
5. **Риск:** некоторые драйверы/игры чувствительны к доп. семьям на device. DXVK/VKD3D/gamescope WSI используют только свои очереди — низкий риск; acceptance — полный прогон §9.5 + игра.

### 7.3 Владение образами (ключевое проектирование)

| Образ | Сегодня | M4 | Обоснование |
|---|---|---|---|
| `virt_imgs[i]` | EXCLUSIVE, family 0 | **CONCURRENT {0, 1}** | Игра рендерит на family 0, compute-работа слоя — на family 1. Переход владения EXCLUSIVE каждый кадр (2 × ownership-transfer barrier) дороже выигрыша → concurrent |
| `slot_lr_imgs[s]` | EXCLUSIVE, family 0 | **EXCLUSIVE {1}** | Трогается только слоем (family 1): snapshot-запись (copy или folded pre-pass) + composite-чтение. С M3 — только family 1 |
| `hr_imgs[i]` | EXCLUSIVE, family 0 | **CONCURRENT {0, 1}** | Composite (family 1) пишет; hr→real copy (family 0, present-очередь) читает |
| `real_imgs[i]` | WSI, family 0 | **Без изменений** | **Нельзя** трогать с family 1: WSI swapchain-образы EXCLUSIVE на present-семье, ownership transfer из чужой семьи для WSI-образа небезопасен. Все записи в real (hr→real copy, OSD) остаются на очереди игры |
| `in_buf`/`out_buf`, `osd_buf` | EXCLUSIVE, HOST_CACHED GTT | **Без изменений** | Host-visible GTT + DMA-BUF; queue-ownership не требуется (доступ CPU/демона); точкой синхронизации остаётся fence-wait воркера |

Командные пулы: два пула на свопчейн — `pool_present` (на `present_qf`, как сегодня; cpp:1292–1315, 1638) и `pool_offload` (на `offload_qf`, family 1). Логика realloc при `present_qf != cmd_pool_qf` (cpp:2616–2645) расширяется параллельным offload-пулом; семантика retire не меняется.

### 7.4 Дизайн синхронизации: два submit на кадр

Сегодня (cpp:3394–3403) — **один** `vkQueueSubmit` на очереди игры: snapshot+pre+comp+hr→real+OSD, wait на game-семафоры, signal `present_sems[idx]`; его fence используется и воркером (ожидание pre-pass, cpp:1223–1238), и retire-present (cpp:2748–2834).

M4 разбирает кадр на два submit:

1. **Submit A — offload-очередь (family 1)**, cmd buffer из `pool_offload`:
   - wait на те же game wait-семафоры из `pPresentInfo` (cross-family wait бинарного семафора легален — семафор device-scoped);
   - барьеры (аналоги cp_pre/to_comp), snapshot-copy (или folded pre-pass при M3), pre dispatch, comp dispatch → запись в `hr_imgs[idx]`;
   - signal нового бинарного семафора `S_off[idx]` (новый массив параллельно `present_sems`, cpp:1650–1655) + fence `F_off`.
2. **Submit B — очередь игры (family 0)**, cmd buffer из `pool_present` (как сегодня):
   - wait на `S_off[idx]` (cross-queue зависимость: composite завершён до hr→real copy);
   - барьеры pre_cp/post_cp, `vkCmdCopyImage` hr→real (cpp:3372–3377), OSD-копия;
   - signal `present_sems[idx]` + fence `F_pres` — логика retire-present не меняется (cpp:2748–2834, watermark `min_inflight_fid` cpp:2829–2834).

Воркер (cpp:1160–1290): ожидание pre-pass-"fence" переносится с единого frame-fence на `F_off` (аналог wait_fences cpp:1223–1238 перед `run_daemon_slot`). `FenceEntry` (cpp:533–544) расширяется до двух fence на кадр (`F_off` под `worker_owns`, `F_pres` под `present_owns`); размер пула удваивается до `2×(img_count + RING_SLOTS)` — иначе исчерпание при пайплайне кадров.

Gated-кадры (M2, zero_lag): submit A не записывается вовсе (pre+NPU пропущены, §5.2); blit записывается в submit B (family 0 — GRAPHICS, §3 п.4). Под auto: gated-кадры → blit в submit B; не-gated → A+B.

Отказ offload-очереди: при любой ошибке `vkQueueSubmit` на submit A — лог, `dd.offload_enabled=false` на сессию, fallback на сегодняшний одно-submit путь (код сегодняшней записи сохраняется как fallback-ветка). Никаких пользовательских флагов.

CPU-цена: +1 `vkQueueSubmit` и +1 семафор на кадр (~10–40 µs CPU) — учтено в рисках (§7.5).

### 7.5 Риски и митигации

| Риск | Митигация |
|---|---|
| Драйвер отказывает в расширенном `queueCreateInfos` (family 1) | Retry-каскад §7.2 п.3 → offload выключен, поведение = сегодняшнее |
| Cross-family семафоры/fence — баги синхронизации (corruption, зависание) | Validation-прогон (§9.5); минимальная двухsubmit-структура; fallback-ветка одно-submit пути |
| CONCURRENT sharing virt/hr на RADV — нежелательное поведение | CONCURRENT только для layer-owned образов; WSI-образы не трогаем; матрица test-app + игра |
| Лишний submit = CPU-оверхед на слабом CPU-пути | Измеряется A/B (§9); принимать только при отсутствии регрессии p50 > 0.1 мс |
| Исчерпание fence-пула (2 fence/кадр) | Пул `2×(img_count + RING_SLOTS)`; retire-логика не меняется |
| Gamescope/Proton чувствительны к доп. семьям device | Низкий риск (WSI использует только свои очереди); полный прогон §9.5 + игра |
| Конфликт с M1 (direct-composite несовместим с composite на family 1) | §8.1/§8.3: при `offload_enabled` M1 автоматически деградирует до hr-intermediate |

### 7.6 Ожидаемый выигрыш, качество, acceptance

- **Трафик:** ~32 MB/кадр (snapshot 7.37 + pre 6.45 + composite ~18) уходят с present-очереди игры; на ней остаются hr→real 16.59 MB + OSD. Выигрыш — не сокращение трафика, а co-scheduling (игра рендерит N+1, пока слой обрабатывает N).
- **Оценка:** **от −0.2 до +1.5 мс/кадр** (§7.1). На полностью GPU-bound APTI — около нуля; на CPU/queue-bound моментах — до полного времени pre+comp.
- **Качество: байт-в-байт идентично** (те же шейдеры, те же данные, тот же порядок).
- **Acceptance:** функционально — APTI 720p→1080p активен (telemetry), 10-bit через `vk_swapchain_test_app --rgb10a2` зелёный; производительность — steady-state p50 на APTI ≥ +0.3 мс улучшения либо нейтраль (регрессия ≤ 0.1 мс) при доказанной стабильности; стабильность — 30 мин сессия, swapchain recreate (alt-tab/resize, `--recreate-midway`), daemon reconnect посреди рана (`systemctl --user restart linux-autosr-daemon`) без крашей/зависаний, validation чист (§9.5–9.6).

---

## 8. Взаимодействие методов, структура веток и слияние opt/all

### 8.1 Матрица совместимости

| Пара | Совместимость | Взаимодействие |
|---|---|---|
| M1 × M2 | Да | Ортогональны: M2 заменяет composite+copy на blit в gated-кадрах; M1 меняет назначение composite в не-gated кадрах. При zero_lag+M2 все кадры gated → M1 дремлет (без регресса) |
| M1 × M3 | Да | Разные концы конвейера (выход composite vs вход snapshot/pre). Текстуальный конфликт в barrier-регионе — разрешается порядком слияния (§8.3) |
| M1 × M4 | **Конфликт** | Direct-composite M1 пишет в `real_views` (WSI, family 0 EXCLUSIVE); composite M4 исполняется на family 1 → писать в WSI-образ не может. Разрешение: при `offload_enabled` M1 автоматически деградирует до hr-intermediate (`direct_dst=false`). Приоритет: топология M4 > назначение M1 |
| M2 × M4 | Да, с ограничением | Blit требует GRAPHICS (§3 п.4) → blit gated-кадров записывается только в submit B (очередь игры); submit A для таких кадров не создаётся |
| M3 × M4 | Да | Folded pre-pass исполняется на family 1; `slot_lr` EXCLUSIVE {1} (§7.3); fallback `comp_ds_cur_only` биндит virt (CONCURRENT) — легален |
| M2 × M3 | Да | Gated-кадры пропускают pre (folded pre на них не влияет); не-gated кадры используют folded pre |

### 8.2 Структура git-веток (стадия реализации; сейчас не создаются)

Пять веток от `main` @ `69ff3f0`:

| Ветка | Содержимое |
|---|---|
| `opt/m1-direct-composite` | Только M1, always-on |
| `opt/m2-gated-blit` | Только M2, always-on |
| `opt/m3-fold-snapshot` | Только M3, always-on (+ новый .comp/.spv) |
| `opt/m4-compute-queue` | Только M4, always-on (capability-detection — не флаг) |
| `opt/all` | Слияние всех четырёх |

Правила:

- **Никаких runtime-флагов**: каждая ветка содержит ровно один метод always-on (правило пайплайна). «Включён/выключен» у M4 — не пользовательский флаг, а определение capability устройства (§7.2 п.3) и fallback при ошибке (§7.4).
- Каждая `opt/mN` — один чистый коммит поверх `main` (или несколько, squash'нутых в один метод) с сообщением, ссылающимся на секцию этого SPEC.
- `opt/all` создаётся слиянием mN-веток в порядке §8.3; merge-коммиты не должны вносить поведение сверх юниона методов.

### 8.3 Порядок слияния opt/all и разрешение конфликтов

Порядок слияния (от наименее инвазивного к наиболее инвазивному):

1. `opt/m3-fold-snapshot` — локальная правка (шейдер pre-pass + snapshot-регион + барьеры).
2. `opt/m1-direct-composite` — назначение composite + удаление copy; текстуально пересекается с M3 в barrier-регионе.
3. `opt/m2-gated-blit` — обёртка всего async-пути gated-веткой.
4. `opt/m4-compute-queue` — реструктуризация submit/очередей; должна видеть финальное тело кадра.

Приоритет разрешения конфликтов в `hooked_QueuePresentKHR` (сверху вниз):

1. **M4** — внешний слой: выбор очереди и топология submit (A/B). При конфликте с назначением M1 побеждает M4 (M1 деградирует до hr).
2. **M2** — первое решение в теле кадра: gated → blit на очереди игры, без submit A (при zero_lag дополнительно + пропуск pre/NPU).
3. **M3** — snapshot/pre-pass секция: folded pre вместо copy; объединённый барьер cp_pre+to_comp.
4. **M1** — composite-секция: `direct_dst` при легальности и выключенном offload; иначе hr-intermediate + copy внутри submit B.

Правило текстовых конфликтов: позднее вливаемая ветка адаптируется к ранее влитой в своей зоне; при семантическом конфликте — приоритет выше; любой merge, изменивший barrier-структуру, обязан пройти validation-прогон (§9.5) до следующего слияния.

### 8.4 Известные компромиссы (AGENTS.md §1 — подсветить неоптимальные решения)

- **M2+zero_lag = потеря NPU-residual на всех кадрах** (продуктовый tradeoff; open question §10.1). Корневая причина: zero_lag гейтит все кадры by design (cpp:2937–2938); у blit нет residual. Почему нельзя уйти сейчас: в рамках M2 (дешёвый путь для gated-кадров); полное решение — продуктовое решение о семантике zero_lag (§10).
- **M1 под M4 деградирует до hr-intermediate** — теряется выигрыш 16.59 MB copy при активном offload. Корневая причина: WSI-образы EXCLUSIVE на present-семью; composite на family 1 не может в них писать. Почему нельзя уйти сейчас: делать WSI-образы CONCURRENT небезопасно/не определено для WSI-реализаций; будущий путь — exportable/imagefd-схема или WSI с подтверждённой CONCURRENT-поддержкой (§10.5).
- **Fallback одно-submit путь сохраняется в коде** (M4) — дублирование тела async-пути. Корневая причина: graceful degradation без флагов; будущее: удалить после-production-проверки M4 либо оставить как постоянный capability-fallback.

---

## 9. Протокол измерений (A/B на A Plague Tale: Innocence)

### 9.1 Ветки под тестом

`main` (baseline), `opt/m1-direct-composite`, `opt/m2-gated-blit`, `opt/m3-fold-snapshot`, `opt/m4-compute-queue`, `opt/all`. Шесть состояний, идентичная процедура деплоя.

### 9.2 Сборка и деплой на «Рогалике»

Доступ к устройству: `sshpass -p 1111 ssh deck@xboxallyx.local`; login-shell — fish → все команды оборачивать в `ssh deck@xboxallyx.local "bash -c '...'"`; scp без `~` в путях.

Процедура на каждую ветку:

1. **Бэкап** (один раз перед первой веткой): `cp ~/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so ~/Linux-Auto-SR/run/backup_fix_<date>/` + per-branch `.so.bak-<branch>` перед каждой заменой. Для M3 — бэкап `cs_autosr_pre_s2d_u8*.spv`.
2. **scp исходников** с Mac: `scp deployment/vulkan_layer/vk_layer_linux_autosr.cpp deck@xboxallyx.local:Linux-Auto-SR/repo/deployment/vulkan_layer/` (+ для M3 — скомпилированный `.spv` в `Linux-Auto-SR/repo/deployment/gamescope/shaders/`; слой ищет там через `shader_path`, cpp:324–332, либо через `LINUX_AUTOSR_SHADER_DIR`).
3. **Сборка на устройстве** (без cmake; флаги по CMakeLists.txt:11–12):
   `g++ -std=c++17 -O3 -Wall -fPIC -shared -fvisibility=hidden -I~/Linux-Auto-SR/repo/deployment/gfx_pipeline ~/Linux-Auto-SR/repo/deployment/vulkan_layer/vk_layer_linux_autosr.cpp -o ~/Linux-Auto-SR/vulkan_layer/libVkLayer_linux_autosr.so -ldl -lpthread -Wl,-Bsymbolic -static-libstdc++ -static-libgcc`
4. **Шейдеры M3**: `glslangValidator -V --target-env vulkan1.2 cs_autosr_pre_s2d_u8_fold.comp -o cs_autosr_pre_s2d_u8_fold.comp.spv` (паттерн scripts/test_vklayer_local_wsl.sh:33–38; отдельного 10-bit-варианта pre-pass не нужно — r32ui snapshot-путь формат-агностичен, §6.2). scp .spv; бэкап оригинала.
5. **Рестарт**: демон не трогается (слой от него независим); перезапуск игры/Steam-сессии — слой грузится per-process. Манифест `~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json` не меняется.
6. **Откат**: восстановить `.so.bak-<branch>` (+ .spv), перезапуск игры.

### 9.3 Фиксированные настройки игры (APTI)

- Внутреннее разрешение 1280×720 (gamescope 720p override / внутриигровые 720p), выход 1920×1080;
- Идентичный внутриигровой графический пресет во всех прогонах (зафиксировать в run-log); без ray tracing;
- Идентичный handheld-профиль/TDP, идентичный Decky-конфиг: `res_gain=1.5`, `sharpness=0`, `pacing_mode` — по решению baseline (§9.7);
- Тот же сейв/сцена/маршрут; фоновая нагрузка отсутствует;
- Логировать: билд игры/Proton-версия, модель демона `s2d_c64b1`, ядро.

### 9.4 Метрики на прогон

- **Warmup:** ≥60 с (отбрасывается: компиляция шейдеров, DCC, ramp-up частот).
- **Steady-state:** ≥5 мин (≥3000 кадров) на фиксированном маршруте.
- **Первичные метрики** (telemetry.json, `~/Linux-Auto-SR/run/telemetry.json`, сэмплирование каждые 1 с): steady-state **средние** `p50_ms`, `p95_ms`, `fps` за окно (не моментальный срез).
- **Кросс-чек:** frame-trace CSV (`LINUX_AUTOSR_FRAME_TRACE_PATH`, cpp:639–648, 2957–2961): распределение `dt_ms` по окну (p50/p95/p99, гистограмма); MangoHud FPS как независимый источник.
- **Sanity счётчиков** (по веткам): отношение `npu_frames/total_frames` соответствует ожидаемому гейтингу; `motion_gated_frames`, `skipped_pre_frames`, `reused_slot_frames` — правдоподобны; `layer_queue_submits` ≈ числу present (для M4/opt-all с активным offload — ×2); `daemon_online=true` всё окно; отсутствие reconnect'ов в логах.
- **Качество:** скриншоты в фиксированных точках + capture-diff через `LINUX_AUTOSR_CAPTURE_DIR` (PPM, cpp:3435–3477): M1/M3/M4 — байт-идентично main (0 отличий); M2 — визуальная оценка (ожидаемая мягкость) + скриншоты пользователю.
- **Повторы:** ≥2 прогона на ветку; в отчёт — медиана. Порядок: main → m3 → m1 → m2 → m4 → all → main (контрольный повтор; если контрольный main отличается от первого > 0.15 мс p50 — повторить «съехавшие» ветки).

### 9.5 Матрица стабильности (на каждую ветку, до прогонов производительности)

| Сценарий | Метод |
|---|---|
| Validation layer | `vk_swapchain_test_app` с `VK_LAYER_KHRONOS_validation`: матрица `--srgb`, `--rgb10a2`, `--pipelined`, `--recreate-midway`, `--target-fps 45/60/90` — ноль ошибок/предупреждений, атрибутируемых слою |
| Swapchain recreate в игре | Alt-tab ×10, смена окно↔полный экран, смена разрешения |
| Resize | Непрерывное изменение размера окна под нагрузкой |
| Daemon reconnect | `systemctl --user restart linux-autosr-daemon` посреди рана ×3: слой не крашится/не зависает; `skipped_pre_frames` растёт во время недоступности, восстанавливается после (auto-reconnect cpp:1209–1218, 1259–1276) |
| Длинная сессия | ≥30 мин непрерывной игры без деградации (p95 не растёт монотонно) |

### 9.6 Сводные критерии приёмки по методам

| Метод | Функционально (вкл. 10-bit) | Производительность на APTI (steady-state p50 vs main) | Стабильность |
|---|---|---|---|
| M1 | Апскейл активен; capture-diff = 0 байт; `--rgb10a2` и `--srgb` зелёные | ≥ +0.2 мс улучшения; регрессия p95 ≤ 0.5 мс | §9.5 полностью |
| M2 | Апскейл активен (auto) / blit-путь детерминирован (zero_lag); скриншоты приняты пользователем | zero_lag: ≥ +1.0 мс; auto: ≥ +0.3 мс на gated-кадрах (средний p50 не регрессирует) | §9.5 полностью |
| M3 | capture-diff snapshot = 0 байт; `--rgb10a2` зелёный | ≥ +0.05 мс либо нейтраль (±0.1 мс — шум); регрессии нет | §9.5 полностью |
| M4 | Байт-идентично main; offload активен (`layer_queue_submits` ×2) либо корректно disabled | ≥ +0.3 мс улучшения ИЛИ нейтраль (регрессия ≤ 0.1 мс) при доказанной стабильности | §9.5 полностью + focus на cross-queue sync |
| opt/all | Юнион функциональных критериев; capture-diff M1/M3-компоненты = 0 | Сумма ожидаемых выигрышей минус пересечения; итоговый p50-дельта ≥ +1.0 мс (zero_lag) | §9.5 полностью |

Пороги — предложения analyst'а; финальные значения подтверждает пользователь (§10.6).

### 9.7 Решение baseline: zero_lag vs auto

**Рекомендация: основной протокол — `zero_lag` (текущий конфиг пользователя), обязательный дополнительный прогон — `auto` для M2 и opt/all.**

Обоснование:

1. Симптом («теряю 10–20 FPS при включённом апскейлере») наблюдался пользователем в его повседневном конфиге `zero_lag` — измерять нужно в нём, иначе результаты нерелевантны жалобе.
2. M1/M3/M4 в zero_lag работают ровно так же, как в auto (composite исполняется каждый кадр; gate=1 лишь масштабирует residual через `w_mot`) — разница baseline на них не влияет, достаточно одного прогона.
3. M2 качественно меняет поведение: при zero_lag все кадры гейтированы → весь вывод становится bilinear (открытый вопрос §10.1); при auto blit задевает только gated-кадры. Поэтому M2 обязан иметь прогон в обоих режимах: zero_lag — чтобы измерить максимум выигрыша, auto — чтобы оценить «продуктово-разумный» вариант.
4. opt/all дополнительно прогоняется в auto: именно там живёт полный pacing-конвейер (чередование gated/non-gated), и там видны все взаимодействия §8.1.

Итого матрица: 6 веток × zero_lag + {M2, opt/all} × auto = 8 прогонов-сессий (× ≥2 повтора).

---

## 10. Открытые вопросы и решения, необходимые от пользователя

> Этот раздел — единственное место, где требуется явное решение пользователя до стадии реализации. Остальные разделы самодостаточны.

1. **M2 + zero_lag: допустима ли потеря NPU-residual на всех кадрах?** При zero_lag M2 превращает весь вывод в bilinear-апскейл (мягче текущей zero_lag-картинки, где residual работает в статике через `w_mot`). Варианты: (a) принять — maximum FPS; (b) M2 при zero_lag не активировать (только auto); (c) изменить семантику zero_lag. **Требуется решение.**
2. **M2 + zero_lag: пропускать ли pre+NPU на gated-кадрах?** SPEC рекомендует пропускать (§5.2 п.3): экономит NPU-power (демон сейчас жёг бы ~50–96% загрузки ради неиспользуемого вывода) и эквивалентен production-пути bypass. Альтернатива — держать NPU «тёплым» для мгновенного переключения в auto. **Подтвердить рекомендацию или выбрать альтернативу.**
3. **Baseline-протокол:** подтвердить «zero_lag основной + auto для M2/opt-all» (§9.7).
4. **GPU тестовой сессии:** по брифу задачи — iGPU 890M (GFX1150, family 0/1 как в §1.1); по AGENTS.md gamescope запускается с `--prefer-vk-device 1002:7550` (eGPU RDNA4). Топология очередей M4 (§7.2) зависит от того, какой GPU реально видит слой. **Подтвердить, на каком GPU проходят A/B-прогоны** (и при eGPU — пересчитать family-расклад до реализации M4).
5. **M1 × M4:** принять разрешение «при offload M1 деградирует до hr-intermediate» (§8.1)? Альтернатива — aggressive-вариант с CONCURRENT-sharing для WSI-образов (высокий риск, вне первой итерации).
6. **Пороги приёмки** (§9.6) — принять как pass/fail или как informational (решение по каждой ветке вручную по данным A/B)?
7. **Правило для M4 в opt/all:** если автономный A/B M4 покажет регрессию p50 > 0.1 мс — исключить M4 из финального merge (opt/all = M1+M2+M3)? SPEC рекомендует «исключить».
8. **10-bit acceptance:** достаточно ли покрытия `vk_swapchain_test_app --rgb10a2` (APTI — 8-bit DX11/DXVK), или требуется реальная 10-bit игра?
9. **Telemetry:** добавить ли счётчик `blit_frames` (additive, малая правка cpp:848–940) для наблюдаемости M2?
10. **Судьба веток после acceptance:** merge opt/all в main одним коммитом или оставить branches как экспериментальные? (Решение после реализации.)

---

## 11. Вне объёма работ (out of scope)

| Пункт | Обоснование одной строкой |
|---|---|
| Оптимизация NPU-модели/демонa (s2d_c64b1 inference) | Не является per-frame GPU overhead слоя; отдельный workstream |
| Микро-оптимизации шейдеров (RCAS-тюнинг, LDS, wave32/64) | Ортогональны и искажают A/B-измерения M1–M4; при необходимости — отдельная итерация |
| Изменения gamescope-композитора | Другой компонент; слой не должен требовать патчей gamescope для этих оптимизаций |
| Производительность sync-режима (`LINUX_AUTOSR_SYNC=1`) | Отладочный путь (cpp:3107–3255), не production |
| CPU-оверхед present-хука (мьютексы, JSON-telemetry) | Диагноз — GPU-side X ≈ 1.5–3 мс; CPU-сторона не является узким местом |
| VRR / panel self-refresh / частотные таблицы | Display-stack, не слой; вне per-frame GPU-работы |
| Прочие разрешения/соотношения (не 720p→1080p) | Константы слоя зафиксированы (cpp:50–57); обобщение — отдельная задача |
| Другие игры, кроме APTI, в протоколе | APTI — зафиксированный тестовый стенд пользователя; юнит-матрица test-app покрывает форматы |
| Windows/DX12-путь | Другая реализация (проект — Linux Vulkan layer) |
| Изменения логики daemon reconnect | Касается только стабильности (проверяется в §9.5), не производительности |
| Развитие dump/capture-инструментария | Только адаптация под M1 (§4.3 п.6); развитие тулинга — отдельно |

---

*Конец SPEC. Документ не коммитить до решения открытых вопросов §10.*
