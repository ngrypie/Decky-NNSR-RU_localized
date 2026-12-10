# Реализационная заметка: compute-queue, двухходовой критерий выбора offload-семьи

> **Контракт:** `docs/ARCH_fps_optimization.md` §3.3 (rev.-заметка 09.12.2026 + §3.3.1 пп.1–5).
> **База:** ветка `opt/compute-queue` @ `45035c2`, worktree `/Users/sergey/pet_projects/nnsr-wt/compute-queue`.
> **Файл:** `deployment/vulkan_layer/vk_layer_linux_autosr.cpp` (строки — по `45035c2`).
> **Суть:** старый критерий (только «dedicated-семья вне списка приложения») для DXVK-игр не срабатывает:
> DXVK всегда включает compute-семью как transfer-очередь (`enableQueues()`, `dxvk_device_info.cpp`;
> transfer-семья не найдена → `transfer = computeQueue` = f1, queueCount=1; очередь реально используется —
> `dxvk_adapter.cpp`: `deviceQueues.transfer = getDeviceQueue(...)`) → f1 в списке приложения → вынос отключался
> (`offload disabled: no dedicated compute queue family`). Добавляется **ход 2**: если у семьи из списка
> приложения есть свободная очередь (`idx_app < physical queueCount`), расширяется **копия** её QI
> (`queueCount += 1`, приоритеты — копия + `0.5f`). Добавить второй QI той же семьи **нельзя**:
> VUID-VkDeviceCreateInfo-queueFamilyIndex-02802 (уникальность `(queueFamilyIndex, flags)`);
> расширенный `queueCount` обязан быть ≤ physical (VUID-VkDeviceQueueCreateInfo-queueCount-00382).

## Точки изменения

### 1. `DeviceData` (строки 371–375)
Добавить поле `uint32_t offload_idx = 0;`. Комментарий 371–372 («dedicated-семья … вне списка приложения»)
заменить на «compute-семья по двухходовому критерию (ARCH 3.3.1 п.1, rev. 09.12.2026)».

### 2. Сбор свойств семейств (2333–2342)
Сейчас сохраняются только flags (`qf_flags`). Ходу 2 нужен physical `queueCount` каждой семьи →
сохранить рядом: локальный `std::vector<uint32_t> qf_counts(qfc);` + `qf_counts[i] = qfp[i].queueCount`.
Выбор завершается внутри `hooked_CreateDevice` — локальной переменной достаточно (в `DeviceData` не класть).

### 3. Скан выбора семьи (2344–2356) — ЗАМЕНИТЬ на двухходовой
Флаговый фильтр без изменений: `(qf_flags[f] & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) == оба`.
Обход детерминированный — физический порядок семей; при нескольких подходящих берётся первая.

```cpp
int32_t offload_qf = -1;
uint32_t offload_idx = 0;

// Ход 1 (сегодняшнее поведение): семья НЕ в списке приложения → индекс 0.
for (uint32_t f = 0; f < qf_flags.size(); ++f) {
    if (флаговый фильтр не прошёл) continue;
    bool in_app = false;
    for (i по pCreateInfo->pQueueCreateInfos)
        if (qi[i].queueFamilyIndex == f) { in_app = true; break; }
    if (!in_app) { offload_qf = f; offload_idx = 0; break; }
}

// Ход 2 (DXVK): семья ИЗ списка приложения, QI с flags==0, idx_app < physical queueCount.
if (offload_qf < 0) {
    for (uint32_t f = 0; f < qf_flags.size(); ++f) {
        if (флаговый фильтр не прошёл) continue;
        const VkDeviceQueueCreateInfo* aq = nullptr;
        uint32_t idx_app = 0;
        for (i по pCreateInfo->pQueueCreateInfos)
            if (qi[i].queueFamilyIndex == f && qi[i].flags == 0) { aq = &qi[i]; idx_app += qi[i].queueCount; }
        // по 02802 валидный CI даёт не более одного QI с (f, flags=0); сумма — на всякий случай
        if (aq && idx_app < qf_counts[f]) { offload_qf = f; offload_idx = idx_app; break; }
    }
}
```

Целевой стек: f0 (флаги G|C|T|S, physical count=1, у приложения 1) — ход 2 не проходит (`1 < 1` ложно);
f1 (C|T|S, physical count=4, у приложения 1) — `idx_app=1 < 4` → **offload_qf=1, offload_idx=1**.
f2/f3/f4 (video decode/encode, sparse) — флаговый фильтр не проходят.
Если ход 2 выбрал graphics-семью приложения (иная конфигурация device) — пометить в run-log
(легально, но выигрыш не гарантирован; ARCH §3.3.1 п.1).

### 4. Вектор QI (2362–2380)
Паттерн и lifetime без изменений (`ext_qis` — копия app-списка, живёт до возврата `next_create`).
Развилка по ходу:

- **Ход 1** — как сегодня (2374–2377): отдельный QI `{offload_qf, count=1, priorities=[0.5f]}` + `push_back`.
- **Ход 2** — в `ext_qis` найти копию QI приложения для `offload_qf` (`flags == 0`) и в ней:
  - `queueCount += 1`;
  - `pQueuePriorities` → **локальный** `std::vector<float> offload_prios` (объявить в том же scope,
    что и `ext_qis`, — обязан жить до возврата `next_create`; CreateDevice — не per-frame, INV-2 ок):
    скопировать `queueCount` значений приложения (без изменений — приоритеты его очередей сохраняются)
    и дописать `0.5f` для новой очереди. Массив приоритетов обязан содержать ровно `queueCount` элементов
    (VUID-VkDeviceQueueCreateInfo-pQueuePriorities-parameter; значения 0..1 — …-00383).
  - память приложения НЕ мутировать (все изменения — в копиях).
- Если у QI приложения `pQueuePriorities == NULL` (возможно только при maintenance12,
  VUID-VkDeviceQueueCreateInfo-maintenance12-12535) — ход 2 не выполняется: `offload_qf = -1`
  (graceful, capability detection; INV-4).
- `mod_ci.queueCreateInfoCount` / `mod_ci.pQueueCreateInfos` (2378–2379) — без изменений.

### 5. Retry-каскад (2386–2397) — НЕ ТРОГАТЬ
Восстановление ИСХОДНЫХ `queueCreateInfoCount`/`pQueueCreateInfos` (extensions слоя сохраняются) покрывает
оба хода: при ошибке `next_create` откатывается список приложения, копия `ext_qis` отбрасывается,
`offload_enabled=false`.

### 6. Получение очереди + логи (2504–2518)
- 2508: `dd.get_device_queue(*pDevice, dd.offload_qf, offload_idx, &dd.offload_queue)` — индекс больше не
  хардкод 0; сохранить `dd.offload_idx = offload_idx`.
- 2511: лог → `"compute-queue offload enabled qf=%u idx=%u\n"` (на целевом стеке: `qf=1 idx=1`).
- 2513–2514 (null-queue WARN) и 2517 (disabled) — причину сделать различимой: «нет семьи COMPUTE|TRANSFER» /
  «все очереди семьи заняты приложением (idx_app == physical queueCount)» / «pQueuePriorities == NULL».
- Комментарий 2504–2505 обновить (индекс вычисленный, ARCH 3.3.1 п.4).

### 7. DIAG-печать
Временная диагностика (`DIAG CreateDevice…`, `DIAG qf scan…`) из worktree уже откачена (проверено: совпадений
нет). Не возвращать; наблюдаемость покрывает лог `offload enabled qf=%u idx=%u` + run-log раскладки семейств.

## Инварианты / что НЕ ломается
- **INV-1:** запись в `real_imgs` — только submit B на очереди игры; offload-очередь — отдельный handle,
  real_imgs приложению не видны (игра получает `virt_imgs`).
- **Sharing-матрица §3.3.2:** offload_qf=f1 ≠ gfx_qf=f0; union/дедупликация (1414–1439) не меняется;
  `real_imgs`/host-buffers — без изменений.
- Retry-каскад (принятые исправления ревью), M1-фикс (wait в offline-ветке воркера), правило исключения
  p50 > 0.1 мс (решение пользователя) — не трогать.
- Никаких runtime-флагов (INV-4): on/off = capability detection.

## Acceptance (ARCH §3.3)
Сборка `-Wall` clean; в run-log игры `offload enabled qf=1 idx=1`; capture-diff vs main = 0 байт;
telemetry `layer_queue_submits ≈ 2 × present`; validation-прогон — ноль ошибок, атрибутируемых слою
(focus: создание device/очередей); A/B p50 ≥ 2 прогона (zero_lag) — при регрессии > 0.1 мс ветка
исключается из opt/all (§4.3).
