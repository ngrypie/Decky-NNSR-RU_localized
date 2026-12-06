> 🇷🇺 **Это форк оригинального репозитория [nobrainmonkey/Decky-NNSR](https://github.com/nobrainmonkey/Decky-NNSR).**
>
> В этом форке переведены на русский язык: интерфейс плагина Decky, сообщения бэкенда и Vulkan-слоя, сообщения установщика (`install.sh`), README (корневой и плагина), а также документация по методологии и бенчмаркам (`docs/METHODOLOGY_AND_BENCHMARKS.md`). Остальная документация (EXPERIMENTS.md, RESEARCH.md, ARCHITECTURE.md, `results/*.md`, `uninstall.sh`) оставлена на английском языке. Техническая часть (модели, обучение, бенчмарки) наследуется от оригинала без изменений.
>
> Все права принадлежат оригинальному автору — [nobrainmonkey](https://github.com/nobrainmonkey). Спасибо за проект!

# Decky-NNSR (Linux Auto SR) — нейросетевое пространственное супер-разрешение для портативных консолей на AMD XDNA 2 и Bazzite

**Decky-NNSR (`Linux Auto SR`)** — открытый стек нейросетевого пространственного супер-разрешения `720p → 1080p` (`1.5×`), не зависящий от конкретной игры, созданный для портативных консолей на **Bazzite Linux + Gamescope** с чипами **AMD Ryzen AI Z2 Extreme** (**XDNA 2 NPU `50 TOPS aie2p 6×8`** + **Radeon 890M `RADV GFX1150`**); проверен end-to-end на физическом устройстве **ROG Xbox Ally X**.

- **Нулевая интеграция в игровой движок**: прозрачно работает с играми на DX9/DX11 (`DXVK`), DX12 (`vkd3d-proton`) и нативным Vulkan (**8-bit SDR** и **UE5 10-bit `RGB10A2` SDR**) без векторов движения и буферов глубины.
- **100% нативная среда выполнения в Bazzite (ноль контейнеров в рантайме)**: работает напрямую в userspace хоста Bazzite (`~/Linux-Auto-SR`) без каких-либо изменений в неизменяемом `ostree` rootfs и без запущенных контейнеров Podman/Distrobox (`podman ps` всегда пуст).
- **Zero-Copy `DMA-BUF` + нативное выполнение `NHWC UINT8` на XDNA 2**: 1 подграф VitisAI DPU, 0 операций с переходом на CPU, 0 накладных расходов CPU на `Transpose`/`QuantizeLinear`, пакетная отправка в Vulkan-слое одним `vkQueueSubmit` и привязка демона к E-ядрам Zen 5c (`CPUWeight=1000`, `RTKit nice=-15`).
- **Двухуровневая линейка, спроектированная под 25-Вт TDP портативных консолей**: дистиллирована из учителя `NAFGameTeacher` (`2.54M`) со сворачиваемыми блоками `RepDBBECB3x3`, точностью остатка `2^-9` (`±0.25`) и QAT по степеням двойки (потеря от квантования `≤ 0.08 dB`):
  - **`Quality` *(флагман по умолчанию — `s2d_c64b2_m4`, 96.4K параметров, 101 KB)***: **`36.50 dB`** (`v2`) / **`32.98 dB`** (`v3`), **`+2.46 dB`** к AMD FSR 1.0 на `AAA TAA`, наименьшее мерцание между кадрами, **`9.56 ms`** под высокой параллельной нагрузкой GPU+CPU (`57.4%` загрузки при 60Hz, джиттер p99 `0.26 ms`).
  - **`Perf` *(`s2d_c64b1_m4`, 59.5K параметров, 63 KB)***: **`36.35 dB`** (`v2`) / **`32.78 dB`** (`v3`), наименьший трафик DRAM LPDDR5X (`64.82 MB`), **`8.35 ms`** @ 60Hz (`50.1%` загрузки) и **`8.14 ms` @ 120Hz VRR (`96.7%` кадров в реальном времени на NPU)**.

> 📖 **Подробная документация**: полное построение датасета, аудит нулевой утечки данных, дистилляция `NAFGameTeacher`, шаги оптимизации `RepDBBECB` + `2^-9` PoT-QAT, абляция single-scale `S2D` vs multi-scale `UNet-AutoSR` и анализ пропускной способности памяти 25-Вт APU — смотрите в **[`docs/METHODOLOGY_AND_BENCHMARKS.md`](docs/METHODOLOGY_AND_BENCHMARKS.md)** и **[`results/m5_pareto_pruning_report.md`](results/m5_pareto_pruning_report.md)**.

---

## 1. Установка для пользователей (Bazzite Linux / ROG Xbox Ally X)

### Требования
1. **Bazzite Linux** на портативной консоли с AMD Ryzen AI XDNA 2 (например, ROG Xbox Ally X) с активным `/dev/accel/accel0`.
2. **[Decky Loader](https://decky.xyz/)** (`v3.x`, опционально, но рекомендуется — управление из меню быстрого доступа прямо в игре).
3. **Официальные пакеты среды выполнения NPU AMD для Linux** *(нужны один раз на чистой машине, чтобы SDK был развёрнут в `~/Linux-Auto-SR/native_sdk`)* — положите оба файла в `~/Downloads`:
   - `RAI_1.9_Linux_NPU_XRT.zip`
   - `ryzen-ai-runtime_1.9.0-1_amd64.deb`

### Установка одной командой
Откройте **Терминал** в десктопном режиме Bazzite (или подключитесь по SSH) и выполните:

```bash
git clone https://github.com/ngrypie/Decky-NNSR-RU_localized.git
cd Decky-NNSR-RU_localized
bash install.sh
```

Что автоматически устанавливает `install.sh` (всё автономно внутри `~/Linux-Auto-SR`):
- Предкомпилированный неявный слой Vulkan для swapchain, зависящий только от `libc.so.6` (`prebuilt/linux-x86_64/libVkLayer_linux_autosr.so` → `~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json`).
- Нативный zero-copy `DMA-BUF` демон XDNA 2 (`autosr-dmabuf-daemon`) + пользовательский сервис (`linux-autosr-daemon.service`, по умолчанию `--profile quality`) — одноразовый контейнер распаковки сразу останавливается, поэтому **во время игры контейнеры не запущены**.
- Готовый **плагин Decky Loader 3.x** (`~/homebrew/plugins/linux-autosr/`, `npm`/`pnpm` не нужны; автономный ZIP также доступен в [`releases/Decky-NNSR-plugin.zip`](releases/Decky-NNSR-plugin.zip)).

### Как использовать в игровом режиме
1. Нажмите кнопку **меню быстрого доступа (`...`)** → откройте **Linux Auto SR**.
2. Убедитесь, что переключатели **«Включить супер-разрешение Auto SR (XDNA 2 NPU)»** и **«Глобальный режим без аргументов запуска (Steam и Faugus)»** включены (аргументы запуска `%command%` для каждой игры не нужны).
3. Запустите игру и установите в её настройках разрешение **`1280×720`** (в окне или в полноэкранном режиме):
   - **`Quality` (по умолчанию)**: наилучшая резкость изображения, сглаживание и временная стабильность для 60 FPS при TDP 25W.
   - **`Perf`**: сверхлёгкий режим для энергосбережения 15–25W или для игр с 120Hz VRR.
   - **Живое управление**: настраивайте **интенсивность AI-детализации (`res_gain`)**, опциональную **резкость против звона** (CAS Sharpness, по умолчанию `0.00`), **оверлей телеметрии OSD** и **индивидуальные настройки для каждой игры** (`SteamAppId`) в реальном времени, без перезапуска игры.

<details>
<summary><b>Необязательный ручной аргумент запуска и полное удаление</b></summary>

Если вы выключите **глобальный режим** в Decky (или используете систему без Decky Loader), подключайте Decky-NNSR для каждой игры через аргументы запуска Steam:
```bash
# Профиль Quality по умолчанию (s2d_c64b2_m4)
~/Linux-Auto-SR/bin/autosr-launch %command%

# Профиль Perf / 120Hz (s2d_c64b1_m4)
LINUX_AUTOSR_PROFILE=perf ~/Linux-Auto-SR/bin/autosr-launch %command%
```

Чтобы полностью удалить Decky-NNSR без остатка в rootfs:
```bash
bash ~/Linux-Auto-SR/repo/uninstall.sh
```
</details>

---

## 2. Основные результаты бенчмарков

### 2.1 Финальная парето-оптимальная продакшн-линейка + ключевые абляции

Оценено на кадрах, не входивших в обучение: **`v2` (471 кадр + 120 временны́х пар)** и **`v3` (480 строго непересекающихся разнородных кадров + 120 временны́х пар)**, а также в параллельном стресс-тесте Full-F8 на физическом **ROG Xbox Ally X** (`12` потоков CPU + `~88%` загрузки GPU Radeon 890M + Gamescope WSI, NPU DPM по умолчанию `auto`):

| Уровень / кандидат | Веса (`deployment/onnx/npu_u8io/`) | Параметры / ONNX | DRAM R/W | 3D PSNR `v2` (`AAA TAA`) | 3D PSNR `v3` (`AAA TAA`) | Мерцание `v3` ↓ | XAX, idle | XAX F8 60Hz, среднее / p99 (загрузка) | XAX F8 120Hz (`npu_frames`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`quality` *(по умолчанию)*** | **`s2d_c64b2_m4_pureconv_xint8_u8io.onnx`** | `96.4K` (`101 KB`) | `92.9 MB` | **`36.50 dB` (`37.63`)** | **`32.98 dB` (`32.78`)** | **`3.606`** | `4.71 ms` | **`9.56 / 10.89 ms` (`57.4%`)** | `9.14 ms` (`419/480`) |
| **`perf`** | **`s2d_c64b1_m4_pureconv_xint8_u8io.onnx`** | `59.5K` (`63 KB`) | **`64.8 MB`** | **`36.35 dB` (`37.34`)** | **`32.78 dB` (`32.52`)** | `3.687` | **`3.77 ms`** | **`8.35 / 12.80 ms` (`50.1%`)** | **`8.14 ms` (`464/480`)** |
| *Трек B (multi-scale)* | *`unet_quality_m4` (архивирована)* | `1.44M` (`1.44 MB`) | `78.4 MB` | `36.41 dB` (`37.35`) | `32.86 dB` (`32.75`) | `3.690` | `5.34 ms` | `10.42 / 11.87 ms` (`62.5%`) | `11.16 ms` (`351/480`) |
| *Устаревший XAX-60* | *`s2d_xax60` (заменён)* | `170.3K` (`176 KB`) | `149.2 MB` | `36.24 dB` (`36.90`) | `~32.55 dB` | — | `6.70 ms` | `13.12 / 17.60 ms` (`78.7%`) | `12.76 ms` (`310/480`) |
| *AMD FSR 1.0* | *шейдеры EASU + RCAS* | — | — | `34.41 dB` (`35.16`) | `31.12 dB` (`30.79`) | `4.523` | — | *(работает на ALU GPU)* | — |
| *Bicubic* | *5-tap / cubic (базовый)* | — | — | `34.57 dB` (`34.65`) | `31.14 dB` (`30.32`) | `4.379` | — | — | — |
| *`NAFGameTeacher`* | *FP32-учитель, верхняя граница* | `2.54M` (FP32) | — | *`37.72 dB` (`39.63`)* | *`33.73 dB` (`34.28`)* | *`3.260`* | — | *(офлайн-учитель при обучении)* | — |

### 2.2 Разбивка по категориям (наборы, не входившие в обучение: `v2` — 471 кадр, `v3` — 480 кадров; XINT8)

| Метод (`720p → 1080p`) | `v2 SRGD UE5` | `v2 AAA No-AA` | `v2 AAA TAA` | `v2 3D+HUD [HUD]` | `v3 SRGD UE5` | `v3 AAA No-AA` | `v3 AAA TAA` | `v3 3D+HUD [HUD]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 40.20 dB | 35.94 dB | 34.65 dB | 27.49 `[15.32]` | 34.71 dB | 32.71 dB | 30.32 dB | 26.84 `[15.48]` |
| AMD FSR 1.0 (`EASU+RCAS`) | 39.36 dB | 35.76 dB | 35.16 dB | 27.33 `[15.12]` | 34.38 dB | 32.62 dB | 30.79 dB | 26.70 `[15.29]` |
| Устаревший `s2d_xax60` (`170.3K`) | **42.05 dB** | 37.84 dB | 36.90 dB | 28.18 `[15.81]` | — | — | — | — |
| **`Perf: s2d_c64b1_m4` (`59.5K`)** | 41.65 dB | 37.96 dB | 37.34 dB | 28.45 `[16.06]` | 36.14 dB | 34.35 dB | 32.52 dB | 28.11 `[16.55]` |
| **`Quality: s2d_c64b2_m4` (`96.4K`)** | 41.55 dB | **38.23 dB** | **37.63 dB** | **28.59 `[16.19]`** | **36.27 dB** | **34.57 dB** | **32.78 dB** | **28.32 `[16.77]`** |

- **Выигрыш в реальных играх**: по сравнению с AMD FSR 1.0, `Quality` (`s2d_c64b2_m4`) даёт **`+2.47 dB`** на `v2 AAA No-AA`, **`+2.46 dB`** на `v2 AAA TAA`, **`+1.99 dB`** на `v3 AAA TAA`, **`+1.48 dB`** на тексте HUD в `v3` и **на 20.3% меньше мерцания** между кадрами, а также сокращает трафик памяти LPDDR5X на **38%** по сравнению с устаревшим `s2d_xax60` (**56%** сокращения в режиме `Perf`).

### 2.3 Сетки визуального сравнения (4× nearest-neighbor-зум вывода 1080p)

Кадры бок о бок для `AMD FSR 1.0`, `M2 Baseline`, `Perf (s2d_c64b1_m4)`, `Quality (s2d_c64b2_m4)`, `unet_quality_m4` и `1080p Ground Truth` находятся в [`results/comparisons/m5_visual/`](results/comparisons/m5_visual/):

- **Анти-размытие AAA TAA (`Prey` и `Ghostwire: Tokyo`)**: [`v2_taa_prey.png`](results/comparisons/m5_visual/v2_taa_prey.png) · [`v3_taa_gw.png`](results/comparisons/m5_visual/v3_taa_gw.png)
- **Мелкая листва и субпиксельная геометрия**: [`v2_foliage_srgd.png`](results/comparisons/m5_visual/v2_foliage_srgd.png) · [`v3_foliage_noaa.png`](results/comparisons/m5_visual/v3_foliage_noaa.png)
- **Восстановление чёткого текста UI / HUD**: [`v2_hud_prey.png`](results/comparisons/m5_visual/v2_hud_prey.png) · [`v3_hud_gw.png`](results/comparisons/m5_visual/v3_hud_gw.png)

---

## 3. Архитектура системы

```
Кадр игры (1280×720, 8-bit UNORM/SRGB или 10-bit A2B10G10R10 SDR)
   │
   ├──► [Vulkan Compute Radeon 890M: cs_autosr_pre_s2d_u8.comp — ~0.15 ms]
   │       SpaceToDepth(2) без потерь + прямое UINT8-квантование (векторизованные uint32-записи)
   │       Запись в 5-слотовое HOST_CACHED GTT-кольцо DMA-BUF (zero memcpy, один vkQueueSubmit)
   │
   ├──► [NPU AMD XDNA 2: нативный хост-демон autosr-dmabuf-daemon (E-ядра Zen 5c) — 3.77–4.71 ms в простое / 8.35–9.56 ms F8]
   │       Предварительно связанный Ort::IoBinding | VitisAIExecutionProvider (1 подграф DPU, 0 операций на CPU)
   │       NHWC UINT8 [1,360,640,12] -> [1,360,640,27] (масштаб остатка 2^-9, Auto DPM ~1–2W)
   │
   └──► [Vulkan Compute Radeon 890M: cs_autosr_composite_u8_d2s.comp — ~0.55 ms (WG 16×16)]
            5-tap HW-Bilinear Catmull-Rom (основа) + DepthToSpace(3) остатка без затрат (UINT8)
            + Coherent 1-Frame Pacing / Over-FPS Motion-Gated Fallback + опциональный LDS RCAS
            + Zero-Gamma vkCmdCopyImage -> swapchain Gamescope 1920×1080
```

---

## 4. Структура репозитория и включённые веса

| Каталог / файл | Содержимое |
| :--- | :--- |
| [`install.sh`](install.sh) / [`uninstall.sh`](uninstall.sh) | Установка одной командой для Bazzite и удаление без остатка |
| [`prebuilt/linux-x86_64/`](prebuilt/linux-x86_64/) | Предкомпилированный `libVkLayer_linux_autosr.so`, зависящий только от `libc.so.6` (`444 KB`) |
| [`releases/Decky-NNSR-plugin.zip`](releases/Decky-NNSR-plugin.zip) | Автономный ZIP-пакет плагина Decky Loader 3.x |
| [`deployment/onnx/npu_u8io/`](deployment/onnx/npu_u8io/) | Готовые к запуску XDNA 2 `NHWC UINT8` ONNX-модели + метаданные `.io_quant.json` (`s2d_c64b2_m4`, `s2d_c64b1_m4`, `unet_quality_m4`, `unet_perf_m4` и др.) |
| [`checkpoints/`](checkpoints/) | Обученные веса PyTorch FP32/QAT `best.pt` (`s2d_c64b2_m4_qat`, `s2d_c64b1_m4_qat`, `unet_quality_m4_qat`, `unet_perf_m4_qat` и `2.54M` `naf_teacher_s2`) + журналы обучения |
| [`models/`](models/) и [`training/`](training/) | `S2D` (`RepDBBECB3x3`), `UNet-AutoSR`, `NAFGameTeacher`, обучающий скрипт дистилляции (`distill_720p.py`) и скрипт PoT-QAT-дообучения (`qat_finetune.py`) |
| [`deployment/`](deployment/) | Zero-copy C++ демон `DMA-BUF` (`gfx_pipeline/`), Vulkan-слой (`vulkan_layer/`), GLSL/SPIR-V шейдеры (`gamescope/shaders/`) и плагин Decky (`decky_plugin/`) |
| [`datasets/`](datasets/) и [`results/`](results/) | Манифесты с нулевой утечкой, `verify_v3_leakage.py`, бенчмарки `v2`/`v3` CSV+JSON, стрессы оборудования XAX и сетки визуального сравнения |
| [`docs/METHODOLOGY_AND_BENCHMARKS.md`](docs/METHODOLOGY_AND_BENCHMARKS.md) | Полный инженерный документ: отбор датасета, шаги оптимизации, исследование S2D vs UNet и анализ power-wall 25-Вт APU |

---

## 5. Проверки разработчика и воспроизводимость

```bash
# Запустить полный автоматизированный набор из 60 проверок (модели, аудит нулевой утечки, паритет QAT/ONNX, контракты Decky и Vulkan)
pytest -v tests/

# заново проверить строгую нулевую утечку данных между манифестами train / val / calib / v2 / v3
python datasets/verify_v3_leakage.py --no-parquet
```

---

## Лицензия

Распространяется под [лицензией BSD-3-Clause, совместимой с MIT](deployment/decky_plugin/LICENSE) (см. заголовки отдельных компонентов).