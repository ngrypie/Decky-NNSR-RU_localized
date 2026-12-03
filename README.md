# Decky-NNSR (Linux Auto SR) — Neural Spatial Super-Resolution for AMD XDNA 2 & Bazzite Handhelds

**Decky-NNSR (`Linux Auto SR`)** is an open-source, game-agnostic `720p → 1080p` (`1.5×`) neural spatial super-resolution stack purpose-built for **Bazzite Linux + Gamescope** handhelds powered by the **AMD Ryzen AI Z2 Extreme** (**XDNA 2 NPU `50 TOPS aie2p 6×8`** + **Radeon 890M `RADV GFX1150`**), verified end-to-end on physical **ROG Xbox Ally X**.

- **Zero game engine integration**: works transparently across DX9/DX11 (`DXVK`), DX12 (`vkd3d-proton`), and native Vulkan games (both **8-bit SDR** and **UE5 10-bit `RGB10A2` SDR**) with no motion vectors or depth buffers required.
- **100% Native Bazzite Host Runtime (Zero Containers at Runtime)**: runs directly on Bazzite host userspace (`~/Linux-Auto-SR`) with **zero modifications** to Bazzite's immutable `ostree` rootfs and **zero running Podman/Distrobox containers** (`podman ps` stays empty).
- **Zero-Copy `DMA-BUF` + Native `NHWC UINT8` XDNA 2 Execution**: `1` VitisAI DPU subgraph, `0` CPU fallback ops, `0` CPU `Transpose`/`QuantizeLinear` overhead, single-`vkQueueSubmit` Vulkan layer batching, and Zen 5c E-core daemon pinning (`CPUWeight=1000`, `RTKit nice=-15`).
- **25W Handheld TDP Co-Designed 2-Tier Lineup**: distilled from a `2.54M` `NAFGameTeacher` with collapsible `RepDBBECB3x3` blocks, `2^-9` (`±0.25`) residual precision, and Power-of-Two QAT (`≤ 0.08 dB` quantization drop):
  - **`Quality` *(Default Flagship — `s2d_c64b2_m4`, 96.4K params, 101 KB)***: **`36.50 dB`** (`v2`) / **`32.98 dB`** (`v3`), **`+2.46 dB`** on `AAA TAA` over AMD FSR 1.0, lowest temporal flicker, **`9.56 ms`** under heavy GPU+CPU concurrent load (`57.4%` 60Hz duty, `0.26 ms` p99 jitter).
  - **`Perf` *(`s2d_c64b1_m4`, 59.5K params, 63 KB)***: **`36.35 dB`** (`v2`) / **`32.78 dB`** (`v3`), lowest LPDDR5X DRAM traffic (`64.82 MB`), **`8.35 ms`** @ 60Hz (`50.1%` duty) and **`8.14 ms` @ 120Hz VRR (`96.7%` real-time NPU frames)**.

> 📖 **Deep-Dive Documentation**: For full dataset construction, zero-leakage auditing, `NAFGameTeacher` distillation, `RepDBBECB` + `2^-9` PoT-QAT optimization steps, single-scale `S2D` vs multi-scale `UNet-AutoSR` ablation, and 25W APU memory-bandwidth analysis, see **[`docs/METHODOLOGY_AND_BENCHMARKS.md`](docs/METHODOLOGY_AND_BENCHMARKS.md)** and **[`results/m5_pareto_pruning_report.md`](results/m5_pareto_pruning_report.md)**.

---

## 1. End-User Installation (Bazzite Linux / ROG Xbox Ally X)

### Prerequisites
1. **Bazzite Linux** on an AMD Ryzen AI XDNA 2 handheld (e.g., ROG Xbox Ally X) with `/dev/accel/accel0` active.
2. **[Decky Loader](https://decky.xyz/)** (`v3.x`, optional but recommended for in-game Quick Access Menu controls).
3. **AMD Official Linux NPU Runtime Packages** *(needed once on a fresh machine to populate `~/Linux-Auto-SR/native_sdk`)* — place both files into `~/Downloads`:
   - `RAI_1.9_Linux_NPU_XRT.zip`
   - `ryzen-ai-runtime_1.9.0-1_amd64.deb`

### One-Command Install
Open **Terminal** in Bazzite Desktop Mode (or over SSH) and run:

```bash
git clone https://github.com/nobrainmonkey/Decky-NNSR.git
cd Decky-NNSR
bash install.sh
```

What `install.sh` installs automatically (all self-contained inside `~/Linux-Auto-SR`):
- Prebuilt `libc.so.6`-only implicit Vulkan Swapchain Layer (`prebuilt/linux-x86_64/libVkLayer_linux_autosr.so` → `~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json`).
- Native XDNA 2 zero-copy `DMA-BUF` daemon (`autosr-dmabuf-daemon`) + user service (`linux-autosr-daemon.service`, default `--profile quality`) — any temporary extraction container is immediately stopped so **zero containers run during gaming**.
- Prebuilt **Decky Loader 3.x plugin** (`~/homebrew/plugins/linux-autosr/`, zero `npm`/`pnpm` needed; standalone ZIP also available at [`releases/Decky-NNSR-plugin.zip`](releases/Decky-NNSR-plugin.zip)).

### How to Use in Gaming Mode
1. Press the **Quick Access Menu (`...`)** button → open **Linux Auto SR**.
2. Ensure **Enable Upscaling** and **Global Auto-Inject** are toggled **ON** (no per-game `%command%` launch options required).
3. Launch your game and set its in-game resolution to **`1280×720`** (Windowed or Fullscreen):
   - **`Quality` (Default)**: Best image sharpness, anti-aliasing, and temporal stability for 60 FPS gaming at 25W TDP.
   - **`Perf`**: Ultra-lightweight mode for 15W–25W battery saving or 120Hz VRR titles.
   - **Live Controls**: Adjust **Neural Detail (`res_gain`)**, optional **CAS Sharpness** (default `0.00`), **OSD Telemetry Overlay**, and **Save Per-Game Config** (`SteamAppId`) in real time without restarting the game.

<details>
<summary><b>Optional Manual Launch Option & Clean Uninstall</b></summary>

If you turn **Global Auto-Inject OFF** in Decky (or run without Decky Loader), enable Decky-NNSR per game via Steam Launch Options:
```bash
# Default Quality profile (s2d_c64b2_m4)
~/Linux-Auto-SR/bin/autosr-launch %command%

# Perf / 120Hz profile (s2d_c64b1_m4)
LINUX_AUTOSR_PROFILE=perf ~/Linux-Auto-SR/bin/autosr-launch %command%
```

To completely remove Decky-NNSR with zero rootfs residue:
```bash
bash ~/Linux-Auto-SR/repo/uninstall.sh
```
</details>

---

## 2. Headline Benchmark Results

### 2.1 Final Pareto-Optimal Production Lineup + Key Ablations

Evaluated across **471 unseen frames + 120 temporal pairs (`v2`)**, **480 strictly disjoint diverse frames + 120 temporal pairs (`v3`)**, and **physical ROG Xbox Ally X Full-F8 concurrent stress** (`12` CPU threads + `~88%` Radeon 890M GPU load + Gamescope WSI, default `auto` NPU DPM):

| Tier / Candidate | Weights (`deployment/onnx/npu_u8io/`) | Params / ONNX | DRAM RW | `v2` 3D PSNR (`AAA TAA`) | `v3` 3D PSNR (`AAA TAA`) | `v3` Flicker ↓ | XAX Idle | XAX F8 60Hz Mean / p99 (Duty) | XAX F8 120Hz (`npu_frames`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`quality` *(Default)*** | **`s2d_c64b2_m4_pureconv_xint8_u8io.onnx`** | `96.4K` (`101 KB`) | `92.9 MB` | **`36.50 dB` (`37.63`)** | **`32.98 dB` (`32.78`)** | **`3.606`** | `4.71 ms` | **`9.56 / 10.89 ms` (`57.4%`)** | `9.14 ms` (`419/480`) |
| **`perf`** | **`s2d_c64b1_m4_pureconv_xint8_u8io.onnx`** | `59.5K` (`63 KB`) | **`64.8 MB`** | **`36.35 dB` (`37.34`)** | **`32.78 dB` (`32.52`)** | `3.687` | **`3.77 ms`** | **`8.35 / 12.80 ms` (`50.1%`)** | **`8.14 ms` (`464/480`)** |
| *Track B Multi-Scale* | *`unet_quality_m4` (Archived)* | `1.44M` (`1.44 MB`) | `78.4 MB` | `36.41 dB` (`37.35`) | `32.86 dB` (`32.75`) | `3.690` | `5.34 ms` | `10.42 / 11.87 ms` (`62.5%`) | `11.16 ms` (`351/480`) |
| *Legacy XAX-60* | *`s2d_xax60` (Superseded)* | `170.3K` (`176 KB`) | `149.2 MB` | `36.24 dB` (`36.90`) | `~32.55 dB` | — | `6.70 ms` | `13.12 / 17.60 ms` (`78.7%`) | `12.76 ms` (`310/480`) |
| *AMD FSR 1.0* | *EASU + RCAS Shader* | — | — | `34.41 dB` (`35.16`) | `31.12 dB` (`30.79`) | `4.523` | — | *(Runs on GPU ALUs)* | — |
| *Bicubic* | *5-Tap / Cubic Baseline* | — | — | `34.57 dB` (`34.65`) | `31.14 dB` (`30.32`) | `4.379` | — | — | — |
| *`NAFGameTeacher`* | *FP32 Teacher Upper Bound* | `2.54M` (FP32) | — | *`37.72 dB` (`39.63`)* | *`33.73 dB` (`34.28`)* | *`3.260`* | — | *(Offline Training Teacher)* | — |

### 2.2 Per-Category Breakdown (`v2` 471-Frame & `v3` 480-Frame Unseen Suites, XINT8)

| Method (`720p → 1080p`) | `v2 SRGD UE5` | `v2 AAA No-AA` | `v2 AAA TAA` | `v2 3D+HUD [HUD]` | `v3 SRGD UE5` | `v3 AAA No-AA` | `v3 AAA TAA` | `v3 3D+HUD [HUD]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 40.20 dB | 35.94 dB | 34.65 dB | 27.49 `[15.32]` | 34.71 dB | 32.71 dB | 30.32 dB | 26.84 `[15.48]` |
| AMD FSR 1.0 (`EASU+RCAS`) | 39.36 dB | 35.76 dB | 35.16 dB | 27.33 `[15.12]` | 34.38 dB | 32.62 dB | 30.79 dB | 26.70 `[15.29]` |
| Legacy `s2d_xax60` (`170.3K`) | **42.05 dB** | 37.84 dB | 36.90 dB | 28.18 `[15.81]` | — | — | — | — |
| **`Perf: s2d_c64b1_m4` (`59.5K`)** | 41.65 dB | 37.96 dB | 37.34 dB | 28.45 `[16.06]` | 36.14 dB | 34.35 dB | 32.52 dB | 28.11 `[16.55]` |
| **`Quality: s2d_c64b2_m4` (`96.4K`)** | 41.55 dB | **38.23 dB** | **37.63 dB** | **28.59 `[16.19]`** | **36.27 dB** | **34.57 dB** | **32.78 dB** | **28.32 `[16.77]`** |

- **Real-Game Gains**: Compared to AMD FSR 1.0, `Quality` (`s2d_c64b2_m4`) delivers **`+2.47 dB`** on `v2 AAA No-AA`, **`+2.46 dB`** on `v2 AAA TAA`, **`+1.99 dB`** on `v3 AAA TAA`, **`+1.48 dB`** on `v3 HUD` text, and **`-20.3%` lower temporal flicker**, while reducing LPDDR5X memory traffic by **38%** vs legacy `s2d_xax60` (`56%` reduction in `Perf` mode).

### 2.3 Visual Comparison Grids (4× Nearest-Neighbor Zoom on 1080p Output)

Side-by-side crops across `AMD FSR 1.0`, `M2 Baseline`, `Perf (s2d_c64b1_m4)`, `Quality (s2d_c64b2_m4)`, `unet_quality_m4`, and `1080p Ground Truth` are located in [`results/comparisons/m5_visual/`](results/comparisons/m5_visual/):

- **AAA TAA Anti-Blur (`Prey` & `Ghostwire: Tokyo`)**: [`v2_taa_prey.png`](results/comparisons/m5_visual/v2_taa_prey.png) · [`v3_taa_gw.png`](results/comparisons/m5_visual/v3_taa_gw.png)
- **Fine Foliage & Sub-Pixel Geometry**: [`v2_foliage_srgd.png`](results/comparisons/m5_visual/v2_foliage_srgd.png) · [`v3_foliage_noaa.png`](results/comparisons/m5_visual/v3_foliage_noaa.png)
- **Crisp UI / HUD Text Reconstruction**: [`v2_hud_prey.png`](results/comparisons/m5_visual/v2_hud_prey.png) · [`v3_hud_gw.png`](results/comparisons/m5_visual/v3_hud_gw.png)

---

## 3. System Architecture

```
Game Frame (1280×720, 8-bit UNORM/SRGB or 10-bit A2B10G10R10 SDR)
   │
   ├──► [Radeon 890M Vulkan Compute: cs_autosr_pre_s2d_u8.comp — ~0.15 ms]
   │       Lossless SpaceToDepth(2) + Direct UINT8 Quantization (vectorized uint32 stores)
   │       Writes into 5-Slot HOST_CACHED GTT DMA-BUF Ring (Zero memcpy, single vkQueueSubmit)
   │
   ├──► [AMD XDNA 2 NPU: Native Host autosr-dmabuf-daemon (Zen 5c E-cores) — 3.77–4.71 ms idle / 8.35–9.56 ms F8]
   │       Pre-bound Ort::IoBinding | VitisAIExecutionProvider (1 DPU subgraph, 0 CPU ops)
   │       NHWC UINT8 [1,360,640,12] -> [1,360,640,27] (2^-9 residual scale, Auto DPM ~1–2W)
   │
   └──► [Radeon 890M Vulkan Compute: cs_autosr_composite_u8_d2s.comp — ~0.55 ms (16×16 WG)]
           5-Tap HW-Bilinear Catmull-Rom Base + Zero-Cost UINT8 DepthToSpace(3) Residual Add
           + Coherent 1-Frame Pacing / Over-FPS Motion-Gated Fallback + Optional LDS RCAS
           + Zero-Gamma vkCmdCopyImage -> 1920×1080 Gamescope Swapchain
```

---

## 4. Repository Layout & Included Weights

| Directory / File | Contents |
| :--- | :--- |
| [`install.sh`](install.sh) / [`uninstall.sh`](uninstall.sh) | One-command Bazzite native installer & zero-residue uninstaller |
| [`prebuilt/linux-x86_64/`](prebuilt/linux-x86_64/) | Prebuilt `libc.so.6`-only `libVkLayer_linux_autosr.so` (`444 KB`) |
| [`releases/Decky-NNSR-plugin.zip`](releases/Decky-NNSR-plugin.zip) | Standalone Decky Loader 3.x ZIP package |
| [`deployment/onnx/npu_u8io/`](deployment/onnx/npu_u8io/) | Ready-to-run XDNA 2 `NHWC UINT8` ONNX models + `.io_quant.json` metadata (`s2d_c64b2_m4`, `s2d_c64b1_m4`, `unet_quality_m4`, `unet_perf_m4`, etc.) |
| [`checkpoints/`](checkpoints/) | Trained PyTorch FP32/QAT `best.pt` weights (`s2d_c64b2_m4_qat`, `s2d_c64b1_m4_qat`, `unet_quality_m4_qat`, `unet_perf_m4_qat`, and `2.54M` `naf_teacher_s2`) + training logs |
| [`models/`](models/) & [`training/`](training/) | `S2D` (`RepDBBECB3x3`), `UNet-AutoSR`, `NAFGameTeacher`, KD trainer (`distill_720p.py`), and PoT-QAT trainer (`qat_finetune.py`) |
| [`deployment/`](deployment/) | Zero-copy `DMA-BUF` C++ daemon (`gfx_pipeline/`), Vulkan layer (`vulkan_layer/`), GLSL/SPIR-V shaders (`gamescope/shaders/`), and Decky plugin (`decky_plugin/`) |
| [`datasets/`](datasets/) & [`results/`](results/) | Zero-leakage manifests, `verify_v3_leakage.py`, `v2`/`v3` CSV+JSON benchmarks, XAX hardware stress traces, and visual comparison grids |
| [`docs/METHODOLOGY_AND_BENCHMARKS.md`](docs/METHODOLOGY_AND_BENCHMARKS.md) | Complete engineering whitepaper: dataset curation, optimization steps, S2D vs UNet study, and 25W APU power-wall analysis |

---

## 5. Developer Verification & Reproducibility

```bash
# Run the full 60-test automated verification suite (models, zero-leakage audit, QAT/ONNX parity, Decky & Vulkan contracts)
pytest -v tests/

# Re-verify strict zero data leakage across train / val / calib / v2 / v3 manifests
python datasets/verify_v3_leakage.py --no-parquet
```

---

## License

Released under the [BSD-3-Clause / MIT-compatible license](deployment/decky_plugin/LICENSE) (see individual component headers).
