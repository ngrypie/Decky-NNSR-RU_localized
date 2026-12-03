# Decky-NNSR Engineering Methodology, Dataset Curation & Benchmark Report

This document details the end-to-end engineering methodology behind **Decky-NNSR (`Linux Auto SR`)**: dataset construction, strict zero-leakage auditing, teacher-student knowledge distillation, hardware-aware quantization (`2^-9` PoT-QAT), single-scale (`S2D`) vs. multi-scale (`UNet-AutoSR`) architectural exploration, and physical **ROG Xbox Ally X** (`AMD Ryzen AI Z2 Extreme`, `XDNA 2 NPU` + `Radeon 890M`) silicon profiling under handheld **25W TDP** constraints.

---

## 1. Dataset Construction & Zero-Leakage Dual-Benchmark Design

### 1.1 Domain-Balanced High-Entropy Training Corpus (`fastcache_v3`)
Game spatial super-resolution (`1280×720 → 1920×1080`, `1.5×`) differs fundamentally from photography SR (`DIV2K`/`DF2K`): rendered frames contain ultra-sharp sub-pixel geometry edges, shader specular aliasing, Temporal Anti-Aliasing (TAA) blur/ghosting, crisp vector/bitmap UI/HUD overlays, and stylized 2D art.

To cover these domains without camera sensor noise bias, we curated **21,217 native high-resolution (`1080p` / `4K` / `8K` / `12K`) source frames** across five game rendering regimes:
1. **Native Uncompressed 3D Engine Renders (`SRGD` UE5 scenes)**: sub-pixel foliage, architecture, and metallic PBR materials.
2. **4K/8K AAA Captures without AA (`No-AA`)**: raw geometric stair-stepping and specular aliasing requiring spatial anti-aliasing.
3. **4K/8K AAA Captures with Modern TAA (`AAA TAA`)**: softened textures and TAA filter roll-off requiring high-frequency detail synthesis without ringing.
4. **3D Gameplay + Crisp HUD/UI Overlays (`3D + HUD`)**: high-contrast typography, crosshair/minimap edges, and health bars composited over 3D scenes (`hud_psnr` tracked separately).
5. **Stylized 2D / Pixel & Vector RPG Scenes (`2D RPG`)**: sharp flat-shaded color regions and sprite outlines (`flat_dc_mae_255` tracked to penalize color shift or flat-area grid artifacts).

From strictly training-partitioned sources, we extracted **`128,000` entropy- and edge-mined spatial patches** plus **`6,000` deterministic consecutive temporal frame pairs (`tlr0`/`tlr1`)** into `fastcache_v3` (`90%` 3D gameplay sampling weight during distillation/QAT to maximize real-world 3D fidelity).

### 1.2 Dual Unseen Benchmarks (`v2` + `v3`) & Cryptographic/Perceptual Leakage Audit
Expanding training data carries a classic pitfall: public game datasets often contain reshuffled frames from the same sequence. We built [`datasets/verify_v3_leakage.py`](../datasets/verify_v3_leakage.py) (`SHA-256` exact hash + scene/sequence prefix isolation + `dHash`/`pHash` perceptual duplicate detection) and enforced **two completely disjoint held-out benchmarks**:
- **Legacy `v2` Suite ([`datasets/manifests_v2/benchmark_720p_large.json`](../datasets/manifests_v2/benchmark_720p_large.json))**: **471 unseen frames + 120 temporal pairs** — kept 100% frozen across all project iterations for apples-to-apples historical tracking.
- **Expanded `v3` Diverse Suite ([`datasets/manifests_v3/benchmark_720p_v3_diverse.json`](../datasets/manifests_v3/benchmark_720p_v3_diverse.json))**: **480 harder, higher-entropy unseen frames + 120 temporal pairs** spanning unseen UE5 environments, unseen 8K AAA titles (`Ghostwire: Tokyo`, `GameIR town07`, etc.), dense HUD scenes, and unseen 2D packs.
- **Verified Zero Overlap ([`datasets/manifests_v3/v3_leakage_audit.json`](../datasets/manifests_v3/v3_leakage_audit.json))**: `total_overlaps == 0` across all `10,097` active training sources, `848` `v2` paths, `1,100` `v3` paths, `128` validation frames, and `64` quantization calibration frames (enforced automatically in CI via `tests/test_datasets.py`).

---

## 2. Step-by-Step Optimization Pipeline (`M1 → M5`)

Early single-scale models hit a hard quality plateau around **`36.24–36.27 dB`** (`v2` XINT8) where increasing parameters from `96K` (`Nano-Plus C64B2`) to `170K` (`s2d_xax60 C64B4`) yielded **zero quality gain (`36.27` vs `36.24 dB`)** while slowing NPU F8 latency from `9.48 ms` to `12.03+ ms`. Root-cause diagnosis identified three bottlenecks — and systematically eliminating each unlocked `+0.26 dB` overall (`+0.73 dB` on `AAA TAA`) at **lower** latency:

### Step 1 — Breaking the Teacher Ceiling (`2.54M NAFGameTeacher`)
- The legacy `RFDN-Pro v2` teacher (`36.35 dB` v2 / `32.53 dB` v3, `bicubic` base) had already been saturated by `96K` students.
- We trained a high-capacity **`2.54M` `NAFGameTeacher`** (`checkpoints/naf_teacher_s2/best.pt`, `535.6 GMACs`), aligned natively to the exact Vulkan composite shader's **5-tap Catmull-Rom** base upsampler:
  - **Stage 1 (`18,000` steps)**: Charbonnier + Multi-Scale Laplacian Pyramid + FFT Frequency Amplitude + Anti-Ringing overshoot penalty + Temporal Consistency loss.
  - **Stage 2 (`5,000` steps)**: Low-LR perceptual VGG texture refinement.
- **Result**: Teacher ceiling jumped **`+1.37 dB` on `v2` (`36.35 → 37.72 dB`, with `AAA TAA` surging `+2.55 dB` to `39.63 dB`)** and **`+1.20 dB` on `v3` (`32.53 → 33.73 dB`, TAA LPIPS `0.105 → 0.036`)**.

### Step 2 — Tighter `±0.25` (`2^-9`) Residual Quantization & Bit-Exact Base Alignment
- Profiling residual distributions (`HR - CatmullRom5Tap(LR)`) across all 3D benchmark scenes revealed that **`99.967%–99.999%` of all pixel residuals fall within `[-0.25, +0.25]`**.
- Tightening `residual_limit` from `0.50` (`scale = 2^-8 = 1/256`) to **`0.25` (`scale = 2^-9 = 1/512 = 0.001953125`)** doubled `UINT8` output precision (`+1` full bit of sub-LSB detail) with **zero hardware cost** on XDNA 2 (`vaip` negative-clip stripped cleanly so the entire network compiles to `1` DPU subgraph).
- Alone, `2^-9` residual scaling + Catmull-Rom KD alignment boosted `C64B2` XINT8 on `v2` from `36.27 dB → 36.44 dB` (`+0.17 dB`).

### Step 3 — Collapsible Structural Re-Parameterization (`RepDBBECB3x3`)
- Implemented [`models/rep_blocks.py`](../models/rep_blocks.py) combining parallel training branches (`3×3` conv + `1×1→3×3` expand-squeeze + fixed Sobel horizontal/vertical & Laplacian edge priors + identity skip) that **algebraically fuse into a single plain `3×3 Conv2d + Bias`** prior to ONNX export.
- Delivers richer gradient flow and sharper edge localization (`+0.28 dB` on `v3` over plain convs!) with **zero extra NPU MACs, zero extra SRAM footprint, and zero extra latency**.

### Step 4 — Domain-Aware KD + Power-of-Two Quantization-Aware Training (`PoT-QAT`)
- XDNA 2 (`aie2p`) uses symmetric **Power-of-Two (`PoT`)** `XINT8` scales (`2^-k`). Post-training quantization (PTQ) suffers `0.25–0.45 dB` degradation when outlier weights force coarse PoT shift factors.
- Our two-stage pipeline (`training/distill_720p.py` with soft weight/activation range regularization `w_reg_w=0.008, w_reg_act=0.004`, followed by `3,500–4,500` steps of fake-PoT-quantized fine-tuning in `training/qat_finetune.py` + AMD Quark `XINT8` export) reduced **FP32 → XINT8 loss to `0.00–0.08 dB`** across all models.

---

## 3. Dual-Track Architectural Study: Single-Scale `S2D` vs. Multi-Scale `UNet-AutoSR`

Inspired by Microsoft DirectX Auto SR's emphasis on larger multi-scale models to compensate for missing temporal history, we conducted a controlled head-to-head study on physical XAX silicon (`1` DPU subgraph, `0` CPU fallback ops across **all** candidates):

- **Track A (`S2D` Single-Scale, `640×360` `SpaceToDepth(2)` feature grid)**: swept width/depth/kernel size (`s2d_c32b4_m4` `48.3K`, `s2d_c64b1_m4` `59.5K`, `s2d_c64b2_m4` `96.4K`, `s2d_c64b3_m4` `133.3K`, `s2d_c64b2_k5_m4` `162.0K`, `s2d_c64b3_k5_m4` `198.9K`).
- **Track B (`UNet-AutoSR` Multi-Scale Encoder-Decoder, [`models/unet_autosr.py`](../models/unet_autosr.py))**: 3-scale hierarchy (`640×360 → 320×180 → 160×90`) using XDNA 2 native `conv_s2` downsampling, `nearest` `2×` upsampling, and L0/L1 skip connections, right-sized via hardware-in-the-loop (HIL) screening so `8×8` tile buffers (`257 KB`) fit inside a **single `512 KB` XDNA 2 MemTile**:
  - **`unet_perf_m4`**: `373.5K` params, `8.55 GMACs`, `122 px` receptive field (`9.70 ms` F8).
  - **`unet_quality_m4`**: `1,443.2K` (`1.44M`) params, `16.60 GMACs`, `170 px` receptive field (`5.34 ms` idle / `10.42 ms` F8 — running **20% faster** than legacy `170K` single-scale `s2d_xax60` despite having **8.5× more parameters**!).

### Complete M4 Quantitative Results (`v2` + `v3` XINT8 + Live XAX Silicon)

| Model | Track | Params | GMACs | DRAM RW | `v2` 3D XINT8 | `v2` Flicker ↓ | `v3` 3D XINT8 | `v3` Flicker ↓ | `v3` TAA PSNR / LPIPS ↓ | XAX Idle / F8 60Hz | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`s2d_c64b1_m4`** | **A (`S2D`)** | **`59.5K`** | `13.67` | **`64.8 MB`** | **`36.35 dB`** | `1.651` | **`32.78 dB`** | `3.687` | `32.52` / `0.0965` | **`3.77 / 8.35 ms`** | **RETAINED (`perf`)** |
| **`s2d_c64b2_m4`** | **A (`S2D`)** | **`96.4K`** | `22.16` | `92.9 MB` | **`36.50 dB`** | **`1.622`** | **`32.98 dB`** | **`3.606`** | **`32.78`** / `0.0864` | **`4.71 / 9.56 ms`** | **RETAINED (`quality`)** |
| `s2d_c32b4_m4` | A (`S2D`) | `48.3K` | `11.08` | `78.9 MB` | `36.33 dB` | `1.675` | `32.79 dB` | `3.715` | `32.62` / `0.0857` | `3.36 / 8.30 ms` | Pruned (higher BW/p99 vs `c64b1`) |
| `s2d_c64b3_m4` | A (`S2D`) | `133.3K` | `30.66` | `121.1 MB` | `36.44 dB` | `1.651` | `32.99 dB` | `3.613` | `32.79` / `0.0833` | `5.86 / 10.67 ms` | Pruned (RF plateau, +30% BW) |
| `s2d_c64b2_k5_m4` | A (`5×5`) | `162.0K` | `37.26` | `92.9 MB` | `36.34 dB` | `1.667` | `32.78 dB` | `3.711` | `32.52` / `0.0896` | `5.15 / 10.04 ms` | Pruned (dominated by `3×3`) |
| `s2d_c64b3_k5_m4` | A (`5×5`) | `198.9K` | `45.76` | `121.1 MB` | `36.36 dB` | `1.685` | `32.92 dB` | `3.646` | `32.70` / `0.0858` | `6.42 / 11.31 ms` | Pruned (dominated by `3×3`) |
| `unet_perf_m4` | B (`UNet`) | `373.5K` | **`8.55`** | `66.4 MB` | `36.24 dB` | `1.706` | `32.72 dB` | `3.750` | `32.52` / `0.0845` | `4.50 / 9.70 ms` | Pruned (thin L0 high-freq bottleneck) |
| `unet_quality_m4` | B (`UNet`) | `1.44M` | `16.60` | `78.4 MB` | `36.41 dB` | `1.634` | `32.86 dB` | `3.690` | `32.75` / **`0.0772`** | `5.34 / 10.42 ms` | Archived (see §3.1 visual audit) |

### 3.1 Key Insights from the `S2D` vs. `UNet-AutoSR` Showdown
1. **Why Multi-Scale `1.44M UNet-Quality` Excelled on TAA Sharpness & HUD**: With a `170 px` receptive field, `unet_quality_m4` achieved the **#1 `v3` AAA TAA perceptual LPIPS (`0.0772` vs `0.0864`)**, **#1 TAA Edge PSNR (`33.41 dB` vs `32.96 dB`)**, **#1 HUD PSNR (`16.34 / 16.84 dB`)**, and **#1 2D RPG PSNR (`25.48 / 23.71 dB`)**, while running in just `10.42 ms` F8 thanks to MemTile residency.
2. **Why `s2d_c64b2_m4` (`96.4K`) Won Overall Production Selection**:
   - For **`1.5×` (`720p → 1080p`)** non-integer spatial upscaling (`2×2 → 3×3` pixel mapping), keeping `64` full channels on the native `640×360` grid preserves exact sub-pixel phase alignment across only 4 `XINT8` conv stages — winning overall `v2` (`36.50` vs `36.41 dB`), `v3` (`32.98` vs `32.86 dB`), **8 out of 10 category LPIPS scores**, **temporal flicker stability (`3.606` vs `3.690`)**, and **latency (`9.56` vs `10.42 ms`)**.
   - Crucially, **4× zoomed visual inspection** ([`results/comparisons/m5_visual/`](../results/comparisons/m5_visual/)) caught faint **`3×3` periodic grid artifacts on flat solid-color regions** in `unet_quality_m4` caused by XDNA 2 `nearest` `2×` upsampling interacting with `DepthToSpace(3)` `XINT8` quantization. Rather than shipping a 3rd tier with flat-area artifacts, we pruned cleanly to the 2 artifact-free Pareto winners (`perf` + `quality`) and archived `unet_autosr` weights & code in the repo for research reproducibility.

---

## 4. Physical ROG Xbox Ally X (25W Handheld TDP) APU Power-Wall & Bandwidth Analysis

On handheld APUs (`Ryzen AI Z2 Extreme`), CPU cores, Radeon 890M (`16 CU RDNA 3.5`), and XDNA 2 NPU share a unified **25W daily battery TDP** (`15–35W` configurable PPT) and a shared **128-bit LPDDR5X-8000** memory controller.

Using [`results/ally_x_hardware/xax_apu_power_wall_analysis.json`](../results/ally_x_hardware/xax_apu_power_wall_analysis.json), we quantified GPU ALU/memory throughput simultaneously while sweeping NPU architectures under default `auto` DPM:

| Active NPU Workload | Params | Untiled DRAM RW | Concurrent GPU GFLOP/s (F8 / Saturated Δ%) | Concurrent NPU Mean (60Hz Duty%) | Margin to `16.67 ms` 60Hz Cliff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Bypass (0% NPU)` | `0` | `0 MB` | `1328.6` / `1421.8 GFLOP/s` (`0.0%`) | `0.00 ms` (`0.0%`) | `16.67 ms` |
| **`Perf (s2d_c64b1_m4)`** | **`59.5K`** | **`64.8 MB`** | **`~1195 GFLOP/s` (`-10% ~ -15%`)** | **`8.35 ms` (`50.1%`)** | **`+8.32 ms`** |
| **`Quality (s2d_c64b2_m4)`** | **`96.4K`** | **`92.9 MB`** | **`1095.1 / 1098.9 GFLOP/s` (`-17.5% / -22.7%`)** | **`9.56 ms` (`57.4%`)** | **`+7.11 ms`** |
| `UNet-Quality (1.44M, MemTile)` | `1.44M` | `78.4 MB` | `1097.4 / 1108.3 GFLOP/s` (`-17.3% / -22.1%`) | `10.42 ms` (`62.5%`) | `+6.25 ms` |
| *Legacy `s2d_xax60` (`C64B4`)* | *`170.3K`* | *`149.2 MB`* | *`976.5 / 986.8 GFLOP/s` (`-26.4% / -30.6%`)* | *`12.68 ms` (`76.1%`)* | *`+3.99 ms`* |

**Hardware Finding**: Under default `auto` DPM, Radeon 890M `sclk` remained stable (`~2227–2278 MHz`); the primary cross-processor coupling is **shared LPDDR5X DRAM bandwidth**, not frequency throttling. Cutting DRAM traffic from `149.2 MB` (`s2d_xax60`) down to `92.9 MB` (`Quality`) and `64.8 MB` (`Perf`) recovers **`+112 to +210 GFLOP/s` (`+11% to +21%`) of concurrent Radeon 890M throughput** at 25W TDP!

---

## 5. End-to-End Runtime Co-Design Highlights

1. **Zero-Copy `DMA-BUF` + Native `NHWC UINT8` Contract**:
   - Vulkan pre-pass (`cs_autosr_pre_s2d_u8.comp`) performs lossless `SpaceToDepth(2)` and `UINT8` quantization via coalesced `uint32` writes directly into a 5-slot `HOST_CACHED` GTT `DMA-BUF` ring shared with `autosr-dmabuf-daemon` via `SCM_RIGHTS` (`0` CPU `memcpy`, `0` ORT `Transpose`).
2. **Single-Submit Vulkan Layer & Zero-Stall Frame Pacing (`vk_layer_linux_autosr.cpp`)**:
   - Batches pre-pass + composite + swapchain copy into **1 `vkQueueSubmit` per frame**, skips redundant pre-pass dispatches under NPU backpressure, and smoothly transitions between **Coherent 1-Frame Upscaling** (`≤ 60–120 FPS`) and **Motion-Gated Spatial Fallback** (`> 120–300+ FPS` Mailbox) with **`0.258–0.282 ms` p99 frame-time jitter**.
3. **10-Bit UE5 SDR (`VK_FORMAT_A2B10G10R10_UNORM_PACK32`) & `_SRGB` Exactness**:
   - Dedicated `cs_autosr_composite_u8_d2s_r10a2.comp` shader handles UE5 10-bit swapchains natively (`fmt=64`), while alias `UNORM` image views + `vkCmdCopyImage` prevent double-sRGB gamma washout (`0` validation errors under `VK_LAYER_KHRONOS_validation`).

---

## 6. Reproducing Evaluation, Training & NPU Quantization

```bash
# 1. Verify zero dataset/benchmark overlap
python datasets/verify_v3_leakage.py --no-parquet

# 2. Run the 60-test verification suite
pytest -v tests/

# 3. Distill a student from the included 2.54M NAFGameTeacher checkpoint
python training/distill_720p.py \
  --model s2d_c64b2_repdbb_rgb \
  --teacher-model naf_teacher \
  --teacher-ckpt checkpoints/naf_teacher_s2/best.pt \
  --residual-limit 0.25 \
  --steps 12000 \
  --run-name repro_s2d_c64b2

# 4. Run Power-of-Two QAT fine-tuning (2^-9 residual scale)
python training/qat_finetune.py \
  --model s2d_c64b2_repdbb_rgb \
  --init-ckpt checkpoints/repro_s2d_c64b2/best.pt \
  --residual-limit 0.25 \
  --steps 3500 \
  --run-name repro_s2d_c64b2_qat

# 5. Collapse RepDBB branches & quantize to XDNA 2 NHWC UINT8 ONNX
python deployment/export_onnx.py --model s2d_c64b2_repdbb_rgb --ckpt checkpoints/repro_s2d_c64b2_qat/best.pt --npu-core
python deployment/quantize_npu.py --model s2d_c64b2_m4
```
