# Linux Auto SR — Complete Experimental Results & Hardware Benchmarks

All metrics below are **100% real measured numbers** collected during autonomous execution on:
1. **Workstation**: AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM), Ryzen 7 9800X3D, WSL2 Ubuntu 24.04, ROCm `7.2.1`, PyTorch `2.10.0+rocm7.2.1.lw`, AMD Quark `0.13`.
2. **Physical Target Handheld**: **ROG Xbox Ally X (`RC73XA`)**, AMD Ryzen AI Z2 Extreme, Radeon 890M (`RADV GFX1150`, Mesa `26.3.1`), AMD XDNA 2 NPU (`aie2p 6×8`, `/dev/accel/accel0`, fw `1.1.2.64`), Bazzite `45.20261125` (`Linux 7.3.5-ogc3.1`), XRT `2.26.89`, AMD Ryzen AI `1.9.0` (`VitisAIExecutionProvider`, default power mode).

---

## 1. Datasets & Zero-Leakage Splits

- **3D Games (`epishchik/SRGD`, Apache-2.0)** — Native paired UE5 `540p ↔ 1080p` + temporal sequences, strictly disjoint by Unreal scene:
  - Train: `ActionRPG`, `StylizedRendering`, `ParticleEffects`, `SubwaySequencer`, `MLDeformerSample` (`1,978` frames)
  - Val: `SunTemple` (`80` frames)
  - Test: `RealisticRendering`, `ASCTeuthisan` (`155` frames; 24 evaluated + consecutive temporal sequences)
- **2D Pixel-Art RPG (`shorepine/kenney`, CC0 1.0)** — Procedurally composed RPG tilemaps/sprites/UI strictly disjoint by asset pack:
  - Train: 9 packs (`448` paired `540p`/`720p`/`900p`/`1080p` frames + `16×8` temporal sequences)
  - Val: `Tiny Dungeon` (`80` frames)
  - Test: `Micro Roguelike`, `Tiny Battle` (`112` frames + `6×8` temporal sequences)
- **Dual-Resolution HUD/Text Stress Suite**: Exact pixel-aligned health bars, minimaps, crisp TrueType dialogue boxes, and pixel-font numbers rendered cleanly at both LR and 1080p HR.

---

## 2. v2 Multi-Engine 471-Frame 100% Native `>=1080p` Zero-Leakage Benchmark & Physical ROG Xbox Ally X Tuning (`2026-11-30`)

### A. 471-Frame Unseen Multi-Engine Benchmark (`results/metrics_720p_large_benchmark.json`)
- **Zero-Leakage & Native Resolution Policy**: All `512×512` SuperScale tiles were purged; every benchmark and calibration frame asserts native `>=1920×1080` resolution and strict scene/source disjointness (`Prey_8K`, `NFS_Payback_8K`, `GameIR_Town05_1440p`, `SRGD_test`, `Kenney_2D_test`; `64` train-only native `>=1080p` calib frames, `92.2%` 3D).
- **Fused-Graph Power-of-Two QAT + `--no-cle` + 5-Tap Catmull-Rom Alignment**: `training/qat_finetune.py` + `deployment/quantize_npu.py --no-cle` + `deployment/strip_io_qdq.py` dead-initializer pruning (**0 ORT warnings**) tightened post-ReLU `DequantizeLinear` scales by **2×** across the entire 48-channel backbone (`0.03125 → 0.015625` on `stem/body.0..1`, `0.0625 → 0.03125` on `body.2..7`), jumping `Balanced v2 XINT8` on `SRGD` from `41.08 → 41.81 dB` and cutting `Flat-DC MAE` from `0.1079 → 0.0613`:

| Model (`720p → 1080p`) | `SRGD UE5` (155) | `AAA No-AA` (80) | `AAA TAA` (60) | `3D+HUD` (64) `[HUD]` | `2D RPG` (112) | **Mean 3D** | `Flat-DC` ↓ | `Temp Flicker` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 40.20 dB | 35.94 dB | 34.65 dB | 27.49 dB `[15.32]` | 22.88 dB | 34.57 dB | 0.052 | 1.826 |
| **AMD FSR 1.0 (EASU+RCAS)** | 39.36 dB | 35.76 dB | 35.16 dB | 27.33 dB `[15.12]` | 23.34 dB | 34.41 dB | 0.061 | 2.001 |
| `v1_3d XINT8` (`183K`) | 40.99 dB | 36.30 dB | 35.43 dB | 27.74 dB `[15.58]` | 27.00 dB | 35.12 dB | 0.068 | 1.835 |
| **`Nano v2 QAT XINT8` (`66.8K`)** | **41.70 dB** | **37.51 dB** | **36.63 dB** | **27.99 dB** `[15.66]` | 26.37 dB | **35.96 dB** | **0.060** | **1.706** |
| **`Balanced v2 QAT XINT8` (`183.2K`)** | **41.81 dB** | **37.64 dB** | **36.68 dB** | **28.08 dB** `[15.70]` | **26.87 dB** | **36.05 dB** | **0.061** | **1.699** |
| `Balanced v2 QAT XINT8 + RCAS 0.15` | 41.70 dB | 37.60 dB | **36.83 dB** | 28.05 dB `[15.68]` | 26.87 dB | **36.05 dB** | 0.061 | 1.710 |
| *`rfdn_pro_v2` Teacher FP32 (`1.02M`)* | *42.34 dB* | *37.93 dB* | *37.09 dB* | *28.05 dB* `[15.70]` | *28.89 dB* | *36.35 dB* | *0.054* | *1.599* |

### B. Physical ROG Xbox Ally X Silicon Tuning (100% Native Bazzite Host, Zero Distrobox, Default Auto DPM)
1. **Radeon 890M (`GFX1150`) Workgroup & Feature A/B (`results/ally_x_hardware/wg_tuning_ab.json`)**:
   - `16×16` WG beats `8×8` WG across all configs (`551.29 vs 617.97 µs` at `s=0.0`, `952.17 vs 1008.12 µs` at `s=0.15` LDS RCAS, `551.57 vs 616.33 µs` on `Nano v2`) with **`0` LSB max pixel difference**.
   - Exact 4-tap blurred-luma `motion_gate` overhead on Radeon 890M: **`+111.4 µs`** (`662.70 vs 551.29 µs`).
   - `Balanced v2`: XDNA 2 **`12.72 ms`** SYNC / **`12.97 ms`** ASYNC (**`77.03 FPS`**, **`4.54%`** 60Hz GPU budget); `Nano v2`: **`5.86 ms`** SYNC / **`6.05 ms`** ASYNC (**`165.20 FPS`**, **`4.57%`** 60Hz GPU budget).
2. **Zen 5c Dynamic Pinning A/B (`results/ally_x_hardware/zen5c_pinning_ab.json`)**:
   - On handheld with CPU boost off, all 16 CPUs report `cpuinfo_max_freq = 2000000`; `amd_pstate_highest_perf` (`128` vs `196`) accurately detects all 10 Zen 5c threads `[3,4,5,6,7,11,12,13,14,15]`.
   - `Balanced v2`: **`13.26 ms`** pinned (`p99_jitter = 0.16 ms`) vs `13.37 ms` unpinned; `Nano v2`: **`6.35 ms`** pinned (`p99_jitter = 0.07 ms`) vs `6.34 ms` unpinned (`p99_jitter = 0.17 ms`). Zero throughput loss while freeing 100% of Zen 5 P-cores for games!
3. **Native Gamescope `1920×1080@120Hz` VRR Pacing Sweep (`results/ally_x_hardware/gamescope_pacing_sweep.json`)**:
   - `Balanced v2`: `45.1 FPS` (`p99_jitter 0.26 ms`, `over_fps=false`), `60.0 FPS` (`0.47 ms`, `false`), `90.0 FPS` (`0.13 ms`, `true` after 1.5s hysteresis), `120.0 FPS` (`0.04 ms`, `true`), `0` skipped pre frames!
   - `Nano v2`: `45.0 / 60.0 / 89.9 / 120.0 FPS` (`p99_jitter 0.10 / 0.12 / 0.09 / 0.03 ms`, `over_fps=false` all the way to `120 FPS`, `0` skipped pre frames!).
4. **Physical Radeon 890M `_SRGB` & Live Decky Controls (`results/ally_x_hardware/vklayer_e2e_verification.json`)**:
   - `VK_FORMAT_B8G8R8A8_SRGB` (`--pipelined --srgb --recreate-midway --gipa-only`): **`48.6024 dB`** vs 1080p GT and **bit-exact `0` LSB diff (`99.0 dB`)** vs `autosr-unified-live`!
   - `enabled=0` bypass: **`0`** new `npu_frames` across `52` rendered frames; live `Balanced → Nano` hot-swap reconnected seamlessly (`12.98 → 6.06 ms`), and `cap_99` debug pair verified (`48.6392 dB`).
5. **36-Point `(res_gain × rcas_sharpness)` Physical XAX Sweep (`results/ally_x_hardware/gain_sharpness_sweep.json`)**:
   - Confirms optimal ship default `(res_gain = 1.00, sharpness = 0.00)` (`48.60 dB` SRGD, `36.14 dB` TAA, `28.37 dB / 16.04 HUD` 3D+HUD, zero LDS RCAS overhead) and optional TAA crisp preset `(1.00, 0.15)` (`36.27 dB` TAA, `-0.026 dB` HUD impact).

---

## 3. Historical v1 Multi-Scale Quality Benchmark (`results/metrics_summary.csv`)

### A. `720p → 1080p` (`1.5×` Scaling — Primary Handheld Target)

| Model / Baseline | Params | GMACs | 8×8 Tile L2 | 3D PSNR | 3D SSIM | 3D LPIPS ↓ | 2D RPG PSNR | 2D Edge F1 | HUD PSNR | Flat-DC ↓ | Temp Flicker ↓ | **Avg PSNR** | **Avg SSIM** | **Avg LPIPS ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nearest | — | — | — | 35.56 | 0.9649 | 0.0553 | 22.61 | 0.8413 | 13.97 | 0.939 | 2.177 | 29.09 | 0.9393 | 0.0681 |
| Bilinear | — | — | — | 38.34 | 0.9767 | 0.0628 | 22.96 | 0.7417 | 15.33 | 1.380 | 3.942 | 30.65 | 0.9427 | 0.1342 |
| Bicubic | — | — | — | 40.51 | 0.9853 | 0.0348 | 22.78 | 0.7532 | 14.93 | 0.998 | 4.243 | 31.64 | 0.9465 | 0.1072 |
| Lanczos-3 | — | — | — | 40.74 | 0.9862 | 0.0310 | 22.78 | 0.7531 | 14.89 | 1.030 | 4.292 | 31.76 | 0.9462 | 0.0992 |
| **AMD FSR 1.0 (EASU+RCAS)** | — | — | — | 39.66 | 0.9826 | 0.0166 | 23.16 | 0.8458 | 14.76 | 0.934 | 2.683 | 31.41 | 0.9517 | 0.0666 |
| `fsrcnn_720p` | 18.7K | 8.94 | 964 KB (spill) | 38.34 | 0.9767 | 0.0628 | 22.96 | 0.7417 | 15.33 | 1.381 | 3.942 | 30.65 | 0.9427 | 0.1342 |
| `repgamesr_flat_y_720p` | 67.7K | 53.95 | 964 KB (spill) | 40.77 | 0.9860 | 0.0209 | 24.90 | 0.8794 | 14.95 | 0.859 | 2.093 | 32.83 | 0.9620 | 0.0493 |
| `s2d_nano_y_720p` | 59.3K | 13.60 | **257 KB (fits)** | 40.06 | 0.9843 | 0.0331 | 25.81 | 0.8911 | 15.13 | 0.843 | 2.222 | 32.93 | 0.9635 | 0.0582 |
| `s2d_nano_rgb_720p` | 66.8K | 15.33 | **257 KB (fits)** | 39.80 | 0.9844 | 0.0356 | 25.77 | 0.8889 | 15.05 | 0.731 | 2.106 | 32.78 | 0.9646 | 0.0540 |
| `s2d_balanced_l1_720p` (ablation) | 183.2K | 42.10 | **386 KB (fits)** | 40.11 | 0.9851 | 0.0342 | 26.51 | 0.9129 | 14.98 | 0.650 | 2.068 | 33.31 | 0.9695 | 0.0477 |
| `s2d_balanced_rgb_720p` (Original) | 183.2K | 42.10 | **386 KB (fits)** | 40.71 | 0.9864 | 0.0294 | 26.62 | 0.9061 | 15.11 | 0.798 | 2.105 | 33.67 | 0.9693 | 0.0490 |
| `s2d_pro_rgb_720p` | 391.8K | 90.11 | 515 KB | 40.77 | 0.9863 | 0.0285 | 26.65 | 0.9134 | 15.16 | 0.706 | 2.193 | 33.71 | 0.9707 | 0.0458 |
| `s2d_nano_rgb_720p_kd` (53/47 KD) | 66.8K | 15.33 | **257 KB (fits)** | 40.74 | 0.9863 | 0.0252 | 26.70 | 0.9170 | 15.08 | 0.536 | 1.961 | 33.72 | 0.9718 | 0.0405 |
| **`s2d_nano_rgb_720p_3d` (90/10 3D-First KD)** | **66.8K** | **15.33** | **257 KB (fits)** | **41.31** | **0.9873** | **0.0215** | 26.53 | 0.9147 | 15.18 | 0.549 | 1.899 | 33.92 | 0.9720 | 0.0391 |
| `s2d_balanced_rgb_720p_kd` (53/47 KD) | 183.2K | 42.10 | **386 KB (fits)** | 41.69 | 0.9878 | 0.0196 | **27.03** | **0.9179** | 15.21 | 0.559 | 1.946 | 34.36 | 0.9737 | 0.0342 |
| **`s2d_balanced_rgb_720p_3d` (Flagship 90/10 3D-First KD)** | **183.2K** | **42.10** | **386 KB (fits)** | **42.03** | **0.9883** | **0.0166** | 26.87 | 0.9130 | **15.27** | 0.571 | **1.897** | **34.45** | **0.9736** | **0.0332** |
| `rfdn_rgb_720p` (Original Teacher) | 397.1K | 86.69 | 386 KB (878 MB DRAM) | 42.22 | 0.9884 | 0.0150 | 27.79 | 0.9584 | 15.12 | 0.355 | 1.352 | 35.01 | 0.9801 | 0.0203 |
| `rfdn_pro_720p` (Super-Teacher, C=64, B=6) | 1016.7K | 221.76 | 14.06 MB PeakAct | 42.69 | 0.9891 | 0.0127 | 28.60 | 0.9714 | 15.13 | 0.335 | 1.372 | 35.65 | 0.9825 | 0.0153 |

*See `results/metrics_720p_kd_comparison.csv` for full sorted 720p comparisons.*

**Key Distillation & Calibration Findings (`720p → 1080p`)**:
1. **Asymmetric `RepConv3x3(use_asym=True)` + Multi-Level KD (`rfdn_pro_720p` → `S2D-AutoSR`)**: Analytically fuses `3×3 + 1×1 + 1×3 + 3×1 + Identity` training branches into the **exact same single `3×3` deploy conv (`max_diff < 1.5e-6`, `0.00 ms` extra Ally X latency)**!
2. **Domain Rebalancing (`53/47` → `90/10` 3D-First) + `87.5%` 3D Quark Calibration**: Because 2D pixel-art step edges have 3–5× larger gradient norms, `50/50` calibration caused `s2d_balanced_rgb_720p_kd` to drop `-1.33 dB` in `XINT8` (`41.22 → 39.89 dB`, `LPIPS 0.0412`). Switching to `90% 3D / 10% 2D` distillation + `87.5%` 3D Quark calibration lifted deployable **`XINT8` 3D PSNR by `+1.29 dB`** (`39.89 → 41.18 dB`, `LPIPS 0.0177`, `Flat-DC MAE 0.564`) and lifted **`s2d_nano_rgb_720p_3d` `XINT8`** to **`40.50 dB` (`LPIPS 0.0238`)**!

### B. `540p → 1080p` (`2.0×` Scaling — High-FPS / Performance Mode)

| Model / Baseline | Params | GMACs | 3D PSNR | 2D RPG PSNR | 2D Edge F1 | HUD PSNR | Flat-DC ↓ | Temp Flicker ↓ | **Avg PSNR** | **Avg SSIM** | **Avg LPIPS ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | — | — | 31.39 | 22.22 | 0.6983 | 14.09 | 1.161 | 7.542 | 26.80 | 0.9057 | 0.2346 |
| Lanczos-3 | — | — | 31.42 | 22.31 | 0.6734 | 14.00 | 1.166 | 7.691 | 26.87 | 0.9037 | 0.2398 |
| **AMD FSR 1.0 (EASU+RCAS)** | — | — | 31.34 | 22.85 | 0.7929 | 13.99 | 1.165 | 5.797 | 27.10 | 0.9211 | 0.1300 |
| `s2d_nano_rgb_540p` | 72.9K | 9.41 | 31.27 | 25.30 | 0.9056 | 13.96 | 0.748 | **4.299** | 28.29 | 0.9339 | 0.1087 |
| **`s2d_balanced_rgb_540p` (Flagship)** | 192.3K | 24.86 | **31.43** | **25.86** | **0.9092** | **14.29** | 0.766 | 4.427 | **28.65** | **0.9365** | **0.1038** |

### C. `900p → 1080p` (`1.2×` Scaling — Ultra-Quality Mode: Direct vs Hybrid Ablation)

| Model / Baseline | Params | GMACs | 3D PSNR | 2D RPG PSNR | 2D Edge F1 | Flat-DC ↓ | Temp Flicker ↓ | **Avg PSNR** | **Avg SSIM** | **Avg LPIPS ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | — | — | 42.61 | 24.20 | 0.8571 | 0.818 | 3.172 | 33.40 | 0.9607 | 0.0710 |
| Lanczos-3 | — | — | 42.82 | 24.13 | 0.8576 | 0.805 | 3.348 | 33.48 | 0.9603 | 0.0665 |
| **AMD FSR 1.0 (EASU+RCAS)** | — | — | 41.50 | 24.21 | 0.8623 | 0.765 | 2.778 | 32.85 | 0.9618 | 0.0605 |
| `s2d_balanced_hybrid_900p` (S2D2→D2S2+Resize) | 176.7K | 63.45 | 42.13 | 24.48 | 0.8713 | 0.729 | 3.094 | 33.31 | 0.9648 | 0.0576 |
| **`s2d_balanced_direct_900p` (S2D5→D2S6)** | 216.7K | **12.45** | **42.22** | **24.73** | **0.8937** | **0.604** | **2.425** | **33.48** | **0.9685** | **0.0493** |

---

## 3. FP32 vs. AMD Quark `0.13` `XINT8` Held-Out Quantization Comparison (`results/xint8_vs_fp32_metrics.csv`)

Evaluated across 12 held-out 3D UE5 + 12 held-out 2D RPG + 8 HUD frames:

| Model | Scale | FP32 Size | XINT8 Size | FP32 Avg PSNR | XINT8 Avg PSNR | **Delta (dB)** | FP32 SSIM | XINT8 SSIM | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s2d_nano_y_720p` | 720p | 235 KB | **77 KB** | 32.469 | 32.433 | **-0.036 dB** | 0.9611 | 0.9610 | Lossless PTQ |
| `s2d_nano_rgb_720p` | 720p | 264 KB | **85 KB** | 32.348 | 32.357 | **+0.010 dB** | 0.9641 | 0.9630 | Lossless PTQ |
| `s2d_balanced_rgb_720p` | 720p | 720 KB | **203 KB** | 33.035 | 32.944 | **-0.091 dB** | 0.9666 | 0.9656 | Lossless PTQ |
| `s2d_pro_rgb_720p` | 720p | 1536 KB | **411 KB** | 33.074 | 32.941 | **-0.133 dB** | 0.9667 | 0.9656 | Lossless PTQ |
| `s2d_nano_rgb_540p` | 540p | 288 KB | **91 KB** | 27.554 | 27.549 | **-0.005 dB** | 0.9263 | 0.9259 | Lossless PTQ |
| `s2d_balanced_rgb_540p` | 540p | 756 KB | **212 KB** | 27.967 | 27.931 | **-0.036 dB** | 0.9318 | 0.9308 | Lossless PTQ |
| `s2d_balanced_direct_900p` | 900p | 851 KB | **235 KB** | 32.663 | 32.695 | **+0.032 dB** | 0.9621 | 0.9623 | Lossless PTQ |
| `s2d_balanced_hybrid_900p` | 900p | 695 KB | **196 KB** | 32.654 | 32.198 | -0.456 dB | 0.9592 | 0.9569 | Direct wins! |

---

## 4. Live Physical ROG Xbox Ally X Hardware Benchmarks & Optimizations

### A. Progressive NPU Optimization Journey on Physical XDNA 2 Silicon (`720p` & `540p`)

| Optimization Stage | `s2d_nano_540p` | `s2d_nano_720p` | `s2d_balanced_720p` | Key Hardware Discovery |
| :--- | :---: | :---: | :---: | :--- |
| 1. Naive FP32 I/O + ONNX `DepthToSpace(3/4)` | 28.65 ms (34.9 FPS) | 37.64 ms (26.6 FPS) | 44.12 ms (22.7 FPS) | VAIP rejects `DepthToSpace(stride > 2)` → CPU fallback |
| 2. Move `DepthToSpace` to Vulkan Shader (`PureConv`) | 15.84 ms (63.1 FPS) | 24.90 ms (40.2 FPS) | 32.12 ms (31.1 FPS) | `1.37×–1.81×` speedup; ORT profile shows `19.8 ms` CPU Q/DQ |
| 3. Strip Outer Q/DQ (`u8io`) + VAIP Neg-Clip Fix + Zero-Copy Ring | **4.13 ms NPU / 4.31 ms E2E (232.1 FPS)** | **5.90 ms NPU / 6.10 ms E2E (163.9 FPS)** | **12.73 ms NPU / 12.99 ms E2E (77.0 FPS)** | **3.4×–6.8× total speedup** & 100% bit-exact silicon output! |

### B. Complete 9-Model Physical ROG Xbox Ally X Benchmark Table (`results/ally_x_hardware/`)

| Deployed Model | Scale | XDNA 2 NPU p50 | GPU Pre p50 | GPU Comp p50 | Sync 0-Delay E2E | Async 3-Slot E2E | Async FPS | GPU % @ 60Hz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s2d_nano_y_720p` | 720p | **3.99 ms** | 111.7 µs | 473.8 µs | 4.78 ms (207.3 FPS) | **4.12 ms** | **242.5 FPS** | **3.79%** |
| `s2d_nano_rgb_540p` | 540p | **4.13 ms** | 89.0 µs | 567.0 µs | 5.00 ms (195.7 FPS) | **4.31 ms** | **232.1 FPS** | **4.01%** |
| `s2d_balanced_direct_900p` | 900p | **4.30 ms** | 1310.6 µs | 624.8 µs | 6.59 ms (149.5 FPS) | **4.69 ms** | **214.7 FPS** | 14.95% |
| `s2d_nano_rgb_720p` | 720p | **5.90 ms** | 152.4 µs | 562.5 µs | 6.86 ms (143.6 FPS) | **6.10 ms** | **163.9 FPS** | **4.60%** |
| `s2d_balanced_rgb_540p` | 540p | **6.76 ms** | 104.2 µs | 566.0 µs | 7.66 ms (128.8 FPS) | **6.95 ms** | **143.9 FPS** | **4.03%** |
| **`s2d_balanced_rgb_720p`** | 720p | **12.73 ms** | 151.8 µs | 562.7 µs | 13.69 ms (72.4 FPS) | **12.99 ms** | **77.0 FPS** | **4.62%** |
| `s2d_pro_rgb_720p` | 720p | **14.82 ms** | 150.6 µs | 561.6 µs | 16.05 ms (61.8 FPS) | **14.91 ms** | **67.0 FPS** | **4.64%** |
| `repgamesr_flat_y_720p` | 720p | 15.27 ms | — | — | — | — | 65.5 FPS (NPU) | — |
| `s2d_balanced_hybrid_900p` | 900p | 17.05 ms | — | — | — | — | 58.8 FPS (NPU) | — |

### C. Key Controlled Ablations Proven on Real Silicon

1. **SRAM-Fit `S2D-AutoSR` vs. SRAM-Spill Flat-720p `RepGameSR`**: Even with **2.7× more parameters** (`183K` vs `68K`) and **full 3-channel RGB** (vs Y-only), `s2d_balanced_rgb_720p` runs **1.20× faster on physical XDNA 2** (`12.73 ms` vs `15.27 ms`) AND delivers **`+0.83 dB` higher Avg PSNR (`+1.73 dB` on 2D RPG)**! Even `s2d_pro_rgb_720p` (`392K` params, `90.1 GMACs`) beats flat-720p `RepGameSR` on XDNA 2 (`14.82 ms` vs `15.27 ms`)!
2. **900p Rational `S2D(5)→D2S(6)` Direct vs. Hybrid**: `s2d_balanced_direct_900p` is **3.97× faster on physical XDNA 2** (`4.30 ms` vs `17.05 ms`), higher PSNR (`33.48` vs `33.31 dB`), better SSIM (`0.9685` vs `0.9648`), and lossless in XINT8 (`+0.032 dB` vs `-0.456 dB`).
3. **Full Multi-Domain Loss vs. Plain L1**: `s2d_balanced_rgb_720p` (`33.67 dB`, 3D `40.71 dB`, LPIPS `0.0294`) beats `s2d_balanced_l1_720p` (`33.31 dB`, 3D `40.11 dB`, LPIPS `0.0342`) by **`+0.60 dB` on 3D UE5** and **`+0.36 dB` overall**.
4. **Radeon 890M Composite Shader Micro-Optimization**: Per-HR-pixel `cs_autosr_composite_u8_d2s.comp` (`562 µs` at 720p) beat per-LR-cell loop `cs_autosr_composite_u8_d2s_opt.comp` (`1070 µs` at 720p, `2785 µs` at 540p) by **1.9×–4.9×** due to coalesced RDNA 3.5 `imageStore` writes and wave occupancy.

---

## 5. Visual Comparison Grids & Plots

- **Hardware Pareto Frontier (Real Ally X FPS/ms vs PSNR)**: [ally_x_pareto_fps_psnr.png](results/plots/ally_x_pareto_fps_psnr.png)
- **Workstation Complexity Pareto**: [pareto_720p_quality_vs_hw.png](results/plots/pareto_720p_quality_vs_hw.png)
- **Training Curves**: [training_curves.png](results/plots/training_curves.png)
- **4× Zoomed Comparison Grids (Nearest, Bilinear, Bicubic, Lanczos-3, AMD FSR 1.0, Ours FP32, Ours Quark XINT8, GT 1080p)**:
  - `720p`: [compare_720p_3d_game.png](results/comparisons/compare_720p_3d_game.png) | [compare_720p_hud_stress.png](results/comparisons/compare_720p_hud_stress.png) | [compare_720p_2d_rpg.png](results/comparisons/compare_720p_2d_rpg.png)
  - `540p`: [compare_540p_3d_game.png](results/comparisons/compare_540p_3d_game.png) | [compare_540p_hud_stress.png](results/comparisons/compare_540p_hud_stress.png) | [compare_540p_2d_rpg.png](results/comparisons/compare_540p_2d_rpg.png)
  - `900p`: [compare_900p_3d_game.png](results/comparisons/compare_900p_3d_game.png) | [compare_900p_hud_stress.png](results/comparisons/compare_900p_hud_stress.png) | [compare_900p_2d_rpg.png](results/comparisons/compare_900p_2d_rpg.png)
- **Physical ROG Xbox Ally X Hardware-Rendered 1080p PNGs**: `results/ally_x_hardware/hw_renders/allyx_*_1080p.png` (verified in [hw_render_quality.json](results/ally_x_hardware/hw_render_quality.json)).
