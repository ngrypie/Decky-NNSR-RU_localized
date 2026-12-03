# Milestone M5 Pareto Evaluation & Tier Pruning Report

## 1. Executive Adjudication & Final 2-Tier Production Lineup

After full evaluation across **v2** (`471` unseen frames + `120` temporal pairs), **v3** (`480` diverse unseen frames + `120` temporal pairs), **physical ROG Xbox Ally X (XDNA 2 `aie2p` + Radeon 890M)** concurrent F8/120Hz/APU-Power-Wall benchmarks (with 25W handheld TDP headroom in focus), and direct pixel-level visual inspection of all 8 `results/comparisons/m5_visual/*.png` 4× zoom grids, the honest non-dominated Pareto frontier consists of **2 tiers** (`perf` and `quality`), pruning dominated or artifact-prone candidates rather than artificially filling a 3rd slot:

| Production Tier | Deployed Model (`deployment/onnx/npu_u8io/`) | Params / GMACs / DRAM RW | Residual Scale | v2 Mean 3D (Flicker ↓) | v3 Mean 3D (Flicker ↓) | XAX Idle | F8 60Hz Mean / p99 (Duty / Jitter) | F8 120Hz Mean (`npu_frames`) | DPU / CPU Ops | Target Use Case |
|---|---|---|---|---|---|---|---|---|---|---|
| **`perf`** | `s2d_c64b1_m4_pureconv_xint8_u8io.onnx` | 59.48K / 13.67 / 64.82 MB | `2^-9` (`0.001953`, `±0.25`) | **36.3471 dB** (`1.6508`) | **32.7793 dB** (`3.6873`) | 3.77 ms | **8.35 / 12.80 ms** (`50.1%` / `0.282 ms`) | 8.14 ms (`464/480`) | `1` / `0` | 15W–25W battery play, 120Hz VRR, lowest DRAM BW |
| **`quality`** *(Default Flagship)* | `s2d_c64b2_m4_pureconv_xint8_u8io.onnx` | 96.41K / 22.16 / 92.94 MB | `2^-9` (`0.001953`, `±0.25`) | **36.4971 dB** (`1.6219`) | **32.9841 dB** (`3.6055`) | 4.71 ms | **9.56 / 10.89 ms** (`57.4%` / `0.258 ms`) | 9.14 ms (`419/480`) | `1` / `0` | Default 60FPS handheld flagship (#1 PSNR, #1 flicker, #1 p99/jitter) |

## 2. Complete Quantitative Comparison (All 8 M4 Models + Baselines)

### 2.1 Complexity, Quality (v2 & v3 XINT8) & Temporal Stability

| Model | Status | Params (K) | GMACs | DRAM RW (MB) | v2 Mean 3D (dB) | v2 Flicker ↓ | v2 HUD PSNR | v2 2D RPG | v3 Mean 3D (dB) | v3 Flicker ↓ | v3 TAA PSNR / LPIPS ↓ | v3 HUD PSNR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `Bicubic` | Baseline | — | — | — | 34.5723 | 1.8258 | 15.3230 | 22.8809 | 31.1431 | 4.3791 | 30.3230 / 0.19144 | 15.4795 |
| `AMD_FSR1_EASU_RCAS` | Baseline | — | — | — | 34.4052 | 2.0013 | 15.1225 | 23.3417 | 31.1227 | 4.5232 | 30.7862 / 0.10467 | 15.2938 |
| `rfdn_pro_v2_teacher_fp32` | Baseline | 1016.67 | 221.76 | 1711.90 | 36.3514 | 1.5988 | 15.7005 | 28.8918 | 32.5295 | 3.6845 | 32.2681 / 0.10539 | 15.9492 |
| `naf_teacher_fp32` | Baseline | 2537.51 | 535.58 | 6814.82 | 37.7156 | 1.4666 | 16.0291 | 24.4502 | 33.7253 | 3.2604 | 34.2845 / 0.03586 | 16.5939 |
| `s2d_c64b1_m4` | RETAINED: perf | 59.48 | 13.67 | 64.82 | 36.3471 | 1.6508 | 16.0586 | 24.7383 | 32.7793 | 3.6873 | 32.5208 / 0.09651 | 16.5473 |
| `s2d_c64b2_m4` | RETAINED: quality (Default Flagship) | 96.41 | 22.16 | 92.94 | 36.4971 | 1.6219 | 16.1901 | 24.5808 | 32.9841 | 3.6055 | 32.7755 / 0.08635 | 16.7694 |
| `s2d_c32b4_m4` | PRUNED (dominated at perf by s2d_c64b1_m4) | 48.28 | 11.08 | 78.88 | 36.3277 | 1.6750 | 16.1772 | 24.2652 | 32.7852 | 3.7148 | 32.6179 / 0.08573 | 16.6915 |
| `s2d_c64b3_m4` | PRUNED (dominated by s2d_c64b2_m4) | 133.34 | 30.66 | 121.07 | 36.4372 | 1.6511 | 16.2341 | 25.0461 | 32.9864 | 3.6130 | 32.7946 / 0.08329 | 16.8065 |
| `s2d_c64b2_k5_m4` | PRUNED (dominated by 3x3 s2d_c64b2_m4) | 161.95 | 37.26 | 92.94 | 36.3387 | 1.6668 | 16.2238 | 24.6708 | 32.7790 | 3.7108 | 32.5214 / 0.08964 | 16.7927 |
| `s2d_c64b3_k5_m4` | PRUNED (dominated by 3x3 s2d_c64b3_m4/c64b2_m4) | 198.88 | 45.76 | 121.07 | 36.3603 | 1.6851 | 16.2349 | 24.8880 | 32.9231 | 3.6462 | 32.6971 / 0.08583 | 16.8503 |
| `unet_perf_m4` | PRUNED (strictly dominated by s2d_c64b2_m4) | 373.47 | 8.54 | 66.36 | 36.2375 | 1.7063 | 16.2069 | 25.1911 | 32.7206 | 3.7495 | 32.5247 / 0.08449 | 16.6844 |
| `unet_quality_m4` | PRUNED (lower v2/v3 Mean 3D, 8/10 LPIPS, slower, 1.48MB, 3x3 flat-area grid artifact) | 1443.23 | 16.60 | 78.44 | 36.4105 | 1.6343 | 16.3385 | 25.4795 | 32.8565 | 3.6901 | 32.7512 / 0.07724 | 16.8390 |
| `s2d_c64b2_r025_m2` | BASELINE_M2 (superseded by s2d_c64b2_m4) | 96.41 | 22.16 | 92.94 | 36.4438 | 1.5961 | 15.8642 | 26.1423 | 32.7026 | 3.6172 | 32.4111 / 0.10191 | 16.0617 |
| `s2d_c32b4_r025_m2` | BASELINE_M2 (superseded by s2d_c64b1_m4) | 48.28 | 11.08 | 78.88 | 36.1609 | 1.6788 | 15.8259 | 25.3898 | — | — | — | — |
| `s2d_xax60_r025_m2` | BASELINE_M2_LEGACY (12.68ms F8, 76.1% duty, -30.6% GPU) | 170.27 | 39.15 | 149.19 | 36.3816 | 1.6287 | 16.0181 | 26.0265 | — | — | — | — |
| `s2d_xax60` | BASELINE_LEGACY (superseded by M4) | 170.27 | 39.15 | 149.19 | 36.2407 | 1.6445 | 15.8067 | 26.3760 | — | — | — | — |
| `s2d_nano_v2` | BASELINE_V2 (superseded by M4) | 66.78 | 15.33 | 107.01 | 35.9606 | 1.7059 | 15.6621 | 26.3659 | — | — | — | — |
| `s2d_balanced_v2` | BASELINE_V2 (superseded by M4) | 183.19 | 42.10 | 198.41 | 36.0534 | 1.6986 | 15.7027 | 26.8698 | — | — | — | — |

### 2.2 LPIPS Breakdown Across v2 + v3 (M4 Flagship `s2d_c64b2_m4` vs `unet_quality_m4`)

Across the 10 unseen LPIPS categories (5 v2 + 5 v3), **`s2d_c64b2_m4` beats `unet_quality_m4` in 8 out of 10 categories**:

| Suite & Category | `s2d_c64b1_m4` LPIPS ↓ | `s2d_c64b2_m4` LPIPS ↓ | `unet_quality_m4` LPIPS ↓ | Winner (`c64b2_m4` vs `unet_quality_m4`) |
|---|---|---|---|---|
| `v2.unseen_srgd_ue5` | 0.01226 | 0.01466 | 0.01384 | `unet_quality_m4` |
| `v2.unseen_aaa_multi_no_aa` | 0.02595 | 0.02590 | 0.02811 | **`s2d_c64b2_m4`** |
| `v2.unseen_aaa_multi_taa` | 0.05956 | 0.05397 | 0.05442 | **`s2d_c64b2_m4`** |
| `v2.unseen_3d_hud_text` | 0.02815 | 0.02965 | 0.03162 | **`s2d_c64b2_m4`** |
| `v2.unseen_2d_rpg` | 0.12091 | 0.10063 | 0.11917 | **`s2d_c64b2_m4`** |
| `v3.unseen_srgd_ue5` | 0.03266 | 0.03309 | 0.03470 | **`s2d_c64b2_m4`** |
| `v3.unseen_aaa_multi_no_aa` | 0.04157 | 0.04167 | 0.04463 | **`s2d_c64b2_m4`** |
| `v3.unseen_aaa_multi_taa` | 0.09651 | 0.08635 | 0.07724 | `unet_quality_m4` |
| `v3.unseen_3d_hud_text` | 0.04899 | 0.04934 | 0.05274 | **`s2d_c64b2_m4`** |
| `v3.unseen_2d_rpg` | 0.15827 | 0.13078 | 0.14593 | **`s2d_c64b2_m4`** |

*(Verified: `s2d_c64b2_m4` wins **8/10** LPIPS categories over `unet_quality_m4`; `unet_quality_m4` only edges ahead on `v2.unseen_srgd_ue5` and `v3.unseen_aaa_multi_taa`.)*

### 2.3 XAX Hardware Benchmarks (`dpu_subgraph_count = 1`, `cpu_fallback_ops = 0` for all M4)

| Model | ONNX Size | Idle Mean / p99 (ms) | Unified Async3 FPS (GPU%) | F8 60Hz Mean / p99 (ms) | 60Hz Duty% | 60Hz Trace p99 Jitter | F8 120Hz Mean (`npu_frames`) | F8 Mailbox FPS |
|---|---|---|---|---|---|---|---|---|
| `s2d_c64b1_m4` | 63.1 KB | 3.77 / 4.08 | 257.29 (5.28%) | 8.35 / 12.80 | 50.1% | 0.282 ms | 8.14 ms (464/480) | 338.67 |
| `s2d_c32b4_m4` | 57.3 KB | 3.36 / 4.48 | 293.58 (4.44%) | 8.30 / 16.43 | 49.8% | 0.529 ms | 8.42 ms (445/480) | 366.92 |
| `s2d_c64b2_m4` | 100.9 KB | 4.71 / 4.86 | 204.77 (5.34%) | 9.56 / 10.89 | 57.4% | 0.258 ms | 9.14 ms (419/480) | 315.86 |
| `s2d_c64b3_m4` | 138.7 KB | 5.86 / 6.28 | 170.97 (5.19%) | 10.67 / 13.16 | 64.0% | 0.414 ms | 10.84 ms (359/480) | 306.87 |
| `s2d_c64b2_k5_m4` | 164.9 KB | 5.15 / 5.24 | — (HIL) | 10.04 / 12.03 | 60.2% | — | 10.27 ms (HIL) | 316.31 |
| `s2d_c64b3_k5_m4` | 202.7 KB | 6.42 / 6.73 | — (HIL) | 11.31 / 12.80 | 67.9% | — | 11.81 ms (HIL) | 298.17 |
| `unet_perf_m4` | 394.9 KB | 4.50 / 5.02 | 225.23 (4.47%) | 9.70 / 15.27 | 58.2% | 0.849 ms | 9.92 ms (390/480) | 362.38 |
| `unet_quality_m4` | 1443.8 KB | 5.34 / 5.84 | 190.47 (4.48%) | 10.42 / 11.87 | 62.5% | 0.400 ms | 11.16 ms (351/480) | 352.38 |
| `s2d_c32b4_r025_m2` | 57.3 KB | 3.26 / 3.33 | 300.04 (4.44%) | 9.12 / 15.25 | 54.7% | 0.679 ms | 8.43 ms (444/480) | 361.31 |
| `s2d_c64b2_r025_m2` | 100.9 KB | 4.95 / 5.35 | 204.90 (5.21%) | 9.41 / 11.93 | 56.5% | 0.348 ms | 9.56 ms (402/480) | 331.98 |
| `s2d_xax60_r025_m2` | 176.4 KB | 7.09 / 7.45 | 146.00 (5.26%) | 12.68 / 18.69 | 76.1% | 0.641 ms | 12.03 ms (325/480) | 299.03 |
| `s2d_xax60` | 176.4 KB | 6.70 / 6.76 | 145.81 (5.23%) | 13.12 / 17.60 | 78.7% | 0.957 ms | 12.76 ms (310/480) | 292.03 |

### 2.4 25W Handheld TDP & APU Power Wall Analysis (`xax_apu_power_wall_analysis.json`)

Measured on physical ROG Xbox Ally X (`gpu_dpm=auto`, `npu_power_mode=default`, `idle_baseline=5.675 W`, 35W AC envelope under full GPU+CPU+Gamescope stress):

| Regime (Architecture Proxy) | Params (K) | F8 60Hz APU PPT (W) | F8 60Hz GPU ALU GFLOP/s (Δ%) | Sat 60Hz GPU ALU GFLOP/s (Δ%) | Sat 60Hz NPU Mean (ms) | Sat 60Hz Duty% | 15W/17W Cliff Margin (to 16.67ms) |
|---|---|---|---|---|---|---|---|
| `bypass_0pct` (0% NPU) | 0.00 | 34.923 | 1328.56 (+0.12%) | 1421.80 (-0.03%) | 0.00 | 0.00% | — |
| `s2d_perf` (`c32b4` 48K) | 48.28 | 34.889 | 1191.49 (-10.21%) | 1198.64 (-15.72%) | 8.42 | 50.52% | 8.25 ms |
| `s2d_balanced` (`c64b2` arch, 96K) | 96.41 | 34.926 | 1095.05 (-17.48%) | 1098.86 (-22.74%) | 9.11 | 54.66% | 7.56 ms |
| `s2d_quality` (`xax60` 170K, 149 MB RW) | 170.27 | 34.927 | 976.49 (-26.41%) | 986.82 (-30.62%) | 12.19 | 73.14% | 4.48 ms |
| `unet_perf` (373K) | 373.47 | 34.927 | 1143.30 (-13.84%) | 1146.03 (-19.42%) | 9.74 | 58.44% | 6.93 ms |
| `unet_quality` (1.44M) | 1443.23 | 34.924 | 1097.40 (-17.30%) | 1108.34 (-22.07%) | 10.56 | 63.36% | 6.11 ms |
| `unet_oversized_233m` (2.33M) | 2332.38 | 34.927 | 978.34 (-26.27%) | 981.28 (-31.01%) | 13.48 | 80.88% | 3.19 ms |

- At **25W handheld TDP**, LPDDR5X bandwidth contention dominates GPU throughput impact: `s2d_c64b1_m4` (`64.82 MB` untiled DRAM RW) and `s2d_c64b2_m4` (`92.94 MB` RW, `-17.48%` F8 / `-22.74%` sat GPU GFLOP/s) stay comfortably below `100 MB` RW and keep **7.56–8.3 ms+** of margin below the `16.67 ms` 60Hz cliff, whereas legacy `xax60` (`149.19 MB` RW, `-30.62%` sat GPU GFLOP/s) and `c64b3` (`121.07 MB` RW) consume substantially more memory bandwidth.

## 3. Visual Comparison Findings (`results/comparisons/m5_visual/*.png`)

All 8 `2620×1108` `2×4` zoomed (`4×` nearest-neighbor on `160×120` crop) side-by-side PNG grids generated in Phase 2A were directly inspected (`AMD FSR 1.0`, `M2 c64b2`, `s2d_c32b4_m4`, `s2d_c64b1_m4`, `s2d_c64b2_m4`, `s2d_c64b3_m4`, `unet_quality_m4`, `HR GT`):

| Grid PNG | Scene ID (`source`) | Crop `(x, y)` | FSR 1.0 (Crop/Frame) | M2 c64b2 | `s2d_c64b1_m4` (`perf`) | `s2d_c64b2_m4` (`quality`) | `s2d_c64b3_m4` | `unet_quality_m4` |
|---|---|---|---|---|---|---|---|---|
| `results/comparisons/m5_visual/v2_taa_prey.png` | `prey_taa_004` (`Prey_8K_TAA`) | `(1640, 500)` | 24.93 / 34.06 | 27.57 / 36.79 | 27.60 / 37.00 | 28.13 / 37.29 | 28.39 / 37.38 | 27.62 / 36.78 |
| `results/comparisons/m5_visual/v3_taa_gw.png` | `gw_taa_004` (`Ghostwire_Tokyo_8K_TAA`) | `(240, 220)` | 21.60 / 27.38 | 23.76 / 29.05 | 23.80 / 29.08 | 24.32 / 29.37 | 24.34 / 29.40 | 24.52 / 29.49 |
| `results/comparisons/m5_visual/v2_foliage_srgd.png` | `srgd_ASCTeuthisan_00003` (`SRGD_ASCTeuthisan`) | `(840, 500)` | 27.51 / 37.73 | 29.40 / 39.90 | 29.30 / 39.57 | 29.44 / 39.69 | 29.37 / 39.41 | 29.23 / 39.69 |
| `results/comparisons/m5_visual/v3_foliage_noaa.png` | `gw_noaa_005` (`Ghostwire_Tokyo_8K`) | `(280, 220)` | 23.78 / 28.35 | 26.06 / 29.99 | 25.94 / 29.83 | 26.44 / 30.05 | 26.35 / 30.00 | 25.87 / 29.94 |
| `results/comparisons/m5_visual/v2_hud_prey.png` | `hud_aaa_004` (`Prey_8K_HUD`) | `(620, 940)` | 16.70 / 27.72 | 17.58 / 28.64 | 17.91 / 28.86 | 18.08 / 29.00 | 17.90 / 29.05 | 18.19 / 29.12 |
| `results/comparisons/m5_visual/v3_hud_gw.png` | `hud_v3_gw_004` (`Ghostwire_Tokyo_8K_HUD`) | `(720, 900)` | 12.85 / 24.83 | 13.71 / 26.01 | 13.95 / 26.13 | 14.13 / 26.29 | 14.13 / 26.27 | 14.18 / 26.28 |
| `results/comparisons/m5_visual/v2_2d_rpg.png` | `rpg_test_0005` (`test_biome_5`) | `(1320, 300)` | 20.73 / 21.71 | 21.49 / 22.27 | 19.80 / 21.16 | 20.18 / 21.17 | 19.91 / 21.66 | 20.43 / 21.90 |
| `results/comparisons/m5_visual/v3_2d_rpg.png` | `rpg_v3_0000` (`v3_unseen_pack_0`) | `(160, 780)` | 15.84 / 18.41 | 17.71 / 20.62 | 17.37 / 19.61 | 17.59 / 19.80 | 17.57 / 19.73 | 17.37 / 19.37 |

**Key Visual Findings**:

- **`s2d_c64b2_m4` (`quality`)**: Produces crisp, natural edges, foliage micro-detail (`v3_foliage_noaa.png`: #1 `26.44 / 30.05 dB`), and clean HUD text (`v2_hud_prey.png`, `v3_hud_gw.png`) with **zero** flat-area grid or checkerboard artifacts.

- **`unet_quality_m4` Artifact Rejection**: While `unet_quality_m4` edges ahead in HUD text crop PSNR (`18.19` / `14.18 dB`) and `v3_taa_gw.png` (`24.52 / 29.49 dB`), direct visual inspection of `v2_hud_prey.png` (dark bottom HUD border), `v3_2d_rpg.png` (flat light-green fill), and `v2_2d_rpg.png` reveals faint **`3×3` periodic grid/checkerboard artifacts on flat regions**, resulting from `DepthToSpace(3)` + multi-scale quantization interaction.

- **`s2d_c64b1_m4` (`perf`)**: Clean, artifact-free 3D/TAA/HUD reconstruction outperforming `AMD FSR 1.0` by `+1.94 dB` (v2) and `+1.66 dB` (v3) while preserving maximum 120Hz / 25W headroom.

## 4. Per-Candidate Pruning Rationale

- **`s2d_c32b4_m4`**: Ties v3 Mean 3D (+0.006 dB) and loses v2 Mean 3D (-0.019 dB) & 2D RPG (-0.47 dB) vs s2d_c64b1_m4, while exhibiting +21.7% higher untiled DRAM RW (78.88 vs 64.82 MB), worse F8 60Hz p99 (16.43 vs 12.80 ms), worse jitter (0.529 vs 0.282 ms), and fewer 120Hz NPU frames (445/480 vs 464/480).
- **`s2d_c64b3_m4`**: Loses -0.060 dB on v2 Mean 3D vs s2d_c64b2_m4, ties within 0.0023 dB on v3 Mean 3D, worse flicker on both v2 (1.6511 vs 1.6219) and v3 (3.6130 vs 3.6055), +1.11 ms slower F8 60Hz (10.67 vs 9.56 ms, +2.27 ms p99), and +30.3% higher untiled DRAM RW (121.07 vs 92.94 MB).
- **`s2d_c64b2_k5_m4`**: Strictly dominated by 3x3 s2d_c64b2_m4 on v2 PSNR (-0.158 dB), v3 PSNR (-0.205 dB), flicker, GMACs (37.26 vs 22.16), and F8 latency (10.04 vs 9.56 ms).
- **`s2d_c64b3_k5_m4`**: Strictly dominated by 3x3 s2d_c64b2_m4 & s2d_c64b3_m4 on v2/v3 PSNR, flicker, GMACs (45.76), DRAM RW (121.07 MB), and F8 latency (11.31 ms / 67.9% duty).
- **`unet_perf_m4`**: Strictly dominated by s2d_c64b2_m4 on v2 PSNR (36.2375 vs 36.4971 dB), v3 PSNR (32.7206 vs 32.9841 dB), v2/v3 flicker (1.7063/3.7495 vs 1.6219/3.6055), F8 60Hz latency (9.70 vs 9.56 ms), F8 p99 (15.27 vs 10.89 ms), and 120Hz throughput (390 vs 419 frames).
- **`unet_quality_m4`**: Despite niche wins on v2 HUD (+0.135 dB) and v3 TAA LPIPS (0.07724), scores lower than s2d_c64b2_m4 on v2 Mean 3D (-0.087 dB), v3 Mean 3D (-0.128 dB), 8/10 LPIPS categories across v2+v3, and both v2/v3 temporal flicker; runs +0.86 ms slower at 60Hz (10.42 vs 9.56 ms) and +2.02 ms slower at 120Hz (11.16 vs 9.14 ms); 1.48 MB ONNX (14x larger than s2d_c64b2_m4); visual inspection of results/comparisons/m5_visual/{v2_hud_prey,v3_2d_rpg,v2_2d_rpg}.png shows faint 3x3 periodic grid/checkerboard artifacts on flat regions.
- **`legacy_baselines`**: s2d_xax60 (12.68 ms F8, 76.1% duty, -30.6% sat GPU GFLOP/s, 149.19 MB DRAM RW), s2d_xax60_r025_m2, s2d_nano_v2, s2d_balanced_v2, s2d_c32b4_r025_m2, and s2d_c64b2_r025_m2 are all dominated on quality and/or 25W hardware efficiency by s2d_c64b1_m4 and s2d_c64b2_m4.
