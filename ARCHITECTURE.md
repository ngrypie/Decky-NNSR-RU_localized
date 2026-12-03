# Linux Auto SR — System & Neural Architecture Design (`ARCHITECTURE.md`)

This document specifies the hardware-co-designed neural super-resolution architecture (**`S2D-AutoSR`**), our controlled model baselines, exact memory/compute/SRAM tiling math for the **AMD XDNA 2 (`npu2` / `AIE2P`)** NPU in the **ROG Xbox Ally X (Ryzen AI Z2 Extreme)**, and the **Gamescope Vulkan + `amdxdna` Asynchronous Integration Architecture**.

---

## 1. Design Philosophy: Co-Designing for XDNA 2's Memory Hierarchy

Traditional lightweight super-resolution networks (`ESPCN`, `FSRCNN`, `QuickSRNet`, `RFDN`) optimize parameter count or FLOPs while ignoring **on-chip SRAM capacity and activation memory bandwidth**. On AMD's XDNA 2 NPU (`4 x 8` tile array = 32 Compute Tiles x 64 KB L1 + **8 MemTiles x 512 KB = 4 MB total L2 SRAM**), running a `C=32` CNN directly at `1280 x 720` creates a `28.12 MB` single-layer INT8 tensor (**7x larger than all L2 SRAM combined**), forcing heavy LPDDR5X round-trips that compete directly with the RDNA 3.5 iGPU rendering the game.

### Key Architectural Pillars of `S2D-AutoSR`
1. **Lossless `SpaceToDepth` Latent Compression (`PixelUnshuffle`)**:
   - Immediately folds spatial neighborhoods into channels with **zero information loss**, shrinking the feature grid by `4x` for `540p` & `720p` (`25x` for `900p` Direct):
     - `540p (960x540)` $\xrightarrow{\text{S2D}(2)}$ **`480x270`**
     - `720p (1280x720)` $\xrightarrow{\text{S2D}(2)}$ **`640x360`**
     - `900p (1600x900)` $\xrightarrow{\text{S2D}(5)}$ **`320x180`** (Direct) or $\xrightarrow{\text{S2D}(2)}$ **`800x450`** (Hybrid)
2. **Exact Integer Rational `DepthToSpace` Upsampling (Zero Fractional `Resize` Ops on NPU)**:
   - Eliminates fractional interpolation operators that frequently fall back to CPU in NPU compilers:
     - `540p -> 1080p` (`2.0x = 4/2`): `480x270` $\xrightarrow{\text{D2S}(4)}$ **`1920x1080`**
     - `720p -> 1080p` (`1.5x = 3/2`): `640x360` $\xrightarrow{\text{D2S}(3)}$ **`1920x1080`**
     - `900p -> 1080p` (`1.2x = 6/5`): `320x180` $\xrightarrow{\text{D2S}(6)}$ **`1920x1080`**
3. **Structural Re-parameterization (`RepConv3x3 -> Fused Conv3x3`)**:
   - **Training time (RX 9070 XT)**: Every backbone block executes three parallel branches (`Conv3x3 + Conv1x1 + Identity`) + `ReLU`, giving rich residual gradient flow.
   - **Deploy / ONNX Export (`fuse_for_deploy()`)**: Analytically collapses all three branches into a **single plain `Conv3x3` + `ReLU`** (verified `max_abs_diff < 1e-4` in `tests/test_models.py`). Zero internal skip tensors remain live in XDNA 2 SRAM!
4. **Full RGB in Compact Latent Space (vs Luma-Only)**:
   - Because `SpaceToDepth` shrinks spatial dimensions `4x`, processing **full 3-channel RGB** adds only ~12% MACs (only the stem and tail touch 3x channels) while preserving **colored 2D pixel-art RPG sprites and colored HUD text** (red HP bars, cyan mana numbers, yellow crit popups) where luma-only models smear chroma edges.
5. **Bounded Zero-DC Residual Learning**:
   - The NPU predicts only a bounded high-frequency residual $\Delta \in [-0.5, +0.5]$ added to a fast bicubic/Lanczos base upscale inside Gamescope's Vulkan composite shader, trained with explicit **Flat-Patch DC Stability Loss** ($\mathcal{L}_{\text{DC}}$) and **Temporal Consistency Loss** ($\mathcal{L}_{\text{temp}}$) to prevent INT8 flat-surface color drift and camera-pan shimmer.

---

## 2. Measured Hardware Complexity & XDNA 2 8-Column SRAM Tiling Analysis

All values below are measured directly by `scripts/profile_all_models.py` (`results/model_complexity.json`) after `fuse_for_deploy()`.
For XDNA 2 (`8` columns x `512 KB` MemTile L2 per column = `4,096 KB` aggregate L2), we evaluate an **`8 x 8` spatial tile schedule** (8 parallel column tiles processed across 8 vertical row-stripes, including a 2-pixel halo per side and 2x ping-pong double buffering):

| Scale | Architecture | Params | GMACs / 1080p | Peak Act (INT8 MB) | Un-tiled DRAM R+W (MB) | 8x8 Ping-Pong Tile (KB) | Fits Single 512 KB MemTile? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `720p` | `fsrcnn_game_y` (flat 720p) | 18.73 K | 8.94 | 28.12 | 234.9 | 963.5 | **NO (SPILL)** |
| `720p` | `repgamesr_small_y` (flat 720p) | 67.66 K | 53.95 | 28.12 | 410.7 | 963.5 | **NO (SPILL)** |
| `720p` | `s2d_autosr_nano_y` (`C=32, L=6`) | 59.27 K | 13.60 | 7.03 | 101.3 | **257.2** | **YES** |
| `720p` | **`s2d_autosr_nano_rgb` (`C=32, L=6`)** | **66.78 K** | **15.33** | **7.03** | **107.0** | **257.2** | **YES** |
| `720p` | `s2d_autosr_balanced_y` (`C=48, L=8`) | 171.94 K | 39.52 | 10.55 | 192.7 | **385.9** | **YES** |
| `720p` | **`s2d_autosr_balanced_rgb` (`C=48, L=8`)** | **183.19 K** | **42.10** | **10.55** | **198.4** | **385.9** | **YES** |
| `720p` | `s2d_autosr_pro_rgb` (`C=64, L=10`) | 391.83 K | 90.11 | 14.06 | 317.9 | 514.5 | Marginal (16x8 fits) |
| `720p` | `rfdn_game_rgb` (`C=48, B=4`, ESA) | 397.08 K | 86.69 | 10.55 | **877.8** | 385.9 | Multi-branch overhead |
| `540p` | `repgamesr_small_y` (flat 540p) | 56.96 K | 29.41 | 15.82 | 224.0 | 550.2 | **NO (SPILL)** |
| `540p` | **`s2d_autosr_nano_rgb` (`C=32, L=6`)** | **72.85 K** | **9.41** | **5.93** | **62.8** | **222.0** | **YES** |
| `540p` | **`s2d_autosr_balanced_rgb` (`C=48, L=8`)** | **192.29 K** | **24.86** | **5.93** | **114.2** | **222.0** | **YES** |
| `900p` | **`s2d_autosr_balanced_rgb` (`S2D5->D2S6`)** | **216.68 K** | **12.45** | **5.93** | **57.5** | **241.3** | **YES** |
| `900p` | `s2d_autosr_balanced_hybrid` (`S2D2->D2S2`) | 176.70 K | 63.45 | 16.48 | 304.9 | 585.0 | **NO (SPILL)** |

**Key Takeaway**: At `720p -> 1080p`, `s2d_autosr_nano_rgb` cuts compute by **3.5x** (`15.33` vs `53.95 GMACs`), peak activation footprint by **4.0x** (`7.03` vs `28.12 MB`), and DRAM bandwidth by **3.8x** (`107` vs `411 MB`) compared to flat-720p `repgamesr_small_y`, while keeping every 8x8 spatial tile (`257 KB` / `386 KB`) strictly inside a single `512 KB` XDNA 2 MemTile L2!

---

## 3. Gamescope Integration Architecture (`Filter::AUTOSR`)

### 3.1 Why Native Gamescope Integration Beats a Per-Game Vulkan Swapchain Layer
| Property | Per-Game Implicit Vulkan Layer (e.g., `npu-sr`, `lsfg-vk`) | Native Gamescope `Filter::AUTOSR` (`src/rendervulkan.cpp`) |
| :--- | :--- | :--- |
| Game API Coverage | Vulkan / DXVK / VKD3D only; requires per-game env vars | **Universal**: Vulkan, DXVK, VKD3D, OpenGL/Zink, SDL, Wayland/XWayland |
| Steam / MangoHud Overlays | Risk of upscaling or breaking overlays | **Always native 1080p** (composited AFTER Auto SR!) |
| Anti-Cheat / App Compatibility | Injecting into game process can conflict with hooks | Runs purely inside Valve's external compositor process |
| Swapchain & VRR Stability | Must intercept & wrap every `vkQueuePresentKHR` resize | Gamescope already manages VRR, HDR, resolution spoofing, and swapchains |

### 3.2 Three-Slot Asynchronous GPU <-> NPU Pipeline (Zero GPU Stall)
Mirroring Microsoft Auto SR's ~1-frame async overlap while keeping GPU shader cost under `~0.2 ms`:

```
Frame N   (GPU RDNA 3.5): Render Game (720p) -> cs_autosr_pre_s2d.comp (pack INT8 S2D -> Slot N%3, 3.69 MB)
                                                              |
                                         [dma-buf / AMDXDNA_BO_SHARE + fence]
                                                              v
Frame N   (NPU XDNA 2):   Async Worker -> DRM_IOCTL_AMDXDNA_EXEC_CMD (S2D-AutoSR XINT8 -> Slot N%3, 8.29 MB)
                                                              |
Frame N+1 (GPU RDNA 3.5): Simultaneously renders Game Frame N+1 AND composites Slot (N-1)%3 via
                          cs_autosr_composite.comp (Catmull-Rom base + NPU INT8 residual) -> Overlay Blend -> 1080p VRR Scanout!
```

### 3.3 Exact Gamescope Integration Points (`ValveSoftware/gamescope`)
1. **`src/gamescope_shared.h` / CLI flags (`src/main.cpp`)**:
   - Add `GamescopeUpscaleFilter::AUTOSR` (`-F autosr` / `--sharpness <0..20>`).
2. **`src/rendervulkan.hpp` & `src/rendervulkan.cpp`**:
   - Allocate a **3-slot ring buffer** of `AMDXDNA_BO_SHARE` buffers (`3.69 MB` input + `8.29 MB` output per slot = `35.9 MB` total unified RAM) exported via `VK_EXT_external_memory_dma_buf` (`vkGetMemoryFdKHR` -> `drmPrimeFDToHandle` on `/dev/accel/accel0`), with automatic fallback to CPU-cached Vulkan staging (`radv_enable_unified_heap_on_apu=false` to avoid RADV's uncached APU unified heap penalty).
   - Dispatch **`deployment/gamescope/shaders/cs_autosr_pre_s2d.comp.spv`** (compiled & SPIR-V validated) to pack `RGBA8` game texture directly into 128-bit aligned `INT8 SpaceToDepth(2)` layout.
   - Wake dedicated RT-priority NPU dispatch thread running either `VitisAIExecutionProvider` (cached XINT8 ONNX) or native XRT/HRX `aie2p` ELF/PDI.
   - Dispatch **`deployment/gamescope/shaders/cs_autosr_composite.comp.spv`** (compiled & SPIR-V validated) to evaluate 16-tap Catmull-Rom bicubic base + unpack & add NPU INT8 residual (`res_scale * sharpness`), writing directly into Gamescope's `1920x1080` compositor target *before* Steam/MangoHud overlay passes.
   - Graceful fallback: if `/dev/accel/accel0` is busy, missing, or times out (`> 12 ms`), composite pass automatically sets `sharpness = 0.0` (clean bicubic/FSR 1 fallback) with zero frame drops or crashes.

---

## 4. Offline XDNA 2 (`npu2` / `AIE2P`) Compiler Verification
To de-risk custom multi-layer fused kernels beyond ONNX/VAIP, we implemented and executed `deployment/compile_xdna2/compile_autosr_iron.py` using **`mlir-aie v1.4.5`** + **`llvm-aie 22.0.0` (Peano)** targeting **`AIEDevice.npu2`** completely offline:
- Compiled `autosr_conv3x3_relu_i8.cc` (`--target=aie2p-none-unknown-elf`) -> `autosr_conv3x3_relu_i8.o` (`1,684 B`).
- Lowered IRON `ObjectFifo` DMA dataflow -> `autosr_stage_npu2.mlir`.
- Generated real NPU2 binaries via `aiecc`: `autosr_stage_npu2.elf` (`4,600 B`), `main.pdi` (`2,912 B`), and `insts.bin` (`420 B`).
- **Hardware execution on physical ROG Xbox Ally X (Bazzite 45, Radeon 890M + XDNA 2 NPU, default NPU power mode) — LIVE VERIFIED (2026-11-30)**:
  - **Zero-Copy Engine**: `deployment/gfx_pipeline/autosr_unified_live.cpp` binds 3 `posix_memalign(4096)` `UINT8` ring slots to BOTH Radeon 890M Vulkan (`VK_EXT_external_memory_host`) and AMD Ryzen AI `1.9.0` `VitisAIExecutionProvider` (`*_pureconv_xint8_u8io.onnx`) with **zero `memcpy`**, **zero CPU Q/DQ**, **zero CPU DepthToSpace**, and **VAIP negative-`Clip` stripped**.
  - **Radeon 890M `VkQueryPool` Hardware Compute Timestamps (`720p → 1080p`)**:
    - `cs_autosr_pre_s2d_u8.comp` (4× coalesced `uint8`→`uint32` S2D): **`151.8 µs`** (`0.152 ms`, `89–104 µs` at `540p`)
    - `cs_autosr_composite_u8_d2s.comp` (5-tap HW-bilinear Catmull-Rom + fused `UINT8` `DepthToSpace(3/4/6)`): **`562.7 µs`** (`0.563 ms`)
    - Combined async GPU cost: **`~0.77 ms` (`4.0%–4.6%` of a 60 Hz frame budget at `540p` & `720p`!)**
  - **Physical XDNA 2 End-to-End Sustained Throughput (`default` power mode)**:
    - `s2d_nano_y_720p` (`720p → 1080p`): **`3.99 ms` NPU / `4.12 ms` async (`242.5 FPS`) / `4.78 ms` sync 0-delay (`207.3 FPS`)**
    - `s2d_nano_rgb_540p` (`540p → 1080p`): **`4.13 ms` NPU / `4.31 ms` async (`232.1 FPS`) / `5.00 ms` sync 0-delay (`195.7 FPS`)**
    - `s2d_balanced_direct_900p` (`900p → 1080p`, `S2D(5)→D2S(6)`): **`4.30 ms` NPU / `4.69 ms` async (`214.7 FPS`) / `6.59 ms` sync 0-delay (`149.5 FPS`)**
    - `s2d_nano_rgb_720p` (`720p → 1080p`): **`5.90 ms` NPU / `6.10 ms` async (`163.9 FPS`) / `6.86 ms` sync 0-delay (`143.6 FPS`)**
    - `s2d_balanced_rgb_540p` (`540p → 1080p`): **`6.76 ms` NPU / `6.95 ms` async (`143.9 FPS`) / `7.66 ms` sync 0-delay (`128.8 FPS`)**
    - **`s2d_balanced_rgb_720p` (Flagship, `720p → 1080p`)**: **`12.73 ms` NPU / `12.99 ms` async (`77.0 FPS`) / `13.69 ms` sync 0-delay (`72.4 FPS`)**
    - `s2d_pro_rgb_720p` (`720p → 1080p`, `392K` params): **`14.82 ms` NPU / `14.91 ms` async (`67.0 FPS`) / `16.05 ms` sync 0-delay (`61.8 FPS`)**
  - **Bit-Exact Silicon Pixel Verification**: Hardware-rendered `1920×1080` PPMs from physical Ally X match workstation CPU Quark XINT8 simulation to the single byte (`1,763,987/6,220,800` exact non-128 residual bytes; `28.268 dB` vs `28.261 dB` on 2D Pixel-Art RPG, **`+3.33 dB` over AMD FSR 1.0**).
