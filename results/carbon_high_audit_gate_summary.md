# 4× Gemini 4 Carbon High Pre-XAX Audit Gate Summary

All 4 independent Gemini 4 Carbon High auditors completed multi-round code, SPIR-V binary, ONNX artifact, dataset, Khronos validation, and **unanchored adversarial new-bug hunt** audits prior to physical ROG Xbox Ally X deployment.

| Auditor | Domain | Round 1 | Round 2 | Adversarial / Round 3 | Final Verdict |
|---|---|---|---|---|---|
| **Auditor #1** | Vulkan Swapchain, 5-Slot Async Pacing & Frame-Time Stability | REJECT | PASS | Adversarial REJECT (`~SwapchainState()` Proton `ExitProcess` `SIGABRT`, `hooked_DestroyDevice` orphan sweep, `VK_EXT_surface_maintenance1`, `g_surfaces` resize) → Fixed & Verified PASS | **VERDICT: PASS** |
| **Auditor #2** | GPU Shaders, Color-Space/sRGB, RCAS & Zero-Copy DMA-BUF | REJECT | PASS | Fixed `--wg-size` SPIR-V Specialization Constant (`SpecId 0/1`, `7127` words `.spv`, generalized LDS) → Unanchored Adversarial PASS | **VERDICT: PASS** |
| **Auditor #3** | Native Host Daemon, POSIX IPC, Zen 5c Pinning & Decky Plugin | REJECT | REJECT (`pfds`/`clients` index shift P1 + 2 P2 sync gaps) | Fixed & Verified Round-3 PASS | **VERDICT: PASS** |
| **Auditor #4** | Multi-Engine v2 Dataset, Fused PoT-QAT & Quark XINT8 Quality Gate | REJECT | PASS | SHA-256 zero-leakage & live ORT `u8io` spot-check verified | **VERDICT: PASS** |

## Key Verified Gates
- **Khronos Validation (`VK_LAYER_KHRONOS_validation`, driver-side)**: `validate_sync=true`, `thread_safety=true`, `validate_core=true` on pipelined 3-in-flight `B8G8R8A8_SRGB` with mid-run `oldSwapchain` recreation and `vkGetInstanceProcAddr`-only dispatch — **0 errors, 0 warnings** (`results/validation_after_refactor.log`).
- **471-Frame 100% Native `>=1080p` Zero-Leakage Unseen Benchmark**:
  - `s2d_balanced_v2_xint8` (`183K`, Fused PoT-QAT + `--no-cle` + 5-tap Catmull-Rom): `SRGD = 41.81 dB` (gate `>= 41.5`), `AAA_NoAA = 37.64 dB`, `AAA_TAA = 36.68 dB`, `3D_HUD = 28.08 dB` (`HUD = 15.70`), `2D_RPG = 26.87 dB`, `flat_dc_mae_255 = 0.061` (gate `<= 0.075`), `Temp Flicker = 1.699` — strictly beats `s2d_nano_v2_xint8` (`67K`) across all 5 categories and sits within `0.30 dB` of the `1.02M` FP32 teacher.
  - **0 ORT warnings** on stripped `u8io` ONNX binaries; `vaip_neg_clip_stripped = true`.
- **Full Local Test Suite**: `pytest -v tests/` — **33/33 PASSED**; post-adversarial E2E & SPIR-V suite — **9/9 PASSED**.
- **100% Zero-Distrobox Native Runtime & Default Automatic NPU DPM (`~1–2W`)**: Verified across all launch, daemon, Vulkan layer (`libc.so.6`-only), and Decky plugin files.
