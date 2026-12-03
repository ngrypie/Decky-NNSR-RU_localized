# AMD XDNA 2 (`npu2` / `AIE2P`) Operator Compatibility, Silicon Findings & SRAM Tiling Report

Generated automatically by `deployment/operator_report.py` and verified live on the physical **ROG Xbox Ally X** (Ryzen AI Z2 Extreme, `aie2p 6x8`, XRT `2.26.89`, AMD Ryzen AI `1.9.0` VAIP `[AMD_AIE2P_4x8_CMC_Overlay]`).

## Key Silicon-Verified AMD Ryzen AI 1.9.0 VAIP Findings

1. **`DepthToSpace(stride > 2)` CPU Fallback (`+12-13 ms` penalty)**: VAIP's `[AMD_AIE2P_4x8_CMC_Overlay]` only accelerates `DepthToSpace(stride=2)` and falls back to CPU for `stride=3` (`720p`) and `stride=4` (`540p`). Moving `DepthToSpace` into our Radeon 890M Vulkan composite shader (`cs_autosr_composite_u8_d2s.comp`, `0.56 ms`) yields a `1.37x-1.81x` immediate speedup.
2. **Outer FP32 Q/DQ CPU Overhead (`19.8 ms`, 71% of runtime)**: ORT per-node profiling revealed `vitis_ai_ep_1` took only `6.00 ms` while CPU `QuantizeLinear` (`18.21 ms`) and `DequantizeLinear` (`1.61 ms`) dominated latency. Stripping outer Q/DQ nodes (`deployment/strip_io_qdq.py` -> `*_u8io.onnx`) and performing `UINT8` quantization in Radeon 890M's `0.15 ms` pre-pass delivered a **3.4x-6.8x total speedup** (`230.5 FPS` at `540p`, `161.0 FPS` at `720p nano`, `77.0 FPS` at `720p balanced`).
3. **VAIP 1.9.0 Negative `Clip(min < 0)` Silent Zeroing Bug**: Hardware pixel verification caught that VAIP 1.9.0 silently zeroes quantized `Clip(-0.5, +0.5)` outputs to `0.0` (`uint8 128`). Stripping the redundant trailing `Clip` (since `UINT8` saturation at `scale=1/256, zp=128` natively bounds `[-0.500, +0.496]`) restored **100% bit-exact CPU-vs-XDNA2 agreement** and cut `s2d_balanced_rgb_720p` latency further to `12.99 ms` (`77.0 FPS`).

Generated automatically by `deployment/operator_report.py` inspecting every exported ONNX graph.
**Important**: Static graph compatibility verifies operator set, static shapes, channel alignment, and 512 KB MemTile L2 SRAM residency offline. Final end-to-end VAIP/XRT execution latency must still be verified on physical ROG Xbox Ally X hardware.

| ONNX Model | Size (KB) | Input -> Output | Static? | Ops | Unsupported / Caution | 8x8 Tile L2 (KB) | Fits 512 KB MemTile? | Static Ready? |
| :--- | ---: | :--- | :---: | :--- | :--- | ---: | :---: | :---: |
| `s2d_balanced_direct_900p_npucore_fp32.onnx` | 850.81 | `[1, 75, 180, 320]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:10, DepthToSpace:1, Relu:9` | None | 241.3 | YES | YES |
| `s2d_balanced_direct_900p_npucore_xint8.onnx` | 235.36 | `[1, 75, 180, 320]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:10, DepthToSpace:1, DequantizeLinear:33, QuantizeLinear:13, Relu:9` | None | 241.3 | YES | YES |
| `s2d_balanced_hybrid_900p_npucore_fp32.onnx` | 694.66 | `[1, 12, 450, 800]` -> `[1, 3, 900, 1600]` | YES | `Clip:1, Constant:2, Conv:10, DepthToSpace:1, Relu:9` | None | 585.0 | NO | YES |
| `s2d_balanced_hybrid_900p_npucore_xint8.onnx` | 196.45 | `[1, 12, 450, 800]` -> `[1, 3, 900, 1600]` | YES | `Clip:1, Conv:10, DepthToSpace:1, DequantizeLinear:33, QuantizeLinear:13, Relu:9` | None | 585.0 | NO | YES |
| `s2d_balanced_rgb_540p_npucore_fp32.onnx` | 755.55 | `[1, 12, 270, 480]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:10, DepthToSpace:1, Relu:9` | None | 222.0 | YES | YES |
| `s2d_balanced_rgb_540p_npucore_xint8.onnx` | 211.68 | `[1, 12, 270, 480]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:10, DepthToSpace:1, DequantizeLinear:33, QuantizeLinear:13, Relu:9` | None | 222.0 | YES | YES |
| `s2d_balanced_rgb_720p_npucore_fp32.onnx` | 720.03 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:10, DepthToSpace:1, Relu:9` | None | 385.9 | YES | YES |
| `s2d_balanced_rgb_720p_npucore_xint8.onnx` | 202.8 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:10, DepthToSpace:1, DequantizeLinear:33, QuantizeLinear:13, Relu:9` | None | 385.9 | YES | YES |
| `s2d_nano_rgb_540p_npucore_fp32.onnx` | 288.15 | `[1, 12, 270, 480]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:8, DepthToSpace:1, Relu:7` | None | 222.0 | YES | YES |
| `s2d_nano_rgb_540p_npucore_xint8.onnx` | 90.58 | `[1, 12, 270, 480]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:8, DepthToSpace:1, DequantizeLinear:27, QuantizeLinear:11, Relu:7` | None | 222.0 | YES | YES |
| `s2d_nano_rgb_720p_npucore_fp32.onnx` | 264.45 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:8, DepthToSpace:1, Relu:7` | None | 257.2 | YES | YES |
| `s2d_nano_rgb_720p_npucore_xint8.onnx` | 84.66 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:8, DepthToSpace:1, DequantizeLinear:27, QuantizeLinear:11, Relu:7` | None | 257.2 | YES | YES |
| `s2d_nano_y_720p_npucore_fp32.onnx` | 235.12 | `[1, 4, 360, 640]` -> `[1, 1, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:8, DepthToSpace:1, Relu:7` | None | 257.2 | YES | YES |
| `s2d_nano_y_720p_npucore_xint8.onnx` | 77.33 | `[1, 4, 360, 640]` -> `[1, 1, 1080, 1920]` | YES | `Clip:1, Conv:8, DepthToSpace:1, DequantizeLinear:27, QuantizeLinear:11, Relu:7` | None | 257.2 | YES | YES |
| `s2d_pro_rgb_720p_npucore_fp32.onnx` | 1535.87 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Constant:2, Conv:12, DepthToSpace:1, Relu:11` | None | 514.5 | NO | YES |
| `s2d_pro_rgb_720p_npucore_xint8.onnx` | 410.99 | `[1, 12, 360, 640]` -> `[1, 3, 1080, 1920]` | YES | `Clip:1, Conv:12, DepthToSpace:1, DequantizeLinear:39, QuantizeLinear:15, Relu:11` | None | 514.5 | NO | YES |
| `repgamesr_flat_y_720p_pureconv_xint8_u8io.onnx` | 86.07 | `[1, 1, 720, 1280]` -> `[1, 9, 360, 640]` | YES | `Conv:9, DequantizeLinear:27, QuantizeLinear:9, Relu:8` | None | 963.5 | NO | YES |
| `s2d_balanced_direct_900p_pureconv_xint8_u8io.onnx` | 233.67 | `[1, 75, 180, 320]` -> `[1, 108, 180, 320]` | YES | `Conv:10, DequantizeLinear:30, QuantizeLinear:10, Relu:9` | None | 241.3 | YES | YES |
| `s2d_balanced_hybrid_900p_pureconv_xint8_u8io.onnx` | 194.76 | `[1, 12, 450, 800]` -> `[1, 12, 450, 800]` | YES | `Conv:10, DequantizeLinear:30, QuantizeLinear:10, Relu:9` | None | 585.0 | NO | YES |
| `s2d_balanced_rgb_540p_pureconv_xint8_u8io.onnx` | 209.99 | `[1, 12, 270, 480]` -> `[1, 48, 270, 480]` | YES | `Conv:10, DequantizeLinear:30, QuantizeLinear:10, Relu:9` | None | 222.0 | YES | YES |
| `s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx` | 201.11 | `[1, 12, 360, 640]` -> `[1, 27, 360, 640]` | YES | `Conv:10, DequantizeLinear:30, QuantizeLinear:10, Relu:9` | None | 385.9 | YES | YES |
| `s2d_nano_rgb_540p_pureconv_xint8_u8io.onnx` | 88.9 | `[1, 12, 270, 480]` -> `[1, 48, 270, 480]` | YES | `Conv:8, DequantizeLinear:24, QuantizeLinear:8, Relu:7` | None | 222.0 | YES | YES |
| `s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx` | 82.97 | `[1, 12, 360, 640]` -> `[1, 27, 360, 640]` | YES | `Conv:8, DequantizeLinear:24, QuantizeLinear:8, Relu:7` | None | 257.2 | YES | YES |
| `s2d_nano_y_720p_pureconv_xint8_u8io.onnx` | 75.64 | `[1, 4, 360, 640]` -> `[1, 9, 360, 640]` | YES | `Conv:8, DequantizeLinear:24, QuantizeLinear:8, Relu:7` | None | 257.2 | YES | YES |
| `s2d_pro_rgb_720p_pureconv_xint8_u8io.onnx` | 409.3 | `[1, 12, 360, 640]` -> `[1, 27, 360, 640]` | YES | `Conv:12, DequantizeLinear:36, QuantizeLinear:12, Relu:11` | None | 514.5 | NO | YES |

