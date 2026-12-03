# Gamescope `Filter::AUTOSR` Prototype Integration Spec

This document provides exact file/symbol hooks into `ValveSoftware/gamescope` (`master`) to integrate Linux Auto SR alongside existing `-F fsr`, `-F nis`, and `-F sgsr` upscalers, plus the pre-compiled SPIR-V shaders validated in `deployment/gamescope/shaders/`.

## Validated SPIR-V Shaders (Compiled with `glslangValidator --target-env vulkan1.2`)
1. `shaders/cs_autosr_pre_s2d.comp` -> `shaders/cs_autosr_pre_s2d.comp.spv` (`5.8 KB`, magic `0x07230203`)
   - Workgroup: `16 x 16 x 1`
   - Reads game layer `sampler2D u_srcGameTex` (`960x540` or `1280x720`)
   - Packs `2x2` spatial pixels into 128-bit aligned `uvec4` (`16 x int8` per latent pixel) in `AMDXDNA_BO_SHARE` linear buffer (`3.69 MB` for `720p`, `2.07 MB` for `540p`).
2. `shaders/cs_autosr_composite.comp` -> `shaders/cs_autosr_composite.comp.spv` (`6.9 KB`, magic `0x07230203`)
   - Workgroup: `16 x 16 x 1`
   - Evaluates 16-tap Catmull-Rom bicubic base matching our PyTorch/ONNX training residual base.
   - Unpacks NPU `INT8 RGBX` residual (`8.29 MB`), applies user sharpness gain (`0.0..1.25`), clamps to `[0, 1]`, and writes to Gamescope's `1920x1080` intermediate/compositor image BEFORE Steam Overlay / MangoHud blending.

## Upstream Gamescope Files to Modify (Prototype Patch Plan)
1. **`src/gamescope_shared.h`**:
   - Extend `enum class GamescopeUpscaleFilter` with `AUTOSR`.
2. **`src/main.cpp`**:
   - Parse `-F autosr` / `--filter autosr` and wire `--sharpness` (`0..20`) to `pc.sharpness`.
3. **`src/rendervulkan.hpp` / `src/rendervulkan.cpp`**:
   - Add `struct AutoSRSlot { VkBuffer in_buf, out_buf; VkDeviceMemory in_mem, out_mem; int in_dmabuf_fd, out_dmabuf_fd; uint64_t seq_id; std::atomic<bool> ready; };` (`AutoSRSlot m_autosrSlots[3]`).
   - Add `VulkanPipeline_AutoSRPreS2D` and `VulkanPipeline_AutoSRComposite` loaded from the compiled `.spv` headers.
   - In `vulkan_composite()`:
     - When `filter == GamescopeUpscaleFilter::AUTOSR` and layer 0 resolution is `960x540`, `1280x720`, or `1600x900` targeting `1920x1080`:
       1. Dispatch `cs_autosr_pre_s2d` into `m_autosrSlots[frame_idx % 3]`.
       2. Signal `m_autosrWorkerCond` with the slot's exported `dmabuf_fd` / mapped pointer.
       3. Composite the **most recently completed** slot `(frame_idx - 1) % 3` (1-frame async overlap, matching Microsoft Auto SR) using `cs_autosr_composite`, falling back cleanly to `sharpness = 0.0` (Catmull-Rom) if the NPU worker hasn't finished within `12 ms`.
4. **Immutable Bazzite Testing Strategy**:
   - Build patched Gamescope inside a Fedora/Ubuntu Distrobox or test first as a standalone Vulkan offscreen compositor test binary (`deployment/native_bench/vk_dmabuf_npu_bench`) before replacing Bazzite's session Gamescope via `rpm-ostree override` or local `~/.local/bin/gamescope` nested test!
