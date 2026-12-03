#pragma once
// Zero-Copy 3-Slot Lock-Free Shared Memory Ring Buffer for Radeon 890M (VK_EXT_external_memory_host)
// <-> AMD XDNA 2 NPU Daemon (Distrobox / VitisAIExecutionProvider / XRT).
// Every tensor region is 4096-byte page aligned to satisfy RADV minImportedHostPointerAlignment = 0x1000.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace autosr {

static constexpr uint32_t RING_MAGIC = 0x41535232u; // "ASR2"
static constexpr uint32_t RING_SLOTS = 3u;
static constexpr uint32_t PAGE_SIZE  = 4096u;

static inline constexpr size_t align_page(size_t n) {
    return (n + PAGE_SIZE - 1u) & ~(size_t(PAGE_SIZE) - 1u);
}

// Max slot payload sizes (720p S2D(2) float32 NCHW = 11.059 MB; 1080p RGB float32 NCHW = 24.883 MB)
static constexpr size_t MAX_IN_BYTES  = align_page(12ull * 640ull * 360ull * sizeof(float));
static constexpr size_t MAX_OUT_BYTES = align_page(27ull * 640ull * 360ull * sizeof(float));
static constexpr size_t HEADER_BYTES  = PAGE_SIZE;
static constexpr size_t SLOT_STRIDE   = MAX_IN_BYTES + MAX_OUT_BYTES;
static constexpr size_t TOTAL_SHM_BYTES = HEADER_BYTES + RING_SLOTS * SLOT_STRIDE;

// Slot states: 0 = FREE, 1 = READY_FOR_NPU, 2 = NPU_RUNNING, 3 = NPU_DONE
struct alignas(64) SlotMeta {
    std::atomic<uint32_t> state;
    std::atomic<uint64_t> frame_id;
    double gpu_submit_ms;
    double npu_infer_ms;
    uint32_t pad[6];
};

struct RingHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t latent_w;
    uint32_t latent_h;
    uint32_t r_up;
    uint32_t d2s_fused;          // 0 = direct [3,1080,1920], 1 = fused D2S [3*r_up^2, lat_h, lat_w]
    std::atomic<uint32_t> daemon_ready;
    std::atomic<uint32_t> shutdown;
    std::atomic<int32_t>  latest_done_slot;
    std::atomic<uint64_t> latest_done_frame;
    std::atomic<uint64_t> npu_frames_completed;
    SlotMeta slots[RING_SLOTS];
};

static_assert(sizeof(RingHeader) <= HEADER_BYTES, "RingHeader exceeds 4096 bytes");

} // namespace autosr
