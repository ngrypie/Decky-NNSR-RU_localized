// VK_LAYER_LINUX_autosr: Production 1280x720 -> 1920x1080 Native Host Swapchain-Upscaling Vulkan Layer
// Zero ORT/protobuf/libstdc++/libvulkan dynamic dependencies inside game processes (pure Vulkan + POSIX C++17).
//
// Architecture (100% Native Bazzite Host — ZERO Distrobox at runtime):
//   1. Virtualizes 1920x1080 surface capabilities to 1280x720 so games render natively at 720p (~2.25x less shading).
//   2. On vkCreateSwapchainKHR(1280x720, 8-bit SDR): creates real 1920x1080 WSI swapchain, hands virtual 1280x720
//      VkImages (with MUTABLE_FORMAT + VkImageFormatListCreateInfo for DXVK/VKD3D-Proton & RADV DCC) to the game,
//      exports 5-slot HOST_CACHED GTT DMA-BUF ring buffers via vkGetMemoryFdKHR (memfd fallback on llvmpipe),
//      and connects zero-copy over $HOME/Linux-Auto-SR/run/autosr.sock (SCM_RIGHTS) to native autosr-dmabuf-daemon.
//   3. On vkQueuePresentKHR:
//      - True Zero-NPU Bypass when enabled=0 (0% NPU load, ~0W clock-gated Auto DPM).
//      - 5-Slot Coherent Mailbox with explicit non-blocking SLOT_RETIRING, 1-based uint64_t fid, exact out-of-order
//        min_inflight_fid fence watermark, per-swapchain-image hr_imgs[idx] & osd_buf slices, zero-gamma vkCmdCopyImage
//        with BGRA swizzle in shader, and zero Present-thread disk I/O / heap allocations.
//      - Automatic seamless mid-game daemon reconnection (supports live Balanced <-> Nano profile swaps!).

#include "autosr_ipc.h"

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define LAYER_EXPORT __attribute__((visibility("default")))

namespace {

using namespace autosr_ipc;

constexpr uint32_t LR_W = 1280;
constexpr uint32_t LR_H = 720;
constexpr uint32_t HR_W = 1920;
constexpr uint32_t HR_H = 1080;
constexpr uint32_t S2D_W = 640;
constexpr uint32_t S2D_H = 360;
constexpr size_t IN_SLOT_BYTES = 12ULL * S2D_W * S2D_H;   // 2,764,800 B
constexpr size_t OUT_SLOT_BYTES = 27ULL * S2D_W * S2D_H;  // 6,220,800 B

// Duty-политика доли кадров NPU (cfg npu_duty_mode, 10.12.2026): доля кадров, апскеливаемых NPU.
// Период P кадров между джобами NPU. Код cfg -> значение -> период: 0="100" (P=0, пропусков нет;
// джоба на КАЖДЫЙ кадр), 1="66" (P=3, пропуск fid%3==0), 2="50" (P=2, пропуск каждого 2-го кадра).
// Смысл: duty-закон overhead ≈ 4.7 мс × duty — сокращение занятости NPU возвращает FPS.
// ГЕЙТ по pacing-режиму (10.12.2026): duty-пропуск только в auto (cfg_pacing_mode=0);
// в coherent_1f/zero_lag принудительно 100% (требование темпоральной стабильности).
// Пропущенный кадр — ПОЛНЫЙ БАЙПАС: слой вообще не вмешивается в конвейер (graphics-blit virt->real
// + OSD, т.е. переиспользуется байпас-путь live_enabled=false); presented-кадр = оригинальный кадр
// игры. Блендинг устаревшего residual на skip-кадрах исключён (жалоба пользователя на «скачки» в
// pacing-режиме, 10.12.2026). Легаси-строки cfg (full/3q/half) маппятся коды 0/1/2 тем же парсером.
// fid 1-based монотонный (fetch_add+1): первый кадр fid=1 всегда получает джобу при любом P
// (1 % 3 != 0, 1 % 2 != 0).
constexpr uint64_t NPU_DUTY_PERIOD_100 = 0; // cfg-код 0 ("100"): пропусков нет
constexpr uint64_t NPU_DUTY_PERIOD_66 = 3;  // cfg-код 1 ("66"): пропуск 1 кадра из 3 (fid%3==0)
constexpr uint64_t NPU_DUTY_PERIOD_50 = 2;  // cfg-код 2 ("50"): пропуск каждого 2-го кадра (fid%2==0)

struct PrePushConsts {
    uint32_t lr_w;
    uint32_t lr_h;
    uint32_t r_down;
    uint32_t luma_only;
    float inv_scale;
    float zero_point;
};

struct CompPushConsts {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t lr_w;
    uint32_t lr_h;
    uint32_t r_up;
    uint32_t luma_only;
    float out_scale;
    float out_zp;
    float res_gain;
    float rcas_sharpness;
    float inv_src_w;
    float inv_src_h;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t motion_gate_mode;
    uint32_t swizzle_bgra;
};
static_assert(sizeof(CompPushConsts) == 64, "CompPushConsts must match 64B shader PushConsts");

inline void* dispatch_key(void* obj) {
    return obj ? *reinterpret_cast<void**>(obj) : nullptr;
}

inline size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

static bool is_10bit_sdr_format(VkFormat f) {
    return f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           f == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
}

static bool is_supported_sdr_format(VkFormat f) {
    return f == VK_FORMAT_B8G8R8A8_UNORM ||
           f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_R8G8B8A8_UNORM ||
           f == VK_FORMAT_R8G8B8A8_SRGB ||
           f == VK_FORMAT_A8B8G8R8_UNORM_PACK32 ||
           f == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ||
           is_10bit_sdr_format(f);
}

static bool is_srgb_format(VkFormat f) {
    return f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_R8G8B8A8_SRGB ||
           f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

static bool is_bgra_format(VkFormat f) {
    return f == VK_FORMAT_B8G8R8A8_UNORM ||
           f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
}

static VkFormat unorm_equivalent(VkFormat f) {
    if (f == VK_FORMAT_B8G8R8A8_SRGB) return VK_FORMAT_B8G8R8A8_UNORM;
    if (f == VK_FORMAT_R8G8B8A8_SRGB) return VK_FORMAT_R8G8B8A8_UNORM;
    if (f == VK_FORMAT_A8B8G8R8_SRGB_PACK32) return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    return f;
}

static VkFormat srgb_equivalent(VkFormat f) {
    if (f == VK_FORMAT_B8G8R8A8_UNORM) return VK_FORMAT_B8G8R8A8_SRGB;
    if (f == VK_FORMAT_R8G8B8A8_UNORM) return VK_FORMAT_R8G8B8A8_SRGB;
    if (f == VK_FORMAT_A8B8G8R8_UNORM_PACK32) return VK_FORMAT_A8B8G8R8_SRGB_PACK32;
    return f;
}

static bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return (v && std::strcmp(v, "1") == 0);
}

static bool is_excluded_non_game_process() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    if (env_flag("LINUX_AUTOSR_ENABLE")) {
        cached = 0;
        return false;
    }

    auto to_lower_base = [](const std::string& raw) -> std::string {
        size_t pos = raw.find_last_of("/\\");
        std::string b = (pos == std::string::npos) ? raw : raw.substr(pos + 1);
        while (!b.empty() && (b.back() == '\n' || b.back() == '\r' || b.back() == ' ')) b.pop_back();
        for (char& c : b) c = char(std::tolower(static_cast<unsigned char>(c)));
        return b;
    };

    static const char* const EXCLUDED_NAMES[] = {
        // Linux compositors, Steam client/UI, shader compilers, Vulkan tools & launcher GUIs
        "gamescope", "gamescopereaper", "steam", "steamwebhelper", "steamerrorreporter",
        "fossilize_replay", "fossilize-replay", "vulkaninfo", "vulkandriverquery", "gldriverquery",
        "faugus-launcher", "lutris", "heroic", "bottles",
        "opengamepad-ui.x86_64", "opengamepad-ui.",
        "kwin_wayland", "plasmashell", "gnome-shell", "xdg-desktop-portal", "obs",
        "autosr_unified_live.bin", "autosr_dmabuf_daemon.bin",
        // Wine / Proton background helper executables (not actual games)
        "explorer.exe", "services.exe", "winedevice.exe", "plugplay.exe", "svchost.exe",
        "rpcss.exe", "tabtip.exe", "conhost.exe", "start.exe", "steam.exe", "xalia.exe",
        "wineboot.exe", "winecfg.exe", "crashhandler.exe", "crashhandler64.exe",
        "unitycrashhandler64.exe", "ueprereqsetup_x64.exe", "vc_redist.x64.exe",
    };

    auto matches_excluded = [&](const std::string& token) -> bool {
        if (token.empty()) return false;
        std::string b = to_lower_base(token);
        for (const char* ex : EXCLUDED_NAMES) {
            if (b == ex) return true;
        }
        return false;
    };

    // 1. Check /proc/self/comm
    if (FILE* f = std::fopen("/proc/self/comm", "r")) {
        char buf[256]{};
        if (std::fgets(buf, sizeof(buf), f)) {
            if (matches_excluded(buf)) {
                std::fclose(f);
                cached = 1;
                return true;
            }
        }
        std::fclose(f);
    }

    // 2. Check all NUL-separated argv tokens in /proc/self/cmdline (handles Wine/Proton wine64-preloader!)
    if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
        char buf[4096]{};
        size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j < n && buf[j] != '\0') ++j;
            if (j > i) {
                std::string tok(buf + i, j - i);
                if (matches_excluded(tok)) {
                    cached = 1;
                    return true;
                }
            }
            i = j + 1;
        }
    }

    cached = 0;
    return false;
}

static bool want_720p_virtualize() {
    if (is_excluded_non_game_process()) return false;
    const char* env = std::getenv("LINUX_AUTOSR_RENDER_RES");
    if (!env || !*env) return true;
    if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0) return false;
    return std::strcmp(env, "1280x720") == 0;
}

static bool is_gamescope_wsi_active() {
    const char* gwd = std::getenv("GAMESCOPE_WAYLAND_DISPLAY");
    if (!gwd || !*gwd) return false;
    const char* dis = std::getenv("DISABLE_GAMESCOPE_WSI");
    if (dis && std::strcmp(dis, "1") == 0) return false;
    const char* ena = std::getenv("ENABLE_GAMESCOPE_WSI");
    if (!ena || std::strcmp(ena, "1") != 0) return false;
    return true;
}

static std::string warning_file_path() {
    for (const auto& b : autosr_ipc::candidate_base_dirs()) {
        std::string rdir = b + "/run";
        if (access(rdir.c_str(), W_OK) == 0) return rdir + "/last_warning.txt";
    }
    return autosr_ipc::resolve_base_dir() + "/run/last_warning.txt";
}

static void write_last_warning(const char* msg) {
    if (!msg || !*msg) return;
    std::string p = warning_file_path();
    std::string tmp = p + ".tmp." + std::to_string(getpid());
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        std::fwrite(msg, 1, std::strlen(msg), f);
        std::fputc('\n', f);
        std::fclose(f);
        if (std::rename(tmp.c_str(), p.c_str()) != 0) {
            unlink(tmp.c_str());
        }
    }
}

static void clear_last_warning() {
    std::string p = warning_file_path();
    unlink(p.c_str());
}

static void detect_current_app_identity(std::string& out_appid, std::string& out_exe) {
    out_appid.clear();
    out_exe.clear();
    const char* env_keys[3] = {"SteamAppId", "SteamGameId", "STEAM_COMPAT_APP_ID"};
    for (const char* k : env_keys) {
        const char* v = std::getenv(k);
        if (!v || !*v) continue;
        bool all_digits = true;
        for (const char* p = v; *p; ++p) {
            if (*p < '0' || *p > '9') { all_digits = false; break; }
        }
        if (all_digits && std::strcmp(v, "0") != 0) {
            out_appid = v;
            break;
        }
    }

    auto sanitize_base = [](const std::string& raw) -> std::string {
        size_t pos = raw.find_last_of("/\\");
        std::string b = (pos == std::string::npos) ? raw : raw.substr(pos + 1);
        std::string out;
        out.reserve(b.size());
        for (char c : b) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (std::isalnum(uc) || c == '.' || c == '_' || c == '-') {
                out.push_back(char(std::tolower(uc)));
            }
        }
        return out;
    };

    if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
        char buf[4096]{};
        size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        std::vector<std::string> toks;
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j < n && buf[j] != '\0') ++j;
            if (j > i) toks.emplace_back(buf + i, j - i);
            i = j + 1;
        }
        for (auto it = toks.rbegin(); it != toks.rend(); ++it) {
            std::string b = sanitize_base(*it);
            if (b.size() > 4 && b.substr(b.size() - 4) == ".exe") {
                out_exe = b;
                break;
            }
        }
    }
    if (out_exe.empty()) {
        if (FILE* f = std::fopen("/proc/self/comm", "r")) {
            char buf[256]{};
            if (std::fgets(buf, sizeof(buf), f)) out_exe = sanitize_base(buf);
            std::fclose(f);
        }
    }
}

static std::string shader_path(const char* fname) {
    const char* dir = std::getenv("LINUX_AUTOSR_SHADER_DIR");
    if (dir && *dir) return std::string(dir) + "/" + fname;
    for (const auto& b : autosr_ipc::candidate_base_dirs()) {
        std::string cand = b + "/repo/deployment/gamescope/shaders/" + fname;
        if (access(cand.c_str(), R_OK) == 0) return cand;
    }
    return autosr_ipc::resolve_base_dir() + "/repo/deployment/gamescope/shaders/" + fname;
}

static std::vector<uint32_t> read_spv_file(const std::string& p) {
    FILE* fp = std::fopen(p.c_str(), "rb");
    if (!fp) return {};
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    if (sz <= 0 || (sz % 4) != 0) { std::fclose(fp); return {}; }
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint32_t> out(size_t(sz) / 4);
    if (std::fread(out.data(), 1, size_t(sz), fp) != size_t(sz)) out.clear();
    std::fclose(fp);
    return out;
}

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf_props = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_surf_caps = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR get_surf_caps2 = nullptr;
};

struct QueueInfo {
    void* dev_key = nullptr;
    uint32_t qf = 0;
    VkQueueFlags flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
};

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    std::vector<VkQueueFlags> qf_flags;
    uint32_t compute_qf = 0;
    bool has_dmabuf_export = false;
    bool has_image_format_list = false;

    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkSetDeviceLoaderData set_device_loader_data = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkGetDeviceQueue2 get_device_queue2 = nullptr;

    PFN_vkCreateSwapchainKHR create_swapchain = nullptr;
    PFN_vkDestroySwapchainKHR destroy_swapchain = nullptr;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images = nullptr;
    PFN_vkQueuePresentKHR queue_present = nullptr;

    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_mem_req = nullptr;
    PFN_vkBindImageMemory bind_image_mem = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;

    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_mem_req = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem = nullptr;

    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkGetMemoryFdKHR get_mem_fd = nullptr;

    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateShaderModule create_shader_mod = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_mod = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
    PFN_vkCreateComputePipelines create_comp_pipes = nullptr;
    PFN_vkDestroyPipeline destroy_pipe = nullptr;
    PFN_vkCreateDescriptorPool create_dpool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_dpool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
    PFN_vkUpdateDescriptorSets update_ds = nullptr;

    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmds = nullptr;
    PFN_vkFreeCommandBuffers free_cmds = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    PFN_vkEndCommandBuffer end_cmd = nullptr;
    PFN_vkResetCommandBuffer reset_cmd = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdPushConstants cmd_push_consts = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdBlitImage cmd_blit = nullptr;
    PFN_vkCmdCopyImage cmd_copy_img = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_img_to_buf = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buf_to_img = nullptr;

    PFN_vkCreateSemaphore create_sem = nullptr;
    PFN_vkDestroySemaphore destroy_sem = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkGetFenceStatus get_fence_status = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    return UINT32_MAX;
}

static uint32_t find_host_cached_coherent_mem_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t bits) {
    const VkMemoryPropertyFlags base = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached = base | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    // 1. Prefer pure WB snooped GTT RAM (HOST_CACHED without DEVICE_LOCAL USWC carveout) -> 41 GB/s CPU reads!
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && ((f & cached) == cached) && ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
            return i;
        }
    }
    // 2. Any HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & cached) == cached)) {
            return i;
        }
    }
    // 3. Fallback to HOST_VISIBLE | HOST_COHERENT
    return find_mem_type(props, bits, base);
}

struct SwapchainState {
    VkDevice device = VK_NULL_HANDLE;
    DeviceData dd{};
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_surf_caps = nullptr;
    bool gamescope_720p_override = false;
    std::string app_id;
    std::string exe_name;
    VkExtent2D app_extent{};
    VkExtent2D real_extent{};
    VkFormat app_format = VK_FORMAT_UNDEFINED;
    bool upscaling_active = false;
    bool sync_mode = false;
    std::atomic<uint64_t> frame_count{0};
    std::atomic<uint64_t> npu_frames_done{0};
    std::atomic<uint64_t> skipped_pre_frames{0};
    std::chrono::steady_clock::time_point start_tp;

    // Images & views (per-swapchain-image hr_imgs eliminates all cross-frame WAW/WAR hazards!)
    std::vector<VkImage> real_imgs;
    std::vector<VkImage> virt_imgs;
    std::vector<VkDeviceMemory> virt_mems;
    std::vector<VkImageView> virt_views;
    std::vector<VkImage> slot_lr_imgs;
    std::vector<VkDeviceMemory> slot_lr_mems;
    std::vector<VkImageView> slot_lr_views;
    std::vector<VkImage> hr_imgs;
    std::vector<VkDeviceMemory> hr_mems;
    std::vector<VkImageView> hr_views;

    // 5-slot GPU<->NPU UINT8 ring buffers (HOST_CACHED DMA-BUF zero-copy or memfd fallback)
    size_t in_slot_stride = 0;
    size_t out_slot_stride = 0;
    size_t in_total_bytes = 0;
    size_t out_total_bytes = 0;
    VkBuffer in_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
    VkDeviceMemory in_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE;
    bool dmabuf_zero_copy = false;
    void* vk_in_map = nullptr;
    void* vk_out_map = nullptr;
    int fd_in = -1, fd_out = -1;
    void* memfd_in_map = nullptr;
    void* memfd_out_map = nullptr;

    // Pipelines & descriptors
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout pre_dsl = VK_NULL_HANDLE, comp_dsl = VK_NULL_HANDLE;
    VkPipelineLayout pre_pl = VK_NULL_HANDLE, comp_pl = VK_NULL_HANDLE;
    VkPipeline pre_pipe = VK_NULL_HANDLE, comp_pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    std::vector<std::vector<VkDescriptorSet>> pre_ds;  // [img_idx][slot]
    std::vector<std::vector<VkDescriptorSet>> comp_ds; // [img_idx][slot]
    std::vector<VkDescriptorSet> comp_ds_cur_only;     // [img_idx] -> virt[i] at bindings 0 & 3 (safe when s_write<0 && !ready)

    // Per-swapchain-image command buffers, decoupled FenceEntry pool & semaphores
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    uint32_t cmd_pool_qf = 0;
    std::vector<VkCommandBuffer> cmds;
    std::vector<VkCommandBuffer> cmds_sync2;
    struct FenceEntry {
        VkFence fence = VK_NULL_HANDLE;
        uint64_t fid = 0;
        bool signaled = false;
        bool needs_reset = false;
        bool present_owns = false;
        bool pending_owns = false;
        bool worker_owns = false;
    };
    std::vector<FenceEntry> fence_pool;   // size = img_count + RING_SLOTS
    std::vector<int> img_fence_idx;       // size = img_count, init -1
    int pending_fence_idx = -1;           // guarded by worker_mtx
    std::vector<VkSemaphore> present_sems;
    std::vector<bool> present_sem_dirty;
    std::vector<uint64_t> img_submitted_fid;
    std::vector<VkPipelineStageFlags> wait_stages_overflow;

    // Daemon IPC & 5-slot coherent mailbox state machine with explicit non-blocking RETIRING
    enum SlotState : uint8_t { SLOT_FREE = 0, SLOT_GPU_PRE = 1, SLOT_NPU_BUSY = 2, SLOT_READY = 3, SLOT_RETIRING = 4 };
    int sock_fd = -1;
    std::atomic<bool> daemon_online{false};
    HandshakeAck ack{};
    std::atomic<uint32_t> ready_slot{0};
    std::atomic<bool> has_npu_output{false};
    std::atomic<uint64_t> ready_npu_seq{0}; // strictly monotonic on worker publish, never reset
    std::atomic<uint64_t> layer_queue_submits{0};
    std::atomic<uint64_t> motion_gated_frames{0};
    std::atomic<uint64_t> coherent_1f_frames{0};
    std::atomic<uint64_t> reused_slot_frames{0};
    std::atomic<uint64_t> policy_skipped_frames{0}; // кадры, пропущенные duty-политикой (cfg npu_duty_mode);
                                                    // мерит частоту срабатывания политики, в т.ч. при оффлайн-демоне

    std::mutex worker_mtx;
    std::condition_variable worker_cv;
    bool worker_stop = false;
    int pending_slot = -1;
    int npu_busy_slot = -1;
    uint32_t pending_frame_id = 0;
    uint64_t ready_npu_fid = 0;
    uint64_t last_presented_npu_seq = 0; // Present-thread only
    SlotState slot_state[RING_SLOTS]{};
    uint64_t slot_src_fid[RING_SLOTS]{};
    uint64_t slot_used_until_fid[RING_SLOTS]{};
    std::thread worker_thread;
    std::chrono::steady_clock::time_point last_reconnect_tp{};
    std::chrono::steady_clock::time_point last_surf_caps_tp{};

    // Background housekeeping thread (config polling + atomic telemetry JSON + percentile sort off Present thread!)
    std::mutex hk_mtx;
    std::condition_variable hk_cv;
    bool hk_stop = false;
    bool hk_flush_req = false;
    std::thread hk_thread;

    // Atomic live Decky Loader QAM hot-reload config (zero Present-thread disk I/O!)
    std::atomic<bool> cfg_enabled{true};
    std::atomic<float> cfg_res_gain{1.0f};
    std::atomic<float> cfg_sharpness{0.0f};
    std::atomic<uint32_t> cfg_pacing_mode{0}; // 0=auto, 1=coherent_1f, 2=zero_lag
    std::atomic<uint32_t> cfg_npu_duty_mode{0}; // 0="100", 1="66", 2="50" (доля кадров NPU, 10.12.2026)
    std::atomic<bool> cfg_show_overlay{false};
    // Смещения баннера оверлея от левого верхнего угла кадра, px (live cfg, 09.12.2026).
    std::atomic<int32_t> cfg_overlay_x{16};
    std::atomic<int32_t> cfg_overlay_y{16};
    std::atomic<uint32_t> cfg_capture_id{0};

    // Present-thread state
    bool prev_live_enabled = true;
    bool slot_lr_init_done = false;
    uint32_t last_capture_id = 0;
    std::atomic<bool> over_fps_active{false};
    bool over_timing = false;
    bool under_timing = false;
    std::chrono::steady_clock::time_point over_since_tp;
    std::chrono::steady_clock::time_point under_since_tp;
    std::atomic<float> last_npu_ms{0.0f};
    std::atomic<float> recent_fps{0.0f};
    std::chrono::steady_clock::time_point fps_tp;
    std::chrono::steady_clock::time_point prev_present_tp;
    bool has_prev_present = false;
    uint64_t fps_frames = 0;

    // Frame-time ring protected by tiny lock (sorted ONLY on background housekeeping thread!)
    std::mutex dt_mtx;
    float dt_ring[120]{};
    uint32_t dt_count = 0;
    uint32_t dt_head = 0;

    // Per-swapchain-image On-Screen Performance Overlay slices (eliminates cross-frame WAR & WC thrashing!)
    static constexpr uint32_t OSD_W = 464;
    static constexpr uint32_t OSD_H = 24;
    size_t osd_slice_stride = 0;
    VkBuffer osd_buf = VK_NULL_HANDLE;
    VkDeviceMemory osd_mem = VK_NULL_HANDLE;
    void* osd_map = nullptr;
    struct OsdSig {
        bool valid = false;
        bool enabled = false;
        bool online = false;
        uint32_t npu_tenths = 0;
        uint32_t fps_int = 0;
        uint32_t gain_hundredths = 0;
    };
    std::vector<OsdSig> osd_slice_sig;

    // Debug frame dump
    std::string dump_path;
    bool dumped = false;

    // Optional per-frame trace (enabled ONLY when LINUX_AUTOSR_FRAME_TRACE_PATH is set)
    struct FrameTraceEntry {
        uint64_t fid = 0;
        float dt_ms = 0.0f;
        uint32_t motion_gate_mode = 1u;
        uint8_t reused_slot = 0;
        uint8_t skipped_pre = 0;
    };
    std::string frame_trace_path;
    std::vector<FrameTraceEntry> frame_trace;

    ~SwapchainState() {
        // Guard against Proton/Wine ExitProcess(0) skipping vkDestroySwapchainKHR:
        // NEVER allow std::thread::~thread() to call std::terminate() (SIGABRT)!
        if (hk_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(hk_mtx);
                hk_stop = true;
            }
            hk_cv.notify_all();
            hk_thread.join();
        }
        if (worker_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(worker_mtx);
                worker_stop = true;
            }
            worker_cv.notify_all();
            worker_thread.join();
        }
        if (sock_fd >= 0) {
            close(sock_fd);
            sock_fd = -1;
        }
    }
};

static uint8_t font5x7_col(char c, int col) {
    c = char(std::toupper(static_cast<unsigned char>(c)));
    if (col < 0 || col >= 5) return 0;
    switch (c) {
        case 'A': { static const uint8_t g[5]={0x7E,0x11,0x11,0x11,0x7E}; return g[col]; }
        case 'B': { static const uint8_t g[5]={0x7F,0x49,0x49,0x49,0x36}; return g[col]; }
        case 'C': { static const uint8_t g[5]={0x3E,0x41,0x41,0x41,0x22}; return g[col]; }
        case 'D': { static const uint8_t g[5]={0x7F,0x41,0x41,0x22,0x1C}; return g[col]; }
        case 'E': { static const uint8_t g[5]={0x7F,0x49,0x49,0x49,0x41}; return g[col]; }
        case 'F': { static const uint8_t g[5]={0x7F,0x09,0x09,0x09,0x01}; return g[col]; }
        case 'G': { static const uint8_t g[5]={0x3E,0x41,0x49,0x49,0x7A}; return g[col]; }
        case 'H': { static const uint8_t g[5]={0x7F,0x08,0x08,0x08,0x7F}; return g[col]; }
        case 'I': { static const uint8_t g[5]={0x00,0x41,0x7F,0x41,0x00}; return g[col]; }
        case 'K': { static const uint8_t g[5]={0x7F,0x08,0x14,0x22,0x41}; return g[col]; }
        case 'L': { static const uint8_t g[5]={0x7F,0x40,0x40,0x40,0x40}; return g[col]; }
        case 'M': { static const uint8_t g[5]={0x7F,0x02,0x0C,0x02,0x7F}; return g[col]; }
        case 'N': { static const uint8_t g[5]={0x7F,0x04,0x08,0x10,0x7F}; return g[col]; }
        case 'O': { static const uint8_t g[5]={0x3E,0x41,0x41,0x41,0x3E}; return g[col]; }
        case 'P': { static const uint8_t g[5]={0x7F,0x09,0x09,0x09,0x06}; return g[col]; }
        case 'R': { static const uint8_t g[5]={0x7F,0x09,0x19,0x29,0x46}; return g[col]; }
        case 'S': { static const uint8_t g[5]={0x46,0x49,0x49,0x49,0x31}; return g[col]; }
        case 'T': { static const uint8_t g[5]={0x01,0x01,0x7F,0x01,0x01}; return g[col]; }
        case 'U': { static const uint8_t g[5]={0x3F,0x40,0x40,0x40,0x3F}; return g[col]; }
        case 'V': { static const uint8_t g[5]={0x1F,0x20,0x40,0x20,0x1F}; return g[col]; }
        case 'W': { static const uint8_t g[5]={0x3F,0x40,0x38,0x40,0x3F}; return g[col]; }
        case 'X': { static const uint8_t g[5]={0x63,0x14,0x08,0x14,0x63}; return g[col]; }
        case 'Y': { static const uint8_t g[5]={0x07,0x08,0x70,0x08,0x07}; return g[col]; }
        case '0': { static const uint8_t g[5]={0x3E,0x51,0x49,0x45,0x3E}; return g[col]; }
        case '1': { static const uint8_t g[5]={0x00,0x42,0x7F,0x40,0x00}; return g[col]; }
        case '2': { static const uint8_t g[5]={0x42,0x61,0x51,0x49,0x46}; return g[col]; }
        case '3': { static const uint8_t g[5]={0x21,0x41,0x45,0x4B,0x31}; return g[col]; }
        case '4': { static const uint8_t g[5]={0x18,0x14,0x12,0x7F,0x10}; return g[col]; }
        case '5': { static const uint8_t g[5]={0x27,0x45,0x45,0x45,0x39}; return g[col]; }
        case '6': { static const uint8_t g[5]={0x3C,0x4A,0x49,0x49,0x30}; return g[col]; }
        case '7': { static const uint8_t g[5]={0x01,0x71,0x09,0x05,0x03}; return g[col]; }
        case '8': { static const uint8_t g[5]={0x36,0x49,0x49,0x49,0x36}; return g[col]; }
        case '9': { static const uint8_t g[5]={0x06,0x49,0x49,0x29,0x1E}; return g[col]; }
        case '.': { static const uint8_t g[5]={0x00,0x60,0x60,0x00,0x00}; return g[col]; }
        case ':': { static const uint8_t g[5]={0x00,0x36,0x36,0x00,0x00}; return g[col]; }
        case '-': { static const uint8_t g[5]={0x08,0x08,0x08,0x08,0x08}; return g[col]; }
        case '>': { static const uint8_t g[5]={0x41,0x22,0x14,0x08,0x00}; return g[col]; }
        case '|': { static const uint8_t g[5]={0x00,0x00,0x7F,0x00,0x00}; return g[col]; }
        case '(': { static const uint8_t g[5]={0x00,0x1C,0x22,0x41,0x00}; return g[col]; }
        case ')': { static const uint8_t g[5]={0x00,0x41,0x22,0x1C,0x00}; return g[col]; }
        case '%': { static const uint8_t g[5]={0x23,0x13,0x08,0x64,0x62}; return g[col]; }
        case '/': { static const uint8_t g[5]={0x20,0x10,0x08,0x04,0x02}; return g[col]; }
        default: return 0;
    }
}

static void render_osd_banner_slice(SwapchainState& st, uint32_t slice_idx) {
    if (!st.osd_map || slice_idx >= st.real_imgs.size()) return;
    const bool enabled = st.cfg_enabled.load(std::memory_order_relaxed);
    const bool online = st.daemon_online.load(std::memory_order_relaxed);
    const float fps = st.recent_fps.load(std::memory_order_relaxed);
    const float gain = st.cfg_res_gain.load(std::memory_order_relaxed);
    const float npu_ms = st.last_npu_ms.load(std::memory_order_relaxed);
    const uint32_t npu_tenths = uint32_t(std::max(0.0f, npu_ms) * 10.0f + 0.5f);
    const uint32_t fps_int = uint32_t(std::max(0.0f, fps) + 0.5f);
    const uint32_t gain_hundredths = uint32_t(std::max(0.0f, gain) * 100.0f + 0.5f);
    if (slice_idx < st.osd_slice_sig.size()) {
        auto& sig = st.osd_slice_sig[slice_idx];
        if (sig.valid && sig.enabled == enabled && sig.online == online &&
            sig.npu_tenths == npu_tenths && sig.fps_int == fps_int &&
            sig.gain_hundredths == gain_hundredths) {
            return;
        }
        sig.valid = true;
        sig.enabled = enabled;
        sig.online = online;
        sig.npu_tenths = npu_tenths;
        sig.fps_int = fps_int;
        sig.gain_hundredths = gain_hundredths;
    }

    alignas(4) uint8_t local[SwapchainState::OSD_W * SwapchainState::OSD_H * 4];
    const bool bgra = is_bgra_format(st.app_format);
    const bool ten_bit = is_10bit_sdr_format(st.app_format);
    auto set_px = [&](uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        if (x >= SwapchainState::OSD_W || y >= SwapchainState::OSD_H) return;
        size_t pix = size_t(y) * SwapchainState::OSD_W + x;
        if (ten_bit) {
            uint32_t r10 = (uint32_t(r) * 1023u + 127u) / 255u;
            uint32_t g10 = (uint32_t(g) * 1023u + 127u) / 255u;
            uint32_t b10 = (uint32_t(b) * 1023u + 127u) / 255u;
            uint32_t c0 = bgra ? b10 : r10;
            uint32_t c2 = bgra ? r10 : b10;
            reinterpret_cast<uint32_t*>(local)[pix] = (3u << 30) | (c2 << 20) | (g10 << 10) | c0;
        } else {
            size_t o = pix * 4;
            local[o + 0] = bgra ? b : r;
            local[o + 1] = g;
            local[o + 2] = bgra ? r : b;
            local[o + 3] = 240;
        }
    };

    for (uint32_t y = 0; y < SwapchainState::OSD_H; ++y) {
        bool border = (y == 0 || y == SwapchainState::OSD_H - 1);
        for (uint32_t x = 0; x < SwapchainState::OSD_W; ++x) {
            bool b2 = border || (x == 0 || x == SwapchainState::OSD_W - 1);
            set_px(x, y, b2 ? 48 : 16, b2 ? 58 : 22, b2 ? 76 : 30);
        }
    }

    uint8_t dr = 56, dg = 230, db = 112;
    if (!enabled) { dr = 240; dg = 175; db = 50; }
    else if (!online) { dr = 230; dg = 210; db = 60; }
    for (uint32_t y = 8; y < 16; ++y) {
        for (uint32_t x = 8; x < 16; ++x) set_px(x, y, dr, dg, db);
    }

    char text[96]{};
    if (!enabled) {
        std::snprintf(text, sizeof(text), "AUTOSR OFF (NPU 0%% IDLE) | 720P LINEAR | %.0fFPS", fps);
    } else if (online) {
        std::snprintf(text, sizeof(text), "AUTOSR ACTIVE 720P->1080P | NPU %.1fMS | %.0fFPS | G%.2f",
                      npu_ms, fps, gain);
    } else {
        std::snprintf(text, sizeof(text), "AUTOSR CATMULL-ROM (NPU OFFLINE) | %.0fFPS", fps);
    }

    uint32_t cx = 24;
    for (const char* p = text; *p && cx + 6 < SwapchainState::OSD_W - 4; ++p) {
        for (int col = 0; col < 5; ++col) {
            uint8_t bits = font5x7_col(*p, col);
            for (int row = 0; row < 7; ++row) {
                if (bits & (1u << row)) {
                    set_px(cx + uint32_t(col), 8 + uint32_t(row), 240, 246, 255);
                }
            }
        }
        cx += 7;
    }

    uint8_t* dst = static_cast<uint8_t*>(st.osd_map) + size_t(slice_idx) * st.osd_slice_stride;
    std::memcpy(dst, local, sizeof(local));
}

static void record_frame_pacing_sample(SwapchainState& st, float dt_ms) {
    if (dt_ms <= 0.0f || dt_ms > 2000.0f) return;
    std::lock_guard<std::mutex> lk(st.dt_mtx);
    st.dt_ring[st.dt_head] = dt_ms;
    st.dt_head = (st.dt_head + 1u) % 120u;
    if (st.dt_count < 120u) st.dt_count++;
}

static void compute_frame_pacing_percentiles(
    SwapchainState& st, float& p50_ms, float& p95_ms, float& p99_ms, float& p99_jitter_ms)
{
    float tmp[120];
    uint32_t n = 0;
    {
        std::lock_guard<std::mutex> lk(st.dt_mtx);
        n = st.dt_count;
        if (n > 0) std::memcpy(tmp, st.dt_ring, n * sizeof(float));
    }
    if (n < 3u) {
        p50_ms = p95_ms = p99_ms = p99_jitter_ms = 0.0f;
        return;
    }
    std::sort(tmp, tmp + n);
    auto pct = [&](float q) -> float {
        uint32_t idx = uint32_t(q * float(n - 1u));
        return tmp[std::min(idx, n - 1u)];
    };
    p50_ms = pct(0.50f);
    p95_ms = pct(0.95f);
    p99_ms = pct(0.99f);
    p99_jitter_ms = std::max(0.0f, p99_ms - p50_ms);
}

static void write_telemetry_json_atomic(SwapchainState& st, bool is_active) {
    const char* env_p = std::getenv("LINUX_AUTOSR_TELEMETRY_PATH");
    std::string path;
    if (env_p && *env_p) {
        path = env_p;
    } else {
        for (const auto& b : autosr_ipc::candidate_base_dirs()) {
            std::string rdir = b + "/run";
            if (access(rdir.c_str(), W_OK) == 0) {
                path = rdir + "/telemetry.json";
                break;
            }
        }
        if (path.empty()) return;
    }

    char tmp_path[600]{};
    std::snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path.c_str(), int(getpid()));
    FILE* fp = std::fopen(tmp_path, "wb");
    if (!fp) return;

    float p50_ms = 0.0f, p95_ms = 0.0f, p99_ms = 0.0f, p99_jitter_ms = 0.0f;
    compute_frame_pacing_percentiles(st, p50_ms, p95_ms, p99_ms, p99_jitter_ms);

    const uint32_t pmode = st.cfg_pacing_mode.load(std::memory_order_relaxed);
    // ЭФФЕКТИВНЫЙ duty: вне auto-режима выравнивания слой принудительно выводит 100%
    // (duty_period=0, пропусков нет) — телеметрия должна отражать фактическое поведение.
    const uint32_t duty = (pmode != 0u) ? 0u : st.cfg_npu_duty_mode.load(std::memory_order_relaxed);
    long long now_sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    std::fprintf(
        fp,
        "{\n"
        "  \"active\": %s,\n"
        "  \"upscaling_enabled\": %s,\n"
        "  \"daemon_online\": %s,\n"
        "  \"show_overlay\": %s,\n"
        "  \"overlay_x\": %d,\n"
        "  \"overlay_y\": %d,\n"
        "  \"app_res\": \"%ux%u\",\n"
        "  \"out_res\": \"%ux%u\",\n"
        "  \"fps\": %.1f,\n"
        "  \"last_npu_ms\": %.2f,\n"
        "  \"p50_ms\": %.2f,\n"
        "  \"p95_ms\": %.2f,\n"
        "  \"p99_ms\": %.2f,\n"
        "  \"p99_jitter_ms\": %.2f,\n"
        "  \"npu_frames\": %llu,\n"
        "  \"total_frames\": %llu,\n"
        "  \"skipped_pre_frames\": %llu,\n"
        "  \"layer_queue_submits\": %llu,\n"
        "  \"motion_gated_frames\": %llu,\n"
        "  \"coherent_1f_frames\": %llu,\n"
        "  \"reused_slot_frames\": %llu,\n"
        "  \"policy_skipped_frames\": %llu,\n"
        "  \"pacing_mode\": \"%s\",\n"
        "  \"npu_duty_mode\": \"%s\",\n"
        "  \"over_fps_motion_gate\": %s,\n"
        "  \"res_gain\": %.2f,\n"
        "  \"sharpness\": %.2f,\n"
        "  \"mem_mode\": \"%s\",\n"
        "  \"app_id\": \"%s\",\n"
        "  \"exe_name\": \"%s\",\n"
        "  \"timestamp\": %lld\n"
        "}\n",
        is_active ? "true" : "false",
        st.cfg_enabled.load(std::memory_order_relaxed) ? "true" : "false",
        st.daemon_online.load(std::memory_order_relaxed) ? "true" : "false",
        st.cfg_show_overlay.load(std::memory_order_relaxed) ? "true" : "false",
        st.cfg_overlay_x.load(std::memory_order_relaxed),
        st.cfg_overlay_y.load(std::memory_order_relaxed),
        st.app_extent.width, st.app_extent.height,
        st.real_extent.width, st.real_extent.height,
        st.recent_fps.load(std::memory_order_relaxed),
        st.last_npu_ms.load(std::memory_order_relaxed),
        p50_ms,
        p95_ms,
        p99_ms,
        p99_jitter_ms,
        (unsigned long long)st.npu_frames_done.load(std::memory_order_relaxed),
        (unsigned long long)st.frame_count.load(std::memory_order_relaxed),
        (unsigned long long)st.skipped_pre_frames.load(std::memory_order_relaxed),
        (unsigned long long)st.layer_queue_submits.load(std::memory_order_relaxed),
        (unsigned long long)st.motion_gated_frames.load(std::memory_order_relaxed),
        (unsigned long long)st.coherent_1f_frames.load(std::memory_order_relaxed),
        (unsigned long long)st.reused_slot_frames.load(std::memory_order_relaxed),
        (unsigned long long)st.policy_skipped_frames.load(std::memory_order_relaxed),
        (pmode == 1u ? "coherent_1f" : (pmode == 2u ? "zero_lag" : "auto")),
        (duty == 1u ? "66" : (duty == 2u ? "50" : "100")),
        st.over_fps_active.load(std::memory_order_relaxed) ? "true" : "false",
        st.cfg_res_gain.load(std::memory_order_relaxed),
        st.cfg_sharpness.load(std::memory_order_relaxed),
        st.dmabuf_zero_copy ? "DMA-BUF_ZERO_COPY" : "MEMFD_FALLBACK",
        st.app_id.c_str(),
        st.exe_name.c_str(),
        now_sec);
    std::fclose(fp);
    std::rename(tmp_path, path.c_str());
}

static void poll_decky_live_config(SwapchainState& st) {
    std::vector<std::string> cands;
    if (const char* env_cfg = std::getenv("LINUX_AUTOSR_LIVE_CFG"); env_cfg && *env_cfg) {
        cands.emplace_back(env_cfg);
    }
    for (const auto& b : autosr_ipc::candidate_base_dirs()) {
        cands.push_back(b + "/run/decky_live.cfg");
    }
    FILE* fp = nullptr;
    std::string matched_cfg;
    for (const auto& c : cands) {
        if (!c.empty()) {
            fp = std::fopen(c.c_str(), "r");
            if (fp) {
                matched_cfg = c;
                break;
            }
        }
    }
    if (!fp) return;

    auto apply_cfg_stream = [&](FILE* f, bool allow_capture_id) {
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "enabled=", 8) == 0) {
                st.cfg_enabled.store(std::atoi(line + 8) != 0, std::memory_order_relaxed);
            } else if (std::strncmp(line, "res_gain=", 9) == 0) {
                float g = std::strtof(line + 9, nullptr);
                if (g < 0.0f) g = 0.0f;
                if (g > 1.5f) g = 1.5f;
                st.cfg_res_gain.store(g, std::memory_order_relaxed);
            } else if (std::strncmp(line, "sharpness=", 10) == 0) {
                float s = std::strtof(line + 10, nullptr);
                if (s < 0.0f) s = 0.0f;
                if (s > 1.0f) s = 1.0f;
                st.cfg_sharpness.store(s, std::memory_order_relaxed);
            } else if (std::strncmp(line, "pacing_mode=", 12) == 0) {
                const char* v = line + 12;
                uint32_t pm = 0;
                if (std::strncmp(v, "coherent_1f", 11) == 0 || v[0] == '1') pm = 1;
                else if (std::strncmp(v, "zero_lag", 8) == 0 || v[0] == '2') pm = 2;
                st.cfg_pacing_mode.store(pm, std::memory_order_relaxed);
            } else if (std::strncmp(line, "npu_duty_mode=", 14) == 0) {
                // Доля кадров NPU: ТОЧНОЕ строковое сравнение («100»/«66»/«50»). Легаси-алиасы
                // («full»->0, «3q»->1, «half»->2) — ТОЛЬКО для совместимости со старым live-cfg
                // (diag-скрипты) и старых cfg на устройстве; числовых алиасов, кроме этих строк,
                // сознательно нет (в отличие от легаси-алиасов pacing_mode выше — НЕ
                // «синхронизируйте» эти два парсера вслепую, 10.12.2026). Неизвестное значение ->
                // игнор: состояние не меняем (остается последнее валидное). Ветка работает и для
                // per-game (ключ не завязан на allow_capture_id; per-game читается этим же парсером).
                std::string v(line + 14);
                while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ' || v.back() == '\t')) {
                    v.pop_back();
                }
                if (v == "100" || v == "full") st.cfg_npu_duty_mode.store(0u, std::memory_order_relaxed);
                else if (v == "66" || v == "3q") st.cfg_npu_duty_mode.store(1u, std::memory_order_relaxed);
                else if (v == "50" || v == "half") st.cfg_npu_duty_mode.store(2u, std::memory_order_relaxed);
            } else if (std::strncmp(line, "overlay_x=", 10) == 0) {
                int ox = std::atoi(line + 10);
                if (ox < 0) ox = 0;
                if (ox > 4096) ox = 4096;  // тот же кламп, что у бэкенда (ревью 09.12.2026)
                st.cfg_overlay_x.store(ox, std::memory_order_relaxed);
            } else if (std::strncmp(line, "overlay_y=", 10) == 0) {
                int oy = std::atoi(line + 10);
                if (oy < 0) oy = 0;
                if (oy > 4096) oy = 4096;
                st.cfg_overlay_y.store(oy, std::memory_order_relaxed);
            } else if (std::strncmp(line, "show_overlay=", 13) == 0) {
                st.cfg_show_overlay.store(std::atoi(line + 13) != 0, std::memory_order_relaxed);
            } else if (allow_capture_id && std::strncmp(line, "capture_id=", 11) == 0) {
                st.cfg_capture_id.store(uint32_t(std::strtoul(line + 11, nullptr, 10)), std::memory_order_relaxed);
            }
        }
    };

    apply_cfg_stream(fp, true);
    std::fclose(fp);

    // Per-game Gaming Mode profile override (per_game/app_<SteamAppId>.cfg or per_game/exe_<exe>.cfg)
    size_t slash = matched_cfg.find_last_of('/');
    if (slash != std::string::npos) {
        std::string run_dir = matched_cfg.substr(0, slash);
        std::string pg_path;
        if (!st.app_id.empty()) {
            pg_path = run_dir + "/per_game/app_" + st.app_id + ".cfg";
        } else if (!st.exe_name.empty()) {
            pg_path = run_dir + "/per_game/exe_" + st.exe_name + ".cfg";
        }
        if (!pg_path.empty()) {
            if (FILE* fpg = std::fopen(pg_path.c_str(), "r")) {
                apply_cfg_stream(fpg, false);
                std::fclose(fpg);
            }
        }
    }
}

static void start_housekeeping_thread(std::shared_ptr<SwapchainState> st) {
    st->hk_thread = std::thread([st]() {
        while (true) {
            bool do_flush = false;
            {
                std::unique_lock<std::mutex> lk(st->hk_mtx);
                st->hk_cv.wait_for(lk, std::chrono::milliseconds(250), [&]() {
                    return st->hk_stop || st->hk_flush_req;
                });
                if (st->hk_stop) break;
                do_flush = st->hk_flush_req;
                st->hk_flush_req = false;
            }
            poll_decky_live_config(*st);
            if (do_flush || st->frame_count.load(std::memory_order_relaxed) >= 1) {
                write_telemetry_json_atomic(*st, true);
            }
        }
    });
}

std::mutex g_mtx;
std::unordered_map<void*, InstanceData> g_instances;
std::unordered_map<void*, void*> g_phys_to_inst;
std::unordered_map<VkSurfaceKHR, VkExtent2D> g_surfaces;
std::unordered_map<void*, DeviceData> g_devices;
std::unordered_map<void*, QueueInfo> g_queues;
std::unordered_map<VkSwapchainKHR, std::shared_ptr<SwapchainState>> g_swapchains;

static bool connect_daemon_and_handshake(SwapchainState& st, bool lock_ack = false) {
    if (st.fd_in < 0 || st.fd_out < 0) return false;
    auto paths = candidate_sock_paths();
    for (const auto& sp : paths) {
        if (sp.size() >= sizeof(sockaddr_un::sun_path)) continue;
        int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) continue;
        set_socket_timeouts_ms(fd, 2000);

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sp.c_str(), sizeof(addr.sun_path) - 1);
        int rc = -1;
        do {
            rc = connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
        } while (rc < 0 && errno == EINTR);
        if (rc != 0) {
            close(fd);
            continue;
        }

        HandshakeReq req{};
        req.magic = IPC_MAGIC;
        req.src_w = LR_W;
        req.src_h = LR_H;
        req.slots = RING_SLOTS;
        req.in_slot_stride = st.in_slot_stride;
        req.out_slot_stride = st.out_slot_stride;
        req.in_total_bytes = st.in_total_bytes;
        req.out_total_bytes = st.out_total_bytes;

        HandshakeAck tmp_ack{};
        if (!send_handshake_with_fds(fd, req, st.fd_in, st.fd_out) ||
            !recv_all(fd, &tmp_ack, sizeof(tmp_ack)) ||
            tmp_ack.ok != 1 ||
            tmp_ack.r_down != 2u || tmp_ack.r_up != 3u ||
            tmp_ack.lr_w != S2D_W || tmp_ack.lr_h != S2D_H) {
            close(fd);
            continue;
        }

        if (lock_ack) {
            std::lock_guard<std::mutex> lk(st.worker_mtx);
            if (st.sock_fd >= 0) close(st.sock_fd);
            st.sock_fd = fd;
            st.ack = tmp_ack;
            st.daemon_online.store(true, std::memory_order_release);
        } else {
            if (st.sock_fd >= 0) close(st.sock_fd);
            st.sock_fd = fd;
            st.ack = tmp_ack;
            st.daemon_online.store(true, std::memory_order_release);
        }
        return true;
    }
    return false;
}

static bool run_daemon_slot(SwapchainState& st, uint32_t slot, uint32_t frame_id, bool publish_ready = true) {
    if (!st.daemon_online.load(std::memory_order_acquire) || st.sock_fd < 0) return false;
    if (!st.dmabuf_zero_copy && st.vk_in_map && st.memfd_in_map) {
        std::memcpy(
            static_cast<uint8_t*>(st.memfd_in_map) + slot * st.in_slot_stride,
            static_cast<const uint8_t*>(st.vk_in_map) + slot * st.in_slot_stride,
            IN_SLOT_BYTES);
    }
    JobMsg job{slot, frame_id};
    auto t0 = std::chrono::steady_clock::now();
    if (!send_all(st.sock_fd, &job, sizeof(job))) return false;
    JobMsg done{};
    if (!recv_all(st.sock_fd, &done, sizeof(done))) return false;
    float npu_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.last_npu_ms.store(npu_ms, std::memory_order_relaxed);
    if (!st.dmabuf_zero_copy && st.vk_out_map && st.memfd_out_map) {
        std::memcpy(
            static_cast<uint8_t*>(st.vk_out_map) + slot * st.out_slot_stride,
            static_cast<const uint8_t*>(st.memfd_out_map) + slot * st.out_slot_stride,
            OUT_SLOT_BYTES);
    }
    if (publish_ready) {
        st.ready_slot.store(slot, std::memory_order_release);
        st.has_npu_output.store(true, std::memory_order_release);
    }
    st.npu_frames_done.fetch_add(1, std::memory_order_relaxed);
    return true;
}

static void stop_swapchain_daemon_connection(std::shared_ptr<SwapchainState>& st) {
    if (!st) return;
    if (st->worker_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            st->worker_stop = true;
        }
        st->worker_cv.notify_all();
        st->worker_thread.join();
    }
    if (st->sock_fd >= 0) {
        JobMsg bye{0xFFFFFFFFu, 0};
        send_all(st->sock_fd, &bye, sizeof(bye));
        close(st->sock_fd);
        st->sock_fd = -1;
    }
    st->daemon_online.store(false, std::memory_order_release);
    st->has_npu_output.store(false, std::memory_order_release);
}

static void start_async_npu_worker(std::shared_ptr<SwapchainState> st) {
    const DeviceData dd = st->dd;
    st->worker_thread = std::thread([st, dd]() {
        while (true) {
            int slot = -1;
            uint32_t fid = 0;
            int fidx = -1;
            VkFence pre_fence = VK_NULL_HANDLE;
            bool pre_already_sig = false;
            bool need_reconnect = false;
            {
                std::unique_lock<std::mutex> lk(st->worker_mtx);
                if (!st->daemon_online.load(std::memory_order_acquire)) {
                    st->worker_cv.wait_for(lk, std::chrono::milliseconds(1000), [&]() {
                        return st->worker_stop || st->pending_slot >= 0;
                    });
                    if (st->worker_stop) break;
                    // Drop any stale pending slot while offline (safe RETIRING)
                    if (st->pending_slot >= 0) {
                        int ps = st->pending_slot;
                        st->pending_slot = -1;
                        st->slot_state[ps] = SwapchainState::SLOT_RETIRING;
                    }
                    if (st->pending_fence_idx >= 0) {
                        st->fence_pool[st->pending_fence_idx].pending_owns = false;
                        st->pending_fence_idx = -1;
                    }
                    if (st->cfg_enabled.load(std::memory_order_relaxed)) {
                        need_reconnect = true;
                    }
                } else {
                    st->worker_cv.wait(lk, [&]() { return st->worker_stop || st->pending_slot >= 0; });
                    if (st->worker_stop) break;
                    slot = st->pending_slot;
                    fid = st->pending_frame_id;
                    fidx = st->pending_fence_idx;
                    st->pending_slot = -1;
                    st->pending_fence_idx = -1;
                    st->npu_busy_slot = slot;
                    st->slot_state[slot] = SwapchainState::SLOT_NPU_BUSY;
                    if (fidx >= 0) {
                        st->fence_pool[fidx].pending_owns = false;
                        st->fence_pool[fidx].worker_owns = true;
                        pre_already_sig = st->fence_pool[fidx].signaled;
                        pre_fence = st->fence_pool[fidx].fence;
                    }
                }
            }

            if (need_reconnect) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now - st->last_reconnect_tp).count() >= 0.9) {
                    st->last_reconnect_tp = now;
                    if (connect_daemon_and_handshake(*st, true)) {
                        std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] Reconnected to native autosr-dmabuf-daemon!\n");
                    }
                }
                continue;
            }
            if (slot < 0) continue;

            // Wait on submitted FenceEntry from FencePool; NEVER proceed on VK_TIMEOUT!
            bool pre_ok = true;
            if (fidx >= 0 && !pre_already_sig && pre_fence != VK_NULL_HANDLE) {
                while (true) {
                    VkResult wr = dd.wait_fences(dd.device, 1, &pre_fence, VK_TRUE, 500000000ULL);
                    if (wr == VK_SUCCESS) break;
                    if (wr == VK_TIMEOUT) {
                        std::lock_guard<std::mutex> lk(st->worker_mtx);
                        if (st->worker_stop) {
                            pre_ok = false;
                            break;
                        }
                        continue;
                    }
                    pre_ok = false;
                    break;
                }
            }

            // Release worker_owns BEFORE run_daemon_slot so Present can freely recycle FenceEntry while NPU runs!
            if (fidx >= 0) {
                std::lock_guard<std::mutex> lk(st->worker_mtx);
                if (pre_ok) {
                    st->fence_pool[fidx].signaled = true;
                }
                st->fence_pool[fidx].worker_owns = false;
            }

            if (!pre_ok) {
                std::lock_guard<std::mutex> lk(st->worker_mtx);
                st->npu_busy_slot = -1;
                st->slot_state[slot] = SwapchainState::SLOT_RETIRING;
                break;
            }

            bool ok = run_daemon_slot(*st, uint32_t(slot), fid, false);
            {
                std::lock_guard<std::mutex> lk(st->worker_mtx);
                st->npu_busy_slot = -1;
                if (!ok) {
                    if (st->sock_fd >= 0) {
                        close(st->sock_fd);
                        st->sock_fd = -1;
                    }
                    st->daemon_online.store(false, std::memory_order_release);
                    st->has_npu_output.store(false, std::memory_order_release);
                    // Retire BOTH current slot AND any SLOT_READY slot safely via SLOT_RETIRING (never directly SLOT_FREE!)
                    st->slot_state[slot] = SwapchainState::SLOT_RETIRING;
                    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                        if (st->slot_state[s] == SwapchainState::SLOT_READY) {
                            st->slot_state[s] = SwapchainState::SLOT_RETIRING;
                        }
                    }
                    st->last_reconnect_tp = std::chrono::steady_clock::now();
                    continue; // Stay alive to auto-reconnect when daemon restarts (e.g., Balanced <-> Nano)!
                }
                uint32_t prev_ready = st->ready_slot.load(std::memory_order_relaxed);
                bool had_prev = st->has_npu_output.load(std::memory_order_relaxed);
                st->slot_state[slot] = SwapchainState::SLOT_READY;
                st->ready_slot.store(uint32_t(slot), std::memory_order_release);
                st->ready_npu_fid = st->slot_src_fid[slot];
                st->ready_npu_seq.fetch_add(1ULL, std::memory_order_release);
                st->has_npu_output.store(true, std::memory_order_release);
                if (had_prev && prev_ready != uint32_t(slot) && st->slot_state[prev_ready] == SwapchainState::SLOT_READY) {
                    st->slot_state[prev_ready] = SwapchainState::SLOT_RETIRING;
                }
            }
        }
    });
}

static bool alloc_swapchain_command_pool(const DeviceData& dd, SwapchainState& st, uint32_t qf, uint32_t img_count) {
    if (st.cmd_pool) {
        dd.destroy_cmd_pool(dd.device, st.cmd_pool, nullptr);
        st.cmd_pool = VK_NULL_HANDLE;
    }
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
    if (dd.create_cmd_pool(dd.device, &cpci, nullptr, &st.cmd_pool) != VK_SUCCESS) return false;
    st.cmd_pool_qf = qf;

    st.cmds.assign(img_count, VK_NULL_HANDLE);
    st.cmds_sync2.assign(img_count, VK_NULL_HANDLE);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     st.cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, img_count};
    if (dd.alloc_cmds(dd.device, &cbai, st.cmds.data()) != VK_SUCCESS) return false;
    if (dd.alloc_cmds(dd.device, &cbai, st.cmds_sync2.data()) != VK_SUCCESS) return false;

    if (dd.set_device_loader_data) {
        for (VkCommandBuffer cb : st.cmds) dd.set_device_loader_data(dd.device, cb);
        for (VkCommandBuffer cb : st.cmds_sync2) dd.set_device_loader_data(dd.device, cb);
    }
    return true;
}

static bool init_upscaling_resources(const DeviceData& dd, std::shared_ptr<SwapchainState>& st, const VkSwapchainCreateInfoKHR* orig_ci) {
    const bool ten_bit = is_10bit_sdr_format(orig_ci->imageFormat);
    auto pre_code = read_spv_file(shader_path("cs_autosr_pre_s2d_u8.comp.spv"));
    auto comp_code = read_spv_file(shader_path(ten_bit ? "cs_autosr_composite_u8_d2s_r10a2.comp.spv"
                                                       : "cs_autosr_composite_u8_d2s.comp.spv"));
    if (pre_code.empty() || comp_code.empty()) {
        std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] WARN: SPIR-V shaders missing in %s; falling back to pass-through\n",
                     shader_path("").c_str());
        return false;
    }

    uint32_t img_count = 0;
    if (dd.get_swapchain_images(dd.device, st->swapchain, &img_count, nullptr) != VK_SUCCESS || img_count == 0) return false;
    st->real_imgs.resize(img_count);
    if (dd.get_swapchain_images(dd.device, st->swapchain, &img_count, st->real_imgs.data()) != VK_SUCCESS) return false;

    // 1. Allocate N virtual 1280x720 images for the app (mutable format + format list for DXVK/VKD3D-Proton & RADV DCC!)
    st->virt_imgs.resize(img_count, VK_NULL_HANDLE);
    st->virt_mems.resize(img_count, VK_NULL_HANDLE);
    st->virt_views.resize(img_count, VK_NULL_HANDLE);
    VkFormat view_fmt = unorm_equivalent(orig_ci->imageFormat);
    const bool need_mutable = is_srgb_format(orig_ci->imageFormat) ||
                              ((orig_ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0);
    VkFormat fmt_pair[2] = {unorm_equivalent(orig_ci->imageFormat), srgb_equivalent(orig_ci->imageFormat)};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr,
                                         (fmt_pair[0] == fmt_pair[1]) ? 1u : 2u, fmt_pair};

    for (uint32_t i = 0; i < img_count; ++i) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        if (need_mutable) {
            ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (dd.has_image_format_list) ici.pNext = &fmt_list;
        }
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = orig_ci->imageFormat;
        ici.extent = {LR_W, LR_H, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = orig_ci->imageArrayLayers ? orig_ci->imageArrayLayers : 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = orig_ci->imageUsage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = orig_ci->imageSharingMode;
        if (orig_ci->imageSharingMode == VK_SHARING_MODE_CONCURRENT && orig_ci->queueFamilyIndexCount > 0 && orig_ci->pQueueFamilyIndices) {
            ici.queueFamilyIndexCount = orig_ci->queueFamilyIndexCount;
            ici.pQueueFamilyIndices = orig_ci->pQueueFamilyIndices;
        }
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (dd.create_image(dd.device, &ici, nullptr, &st->virt_imgs[i]) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        dd.get_image_mem_req(dd.device, st->virt_imgs[i], &mr);
        uint32_t mt = find_mem_type(dd.mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (dd.alloc_mem(dd.device, &mai, nullptr, &st->virt_mems[i]) != VK_SUCCESS) return false;
        if (dd.bind_image_mem(dd.device, st->virt_imgs[i], st->virt_mems[i], 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = st->virt_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = view_fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (dd.create_image_view(dd.device, &ivci, nullptr, &st->virt_views[i]) != VK_SUCCESS) return false;
    }

    // 1b. Allocate RING_SLOTS coherent 1280x720 LR snapshot images
    st->slot_lr_imgs.resize(RING_SLOTS, VK_NULL_HANDLE);
    st->slot_lr_mems.resize(RING_SLOTS, VK_NULL_HANDLE);
    st->slot_lr_views.resize(RING_SLOTS, VK_NULL_HANDLE);
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        if (need_mutable) {
            ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (dd.has_image_format_list) ici.pNext = &fmt_list;
        }
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = orig_ci->imageFormat;
        ici.extent = {LR_W, LR_H, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (dd.create_image(dd.device, &ici, nullptr, &st->slot_lr_imgs[s]) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dd.get_image_mem_req(dd.device, st->slot_lr_imgs[s], &mr);
        uint32_t mt = find_mem_type(dd.mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (dd.alloc_mem(dd.device, &mai, nullptr, &st->slot_lr_mems[s]) != VK_SUCCESS) return false;
        if (dd.bind_image_mem(dd.device, st->slot_lr_imgs[s], st->slot_lr_mems[s], 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = st->slot_lr_imgs[s];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = view_fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (dd.create_image_view(dd.device, &ivci, nullptr, &st->slot_lr_views[s]) != VK_SUCCESS) return false;
    }

    // 2. Per-swapchain-image 1920x1080 intermediate images (RGBA8_UNORM for 8-bit SDR, R32_UINT for 10-bit SDR!)
    const VkFormat hr_fmt = ten_bit ? VK_FORMAT_R32_UINT : VK_FORMAT_R8G8B8A8_UNORM;
    st->hr_imgs.resize(img_count, VK_NULL_HANDLE);
    st->hr_mems.resize(img_count, VK_NULL_HANDLE);
    st->hr_views.resize(img_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < img_count; ++i) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = hr_fmt;
        ici.extent = {HR_W, HR_H, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (dd.create_image(dd.device, &ici, nullptr, &st->hr_imgs[i]) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dd.get_image_mem_req(dd.device, st->hr_imgs[i], &mr);
        uint32_t mt = find_mem_type(dd.mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (dd.alloc_mem(dd.device, &mai, nullptr, &st->hr_mems[i]) != VK_SUCCESS) return false;
        if (dd.bind_image_mem(dd.device, st->hr_imgs[i], st->hr_mems[i], 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = st->hr_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = hr_fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (dd.create_image_view(dd.device, &ivci, nullptr, &st->hr_views[i]) != VK_SUCCESS) return false;
    }

    // 3. Allocate 5-slot HOST_CACHED GTT UINT8 ring buffers (DMA-BUF on RADV Ally X, memfd fallback on llvmpipe)
    st->in_slot_stride = align_up(IN_SLOT_BYTES, 4096);
    st->out_slot_stride = align_up(OUT_SLOT_BYTES, 4096);
    st->in_total_bytes = st->in_slot_stride * RING_SLOTS;
    st->out_total_bytes = st->out_slot_stride * RING_SLOTS;

    auto alloc_ring_buf = [&](size_t bytes, bool try_dmabuf, VkBuffer& buf, VkDeviceMemory& mem, int& out_fd, void*& vk_map) -> bool {
        VkExternalMemoryBufferCreateInfo ext_b{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext_b.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = try_dmabuf ? &ext_b : nullptr;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (dd.create_buffer(dd.device, &bci, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        dd.get_buf_mem_req(dd.device, buf, &mr);
        uint32_t mt = find_host_cached_coherent_mem_type(dd.mem_props, mr.memoryTypeBits);
        if (mt == UINT32_MAX) { dd.destroy_buffer(dd.device, buf, nullptr); buf = VK_NULL_HANDLE; return false; }

        VkExportMemoryAllocateInfo exp_m{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exp_m.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = try_dmabuf ? &exp_m : nullptr;
        mai.allocationSize = std::max(bytes, size_t(mr.size));
        mai.memoryTypeIndex = mt;
        if (dd.alloc_mem(dd.device, &mai, nullptr, &mem) != VK_SUCCESS) {
            dd.destroy_buffer(dd.device, buf, nullptr); buf = VK_NULL_HANDLE; return false;
        }
        if (dd.bind_buf_mem(dd.device, buf, mem, 0) != VK_SUCCESS) return false;

        if (dd.map_mem(dd.device, mem, 0, bytes, 0, &vk_map) == VK_SUCCESS && vk_map) {
            std::memset(vk_map, 128, bytes);
        }
        if (try_dmabuf && dd.get_mem_fd) {
            VkMemoryGetFdInfoKHR fi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
            fi.memory = mem;
            fi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            if (dd.get_mem_fd(dd.device, &fi, &out_fd) != VK_SUCCESS || out_fd < 0) {
                dd.unmap_mem(dd.device, mem); vk_map = nullptr;
                dd.free_mem(dd.device, mem, nullptr); mem = VK_NULL_HANDLE;
                dd.destroy_buffer(dd.device, buf, nullptr); buf = VK_NULL_HANDLE;
                return false;
            }
            fcntl(out_fd, F_SETFD, FD_CLOEXEC);
        }
        return true;
    };

    if (dd.has_dmabuf_export && dd.get_mem_fd &&
        alloc_ring_buf(st->in_total_bytes, true, st->in_buf, st->in_mem, st->fd_in, st->vk_in_map) &&
        alloc_ring_buf(st->out_total_bytes, true, st->out_buf, st->out_mem, st->fd_out, st->vk_out_map)) {
        st->dmabuf_zero_copy = true;
    } else {
        if (st->fd_in >= 0) { close(st->fd_in); st->fd_in = -1; }
        if (st->in_buf) { dd.destroy_buffer(dd.device, st->in_buf, nullptr); st->in_buf = VK_NULL_HANDLE; }
        if (st->in_mem) { if (st->vk_in_map) dd.unmap_mem(dd.device, st->in_mem); dd.free_mem(dd.device, st->in_mem, nullptr); st->in_mem = VK_NULL_HANDLE; st->vk_in_map = nullptr; }

        int dummy = -1;
        if (!alloc_ring_buf(st->in_total_bytes, false, st->in_buf, st->in_mem, dummy, st->vk_in_map)) return false;
        if (!alloc_ring_buf(st->out_total_bytes, false, st->out_buf, st->out_mem, dummy, st->vk_out_map)) return false;
        st->fd_in = memfd_create("autosr_in_ring", MFD_CLOEXEC);
        st->fd_out = memfd_create("autosr_out_ring", MFD_CLOEXEC);
        if (st->fd_in < 0 || st->fd_out < 0 ||
            ftruncate(st->fd_in, off_t(st->in_total_bytes)) != 0 ||
            ftruncate(st->fd_out, off_t(st->out_total_bytes)) != 0) return false;
        st->memfd_in_map = mmap(nullptr, st->in_total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, st->fd_in, 0);
        st->memfd_out_map = mmap(nullptr, st->out_total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, st->fd_out, 0);
        if (st->memfd_in_map == MAP_FAILED || st->memfd_out_map == MAP_FAILED) return false;
        std::memset(st->memfd_in_map, 128, st->in_total_bytes);
        std::memset(st->memfd_out_map, 128, st->out_total_bytes);
        st->dmabuf_zero_copy = false;
    }

    // 4. Connect to native host autosr-dmabuf-daemon (graceful fallback + auto-reconnect if offline!)
    st->ack.r_down = 2; st->ack.r_up = 3; st->ack.luma_only = 0;
    st->ack.lr_w = S2D_W; st->ack.lr_h = S2D_H;
    st->ack.in_inv_scale = 128.0f; st->ack.in_zp = 128.0f;
    st->ack.out_scale = 0.00390625f; st->ack.out_zp = 128.0f;
    connect_daemon_and_handshake(*st, false);

    // 5. Create sampler, descriptor layouts, compute pipelines
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (dd.create_sampler(dd.device, &sci, nullptr, &st->sampler) != VK_SUCCESS) return false;

    {
        VkDescriptorSetLayoutBinding b[2]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
        if (dd.create_dsl(dd.device, &ci, nullptr, &st->pre_dsl) != VK_SUCCESS) return false;
    }
    {
        VkDescriptorSetLayoutBinding b[4]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
        if (dd.create_dsl(dd.device, &ci, nullptr, &st->comp_dsl) != VK_SUCCESS) return false;
    }

    auto make_pipe = [&](const std::vector<uint32_t>& code, VkDescriptorSetLayout dsl, uint32_t pc_sz, VkPipelineLayout& pl, VkPipeline& pipe) -> bool {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        if (dd.create_pl(dd.device, &plci, nullptr, &pl) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (dd.create_shader_mod(dd.device, &smci, nullptr, &sm) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        pci.layout = pl;
        VkResult r = dd.create_comp_pipes(dd.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        dd.destroy_shader_mod(dd.device, sm, nullptr);
        return r == VK_SUCCESS;
    };
    if (!make_pipe(pre_code, st->pre_dsl, sizeof(PrePushConsts), st->pre_pl, st->pre_pipe)) return false;
    if (!make_pipe(comp_code, st->comp_dsl, sizeof(CompPushConsts), st->comp_pl, st->comp_pipe)) return false;

    // 6. Descriptor sets: pre_ds[img_count][RING_SLOTS], comp_ds[img_count][RING_SLOTS], comp_ds_cur_only[img_count]
    uint32_t total_pairs = img_count * RING_SLOTS;
    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, total_pairs * 3 + img_count * 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_pairs * 2 + img_count},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, total_pairs + img_count}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
                                    total_pairs * 2 + img_count, 3, psizes};
    if (dd.create_dpool(dd.device, &dpci, nullptr, &st->dpool) != VK_SUCCESS) return false;

    st->pre_ds.assign(img_count, std::vector<VkDescriptorSet>(RING_SLOTS, VK_NULL_HANDLE));
    st->comp_ds.assign(img_count, std::vector<VkDescriptorSet>(RING_SLOTS, VK_NULL_HANDLE));
    st->comp_ds_cur_only.assign(img_count, VK_NULL_HANDLE);

    for (uint32_t i = 0; i < img_count; ++i) {
        VkDescriptorImageInfo img_cur{st->sampler, st->virt_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img_dst{VK_NULL_HANDLE, st->hr_views[i], VK_IMAGE_LAYOUT_GENERAL};

        for (uint32_t s = 0; s < RING_SLOTS; ++s) {
            VkDescriptorSetAllocateInfo ai1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, st->dpool, 1, &st->pre_dsl};
            VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, st->dpool, 1, &st->comp_dsl};
            if (dd.alloc_ds(dd.device, &ai1, &st->pre_ds[i][s]) != VK_SUCCESS) return false;
            if (dd.alloc_ds(dd.device, &ai2, &st->comp_ds[i][s]) != VK_SUCCESS) return false;

            VkDescriptorImageInfo img_slot_lr{st->sampler, st->slot_lr_views[s], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo buf_in{st->in_buf, s * st->in_slot_stride, st->in_slot_stride};
            VkDescriptorBufferInfo buf_out{st->out_buf, s * st->out_slot_stride, st->out_slot_stride};

            VkWriteDescriptorSet w1[2]{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->pre_ds[i][s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_cur, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->pre_ds[i][s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_in, nullptr}
            };
            dd.update_ds(dd.device, 2, w1, 0, nullptr);

            VkWriteDescriptorSet w2[4]{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds[i][s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_slot_lr, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds[i][s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_out, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds[i][s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_dst, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds[i][s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_cur, nullptr, nullptr}
            };
            dd.update_ds(dd.device, 4, w2, 0, nullptr);
        }

        // Safe fallback descriptor binding virt_views[i] to BOTH binding 0 & binding 3 (zero dependency on slot_lr_imgs!)
        VkDescriptorSetAllocateInfo ai_cur{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, st->dpool, 1, &st->comp_dsl};
        if (dd.alloc_ds(dd.device, &ai_cur, &st->comp_ds_cur_only[i]) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo buf_out0{st->out_buf, 0, st->out_slot_stride};
        VkWriteDescriptorSet wcur[4]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds_cur_only[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_cur, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds_cur_only[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_out0, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds_cur_only[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_dst, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, st->comp_ds_cur_only[i], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_cur, nullptr, nullptr}
        };
        dd.update_ds(dd.device, 4, wcur, 0, nullptr);
    }

    // 7. Command pool, per-image command buffers, decoupled FenceEntry pool, semaphores
    if (!alloc_swapchain_command_pool(dd, *st, dd.compute_qf, img_count)) return false;

    const uint32_t fence_pool_sz = img_count + RING_SLOTS;
    st->fence_pool.resize(fence_pool_sz);
    st->img_fence_idx.assign(img_count, -1);
    st->img_submitted_fid.assign(img_count, 0);
    st->pending_fence_idx = -1;
    for (uint32_t i = 0; i < fence_pool_sz; ++i) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (dd.create_fence(dd.device, &fci, nullptr, &st->fence_pool[i].fence) != VK_SUCCESS) return false;
    }

    st->present_sems.resize(img_count, VK_NULL_HANDLE);
    st->present_sem_dirty.assign(img_count, false);
    for (uint32_t i = 0; i < img_count; ++i) {
        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (dd.create_sem(dd.device, &smci, nullptr, &st->present_sems[i]) != VK_SUCCESS) return false;
    }

    st->sync_mode = env_flag("LINUX_AUTOSR_SYNC");
    if (env_flag("LINUX_AUTOSR_OVERLAY")) st->cfg_show_overlay.store(true, std::memory_order_relaxed);
    if (const char* sh_env = std::getenv("LINUX_AUTOSR_SHARPNESS"); sh_env && *sh_env) {
        float s = std::strtof(sh_env, nullptr);
        if (s < 0.0f) s = 0.0f;
        if (s > 1.0f) s = 1.0f;
        st->cfg_sharpness.store(s, std::memory_order_relaxed);
    }
    const char* dp = std::getenv("LINUX_AUTOSR_DUMP_FRAME");
    if (dp && *dp) st->dump_path = dp;
    st->fps_tp = std::chrono::steady_clock::now();
    st->last_surf_caps_tp = st->fps_tp;
    poll_decky_live_config(*st);
    st->prev_live_enabled = st->cfg_enabled.load(std::memory_order_relaxed);

    // 8. Allocate per-swapchain-image HOST_CACHED OSD banner buffer slices
    st->osd_slice_sig.assign(img_count, SwapchainState::OsdSig{});
    {
        st->osd_slice_stride = align_up(size_t(SwapchainState::OSD_W) * SwapchainState::OSD_H * 4, 256);
        size_t total_obytes = st->osd_slice_stride * img_count;
        VkBufferCreateInfo obci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, total_obytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (dd.create_buffer(dd.device, &obci, nullptr, &st->osd_buf) == VK_SUCCESS) {
            VkMemoryRequirements omr{};
            dd.get_buf_mem_req(dd.device, st->osd_buf, &omr);
            uint32_t omt = find_host_cached_coherent_mem_type(dd.mem_props, omr.memoryTypeBits);
            if (omt != UINT32_MAX) {
                VkMemoryAllocateInfo omai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, omr.size, omt};
                if (dd.alloc_mem(dd.device, &omai, nullptr, &st->osd_mem) == VK_SUCCESS &&
                    dd.bind_buf_mem(dd.device, st->osd_buf, st->osd_mem, 0) == VK_SUCCESS) {
                    if (dd.map_mem(dd.device, st->osd_mem, 0, total_obytes, 0, &st->osd_map) == VK_SUCCESS && st->osd_map) {
                        for (uint32_t i = 0; i < img_count; ++i) render_osd_banner_slice(*st, i);
                    }
                }
            }
        }
    }

    if (!st->sync_mode) {
        start_async_npu_worker(st);
    }
    start_housekeeping_thread(st);
    st->upscaling_active = true;
    return true;
}

static void destroy_upscaling_resources(const DeviceData& dd, std::shared_ptr<SwapchainState>& st) {
    if (st->hk_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(st->hk_mtx);
            st->hk_stop = true;
        }
        st->hk_cv.notify_all();
        st->hk_thread.join();
    }
    stop_swapchain_daemon_connection(st);
    if (dd.device_wait_idle) dd.device_wait_idle(dd.device);

    for (auto s : st->present_sems) if (s) dd.destroy_sem(dd.device, s, nullptr);
    for (auto& fe : st->fence_pool) if (fe.fence) dd.destroy_fence(dd.device, fe.fence, nullptr);
    if (st->cmd_pool) dd.destroy_cmd_pool(dd.device, st->cmd_pool, nullptr);
    if (st->dpool) dd.destroy_dpool(dd.device, st->dpool, nullptr);
    if (st->pre_pipe) dd.destroy_pipe(dd.device, st->pre_pipe, nullptr);
    if (st->comp_pipe) dd.destroy_pipe(dd.device, st->comp_pipe, nullptr);
    if (st->pre_pl) dd.destroy_pl(dd.device, st->pre_pl, nullptr);
    if (st->comp_pl) dd.destroy_pl(dd.device, st->comp_pl, nullptr);
    if (st->pre_dsl) dd.destroy_dsl(dd.device, st->pre_dsl, nullptr);
    if (st->comp_dsl) dd.destroy_dsl(dd.device, st->comp_dsl, nullptr);
    if (st->sampler) dd.destroy_sampler(dd.device, st->sampler, nullptr);

    if (st->memfd_in_map && st->memfd_in_map != MAP_FAILED) munmap(st->memfd_in_map, st->in_total_bytes);
    if (st->memfd_out_map && st->memfd_out_map != MAP_FAILED) munmap(st->memfd_out_map, st->out_total_bytes);
    if (st->fd_in >= 0) { close(st->fd_in); st->fd_in = -1; }
    if (st->fd_out >= 0) { close(st->fd_out); st->fd_out = -1; }

    if (st->vk_in_map && st->in_mem) dd.unmap_mem(dd.device, st->in_mem);
    if (st->vk_out_map && st->out_mem) dd.unmap_mem(dd.device, st->out_mem);
    if (st->in_buf) dd.destroy_buffer(dd.device, st->in_buf, nullptr);
    if (st->out_buf) dd.destroy_buffer(dd.device, st->out_buf, nullptr);
    if (st->in_mem) dd.free_mem(dd.device, st->in_mem, nullptr);
    if (st->out_mem) dd.free_mem(dd.device, st->out_mem, nullptr);

    if (st->osd_map && st->osd_mem) dd.unmap_mem(dd.device, st->osd_mem);
    if (st->osd_buf) dd.destroy_buffer(dd.device, st->osd_buf, nullptr);
    if (st->osd_mem) dd.free_mem(dd.device, st->osd_mem, nullptr);

    for (size_t i = 0; i < st->hr_imgs.size(); ++i) {
        if (st->hr_views[i]) dd.destroy_image_view(dd.device, st->hr_views[i], nullptr);
        if (st->hr_imgs[i]) dd.destroy_image(dd.device, st->hr_imgs[i], nullptr);
        if (st->hr_mems[i]) dd.free_mem(dd.device, st->hr_mems[i], nullptr);
    }

    for (size_t i = 0; i < st->slot_lr_imgs.size(); ++i) {
        if (st->slot_lr_views[i]) dd.destroy_image_view(dd.device, st->slot_lr_views[i], nullptr);
        if (st->slot_lr_imgs[i]) dd.destroy_image(dd.device, st->slot_lr_imgs[i], nullptr);
        if (st->slot_lr_mems[i]) dd.free_mem(dd.device, st->slot_lr_mems[i], nullptr);
    }

    for (size_t i = 0; i < st->virt_imgs.size(); ++i) {
        if (st->virt_views[i]) dd.destroy_image_view(dd.device, st->virt_views[i], nullptr);
        if (st->virt_imgs[i]) dd.destroy_image(dd.device, st->virt_imgs[i], nullptr);
        if (st->virt_mems[i]) dd.free_mem(dd.device, st->virt_mems[i], nullptr);
    }
}

static void dump_image_ppm(
    const DeviceData& dd, VkQueue queue, SwapchainState& st,
    VkImage img, VkImageLayout cur_layout, uint32_t w, uint32_t h, VkFormat fmt, const std::string& out_path)
{
    size_t bytes = size_t(w) * h * 4;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (dd.create_buffer(dd.device, &bci, nullptr, &buf) != VK_SUCCESS) return;
    VkMemoryRequirements mr{};
    dd.get_buf_mem_req(dd.device, buf, &mr);
    uint32_t mt = find_host_cached_coherent_mem_type(dd.mem_props, mr.memoryTypeBits);
    if (mt == UINT32_MAX) { dd.destroy_buffer(dd.device, buf, nullptr); return; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    if (dd.alloc_mem(dd.device, &mai, nullptr, &mem) != VK_SUCCESS) { dd.destroy_buffer(dd.device, buf, nullptr); return; }
    dd.bind_buf_mem(dd.device, buf, mem, 0);

    // Allocate a dedicated temporary command buffer + fence on queue (NEVER clobber cmds_sync2[0] or call vkDeviceWaitIdle!)
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     st.cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkFence tmp_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dd.alloc_cmds(dd.device, &cbai, &cmd) != VK_SUCCESS ||
        dd.create_fence(dd.device, &fci, nullptr, &tmp_fence) != VK_SUCCESS) {
        if (cmd && dd.free_cmds) dd.free_cmds(dd.device, st.cmd_pool, 1, &cmd);
        if (tmp_fence) dd.destroy_fence(dd.device, tmp_fence, nullptr);
        dd.destroy_buffer(dd.device, buf, nullptr);
        dd.free_mem(dd.device, mem, nullptr);
        return;
    }
    if (dd.set_device_loader_data) dd.set_device_loader_data(dd.device, cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    dd.begin_cmd(cmd, &bi);

    if (cur_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
    }

    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {w, h, 1};
    dd.cmd_copy_img_to_buf(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &bic);

    if (cur_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        VkImageMemoryBarrier back{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, 0,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_layout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &back);
    }
    dd.end_cmd(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    dd.queue_submit(queue, 1, &si, tmp_fence);
    dd.wait_fences(dd.device, 1, &tmp_fence, VK_TRUE, UINT64_MAX);

    void* p = nullptr;
    if (dd.map_mem(dd.device, mem, 0, bytes, 0, &p) == VK_SUCCESS && p) {
        const uint8_t* src = static_cast<const uint8_t*>(p);
        FILE* fp = std::fopen(out_path.c_str(), "wb");
        if (fp) {
            std::fprintf(fp, "P6\n%u %u\n255\n", w, h);
            std::vector<uint8_t> rgb(size_t(w) * h * 3);
            const bool ten_bit = is_10bit_sdr_format(fmt);
            const bool bgra = is_bgra_format(fmt);
            for (size_t i = 0; i < size_t(w) * h; ++i) {
                if (ten_bit) {
                    uint32_t w32 = 0;
                    std::memcpy(&w32, src + i * 4, 4);
                    uint8_t c0 = uint8_t(((w32 & 0x3FFu) * 255u + 511u) / 1023u);
                    uint8_t g8 = uint8_t((((w32 >> 10) & 0x3FFu) * 255u + 511u) / 1023u);
                    uint8_t c2 = uint8_t((((w32 >> 20) & 0x3FFu) * 255u + 511u) / 1023u);
                    rgb[i * 3 + 0] = bgra ? c2 : c0;
                    rgb[i * 3 + 1] = g8;
                    rgb[i * 3 + 2] = bgra ? c0 : c2;
                } else {
                    rgb[i * 3 + 0] = bgra ? src[i * 4 + 2] : src[i * 4 + 0];
                    rgb[i * 3 + 1] = src[i * 4 + 1];
                    rgb[i * 3 + 2] = bgra ? src[i * 4 + 0] : src[i * 4 + 2];
                }
            }
            std::fwrite(rgb.data(), 1, rgb.size(), fp);
            std::fclose(fp);
            std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] Dumped %ux%u frame -> %s\n", w, h, out_path.c_str());
        }
        dd.unmap_mem(dd.device, mem);
    }
    dd.destroy_fence(dd.device, tmp_fence, nullptr);
    if (dd.free_cmds) dd.free_cmds(dd.device, st.cmd_pool, 1, &cmd);
    dd.destroy_buffer(dd.device, buf, nullptr);
    dd.free_mem(dd.device, mem, nullptr);
}

static void dump_bypass_sr_ppm(
    const DeviceData& dd, VkQueue queue, SwapchainState& st, uint32_t idx,
    bool show_overlay, const std::string& out_path)
{
    // Blit virt_imgs[idx] -> temporary HR image (preserving exact app_format + OSD without adding TRANSFER_SRC_BIT to real_imgs!)
    VkImage tmp_img = VK_NULL_HANDLE;
    VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = st.app_format;
    ici.extent = {HR_W, HR_H, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (dd.create_image(dd.device, &ici, nullptr, &tmp_img) != VK_SUCCESS) return;
    VkMemoryRequirements mr{};
    dd.get_image_mem_req(dd.device, tmp_img, &mr);
    uint32_t mt = find_mem_type(dd.mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    if (mt == UINT32_MAX || dd.alloc_mem(dd.device, &mai, nullptr, &tmp_mem) != VK_SUCCESS ||
        dd.bind_image_mem(dd.device, tmp_img, tmp_mem, 0) != VK_SUCCESS) {
        if (tmp_img) dd.destroy_image(dd.device, tmp_img, nullptr);
        if (tmp_mem) dd.free_mem(dd.device, tmp_mem, nullptr);
        return;
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     st.cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkFence tmp_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dd.alloc_cmds(dd.device, &cbai, &cmd) == VK_SUCCESS &&
        dd.create_fence(dd.device, &fci, nullptr, &tmp_fence) == VK_SUCCESS) {
        if (dd.set_device_loader_data) dd.set_device_loader_data(dd.device, cmd);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        dd.begin_cmd(cmd, &bi);

        VkImageMemoryBarrier pre[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st.virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             tmp_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(LR_W), int32_t(LR_H), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {int32_t(HR_W), int32_t(HR_H), 1};
        dd.cmd_blit(cmd, st.virt_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    tmp_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        if (show_overlay && st.osd_buf && dd.cmd_copy_buf_to_img) {
            VkImageMemoryBarrier osd_b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                       tmp_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &osd_b);
            VkBufferImageCopy reg{};
            reg.bufferOffset = size_t(idx) * st.osd_slice_stride;
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            // Снимок для сравнения кадров: фиксированная позиция — это дамп для
            // офлайн-сравнения, а не размещение оверлея в игре (ревью 09.12.2026).
            reg.imageOffset = {16, 16, 0};
            reg.imageExtent = {SwapchainState::OSD_W, SwapchainState::OSD_H, 1};
            dd.cmd_copy_buf_to_img(cmd, st.osd_buf, tmp_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        }

        VkImageMemoryBarrier post[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st.virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             tmp_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
        dd.end_cmd(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        dd.queue_submit(queue, 1, &si, tmp_fence);
        dd.wait_fences(dd.device, 1, &tmp_fence, VK_TRUE, UINT64_MAX);
        dd.destroy_fence(dd.device, tmp_fence, nullptr);
        if (dd.free_cmds) dd.free_cmds(dd.device, st.cmd_pool, 1, &cmd);

        dump_image_ppm(dd, queue, st, tmp_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       HR_W, HR_H, st.app_format, out_path);
    } else {
        if (cmd && dd.free_cmds) dd.free_cmds(dd.device, st.cmd_pool, 1, &cmd);
        if (tmp_fence) dd.destroy_fence(dd.device, tmp_fence, nullptr);
    }
    dd.destroy_image(dd.device, tmp_img, nullptr);
    dd.free_mem(dd.device, tmp_mem, nullptr);
}

static void dump_hr_image_ppm(const DeviceData& dd, VkQueue queue, SwapchainState& st, uint32_t idx) {
    dump_image_ppm(dd, queue, st, st.hr_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   HR_W, HR_H, st.app_format, st.dump_path);
}

// ============================================================================
// Vulkan Instance Hooks
// ============================================================================
static VkResult VKAPI_CALL hooked_CreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance)
{
    auto* layer_info = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (layer_info && (layer_info->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
                          layer_info->function != VK_LAYER_LINK_INFO)) {
        layer_info = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(layer_info->pNext));
    }
    if (!layer_info) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = layer_info->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    layer_info->u.pLayerInfo = layer_info->u.pLayerInfo->pNext;

    auto next_create = reinterpret_cast<PFN_vkCreateInstance>(next_gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstanceData id{};
    id.instance = *pInstance;
    id.next_gipa = next_gipa;
    id.destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(next_gipa(*pInstance, "vkDestroyInstance"));
    id.enum_phys = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(next_gipa(*pInstance, "vkEnumeratePhysicalDevices"));
    id.get_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));
    id.get_qf_props = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(next_gipa(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    id.enum_dev_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(next_gipa(*pInstance, "vkEnumerateDeviceExtensionProperties"));
    id.get_surf_caps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(next_gipa(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
    id.get_surf_caps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(next_gipa(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));

    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_instances[dispatch_key(*pInstance)] = id;
    }
    if (!is_excluded_non_game_process()) {
        std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] Active (720p->1080p Native Host Upscaler) on VkInstance %p\n", (void*)*pInstance);
    }
    return VK_SUCCESS;
}

static void VKAPI_CALL hooked_DestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (!instance) return;
    PFN_vkDestroyInstance fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) {
            fn = it->second.destroy_instance;
            g_instances.erase(it);
        }
    }
    if (fn) fn(instance, pAllocator);
}

static VkResult VKAPI_CALL hooked_EnumeratePhysicalDevices(
    VkInstance instance, uint32_t* pPhysicalDeviceCount, VkPhysicalDevice* pPhysicalDevices)
{
    InstanceData id{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        id = g_instances[dispatch_key(instance)];
    }
    VkResult r = id.enum_phys(instance, pPhysicalDeviceCount, pPhysicalDevices);
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && pPhysicalDevices && pPhysicalDeviceCount) {
        std::lock_guard<std::mutex> lk(g_mtx);
        for (uint32_t i = 0; i < *pPhysicalDeviceCount; ++i) {
            g_phys_to_inst[dispatch_key(pPhysicalDevices[i])] = dispatch_key(instance);
        }
    }
    return r;
}

static bool patch_surface_caps(VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* caps) {
    if (!caps) return false;
    bool supports_1080 = want_720p_virtualize() &&
                         caps->maxImageExtent.width >= HR_W &&
                         caps->maxImageExtent.height >= HR_H &&
                         ((caps->currentExtent.width == HR_W && caps->currentExtent.height == HR_H) ||
                          caps->currentExtent.width == 0xFFFFFFFFu ||
                          (is_gamescope_wsi_active() &&
                           caps->currentExtent.width == LR_W &&
                           caps->currentExtent.height == LR_H));
    if (!supports_1080) {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_surfaces.erase(surface);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_surfaces[surface] = {HR_W, HR_H};
    }
    if (caps->currentExtent.width != 0xFFFFFFFFu) {
        caps->currentExtent = {LR_W, LR_H};
    }
    if (caps->minImageExtent.width > LR_W) caps->minImageExtent.width = LR_W;
    if (caps->minImageExtent.height > LR_H) caps->minImageExtent.height = LR_H;
    return true;
}

static VkResult VKAPI_CALL hooked_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice phys, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* pCaps)
{
    InstanceData id{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_phys_to_inst.find(dispatch_key(phys));
        if (it != g_phys_to_inst.end()) id = g_instances[it->second];
        else if (!g_instances.empty()) id = g_instances.begin()->second;
    }
    VkResult r = id.get_surf_caps(phys, surface, pCaps);
    if (r == VK_SUCCESS) patch_surface_caps(surface, pCaps);
    return r;
}

static VkResult VKAPI_CALL hooked_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR* pInfo, VkSurfaceCapabilities2KHR* pCaps)
{
    InstanceData id{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_phys_to_inst.find(dispatch_key(phys));
        if (it != g_phys_to_inst.end()) id = g_instances[it->second];
        else if (!g_instances.empty()) id = g_instances.begin()->second;
    }
    VkResult r = id.get_surf_caps2(phys, pInfo, pCaps);
    if (r == VK_SUCCESS && pInfo && pCaps && patch_surface_caps(pInfo->surface, &pCaps->surfaceCapabilities)) {
#ifdef VK_EXT_surface_maintenance1
        auto* pnext = reinterpret_cast<VkBaseOutStructure*>(pCaps->pNext);
        while (pnext) {
            if (pnext->sType == VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_EXT) {
                auto* sc = reinterpret_cast<VkSurfacePresentScalingCapabilitiesEXT*>(pnext);
                if (sc->minScaledImageExtent.width > LR_W) sc->minScaledImageExtent.width = LR_W;
                if (sc->minScaledImageExtent.height > LR_H) sc->minScaledImageExtent.height = LR_H;
            }
            pnext = pnext->pNext;
        }
#endif
    }
    return r;
}

// ============================================================================
// Vulkan Device & Swapchain Hooks
// ============================================================================
static VkResult VKAPI_CALL hooked_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice)
{
    auto* layer_info = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (layer_info && (layer_info->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
                          layer_info->function != VK_LAYER_LINK_INFO)) {
        layer_info = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(layer_info->pNext));
    }
    if (!layer_info) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = layer_info->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = layer_info->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    layer_info->u.pLayerInfo = layer_info->u.pLayerInfo->pNext;

    PFN_vkSetDeviceLoaderData set_loader_data = nullptr;
    for (auto* cb_info = reinterpret_cast<const VkLayerDeviceCreateInfo*>(pCreateInfo->pNext);
         cb_info != nullptr;
         cb_info = reinterpret_cast<const VkLayerDeviceCreateInfo*>(cb_info->pNext)) {
        if (cb_info->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
            cb_info->function == VK_LOADER_DATA_CALLBACK) {
            set_loader_data = cb_info->u.pfnSetDeviceLoaderData;
            break;
        }
    }

    InstanceData id{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_phys_to_inst.find(dispatch_key(physicalDevice));
        if (it != g_phys_to_inst.end()) id = g_instances[it->second];
        else if (!g_instances.empty()) id = g_instances.begin()->second;
    }

    std::vector<const char*> exts(pCreateInfo->ppEnabledExtensionNames,
                                  pCreateInfo->ppEnabledExtensionNames + pCreateInfo->enabledExtensionCount);
    bool can_ext_mem = false, can_ext_fd = false, can_dmabuf = false, can_fmt_list = false;
    if (id.enum_dev_exts) {
        uint32_t ec = 0;
        id.enum_dev_exts(physicalDevice, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> avail(ec);
        id.enum_dev_exts(physicalDevice, nullptr, &ec, avail.data());
        for (const auto& e : avail) {
            if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME) == 0) can_ext_mem = true;
            if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) can_ext_fd = true;
            if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) can_dmabuf = true;
            if (std::strcmp(e.extensionName, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME) == 0) can_fmt_list = true;
        }
    }
    auto add_ext_if_missing = [&](const char* name) {
        for (auto* e : exts) if (std::strcmp(e, name) == 0) return;
        exts.push_back(name);
    };
    bool enable_dmabuf = (can_ext_mem && can_ext_fd && can_dmabuf);
    if (enable_dmabuf) {
        add_ext_if_missing(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
        add_ext_if_missing(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        add_ext_if_missing(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    }
    if (can_fmt_list) {
        add_ext_if_missing(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
    }

    VkDeviceCreateInfo mod_ci = *pCreateInfo;
    mod_ci.enabledExtensionCount = uint32_t(exts.size());
    mod_ci.ppEnabledExtensionNames = exts.data();

    auto next_create = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(id.instance, "vkCreateDevice"));
    if (!next_create) next_create = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(VK_NULL_HANDLE, "vkCreateDevice"));
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = next_create(physicalDevice, &mod_ci, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceData dd{};
    dd.device = *pDevice;
    dd.phys = physicalDevice;
    dd.has_dmabuf_export = enable_dmabuf;
    dd.has_image_format_list = can_fmt_list;
    dd.next_gdpa = next_gdpa;
    dd.set_device_loader_data = set_loader_data;
    if (id.get_mem_props) id.get_mem_props(physicalDevice, &dd.mem_props);

    if (id.get_qf_props) {
        uint32_t qfc = 0;
        id.get_qf_props(physicalDevice, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(qfc);
        if (qfc > 0) id.get_qf_props(physicalDevice, &qfc, qfp.data());
        dd.qf_flags.resize(qfc, 0);
        for (uint32_t i = 0; i < qfc; ++i) dd.qf_flags[i] = qfp[i].queueFlags;
    }

    // Prefer a created queue family supporting GRAPHICS | COMPUTE, else COMPUTE, else first created family
    if (pCreateInfo->queueCreateInfoCount > 0) {
        dd.compute_qf = pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex;
        bool found_gc = false;
        bool found_c = false;
        for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
            uint32_t qfi = pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex;
            VkQueueFlags fl = (qfi < dd.qf_flags.size()) ? dd.qf_flags[qfi] : 0;
            if ((fl & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                dd.compute_qf = qfi;
                found_gc = true;
                break;
            }
            if (!found_c && (fl & VK_QUEUE_COMPUTE_BIT)) {
                dd.compute_qf = qfi;
                found_c = true;
            }
        }
        (void)found_gc;
    }

#define LOAD_DEV(field, name) dd.field = reinterpret_cast<decltype(dd.field)>(next_gdpa(*pDevice, name))
    LOAD_DEV(destroy_device, "vkDestroyDevice");
    LOAD_DEV(device_wait_idle, "vkDeviceWaitIdle");
    LOAD_DEV(get_device_queue, "vkGetDeviceQueue");
    LOAD_DEV(get_device_queue2, "vkGetDeviceQueue2");
    LOAD_DEV(create_swapchain, "vkCreateSwapchainKHR");
    LOAD_DEV(destroy_swapchain, "vkDestroySwapchainKHR");
    LOAD_DEV(get_swapchain_images, "vkGetSwapchainImagesKHR");
    LOAD_DEV(queue_present, "vkQueuePresentKHR");
    LOAD_DEV(create_image, "vkCreateImage");
    LOAD_DEV(destroy_image, "vkDestroyImage");
    LOAD_DEV(get_image_mem_req, "vkGetImageMemoryRequirements");
    LOAD_DEV(bind_image_mem, "vkBindImageMemory");
    LOAD_DEV(create_image_view, "vkCreateImageView");
    LOAD_DEV(destroy_image_view, "vkDestroyImageView");
    LOAD_DEV(create_buffer, "vkCreateBuffer");
    LOAD_DEV(destroy_buffer, "vkDestroyBuffer");
    LOAD_DEV(get_buf_mem_req, "vkGetBufferMemoryRequirements");
    LOAD_DEV(bind_buf_mem, "vkBindBufferMemory");
    LOAD_DEV(alloc_mem, "vkAllocateMemory");
    LOAD_DEV(free_mem, "vkFreeMemory");
    LOAD_DEV(map_mem, "vkMapMemory");
    LOAD_DEV(unmap_mem, "vkUnmapMemory");
    LOAD_DEV(get_mem_fd, "vkGetMemoryFdKHR");
    LOAD_DEV(create_sampler, "vkCreateSampler");
    LOAD_DEV(destroy_sampler, "vkDestroySampler");
    LOAD_DEV(create_shader_mod, "vkCreateShaderModule");
    LOAD_DEV(destroy_shader_mod, "vkDestroyShaderModule");
    LOAD_DEV(create_dsl, "vkCreateDescriptorSetLayout");
    LOAD_DEV(destroy_dsl, "vkDestroyDescriptorSetLayout");
    LOAD_DEV(create_pl, "vkCreatePipelineLayout");
    LOAD_DEV(destroy_pl, "vkDestroyPipelineLayout");
    LOAD_DEV(create_comp_pipes, "vkCreateComputePipelines");
    LOAD_DEV(destroy_pipe, "vkDestroyPipeline");
    LOAD_DEV(create_dpool, "vkCreateDescriptorPool");
    LOAD_DEV(destroy_dpool, "vkDestroyDescriptorPool");
    LOAD_DEV(alloc_ds, "vkAllocateDescriptorSets");
    LOAD_DEV(update_ds, "vkUpdateDescriptorSets");
    LOAD_DEV(create_cmd_pool, "vkCreateCommandPool");
    LOAD_DEV(destroy_cmd_pool, "vkDestroyCommandPool");
    LOAD_DEV(alloc_cmds, "vkAllocateCommandBuffers");
    LOAD_DEV(free_cmds, "vkFreeCommandBuffers");
    LOAD_DEV(begin_cmd, "vkBeginCommandBuffer");
    LOAD_DEV(end_cmd, "vkEndCommandBuffer");
    LOAD_DEV(reset_cmd, "vkResetCommandBuffer");
    LOAD_DEV(cmd_barrier, "vkCmdPipelineBarrier");
    LOAD_DEV(cmd_bind_pipe, "vkCmdBindPipeline");
    LOAD_DEV(cmd_bind_ds, "vkCmdBindDescriptorSets");
    LOAD_DEV(cmd_push_consts, "vkCmdPushConstants");
    LOAD_DEV(cmd_dispatch, "vkCmdDispatch");
    LOAD_DEV(cmd_blit, "vkCmdBlitImage");
    LOAD_DEV(cmd_copy_img, "vkCmdCopyImage");
    LOAD_DEV(cmd_copy_img_to_buf, "vkCmdCopyImageToBuffer");
    LOAD_DEV(cmd_copy_buf_to_img, "vkCmdCopyBufferToImage");
    LOAD_DEV(create_sem, "vkCreateSemaphore");
    LOAD_DEV(destroy_sem, "vkDestroySemaphore");
    LOAD_DEV(create_fence, "vkCreateFence");
    LOAD_DEV(destroy_fence, "vkDestroyFence");
    LOAD_DEV(wait_fences, "vkWaitForFences");
    LOAD_DEV(reset_fences, "vkResetFences");
    LOAD_DEV(get_fence_status, "vkGetFenceStatus");
    LOAD_DEV(queue_submit, "vkQueueSubmit");
#undef LOAD_DEV

    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_devices[dispatch_key(*pDevice)] = dd;
    }
    return VK_SUCCESS;
}

static void VKAPI_CALL hooked_DestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (!device) return;
    DeviceData dd{};
    bool has_dd = false;
    std::vector<std::shared_ptr<SwapchainState>> orphaned_swaps;
    void* dk = dispatch_key(device);
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_devices.find(dk);
        if (it != g_devices.end()) {
            dd = it->second;
            has_dd = true;
            g_devices.erase(it);
        }
        for (auto sit = g_swapchains.begin(); sit != g_swapchains.end(); ) {
            if (sit->second && sit->second->device == device) {
                orphaned_swaps.push_back(sit->second);
                sit = g_swapchains.erase(sit);
            } else {
                ++sit;
            }
        }
        for (auto qit = g_queues.begin(); qit != g_queues.end(); ) {
            if (qit->second.dev_key == dk) qit = g_queues.erase(qit);
            else ++qit;
        }
    }
    if (has_dd) {
        for (auto& st : orphaned_swaps) {
            if (st->upscaling_active) {
                destroy_upscaling_resources(dd, st);
                st->upscaling_active = false;
            }
        }
        if (dd.destroy_device) dd.destroy_device(device, pAllocator);
    }
}

static void VKAPI_CALL hooked_GetDeviceQueue(VkDevice device, uint32_t qf, uint32_t qi, VkQueue* pQueue) {
    DeviceData dd{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_devices[dispatch_key(device)];
    }
    dd.get_device_queue(device, qf, qi, pQueue);
    if (pQueue && *pQueue) {
        VkQueueFlags fl = (qf < dd.qf_flags.size()) ? dd.qf_flags[qf] : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
        std::lock_guard<std::mutex> lk(g_mtx);
        g_queues[dispatch_key(*pQueue)] = QueueInfo{dispatch_key(device), qf, fl};
    }
}

static void VKAPI_CALL hooked_GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pInfo, VkQueue* pQueue) {
    DeviceData dd{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_devices[dispatch_key(device)];
    }
    dd.get_device_queue2(device, pInfo, pQueue);
    if (pQueue && *pQueue && pInfo) {
        uint32_t qf = pInfo->queueFamilyIndex;
        VkQueueFlags fl = (qf < dd.qf_flags.size()) ? dd.qf_flags[qf] : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
        std::lock_guard<std::mutex> lk(g_mtx);
        g_queues[dispatch_key(*pQueue)] = QueueInfo{dispatch_key(device), qf, fl};
    }
}

static VkResult VKAPI_CALL hooked_CreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain)
{
    DeviceData dd{};
    bool surface_is_1080 = false;
    std::shared_ptr<SwapchainState> old_st;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_devices[dispatch_key(device)];
        auto sit = g_surfaces.find(pCreateInfo->surface);
        if (sit != g_surfaces.end() && sit->second.width == HR_W && sit->second.height == HR_H) {
            surface_is_1080 = true;
        }
        if (pCreateInfo->oldSwapchain != VK_NULL_HANDLE) {
            auto oit = g_swapchains.find(pCreateInfo->oldSwapchain);
            if (oit != g_swapchains.end()) old_st = oit->second;
        }
    }
    if (env_flag("LINUX_AUTOSR_FORCE_1080P")) surface_is_1080 = true;

    // Under Gamescope WSI (ENABLE_GAMESCOPE_WSI=1), a Proton/Wine 1280x720 window (fullscreen or windowed)
    // backs the X11 window with a Wayland surface (maxImageExtent >= 1920x1080) while reporting currentExtent=1280x720.
    // Query raw surface capabilities once so we both enable 1080p creation and detect the 720p window override!
    VkSurfaceCapabilitiesKHR gs_raw_caps{};
    bool has_gs_raw_caps = false;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR surf_caps_fn = nullptr;
    if (want_720p_virtualize() &&
        pCreateInfo->imageExtent.width == LR_W && pCreateInfo->imageExtent.height == LR_H &&
        is_gamescope_wsi_active()) {
        InstanceData id{};
        {
            std::lock_guard<std::mutex> lk(g_mtx);
            auto it = g_phys_to_inst.find(dispatch_key(dd.phys));
            if (it != g_phys_to_inst.end()) id = g_instances[it->second];
            else if (!g_instances.empty()) id = g_instances.begin()->second;
        }
        surf_caps_fn = id.get_surf_caps;
        if (surf_caps_fn && surf_caps_fn(dd.phys, pCreateInfo->surface, &gs_raw_caps) == VK_SUCCESS) {
            has_gs_raw_caps = true;
            if (gs_raw_caps.maxImageExtent.width >= HR_W && gs_raw_caps.maxImageExtent.height >= HR_H) {
                surface_is_1080 = true;
                std::lock_guard<std::mutex> lk(g_mtx);
                g_surfaces[pCreateInfo->surface] = {HR_W, HR_H};
            }
        }
    }

    // Proactively detach oldSwapchain's worker/socket BEFORE connecting newSwapchain (prevents recreation deadlock!)
    if (old_st) {
        stop_swapchain_daemon_connection(old_st);
    }

    bool should_upscale = want_720p_virtualize() &&
                          pCreateInfo->imageExtent.width == LR_W &&
                          pCreateInfo->imageExtent.height == LR_H &&
                          surface_is_1080 &&
                          is_supported_sdr_format(pCreateInfo->imageFormat) &&
                          pCreateInfo->imageColorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;

    VkSwapchainCreateInfoKHR real_ci = *pCreateInfo;
    if (should_upscale) {
        real_ci.imageExtent = {HR_W, HR_H};
        real_ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

    VkResult res = dd.create_swapchain(device, &real_ci, pAllocator, pSwapchain);
    if (res != VK_SUCCESS && should_upscale) {
        should_upscale = false;
        res = dd.create_swapchain(device, pCreateInfo, pAllocator, pSwapchain);
    }
    if (res != VK_SUCCESS) return res;

    auto st = std::make_shared<SwapchainState>();
    st->device = device;
    st->dd = dd;
    st->swapchain = *pSwapchain;
    st->surface = pCreateInfo->surface;
    st->get_surf_caps = surf_caps_fn;
    st->gamescope_720p_override = (should_upscale && has_gs_raw_caps &&
                                   gs_raw_caps.currentExtent.width == LR_W &&
                                   gs_raw_caps.currentExtent.height == LR_H);
    detect_current_app_identity(st->app_id, st->exe_name);
    st->app_extent = pCreateInfo->imageExtent;
    st->real_extent = should_upscale ? VkExtent2D{HR_W, HR_H} : pCreateInfo->imageExtent;
    st->app_format = pCreateInfo->imageFormat;
    st->start_tp = std::chrono::steady_clock::now();
    if (const char* ftp = std::getenv("LINUX_AUTOSR_FRAME_TRACE_PATH"); ftp && *ftp) {
        st->frame_trace_path = ftp;
        st->frame_trace.reserve(4096);
    }

    if (should_upscale) {
        if (!init_upscaling_resources(dd, st, pCreateInfo)) {
            destroy_upscaling_resources(dd, st);
            st->upscaling_active = false;
            st->gamescope_720p_override = false;
            // CRITICAL: destroy the 1920x1080 swapchain and recreate at original 1280x720 so app gets matching images!
            if (dd.destroy_swapchain) dd.destroy_swapchain(device, *pSwapchain, pAllocator);
            VkSwapchainCreateInfoKHR fb_ci = *pCreateInfo;
            fb_ci.oldSwapchain = VK_NULL_HANDLE;
            res = dd.create_swapchain(device, &fb_ci, pAllocator, pSwapchain);
            if (res != VK_SUCCESS) return res;
            st->swapchain = *pSwapchain;
            st->real_extent = pCreateInfo->imageExtent;
            std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] WARN: Upscaler init failed; recreated native 1280x720 pass-through\n");
        } else {
            clear_last_warning();
            std::fprintf(stderr,
                "[VK_LAYER_LINUX_autosr] ACTIVE 1280x720 -> 1920x1080 | fmt=%d | mem=%s | NPU_daemon=%s | mode=%s\n",
                int(pCreateInfo->imageFormat),
                st->dmabuf_zero_copy ? "DMA-BUF_ZERO_COPY" : "MEMFD_FALLBACK",
                st->daemon_online.load() ? "ONLINE_XDNA2" : "OFFLINE_CATMULLROM_ONLY",
                st->sync_mode ? "SYNC_0DELAY" : "ASYNC_5SLOT_COHERENT");
        }
    } else {
        if (want_720p_virtualize() &&
            pCreateInfo->imageExtent.width == LR_W &&
            pCreateInfo->imageExtent.height == LR_H &&
            !surface_is_1080) {
            const char* gwd = std::getenv("GAMESCOPE_WAYLAND_DISPLAY");
            if (gwd && *gwd && !is_gamescope_wsi_active()) {
                std::fprintf(stderr,
                    "[VK_LAYER_LINUX_autosr] WARN: 1280x720 swapchain skipped because ENABLE_GAMESCOPE_WSI=0 (e.g. ~/.lsfg)\n");
                write_last_warning(
                    "Gamescope WSI отключён (ENABLE_GAMESCOPE_WSI=0, напр. ~/.lsfg): 720p не станет 1080p. Снимите ограничение кнопкой и перезапустите игру.");
            }
        }
        std::fprintf(stderr, "[VK_LAYER_LINUX_autosr] Pass-through swapchain %ux%u fmt=%d cs=%d\n",
                     pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
                     int(pCreateInfo->imageFormat), int(pCreateInfo->imageColorSpace));
    }

    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_swapchains[*pSwapchain] = st;
    }
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL hooked_GetSwapchainImagesKHR(
    VkDevice device, VkSwapchainKHR swapchain, uint32_t* pCount, VkImage* pImages)
{
    DeviceData dd{};
    std::shared_ptr<SwapchainState> st;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_devices[dispatch_key(device)];
        auto it = g_swapchains.find(swapchain);
        if (it != g_swapchains.end()) st = it->second;
    }
    if (st && st->upscaling_active) {
        uint32_t n = uint32_t(st->virt_imgs.size());
        if (!pImages) {
            *pCount = n;
            return VK_SUCCESS;
        }
        uint32_t copy_n = std::min(n, *pCount);
        for (uint32_t i = 0; i < copy_n; ++i) pImages[i] = st->virt_imgs[i];
        *pCount = copy_n;
        return (copy_n < n) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return dd.get_swapchain_images(device, swapchain, pCount, pImages);
}

static void VKAPI_CALL hooked_DestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator)
{
    DeviceData dd{};
    std::shared_ptr<SwapchainState> st;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_devices[dispatch_key(device)];
        auto it = g_swapchains.find(swapchain);
        if (it != g_swapchains.end()) {
            st = it->second;
            g_swapchains.erase(it);
        }
    }
    if (st) {
        if (!st->frame_trace_path.empty() && !st->frame_trace.empty()) {
            std::string tmp_trace = st->frame_trace_path + ".tmp." + std::to_string(getpid());
            if (FILE* tfp = std::fopen(tmp_trace.c_str(), "wb")) {
                std::fprintf(tfp, "fid,dt_ms,motion_gate_mode,reused_slot,skipped_pre\n");
                for (const auto& e : st->frame_trace) {
                    std::fprintf(tfp, "%llu,%.4f,%u,%u,%u\n",
                                 (unsigned long long)e.fid, e.dt_ms, e.motion_gate_mode,
                                 unsigned(e.reused_slot), unsigned(e.skipped_pre));
                }
                std::fclose(tfp);
                std::rename(tmp_trace.c_str(), st->frame_trace_path.c_str());
            }
        }
        if (st->upscaling_active) {
            destroy_upscaling_resources(dd, st);
            write_telemetry_json_atomic(*st, false);
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - st->start_tp).count();
        uint64_t fc = st->frame_count.load(std::memory_order_relaxed);
        uint64_t nc = st->npu_frames_done.load(std::memory_order_relaxed);
        std::fprintf(stderr,
            "[VK_LAYER_LINUX_autosr] Destroyed swapchain %ux%u->%ux%u | frames=%llu (%.1f FPS) | NPU_frames=%llu\n",
            st->app_extent.width, st->app_extent.height, st->real_extent.width, st->real_extent.height,
            (unsigned long long)fc, sec > 0.0 ? double(fc) / sec : 0.0,
            (unsigned long long)nc);
    }
    if (dd.destroy_swapchain) dd.destroy_swapchain(device, swapchain, pAllocator);
}

static VkResult VKAPI_CALL hooked_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    std::shared_ptr<SwapchainState> st;
    QueueInfo qi{};
    bool has_qi = false;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto qit = g_queues.find(dispatch_key(queue));
        if (qit != g_queues.end()) {
            qi = qit->second;
            has_qi = true;
        }
        if (pPresentInfo && pPresentInfo->swapchainCount > 0) {
            auto it = g_swapchains.find(pPresentInfo->pSwapchains[0]);
            if (it != g_swapchains.end()) st = it->second;
        }
    }
    if (!st || !st->upscaling_active || pPresentInfo->swapchainCount != 1) {
        if (st) {
            st->frame_count.fetch_add(1, std::memory_order_relaxed);
            return st->dd.queue_present(queue, pPresentInfo);
        }
        DeviceData fallback_dd{};
        {
            std::lock_guard<std::mutex> lk(g_mtx);
            if (has_qi && g_devices.count(qi.dev_key)) fallback_dd = g_devices[qi.dev_key];
            else if (!g_devices.empty()) fallback_dd = g_devices.begin()->second;
        }
        return fallback_dd.queue_present(queue, pPresentInfo);
    }

    const DeviceData& dd = st->dd;
    const uint32_t present_qf = has_qi ? qi.qf : dd.compute_qf;
    const VkQueueFlags present_qflags = has_qi ? qi.flags : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
    if (present_qf != st->cmd_pool_qf) {
        if (dd.device_wait_idle) dd.device_wait_idle(dd.device);
        {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            if (st->pending_slot >= 0) {
                st->slot_state[st->pending_slot] = SwapchainState::SLOT_RETIRING;
                st->pending_slot = -1;
            }
            if (st->pending_fence_idx >= 0) {
                st->fence_pool[st->pending_fence_idx].pending_owns = false;
                st->pending_fence_idx = -1;
            }
            for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                if (st->slot_state[s] == SwapchainState::SLOT_READY) {
                    st->slot_state[s] = SwapchainState::SLOT_RETIRING;
                }
            }
            for (size_t j = 0; j < st->img_fence_idx.size(); ++j) {
                int fidx = st->img_fence_idx[j];
                if (fidx >= 0) {
                    st->fence_pool[fidx].signaled = true;
                    st->fence_pool[fidx].present_owns = false;
                    st->img_fence_idx[j] = -1;
                }
            }
            st->has_npu_output.store(false, std::memory_order_release);
        }
        st->slot_lr_init_done = false;
        alloc_swapchain_command_pool(dd, *st, present_qf, uint32_t(st->real_imgs.size()));
    }

    const uint32_t idx = pPresentInfo->pImageIndices[0];
    const uint64_t fid = st->frame_count.fetch_add(1, std::memory_order_relaxed) + 1ULL; // 1-based uint64_t fid!
    const uint32_t s_pre = uint32_t((fid - 1ULL) % RING_SLOTS);

    // Snapshot atomic live config from background housekeeping thread (ZERO Present-thread disk I/O!)
    const bool live_enabled = st->cfg_enabled.load(std::memory_order_relaxed);
    const float live_res_gain = st->cfg_res_gain.load(std::memory_order_relaxed);
    const float live_sharpness = st->cfg_sharpness.load(std::memory_order_relaxed);
    const uint32_t pacing_mode = st->cfg_pacing_mode.load(std::memory_order_relaxed);
    const bool show_overlay = st->cfg_show_overlay.load(std::memory_order_relaxed);
    const uint32_t capture_id = st->cfg_capture_id.load(std::memory_order_relaxed);
    const uint32_t npu_duty_mode = st->cfg_npu_duty_mode.load(std::memory_order_relaxed);
    const uint32_t swizzle_bgra = is_bgra_format(st->app_format) ? 1u : 0u;

    // Handle live_enabled 1 <-> 0 transitions: retire pending & READY slots so re-enable never flashes a stale ghost frame!
    if (live_enabled != st->prev_live_enabled) {
        st->prev_live_enabled = live_enabled;
        st->over_fps_active.store(false, std::memory_order_relaxed);
        st->over_timing = false;
        st->under_timing = false;
        {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            if (st->pending_slot >= 0) {
                st->slot_state[st->pending_slot] = SwapchainState::SLOT_RETIRING;
                st->pending_slot = -1;
            }
            if (st->pending_fence_idx >= 0) {
                st->fence_pool[st->pending_fence_idx].pending_owns = false;
                st->pending_fence_idx = -1;
            }
            for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                if (st->slot_state[s] == SwapchainState::SLOT_READY) {
                    st->slot_state[s] = SwapchainState::SLOT_RETIRING;
                }
            }
            st->has_npu_output.store(false, std::memory_order_release);
        }
        if (live_enabled) st->worker_cv.notify_one();
    }

    // Update rolling FPS, ring-buffer frame-time sample (no sort on Present thread!), and auto hysteresis
    st->fps_frames++;
    auto now_tp = std::chrono::steady_clock::now();
    float cur_dt_ms = 0.0f;
    if (st->has_prev_present) {
        cur_dt_ms = std::chrono::duration<float, std::milli>(now_tp - st->prev_present_tp).count();
        record_frame_pacing_sample(*st, cur_dt_ms);
    }
    st->prev_present_tp = now_tp;
    st->has_prev_present = true;
    double fps_dt = std::chrono::duration<double>(now_tp - st->fps_tp).count();
    if (fps_dt >= 0.25) {
        float cur_fps = float(double(st->fps_frames) / fps_dt);
        st->recent_fps.store(cur_fps, std::memory_order_relaxed);
        st->fps_frames = 0;
        st->fps_tp = now_tp;

        // Sustained 1.5s / 2.0s wall-clock hysteresis for auto pacing mode
        float npu_ms = st->last_npu_ms.load(std::memory_order_relaxed);
        if (st->has_npu_output.load(std::memory_order_relaxed) && npu_ms > 0.5f) {
            float npu_fps = 1000.0f / npu_ms;
            if (!st->over_fps_active.load(std::memory_order_relaxed)) {
                if (cur_fps > npu_fps * 1.08f) {
                    if (!st->over_timing) { st->over_since_tp = now_tp; st->over_timing = true; }
                    else if (std::chrono::duration<double>(now_tp - st->over_since_tp).count() >= 1.5) {
                        st->over_fps_active.store(true, std::memory_order_relaxed);
                        st->over_timing = false;
                        st->under_timing = false;
                    }
                } else {
                    st->over_timing = false;
                }
            } else {
                if (cur_fps < npu_fps * 0.92f) {
                    if (!st->under_timing) { st->under_since_tp = now_tp; st->under_timing = true; }
                    else if (std::chrono::duration<double>(now_tp - st->under_since_tp).count() >= 2.0) {
                        st->over_fps_active.store(false, std::memory_order_relaxed);
                        st->under_timing = false;
                        st->over_timing = false;
                    }
                } else {
                    st->under_timing = false;
                }
            }
        }
    }
    if (fid == 1ULL) {
        {
            std::lock_guard<std::mutex> lk(st->hk_mtx);
            st->hk_flush_req = true;
        }
        st->hk_cv.notify_one();
    }

    auto recreate_present_sem_if_dirty = [&](uint32_t j) {
        if (!st->present_sem_dirty[j]) return;
        if (st->present_sems[j]) dd.destroy_sem(dd.device, st->present_sems[j], nullptr);
        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        dd.create_sem(dd.device, &smci, nullptr, &st->present_sems[j]);
        st->present_sem_dirty[j] = false;
    };

    // 1. Retire idx's previous FenceEntry & non-blocking poll all other active image fences -> compute exact min_inflight_fid!
    struct PollItem {
        uint32_t j;
        int fidx;
        VkFence f;
        bool sig;
    };
    PollItem poll_stack[16]{};
    uint32_t poll_cnt = 0;
    int idx_fidx = st->img_fence_idx[idx];
    VkFence idx_fence = VK_NULL_HANDLE;
    bool idx_already_sig = false;

    bool has_any_inflight = (idx_fidx >= 0);
    if (!has_any_inflight) {
        for (size_t j = 0; j < st->img_fence_idx.size(); ++j) {
            if (st->img_fence_idx[j] >= 0) {
                has_any_inflight = true;
                break;
            }
        }
    }

    if (has_any_inflight) {
        {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            if (idx_fidx >= 0) {
                idx_already_sig = st->fence_pool[idx_fidx].signaled;
                idx_fence = st->fence_pool[idx_fidx].fence;
            }
            if (dd.get_fence_status) {
                for (size_t j = 0; j < st->img_fence_idx.size() && poll_cnt < 16u; ++j) {
                    if (uint32_t(j) == idx) continue;
                    int fidx = st->img_fence_idx[j];
                    if (fidx >= 0) {
                        auto& fe = st->fence_pool[fidx];
                        poll_stack[poll_cnt++] = {uint32_t(j), fidx, fe.fence, fe.signaled};
                    }
                }
            }
        }

        if (idx_fidx >= 0 && !idx_already_sig && idx_fence != VK_NULL_HANDLE) {
            dd.wait_fences(dd.device, 1, &idx_fence, VK_TRUE, UINT64_MAX);
        }
        for (uint32_t k = 0; k < poll_cnt; ++k) {
            if (!poll_stack[k].sig && dd.get_fence_status(dd.device, poll_stack[k].f) == VK_SUCCESS) {
                poll_stack[k].sig = true;
            }
        }

        bool need_retire_lock = (idx_fidx >= 0);
        if (!need_retire_lock) {
            for (uint32_t k = 0; k < poll_cnt; ++k) {
                if (poll_stack[k].sig) {
                    need_retire_lock = true;
                    break;
                }
            }
        }
        if (need_retire_lock) {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            if (idx_fidx >= 0) {
                st->fence_pool[idx_fidx].signaled = true;
                st->fence_pool[idx_fidx].present_owns = false;
                st->img_fence_idx[idx] = -1;
            }
            for (uint32_t k = 0; k < poll_cnt; ++k) {
                if (poll_stack[k].sig) {
                    st->fence_pool[poll_stack[k].fidx].signaled = true;
                    st->fence_pool[poll_stack[k].fidx].present_owns = false;
                    st->img_fence_idx[poll_stack[k].j] = -1;
                }
            }
        }
        if (idx_fidx >= 0) recreate_present_sem_if_dirty(idx);
        for (uint32_t k = 0; k < poll_cnt; ++k) {
            if (poll_stack[k].sig) recreate_present_sem_if_dirty(poll_stack[k].j);
        }
    }

    uint64_t min_inflight_fid = UINT64_MAX;
    for (size_t j = 0; j < st->img_fence_idx.size(); ++j) {
        if (st->img_fence_idx[j] >= 0 && st->img_submitted_fid[j] < min_inflight_fid) {
            min_inflight_fid = st->img_submitted_fid[j];
        }
    }

    // Safe to update slice[idx] of osd_buf NOW because idx's previous FenceEntry has strictly retired!
    if (show_overlay) {
        render_osd_banner_slice(*st, idx);
    }

    auto record_osd_copy = [&](VkCommandBuffer c) {
        if (!show_overlay || !st->osd_buf || !dd.cmd_copy_buf_to_img) return;
        VkImageMemoryBarrier osd_b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                   st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        dd.cmd_barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &osd_b);
        VkBufferImageCopy region{};
        region.bufferOffset = size_t(idx) * st->osd_slice_stride;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        // Смещения из настроек размещения оверлея (live cfg overlay_x/overlay_y);
        // кламп по real_extent, чтобы баннер не уходил за кадр (09.12.2026).
        int32_t ox = st->cfg_overlay_x.load(std::memory_order_relaxed);
        int32_t oy = st->cfg_overlay_y.load(std::memory_order_relaxed);
        const int32_t max_ox = std::max<int32_t>(0, int32_t(st->real_extent.width) - int32_t(SwapchainState::OSD_W));
        const int32_t max_oy = std::max<int32_t>(0, int32_t(st->real_extent.height) - int32_t(SwapchainState::OSD_H));
        region.imageOffset = {
            std::clamp<int32_t>(ox, 0, max_ox),
            std::clamp<int32_t>(oy, 0, max_oy),
            0,
        };
        region.imageExtent = {SwapchainState::OSD_W, SwapchainState::OSD_H, 1};
        dd.cmd_copy_buf_to_img(c, st->osd_buf, st->real_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    };

    auto acquire_fence_locked = [&](uint64_t target_fid) -> int {
        for (size_t k = 0; k < st->fence_pool.size(); ++k) {
            auto& fe = st->fence_pool[k];
            if (!fe.present_owns && !fe.pending_owns && !fe.worker_owns) {
                fe.present_owns = true;
                fe.signaled = false;
                fe.fid = target_fid;
                return int(k);
            }
        }
        return -1;
    };

    // Single combined lock for ack snapshot + online status + slot state + FenceEntry acquisition!
    HandshakeAck ack_snap{};
    bool is_online = false;
    int s_write = -1;
    uint32_t s_comp = 0;
    bool use_cur_only_ds = false;
    float gain = 0.0f;
    uint32_t eff_motion_gate = 1u;
    bool cur_reused_slot = false;
    bool cur_skipped_pre = false;
    int fidx = -1;
    const float live_mult = live_enabled ? live_res_gain : 0.0f;

    // Duty-политика доли кадров NPU (cfg npu_duty_mode): на кадрах fid % P == 0 джоба воркеру
    // НЕ отправляется — кадр идёт ПОЛНЫМ БАЙПАСОМ: слой не вмешивается в конвейер, presented-кадр =
    // оригинальный кадр игры (переиспользуется байпас-путь !live_enabled, см. рендер-развилку ниже).
    // ГЕЙТ по pacing-режиму (требование пользователя 10.12.2026): duty-пропуск действует ТОЛЬКО в
    // автоматическом режиме выравнивания (pacing_mode=0, auto); в coherent_1f/zero_lag принудительно
    // 100% (duty_period=0) — требование темпоральной стабильности.
    // Решение вычисляется ОДИН раз до захвата worker_mtx и используется консистентно внутри замка.
    // При коде 0 ("100") либо любом не-auto pacing-режиме duty_period=0 -> policy_skip всегда
    // false — новые ветки недостижимы, поведение побитово идентично прежнему.
    const uint64_t duty_period = (pacing_mode != 0u) ? NPU_DUTY_PERIOD_100
                            : (npu_duty_mode == 1u) ? NPU_DUTY_PERIOD_66
                            : (npu_duty_mode == 2u) ? NPU_DUTY_PERIOD_50
                                                    : NPU_DUTY_PERIOD_100;
    const bool policy_skip = (duty_period > 0u) && (fid % duty_period == 0u);

    {
        std::lock_guard<std::mutex> lk(st->worker_mtx);
        ack_snap = st->ack;
        is_online = st->daemon_online.load(std::memory_order_acquire);
        fidx = acquire_fence_locked(fid);

        if (live_enabled && !st->sync_mode) {
            for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                if (st->slot_state[s] == SwapchainState::SLOT_RETIRING) {
                    if (st->slot_used_until_fid[s] < min_inflight_fid) {
                        st->slot_state[s] = SwapchainState::SLOT_FREE;
                    }
                }
            }
            if (policy_skip) {
                // Duty-политика: джоба на этот кадр не отправляется и слой ВООБЩЕ не вмешивается
                // в конвейер — кадр идёт полным байпасом (рендер-развилка ниже: !live_enabled ||
                // policy_skip; presented-кадр = оригинальный кадр игры). В скан свободных слотов
                // НЕ входим (s_write остаётся -1) и в skipped_pre_frames НЕ считаем (там
                // collision-кейсы: джоба-кадр без свободного слота). Блок has_ready/READY-слота/
                // reused/motion-gate ниже пропускается ЦЕЛИКОМ: на skip-кадрах эти счётчики не
                // растут вовсе (блендинг устаревшего residual исключён — старый комментарий про
                // «закономерный рост reused_slot/motion_gated ~25-50%» утратил силу, 10.12.2026).
                st->policy_skipped_frames.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (is_online && st->pending_slot < 0) {
                    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                        if (st->slot_state[s] == SwapchainState::SLOT_FREE &&
                            int(s) != st->npu_busy_slot &&
                            int(s) != st->pending_slot) {
                            s_write = int(s);
                            st->slot_state[s] = SwapchainState::SLOT_GPU_PRE;
                            st->slot_src_fid[s] = fid;
                            st->slot_used_until_fid[s] = std::max(st->slot_used_until_fid[s], fid);
                            break;
                        }
                    }
                }
                if (is_online && s_write < 0) {
                    st->skipped_pre_frames.fetch_add(1, std::memory_order_relaxed);
                    cur_skipped_pre = true;
                }

                const bool has_ready = is_online && st->has_npu_output.load(std::memory_order_acquire);
                if (has_ready) {
                    s_comp = st->ready_slot.load(std::memory_order_acquire);
                    st->slot_used_until_fid[s_comp] = std::max(st->slot_used_until_fid[s_comp], fid);
                    const uint64_t npu_seq = st->ready_npu_seq.load(std::memory_order_acquire);
                    const bool is_fresh_slot = (npu_seq != st->last_presented_npu_seq);
                    const bool is_lockstep = (st->ready_npu_fid + 1ULL >= fid);
                    st->last_presented_npu_seq = npu_seq;
                    if (!is_fresh_slot) {
                        st->reused_slot_frames.fetch_add(1, std::memory_order_relaxed);
                        cur_reused_slot = true;
                    }
                    if (pacing_mode == 2u) {
                        eff_motion_gate = 1u;
                    } else if (pacing_mode == 1u) {
                        eff_motion_gate = is_fresh_slot ? 0u : 1u;
                    } else {
                        eff_motion_gate = (is_fresh_slot && is_lockstep && !st->over_fps_active.load(std::memory_order_relaxed)) ? 0u : 1u;
                    }
                    if (eff_motion_gate != 0u) {
                        st->motion_gated_frames.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        st->coherent_1f_frames.fetch_add(1, std::memory_order_relaxed);
                    }
                    gain = live_mult;
                } else {
                    use_cur_only_ds = true;
                    gain = 0.0f;
                    eff_motion_gate = 1u;
                }
            }
        }
    }
    if (!st->frame_trace_path.empty() && st->frame_trace.size() < 65536u) {
        st->frame_trace.push_back({fid, cur_dt_ms, eff_motion_gate,
                                   cur_reused_slot ? uint8_t(1) : uint8_t(0),
                                   cur_skipped_pre ? uint8_t(1) : uint8_t(0)});
    }

    VkFence submit_fence = VK_NULL_HANDLE;
    if (fidx >= 0) {
        submit_fence = st->fence_pool[fidx].fence;
        if (st->fence_pool[fidx].needs_reset) {
            dd.reset_fences(dd.device, 1, &submit_fence);
            st->fence_pool[fidx].needs_reset = false;
        }
    }

    PrePushConsts pre_pc{ack_snap.lr_w, ack_snap.lr_h, ack_snap.r_down, ack_snap.luma_only, ack_snap.in_inv_scale, ack_snap.in_zp};
    uint32_t pre_gx = ((ack_snap.lr_w >> 2) + 15) / 16, pre_gy = (ack_snap.lr_h + 15) / 16;
    uint32_t comp_gx = (HR_W + 15) / 16, comp_gy = (HR_H + 15) / 16;

    // Zero per-frame heap allocation for wait stages!
    VkPipelineStageFlags wait_stages_stack[16];
    const VkPipelineStageFlags* wait_stages_ptr = wait_stages_stack;
    const uint32_t ws_cnt = pPresentInfo->waitSemaphoreCount;
    const VkPipelineStageFlags ws_mask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (ws_cnt <= 16u) {
        for (uint32_t k = 0; k < ws_cnt; ++k) wait_stages_stack[k] = ws_mask;
    } else {
        st->wait_stages_overflow.assign(ws_cnt, ws_mask);
        wait_stages_ptr = st->wait_stages_overflow.data();
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};

    bool frame_used_npu = false;
    if (!live_enabled || policy_skip) {
        // TRUE ZERO-NPU BYPASS PATH: skip pre_pipe & NPU completely (0% NPU load, ~0W clock-gated Auto DPM!).
        // Тот же путь обслуживает и skip-кадры duty-политики (policy_skip): слой не вмешивается
        // в конвейер, presented-кадр = оригинальный кадр игры (полный байпас, 10.12.2026).
        VkCommandBuffer cmd = st->cmds[idx];
        dd.begin_cmd(cmd, &bi);

        if (present_qflags & VK_QUEUE_GRAPHICS_BIT) {
            VkImageMemoryBarrier pre_b[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre_b);

            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[1] = {int32_t(LR_W), int32_t(LR_H), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[1] = {int32_t(HR_W), int32_t(HR_H), 1};
            dd.cmd_blit(cmd, st->virt_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        st->real_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
            record_osd_copy(cmd);

            VkImageMemoryBarrier post_b[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, 0,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, post_b);
        } else {
            // Compute-only present queue fallback (no vkCmdBlitImage): Catmull-Rom bypass via comp_pipe + vkCmdCopyImage
            VkImageMemoryBarrier pre_b[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_SHADER_READ_BIT,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre_b);

            CompPushConsts byp_pc{HR_W, HR_H, ack_snap.lr_w, ack_snap.lr_h, ack_snap.r_up, ack_snap.luma_only,
                                  ack_snap.out_scale, ack_snap.out_zp, 0.0f, 0.0f,
                                  1.0f / float(LR_W), 1.0f / float(LR_H), LR_W, LR_H, 1u, swizzle_bgra};
            dd.cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pipe);
            dd.cmd_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pl, 0, 1, &st->comp_ds_cur_only[idx], 0, nullptr);
            dd.cmd_push_consts(cmd, st->comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(byp_pc), &byp_pc);
            dd.cmd_dispatch(cmd, comp_gx, comp_gy, 1);

            VkImageMemoryBarrier pre_cp[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre_cp);
            VkImageCopy copy_hr{};
            copy_hr.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy_hr.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy_hr.extent = {HR_W, HR_H, 1};
            dd.cmd_copy_img(cmd, st->hr_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            st->real_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_hr);
            record_osd_copy(cmd);

            VkImageMemoryBarrier post_b[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, post_b);
        }
        dd.end_cmd(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = ws_cnt;
        si.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
        si.pWaitDstStageMask = wait_stages_ptr;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &st->present_sems[idx];
        if (fidx >= 0) st->fence_pool[fidx].needs_reset = true;
        VkResult sub_res = dd.queue_submit(queue, 1, &si, submit_fence);
        st->layer_queue_submits.fetch_add(1, std::memory_order_relaxed);
        if (sub_res == VK_SUCCESS && fidx >= 0) {
            st->img_fence_idx[idx] = fidx;
            st->img_submitted_fid[idx] = fid;
        } else if (fidx >= 0) {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            st->fence_pool[fidx].present_owns = false;
            st->fence_pool[fidx].needs_reset = false;
        }
    } else if (st->sync_mode && is_online) {
        // SYNC 0-delay path: GPU copy->slot_lr + pre -> NPU -> GPU comp(slot_lr+out_buf) + zero-gamma vkCmdCopyImage
        VkCommandBuffer c1 = st->cmds[idx];
        dd.begin_cmd(c1, &bi);

        if (!st->slot_lr_init_done) {
            VkImageMemoryBarrier ibs[RING_SLOTS]{};
            for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                ibs[s] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                          st->slot_lr_imgs[s], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            }
            dd.cmd_barrier(c1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 0, nullptr, RING_SLOTS, ibs);
            st->slot_lr_init_done = true;
        }

        VkImageMemoryBarrier copy_pre[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
             0, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
             0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->slot_lr_imgs[s_pre], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(c1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, copy_pre);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {LR_W, LR_H, 1};
        dd.cmd_copy_img(c1, st->virt_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        st->slot_lr_imgs[s_pre], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

        VkImageMemoryBarrier to_sh[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->slot_lr_imgs[s_pre], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(c1, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, to_sh);

        dd.cmd_bind_pipe(c1, VK_PIPELINE_BIND_POINT_COMPUTE, st->pre_pipe);
        dd.cmd_bind_ds(c1, VK_PIPELINE_BIND_POINT_COMPUTE, st->pre_pl, 0, 1, &st->pre_ds[idx][s_pre], 0, nullptr);
        dd.cmd_push_consts(c1, st->pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pre_pc), &pre_pc);
        dd.cmd_dispatch(c1, pre_gx, pre_gy, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        dd.cmd_barrier(c1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
        dd.end_cmd(c1);

        VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si1.waitSemaphoreCount = ws_cnt;
        si1.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
        si1.pWaitDstStageMask = wait_stages_ptr;
        si1.commandBufferCount = 1;
        si1.pCommandBuffers = &c1;
        dd.queue_submit(queue, 1, &si1, submit_fence);
        st->layer_queue_submits.fetch_add(1, std::memory_order_relaxed);
        if (submit_fence != VK_NULL_HANDLE) {
            dd.wait_fences(dd.device, 1, &submit_fence, VK_TRUE, UINT64_MAX);
            dd.reset_fences(dd.device, 1, &submit_fence);
        }

        run_daemon_slot(*st, s_pre, uint32_t(fid), true);

        uint32_t s_comp_sync = s_pre;
        float sync_gain = (st->has_npu_output.load() ? 1.0f : 0.0f) * live_mult;
        frame_used_npu = (sync_gain > 0.001f);
        CompPushConsts comp_pc{HR_W, HR_H, ack_snap.lr_w, ack_snap.lr_h, ack_snap.r_up, ack_snap.luma_only,
                               ack_snap.out_scale, ack_snap.out_zp, sync_gain,
                               live_sharpness,
                               1.0f / float(LR_W), 1.0f / float(LR_H), LR_W, LR_H, 0u, swizzle_bgra};

        VkCommandBuffer c2 = st->cmds_sync2[idx];
        dd.begin_cmd(c2, &bi);

        VkMemoryBarrier mb_in{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        VkImageMemoryBarrier hr_gen{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        dd.cmd_barrier(c2, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb_in, 0, nullptr, 1, &hr_gen);

        dd.cmd_bind_pipe(c2, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pipe);
        dd.cmd_bind_ds(c2, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pl, 0, 1, &st->comp_ds[idx][s_comp_sync], 0, nullptr);
        dd.cmd_push_consts(c2, st->comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(comp_pc), &comp_pc);
        dd.cmd_dispatch(c2, comp_gx, comp_gy, 1);

        VkImageMemoryBarrier pre_cp[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(c2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre_cp);

        VkImageCopy copy_hr{};
        copy_hr.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy_hr.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy_hr.extent = {HR_W, HR_H, 1};
        dd.cmd_copy_img(c2, st->hr_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        st->real_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_hr);
        record_osd_copy(c2);

        VkImageMemoryBarrier post_cp[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(c2, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, post_cp);
        dd.end_cmd(c2);

        VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si2.commandBufferCount = 1;
        si2.pCommandBuffers = &c2;
        si2.signalSemaphoreCount = 1;
        si2.pSignalSemaphores = &st->present_sems[idx];
        if (fidx >= 0) st->fence_pool[fidx].needs_reset = true;
        VkResult sub_res = dd.queue_submit(queue, 1, &si2, submit_fence);
        st->layer_queue_submits.fetch_add(1, std::memory_order_relaxed);
        if (sub_res == VK_SUCCESS && fidx >= 0) {
            st->img_fence_idx[idx] = fidx;
            st->img_submitted_fid[idx] = fid;
        } else if (fidx >= 0) {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            st->fence_pool[fidx].present_owns = false;
            st->fence_pool[fidx].needs_reset = false;
        }
    } else {
        // ASYNC 5-SLOT COHERENT NON-BLOCKING SINGLE-SUBMIT PATH (Pre-Pass + Composite fused in cmds[idx])
        frame_used_npu = (gain > 0.001f);
        CompPushConsts comp_pc{HR_W, HR_H, ack_snap.lr_w, ack_snap.lr_h, ack_snap.r_up, ack_snap.luma_only,
                               ack_snap.out_scale, ack_snap.out_zp, gain, live_sharpness,
                               1.0f / float(LR_W), 1.0f / float(LR_H), LR_W, LR_H, eff_motion_gate, swizzle_bgra};

        VkCommandBuffer cmd = st->cmds[idx];
        dd.begin_cmd(cmd, &bi);

        if (!st->slot_lr_init_done) {
            VkImageMemoryBarrier ibs[RING_SLOTS]{};
            for (uint32_t s = 0; s < RING_SLOTS; ++s) {
                ibs[s] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                          st->slot_lr_imgs[s], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            }
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 0, nullptr, RING_SLOTS, ibs);
            st->slot_lr_init_done = true;
        }

        VkMemoryBarrier mb_in{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};

        if (s_write >= 0) {
            // Barrier 1: virt_imgs[idx] -> TRANSFER_SRC, slot_lr_imgs[s_write] -> TRANSFER_DST
            VkImageMemoryBarrier cp_pre[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->slot_lr_imgs[uint32_t(s_write)], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, cp_pre);

            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {LR_W, LR_H, 1};
            dd.cmd_copy_img(cmd, st->virt_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            st->slot_lr_imgs[uint32_t(s_write)], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

            // Barrier 2: transition virt_imgs[idx] + slot_lr_imgs[s_write] -> SHADER_READ_ONLY, hr_imgs[idx] -> GENERAL, out_buf HOST->SHADER
            VkImageMemoryBarrier to_comp[3]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->slot_lr_imgs[uint32_t(s_write)], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb_in, 0, nullptr, 3, to_comp);

            // Dispatch Pre-Pass (writes in_buf[s_write])
            dd.cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pre_pipe);
            dd.cmd_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->pre_pl, 0, 1, &st->pre_ds[idx][uint32_t(s_write)], 0, nullptr);
            dd.cmd_push_consts(cmd, st->pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pre_pc), &pre_pc);
            dd.cmd_dispatch(cmd, pre_gx, pre_gy, 1);
        } else {
            // Barrier 1 (comp-only): virt_imgs[idx] -> SHADER_READ_ONLY, hr_imgs[idx] -> GENERAL, out_buf HOST->SHADER
            VkImageMemoryBarrier init_skip[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 0, VK_ACCESS_SHADER_READ_BIT,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
            };
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb_in, 0, nullptr, 2, init_skip);
        }

        // Dispatch Composite (disjoint outputs from pre_pipe; zero barrier needed between pre_pipe & comp_pipe!)
        VkDescriptorSet bound_ds = use_cur_only_ds ? st->comp_ds_cur_only[idx] : st->comp_ds[idx][s_comp];
        dd.cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pipe);
        dd.cmd_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st->comp_pl, 0, 1, &bound_ds, 0, nullptr);
        dd.cmd_push_consts(cmd, st->comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(comp_pc), &comp_pc);
        dd.cmd_dispatch(cmd, comp_gx, comp_gy, 1);

        // Barrier 3: fold in_buf SHADER_WRITE -> HOST_READ (when s_write >= 0) + hr_imgs -> TRANSFER_SRC + real_imgs -> TRANSFER_DST
        VkImageMemoryBarrier pre_cp[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->hr_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        if (s_write >= 0) {
            VkMemoryBarrier mb_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &mb_host, 0, nullptr, 2, pre_cp);
        } else {
            dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 0, nullptr, 2, pre_cp);
        }

        VkImageCopy copy_hr{};
        copy_hr.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy_hr.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy_hr.extent = {HR_W, HR_H, 1};
        dd.cmd_copy_img(cmd, st->hr_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        st->real_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_hr);
        record_osd_copy(cmd);

        VkImageMemoryBarrier post_cp[2]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->real_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, 0,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             st->virt_imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        dd.cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, post_cp);
        dd.end_cmd(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = ws_cnt;
        si.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
        si.pWaitDstStageMask = wait_stages_ptr;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &st->present_sems[idx];
        if (fidx >= 0) st->fence_pool[fidx].needs_reset = true;
        VkResult sub_res = dd.queue_submit(queue, 1, &si, submit_fence);
        st->layer_queue_submits.fetch_add(1, std::memory_order_relaxed);

        if (sub_res == VK_SUCCESS) {
            if (fidx >= 0) {
                st->img_fence_idx[idx] = fidx;
                st->img_submitted_fid[idx] = fid;
            }
            if (s_write >= 0) {
                std::lock_guard<std::mutex> lk(st->worker_mtx);
                if (st->daemon_online.load(std::memory_order_acquire)) {
                    st->pending_slot = s_write;
                    st->pending_frame_id = uint32_t(fid);
                    st->pending_fence_idx = fidx;
                    if (fidx >= 0) st->fence_pool[fidx].pending_owns = true;
                    st->worker_cv.notify_one();
                } else {
                    st->slot_state[s_write] = SwapchainState::SLOT_RETIRING;
                }
            }
        } else {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            if (fidx >= 0) {
                st->fence_pool[fidx].present_owns = false;
                st->fence_pool[fidx].needs_reset = false;
            }
            if (s_write >= 0) {
                st->slot_state[s_write] = SwapchainState::SLOT_RETIRING;
            }
        }
    }

    auto wait_img_fence_for_dump = [&]() {
        int dfidx = st->img_fence_idx[idx];
        if (dfidx < 0) return;
        VkFence df = VK_NULL_HANDLE;
        bool sig = false;
        {
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            sig = st->fence_pool[dfidx].signaled;
            df = st->fence_pool[dfidx].fence;
        }
        if (!sig && df != VK_NULL_HANDLE) {
            dd.wait_fences(dd.device, 1, &df, VK_TRUE, UINT64_MAX);
            std::lock_guard<std::mutex> lk(st->worker_mtx);
            st->fence_pool[dfidx].signaled = true;
        }
    };

    if (!st->dump_path.empty() && !st->dumped && fid >= 4ULL && live_enabled && frame_used_npu) {
        wait_img_fence_for_dump();
        dump_hr_image_ppm(dd, queue, *st, idx);
        st->dumped = true;
    }

    if (capture_id > st->last_capture_id && fid >= 2ULL) {
        wait_img_fence_for_dump();
        const char* cdir_env = std::getenv("LINUX_AUTOSR_CAPTURE_DIR");
        std::string cdir = (cdir_env && *cdir_env)
            ? std::string(cdir_env)
            : (autosr_ipc::resolve_base_dir() + "/debug_captures");
        mkdir(cdir.c_str(), 0755);
        char p_lr[512]{}, p_sr[512]{};
        std::snprintf(p_lr, sizeof(p_lr), "%s/cap_%u_720p_lr.ppm", cdir.c_str(), capture_id);
        std::snprintf(p_sr, sizeof(p_sr), "%s/cap_%u_1080p_sr.ppm", cdir.c_str(), capture_id);
        dump_image_ppm(dd, queue, *st, st->virt_imgs[idx], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                       LR_W, LR_H, st->app_format, p_lr);
        // SR-дамп hr_imgs допустим только если кадр реально композитился NPU-пайплайном: на
        // байпас-кадрах (policy_skip при live_enabled) в hr_imgs[idx] лежит устаревший SR-кадр —
        // для них дамним через dump_bypass_sr_ppm (актуальный байпас-кадр), как при !live_enabled.
        if (((live_enabled && !policy_skip) || !(present_qflags & VK_QUEUE_GRAPHICS_BIT))) {
            dump_image_ppm(dd, queue, *st, st->hr_imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           HR_W, HR_H, st->app_format, p_sr);
        } else {
            dump_bypass_sr_ppm(dd, queue, *st, idx, show_overlay, p_sr);
        }
        st->last_capture_id = capture_id;
    }

    VkPresentInfoKHR mod_pi = *pPresentInfo;
    mod_pi.waitSemaphoreCount = 1;
    mod_pi.pWaitSemaphores = &st->present_sems[idx];
    VkResult pres = dd.queue_present(queue, &mod_pi);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR && st->gamescope_720p_override) {
        // Gamescope WSI compares cachedWindowRect ({1280,720}) against real_ci.imageExtent ({1920,1080}) AFTER
        // pDispatch.QueuePresentKHR has already presented our 1920x1080 wl_buffer and consumed present_sems[idx].
        // Periodically verify the X11 window is still 1280x720; if it actually resized, forward OUT_OF_DATE!
        bool still_720p = true;
        if (st->get_surf_caps && st->surface != VK_NULL_HANDLE &&
            std::chrono::duration<double>(now_tp - st->last_surf_caps_tp).count() >= 0.5) {
            st->last_surf_caps_tp = now_tp;
            VkSurfaceCapabilitiesKHR cur_caps{};
            if (st->get_surf_caps(dd.phys, st->surface, &cur_caps) != VK_SUCCESS ||
                cur_caps.currentExtent.width != LR_W || cur_caps.currentExtent.height != LR_H) {
                still_720p = false;
                st->gamescope_720p_override = false;
            }
        }
        if (still_720p) {
            pres = VK_SUCCESS;
            if (mod_pi.pResults && mod_pi.pResults[0] == VK_ERROR_OUT_OF_DATE_KHR) {
                mod_pi.pResults[0] = VK_SUCCESS;
            }
        }
    }
    if (pres < 0) {
        // WSI rejected present without consuming present_sems[idx]; recreate it after fences[idx] retires!
        st->present_sem_dirty[idx] = true;
    }
    return pres;
}

static VkResult VKAPI_CALL hooked_EnumerateInstanceExtensionProperties(
    const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* /*pProperties*/)
{
    if (pLayerName && std::strcmp(pLayerName, "VK_LAYER_LINUX_autosr") == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

static VkResult VKAPI_CALL hooked_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice phys, const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties)
{
    if (pLayerName && std::strcmp(pLayerName, "VK_LAYER_LINUX_autosr") == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    InstanceData id{};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_phys_to_inst.find(dispatch_key(phys));
        if (it != g_phys_to_inst.end()) id = g_instances[it->second];
        else if (!g_instances.empty()) id = g_instances.begin()->second;
    }
    if (id.enum_dev_exts) return id.enum_dev_exts(phys, pLayerName, pPropertyCount, pProperties);
    return VK_ERROR_LAYER_NOT_PRESENT;
}

static PFN_vkVoidFunction VKAPI_CALL autosr_GetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(autosr_GetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_DestroyDevice);
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetDeviceQueue);
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetDeviceQueue2);
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_CreateSwapchainKHR);
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_DestroySwapchainKHR);
    if (std::strcmp(pName, "vkGetSwapchainImagesKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetSwapchainImagesKHR);
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_QueuePresentKHR);

    if (!device) return nullptr;
    PFN_vkGetDeviceProcAddr next_fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) next_fn = it->second.next_gdpa;
    }
    if (next_fn) return next_fn(device, pName);
    return nullptr;
}

static PFN_vkVoidFunction VKAPI_CALL autosr_GetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(autosr_GetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_DestroyInstance);
    if (std::strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_EnumerateInstanceExtensionProperties);
    if (std::strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_EnumerateDeviceExtensionProperties);
    if (std::strcmp(pName, "vkEnumeratePhysicalDevices") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_EnumeratePhysicalDevices);
    if (std::strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetPhysicalDeviceSurfaceCapabilitiesKHR);
    if (std::strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilities2KHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetPhysicalDeviceSurfaceCapabilities2KHR);
    if (std::strcmp(pName, "vkCreateDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_CreateDevice);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(autosr_GetDeviceProcAddr);
    // Vulkan Loader Layer Contract: also return device-level hooks from vkGetInstanceProcAddr!
    if (std::strcmp(pName, "vkDestroyDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_DestroyDevice);
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetDeviceQueue);
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetDeviceQueue2);
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_CreateSwapchainKHR);
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_DestroySwapchainKHR);
    if (std::strcmp(pName, "vkGetSwapchainImagesKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_GetSwapchainImagesKHR);
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(hooked_QueuePresentKHR);

    if (!instance) return nullptr;
    PFN_vkGetInstanceProcAddr next_fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) next_fn = it->second.next_gipa;
    }
    if (next_fn) return next_fn(instance, pName);
    return nullptr;
}

} // namespace

extern "C" {

LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    return autosr_GetDeviceProcAddr(device, pName);
}

LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    return autosr_GetInstanceProcAddr(instance, pName);
}

LAYER_EXPORT VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) pVersionStruct->loaderLayerInterfaceVersion = 2;
    pVersionStruct->pfnGetInstanceProcAddr = autosr_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = autosr_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}

} // extern "C"
