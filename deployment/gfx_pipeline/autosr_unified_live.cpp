// Linux Auto SR - Unified Zero-Copy Radeon 890M Vulkan + AMD XDNA 2 NPU Live Engine
// Uses VK_EXT_external_memory_host (posix_memalign 4KB pages) so Radeon 890M compute shaders
// and AMD Ryzen AI 1.9 VitisAIExecutionProvider share the EXACT same UINT8 physical RAM pages
// with ZERO memcpy, ZERO IPC overhead, ZERO CPU QuantizeLinear/DequantizeLinear, and ZERO CPU DepthToSpace!

#include <vulkan/vulkan.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define VK_CHECK(expr)                                                                     \
    do {                                                                                   \
        VkResult _r = (expr);                                                              \
        if (_r != VK_SUCCESS) {                                                            \
            std::cerr << "[VK FATAL] " << #expr << " failed with VkResult=" << _r          \
                      << " at line " << __LINE__ << "\n";                                  \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct Config {
    std::string model_path;
    std::string pre_spv;
    std::string comp_spv;
    std::string vaip_config;
    std::string cache_dir = (std::getenv("HOME") ? std::string(std::getenv("HOME")) : "/var/home/bazzite") + "/Linux-Auto-SR/runtime/vaip_cache";
    std::string out_json = (std::getenv("HOME") ? std::string(std::getenv("HOME")) : "/var/home/bazzite") + "/Linux-Auto-SR/results/unified_e2e.json";
    std::string in_ppm;
    std::string out_ppm;
    uint32_t src_w = 1280, src_h = 720;
    uint32_t dst_w = 1920, dst_h = 1080;
    uint32_t r_down = 2, r_up = 3;
    uint32_t luma_only = 0;
    float in_inv_scale = 128.0f;
    float in_zp = 128.0f;
    float out_scale = 0.00390625f;
    float out_zp = 128.0f;
    bool has_in_inv_scale = false;
    bool has_in_zp = false;
    bool has_out_scale = false;
    bool has_out_zp = false;
    float res_gain = 1.0f;
    float rcas_sharpness = 0.0f;
    uint32_t motion_gate_mode = 0u;
    uint32_t wg_size = 16u;
    bool comp_lr_dispatch = false;
    int warmup = 15;
    int iters = 150;
};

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

struct HostImportedBuffer {
    void* host_ptr = nullptr;
    size_t alloc_size = 0;
    size_t logical_size = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

static size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

static std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "[FATAL] Cannot open SPV: " << path << "\n";
        std::exit(1);
    }
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    std::cerr << "[FATAL] No matching Vulkan memory type for bits=" << bits << " req=" << req << "\n";
    std::exit(1);
}

static uint32_t find_host_cached_coherent_mem_type(
    const VkPhysicalDeviceMemoryProperties& props,
    uint32_t bits,
    bool require_coherent = true
) {
    const VkMemoryPropertyFlags base = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        (require_coherent ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0);
    const VkMemoryPropertyFlags cached = base | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    // 1. Prefer pure WB snooped GTT system RAM (HOST_CACHED without DEVICE_LOCAL USWC carveout)
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && ((f & cached) == cached) && ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
            return i;
        }
    }
    // 2. Any HOST_CACHED coherent/visible memory type
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & cached) == cached)) {
            return i;
        }
    }
    // 3. Fallback to HOST_VISIBLE (| HOST_COHERENT)
    return find_mem_type(props, bits, base);
}

static bool load_ppm_rgba(const std::string& path, uint32_t w, uint32_t h, std::vector<uint8_t>& rgba) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    uint32_t pw = 0, ph = 0, maxv = 0;
    f >> magic;
    if (magic != "P6") return false;
    auto skip_ws = [&]() {
        while (f && (std::isspace(f.peek()) || f.peek() == '#')) {
            if (f.peek() == '#') {
                std::string dummy;
                std::getline(f, dummy);
            } else {
                f.get();
            }
        }
    };
    skip_ws(); f >> pw;
    skip_ws(); f >> ph;
    skip_ws(); f >> maxv;
    f.get(); // single whitespace byte after maxval
    if (pw != w || ph != h || maxv != 255) {
        std::cerr << "[WARN] PPM dims mismatch: got " << pw << "x" << ph << " expected " << w << "x" << h << "\n";
        return false;
    }
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    f.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
    rgba.resize(size_t(w) * h * 4);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255;
    }
    return true;
}

static void write_ppm_rgba(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    f.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
}

static void stats_from(std::vector<double> v, double& mean, double& p50, double& p95, double& p99) {
    if (v.empty()) { mean = p50 = p95 = p99 = 0.0; return; }
    std::sort(v.begin(), v.end());
    mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
    p50 = at(0.50); p95 = at(0.95); p99 = at(0.99);
}

static HostImportedBuffer create_host_imported_buffer(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties& mem_props,
    PFN_vkGetMemoryHostPointerPropertiesEXT fnGetHostProps,
    size_t alignment,
    size_t logical_bytes
) {
    HostImportedBuffer hb;
    hb.logical_size = logical_bytes;
    hb.alloc_size = align_up(logical_bytes, alignment);
    if (posix_memalign(&hb.host_ptr, alignment, hb.alloc_size) != 0 || !hb.host_ptr) {
        std::cerr << "[FATAL] posix_memalign failed for " << hb.alloc_size << " bytes\n";
        std::exit(1);
    }
    std::memset(hb.host_ptr, 128, hb.alloc_size);

    VkExternalMemoryBufferCreateInfo ext_buf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &ext_buf;
    bci.size = hb.alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &hb.buffer));

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, hb.buffer, &req);

    VkMemoryHostPointerPropertiesEXT host_props{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VK_CHECK(fnGetHostProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hb.host_ptr, &host_props));

    uint32_t valid_bits = req.memoryTypeBits & host_props.memoryTypeBits;
    uint32_t mem_idx = find_host_cached_coherent_mem_type(mem_props, valid_bits, false);

    VkImportMemoryHostPointerInfoEXT import_info{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import_info.pHostPointer = hb.host_ptr;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &import_info;
    mai.allocationSize = hb.alloc_size;
    mai.memoryTypeIndex = mem_idx;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &hb.memory));
    VK_CHECK(vkBindBufferMemory(dev, hb.buffer, hb.memory, 0));
    return hb;
}

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") cfg.model_path = next();
        else if (a == "--pre-spv") cfg.pre_spv = next();
        else if (a == "--comp-spv") cfg.comp_spv = next();
        else if (a == "--vaip-config") cfg.vaip_config = next();
        else if (a == "--cache-dir") cfg.cache_dir = next();
        else if (a == "--out-json") cfg.out_json = next();
        else if (a == "--in-ppm") cfg.in_ppm = next();
        else if (a == "--out-ppm") cfg.out_ppm = next();
        else if (a == "--src-w") cfg.src_w = std::stoul(next());
        else if (a == "--src-h") cfg.src_h = std::stoul(next());
        else if (a == "--dst-w") cfg.dst_w = std::stoul(next());
        else if (a == "--dst-h") cfg.dst_h = std::stoul(next());
        else if (a == "--r-down") cfg.r_down = std::stoul(next());
        else if (a == "--r-up") cfg.r_up = std::stoul(next());
        else if (a == "--luma-only") cfg.luma_only = std::stoul(next());
        else if (a == "--in-inv-scale") { cfg.in_inv_scale = std::stof(next()); cfg.has_in_inv_scale = true; }
        else if (a == "--in-zp") { cfg.in_zp = std::stof(next()); cfg.has_in_zp = true; }
        else if (a == "--out-scale") { cfg.out_scale = std::stof(next()); cfg.has_out_scale = true; }
        else if (a == "--out-zp") { cfg.out_zp = std::stof(next()); cfg.has_out_zp = true; }
        else if (a == "--res-gain") cfg.res_gain = std::stof(next());
        else if (a == "--sharpness") cfg.rcas_sharpness = std::stof(next());
        else if (a == "--motion-gate") cfg.motion_gate_mode = std::stoul(next());
        else if (a == "--wg-size") cfg.wg_size = std::stoul(next());
        else if (a == "--comp-lr-dispatch") cfg.comp_lr_dispatch = true;
        else if (a == "--warmup") cfg.warmup = std::stoi(next());
        else if (a == "--iters") cfg.iters = std::stoi(next());
    }

    if (cfg.model_path.empty() || cfg.pre_spv.empty() || cfg.comp_spv.empty()) {
        std::cerr << "Usage: autosr_unified_live --model <.onnx> --pre-spv <.spv> --comp-spv <.spv> [options]\n";
        return 1;
    }

    // Auto-read sibling <stem>.io_quant.json unless explicitly overridden on CLI
    {
        size_t dot = cfg.model_path.find_last_of('.');
        size_t slash = cfg.model_path.find_last_of('/');
        std::string stem = (dot != std::string::npos && (slash == std::string::npos || dot > slash))
            ? cfg.model_path.substr(0, dot)
            : cfg.model_path;
        std::string qpath = stem + ".io_quant.json";
        std::ifstream qf(qpath);
        bool loaded_qjson = false;
        if (qf) {
            std::string txt((std::istreambuf_iterator<char>(qf)), std::istreambuf_iterator<char>());
            auto extract_bounded = [&](const std::string& section, const std::string& field, float defv) -> float {
                size_t sp = txt.find(section);
                if (sp == std::string::npos) return defv;
                size_t ob = txt.find('{', sp);
                if (ob == std::string::npos) return defv;
                size_t cb = txt.find('}', ob);
                if (cb == std::string::npos) return defv;
                size_t fp = txt.find(field, ob);
                if (fp == std::string::npos || fp >= cb) return defv;
                size_t col = txt.find(':', fp);
                if (col == std::string::npos || col >= cb) return defv;
                const char* start = txt.c_str() + col + 1;
                char* endp = nullptr;
                float val = std::strtof(start, &endp);
                return (endp != start) ? val : defv;
            };
            if (!cfg.has_in_inv_scale) cfg.in_inv_scale = extract_bounded("\"input_quant\"", "\"inv_scale\"", cfg.in_inv_scale);
            if (!cfg.has_in_zp) cfg.in_zp = extract_bounded("\"input_quant\"", "\"zero_point\"", cfg.in_zp);
            if (!cfg.has_out_scale) cfg.out_scale = extract_bounded("\"output_quant\"", "\"scale\"", cfg.out_scale);
            if (!cfg.has_out_zp) cfg.out_zp = extract_bounded("\"output_quant\"", "\"zero_point\"", cfg.out_zp);
            loaded_qjson = true;
        }
        std::cout << "[QUANT] " << (loaded_qjson ? ("loaded " + qpath) : "using defaults/CLI")
                  << " | in_inv_scale=" << std::defaultfloat << std::setprecision(9) << cfg.in_inv_scale
                  << " in_zp=" << cfg.in_zp
                  << " out_scale=" << cfg.out_scale
                  << " out_zp=" << cfg.out_zp << "\n";
    }

    // -------------------------------------------------------------------------
    // 1. Initialize Vulkan on AMD Radeon 890M (RADV GFX1150)
    // -------------------------------------------------------------------------
    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "LinuxAutoSR_UnifiedLive";
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app_info;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, nullptr));
    std::vector<VkPhysicalDevice> pds(pd_count);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, pds.data()));
    VkPhysicalDevice pd = pds[0];
    for (auto d : pds) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pd = d; break;
        }
    }

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_mem_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &host_mem_props;
    vkGetPhysicalDeviceProperties2(pd, &props2);
    double ts_period_ns = props2.properties.limits.timestampPeriod;
    size_t host_align = std::max<size_t>(4096, host_mem_props.minImportedHostPointerAlignment);

    std::cout << "[GPU] " << props2.properties.deviceName
              << " | timestampPeriod=" << ts_period_ns << " ns"
              << " | minHostAlign=" << host_align << " B\n";

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
    uint32_t qf_idx = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf_idx = i; break; }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    const char* dev_exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    auto fnGetHostProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!fnGetHostProps) {
        std::cerr << "[FATAL] vkGetMemoryHostPointerPropertiesEXT not found!\n";
        return 1;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);

    // -------------------------------------------------------------------------
    // 2. Initialize AMD XDNA 2 NPU Session (Ryzen AI 1.9 VitisAIExecutionProvider)
    // -------------------------------------------------------------------------
    Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "autosr_unified_live");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(4);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    std::string fname = cfg.model_path.substr(cfg.model_path.find_last_of('/') + 1);
    std::string cache_key = fname.substr(0, fname.find_last_of('.'));
    std::unordered_map<std::string, std::string> vitis_opts;
    vitis_opts["cacheDir"] = cfg.cache_dir;
    vitis_opts["cacheKey"] = cache_key;
    if (cfg.vaip_config.empty()) {
        const char* env_cfg = std::getenv("AUTOSR_VAIP_CONFIG");
        if (env_cfg && *env_cfg) {
            cfg.vaip_config = env_cfg;
        } else {
            std::string base_dir = std::getenv("AUTOSR_BASE_DIR")
                ? std::string(std::getenv("AUTOSR_BASE_DIR"))
                : ((std::getenv("HOME") ? std::string(std::getenv("HOME")) : "/var/home/bazzite") + "/Linux-Auto-SR");
            std::string native_cfg = base_dir + "/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json";
            std::ifstream tf(native_cfg);
            cfg.vaip_config = tf.good() ? native_cfg : "/opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64/vaip_config.json";
        }
    }
    vitis_opts["config_file"] = cfg.vaip_config;

    bool vitisai_active = false;
    try {
        so.AppendExecutionProvider_VitisAI(vitis_opts);
        vitisai_active = true;
    } catch (const std::exception& e) {
        std::cerr << "[WARN] VitisAI EP init failed: " << e.what() << "\n";
    }

    auto t_c0 = std::chrono::steady_clock::now();
    Ort::Session sess(ort_env, cfg.model_path.c_str(), so);
    double compile_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();

    Ort::AllocatorWithDefaultOptions ort_alloc;
    auto in_name_a = sess.GetInputNameAllocated(0, ort_alloc);
    auto out_name_a = sess.GetOutputNameAllocated(0, ort_alloc);
    const char* in_names[] = {in_name_a.get()};
    const char* out_names[] = {out_name_a.get()};

    auto in_ti = sess.GetInputTypeInfo(0);
    auto out_ti = sess.GetOutputTypeInfo(0);
    auto in_shape = in_ti.GetTensorTypeAndShapeInfo().GetShape();
    auto out_shape = out_ti.GetTensorTypeAndShapeInfo().GetShape();
    auto in_type = in_ti.GetTensorTypeAndShapeInfo().GetElementType();
    auto out_type = out_ti.GetTensorTypeAndShapeInfo().GetElementType();
    if (in_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        std::cerr << "[FATAL] Model must be native UINT8 I/O (*_u8io.onnx). Got in_type=" << in_type << " out_type=" << out_type << "\n";
        return 1;
    }
    size_t in_bytes = 1, out_bytes = 1;
    for (auto d : in_shape) in_bytes *= size_t(d);
    for (auto d : out_shape) out_bytes *= size_t(d);
    uint32_t exp_cin = (cfg.luma_only ? 1u : 3u) * cfg.r_down * cfg.r_down;
    uint32_t exp_cout = (cfg.luma_only ? 1u : 3u) * cfg.r_up * cfg.r_up;
    bool is_nhwc = (in_shape.size() == 4 && out_shape.size() == 4 &&
                    in_shape[3] == int64_t(exp_cin) && out_shape[3] == int64_t(exp_cout));
    uint32_t lr_h = is_nhwc ? uint32_t(in_shape[1]) : uint32_t(in_shape[2]);
    uint32_t lr_w = is_nhwc ? uint32_t(in_shape[2]) : uint32_t(in_shape[3]);

    std::cout << "[NPU] Model=" << fname << " | VitisAI_EP=" << (vitisai_active ? "ACTIVE" : "CPU")
              << " | layout=" << (is_nhwc ? "NHWC" : "NCHW") << " lr=" << lr_w << "x" << lr_h
              << " | Compile/Load=" << std::fixed << std::setprecision(2) << compile_sec << "s"
              << " | u8 in=" << in_bytes << " B -> u8 out=" << out_bytes << " B\n";

    // -------------------------------------------------------------------------
    // 3. Allocate 3 Zero-Copy Shared GPU<->NPU Host-Imported Ring Slots
    // -------------------------------------------------------------------------
    constexpr int SLOTS = 3;
    HostImportedBuffer in_ring[SLOTS], out_ring[SLOTS];
    Ort::MemoryInfo cpu_mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> ort_in_tensors, ort_out_tensors;
    for (int s = 0; s < SLOTS; ++s) {
        in_ring[s] = create_host_imported_buffer(dev, mem_props, fnGetHostProps, host_align, in_bytes);
        out_ring[s] = create_host_imported_buffer(dev, mem_props, fnGetHostProps, host_align, out_bytes);
        ort_in_tensors.push_back(Ort::Value::CreateTensor<uint8_t>(
            cpu_mem, static_cast<uint8_t*>(in_ring[s].host_ptr), in_bytes, in_shape.data(), in_shape.size()));
        ort_out_tensors.push_back(Ort::Value::CreateTensor<uint8_t>(
            cpu_mem, static_cast<uint8_t*>(out_ring[s].host_ptr), out_bytes, out_shape.data(), out_shape.size()));
    }
    std::cout << "[ZERO-COPY] 3 ring slots bound to BOTH Radeon 890M Vulkan & XDNA 2 ORT (0 memcpy!)\n";

    // -------------------------------------------------------------------------
    // 4. Create Source LR Image & Destination HR Image + Upload Test/Game Frame
    // -------------------------------------------------------------------------
    auto make_image = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D;
        imci.format = VK_FORMAT_R8G8B8A8_UNORM;
        imci.extent = {w, h, 1};
        imci.mipLevels = 1;
        imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT;
        imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = usage;
        imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev, &imci, nullptr, &img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VK_CHECK(vkBindImageMemory(dev, img, mem, 0));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &view));
    };

    VkImage src_img = VK_NULL_HANDLE, dst_img = VK_NULL_HANDLE;
    VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
    VkImageView src_view = VK_NULL_HANDLE, dst_view = VK_NULL_HANDLE;
    make_image(cfg.src_w, cfg.src_h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, src_img, src_mem, src_view);
    make_image(cfg.dst_w, cfg.dst_h, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dst_img, dst_mem, dst_view);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));

    // Prepare source frame pixels
    std::vector<uint8_t> src_rgba;
    if (!cfg.in_ppm.empty() && load_ppm_rgba(cfg.in_ppm, cfg.src_w, cfg.src_h, src_rgba)) {
        std::cout << "[INPUT] Loaded real game PPM: " << cfg.in_ppm << "\n";
    } else {
        src_rgba.resize(size_t(cfg.src_w) * cfg.src_h * 4);
        for (uint32_t y = 0; y < cfg.src_h; ++y) {
            for (uint32_t x = 0; x < cfg.src_w; ++x) {
                size_t idx = (size_t(y) * cfg.src_w + x) * 4;
                uint8_t checker = (((x >> 3) ^ (y >> 3)) & 1) ? 210 : 45;
                src_rgba[idx + 0] = uint8_t((x * 255) / cfg.src_w);
                src_rgba[idx + 1] = uint8_t((y * 255) / cfg.src_h);
                src_rgba[idx + 2] = checker;
                src_rgba[idx + 3] = 255;
            }
        }
    }

    // Staging buffer for upload/readback
    size_t stage_bytes = std::max(size_t(cfg.src_w) * cfg.src_h * 4, size_t(cfg.dst_w) * cfg.dst_h * 4);
    VkBuffer stage_buf = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = stage_bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &stage_buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, stage_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_host_cached_coherent_mem_type(mem_props, mr.memoryTypeBits, true);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &stage_mem));
        VK_CHECK(vkBindBufferMemory(dev, stage_buf, stage_mem, 0));
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, stage_mem, 0, src_rgba.size(), 0, &p));
        std::memcpy(p, src_rgba.data(), src_rgba.size());
        vkUnmapMemory(dev, stage_mem);
    }

    // Command pool + fence + query pool
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf_idx;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    VkQueryPool qpool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

    // Upload src_img & transition dst_img
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkImageMemoryBarrier bars[2]{};
        bars[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bars[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bars[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bars[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bars[0].image = src_img;
        bars[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bars[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bars[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bars[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bars[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bars[1].image = dst_img;
        bars[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 2, bars);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {cfg.src_w, cfg.src_h, 1};
        vkCmdCopyBufferToImage(cmd, stage_buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

        VkImageMemoryBarrier src_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        src_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        src_ro.image = src_img;
        src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &src_ro);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
    }

    // -------------------------------------------------------------------------
    // 5. Build Pre-S2D-U8 and Composite-U8-D2S Compute Pipelines & Descriptors
    // -------------------------------------------------------------------------
    auto make_shader = [&](const std::string& spv_path) {
        auto code = read_spv(spv_path);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &mod));
        return mod;
    };

    VkDescriptorSetLayout pre_dsl = VK_NULL_HANDLE, comp_dsl = VK_NULL_HANDLE;
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 2; ci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &pre_dsl));
    }
    {
        VkDescriptorSetLayoutBinding b[4]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 4; ci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &comp_dsl));
    }

    VkPipelineLayout pre_pl = VK_NULL_HANDLE, comp_pl = VK_NULL_HANDLE;
    VkPipeline pre_pipe = VK_NULL_HANDLE, comp_pipe = VK_NULL_HANDLE;
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PrePushConsts)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &pre_dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pre_pl));
        VkShaderModule sm = make_shader(cfg.pre_spv);
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        pci.layout = pre_pl;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pre_pipe));
        vkDestroyShaderModule(dev, sm, nullptr);
    }
    const uint32_t wg = (cfg.wg_size == 8u) ? 8u : 16u;
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CompPushConsts)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &comp_dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &comp_pl));
        VkShaderModule sm = make_shader(cfg.comp_spv);
        VkSpecializationMapEntry spec_entries[2] = {
            {0u, 0u, sizeof(uint32_t)},
            {1u, sizeof(uint32_t), sizeof(uint32_t)}
        };
        uint32_t spec_data[2] = {wg, wg};
        VkSpecializationInfo spec_info{2u, spec_entries, sizeof(spec_data), spec_data};
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &spec_info};
        pci.layout = comp_pl;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &comp_pipe));
        vkDestroyShaderModule(dev, sm, nullptr);
    }

    VkDescriptorPoolSize psizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SLOTS * 3},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, SLOTS * 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SLOTS}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = SLOTS * 2;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = psizes;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSet pre_ds[SLOTS], comp_ds[SLOTS];
    for (int s = 0; s < SLOTS; ++s) {
        VkDescriptorSetAllocateInfo ai1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &pre_dsl};
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai1, &pre_ds[s]));
        VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &comp_dsl};
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai2, &comp_ds[s]));

        VkDescriptorImageInfo img_src{sampler, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img_dst{VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo buf_in{in_ring[s].buffer, 0, in_ring[s].alloc_size};
        VkDescriptorBufferInfo buf_out{out_ring[s].buffer, 0, out_ring[s].alloc_size};

        VkWriteDescriptorSet w1[2]{};
        w1[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pre_ds[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_src, nullptr, nullptr};
        w1[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pre_ds[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_in, nullptr};
        vkUpdateDescriptorSets(dev, 2, w1, 0, nullptr);

        VkWriteDescriptorSet w2[4]{};
        w2[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, comp_ds[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_src, nullptr, nullptr};
        w2[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, comp_ds[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_out, nullptr};
        w2[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, comp_ds[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_dst, nullptr, nullptr};
        w2[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, comp_ds[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_src, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 4, w2, 0, nullptr);
    }

    PrePushConsts pre_pc{lr_w, lr_h, cfg.r_down, cfg.luma_only, cfg.in_inv_scale, cfg.in_zp};
    CompPushConsts comp_pc{
        cfg.dst_w, cfg.dst_h, lr_w, lr_h, cfg.r_up, cfg.luma_only,
        cfg.out_scale, cfg.out_zp, cfg.res_gain, cfg.rcas_sharpness,
        1.0f / float(cfg.src_w), 1.0f / float(cfg.src_h),
        cfg.src_w, cfg.src_h, cfg.motion_gate_mode, 0u
    };
    uint32_t pre_gx = ((lr_w >> 2) + 15) / 16, pre_gy = (lr_h + 15) / 16;
    uint32_t comp_gx = cfg.comp_lr_dispatch ? ((lr_w + wg - 1) / wg) : ((cfg.dst_w + wg - 1) / wg);
    uint32_t comp_gy = cfg.comp_lr_dispatch ? ((lr_h + wg - 1) / wg) : ((cfg.dst_h + wg - 1) / wg);

    auto run_pre_gpu = [&](int s) -> double {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre_pl, 0, 1, &pre_ds[s], 0, nullptr);
        vkCmdPushConstants(cmd, pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pre_pc), &pre_pc);
        vkCmdDispatch(cmd, pre_gx, pre_gy, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(ts[1] - ts[0]) * ts_period_ns / 1000.0; // microseconds
    };

    auto run_comp_gpu = [&](int s) -> double {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 2, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 2);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pl, 0, 1, &comp_ds[s], 0, nullptr);
        vkCmdPushConstants(cmd, comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(comp_pc), &comp_pc);
        vkCmdDispatch(cmd, comp_gx, comp_gy, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 2, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(ts[1] - ts[0]) * ts_period_ns / 1000.0; // microseconds
    };

    // -------------------------------------------------------------------------
    // 6. MODE 1: Synchronous Zero-Copy E2E Benchmark (0-frame delay)
    // -------------------------------------------------------------------------
    std::vector<double> sync_pre_us, sync_npu_ms, sync_comp_us, sync_e2e_ms;
    for (int i = -cfg.warmup; i < cfg.iters; ++i) {
        int s = (i + cfg.warmup) % SLOTS;
        auto t0 = std::chrono::steady_clock::now();
        double pre_us = run_pre_gpu(s);
        auto tn0 = std::chrono::steady_clock::now();
        sess.Run(Ort::RunOptions{nullptr}, in_names, &ort_in_tensors[s], 1, out_names, &ort_out_tensors[s], 1);
        double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
        if (i == 0) {
            auto stats_u8 = [](const uint8_t* p, size_t n) {
                uint8_t mn = 255, mx = 0; double sum = 0; size_t non128 = 0;
                for (size_t k = 0; k < n; ++k) {
                    if (p[k] < mn) mn = p[k];
                    if (p[k] > mx) mx = p[k];
                    if (p[k] != 128) ++non128;
                    sum += p[k];
                }
                std::cout << "min=" << int(mn) << " max=" << int(mx) << " mean=" << (sum / double(n)) << " non128=" << non128 << "/" << n;
            };
            std::cout << "[VERIFY slot=" << s << "] in_u8(";
            stats_u8(static_cast<const uint8_t*>(in_ring[s].host_ptr), in_bytes);
            std::cout << ") | out_u8(";
            stats_u8(static_cast<const uint8_t*>(out_ring[s].host_ptr), out_bytes);
            std::cout << ")\n";
        }
        double comp_us = run_comp_gpu(s);
        double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (i >= 0) {
            sync_pre_us.push_back(pre_us);
            sync_npu_ms.push_back(npu_ms);
            sync_comp_us.push_back(comp_us);
            sync_e2e_ms.push_back(e2e_ms);
        }
    }

    // Dump real hardware-rendered 1080p PPM if requested
    if (!cfg.out_ppm.empty()) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b1.image = dst_img;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {cfg.dst_w, cfg.dst_h, 1};
        vkCmdCopyImageToBuffer(cmd, dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage_buf, 1, &bic);
        VkImageMemoryBarrier b2 = b1;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, stage_mem, 0, size_t(cfg.dst_w) * cfg.dst_h * 4, 0, &p));
        write_ppm_rgba(cfg.out_ppm, cfg.dst_w, cfg.dst_h, static_cast<const uint8_t*>(p));
        vkUnmapMemory(dev, stage_mem);
        std::cout << "[OUTPUT] Wrote hardware-rendered " << cfg.dst_w << "x" << cfg.dst_h << " PPM -> " << cfg.out_ppm << "\n";
    }

    // -------------------------------------------------------------------------
    // 7. MODE 2: Asynchronous 3-Slot Pipelined Engine (GPU+NPU Concurrent Overlap!)
    //    Single combined GPU submit (pre[i] + comp[i-2]) overlapped with NPU[i-1]
    // -------------------------------------------------------------------------
    std::atomic<int> npu_req_slot{-1};
    std::atomic<bool> npu_busy{false};
    std::atomic<bool> stop_worker{false};
    std::mutex mtx;
    std::condition_variable cv_req, cv_done;
    double last_npu_ms = 0.0;
    std::vector<double> async_gpu_combined_us, async_npu_ms, async_frame_ms;

    std::thread npu_thread([&]() {
        while (true) {
            int slot = -1;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_req.wait(lk, [&]() { return npu_req_slot.load() >= 0 || stop_worker.load(); });
                if (stop_worker.load() && npu_req_slot.load() < 0) break;
                slot = npu_req_slot.exchange(-1);
                npu_busy.store(true);
            }
            auto t0 = std::chrono::steady_clock::now();
            sess.Run(Ort::RunOptions{nullptr}, in_names, &ort_in_tensors[slot], 1, out_names, &ort_out_tensors[slot], 1);
            double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(mtx);
                last_npu_ms = dt;
                npu_busy.store(false);
            }
            cv_done.notify_one();
        }
    });

    int total_async = cfg.warmup + cfg.iters;
    for (int f = 0; f < total_async; ++f) {
        int s_pre = f % SLOTS;
        int s_npu = (f + SLOTS - 1) % SLOTS;
        int s_comp = (f + SLOTS - 2) % SLOTS;

        auto tf0 = std::chrono::steady_clock::now();
        // Kick off NPU on s_npu concurrently while GPU executes pre(s_pre) + comp(s_comp)!
        {
            std::lock_guard<std::mutex> lk(mtx);
            npu_req_slot.store(s_npu);
            npu_busy.store(true);
        }
        cv_req.notify_one();

        // Single combined GPU submission: pre(s_pre) + comp(s_comp)
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        VkMemoryBarrier mb_in{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb_in, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre_pl, 0, 1, &pre_ds[s_pre], 0, nullptr);
        vkCmdPushConstants(cmd, pre_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pre_pc), &pre_pc);
        vkCmdDispatch(cmd, pre_gx, pre_gy, 1);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pl, 0, 1, &comp_ds[s_comp], 0, nullptr);
        vkCmdPushConstants(cmd, comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(comp_pc), &comp_pc);
        vkCmdDispatch(cmd, comp_gx, comp_gy, 1);

        VkMemoryBarrier mb_out{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_out, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));

        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double gpu_us = double(ts[1] - ts[0]) * ts_period_ns / 1000.0;

        // Wait for concurrent NPU job to complete before advancing ring
        double npu_dt = 0.0;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return !npu_busy.load() && npu_req_slot.load() < 0; });
            npu_dt = last_npu_ms;
        }
        double frame_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
        if (f >= cfg.warmup) {
            async_gpu_combined_us.push_back(gpu_us);
            async_npu_ms.push_back(npu_dt);
            async_frame_ms.push_back(frame_ms);
        }
    }

    {
        std::lock_guard<std::mutex> lk(mtx);
        stop_worker.store(true);
    }
    cv_req.notify_one();
    npu_thread.join();

    // Compute stats
    double pre_mean, pre_p50, pre_p95, pre_p99;
    double snpu_mean, snpu_p50, snpu_p95, snpu_p99;
    double comp_mean, comp_p50, comp_p95, comp_p99;
    double se2e_mean, se2e_p50, se2e_p95, se2e_p99;
    double agpu_mean, agpu_p50, agpu_p95, agpu_p99;
    double anpu_mean, anpu_p50, anpu_p95, anpu_p99;
    double afrm_mean, afrm_p50, afrm_p95, afrm_p99;

    stats_from(sync_pre_us, pre_mean, pre_p50, pre_p95, pre_p99);
    stats_from(sync_npu_ms, snpu_mean, snpu_p50, snpu_p95, snpu_p99);
    stats_from(sync_comp_us, comp_mean, comp_p50, comp_p95, comp_p99);
    stats_from(sync_e2e_ms, se2e_mean, se2e_p50, se2e_p95, se2e_p99);
    stats_from(async_gpu_combined_us, agpu_mean, agpu_p50, agpu_p95, agpu_p99);
    stats_from(async_npu_ms, anpu_mean, anpu_p50, anpu_p95, anpu_p99);
    stats_from(async_frame_ms, afrm_mean, afrm_p50, afrm_p95, afrm_p99);

    double sync_fps = 1000.0 / se2e_mean;
    double async_fps = 1000.0 / afrm_mean;
    double gpu_total_ms = (pre_p50 + comp_p50) / 1000.0;
    double gpu_budget_pct_60 = (agpu_p50 / 1000.0) / 16.6667 * 100.0;

    std::cout << std::fixed << std::setprecision(3)
              << "\n=== LIVE ROG XBOX ALLY X ZERO-COPY UNIFIED PIPELINE RESULTS (" << fname << ") ===\n"
              << "  [SYNC  0-delay] GPU pre_u8=" << pre_p50 << " us | XDNA2 NPU=" << snpu_p50
              << " ms | GPU comp_u8_d2s=" << comp_p50 << " us | Total E2E=" << se2e_p50
              << " ms (mean=" << se2e_mean << " ms, " << std::setprecision(1) << sync_fps << " FPS)\n"
              << std::setprecision(3)
              << "  [ASYNC 3-slot ] GPU combined=" << agpu_p50 << " us (" << std::setprecision(2) << gpu_budget_pct_60
              << "% of 60Hz GPU budget!) | XDNA2 NPU=" << std::setprecision(3) << anpu_p50
              << " ms | Frame=" << afrm_p50 << " ms (mean=" << afrm_mean << " ms, " << std::setprecision(1) << async_fps << " FPS!)\n";

    // Write JSON
    std::ofstream jf(cfg.out_json);
    jf << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"model\": \"" << fname << "\",\n"
       << "  \"gpu\": \"" << props2.properties.deviceName << "\",\n"
       << "  \"vitisai_ep_active\": " << (vitisai_active ? "true" : "false") << ",\n"
       << "  \"zero_copy_mechanism\": \"VK_EXT_external_memory_host (posix_memalign 4KB UINT8 ring)\",\n"
       << "  \"src_resolution\": [" << cfg.src_w << ", " << cfg.src_h << "],\n"
       << "  \"dst_resolution\": [" << cfg.dst_w << ", " << cfg.dst_h << "],\n"
       << "  \"r_down\": " << cfg.r_down << ", \"r_up\": " << cfg.r_up << ",\n"
       << "  \"in_inv_scale\": " << std::defaultfloat << std::setprecision(9) << cfg.in_inv_scale
       << ", \"in_zp\": " << cfg.in_zp
       << ", \"out_scale\": " << cfg.out_scale
       << ", \"out_zp\": " << cfg.out_zp << ",\n"
       << std::fixed << std::setprecision(4)
       << "  \"res_gain\": " << cfg.res_gain << ", \"rcas_sharpness\": " << cfg.rcas_sharpness
       << ", \"motion_gate_mode\": " << cfg.motion_gate_mode << ", \"wg_size\": " << wg << ",\n"
       << "  \"npu_in_bytes\": " << in_bytes << ", \"npu_out_bytes\": " << out_bytes << ",\n"
       << "  \"compile_load_sec\": " << compile_sec << ",\n"
       << "  \"iters\": " << cfg.iters << ",\n"
       << "  \"sync_0delay\": {\n"
       << "    \"gpu_pre_u8_us\": {\"mean\": " << pre_mean << ", \"p50\": " << pre_p50 << ", \"p95\": " << pre_p95 << ", \"p99\": " << pre_p99 << "},\n"
       << "    \"xdna2_npu_ms\": {\"mean\": " << snpu_mean << ", \"p50\": " << snpu_p50 << ", \"p95\": " << snpu_p95 << ", \"p99\": " << snpu_p99 << "},\n"
       << "    \"gpu_comp_u8_d2s_us\": {\"mean\": " << comp_mean << ", \"p50\": " << comp_p50 << ", \"p95\": " << comp_p95 << ", \"p99\": " << comp_p99 << "},\n"
       << "    \"gpu_total_ms_p50\": " << gpu_total_ms << ",\n"
       << "    \"e2e_ms\": {\"mean\": " << se2e_mean << ", \"p50\": " << se2e_p50 << ", \"p95\": " << se2e_p95 << ", \"p99\": " << se2e_p99 << "},\n"
       << "    \"sustained_fps\": " << sync_fps << "\n"
       << "  },\n"
       << "  \"async_3slot\": {\n"
       << "    \"gpu_combined_us\": {\"mean\": " << agpu_mean << ", \"p50\": " << agpu_p50 << ", \"p95\": " << agpu_p95 << ", \"p99\": " << agpu_p99 << "},\n"
       << "    \"gpu_budget_pct_at_60fps\": " << gpu_budget_pct_60 << ",\n"
       << "    \"xdna2_npu_ms\": {\"mean\": " << anpu_mean << ", \"p50\": " << anpu_p50 << ", \"p95\": " << anpu_p95 << ", \"p99\": " << anpu_p99 << "},\n"
       << "    \"frame_ms\": {\"mean\": " << afrm_mean << ", \"p50\": " << afrm_p50 << ", \"p95\": " << afrm_p95 << ", \"p99\": " << afrm_p99 << "},\n"
       << "    \"sustained_fps\": " << async_fps << "\n"
       << "  }\n"
       << "}\n";

    // Cleanup
    vkDeviceWaitIdle(dev);
    for (int s = 0; s < SLOTS; ++s) {
        vkDestroyBuffer(dev, in_ring[s].buffer, nullptr);
        vkFreeMemory(dev, in_ring[s].memory, nullptr);
        free(in_ring[s].host_ptr);
        vkDestroyBuffer(dev, out_ring[s].buffer, nullptr);
        vkFreeMemory(dev, out_ring[s].memory, nullptr);
        free(out_ring[s].host_ptr);
    }
    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pre_pipe, nullptr);
    vkDestroyPipeline(dev, comp_pipe, nullptr);
    vkDestroyPipelineLayout(dev, pre_pl, nullptr);
    vkDestroyPipelineLayout(dev, comp_pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, pre_dsl, nullptr);
    vkDestroyDescriptorSetLayout(dev, comp_dsl, nullptr);
    vkDestroySampler(dev, sampler, nullptr);
    vkDestroyImageView(dev, src_view, nullptr);
    vkDestroyImageView(dev, dst_view, nullptr);
    vkDestroyImage(dev, src_img, nullptr);
    vkDestroyImage(dev, dst_img, nullptr);
    vkFreeMemory(dev, src_mem, nullptr);
    vkFreeMemory(dev, dst_mem, nullptr);
    vkDestroyBuffer(dev, stage_buf, nullptr);
    vkFreeMemory(dev, stage_mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
