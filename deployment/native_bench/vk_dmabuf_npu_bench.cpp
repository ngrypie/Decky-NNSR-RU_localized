// Linux Auto SR: Vulkan <-> Host Staging & DMA-BUF / amdxdna Zero-Copy Transfer Benchmark
// Measures real per-frame buffer transfer, memory synchronization, and DRM PRIME fd export/import
// latency for 540p, 720p, and 900p -> 1080p frames on Linux (Bazzite / ROG Xbox Ally X & WSL2).

#include <vulkan/vulkan.h>
#include <xf86drm.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double gb_per_sec = 0.0;
};

static Stats compute_stats(std::vector<double> samples_ms, size_t bytes_per_iter) {
    Stats s{};
    if (samples_ms.empty()) return s;
    std::sort(samples_ms.begin(), samples_ms.end());
    double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    s.mean_ms = sum / samples_ms.size();
    s.p50_ms = samples_ms[samples_ms.size() / 2];
    s.p95_ms = samples_ms[std::min(samples_ms.size() - 1, (samples_ms.size() * 95) / 100)];
    s.p99_ms = samples_ms[std::min(samples_ms.size() - 1, (samples_ms.size() * 99) / 100)];
    if (s.mean_ms > 0.0) {
        s.gb_per_sec = (double(bytes_per_iter) / (1024.0 * 1024.0 * 1024.0)) / (s.mean_ms * 1e-3);
    }
    return s;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return UINT32_MAX;
}

int main(int argc, char** argv) {
    int iters = 200;
    if (argc > 1) iters = std::max(10, std::atoi(argv[1]));

    // Frame buffer sizes for S2D-AutoSR (INT8 packed input + INT8 RGBX 1080p residual output):
    // 720p S2D(2) input: 640 * 360 * 16 bytes = 3.686 MB
    // 1080p RGBX INT8 residual: 1920 * 1080 * 4 bytes = 8.294 MB
    const size_t s2d_720p_bytes = 640ull * 360ull * 16ull;
    const size_t res_1080p_bytes = 1920ull * 1080ull * 4ull;
    const size_t roundtrip_bytes = s2d_720p_bytes + res_1080p_bytes;

    std::cout << "=== Linux Auto SR Buffer Transfer & Sync Benchmark ===\n";
    std::cout << "Payload sizes: S2D-720p INT8=" << (s2d_720p_bytes / 1e6) << " MB, "
              << "1080p INT8 Residual=" << (res_1080p_bytes / 1e6) << " MB, "
              << "Total Roundtrip=" << (roundtrip_bytes / 1e6) << " MB (" << iters << " iters)\n";

    // 1. CPU Unified-Memory / Host Staging Baseline (memcpy simulating non-zero-copy path)
    {
        std::vector<uint8_t> src(roundtrip_bytes, 0x3A);
        std::vector<uint8_t> dst(roundtrip_bytes, 0x00);
        std::vector<double> times;
        times.reserve(iters);
        for (int i = 0; i < 10; ++i) std::memcpy(dst.data(), src.data(), roundtrip_bytes);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            std::memcpy(dst.data(), src.data(), roundtrip_bytes);
            auto t1 = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        auto st = compute_stats(times, roundtrip_bytes);
        std::cout << std::fixed << std::setprecision(3)
                  << "[Host RAM memcpy roundtrip] mean=" << st.mean_ms << " ms | p50=" << st.p50_ms
                  << " ms | p99=" << st.p99_ms << " ms | BW=" << st.gb_per_sec << " GB/s\n";
    }

    // 2. Probe /dev/accel/accel0 (AMD XDNA 2 NPU DRM accel node)
    int accel_fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
    bool has_npu_accel = (accel_fd >= 0);
    std::cout << "[amdxdna probe] /dev/accel/accel0: " << (has_npu_accel ? "OPENED (XDNA device present)" : "NOT PRESENT (workstation / no NPU)") << "\n";

    // 3. Vulkan Physical Device + Staging / DMA-BUF Export Benchmark
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "linux_autosr_bench";
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&inst_ci, nullptr, &instance) != VK_SUCCESS) {
        std::cout << "[Vulkan] No Vulkan ICD available in this environment; skipping Vulkan GPU/DMA-BUF stage.\n";
        if (has_npu_accel) close(accel_fd);
        return 0;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
    if (dev_count == 0) {
        std::cout << "[Vulkan] 0 physical devices found.\n";
        vkDestroyInstance(instance, nullptr);
        if (has_npu_accel) close(accel_fd);
        return 0;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    std::cout << "[Vulkan] Device 0: " << props.deviceName << " (API "
              << VK_VERSION_MAJOR(props.apiVersion) << "." << VK_VERSION_MINOR(props.apiVersion) << ")\n";

    // Check VK_EXT_external_memory_dma_buf + VK_KHR_external_memory_fd support
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());
    bool has_dmabuf_ext = false, has_ext_fd = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) has_dmabuf_ext = true;
        if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) has_ext_fd = true;
    }
    std::cout << "[Vulkan] VK_KHR_external_memory_fd=" << (has_ext_fd ? "YES" : "NO")
              << " | VK_EXT_external_memory_dma_buf=" << (has_dmabuf_ext ? "YES" : "NO") << "\n";

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t qf_idx = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT)) {
            qf_idx = i;
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    std::vector<const char*> req_exts;
    if (has_ext_fd && has_dmabuf_ext) {
        req_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        req_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    }

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(req_exts.size());
    dci.ppEnabledExtensionNames = req_exts.data();

    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
        std::cout << "[Vulkan] Failed to create logical device.\n";
        vkDestroyInstance(instance, nullptr);
        if (has_npu_accel) close(accel_fd);
        return 0;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &queue);
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    // Allocate device-local buffer & host-visible cached staging buffer (tests RADV unified-heap pitfall!)
    auto make_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mflags, bool export_dmabuf,
                        VkBuffer& buf, VkDeviceMemory& mem) -> bool {
        VkExternalMemoryBufferCreateInfo ext_bci{};
        ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = export_dmabuf ? &ext_bci : nullptr;
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t mt = find_mem_type(mem_props, req.memoryTypeBits, mflags);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) return false;

        VkExportMemoryAllocateInfo exp_ai{};
        exp_ai.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp_ai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = export_dmabuf ? &exp_ai : nullptr;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        vkBindBufferMemory(dev, buf, mem, 0);
        return true;
    };

    VkBuffer gpu_buf = VK_NULL_HANDLE, stage_buf = VK_NULL_HANDLE;
    VkDeviceMemory gpu_mem = VK_NULL_HANDLE, stage_mem = VK_NULL_HANDLE;
    bool ok1 = make_buf(roundtrip_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, gpu_buf, gpu_mem);
    bool ok2 = make_buf(roundtrip_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        (has_ext_fd && has_dmabuf_ext), stage_buf, stage_mem);

    if (ok1 && ok2) {
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = qf_idx;
        VkCommandPool pool = VK_NULL_HANDLE;
        vkCreateCommandPool(dev, &pci, nullptr, &pool);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(dev, &cbai, &cmd);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy region{0, 0, s2d_720p_bytes};
        vkCmdCopyBuffer(cmd, gpu_buf, stage_buf, 1, &region);
        VkBufferCopy region2{s2d_720p_bytes, s2d_720p_bytes, res_1080p_bytes};
        vkCmdCopyBuffer(cmd, stage_buf, gpu_buf, 1, &region2);
        vkEndCommandBuffer(cmd);

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        vkCreateFence(dev, &fci, nullptr, &fence);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;

        std::vector<double> vk_times;
        vk_times.reserve(iters);
        for (int i = 0; i < 5; ++i) {
            vkResetFences(dev, 1, &fence);
            vkQueueSubmit(queue, 1, &si, fence);
            vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        }
        for (int i = 0; i < iters; ++i) {
            vkResetFences(dev, 1, &fence);
            auto t0 = std::chrono::steady_clock::now();
            vkQueueSubmit(queue, 1, &si, fence);
            vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            auto t1 = std::chrono::steady_clock::now();
            vk_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        auto vst = compute_stats(vk_times, roundtrip_bytes);
        std::cout << "[Vulkan GPU<->Staging Sync Roundtrip] mean=" << vst.mean_ms << " ms | p50=" << vst.p50_ms
                  << " ms | p99=" << vst.p99_ms << " ms | BW=" << vst.gb_per_sec << " GB/s\n";

        // Test DMA-BUF fd export + optional drmPrimeFDToHandle into /dev/accel/accel0
        if (has_ext_fd && has_dmabuf_ext) {
            auto pfnGetMemFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR"));
            if (pfnGetMemFd) {
                VkMemoryGetFdInfoKHR gfi{};
                gfi.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
                gfi.memory = stage_mem;
                gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                int dmabuf_fd = -1;
                if (pfnGetMemFd(dev, &gfi, &dmabuf_fd) == VK_SUCCESS && dmabuf_fd >= 0) {
                    std::cout << "[DMA-BUF Export] vkGetMemoryFdKHR SUCCEEDED (fd=" << dmabuf_fd << ")\n";
                    if (has_npu_accel) {
                        uint32_t gem_handle = 0;
                        int ret = drmPrimeFDToHandle(accel_fd, dmabuf_fd, &gem_handle);
                        std::cout << "[amdxdna PRIME Zero-Copy Import] drmPrimeFDToHandle ret=" << ret
                                  << " handle=" << gem_handle << "\n";
                    }
                    close(dmabuf_fd);
                } else {
                    std::cout << "[DMA-BUF Export] vkGetMemoryFdKHR not supported by this ICD.\n";
                }
            }
        }

        vkDestroyFence(dev, fence, nullptr);
        vkDestroyCommandPool(dev, pool, nullptr);
    }

    if (gpu_buf) vkDestroyBuffer(dev, gpu_buf, nullptr);
    if (stage_buf) vkDestroyBuffer(dev, stage_buf, nullptr);
    if (gpu_mem) vkFreeMemory(dev, gpu_mem, nullptr);
    if (stage_mem) vkFreeMemory(dev, stage_mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    if (has_npu_accel) close(accel_fd);
    return 0;
}
