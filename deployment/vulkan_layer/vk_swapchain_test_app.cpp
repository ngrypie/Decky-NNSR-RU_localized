// X11 + Vulkan Swapchain Test & Frame-Pacing Benchmark App for VK_LAYER_LINUX_autosr (1280x720 -> 1920x1080)
// Supports:
//   --pipelined       : 3 frames in flight (per-frame cmd/sem/fence, ZERO per-frame vkQueueWaitIdle!)
//   --srgb            : VK_FORMAT_B8G8R8A8_SRGB + VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR + _SRGB VkImageView
//   --rgb10a2         : VK_FORMAT_A2B10G10R10_UNORM_PACK32 (fmt=64, UE5 DX12 default 10-bit SDR format!)
//   --recreate-midway : Live vkCreateSwapchainKHR(..., oldSwapchain) mid-run BEFORE destroying oldSwapchain
//   --gipa-only       : Resolve swapchain/present device procs via vkGetInstanceProcAddr(inst, ...)
//   --win-720p        : Create centered 1280x720+320+180 X11 window (matches Proton 720p Windowed/Fullscreen)
//   --target-fps <F>  : High-precision steady_clock frame pacer (for 45/60/90/120 FPS VRR sweeps on Ally X)
//   --present-mode <m>: fifo (default), mailbox, or immediate (for uncapped --target-fps 0 benchmarks)

#define VK_USE_PLATFORM_XLIB_KHR
#include <vulkan/vulkan.h>
#include <X11/Xlib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#define VK_CHECK(expr)                                                               \
    do {                                                                             \
        VkResult _r = (expr);                                                        \
        if (_r != VK_SUCCESS && _r != VK_SUBOPTIMAL_KHR) {                           \
            std::cerr << "[APP FATAL] " << #expr << " -> " << _r << " L" << __LINE__ << "\n"; \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

static bool load_ppm_bgra(const std::string& path, uint32_t w, uint32_t h, std::vector<uint8_t>& bgra) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    uint32_t pw = 0, ph = 0, maxv = 0;
    f >> magic >> pw >> ph >> maxv;
    f.get();
    if (magic != "P6" || pw != w || ph != h) return false;
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    f.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
    bgra.resize(size_t(w) * h * 4);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bgra[i * 4 + 0] = rgb[i * 3 + 2]; // B
        bgra[i * 4 + 1] = rgb[i * 3 + 1]; // G
        bgra[i * 4 + 2] = rgb[i * 3 + 0]; // R
        bgra[i * 4 + 3] = 255;
    }
    return true;
}

int main(int argc, char** argv) {
    std::string in_ppm;
    int n_frames = 10;
    bool pipelined = false;
    bool use_srgb = false;
    bool use_rgb10a2 = false;
    bool recreate_midway = false;
    bool gipa_only = false;
    bool win_720p = false;
    double target_fps = 0.0;
    std::string req_present_mode = "fifo";

    int pos_idx = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pipelined") pipelined = true;
        else if (a == "--srgb") use_srgb = true;
        else if (a == "--rgb10a2") use_rgb10a2 = true;
        else if (a == "--recreate-midway") recreate_midway = true;
        else if (a == "--gipa-only") gipa_only = true;
        else if (a == "--win-720p") win_720p = true;
        else if (a == "--target-fps" && i + 1 < argc) target_fps = std::atof(argv[++i]);
        else if (a == "--present-mode" && i + 1 < argc) req_present_mode = argv[++i];
        else {
            if (pos_idx == 0) in_ppm = a;
            else if (pos_idx == 1) n_frames = std::atoi(a.c_str());
            pos_idx++;
        }
    }

    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) { std::cerr << "[APP] XOpenDisplay failed (run under xvfb-run)\n"; return 1; }
    Window win = win_720p
        ? XCreateSimpleWindow(dpy, DefaultRootWindow(dpy), 320, 180, 1280, 720, 0, 0, 0)
        : XCreateSimpleWindow(dpy, DefaultRootWindow(dpy), 0, 0, 1920, 1080, 0, 0, 0);
    XMapWindow(dpy, win);
    XSync(dpy, False);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "AutoSR_SwapchainTest", 1, "Test", 1, VK_API_VERSION_1_2};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XLIB_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 2, inst_exts};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    VkXlibSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR, nullptr, 0, dpy, win};
    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateXlibSurfaceKHR(inst, &sci, nullptr, &surf));

    uint32_t pdc = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pdc, nullptr));
    std::vector<VkPhysicalDevice> pds(pdc);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pdc, pds.data()));
    VkPhysicalDevice pd = pds[0];

    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps));
    std::cout << "[APP] SurfaceCapabilities currentExtent=" << caps.currentExtent.width
              << "x" << caps.currentExtent.height << "\n";
    if (caps.currentExtent.width != 1280 || caps.currentExtent.height != 720) {
        std::cerr << "[APP ERROR] Expected VK_LAYER_LINUX_autosr to virtualize 1920x1080 -> 1280x720!\n";
        return 2;
    }

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; ++i) {
        VkBool32 sup = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surf, &sup);
        if (sup) { qf = i; break; }
    }

    // Check optional VK_KHR_swapchain_mutable_format when --srgb is requested
    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    bool has_mutable_swapchain = false;
    if (use_srgb) {
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> avail(ec);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, avail.data());
        for (const auto& e : avail) {
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME) == 0) {
                has_mutable_swapchain = true;
                dev_exts.push_back(VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME);
                break;
            }
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, uint32_t(dev_exts.size()), dev_exts.data(), nullptr};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // Optional --gipa-only resolution path to verify Vulkan Loader Layer contract for vkGetInstanceProcAddr!
    PFN_vkCreateSwapchainKHR fnCreateSwapchain = vkCreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR fnDestroySwapchain = vkDestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR fnGetSwapchainImages = vkGetSwapchainImagesKHR;
    PFN_vkQueuePresentKHR fnQueuePresent = vkQueuePresentKHR;
    if (gipa_only) {
        fnCreateSwapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(vkGetInstanceProcAddr(inst, "vkCreateSwapchainKHR"));
        fnDestroySwapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(vkGetInstanceProcAddr(inst, "vkDestroySwapchainKHR"));
        fnGetSwapchainImages = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(vkGetInstanceProcAddr(inst, "vkGetSwapchainImagesKHR"));
        fnQueuePresent = reinterpret_cast<PFN_vkQueuePresentKHR>(vkGetInstanceProcAddr(inst, "vkQueuePresentKHR"));
    }

    VkFormat sw_fmt = use_rgb10a2 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                                  : (use_srgb ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM);
    VkFormat fmt_list[2] = {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB};
    VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2, fmt_list};

    // Select present mode with safe fallback against supported surface modes
    uint32_t pm_cnt = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &pm_cnt, nullptr);
    std::vector<VkPresentModeKHR> avail_pms(pm_cnt);
    if (pm_cnt > 0) vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &pm_cnt, avail_pms.data());
    auto has_pm = [&](VkPresentModeKHR m) {
        return std::find(avail_pms.begin(), avail_pms.end(), m) != avail_pms.end();
    };
    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
    if (req_present_mode == "immediate") {
        if (has_pm(VK_PRESENT_MODE_IMMEDIATE_KHR)) chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (has_pm(VK_PRESENT_MODE_MAILBOX_KHR)) chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
    } else if (req_present_mode == "mailbox") {
        if (has_pm(VK_PRESENT_MODE_MAILBOX_KHR)) chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
        else if (has_pm(VK_PRESENT_MODE_IMMEDIATE_KHR)) chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    const char* chosen_pm_name = (chosen_pm == VK_PRESENT_MODE_IMMEDIATE_KHR) ? "immediate"
                               : (chosen_pm == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : "fifo");

    auto make_swapchain = [&](VkSwapchainKHR old_sc, std::vector<VkImage>& out_imgs, std::vector<VkImageView>& out_views) -> VkSwapchainKHR {
        VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        if (use_srgb && !use_rgb10a2 && has_mutable_swapchain) {
            swci.pNext = &flci;
            swci.flags = VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
        }
        swci.surface = surf;
        swci.minImageCount = std::max(3u, caps.minImageCount);
        swci.imageFormat = sw_fmt;
        swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        swci.imageExtent = {1280, 720};
        swci.imageArrayLayers = 1;
        swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        swci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        swci.presentMode = chosen_pm;
        swci.clipped = VK_TRUE;
        swci.oldSwapchain = old_sc;

        VkSwapchainKHR sc = VK_NULL_HANDLE;
        VK_CHECK(fnCreateSwapchain(dev, &swci, nullptr, &sc));

        uint32_t ic = 0;
        VK_CHECK(fnGetSwapchainImages(dev, sc, &ic, nullptr));
        out_imgs.resize(ic);
        VK_CHECK(fnGetSwapchainImages(dev, sc, &ic, out_imgs.data()));
        out_views.clear();
        if (use_srgb) {
            // Explicitly create _SRGB VkImageView on virtual images (validates MUTABLE_FORMAT_BIT for DXVK/VKD3D-Proton!)
            for (VkImage im : out_imgs) {
                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = im;
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = VK_FORMAT_B8G8R8A8_SRGB;
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkImageView iv = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &iv));
                out_views.push_back(iv);
            }
        }
        return sc;
    };

    std::vector<VkImage> imgs;
    std::vector<VkImageView> views;
    VkSwapchainKHR swapchain = make_swapchain(VK_NULL_HANDLE, imgs, views);
    std::cout << "[APP] Got " << imgs.size() << " virtual 1280x720 swapchain images"
              << " (fmt=" << (use_rgb10a2 ? "A2B10G10R10_UNORM_PACK32" : (use_srgb ? "B8G8R8A8_SRGB" : "B8G8R8A8_UNORM"))
              << ", pipelined=" << (pipelined ? "3-in-flight" : "serial")
              << ", present_mode=" << chosen_pm_name
              << ", gipa_only=" << (gipa_only ? "1" : "0") << ")\n";

    // Prepare 1280x720 staging buffer from real game PPM
    std::vector<uint8_t> bgra;
    if (in_ppm.empty() || !load_ppm_bgra(in_ppm, 1280, 720, bgra)) {
        bgra.resize(1280ULL * 720 * 4, 180);
    }
    if (use_rgb10a2) {
        for (size_t i = 0; i < 1280ULL * 720; ++i) {
            uint32_t b10 = (uint32_t(bgra[i * 4 + 0]) * 1023u + 127u) / 255u;
            uint32_t g10 = (uint32_t(bgra[i * 4 + 1]) * 1023u + 127u) / 255u;
            uint32_t r10 = (uint32_t(bgra[i * 4 + 2]) * 1023u + 127u) / 255u;
            uint32_t packed = (3u << 30) | (b10 << 20) | (g10 << 10) | r10;
            std::memcpy(&bgra[i * 4], &packed, 4);
        }
    }

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBuffer sbuf = VK_NULL_HANDLE;
    VkDeviceMemory smem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bgra.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &sbuf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, sbuf, &mr);
    uint32_t mt = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &smem));
    VK_CHECK(vkBindBufferMemory(dev, sbuf, smem, 0));
    void* p = nullptr;
    VK_CHECK(vkMapMemory(dev, smem, 0, bgra.size(), 0, &p));
    std::memcpy(p, bgra.data(), bgra.size());
    vkUnmapMemory(dev, smem);

    constexpr int MAX_IN_FLIGHT = 3;
    const int n_slots = pipelined ? MAX_IN_FLIGHT : 1;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));

    std::vector<VkCommandBuffer> cmds(size_t(n_slots), VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, uint32_t(n_slots)};
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds.data()));

    std::vector<VkSemaphore> sem_acq(size_t(n_slots), VK_NULL_HANDLE);
    std::vector<VkSemaphore> sem_ren(size_t(n_slots), VK_NULL_HANDLE);
    std::vector<VkFence> fences(size_t(n_slots), VK_NULL_HANDLE);
    VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    for (int i = 0; i < n_slots; ++i) {
        VK_CHECK(vkCreateSemaphore(dev, &smci, nullptr, &sem_acq[size_t(i)]));
        VK_CHECK(vkCreateSemaphore(dev, &smci, nullptr, &sem_ren[size_t(i)]));
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fences[size_t(i)]));
    }

    auto bench_start_tp = std::chrono::steady_clock::now();
    auto next_frame_tp = bench_start_tp;
    const auto frame_period = (target_fps > 0.1)
        ? std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps))
        : std::chrono::steady_clock::duration::zero();

    for (int f = 0; f < n_frames; ++f) {
        if (recreate_midway && f == (n_frames / 2)) {
            std::cout << "[APP] Recreating swapchain midway with oldSwapchain BEFORE destroying oldSwapchain...\n" << std::flush;
            vkDeviceWaitIdle(dev);
            VkSwapchainKHR old_sc = swapchain;
            std::vector<VkImageView> old_views = std::move(views);
            swapchain = make_swapchain(old_sc, imgs, views);
            for (VkImageView iv : old_views) vkDestroyImageView(dev, iv, nullptr);
            fnDestroySwapchain(dev, old_sc, nullptr);
            std::cout << "[APP] Live oldSwapchain recreation succeeded!\n" << std::flush;
        }

        const size_t fi = size_t(f % n_slots);
        if (pipelined) {
            VK_CHECK(vkWaitForFences(dev, 1, &fences[fi], VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(dev, 1, &fences[fi]));
        }

        uint32_t idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_acq[fi], VK_NULL_HANDLE, &idx));

        VkCommandBuffer cmd = cmds[fi];
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {1280, 720, 1};
        vkCmdCopyBufferToImage(cmd, sbuf, imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, imgs[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 1, &sem_acq[fi], &ws, 1, &cmd, 1, &sem_ren[fi]};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, pipelined ? fences[fi] : VK_NULL_HANDLE));

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &sem_ren[fi], 1, &swapchain, &idx, nullptr};
        VK_CHECK(fnQueuePresent(queue, &pi));

        if (!pipelined) {
            vkQueueWaitIdle(queue);
        }
        if (target_fps > 0.1) {
            next_frame_tp += frame_period;
            auto now = std::chrono::steady_clock::now();
            if (next_frame_tp > now) {
                std::this_thread::sleep_until(next_frame_tp);
            } else {
                next_frame_tp = now;
            }
        }
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - bench_start_tp).count();
    double avg_fps = (elapsed_s > 0.0) ? (double(n_frames) / elapsed_s) : 0.0;
    std::cout << "[APP] Successfully presented " << n_frames << " frames through VK_LAYER_LINUX_autosr!\n";
    std::cout << "[APP] Summary: frames=" << n_frames << " elapsed_s=" << elapsed_s
              << " avg_fps=" << avg_fps << " present_mode=" << chosen_pm_name << "\n";
    vkDeviceWaitIdle(dev);
    for (int i = 0; i < n_slots; ++i) {
        vkDestroyFence(dev, fences[size_t(i)], nullptr);
        vkDestroySemaphore(dev, sem_acq[size_t(i)], nullptr);
        vkDestroySemaphore(dev, sem_ren[size_t(i)], nullptr);
    }
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, sbuf, nullptr);
    vkFreeMemory(dev, smem, nullptr);
    for (VkImageView iv : views) vkDestroyImageView(dev, iv, nullptr);
    fnDestroySwapchain(dev, swapchain, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surf, nullptr);
    vkDestroyInstance(inst, nullptr);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    return 0;
}
