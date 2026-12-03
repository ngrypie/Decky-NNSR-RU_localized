// End-to-End Zero-Copy Radeon 890M Vulkan Compute + AMD XDNA 2 NPU Asynchronous 3-Slot Ring Engine
// Runs natively on Bazzite host (or inside Distrobox), sharing $HOME/Linux-Auto-SR/run/autosr_shm_ring
// via VK_EXT_external_memory_host (4096-byte page aligned, ZERO CPU memcpy!) with autosr_npu_daemon.py.

#include "autosr_ring.h"

#include <vulkan/vulkan.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace autosr;

static std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open SPV: " + path);
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

static void check_vk(VkResult r, const char* msg) {
    if (r != VK_SUCCESS) {
        std::cerr << "Vulkan error " << r << " at " << msg << "\n";
        std::exit(1);
    }
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    }
    return UINT32_MAX;
}

static bool load_ppm_rgba(const std::string& path, uint32_t expected_w, uint32_t expected_h, std::vector<uint8_t>& rgba) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic; uint32_t w = 0, h = 0, mv = 0;
    f >> magic >> w >> h >> mv;
    f.get();
    if (magic != "P6" || w != expected_w || h != expected_h || mv != 255) return false;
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

struct PrePC { uint32_t latent_w, latent_h; };
struct CompOptPC {
    uint32_t dst_w, dst_h, latent_w, latent_h, r_up, d2s_fused;
    float sharpness, res_limit;
};

int main(int argc, char** argv) {
    const std::string base_dir = std::getenv("AUTOSR_BASE_DIR")
        ? std::string(std::getenv("AUTOSR_BASE_DIR"))
        : ((std::getenv("HOME") ? std::string(std::getenv("HOME")) : "/var/home/bazzite") + "/Linux-Auto-SR");
    std::string shm_path = (argc > 1) ? argv[1] : (base_dir + "/run/autosr_shm_ring");
    std::string shader_dir = (argc > 2) ? argv[2] : (base_dir + "/repo/deployment/gamescope/shaders");
    std::string in_ppm = (argc > 3) ? argv[3] : "";
    std::string out_ppm = (argc > 4) ? argv[4] : (base_dir + "/results/hw_rendered_1080p.ppm");
    std::string out_json = (argc > 5) ? argv[5] : (base_dir + "/results/e2e_gfx_npu_pipeline.json");
    int n_frames = (argc > 6) ? std::atoi(argv[6]) : 180;

    const uint32_t src_w = 1280, src_h = 720;
    const uint32_t dst_w = 1920, dst_h = 1080;
    const uint32_t lat_w = 640, lat_h = 360;
    const uint32_t r_up = 3;

    // 1. Open and mmap shared ring buffer created by autosr_npu_daemon.py
    int fd = open(shm_path.c_str(), O_RDWR);
    if (fd < 0) {
        std::cerr << "Failed to open shared ring: " << shm_path << " (start autosr_npu_daemon.py first!)\n";
        return 1;
    }
    void* base_ptr = mmap(nullptr, TOTAL_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base_ptr == MAP_FAILED) {
        std::cerr << "mmap failed!\n"; return 1;
    }
    auto* hdr = reinterpret_cast<RingHeader*>(base_ptr);
    for (int wait_i = 0; wait_i < 600 && hdr->daemon_ready.load() == 0; ++wait_i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (hdr->daemon_ready.load() == 0) {
        std::cerr << "Timed out waiting for NPU daemon_ready!\n"; return 1;
    }
    uint32_t d2s_fused = hdr->d2s_fused;
    std::cout << "[client] Attached to zero-copy ring! d2s_fused=" << d2s_fused << "\n";

    // 2. Initialize Radeon 890M Vulkan device with VK_EXT_external_memory_host + FP16
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "autosr_e2e_client"; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    check_vk(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> pdevs(nd); vkEnumeratePhysicalDevices(inst, &nd, pdevs.data());
    VkPhysicalDevice phys = pdevs[0];
    for (auto d : pdevs) {
        VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d; break;
        }
    }
    VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(phys, &props);
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    std::cout << "[client] GPU: " << props.deviceName << "\n";

    uint32_t qfc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE; f12.shaderInt8 = VK_TRUE;
    const char* ext_name = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = &ext_name;

    VkDevice dev = VK_NULL_HANDLE;
    check_vk(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    VkQueue queue = VK_NULL_HANDLE; vkGetDeviceQueue(dev, qf, 0, &queue);

    // Import each of the 3 ring slots' input & output mmap regions directly into Vulkan (ZERO COPY!)
    auto pfnProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
    VkBuffer slot_in_buf[RING_SLOTS]{}, slot_out_buf[RING_SLOTS]{};
    VkDeviceMemory slot_in_mem[RING_SLOTS]{}, slot_out_mem[RING_SLOTS]{};

    auto import_ptr = [&](void* ptr, size_t sz, VkBuffer& buf, VkDeviceMemory& mem) {
        VkExternalMemoryBufferCreateInfo ebci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ebci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &ebci; bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check_vk(vkCreateBuffer(dev, &bci, nullptr, &buf), "vkCreateBuffer slot");
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryHostPointerPropertiesEXT hpp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        check_vk(pfnProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hpp), "host ptr props");
        uint32_t mt = find_mem(mp, mr.memoryTypeBits & hpp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt == UINT32_MAX) mt = find_mem(mp, mr.memoryTypeBits & hpp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = ptr;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &imp; mai.allocationSize = sz; mai.memoryTypeIndex = mt;
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &mem), "vkAllocateMemory import");
        check_vk(vkBindBufferMemory(dev, buf, mem, 0), "vkBindBufferMemory import");
    };

    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        uint8_t* slot_base = reinterpret_cast<uint8_t*>(base_ptr) + HEADER_BYTES + s * SLOT_STRIDE;
        import_ptr(slot_base, MAX_IN_BYTES, slot_in_buf[s], slot_in_mem[s]);
        import_ptr(slot_base + MAX_IN_BYTES, MAX_OUT_BYTES, slot_out_buf[s], slot_out_mem[s]);
    }
    std::cout << "[client] Imported all 3 ring-buffer slots into RADV via VK_EXT_external_memory_host (ZERO-COPY!)\n";

    // Create 720p source image & 1080p destination image
    auto make_img = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {w, h, 1}; ci.mipLevels = 1; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check_vk(vkCreateImage(dev, &ci, nullptr, &img), "vkCreateImage");
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &mem), "vkAllocateMemory img");
        check_vk(vkBindImageMemory(dev, img, mem, 0), "vkBindImageMemory img");
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check_vk(vkCreateImageView(dev, &vci, nullptr, &view), "vkCreateImageView");
    };
    VkImage src_img, dst_img; VkDeviceMemory src_mem, dst_mem; VkImageView src_view, dst_view;
    make_img(src_w, src_h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, src_img, src_mem, src_view);
    make_img(dst_w, dst_h, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dst_img, dst_mem, dst_view);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler; check_vk(vkCreateSampler(dev, &sci, nullptr, &sampler), "sampler");

    auto build_pipe = [&](const std::string& spv, const std::vector<VkDescriptorSetLayoutBinding>& b, uint32_t pcsz,
                          VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = uint32_t(b.size()); lci.pBindings = b.data();
        check_vk(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &dsl), "dsl");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcsz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        check_vk(vkCreatePipelineLayout(dev, &plci, nullptr, &pl), "pl");
        auto code = load_spv(spv);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4; smci.pCode = code.data();
        VkShaderModule sm; check_vk(vkCreateShaderModule(dev, &smci, nullptr, &sm), "sm");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.layout = pl; cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        check_vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe), "pipe");
        vkDestroyShaderModule(dev, sm, nullptr);
    };
    VkDescriptorSetLayout dsl_pre, dsl_comp; VkPipelineLayout pl_pre, pl_comp; VkPipeline pipe_pre, pipe_comp;
    build_pipe(shader_dir + "/cs_autosr_pre_s2d_opt.comp.spv",
               {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}},
               sizeof(PrePC), dsl_pre, pl_pre, pipe_pre);
    build_pipe(shader_dir + "/cs_autosr_composite_opt.comp.spv",
               {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}},
               sizeof(CompOptPC), dsl_comp, pl_comp, pipe_comp);

    VkDescriptorPoolSize dps[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 16; dpci.poolSizeCount = 3; dpci.pPoolSizes = dps;
    VkDescriptorPool dpool; check_vk(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool), "dpool");

    VkDescriptorSet ds_pre[RING_SLOTS]{}, ds_comp[RING_SLOTS]{};
    VkDescriptorImageInfo ii_src{sampler, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_dst{VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL};
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        VkDescriptorSetAllocateInfo ai1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl_pre};
        VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl_comp};
        check_vk(vkAllocateDescriptorSets(dev, &ai1, &ds_pre[s]), "ds_pre");
        check_vk(vkAllocateDescriptorSets(dev, &ai2, &ds_comp[s]), "ds_comp");
        VkDescriptorBufferInfo bi_in{slot_in_buf[s], 0, MAX_IN_BYTES};
        VkDescriptorBufferInfo bi_out{slot_out_buf[s], 0, MAX_OUT_BYTES};
        VkWriteDescriptorSet w[5]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_pre[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_src};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_pre[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_in};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_comp[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_src};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_comp[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_out};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_comp[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_dst};
        vkUpdateDescriptorSets(dev, 5, w, 0, nullptr);
    }

    // Load 720p input image (real game PPM if provided, else synthetic crisp HUD+edges pattern)
    std::vector<uint8_t> src_rgba;
    if (in_ppm.empty() || !load_ppm_rgba(in_ppm, src_w, src_h, src_rgba)) {
        src_rgba.resize(size_t(src_w) * src_h * 4);
        for (uint32_t y = 0; y < src_h; ++y) {
            for (uint32_t x = 0; x < src_w; ++x) {
                size_t o = (size_t(y) * src_w + x) * 4;
                src_rgba[o + 0] = uint8_t((x * 255) / src_w);
                src_rgba[o + 1] = uint8_t((y * 255) / src_h);
                src_rgba[o + 2] = uint8_t(((x / 16 + y / 16) % 2) ? 200 : 40);
                src_rgba[o + 3] = 255;
            }
        }
    }

    // Upload & readback staging buffer
    size_t max_stage = size_t(dst_w) * dst_h * 4;
    VkBuffer st_buf; VkDeviceMemory st_mem;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = max_stage; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        check_vk(vkCreateBuffer(dev, &bci, nullptr, &st_buf), "st_buf");
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, st_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &st_mem), "st_mem");
        check_vk(vkBindBufferMemory(dev, st_buf, st_mem, 0), "bind st");
        void* p = nullptr; vkMapMemory(dev, st_mem, 0, src_rgba.size(), 0, &p);
        std::memcpy(p, src_rgba.data(), src_rgba.size());
        vkUnmapMemory(dev, st_mem);
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool; check_vk(vkCreateCommandPool(dev, &cpci, nullptr, &cpool), "cpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd; check_vk(vkAllocateCommandBuffers(dev, &cbai, &cmd), "cmd");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; check_vk(vkCreateFence(dev, &fci, nullptr, &fence), "fence");
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 4, 0};
    VkQueryPool qpool; check_vk(vkCreateQueryPool(dev, &qpci, nullptr, &qpool), "qpool");

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

    auto barrier_img = [&](VkImage img, VkImageLayout ol, VkImageLayout nl, VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = ol; b.newLayout = nl; b.image = img; b.srcAccessMask = sa; b.dstAccessMask = da;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    // Initial upload
    vkBeginCommandBuffer(cmd, &cbbi);
    barrier_img(src_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {src_w, src_h, 1};
    vkCmdCopyBufferToImage(cmd, st_buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    barrier_img(src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    barrier_img(dst_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkEndCommandBuffer(cmd);
    check_vk(vkQueueSubmit(queue, 1, &si, fence), "upload submit");
    check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "upload wait");

    PrePC ppc{lat_w, lat_h};
    CompOptPC cpc{dst_w, dst_h, lat_w, lat_h, r_up, d2s_fused, 1.0f, 0.5f};

    // === MODE 1: Synchronous Inline E2E (GPU pre_s2d -> XDNA 2 NPU -> GPU composite) ===
    std::vector<double> sync_e2e_ms, sync_gpu_us, sync_npu_ms;
    for (int i = 0; i < 40; ++i) {
        uint32_t s = uint32_t(i % RING_SLOTS);
        auto t0 = std::chrono::steady_clock::now();

        vkResetFences(dev, 1, &fence); vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdResetQueryPool(cmd, qpool, 0, 4);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_pre, 0, 1, &ds_pre[s], 0, nullptr);
        vkCmdPushConstants(cmd, pl_pre, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDispatch(cmd, (lat_w + 7) / 8, (lat_h + 7) / 8, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
        vkEndCommandBuffer(cmd);
        check_vk(vkQueueSubmit(queue, 1, &si, fence), "pre");
        check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "pre wait");

        // Signal NPU daemon via zero-copy ring!
        hdr->slots[s].frame_id.store(uint64_t(i + 1));
        hdr->slots[s].state.store(1);
        while (hdr->slots[s].state.load() != 3) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        // Composite on Radeon 890M!
        vkResetFences(dev, 1, &fence); vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_comp);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_comp, 0, 1, &ds_comp[s], 0, nullptr);
        vkCmdPushConstants(cmd, pl_comp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
        vkCmdDispatch(cmd, (dst_w + 7) / 8, (dst_h + 7) / 8, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 3);
        vkEndCommandBuffer(cmd);
        check_vk(vkQueueSubmit(queue, 1, &si, fence), "comp");
        check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "comp wait");

        auto t1 = std::chrono::steady_clock::now();
        if (i >= 5) {
            uint64_t ts[4]{};
            vkGetQueryPoolResults(dev, qpool, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double gpu_u = ((ts[1] - ts[0]) + (ts[3] - ts[2])) * props.limits.timestampPeriod / 1000.0;
            sync_gpu_us.push_back(gpu_u);
            sync_npu_ms.push_back(hdr->slots[s].npu_infer_ms);
            sync_e2e_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    // Dump the real hardware-upscaled 1920x1080 image from Radeon 890M + XDNA 2 NPU!
    if (!out_ppm.empty()) {
        vkResetFences(dev, 1, &fence); vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        barrier_img(dst_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy rbic{};
        rbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rbic.imageExtent = {dst_w, dst_h, 1};
        vkCmdCopyImageToBuffer(cmd, dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st_buf, 1, &rbic);
        barrier_img(dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkEndCommandBuffer(cmd);
        check_vk(vkQueueSubmit(queue, 1, &si, fence), "readback");
        check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "readback wait");
        uint8_t* p = nullptr; vkMapMemory(dev, st_mem, 0, max_stage, 0, reinterpret_cast<void**>(&p));
        std::ofstream pf(out_ppm, std::ios::binary);
        pf << "P6\n" << dst_w << " " << dst_h << "\n255\n";
        std::vector<uint8_t> rgb(size_t(dst_w) * dst_h * 3);
        for (size_t k = 0; k < size_t(dst_w) * dst_h; ++k) {
            rgb[k * 3 + 0] = p[k * 4 + 0];
            rgb[k * 3 + 1] = p[k * 4 + 1];
            rgb[k * 3 + 2] = p[k * 4 + 2];
        }
        pf.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
        vkUnmapMemory(dev, st_mem);
    }

    // === MODE 2: Asynchronous 3-Slot Pipelined Overlap (Zero GPU Stall, 60-120+ FPS target!) ===
    uint64_t npu_before = hdr->npu_frames_completed.load();
    auto ta0 = std::chrono::steady_clock::now();
    std::vector<double> async_gpu_frame_ms;
    for (int f = 0; f < n_frames; ++f) {
        auto tf0 = std::chrono::steady_clock::now();
        // Pick a free/done slot not currently being read by NPU
        uint32_t wr_slot = uint32_t(f % RING_SLOTS);
        if (hdr->slots[wr_slot].state.load() == 2) wr_slot = uint32_t((f + 1) % RING_SLOTS);
        int32_t rd_slot = hdr->latest_done_slot.load();
        if (rd_slot < 0) rd_slot = 0;

        vkResetFences(dev, 1, &fence); vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        // Submit pre_s2d (frame N) + composite (latest NPU-completed frame N-1) in ONE single GPU submission!
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_pre, 0, 1, &ds_pre[wr_slot], 0, nullptr);
        vkCmdPushConstants(cmd, pl_pre, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDispatch(cmd, (lat_w + 7) / 8, (lat_h + 7) / 8, 1);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_comp);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_comp, 0, 1, &ds_comp[rd_slot], 0, nullptr);
        vkCmdPushConstants(cmd, pl_comp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
        vkCmdDispatch(cmd, (dst_w + 7) / 8, (dst_h + 7) / 8, 1);
        vkEndCommandBuffer(cmd);

        check_vk(vkQueueSubmit(queue, 1, &si, fence), "async submit");
        check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "async wait");

        // Publish wr_slot to NPU without stalling GPU!
        hdr->slots[wr_slot].frame_id.store(uint64_t(1000 + f));
        hdr->slots[wr_slot].state.store(1);

        auto tf1 = std::chrono::steady_clock::now();
        async_gpu_frame_ms.push_back(std::chrono::duration<double, std::milli>(tf1 - tf0).count());
        // Pace lightly at ~60 FPS (16.67ms) vs uncapped: let's measure uncapped max throughput!
    }
    auto ta1 = std::chrono::steady_clock::now();
    uint64_t npu_done_during_async = hdr->npu_frames_completed.load() - npu_before;
    double async_total_s = std::chrono::duration<double>(ta1 - ta0).count();

    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    auto p95 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[(v.size() * 95) / 100]; };

    double e2e_p50 = med(sync_e2e_ms), npu_p50 = med(sync_npu_ms), gpu_p50_us = med(sync_gpu_us);
    double async_gpu_p50 = med(async_gpu_frame_ms), async_fps = double(n_frames) / async_total_s;
    double npu_sustained_fps = double(npu_done_during_async) / async_total_s;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n=== END-TO-END LIVE HARDWARE RESULTS (Radeon 890M + XDNA 2 NPU) ===\n";
    std::cout << "[Sync Inline Mode]   E2E p50=" << e2e_p50 << " ms | NPU p50=" << npu_p50
              << " ms | GPU AutoSR Shaders p50=" << (gpu_p50_us / 1000.0) << " ms (" << std::setprecision(1) << gpu_p50_us << " us)\n";
    std::cout << std::setprecision(3)
              << "[Async 3-Slot Mode]  GPU Uncapped Frame Time p50=" << async_gpu_p50 << " ms (" << std::setprecision(1) << async_fps
              << " FPS) | Concurrent NPU Completed=" << npu_done_during_async << " frames (" << npu_sustained_fps << " NPU FPS)\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << "{\n"
           << "  \"gpu\": \"" << props.deviceName << "\",\n"
           << "  \"zero_copy_vk_ext_external_memory_host\": true,\n"
           << "  \"d2s_fused_on_gpu\": " << (d2s_fused ? "true" : "false") << ",\n"
           << "  \"sync_e2e_p50_ms\": " << e2e_p50 << ",\n"
           << "  \"sync_npu_p50_ms\": " << npu_p50 << ",\n"
           << "  \"sync_gpu_shaders_p50_us\": " << gpu_p50_us << ",\n"
           << "  \"async_gpu_frame_p50_ms\": " << async_gpu_p50 << ",\n"
           << "  \"async_gpu_p95_ms\": " << p95(async_gpu_frame_ms) << ",\n"
           << "  \"async_gpu_uncapped_fps\": " << async_fps << ",\n"
           << "  \"async_npu_completed_frames\": " << npu_done_during_async << ",\n"
           << "  \"async_npu_sustained_fps\": " << npu_sustained_fps << "\n"
           << "}\n";
    }

    munmap(base_ptr, TOTAL_SHM_BYTES);
    close(fd);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
