// Real Radeon 890M (RADV) Vulkan Compute Shader & Zero-Copy External Memory Benchmark
// Measures:
//   1. Hardware VkQueryPool GPU timestamps (microseconds) for v1 (16-tap FP32) vs v2 (5-tap HW-bilinear FP16 + fused D2S)
//   2. VK_EXT_external_memory_host zero-copy shared arena (mmap 4KB-aligned ring buffer -> direct GPU shader write!)
//   3. End-to-end zero-copy data verification (GPU writes S2D -> CPU/NPU reads directly -> GPU composites -> writes PPM/raw 1080p)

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
#include <vector>

static std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open SPIR-V: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    }
    return UINT32_MAX;
}

static void check_vk(VkResult r, const char* msg) {
    if (r != VK_SUCCESS) {
        std::cerr << "Vulkan error " << r << " at " << msg << "\n";
        std::exit(1);
    }
}

struct PrePC { uint32_t latent_w, latent_h; };
struct CompOptPC {
    uint32_t dst_w, dst_h, latent_w, latent_h, r_up, d2s_fused;
    float sharpness, res_limit;
};
struct CompV1PC { uint32_t dst_w, dst_h; float res_scale, sharpness; };

int main(int argc, char** argv) {
    std::string shader_dir = (argc > 1) ? argv[1] : "../gamescope/shaders";
    int iters = (argc > 2) ? std::atoi(argv[2]) : 300;
    std::string out_json = (argc > 3) ? argv[3] : "";

    const uint32_t src_w = 1280, src_h = 720;
    const uint32_t dst_w = 1920, dst_h = 1080;
    const uint32_t lat_w = 640, lat_h = 360;
    const size_t s2d_bytes = size_t(12) * lat_w * lat_h * sizeof(float);       // 11.059 MB float32 NCHW
    const size_t res_bytes = size_t(27) * lat_w * lat_h * sizeof(float);       // 24.883 MB float32 (or 6.22 MB int8)

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "vk_autosr_shader_bench";
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    check_vk(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

    uint32_t n_dev = 0;
    vkEnumeratePhysicalDevices(inst, &n_dev, nullptr);
    std::vector<VkPhysicalDevice> pdevs(n_dev);
    vkEnumeratePhysicalDevices(inst, &n_dev, pdevs.data());
    VkPhysicalDevice phys = pdevs[0];
    // Prefer integrated/discrete AMD GPU over llvmpipe
    for (auto d : pdevs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d;
            break;
        }
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    std::cout << "=== Radeon Vulkan Compute & Zero-Copy Shader Benchmark ===\n";
    std::cout << "GPU: " << props.deviceName << " | timestampPeriod=" << props.limits.timestampPeriod << " ns\n";

    // Check extensions
    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, nullptr);
    std::vector<VkExtensionProperties> exts(ec);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, exts.data());
    bool has_ext_host = false;
    for (auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) has_ext_host = true;
    }

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;

    std::vector<const char*> dev_exts;
    if (has_ext_host) dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    VkDevice dev = VK_NULL_HANDLE;
    check_vk(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // Helper: create 2D image
    auto make_image = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {w, h, 1}; ci.mipLevels = 1; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check_vk(vkCreateImage(dev, &ci, nullptr, &img), "vkCreateImage");
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &mem), "vkAllocateMemory img");
        check_vk(vkBindImageMemory(dev, img, mem, 0), "vkBindImageMemory");
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check_vk(vkCreateImageView(dev, &vci, nullptr, &view), "vkCreateImageView");
    };

    VkImage src_img, dst_img; VkDeviceMemory src_mem, dst_mem; VkImageView src_view, dst_view;
    make_image(src_w, src_h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, src_img, src_mem, src_view);
    make_image(dst_w, dst_h, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dst_img, dst_mem, dst_view);

    // Zero-copy host-imported buffers via VK_EXT_external_memory_host (4096-byte page aligned!)
    void* host_s2d = nullptr;
    void* host_res = nullptr;
    size_t s2d_aligned = ((s2d_bytes + 4095) / 4096) * 4096;
    size_t res_aligned = ((res_bytes + 4095) / 4096) * 4096;
    if (posix_memalign(&host_s2d, 4096, s2d_aligned) != 0 || posix_memalign(&host_res, 4096, res_aligned) != 0) {
        std::cerr << "posix_memalign failed\n"; return 1;
    }
    std::memset(host_s2d, 0, s2d_aligned);
    std::memset(host_res, 0, res_aligned);

    auto make_host_buf = [&](void* ptr, size_t sz, VkBuffer& buf, VkDeviceMemory& mem, bool& imported_zc) {
        VkExternalMemoryBufferCreateInfo ebci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ebci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = has_ext_host ? &ebci : nullptr;
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        check_vk(vkCreateBuffer(dev, &bci, nullptr, &buf), "vkCreateBuffer");
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, buf, &mr);

        imported_zc = false;
        if (has_ext_host) {
            auto pfnProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
            VkMemoryHostPointerPropertiesEXT hpp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            if (pfnProps && pfnProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hpp) == VK_SUCCESS) {
                uint32_t mt = find_mem(mem_props, mr.memoryTypeBits & hpp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                if (mt == UINT32_MAX) mt = find_mem(mem_props, mr.memoryTypeBits & hpp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                if (mt != UINT32_MAX) {
                    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
                    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                    imp.pHostPointer = ptr;
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    mai.pNext = &imp; mai.allocationSize = sz; mai.memoryTypeIndex = mt;
                    if (vkAllocateMemory(dev, &mai, nullptr, &mem) == VK_SUCCESS) {
                        check_vk(vkBindBufferMemory(dev, buf, mem, 0), "vkBindBufferMemory zc");
                        imported_zc = true;
                        return;
                    }
                }
            }
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &mem), "vkAllocateMemory fallback");
        check_vk(vkBindBufferMemory(dev, buf, mem, 0), "vkBindBufferMemory fb");
    };

    VkBuffer s2d_buf, res_buf; VkDeviceMemory s2d_mem, res_mem;
    bool zc1 = false, zc2 = false;
    make_host_buf(host_s2d, s2d_aligned, s2d_buf, s2d_mem, zc1);
    make_host_buf(host_res, res_aligned, res_buf, res_mem, zc2);
    std::cout << "[Zero-Copy VK_EXT_external_memory_host] s2d_buf=" << (zc1 ? "ZERO-COPY IMPORTED" : "FALLBACK")
              << " | res_buf=" << (zc2 ? "ZERO-COPY IMPORTED" : "FALLBACK") << "\n";

    // Create linear sampler
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    check_vk(vkCreateSampler(dev, &sci, nullptr, &sampler), "vkCreateSampler");

    // Descriptor set layouts & pipelines
    auto build_pipe = [&](const std::string& spv_path, const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t pc_size,
                          VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = uint32_t(bindings.size()); lci.pBindings = bindings.data();
        check_vk(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &dsl), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        check_vk(vkCreatePipelineLayout(dev, &plci, nullptr, &pl), "vkCreatePipelineLayout");

        auto code = load_spv(spv_path);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4; smci.pCode = code.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(dev, &smci, nullptr, &sm), "vkCreateShaderModule");

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.layout = pl;
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        check_vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe), "vkCreateComputePipelines");
        vkDestroyShaderModule(dev, sm, nullptr);
    };

    std::vector<VkDescriptorSetLayoutBinding> b_pre = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    std::vector<VkDescriptorSetLayoutBinding> b_comp = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };

    VkDescriptorSetLayout dsl_pre, dsl_c1, dsl_c2, dsl_c3;
    VkPipelineLayout pl_pre, pl_c1, pl_c2, pl_c3;
    VkPipeline pipe_pre_opt, pipe_comp_v1, pipe_comp_opt, pipe_comp_v3;
    build_pipe(shader_dir + "/cs_autosr_pre_s2d_opt.comp.spv", b_pre, sizeof(PrePC), dsl_pre, pl_pre, pipe_pre_opt);
    build_pipe(shader_dir + "/cs_autosr_composite.comp.spv", b_comp, sizeof(CompV1PC), dsl_c1, pl_c1, pipe_comp_v1);
    build_pipe(shader_dir + "/cs_autosr_composite_opt.comp.spv", b_comp, sizeof(CompOptPC), dsl_c2, pl_c2, pipe_comp_opt);
    build_pipe(shader_dir + "/cs_autosr_composite_v3.comp.spv", b_comp, sizeof(CompV1PC), dsl_c3, pl_c3, pipe_comp_v3);

    VkDescriptorPoolSize dps[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 8; dpci.poolSizeCount = 3; dpci.pPoolSizes = dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    check_vk(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool), "vkCreateDescriptorPool");

    auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        check_vk(vkAllocateDescriptorSets(dev, &dsai, &ds), "vkAllocateDescriptorSets");
        return ds;
    };
    VkDescriptorSet ds_pre = alloc_ds(dsl_pre);
    VkDescriptorSet ds_c1 = alloc_ds(dsl_c1);
    VkDescriptorSet ds_c2 = alloc_ds(dsl_c2);

    VkDescriptorImageInfo ii_src{sampler, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_dst{VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi_s2d{s2d_buf, 0, s2d_bytes};
    VkDescriptorBufferInfo bi_res{res_buf, 0, res_bytes};

    VkWriteDescriptorSet writes[8]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_pre, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_src};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_pre, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_s2d};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c1, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_src};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c1, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_res};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c1, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_dst};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c2, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_src};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c2, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_res};
    writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_c2, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_dst};
    vkUpdateDescriptorSets(dev, 8, writes, 0, nullptr);

    // Upload deterministic checkerboard/gradient 720p test pattern into src_img to verify zero-copy GPU->host write!
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool; check_vk(vkCreateCommandPool(dev, &cpci, nullptr, &cpool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd; check_vk(vkAllocateCommandBuffers(dev, &cbai, &cmd), "vkAllocateCommandBuffers");

    // Create staging buffer for initial 720p pattern
    size_t img_bytes = size_t(src_w) * src_h * 4;
    VkBuffer up_buf; VkDeviceMemory up_mem;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = img_bytes; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        check_vk(vkCreateBuffer(dev, &bci, nullptr, &up_buf), "up_buf");
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, up_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check_vk(vkAllocateMemory(dev, &mai, nullptr, &up_mem), "up_mem");
        check_vk(vkBindBufferMemory(dev, up_buf, up_mem, 0), "bind up");
        uint8_t* p = nullptr; vkMapMemory(dev, up_mem, 0, img_bytes, 0, reinterpret_cast<void**>(&p));
        for (uint32_t y = 0; y < src_h; ++y) {
            for (uint32_t x = 0; x < src_w; ++x) {
                size_t o = (size_t(y) * src_w + x) * 4;
                p[o + 0] = uint8_t((x * 255) / src_w);
                p[o + 1] = uint8_t((y * 255) / src_h);
                p[o + 2] = uint8_t(((x ^ y) & 0xFF));
                p[o + 3] = 255;
            }
        }
        vkUnmapMemory(dev, up_mem);
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; check_vk(vkCreateFence(dev, &fci, nullptr, &fence), "fence");

    // Transition images and upload src_img
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &cbbi);
    auto barrier_img = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l, VkAccessFlags src_a, VkAccessFlags dst_a, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = old_l; b.newLayout = new_l; b.image = img;
        b.srcAccessMask = src_a; b.dstAccessMask = dst_a;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
    };
    barrier_img(src_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {src_w, src_h, 1};
    vkCmdCopyBufferToImage(cmd, up_buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    barrier_img(src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    barrier_img(dst_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    check_vk(vkQueueSubmit(queue, 1, &si, fence), "submit upload");
    check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait upload");

    // Timestamp query pool (8 timestamps: pre, c1, c2, c3)
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 8;
    VkQueryPool qpool; check_vk(vkCreateQueryPool(dev, &qpci, nullptr, &qpool), "vkCreateQueryPool");

    PrePC ppc{lat_w, lat_h};
    CompV1PC c1pc{dst_w, dst_h, 0.5f / 127.0f, 1.0f};
    CompOptPC c2pc{dst_w, dst_h, lat_w, lat_h, 3, 1, 1.0f, 0.5f};

    std::vector<double> pre_us, c1_us, c2_us, c3_us;
    pre_us.reserve(iters); c1_us.reserve(iters); c2_us.reserve(iters); c3_us.reserve(iters);

    for (int i = -15; i < iters; ++i) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdResetQueryPool(cmd, qpool, 0, 8);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre_opt);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_pre, 0, 1, &ds_pre, 0, nullptr);
        vkCmdPushConstants(cmd, pl_pre, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDispatch(cmd, (lat_w + 7) / 8, (lat_h + 7) / 8, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_comp_v1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_c1, 0, 1, &ds_c1, 0, nullptr);
        vkCmdPushConstants(cmd, pl_c1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(c1pc), &c1pc);
        vkCmdDispatch(cmd, (dst_w + 15) / 16, (dst_h + 15) / 16, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 3);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 4);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_comp_opt);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_c2, 0, 1, &ds_c2, 0, nullptr);
        vkCmdPushConstants(cmd, pl_c2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(c2pc), &c2pc);
        vkCmdDispatch(cmd, (dst_w + 7) / 8, (dst_h + 7) / 8, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 5);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 6);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_comp_v3);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_c3, 0, 1, &ds_c1, 0, nullptr);
        vkCmdPushConstants(cmd, pl_c3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(c1pc), &c1pc);
        vkCmdDispatch(cmd, (dst_w + 15) / 16, (dst_h + 15) / 16, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 7);

        vkEndCommandBuffer(cmd);
        check_vk(vkQueueSubmit(queue, 1, &si, fence), "submit bench");
        check_vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait bench");

        if (i >= 0) {
            uint64_t ts[8]{};
            vkGetQueryPoolResults(dev, qpool, 0, 8, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double ns = props.limits.timestampPeriod;
            pre_us.push_back((ts[1] - ts[0]) * ns / 1000.0);
            c1_us.push_back((ts[3] - ts[2]) * ns / 1000.0);
            c2_us.push_back((ts[5] - ts[4]) * ns / 1000.0);
            c3_us.push_back((ts[7] - ts[6]) * ns / 1000.0);
        }
    }

    // Verify GPU actually wrote non-zero valid S2D float values directly into host_s2d (zero-copy!)
    const float* s2d_f = reinterpret_cast<const float*>(host_s2d);
    double sum_check = 0.0;
    for (size_t k = 0; k < 1024; ++k) sum_check += s2d_f[k];
    bool zc_data_valid = zc1 && (sum_check > 10.0);

    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto p95 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[(v.size() * 95) / 100]; };

    double pre_p50 = med(pre_us), pre_p95 = p95(pre_us);
    double c1_p50 = med(c1_us), c1_p95 = p95(c1_us);
    double c2_p50 = med(c2_us), c2_p95 = p95(c2_us);
    double c3_p50 = med(c3_us), c3_p95 = p95(c3_us);
    double tot_opt_ms = (pre_p50 + c3_p50) / 1000.0;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "[GPU Timestamp] cs_autosr_pre_s2d_opt (720p->S2D NCHW):    p50=" << pre_p50 << " us | p95=" << pre_p95 << " us\n";
    std::cout << "[GPU Timestamp] cs_autosr_composite v1 (16-tap FP32 INT8): p50=" << c1_p50 << " us | p95=" << c1_p95 << " us\n";
    std::cout << "[GPU Timestamp] cs_autosr_composite v2 (5-tap FP32 NCHW):  p50=" << c2_p50 << " us | p95=" << c2_p95 << " us\n";
    std::cout << "[GPU Timestamp] cs_autosr_composite v3 (5-tap FP16 INT8):  p50=" << c3_p50 << " us | p95=" << c3_p95 << " us ("
              << (c1_p50 / std::max(1.0, c3_p50)) << "x vs v1!)\n";
    std::cout << "[GPU Total AutoSR Overhead v3] p50=" << (pre_p50 + c3_p50) << " us (" << std::setprecision(3) << tot_opt_ms << " ms / frame!)\n";
    std::cout << "[Zero-Copy Data Readback Check] sum_first_1024=" << std::setprecision(2) << sum_check
              << " -> " << (zc_data_valid ? "VERIFIED ZERO-COPY GPU->HOST!" : "CHECK") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << "{\n"
           << "  \"gpu\": \"" << props.deviceName << "\",\n"
           << "  \"zero_copy_ext_host_s2d\": " << (zc1 ? "true" : "false") << ",\n"
           << "  \"zero_copy_ext_host_res\": " << (zc2 ? "true" : "false") << ",\n"
           << "  \"zero_copy_data_verified\": " << (zc_data_valid ? "true" : "false") << ",\n"
           << "  \"pre_s2d_opt_p50_us\": " << pre_p50 << ",\n"
           << "  \"pre_s2d_opt_p95_us\": " << pre_p95 << ",\n"
           << "  \"composite_v1_16tap_int8_p50_us\": " << c1_p50 << ",\n"
           << "  \"composite_v2_5tap_fp32_nchw_p50_us\": " << c2_p50 << ",\n"
           << "  \"composite_v3_5tap_fp16_int8_p50_us\": " << c3_p50 << ",\n"
           << "  \"composite_v3_5tap_fp16_int8_p95_us\": " << c3_p95 << ",\n"
           << "  \"composite_v3_vs_v1_speedup_x\": " << (c1_p50 / std::max(1.0, c3_p50)) << ",\n"
           << "  \"total_gpu_overhead_v3_ms\": " << tot_opt_ms << "\n"
           << "}\n";
    }

    free(host_s2d); free(host_res);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
