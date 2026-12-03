// Self-contained, container-free Vulkan compute GPU stress generator for ROG Xbox Ally X (Radeon 890M).
// Requires ZERO <vulkan/vulkan.h> headers or containers: dlopen("libvulkan.so.1") at runtime and embeds
// compiled SPIR-V from scripts/gpu_stress_spirv.h. Compile directly on XAX host with:
//   /usr/bin/g++ -O2 -std=c++17 gpu_stress_vulkan.cpp -ldl -lpthread -o gpu_stress_vulkan
// Run with LINUX_AUTOSR_DISABLE=1 so the Auto-SR swapchain layer never loads in this process.

#include "gpu_stress_spirv.h"

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace vkmin {

using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;

struct VkInstance_T;
struct VkPhysicalDevice_T;
struct VkDevice_T;
struct VkQueue_T;
struct VkCommandBuffer_T;

using VkInstance = VkInstance_T*;
using VkPhysicalDevice = VkPhysicalDevice_T*;
using VkDevice = VkDevice_T*;
using VkQueue = VkQueue_T*;
using VkCommandBuffer = VkCommandBuffer_T*;

using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipelineCache = uint64_t;
using VkPipeline = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using PFN_vkVoidFunction = void (*)();

constexpr VkResult VK_SUCCESS = 0;
constexpr uint64_t VK_WHOLE_SIZE = ~0ULL;

constexpr uint32_t VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr uint32_t VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr uint32_t VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
constexpr uint32_t VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
constexpr uint32_t VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr uint32_t VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr uint32_t VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;

constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u;
constexpr uint32_t VK_SHARING_MODE_EXCLUSIVE = 0;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u;
constexpr uint32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u;
constexpr uint32_t VK_FENCE_CREATE_SIGNALED_BIT = 0x00000001u;
constexpr uint32_t VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u;
constexpr uint32_t VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u;
constexpr uint32_t VK_ACCESS_SHADER_READ_BIT = 0x00000020u;
constexpr uint32_t VK_ACCESS_SHADER_WRITE_BIT = 0x00000040u;
constexpr uint32_t VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u;

struct VkApplicationInfo {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t rest[1024]; // Safe oversize tail for pipelineCacheUUID/limits/sparseProperties
};

struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};

struct VkBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkShaderModuleCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkPipelineShaderStageCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};

struct VkMemoryBarrier {
    uint32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};

struct VkSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t* pSignalSemaphores;
};

struct VkFenceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice = VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkDeviceWaitIdle = VkResult (*)(VkDevice);
using PFN_vkCreateBuffer = VkResult (*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateDescriptorSetLayout = VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateShaderModule = VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateComputePipelines = VkResult (*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkAllocateDescriptorSets = VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
using PFN_vkCreateCommandPool = VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkResetCommandBuffer = VkResult (*)(VkCommandBuffer, VkFlags);
using PFN_vkBeginCommandBuffer = VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (*)(VkCommandBuffer);
using PFN_vkCmdCopyBuffer = void (*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
using PFN_vkCmdPipelineBarrier = void (*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
using PFN_vkCmdBindPipeline = void (*)(VkCommandBuffer, uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
using PFN_vkCmdPushConstants = void (*)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
using PFN_vkCmdDispatch = void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCreateFence = VkResult (*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (*)(VkDevice, VkFence, const void*);
using PFN_vkWaitForFences = VkResult (*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
using PFN_vkResetFences = VkResult (*)(VkDevice, uint32_t, const VkFence*);
using PFN_vkQueueSubmit = VkResult (*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);

} // namespace vkmin

using namespace vkmin;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

#define VK_CHECK(expr) \
    do { \
        VkResult _r = (expr); \
        if (_r != VK_SUCCESS) { \
            std::cerr << "[gpu_stress FATAL] " << #expr << " -> " << _r << " L" << __LINE__ << "\n"; \
            std::exit(1); \
        } \
    } while (0)

struct PushConsts {
    uint32_t num_elems;
    uint32_t iters;
    uint32_t seed;
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, uint32_t req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    return UINT32_MAX;
}

int main(int argc, char** argv) {
    uint32_t iters = 32;
    uint32_t buf_mb = 32; // Must be power of 2 in vec4 elements for mask indexing
    uint32_t batch = 2;
    uint32_t duty_sleep_us = 0;
    double duration_sec = 10.0;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--iters") iters = uint32_t(std::atoi(next().c_str()));
        else if (a == "--buf-mb") buf_mb = uint32_t(std::atoi(next().c_str()));
        else if (a == "--batch") batch = uint32_t(std::atoi(next().c_str()));
        else if (a == "--duty-sleep-us") duty_sleep_us = uint32_t(std::atoi(next().c_str()));
        else if (a == "--duration") duration_sec = std::atof(next().c_str());
        else if (a == "--quiet") quiet = true;
    }
    if (buf_mb < 4) buf_mb = 4;
    // Round buf_mb down to power of two so num_elems = buf_mb * 65536 vec4s is exact power of 2
    uint32_t pow2_mb = 1;
    while ((pow2_mb << 1) <= buf_mb) pow2_mb <<= 1;
    buf_mb = pow2_mb;
    const uint32_t num_elems = buf_mb * (1024u * 1024u / 16u);
    const VkDeviceSize buf_bytes = VkDeviceSize(num_elems) * 16ULL;
    const uint32_t groups = num_elems / 256u;

    struct sigaction sa{};
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    void* vklib = dlopen("/usr/lib64/libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vklib) vklib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vklib) {
        std::cerr << "[gpu_stress FATAL] Failed to dlopen libvulkan.so.1: " << dlerror() << "\n";
        return 1;
    }
    auto pfn_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vklib, "vkGetInstanceProcAddr"));
    if (!pfn_gipa) {
        std::cerr << "[gpu_stress FATAL] Missing vkGetInstanceProcAddr\n";
        return 1;
    }

    auto fnCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(pfn_gipa(nullptr, "vkCreateInstance"));
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "AutoSR_GpuStress", 1, "AutoSR", 1, (1u << 22) | (1u << 12)};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = nullptr;
    VK_CHECK(fnCreateInstance(&ici, nullptr, &inst));

    auto fnDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(pfn_gipa(inst, "vkDestroyInstance"));
    auto fnEnumPDs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(pfn_gipa(inst, "vkEnumeratePhysicalDevices"));
    auto fnGetPDProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(pfn_gipa(inst, "vkGetPhysicalDeviceProperties"));
    auto fnGetPDMem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(pfn_gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto fnGetPDQF = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(pfn_gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto fnCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(pfn_gipa(inst, "vkCreateDevice"));
    auto fnGetGDPA = reinterpret_cast<PFN_vkGetDeviceProcAddr>(pfn_gipa(inst, "vkGetDeviceProcAddr"));

    uint32_t pd_cnt = 0;
    VK_CHECK(fnEnumPDs(inst, &pd_cnt, nullptr));
    if (pd_cnt == 0) {
        std::cerr << "[gpu_stress FATAL] No Vulkan physical devices found\n";
        return 1;
    }
    std::vector<VkPhysicalDevice> pds(pd_cnt);
    VK_CHECK(fnEnumPDs(inst, &pd_cnt, pds.data()));

    VkPhysicalDevice chosen_pd = pds[0];
    std::string chosen_name;
    for (auto pd : pds) {
        VkPhysicalDeviceProperties props{};
        fnGetPDProps(pd, &props);
        std::string nm(props.deviceName);
        if (nm.find("Radeon") != std::string::npos || nm.find("AMD") != std::string::npos) {
            chosen_pd = pd;
            chosen_name = nm;
            break;
        }
        if (chosen_name.empty()) chosen_name = nm;
    }

    uint32_t qfc = 0;
    fnGetPDQF(chosen_pd, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc);
    fnGetPDQF(chosen_pd, &qfc, qfs.data());
    uint32_t compute_qf = 0;
    for (uint32_t i = 0; i < qfc; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { compute_qf = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, compute_qf, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &dqci, 0, nullptr, 0, nullptr, nullptr};
    VkDevice dev = nullptr;
    VK_CHECK(fnCreateDevice(chosen_pd, &dci, nullptr, &dev));

    auto load_dev = [&](const char* name) { return fnGetGDPA(dev, name); };
    auto fnDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(load_dev("vkDestroyDevice"));
    auto fnGetDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(load_dev("vkGetDeviceQueue"));
    auto fnDeviceWaitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(load_dev("vkDeviceWaitIdle"));
    auto fnCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(load_dev("vkCreateBuffer"));
    auto fnDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(load_dev("vkDestroyBuffer"));
    auto fnGetBufMemReq = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(load_dev("vkGetBufferMemoryRequirements"));
    auto fnAllocMem = reinterpret_cast<PFN_vkAllocateMemory>(load_dev("vkAllocateMemory"));
    auto fnFreeMem = reinterpret_cast<PFN_vkFreeMemory>(load_dev("vkFreeMemory"));
    auto fnBindBufMem = reinterpret_cast<PFN_vkBindBufferMemory>(load_dev("vkBindBufferMemory"));
    auto fnMapMem = reinterpret_cast<PFN_vkMapMemory>(load_dev("vkMapMemory"));
    auto fnUnmapMem = reinterpret_cast<PFN_vkUnmapMemory>(load_dev("vkUnmapMemory"));
    auto fnCreateDSL = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(load_dev("vkCreateDescriptorSetLayout"));
    auto fnDestroyDSL = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(load_dev("vkDestroyDescriptorSetLayout"));
    auto fnCreatePL = reinterpret_cast<PFN_vkCreatePipelineLayout>(load_dev("vkCreatePipelineLayout"));
    auto fnDestroyPL = reinterpret_cast<PFN_vkDestroyPipelineLayout>(load_dev("vkDestroyPipelineLayout"));
    auto fnCreateSM = reinterpret_cast<PFN_vkCreateShaderModule>(load_dev("vkCreateShaderModule"));
    auto fnDestroySM = reinterpret_cast<PFN_vkDestroyShaderModule>(load_dev("vkDestroyShaderModule"));
    auto fnCreatePipe = reinterpret_cast<PFN_vkCreateComputePipelines>(load_dev("vkCreateComputePipelines"));
    auto fnDestroyPipe = reinterpret_cast<PFN_vkDestroyPipeline>(load_dev("vkDestroyPipeline"));
    auto fnCreateDP = reinterpret_cast<PFN_vkCreateDescriptorPool>(load_dev("vkCreateDescriptorPool"));
    auto fnDestroyDP = reinterpret_cast<PFN_vkDestroyDescriptorPool>(load_dev("vkDestroyDescriptorPool"));
    auto fnAllocDS = reinterpret_cast<PFN_vkAllocateDescriptorSets>(load_dev("vkAllocateDescriptorSets"));
    auto fnUpdateDS = reinterpret_cast<PFN_vkUpdateDescriptorSets>(load_dev("vkUpdateDescriptorSets"));
    auto fnCreateCP = reinterpret_cast<PFN_vkCreateCommandPool>(load_dev("vkCreateCommandPool"));
    auto fnDestroyCP = reinterpret_cast<PFN_vkDestroyCommandPool>(load_dev("vkDestroyCommandPool"));
    auto fnAllocCB = reinterpret_cast<PFN_vkAllocateCommandBuffers>(load_dev("vkAllocateCommandBuffers"));
    auto fnResetCB = reinterpret_cast<PFN_vkResetCommandBuffer>(load_dev("vkResetCommandBuffer"));
    auto fnBeginCB = reinterpret_cast<PFN_vkBeginCommandBuffer>(load_dev("vkBeginCommandBuffer"));
    auto fnEndCB = reinterpret_cast<PFN_vkEndCommandBuffer>(load_dev("vkEndCommandBuffer"));
    auto fnCmdCopyBuf = reinterpret_cast<PFN_vkCmdCopyBuffer>(load_dev("vkCmdCopyBuffer"));
    auto fnCmdBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(load_dev("vkCmdPipelineBarrier"));
    auto fnCmdBindPipe = reinterpret_cast<PFN_vkCmdBindPipeline>(load_dev("vkCmdBindPipeline"));
    auto fnCmdBindDS = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(load_dev("vkCmdBindDescriptorSets"));
    auto fnCmdPush = reinterpret_cast<PFN_vkCmdPushConstants>(load_dev("vkCmdPushConstants"));
    auto fnCmdDispatch = reinterpret_cast<PFN_vkCmdDispatch>(load_dev("vkCmdDispatch"));
    auto fnCreateFence = reinterpret_cast<PFN_vkCreateFence>(load_dev("vkCreateFence"));
    auto fnDestroyFence = reinterpret_cast<PFN_vkDestroyFence>(load_dev("vkDestroyFence"));
    auto fnWaitFences = reinterpret_cast<PFN_vkWaitForFences>(load_dev("vkWaitForFences"));
    auto fnResetFences = reinterpret_cast<PFN_vkResetFences>(load_dev("vkResetFences"));
    auto fnQueueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(load_dev("vkQueueSubmit"));

    VkQueue queue = nullptr;
    fnGetDeviceQueue(dev, compute_qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp{};
    fnGetPDMem(chosen_pd, &mp);

    auto make_buf = [&](VkDeviceSize sz, uint32_t usage, uint32_t mem_req, VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VK_CHECK(fnCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements mr{};
        fnGetBufMemReq(dev, buf, &mr);
        uint32_t mt = find_mem_type(mp, mr.memoryTypeBits, mem_req);
        if (mt == UINT32_MAX) mt = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        VK_CHECK(fnAllocMem(dev, &mai, nullptr, &mem));
        VK_CHECK(fnBindBufMem(dev, buf, mem, 0));
    };

    VkBuffer buf_a = 0, buf_b = 0, buf_stg = 0;
    VkDeviceMemory mem_a = 0, mem_b = 0, mem_stg = 0;
    make_buf(buf_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf_a, mem_a);
    make_buf(buf_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf_b, mem_b);
    make_buf(buf_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf_stg, mem_stg);

    {
        void* p = nullptr;
        VK_CHECK(fnMapMem(dev, mem_stg, 0, buf_bytes, 0, &p));
        float* fp = static_cast<float*>(p);
        for (uint32_t i = 0; i < num_elems * 4u; ++i) {
            fp[i] = 0.25f + 0.001f * float(i & 255u);
        }
        fnUnmapMem(dev, mem_stg);
    }

    VkDescriptorSetLayoutBinding bindings[2]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
    VkDescriptorSetLayout dsl = 0;
    VK_CHECK(fnCreateDSL(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = 0;
    VK_CHECK(fnCreatePL(dev, &plci, nullptr, &pl));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(kGpuStressSpv), kGpuStressSpv};
    VkShaderModule sm = 0;
    VK_CHECK(fnCreateSM(dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
        pl, 0, -1
    };
    VkPipeline pipe = 0;
    VK_CHECK(fnCreatePipe(dev, 0, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dps};
    VkDescriptorPool dp = 0;
    VK_CHECK(fnCreateDP(dev, &dpci, nullptr, &dp));

    VkDescriptorSetLayout dsls[2]{dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 2, dsls};
    VkDescriptorSet dsets[2]{0, 0};
    VK_CHECK(fnAllocDS(dev, &dsai, dsets));

    VkDescriptorBufferInfo dbis[4]{
        {buf_a, 0, buf_bytes}, {buf_b, 0, buf_bytes},
        {buf_b, 0, buf_bytes}, {buf_a, 0, buf_bytes},
    };
    VkWriteDescriptorSet wds[4]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[0], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[1], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[2], nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[3], nullptr},
    };
    fnUpdateDS(dev, 4, wds, 0, nullptr);

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, compute_qf};
    VkCommandPool cpool = 0;
    VK_CHECK(fnCreateCP(dev, &cmdpci, nullptr, &cpool));

    VkCommandBuffer cmds[2]{nullptr, nullptr};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    VK_CHECK(fnAllocCB(dev, &cbai, cmds));

    VkFence fences[2]{0, 0};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    VK_CHECK(fnCreateFence(dev, &fci, nullptr, &fences[0]));
    VK_CHECK(fnCreateFence(dev, &fci, nullptr, &fences[1]));

    // Upload initial DEVICE_LOCAL contents once
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK_CHECK(fnResetFences(dev, 1, &fences[0]));
        VK_CHECK(fnBeginCB(cmds[0], &bi));
        VkBufferCopy cp{0, 0, buf_bytes};
        fnCmdCopyBuf(cmds[0], buf_stg, buf_a, 1, &cp);
        fnCmdCopyBuf(cmds[0], buf_stg, buf_b, 1, &cp);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        fnCmdBarrier(cmds[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VK_CHECK(fnEndCB(cmds[0]));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[0], 0, nullptr};
        VK_CHECK(fnQueueSubmit(queue, 1, &si, fences[0]));
        VK_CHECK(fnWaitFences(dev, 1, &fences[0], 1, UINT64_MAX));
    }

    if (!quiet) {
        std::cout << "[gpu_stress] Device=" << chosen_name << " | buf=" << buf_mb << "MB x2"
                  << " | iters=" << iters << " | batch=" << batch
                  << " | duty_sleep_us=" << duty_sleep_us << " | duration=" << duration_sec << "s\n" << std::flush;
    }

    auto t_start = std::chrono::steady_clock::now();
    uint64_t total_dispatches = 0;
    uint32_t frame = 0;

    while (!g_stop) {
        if (duration_sec > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= duration_sec) break;
        }
        uint32_t fi = frame & 1u;
        VK_CHECK(fnWaitFences(dev, 1, &fences[fi], 1, UINT64_MAX));
        VK_CHECK(fnResetFences(dev, 1, &fences[fi]));
        VK_CHECK(fnResetCB(cmds[fi], 0));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK_CHECK(fnBeginCB(cmds[fi], &bi));
        fnCmdBindPipe(cmds[fi], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        for (uint32_t b = 0; b < batch; ++b) {
            uint32_t ds_idx = (total_dispatches + b) & 1u;
            PushConsts pc{num_elems, iters, uint32_t(total_dispatches + b)};
            fnCmdBindDS(cmds[fi], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[ds_idx], 0, nullptr);
            fnCmdPush(cmds[fi], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fnCmdDispatch(cmds[fi], groups, 1, 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
            fnCmdBarrier(cmds[fi], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        VK_CHECK(fnEndCB(cmds[fi]));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[fi], 0, nullptr};
        VK_CHECK(fnQueueSubmit(queue, 1, &si, fences[fi]));
        total_dispatches += batch;
        frame++;

        if (duty_sleep_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(duty_sleep_us));
        }
    }

    fnDeviceWaitIdle(dev);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (!quiet) {
        double gflops = (double(total_dispatches) * double(num_elems) * double(iters) * 16.0) / (elapsed * 1e9);
        std::cout << "[gpu_stress] Finished: dispatches=" << total_dispatches
                  << " elapsed=" << elapsed << "s est_alu=" << gflops << " GFLOP/s\n" << std::flush;
    }

    fnDestroyFence(dev, fences[0], nullptr);
    fnDestroyFence(dev, fences[1], nullptr);
    fnDestroyCP(dev, cpool, nullptr);
    fnDestroyDP(dev, dp, nullptr);
    fnDestroyPipe(dev, pipe, nullptr);
    fnDestroySM(dev, sm, nullptr);
    fnDestroyPL(dev, pl, nullptr);
    fnDestroyDSL(dev, dsl, nullptr);
    fnDestroyBuffer(dev, buf_a, nullptr);
    fnDestroyBuffer(dev, buf_b, nullptr);
    fnDestroyBuffer(dev, buf_stg, nullptr);
    fnFreeMem(dev, mem_a, nullptr);
    fnFreeMem(dev, mem_b, nullptr);
    fnFreeMem(dev, mem_stg, nullptr);
    fnDestroyDevice(dev, nullptr);
    fnDestroyInstance(inst, nullptr);
    dlclose(vklib);
    return 0;
}
