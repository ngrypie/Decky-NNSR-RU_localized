cmake_minimum_required(VERSION 3.16)
project(linux_autosr_native_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBDRM REQUIRED libdrm)

add_executable(vk_dmabuf_npu_bench vk_dmabuf_npu_bench.cpp)
target_include_directories(vk_dmabuf_npu_bench PRIVATE ${Vulkan_INCLUDE_DIRS} ${LIBDRM_INCLUDE_DIRS})
target_link_libraries(vk_dmabuf_npu_bench PRIVATE Vulkan::Vulkan ${LIBDRM_LIBRARIES})
target_compile_options(vk_dmabuf_npu_bench PRIVATE -O3 -Wall -Wextra)

add_executable(vk_autosr_shader_bench vk_autosr_shader_bench.cpp)
target_include_directories(vk_autosr_shader_bench PRIVATE ${Vulkan_INCLUDE_DIRS})
target_link_libraries(vk_autosr_shader_bench PRIVATE Vulkan::Vulkan)
target_compile_options(vk_autosr_shader_bench PRIVATE -O3 -Wall -Wextra)
