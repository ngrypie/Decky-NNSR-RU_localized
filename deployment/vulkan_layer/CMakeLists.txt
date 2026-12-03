cmake_minimum_required(VERSION 3.16)
project(VkLayer_linux_autosr LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_library(VkLayer_linux_autosr SHARED vk_layer_linux_autosr.cpp)
target_include_directories(VkLayer_linux_autosr PRIVATE ${Vulkan_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/../gfx_pipeline)
target_link_libraries(VkLayer_linux_autosr PRIVATE dl pthread)
target_compile_options(VkLayer_linux_autosr PRIVATE -O3 -Wall -fvisibility=hidden)
target_link_options(VkLayer_linux_autosr PRIVATE -Wl,-Bsymbolic -static-libstdc++ -static-libgcc)
set_target_properties(VkLayer_linux_autosr PROPERTIES PREFIX "lib")
