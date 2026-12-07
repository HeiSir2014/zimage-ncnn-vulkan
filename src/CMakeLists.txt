cmake_policy(SET CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

cmake_minimum_required(VERSION 3.10)
project(zimage-ncnn-vulkan)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE release CACHE STRING "Choose the type of build" FORCE)
endif()

add_executable(zimage-ncnn-vulkan main.cpp zimage_pipeline.cpp lanpaint.cpp image_io.cpp zimage.cpp zimage_control.cpp bpe_tokenizer.cpp quant_gemm.cpp)

add_library(zimage_c SHARED c_api.cpp zimage.cpp zimage_control.cpp bpe_tokenizer.cpp quant_gemm.cpp)
set_target_properties(zimage_c PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

include(${CMAKE_CURRENT_SOURCE_DIR}/deps_ncnn.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/deps_codec.cmake)

set(ZIMAGE_LINK_LIBRARIES ncnn ${DEPS_CODEC_LIBRARIES})

target_link_libraries(zimage-ncnn-vulkan ${ZIMAGE_LINK_LIBRARIES})
target_include_directories(zimage_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_INCLUDEDIR}")
target_link_directories(zimage_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_LIBDIR}")
foreach(_dep deps-libjpeg-turbo deps-zlib-ng deps-libpng deps-libwebp)
    if(TARGET ${_dep})
        add_dependencies(zimage_c ${_dep})
    endif()
endforeach()
target_link_libraries(zimage_c ${ZIMAGE_LINK_LIBRARIES})

include(GNUInstallDirs)
install(TARGETS zimage-ncnn-vulkan zimage_c RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
