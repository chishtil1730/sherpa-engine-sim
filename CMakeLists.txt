cmake_minimum_required(VERSION 3.18)

project(sherpa_v2 LANGUAGES CXX)

# ============================================================
# Build type: this sim is real-time DSP; unoptimized builds run ~5-10x too slow
# (CPU load > 100% -> underruns). Default to Release and optimize Debug too.
# ============================================================

get_property(_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _multi AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(MSVC)
    set(CMAKE_CXX_FLAGS_DEBUG "/Zi /O2 /Ob2 /DNDEBUG" CACHE STRING "" FORCE)
    add_compile_definitions($<$<CONFIG:Debug>:_ITERATOR_DEBUG_LEVEL=0>)
endif()

# ============================================================
# C++ configuration
# ============================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================
# CUDA configuration
# ============================================================

option(SHERPA_ENABLE_CUDA "Enable Sherpa CUDA backend" ON)

set(SHERPA_CUDA_AVAILABLE OFF)

if(SHERPA_ENABLE_CUDA)

    include(CheckLanguage)
    check_language(CUDA)

    if(CMAKE_CUDA_COMPILER)

        # RTX 3050 Laptop GPU = Compute Capability 8.6
        set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING
                "CUDA architectures" FORCE)

        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)

        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        set(SHERPA_CUDA_AVAILABLE ON)

        message(STATUS "========================================")
        message(STATUS "Sherpa CUDA backend enabled")
        message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
        message(STATUS "CUDA architecture: ${CMAKE_CUDA_ARCHITECTURES}")
        message(STATUS "CUDA toolkit: ${CUDAToolkit_VERSION}")
        message(STATUS "========================================")

    else()

        message(WARNING
                "CUDA compiler not found. Building CPU backend instead.")

    endif()

endif()

# ============================================================
# Dependencies
# ============================================================

include(FetchContent)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.4
        GIT_SHALLOW TRUE
)

FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.91.9
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR none
)

FetchContent_Declare(
        miniaudio
        GIT_REPOSITORY https://github.com/mackron/miniaudio.git
        GIT_TAG 0.11.21
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR none
)

FetchContent_MakeAvailable(glfw imgui miniaudio)

find_package(OpenGL REQUIRED)

# ============================================================
# Windows compatibility
# ============================================================

# Prevent Windows min/max macros from breaking std::min/std::max.
# Apply to every project target, including CUDA compilation.

# ============================================================
# Main simulator
# ============================================================

add_executable(
        sherpa_v2

        src/main.cpp

        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp

        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(
        sherpa_v2
        PRIVATE
        src
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
        ${miniaudio_SOURCE_DIR}
)

target_link_libraries(
        sherpa_v2
        PRIVATE
        glfw
        OpenGL::GL
)

target_compile_definitions(
        sherpa_v2
        PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
)

# ============================================================
# Offline renderer / metrics
# ============================================================

add_executable(
        physrender
        src/render.cpp
)

target_include_directories(
        physrender
        PRIVATE
        src
)

target_compile_definitions(
        physrender
        PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
)

# ============================================================
# CUDA backend
# ============================================================

if(SHERPA_CUDA_AVAILABLE)

    target_sources(
            sherpa_v2
            PRIVATE
            src/cuda_pipe_backend.cu
    )

    target_compile_definitions(
            sherpa_v2
            PRIVATE
            SHERPA_HAS_CUDA=1
    )

    target_link_libraries(
            sherpa_v2
            PRIVATE
            CUDA::cudart
    )

    target_sources(
            physrender
            PRIVATE
            src/cuda_pipe_backend.cu
    )

    target_compile_definitions(
            physrender
            PRIVATE
            SHERPA_HAS_CUDA=1
    )

    target_link_libraries(
            physrender
            PRIVATE
            CUDA::cudart
    )

    set_target_properties(
            sherpa_v2 physrender
            PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
    )

else()

    message(STATUS "Sherpa is using the CPU backend")

endif()

# ============================================================
# Configuration-specific optimization
# ============================================================

# Debug: retain MSVC /Od and /RTC1.
# Release: enable optimization.

option(SHERPA_USE_AVX2 "Use AVX2 SIMD exhaust solver (needs a 2013+ CPU)" ON)

foreach(target sherpa_v2 physrender)

    if(SHERPA_USE_AVX2)
        if(MSVC)
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
        else()
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>)
        endif()
    endif()

    if(MSVC)

        target_compile_options(
                ${target}
                PRIVATE
                $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/O2>
                $<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:/O2>
        )

    else()

        target_compile_options(
                ${target}
                PRIVATE
                $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3>
                $<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-O2>
        )

    endif()

endforeach()