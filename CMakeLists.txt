cmake_minimum_required(VERSION 3.14)
project(sherpa_v2 CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(FetchContent)   # needs internet on first configure

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git GIT_TAG 3.4 GIT_SHALLOW TRUE)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.9 GIT_SHALLOW TRUE SOURCE_SUBDIR none)
FetchContent_Declare(miniaudio GIT_REPOSITORY https://github.com/mackron/miniaudio.git GIT_TAG 0.11.21 GIT_SHALLOW TRUE SOURCE_SUBDIR none)
FetchContent_MakeAvailable(glfw imgui miniaudio)
find_package(OpenGL REQUIRED)

# live GUI (sound + controls + plots)
add_executable(sherpa_v2 src/main.cpp
        ${imgui_SOURCE_DIR}/imgui.cpp ${imgui_SOURCE_DIR}/imgui_draw.cpp ${imgui_SOURCE_DIR}/imgui_tables.cpp ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(sherpa_v2 PRIVATE src ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${miniaudio_SOURCE_DIR})
target_link_libraries(sherpa_v2 PRIVATE glfw OpenGL::GL)

# offline renderer / metrics
add_executable(physrender src/render.cpp)
target_include_directories(physrender PRIVATE src)

# the simulation must run faster than realtime, so always optimise (even in Debug)
foreach(t sherpa_v2 physrender)
    if(MSVC)
        target_compile_options(${t} PRIVATE /O2)
    else()
        target_compile_options(${t} PRIVATE -O3)
    endif()
endforeach()