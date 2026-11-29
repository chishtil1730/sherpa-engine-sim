cmake_minimum_required(VERSION 3.16)
project(sherpa_v2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- Dependencies, downloaded automatically at configure time (needs internet once) ----
include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw      GIT_REPOSITORY https://github.com/glfw/glfw.git        GIT_TAG 3.4        GIT_SHALLOW TRUE)
FetchContent_Declare(imgui     GIT_REPOSITORY https://github.com/ocornut/imgui.git    GIT_TAG v1.91.9    GIT_SHALLOW TRUE SOURCE_SUBDIR _none)
FetchContent_Declare(miniaudio GIT_REPOSITORY https://github.com/mackron/miniaudio.git GIT_TAG 0.11.22   GIT_SHALLOW TRUE SOURCE_SUBDIR _none)
FetchContent_MakeAvailable(glfw imgui miniaudio)

find_package(OpenGL REQUIRED)
find_package(Threads REQUIRED)

add_library(imgui_lib STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui_lib PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui_lib PUBLIC glfw OpenGL::GL)

# ---- App (main.cpp + headers in src/, or all in the project root) ----
if(EXISTS ${CMAKE_SOURCE_DIR}/src/main.cpp)
    set(MAIN_SRC src/main.cpp)
else()
    set(MAIN_SRC main.cpp)
endif()
add_executable(sherpa_v2 ${MAIN_SRC})
target_include_directories(sherpa_v2 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src ${miniaudio_SOURCE_DIR})
target_link_libraries(sherpa_v2 PRIVATE imgui_lib Threads::Threads ${CMAKE_DL_LIBS})

if(MSVC)
    target_compile_options(sherpa_v2 PRIVATE /O2)
else()
    # Optimise even in Debug profiles: the solver is far too slow unoptimised
    target_compile_options(sherpa_v2 PRIVATE -O3)
endif()