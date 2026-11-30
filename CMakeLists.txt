cmake_minimum_required(VERSION 3.10)
project(sherpa_v2 CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(sherpa_v2 src/render.cpp)
target_include_directories(sherpa_v2 PRIVATE src)

if(NOT MSVC)
    target_compile_options(sherpa_v2 PRIVATE -Wall -Wextra -O3)
endif()