cmake_minimum_required(VERSION 3.16)
project(q1moe_ggml LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

add_library(q1moe_ggml SHARED q1moe_ggml.cpp)
target_include_directories(q1moe_ggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(q1moe_ggml PRIVATE -O3 -Wall -Wextra)
if(OpenMP_CXX_FOUND)
    target_link_libraries(q1moe_ggml PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(q1moe_bench q1moe_bench.cpp)
target_link_libraries(q1moe_bench PRIVATE q1moe_ggml)
target_compile_options(q1moe_bench PRIVATE -O3 -Wall -Wextra)
