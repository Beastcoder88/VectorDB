cmake_minimum_required(VERSION 3.16)
project(VectorDB LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(vectordb
    src/Distance.cpp
    src/BruteForce.cpp
    src/HNSW.cpp
    src/Storage.cpp
    src/VectorDB.cpp
)
target_include_directories(vectordb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(vectordb PRIVATE /W4)
else()
    target_compile_options(vectordb PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(vectordb_demo examples/main.cpp)
target_link_libraries(vectordb_demo PRIVATE vectordb)

add_executable(vectordb_tests tests/test_vectordb.cpp)
target_link_libraries(vectordb_tests PRIVATE vectordb)

add_executable(vectordb_benchmark benchmarks/benchmark.cpp)
target_link_libraries(vectordb_benchmark PRIVATE vectordb)

add_executable(bench_scale benchmarks/bench_scale.cpp)
target_link_libraries(bench_scale PRIVATE vectordb)

enable_testing()
add_test(NAME vectordb_tests COMMAND vectordb_tests)
