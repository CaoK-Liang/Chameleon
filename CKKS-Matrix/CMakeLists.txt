cmake_minimum_required(VERSION 3.16)

project(hippo_ckks_matrix LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(HIPPO_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(PROJECT_R_ROOT "${HIPPO_DEFAULT_ROOT}" CACHE PATH "Hippo root")
set(PROJECT_R_LOCAL_PREFIX "${PROJECT_R_ROOT}/local" CACHE PATH "Local SEAL/HEXL prefix")
list(PREPEND CMAKE_PREFIX_PATH "${PROJECT_R_LOCAL_PREFIX}")

find_package(SEAL 4.3 CONFIG REQUIRED)
find_package(HEXL CONFIG REQUIRED)
find_package(OpenMP)

find_path(OPENBLAS_INCLUDE_DIR
    NAMES cblas.h
    PATHS
        /usr/include/x86_64-linux-gnu/openblas-pthread
        /usr/include/openblas
        /usr/include)

find_library(OPENBLAS_LIBRARY
    NAMES openblas
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib)

set(CKKS_MATRIX_COMMON_SOURCES
    src/algorithm2.cpp
    src/blas_ppmm.cpp
    src/demo_common.cpp
    src/matrix.cpp
    src/modular_arith.cpp
    src/options.cpp
    src/seal_helpers.cpp
    src/seal_low_level.cpp
    src/rlwe_batch_ccmm.cpp
    src/mlwe_transpose.cpp
    src/rlwe_transpose.cpp
    src/timing.cpp)

foreach(target_name IN ITEMS
        demo_4 demo_4_MLWE demo_4-CT-PT
        demo_rlwe_transpose demo_mlwe_transpose
        demo_rlwe_batch_ccmm
        demo_test_GEMM)
    add_executable(${target_name}
        demo/${target_name}.cpp
        ${CKKS_MATRIX_COMMON_SOURCES})

    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")

    target_link_libraries(${target_name} PRIVATE
        SEAL::seal
        HEXL::hexl)

    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()

    if(OPENBLAS_INCLUDE_DIR AND OPENBLAS_LIBRARY)
        target_compile_definitions(${target_name} PRIVATE CKKS_MATRIX_USE_OPENBLAS=1)
        target_include_directories(${target_name} PRIVATE "${OPENBLAS_INCLUDE_DIR}")
        target_link_libraries(${target_name} PRIVATE "${OPENBLAS_LIBRARY}")
    endif()
endforeach()

add_executable(bench_plain_double_ops
    benchmarks/bench_plain_double_ops.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_plain_double_ops PRIVATE -O3 -march=native)
endif()

if(OPENBLAS_INCLUDE_DIR AND OPENBLAS_LIBRARY)
    message(STATUS "OpenBLAS enabled: ${OPENBLAS_LIBRARY}")
else()
    message(FATAL_ERROR "OpenBLAS not found; install libopenblas-dev")
endif()

enable_testing()
add_test(NAME demo_4 COMMAND demo_4)
add_test(NAME demo_4_MLWE COMMAND demo_4_MLWE)
add_test(NAME demo_4-CT-PT COMMAND demo_4-CT-PT)
add_test(NAME demo_rlwe_transpose COMMAND demo_rlwe_transpose)
add_test(NAME demo_mlwe_transpose COMMAND demo_mlwe_transpose)
add_test(NAME demo_rlwe_batch_ccmm COMMAND demo_rlwe_batch_ccmm)
add_test(NAME demo_test_GEMM COMMAND demo_test_GEMM)
