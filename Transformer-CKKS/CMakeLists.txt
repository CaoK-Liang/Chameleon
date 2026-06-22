cmake_minimum_required(VERSION 3.16)

project(hippo_transformer_ckks LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(HIPPO_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(PROJECT_R_ROOT "${HIPPO_DEFAULT_ROOT}" CACHE PATH "Hippo root")
set(PROJECT_R_LOCAL_PREFIX "${PROJECT_R_ROOT}/local" CACHE PATH "Local SEAL/HEXL prefix")
set(EUSTON_SEAL_BS_PREFIX
    "${PROJECT_R_ROOT}/local-seal41-bs"
    CACHE PATH "Euston patched SEAL-4.1-bs prefix")
option(USE_EUSTON_SEAL_BS "Use Euston patched SEAL 4.1-bs" ON)

if(USE_EUSTON_SEAL_BS)
    list(PREPEND CMAKE_PREFIX_PATH
        "${EUSTON_SEAL_BS_PREFIX}"
        "${PROJECT_R_LOCAL_PREFIX}")
    find_package(SEAL 4.1 CONFIG REQUIRED)
else()
    list(PREPEND CMAKE_PREFIX_PATH "${PROJECT_R_LOCAL_PREFIX}")
    find_package(SEAL 4.3 CONFIG REQUIRED)
endif()

find_package(HEXL CONFIG REQUIRED)
find_package(OpenMP)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

set(TRANSFORMER_CKKS_BLAS_BACKEND "OPENBLAS" CACHE STRING
    "BLAS backend: OPENBLAS or AOCL")
set_property(CACHE TRANSFORMER_CKKS_BLAS_BACKEND PROPERTY STRINGS OPENBLAS AOCL)
string(TOUPPER "${TRANSFORMER_CKKS_BLAS_BACKEND}" TRANSFORMER_CKKS_BLAS_BACKEND)

if(TRANSFORMER_CKKS_BLAS_BACKEND STREQUAL "OPENBLAS")
    find_path(BLAS_INCLUDE_DIR
        NAMES cblas.h
        PATHS
            /usr/include/x86_64-linux-gnu/openblas-pthread
            /usr/include/openblas
            /usr/include)
    find_library(BLAS_LIBRARY
        NAMES openblas
        PATHS /usr/lib/x86_64-linux-gnu /usr/lib)
    if(NOT BLAS_INCLUDE_DIR OR NOT BLAS_LIBRARY)
        message(FATAL_ERROR "OpenBLAS not found; install libopenblas-dev")
    endif()
elseif(TRANSFORMER_CKKS_BLAS_BACKEND STREQUAL "AOCL")
    set(AOCL_BLAS_ROOT "/root/aocl-5.3.0" CACHE PATH
        "AOCL-BLAS installation root")
    find_path(BLAS_INCLUDE_DIR
        NAMES cblas.h blis.h
        PATHS "${AOCL_BLAS_ROOT}/include/LP64"
        NO_DEFAULT_PATH)
    find_library(BLAS_LIBRARY
        NAMES blis-mt
        PATHS "${AOCL_BLAS_ROOT}/lib/LP64"
        NO_DEFAULT_PATH)
    if(NOT BLAS_INCLUDE_DIR OR NOT BLAS_LIBRARY)
        message(FATAL_ERROR
            "AOCL-BLAS LP64 not found below ${AOCL_BLAS_ROOT}")
    endif()
    set(CMAKE_BUILD_RPATH "${AOCL_BLAS_ROOT}/lib/LP64")
else()
    message(FATAL_ERROR
        "Unsupported TRANSFORMER_CKKS_BLAS_BACKEND=${TRANSFORMER_CKKS_BLAS_BACKEND}")
endif()
message(STATUS "BLAS backend: ${TRANSFORMER_CKKS_BLAS_BACKEND}")
message(STATUS "BLAS library: ${BLAS_LIBRARY}")

set(CKKS_MATRIX_SRC_DIR "${PROJECT_R_ROOT}/CKKS-Matrix/src")
set(CKKS_MATRIX_LIGHT_SOURCES
    "${CKKS_MATRIX_SRC_DIR}/matrix.cpp"
    "${CKKS_MATRIX_SRC_DIR}/timing.cpp")
set(CKKS_MATRIX_SOURCES
    "${CKKS_MATRIX_SRC_DIR}/algorithm2.cpp"
    "${CKKS_MATRIX_SRC_DIR}/blas_ppmm.cpp"
    "${CKKS_MATRIX_SRC_DIR}/matrix.cpp"
    "${CKKS_MATRIX_SRC_DIR}/modular_arith.cpp"
    "${CKKS_MATRIX_SRC_DIR}/options.cpp"
    "${CKKS_MATRIX_SRC_DIR}/seal_helpers.cpp"
    "${CKKS_MATRIX_SRC_DIR}/seal_low_level.cpp"
    "${CKKS_MATRIX_SRC_DIR}/timing.cpp")

option(TRANSFORMER_CKKS_USE_EZPC_SCI "Enable EzPC/SCI two-party support" ON)
set(TRANSFORMER_CKKS_SOFTMAX_COMPILE_ARCH "" CACHE STRING
    "Optional -march override for the softmax_euston target")
set(EZPC_ROOT "${PROJECT_R_ROOT}/EzPC" CACHE PATH "EzPC root")
option(TRANSFORMER_CKKS_USE_VOLE_OT "Use Ferret/SilentOT-backed EzPC SCI" OFF)
if(TRANSFORMER_CKKS_USE_EZPC_SCI)
    if(TRANSFORMER_CKKS_USE_VOLE_OT)
        set(TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX "${EZPC_ROOT}/SCI/build-ferret/install")
    else()
        set(TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX "${EZPC_ROOT}/SCI/build/install")
    endif()
    set(SCI_INSTALL_PREFIX "${TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX}" CACHE PATH "SCI install prefix")
    set(SCI_INCLUDE_DIR "${SCI_INSTALL_PREFIX}/include")
    set(SCI_LIBRARY_DIR "${SCI_INSTALL_PREFIX}/lib")

    set(SCI_LIBRARY_NAMES
        SCI-OT
        SCI-BuildingBlocks
        SCI-LinearOT
        SCI-GC
        SCI-Math
        SCI-FloatingPoint)

    foreach(sci_lib_name IN LISTS SCI_LIBRARY_NAMES)
        set(sci_lib_path "${SCI_LIBRARY_DIR}/lib${sci_lib_name}.a")
        if(NOT EXISTS "${sci_lib_path}")
            message(FATAL_ERROR "EzPC SCI library not found: ${sci_lib_path}")
        endif()
        add_library(EzPC::${sci_lib_name} STATIC IMPORTED GLOBAL)
        set_target_properties(EzPC::${sci_lib_name} PROPERTIES
            IMPORTED_LOCATION "${sci_lib_path}"
            INTERFACE_INCLUDE_DIRECTORIES "${SCI_INCLUDE_DIR}")
    endforeach()
endif()

function(configure_transformer_demo target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CKKS_MATRIX_SRC_DIR}"
        "${BLAS_INCLUDE_DIR}")

    target_compile_definitions(${target_name} PRIVATE
        CKKS_MATRIX_USE_OPENBLAS=1)
    if(TRANSFORMER_CKKS_BLAS_BACKEND STREQUAL "AOCL")
        target_compile_definitions(${target_name} PRIVATE
            CKKS_MATRIX_USE_AOCL_BLAS=1)
    endif()
    if(TRANSFORMER_CKKS_USE_EZPC_SCI)
        target_include_directories(${target_name} PRIVATE
            "${EZPC_ROOT}/emp_build/emp-ot"
            "${EZPC_ROOT}/emp_build/emp-tool")
        target_compile_definitions(${target_name} PRIVATE
            TRANSFORMER_CKKS_USE_EZPC_SCI=1)
        if(TRANSFORMER_CKKS_USE_VOLE_OT)
            target_compile_definitions(${target_name} PRIVATE USE_VOLE=1)
        else()
            target_compile_definitions(${target_name} PRIVATE USE_VOLE=0)
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE
            TRANSFORMER_CKKS_USE_EZPC_SCI=0
            USE_VOLE=0)
    endif()

    target_link_libraries(${target_name} PRIVATE
        SEAL::seal
        HEXL::hexl
        "${BLAS_LIBRARY}"
        OpenSSL::SSL
        OpenSSL::Crypto
        gmp
        Threads::Threads)

    if(TRANSFORMER_CKKS_USE_EZPC_SCI)
        target_link_libraries(${target_name} PRIVATE
            EzPC::SCI-OT
            EzPC::SCI-BuildingBlocks
            EzPC::SCI-LinearOT
            EzPC::SCI-GC
            EzPC::SCI-Math
            EzPC::SCI-FloatingPoint)
    endif()

    if(USE_EUSTON_SEAL_BS)
        target_compile_definitions(${target_name} PRIVATE
            TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS=1)
    endif()

    target_compile_options(${target_name} PRIVATE
        -maes -mrdseed -msse4.1 -mavx -mavx2 -faligned-new -Wno-deprecated-declarations)

    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
endfunction()

add_library(transformer_ckks_linear_qkv STATIC
    src/linear/linear_QKV.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_linear_qkv)

add_library(transformer_ckks_linear_score STATIC
    src/linear/linear_score.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_linear_score)

add_library(transformer_ckks_attention_head STATIC
    src/linear/attention_head.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_attention_head)

add_library(transformer_ckks_multi_head_attention STATIC
    src/linear/multi_head_attention.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_multi_head_attention)

add_library(transformer_ckks_linear_fc1 STATIC
    src/linear/linear_fc1.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_linear_fc1)

add_library(transformer_ckks_linear_fc2 STATIC
    src/linear/linear_fc2.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(transformer_ckks_linear_fc2)

add_library(transformer_ckks_nolinear_softmax_euston STATIC
    src/nolinear/softmax_euston.cpp
    ${CKKS_MATRIX_LIGHT_SOURCES})
configure_transformer_demo(transformer_ckks_nolinear_softmax_euston)
if(TRANSFORMER_CKKS_SOFTMAX_COMPILE_ARCH)
    target_compile_options(transformer_ckks_nolinear_softmax_euston PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-march=${TRANSFORMER_CKKS_SOFTMAX_COMPILE_ARCH}>)
endif()

add_library(transformer_ckks_nolinear_layernorm_euston STATIC
    src/nolinear/layernorm_euston.cpp
    ${CKKS_MATRIX_LIGHT_SOURCES})
configure_transformer_demo(transformer_ckks_nolinear_layernorm_euston)

add_library(transformer_ckks_nolinear_gelu_moai STATIC
    src/nolinear/gelu_moai.cpp
    ${CKKS_MATRIX_LIGHT_SOURCES})
configure_transformer_demo(transformer_ckks_nolinear_gelu_moai)

add_executable(bert_qkv_attention
    src/bert_qkv_attention.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(bert_qkv_attention)

add_executable(bert_q_attention
    src/bert_qkv_attention.cpp
    ${CKKS_MATRIX_SOURCES}
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
configure_transformer_demo(bert_q_attention)
target_compile_definitions(bert_q_attention PRIVATE
    TRANSFORMER_CKKS_Q_ONLY_DEFAULT=1
    TRANSFORMER_CKKS_DEFAULT_BRANCH_THREADS=10)

if(TRANSFORMER_CKKS_USE_EZPC_SCI)
    add_executable(bert_qk_attention_scores
        src/bert_qk_attention_scores.cpp
        ${CKKS_MATRIX_SOURCES}
        "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
    configure_transformer_demo(bert_qk_attention_scores)

    add_executable(transformer_main_ckks
        src/transformer_main_ckks.cpp
        ${CKKS_MATRIX_SOURCES}
        "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
    configure_transformer_demo(transformer_main_ckks)
endif()

if(TRANSFORMER_CKKS_USE_EZPC_SCI)
    add_executable(mpc_to_rlwe_bench
        src/mpc_to_rlwe_bench.cpp
        ${CKKS_MATRIX_SOURCES}
        "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
    configure_transformer_demo(mpc_to_rlwe_bench)
endif()

add_executable(demo_linear_qkv
    demo/demo_linear_qkv.cpp)
configure_transformer_demo(demo_linear_qkv)
target_link_libraries(demo_linear_qkv PRIVATE transformer_ckks_linear_qkv)

add_executable(demo_linear_score
    demo/demo_linear_score.cpp)
configure_transformer_demo(demo_linear_score)
target_link_libraries(demo_linear_score PRIVATE transformer_ckks_linear_score)

function(add_project_r_ptct_matmul_bench
         target_name model_name operator_name output_size shared_size)
    add_executable(${target_name}
        demo/demo_project_r_qkv_matmul.cpp
        ${CKKS_MATRIX_SOURCES})
    configure_transformer_demo(${target_name})
    target_compile_definitions(${target_name} PRIVATE
        BENCH_MODEL_NAME="${model_name}"
        BENCH_OPERATOR_NAME="${operator_name}"
        BENCH_OUTPUT_SIZE=${output_size}
        BENCH_SHARED_SIZE=${shared_size})
endfunction()

function(add_project_r_score_matmul_bench
         target_name model_name num_heads ring_degree scale_bits)
    add_executable(${target_name}
        demo/demo_project_r_score_matmul.cpp
        ${CKKS_MATRIX_SOURCES}
        "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp")
    configure_transformer_demo(${target_name})
    target_compile_definitions(${target_name} PRIVATE
        BENCH_MODEL_NAME="${model_name}"
        BENCH_NUM_HEADS=${num_heads}
        BENCH_RING_DEGREE=${ring_degree}
        BENCH_SCALE_BITS=${scale_bits})
endfunction()

add_project_r_ptct_matmul_bench(
    project_r_qkv_bert_base_128 "bert-base-128"
    "QKV_PT_CT_stacked" 2304 768)
add_project_r_ptct_matmul_bench(
    project_r_qkv_bert_large_128 "bert-large-128"
    "QKV_PT_CT_stacked" 3072 1024)
add_project_r_ptct_matmul_bench(
    project_r_mha_bert_base_128 "bert-base-128"
    "Multi_head_attention_PT_CT" 768 768)
add_project_r_ptct_matmul_bench(
    project_r_mha_bert_large_128 "bert-large-128"
    "Multi_head_attention_PT_CT" 1024 1024)
add_project_r_ptct_matmul_bench(
    project_r_fc1_bert_base_128 "bert-base-128"
    "FC1_PT_CT" 3072 768)
add_project_r_ptct_matmul_bench(
    project_r_fc1_bert_large_128 "bert-large-128"
    "FC1_PT_CT" 4096 1024)
add_project_r_ptct_matmul_bench(
    project_r_fc2_bert_base_128 "bert-base-128"
    "FC2_PT_CT" 768 3072)
add_project_r_ptct_matmul_bench(
    project_r_fc2_bert_large_128 "bert-large-128"
    "FC2_PT_CT" 1024 4096)
add_project_r_score_matmul_bench(
    project_r_score_bert_base_128 "bert-base-128" 12 4096 32)
target_compile_definitions(project_r_score_bert_base_128 PRIVATE
    BENCH_OPERATOR_NAME="Q_times_KT_CT_CT"
    BENCH_LOGICAL_SHAPE="heads*128x64_times_64x128")
add_project_r_score_matmul_bench(
    project_r_score_bert_large_128 "bert-large-128" 16 4096 32)
target_compile_definitions(project_r_score_bert_large_128 PRIVATE
    BENCH_OPERATOR_NAME="Q_times_KT_CT_CT"
    BENCH_LOGICAL_SHAPE="heads*128x64_times_64x128")

add_project_r_score_matmul_bench(
    project_r_softmax_vh_bert_base_128 "bert-base-128" 12 4096 32)
target_compile_definitions(project_r_softmax_vh_bert_base_128 PRIVATE
    BENCH_OPERATOR_NAME="Softmax_times_Vh_CT_CT"
    BENCH_LOGICAL_SHAPE="heads*128x128_times_128x64")
add_project_r_score_matmul_bench(
    project_r_softmax_vh_bert_large_128 "bert-large-128" 16 4096 32)
target_compile_definitions(project_r_softmax_vh_bert_large_128 PRIVATE
    BENCH_OPERATOR_NAME="Softmax_times_Vh_CT_CT"
    BENCH_LOGICAL_SHAPE="heads*128x128_times_128x64")

add_executable(demo_attention_head
    demo/demo_attention_head.cpp)
configure_transformer_demo(demo_attention_head)
target_link_libraries(demo_attention_head PRIVATE transformer_ckks_attention_head)

add_executable(demo_multi_head_attention
    demo/demo_multi_head_attention.cpp)
configure_transformer_demo(demo_multi_head_attention)
target_link_libraries(demo_multi_head_attention PRIVATE
    transformer_ckks_multi_head_attention)

add_executable(demo_linear_fc1
    demo/demo_linear_fc1.cpp)
configure_transformer_demo(demo_linear_fc1)
target_link_libraries(demo_linear_fc1 PRIVATE
    transformer_ckks_linear_fc1)

add_executable(demo_linear_fc2
    demo/demo_linear_fc2.cpp)
configure_transformer_demo(demo_linear_fc2)
target_link_libraries(demo_linear_fc2 PRIVATE
    transformer_ckks_linear_fc2)

add_executable(demo_nolinear_softmax_euston
    demo/demo_nolinear_softmax_euston.cpp)
configure_transformer_demo(demo_nolinear_softmax_euston)
target_link_libraries(demo_nolinear_softmax_euston PRIVATE
    transformer_ckks_nolinear_softmax_euston)

add_executable(demo_nolinear_layernorm_euston
    demo/demo_nolinear_layernorm_euston.cpp)
configure_transformer_demo(demo_nolinear_layernorm_euston)
target_link_libraries(demo_nolinear_layernorm_euston PRIVATE
    transformer_ckks_nolinear_layernorm_euston)

add_executable(demo_nolinear_gelu_moai
    demo/demo_nolinear_gelu_moai.cpp)
configure_transformer_demo(demo_nolinear_gelu_moai)
target_link_libraries(demo_nolinear_gelu_moai PRIVATE
    transformer_ckks_nolinear_gelu_moai)

add_executable(demo_encoder_layer
    demo/demo_encoder_layer.cpp)
configure_transformer_demo(demo_encoder_layer)
target_link_libraries(demo_encoder_layer PRIVATE
    transformer_ckks_linear_qkv
    transformer_ckks_linear_score
    transformer_ckks_nolinear_softmax_euston
    transformer_ckks_attention_head
    transformer_ckks_multi_head_attention
    transformer_ckks_nolinear_layernorm_euston
    transformer_ckks_linear_fc1
    transformer_ckks_nolinear_gelu_moai
    transformer_ckks_linear_fc2)

add_executable(demo_encoder_24layer
    demo/demo_encoder_24layer.cpp)
configure_transformer_demo(demo_encoder_24layer)
target_link_libraries(demo_encoder_24layer PRIVATE
    transformer_ckks_linear_qkv
    transformer_ckks_linear_score
    transformer_ckks_nolinear_softmax_euston
    transformer_ckks_attention_head
    transformer_ckks_multi_head_attention
    transformer_ckks_nolinear_layernorm_euston
    transformer_ckks_linear_fc1
    transformer_ckks_nolinear_gelu_moai
    transformer_ckks_linear_fc2)
