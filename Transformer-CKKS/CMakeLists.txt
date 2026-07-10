cmake_minimum_required(VERSION 3.16)

project(chameleon_transformer_ckks LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(CHAMELEON_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(CHAMELEON_ROOT "${CHAMELEON_DEFAULT_ROOT}" CACHE PATH "Chameleon CPU root")
set(CHAMELEON_SEAL_PREFIX
    "${CHAMELEON_ROOT}/local-seal41-bs"
    CACHE PATH "Patched SEAL 4.1-bs installation")
set(CHAMELEON_OPENBLAS_ROOT
    "${CHAMELEON_ROOT}/local-openblas-real"
    CACHE PATH "OpenBLAS installation")

list(PREPEND CMAKE_PREFIX_PATH "${CHAMELEON_SEAL_PREFIX}")
find_package(SEAL 4.1 CONFIG REQUIRED)
find_package(HEXL CONFIG REQUIRED)
find_package(OpenMP)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

find_path(CHAMELEON_OPENBLAS_INCLUDE_DIR
    NAMES cblas.h
    PATHS "${CHAMELEON_OPENBLAS_ROOT}/include"
    NO_DEFAULT_PATH)
find_library(CHAMELEON_OPENBLAS_LIBRARY
    NAMES openblas
    PATHS "${CHAMELEON_OPENBLAS_ROOT}/lib"
    NO_DEFAULT_PATH)
if(NOT CHAMELEON_OPENBLAS_INCLUDE_DIR OR NOT CHAMELEON_OPENBLAS_LIBRARY)
    message(FATAL_ERROR
        "OpenBLAS not found below ${CHAMELEON_OPENBLAS_ROOT}")
endif()
set(CMAKE_BUILD_RPATH "${CHAMELEON_OPENBLAS_ROOT}/lib")
message(STATUS "SEAL backend: patched 4.1-bs at ${CHAMELEON_SEAL_PREFIX}")
message(STATUS "BLAS backend: ${CHAMELEON_OPENBLAS_LIBRARY}")

option(TRANSFORMER_CKKS_USE_EZPC_SCI
    "Enable EzPC/SCI two-party support" OFF)
option(TRANSFORMER_CKKS_USE_VOLE_OT
    "Use Ferret/SilentOT-backed EzPC SCI" OFF)
set(EZPC_ROOT "${CHAMELEON_ROOT}/EzPC" CACHE PATH "EzPC root")

if(TRANSFORMER_CKKS_USE_EZPC_SCI)
    if(TRANSFORMER_CKKS_USE_VOLE_OT)
        set(_CHAMELEON_SCI_DEFAULT "${EZPC_ROOT}/SCI/build-ferret/install")
    else()
        set(_CHAMELEON_SCI_DEFAULT "${EZPC_ROOT}/SCI/build/install")
    endif()
    set(SCI_INSTALL_PREFIX "${_CHAMELEON_SCI_DEFAULT}"
        CACHE PATH "SCI install prefix")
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
        set(sci_lib_path
            "${SCI_LIBRARY_DIR}/lib${sci_lib_name}.a")
        if(NOT EXISTS "${sci_lib_path}")
            message(FATAL_ERROR
                "EzPC SCI library not found: ${sci_lib_path}")
        endif()
        add_library(EzPC::${sci_lib_name} STATIC IMPORTED GLOBAL)
        set_target_properties(EzPC::${sci_lib_name} PROPERTIES
            IMPORTED_LOCATION "${sci_lib_path}"
            INTERFACE_INCLUDE_DIRECTORIES "${SCI_INCLUDE_DIR}")
    endforeach()
endif()

function(configure_chameleon_cpu_target target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CHAMELEON_ROOT}/CKKS-Matrix/src"
        "${CHAMELEON_OPENBLAS_INCLUDE_DIR}")
    target_compile_definitions(${target_name} PRIVATE
        CKKS_MATRIX_USE_OPENBLAS=1
        TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS=1)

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
        "${CHAMELEON_OPENBLAS_LIBRARY}"
        OpenSSL::SSL
        OpenSSL::Crypto
        gmp
        Threads::Threads)
    if(TRANSFORMER_CKKS_USE_EZPC_SCI)
        foreach(sci_lib_name IN LISTS SCI_LIBRARY_NAMES)
            target_link_libraries(${target_name} PRIVATE
                EzPC::${sci_lib_name})
        endforeach()
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(${target_name} PRIVATE
        -maes
        -mrdseed
        -msse4.1
        -mavx
        -mavx2
        -faligned-new
        -Wno-deprecated-declarations)
endfunction()

set(CKKS_MATRIX_SRC_DIR "${CHAMELEON_ROOT}/CKKS-Matrix/src")
set(CHAMELEON_CPU_RUNTIME_SOURCES
    src/linear/linear_QKV.cpp
    src/linear/linear_score.cpp
    src/linear/attention_head.cpp
    src/linear/multi_head_attention.cpp
    src/linear/linear_fc1.cpp
    src/linear/linear_fc2.cpp
    src/nolinear/softmax_euston.cpp
    src/nolinear/layernorm_euston.cpp
    src/nolinear/gelu_moai.cpp
    "${CKKS_MATRIX_SRC_DIR}/algorithm2.cpp"
    "${CKKS_MATRIX_SRC_DIR}/blas_ppmm.cpp"
    "${CKKS_MATRIX_SRC_DIR}/matrix.cpp"
    "${CKKS_MATRIX_SRC_DIR}/modular_arith.cpp"
    "${CKKS_MATRIX_SRC_DIR}/options.cpp"
    "${CKKS_MATRIX_SRC_DIR}/rlwe_batch_ccmm.cpp"
    "${CKKS_MATRIX_SRC_DIR}/seal_helpers.cpp"
    "${CKKS_MATRIX_SRC_DIR}/seal_low_level.cpp"
    "${CKKS_MATRIX_SRC_DIR}/timing.cpp")

add_library(transformer_ckks_runtime STATIC
    ${CHAMELEON_CPU_RUNTIME_SOURCES})
configure_chameleon_cpu_target(transformer_ckks_runtime)

add_executable(demo_encoder_24layer
    demo/demo_encoder_24layer.cpp)
configure_chameleon_cpu_target(demo_encoder_24layer)
target_link_libraries(demo_encoder_24layer PRIVATE
    transformer_ckks_runtime)
