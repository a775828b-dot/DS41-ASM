cmake_minimum_required(VERSION 3.22)
project(ds41_asm VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Hardware ruling #1 (M0-3): MUST pass explicit -gencode arch=compute_120a,code=sm_120a
# so ptxas accepts SM120a-only cvt.rn.satfinite.e2m1x2.f32 and mma.sync.aligned.kind::mxf4.
set(DS41_CUDA_GENCODE "-gencode=arch=compute_120a,code=sm_120a" CACHE STRING "SM120a gencode flags")
set(CMAKE_CUDA_ARCHITECTURES OFF)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

find_library(URING_LIB NAMES uring REQUIRED)
find_library(NUMA_LIB NAMES numa REQUIRED)

set(DS41_CXX_FLAGS
    -O3
    -march=znver4
    -mavx512f
    -mavx512bw
    -mavx512vl
    -mavx512bf16
    -mavx512vbmi
    -fno-omit-frame-pointer
    -Wall
    -Wextra
    -Wno-unused-function
)

set(DS41_CUDA_FLAGS
    -O3
    --use_fast_math
    ${DS41_CUDA_GENCODE}
    --expt-relaxed-constexpr
    -Xptxas=-v
    -Xcompiler=-O3,-fPIC,-Wall,-Wextra,-Wno-unused-function
)

add_library(ds41_asm SHARED
    csrc/vram_c1_1m_layout.cpp
    csrc/optane_engram_uring.cpp
    csrc/prefill_dualbus_pyramid.cpp
    csrc/engine_zen4.cpp
    csrc/tiered_kvstore_uring.cpp
    csrc/stage_dma_and_nvme_p2p.cpp
    csrc/rest_dual_corpus.cpp
    kernels_sm120/k1_mhc_norm_mxfp8.cu
    kernels_sm120/k2_fp4_mla_stream_topk.cu
    kernels_sm120/k3_invrope_woa_wob_post.cu
    kernels_sm120/k5_moe_m16n8k32_and_ebd.cu
    kernels_sm120/k6_tridraft_funnel_specinfer.cu
    kernels_sm120/megakernel_decode_sm120.cu
)

target_include_directories(ds41_asm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(ds41_asm PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${DS41_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)

target_link_libraries(ds41_asm PUBLIC
    CUDA::cuda_driver
    CUDA::cudart
    ${URING_LIB}
    ${NUMA_LIB}
    Threads::Threads
    dl
)

# ---- Standalone SM120a .cubin Images Hot-Loaded by Host CUDA-Graph Runtime ----
set(DS41_STANDALONE_CUBINS)
foreach(DS41_CUBIN_SRC
    k2_fp4_mla_stream_topk
    k3_invrope_woa_wob_post
    k6_tridraft_funnel_specinfer
)
    set(DS41_CUBIN_OUT "${CMAKE_CURRENT_BINARY_DIR}/${DS41_CUBIN_SRC}.sm_120a.cubin")
    add_custom_command(
        OUTPUT "${DS41_CUBIN_OUT}"
        COMMAND "${CMAKE_CUDA_COMPILER}"
            -O3
            --use_fast_math
            --expt-relaxed-constexpr
            -std=c++17
            ${DS41_CUDA_GENCODE}
            -cubin
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm120/${DS41_CUBIN_SRC}.cu"
            -o "${DS41_CUBIN_OUT}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm120/${DS41_CUBIN_SRC}.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/ds41_asm_abi.h"
        COMMENT "Compiling standalone SM120a cubin ${DS41_CUBIN_SRC}.sm_120a.cubin"
        VERBATIM
    )
    list(APPEND DS41_STANDALONE_CUBINS "${DS41_CUBIN_OUT}")
endforeach()
add_custom_target(ds41_sm120a_cubins ALL DEPENDS ${DS41_STANDALONE_CUBINS})

# ---- M1 Verification & Benchmark Binaries ----
add_executable(test_m1_vram_layout tests/test_m1_vram_layout.cpp)
target_compile_options(test_m1_vram_layout PRIVATE ${DS41_CXX_FLAGS})
target_link_libraries(test_m1_vram_layout PRIVATE ds41_asm)

add_executable(test_m1_k2_indexer tests/test_m1_k2_indexer.cu)
target_compile_options(test_m1_k2_indexer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m1_k2_indexer PRIVATE ds41_asm)

add_executable(test_m1_optane_engram tests/test_m1_optane_engram.cpp)
target_compile_options(test_m1_optane_engram PRIVATE ${DS41_CXX_FLAGS})
target_link_libraries(test_m1_optane_engram PRIVATE ds41_asm)

add_executable(test_m1_pyramid_prefill tests/test_m1_pyramid_prefill.cu)
target_compile_options(test_m1_pyramid_prefill PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m1_pyramid_prefill PRIVATE ds41_asm)

# ---- M2 Op-1/Op-2/Op-3/Op-4 Verification & Benchmark Binaries ----
add_executable(test_m2_zen4_engine tests/test_m2_zen4_engine.cpp)
target_compile_options(test_m2_zen4_engine PRIVATE ${DS41_CXX_FLAGS})
target_link_libraries(test_m2_zen4_engine PRIVATE ds41_asm)

add_executable(test_m2_sm120_megakernel tests/test_m2_sm120_megakernel.cu)
target_compile_options(test_m2_sm120_megakernel PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m2_sm120_megakernel PRIVATE ds41_asm)

# ---- M3 Tiered KV Store, Non-128 Snapshot, Dual-Bus <16K & EBD Verification Binaries ----
add_executable(test_m3_tiered_kv_and_snapshot tests/test_m3_tiered_kv_and_snapshot.cpp)
target_compile_options(test_m3_tiered_kv_and_snapshot PRIVATE ${DS41_CXX_FLAGS})
target_link_libraries(test_m3_tiered_kv_and_snapshot PRIVATE ds41_asm)

add_executable(test_m3_dualbus_and_ebd tests/test_m3_dualbus_and_ebd.cu)
target_compile_options(test_m3_dualbus_and_ebd PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m3_dualbus_and_ebd PRIVATE ds41_asm)

# ---- M4a Bare CUcontext Unified Runtime Minimal Vertical Slice Verification ----
add_executable(test_m4a_bare_runtime tests/test_m4a_bare_runtime.cu)
target_compile_options(test_m4a_bare_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m4a_bare_runtime PRIVATE ds41_asm)

# ---- M4b Tri-Source Lossless Draft (Full-1M SAM + REST + N-gram) & T8 Dynamic Tree SpecInfer ----
add_executable(test_m4b_tridraft_specinfer tests/test_m4b_tridraft_specinfer.cu)
target_compile_options(test_m4b_tridraft_specinfer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DS41_CUDA_FLAGS}>
)
target_link_libraries(test_m4b_tridraft_specinfer PRIVATE ds41_asm)

enable_testing()
add_test(NAME m1_vram_layout COMMAND test_m1_vram_layout)
add_test(NAME m4a_bare_runtime COMMAND test_m4a_bare_runtime)
add_test(NAME m4b_tridraft_specinfer COMMAND test_m4b_tridraft_specinfer)

option(DS41_BUILD_ASAN_TESTS "Build ASan/UBSan CPU verification target" ON)
if(DS41_BUILD_ASAN_TESTS)
    add_executable(test_m2_zen4_asan
        csrc/engine_zen4.cpp
        csrc/vram_c1_1m_layout.cpp
        tests/test_m2_zen4_engine.cpp
    )
    target_include_directories(test_m2_zen4_asan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_compile_options(test_m2_zen4_asan PRIVATE
        ${DS41_CXX_FLAGS}
        -fsanitize=address,undefined
        -fno-sanitize-recover=all
    )
    target_link_options(test_m2_zen4_asan PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_m2_zen4_asan PRIVATE
        CUDA::cuda_driver
        CUDA::cudart
        ${NUMA_LIB}
        Threads::Threads
        dl
    )
endif()
