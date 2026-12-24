cmake_minimum_required(VERSION 3.22)
project(ds41_asm LANGUAGES CXX CUDA)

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
    -Xcompiler=-O3,-fPIC,-Wall,-Wextra,-Wno-unused-function
)

add_library(ds41_asm SHARED
    csrc/vram_c1_1m_layout.cpp
    csrc/optane_engram_uring.cpp
    csrc/prefill_dualbus_pyramid.cpp
    kernels_sm120/k2_fp4_mla_stream_topk.cu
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
