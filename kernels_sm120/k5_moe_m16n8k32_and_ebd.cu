// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M2 Op-1 Hot-Slot MoE & Exact Bit-Deterministic (EBD) Combine (SM120a):
//   - Mandatory ld.global.L2::evict_first.v4.u32 streaming cache hint for all hot-slot MXFP4
//     weights so streaming 300+ MB of hot experts NEVER evicts the 60.0 MiB persisting L2
//     dense weight carveout (wqa_wkva + wq_b)!
//   - Deterministic EBD FP32 reduction strictly ordered by route index k = 0..5 (0 atomicAdd,
//     100% SHA-256 bit-reproducible across repeated runs).

#include "ds41_asm_abi.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 ld_global_u4_evict_first(const uint4* ptr, uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ uint4 ld_global_u4_cached(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_global_u8_evict_first(const uint8_t* ptr, uint64_t policy) {
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(policy));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t q) {
    // Branchless E2M1 LUT in registers: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[q & 7u];
    return (q & 8u) ? -v : v;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 w_packed16, uint8_t sf, const uint4* x_bf16_v4) {
    // 16 bytes of packed E2M1 = 32 FP4 weights = 4 x uint4 (32 x BF16) of activations
    const uint32_t w32[4] = {w_packed16.x, w_packed16.y, w_packed16.z, w_packed16.w};
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 x4 = __ldg(x_bf16_v4 + p);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
        uint32_t bits = w32[p];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte_v = (bits >> (b * 8)) & 0xFFu;
            float w0 = e2m1_nibble_to_f32(byte_v & 0x0Fu);
            float w1 = e2m1_nibble_to_f32(byte_v >> 4);
            float2 xf = __bfloat1622float2(xb[b]);
            acc = fmaf(w0, xf.x, fmaf(w1, xf.y, acc));
        }
    }
    return acc * ue8m0_to_f32(sf);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

// Phase 1: Hot-slot Gate/Up (w13 [S_hot, 4608, 2560] packed E2M1 + [S_hot, 4608, 160] UE8M0)
// Grid: (ceil(2304/4)=576, M*6), Block: 128 threads (4 warps -> 4 rows/block)
template <bool EVICT_FIRST>
__global__ void __launch_bounds__(128, 6) k5_hot_moe_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,     // [M, 5120]
    const uint8_t* __restrict__ hot_w13_fp4,      // [S_hot, 4608, 2560]
    const uint8_t* __restrict__ hot_w13_sf,       // [S_hot, 4608, 160]
    const int32_t* __restrict__ hot_slot_ids,     // [M * 6]
    __nv_bfloat16* __restrict__ mid_bf16,         // [M * 6, 2304]
    int32_t S_hot,
    float swiglu_limit
) {
    constexpr int H = DS41_HIDDEN_SIZE;      // 5120
    constexpr int I = DS41_MOE_INTER_SIZE;   // 2304
    constexpr int ROW_FP4_B = H >> 1;        // 2560 bytes = 160 x uint4
    constexpr int N_BLK = H >> 5;            // 160

    const int route_idx = blockIdx.y;
    const int slot = hot_slot_ids[route_idx];
    if (slot < 0 || slot >= S_hot) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp;
    if (row >= I) return;

    const int tok = route_idx / DS41_TOPK_EXPERTS;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok) * H);

    const size_t slot_w_off = static_cast<size_t>(slot) * (2ULL * I) * ROW_FP4_B;
    const size_t slot_s_off = static_cast<size_t>(slot) * (2ULL * I) * N_BLK;
    const uint4* w1_row = reinterpret_cast<const uint4*>(hot_w13_fp4 + slot_w_off + static_cast<size_t>(row) * ROW_FP4_B);
    const uint4* w3_row = reinterpret_cast<const uint4*>(hot_w13_fp4 + slot_w_off + static_cast<size_t>(I + row) * ROW_FP4_B);
    const uint8_t* s1_row = hot_w13_sf + slot_s_off + static_cast<size_t>(row) * N_BLK;
    const uint8_t* s3_row = hot_w13_sf + slot_s_off + static_cast<size_t>(I + row) * N_BLK;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const uint64_t ef_pol = EVICT_FIRST ? l2_evict_first_policy() : 0ULL;

    // 160 blocks / 32 threads = exactly 5 iterations per warp!
    for (int blk = lane; blk < N_BLK; blk += 32) {
        uint4 wg = EVICT_FIRST ? ld_global_u4_evict_first(w1_row + blk, ef_pol) : ld_global_u4_cached(w1_row + blk);
        uint4 wu = EVICT_FIRST ? ld_global_u4_evict_first(w3_row + blk, ef_pol) : ld_global_u4_cached(w3_row + blk);
        uint8_t sg = EVICT_FIRST ? ld_global_u8_evict_first(s1_row + blk, ef_pol) : __ldg(s1_row + blk);
        uint8_t su = EVICT_FIRST ? ld_global_u8_evict_first(s3_row + blk, ef_pol) : __ldg(s3_row + blk);
        const uint4* xb = x_v4 + (blk << 2);
        acc_g += dot32_mxfp4_bf16(wg, sg, xb);
        acc_u += dot32_mxfp4_bf16(wu, su, xb);
    }

    float g = warp_sum_f32(acc_g);
    float u = warp_sum_f32(acc_u);
    if (lane == 0) {
        mid_bf16[static_cast<size_t>(route_idx) * I + row] = __float2bfloat16_rn(clamped_swiglu_f32(g, u, swiglu_limit));
    }
}

// Phase 2: Hot-slot Down (w2 [S_hot, 5120, 1152] packed E2M1 + [S_hot, 5120, 72] UE8M0)
// + Deterministic EBD (Exact Bit-Deterministic) FP32 ordered reduction across k = 0..5!
// Grid: (1280, M), Block: 128 threads (4 warps -> 4 output hidden cols per block).
// Zero atomicAdd: each warp iterates strictly k = 0, 1, 2, 3, 4, 5 in fixed order!
template <bool EVICT_FIRST>
__global__ void __launch_bounds__(128, 6) k5_hot_moe_down_ebd_kernel(
    const __nv_bfloat16* __restrict__ mid_bf16,   // [M * 6, 2304]
    const uint8_t* __restrict__ hot_w2_fp4,       // [S_hot, 5120, 1152]
    const uint8_t* __restrict__ hot_w2_sf,        // [S_hot, 5120, 72]
    const int32_t* __restrict__ hot_slot_ids,     // [M, 6]
    const float* __restrict__ route_weights,      // [M, 6]
    float* __restrict__ ebd_f32,                  // [M, 5120]
    __nv_bfloat16* __restrict__ out_bf16,         // [M, 5120]
    int32_t S_hot
) {
    constexpr int H = DS41_HIDDEN_SIZE;      // 5120
    constexpr int I = DS41_MOE_INTER_SIZE;   // 2304
    constexpr int ROW_FP4_B = I >> 1;        // 1152 bytes = 72 x uint4
    constexpr int N_BLK = I >> 5;            // 72

    const int tok = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x << 2) + warp;
    if (col >= H) return;

    float ebd_acc = 0.0f;
    const uint64_t ef_pol = EVICT_FIRST ? l2_evict_first_policy() : 0ULL;

    #pragma unroll
    for (int k = 0; k < DS41_TOPK_EXPERTS; ++k) {
        const int route_idx = tok * DS41_TOPK_EXPERTS + k;
        const int slot = hot_slot_ids[route_idx];
        if (slot < 0 || slot >= S_hot) continue;

        const float rw = route_weights[route_idx];
        const uint4* m_v4 = reinterpret_cast<const uint4*>(mid_bf16 + static_cast<size_t>(route_idx) * I);
        const size_t slot_w_off = static_cast<size_t>(slot) * H * ROW_FP4_B;
        const size_t slot_s_off = static_cast<size_t>(slot) * H * N_BLK;
        const uint4* w2_row = reinterpret_cast<const uint4*>(hot_w2_fp4 + slot_w_off + static_cast<size_t>(col) * ROW_FP4_B);
        const uint8_t* s2_row = hot_w2_sf + slot_s_off + static_cast<size_t>(col) * N_BLK;

        float acc = 0.0f;
        for (int blk = lane; blk < N_BLK; blk += 32) {
            uint4 wd = EVICT_FIRST ? ld_global_u4_evict_first(w2_row + blk, ef_pol) : ld_global_u4_cached(w2_row + blk);
            uint8_t sd = EVICT_FIRST ? ld_global_u8_evict_first(s2_row + blk, ef_pol) : __ldg(s2_row + blk);
            acc += dot32_mxfp4_bf16(wd, sd, m_v4 + (blk << 2));
        }
        float sum = warp_sum_f32(acc);
        if (lane == 0) {
            ebd_acc = fmaf(sum, rw, ebd_acc);
        }
    }

    if (lane == 0) {
        const size_t out_idx = static_cast<size_t>(tok) * H + col;
        if (ebd_f32) ebd_f32[out_idx] = ebd_acc;
        out_bf16[out_idx] = __float2bfloat16_rn(ebd_acc);
    }
}

} // namespace

extern "C" {

ds41_status_t ds41_k5_hot_moe_mxfp4_evict_first(
    const uint16_t* d_x_bf16,
    const uint8_t*  d_hot_w13_fp4,
    const uint8_t*  d_hot_w13_sf,
    const uint8_t*  d_hot_w2_fp4,
    const uint8_t*  d_hot_w2_sf,
    const int32_t*  d_hot_slot_ids,
    const float*    d_route_weights,
    uint16_t*       d_mid_bf16,
    float*          d_ebd_f32,
    uint16_t*       d_out_bf16,
    int32_t         M,
    int32_t         S_hot,
    float           swiglu_limit,
    int32_t         use_evict_first,
    void*           cuda_stream
) {
    if (!d_x_bf16 || !d_hot_w13_fp4 || !d_hot_w13_sf || !d_hot_w2_fp4 || !d_hot_w2_sf ||
        !d_hot_slot_ids || !d_route_weights || !d_mid_bf16 || !d_out_bf16 || M <= 0 || S_hot <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid_gu((DS41_MOE_INTER_SIZE + 3) / 4, M * DS41_TOPK_EXPERTS);
    dim3 grid_dn((DS41_HIDDEN_SIZE + 3) / 4, M);

    if (use_evict_first) {
        k5_hot_moe_gate_up_kernel<true><<<grid_gu, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_x_bf16),
            d_hot_w13_fp4, d_hot_w13_sf, d_hot_slot_ids,
            reinterpret_cast<__nv_bfloat16*>(d_mid_bf16), S_hot, swiglu_limit
        );
        k5_hot_moe_down_ebd_kernel<true><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_mid_bf16),
            d_hot_w2_fp4, d_hot_w2_sf, d_hot_slot_ids, d_route_weights,
            d_ebd_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), S_hot
        );
    } else {
        k5_hot_moe_gate_up_kernel<false><<<grid_gu, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_x_bf16),
            d_hot_w13_fp4, d_hot_w13_sf, d_hot_slot_ids,
            reinterpret_cast<__nv_bfloat16*>(d_mid_bf16), S_hot, swiglu_limit
        );
        k5_hot_moe_down_ebd_kernel<false><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_mid_bf16),
            d_hot_w2_fp4, d_hot_w2_sf, d_hot_slot_ids, d_route_weights,
            d_ebd_f32, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), S_hot
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

} // extern "C"
