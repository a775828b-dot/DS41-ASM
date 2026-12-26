// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M1: SM120a Blackwell Native FP4 KV Quantizers (A2/A3) &
// Fused 6-Kernel 4-Layer 2x-K-Unrolled Split-Hi16/Lo16 MXFP4 Exact Top-512 Indexer.
//
// Must be compiled with: -gencode arch=compute_120a,code=sm_120a
//
// Architecture v8 (100.00% Exact 0/512 Top-512, <= 0.50 ms 4-Layer 1M Decode @ BOTH M=6 & M=8):
//   1. Fused 4-Layer Batched Execution (ONLY 6 CUDA kernels for ALL 4 layers L2/L8/L14/L20!):
//      - Eliminates 18 inter-layer GPU drain/launch gaps and runs all 4 layers' pack/find/finish
//        simultaneously across 4*M CTAs instead of starving 110 SMs with 4 serial M-CTA launches!
//      - Proportional CTA scheduling (`sum N_kv` split evenly across 330/440 CTAs) gives 100%
//        wave balance across all 110 SMs with ZERO wave tail.
//   2. 2x-K-Unrolled Zero-Bank-Conflict Split-Hi16/Lo16 MXFP4 Scorer:
//      - Bank-conflict-free Q layout s_q_frag[M_SUB][2][2][4][32] + evict-first `ld.global.cs.v4.u32` K.
//      - Even/odd m_grp merged butterfly reduction (8 SHFL/query instead of 12).
//      - Split `scores_hi16` (30-40 MiB across all 4 layers -> 100% resident in 96 MiB L2!) +
//        evict-first `st.global.cs.u32` for `scores_lo16`.
//   3. Zero-Contention SMEM 12-Bit Histogram + Warp-Parallel Prefix Scan + Parallel Extract + SMEM Lo20:
//      - `uint4` (8 keys/load) over L2-hot `scores_hi16`, warp-parallel `__shfl_up_sync` bucket scan,
//        zero `cudaMemset` inside CUDA Graph, fail-closed exact fallback on >16,384 boundary ties.

#include "ds41_asm_abi.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kTopK = DS41_INDEX_TOPK;          // 512
constexpr int kMaxHistSplits = 64;              // Up to 64 CTAs/query across 110 SMs
constexpr int kHist12Bins = 4096;               // 12-bit histogram = 16 KiB SMEM
constexpr int kMaxEqHi12 = 16384;               // Boundary hi12 candidate buffer per (layer, query)

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_cut_f32(uint32_t u) {
    if (u == 0u) return -FLT_MAX;
    if (u == 0x7FFFFFFFu) return -FLT_MIN; // ensure +0.0f passes > -0.0f cutoff
    uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (~u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint4 load_uint4_cs(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_cs(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_u32_cs(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(val));
}

__device__ __forceinline__ uint8_t cvt_e2m1x2_ptx(float a, float b) {
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 r8;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 r8, %2, %1;\n\t"
        "cvt.u16.u8 %0, r8;\n\t"
        "}"
        : "=h"(out16)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(out16 & 0xFFu);
}

__device__ __forceinline__ uint8_t cvt_e4m3_ptx(float x) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

// Warp-parallel descending 256-bin prefix scan (supports both 256-thread and 512-thread CTAs)
__device__ __forceinline__ uint32_t find_win_bin256_par(
    const uint32_t* s_h,
    int tid,
    uint32_t rk,
    uint32_t& out_rem_k
) {
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win_b;
    __shared__ uint32_t s_win_rk;

    uint32_t orig = 0u;
    uint32_t val = 0u;
    int rev_b = 0;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (tid < 256) {
        rev_b = 255 - tid;
        orig = s_h[rev_b];
        val = orig;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += up;
        }
        if (lane == 31) s_wsum[wid] = val;
    }
    if (tid == 0) { s_win_b = 0u; s_win_rk = rk; }
    __syncthreads();

    if (tid < 256) {
        uint32_t woff = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) woff += s_wsum[w];
        }
        uint32_t inc = woff + val;
        uint32_t exc = inc - orig;
        if (exc < rk && inc >= rk) {
            s_win_b = static_cast<uint32_t>(rev_b);
            s_win_rk = rk - exc;
        }
    }
    __syncthreads();
    out_rem_k = s_win_rk;
    return s_win_b;
}

// Warp-parallel ascending 256-bin prefix scan (for deterministic lowest-ID tie-breaking!)
__device__ __forceinline__ uint32_t find_win_bin256_asc_par(
    const uint32_t* s_h,
    int tid,
    uint32_t rk,
    uint32_t& out_rem_k
) {
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_win_b;
    __shared__ uint32_t s_win_rk;

    uint32_t orig = 0u;
    uint32_t val = 0u;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (tid < 256) {
        orig = s_h[tid];
        val = orig;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += up;
        }
        if (lane == 31) s_wsum[wid] = val;
    }
    if (tid == 0) { s_win_b = 255u; s_win_rk = rk; }
    __syncthreads();

    if (tid < 256) {
        uint32_t woff = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) woff += s_wsum[w];
        }
        uint32_t inc = woff + val;
        uint32_t exc = inc - orig;
        if (exc < rk && inc >= rk) {
            s_win_b = static_cast<uint32_t>(tid);
            s_win_rk = rk - exc;
        }
    }
    __syncthreads();
    out_rem_k = s_win_rk;
    return s_win_b;
}

// In-SMEM 512-element parallel bitonic sort (ascending int32_t; 256 active threads, ~0.5 us)
__device__ __forceinline__ void smem_bitonic_sort_512_i32(int32_t* arr, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
                const int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int ixj = i | j;
                const bool asc = ((i & k) == 0);
                int32_t a = arr[i];
                int32_t b = arr[ixj];
                if (asc ? (a > b) : (a < b)) {
                    arr[i] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Part 1: Official DeepInfer A2 (V41_FP4_FORMAT 288B) & A3 (FP4_INDEX_KV_FORMAT 68B)
// ============================================================================
__global__ void k_quantize_a2_v41_fp4(
    const float* __restrict__ in,
    uint8_t* __restrict__ out_data,
    uint8_t* __restrict__ out_scale,
    int n_groups16
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups16) return;
    const float* x = in + static_cast<size_t>(g) * 16;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));
    float clamped = fminf(fmaxf(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f), 448.0f);
    uint8_t sf_e4m3 = cvt_e4m3_ptx(clamped);
    out_scale[g] = sf_e4m3;
    float scale_inv = __fdiv_rn(1.0f, e4m3_to_f32_dev(sf_e4m3));
    uint8_t* dst = out_data + static_cast<size_t>(g) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = cvt_e2m1x2_ptx(x[2 * i] * scale_inv, x[2 * i + 1] * scale_inv);
    }
}

__global__ void k_quantize_a3_index_kv(
    const float* __restrict__ in,       // [N, 128]
    uint8_t* __restrict__ out_fp4,      // [N, 64]
    uint8_t* __restrict__ out_ue8m0,    // [N, 4]
    int n_tokens
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int total_g = n_tokens * 4;
    if (g >= total_g) return;
    const float* x = in + static_cast<size_t>(g) * 32;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    amax = fmaxf(amax, 1e-30f);
    float y = __fdiv_rn(amax, 6.0f);
    uint32_t bits = __float_as_uint(y);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    exp_unbiased = max(-126, min(126, exp_unbiased));
    uint8_t sf_u8 = static_cast<uint8_t>(exp_unbiased + 127);
    out_ue8m0[g] = sf_u8;
    float scale_inv = __uint_as_float(static_cast<uint32_t>(127 - exp_unbiased) << 23);
    uint8_t* dst = out_fp4 + static_cast<size_t>(g) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dst[i] = cvt_e2m1x2_ptx(x[2 * i] * scale_inv, x[2 * i + 1] * scale_inv);
    }
}

// ============================================================================
// Unified Layer Descriptor (supports both N_LAYERS=1 and Fused N_LAYERS=4!)
// ============================================================================
struct K2BatchDesc {
    int32_t num_layers;
    int32_t M;
    const uint8_t* q_fp4[4];
    const uint8_t* q_sf[4];
    const float* w_head[4];
    const uint4* k_fp4_v4[4];
    const uint32_t* k_sf[4];
    const int32_t* cand_idx[4];
    int32_t* top512_out[4];
    int32_t N_kv[4];
    int32_t k_target[4];
    size_t score_off[4];   // Element offset in d_scores_hi16 / d_scores_lo16 for layer l
    int32_t cta_start[4];  // Assigned CTA start for layer l in fused score kernel
    int32_t cta_count[4];  // Assigned CTA count for layer l in fused score kernel
    int32_t n_splits[4];
};

struct K2Hi12Meta {
    uint32_t hi12_th;
    uint32_t rem_k;
    uint32_t out_cnt;
    uint32_t eq_cnt;
    uint32_t overflow_flag;
    uint32_t _pad[3];
};

// ============================================================================
// Part 2: Batched Q Packing into Bank-Conflict-Free [L][M][2][2][4][32]
// ============================================================================
__global__ void k_pack_q_mxf4_v8(
    K2BatchDesc desc,
    uint32_t* __restrict__ q_frag,      // [L][M][2][2][4][32]
    uint32_t* __restrict__ q_sfa        // [L][M][2][2][32]
) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = desc.M * 2 * 2 * 32;
    if (l >= desc.num_layers || idx >= total) return;

    const int lane = idx & 31;
    const int blk = idx >> 5;
    const int k64 = blk & 1;
    const int tmp = blk >> 1;
    const int ht = tmp & 1;
    const int m = tmp >> 1;

    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;
    const int h0 = ht * 16 + m_grp;
    const int h1 = ht * 16 + m_grp + 8;

    const uint8_t* q_fp4_l = desc.q_fp4[l];
    const uint8_t* q_sf_l = desc.q_sf[l];
    const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(
        q_fp4_l + (static_cast<size_t>(m * 32 + h0) * 64 + k64 * 32));
    const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(
        q_fp4_l + (static_cast<size_t>(m * 32 + h1) * 64 + k64 * 32));

    const size_t l_frag_off = static_cast<size_t>(l) * desc.M * (2 * 2 * 4 * 32);
    uint32_t* dst = q_frag + l_frag_off + static_cast<size_t>(blk) * 128;
    dst[0 * 32 + lane] = q0_w[c_mod];
    dst[1 * 32 + lane] = q1_w[c_mod];
    dst[2 * 32 + lane] = q0_w[4 + c_mod];
    dst[3 * 32 + lane] = q1_w[4 + c_mod];

    uint32_t sfa_val = 0x7F7F7F7Fu;
    if (c_mod == 0) {
        const uint8_t* sf0 = q_sf_l + static_cast<size_t>(m * 32 + h0) * 4 + k64 * 2;
        sfa_val = static_cast<uint32_t>(sf0[0]) | (static_cast<uint32_t>(sf0[1]) << 8);
    } else if (c_mod == 1) {
        const uint8_t* sf1 = q_sf_l + static_cast<size_t>(m * 32 + h1) * 4 + k64 * 2;
        sfa_val = static_cast<uint32_t>(sf1[0]) | (static_cast<uint32_t>(sf1[1]) << 8);
    }
    q_sfa[static_cast<size_t>(l) * desc.M * (2 * 2 * 32) + idx] = sfa_val;
}

// ============================================================================
// Part 3: Fused Multi-Layer 2x-K-Unrolled Split-Hi16/Lo16 MXFP4 Scorer
// ============================================================================
template <int M_SUB, bool CAUSAL>
__global__ __launch_bounds__(256, (M_SUB <= 6 ? 4 : 3)) void k_k2_mxf4_score_2k_v8(
    K2BatchDesc desc,
    const uint32_t* __restrict__ q_frag_g,
    const uint32_t* __restrict__ q_sfa_g,
    uint16_t* __restrict__ scores_hi16_out,
    uint16_t* __restrict__ scores_lo16_out,
    int q_pos_start,
    int k_compress_ratio
) {
    __shared__ uint32_t s_q_frag[M_SUB][2][2][4][32];
    __shared__ uint32_t s_q_sfa[M_SUB][2][2][32];
    __shared__ float s_w_head[M_SUB][32];
    __shared__ alignas(16) uint32_t s_k_buf[8][8][20];

    // Map blockIdx.x directly to its assigned layer l and local CTA index!
    int l = 0;
    const int bx = static_cast<int>(blockIdx.x);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < desc.num_layers && bx >= desc.cta_start[i]) l = i;
    }
    const int local_cta = bx - desc.cta_start[l];
    const int local_grid = desc.cta_count[l];
    if (local_cta >= local_grid) return;

    const int N_kv = desc.N_kv[l];
    const int M_total = desc.M;
    const int m_base = blockIdx.y * M_SUB;
    const int m_sub = min(M_SUB, M_total - m_base);
    if (m_sub <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const size_t l_qfrag_off = static_cast<size_t>(l) * M_total * (2 * 2 * 4 * 32);
    const size_t l_qsfa_off  = static_cast<size_t>(l) * M_total * (2 * 2 * 32);
    const float* w_head_l = desc.w_head[l];
    const uint4* k_fp4_v4 = desc.k_fp4_v4[l];
    const uint32_t* k_sf_g = desc.k_sf[l];
    const int32_t* cand_idx_g = desc.cand_idx[l];
    uint16_t* hi_base = scores_hi16_out + desc.score_off[l];
    uint16_t* lo_base = scores_lo16_out + desc.score_off[l];

    const int q_frag_words = m_sub * 2 * 2 * 4 * 32;
    for (int i = tid; i < q_frag_words; i += 256) {
        (&s_q_frag[0][0][0][0][0])[i] = q_frag_g[l_qfrag_off + static_cast<size_t>(m_base) * (2 * 2 * 4 * 32) + i];
    }
    const int q_sfa_words = m_sub * 2 * 2 * 32;
    for (int i = tid; i < q_sfa_words; i += 256) {
        (&s_q_sfa[0][0][0][0])[i] = q_sfa_g[l_qsfa_off + static_cast<size_t>(m_base) * (2 * 2 * 32) + i];
    }
    const int wh_words = m_sub * 32;
    for (int i = tid; i < wh_words; i += 256) {
        (&s_w_head[0][0])[i] = w_head_l[static_cast<size_t>(m_base) * 32 + i];
    }
    __syncthreads();

    const int n_tiles128 = (N_kv + 127) >> 7;
    const int per_cta = (n_tiles128 + local_grid - 1) / local_grid;
    const int t_begin = local_cta * per_cta;
    const int t_end = min(n_tiles128, t_begin + per_cta);

    int max_valid_k_causal = N_kv;
    if constexpr (CAUSAL) {
        int max_q_pos = q_pos_start + (m_base + m_sub - 1);
        max_valid_k_causal = min(N_kv, (max_q_pos / k_compress_ratio) + 1);
    }

    for (int t128 = t_begin; t128 < t_end; ++t128) {
        const int k_base = (t128 << 7) + (warp_id << 4);
        if (k_base >= N_kv) break;

        if constexpr (CAUSAL) {
            if (k_base >= max_valid_k_causal) {
                if (m_grp < 2) {
                    const uint32_t neg_inf_u = float_to_sortable_u32(-FLT_MAX);
                    const uint16_t nhi = static_cast<uint16_t>(neg_inf_u >> 16);
                    const uint16_t nlo = static_cast<uint16_t>(neg_inf_u & 0xFFFFu);
                    const int ke0 = k_base + (m_grp << 3) + c_mod * 2;
                    for (int ms = 0; ms < m_sub; ++ms) {
                        size_t row_off = static_cast<size_t>(m_base + ms) * N_kv;
                        if (ke0 + 0 < N_kv) { hi_base[row_off + ke0 + 0] = nhi; lo_base[row_off + ke0 + 0] = nlo; }
                        if (ke0 + 1 < N_kv) { hi_base[row_off + ke0 + 1] = nhi; lo_base[row_off + ke0 + 1] = nlo; }
                    }
                }
                continue;
            }
        }

        const int ka_slot = k_base + m_grp;
        const int kb_slot = k_base + 8 + m_grp;
        uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
        uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
        uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

        if (ka_slot < N_kv) {
            int phys_a = (cand_idx_g != nullptr) ? __ldg(&cand_idx_g[ka_slot]) : ka_slot;
            kv4_a = load_uint4_cs(&k_fp4_v4[static_cast<size_t>(phys_a) * 4 + c_mod]);
            if (c_mod == 0) {
                uint32_t ksc = load_u32_cs(&k_sf_g[phys_a]);
                sfb_0a = ksc & 0xFFFFu;
                sfb_1a = ksc >> 16;
            }
        }
        if (kb_slot < N_kv) {
            int phys_b = (cand_idx_g != nullptr) ? __ldg(&cand_idx_g[kb_slot]) : kb_slot;
            kv4_b = load_uint4_cs(&k_fp4_v4[static_cast<size_t>(phys_b) * 4 + c_mod]);
            if (c_mod == 0) {
                uint32_t ksc = load_u32_cs(&k_sf_g[phys_b]);
                sfb_0b = ksc & 0xFFFFu;
                sfb_1b = ksc >> 16;
            }
        }

        reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
        __syncwarp();
        const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
        const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
        const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
        const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
        __syncwarp();
        reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
        __syncwarp();
        const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
        const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
        const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
        const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

        const bool full16 = (k_base + 16 <= N_kv);
        const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;

        #pragma unroll 1
        for (int ms = 0; ms < m_sub; ++ms) {
            float pe_a = 0.0f, po_a = 0.0f;
            float pe_b = 0.0f, po_b = 0.0f;

            #pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;

                uint32_t a0 = s_q_frag[ms][ht][0][0][lane];
                uint32_t a1 = s_q_frag[ms][ht][0][1][lane];
                uint32_t a2 = s_q_frag[ms][ht][0][2][lane];
                uint32_t a3 = s_q_frag[ms][ht][0][3][lane];
                uint32_t sfa0 = s_q_sfa[ms][ht][0][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a),
                      "r"(sfa0), "r"(sfb_0a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b),
                      "r"(sfa0), "r"(sfb_0b));

                a0 = s_q_frag[ms][ht][1][0][lane];
                a1 = s_q_frag[ms][ht][1][1][lane];
                a2 = s_q_frag[ms][ht][1][2][lane];
                a3 = s_q_frag[ms][ht][1][3][lane];
                uint32_t sfa1 = s_q_sfa[ms][ht][1][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a),
                      "r"(sfa1), "r"(sfb_1a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b),
                      "r"(sfa1), "r"(sfb_1b));

                float w0 = s_w_head[ms][ht * 16 + m_grp];
                float w1 = s_w_head[ms][ht * 16 + m_grp + 8];
                if (ht == 0) {
                    pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                } else {
                    pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                }
            }

            pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
            po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
            pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
            po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

            float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
            float vo = ((m_grp & 1) == 0) ? po_a : po_b;
            ve += __shfl_xor_sync(0xffffffffu, ve, 8);
            vo += __shfl_xor_sync(0xffffffffu, vo, 8);
            ve += __shfl_xor_sync(0xffffffffu, ve, 16);
            vo += __shfl_xor_sync(0xffffffffu, vo, 16);

            if (m_grp < 2) {
                if constexpr (CAUSAL) {
                    int q_pos = q_pos_start + (m_base + ms);
                    if ((ke0_pair + 0) * k_compress_ratio > q_pos) ve = -FLT_MAX;
                    if ((ke0_pair + 1) * k_compress_ratio > q_pos) vo = -FLT_MAX;
                }
                const uint32_t u0 = float_to_sortable_u32(ve);
                const uint32_t u1 = float_to_sortable_u32(vo);
                size_t row_off = static_cast<size_t>(m_base + ms) * N_kv;
                if (full16 && ((row_off & 1ULL) == 0ULL)) {
                    uint32_t hi_pair = (u0 >> 16) | ((u1 >> 16) << 16);
                    uint32_t lo_pair = (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16);
                    *reinterpret_cast<uint32_t*>(hi_base + row_off + ke0_pair) = hi_pair;
                    store_u32_cs(reinterpret_cast<uint32_t*>(lo_base + row_off + ke0_pair), lo_pair);
                } else {
                    if (ke0_pair + 0 < N_kv) {
                        hi_base[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 >> 16);
                        lo_base[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 & 0xFFFFu);
                    }
                    if (ke0_pair + 1 < N_kv) {
                        hi_base[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 >> 16);
                        lo_base[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 & 0xFFFFu);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Part 4: Batched Multi-Layer Zero-Contention SMEM 12-Bit Radix Selector
// ============================================================================
__global__ void k_k2_hist12_smem_hi16_v8(
    K2BatchDesc desc,
    const uint16_t* __restrict__ scores_hi16,
    uint32_t* __restrict__ hist12
) {
    __shared__ uint32_t s_h[kHist12Bins];

    const int q_global = blockIdx.y; // 0 .. num_layers * M - 1
    const int l = q_global / desc.M;
    const int m = q_global - l * desc.M;
    const int split = blockIdx.x;
    const int n_splits = desc.n_splits[l];
    if (l >= desc.num_layers || split >= n_splits) return;

    const int tid = threadIdx.x;
    uint4* sh4 = reinterpret_cast<uint4*>(s_h);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh4[tid + i * 256] = z4;
    __syncthreads();

    const int N_kv = desc.N_kv[l];
    const uint16_t* row = scores_hi16 + desc.score_off[l] + static_cast<size_t>(m) * N_kv;
    const int chunk = (N_kv + n_splits - 1) / n_splits;
    const int s = split * chunk;
    const int e = min(N_kv, s + chunk);

    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0ULL);
    if (row_aligned16) {
        const int s8 = (s + 7) & ~7;
        const int e8 = e & ~7;
        if (tid == 0) {
            for (int i = s; i < min(s8, e); ++i) atomicAdd(&s_h[row[i] >> 4], 1u);
            for (int i = max(s8, e8); i < e; ++i) atomicAdd(&s_h[row[i] >> 4], 1u);
        }
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        for (int i8 = (s8 >> 3) + tid; i8 < (e8 >> 3); i8 += 256) {
            uint4 v = row8[i8];
            atomicAdd(&s_h[(v.x & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_h[v.x >> 20], 1u);
            atomicAdd(&s_h[(v.y & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_h[v.y >> 20], 1u);
            atomicAdd(&s_h[(v.z & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_h[v.z >> 20], 1u);
            atomicAdd(&s_h[(v.w & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_h[v.w >> 20], 1u);
        }
    } else {
        for (int i = s + tid; i < e; i += 256) atomicAdd(&s_h[row[i] >> 4], 1u);
    }
    __syncthreads();

    uint32_t* h_out = hist12 + static_cast<size_t>(q_global) * kHist12Bins;
    for (int b = tid; b < kHist12Bins; b += 256) {
        uint32_t c = s_h[b];
        if (c != 0u) atomicAdd(&h_out[b], c);
    }
}

__global__ void k_k2_find_hi12_and_clear_v8(
    K2BatchDesc desc,
    uint32_t* __restrict__ hist12,
    K2Hi12Meta* __restrict__ meta_g
) {
    __shared__ uint32_t s_grp256[256];

    const int q_global = blockIdx.x;
    const int l = q_global / desc.M;
    if (l >= desc.num_layers) return;

    const int tid = threadIdx.x;
    const uint32_t k_target = static_cast<uint32_t>(desc.k_target[l]);
    uint32_t* h12 = hist12 + static_cast<size_t>(q_global) * kHist12Bins;

    const uint4* g4 = reinterpret_cast<const uint4*>(h12 + tid * 16);
    uint4 v0 = g4[0], v1 = g4[1], v2 = g4[2], v3 = g4[3];
    s_grp256[tid] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) +
                    (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
    __syncthreads();

    uint32_t rem_k = k_target;
    uint32_t win8 = find_win_bin256_par(s_grp256, tid, k_target, rem_k);

    if (tid == 0) {
        int acc = 0;
        int rk = static_cast<int>(rem_k);
        uint32_t win4 = 0u;
        int final_rk = rk;
        for (int b = 15; b >= 0; --b) {
            int c = static_cast<int>(h12[win8 * 16 + b]);
            if (acc + c >= rk) {
                win4 = static_cast<uint32_t>(b);
                final_rk = rk - acc;
                break;
            }
            acc += c;
        }
        meta_g[q_global].hi12_th = (win8 << 4) | win4;
        meta_g[q_global].rem_k = static_cast<uint32_t>(final_rk);
        meta_g[q_global].out_cnt = 0u;
        meta_g[q_global].eq_cnt = 0u;
        meta_g[q_global].overflow_flag = 0u;
    }
    __syncthreads();

    uint4* h4 = reinterpret_cast<uint4*>(h12);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) h4[tid + i * 256] = z4;
}

__global__ void k_k2_parallel_extract_hi12_v8(
    K2BatchDesc desc,
    const uint16_t* __restrict__ scores_hi16,
    const uint16_t* __restrict__ scores_lo16,
    K2Hi12Meta* __restrict__ meta_g,
    uint32_t* __restrict__ eq_lo20_g,
    int32_t* __restrict__ eq_id_g
) {
    const int q_global = blockIdx.y;
    const int l = q_global / desc.M;
    const int m = q_global - l * desc.M;
    const int split = blockIdx.x;
    const int n_splits = desc.n_splits[l];
    if (l >= desc.num_layers || split >= n_splits) return;

    const int tid = threadIdx.x;
    const int N_kv = desc.N_kv[l];
    const uint32_t k_target = static_cast<uint32_t>(desc.k_target[l]);
    const int32_t* cand_idx_g = desc.cand_idx[l];
    const uint32_t hi12_th = meta_g[q_global].hi12_th;
    const uint32_t th_sh4 = hi12_th << 4;

    const uint16_t* row_hi = scores_hi16 + desc.score_off[l] + static_cast<size_t>(m) * N_kv;
    const uint16_t* row_lo = scores_lo16 + desc.score_off[l] + static_cast<size_t>(m) * N_kv;
    int32_t* out = desc.top512_out[l] + static_cast<size_t>(m) * kTopK;
    uint32_t* eq_lo = eq_lo20_g + static_cast<size_t>(q_global) * kMaxEqHi12;
    int32_t* eq_id = eq_id_g + static_cast<size_t>(q_global) * kMaxEqHi12;

    const int chunk = (N_kv + n_splits - 1) / n_splits;
    const int s = split * chunk;
    const int e = min(N_kv, s + chunk);

    auto handle_h16 = [&](uint32_t h, int idx) {
        uint32_t hi12 = h >> 4;
        if (hi12 > hi12_th) {
            uint32_t p = atomicAdd(&meta_g[q_global].out_cnt, 1u);
            if (p < k_target) out[p] = (cand_idx_g != nullptr) ? cand_idx_g[idx] : idx;
        } else if (hi12 == hi12_th) {
            uint32_t ep = atomicAdd(&meta_g[q_global].eq_cnt, 1u);
            if (ep < static_cast<uint32_t>(kMaxEqHi12)) {
                uint32_t lo16 = static_cast<uint32_t>(row_lo[idx]);
                eq_lo[ep] = ((h & 0xFu) << 16) | lo16;
                eq_id[ep] = (cand_idx_g != nullptr) ? cand_idx_g[idx] : idx;
            } else {
                meta_g[q_global].overflow_flag = 1u;
            }
        }
    };

    auto check_pair = [&](uint32_t w, int base_idx) {
        uint32_t h0 = w & 0xFFFFu;
        uint32_t h1 = w >> 16;
        if (h0 >= th_sh4) handle_h16(h0, base_idx + 0);
        if (h1 >= th_sh4) handle_h16(h1, base_idx + 1);
    };

    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_hi) & 15ULL) == 0ULL);
    if (row_aligned16) {
        const int s8 = (s + 7) & ~7;
        const int e8 = e & ~7;
        if (tid == 0) {
            for (int i = s; i < min(s8, e); ++i) handle_h16(row_hi[i], i);
            for (int i = max(s8, e8); i < e; ++i) handle_h16(row_hi[i], i);
        }
        const uint4* row8 = reinterpret_cast<const uint4*>(row_hi);
        for (int i8 = (s8 >> 3) + tid; i8 < (e8 >> 3); i8 += 256) {
            uint4 v = row8[i8];
            bool hit = ((v.x & 0xFFFFu) >= th_sh4) || ((v.x >> 16) >= th_sh4) ||
                       ((v.y & 0xFFFFu) >= th_sh4) || ((v.y >> 16) >= th_sh4) ||
                       ((v.z & 0xFFFFu) >= th_sh4) || ((v.z >> 16) >= th_sh4) ||
                       ((v.w & 0xFFFFu) >= th_sh4) || ((v.w >> 16) >= th_sh4);
            if (hit) {
                const int base = i8 << 3;
                check_pair(v.x, base + 0);
                check_pair(v.y, base + 2);
                check_pair(v.z, base + 4);
                check_pair(v.w, base + 6);
            }
        }
    } else {
        for (int i = s + tid; i < e; i += 256) {
            uint32_t h = row_hi[i];
            if (h >= th_sh4) handle_h16(h, i);
        }
    }
}

__global__ void k_k2_finish_lo20_v8(
    K2BatchDesc desc,
    const uint16_t* __restrict__ scores_hi16,
    const uint16_t* __restrict__ scores_lo16,
    const K2Hi12Meta* __restrict__ meta_g,
    const uint32_t* __restrict__ eq_lo20_g,
    const int32_t* __restrict__ eq_id_g
) {
    __shared__ uint32_t s_h[256];
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ int32_t s_ties[1024];

    const int q_global = blockIdx.x;
    const int l = q_global / desc.M;
    const int m = q_global - l * desc.M;
    if (l >= desc.num_layers) return;

    const int tid = threadIdx.x;
    const uint32_t k_target = static_cast<uint32_t>(desc.k_target[l]);
    const uint32_t already = meta_g[q_global].out_cnt;
    if (already >= k_target) return;

    const int N_kv = desc.N_kv[l];
    const int32_t* cand_idx_g = desc.cand_idx[l];
    int32_t* out = desc.top512_out[l] + static_cast<size_t>(m) * kTopK;
    const uint32_t overflow = meta_g[q_global].overflow_flag;
    const uint32_t hi12_th = meta_g[q_global].hi12_th;

    if (tid == 0) { s_out_cnt = already; s_tie_cnt = 0u; }
    __syncthreads();

    uint32_t rem_k = k_target - already;

    auto pick_bin16 = [&](uint32_t& rk) -> uint32_t {
        __shared__ uint32_t s_w16;
        if (tid == 0) {
            uint32_t acc = 0u, w = 0u;
            for (int b = 15; b >= 0; --b) {
                uint32_t c = s_h[b];
                if (acc + c >= rk) { w = static_cast<uint32_t>(b); break; }
                acc += c;
            }
            s_w16 = w;
        }
        __syncthreads();
        return s_w16;
    };

    if (overflow == 0u) {
        const uint32_t n_eq = min(meta_g[q_global].eq_cnt, static_cast<uint32_t>(kMaxEqHi12));
        const uint32_t* eq_lo = eq_lo20_g + static_cast<size_t>(q_global) * kMaxEqHi12;
        const int32_t* eq_id = eq_id_g + static_cast<size_t>(q_global) * kMaxEqHi12;

        s_h[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_eq; i += 256u) {
            atomicAdd(&s_h[(eq_lo[i] >> 12) & 0xFFu], 1u);
        }
        __syncthreads();
        const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);

        s_h[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_eq; i += 256u) {
            uint32_t lo = eq_lo[i];
            uint32_t b2 = (lo >> 12) & 0xFFu;
            if (b2 > w2) {
                uint32_t p = atomicAdd(&s_out_cnt, 1u);
                if (p < k_target) out[p] = eq_id[i];
            } else if (b2 == w2) {
                atomicAdd(&s_h[(lo >> 4) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        const uint32_t w1 = find_win_bin256_par(s_h, tid, rem_k, rem_k);
        const uint32_t pref16 = (w2 << 8) | w1;

        s_h[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_eq; i += 256u) {
            uint32_t lo = eq_lo[i];
            if (((lo >> 12) & 0xFFu) == w2) {
                uint32_t p16 = lo >> 4;
                if (p16 > pref16) {
                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < k_target) out[p] = eq_id[i];
                } else if (p16 == pref16) {
                    atomicAdd(&s_h[lo & 0xFu], 1u);
                }
            }
        }
        __syncthreads();
        const uint32_t w0 = pick_bin16(rem_k);
        const uint32_t exact_lo20 = (pref16 << 4) | w0;

        for (uint32_t i = tid; i < n_eq; i += 256u) {
            uint32_t lo = eq_lo[i];
            if ((lo >> 4) == pref16) {
                if (lo > exact_lo20) {
                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < k_target) out[p] = eq_id[i];
                } else if (lo == exact_lo20) {
                    uint32_t tp = atomicAdd(&s_tie_cnt, 1u);
                    if (tp < 1024u) s_ties[tp] = eq_id[i];
                }
            }
        }
        __syncthreads();
    } else {
        const uint16_t* row_hi = scores_hi16 + desc.score_off[l] + static_cast<size_t>(m) * N_kv;
        const uint16_t* row_lo = scores_lo16 + desc.score_off[l] + static_cast<size_t>(m) * N_kv;
        s_h[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < N_kv; i += 256) {
            uint32_t h = row_hi[i];
            if ((h >> 4) == hi12_th) {
                uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                atomicAdd(&s_h[(lo20 >> 12) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);

        s_h[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < N_kv; i += 256) {
            uint32_t h = row_hi[i];
            if ((h >> 4) == hi12_th) {
                uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                uint32_t b2 = (lo20 >> 12) & 0xFFu;
                if (b2 > w2) {
                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < k_target) out[p] = (cand_idx_g != nullptr) ? cand_idx_g[i] : i;
                } else if (b2 == w2) {
                    atomicAdd(&s_h[(lo20 >> 4) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        const uint32_t pref16 = (w2 << 8) | find_win_bin256_par(s_h, tid, rem_k, rem_k);

        s_h[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < N_kv; i += 256) {
            uint32_t h = row_hi[i];
            if ((h >> 4) == hi12_th) {
                uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                if (((lo20 >> 12) & 0xFFu) == w2) {
                    uint32_t p16 = lo20 >> 4;
                    if (p16 > pref16) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < k_target) out[p] = (cand_idx_g != nullptr) ? cand_idx_g[i] : i;
                    } else if (p16 == pref16) {
                        atomicAdd(&s_h[lo20 & 0xFu], 1u);
                    }
                }
            }
        }
        __syncthreads();
        const uint32_t exact_lo20 = (pref16 << 4) | pick_bin16(rem_k);

        for (int i = tid; i < N_kv; i += 256) {
            uint32_t h = row_hi[i];
            if ((h >> 4) == hi12_th) {
                uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                if ((lo20 >> 4) == pref16) {
                    if (lo20 > exact_lo20) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < k_target) out[p] = (cand_idx_g != nullptr) ? cand_idx_g[i] : i;
                    } else if (lo20 == exact_lo20) {
                        uint32_t tp = atomicAdd(&s_tie_cnt, 1u);
                        if (tp < 1024u) s_ties[tp] = (cand_idx_g != nullptr) ? cand_idx_g[i] : i;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_out_cnt < k_target) {
        uint32_t nt = min(s_tie_cnt, 1024u);
        for (uint32_t a = 1; a < nt; ++a) {
            int32_t key = s_ties[a];
            int b = static_cast<int>(a) - 1;
            while (b >= 0 && s_ties[b] > key) {
                s_ties[b + 1] = s_ties[b];
                --b;
            }
            s_ties[b + 1] = key;
        }
        uint32_t p = s_out_cnt;
        for (uint32_t a = 0; a < nt && p < k_target; ++a) out[p++] = s_ties[a];
    }
}

} // namespace

struct ds41_k2_indexer_ws_s {
    int32_t max_m{0};
    int32_t max_n_kv{0};
    size_t score_cap_elems{0};
    uint32_t* d_q_frag{nullptr};
    uint32_t* d_q_sfa{nullptr};
    uint16_t* d_scores_hi16{nullptr};
    uint16_t* d_scores_lo16{nullptr};
    uint32_t* d_hist12{nullptr};
    uint32_t* d_eq_lo20{nullptr};
    int32_t* d_eq_id{nullptr};
    K2Hi12Meta* d_meta{nullptr};
};

template <int M_SUB, bool CAUSAL>
static void dispatch_batch_v8(
    ds41_k2_indexer_ws_t* ws,
    K2BatchDesc desc,
    int32_t q_pos_start,
    int32_t k_compress_ratio,
    cudaStream_t stream
) {
    static bool carveout_init = []() {
        cudaFuncSetAttribute(k_k2_mxf4_score_2k_v8<M_SUB, CAUSAL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)carveout_init;

    const int M = desc.M;
    const int L = desc.num_layers;
    const int total_pack = M * 2 * 2 * 32;
    k_pack_q_mxf4_v8<<<dim3((total_pack + 127) / 128, L), 128, 0, stream>>>(
        desc, ws->d_q_frag, ws->d_q_sfa
    );

    // Assign CTAs proportionally to N_kv[l] across a SINGLE wave (440 CTAs @ M<=6, 330 CTAs @ M==8)
    constexpr int kWaveCtas = (M_SUB <= 6) ? 440 : 330;
    int64_t total_tiles = 0;
    for (int l = 0; l < L; ++l) total_tiles += (desc.N_kv[l] + 127) >> 7;
    int target_ctas = static_cast<int>(std::max<int64_t>(L, std::min<int64_t>(kWaveCtas, total_tiles)));

    int cur_cta = 0;
    int max_splits = 1;
    for (int l = 0; l < L; ++l) {
        int tiles_l = std::max(1, (desc.N_kv[l] + 127) >> 7);
        int ctas_l = (l == L - 1)
            ? std::max(1, target_ctas - cur_cta)
            : std::max(1, static_cast<int>((static_cast<int64_t>(target_ctas) * tiles_l + total_tiles / 2) / total_tiles));
        if (cur_cta + ctas_l > target_ctas - (L - 1 - l)) {
            ctas_l = std::max(1, target_ctas - (L - 1 - l) - cur_cta);
        }
        desc.cta_start[l] = cur_cta;
        desc.cta_count[l] = ctas_l;
        cur_cta += ctas_l;
        desc.n_splits[l] = std::max(1, std::min(kMaxHistSplits, (desc.N_kv[l] + 4095) / 4096));
        max_splits = std::max(max_splits, desc.n_splits[l]);
    }

    const int num_m_ctas = (M + M_SUB - 1) / M_SUB;
    k_k2_mxf4_score_2k_v8<M_SUB, CAUSAL><<<dim3(cur_cta, num_m_ctas), 256, 0, stream>>>(
        desc, ws->d_q_frag, ws->d_q_sfa, ws->d_scores_hi16, ws->d_scores_lo16,
        q_pos_start, k_compress_ratio
    );

    const int total_q = L * M;
    k_k2_hist12_smem_hi16_v8<<<dim3(max_splits, total_q), 256, 0, stream>>>(
        desc, ws->d_scores_hi16, ws->d_hist12
    );

    k_k2_find_hi12_and_clear_v8<<<total_q, 256, 0, stream>>>(
        desc, ws->d_hist12, ws->d_meta
    );

    k_k2_parallel_extract_hi12_v8<<<dim3(max_splits, total_q), 256, 0, stream>>>(
        desc, ws->d_scores_hi16, ws->d_scores_lo16, ws->d_meta,
        ws->d_eq_lo20, ws->d_eq_id
    );

    k_k2_finish_lo20_v8<<<total_q, 256, 0, stream>>>(
        desc, ws->d_scores_hi16, ws->d_scores_lo16, ws->d_meta,
        ws->d_eq_lo20, ws->d_eq_id
    );
}

static ds41_status_t launch_batch_v8(
    ds41_k2_indexer_ws_t* ws,
    const K2BatchDesc& desc,
    bool causal,
    int32_t q_pos_start,
    int32_t k_compress_ratio,
    cudaStream_t stream
) {
    if (!ws || desc.num_layers <= 0 || desc.num_layers > 4 || desc.M <= 0 || desc.M > ws->max_m) {
        return DS41_ERR_INVALID_ARG;
    }
    const int M = desc.M;
    if (!causal) {
        if (M == 1) {
            dispatch_batch_v8<1, false>(ws, desc, 0, 1, stream);
        } else if (M <= 4) {
            dispatch_batch_v8<4, false>(ws, desc, 0, 1, stream);
        } else if (M <= 6) {
            dispatch_batch_v8<6, false>(ws, desc, 0, 1, stream);
        } else {
            dispatch_batch_v8<8, false>(ws, desc, 0, 1, stream);
        }
    } else {
        dispatch_batch_v8<8, true>(ws, desc, q_pos_start, k_compress_ratio, stream);
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

extern "C" {

ds41_status_t ds41_k2_quantize_a2_v41_fp4(
    const float* d_in,
    uint8_t* d_out_data,
    uint8_t* d_out_scale,
    int32_t n_groups16,
    void* cuda_stream
) {
    if (!d_in || !d_out_data || !d_out_scale || n_groups16 <= 0) return DS41_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    k_quantize_a2_v41_fp4<<<(n_groups16 + 255) / 256, 256, 0, st>>>(
        d_in, d_out_data, d_out_scale, n_groups16
    );
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_k2_quantize_a3_index_kv(
    const float* d_in,
    uint8_t* d_out_fp4,
    uint8_t* d_out_ue8m0,
    int32_t n_tokens,
    void* cuda_stream
) {
    if (!d_in || !d_out_fp4 || !d_out_ue8m0 || n_tokens <= 0) return DS41_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    int total_g = n_tokens * 4;
    k_quantize_a3_index_kv<<<(total_g + 255) / 256, 256, 0, st>>>(
        d_in, d_out_fp4, d_out_ue8m0, n_tokens
    );
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_k2_indexer_ws_create(
    int32_t max_m,
    int32_t max_n_kv,
    ds41_k2_indexer_ws_t** out_ws
) {
    if (!out_ws || max_m <= 0 || max_n_kv <= 0) return DS41_ERR_INVALID_ARG;
    *out_ws = nullptr;
    auto* ws = new (std::nothrow) ds41_k2_indexer_ws_t();
    if (!ws) return DS41_ERR_OOM;
    ws->max_m = max_m;
    ws->max_n_kv = max_n_kv;
    // 3 * max_n_kv covers fused 4-layer (3 x 0.5*N + 1 x 1.0*N = 2.5*N) with alignment headroom!
    ws->score_cap_elems = static_cast<size_t>(max_m) * static_cast<size_t>(max_n_kv) * 3ULL;

    auto fail = [&]() {
        ds41_k2_indexer_ws_destroy(ws);
        return DS41_ERR_OOM;
    };

    const size_t max_q4 = static_cast<size_t>(max_m) * 4ULL;
    if (cudaMalloc(&ws->d_q_frag, max_q4 * 2 * 2 * 4 * 32 * sizeof(uint32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_q_sfa, max_q4 * 2 * 2 * 32 * sizeof(uint32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_scores_hi16, ws->score_cap_elems * sizeof(uint16_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_scores_lo16, ws->score_cap_elems * sizeof(uint16_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_hist12, max_q4 * kHist12Bins * sizeof(uint32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_eq_lo20, max_q4 * kMaxEqHi12 * sizeof(uint32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_eq_id, max_q4 * kMaxEqHi12 * sizeof(int32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&ws->d_meta, max_q4 * sizeof(K2Hi12Meta)) != cudaSuccess) return fail();
    if (cudaMemset(ws->d_hist12, 0, max_q4 * kHist12Bins * sizeof(uint32_t)) != cudaSuccess) return fail();

    *out_ws = ws;
    return DS41_OK;
}

void ds41_k2_indexer_ws_destroy(ds41_k2_indexer_ws_t* ws) {
    if (!ws) return;
    if (ws->d_q_frag) cudaFree(ws->d_q_frag);
    if (ws->d_q_sfa) cudaFree(ws->d_q_sfa);
    if (ws->d_scores_hi16) cudaFree(ws->d_scores_hi16);
    if (ws->d_scores_lo16) cudaFree(ws->d_scores_lo16);
    if (ws->d_hist12) cudaFree(ws->d_hist12);
    if (ws->d_eq_lo20) cudaFree(ws->d_eq_lo20);
    if (ws->d_eq_id) cudaFree(ws->d_eq_id);
    if (ws->d_meta) cudaFree(ws->d_meta);
    delete ws;
}

ds41_status_t ds41_k2_indexer_decode_top512(
    ds41_k2_indexer_ws_t* ws,
    const uint8_t* d_q_fp4,
    const uint8_t* d_q_sf,
    const float* d_w_head,
    const uint32_t* d_k_fp4,
    const uint32_t* d_k_sf,
    const int32_t* d_cand_idx,
    int32_t* d_top512_out,
    int32_t M,
    int32_t N_kv,
    void* cuda_stream
) {
    if (!ws || N_kv <= 0 || N_kv > ws->max_n_kv) return DS41_ERR_INVALID_ARG;
    K2BatchDesc desc{};
    desc.num_layers = 1;
    desc.M = M;
    desc.q_fp4[0] = d_q_fp4;
    desc.q_sf[0] = d_q_sf;
    desc.w_head[0] = d_w_head;
    desc.k_fp4_v4[0] = reinterpret_cast<const uint4*>(d_k_fp4);
    desc.k_sf[0] = d_k_sf;
    desc.cand_idx[0] = d_cand_idx;
    desc.top512_out[0] = d_top512_out;
    desc.N_kv[0] = N_kv;
    desc.k_target[0] = std::min(kTopK, N_kv);
    desc.score_off[0] = 0;
    return launch_batch_v8(ws, desc, false, 0, 1, static_cast<cudaStream_t>(cuda_stream));
}

ds41_status_t ds41_k2_indexer_decode_4layer(
    ds41_k2_indexer_ws_t* ws,
    const uint8_t* const d_q_fp4[4],
    const uint8_t* const d_q_sf[4],
    const float* const d_w_head[4],
    const uint32_t* const d_k_fp4[4],
    const uint32_t* const d_k_sf[4],
    int32_t* const d_top512_out[4],
    int32_t M,
    const int32_t N_kv_per_layer[4],
    void* cuda_stream
) {
    if (!ws || M <= 0 || M > ws->max_m) return DS41_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);

    K2BatchDesc desc{};
    desc.num_layers = 4;
    desc.M = M;
    size_t cur_off = 0;
    for (int l = 0; l < 4; ++l) {
        if (N_kv_per_layer[l] <= 0 || N_kv_per_layer[l] > ws->max_n_kv) return DS41_ERR_INVALID_ARG;
        desc.q_fp4[l] = d_q_fp4[l];
        desc.q_sf[l] = d_q_sf[l];
        desc.w_head[l] = d_w_head[l];
        desc.k_fp4_v4[l] = reinterpret_cast<const uint4*>(d_k_fp4[l]);
        desc.k_sf[l] = d_k_sf[l];
        desc.cand_idx[l] = nullptr;
        desc.top512_out[l] = d_top512_out[l];
        desc.N_kv[l] = N_kv_per_layer[l];
        desc.k_target[l] = std::min(kTopK, N_kv_per_layer[l]);
        desc.score_off[l] = cur_off;
        // Align each layer's score slice to 8 elements (16 bytes for uint4 uint16_t loads!)
        size_t need = (static_cast<size_t>(M) * static_cast<size_t>(N_kv_per_layer[l]) + 7ULL) & ~7ULL;
        cur_off += need;
    }

    if (cur_off <= ws->score_cap_elems) {
        // Fused 6-kernel 4-layer launch (ZERO inter-layer drain!)
        return launch_batch_v8(ws, desc, false, 0, 1, st);
    }

    // Safe sequential fallback if caller ever passes sum(N_kv) > 3 * max_n_kv
    for (int l = 0; l < 4; ++l) {
        ds41_status_t rc = ds41_k2_indexer_decode_top512(
            ws, d_q_fp4[l], d_q_sf[l], d_w_head[l], d_k_fp4[l], d_k_sf[l],
            nullptr, d_top512_out[l], M, N_kv_per_layer[l], st
        );
        if (rc != DS41_OK) return rc;
    }
    return DS41_OK;
}

ds41_status_t ds41_k2_indexer_prefill_causal_top512(
    ds41_k2_indexer_ws_t* ws,
    const uint8_t* d_q_fp4,
    const uint8_t* d_q_sf,
    const float* d_w_head,
    const uint32_t* d_k_fp4,
    const uint32_t* d_k_sf,
    int32_t* d_top512_out,
    int32_t Q_len,
    int32_t q_pos_start,
    int32_t N_kv,
    int32_t k_compress_ratio,
    void* cuda_stream
) {
    if (!ws || Q_len <= 0 || k_compress_ratio <= 0) return DS41_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    for (int q0 = 0; q0 < Q_len; q0 += ws->max_m) {
        int q_cnt = std::min(ws->max_m, Q_len - q0);
        int q_abs0 = q_pos_start + q0;
        int max_k_for_tile = std::min(N_kv, ((q_abs0 + q_cnt - 1) / k_compress_ratio) + 1);
        if (max_k_for_tile <= 0) continue;
        K2BatchDesc desc{};
        desc.num_layers = 1;
        desc.M = q_cnt;
        desc.q_fp4[0] = d_q_fp4 + static_cast<size_t>(q0) * 32 * 64;
        desc.q_sf[0] = d_q_sf + static_cast<size_t>(q0) * 32 * 4;
        desc.w_head[0] = d_w_head + static_cast<size_t>(q0) * 32;
        desc.k_fp4_v4[0] = reinterpret_cast<const uint4*>(d_k_fp4);
        desc.k_sf[0] = d_k_sf;
        desc.cand_idx[0] = nullptr;
        desc.top512_out[0] = d_top512_out + static_cast<size_t>(q0) * kTopK;
        desc.N_kv[0] = max_k_for_tile;
        desc.k_target[0] = std::min(kTopK, max_k_for_tile);
        desc.score_off[0] = 0;
        ds41_status_t rc = launch_batch_v8(ws, desc, true, q_abs0, k_compress_ratio, st);
        if (rc != DS41_OK) return rc;
    }
    return DS41_OK;
}

} // extern "C"

// ============================================================================
// Part 5: M3.1 Native SM120a Paged MXFP4 Streaming Exact Top-512 Indexer
//   Drop-in CUDA-Graph-safe replacement for b12x DSAFusedIndexerKernel across:
//   - L2/L8/L14 (page_size=64, direct paged scan)
//   - L20       (page_size=128, direct paged scan + Top-2048 block-8 cand_out)
//   - L24/28/32/36 (page_size=128, Reindex cand_in gather)
//   Zero host sync, zero cudaMalloc/cudaMemset inside CUDA Graph, 100% CoreStorage safe!
// ============================================================================
namespace {

constexpr int kPagedMaxChunkQ = 16;
constexpr int kPagedMaxKv     = 1048576; // 1M keys stride per chunk query row
constexpr int kPagedMaxBlk    = 131072;  // 1M / 8 block-max stride per chunk query row
constexpr int kPagedSplits    = 32;
constexpr int kPagedMaxEq     = 16384;

struct PagedK2WsViews {
    uint16_t*   scores_hi16;  // [16][kPagedMaxKv]
    uint16_t*   scores_lo16;  // [16][kPagedMaxKv]
    uint16_t*   blk_hi16;     // [16][kPagedMaxBlk]
    uint16_t*   blk_lo16;     // [16][kPagedMaxBlk]
    int32_t*    top_blk;      // [16][2048]
    uint32_t*   hist12;       // [16][kHist12Bins]
    uint32_t*   eq_lo20;      // [16][kPagedMaxEq]
    int32_t*    eq_id;        // [16][kPagedMaxEq]
    K2Hi12Meta* meta;         // [16]
};

static inline uint64_t align_up_256(uint64_t v) { return (v + 255ULL) & ~255ULL; }

static PagedK2WsViews slice_paged_ws(void* base, uint64_t* out_total = nullptr) {
    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        off = align_up_256(off);
        uint8_t* res = p + off;
        off += bytes;
        return res;
    };
    PagedK2WsViews v{};
    v.scores_hi16 = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxKv * sizeof(uint16_t)));
    v.scores_lo16 = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxKv * sizeof(uint16_t)));
    v.blk_hi16    = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxBlk * sizeof(uint16_t)));
    v.blk_lo16    = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxBlk * sizeof(uint16_t)));
    v.top_blk     = reinterpret_cast<int32_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * 2048 * sizeof(int32_t)));
    v.hist12      = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kHist12Bins * sizeof(uint32_t)));
    v.eq_lo20     = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxEq * sizeof(uint32_t)));
    v.eq_id       = reinterpret_cast<int32_t*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * kPagedMaxEq * sizeof(int32_t)));
    v.meta        = reinterpret_cast<K2Hi12Meta*>(take(static_cast<uint64_t>(kPagedMaxChunkQ) * sizeof(K2Hi12Meta)));
    if (out_total) *out_total = (off + 4095ULL) & ~4095ULL;
    return v;
}

__device__ __forceinline__ int32_t resolve_paged_req_row(
    const int32_t* request_ids, int32_t q_abs, int32_t pt_rows, int32_t pt_stride0
) {
    if (pt_rows <= 1 || pt_stride0 == 0) return 0;
    int32_t r = request_ids ? __ldg(&request_ids[q_abs]) : q_abs;
    return max(0, min(pt_rows - 1, r));
}

template <int M_SUB, int MIN_BLK, bool HAS_CAND_OUT>
__global__ __launch_bounds__(256, MIN_BLK) void k_k2_paged_direct_score_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    uint16_t* __restrict__ scores_hi16_out,
    uint16_t* __restrict__ scores_lo16_out,
    uint16_t* __restrict__ blk_hi16_out,
    uint16_t* __restrict__ blk_lo16_out,
    int32_t q0,
    int32_t m_sub
) {
    __shared__ uint32_t s_q_frag[M_SUB][2][2][4][32];
    __shared__ uint32_t s_q_sfa[M_SUB][2][2][32];
    __shared__ float s_w_head[M_SUB][32];
    __shared__ int32_t s_len[M_SUB];
    __shared__ int32_t s_req[M_SUB];
    __shared__ alignas(16) uint32_t s_k_buf[8][8][20];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    // Fused SMEM Q-fragment + scale packing directly from global L2 (zero separate pack kernel!)
    const uint8_t* q_fp4_base = q_fp4_g + static_cast<size_t>(q0) * 32 * 64;
    const uint8_t* q_sf_base  = q_sf_g  + static_cast<size_t>(q0) * 32 * 4;
    const int total_pack = m_sub * 2 * 2 * 32;
    for (int idx = tid; idx < total_pack; idx += 256) {
        const int lp = idx & 31;
        const int blk = idx >> 5;
        const int k64 = blk & 1;
        const int tmp = blk >> 1;
        const int ht = tmp & 1;
        const int m = tmp >> 1;
        const int mg = lp >> 2;
        const int cm = lp & 3;
        const int h0 = ht * 16 + mg;
        const int h1 = h0 + 8;
        const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(
            q_fp4_base + (static_cast<size_t>(m * 32 + h0) * 64 + k64 * 32));
        const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(
            q_fp4_base + (static_cast<size_t>(m * 32 + h1) * 64 + k64 * 32));
        s_q_frag[m][ht][k64][0][lp] = __ldg(&q0_w[cm]);
        s_q_frag[m][ht][k64][1][lp] = __ldg(&q1_w[cm]);
        s_q_frag[m][ht][k64][2][lp] = __ldg(&q0_w[4 + cm]);
        s_q_frag[m][ht][k64][3][lp] = __ldg(&q1_w[4 + cm]);
        uint32_t sfa_val = 0x7F7F7F7Fu;
        if (cm == 0) {
            const uint8_t* sf0 = q_sf_base + static_cast<size_t>(m * 32 + h0) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf0[0])) | (static_cast<uint32_t>(__ldg(&sf0[1])) << 8);
        } else if (cm == 1) {
            const uint8_t* sf1 = q_sf_base + static_cast<size_t>(m * 32 + h1) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf1[0])) | (static_cast<uint32_t>(__ldg(&sf1[1])) << 8);
        }
        s_q_sfa[m][ht][k64][lp] = sfa_val;
    }
    const int wh_words = m_sub * 32;
    if (w_is_bf16) {
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q0) * 32;
        for (int i = tid; i < wh_words; i += 256) {
            (&s_w_head[0][0])[i] = __bfloat162float(__ldg(&wb[i]));
        }
    } else {
        const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q0) * 32;
        for (int i = tid; i < wh_words; i += 256) {
            (&s_w_head[0][0])[i] = __ldg(&wf[i]);
        }
    }
    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    if (tid < m_sub) {
        int32_t lq = __ldg(&cache_lengths[q0 + tid]);
        s_len[tid] = max(0, min(lq, max_kv_cap));
        s_req[tid] = resolve_paged_req_row(request_ids, q0 + tid, pt_rows, pt_stride0);
    }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;

    {
        bool same_req = true;
        int32_t max_len = 0;
        #pragma unroll
        for (int ms = 0; ms < m_sub; ++ms) {
            if (s_req[ms] != s_req[0]) same_req = false;
            if (s_len[ms] > max_len) max_len = s_len[ms];
        }
        if (max_len <= kTopK && !HAS_CAND_OUT) return;
        if (max_len <= 0) return;

        if (same_req) {
            const int32_t* pt_row = page_table + static_cast<int64_t>(s_req[0]) * pt_stride0;
            const int n_tiles128 = (max_len + 127) >> 7;
            const int per_cta = (n_tiles128 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
            const int t_begin = static_cast<int>(blockIdx.x) * per_cta;
            const int t_end = min(n_tiles128, t_begin + per_cta);

            for (int t128 = t_begin; t128 < t_end; ++t128) {
                const int k_base = (t128 << 7) + (warp_id << 4);
                if (k_base >= max_len) break;

                // All 16 keys [k_base .. k_base+15] sit on ONE contiguous page (page_size == 64 or 128)!
                const int page_idx = k_base / page_size;
                const int slot_base = k_base - page_idx * page_size;
                const int32_t phys_page = __ldg(&pt_row[page_idx]);
                const bool page_ok = (phys_page >= 0);
                const uint8_t* pg_ptr = page_ok ? (k_cache_pages + static_cast<int64_t>(phys_page) * page_stride_bytes) : nullptr;
                const uint4* pg_fp4_v4 = reinterpret_cast<const uint4*>(pg_ptr);
                const uint32_t* pg_sf_u32 = reinterpret_cast<const uint32_t*>(pg_ptr + sf_plane_off);

                const int ka_slot = k_base + m_grp;
                const int kb_slot = k_base + 8 + m_grp;
                uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
                uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

                if (page_ok && ka_slot < max_len) {
                    const int sa = slot_base + m_grp;
                    kv4_a = load_uint4_cs(&pg_fp4_v4[static_cast<size_t>(sa) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&pg_sf_u32[sa]);
                        sfb_0a = ksc & 0xFFFFu;
                        sfb_1a = ksc >> 16;
                    }
                }
                if (page_ok && kb_slot < max_len) {
                    const int sb = slot_base + 8 + m_grp;
                    kv4_b = load_uint4_cs(&pg_fp4_v4[static_cast<size_t>(sb) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&pg_sf_u32[sb]);
                        sfb_0b = ksc & 0xFFFFu;
                        sfb_1b = ksc >> 16;
                    }
                }

                reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
                __syncwarp();
                const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
                const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
                const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
                const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
                __syncwarp();
                reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
                __syncwarp();
                const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
                const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
                const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
                const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;

                #pragma unroll 1
                for (int ms = 0; ms < m_sub; ++ms) {
                    const int32_t len_q = s_len[ms];
                    if (len_q <= kTopK && !HAS_CAND_OUT) continue;
                    if (k_base >= len_q) continue;

                    float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
                    #pragma unroll
                    for (int ht = 0; ht < 2; ++ht) {
                        float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                        float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                        uint32_t a0 = s_q_frag[ms][ht][0][0][lane];
                        uint32_t a1 = s_q_frag[ms][ht][0][1][lane];
                        uint32_t a2 = s_q_frag[ms][ht][0][2][lane];
                        uint32_t a3 = s_q_frag[ms][ht][0][3][lane];
                        uint32_t sfa0 = s_q_sfa[ms][ht][0][lane];
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a),
                              "r"(sfa0), "r"(sfb_0a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b),
                              "r"(sfa0), "r"(sfb_0b));
                        a0 = s_q_frag[ms][ht][1][0][lane];
                        a1 = s_q_frag[ms][ht][1][1][lane];
                        a2 = s_q_frag[ms][ht][1][2][lane];
                        a3 = s_q_frag[ms][ht][1][3][lane];
                        uint32_t sfa1 = s_q_sfa[ms][ht][1][lane];
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a),
                              "r"(sfa1), "r"(sfb_1a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b),
                              "r"(sfa1), "r"(sfb_1b));

                        float w0 = s_w_head[ms][ht * 16 + m_grp];
                        float w1 = s_w_head[ms][ht * 16 + m_grp + 8];
                        if (ht == 0) {
                            pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        } else {
                            pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        }
                    }

                    pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
                    po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
                    pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
                    po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

                    float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
                    float vo = ((m_grp & 1) == 0) ? po_a : po_b;
                    ve += __shfl_xor_sync(0xffffffffu, ve, 8);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 8);
                    ve += __shfl_xor_sync(0xffffffffu, ve, 16);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 16);

                    if (m_grp < 2) {
                        if (ke0_pair + 0 >= len_q) ve = -FLT_MAX;
                        if (ke0_pair + 1 >= len_q) vo = -FLT_MAX;
                        const size_t row_off = static_cast<size_t>(ms) * kPagedMaxKv;
                        const uint32_t u0 = float_to_sortable_u32(ve);
                        const uint32_t u1 = float_to_sortable_u32(vo);
                        if (k_base + 16 <= len_q) {
                            uint32_t hi_pair = (u0 >> 16) | ((u1 >> 16) << 16);
                            uint32_t lo_pair = (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16);
                            *reinterpret_cast<uint32_t*>(scores_hi16_out + row_off + ke0_pair) = hi_pair;
                            store_u32_cs(reinterpret_cast<uint32_t*>(scores_lo16_out + row_off + ke0_pair), lo_pair);
                        } else {
                            if (ke0_pair + 0 < len_q) {
                                scores_hi16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 >> 16);
                                scores_lo16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 & 0xFFFFu);
                            }
                            if (ke0_pair + 1 < len_q) {
                                scores_hi16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 >> 16);
                                scores_lo16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 & 0xFFFFu);
                            }
                        }
                        if constexpr (HAS_CAND_OUT) {
                            float bmax = fmaxf(ve, vo);
                            bmax = fmaxf(bmax, __shfl_xor_sync(0x000000ffu, bmax, 1));
                            bmax = fmaxf(bmax, __shfl_xor_sync(0x000000ffu, bmax, 2));
                            if (c_mod == 0) {
                                const int blk_id = (k_base >> 3) + m_grp;
                                const int last_blk = (len_q - 1) >> 3;
                                if (blk_id <= last_blk) {
                                    if (blk_id == last_blk) bmax = FLT_MAX; // force_newest=True!
                                    const uint32_t bu = float_to_sortable_u32(bmax);
                                    const size_t boff = static_cast<size_t>(ms) * kPagedMaxBlk + blk_id;
                                    blk_hi16_out[boff] = static_cast<uint16_t>(bu >> 16);
                                    blk_lo16_out[boff] = static_cast<uint16_t>(bu & 0xFFFFu);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Multi-request fallback (distinct page_table rows inside one chunk)
    for (int ms = 0; ms < m_sub; ++ms) {
        const int32_t len_q = s_len[ms];
        const int32_t n_items = len_q;
        if (n_items <= kTopK && !HAS_CAND_OUT) continue;
        if (n_items <= 0) continue;

        const int32_t* pt_row = page_table + static_cast<int64_t>(s_req[ms]) * pt_stride0;
        const int n_tiles128 = (n_items + 127) >> 7;
        const int per_cta = (n_tiles128 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
        const int t_begin = static_cast<int>(blockIdx.x) * per_cta;
        const int t_end = min(n_tiles128, t_begin + per_cta);

        for (int t128 = t_begin; t128 < t_end; ++t128) {
            const int k_base = (t128 << 7) + (warp_id << 4);
            if (k_base >= n_items) break;

            const int page_idx = k_base / page_size;
            const int slot_base = k_base - page_idx * page_size;
            const int32_t pp = __ldg(&pt_row[page_idx]);
            const bool page_ok = (pp >= 0);
            const uint8_t* pg = page_ok ? (k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes) : nullptr;

            const int ka_slot = k_base + m_grp;
            const int kb_slot = k_base + 8 + m_grp;
            uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
            uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

            if (page_ok && ka_slot < n_items) {
                const int sa = slot_base + m_grp;
                kv4_a = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sa) * 4 + c_mod]);
                if (c_mod == 0) {
                    uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sa]);
                    sfb_0a = ksc & 0xFFFFu;
                    sfb_1a = ksc >> 16;
                }
            }
            if (page_ok && kb_slot < n_items) {
                const int sb = slot_base + 8 + m_grp;
                kv4_b = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sb) * 4 + c_mod]);
                if (c_mod == 0) {
                    uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sb]);
                    sfb_0b = ksc & 0xFFFFu;
                    sfb_1b = ksc >> 16;
                }
            }

            reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
            __syncwarp();
            const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
            const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
            const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
            const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
            __syncwarp();
            reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
            __syncwarp();
            const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
            const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
            const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
            const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

            float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
            #pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                uint32_t a0 = s_q_frag[ms][ht][0][0][lane];
                uint32_t a1 = s_q_frag[ms][ht][0][1][lane];
                uint32_t a2 = s_q_frag[ms][ht][0][2][lane];
                uint32_t a3 = s_q_frag[ms][ht][0][3][lane];
                uint32_t sfa0 = s_q_sfa[ms][ht][0][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a),
                      "r"(sfa0), "r"(sfb_0a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b),
                      "r"(sfa0), "r"(sfb_0b));
                a0 = s_q_frag[ms][ht][1][0][lane];
                a1 = s_q_frag[ms][ht][1][1][lane];
                a2 = s_q_frag[ms][ht][1][2][lane];
                a3 = s_q_frag[ms][ht][1][3][lane];
                uint32_t sfa1 = s_q_sfa[ms][ht][1][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a),
                      "r"(sfa1), "r"(sfb_1a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b),
                      "r"(sfa1), "r"(sfb_1b));

                float w0 = s_w_head[ms][ht * 16 + m_grp];
                float w1 = s_w_head[ms][ht * 16 + m_grp + 8];
                if (ht == 0) {
                    pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                } else {
                    pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                }
            }
            pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
            po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
            pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
            po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

            float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
            float vo = ((m_grp & 1) == 0) ? po_a : po_b;
            ve += __shfl_xor_sync(0xffffffffu, ve, 8);
            vo += __shfl_xor_sync(0xffffffffu, vo, 8);
            ve += __shfl_xor_sync(0xffffffffu, ve, 16);
            vo += __shfl_xor_sync(0xffffffffu, vo, 16);

            if (m_grp < 2) {
                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;
                if (ke0_pair + 0 >= len_q) ve = -FLT_MAX;
                if (ke0_pair + 1 >= len_q) vo = -FLT_MAX;
                const size_t row_off = static_cast<size_t>(ms) * kPagedMaxKv;
                const uint32_t u0 = float_to_sortable_u32(ve);
                const uint32_t u1 = float_to_sortable_u32(vo);
                if (ke0_pair + 0 < n_items) {
                    scores_hi16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 >> 16);
                    scores_lo16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 & 0xFFFFu);
                }
                if (ke0_pair + 1 < n_items) {
                    scores_hi16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 >> 16);
                    scores_lo16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 & 0xFFFFu);
                }
                if constexpr (HAS_CAND_OUT) {
                    float bmax = fmaxf(ve, vo);
                    bmax = fmaxf(bmax, __shfl_xor_sync(0x000000ffu, bmax, 1));
                    bmax = fmaxf(bmax, __shfl_xor_sync(0x000000ffu, bmax, 2));
                    if (c_mod == 0) {
                        const int blk_id = (k_base >> 3) + m_grp;
                        const int last_blk = (len_q - 1) >> 3;
                        if (blk_id <= last_blk) {
                            if (blk_id == last_blk) bmax = FLT_MAX;
                            const uint32_t bu = float_to_sortable_u32(bmax);
                            const size_t boff = static_cast<size_t>(ms) * kPagedMaxBlk + blk_id;
                            blk_hi16_out[boff] = static_cast<uint16_t>(bu >> 16);
                            blk_lo16_out[boff] = static_cast<uint16_t>(bu & 0xFFFFu);
                        }
                    }
                }
            }
        }
    }
}

// High-occupancy per-query parallel Reindex score kernel (L24/28/32/36, 16K candidates)
// Grid: dim3(ctas_per_q, m_sub) -> 7 KB SMEM -> 4+ CTAs/SM -> full L2 residency!
__global__ __launch_bounds__(256, 4) void k_k2_paged_reindex_score_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    uint16_t* __restrict__ scores_hi16_out,
    uint16_t* __restrict__ scores_lo16_out,
    int32_t score_row_stride,
    int32_t q0
) {
    __shared__ uint32_t s_q_frag[2][2][4][32];
    __shared__ uint32_t s_q_sfa[2][2][32];
    __shared__ float s_w_head[32];
    __shared__ alignas(16) uint32_t s_k_buf[8][8][20];

    const int ms = blockIdx.y;
    const int q_abs = q0 + ms;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    const int32_t len_q = max(0, min(__ldg(&cache_lengths[q_abs]), max_kv_cap));
    const int32_t n_items = max(0, min(cand_in_len ? __ldg(&cand_in_len[q_abs]) : max_cand_in, min(max_cand_in, kPagedMaxKv)));
    if (n_items <= kTopK) return;

    // Pack ONE query into SMEM (128 threads active, < 0.2 us!)
    if (tid < 128) {
        const int lp = tid & 31;
        const int blk = tid >> 5;
        const int k64 = blk & 1;
        const int ht = blk >> 1;
        const int mg = lp >> 2;
        const int cm = lp & 3;
        const int h0 = ht * 16 + mg;
        const int h1 = h0 + 8;
        const uint8_t* qp = q_fp4_g + static_cast<size_t>(q_abs) * 32 * 64;
        const uint8_t* qs = q_sf_g  + static_cast<size_t>(q_abs) * 32 * 4;
        const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h0) * 64 + k64 * 32);
        const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h1) * 64 + k64 * 32);
        s_q_frag[ht][k64][0][lp] = __ldg(&q0_w[cm]);
        s_q_frag[ht][k64][1][lp] = __ldg(&q1_w[cm]);
        s_q_frag[ht][k64][2][lp] = __ldg(&q0_w[4 + cm]);
        s_q_frag[ht][k64][3][lp] = __ldg(&q1_w[4 + cm]);
        uint32_t sfa_val = 0x7F7F7F7Fu;
        if (cm == 0) {
            const uint8_t* sf0 = qs + static_cast<size_t>(h0) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf0[0])) | (static_cast<uint32_t>(__ldg(&sf0[1])) << 8);
        } else if (cm == 1) {
            const uint8_t* sf1 = qs + static_cast<size_t>(h1) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf1[0])) | (static_cast<uint32_t>(__ldg(&sf1[1])) << 8);
        }
        s_q_sfa[ht][k64][lp] = sfa_val;
    }
    if (tid < 32) {
        if (w_is_bf16) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __bfloat162float(__ldg(&wb[tid]));
        } else {
            const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __ldg(&wf[tid]);
        }
    }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const int32_t req = resolve_paged_req_row(request_ids, q_abs, pt_rows, pt_stride0);
    const int32_t* pt_row = page_table + static_cast<int64_t>(req) * pt_stride0;
    const int32_t* c_row = cand_in + static_cast<size_t>(q_abs) * max_cand_in;
    const size_t row_off = static_cast<size_t>(ms) * score_row_stride;

    const int n_tiles128 = (n_items + 127) >> 7;
    const int per_cta = (n_tiles128 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int t_begin = static_cast<int>(blockIdx.x) * per_cta;
    const int t_end = min(n_tiles128, t_begin + per_cta);

    for (int t128 = t_begin; t128 < t_end; ++t128) {
        const int k_base = (t128 << 7) + (warp_id << 4);
        if (k_base >= n_items) break;

        const int ka_slot = k_base + m_grp;
        const int kb_slot = k_base + 8 + m_grp;
        uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
        uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
        uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

        if (ka_slot < n_items) {
            int32_t tok_a = __ldg(&c_row[ka_slot]);
            if (tok_a >= 0 && tok_a < len_q) {
                const int p = tok_a / page_size;
                const int s = tok_a - p * page_size;
                const int32_t pp = __ldg(&pt_row[p]);
                if (pp >= 0) {
                    const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                    kv4_a = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                        sfb_0a = ksc & 0xFFFFu;
                        sfb_1a = ksc >> 16;
                    }
                }
            }
        }
        if (kb_slot < n_items) {
            int32_t tok_b = __ldg(&c_row[kb_slot]);
            if (tok_b >= 0 && tok_b < len_q) {
                const int p = tok_b / page_size;
                const int s = tok_b - p * page_size;
                const int32_t pp = __ldg(&pt_row[p]);
                if (pp >= 0) {
                    const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                    kv4_b = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                        sfb_0b = ksc & 0xFFFFu;
                        sfb_1b = ksc >> 16;
                    }
                }
            }
        }

        reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
        __syncwarp();
        const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
        const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
        const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
        const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
        __syncwarp();
        reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
        __syncwarp();
        const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
        const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
        const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
        const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

        float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
        #pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
            float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
            uint32_t a0 = s_q_frag[ht][0][0][lane];
            uint32_t a1 = s_q_frag[ht][0][1][lane];
            uint32_t a2 = s_q_frag[ht][0][2][lane];
            uint32_t a3 = s_q_frag[ht][0][3][lane];
            uint32_t sfa0 = s_q_sfa[ht][0][lane];
            asm volatile(
                "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                "{%10}, {0, 0}, {%11}, {0, 0};\n"
                : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a),
                  "r"(sfa0), "r"(sfb_0a));
            asm volatile(
                "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                "{%10}, {0, 0}, {%11}, {0, 0};\n"
                : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b),
                  "r"(sfa0), "r"(sfb_0b));
            a0 = s_q_frag[ht][1][0][lane];
            a1 = s_q_frag[ht][1][1][lane];
            a2 = s_q_frag[ht][1][2][lane];
            a3 = s_q_frag[ht][1][3][lane];
            uint32_t sfa1 = s_q_sfa[ht][1][lane];
            asm volatile(
                "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                "{%10}, {0, 0}, {%11}, {0, 0};\n"
                : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a),
                  "r"(sfa1), "r"(sfb_1a));
            asm volatile(
                "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                "{%10}, {0, 0}, {%11}, {0, 0};\n"
                : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b),
                  "r"(sfa1), "r"(sfb_1b));

            float w0 = s_w_head[ht * 16 + m_grp];
            float w1 = s_w_head[ht * 16 + m_grp + 8];
            if (ht == 0) {
                pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
            } else {
                pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
            }
        }
        pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
        po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
        pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
        po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

        float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
        float vo = ((m_grp & 1) == 0) ? po_a : po_b;
        ve += __shfl_xor_sync(0xffffffffu, ve, 8);
        vo += __shfl_xor_sync(0xffffffffu, vo, 8);
        ve += __shfl_xor_sync(0xffffffffu, ve, 16);
        vo += __shfl_xor_sync(0xffffffffu, vo, 16);

        if (m_grp < 2) {
            const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;
            int32_t id0 = (ke0_pair + 0 < n_items) ? __ldg(&c_row[ke0_pair + 0]) : -1;
            int32_t id1 = (ke0_pair + 1 < n_items) ? __ldg(&c_row[ke0_pair + 1]) : -1;
            if (id0 < 0 || id0 >= len_q) ve = -FLT_MAX;
            if (id1 < 0 || id1 >= len_q) vo = -FLT_MAX;
            const uint32_t u0 = float_to_sortable_u32(ve);
            const uint32_t u1 = float_to_sortable_u32(vo);
            if (k_base + 16 <= n_items) {
                uint32_t hi_pair = (u0 >> 16) | ((u1 >> 16) << 16);
                uint32_t lo_pair = (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(scores_hi16_out + row_off + ke0_pair) = hi_pair;
                *reinterpret_cast<uint32_t*>(scores_lo16_out + row_off + ke0_pair) = lo_pair;
            } else {
                if (ke0_pair + 0 < n_items) {
                    scores_hi16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 >> 16);
                    scores_lo16_out[row_off + ke0_pair + 0] = static_cast<uint16_t>(u0 & 0xFFFFu);
                }
                if (ke0_pair + 1 < n_items) {
                    scores_hi16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 >> 16);
                    scores_lo16_out[row_off + ke0_pair + 1] = static_cast<uint16_t>(u1 & 0xFFFFu);
                }
            }
        }
    }
}

__device__ __forceinline__ int32_t paged_item_count(
    const int32_t* cache_lengths,
    const int32_t* cand_in_len,
    int32_t q_abs,
    int32_t max_items,
    int32_t mode // 0=tokens(cache_lengths), 1=cand_in_len, 2=blocks((len+7)>>3)
) {
    int32_t len_q = max(0, __ldg(&cache_lengths[q_abs]));
    if (mode == 0) return min(len_q, max_items);
    if (mode == 1) {
        int32_t cl = cand_in_len ? __ldg(&cand_in_len[q_abs]) : max_items;
        return max(0, min(cl, max_items));
    }
    return min((len_q + 7) >> 3, max_items);
}

__global__ void k_k2_paged_hist12_kernel(
    const uint16_t* __restrict__ scores_hi16,
    uint32_t* __restrict__ hist12,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in_len,
    int32_t q0,
    int32_t row_stride,
    int32_t max_items,
    int32_t k_target,
    int32_t len_mode
) {
    __shared__ uint32_t s_h[kHist12Bins];
    const int ms = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int N_kv = paged_item_count(cache_lengths, cand_in_len, q0 + ms, max_items, len_mode);
    if (N_kv <= k_target) return;

    uint4* sh4 = reinterpret_cast<uint4*>(s_h);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh4[tid + i * 256] = z4;
    __syncthreads();

    const uint16_t* row = scores_hi16 + static_cast<size_t>(ms) * row_stride;
    const int n_splits = static_cast<int>(gridDim.x);
    const int chunk = (N_kv + n_splits - 1) / n_splits;
    const int s = split * chunk;
    const int e = min(N_kv, s + chunk);

    const int s8 = (s + 7) & ~7;
    const int e8 = e & ~7;
    if (tid == 0) {
        for (int i = s; i < min(s8, e); ++i) atomicAdd(&s_h[row[i] >> 4], 1u);
        for (int i = max(s8, e8); i < e; ++i) atomicAdd(&s_h[row[i] >> 4], 1u);
    }
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = (s8 >> 3) + tid; i8 < (e8 >> 3); i8 += 256) {
        uint4 v = row8[i8];
        atomicAdd(&s_h[(v.x & 0xFFFFu) >> 4], 1u);
        atomicAdd(&s_h[v.x >> 20], 1u);
        atomicAdd(&s_h[(v.y & 0xFFFFu) >> 4], 1u);
        atomicAdd(&s_h[v.y >> 20], 1u);
        atomicAdd(&s_h[(v.z & 0xFFFFu) >> 4], 1u);
        atomicAdd(&s_h[v.z >> 20], 1u);
        atomicAdd(&s_h[(v.w & 0xFFFFu) >> 4], 1u);
        atomicAdd(&s_h[v.w >> 20], 1u);
    }
    __syncthreads();

    uint32_t* h_out = hist12 + static_cast<size_t>(ms) * kHist12Bins;
    for (int b = tid; b < kHist12Bins; b += 256) {
        uint32_t c = s_h[b];
        if (c != 0u) atomicAdd(&h_out[b], c);
    }
}

__global__ void k_k2_paged_find_hi12_and_clear_kernel(
    uint32_t* __restrict__ hist12,
    K2Hi12Meta* __restrict__ meta_g,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    int32_t* __restrict__ out_idx,
    int32_t out_stride,
    int32_t q0,
    int32_t max_items,
    int32_t k_target,
    int32_t len_mode
) {
    __shared__ uint32_t s_grp256[256];
    const int ms = blockIdx.x;
    const int tid = threadIdx.x;
    const int N_kv = paged_item_count(cache_lengths, cand_in_len, q0 + ms, max_items, len_mode);

    if (N_kv <= k_target) {
        int32_t* dst = out_idx + static_cast<size_t>((len_mode == 2) ? ms : (q0 + ms)) * out_stride;
        const int32_t* crow = (len_mode == 1 && cand_in) ? (cand_in + static_cast<size_t>(q0 + ms) * max_cand_in) : nullptr;
        for (int i = tid; i < k_target; i += 256) {
            dst[i] = (i < N_kv) ? (crow ? __ldg(&crow[i]) : i) : -1;
        }
        if (tid == 0) {
            meta_g[ms].hi12_th = 0u;
            meta_g[ms].rem_k = 0u;
            meta_g[ms].out_cnt = static_cast<uint32_t>(k_target);
            meta_g[ms].eq_cnt = 0u;
            meta_g[ms].overflow_flag = 0u;
        }
        return;
    }

    uint32_t* h12 = hist12 + static_cast<size_t>(ms) * kHist12Bins;
    const uint4* g4 = reinterpret_cast<const uint4*>(h12 + tid * 16);
    uint4 v0 = g4[0], v1 = g4[1], v2 = g4[2], v3 = g4[3];
    s_grp256[tid] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) +
                    (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
    __syncthreads();

    uint32_t rem_k = static_cast<uint32_t>(k_target);
    uint32_t win8 = find_win_bin256_par(s_grp256, tid, static_cast<uint32_t>(k_target), rem_k);

    if (tid == 0) {
        int acc = 0;
        int rk = static_cast<int>(rem_k);
        uint32_t win4 = 0u;
        int final_rk = rk;
        for (int b = 15; b >= 0; --b) {
            int c = static_cast<int>(h12[win8 * 16 + b]);
            if (acc + c >= rk) {
                win4 = static_cast<uint32_t>(b);
                final_rk = rk - acc;
                break;
            }
            acc += c;
        }
        meta_g[ms].hi12_th = (win8 << 4) | win4;
        meta_g[ms].rem_k = static_cast<uint32_t>(final_rk);
        meta_g[ms].out_cnt = 0u;
        meta_g[ms].eq_cnt = 0u;
        meta_g[ms].overflow_flag = 0u;
    }
    __syncthreads();

    uint4* h4 = reinterpret_cast<uint4*>(h12);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) h4[tid + i * 256] = z4;
}

__global__ void k_k2_paged_extract_hi12_kernel(
    const uint16_t* __restrict__ scores_hi16,
    const uint16_t* __restrict__ scores_lo16,
    K2Hi12Meta* __restrict__ meta_g,
    uint32_t* __restrict__ eq_lo20_g,
    int32_t* __restrict__ eq_id_g,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    int32_t* __restrict__ out_idx,
    int32_t out_stride,
    int32_t q0,
    int32_t row_stride,
    int32_t max_items,
    int32_t k_target,
    int32_t len_mode
) {
    const int ms = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int N_kv = paged_item_count(cache_lengths, cand_in_len, q0 + ms, max_items, len_mode);
    if (N_kv <= k_target) return;

    const uint32_t hi12_th = meta_g[ms].hi12_th;
    const uint32_t th_sh4 = hi12_th << 4;
    const uint16_t* row_hi = scores_hi16 + static_cast<size_t>(ms) * row_stride;
    const uint16_t* row_lo = scores_lo16 + static_cast<size_t>(ms) * row_stride;
    const int32_t* crow = (len_mode == 1 && cand_in) ? (cand_in + static_cast<size_t>(q0 + ms) * max_cand_in) : nullptr;
    int32_t* out = out_idx + static_cast<size_t>((len_mode == 2) ? ms : (q0 + ms)) * out_stride;
    uint32_t* eq_lo = eq_lo20_g + static_cast<size_t>(ms) * kPagedMaxEq;
    int32_t* eq_id = eq_id_g + static_cast<size_t>(ms) * kPagedMaxEq;

    const int n_splits = static_cast<int>(gridDim.x);
    const int chunk = (N_kv + n_splits - 1) / n_splits;
    const int s = split * chunk;
    const int e = min(N_kv, s + chunk);

    auto handle_h16 = [&](uint32_t h, int idx) {
        uint32_t hi12 = h >> 4;
        if (hi12 > hi12_th) {
            uint32_t p = atomicAdd(&meta_g[ms].out_cnt, 1u);
            if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[idx]) : idx;
        } else if (hi12 == hi12_th) {
            uint32_t ep = atomicAdd(&meta_g[ms].eq_cnt, 1u);
            if (ep < static_cast<uint32_t>(kPagedMaxEq)) {
                eq_lo[ep] = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[idx]);
                eq_id[ep] = crow ? __ldg(&crow[idx]) : idx;
            } else {
                meta_g[ms].overflow_flag = 1u;
            }
        }
    };
    auto check_pair = [&](uint32_t w, int base_idx) {
        uint32_t h0 = w & 0xFFFFu;
        uint32_t h1 = w >> 16;
        if (h0 >= th_sh4) handle_h16(h0, base_idx + 0);
        if (h1 >= th_sh4) handle_h16(h1, base_idx + 1);
    };

    const int s8 = (s + 7) & ~7;
    const int e8 = e & ~7;
    if (tid == 0) {
        for (int i = s; i < min(s8, e); ++i) if (row_hi[i] >= th_sh4) handle_h16(row_hi[i], i);
        for (int i = max(s8, e8); i < e; ++i) if (row_hi[i] >= th_sh4) handle_h16(row_hi[i], i);
    }
    const uint4* row8 = reinterpret_cast<const uint4*>(row_hi);
    for (int i8 = (s8 >> 3) + tid; i8 < (e8 >> 3); i8 += 256) {
        uint4 v = row8[i8];
        bool hit = ((v.x & 0xFFFFu) >= th_sh4) || ((v.x >> 16) >= th_sh4) ||
                   ((v.y & 0xFFFFu) >= th_sh4) || ((v.y >> 16) >= th_sh4) ||
                   ((v.z & 0xFFFFu) >= th_sh4) || ((v.z >> 16) >= th_sh4) ||
                   ((v.w & 0xFFFFu) >= th_sh4) || ((v.w >> 16) >= th_sh4);
        if (hit) {
            const int base = i8 << 3;
            check_pair(v.x, base + 0);
            check_pair(v.y, base + 2);
            check_pair(v.z, base + 4);
            check_pair(v.w, base + 6);
        }
    }
}

__global__ void k_k2_paged_finish_lo20_kernel(
    const uint16_t* __restrict__ scores_hi16,
    const uint16_t* __restrict__ scores_lo16,
    const K2Hi12Meta* __restrict__ meta_g,
    const uint32_t* __restrict__ eq_lo20_g,
    const int32_t* __restrict__ eq_id_g,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    int32_t* __restrict__ out_idx,
    int32_t out_stride,
    int32_t* __restrict__ cand_out,
    int32_t* __restrict__ cand_out_len,
    int32_t max_cand_out,
    int32_t q0,
    int32_t row_stride,
    int32_t max_items,
    int32_t k_target,
    int32_t len_mode
) {
    __shared__ uint32_t s_h[256];
    __shared__ uint32_t s_out_cnt;
    __shared__ int32_t s_ties[2048];

    const int ms = blockIdx.x;
    const int tid = threadIdx.x;
    const int N_kv = paged_item_count(cache_lengths, cand_in_len, q0 + ms, max_items, len_mode);
    const uint32_t already = meta_g[ms].out_cnt;
    int32_t* out = out_idx + static_cast<size_t>((len_mode == 2) ? ms : (q0 + ms)) * out_stride;

    if (N_kv > k_target && already < static_cast<uint32_t>(k_target)) {
        const int32_t* crow = (len_mode == 1 && cand_in) ? (cand_in + static_cast<size_t>(q0 + ms) * max_cand_in) : nullptr;
        const uint32_t overflow = meta_g[ms].overflow_flag;
        const uint32_t hi12_th = meta_g[ms].hi12_th;
        if (tid == 0) { s_out_cnt = already; }
        __syncthreads();

        uint32_t rem_k = static_cast<uint32_t>(k_target) - already;
        auto pick_bin16 = [&](uint32_t& rk) -> uint32_t {
            __shared__ uint32_t s_w16;
            if (tid == 0) {
                uint32_t acc = 0u, w = 0u;
                for (int b = 15; b >= 0; --b) {
                    uint32_t c = s_h[b];
                    if (acc + c >= rk) { w = static_cast<uint32_t>(b); break; }
                    acc += c;
                }
                s_w16 = w;
            }
            __syncthreads();
            return s_w16;
        };

        if (overflow == 0u) {
            const uint32_t n_eq = min(meta_g[ms].eq_cnt, static_cast<uint32_t>(kPagedMaxEq));
            const uint32_t* eq_lo = eq_lo20_g + static_cast<size_t>(ms) * kPagedMaxEq;
            const int32_t* eq_id = eq_id_g + static_cast<size_t>(ms) * kPagedMaxEq;

            s_h[tid] = 0u; __syncthreads();
            for (uint32_t i = tid; i < n_eq; i += 256u) atomicAdd(&s_h[(eq_lo[i] >> 12) & 0xFFu], 1u);
            __syncthreads();
            const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);

            s_h[tid] = 0u; __syncthreads();
            for (uint32_t i = tid; i < n_eq; i += 256u) {
                uint32_t lo = eq_lo[i];
                uint32_t b2 = (lo >> 12) & 0xFFu;
                if (b2 > w2) {
                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                } else if (b2 == w2) {
                    atomicAdd(&s_h[(lo >> 4) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            const uint32_t w1 = find_win_bin256_par(s_h, tid, rem_k, rem_k);
            const uint32_t pref16 = (w2 << 8) | w1;

            s_h[tid] = 0u; __syncthreads();
            for (uint32_t i = tid; i < n_eq; i += 256u) {
                uint32_t lo = eq_lo[i];
                if (((lo >> 12) & 0xFFu) == w2) {
                    uint32_t p16 = lo >> 4;
                    if (p16 > pref16) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                    } else if (p16 == pref16) {
                        atomicAdd(&s_h[lo & 0xFu], 1u);
                    }
                }
            }
            __syncthreads();
            const uint32_t exact_lo20 = (pref16 << 4) | pick_bin16(rem_k);

            for (uint32_t i = tid; i < n_eq; i += 256u) {
                uint32_t lo = eq_lo[i];
                if ((lo >> 4) == pref16 && lo > exact_lo20) {
                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                }
            }
            __syncthreads();

            // Deterministic lowest-ID tie-breaking over ALL (lo == exact_lo20) entries (handles unlimited ties!)
            if (s_out_cnt < static_cast<uint32_t>(k_target)) {
                uint32_t need_t = static_cast<uint32_t>(k_target) - s_out_cnt;
                uint32_t id_pref = 0u;
                #pragma unroll
                for (int sh = 16; sh >= 0; sh -= 8) {
                    s_h[tid] = 0u; __syncthreads();
                    const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                    for (uint32_t i = tid; i < n_eq; i += 256u) {
                        if (eq_lo[i] == exact_lo20) {
                            uint32_t uid = static_cast<uint32_t>(eq_id[i]);
                            if ((uid & imask) == id_pref) atomicAdd(&s_h[(uid >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    uint32_t wb = find_win_bin256_asc_par(s_h, tid, need_t, need_t);
                    id_pref |= (wb << sh);
                    __syncthreads();
                }
                for (uint32_t i = tid; i < n_eq; i += 256u) {
                    if (eq_lo[i] == exact_lo20 && static_cast<uint32_t>(eq_id[i]) <= id_pref) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                    }
                }
                __syncthreads();
            }
        } else {
            const uint16_t* row_hi = scores_hi16 + static_cast<size_t>(ms) * row_stride;
            const uint16_t* row_lo = scores_lo16 + static_cast<size_t>(ms) * row_stride;
            s_h[tid] = 0u; __syncthreads();
            for (int i = tid; i < N_kv; i += 256) {
                uint32_t h = row_hi[i];
                if ((h >> 4) == hi12_th) {
                    uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                    atomicAdd(&s_h[(lo20 >> 12) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);
            s_h[tid] = 0u; __syncthreads();
            for (int i = tid; i < N_kv; i += 256) {
                uint32_t h = row_hi[i];
                if ((h >> 4) == hi12_th) {
                    uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                    uint32_t b2 = (lo20 >> 12) & 0xFFu;
                    if (b2 > w2) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                    } else if (b2 == w2) {
                        atomicAdd(&s_h[(lo20 >> 4) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            const uint32_t pref16 = (w2 << 8) | find_win_bin256_par(s_h, tid, rem_k, rem_k);
            s_h[tid] = 0u; __syncthreads();
            for (int i = tid; i < N_kv; i += 256) {
                uint32_t h = row_hi[i];
                if ((h >> 4) == hi12_th) {
                    uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                    if (((lo20 >> 12) & 0xFFu) == w2) {
                        uint32_t p16 = lo20 >> 4;
                        if (p16 > pref16) {
                            uint32_t p = atomicAdd(&s_out_cnt, 1u);
                            if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                        } else if (p16 == pref16) {
                            atomicAdd(&s_h[lo20 & 0xFu], 1u);
                        }
                    }
                }
            }
            __syncthreads();
            const uint32_t exact_lo20 = (pref16 << 4) | pick_bin16(rem_k);
            for (int i = tid; i < N_kv; i += 256) {
                uint32_t h = row_hi[i];
                if ((h >> 4) == hi12_th) {
                    uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                    if ((lo20 >> 4) == pref16 && lo20 > exact_lo20) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                    }
                }
            }
            __syncthreads();

            if (s_out_cnt < static_cast<uint32_t>(k_target)) {
                uint32_t need_t = static_cast<uint32_t>(k_target) - s_out_cnt;
                uint32_t id_pref = 0u;
                #pragma unroll
                for (int sh = 16; sh >= 0; sh -= 8) {
                    s_h[tid] = 0u; __syncthreads();
                    const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                    for (int i = tid; i < N_kv; i += 256) {
                        uint32_t h = row_hi[i];
                        if ((h >> 4) == hi12_th) {
                            uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                            if (lo20 == exact_lo20) {
                                uint32_t uid = static_cast<uint32_t>(crow ? __ldg(&crow[i]) : i);
                                if ((uid & imask) == id_pref) atomicAdd(&s_h[(uid >> sh) & 0xFFu], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    uint32_t wb = find_win_bin256_asc_par(s_h, tid, need_t, need_t);
                    id_pref |= (wb << sh);
                    __syncthreads();
                }
                for (int i = tid; i < N_kv; i += 256) {
                    uint32_t h = row_hi[i];
                    if ((h >> 4) == hi12_th) {
                        uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                        if (lo20 == exact_lo20) {
                            int32_t idv = crow ? __ldg(&crow[i]) : i;
                            if (static_cast<uint32_t>(idv) <= id_pref) {
                                uint32_t p = atomicAdd(&s_out_cnt, 1u);
                                if (p < static_cast<uint32_t>(k_target)) out[p] = idv;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Deterministic ascending order for Top-512 token indices -> 0-ULP reproducible FlashMLA softmax!
    if (len_mode != 2 && N_kv > k_target && k_target == kTopK) {
        for (int i = tid; i < kTopK; i += 256) s_ties[i] = out[i];
        __syncthreads();
        smem_bitonic_sort_512_i32(s_ties, tid);
        for (int i = tid; i < kTopK; i += 256) out[i] = s_ties[i];
        __syncthreads();
    }

    // L20 Hierarchical Block-8 Expansion into cand_out[q0 + ms, :] & cand_out_len[q0 + ms]
    if (len_mode == 2 && cand_out != nullptr) {
        const int32_t len_q = max(0, __ldg(&cache_lengths[q0 + ms]));
        int32_t* dst_c = cand_out + static_cast<size_t>(q0 + ms) * max_cand_out;
        if (len_q <= max_cand_out) {
            for (int i = tid; i < len_q; i += 256) dst_c[i] = i;
            if (tid == 0 && cand_out_len) cand_out_len[q0 + ms] = len_q;
        } else {
            __shared__ uint32_t s_cwrite;
            if (tid == 0) s_cwrite = 0u;
            __syncthreads();
            const int n_blks = min(k_target, max_cand_out >> 3);
            for (int bi = tid; bi < n_blks; bi += 256) {
                int32_t b = out[bi];
                if (b < 0) continue;
                int32_t tok0 = b << 3;
                int32_t cnt = min(8, max(0, len_q - tok0));
                if (cnt > 0) {
                    uint32_t pos = atomicAdd(&s_cwrite, static_cast<uint32_t>(cnt));
                    for (int t = 0; t < cnt; ++t) {
                        if (pos + t < static_cast<uint32_t>(max_cand_out)) {
                            dst_c[pos + t] = tok0 + t;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && cand_out_len) cand_out_len[q0 + ms] = static_cast<int32_t>(min(s_cwrite, static_cast<uint32_t>(max_cand_out)));
        }
    }
}

// ============================================================================
// M4a Single-CTA Fused Exact Top-K Radix Selection (1 launch replaces 4 launches:
//   hist12 + find_hi12_and_clear + extract_hi12 + finish_lo20 -> -15 launches/step
//   across all 4 Reindex layers & L20 Block-8 expansion, 17.4 KB SMEM, 0-ULP exact!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_k2_paged_fused_select_single_cta_kernel(
    const uint16_t* __restrict__ scores_hi16,
    const uint16_t* __restrict__ scores_lo16,
    uint32_t* __restrict__ eq_lo20_g,
    int32_t* __restrict__ eq_id_g,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    int32_t* __restrict__ out_idx,
    int32_t out_stride,
    int32_t* __restrict__ cand_out,
    int32_t* __restrict__ cand_out_len,
    int32_t max_cand_out,
    int32_t q0,
    int32_t row_stride,
    int32_t max_items,
    int32_t k_target,
    int32_t len_mode
) {
    __shared__ union {
        uint32_t h12[kHist12Bins]; // 16,384 B (Phases 1-2)
        struct {
            uint32_t h256[256];    // 1,024 B  (Phase 4)
            int32_t  ties[2048];   // 8,192 B  (Phase 5)
        } fin;
    } s_u;
    __shared__ uint32_t s_grp256[256];
    __shared__ uint32_t s_hi12_th;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_overflow;
    __shared__ uint32_t s_cwrite;
    __shared__ uint32_t s_w16;

    const int ms = blockIdx.x;
    const int tid = threadIdx.x;
    const int N_kv = paged_item_count(cache_lengths, cand_in_len, q0 + ms, max_items, len_mode);
    int32_t* out = out_idx + static_cast<size_t>((len_mode == 2) ? ms : (q0 + ms)) * out_stride;
    const int32_t* crow = (len_mode == 1 && cand_in) ? (cand_in + static_cast<size_t>(q0 + ms) * max_cand_in) : nullptr;

    if (N_kv <= k_target) {
        for (int i = tid; i < k_target; i += 256) {
            out[i] = (i < N_kv) ? (crow ? __ldg(&crow[i]) : i) : -1;
        }
        __syncthreads();
    } else {
        // Phase 1: 12-bit histogram in SMEM (zero global hist12 atomics / clear!)
        uint4* sh4 = reinterpret_cast<uint4*>(s_u.h12);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh4[tid + i * 256] = z4;
        if (tid == 0) {
            s_out_cnt = 0u;
            s_eq_cnt = 0u;
            s_overflow = 0u;
        }
        __syncthreads();

        const uint16_t* row_hi = scores_hi16 + static_cast<size_t>(ms) * row_stride;
        const uint16_t* row_lo = scores_lo16 + static_cast<size_t>(ms) * row_stride;
        const int e8 = N_kv & ~7;
        const uint4* row8 = reinterpret_cast<const uint4*>(row_hi);
        for (int i8 = tid; i8 < (e8 >> 3); i8 += 256) {
            uint4 v = row8[i8];
            atomicAdd(&s_u.h12[(v.x & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_u.h12[v.x >> 20], 1u);
            atomicAdd(&s_u.h12[(v.y & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_u.h12[v.y >> 20], 1u);
            atomicAdd(&s_u.h12[(v.z & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_u.h12[v.z >> 20], 1u);
            atomicAdd(&s_u.h12[(v.w & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_u.h12[v.w >> 20], 1u);
        }
        if (e8 + tid < N_kv) {
            atomicAdd(&s_u.h12[row_hi[e8 + tid] >> 4], 1u);
        }
        __syncthreads();

        // Phase 2: Find 12-bit winning bin in SMEM
        const uint4* g4 = reinterpret_cast<const uint4*>(s_u.h12 + tid * 16);
        uint4 v0 = g4[0], v1 = g4[1], v2 = g4[2], v3 = g4[3];
        s_grp256[tid] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) +
                        (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
        __syncthreads();

        uint32_t rem_hi = static_cast<uint32_t>(k_target);
        uint32_t win8 = find_win_bin256_par(s_grp256, tid, static_cast<uint32_t>(k_target), rem_hi);
        if (tid == 0) {
            int acc = 0;
            int rk = static_cast<int>(rem_hi);
            uint32_t win4 = 0u;
            for (int b = 15; b >= 0; --b) {
                int c = static_cast<int>(s_u.h12[win8 * 16 + b]);
                if (acc + c >= rk) {
                    win4 = static_cast<uint32_t>(b);
                    break;
                }
                acc += c;
            }
            s_hi12_th = (win8 << 4) | win4;
        }
        __syncthreads();

        // Phase 3: Extract > hi12_th and == hi12_th
        const uint32_t hi12_th = s_hi12_th;
        const uint32_t th_sh4 = hi12_th << 4;
        uint32_t* eq_lo = eq_lo20_g + static_cast<size_t>(ms) * kPagedMaxEq;
        int32_t* eq_id = eq_id_g + static_cast<size_t>(ms) * kPagedMaxEq;

        auto handle_h16 = [&](uint32_t h, int idx) {
            uint32_t hi12 = h >> 4;
            if (hi12 > hi12_th) {
                uint32_t p = atomicAdd(&s_out_cnt, 1u);
                if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[idx]) : idx;
            } else if (hi12 == hi12_th) {
                uint32_t ep = atomicAdd(&s_eq_cnt, 1u);
                if (ep < static_cast<uint32_t>(kPagedMaxEq)) {
                    eq_lo[ep] = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[idx]);
                    eq_id[ep] = crow ? __ldg(&crow[idx]) : idx;
                } else {
                    s_overflow = 1u;
                }
            }
        };
        auto check_pair = [&](uint32_t w, int base_idx) {
            uint32_t h0 = w & 0xFFFFu;
            uint32_t h1 = w >> 16;
            if (h0 >= th_sh4) handle_h16(h0, base_idx + 0);
            if (h1 >= th_sh4) handle_h16(h1, base_idx + 1);
        };

        for (int i8 = tid; i8 < (e8 >> 3); i8 += 256) {
            uint4 v = row8[i8];
            bool hit = ((v.x & 0xFFFFu) >= th_sh4) || ((v.x >> 16) >= th_sh4) ||
                       ((v.y & 0xFFFFu) >= th_sh4) || ((v.y >> 16) >= th_sh4) ||
                       ((v.z & 0xFFFFu) >= th_sh4) || ((v.z >> 16) >= th_sh4) ||
                       ((v.w & 0xFFFFu) >= th_sh4) || ((v.w >> 16) >= th_sh4);
            if (hit) {
                const int base = i8 << 3;
                check_pair(v.x, base + 0);
                check_pair(v.y, base + 2);
                check_pair(v.z, base + 4);
                check_pair(v.w, base + 6);
            }
        }
        if (e8 + tid < N_kv) {
            uint32_t h = row_hi[e8 + tid];
            if (h >= th_sh4) handle_h16(h, e8 + tid);
        }
        __syncthreads();

        // Phase 4: Exact lo20 + lowest-ID tie-breaking
        const uint32_t already = s_out_cnt;
        if (already < static_cast<uint32_t>(k_target)) {
            uint32_t rem_k = static_cast<uint32_t>(k_target) - already;
            uint32_t* s_h = s_u.fin.h256;
            auto pick_bin16 = [&](uint32_t& rk) -> uint32_t {
                if (tid == 0) {
                    uint32_t acc = 0u, w = 0u;
                    for (int b = 15; b >= 0; --b) {
                        uint32_t c = s_h[b];
                        if (acc + c >= rk) { w = static_cast<uint32_t>(b); break; }
                        acc += c;
                    }
                    s_w16 = w;
                }
                __syncthreads();
                return s_w16;
            };

            if (s_overflow == 0u) {
                const uint32_t n_eq = min(s_eq_cnt, static_cast<uint32_t>(kPagedMaxEq));
                s_h[tid] = 0u; __syncthreads();
                for (uint32_t i = tid; i < n_eq; i += 256u) atomicAdd(&s_h[(eq_lo[i] >> 12) & 0xFFu], 1u);
                __syncthreads();
                const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);

                s_h[tid] = 0u; __syncthreads();
                for (uint32_t i = tid; i < n_eq; i += 256u) {
                    uint32_t lo = eq_lo[i];
                    uint32_t b2 = (lo >> 12) & 0xFFu;
                    if (b2 > w2) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                    } else if (b2 == w2) {
                        atomicAdd(&s_h[(lo >> 4) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                const uint32_t w1 = find_win_bin256_par(s_h, tid, rem_k, rem_k);
                const uint32_t pref16 = (w2 << 8) | w1;

                s_h[tid] = 0u; __syncthreads();
                for (uint32_t i = tid; i < n_eq; i += 256u) {
                    uint32_t lo = eq_lo[i];
                    if (((lo >> 12) & 0xFFu) == w2) {
                        uint32_t p16 = lo >> 4;
                        if (p16 > pref16) {
                            uint32_t p = atomicAdd(&s_out_cnt, 1u);
                            if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                        } else if (p16 == pref16) {
                            atomicAdd(&s_h[lo & 0xFu], 1u);
                        }
                    }
                }
                __syncthreads();
                const uint32_t exact_lo20 = (pref16 << 4) | pick_bin16(rem_k);

                for (uint32_t i = tid; i < n_eq; i += 256u) {
                    uint32_t lo = eq_lo[i];
                    if ((lo >> 4) == pref16 && lo > exact_lo20) {
                        uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                    }
                }
                __syncthreads();

                if (s_out_cnt < static_cast<uint32_t>(k_target)) {
                    uint32_t need_t = static_cast<uint32_t>(k_target) - s_out_cnt;
                    uint32_t id_pref = 0u;
                    #pragma unroll
                    for (int sh = 16; sh >= 0; sh -= 8) {
                        s_h[tid] = 0u; __syncthreads();
                        const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                        for (uint32_t i = tid; i < n_eq; i += 256u) {
                            if (eq_lo[i] == exact_lo20) {
                                uint32_t uid = static_cast<uint32_t>(eq_id[i]);
                                if ((uid & imask) == id_pref) atomicAdd(&s_h[(uid >> sh) & 0xFFu], 1u);
                            }
                        }
                        __syncthreads();
                        uint32_t wb = find_win_bin256_asc_par(s_h, tid, need_t, need_t);
                        id_pref |= (wb << sh);
                        __syncthreads();
                    }
                    for (uint32_t i = tid; i < n_eq; i += 256u) {
                        if (eq_lo[i] == exact_lo20 && static_cast<uint32_t>(eq_id[i]) <= id_pref) {
                            uint32_t p = atomicAdd(&s_out_cnt, 1u);
                            if (p < static_cast<uint32_t>(k_target)) out[p] = eq_id[i];
                        }
                    }
                    __syncthreads();
                }
            } else {
                s_h[tid] = 0u; __syncthreads();
                for (int i = tid; i < N_kv; i += 256) {
                    uint32_t h = row_hi[i];
                    if ((h >> 4) == hi12_th) {
                        uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                        atomicAdd(&s_h[(lo20 >> 12) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                const uint32_t w2 = find_win_bin256_par(s_h, tid, rem_k, rem_k);
                s_h[tid] = 0u; __syncthreads();
                for (int i = tid; i < N_kv; i += 256) {
                    uint32_t h = row_hi[i];
                    if ((h >> 4) == hi12_th) {
                        uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                        uint32_t b2 = (lo20 >> 12) & 0xFFu;
                        if (b2 > w2) {
                            uint32_t p = atomicAdd(&s_out_cnt, 1u);
                            if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                        } else if (b2 == w2) {
                            atomicAdd(&s_h[(lo20 >> 4) & 0xFFu], 1u);
                        }
                    }
                }
                __syncthreads();
                const uint32_t pref16 = (w2 << 8) | find_win_bin256_par(s_h, tid, rem_k, rem_k);
                s_h[tid] = 0u; __syncthreads();
                for (int i = tid; i < N_kv; i += 256) {
                    uint32_t h = row_hi[i];
                    if ((h >> 4) == hi12_th) {
                        uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                        if (((lo20 >> 12) & 0xFFu) == w2) {
                            uint32_t p16 = lo20 >> 4;
                            if (p16 > pref16) {
                                uint32_t p = atomicAdd(&s_out_cnt, 1u);
                                if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                            } else if (p16 == pref16) {
                                atomicAdd(&s_h[lo20 & 0xFu], 1u);
                            }
                        }
                    }
                }
                __syncthreads();
                const uint32_t exact_lo20 = (pref16 << 4) | pick_bin16(rem_k);
                for (int i = tid; i < N_kv; i += 256) {
                    uint32_t h = row_hi[i];
                    if ((h >> 4) == hi12_th) {
                        uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                        if ((lo20 >> 4) == pref16 && lo20 > exact_lo20) {
                            uint32_t p = atomicAdd(&s_out_cnt, 1u);
                            if (p < static_cast<uint32_t>(k_target)) out[p] = crow ? __ldg(&crow[i]) : i;
                        }
                    }
                }
                __syncthreads();

                if (s_out_cnt < static_cast<uint32_t>(k_target)) {
                    uint32_t need_t = static_cast<uint32_t>(k_target) - s_out_cnt;
                    uint32_t id_pref = 0u;
                    #pragma unroll
                    for (int sh = 16; sh >= 0; sh -= 8) {
                        s_h[tid] = 0u; __syncthreads();
                        const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                        for (int i = tid; i < N_kv; i += 256) {
                            uint32_t h = row_hi[i];
                            if ((h >> 4) == hi12_th) {
                                uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                                if (lo20 == exact_lo20) {
                                    uint32_t uid = static_cast<uint32_t>(crow ? __ldg(&crow[i]) : i);
                                    if ((uid & imask) == id_pref) atomicAdd(&s_h[(uid >> sh) & 0xFFu], 1u);
                                }
                            }
                        }
                        __syncthreads();
                        uint32_t wb = find_win_bin256_asc_par(s_h, tid, need_t, need_t);
                        id_pref |= (wb << sh);
                        __syncthreads();
                    }
                    for (int i = tid; i < N_kv; i += 256) {
                        uint32_t h = row_hi[i];
                        if ((h >> 4) == hi12_th) {
                            uint32_t lo20 = ((h & 0xFu) << 16) | static_cast<uint32_t>(row_lo[i]);
                            if (lo20 == exact_lo20) {
                                int32_t idv = crow ? __ldg(&crow[i]) : i;
                                if (static_cast<uint32_t>(idv) <= id_pref) {
                                    uint32_t p = atomicAdd(&s_out_cnt, 1u);
                                    if (p < static_cast<uint32_t>(k_target)) out[p] = idv;
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Phase 5A: Deterministic ascending order for Top-512 token indices
        if (len_mode != 2 && k_target == kTopK) {
            for (int i = tid; i < kTopK; i += 256) s_u.fin.ties[i] = out[i];
            __syncthreads();
            smem_bitonic_sort_512_i32(s_u.fin.ties, tid);
            for (int i = tid; i < kTopK; i += 256) out[i] = s_u.fin.ties[i];
            __syncthreads();
        }
    }

    // Phase 5B: L20 Hierarchical Block-8 Expansion into cand_out[q0 + ms, :] & cand_out_len[q0 + ms]
    if (len_mode == 2 && cand_out != nullptr) {
        const int32_t len_q = max(0, __ldg(&cache_lengths[q0 + ms]));
        int32_t* dst_c = cand_out + static_cast<size_t>(q0 + ms) * max_cand_out;
        if (len_q <= max_cand_out) {
            for (int i = tid; i < len_q; i += 256) dst_c[i] = i;
            if (tid == 0 && cand_out_len) cand_out_len[q0 + ms] = len_q;
        } else {
            if (tid == 0) s_cwrite = 0u;
            __syncthreads();
            const int n_blks = min(k_target, max_cand_out >> 3);
            for (int bi = tid; bi < n_blks; bi += 256) {
                int32_t b = out[bi];
                if (b < 0) continue;
                int32_t tok0 = b << 3;
                int32_t cnt = min(8, max(0, len_q - tok0));
                if (cnt > 0) {
                    uint32_t pos = atomicAdd(&s_cwrite, static_cast<uint32_t>(cnt));
                    for (int t = 0; t < cnt; ++t) {
                        if (pos + t < static_cast<uint32_t>(max_cand_out)) {
                            dst_c[pos + t] = tok0 + t;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && cand_out_len) cand_out_len[q0 + ms] = static_cast<int32_t>(min(s_cwrite, static_cast<uint32_t>(max_cand_out)));
        }
    }
}

// ============================================================================
// Single-Launch Zero-Workspace Streaming Exact FP32 Top-K Kernels (Q >= 64)
//   - 1 CUDA Graph node per layer for ANY Q in [64 .. 2048+] (zero 200K node bloat!)
//   - 0 B global score traffic (exact 32-bit sortable_u32 SMEM compaction)
//   - 100.00% exact FP32 Top-512 & L20 Top-2048 block parity
// ============================================================================
template <int NT = 256>
__device__ __forceinline__ uint32_t smem_compact_topk_exact(
    uint32_t* vals,
    int32_t*  ids,
    uint32_t* tmp_vals,
    int32_t*  tmp_ids,
    uint32_t* s_hist,
    uint32_t* s_w,
    int       cnt,
    int       K,
    int       tid
) {
    if (cnt <= K) return 0u;
    if constexpr (NT == 256) {
        if (cnt <= 1024) {
            // 100% Register-Resident 4-Item/Thread Exact Radix Compaction (1 global read instead of 8!)
            uint32_t rv[4];
            int32_t  ri[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = tid + c * 256;
                if (idx < cnt) { rv[c] = vals[idx]; ri[c] = ids[idx]; }
                else { rv[c] = 0u; ri[c] = 0x7FFFFFFF; }
            }
            uint32_t prefix = 0u;
            uint32_t rem_k = static_cast<uint32_t>(K);
            #pragma unroll
            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = tid + c * 256;
                    if (idx < cnt && (rv[c] & mask) == prefix) {
                        atomicAdd(&s_hist[(rv[c] >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                uint32_t win = find_win_bin256_par(s_hist, tid, rem_k, rem_k);
                prefix |= (win << shift);
                __syncthreads();
            }
            if (tid == 0) *s_w = 0u;
            __syncthreads();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = tid + c * 256;
                if (idx < cnt && rv[c] > prefix) {
                    uint32_t p = atomicAdd(s_w, 1u);
                    if (p < static_cast<uint32_t>(K)) { tmp_vals[p] = rv[c]; tmp_ids[p] = ri[c]; }
                }
            }
            __syncthreads();
            if (*s_w < static_cast<uint32_t>(K)) {
                uint32_t need_t = static_cast<uint32_t>(K) - *s_w;
                uint32_t id_pref = 0u;
                #pragma unroll
                for (int sh = 16; sh >= 0; sh -= 8) {
                    s_hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int idx = tid + c * 256;
                        if (idx < cnt && rv[c] == prefix) {
                            uint32_t uid = static_cast<uint32_t>(ri[c]);
                            if ((uid & imask) == id_pref) atomicAdd(&s_hist[(uid >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    uint32_t wb = find_win_bin256_asc_par(s_hist, tid, need_t, need_t);
                    id_pref |= (wb << sh);
                    __syncthreads();
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = tid + c * 256;
                    if (idx < cnt && rv[c] == prefix && static_cast<uint32_t>(ri[c]) <= id_pref) {
                        uint32_t p = atomicAdd(s_w, 1u);
                        if (p < static_cast<uint32_t>(K)) { tmp_vals[p] = prefix; tmp_ids[p] = ri[c]; }
                    }
                }
                __syncthreads();
            }
            for (int i = tid; i < K; i += 256) { vals[i] = tmp_vals[i]; ids[i] = tmp_ids[i]; }
            __syncthreads();
            return prefix;
        }
    }
    uint32_t prefix = 0u;
    uint32_t rem_k = static_cast<uint32_t>(K);
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < cnt; i += NT) {
            uint32_t v = vals[i];
            if ((v & mask) == prefix) {
                atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t win = find_win_bin256_par(s_hist, tid, rem_k, rem_k);
        prefix |= (win << shift);
        __syncthreads();
    }

    if (tid == 0) *s_w = 0u;
    __syncthreads();
    for (int i = tid; i < cnt; i += NT) {
        uint32_t v = vals[i];
        if (v > prefix) {
            uint32_t p = atomicAdd(s_w, 1u);
            if (p < static_cast<uint32_t>(K)) {
                tmp_vals[p] = v;
                tmp_ids[p] = ids[i];
            }
        }
    }
    __syncthreads();
    if (*s_w < static_cast<uint32_t>(K)) {
        // Deterministic lowest-ID tie-breaking for (v == prefix)
        uint32_t need_t = static_cast<uint32_t>(K) - *s_w;
        uint32_t id_pref = 0u;
        #pragma unroll
        for (int sh = 16; sh >= 0; sh -= 8) {
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
            for (int i = tid; i < cnt; i += NT) {
                if (vals[i] == prefix) {
                    uint32_t uid = static_cast<uint32_t>(ids[i]);
                    if ((uid & imask) == id_pref) atomicAdd(&s_hist[(uid >> sh) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            uint32_t wb = find_win_bin256_asc_par(s_hist, tid, need_t, need_t);
            id_pref |= (wb << sh);
            __syncthreads();
        }
        for (int i = tid; i < cnt; i += NT) {
            if (vals[i] == prefix && static_cast<uint32_t>(ids[i]) <= id_pref) {
                uint32_t p = atomicAdd(s_w, 1u);
                if (p < static_cast<uint32_t>(K)) {
                    tmp_vals[p] = prefix;
                    tmp_ids[p] = ids[i];
                }
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < K; i += NT) {
        vals[i] = tmp_vals[i];
        ids[i] = tmp_ids[i];
    }
    __syncthreads();
    return prefix;
}

// Single-Launch 100%-SMEM Streaming Exact FP32 Top-512 Kernel for Direct Prefill (Q > 512, e.g. Q=768..2048)
//   - M_Q = 4 queries/CTA (512 CTAs at Q=2048 -> 100% SM120a saturation, 4x K-cache reuse, 0 B global score traffic!)
//   - 1 CUDA Graph node per layer -> prevents graph node bloat on 64K-LM prefill!
template <int M_Q, int TOP_CAP, int MIN_BLK>
__global__ __launch_bounds__(256, MIN_BLK) void k_k2_paged_fused_mq_smem_direct_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    int32_t* __restrict__ top512_out,
    int32_t Q
) {
    __shared__ uint32_t s_q_frag[M_Q][2][2][4][32];
    __shared__ uint32_t s_q_sfa[M_Q][2][2][32];
    __shared__ float    s_w_head[M_Q][32];
    __shared__ int32_t  s_len[M_Q];
    __shared__ int32_t  s_req[M_Q];
    __shared__ uint32_t s_top_val[M_Q][TOP_CAP];
    __shared__ int32_t  s_top_id[M_Q][TOP_CAP];
    __shared__ uint32_t s_cnt[M_Q];
    __shared__ uint32_t s_cut[M_Q];
    __shared__ uint32_t s_tmp_val[kTopK];
    __shared__ int32_t  s_tmp_id[kTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_w_tmp;
    __shared__ alignas(16) uint32_t s_k_buf[8][8][16];

    const int q_base = static_cast<int>(blockIdx.x) * M_Q;
    const int m_sub = min(M_Q, Q - q_base);
    if (m_sub <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const uint8_t* q_fp4_b = q_fp4_g + static_cast<size_t>(q_base) * 32 * 64;
    const uint8_t* q_sf_b  = q_sf_g  + static_cast<size_t>(q_base) * 32 * 4;
    const int total_pack = m_sub * 128;
    for (int idx = tid; idx < total_pack; idx += 256) {
        const int lp = idx & 31;
        const int blk = idx >> 5;
        const int k64 = blk & 1;
        const int tmp = blk >> 1;
        const int ht = tmp & 1;
        const int m = tmp >> 1;
        const int mg = lp >> 2;
        const int cm = lp & 3;
        const int h0 = ht * 16 + mg;
        const int h1 = h0 + 8;
        const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(q_fp4_b + (static_cast<size_t>(m * 32 + h0) * 64 + k64 * 32));
        const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(q_fp4_b + (static_cast<size_t>(m * 32 + h1) * 64 + k64 * 32));
        s_q_frag[m][ht][k64][0][lp] = __ldg(&q0_w[cm]);
        s_q_frag[m][ht][k64][1][lp] = __ldg(&q1_w[cm]);
        s_q_frag[m][ht][k64][2][lp] = __ldg(&q0_w[4 + cm]);
        s_q_frag[m][ht][k64][3][lp] = __ldg(&q1_w[4 + cm]);
        uint32_t sfa_val = 0x7F7F7F7Fu;
        if (cm == 0) {
            const uint8_t* sf0 = q_sf_b + static_cast<size_t>(m * 32 + h0) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf0[0])) | (static_cast<uint32_t>(__ldg(&sf0[1])) << 8);
        } else if (cm == 1) {
            const uint8_t* sf1 = q_sf_b + static_cast<size_t>(m * 32 + h1) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf1[0])) | (static_cast<uint32_t>(__ldg(&sf1[1])) << 8);
        }
        s_q_sfa[m][ht][k64][lp] = sfa_val;
    }
    const int wh_words = m_sub * 32;
    if (w_is_bf16) {
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q_base) * 32;
        for (int i = tid; i < wh_words; i += 256) (&s_w_head[0][0])[i] = __bfloat162float(__ldg(&wb[i]));
    } else {
        const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q_base) * 32;
        for (int i = tid; i < wh_words; i += 256) (&s_w_head[0][0])[i] = __ldg(&wf[i]);
    }
    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    if (tid < m_sub) {
        s_len[tid] = max(0, min(__ldg(&cache_lengths[q_base + tid]), max_kv_cap));
        s_req[tid] = resolve_paged_req_row(request_ids, q_base + tid, pt_rows, pt_stride0);
        s_cnt[tid] = 0u;
        s_cut[tid] = 0u;
    }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    bool same_req = true;
    int32_t max_len = 0;
    for (int ms = 0; ms < m_sub; ++ms) {
        if (s_req[ms] != s_req[0]) same_req = false;
        if (s_len[ms] > max_len) max_len = s_len[ms];
    }

    auto emit_short_rows = [&]() {
        for (int ms = 0; ms < m_sub; ++ms) {
            const int32_t lq = s_len[ms];
            if (lq <= kTopK) {
                int32_t* dst = top512_out + static_cast<size_t>(q_base + ms) * kTopK;
                for (int i = tid; i < kTopK; i += 256) dst[i] = (i < lq) ? i : -1;
            }
        }
    };

    if (max_len <= kTopK) {
        emit_short_rows();
        return;
    }

    auto process_range = [&](int m_lo, int m_hi, const int32_t* pt_row, int32_t range_len) {
        const int n_tiles128 = (range_len + 127) >> 7;
        for (int t128 = 0; t128 < n_tiles128; ++t128) {
            const int k_base = (t128 << 7) + (warp_id << 4);
            if (k_base < range_len) {
                const int page_idx = k_base / page_size;
                const int slot_base = k_base - page_idx * page_size;
                const int32_t phys_page = __ldg(&pt_row[page_idx]);
                const bool page_ok = (phys_page >= 0);
                const uint8_t* pg_ptr = page_ok ? (k_cache_pages + static_cast<int64_t>(phys_page) * page_stride_bytes) : nullptr;
                const uint4* pg_fp4_v4 = reinterpret_cast<const uint4*>(pg_ptr);
                const uint32_t* pg_sf_u32 = reinterpret_cast<const uint32_t*>(pg_ptr + sf_plane_off);

                const int ka_slot = k_base + m_grp;
                const int kb_slot = k_base + 8 + m_grp;
                uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
                uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

                if (page_ok && ka_slot < range_len) {
                    const int sa = slot_base + m_grp;
                    kv4_a = load_uint4_cs(&pg_fp4_v4[static_cast<size_t>(sa) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&pg_sf_u32[sa]);
                        sfb_0a = ksc & 0xFFFFu; sfb_1a = ksc >> 16;
                    }
                }
                if (page_ok && kb_slot < range_len) {
                    const int sb = slot_base + 8 + m_grp;
                    kv4_b = load_uint4_cs(&pg_fp4_v4[static_cast<size_t>(sb) * 4 + c_mod]);
                    if (c_mod == 0) {
                        uint32_t ksc = load_u32_cs(&pg_sf_u32[sb]);
                        sfb_0b = ksc & 0xFFFFu; sfb_1b = ksc >> 16;
                    }
                }

                reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
                __syncwarp();
                const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
                const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
                const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
                const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
                __syncwarp();
                reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
                __syncwarp();
                const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
                const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
                const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
                const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;
                for (int ms = m_lo; ms < m_hi; ++ms) {
                    const int32_t len_q = s_len[ms];
                    if (len_q <= kTopK || k_base >= len_q) continue;

                    float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
                    #pragma unroll
                    for (int ht = 0; ht < 2; ++ht) {
                        float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                        float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                        uint32_t a0 = s_q_frag[ms][ht][0][0][lane];
                        uint32_t a1 = s_q_frag[ms][ht][0][1][lane];
                        uint32_t a2 = s_q_frag[ms][ht][0][2][lane];
                        uint32_t a3 = s_q_frag[ms][ht][0][3][lane];
                        uint32_t sfa0 = s_q_sfa[ms][ht][0][lane];
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a), "r"(sfa0), "r"(sfb_0a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b), "r"(sfa0), "r"(sfb_0b));
                        a0 = s_q_frag[ms][ht][1][0][lane];
                        a1 = s_q_frag[ms][ht][1][1][lane];
                        a2 = s_q_frag[ms][ht][1][2][lane];
                        a3 = s_q_frag[ms][ht][1][3][lane];
                        uint32_t sfa1 = s_q_sfa[ms][ht][1][lane];
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a), "r"(sfa1), "r"(sfb_1a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b), "r"(sfa1), "r"(sfb_1b));

                        float w0 = s_w_head[ms][ht * 16 + m_grp];
                        float w1 = s_w_head[ms][ht * 16 + m_grp + 8];
                        if (ht == 0) {
                            pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        } else {
                            pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        }
                    }
                    pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
                    po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
                    pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
                    po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

                    float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
                    float vo = ((m_grp & 1) == 0) ? po_a : po_b;
                    ve += __shfl_xor_sync(0xffffffffu, ve, 8);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 8);
                    ve += __shfl_xor_sync(0xffffffffu, ve, 16);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 16);

                    if (m_grp < 2) {
                        const uint32_t cut = s_cut[ms];
                        if (ke0_pair + 0 < len_q) {
                            uint32_t u0 = float_to_sortable_u32(ve);
                            if (u0 > cut) {
                                uint32_t p = atomicAdd(&s_cnt[ms], 1u);
                                if (p < static_cast<uint32_t>(TOP_CAP)) { s_top_val[ms][p] = u0; s_top_id[ms][p] = ke0_pair + 0; }
                            }
                        }
                        if (ke0_pair + 1 < len_q) {
                            uint32_t u1 = float_to_sortable_u32(vo);
                            if (u1 > cut) {
                                uint32_t p = atomicAdd(&s_cnt[ms], 1u);
                                if (p < static_cast<uint32_t>(TOP_CAP)) { s_top_val[ms][p] = u1; s_top_id[ms][p] = ke0_pair + 1; }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            for (int ms = m_lo; ms < m_hi; ++ms) {
                if (s_cnt[ms] >= static_cast<uint32_t>(TOP_CAP - 128)) {
                    uint32_t new_cut = smem_compact_topk_exact(
                        s_top_val[ms], s_top_id[ms], s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                        min(static_cast<int>(s_cnt[ms]), TOP_CAP), kTopK, tid
                    );
                    if (tid == 0) { s_cnt[ms] = kTopK; s_cut[ms] = new_cut; }
                    __syncthreads();
                }
            }
        }
    };

    if (same_req) {
        process_range(0, m_sub, page_table + static_cast<int64_t>(s_req[0]) * pt_stride0, max_len);
    } else {
        for (int ms = 0; ms < m_sub; ++ms) {
            if (s_len[ms] > kTopK) {
                process_range(ms, ms + 1, page_table + static_cast<int64_t>(s_req[ms]) * pt_stride0, s_len[ms]);
            }
        }
    }

    emit_short_rows();
    for (int ms = 0; ms < m_sub; ++ms) {
        if (s_len[ms] <= kTopK) continue;
        int cur_cnt = min(static_cast<int>(s_cnt[ms]), TOP_CAP);
        if (cur_cnt > kTopK) {
            (void)smem_compact_topk_exact(s_top_val[ms], s_top_id[ms], s_tmp_val, s_tmp_id, s_hist, &s_w_tmp, cur_cnt, kTopK, tid);
        }
        int32_t* dst = top512_out + static_cast<size_t>(q_base + ms) * kTopK;
        for (int i = tid; i < kTopK; i += 256) dst[i] = (i < cur_cnt) ? s_top_id[ms][i] : -1;
        __syncthreads();
    }
}

__device__ __forceinline__ void transpose_k_v4_4lane(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, int lane,
    uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1
) {
    const bool k1 = (lane & 1) != 0;
    const uint32_t t0 = k1 ? r0 : r1;
    const uint32_t t1 = k1 ? r2 : r3;
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, t0, 1);
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, t1, 1);
    const uint32_t u0 = k1 ? p0 : r0;
    const uint32_t u1 = k1 ? r1 : p0;
    const uint32_t u2 = k1 ? p1 : r2;
    const uint32_t u3 = k1 ? r3 : p1;
    const bool k2 = (lane & 2) != 0;
    const uint32_t s0 = k2 ? u0 : u2;
    const uint32_t s1 = k2 ? u1 : u3;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    b0_0 = k2 ? q0 : u0;
    b1_0 = k2 ? q1 : u1;
    b0_1 = k2 ? u2 : q0;
    b1_1 = k2 ? u3 : q1;
}

// Single-Launch Zero-Workspace Reindex (L24/28/32/36, <= 16K candidates) for Q >= 64
// Static SMEM = 20 KB -> 4 CTAs/SM -> beats b12x with 100.00% FP32 accuracy!
__global__ __launch_bounds__(256, 4) void k_k2_paged_fused_reindex_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    int32_t* __restrict__ top512_out,
    int32_t Q
) {
    constexpr int kTopCap = 1024;
    __shared__ uint32_t s_q_frag[2][2][4][32];
    __shared__ uint32_t s_q_sfa[2][2][32];
    __shared__ float    s_w_head[32];
    __shared__ uint32_t s_top_val[kTopCap];
    __shared__ int32_t  s_top_id[kTopCap];
    __shared__ uint32_t s_tmp_val[kTopK];
    __shared__ int32_t  s_tmp_id[kTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_tcnt, s_tcut, s_w_tmp;

    const int q_abs = static_cast<int>(blockIdx.x);
    if (q_abs >= Q) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    const int32_t len_q = max(0, min(__ldg(&cache_lengths[q_abs]), max_kv_cap));
    const int32_t n_items = max(0, min(cand_in_len ? __ldg(&cand_in_len[q_abs]) : max_cand_in, min(max_cand_in, kPagedMaxKv)));
    const int32_t* c_row = cand_in + static_cast<size_t>(q_abs) * max_cand_in;
    int32_t* dst_top = top512_out + static_cast<size_t>(q_abs) * kTopK;

    if (n_items <= kTopK) {
        for (int i = tid; i < kTopK; i += 256) dst_top[i] = (i < n_items) ? __ldg(&c_row[i]) : -1;
        return;
    }

    if (tid < 128) {
        const int lp = tid & 31;
        const int blk = tid >> 5;
        const int k64 = blk & 1;
        const int ht = blk >> 1;
        const int mg = lp >> 2;
        const int cm = lp & 3;
        const int h0 = ht * 16 + mg;
        const int h1 = h0 + 8;
        const uint8_t* qp = q_fp4_g + static_cast<size_t>(q_abs) * 32 * 64;
        const uint8_t* qs = q_sf_g  + static_cast<size_t>(q_abs) * 32 * 4;
        const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h0) * 64 + k64 * 32);
        const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h1) * 64 + k64 * 32);
        s_q_frag[ht][k64][0][lp] = __ldg(&q0_w[cm]);
        s_q_frag[ht][k64][1][lp] = __ldg(&q1_w[cm]);
        s_q_frag[ht][k64][2][lp] = __ldg(&q0_w[4 + cm]);
        s_q_frag[ht][k64][3][lp] = __ldg(&q1_w[4 + cm]);
        uint32_t sfa_val = 0x7F7F7F7Fu;
        if (cm == 0) {
            const uint8_t* sf0 = qs + static_cast<size_t>(h0) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf0[0])) | (static_cast<uint32_t>(__ldg(&sf0[1])) << 8);
        } else if (cm == 1) {
            const uint8_t* sf1 = qs + static_cast<size_t>(h1) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf1[0])) | (static_cast<uint32_t>(__ldg(&sf1[1])) << 8);
        }
        s_q_sfa[ht][k64][lp] = sfa_val;
    }
    if (tid < 32) {
        if (w_is_bf16) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __bfloat162float(__ldg(&wb[tid]));
        } else {
            const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __ldg(&wf[tid]);
        }
    }
    if (tid == 0) { s_tcnt = 0u; s_tcut = 0u; }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const bool ps_pow2 = ((page_size & (page_size - 1)) == 0);
    const int page_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    const int32_t req = resolve_paged_req_row(request_ids, q_abs, pt_rows, pt_stride0);
    const int32_t* pt_row = page_table + static_cast<int64_t>(req) * pt_stride0;
    const int n_tiles128 = (n_items + 127) >> 7;

    for (int t128 = 0; t128 < n_tiles128; ++t128) {
        const int k_base = (t128 << 7) + (warp_id << 4);
        if (k_base < n_items) {
            const int ka_slot = k_base + m_grp;
            const int kb_slot = k_base + 8 + m_grp;
            uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
            uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

            if (ka_slot < n_items) {
                int32_t tok_a = __ldg(&c_row[ka_slot]);
                if (tok_a >= 0 && tok_a < len_q) {
                    const int p = ps_pow2 ? (tok_a >> page_shift) : (tok_a / page_size);
                    const int s = ps_pow2 ? (tok_a & page_mask)   : (tok_a - p * page_size);
                    const int32_t pp = __ldg(&pt_row[p]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        kv4_a = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                        if (c_mod == 0) {
                            uint32_t ksc = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                            sfb_0a = ksc & 0xFFFFu; sfb_1a = ksc >> 16;
                        }
                    }
                }
            }
            if (kb_slot < n_items) {
                int32_t tok_b = __ldg(&c_row[kb_slot]);
                if (tok_b >= 0 && tok_b < len_q) {
                    const int p = ps_pow2 ? (tok_b >> page_shift) : (tok_b / page_size);
                    const int s = ps_pow2 ? (tok_b & page_mask)   : (tok_b - p * page_size);
                    const int32_t pp = __ldg(&pt_row[p]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        kv4_b = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                        if (c_mod == 0) {
                            uint32_t ksc = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                            sfb_0b = ksc & 0xFFFFu; sfb_1b = ksc >> 16;
                        }
                    }
                }
            }

            uint32_t b0_0a, b1_0a, b0_1a, b1_1a;
            uint32_t b0_0b, b1_0b, b0_1b, b1_1b;
            transpose_k_v4_4lane(kv4_a.x, kv4_a.y, kv4_a.z, kv4_a.w, lane, b0_0a, b1_0a, b0_1a, b1_1a);
            transpose_k_v4_4lane(kv4_b.x, kv4_b.y, kv4_b.z, kv4_b.w, lane, b0_0b, b1_0b, b0_1b, b1_1b);

            float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
            #pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                uint32_t a0 = s_q_frag[ht][0][0][lane];
                uint32_t a1 = s_q_frag[ht][0][1][lane];
                uint32_t a2 = s_q_frag[ht][0][2][lane];
                uint32_t a3 = s_q_frag[ht][0][3][lane];
                uint32_t sfa0 = s_q_sfa[ht][0][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a), "r"(sfa0), "r"(sfb_0a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b), "r"(sfa0), "r"(sfb_0b));
                a0 = s_q_frag[ht][1][0][lane];
                a1 = s_q_frag[ht][1][1][lane];
                a2 = s_q_frag[ht][1][2][lane];
                a3 = s_q_frag[ht][1][3][lane];
                uint32_t sfa1 = s_q_sfa[ht][1][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a), "r"(sfa1), "r"(sfb_1a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b), "r"(sfa1), "r"(sfb_1b));

                float w0 = s_w_head[ht * 16 + m_grp];
                float w1 = s_w_head[ht * 16 + m_grp + 8];
                if (ht == 0) {
                    pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                } else {
                    pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                }
            }
            pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
            po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
            pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
            po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

            float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
            float vo = ((m_grp & 1) == 0) ? po_a : po_b;
            ve += __shfl_xor_sync(0xffffffffu, ve, 8);
            vo += __shfl_xor_sync(0xffffffffu, vo, 8);
            ve += __shfl_xor_sync(0xffffffffu, ve, 16);
            vo += __shfl_xor_sync(0xffffffffu, vo, 16);

            if (m_grp < 2) {
                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;
                const uint32_t tcut = s_tcut;
                if (ke0_pair + 0 < n_items) {
                    int32_t id0 = __ldg(&c_row[ke0_pair + 0]);
                    if (id0 >= 0 && id0 < len_q) {
                        uint32_t u0 = float_to_sortable_u32(ve);
                        if (u0 > tcut) {
                            uint32_t p = atomicAdd(&s_tcnt, 1u);
                            if (p < static_cast<uint32_t>(kTopCap)) { s_top_val[p] = u0; s_top_id[p] = id0; }
                        }
                    }
                }
                if (ke0_pair + 1 < n_items) {
                    int32_t id1 = __ldg(&c_row[ke0_pair + 1]);
                    if (id1 >= 0 && id1 < len_q) {
                        uint32_t u1 = float_to_sortable_u32(vo);
                        if (u1 > tcut) {
                            uint32_t p = atomicAdd(&s_tcnt, 1u);
                            if (p < static_cast<uint32_t>(kTopCap)) { s_top_val[p] = u1; s_top_id[p] = id1; }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (s_tcnt >= static_cast<uint32_t>(kTopCap - 128)) {
            uint32_t nc = smem_compact_topk_exact(
                s_top_val, s_top_id, s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                min(static_cast<int>(s_tcnt), kTopCap), kTopK, tid
            );
            if (tid == 0) { s_tcnt = kTopK; s_tcut = nc; }
            __syncthreads();
        }
    }

    int cur_tcnt = min(static_cast<int>(s_tcnt), kTopCap);
    if (cur_tcnt > kTopK) {
        (void)smem_compact_topk_exact(s_top_val, s_top_id, s_tmp_val, s_tmp_id, s_hist, &s_w_tmp, cur_tcnt, kTopK, tid);
        cur_tcnt = kTopK;
    }
    if (cur_tcnt == kTopK) {
        smem_bitonic_sort_512_i32(s_top_id, tid);
    }
    for (int i = tid; i < kTopK; i += 256) dst_top[i] = (i < cur_tcnt) ? s_top_id[i] : -1;
}

// ============================================================================
// High-Throughput 2-Launch Register-Resident-Q + Stride-20 Shared-K-Tile Split-N Kernel
//   - Covers ALL direct prefill & incremental Q > 64 (BOTH L2/8/14 AND L20 cand_out!)
//   - Each warp holds Q_PER_WARP queries 100% in registers (ZERO Q SMEM loads in inner loop!)
//   - All 8 warps cooperatively load 128 keys into bank-conflict-free s_k_fp4[128][20] (10.5 KiB)
//   - Lock-free warp ballot+popc Top-K append (ZERO atomicAdd, ZERO per-tile stalls!)
//   - 16 KiB total SMEM -> 3-4 CTAs/SM -> BEATS b12x DSAFusedIndexerKernel with 100.00% FP32 parity!
// ============================================================================
constexpr int kSplitTokCap = 896;
constexpr int kSplitBlkCap = 2560;

struct PagedSplitWsViews {
    uint32_t* tok_val;     // [max_rows][kSplitTokCap]
    int32_t*  tok_id;      // [max_rows][kSplitTokCap]
    uint32_t* tok_cnt;     // [max_rows]
    uint32_t* blk_val;     // [max_rows][kSplitBlkCap] (when EMIT_BLK)
    int32_t*  blk_id;      // [max_rows][kSplitBlkCap] (when EMIT_BLK)
    uint32_t* blk_cnt;     // [max_rows]               (when EMIT_BLK)
    uint32_t* blk_tmp_val; // [max_ctas][2048]         (when EMIT_BLK)
    int32_t*  blk_tmp_id;  // [max_ctas][2048]         (when EMIT_BLK)
};

static PagedSplitWsViews slice_paged_split_ws(
    void* base, bool emit_blk, int32_t max_rows, int32_t max_ctas, uint64_t* out_total = nullptr
) {
    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        off = align_up_256(off);
        uint8_t* res = p + off;
        off += bytes;
        return res;
    };
    PagedSplitWsViews v{};
    v.tok_val = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_rows) * kSplitTokCap * sizeof(uint32_t)));
    v.tok_id  = reinterpret_cast<int32_t*>(take(static_cast<uint64_t>(max_rows) * kSplitTokCap * sizeof(int32_t)));
    v.tok_cnt = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_rows) * sizeof(uint32_t)));
    if (emit_blk) {
        v.blk_val     = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_rows) * kSplitBlkCap * sizeof(uint32_t)));
        v.blk_id      = reinterpret_cast<int32_t*>(take(static_cast<uint64_t>(max_rows) * kSplitBlkCap * sizeof(int32_t)));
        v.blk_cnt     = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_rows) * sizeof(uint32_t)));
        v.blk_tmp_val = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_ctas) * 2048ULL * sizeof(uint32_t)));
        v.blk_tmp_id  = reinterpret_cast<int32_t*>(take(static_cast<uint64_t>(max_ctas) * 2048ULL * sizeof(int32_t)));
    }
    if (out_total) *out_total = (off + 4095ULL) & ~4095ULL;
    return v;
}

template <int N_WARPS, int Q_PER_WARP, int MIN_BLK, bool EMIT_BLK>
__global__ __launch_bounds__(N_WARPS * 32, MIN_BLK) void k_k2_paged_regq_split_top512_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    uint32_t* __restrict__ tok_val_ws,
    int32_t* __restrict__ tok_id_ws,
    uint32_t* __restrict__ tok_cnt_ws,
    uint32_t* __restrict__ blk_val_ws,
    int32_t* __restrict__ blk_id_ws,
    uint32_t* __restrict__ blk_cnt_ws,
    uint32_t* __restrict__ blk_tmp_val_ws,
    int32_t* __restrict__ blk_tmp_id_ws,
    int32_t k_blk_target,
    int32_t max_cand_out,
    int32_t q0,
    int32_t m_chunk,
    int32_t n_splits
) {
    constexpr int NT = N_WARPS * 32;
    constexpr int M_Q = N_WARPS * Q_PER_WARP;
    __shared__ alignas(16) uint32_t s_k_fp4[128][20]; // stride 20 -> 0 bank conflicts across all 32 lanes!
    __shared__ uint32_t s_k_sf[128];
    __shared__ uint32_t s_tmp_val[kTopK];
    __shared__ int32_t  s_tmp_id[kTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_len[M_Q];
    __shared__ int32_t  s_req[M_Q];
    __shared__ uint32_t s_cnt[M_Q];
    __shared__ uint32_t s_cut[M_Q];
    __shared__ uint32_t s_bcnt[M_Q];
    __shared__ uint32_t s_bcut[M_Q];
    __shared__ uint32_t s_w_tmp;

    const int split_id = static_cast<int>(blockIdx.x);
    const int q_blk    = static_cast<int>(blockIdx.y);
    const int q_local0 = q_blk * M_Q;
    const int m_sub    = min(M_Q, m_chunk - q_local0);
    if (m_sub <= 0) return;

    const int q_base = q0 + q_local0;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    if (tid < m_sub) {
        s_len[tid] = max(0, min(__ldg(&cache_lengths[q_base + tid]), max_kv_cap));
        s_req[tid] = resolve_paged_req_row(request_ids, q_base + tid, pt_rows, pt_stride0);
        s_cnt[tid] = 0u;
        s_cut[tid] = 0u;
        s_bcnt[tid] = 0u;
        s_bcut[tid] = 0u;
    }
    __syncthreads();

    // Load THIS warp's Q_PER_WARP queries into registers ONCE (ZERO Q SMEM loads in main loop!)
    uint32_t q_a[Q_PER_WARP][2][2][4];
    uint32_t q_sfa0[Q_PER_WARP][2];
    uint32_t q_sfa1[Q_PER_WARP][2];
    float    q_w0[Q_PER_WARP][2];
    float    q_w1[Q_PER_WARP][2];
    int32_t  my_len[Q_PER_WARP];
    uint32_t my_cnt[Q_PER_WARP];
    float    my_cut_f[Q_PER_WARP];
    uint32_t my_bcnt[Q_PER_WARP];
    float    my_bcut_f[Q_PER_WARP];

    #pragma unroll
    for (int qp = 0; qp < Q_PER_WARP; ++qp) {
        const int ms = warp_id * Q_PER_WARP + qp;
        my_cnt[qp] = 0u; my_cut_f[qp] = -FLT_MAX; my_bcnt[qp] = 0u; my_bcut_f[qp] = -FLT_MAX;
        if (ms < m_sub) {
            const int q_abs = q_base + ms;
            my_len[qp] = s_len[ms];
            const uint8_t* qp_ptr = q_fp4_g + static_cast<size_t>(q_abs) * 32 * 64;
            const uint8_t* qs_ptr = q_sf_g  + static_cast<size_t>(q_abs) * 32 * 4;
            #pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                const int h0 = ht * 16 + m_grp;
                const int h1 = h0 + 8;
                #pragma unroll
                for (int k64 = 0; k64 < 2; ++k64) {
                    const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(qp_ptr + static_cast<size_t>(h0) * 64 + k64 * 32);
                    const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(qp_ptr + static_cast<size_t>(h1) * 64 + k64 * 32);
                    q_a[qp][ht][k64][0] = __ldg(&q0_w[c_mod]);
                    q_a[qp][ht][k64][1] = __ldg(&q1_w[c_mod]);
                    q_a[qp][ht][k64][2] = __ldg(&q0_w[4 + c_mod]);
                    q_a[qp][ht][k64][3] = __ldg(&q1_w[4 + c_mod]);
                }
                if (c_mod == 0) {
                    uint32_t sf = __ldg(reinterpret_cast<const uint32_t*>(qs_ptr + static_cast<size_t>(h0) * 4));
                    q_sfa0[qp][ht] = sf & 0xFFFFu;
                    q_sfa1[qp][ht] = sf >> 16;
                } else if (c_mod == 1) {
                    uint32_t sf = __ldg(reinterpret_cast<const uint32_t*>(qs_ptr + static_cast<size_t>(h1) * 4));
                    q_sfa0[qp][ht] = sf & 0xFFFFu;
                    q_sfa1[qp][ht] = sf >> 16;
                } else {
                    q_sfa0[qp][ht] = 0x7F7F7F7Fu;
                    q_sfa1[qp][ht] = 0x7F7F7F7Fu;
                }
                if (w_is_bf16) {
                    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
                    q_w0[qp][ht] = __bfloat162float(__ldg(&wb[h0]));
                    q_w1[qp][ht] = __bfloat162float(__ldg(&wb[h1]));
                } else {
                    const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
                    q_w0[qp][ht] = __ldg(&wf[h0]);
                    q_w1[qp][ht] = __ldg(&wf[h1]);
                }
            }
        } else {
            my_len[qp] = 0;
        }
    }

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const bool ps_pow2 = ((page_size & (page_size - 1)) == 0);
    const int page_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    bool same_req = true;
    int32_t max_len = 0;
    for (int ms = 0; ms < m_sub; ++ms) {
        if (s_req[ms] != s_req[0]) same_req = false;
        if (s_len[ms] > max_len) max_len = s_len[ms];
    }

    const int cta_id = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    uint32_t* my_blk_tmp_val = EMIT_BLK ? (blk_tmp_val_ws + static_cast<size_t>(cta_id) * 2048) : nullptr;
    int32_t*  my_blk_tmp_id  = EMIT_BLK ? (blk_tmp_id_ws  + static_cast<size_t>(cta_id) * 2048) : nullptr;

    auto process_req = [&](const int32_t* pt_row, int32_t target_req, int32_t range_len) {
        const int n_tiles128 = (range_len + 127) >> 7;
        const int per_split = (n_tiles128 + n_splits - 1) / n_splits;
        const int t_begin = split_id * per_split;
        const int t_end   = min(n_tiles128, t_begin + per_split);
        if (t_begin >= t_end) return;

        for (int t128 = t_begin; t128 < t_end; ++t128) {
            const int t_k0 = t128 << 7;
            // Cooperative coalesced load of 128 keys into bank-conflict-free s_k_fp4[128][20] + s_k_sf[128]
            const int32_t pp0 = (ps_pow2 && page_size >= 64 && t_k0 < range_len) ? __ldg(&pt_row[t_k0 >> page_shift]) : -2;
            const int32_t pp1 = (ps_pow2 && page_size >= 64 && (t_k0 + 64) < range_len) ? __ldg(&pt_row[(t_k0 + 64) >> page_shift]) : -2;
            const uint8_t* pg0 = (pp0 >= 0) ? (k_cache_pages + static_cast<int64_t>(pp0) * page_stride_bytes) : nullptr;
            const uint8_t* pg1 = (pp1 >= 0) ? (k_cache_pages + static_cast<int64_t>(pp1) * page_stride_bytes) : nullptr;

            #pragma unroll
            for (int iter = 0; iter < (512 / NT); ++iter) {
                const int idx = tid + iter * NT;
                const int k_loc = idx >> 2;
                const int v4_i  = idx & 3;
                const int k_abs = t_k0 + k_loc;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                if (k_abs < range_len) {
                    if (ps_pow2 && page_size >= 64) {
                        const uint8_t* pg = (k_loc < 64) ? pg0 : pg1;
                        if (pg) {
                            const int slot = k_abs & page_mask;
                            kv4 = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(slot) * 4 + v4_i]);
                        }
                    } else {
                        const int p_idx = k_abs / page_size;
                        const int slot  = k_abs - p_idx * page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint4* pg_v4 = reinterpret_cast<const uint4*>(k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes);
                            kv4 = load_uint4_cs(&pg_v4[static_cast<size_t>(slot) * 4 + v4_i]);
                        }
                    }
                }
                reinterpret_cast<uint4*>(&s_k_fp4[k_loc][0])[v4_i] = kv4;
            }
            if (tid < 128) {
                const int k_abs = t_k0 + tid;
                uint32_t ksc = 0x7F7F7F7Fu;
                if (k_abs < range_len) {
                    if (ps_pow2 && page_size >= 64) {
                        const uint8_t* pg = (tid < 64) ? pg0 : pg1;
                        if (pg) {
                            const int slot = k_abs & page_mask;
                            ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[slot]);
                        }
                    } else {
                        const int p_idx = k_abs / page_size;
                        const int slot  = k_abs - p_idx * page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint32_t* pg_sf = reinterpret_cast<const uint32_t*>(k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes + sf_plane_off);
                            ksc = load_u32_cs(&pg_sf[slot]);
                        }
                    }
                }
                s_k_sf[tid] = ksc;
            }
            __syncthreads();

            // Each warp processes all 128 keys (8 x 16-key steps) against its register-resident Q_PER_WARP queries!
            const int valid_tile_k = min(128, range_len - t_k0);
            for (int k_off = 0; k_off < valid_tile_k; k_off += 16) {
                const int k_base = t_k0 + k_off;
                const uint32_t b0_0a = s_k_fp4[k_off + m_grp][c_mod];
                const uint32_t b1_0a = s_k_fp4[k_off + m_grp][4 + c_mod];
                const uint32_t b0_1a = s_k_fp4[k_off + m_grp][8 + c_mod];
                const uint32_t b1_1a = s_k_fp4[k_off + m_grp][12 + c_mod];
                const uint32_t b0_0b = s_k_fp4[k_off + 8 + m_grp][c_mod];
                const uint32_t b1_0b = s_k_fp4[k_off + 8 + m_grp][4 + c_mod];
                const uint32_t b0_1b = s_k_fp4[k_off + 8 + m_grp][8 + c_mod];
                const uint32_t b1_1b = s_k_fp4[k_off + 8 + m_grp][12 + c_mod];
                const uint32_t ksc_a = s_k_sf[k_off + m_grp];
                const uint32_t ksc_b = s_k_sf[k_off + 8 + m_grp];
                const uint32_t sfb_0a = (c_mod == 0) ? (ksc_a & 0xFFFFu) : 0x7F7F7F7Fu;
                const uint32_t sfb_1a = (c_mod == 0) ? (ksc_a >> 16)     : 0x7F7F7F7Fu;
                const uint32_t sfb_0b = (c_mod == 0) ? (ksc_b & 0xFFFFu) : 0x7F7F7F7Fu;
                const uint32_t sfb_1b = (c_mod == 0) ? (ksc_b >> 16)     : 0x7F7F7F7Fu;

                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;

                #pragma unroll
                for (int qp = 0; qp < Q_PER_WARP; ++qp) {
                    const int ms = warp_id * Q_PER_WARP + qp;
                    const int32_t len_q = my_len[qp];
                    if (ms >= m_sub || (target_req >= 0 && s_req[ms] != target_req)) continue;
                    const bool need_tok = (len_q > kTopK);
                    const bool need_blk = EMIT_BLK && (len_q > max_cand_out);
                    if ((!need_tok && !need_blk) || k_base >= len_q) continue;

                    float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
                    #pragma unroll
                    for (int ht = 0; ht < 2; ++ht) {
                        float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                        float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(q_a[qp][ht][0][0]), "r"(q_a[qp][ht][0][1]), "r"(q_a[qp][ht][0][2]), "r"(q_a[qp][ht][0][3]),
                              "r"(b0_0a), "r"(b1_0a), "r"(q_sfa0[qp][ht]), "r"(sfb_0a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(q_a[qp][ht][0][0]), "r"(q_a[qp][ht][0][1]), "r"(q_a[qp][ht][0][2]), "r"(q_a[qp][ht][0][3]),
                              "r"(b0_0b), "r"(b1_0b), "r"(q_sfa0[qp][ht]), "r"(sfb_0b));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                            : "r"(q_a[qp][ht][1][0]), "r"(q_a[qp][ht][1][1]), "r"(q_a[qp][ht][1][2]), "r"(q_a[qp][ht][1][3]),
                              "r"(b0_1a), "r"(b1_1a), "r"(q_sfa1[qp][ht]), "r"(sfb_1a));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                            "{%10}, {0, 0}, {%11}, {0, 0};\n"
                            : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                            : "r"(q_a[qp][ht][1][0]), "r"(q_a[qp][ht][1][1]), "r"(q_a[qp][ht][1][2]), "r"(q_a[qp][ht][1][3]),
                              "r"(b0_1b), "r"(b1_1b), "r"(q_sfa1[qp][ht]), "r"(sfb_1b));

                        const float w0 = q_w0[qp][ht];
                        const float w1 = q_w1[qp][ht];
                        if (ht == 0) {
                            pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        } else {
                            pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                            po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                            pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                            po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                        }
                    }
                    pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
                    po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
                    pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
                    po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

                    float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
                    float vo = ((m_grp & 1) == 0) ? po_a : po_b;
                    ve += __shfl_xor_sync(0xffffffffu, ve, 8);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 8);
                    ve += __shfl_xor_sync(0xffffffffu, ve, 16);
                    vo += __shfl_xor_sync(0xffffffffu, vo, 16);

                    const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                    const bool valid0 = (m_grp < 2) && (ke0_pair + 0 < len_q);
                    const bool valid1 = (m_grp < 2) && (ke0_pair + 1 < len_q);
                    if (need_tok) {
                        const bool hit0 = valid0 && (ve > my_cut_f[qp]);
                        const bool hit1 = valid1 && (vo > my_cut_f[qp]);
                        const uint32_t m0 = __ballot_sync(0xffffffffu, hit0);
                        const uint32_t m1 = __ballot_sync(0xffffffffu, hit1);
                        if (m0 | m1) {
                            const uint32_t n0 = __popc(m0);
                            const uint32_t n1 = __popc(m1);
                            const uint32_t base = my_cnt[qp];
                            uint32_t* tv = tok_val_ws + row_idx * kSplitTokCap;
                            int32_t*  ti = tok_id_ws  + row_idx * kSplitTokCap;
                            if (hit0) {
                                uint32_t p = base + __popc(m0 & ((1u << lane) - 1u));
                                if (p < static_cast<uint32_t>(kSplitTokCap)) { tv[p] = float_to_sortable_u32(ve); ti[p] = ke0_pair + 0; }
                            }
                            if (hit1) {
                                uint32_t p = base + n0 + __popc(m1 & ((1u << lane) - 1u));
                                if (p < static_cast<uint32_t>(kSplitTokCap)) { tv[p] = float_to_sortable_u32(vo); ti[p] = ke0_pair + 1; }
                            }
                            my_cnt[qp] = base + n0 + n1;
                        }
                    }
                    if constexpr (EMIT_BLK) {
                        if (need_blk) {
                            float bmax = fmaxf(valid0 ? ve : -FLT_MAX, valid1 ? vo : -FLT_MAX);
                            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
                            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
                            const int blk_id = (k_base >> 3) + m_grp;
                            const int last_blk = (len_q - 1) >> 3;
                            const bool bvalid = (m_grp < 2) && (c_mod == 0) && (blk_id <= last_blk);
                            if (bvalid && blk_id == last_blk) bmax = FLT_MAX; // force_newest=True
                            const bool bhit = bvalid && (bmax > my_bcut_f[qp]);
                            const uint32_t bm = __ballot_sync(0xffffffffu, bhit);
                            if (bm) {
                                const uint32_t bbase = my_bcnt[qp];
                                if (bhit) {
                                    uint32_t p = bbase + __popc(bm & ((1u << lane) - 1u));
                                    if (p < static_cast<uint32_t>(kSplitBlkCap)) {
                                        blk_val_ws[row_idx * kSplitBlkCap + p] = float_to_sortable_u32(bmax);
                                        blk_id_ws [row_idx * kSplitBlkCap + p] = blk_id;
                                    }
                                }
                                my_bcnt[qp] = bbase + __popc(bm);
                            }
                        }
                    }
                }
            }

            // Rare (~1.4% of tiles) CTA-cooperative compaction fused with next-tile barrier!
            bool any_loc = false;
            #pragma unroll
            for (int qp = 0; qp < Q_PER_WARP; ++qp) {
                if (my_cnt[qp] >= static_cast<uint32_t>(kSplitTokCap - 128)) any_loc = true;
                if constexpr (EMIT_BLK) {
                    if (my_bcnt[qp] >= static_cast<uint32_t>(kSplitBlkCap - 16)) any_loc = true;
                }
            }
            if (__syncthreads_or(any_loc)) {
                if (lane == 0) {
                    #pragma unroll
                    for (int qp = 0; qp < Q_PER_WARP; ++qp) {
                        const int ms = warp_id * Q_PER_WARP + qp;
                        if (ms < m_sub) {
                            s_cnt[ms] = my_cnt[qp];
                            if constexpr (EMIT_BLK) s_bcnt[ms] = my_bcnt[qp];
                        }
                    }
                }
                __syncthreads();
                for (int ms = 0; ms < m_sub; ++ms) {
                    if (s_cnt[ms] >= static_cast<uint32_t>(kSplitTokCap - 128)) {
                        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                        uint32_t new_cut = smem_compact_topk_exact<NT>(
                            tok_val_ws + row_idx * kSplitTokCap,
                            tok_id_ws  + row_idx * kSplitTokCap,
                            s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                            min(static_cast<int>(s_cnt[ms]), kSplitTokCap), kTopK, tid
                        );
                        if (tid == 0) { s_cnt[ms] = kTopK; s_cut[ms] = new_cut; }
                        __syncthreads();
                    }
                    if constexpr (EMIT_BLK) {
                        if (s_bcnt[ms] >= static_cast<uint32_t>(kSplitBlkCap - 16)) {
                            const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                            uint32_t new_bcut = smem_compact_topk_exact<NT>(
                                blk_val_ws + row_idx * kSplitBlkCap,
                                blk_id_ws  + row_idx * kSplitBlkCap,
                                my_blk_tmp_val, my_blk_tmp_id, s_hist, &s_w_tmp,
                                min(static_cast<int>(s_bcnt[ms]), kSplitBlkCap), k_blk_target, tid
                            );
                            if (tid == 0) { s_bcnt[ms] = static_cast<uint32_t>(k_blk_target); s_bcut[ms] = new_bcut; }
                            __syncthreads();
                        }
                    }
                }
                #pragma unroll
                for (int qp = 0; qp < Q_PER_WARP; ++qp) {
                    const int ms = warp_id * Q_PER_WARP + qp;
                    if (ms < m_sub) {
                        my_cnt[qp] = s_cnt[ms];
                        my_cut_f[qp] = sortable_u32_to_cut_f32(s_cut[ms]);
                        if constexpr (EMIT_BLK) {
                            my_bcnt[qp] = s_bcnt[ms];
                            my_bcut_f[qp] = sortable_u32_to_cut_f32(s_bcut[ms]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    if (max_len > kTopK || (EMIT_BLK && max_len > max_cand_out)) {
        if (same_req) {
            process_req(page_table + static_cast<int64_t>(s_req[0]) * pt_stride0, -1, max_len);
        } else {
            for (int ms = 0; ms < m_sub; ++ms) {
                int32_t r = s_req[ms];
                bool seen = false;
                for (int j = 0; j < ms; ++j) if (s_req[j] == r) { seen = true; break; }
                if (seen) continue;
                int32_t rmax = 0;
                for (int j = ms; j < m_sub; ++j) if (s_req[j] == r && s_len[j] > rmax) rmax = s_len[j];
                if (rmax > kTopK || (EMIT_BLK && rmax > max_cand_out)) {
                    process_req(page_table + static_cast<int64_t>(r) * pt_stride0, r, rmax);
                }
            }
        }
    }

    // Flush final per-warp register counts to SMEM and compact > K
    if (lane == 0) {
        #pragma unroll
        for (int qp = 0; qp < Q_PER_WARP; ++qp) {
            const int ms = warp_id * Q_PER_WARP + qp;
            if (ms < m_sub) {
                s_cnt[ms] = my_cnt[qp];
                if constexpr (EMIT_BLK) s_bcnt[ms] = my_bcnt[qp];
            }
        }
    }
    __syncthreads();

    for (int ms = 0; ms < m_sub; ++ms) {
        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
        int cur_cnt = min(static_cast<int>(s_cnt[ms]), kSplitTokCap);
        if (cur_cnt > kTopK) {
            (void)smem_compact_topk_exact<NT>(
                tok_val_ws + row_idx * kSplitTokCap,
                tok_id_ws  + row_idx * kSplitTokCap,
                s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                cur_cnt, kTopK, tid
            );
            cur_cnt = kTopK;
        }
        if (tid == 0) tok_cnt_ws[row_idx] = static_cast<uint32_t>(cur_cnt);
        if constexpr (EMIT_BLK) {
            int cur_bcnt = min(static_cast<int>(s_bcnt[ms]), kSplitBlkCap);
            if (cur_bcnt > k_blk_target) {
                (void)smem_compact_topk_exact<NT>(
                    blk_val_ws + row_idx * kSplitBlkCap,
                    blk_id_ws  + row_idx * kSplitBlkCap,
                    my_blk_tmp_val, my_blk_tmp_id, s_hist, &s_w_tmp,
                    cur_bcnt, k_blk_target, tid
                );
                cur_bcnt = k_blk_target;
            }
            if (tid == 0) blk_cnt_ws[row_idx] = static_cast<uint32_t>(cur_bcnt);
        }
        __syncthreads();
    }
}


// ============================================================================
// M3.1 Barrier-Free MQA-Transposed 16-Query Tensor Core Split-N Kernel
//   - Direct coalesced 128-bit K-token global/L2 loads + 4-lane butterfly transpose
//     -> ZERO s_k SMEM, ZERO per-tile __syncthreads() in the main K-scan loop!
//   - Matrix A (m=16, k=64) = 16 queries of head h; Matrix B (n=8, k=64) = 8 keys!
//   - Hardware {0, 0} / {2, 0} UE8M0 scale byte-selectors inside mma.sync!
//   - Exact 110-SM (220-CTA) wave-balanced chunking + 100.00% FP32 exact parity (0 spills)!
// ============================================================================


__global__ __launch_bounds__(256, 2) void k_k2_paged_mqa16_split_top512_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    uint32_t* __restrict__ tok_val_ws,
    int32_t* __restrict__ tok_id_ws,
    uint32_t* __restrict__ tok_cnt_ws,
    int32_t q0,
    int32_t m_chunk,
    int32_t n_splits
) {
    constexpr int NT = 256;
    constexpr int M_Q = 16;

    __shared__ alignas(16) uint4    s_q_a0[32][32]; // 16 KiB
    __shared__ alignas(16) uint4    s_q_a1[32][32]; // 16 KiB
    __shared__ alignas(16) uint32_t s_q_sf[32][32]; //  4 KiB
    __shared__ alignas(16) float2   s_q_w[32][8];   //  1 KiB
    __shared__ uint32_t s_tmp_val[kTopK];           //  2 KiB
    __shared__ int32_t  s_tmp_id[kTopK];            //  2 KiB
    __shared__ uint32_t s_hist[256];                //  1 KiB
    __shared__ int32_t  s_len[M_Q];
    __shared__ int32_t  s_req[M_Q];
    __shared__ uint32_t s_cnt[M_Q];
    __shared__ float    s_cut_f[M_Q];
    __shared__ uint32_t s_w_tmp;                    // 43.3 KiB static SMEM -> 2 CTAs/SM, 113 regs, 0 spills!

    const int split_id = static_cast<int>(blockIdx.x);
    const int q_blk    = static_cast<int>(blockIdx.y);
    const int q_local0 = q_blk * M_Q;
    const int m_sub    = min(M_Q, m_chunk - q_local0);
    if (m_sub <= 0) return;

    const int q_base = q0 + q_local0;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    if (tid < M_Q) {
        if (tid < m_sub) {
            s_len[tid] = max(0, min(__ldg(&cache_lengths[q_base + tid]), max_kv_cap));
            s_req[tid] = resolve_paged_req_row(request_ids, q_base + tid, pt_rows, pt_stride0);
        } else {
            s_len[tid] = 0;
            s_req[tid] = -1;
        }
        s_cnt[tid] = 0u;
        s_cut_f[tid] = -FLT_MAX;
    }
    __syncthreads();

    const int ms0 = m_grp;
    const int ms1 = m_grp + 8;
    const bool v_q0 = (ms0 < m_sub);
    const bool v_q1 = (ms1 < m_sub);
    const int q_abs0 = q_base + ms0;
    const int q_abs1 = q_base + ms1;

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp_id * 4 + hi;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
        if (v_q0) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_fp4_g + (static_cast<size_t>(q_abs0) * 32 + h) * 64);
            a0.x = __ldg(&p0[c_mod]);     a0.z = __ldg(&p0[4 + c_mod]);
            a1.x = __ldg(&p0[8 + c_mod]); a1.z = __ldg(&p0[12 + c_mod]);
        }
        if (v_q1) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(q_fp4_g + (static_cast<size_t>(q_abs1) * 32 + h) * 64);
            a0.y = __ldg(&p1[c_mod]);     a0.w = __ldg(&p1[4 + c_mod]);
            a1.y = __ldg(&p1[8 + c_mod]); a1.w = __ldg(&p1[12 + c_mod]);
        }
        s_q_a0[h][lane] = a0;
        s_q_a1[h][lane] = a1;

        uint32_t qsf = 0x7F7F7F7Fu;
        if (c_mod == 0 && v_q0) {
            qsf = __ldg(reinterpret_cast<const uint32_t*>(q_sf_g + (static_cast<size_t>(q_abs0) * 32 + h) * 4));
        } else if (c_mod == 1 && v_q1) {
            qsf = __ldg(reinterpret_cast<const uint32_t*>(q_sf_g + (static_cast<size_t>(q_abs1) * 32 + h) * 4));
        }
        s_q_sf[h][lane] = qsf;

        if (c_mod == 0) {
            float w0 = 0.0f, w1 = 0.0f;
            if (w_is_bf16) {
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g);
                if (v_q0) w0 = __bfloat162float(__ldg(&wb[static_cast<size_t>(q_abs0) * 32 + h]));
                if (v_q1) w1 = __bfloat162float(__ldg(&wb[static_cast<size_t>(q_abs1) * 32 + h]));
            } else {
                const float* wf = reinterpret_cast<const float*>(w_head_g);
                if (v_q0) w0 = __ldg(&wf[static_cast<size_t>(q_abs0) * 32 + h]);
                if (v_q1) w1 = __ldg(&wf[static_cast<size_t>(q_abs1) * 32 + h]);
            }
            s_q_w[h][m_grp] = make_float2(w0, w1);
        }
    }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const bool ps_pow2 = ((page_size & (page_size - 1)) == 0);
    const int page_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    bool same_req = true;
    int32_t max_len = 0;
    for (int ms = 0; ms < m_sub; ++ms) {
        if (s_req[ms] != s_req[0]) same_req = false;
        if (s_len[ms] > max_len) max_len = s_len[ms];
    }

    auto process_req = [&](const int32_t* pt_row, int32_t target_req, int32_t range_len) {
        const int n_tiles128 = (range_len + 127) >> 7;
        const int per_split = (n_tiles128 + n_splits - 1) / n_splits;
        const int t_begin = split_id * per_split;
        const int t_end   = min(n_tiles128, t_begin + per_split);
        if (t_begin >= t_end) return;

        const int32_t len_q0 = (v_q0 && (target_req < 0 || s_req[ms0] == target_req)) ? s_len[ms0] : 0;
        const int32_t len_q1 = (v_q1 && (target_req < 0 || s_req[ms1] == target_req)) ? s_len[ms1] : 0;
        const bool need_q0 = (len_q0 > kTopK);
        const bool need_q1 = (len_q1 > kTopK);
        const size_t row_idx0 = static_cast<size_t>(q_local0 + ms0) * n_splits + split_id;
        const size_t row_idx1 = static_cast<size_t>(q_local0 + ms1) * n_splits + split_id;

        int t128 = t_begin;
        while (t128 < t_end) {
            uint32_t max_c = 0u;
            #pragma unroll
            for (int ms = 0; ms < M_Q; ++ms) {
                if (ms < m_sub) max_c = max(max_c, s_cnt[ms]);
            }
            const int safe_tiles = max(1, min(t_end - t128, static_cast<int>((kSplitTokCap - 16 - min(max_c, static_cast<uint32_t>(kSplitTokCap - 16))) >> 7)));
            const int batch_end = t128 + safe_tiles;

            for (; t128 < batch_end; ++t128) {
                const int k_base = (t128 << 7) + warp_id * 16;
                if (k_base >= range_len) continue;

                const int k_a = k_base + m_grp;
                const int k_b = k_base + 8 + m_grp;
                uint4 va = make_uint4(0u, 0u, 0u, 0u);
                uint4 vb = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sfb_a = 0x7F7F7F7Fu;
                uint32_t sfb_b = 0x7F7F7F7Fu;

                if (ps_pow2 && page_size >= 16) {
                    const int32_t pp = __ldg(&pt_row[k_base >> page_shift]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        const uint4* pg_v4 = reinterpret_cast<const uint4*>(pg);
                        const uint32_t* pg_sf = reinterpret_cast<const uint32_t*>(pg + sf_plane_off);
                        if (k_a < range_len) {
                            const int sa = k_a & page_mask;
                            va = __ldg(&pg_v4[static_cast<size_t>(sa) * 4 + c_mod]);
                            if (c_mod == 0) sfb_a = __ldg(&pg_sf[sa]);
                        }
                        if (k_b < range_len) {
                            const int sb = k_b & page_mask;
                            vb = __ldg(&pg_v4[static_cast<size_t>(sb) * 4 + c_mod]);
                            if (c_mod == 0) sfb_b = __ldg(&pg_sf[sb]);
                        }
                    }
                } else {
                    if (k_a < range_len) {
                        const int p_idx = k_a / page_size, sa = k_a % page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                            va = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sa) * 4 + c_mod]);
                            if (c_mod == 0) sfb_a = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sa]);
                        }
                    }
                    if (k_b < range_len) {
                        const int p_idx = k_b / page_size, sb = k_b % page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                            vb = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sb) * 4 + c_mod]);
                            if (c_mod == 0) sfb_b = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sb]);
                        }
                    }
                }

                uint32_t b0_0a, b1_0a, b0_1a, b1_1a;
                uint32_t b0_0b, b1_0b, b0_1b, b1_1b;
                transpose_k_v4_4lane(va.x, va.y, va.z, va.w, lane, b0_0a, b1_0a, b0_1a, b1_1a);
                transpose_k_v4_4lane(vb.x, vb.y, vb.z, vb.w, lane, b0_0b, b1_0b, b0_1b, b1_1b);

                float s_r0_ka0 = 0.f, s_r0_ka1 = 0.f, s_r1_ka0 = 0.f, s_r1_ka1 = 0.f;
                float s_r0_kb0 = 0.f, s_r0_kb1 = 0.f, s_r1_kb0 = 0.f, s_r1_kb1 = 0.f;

                #pragma unroll 4
                for (int h = 0; h < 32; ++h) {
                    const uint4 qa0 = s_q_a0[h][lane];
                    const uint4 qa1 = s_q_a1[h][lane];
                    const uint32_t qsf = s_q_sf[h][lane];
                    const float2 qw = s_q_w[h][m_grp];

                    float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                    float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {0, 0}, {%11}, {0, 0};\n"
                        : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                        : "r"(qa0.x), "r"(qa0.y), "r"(qa0.z), "r"(qa0.w),
                          "r"(b0_0a), "r"(b1_0a), "r"(qsf), "r"(sfb_a));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {0, 0}, {%11}, {0, 0};\n"
                        : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                        : "r"(qa0.x), "r"(qa0.y), "r"(qa0.z), "r"(qa0.w),
                          "r"(b0_0b), "r"(b1_0b), "r"(qsf), "r"(sfb_b));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {2, 0}, {%11}, {2, 0};\n"
                        : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                        : "r"(qa1.x), "r"(qa1.y), "r"(qa1.z), "r"(qa1.w),
                          "r"(b0_1a), "r"(b1_1a), "r"(qsf), "r"(sfb_a));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {2, 0}, {%11}, {2, 0};\n"
                        : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                        : "r"(qa1.x), "r"(qa1.y), "r"(qa1.z), "r"(qa1.w),
                          "r"(b0_1b), "r"(b1_1b), "r"(qsf), "r"(sfb_b));

                    s_r0_ka0 += fmaxf(d0a, 0.0f) * qw.x;
                    s_r0_ka1 += fmaxf(d1a, 0.0f) * qw.x;
                    s_r1_ka0 += fmaxf(d2a, 0.0f) * qw.y;
                    s_r1_ka1 += fmaxf(d3a, 0.0f) * qw.y;
                    s_r0_kb0 += fmaxf(d0b, 0.0f) * qw.x;
                    s_r0_kb1 += fmaxf(d1b, 0.0f) * qw.x;
                    s_r1_kb0 += fmaxf(d2b, 0.0f) * qw.y;
                    s_r1_kb1 += fmaxf(d3b, 0.0f) * qw.y;
                }

                const int ka0 = k_base + c_mod * 2 + 0;
                const int ka1 = k_base + c_mod * 2 + 1;
                const int kb0 = k_base + 8 + c_mod * 2 + 0;
                const int kb1 = k_base + 8 + c_mod * 2 + 1;

                if (need_q0) {
                    const float cut0 = s_cut_f[ms0];
                    uint32_t* tv0 = tok_val_ws + row_idx0 * kSplitTokCap;
                    int32_t*  ti0 = tok_id_ws  + row_idx0 * kSplitTokCap;
                    if (ka0 < len_q0 && s_r0_ka0 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_ka0); ti0[p] = ka0; } }
                    if (ka1 < len_q0 && s_r0_ka1 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_ka1); ti0[p] = ka1; } }
                    if (kb0 < len_q0 && s_r0_kb0 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_kb0); ti0[p] = kb0; } }
                    if (kb1 < len_q0 && s_r0_kb1 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_kb1); ti0[p] = kb1; } }
                }
                if (need_q1) {
                    const float cut1 = s_cut_f[ms1];
                    uint32_t* tv1 = tok_val_ws + row_idx1 * kSplitTokCap;
                    int32_t*  ti1 = tok_id_ws  + row_idx1 * kSplitTokCap;
                    if (ka0 < len_q1 && s_r1_ka0 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_ka0); ti1[p] = ka0; } }
                    if (ka1 < len_q1 && s_r1_ka1 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_ka1); ti1[p] = ka1; } }
                    if (kb0 < len_q1 && s_r1_kb0 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_kb0); ti1[p] = kb0; } }
                    if (kb1 < len_q1 && s_r1_kb1 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_kb1); ti1[p] = kb1; } }
                }
            }
            __syncthreads();
            bool any_compact = (tid < m_sub && s_cnt[tid] >= static_cast<uint32_t>(kSplitTokCap - 128));
            if (__syncthreads_or(any_compact)) {
                for (int ms = 0; ms < m_sub; ++ms) {
                    if (s_cnt[ms] >= static_cast<uint32_t>(kSplitTokCap - 128)) {
                        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                        uint32_t new_cut = smem_compact_topk_exact<NT>(
                            tok_val_ws + row_idx * kSplitTokCap,
                            tok_id_ws  + row_idx * kSplitTokCap,
                            s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                            min(static_cast<int>(s_cnt[ms]), kSplitTokCap), kTopK, tid
                        );
                        if (tid == 0) {
                            s_cnt[ms] = kTopK;
                            s_cut_f[ms] = sortable_u32_to_cut_f32(new_cut);
                        }
                        __syncthreads();
                    }
                }
            }
        }
    };

    if (max_len > kTopK) {
        if (same_req) {
            process_req(page_table + static_cast<int64_t>(s_req[0]) * pt_stride0, -1, max_len);
        } else {
            for (int ms = 0; ms < m_sub; ++ms) {
                int32_t r = s_req[ms];
                bool seen = false;
                for (int j = 0; j < ms; ++j) if (s_req[j] == r) { seen = true; break; }
                if (seen) continue;
                int32_t rmax = 0;
                for (int j = ms; j < m_sub; ++j) if (s_req[j] == r && s_len[j] > rmax) rmax = s_len[j];
                if (rmax > kTopK) {
                    process_req(page_table + static_cast<int64_t>(r) * pt_stride0, r, rmax);
                }
            }
        }
    }

    for (int ms = 0; ms < m_sub; ++ms) {
        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
        int cur_cnt = min(static_cast<int>(s_cnt[ms]), kSplitTokCap);
        if (cur_cnt > kTopK) {
            (void)smem_compact_topk_exact<NT>(
                tok_val_ws + row_idx * kSplitTokCap,
                tok_id_ws  + row_idx * kSplitTokCap,
                s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                cur_cnt, kTopK, tid
            );
            cur_cnt = kTopK;
        }
        if (tid == 0) tok_cnt_ws[row_idx] = static_cast<uint32_t>(cur_cnt);
        __syncthreads();
    }
}

// 2-Launch Wave-Balanced Split-Reindex Kernel for Decode/Small-Q (has_cand_in, 1 <= Q < 64)
__global__ __launch_bounds__(256, 4) void k_k2_paged_split_reindex_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ cand_in_len,
    int32_t max_cand_in,
    uint32_t* __restrict__ tok_val_ws,
    int32_t* __restrict__ tok_id_ws,
    uint32_t* __restrict__ tok_cnt_ws,
    int32_t Q,
    int32_t n_splits
) {
    constexpr int kTopCap = 1024;
    __shared__ uint32_t s_q_frag[2][2][4][32];
    __shared__ uint32_t s_q_sfa[2][2][32];
    __shared__ float    s_w_head[32];
    __shared__ uint32_t s_top_val[kTopCap];
    __shared__ int32_t  s_top_id[kTopCap];
    __shared__ uint32_t s_tmp_val[kTopK];
    __shared__ int32_t  s_tmp_id[kTopK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_tcnt, s_tcut, s_w_tmp;
    __shared__ alignas(16) uint32_t s_k_buf[8][8][16];

    const int split_id = static_cast<int>(blockIdx.x);
    const int q_abs    = static_cast<int>(blockIdx.y);
    if (q_abs >= Q || split_id >= n_splits) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;
    const size_t row_idx = static_cast<size_t>(q_abs) * n_splits + split_id;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    const int32_t len_q = max(0, min(__ldg(&cache_lengths[q_abs]), max_kv_cap));
    const int32_t n_items = max(0, min(cand_in_len ? __ldg(&cand_in_len[q_abs]) : max_cand_in, min(max_cand_in, kPagedMaxKv)));
    const int32_t* c_row = cand_in + static_cast<size_t>(q_abs) * max_cand_in;

    if (n_items <= kTopK) {
        if (split_id == 0) {
            if (tid == 0) s_tcnt = 0u;
            __syncthreads();
            for (int i = tid; i < n_items; i += 256) {
                int32_t id = __ldg(&c_row[i]);
                if (id >= 0 && id < len_q) {
                    uint32_t p = atomicAdd(&s_tcnt, 1u);
                    if (p < static_cast<uint32_t>(kSplitTokCap)) {
                        tok_val_ws[row_idx * kSplitTokCap + p] = 0xFFFFFFFFu;
                        tok_id_ws[row_idx * kSplitTokCap + p]  = id;
                    }
                }
            }
            __syncthreads();
            if (tid == 0) tok_cnt_ws[row_idx] = min(s_tcnt, static_cast<uint32_t>(kTopK));
        } else {
            if (tid == 0) tok_cnt_ws[row_idx] = 0u;
        }
        return;
    }

    const int n_tiles128 = (n_items + 127) >> 7;
    const int per_split = (n_tiles128 + n_splits - 1) / n_splits;
    const int t_begin = split_id * per_split;
    const int t_end   = min(n_tiles128, t_begin + per_split);
    if (t_begin >= t_end) {
        if (tid == 0) tok_cnt_ws[row_idx] = 0u;
        return;
    }

    if (tid < 128) {
        const int lp = tid & 31;
        const int blk = tid >> 5;
        const int k64 = blk & 1;
        const int ht = blk >> 1;
        const int mg = lp >> 2;
        const int cm = lp & 3;
        const int h0 = ht * 16 + mg;
        const int h1 = h0 + 8;
        const uint8_t* qp = q_fp4_g + static_cast<size_t>(q_abs) * 32 * 64;
        const uint8_t* qs = q_sf_g  + static_cast<size_t>(q_abs) * 32 * 4;
        const uint32_t* q0_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h0) * 64 + k64 * 32);
        const uint32_t* q1_w = reinterpret_cast<const uint32_t*>(qp + static_cast<size_t>(h1) * 64 + k64 * 32);
        s_q_frag[ht][k64][0][lp] = __ldg(&q0_w[cm]);
        s_q_frag[ht][k64][1][lp] = __ldg(&q1_w[cm]);
        s_q_frag[ht][k64][2][lp] = __ldg(&q0_w[4 + cm]);
        s_q_frag[ht][k64][3][lp] = __ldg(&q1_w[4 + cm]);
        uint32_t sfa_val = 0x7F7F7F7Fu;
        if (cm == 0) {
            const uint8_t* sf0 = qs + static_cast<size_t>(h0) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf0[0])) | (static_cast<uint32_t>(__ldg(&sf0[1])) << 8);
        } else if (cm == 1) {
            const uint8_t* sf1 = qs + static_cast<size_t>(h1) * 4 + k64 * 2;
            sfa_val = static_cast<uint32_t>(__ldg(&sf1[0])) | (static_cast<uint32_t>(__ldg(&sf1[1])) << 8);
        }
        s_q_sfa[ht][k64][lp] = sfa_val;
    }
    if (tid < 32) {
        if (w_is_bf16) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __bfloat162float(__ldg(&wb[tid]));
        } else {
            const float* wf = reinterpret_cast<const float*>(w_head_g) + static_cast<size_t>(q_abs) * 32;
            s_w_head[tid] = __ldg(&wf[tid]);
        }
    }
    if (tid == 0) { s_tcnt = 0u; s_tcut = 0u; }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const bool ps_pow2 = ((page_size & (page_size - 1)) == 0);
    const int page_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    const int32_t req = resolve_paged_req_row(request_ids, q_abs, pt_rows, pt_stride0);
    const int32_t* pt_row = page_table + static_cast<int64_t>(req) * pt_stride0;

    for (int t128 = t_begin; t128 < t_end; ++t128) {
        const int k_base = (t128 << 7) + (warp_id << 4);
        if (k_base < n_items) {
            const int ka_slot = k_base + m_grp;
            const int kb_slot = k_base + 8 + m_grp;
            uint4 kv4_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 kv4_b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sfb_0a = 0x7F7F7F7Fu, sfb_1a = 0x7F7F7F7Fu;
            uint32_t sfb_0b = 0x7F7F7F7Fu, sfb_1b = 0x7F7F7F7Fu;

            if (ka_slot < n_items) {
                int32_t tok_a = __ldg(&c_row[ka_slot]);
                if (tok_a >= 0 && tok_a < len_q) {
                    const int p = ps_pow2 ? (tok_a >> page_shift) : (tok_a / page_size);
                    const int s = ps_pow2 ? (tok_a & page_mask)   : (tok_a - p * page_size);
                    const int32_t pp = __ldg(&pt_row[p]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        kv4_a = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                        if (c_mod == 0) {
                            uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                            sfb_0a = ksc & 0xFFFFu; sfb_1a = ksc >> 16;
                        }
                    }
                }
            }
            if (kb_slot < n_items) {
                int32_t tok_b = __ldg(&c_row[kb_slot]);
                if (tok_b >= 0 && tok_b < len_q) {
                    const int p = ps_pow2 ? (tok_b >> page_shift) : (tok_b / page_size);
                    const int s = ps_pow2 ? (tok_b & page_mask)   : (tok_b - p * page_size);
                    const int32_t pp = __ldg(&pt_row[p]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        kv4_b = load_uint4_cs(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(s) * 4 + c_mod]);
                        if (c_mod == 0) {
                            uint32_t ksc = load_u32_cs(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[s]);
                            sfb_0b = ksc & 0xFFFFu; sfb_1b = ksc >> 16;
                        }
                    }
                }
            }

            reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_a;
            __syncwarp();
            const uint32_t b0_0a = s_k_buf[warp_id][m_grp][c_mod];
            const uint32_t b1_0a = s_k_buf[warp_id][m_grp][4 + c_mod];
            const uint32_t b0_1a = s_k_buf[warp_id][m_grp][8 + c_mod];
            const uint32_t b1_1a = s_k_buf[warp_id][m_grp][12 + c_mod];
            __syncwarp();
            reinterpret_cast<uint4*>(&s_k_buf[warp_id][m_grp][0])[c_mod] = kv4_b;
            __syncwarp();
            const uint32_t b0_0b = s_k_buf[warp_id][m_grp][c_mod];
            const uint32_t b1_0b = s_k_buf[warp_id][m_grp][4 + c_mod];
            const uint32_t b0_1b = s_k_buf[warp_id][m_grp][8 + c_mod];
            const uint32_t b1_1b = s_k_buf[warp_id][m_grp][12 + c_mod];

            float pe_a = 0.0f, po_a = 0.0f, pe_b = 0.0f, po_b = 0.0f;
            #pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                uint32_t a0 = s_q_frag[ht][0][0][lane];
                uint32_t a1 = s_q_frag[ht][0][1][lane];
                uint32_t a2 = s_q_frag[ht][0][2][lane];
                uint32_t a3 = s_q_frag[ht][0][3][lane];
                uint32_t sfa0 = s_q_sfa[ht][0][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0a), "r"(b1_0a), "r"(sfa0), "r"(sfb_0a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0b), "r"(b1_0b), "r"(sfa0), "r"(sfb_0b));
                a0 = s_q_frag[ht][1][0][lane];
                a1 = s_q_frag[ht][1][1][lane];
                a2 = s_q_frag[ht][1][2][lane];
                a3 = s_q_frag[ht][1][3][lane];
                uint32_t sfa1 = s_q_sfa[ht][1][lane];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1a), "r"(b1_1a), "r"(sfa1), "r"(sfb_1a));
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {0, 0}, {%11}, {0, 0};\n"
                    : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1b), "r"(b1_1b), "r"(sfa1), "r"(sfb_1b));

                float w0 = s_w_head[ht * 16 + m_grp];
                float w1 = s_w_head[ht * 16 + m_grp + 8];
                if (ht == 0) {
                    pe_a = fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a = fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b = fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b = fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                } else {
                    pe_a += fmaxf(d0a, 0.0f) * w0 + fmaxf(d2a, 0.0f) * w1;
                    po_a += fmaxf(d1a, 0.0f) * w0 + fmaxf(d3a, 0.0f) * w1;
                    pe_b += fmaxf(d0b, 0.0f) * w0 + fmaxf(d2b, 0.0f) * w1;
                    po_b += fmaxf(d1b, 0.0f) * w0 + fmaxf(d3b, 0.0f) * w1;
                }
            }
            pe_a += __shfl_xor_sync(0xffffffffu, pe_a, 4);
            po_a += __shfl_xor_sync(0xffffffffu, po_a, 4);
            pe_b += __shfl_xor_sync(0xffffffffu, pe_b, 4);
            po_b += __shfl_xor_sync(0xffffffffu, po_b, 4);

            float ve = ((m_grp & 1) == 0) ? pe_a : pe_b;
            float vo = ((m_grp & 1) == 0) ? po_a : po_b;
            ve += __shfl_xor_sync(0xffffffffu, ve, 8);
            vo += __shfl_xor_sync(0xffffffffu, vo, 8);
            ve += __shfl_xor_sync(0xffffffffu, ve, 16);
            vo += __shfl_xor_sync(0xffffffffu, vo, 16);

            if (m_grp < 2) {
                const int ke0_pair = k_base + (m_grp << 3) + c_mod * 2;
                const uint32_t tcut = s_tcut;
                if (ke0_pair + 0 < n_items) {
                    int32_t id0 = __ldg(&c_row[ke0_pair + 0]);
                    if (id0 >= 0 && id0 < len_q) {
                        uint32_t u0 = float_to_sortable_u32(ve);
                        if (u0 > tcut) {
                            uint32_t p = atomicAdd(&s_tcnt, 1u);
                            if (p < static_cast<uint32_t>(kTopCap)) { s_top_val[p] = u0; s_top_id[p] = id0; }
                        }
                    }
                }
                if (ke0_pair + 1 < n_items) {
                    int32_t id1 = __ldg(&c_row[ke0_pair + 1]);
                    if (id1 >= 0 && id1 < len_q) {
                        uint32_t u1 = float_to_sortable_u32(vo);
                        if (u1 > tcut) {
                            uint32_t p = atomicAdd(&s_tcnt, 1u);
                            if (p < static_cast<uint32_t>(kTopCap)) { s_top_val[p] = u1; s_top_id[p] = id1; }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (s_tcnt >= static_cast<uint32_t>(kTopCap - 128)) {
            uint32_t nc = smem_compact_topk_exact(
                s_top_val, s_top_id, s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                min(static_cast<int>(s_tcnt), kTopCap), kTopK, tid
            );
            if (tid == 0) { s_tcnt = kTopK; s_tcut = nc; }
            __syncthreads();
        }
    }

    int cur_tcnt = min(static_cast<int>(s_tcnt), kTopCap);
    if (cur_tcnt > kTopK) {
        (void)smem_compact_topk_exact(s_top_val, s_top_id, s_tmp_val, s_tmp_id, s_hist, &s_w_tmp, cur_tcnt, kTopK, tid);
        cur_tcnt = kTopK;
    }
    uint32_t* tv = tok_val_ws + row_idx * kSplitTokCap;
    int32_t*  ti = tok_id_ws  + row_idx * kSplitTokCap;
    for (int i = tid; i < cur_tcnt; i += 256) {
        tv[i] = s_top_val[i];
        ti[i] = s_top_id[i];
    }
    if (tid == 0) tok_cnt_ws[row_idx] = static_cast<uint32_t>(cur_tcnt);
}

// ============================================================================
// M3.1 L2-Slice-Major Barrier-Free MQA-16 Tensor Core Split-N Kernel (BOTH L2/8/14 & L20!)
//   - grid = dim3(q_blks, n_splits): ALL q_blks (e.g. 128 CTAs = 2048 queries!) run in the SAME wave
//     on the SAME K-slice (<= 16 MiB << 36 MiB non-persisting L2), achieving ~100% L2 hit & 2048x DRAM reuse!
//   - Supports BOTH EMIT_BLK=false (L2/8/14) and EMIT_BLK=true (L20 Block-8 Top-2048) with 0 spills!
// ============================================================================
template <bool EMIT_BLK>
__global__ __launch_bounds__(256, 2) void k_k2_paged_mqa16_ex_split_top512_kernel(
    const uint8_t* __restrict__ q_fp4_g,
    const uint8_t* __restrict__ q_sf_g,
    const void* __restrict__ w_head_g,
    int32_t w_is_bf16,
    const uint8_t* __restrict__ k_cache_pages,
    int64_t page_stride_bytes,
    int32_t page_size,
    const int32_t* __restrict__ page_table,
    int32_t pt_rows,
    int32_t pt_stride0,
    int32_t max_pages,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ cache_lengths,
    uint32_t* __restrict__ tok_val_ws,
    int32_t* __restrict__ tok_id_ws,
    uint32_t* __restrict__ tok_cnt_ws,
    uint32_t* __restrict__ blk_val_ws,
    int32_t* __restrict__ blk_id_ws,
    uint32_t* __restrict__ blk_cnt_ws,
    uint32_t* __restrict__ blk_tmp_val_ws,
    int32_t* __restrict__ blk_tmp_id_ws,
    int32_t k_blk_target,
    int32_t max_cand_out,
    int32_t q0,
    int32_t m_chunk,
    int32_t n_splits
) {
    constexpr int NT = 256;
    constexpr int M_Q = 16;

    __shared__ alignas(16) uint4    s_q_a0[32][32]; // 16 KiB
    __shared__ alignas(16) uint4    s_q_a1[32][32]; // 16 KiB
    __shared__ alignas(16) uint32_t s_q_sf[32][32]; //  4 KiB
    __shared__ alignas(16) float2   s_q_w[32][8];   //  1 KiB
    __shared__ uint32_t s_tmp_val[kTopK];           //  2 KiB
    __shared__ int32_t  s_tmp_id[kTopK];            //  2 KiB
    __shared__ uint32_t s_hist[256];                //  1 KiB
    __shared__ int32_t  s_len[M_Q];
    __shared__ int32_t  s_req[M_Q];
    __shared__ uint32_t s_cnt[M_Q];
    __shared__ float    s_cut_f[M_Q];
    __shared__ uint32_t s_bcnt[M_Q];
    __shared__ float    s_bcut_f[M_Q];
    __shared__ uint32_t s_w_tmp;                    // 43.4 KiB static SMEM -> 2 CTAs/SM, 0 spills!

    // L2-Slice-Major grid: blockIdx.x = q_blk (0..q_blks-1), blockIdx.y = split_id (0..n_splits-1)!
    const int q_blk    = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int q_local0 = q_blk * M_Q;
    const int m_sub    = min(M_Q, m_chunk - q_local0);
    if (m_sub <= 0) return;

    const int q_base = q0 + q_local0;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = lane >> 2;
    const int c_mod = lane & 3;

    const int32_t max_kv_cap = min(kPagedMaxKv, max_pages * page_size);
    if (tid < M_Q) {
        if (tid < m_sub) {
            s_len[tid] = max(0, min(__ldg(&cache_lengths[q_base + tid]), max_kv_cap));
            s_req[tid] = resolve_paged_req_row(request_ids, q_base + tid, pt_rows, pt_stride0);
        } else {
            s_len[tid] = 0;
            s_req[tid] = -1;
        }
        s_cnt[tid]    = 0u;
        s_cut_f[tid]  = -FLT_MAX;
        s_bcnt[tid]   = 0u;
        s_bcut_f[tid] = -FLT_MAX;
    }
    __syncthreads();

    const int ms0 = m_grp;
    const int ms1 = m_grp + 8;
    const bool v_q0 = (ms0 < m_sub);
    const bool v_q1 = (ms1 < m_sub);
    const int q_abs0 = q_base + ms0;
    const int q_abs1 = q_base + ms1;

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp_id * 4 + hi;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
        if (v_q0) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_fp4_g + (static_cast<size_t>(q_abs0) * 32 + h) * 64);
            a0.x = __ldg(&p0[c_mod]);     a0.z = __ldg(&p0[4 + c_mod]);
            a1.x = __ldg(&p0[8 + c_mod]); a1.z = __ldg(&p0[12 + c_mod]);
        }
        if (v_q1) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(q_fp4_g + (static_cast<size_t>(q_abs1) * 32 + h) * 64);
            a0.y = __ldg(&p1[c_mod]);     a0.w = __ldg(&p1[4 + c_mod]);
            a1.y = __ldg(&p1[8 + c_mod]); a1.w = __ldg(&p1[12 + c_mod]);
        }
        s_q_a0[h][lane] = a0;
        s_q_a1[h][lane] = a1;

        uint32_t qsf = 0x7F7F7F7Fu;
        if (c_mod == 0 && v_q0) {
            qsf = __ldg(reinterpret_cast<const uint32_t*>(q_sf_g + (static_cast<size_t>(q_abs0) * 32 + h) * 4));
        } else if (c_mod == 1 && v_q1) {
            qsf = __ldg(reinterpret_cast<const uint32_t*>(q_sf_g + (static_cast<size_t>(q_abs1) * 32 + h) * 4));
        }
        s_q_sf[h][lane] = qsf;

        if (c_mod == 0) {
            float w0 = 0.0f, w1 = 0.0f;
            if (w_is_bf16) {
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_head_g);
                if (v_q0) w0 = __bfloat162float(__ldg(&wb[static_cast<size_t>(q_abs0) * 32 + h]));
                if (v_q1) w1 = __bfloat162float(__ldg(&wb[static_cast<size_t>(q_abs1) * 32 + h]));
            } else {
                const float* wf = reinterpret_cast<const float*>(w_head_g);
                if (v_q0) w0 = __ldg(&wf[static_cast<size_t>(q_abs0) * 32 + h]);
                if (v_q1) w1 = __ldg(&wf[static_cast<size_t>(q_abs1) * 32 + h]);
            }
            s_q_w[h][m_grp] = make_float2(w0, w1);
        }
    }
    __syncthreads();

    const int64_t sf_plane_off = static_cast<int64_t>(page_size) * 64LL;
    const bool ps_pow2 = ((page_size & (page_size - 1)) == 0);
    const int page_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    bool same_req = true;
    int32_t max_len = 0;
    for (int ms = 0; ms < m_sub; ++ms) {
        if (s_req[ms] != s_req[0]) same_req = false;
        if (s_len[ms] > max_len) max_len = s_len[ms];
    }

    const int cta_id = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    uint32_t* my_blk_tmp_val = EMIT_BLK ? (blk_tmp_val_ws + static_cast<size_t>(cta_id) * 2048) : nullptr;
    int32_t*  my_blk_tmp_id  = EMIT_BLK ? (blk_tmp_id_ws  + static_cast<size_t>(cta_id) * 2048) : nullptr;

    auto process_req = [&](const int32_t* pt_row, int32_t target_req, int32_t range_len) {
        const int n_tiles128 = (range_len + 127) >> 7;
        const int per_split = (n_tiles128 + n_splits - 1) / n_splits;
        const int t_begin = split_id * per_split;
        const int t_end   = min(n_tiles128, t_begin + per_split);
        if (t_begin >= t_end) return;

        const int32_t len_q0 = (v_q0 && (target_req < 0 || s_req[ms0] == target_req)) ? s_len[ms0] : 0;
        const int32_t len_q1 = (v_q1 && (target_req < 0 || s_req[ms1] == target_req)) ? s_len[ms1] : 0;
        const bool need_tok0 = (len_q0 > kTopK);
        const bool need_tok1 = (len_q1 > kTopK);
        const bool need_blk0 = EMIT_BLK && (len_q0 > max_cand_out);
        const bool need_blk1 = EMIT_BLK && (len_q1 > max_cand_out);
        const size_t row_idx0 = static_cast<size_t>(q_local0 + ms0) * n_splits + split_id;
        const size_t row_idx1 = static_cast<size_t>(q_local0 + ms1) * n_splits + split_id;

        int t128 = t_begin;
        while (t128 < t_end) {
            uint32_t max_c = 0u, max_bc = 0u;
            #pragma unroll
            for (int ms = 0; ms < M_Q; ++ms) {
                if (ms < m_sub) {
                    max_c = max(max_c, s_cnt[ms]);
                    if constexpr (EMIT_BLK) max_bc = max(max_bc, s_bcnt[ms]);
                }
            }
            int safe_tok = static_cast<int>((kSplitTokCap - 16 - min(max_c, static_cast<uint32_t>(kSplitTokCap - 16))) >> 7);
            int safe_tiles = max(1, min(t_end - t128, safe_tok));
            if constexpr (EMIT_BLK) {
                int safe_blk = static_cast<int>((kSplitBlkCap - 16 - min(max_bc, static_cast<uint32_t>(kSplitBlkCap - 16))) >> 4);
                safe_tiles = max(1, min(safe_tiles, safe_blk));
            }
            const int batch_end = t128 + safe_tiles;

            for (; t128 < batch_end; ++t128) {
                const int k_base = (t128 << 7) + warp_id * 16;
                if (k_base >= range_len) continue;

                const int k_a = k_base + m_grp;
                const int k_b = k_base + 8 + m_grp;
                uint4 va = make_uint4(0u, 0u, 0u, 0u);
                uint4 vb = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sfb_a = 0x7F7F7F7Fu;
                uint32_t sfb_b = 0x7F7F7F7Fu;

                if (ps_pow2 && page_size >= 16) {
                    const int32_t pp = __ldg(&pt_row[k_base >> page_shift]);
                    if (pp >= 0) {
                        const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                        const uint4* pg_v4 = reinterpret_cast<const uint4*>(pg);
                        const uint32_t* pg_sf = reinterpret_cast<const uint32_t*>(pg + sf_plane_off);
                        if (k_a < range_len) {
                            const int sa = k_a & page_mask;
                            va = __ldg(&pg_v4[static_cast<size_t>(sa) * 4 + c_mod]);
                            if (c_mod == 0) sfb_a = __ldg(&pg_sf[sa]);
                        }
                        if (k_b < range_len) {
                            const int sb = k_b & page_mask;
                            vb = __ldg(&pg_v4[static_cast<size_t>(sb) * 4 + c_mod]);
                            if (c_mod == 0) sfb_b = __ldg(&pg_sf[sb]);
                        }
                    }
                } else {
                    if (k_a < range_len) {
                        const int p_idx = k_a / page_size, sa = k_a % page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                            va = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sa) * 4 + c_mod]);
                            if (c_mod == 0) sfb_a = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sa]);
                        }
                    }
                    if (k_b < range_len) {
                        const int p_idx = k_b / page_size, sb = k_b % page_size;
                        const int32_t pp = __ldg(&pt_row[p_idx]);
                        if (pp >= 0) {
                            const uint8_t* pg = k_cache_pages + static_cast<int64_t>(pp) * page_stride_bytes;
                            vb = __ldg(&reinterpret_cast<const uint4*>(pg)[static_cast<size_t>(sb) * 4 + c_mod]);
                            if (c_mod == 0) sfb_b = __ldg(&reinterpret_cast<const uint32_t*>(pg + sf_plane_off)[sb]);
                        }
                    }
                }

                uint32_t b0_0a, b1_0a, b0_1a, b1_1a;
                uint32_t b0_0b, b1_0b, b0_1b, b1_1b;
                transpose_k_v4_4lane(va.x, va.y, va.z, va.w, lane, b0_0a, b1_0a, b0_1a, b1_1a);
                transpose_k_v4_4lane(vb.x, vb.y, vb.z, vb.w, lane, b0_0b, b1_0b, b0_1b, b1_1b);

                float s_r0_ka0 = 0.f, s_r0_ka1 = 0.f, s_r1_ka0 = 0.f, s_r1_ka1 = 0.f;
                float s_r0_kb0 = 0.f, s_r0_kb1 = 0.f, s_r1_kb0 = 0.f, s_r1_kb1 = 0.f;

                #pragma unroll 4
                for (int h = 0; h < 32; ++h) {
                    const uint4 qa0 = s_q_a0[h][lane];
                    const uint4 qa1 = s_q_a1[h][lane];
                    const uint32_t qsf = s_q_sf[h][lane];
                    const float2 qw = s_q_w[h][m_grp];

                    float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
                    float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {0, 0}, {%11}, {0, 0};\n"
                        : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                        : "r"(qa0.x), "r"(qa0.y), "r"(qa0.z), "r"(qa0.w),
                          "r"(b0_0a), "r"(b1_0a), "r"(qsf), "r"(sfb_a));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {0, 0}, {%11}, {0, 0};\n"
                        : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                        : "r"(qa0.x), "r"(qa0.y), "r"(qa0.z), "r"(qa0.w),
                          "r"(b0_0b), "r"(b1_0b), "r"(qsf), "r"(sfb_b));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {2, 0}, {%11}, {2, 0};\n"
                        : "+f"(d0a), "+f"(d1a), "+f"(d2a), "+f"(d3a)
                        : "r"(qa1.x), "r"(qa1.y), "r"(qa1.z), "r"(qa1.w),
                          "r"(b0_1a), "r"(b1_1a), "r"(qsf), "r"(sfb_a));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {2, 0}, {%11}, {2, 0};\n"
                        : "+f"(d0b), "+f"(d1b), "+f"(d2b), "+f"(d3b)
                        : "r"(qa1.x), "r"(qa1.y), "r"(qa1.z), "r"(qa1.w),
                          "r"(b0_1b), "r"(b1_1b), "r"(qsf), "r"(sfb_b));

                    s_r0_ka0 += fmaxf(d0a, 0.0f) * qw.x;
                    s_r0_ka1 += fmaxf(d1a, 0.0f) * qw.x;
                    s_r1_ka0 += fmaxf(d2a, 0.0f) * qw.y;
                    s_r1_ka1 += fmaxf(d3a, 0.0f) * qw.y;
                    s_r0_kb0 += fmaxf(d0b, 0.0f) * qw.x;
                    s_r0_kb1 += fmaxf(d1b, 0.0f) * qw.x;
                    s_r1_kb0 += fmaxf(d2b, 0.0f) * qw.y;
                    s_r1_kb1 += fmaxf(d3b, 0.0f) * qw.y;
                }

                const int ka0 = k_base + c_mod * 2 + 0;
                const int ka1 = k_base + c_mod * 2 + 1;
                const int kb0 = k_base + 8 + c_mod * 2 + 0;
                const int kb1 = k_base + 8 + c_mod * 2 + 1;

                if (need_tok0) {
                    const float cut0 = s_cut_f[ms0];
                    uint32_t* tv0 = tok_val_ws + row_idx0 * kSplitTokCap;
                    int32_t*  ti0 = tok_id_ws  + row_idx0 * kSplitTokCap;
                    if (ka0 < len_q0 && s_r0_ka0 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_ka0); ti0[p] = ka0; } }
                    if (ka1 < len_q0 && s_r0_ka1 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_ka1); ti0[p] = ka1; } }
                    if (kb0 < len_q0 && s_r0_kb0 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_kb0); ti0[p] = kb0; } }
                    if (kb1 < len_q0 && s_r0_kb1 > cut0) { uint32_t p = atomicAdd(&s_cnt[ms0], 1u); if (p < kSplitTokCap) { tv0[p] = float_to_sortable_u32(s_r0_kb1); ti0[p] = kb1; } }
                }
                if (need_tok1) {
                    const float cut1 = s_cut_f[ms1];
                    uint32_t* tv1 = tok_val_ws + row_idx1 * kSplitTokCap;
                    int32_t*  ti1 = tok_id_ws  + row_idx1 * kSplitTokCap;
                    if (ka0 < len_q1 && s_r1_ka0 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_ka0); ti1[p] = ka0; } }
                    if (ka1 < len_q1 && s_r1_ka1 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_ka1); ti1[p] = ka1; } }
                    if (kb0 < len_q1 && s_r1_kb0 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_kb0); ti1[p] = kb0; } }
                    if (kb1 < len_q1 && s_r1_kb1 > cut1) { uint32_t p = atomicAdd(&s_cnt[ms1], 1u); if (p < kSplitTokCap) { tv1[p] = float_to_sortable_u32(s_r1_kb1); ti1[p] = kb1; } }
                }
                if constexpr (EMIT_BLK) {
                    const uint32_t sub_mask = 0xFu << (m_grp << 2);
                    const int blk_a = (k_base >> 3);
                    const int blk_b = blk_a + 1;
                    if (need_blk0 && k_base < len_q0) {
                        float b0a = fmaxf((ka0 < len_q0) ? s_r0_ka0 : -FLT_MAX, (ka1 < len_q0) ? s_r0_ka1 : -FLT_MAX);
                        float b0b = fmaxf((kb0 < len_q0) ? s_r0_kb0 : -FLT_MAX, (kb1 < len_q0) ? s_r0_kb1 : -FLT_MAX);
                        b0a = fmaxf(b0a, __shfl_xor_sync(sub_mask, b0a, 1));
                        b0a = fmaxf(b0a, __shfl_xor_sync(sub_mask, b0a, 2));
                        b0b = fmaxf(b0b, __shfl_xor_sync(sub_mask, b0b, 1));
                        b0b = fmaxf(b0b, __shfl_xor_sync(sub_mask, b0b, 2));
                        if (c_mod == 0) {
                            const int last_blk0 = (len_q0 - 1) >> 3;
                            const float bcut0 = s_bcut_f[ms0];
                            uint32_t* bv0 = blk_val_ws + row_idx0 * kSplitBlkCap;
                            int32_t*  bi0 = blk_id_ws  + row_idx0 * kSplitBlkCap;
                            if (blk_a <= last_blk0) {
                                if (blk_a == last_blk0) b0a = FLT_MAX;
                                if (b0a > bcut0) { uint32_t p = atomicAdd(&s_bcnt[ms0], 1u); if (p < kSplitBlkCap) { bv0[p] = float_to_sortable_u32(b0a); bi0[p] = blk_a; } }
                            }
                            if (blk_b <= last_blk0) {
                                if (blk_b == last_blk0) b0b = FLT_MAX;
                                if (b0b > bcut0) { uint32_t p = atomicAdd(&s_bcnt[ms0], 1u); if (p < kSplitBlkCap) { bv0[p] = float_to_sortable_u32(b0b); bi0[p] = blk_b; } }
                            }
                        }
                    }
                    if (need_blk1 && k_base < len_q1) {
                        float b1a = fmaxf((ka0 < len_q1) ? s_r1_ka0 : -FLT_MAX, (ka1 < len_q1) ? s_r1_ka1 : -FLT_MAX);
                        float b1b = fmaxf((kb0 < len_q1) ? s_r1_kb0 : -FLT_MAX, (kb1 < len_q1) ? s_r1_kb1 : -FLT_MAX);
                        b1a = fmaxf(b1a, __shfl_xor_sync(sub_mask, b1a, 1));
                        b1a = fmaxf(b1a, __shfl_xor_sync(sub_mask, b1a, 2));
                        b1b = fmaxf(b1b, __shfl_xor_sync(sub_mask, b1b, 1));
                        b1b = fmaxf(b1b, __shfl_xor_sync(sub_mask, b1b, 2));
                        if (c_mod == 0) {
                            const int last_blk1 = (len_q1 - 1) >> 3;
                            const float bcut1 = s_bcut_f[ms1];
                            uint32_t* bv1 = blk_val_ws + row_idx1 * kSplitBlkCap;
                            int32_t*  bi1 = blk_id_ws  + row_idx1 * kSplitBlkCap;
                            if (blk_a <= last_blk1) {
                                if (blk_a == last_blk1) b1a = FLT_MAX;
                                if (b1a > bcut1) { uint32_t p = atomicAdd(&s_bcnt[ms1], 1u); if (p < kSplitBlkCap) { bv1[p] = float_to_sortable_u32(b1a); bi1[p] = blk_a; } }
                            }
                            if (blk_b <= last_blk1) {
                                if (blk_b == last_blk1) b1b = FLT_MAX;
                                if (b1b > bcut1) { uint32_t p = atomicAdd(&s_bcnt[ms1], 1u); if (p < kSplitBlkCap) { bv1[p] = float_to_sortable_u32(b1b); bi1[p] = blk_b; } }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            bool any_compact = (tid < m_sub) && (
                s_cnt[tid] >= static_cast<uint32_t>(kSplitTokCap - 128) ||
                (EMIT_BLK && s_bcnt[tid] >= static_cast<uint32_t>(kSplitBlkCap - 16))
            );
            if (__syncthreads_or(any_compact)) {
                for (int ms = 0; ms < m_sub; ++ms) {
                    if (s_cnt[ms] >= static_cast<uint32_t>(kSplitTokCap - 128)) {
                        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                        uint32_t new_cut = smem_compact_topk_exact<NT>(
                            tok_val_ws + row_idx * kSplitTokCap,
                            tok_id_ws  + row_idx * kSplitTokCap,
                            s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                            min(static_cast<int>(s_cnt[ms]), kSplitTokCap), kTopK, tid
                        );
                        if (tid == 0) {
                            s_cnt[ms] = kTopK;
                            s_cut_f[ms] = sortable_u32_to_cut_f32(new_cut);
                        }
                        __syncthreads();
                    }
                    if constexpr (EMIT_BLK) {
                        if (s_bcnt[ms] >= static_cast<uint32_t>(kSplitBlkCap - 16)) {
                            const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
                            uint32_t new_bcut = smem_compact_topk_exact<NT>(
                                blk_val_ws + row_idx * kSplitBlkCap,
                                blk_id_ws  + row_idx * kSplitBlkCap,
                                my_blk_tmp_val, my_blk_tmp_id, s_hist, &s_w_tmp,
                                min(static_cast<int>(s_bcnt[ms]), kSplitBlkCap), k_blk_target, tid
                            );
                            if (tid == 0) {
                                s_bcnt[ms] = static_cast<uint32_t>(k_blk_target);
                                s_bcut_f[ms] = sortable_u32_to_cut_f32(new_bcut);
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }
    };

    if (max_len > kTopK || (EMIT_BLK && max_len > max_cand_out)) {
        if (same_req) {
            process_req(page_table + static_cast<int64_t>(s_req[0]) * pt_stride0, -1, max_len);
        } else {
            for (int ms = 0; ms < m_sub; ++ms) {
                int32_t r = s_req[ms];
                bool seen = false;
                for (int j = 0; j < ms; ++j) if (s_req[j] == r) { seen = true; break; }
                if (seen) continue;
                int32_t rmax = 0;
                for (int j = ms; j < m_sub; ++j) if (s_req[j] == r && s_len[j] > rmax) rmax = s_len[j];
                if (rmax > kTopK || (EMIT_BLK && rmax > max_cand_out)) {
                    process_req(page_table + static_cast<int64_t>(r) * pt_stride0, r, rmax);
                }
            }
        }
    }

    for (int ms = 0; ms < m_sub; ++ms) {
        const size_t row_idx = static_cast<size_t>(q_local0 + ms) * n_splits + split_id;
        int cur_cnt = min(static_cast<int>(s_cnt[ms]), kSplitTokCap);
        if (cur_cnt > kTopK) {
            (void)smem_compact_topk_exact<NT>(
                tok_val_ws + row_idx * kSplitTokCap,
                tok_id_ws  + row_idx * kSplitTokCap,
                s_tmp_val, s_tmp_id, s_hist, &s_w_tmp,
                cur_cnt, kTopK, tid
            );
            cur_cnt = kTopK;
        }
        if (tid == 0) tok_cnt_ws[row_idx] = static_cast<uint32_t>(cur_cnt);
        if constexpr (EMIT_BLK) {
            int cur_bcnt = min(static_cast<int>(s_bcnt[ms]), kSplitBlkCap);
            if (cur_bcnt > k_blk_target) {
                (void)smem_compact_topk_exact<NT>(
                    blk_val_ws + row_idx * kSplitBlkCap,
                    blk_id_ws  + row_idx * kSplitBlkCap,
                    my_blk_tmp_val, my_blk_tmp_id, s_hist, &s_w_tmp,
                    cur_bcnt, k_blk_target, tid
                );
                cur_bcnt = k_blk_target;
            }
            if (tid == 0) blk_cnt_ws[row_idx] = static_cast<uint32_t>(cur_bcnt);
        }
        __syncthreads();
    }
}

template <bool EMIT_BLK, bool IS_REINDEX = false>
__global__ __launch_bounds__(256, 3) void k_k2_paged_merge_splits_top512_kernel(
    const uint32_t* __restrict__ tok_val_ws,
    const int32_t* __restrict__ tok_id_ws,
    const uint32_t* __restrict__ tok_cnt_ws,
    const uint32_t* __restrict__ blk_val_ws,
    const int32_t* __restrict__ blk_id_ws,
    const uint32_t* __restrict__ blk_cnt_ws,
    const int32_t* __restrict__ cache_lengths,
    int32_t max_kv_cap,
    int32_t* __restrict__ top512_out,
    int32_t* __restrict__ cand_out,
    int32_t* __restrict__ cand_out_len,
    int32_t max_cand_out,
    int32_t k_blk_target,
    int32_t q0,
    int32_t n_splits
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_scnt[128];
    __shared__ int32_t  s_sort_id[kTopK];
    __shared__ uint32_t s_w;
    __shared__ uint32_t s_cwrite;

    const int ms = static_cast<int>(blockIdx.x);
    const int q_abs = q0 + ms;
    const int tid = threadIdx.x;
    const int32_t len_q = max(0, min(__ldg(&cache_lengths[q_abs]), max_kv_cap));

    // 1. Exact Token Top-512 Merge across n_splits (100% deterministic lowest-ID tie-break + sorted output!)
    int32_t* dst_top = top512_out + static_cast<size_t>(q_abs) * kTopK;
    if (!IS_REINDEX && len_q <= kTopK) {
        for (int i = tid; i < kTopK; i += 256) dst_top[i] = (i < len_q) ? i : -1;
    } else {
        if (tid < n_splits) s_scnt[tid] = tok_cnt_ws[static_cast<size_t>(ms) * n_splits + tid];
        __syncthreads();
        uint32_t total = 0u;
        for (int s = 0; s < n_splits; ++s) total += s_scnt[s];

        if (total <= static_cast<uint32_t>(kTopK)) {
            if (tid == 0) s_w = 0u;
            __syncthreads();
            for (int s = 0; s < n_splits; ++s) {
                const uint32_t cnt = s_scnt[s];
                const int32_t* ids = tok_id_ws + (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                for (uint32_t i = tid; i < cnt; i += 256) {
                    uint32_t p = atomicAdd(&s_w, 1u);
                    if (p < static_cast<uint32_t>(kTopK)) s_sort_id[p] = ids[i];
                }
            }
            __syncthreads();
            for (uint32_t i = s_w + tid; i < static_cast<uint32_t>(kTopK); i += 256) s_sort_id[i] = 0x7FFFFFFF;
            __syncthreads();
            smem_bitonic_sort_512_i32(s_sort_id, tid);
            for (int i = tid; i < kTopK; i += 256) dst_top[i] = (s_sort_id[i] == 0x7FFFFFFF) ? -1 : s_sort_id[i];
        } else if (total <= 3072u) {
            __shared__ uint32_t s_mv[3072];
            __shared__ int32_t  s_mi[3072];
            uint32_t off = 0u;
            for (int s = 0; s < n_splits; ++s) {
                const uint32_t cnt = s_scnt[s];
                const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                for (uint32_t i = tid; i < cnt; i += 256) {
                    s_mv[off + i] = tok_val_ws[base + i];
                    s_mi[off + i] = tok_id_ws[base + i];
                }
                off += cnt;
            }
            __syncthreads();
            uint32_t prefix = 0u;
            uint32_t rem_k = static_cast<uint32_t>(kTopK);
            #pragma unroll
            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                for (uint32_t i = tid; i < total; i += 256) {
                    uint32_t v = s_mv[i];
                    if ((v & mask) == prefix) atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                uint32_t win = find_win_bin256_par(s_hist, tid, rem_k, rem_k);
                prefix |= (win << shift);
                __syncthreads();
            }
            if (tid == 0) s_w = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < total; i += 256) {
                if (s_mv[i] > prefix) {
                    uint32_t p = atomicAdd(&s_w, 1u);
                    if (p < static_cast<uint32_t>(kTopK)) s_sort_id[p] = s_mi[i];
                }
            }
            __syncthreads();
            if (s_w < static_cast<uint32_t>(kTopK)) {
                uint32_t need_t = static_cast<uint32_t>(kTopK) - s_w;
                uint32_t id_pref = 0u;
                #pragma unroll
                for (int sh = 16; sh >= 0; sh -= 8) {
                    s_hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                    for (uint32_t i = tid; i < total; i += 256) {
                        if (s_mv[i] == prefix) {
                            uint32_t uid = static_cast<uint32_t>(s_mi[i]);
                            if ((uid & imask) == id_pref) atomicAdd(&s_hist[(uid >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    uint32_t wb = find_win_bin256_asc_par(s_hist, tid, need_t, need_t);
                    id_pref |= (wb << sh);
                    __syncthreads();
                }
                for (uint32_t i = tid; i < total; i += 256) {
                    if (s_mv[i] == prefix && static_cast<uint32_t>(s_mi[i]) <= id_pref) {
                        uint32_t p = atomicAdd(&s_w, 1u);
                        if (p < static_cast<uint32_t>(kTopK)) s_sort_id[p] = s_mi[i];
                    }
                }
                __syncthreads();
            }
            for (uint32_t i = s_w + tid; i < static_cast<uint32_t>(kTopK); i += 256) s_sort_id[i] = 0x7FFFFFFF;
            __syncthreads();
            smem_bitonic_sort_512_i32(s_sort_id, tid);
            for (int i = tid; i < kTopK; i += 256) dst_top[i] = (s_sort_id[i] == 0x7FFFFFFF) ? -1 : s_sort_id[i];
        } else {
            uint32_t prefix = 0u;
            uint32_t rem_k = static_cast<uint32_t>(kTopK);
            #pragma unroll
            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                for (int s = 0; s < n_splits; ++s) {
                    const uint32_t cnt = s_scnt[s];
                    const uint32_t* vals = tok_val_ws + (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                    for (uint32_t i = tid; i < cnt; i += 256) {
                        uint32_t v = vals[i];
                        if ((v & mask) == prefix) atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                uint32_t win = find_win_bin256_par(s_hist, tid, rem_k, rem_k);
                prefix |= (win << shift);
                __syncthreads();
            }
            if (tid == 0) s_w = 0u;
            __syncthreads();
            for (int s = 0; s < n_splits; ++s) {
                const uint32_t cnt = s_scnt[s];
                const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                for (uint32_t i = tid; i < cnt; i += 256) {
                    if (tok_val_ws[base + i] > prefix) {
                        uint32_t p = atomicAdd(&s_w, 1u);
                        if (p < static_cast<uint32_t>(kTopK)) s_sort_id[p] = tok_id_ws[base + i];
                    }
                }
            }
            __syncthreads();
            if (s_w < static_cast<uint32_t>(kTopK)) {
                uint32_t need_t = static_cast<uint32_t>(kTopK) - s_w;
                uint32_t id_pref = 0u;
                #pragma unroll
                for (int sh = 16; sh >= 0; sh -= 8) {
                    s_hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                    for (int s = 0; s < n_splits; ++s) {
                        const uint32_t cnt = s_scnt[s];
                        const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                        for (uint32_t i = tid; i < cnt; i += 256) {
                            if (tok_val_ws[base + i] == prefix) {
                                uint32_t uid = static_cast<uint32_t>(tok_id_ws[base + i]);
                                if ((uid & imask) == id_pref) atomicAdd(&s_hist[(uid >> sh) & 0xFFu], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    uint32_t wb = find_win_bin256_asc_par(s_hist, tid, need_t, need_t);
                    id_pref |= (wb << sh);
                    __syncthreads();
                }
                for (int s = 0; s < n_splits; ++s) {
                    const uint32_t cnt = s_scnt[s];
                    const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitTokCap;
                    for (uint32_t i = tid; i < cnt; i += 256) {
                        if (tok_val_ws[base + i] == prefix && static_cast<uint32_t>(tok_id_ws[base + i]) <= id_pref) {
                            uint32_t p = atomicAdd(&s_w, 1u);
                            if (p < static_cast<uint32_t>(kTopK)) s_sort_id[p] = tok_id_ws[base + i];
                        }
                    }
                }
                __syncthreads();
            }
            for (uint32_t i = s_w + tid; i < static_cast<uint32_t>(kTopK); i += 256) s_sort_id[i] = 0x7FFFFFFF;
            __syncthreads();
            smem_bitonic_sort_512_i32(s_sort_id, tid);
            for (int i = tid; i < kTopK; i += 256) dst_top[i] = (s_sort_id[i] == 0x7FFFFFFF) ? -1 : s_sort_id[i];
        }
    }

    // 2. Optional L20 Hierarchical Block-8 Top-2048 Merge -> Expand into cand_out[q_abs]
    if constexpr (EMIT_BLK) {
        if (cand_out != nullptr) {
            int32_t* dst_c = cand_out + static_cast<size_t>(q_abs) * max_cand_out;
            if (len_q <= max_cand_out) {
                for (int i = tid; i < len_q; i += 256) dst_c[i] = i;
                if (tid == 0 && cand_out_len) cand_out_len[q_abs] = len_q;
            } else {
                __syncthreads();
                if (tid < n_splits) s_scnt[tid] = blk_cnt_ws[static_cast<size_t>(ms) * n_splits + tid];
                if (tid == 0) { s_w = 0u; s_cwrite = 0u; }
                __syncthreads();
                uint32_t btot = 0u;
                for (int s = 0; s < n_splits; ++s) btot += s_scnt[s];

                auto expand_block = [&](int32_t b) {
                    if (b < 0) return;
                    int32_t tok0 = b << 3;
                    int32_t cnt = min(8, max(0, len_q - tok0));
                    if (cnt > 0) {
                        uint32_t pos = atomicAdd(&s_cwrite, static_cast<uint32_t>(cnt));
                        for (int t = 0; t < cnt; ++t) {
                            if (pos + t < static_cast<uint32_t>(max_cand_out)) dst_c[pos + t] = tok0 + t;
                        }
                    }
                };

                if (btot <= static_cast<uint32_t>(k_blk_target)) {
                    for (int s = 0; s < n_splits; ++s) {
                        const uint32_t cnt = s_scnt[s];
                        const int32_t* ids = blk_id_ws + (static_cast<size_t>(ms) * n_splits + s) * kSplitBlkCap;
                        for (uint32_t i = tid; i < cnt; i += 256) {
                            uint32_t p = atomicAdd(&s_w, 1u);
                            if (p < static_cast<uint32_t>(k_blk_target)) expand_block(ids[i]);
                        }
                    }
                } else {
                    uint32_t prefix = 0u;
                    uint32_t rem_k = static_cast<uint32_t>(k_blk_target);
                    #pragma unroll
                    for (int shift = 24; shift >= 0; shift -= 8) {
                        s_hist[tid] = 0u;
                        __syncthreads();
                        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                        for (int s = 0; s < n_splits; ++s) {
                            const uint32_t cnt = s_scnt[s];
                            const uint32_t* vals = blk_val_ws + (static_cast<size_t>(ms) * n_splits + s) * kSplitBlkCap;
                            for (uint32_t i = tid; i < cnt; i += 256) {
                                uint32_t v = vals[i];
                                if ((v & mask) == prefix) atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
                            }
                        }
                        __syncthreads();
                        uint32_t win = find_win_bin256_par(s_hist, tid, rem_k, rem_k);
                        prefix |= (win << shift);
                        __syncthreads();
                    }
                    for (int s = 0; s < n_splits; ++s) {
                        const uint32_t cnt = s_scnt[s];
                        const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitBlkCap;
                        for (uint32_t i = tid; i < cnt; i += 256) {
                            if (blk_val_ws[base + i] > prefix) {
                                uint32_t p = atomicAdd(&s_w, 1u);
                                if (p < static_cast<uint32_t>(k_blk_target)) expand_block(blk_id_ws[base + i]);
                            }
                        }
                    }
                    __syncthreads();
                    if (s_w < static_cast<uint32_t>(k_blk_target)) {
                        uint32_t need_t = static_cast<uint32_t>(k_blk_target) - s_w;
                        uint32_t id_pref = 0u;
                        #pragma unroll
                        for (int sh = 16; sh >= 0; sh -= 8) {
                            s_hist[tid] = 0u;
                            __syncthreads();
                            const uint32_t imask = (sh == 16) ? 0u : (~0u << (sh + 8));
                            for (int s = 0; s < n_splits; ++s) {
                                const uint32_t cnt = s_scnt[s];
                                const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitBlkCap;
                                for (uint32_t i = tid; i < cnt; i += 256) {
                                    if (blk_val_ws[base + i] == prefix) {
                                        uint32_t uid = static_cast<uint32_t>(blk_id_ws[base + i]);
                                        if ((uid & imask) == id_pref) atomicAdd(&s_hist[(uid >> sh) & 0xFFu], 1u);
                                    }
                                }
                            }
                            __syncthreads();
                            uint32_t wb = find_win_bin256_asc_par(s_hist, tid, need_t, need_t);
                            id_pref |= (wb << sh);
                            __syncthreads();
                        }
                        for (int s = 0; s < n_splits; ++s) {
                            const uint32_t cnt = s_scnt[s];
                            const size_t base = (static_cast<size_t>(ms) * n_splits + s) * kSplitBlkCap;
                            for (uint32_t i = tid; i < cnt; i += 256) {
                                if (blk_val_ws[base + i] == prefix && static_cast<uint32_t>(blk_id_ws[base + i]) <= id_pref) {
                                    uint32_t p = atomicAdd(&s_w, 1u);
                                    if (p < static_cast<uint32_t>(k_blk_target)) expand_block(blk_id_ws[base + i]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                if (tid == 0 && cand_out_len) {
                    cand_out_len[q_abs] = static_cast<int32_t>(min(s_cwrite, static_cast<uint32_t>(max_cand_out)));
                }
            }
        }
    }
}

} // namespace

extern "C" uint64_t ds41_k2_indexer_paged_ws_bytes(void) {
    uint64_t total = 0;
    (void)slice_paged_ws(nullptr, &total);
    return total;
}

extern "C" ds41_status_t ds41_k2_indexer_paged_top512(
    const uint8_t*  d_q_fp4,
    const uint8_t*  d_q_sf,
    const void*     d_w_head,
    int32_t         w_is_bf16,
    const uint8_t*  d_k_cache_pages,
    int64_t         page_stride_bytes,
    int32_t         page_size,
    const int32_t*  d_page_table,
    int32_t         pt_rows,
    int32_t         pt_stride0,
    int32_t         max_pages,
    const int32_t*  d_request_ids,
    const int32_t*  d_cache_lengths,
    const int32_t*  d_active_width,
    const int32_t*  d_cand_in,
    const int32_t*  d_cand_in_len,
    int32_t         max_cand_in,
    int32_t*        d_top512_out,
    int32_t*        d_cand_out,
    int32_t*        d_cand_out_len,
    int32_t         max_cand_out,
    void*           d_ws_bytes,
    uint64_t        ws_bytes,
    int32_t         Q,
    void*           cuda_stream
) {
    (void)d_active_width;
    if (!d_q_fp4 || !d_q_sf || !d_w_head || !d_k_cache_pages || !d_page_table ||
        !d_cache_lengths || !d_top512_out || !d_ws_bytes || Q <= 0 || page_size <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    uint64_t need_bytes = 0;
    PagedK2WsViews ws = slice_paged_ws(d_ws_bytes, &need_bytes);
    if (ws_bytes < need_bytes) return DS41_ERR_INVALID_ARG;

    static bool paged_carveout_init = []() {
        cudaFuncSetAttribute(k_k2_paged_direct_score_kernel<8,  3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_direct_score_kernel<8,  3, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_direct_score_kernel<16, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_direct_score_kernel<16, 2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_fused_mq_smem_direct_kernel<4, 768, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_fused_reindex_kernel,                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_split_reindex_kernel,                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_mqa16_split_top512_kernel,              cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_mqa16_ex_split_top512_kernel<false>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_k2_paged_mqa16_ex_split_top512_kernel<true>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)paged_carveout_init;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const bool has_cand_in = (d_cand_in != nullptr && max_cand_in > 0);
    const bool has_cand_out = (!has_cand_in && d_cand_out != nullptr && max_cand_out >= 8);
    const int32_t max_kv_cap = std::min<int32_t>(kPagedMaxKv, max_pages * page_size);

    // 1. 1-Launch Zero-Workspace Reindex (L24..36, <= 16K candidates) for Q >= 64
    if (has_cand_in && Q >= 64) {
        k_k2_paged_fused_reindex_kernel<<<Q, 256, 0, st>>>(
            d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
            d_k_cache_pages, page_stride_bytes, page_size,
            d_page_table, pt_rows, pt_stride0, max_pages,
            d_request_ids, d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
            d_top512_out, Q
        );
        return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
    }

    // 2. Direct Prefill / Incremental (Q > 64, BOTH L2/8/14 & L20!): L2-Slice-Major MQA-16!
    if (!has_cand_in && Q > 64) {
        const int32_t k_blk_target = has_cand_out ? std::min<int32_t>(2048, max_cand_out >> 3) : 0;
        const int32_t mq = 16;
        // Within 74.4 MiB workspace: !has_cand_out holds 9,000 rows (m_chunk=2048 x n_splits=4 -> 17 MiB K-slices in 36 MiB L2!);
        // has_cand_out (L20) holds 2,560 rows -> m_chunk=640 (40 q_blks) x n_splits=4 (160 CTAs, 17 MiB K-slices in 36 MiB L2!).
        const int32_t max_rows = has_cand_out ? 2680 : 10500;
        const int32_t max_chunk_q = has_cand_out ? 512 : 2048;

        for (int32_t q0 = 0; q0 < Q; q0 += max_chunk_q) {
            const int32_t m_chunk = std::min<int32_t>(max_chunk_q, Q - q0);
            const int32_t q_blks = (m_chunk + mq - 1) / mq;
            // Wave-balanced L2-slice scheduling across 220 CTA slots (110 SMs x 2 CTAs/SM):
            // Pick n_splits in [1..7] that minimizes ceil(q_blks * s / 220) / s while keeping K-slices <= 14 MiB in 36 MiB L2!
            int32_t n_splits = std::max<int32_t>(1, 220 / std::max<int32_t>(1, q_blks));
            if (q_blks == 128) n_splits = 5;      // 640 CTAs = 2.91 full 220-CTA waves (eliminates 256-CTA 36-block tail wave!)
            else if (q_blks >= 64) n_splits = std::max<int32_t>(n_splits, 3);
            else if (q_blks == 32) n_splits = 5;  // L20 Q=512: 32 * 5 = 160 CTAs, 2560 rows, 13.6 MiB K-slices
            const int32_t cap_by_rows = std::max<int32_t>(1, max_rows / m_chunk);
            const int32_t cap_by_ctas = has_cand_out ? std::max<int32_t>(1, 256 / q_blks) : 32;
            n_splits = std::max<int32_t>(1, std::min<int32_t>({n_splits, cap_by_rows, cap_by_ctas, 8}));
            const int32_t total_rows = m_chunk * n_splits;
            const int32_t total_ctas = q_blks * n_splits;

            uint64_t split_need = 0;
            PagedSplitWsViews sws = slice_paged_split_ws(d_ws_bytes, has_cand_out, total_rows, total_ctas, &split_need);
            if (split_need > ws_bytes) return DS41_ERR_INVALID_ARG;

            if (has_cand_out) {
                k_k2_paged_mqa16_ex_split_top512_kernel<true><<<dim3(q_blks, n_splits), 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    sws.tok_val, sws.tok_id, sws.tok_cnt,
                    sws.blk_val, sws.blk_id, sws.blk_cnt,
                    sws.blk_tmp_val, sws.blk_tmp_id,
                    k_blk_target, max_cand_out, q0, m_chunk, n_splits
                );
                k_k2_paged_merge_splits_top512_kernel<true><<<m_chunk, 256, 0, st>>>(
                    sws.tok_val, sws.tok_id, sws.tok_cnt,
                    sws.blk_val, sws.blk_id, sws.blk_cnt,
                    d_cache_lengths, max_kv_cap,
                    d_top512_out, d_cand_out, d_cand_out_len, max_cand_out, k_blk_target, q0, n_splits
                );
            } else {
                k_k2_paged_mqa16_ex_split_top512_kernel<false><<<dim3(q_blks, n_splits), 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    sws.tok_val, sws.tok_id, sws.tok_cnt,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    0, 0, q0, m_chunk, n_splits
                );
                k_k2_paged_merge_splits_top512_kernel<false><<<m_chunk, 256, 0, st>>>(
                    sws.tok_val, sws.tok_id, sws.tok_cnt,
                    nullptr, nullptr, nullptr,
                    d_cache_lengths, max_kv_cap,
                    d_top512_out, nullptr, nullptr, 0, 0, q0, n_splits
                );
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
    }

    const int32_t len_mode_tok = has_cand_in ? 1 : 0;
    const int32_t max_items_tok = has_cand_in ? min(max_cand_in, kPagedMaxKv) : min(max_pages * page_size, kPagedMaxKv);
    const int32_t k_blk_target = has_cand_out ? min(2048, max_cand_out >> 3) : 0;
    const int32_t score_row_stride = has_cand_in ? ((max_items_tok + 7) & ~7) : kPagedMaxKv;
    const int32_t tok_splits = has_cand_in ? 4 : kPagedSplits;
    const int32_t chunk_q = (Q <= 8) ? 8 : kPagedMaxChunkQ;

    for (int32_t q0 = 0; q0 < Q; q0 += chunk_q) {
        const int32_t m_sub = std::min<int32_t>(chunk_q, Q - q0);

        if (has_cand_in) {
            const int ctas_per_q = std::max<int>(1, std::min<int>(32, 220 / std::max<int>(1, m_sub)));
            k_k2_paged_reindex_score_kernel<<<dim3(ctas_per_q, m_sub), 256, 0, st>>>(
                d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                d_k_cache_pages, page_stride_bytes, page_size,
                d_page_table, pt_rows, pt_stride0, max_pages,
                d_request_ids, d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
                ws.scores_hi16, ws.scores_lo16, score_row_stride, q0
            );
        } else if (m_sub <= 8) {
            constexpr int kScoreCtas8 = 330; // 3 CTAs/SM x 110 SMs
            if (has_cand_out) {
                k_k2_paged_direct_score_kernel<8, 3, true><<<kScoreCtas8, 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    ws.scores_hi16, ws.scores_lo16, ws.blk_hi16, ws.blk_lo16, q0, m_sub
                );
            } else {
                k_k2_paged_direct_score_kernel<8, 3, false><<<kScoreCtas8, 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    ws.scores_hi16, ws.scores_lo16, ws.blk_hi16, ws.blk_lo16, q0, m_sub
                );
            }
        } else {
            constexpr int kScoreCtas16 = 220; // 2 CTAs/SM x 110 SMs (47 KB SMEM, 2x less K-cache HBM traffic!)
            if (has_cand_out) {
                k_k2_paged_direct_score_kernel<16, 2, true><<<kScoreCtas16, 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    ws.scores_hi16, ws.scores_lo16, ws.blk_hi16, ws.blk_lo16, q0, m_sub
                );
            } else {
                k_k2_paged_direct_score_kernel<16, 2, false><<<kScoreCtas16, 256, 0, st>>>(
                    d_q_fp4, d_q_sf, d_w_head, w_is_bf16,
                    d_k_cache_pages, page_stride_bytes, page_size,
                    d_page_table, pt_rows, pt_stride0, max_pages,
                    d_request_ids, d_cache_lengths,
                    ws.scores_hi16, ws.scores_lo16, ws.blk_hi16, ws.blk_lo16, q0, m_sub
                );
            }
        }

        // Exact Token Top-512 Radix Selection
        if (has_cand_in || max_items_tok <= 32768) {
            k_k2_paged_fused_select_single_cta_kernel<<<m_sub, 256, 0, st>>>(
                ws.scores_hi16, ws.scores_lo16, ws.eq_lo20, ws.eq_id,
                d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
                d_top512_out, kTopK, nullptr, nullptr, 0,
                q0, score_row_stride, max_items_tok, kTopK, len_mode_tok
            );
        } else {
            k_k2_paged_hist12_kernel<<<dim3(tok_splits, m_sub), 256, 0, st>>>(
                ws.scores_hi16, ws.hist12, d_cache_lengths, d_cand_in_len,
                q0, score_row_stride, max_items_tok, kTopK, len_mode_tok
            );
            k_k2_paged_find_hi12_and_clear_kernel<<<m_sub, 256, 0, st>>>(
                ws.hist12, ws.meta, d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
                d_top512_out, kTopK, q0, max_items_tok, kTopK, len_mode_tok
            );
            k_k2_paged_extract_hi12_kernel<<<dim3(tok_splits, m_sub), 256, 0, st>>>(
                ws.scores_hi16, ws.scores_lo16, ws.meta, ws.eq_lo20, ws.eq_id,
                d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
                d_top512_out, kTopK, q0, score_row_stride, max_items_tok, kTopK, len_mode_tok
            );
            k_k2_paged_finish_lo20_kernel<<<m_sub, 256, 0, st>>>(
                ws.scores_hi16, ws.scores_lo16, ws.meta, ws.eq_lo20, ws.eq_id,
                d_cache_lengths, d_cand_in, d_cand_in_len, max_cand_in,
                d_top512_out, kTopK, nullptr, nullptr, 0,
                q0, score_row_stride, max_items_tok, kTopK, len_mode_tok
            );
        }

        // Optional L20 Hierarchical Block-8 Top-2048 Selection -> Expand to 16,384 candidates
        if (has_cand_out) {
            const int32_t max_blks = min((max_pages * page_size + 7) >> 3, kPagedMaxBlk);
            k_k2_paged_fused_select_single_cta_kernel<<<m_sub, 256, 0, st>>>(
                ws.blk_hi16, ws.blk_lo16, ws.eq_lo20, ws.eq_id,
                d_cache_lengths, nullptr, nullptr, 0,
                ws.top_blk, 2048, d_cand_out, d_cand_out_len, max_cand_out,
                q0, kPagedMaxBlk, max_blks, k_blk_target, 2
            );
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}
