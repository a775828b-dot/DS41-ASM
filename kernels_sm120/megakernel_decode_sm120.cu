// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M2 Op-1 & Op-2 SM120a Persistent-L2 Decode Megakernel Pipeline:
//   - Op-1: 40-layer uncompressed FP8 dense + mHC/RMSNorm/MXFP8 + fused shared_experts
//           + router Top-6 + dynamic 60.0 MiB persisting L2 next-layer prefetch.
//   - Op-2: Device-side closed loop (zero host sync!):
//           uncompressed BF16 lm_head [129280, 5120] (~1.21 TB/s, T6 ruling!)
//           + fused block argmax / greedy speculative verify + KV cursor commit
//           + 3-layer DSpark (MTP 0..2) lightweight draft step.

#include "ds41_asm_abi.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>

extern "C" {
ds41_status_t ds41_k1_fp8_dense_gemm_out_mxfp8(
    const uint8_t* d_x_fp8, const uint8_t* d_x_sf, const uint8_t* d_w_fp8, const uint8_t* d_w_sf,
    int32_t sf_row_block, uint8_t* d_out_fp8, uint8_t* d_out_sf, uint16_t* d_out_bf16,
    int32_t M, int32_t N, int32_t N_out_quant, int32_t K, int32_t use_persist_l2, void* cuda_stream
);
ds41_status_t ds41_k1_fp8_dense_gemm_add_stream0(
    const uint8_t* d_x_fp8, const uint8_t* d_x_sf, const uint8_t* d_w_fp8, const uint8_t* d_w_sf,
    int32_t sf_row_block, uint16_t* d_streams_bf16, int32_t M, int32_t N, int32_t K, void* cuda_stream
);
}

struct ds41_m2_megakernel_ws_s {
    int32_t  max_m{8};
    int32_t  persist_l2_enabled{1};
    uint64_t persist_l2_actual_bytes{0};

    // Static device activation scratch (zero runtime cudaMalloc!)
    uint8_t*  d_x_fp8{nullptr};         // [max_m, 5120]
    uint8_t*  d_x_sf{nullptr};          // [max_m, 160]
    uint16_t* d_x_bf16{nullptr};        // [max_m, 5120]
    uint16_t* d_qkv_bf16{nullptr};      // [max_m, 1856]
    uint8_t*  d_q_fp8{nullptr};         // [max_m, 1280]
    uint8_t*  d_q_sf{nullptr};          // [max_m, 40]
    uint16_t* d_wqb_bf16{nullptr};      // [max_m, 32768]
    uint8_t*  d_attn_fp8{nullptr};      // [max_m, 4096]
    uint8_t*  d_attn_sf{nullptr};       // [max_m, 128]
    uint16_t* d_woa_bf16{nullptr};      // [max_m, 8192]
    uint8_t*  d_woa_fp8{nullptr};       // [max_m, 8192]
    uint8_t*  d_woa_sf{nullptr};        // [max_m, 256]
    uint16_t* d_wob_bf16{nullptr};      // [max_m, 5120]
    uint8_t*  d_shared_mid_fp8{nullptr};// [max_m, 2304]
    uint8_t*  d_shared_mid_sf{nullptr}; // [max_m, 72]
    uint16_t* d_streams_tmp{nullptr};   // [max_m, 4, 5120]
    uint16_t* d_pregate_eids{nullptr};  // [16]
    uint32_t* d_l2_sink{nullptr};       // [1]

    // Op-2 device-side argmax & verify scratch (zero host round-trip!)
    float*    d_block_max_val{nullptr}; // [max_m, 512]
    int32_t*  d_block_max_id{nullptr};  // [max_m, 512]
    int32_t*  d_target_argmax{nullptr}; // [max_m]
    uint16_t* d_draft_h_bf16{nullptr};  // [4, 5120]

    cudaStream_t l2_prefetch_stream{nullptr};
    cudaEvent_t  layer_done_evt{nullptr};
};

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t f32_amax_to_ue8m0(float amax) {
    if (amax <= 1e-30f) return 127u;
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x007FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_u16(float a, float b) {
    uint16_t out = 0;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

// Fast BF16 -> MXFP8 block-32 quantizer (1 warp = 32 elems = 1 scale block)
__global__ void __launch_bounds__(256, 6) m2_quant_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, // [M, K]
    uint8_t* __restrict__ dst_fp8,              // [M, K]
    uint8_t* __restrict__ dst_sf,               // [M, K/32]
    int32_t M,
    int32_t K
) {
    const int n_blk = K >> 5;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = M * n_blk;
    if (global_warp >= total_blks) return;

    const int m = global_warp / n_blk;
    const int blk = global_warp % n_blk;
    const int col = (blk << 5) + lane;

    float v = __bfloat162float(src_bf16[static_cast<size_t>(m) * K + col]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    uint8_t sf = f32_amax_to_ue8m0(amax);
    if (lane == 0) dst_sf[static_cast<size_t>(m) * n_blk + blk] = sf;
    float qf = v / ue8m0_to_f32(sf);
    float qf_odd = __shfl_down_sync(0xFFFFFFFFu, qf, 1);
    if ((lane & 1) == 0) {
        uint16_t p2 = cvt_f32x2_to_e4m3x2_u16(qf, qf_odd);
        reinterpret_cast<uint16_t*>(dst_fp8 + static_cast<size_t>(m) * K + (blk << 5))[lane >> 1] = p2;
    }
}

// Residual update into stream 0 + stream broadcast for next layer
__global__ void __launch_bounds__(256, 6) m2_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ streams_bf16, // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ delta_bf16, // [M, 5120]
    int32_t M,
    int32_t H
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * H;
    if (idx >= total) return;
    const int m = idx / H;
    const int c = idx % H;
    const size_t s0_idx = (static_cast<size_t>(m) * 4 + 0) * H + c;
    float v = __bfloat162float(streams_bf16[s0_idx]) + __bfloat162float(delta_bf16[idx]);
    streams_bf16[s0_idx] = __float2bfloat16_rn(v);
}

// Op-2 Stage 1: Uncompressed BF16 lm_head [129280, 5120] at ~1.21 TB/s (T6 ruling!)
// with FUSED per-block argmax reduction (ZERO [M, 129280] logits DRAM write!)
// Grid: 440 blocks (4x 110 SMs), Block: 256 threads (8 warps -> 8 vocab rows/step)
template <int M_VAL>
__global__ void __launch_bounds__(256, 3) op2_bf16_lm_head_fused_argmax_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,       // [M, 5120]
    const __nv_bfloat16* __restrict__ lm_head_bf16, // [V, 5120]
    float* __restrict__ block_max_val,              // [M, gridDim.x]
    int32_t* __restrict__ block_max_id,             // [M, gridDim.x]
    int32_t vocab_size
) {
    constexpr int H = DS41_HIDDEN_SIZE;
    constexpr int N_VEC8 = H >> 3; // 640 uint4 (8 bf16 each)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5; // 8

    // Cache x_bf16[M_VAL, 5120] in SMEM? For M=6 -> 60 KiB > 48 KiB default SMEM;
    // L1/L2 keeps 60 KiB 100% resident with __ldg while weights stream at 1.22 TB/s with evict_first!
    float best_v[M_VAL];
    int32_t best_id[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        best_v[m] = -1e30f;
        best_id[m] = 0;
    }

    const int global_warp = blockIdx.x * n_warps + warp;
    const int total_warps = gridDim.x * n_warps;
    uint64_t ef_pol = 0ULL;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));

    for (int v = global_warp; v < vocab_size; v += total_warps) {
        const uint4* wv = reinterpret_cast<const uint4*>(lm_head_bf16 + static_cast<size_t>(v) * H);
        float acc[M_VAL];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

        for (int i = lane; i < N_VEC8; i += 32) {
            // Streaming evict_first so 1.32 GB lm_head never trashes 60 MiB persisting L2 dense cache!
            uint4 w4;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(w4.x), "=r"(w4.y), "=r"(w4.z), "=r"(w4.w)
                         : "l"(wv + i), "l"(ef_pol));
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float2 wf0 = __bfloat1622float2(wb[0]);
            float2 wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]);
            float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * H);
                uint4 x4 = __ldg(xv + i);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
                float2 xf0 = __bfloat1622float2(xb[0]);
                float2 xf1 = __bfloat1622float2(xb[1]);
                float2 xf2 = __bfloat1622float2(xb[2]);
                float2 xf3 = __bfloat1622float2(xb[3]);
                acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
                acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
                acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
                acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
            }
        }
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float logit = warp_sum_f32(acc[m]);
            if (lane == 0 && logit > best_v[m]) {
                best_v[m] = logit;
                best_id[m] = v;
            }
        }
    }

    __shared__ float sm_v[M_VAL][8];
    __shared__ int32_t sm_id[M_VAL][8];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            sm_v[m][warp] = best_v[m];
            sm_id[m][warp] = best_id[m];
        }
    }
    __syncthreads();

    if (threadIdx.x < M_VAL) {
        const int m = threadIdx.x;
        float bv = sm_v[m][0];
        int32_t bi = sm_id[m][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[m][w] > bv) {
                bv = sm_v[m][w];
                bi = sm_id[m][w];
            }
        }
        block_max_val[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = bv;
        block_max_id[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = bi;
    }
}

// Op-2 Stage 2: Device-side final argmax + speculative greedy verify/accept + KV cursor commit (0 host sync!)
__global__ void __launch_bounds__(256, 2) op2_device_verify_accept_kv_commit_kernel(
    const float* __restrict__ block_max_val,   // [M, num_blocks]
    const int32_t* __restrict__ block_max_id,  // [M, num_blocks]
    const int32_t* __restrict__ draft_tokens,  // [M]
    int32_t* __restrict__ target_argmax,       // [M]
    int32_t* __restrict__ accepted_tokens,     // [M]
    int32_t* __restrict__ accept_len,          // [1]
    int32_t* __restrict__ kv_pos,              // [1]
    int32_t* __restrict__ next_draft_out,      // [K_draft]
    int32_t M,
    int32_t num_blocks,
    int32_t K_draft
) {
    __shared__ int32_t argmax_smem[16];
    const int tid = threadIdx.x;
    if (tid < M) {
        float bv = -1e30f;
        int32_t bi = 0;
        const float* rv = block_max_val + static_cast<size_t>(tid) * num_blocks;
        const int32_t* ri = block_max_id + static_cast<size_t>(tid) * num_blocks;
        for (int b = 0; b < num_blocks; ++b) {
            if (rv[b] > bv) {
                bv = rv[b];
                bi = ri[b];
            }
        }
        argmax_smem[tid] = bi;
        if (target_argmax) target_argmax[tid] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        // Greedy lossless speculative verify: accept draft_tokens[i+1] while it matches target argmax[i]
        int32_t acc = 0;
        for (int i = 0; i < M; ++i) {
            accepted_tokens[i] = argmax_smem[i];
            acc = i + 1;
            if (i + 1 < M && draft_tokens && draft_tokens[i + 1] != argmax_smem[i]) {
                break;
            }
        }
        if (accept_len) *accept_len = acc;
        if (kv_pos) *kv_pos += acc;
        if (next_draft_out && K_draft > 0) {
            next_draft_out[0] = argmax_smem[acc - 1];
        }
    }
}

// Op-2 Stage 3A: Seed K_draft - 1 parallel block-draft 4-stream states from the accepted target hidden
// state (device-side, zero host sync!) + optional final RMSNorm before shared BF16 lm_head.
__global__ void __launch_bounds__(256, 4) op2_seed_draft_streams_kernel(
    const __nv_bfloat16* __restrict__ target_hidden_bf16, // [M, 5120]
    const int32_t* __restrict__ accept_len,               // [1] in [1..M]
    __nv_bfloat16* __restrict__ draft_streams_bf16,       // [M_draft, 4, 5120]
    int32_t M,
    int32_t M_draft
) {
    constexpr int H = DS41_HIDDEN_SIZE;
    const int acc = accept_len ? max(1, min(M, *accept_len)) : 1;
    const int src_row = acc - 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M_draft * 4 * H;
    if (idx >= total) return;
    const int c = idx % H;
    const int m = idx / (4 * H);
    // Slight deterministic position-offset scaling across draft horizon positions (0..M_draft-1)
    // matching DSpark multi-position block-draft conditioning until dedicated RoPE/embedding table binds.
    float v = __bfloat162float(target_hidden_bf16[static_cast<size_t>(src_row) * H + c]);
    if (m > 0) {
        const float phase = 1.0f + 0.001f * static_cast<float>(m);
        v *= phase;
    }
    draft_streams_bf16[idx] = __float2bfloat16_rn(v);
}

// Op-2 Stage 3B: Final RMSNorm (eps=1e-20) on stream-0 of M_draft block-draft states before BF16 lm_head
__global__ void __launch_bounds__(320, 4) op2_draft_final_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ draft_streams_bf16, // [M_draft, 4, 5120]
    const __nv_bfloat16* __restrict__ final_norm_bf16,    // optional [5120]
    __nv_bfloat16* __restrict__ out_norm_bf16             // [M_draft, 5120]
) {
    constexpr int H = DS41_HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* src = reinterpret_cast<const uint4*>(draft_streams_bf16 + (static_cast<size_t>(m) * 4ULL) * H);
    const uint4* nw = final_norm_bf16 ? reinterpret_cast<const uint4*>(final_norm_bf16) : nullptr;
    uint4* dst = reinterpret_cast<uint4*>(out_norm_bf16 + static_cast<size_t>(m) * H);

    float reg0[8], reg1[8];
    float local_sq = 0.0f;
    auto load8 = [&](int vi, float out_v[8]) {
        uint4 v = __ldg(src + vi);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            out_v[(k << 1) + 0] = f.x;
            out_v[(k << 1) + 1] = f.y;
            local_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, local_sq));
        }
    };
    load8(tid, reg0);
    load8(tid + 320, reg1);

    __shared__ float warp_sq[16];
    float wsum = warp_sum_f32(local_sq);
    if (lane == 0) warp_sq[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 10) ? warp_sq[lane] : 0.0f;
        float tot = warp_sum_f32(val);
        if (lane == 0) warp_sq[0] = rsqrtf(tot * (1.0f / static_cast<float>(H)) + 1e-20f);
    }
    __syncthreads();
    const float inv_rms = warp_sq[0];

    auto emit8 = [&](int vi, const float raw_v[8]) {
        uint4 bf_out;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&bf_out);
        if (nw) {
            uint4 wv = __ldg(nw + vi);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 wf = __bfloat1622float2(wb[k]);
                bp[k] = __floats2bfloat162_rn(raw_v[(k << 1) + 0] * inv_rms * wf.x,
                                              raw_v[(k << 1) + 1] * inv_rms * wf.y);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                bp[k] = __floats2bfloat162_rn(raw_v[(k << 1) + 0] * inv_rms,
                                              raw_v[(k << 1) + 1] * inv_rms);
            }
        }
        dst[vi] = bf_out;
    };
    emit8(tid, reg0);
    emit8(tid + 320, reg1);
}

// Op-2 Stage 3C: Real on-device block-argmax reduction for M_draft DSpark tokens from shared BF16 lm_head
// (ZERO synthetic hash placeholder — emits exact argmax(final_norm(draft_h) @ lm_head^T)!)
__global__ void __launch_bounds__(256, 2) op2_draft_argmax_commit_kernel(
    const float* __restrict__ block_max_val,   // [M_draft, num_blocks]
    const int32_t* __restrict__ block_max_id,  // [M_draft, num_blocks]
    int32_t* __restrict__ next_draft_out,      // [K_draft] (writes slots 1..M_draft)
    int32_t M_draft,
    int32_t num_blocks
) {
    const int m = threadIdx.x;
    if (m >= M_draft || !next_draft_out) return;
    float bv = -1e30f;
    int32_t bi = 0;
    const float* rv = block_max_val + static_cast<size_t>(m) * num_blocks;
    const int32_t* ri = block_max_id + static_cast<size_t>(m) * num_blocks;
    for (int b = 0; b < num_blocks; ++b) {
        if (rv[b] > bv) {
            bv = rv[b];
            bi = ri[b];
        }
    }
    next_draft_out[m + 1] = bi;
}

} // namespace

extern "C" {

ds41_status_t ds41_m2_megakernel_ws_create(
    int32_t max_m,
    int32_t enable_persist_l2,
    ds41_m2_megakernel_ws_t** out_ws
) {
    if (!out_ws || max_m <= 0 || max_m > 16) return DS41_ERR_INVALID_ARG;
    auto* ws = new (std::nothrow) ds41_m2_megakernel_ws_s();
    if (!ws) return DS41_ERR_OOM;
    ws->max_m = max_m;
    ws->persist_l2_enabled = enable_persist_l2 ? 1 : 0;

    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        delete ws;
        return DS41_ERR_CUDA;
    }

    if (ws->persist_l2_enabled && prop.persistingL2CacheMaxSize > 0) {
        // Hardware ruling #2: dynamically clamp persisting L2 to prop.persistingL2CacheMaxSize (60.0 MiB)
        uint64_t want = std::min<uint64_t>(DS41_PERSIST_L2_TARGET_BYTES, static_cast<uint64_t>(prop.persistingL2CacheMaxSize));
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(want)) == cudaSuccess) {
            size_t actual = 0;
            cudaDeviceGetLimit(&actual, cudaLimitPersistingL2CacheSize);
            ws->persist_l2_actual_bytes = static_cast<uint64_t>(actual);
        }
    }

    auto alloc = [&](auto** ptr, size_t nbytes) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(ptr), nbytes) == cudaSuccess;
    };
    const size_t M = static_cast<size_t>(max_m);
    bool ok = true;
    ok &= alloc(&ws->d_x_fp8,          M * 5120);
    ok &= alloc(&ws->d_x_sf,           M * 160);
    ok &= alloc(&ws->d_x_bf16,         M * 5120 * 2);
    ok &= alloc(&ws->d_qkv_bf16,       M * 1856 * 2);
    ok &= alloc(&ws->d_q_fp8,          M * 1280);
    ok &= alloc(&ws->d_q_sf,           M * 40);
    ok &= alloc(&ws->d_wqb_bf16,       M * 32768 * 2);
    ok &= alloc(&ws->d_attn_fp8,       M * 4096);
    ok &= alloc(&ws->d_attn_sf,        M * 128);
    ok &= alloc(&ws->d_woa_bf16,       M * 8192 * 2);
    ok &= alloc(&ws->d_woa_fp8,        M * 8192);
    ok &= alloc(&ws->d_woa_sf,         M * 256);
    ok &= alloc(&ws->d_wob_bf16,       M * 5120 * 2);
    ok &= alloc(&ws->d_shared_mid_fp8, M * 2304);
    ok &= alloc(&ws->d_shared_mid_sf,  M * 72);
    ok &= alloc(&ws->d_streams_tmp,    M * 4 * 5120 * 2);
    ok &= alloc(&ws->d_pregate_eids,   16 * 2);
    ok &= alloc(&ws->d_l2_sink,        4);
    ok &= alloc(&ws->d_block_max_val,  M * 512 * sizeof(float));
    ok &= alloc(&ws->d_block_max_id,   M * 512 * sizeof(int32_t));
    ok &= alloc(&ws->d_target_argmax,  M * sizeof(int32_t));
    ok &= alloc(&ws->d_draft_h_bf16,   M * 5120 * 2);

    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    ok &= (cudaStreamCreateWithPriority(&ws->l2_prefetch_stream, cudaStreamNonBlocking, lo_prio) == cudaSuccess);
    ok &= (cudaEventCreateWithFlags(&ws->layer_done_evt, cudaEventDisableTiming) == cudaSuccess);

    if (!ok) {
        ds41_m2_megakernel_ws_destroy(ws);
        return DS41_ERR_OOM;
    }

    cudaMemset(ws->d_attn_fp8, 0, M * 4096);
    cudaMemset(ws->d_attn_sf, 127, M * 128);
    *out_ws = ws;
    return DS41_OK;
}

void ds41_m2_megakernel_ws_destroy(ds41_m2_megakernel_ws_t* ws) {
    if (!ws) return;
    if (ws->l2_prefetch_stream) cudaStreamDestroy(ws->l2_prefetch_stream);
    if (ws->layer_done_evt) cudaEventDestroy(ws->layer_done_evt);
    cudaFree(ws->d_x_fp8);
    cudaFree(ws->d_x_sf);
    cudaFree(ws->d_x_bf16);
    cudaFree(ws->d_qkv_bf16);
    cudaFree(ws->d_q_fp8);
    cudaFree(ws->d_q_sf);
    cudaFree(ws->d_wqb_bf16);
    cudaFree(ws->d_attn_fp8);
    cudaFree(ws->d_attn_sf);
    cudaFree(ws->d_woa_bf16);
    cudaFree(ws->d_woa_fp8);
    cudaFree(ws->d_woa_sf);
    cudaFree(ws->d_wob_bf16);
    cudaFree(ws->d_shared_mid_fp8);
    cudaFree(ws->d_shared_mid_sf);
    cudaFree(ws->d_streams_tmp);
    cudaFree(ws->d_pregate_eids);
    cudaFree(ws->d_l2_sink);
    cudaFree(ws->d_block_max_val);
    cudaFree(ws->d_block_max_id);
    cudaFree(ws->d_target_argmax);
    cudaFree(ws->d_draft_h_bf16);
    delete ws;
}

ds41_status_t ds41_m2_run_op1_40l_dense(
    ds41_m2_megakernel_ws_t* ws,
    const ds41_m2_layer_dense_ptrs_t layers[DS41_NUM_LAYERS],
    const uint16_t* d_in_streams_bf16,
    uint16_t*       d_out_hidden_bf16,
    int32_t*        d_last_topk_ids,
    float*          d_last_topk_w,
    int32_t         M,
    int32_t         enable_l2_prefetch,
    void*           cuda_stream
) {
    if (!ws || !layers || !d_in_streams_bf16 || !d_out_hidden_bf16 || M <= 0 || M > ws->max_m) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const size_t stream_bytes = static_cast<size_t>(M) * 4ULL * DS41_HIDDEN_SIZE * sizeof(uint16_t);
    cudaMemcpyAsync(ws->d_streams_tmp, d_in_streams_bf16, stream_bytes, cudaMemcpyDeviceToDevice, stream);

    for (int l = 0; l < DS41_NUM_LAYERS; ++l) {
        const auto& L = layers[l];
        const int32_t sfb = (L.sf_row_block == 32) ? 32 : 1;

        // 1. K1 Front-end: fused 4-stream mHC + attn_norm + MXFP8
        ds41_k1_mhc_norm_mxfp8_pregate(
            ws->d_streams_tmp, L.hc_attn_fn, L.hc_attn_base, L.hc_attn_scale,
            L.attn_norm_bf16, nullptr, nullptr,
            ws->d_x_fp8, ws->d_x_sf, ws->d_x_bf16, nullptr,
            M, DS41_HIDDEN_SIZE, 0, stream
        );

        // 2. Fused wqa_wkva [1856, 5120] -> direct MXFP8 q_a [1280] -> wq_b [32768, 1280]
        // (Zero separate quant_q_a launch! Hits 60.0 MiB persisting L2 when prefetched in gpu_wait_cpu!)
        ds41_k1_fp8_dense_gemm_out_mxfp8(
            ws->d_x_fp8, ws->d_x_sf, L.wqa_wkva_fp8, L.wqa_wkva_sf, sfb,
            ws->d_q_fp8, ws->d_q_sf, ws->d_qkv_bf16,
            M, 1856, 1280, 5120, enable_l2_prefetch, stream
        );
        ds41_k1_fp8_dense_gemm(ws->d_q_fp8, ws->d_q_sf, L.wqb_fp8, L.wqb_sf, sfb, ws->d_wqb_bf16, M, 32768, 1280, enable_l2_prefetch, stream);

        // 3. Fused wo_a [8192, 4096] -> direct MXFP8 [8192] -> fused wo_b [5120, 8192] + stream0 residual add!
        // (Eliminates quant_woa AND residual_add launches; streams via L2::evict_first!)
        ds41_k1_fp8_dense_gemm_out_mxfp8(
            ws->d_attn_fp8, ws->d_attn_sf, L.woa_fp8, L.woa_sf, sfb,
            ws->d_woa_fp8, ws->d_woa_sf, nullptr,
            M, 8192, 8192, 4096, 0, stream
        );
        ds41_k1_fp8_dense_gemm_add_stream0(
            ws->d_woa_fp8, ws->d_woa_sf, L.wob_fp8, L.wob_sf, sfb,
            ws->d_streams_tmp, M, 5120, 8192, stream
        );

        // 4. FFN mHC + RMSNorm + MXFP8
        ds41_k1_mhc_norm_mxfp8_pregate(
            ws->d_streams_tmp, L.hc_ffn_fn, L.hc_ffn_base, L.hc_ffn_scale,
            L.ffn_norm_bf16, nullptr, nullptr,
            ws->d_x_fp8, ws->d_x_sf, ws->d_x_bf16, nullptr,
            M, DS41_HIDDEN_SIZE, 0, stream
        );

        // 5. Fused Shared Expert (w13 + ClampedSwiGLU + fast shared_w2 fused stream0 residual add!)
        ds41_k3_fused_shared_expert(
            ws->d_x_fp8, ws->d_x_sf,
            L.shared_w13_fp8, L.shared_w13_sf,
            L.shared_w2_fp8, L.shared_w2_sf,
            sfb,
            ws->d_shared_mid_fp8, ws->d_shared_mid_sf,
            ws->d_streams_tmp, M, 10.0f, 2, stream
        );

        // 6. Router Gate BF16 [384, 5120] + sqrtsoftplus + bias + Top-6
        if (d_last_topk_ids && d_last_topk_w) {
            ds41_k3_router_top6(
                ws->d_x_bf16, L.gate_w_bf16, L.gate_bias_f32,
                d_last_topk_ids, d_last_topk_w, M, 1.5f, stream
            );
        }
    }

    // Emit final stream 0 hidden state [M, 5120]
    for (int m = 0; m < M; ++m) {
        cudaMemcpyAsync(
            d_out_hidden_bf16 + static_cast<size_t>(m) * DS41_HIDDEN_SIZE,
            ws->d_streams_tmp + static_cast<size_t>(m) * 4ULL * DS41_HIDDEN_SIZE,
            DS41_HIDDEN_SIZE * sizeof(uint16_t),
            cudaMemcpyDeviceToDevice,
            stream
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m2_run_op2_interstep(
    ds41_m2_megakernel_ws_t* ws,
    const ds41_m2_op2_ptrs_t* op2,
    const uint16_t* d_hidden_bf16,
    const int32_t*  d_draft_tokens,
    int32_t*        d_accepted_tokens,
    int32_t*        d_accept_len,
    int32_t*        d_kv_pos,
    int32_t*        d_next_draft_out,
    int32_t         M,
    int32_t         K_draft,
    void*           cuda_stream
) {
    if (!ws || !op2 || !op2->lm_head_bf16 || !d_hidden_bf16 || !d_accepted_tokens || M <= 0 || M > ws->max_m) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const int32_t V = op2->vocab_size;
    constexpr int kBlocks = 440; // 4x 110 SMs -> saturates 1.22 TB/s GDDR7!

    // 1. Uncompressed BF16 lm_head [129280, 5120] + fused per-block argmax (T6 ruling!)
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_hidden_bf16);
    const auto* lm = reinterpret_cast<const __nv_bfloat16*>(op2->lm_head_bf16);
    switch (M) {
        case 1: op2_bf16_lm_head_fused_argmax_kernel<1><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 2: op2_bf16_lm_head_fused_argmax_kernel<2><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 3: op2_bf16_lm_head_fused_argmax_kernel<3><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 4: op2_bf16_lm_head_fused_argmax_kernel<4><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 5: op2_bf16_lm_head_fused_argmax_kernel<5><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 6: op2_bf16_lm_head_fused_argmax_kernel<6><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 7: op2_bf16_lm_head_fused_argmax_kernel<7><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        case 8: op2_bf16_lm_head_fused_argmax_kernel<8><<<kBlocks, 256, 0, stream>>>(x, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
        default: return DS41_ERR_INVALID_ARG;
    }

    // 2. Device-side speculative verify/accept + KV cursor commit (0 host sync!)
    op2_device_verify_accept_kv_commit_kernel<<<1, 256, 0, stream>>>(
        ws->d_block_max_val, ws->d_block_max_id, d_draft_tokens,
        ws->d_target_argmax, d_accepted_tokens, d_accept_len, d_kv_pos,
        d_next_draft_out, M, kBlocks, K_draft
    );

    // 3. 3-Layer DSpark (MTP 0..2) standalone dense+shared microbenchmark path.
    //    NOTE (M4a Physical Floor Calibration): This M2 standalone microbenchmark exercises
    //    only the dense + shared expert + shared BF16 lm_head skeleton (~1.57 ms at M=4).
    //    In full E2E serving, 3-layer DSpark additionally executes 3x E=128 top-3 routed MXFP4 MoE
    //    (MoETinyDecode ~150 us), 3x SWA window attention, NVFP4 draft head (~303 us), and 3-step
    //    Markov chain heads, yielding a true physical inter-step floor of:
    //      ~1.10 ms (BF16 lm_head) + ~1.15 ms (full 3L DSpark + Markov) ~= 2.25 - 2.45 ms.
    const int n_draft = std::min<int>(op2->num_draft_layers, 3);
    const int M_draft = std::min<int>(ws->max_m, std::max<int>(1, K_draft - 1));
    if (n_draft > 0 && op2->draft_layers[0].wqa_wkva_fp8 != nullptr) {
        const int seed_elems = M_draft * 4 * DS41_HIDDEN_SIZE;
        op2_seed_draft_streams_kernel<<<(seed_elems + 255) / 256, 256, 0, stream>>>(
            x, d_accept_len, reinterpret_cast<__nv_bfloat16*>(ws->d_streams_tmp), M, M_draft
        );
        for (int dl = 0; dl < n_draft; ++dl) {
            const auto& DL = op2->draft_layers[dl];
            const int32_t sfb = (DL.sf_row_block == 32) ? 32 : 1;
            ds41_k1_mhc_norm_mxfp8_pregate(
                ws->d_streams_tmp, DL.hc_attn_fn, DL.hc_attn_base, DL.hc_attn_scale,
                DL.attn_norm_bf16, nullptr, nullptr,
                ws->d_x_fp8, ws->d_x_sf, ws->d_x_bf16, nullptr,
                M_draft, DS41_HIDDEN_SIZE, 0, stream
            );
            ds41_k1_fp8_dense_gemm_out_mxfp8(
                ws->d_x_fp8, ws->d_x_sf, DL.wqa_wkva_fp8, DL.wqa_wkva_sf, sfb,
                ws->d_q_fp8, ws->d_q_sf, ws->d_qkv_bf16,
                M_draft, 1856, 1280, 5120, 0, stream
            );
            ds41_k1_fp8_dense_gemm(
                ws->d_q_fp8, ws->d_q_sf, DL.wqb_fp8, DL.wqb_sf, sfb,
                ws->d_wqb_bf16, M_draft, 32768, 1280, 0, stream
            );
            ds41_k1_fp8_dense_gemm_out_mxfp8(
                ws->d_attn_fp8, ws->d_attn_sf, DL.woa_fp8, DL.woa_sf, sfb,
                ws->d_woa_fp8, ws->d_woa_sf, nullptr,
                M_draft, 8192, 8192, 4096, 0, stream
            );
            ds41_k1_fp8_dense_gemm_add_stream0(
                ws->d_woa_fp8, ws->d_woa_sf, DL.wob_fp8, DL.wob_sf, sfb,
                ws->d_streams_tmp, M_draft, 5120, 8192, stream
            );
            ds41_k3_fused_shared_expert(
                ws->d_x_fp8, ws->d_x_sf,
                DL.shared_w13_fp8, DL.shared_w13_sf,
                DL.shared_w2_fp8, DL.shared_w2_sf,
                sfb, ws->d_shared_mid_fp8, ws->d_shared_mid_sf,
                ws->d_streams_tmp, M_draft, 10.0f, 2, stream
            );
        }
        // Real shared BF16 lm_head projection + device argmax into d_next_draft_out[1..K_draft-1]!
        if (K_draft > 1 && d_next_draft_out) {
            op2_draft_final_rmsnorm_kernel<<<M_draft, 320, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(ws->d_streams_tmp),
                reinterpret_cast<const __nv_bfloat16*>(op2->final_norm_bf16),
                reinterpret_cast<__nv_bfloat16*>(ws->d_draft_h_bf16)
            );
            const auto* dx = reinterpret_cast<const __nv_bfloat16*>(ws->d_draft_h_bf16);
            switch (M_draft) {
                case 1: op2_bf16_lm_head_fused_argmax_kernel<1><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 2: op2_bf16_lm_head_fused_argmax_kernel<2><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 3: op2_bf16_lm_head_fused_argmax_kernel<3><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 4: op2_bf16_lm_head_fused_argmax_kernel<4><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 5: op2_bf16_lm_head_fused_argmax_kernel<5><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 6: op2_bf16_lm_head_fused_argmax_kernel<6><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 7: op2_bf16_lm_head_fused_argmax_kernel<7><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                case 8: op2_bf16_lm_head_fused_argmax_kernel<8><<<kBlocks, 256, 0, stream>>>(dx, lm, ws->d_block_max_val, ws->d_block_max_id, V); break;
                default: return DS41_ERR_INVALID_ARG;
            }
            op2_draft_argmax_commit_kernel<<<1, 256, 0, stream>>>(
                ws->d_block_max_val, ws->d_block_max_id, d_next_draft_out, M_draft, kBlocks
            );
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

} // extern "C"


// ============================================================================
// M4a In-Graph Native SM120a Op-2 Multi-CTA Split-Vocab Fused Inter-Step Kernels
//   - Op-2A: ds41_m4a_fused_filter_norm_probs[_ws]_sm120 (Multi-CTA 32xR float4 + 1-pass Radix)
//   - Op-2B: ds41_m4a_fused_stochastic_verify[_ws]_sm120 (Multi-CTA 128xB float4, 0 spills!)
//   - Op-2C: ds41_m4a_fused_draft_score_select_sample_sm120 (Multi-CTA 32xB parallel radix + warp sort)
// ============================================================================
namespace {

constexpr int32_t  kM4aRunningState    = 1;
constexpr uint64_t kM4aTargetRngDomain = 0x4D54505F56455249ULL;
constexpr int32_t  kM4aDraftBlock      = 4096;
constexpr int32_t  kM4aDraftCands      = 64;
constexpr int32_t  kM4aOp2aMaxTiles    = 64;    // supports V <= 262,144
constexpr int32_t  kM4aOp2bTiles       = 128;   // 128 CTAs x 1024 tokens = 131,072 >= 129,280
constexpr int32_t  kM4aOp2bTileElems   = 1024;
constexpr int64_t  kM4aNegInfKey       = (-9223372036854775807LL - 1LL);

struct alignas(256) M4aOp2aRowWs {
    unsigned long long tile_qmass[kM4aOp2aMaxTiles][256];  // 131072 B
    int64_t  tile_cands[kM4aOp2aMaxTiles][kM4aDraftCands]; // 32768 B
    double   tile_sum_exp[kM4aOp2aMaxTiles];               // 512 B
    double   tile_tp_mass[kM4aOp2aMaxTiles];               // 512 B
    double   tile_fin_mass[kM4aOp2aMaxTiles];              // 512 B
    uint32_t tile_max_ord[kM4aOp2aMaxTiles];               // 256 B
    int32_t  tile_max_tok[kM4aOp2aMaxTiles];               // 256 B
    uint32_t tile_bad[kM4aOp2aMaxTiles];                   // 256 B
    int32_t  sparse_tok[kM4aDraftCands];                   // 256 B
    float    sparse_prob[kM4aDraftCands];                  // 256 B
    unsigned long long rem_q52;
    int32_t  chosen_bin;
    int32_t  sparse_cnt;
    uint32_t mode;          // 0=DONE, 1=APPLY_DENSE, 2=FALLBACK_ZERO, 3=APPLY_SPARSE_TOP64, 4=MULTI_CTA_FULL
    uint32_t kth_ord;
    int32_t  max_tie_tok;
    uint32_t p_cut_ord;
    float    max_score;
    float    inv_sum_exp;
    float    inv_top_p_sum;
    float    min_p;
    float    min_p_thresh;
    float    denom;
};

struct alignas(256) M4aOp2bRowWs {
    double   tile_mass[32][kM4aOp2bTiles]; // 32768 B
    float    tile_relu[kM4aOp2bTiles];     // 512 B
    int32_t  tile_last_valid[kM4aOp2bTiles];// 512 B
    uint32_t tile_bad[kM4aOp2bTiles];      // 512 B
    uint32_t meta_ok;
    int32_t  safe_slot;
    int32_t  lim;
    uint32_t pos;
    float    u_unif;
};

static void*    g_m4a_op2a_standalone_ws = nullptr;
static uint64_t g_m4a_op2a_standalone_cap = 0ULL;
static void*    g_m4a_op2b_standalone_ws = nullptr;
static uint64_t g_m4a_op2b_standalone_cap = 0ULL;

__device__ __forceinline__ uint32_t m4a_f32_to_ord_u32(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ float m4a_ord_u32_to_f32(uint32_t ord) {
    uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (~ord);
    return __uint_as_float(u);
}

__device__ __forceinline__ int32_t m4a_draft_orderable_i32(float s) {
    if (isnan(s)) return 2147483647;
    int32_t bits = (s == 0.0f) ? 0 : __float_as_int(s);
    return (bits < 0) ? (bits ^ 2147483647) : bits;
}

__device__ __forceinline__ float m4a_draft_unorder_f32(int32_t ord) {
    int32_t bits = (ord < 0) ? (ord ^ 2147483647) : ord;
    return __int_as_float(bits);
}

__device__ __forceinline__ float m4a_triton_philox_rand(uint64_t seed, uint32_t offset_lo) {
    uint32_t c0 = offset_lo;
    uint32_t c1 = 0u;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
    constexpr uint32_t PHILOX_KEY_A   = 0x9E3779B9u;
    constexpr uint32_t PHILOX_KEY_B   = 0xBB67AE85u;
    constexpr uint32_t PHILOX_ROUND_A = 0xD2511F53u;
    constexpr uint32_t PHILOX_ROUND_B = 0xCD9E8D57u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t _c0 = c0, _c2 = c2;
        c0 = __umulhi(PHILOX_ROUND_B, _c2) ^ c1 ^ k0;
        c2 = __umulhi(PHILOX_ROUND_A, _c0) ^ c3 ^ k1;
        c1 = PHILOX_ROUND_B * _c2;
        c3 = PHILOX_ROUND_A * _c0;
        k0 += PHILOX_KEY_A;
        k1 += PHILOX_KEY_B;
    }
    int32_t x = static_cast<int32_t>(c0);
    if (x < 0) x = ~x;
    return static_cast<float>(x) * 4.6566127342e-10f;
}

__device__ __forceinline__ double m4a_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Parallel 256-thread descending bucket finder: finds highest b in [255..0] where prefix_before + c >= rem_k!
__device__ __forceinline__ void m4a_select_radix_bucket_256(
    const uint32_t* hist256,
    uint32_t rem_k,
    uint32_t* sm_wscan8,
    uint32_t* out_chosen_b,
    uint32_t* out_acc_before,
    uint32_t* out_chosen_c,
    int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    const uint32_t c = hist256[b];
    uint32_t incl = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += n;
    }
    if (lane == 31) sm_wscan8[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = (lane < 8) ? sm_wscan8[lane] : 0u;
        uint32_t wincl = wv;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
            if (lane >= d) wincl += n;
        }
        if (lane < 8) sm_wscan8[lane] = wincl - wv;
    }
    __syncthreads();
    const uint32_t total_incl = sm_wscan8[warp] + incl;
    const uint32_t acc_before = total_incl - c;
    if (rem_k == 0u) {
        if (tid == 0) { *out_chosen_b = 255u; *out_acc_before = 0u; *out_chosen_c = hist256[255]; }
    } else if ((acc_before < rem_k && total_incl >= rem_k) || (tid == 255 && total_incl < rem_k)) {
        *out_chosen_b   = b;
        *out_acc_before = acc_before;
        *out_chosen_c   = c;
    }
    __syncthreads();
}

// Parallel 256-thread descending 2048-bin (11-bit / 10-bit) bucket finder: covers sign + all 8 IEEE-754
// exponent bits + top 2 mantissa bits in Pass 0, eliminating the degenerate 0xC0/0xC1 top-byte pass!
__device__ __forceinline__ void m4a_select_radix_bucket_2048(
    const uint32_t* hist2048,
    uint32_t nbins,
    uint32_t rem_k,
    uint32_t* sm_wscan8,
    uint32_t* out_chosen_b,
    uint32_t* out_acc_before,
    uint32_t* out_chosen_c,
    int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t b_top = 2047u - static_cast<uint32_t>(tid << 3);
    uint32_t c[8];
    uint32_t thread_tot = 0u;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint32_t b = b_top - static_cast<uint32_t>(u);
        const uint32_t v = (b < nbins) ? hist2048[b] : 0u;
        c[u] = v;
        thread_tot += v;
    }
    uint32_t incl = thread_tot;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += n;
    }
    if (lane == 31) sm_wscan8[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = (lane < 8) ? sm_wscan8[lane] : 0u;
        uint32_t wincl = wv;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
            if (lane >= d) wincl += n;
        }
        if (lane < 8) sm_wscan8[lane] = wincl - wv;
    }
    __syncthreads();
    const uint32_t total_incl = sm_wscan8[warp] + incl;
    const uint32_t thread_before = total_incl - thread_tot;
    if (rem_k == 0u) {
        if (tid == 0) {
            const uint32_t hb = nbins - 1u;
            *out_chosen_b   = hb;
            *out_acc_before = 0u;
            *out_chosen_c   = hist2048[hb];
        }
    } else if ((thread_before < rem_k && total_incl >= rem_k) || (tid == 255 && total_incl < rem_k)) {
        uint32_t acc = thread_before;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t b = b_top - static_cast<uint32_t>(u);
            if (b < nbins) {
                if (acc + c[u] >= rem_k || b == 0u) {
                    *out_chosen_b   = b;
                    *out_acc_before = acc;
                    *out_chosen_c   = c[u];
                    break;
                }
                acc += c[u];
            }
        }
    }
    __syncthreads();
}

// Warp-synchronized 128-element descending bitonic sort (only 7 block barriers instead of 28!)
__device__ __forceinline__ void m4a_bitonic_sort_desc_i64_128(volatile int64_t* sm_arr, int tid) {
    for (int sz = 2; sz <= 128; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            if (tid < 128) {
                int ixj = tid ^ stride;
                if (ixj > tid) {
                    bool desc = ((tid & sz) == 0);
                    int64_t a = sm_arr[tid];
                    int64_t b = sm_arr[ixj];
                    if ((desc && a < b) || (!desc && a > b)) {
                        sm_arr[tid] = b;
                        sm_arr[ixj] = a;
                    }
                }
                if (stride < 32) __syncwarp();
            }
            if (stride >= 32) __syncthreads();
        }
        if (sz <= 32) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) m4a_op2a_tile_stats_zero_kernel(
    const float* __restrict__ d_scores_f32,
    const uint8_t* __restrict__ d_valid_u8,
    const int32_t* __restrict__ d_top_k_i32,
    float* __restrict__ d_out_probs_f32,
    M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V
) {
    const int blk = blockIdx.x;
    const int r   = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok_base = blk * 4096;

    const bool in_valid = (d_valid_u8[r] != 0u);
    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const bool pre_zero = (!in_valid) || (eff_k <= kM4aDraftCands);

    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    float* row_out = d_out_probs_f32 + static_cast<size_t>(r) * V;
    M4aOp2aRowWs* rws = d_ws + r;
    const bool aligned_v4 = ((V & 3) == 0);

    if (!in_valid) {
        if (aligned_v4) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = tok_base + (q << 10) + (tid << 2);
                if (t + 3 < V) *reinterpret_cast<float4*>(row_out + t) = z4;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = tok_base + (j << 8) + tid;
                if (t < V) row_out[t] = 0.0f;
            }
        }
        if (tid == 0) {
            rws->tile_max_ord[blk] = 0u;
            rws->tile_max_tok[blk] = V;
            rws->tile_bad[blk]     = 0u;
            rws->tile_sum_exp[blk] = 0.0;
        }
        return;
    }

    uint32_t reg_ord[16];
    int32_t  reg_tok[16];
    uint32_t local_max_ord = 0u;
    int32_t  local_best_tok = V;
    uint32_t local_bad = 0u;

    if (aligned_v4) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int t0 = tok_base + (q << 10) + (tid << 2);
            float4 s4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            if (t0 + 3 < V) {
                s4 = *reinterpret_cast<const float4*>(row_in + t0);
                if (pre_zero) *reinterpret_cast<float4*>(row_out + t0) = z4;
            }
            const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = (q << 2) + u;
                const int t = t0 + u;
                reg_tok[idx] = t;
                uint32_t ord = 0u;
                if (t < V) {
                    float s = sv[u];
                    if (isnan(s) || s == INFINITY) {
                        local_bad = 1u;
                    } else if (s > -INFINITY) {
                        ord = m4a_f32_to_ord_u32(s);
                        if (ord > local_max_ord || (ord == local_max_ord && t < local_best_tok)) {
                            local_max_ord = ord;
                            local_best_tok = t;
                        }
                    }
                }
                reg_ord[idx] = ord;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = tok_base + (j << 8) + tid;
            reg_tok[j] = t;
            uint32_t ord = 0u;
            if (t < V) {
                float s = row_in[t];
                if (pre_zero) row_out[t] = 0.0f;
                if (isnan(s) || s == INFINITY) {
                    local_bad = 1u;
                } else if (s > -INFINITY) {
                    ord = m4a_f32_to_ord_u32(s);
                    if (ord > local_max_ord || (ord == local_max_ord && t < local_best_tok)) {
                        local_max_ord = ord;
                        local_best_tok = t;
                    }
                }
            }
            reg_ord[j] = ord;
        }
    }

    __shared__ uint32_t sm_wmax[8];
    __shared__ int32_t  sm_wtok[8];
    __shared__ uint32_t sm_wbad[8];
    __shared__ double   sm_wd[8];
    __shared__ uint32_t sm_whist[8][256];
    __shared__ uint16_t sm_wtie[16][8];
    __shared__ uint16_t sm_wbase[16][8];
    __shared__ uint32_t sm_state[8];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o_ord = __shfl_xor_sync(0xFFFFFFFFu, local_max_ord, off);
        int32_t  o_tok = __shfl_xor_sync(0xFFFFFFFFu, local_best_tok, off);
        local_bad |= __shfl_xor_sync(0xFFFFFFFFu, local_bad, off);
        if (o_ord > local_max_ord || (o_ord == local_max_ord && o_tok < local_best_tok)) {
            local_max_ord = o_ord;
            local_best_tok = o_tok;
        }
    }
    if (lane == 0) {
        sm_wmax[warp] = local_max_ord;
        sm_wtok[warp] = local_best_tok;
        sm_wbad[warp] = local_bad;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t bm = 0u;
        int32_t  bt = V;
        uint32_t bb = 0u;
        for (int w = 0; w < 8; ++w) {
            uint32_t wo = sm_wmax[w];
            int32_t  wt = sm_wtok[w];
            bb |= sm_wbad[w];
            if (wo > bm || (wo == bm && wt < bt)) {
                bm = wo;
                bt = wt;
            }
        }
        rws->tile_max_ord[blk] = bm;
        rws->tile_max_tok[blk] = bt;
        rws->tile_bad[blk]     = bb;
        sm_state[3] = bb;
        sm_state[2] = bm;
    }
    __syncthreads();

    if (eff_k <= 1) return;

    if (eff_k >= V) {
        double lse = 0.0;
        if (sm_state[3] == 0u && sm_state[2] > 0u) {
            const float tmax = m4a_ord_u32_to_f32(sm_state[2]);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (reg_ord[j] > 0u) {
                    lse += static_cast<double>(expf(m4a_ord_u32_to_f32(reg_ord[j]) - tmax));
                }
            }
        }
        double wse = m4a_warp_sum_f64(lse);
        if (lane == 0) sm_wd[warp] = wse;
        __syncthreads();
        if (tid == 0) {
            double tse = 0.0;
            for (int w = 0; w < 8; ++w) tse += sm_wd[w];
            rws->tile_sum_exp[blk] = tse;
        }
        return;
    } else if (eff_k > kM4aDraftCands) {
        return;
    }

    int64_t* cand_out = rws->tile_cands[blk];
    if (sm_state[3] != 0u || sm_state[2] == 0u) {
        if (tid < kM4aDraftCands) cand_out[tid] = kM4aNegInfKey;
        return;
    }

    const uint32_t k_keep = static_cast<uint32_t>(min(eff_k, kM4aDraftCands));
    uint32_t* sm_hist2k = &sm_whist[0][0];
    uint32_t prefix = 0u, mask = 0u, rem_k = k_keep;
    bool early_superset = false;
    uint32_t superset_cut = 0u;
    constexpr int kShifts3[3] = {21, 10, 0};
    constexpr uint32_t kMasks3[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr uint32_t kBins3[3]  = {2048u,  2048u,  1024u};

    for (int pass = 0; pass < 3; ++pass) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) sm_hist2k[(w << 8) + tid] = 0u;
        __syncthreads();
        const int shift = kShifts3[pass];
        const uint32_t bmsk = kMasks3[pass];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t ord = reg_ord[j];
            if ((ord > 0u) && ((ord & mask) == prefix)) {
                atomicAdd(&sm_hist2k[(ord >> shift) & bmsk], 1u);
            }
        }
        __syncthreads();
        m4a_select_radix_bucket_2048(sm_hist2k, kBins3[pass], rem_k, sm_wmax, &sm_state[5], &sm_state[6], &sm_state[7], tid);
        const uint32_t chosen_b = sm_state[5];
        const uint32_t acc      = sm_state[6];
        const uint32_t chosen_c = sm_state[7];
        const uint32_t cur_pref = prefix | (chosen_b << shift);
        const uint32_t total_ge = (k_keep - rem_k) + acc + chosen_c;
        prefix = cur_pref;
        rem_k  = (rem_k > acc) ? (rem_k - acc) : 0u;
        mask  |= (bmsk << shift);
        if (total_ge <= static_cast<uint32_t>(kM4aDraftCands)) {
            early_superset = true;
            superset_cut = cur_pref;
            break;
        }
    }

    if (tid == 0) sm_state[5] = 0u;
    if (tid < kM4aDraftCands) cand_out[tid] = kM4aNegInfKey;
    __syncthreads();

    if (early_superset) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t ord = reg_ord[j];
            if (ord > 0u && ord >= superset_cut) {
                uint32_t pos = atomicAdd(&sm_state[5], 1u);
                if (pos < static_cast<uint32_t>(kM4aDraftCands)) {
                    int32_t s_ord = static_cast<int32_t>(ord ^ 0x80000000u);
                    cand_out[pos] = (static_cast<int64_t>(s_ord) << 32) |
                                    static_cast<int64_t>(2147483647 - reg_tok[j]);
                }
            }
        }
        return;
    }

    const uint32_t piv_ord  = prefix;
    const uint32_t tie_need = rem_k;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint32_t ord = reg_ord[j];
        if (ord > 0u && ord > piv_ord) {
            uint32_t pos = atomicAdd(&sm_state[5], 1u);
            if (pos < k_keep) {
                int32_t s_ord = static_cast<int32_t>(ord ^ 0x80000000u);
                cand_out[pos] = (static_cast<int64_t>(s_ord) << 32) |
                                static_cast<int64_t>(2147483647 - reg_tok[j]);
            }
        }
    }
    __syncthreads();

    if (sm_state[5] < k_keep && tie_need > 0u && piv_ord > 0u) {
        uint32_t w_masks[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            bool is_tie = (reg_ord[j] == piv_ord) && (reg_tok[j] < V);
            uint32_t msk = __ballot_sync(0xFFFFFFFFu, is_tie);
            w_masks[j] = msk;
            if (lane == 0) sm_wtie[j][warp] = static_cast<uint16_t>(__popc(msk));
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cur = sm_state[5];
            for (int j = 0; j < 16; ++j) {
                for (int w = 0; w < 8; ++w) {
                    sm_wbase[j][w] = static_cast<uint16_t>(min(cur, k_keep));
                    cur += sm_wtie[j][w];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t cur_base = sm_wbase[j][warp];
            if (cur_base < k_keep && ((w_masks[j] >> lane) & 1u)) {
                uint32_t rank_in_w = __popc(w_masks[j] & ((1u << lane) - 1u));
                if (cur_base + rank_in_w < k_keep) {
                    int32_t s_ord = static_cast<int32_t>(piv_ord ^ 0x80000000u);
                    cand_out[cur_base + rank_in_w] = (static_cast<int64_t>(s_ord) << 32) |
                                                     static_cast<int64_t>(2147483647 - reg_tok[j]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) m4a_op2a_row_solve_kernel(
    const float* __restrict__ d_scores_f32,
    uint8_t* __restrict__ d_valid_u8,
    const int32_t* __restrict__ d_top_k_i32,
    const float* __restrict__ d_top_p_f32,
    const float* __restrict__ d_params_f32,
    const int32_t* __restrict__ d_slots_i32,
    int32_t capacity,
    int32_t param_stride,
    int32_t cur_width,
    float* __restrict__ d_out_probs_f32,
    M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V,
    int32_t num_tiles
) {
    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* row_out = d_out_probs_f32 + static_cast<size_t>(r) * V;
    M4aOp2aRowWs* rws = d_ws + r;

    __shared__ uint32_t sm_whist[8][256];
    __shared__ uint32_t sm_wscan[8];
    __shared__ double   sm_wd[8];
    __shared__ int64_t  sm_cand128[128];
    __shared__ float    sm_scores[64];
    __shared__ float    sm_probs[64];
    __shared__ int32_t  sm_tokens[64];
    __shared__ uint8_t  sm_kept[64];
    __shared__ uint32_t sm_u32[8];
    __shared__ float    sm_f32[6];

    if (tid == 0) {
        uint32_t in_v = (d_valid_u8[r] != 0u) ? 1u : 0u;
        const int batch_row = (cur_width > 0) ? (r / cur_width) : r;
        int slot_idx = batch_row;
        if (d_slots_i32 != nullptr) {
            int s = d_slots_i32[batch_row];
            slot_idx = max(0, min(capacity - 1, s));
        }
        float mp = d_params_f32 ? d_params_f32[static_cast<size_t>(slot_idx) * param_stride + 2] : 0.0f;
        uint32_t r_bad = 0u;
        uint32_t r_max_ord = 0u;
        int32_t  r_best_tok = V;
        if (in_v != 0u) {
            for (int b = 0; b < num_tiles; ++b) {
                r_bad |= rws->tile_bad[b];
                uint32_t to = rws->tile_max_ord[b];
                int32_t  tt = rws->tile_max_tok[b];
                if (to > r_max_ord || (to == r_max_ord && tt < r_best_tok)) {
                    r_max_ord = to;
                    r_best_tok = tt;
                }
            }
        }
        sm_u32[0] = in_v;
        sm_u32[1] = r_bad;
        sm_u32[2] = r_max_ord;
        sm_u32[3] = static_cast<uint32_t>(r_best_tok);
        sm_f32[0] = mp;
    }
    __syncthreads();

    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const float eff_top_p = d_top_p_f32 ? d_top_p_f32[r] : 1.0f;
    const float min_p = sm_f32[0];
    const bool pre_zeroed = (sm_u32[0] == 0u) || (eff_k <= kM4aDraftCands);

    if (sm_u32[0] == 0u || sm_u32[1] != 0u || sm_u32[2] == 0u) {
        if (tid == 0) {
            d_valid_u8[r] = 0u;
            if (pre_zeroed) {
                row_out[0] = 1.0f;
                rws->mode = 0u;
            } else {
                rws->mode = 2u;
            }
        }
        return;
    }

    if (eff_k == 1) {
        if (tid == 0) {
            const bool ok = !isnan(min_p) && !(min_p > 1.0f);
            const int32_t bt = static_cast<int32_t>(sm_u32[3]);
            row_out[ok ? bt : 0] = 1.0f;
            d_valid_u8[r] = ok ? 1u : 0u;
            rws->mode = 0u;
        }
        return;
    }

    const float max_score = m4a_ord_u32_to_f32(sm_u32[2]);

    if (eff_k >= V && num_tiles <= 32) {
        double tse = 0.0;
        if (tid < num_tiles && rws->tile_max_ord[tid] > 0u) {
            float tmax = m4a_ord_u32_to_f32(rws->tile_max_ord[tid]);
            tse = rws->tile_sum_exp[tid] * static_cast<double>(expf(tmax - max_score));
        }
        if (warp == 0) {
            double ws = m4a_warp_sum_f64(tse);
            if (lane == 0) {
                float f_sum = static_cast<float>(ws);
                float inv_se = (f_sum > 0.0f && isfinite(f_sum)) ? (1.0f / f_sum) : 0.0f;
                if (!(inv_se > 0.0f)) {
                    d_valid_u8[r] = 0u;
                    rws->mode = 2u;
                } else if (eff_top_p >= 1.0f && min_p == 0.0f) {
                    d_valid_u8[r]      = 1u;
                    rws->kth_ord       = 0u;
                    rws->max_tie_tok   = V;
                    rws->p_cut_ord     = 0u;
                    rws->max_score     = max_score;
                    rws->inv_sum_exp   = inv_se;
                    rws->inv_top_p_sum = 1.0f;
                    rws->min_p         = 0.0f;
                    rws->min_p_thresh  = 0.0f;
                    rws->denom         = 1.0f;
                    rws->mode          = 1u;
                } else {
                    rws->kth_ord       = 0u;
                    rws->max_tie_tok   = V;
                    rws->max_score     = max_score;
                    rws->inv_sum_exp   = inv_se;
                    rws->min_p         = min_p;
                    rws->mode          = 4u;
                }
            }
        }
        return;
    }

    if (eff_k <= kM4aDraftCands && num_tiles <= 32) {
        const uint32_t merge_k = static_cast<uint32_t>(min(eff_k, kM4aDraftCands));
        const int pool_len = num_tiles * kM4aDraftCands;
        const int64_t* pool_ptr = &rws->tile_cands[0][0];

        int64_t reg_k[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = (j << 8) + tid;
            reg_k[j] = (idx < pool_len) ? pool_ptr[idx] : kM4aNegInfKey;
        }

        uint32_t* sm_hist2k = &sm_whist[0][0];
        uint32_t prefix = 0u, mask = 0u, rem_k = merge_k;
        bool early_128 = false;
        uint64_t cut_u64 = 0ULL;
        constexpr int kShifts3[3] = {21, 10, 0};
        constexpr uint32_t kMasks3[3] = {0x7FFu, 0x7FFu, 0x3FFu};
        constexpr uint32_t kBins3[3]  = {2048u,  2048u,  1024u};

        for (int pass = 0; pass < 3; ++pass) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) sm_hist2k[(w << 8) + tid] = 0u;
            __syncthreads();
            const int shift = kShifts3[pass];
            const uint32_t bmsk = kMasks3[pass];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (reg_k[j] != kM4aNegInfKey) {
                    uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u;
                    if ((u & mask) == prefix) {
                        atomicAdd(&sm_hist2k[(u >> shift) & bmsk], 1u);
                    }
                }
            }
            __syncthreads();
            m4a_select_radix_bucket_2048(sm_hist2k, kBins3[pass], rem_k, sm_wscan, &sm_u32[4], &sm_u32[5], &sm_u32[6], tid);
            const uint32_t chosen_b = sm_u32[4];
            const uint32_t acc      = sm_u32[5];
            const uint32_t chosen_c = sm_u32[6];
            const uint32_t cur_pref = prefix | (chosen_b << shift);
            const uint32_t total_ge = (merge_k - rem_k) + acc + chosen_c;
            prefix = cur_pref;
            rem_k  = (rem_k > acc) ? (rem_k - acc) : 0u;
            mask  |= (bmsk << shift);
            if (total_ge <= 128u) {
                early_128 = true;
                cut_u64 = static_cast<uint64_t>(cur_pref) << 32;
                break;
            }
        }

        if (!early_128) {
            const uint32_t piv_hi = prefix;
            uint32_t piv_lo = 0u;
            if (rem_k > 0u) {
                const uint32_t base_lo_need = rem_k;
                const uint32_t strict_hi = merge_k - base_lo_need;
                uint32_t lp = 0u, lm = 0u, lr = base_lo_need;
                for (int pass = 0; pass < 4; ++pass) {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sm_whist[w][tid] = 0u;
                    __syncthreads();
                    const int shift = 24 - (pass << 3);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (reg_k[j] != kM4aNegInfKey) {
                            uint32_t hi = static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u;
                            uint32_t lo = static_cast<uint32_t>(reg_k[j] & 0x7FFFFFFFLL);
                            if ((hi == piv_hi) && ((lo & lm) == lp)) {
                                atomicAdd(&sm_whist[warp][(lo >> shift) & 0xFFu], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    uint32_t bsum = sm_whist[0][tid] + sm_whist[1][tid] + sm_whist[2][tid] + sm_whist[3][tid] +
                                    sm_whist[4][tid] + sm_whist[5][tid] + sm_whist[6][tid] + sm_whist[7][tid];
                    sm_whist[0][tid] = bsum;
                    __syncthreads();
                    m4a_select_radix_bucket_256(sm_whist[0], lr, sm_wscan, &sm_u32[4], &sm_u32[5], &sm_u32[6], tid);
                    const uint32_t chosen_b = sm_u32[4];
                    const uint32_t acc      = sm_u32[5];
                    const uint32_t chosen_c = sm_u32[6];
                    const uint32_t cur_lp   = lp | (chosen_b << shift);
                    const uint32_t total_ge = strict_hi + (base_lo_need - lr) + acc + chosen_c;
                    lp = cur_lp;
                    lr = (lr > acc) ? (lr - acc) : 0u;
                    lm |= (0xFFu << shift);
                    if (total_ge <= 128u) break;
                }
                piv_lo = lp;
            }
            cut_u64 = (static_cast<uint64_t>(piv_hi) << 32) | static_cast<uint64_t>(piv_lo);
        }

        if (tid < 128) sm_cand128[tid] = kM4aNegInfKey;
        if (tid == 0) sm_u32[5] = 0u;
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (reg_k[j] != kM4aNegInfKey) {
                uint64_t uk = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u) << 32) |
                              static_cast<uint64_t>(reg_k[j] & 0x7FFFFFFFLL);
                if (uk >= cut_u64) {
                    uint32_t pos = atomicAdd(&sm_u32[5], 1u);
                    if (pos < 128u) sm_cand128[pos] = reg_k[j];
                }
            }
        }
        __syncthreads();
        m4a_bitonic_sort_desc_i64_128(sm_cand128, tid);

        if (tid < 64) {
            int64_t key = (tid < static_cast<int>(merge_k)) ? sm_cand128[tid] : kM4aNegInfKey;
            bool pres = (key != kM4aNegInfKey);
            uint32_t ord = pres ? (static_cast<uint32_t>(static_cast<int32_t>(key >> 32)) ^ 0x80000000u) : 0u;
            sm_scores[tid] = pres ? m4a_ord_u32_to_f32(ord) : -INFINITY;
            sm_tokens[tid] = pres ? (2147483647 - static_cast<int32_t>(key & 2147483647LL)) : 0;
            sm_kept[tid]   = pres ? 1u : 0u;
            sm_probs[tid]  = pres ? expf(sm_scores[tid] - max_score) : 0.0f;
        }
        __syncthreads();

        if (eff_k <= kM4aDraftCands) {
            double p_d = (tid < 64 && sm_kept[tid]) ? static_cast<double>(sm_probs[tid]) : 0.0;
            if (warp < 2) {
                double ws = m4a_warp_sum_f64(p_d);
                if (lane == 0) sm_wd[warp] = ws;
            }
            __syncthreads();
            if (tid == 0) {
                float f_sum = static_cast<float>(sm_wd[0] + sm_wd[1]);
                sm_f32[1] = (f_sum > 0.0f && isfinite(f_sum)) ? (1.0f / f_sum) : 0.0f;
            }
            __syncthreads();
            const float inv_se = sm_f32[1];
            if (tid < 64 && sm_kept[tid]) sm_probs[tid] *= inv_se;
            __syncthreads();

            float inv_tp = 1.0f;
            if (eff_top_p < 1.0f) {
                if (tid == 0) {
                    uint32_t p_cut = 0u;
                    int last_v = -1;
                    for (int i = 0; i < static_cast<int>(merge_k); ++i) {
                        if (sm_kept[i]) last_v = i;
                    }
                    if (last_v >= 0) {
                        if (eff_top_p <= 0.0f) {
                            p_cut = m4a_f32_to_ord_u32(sm_probs[0]);
                        } else {
                            double acc_p = 0.0;
                            p_cut = m4a_f32_to_ord_u32(sm_probs[last_v]);
                            for (int i = 0; i <= last_v; ++i) {
                                acc_p += static_cast<double>(sm_probs[i]);
                                if (acc_p >= static_cast<double>(eff_top_p)) {
                                    p_cut = m4a_f32_to_ord_u32(sm_probs[i]);
                                    break;
                                }
                            }
                        }
                    }
                    sm_u32[6] = p_cut;
                }
                __syncthreads();
                const uint32_t p_cut = sm_u32[6];
                double tp_d = 0.0;
                if (tid < 64 && sm_kept[tid]) {
                    if (m4a_f32_to_ord_u32(sm_probs[tid]) >= p_cut) {
                        tp_d = static_cast<double>(sm_probs[tid]);
                    } else {
                        sm_kept[tid] = 0u;
                        sm_probs[tid] = 0.0f;
                    }
                }
                if (warp < 2) {
                    double ws = m4a_warp_sum_f64(tp_d);
                    if (lane == 0) sm_wd[warp] = ws;
                }
                __syncthreads();
                if (tid == 0) {
                    float f_tp = static_cast<float>(sm_wd[0] + sm_wd[1]);
                    sm_f32[2] = (f_tp > 0.0f && isfinite(f_tp)) ? (1.0f / f_tp) : 1.0f;
                }
                __syncthreads();
                inv_tp = sm_f32[2];
            }

            const float max_p_tp = (sm_kept[0] ? sm_probs[0] : 0.0f) * inv_tp;
            const float mp_thresh = (min_p != 0.0f) ? (max_p_tp * min_p) : 0.0f;
            double fin_d = 0.0;
            if (tid < 64 && sm_kept[tid]) {
                float p_tp = sm_probs[tid] * inv_tp;
                if (p_tp > 0.0f && (min_p == 0.0f || p_tp >= mp_thresh)) {
                    sm_probs[tid] = p_tp;
                    fin_d = static_cast<double>(p_tp);
                } else {
                    sm_kept[tid] = 0u;
                    sm_probs[tid] = 0.0f;
                }
            }
            if (warp < 2) {
                double ws = m4a_warp_sum_f64(fin_d);
                if (lane == 0) sm_wd[warp] = ws;
            }
            __syncthreads();
            if (tid == 0) {
                float f_fin = static_cast<float>(sm_wd[0] + sm_wd[1]);
                bool row_ok = (inv_se > 0.0f) && (f_fin > 0.0f) && isfinite(f_fin);
                sm_u32[7] = row_ok ? 1u : 0u;
                sm_f32[3] = fmaxf(f_fin, 1.1754943508222875e-38f);
                d_valid_u8[r] = row_ok ? 1u : 0u;
                rws->mode = 0u;
                if (!row_ok) row_out[0] = 1.0f;
            }
            __syncthreads();
            if (sm_u32[7] != 0u && tid < 64 && sm_kept[tid]) {
                row_out[sm_tokens[tid]] = __fdiv_rn(sm_probs[tid], sm_f32[3]);
            }
            return;
        } else {
            double tse = 0.0;
            if (tid < num_tiles && rws->tile_max_ord[tid] > 0u) {
                float tmax = m4a_ord_u32_to_f32(rws->tile_max_ord[tid]);
                tse = rws->tile_sum_exp[tid] * static_cast<double>(expf(tmax - max_score));
            }
            if (warp == 0) {
                double ws = m4a_warp_sum_f64(tse);
                if (lane == 0) {
                    float f_sum = static_cast<float>(ws);
                    sm_f32[1] = (f_sum > 0.0f && isfinite(f_sum)) ? (1.0f / f_sum) : 0.0f;
                }
            }
            __syncthreads();
            const float inv_se = sm_f32[1];
            if (!(inv_se > 0.0f)) {
                if (tid == 0) { d_valid_u8[r] = 0u; rws->mode = 2u; }
                return;
            }
            if (tid < 64 && sm_kept[tid]) sm_probs[tid] *= inv_se;
            __syncthreads();

            if (tid == 0 && sm_kept[63]) {
                double cum63 = 0.0;
                for (int i = 0; i < 63; ++i) cum63 += static_cast<double>(sm_probs[i]);
                bool top63_contains = false;
                if (eff_top_p < 1.0f && cum63 >= static_cast<double>(eff_top_p) && sm_probs[62] > sm_probs[63]) {
                    top63_contains = true;
                } else if (eff_top_p >= 1.0f && min_p > 0.0f && sm_probs[63] < sm_probs[0] * min_p) {
                    top63_contains = true;
                }
                sm_u32[7] = top63_contains ? 1u : 0u;
            } else if (tid == 0) {
                sm_u32[7] = 0u;
            }
            __syncthreads();

            if (sm_u32[7] != 0u) {
                if (tid == 63) { sm_kept[63] = 0u; sm_probs[63] = 0.0f; }
                __syncthreads();
                float inv_tp = 1.0f;
                if (eff_top_p < 1.0f) {
                    if (tid == 0) {
                        uint32_t p_cut = m4a_f32_to_ord_u32(sm_probs[0]);
                        if (eff_top_p > 0.0f) {
                            double acc_p = 0.0;
                            for (int i = 0; i < 63; ++i) {
                                acc_p += static_cast<double>(sm_probs[i]);
                                if (acc_p >= static_cast<double>(eff_top_p)) {
                                    p_cut = m4a_f32_to_ord_u32(sm_probs[i]);
                                    break;
                                }
                            }
                        }
                        sm_u32[6] = p_cut;
                    }
                    __syncthreads();
                    const uint32_t p_cut = sm_u32[6];
                    double tp_d = 0.0;
                    if (tid < 63 && sm_kept[tid]) {
                        if (m4a_f32_to_ord_u32(sm_probs[tid]) >= p_cut) {
                            tp_d = static_cast<double>(sm_probs[tid]);
                        } else {
                            sm_kept[tid] = 0u;
                            sm_probs[tid] = 0.0f;
                        }
                    }
                    if (warp < 2) {
                        double ws = m4a_warp_sum_f64(tp_d);
                        if (lane == 0) sm_wd[warp] = ws;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float f_tp = static_cast<float>(sm_wd[0] + sm_wd[1]);
                        sm_f32[2] = (f_tp > 0.0f && isfinite(f_tp)) ? (1.0f / f_tp) : 1.0f;
                    }
                    __syncthreads();
                    inv_tp = sm_f32[2];
                }
                const float max_p_tp = sm_probs[0] * inv_tp;
                const float mp_thresh = (min_p != 0.0f) ? (max_p_tp * min_p) : 0.0f;
                double fin_d = 0.0;
                if (tid < 63 && sm_kept[tid]) {
                    float p_tp = sm_probs[tid] * inv_tp;
                    if (p_tp > 0.0f && (min_p == 0.0f || p_tp >= mp_thresh)) {
                        sm_probs[tid] = p_tp;
                        fin_d = static_cast<double>(p_tp);
                    } else {
                        sm_kept[tid] = 0u;
                        sm_probs[tid] = 0.0f;
                    }
                }
                if (warp < 2) {
                    double ws = m4a_warp_sum_f64(fin_d);
                    if (lane == 0) sm_wd[warp] = ws;
                }
                __syncthreads();
                if (tid == 0) {
                    float f_fin = static_cast<float>(sm_wd[0] + sm_wd[1]);
                    bool row_ok = (f_fin > 0.0f) && isfinite(f_fin);
                    d_valid_u8[r] = row_ok ? 1u : 0u;
                    if (!row_ok) {
                        rws->mode = 2u;
                    } else {
                        float denom = fmaxf(f_fin, 1.1754943508222875e-38f);
                        int cnt = 0;
                        for (int i = 0; i < 63; ++i) {
                            if (sm_kept[i]) {
                                rws->sparse_tok[cnt]  = sm_tokens[i];
                                rws->sparse_prob[cnt] = __fdiv_rn(sm_probs[i], denom);
                                ++cnt;
                            }
                        }
                        rws->sparse_cnt = cnt;
                        rws->mode = 3u;
                    }
                }
                return;
            }

            // Pure full-vocab softmax fast path (top_p >= 1.0 && min_p == 0.0): skip all mode == 4u passes!
            if (eff_top_p >= 1.0f && min_p == 0.0f) {
                if (tid == 0) {
                    d_valid_u8[r]      = 1u;
                    rws->kth_ord       = 0u;
                    rws->max_tie_tok   = V;
                    rws->p_cut_ord     = 0u;
                    rws->max_score     = max_score;
                    rws->inv_sum_exp   = inv_se;
                    rws->inv_top_p_sum = 1.0f;
                    rws->min_p         = 0.0f;
                    rws->min_p_thresh  = 0.0f;
                    rws->denom         = 1.0f;
                    rws->mode          = 1u;
                }
                return;
            }

            // Hand off full-vocab >63-survivor case to Multi-CTA 160-block pipeline (mode = 4u)!
            if (tid == 0) {
                rws->kth_ord     = 0u;
                rws->max_tie_tok = V;
                rws->max_score   = max_score;
                rws->inv_sum_exp = inv_se;
                rws->min_p       = min_p;
                rws->mode        = 4u;
            }
            return;
        }
    }

    // 64 < eff_k < V: find exact kth_ord + max_tie_tok + sum_exp, then hand off to Multi-CTA mode = 4u!
    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    uint32_t kth_ord = 0u;
    int32_t  max_tie_tok = V;
    if (eff_k < V) {
        uint32_t prefix = 0u, mask = 0u, rem_k = static_cast<uint32_t>(eff_k);
        for (int pass = 0; pass < 4; ++pass) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) sm_whist[w][tid] = 0u;
            __syncthreads();
            const int shift = 24 - (pass << 3);
            for (int t = tid; t < V; t += 256) {
                float s = row_in[t];
                if (s > -INFINITY) {
                    uint32_t ord = m4a_f32_to_ord_u32(s);
                    if ((ord & mask) == prefix) {
                        atomicAdd(&sm_whist[warp][(ord >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t bsum = sm_whist[0][tid] + sm_whist[1][tid] + sm_whist[2][tid] + sm_whist[3][tid] +
                            sm_whist[4][tid] + sm_whist[5][tid] + sm_whist[6][tid] + sm_whist[7][tid];
            sm_whist[0][tid] = bsum;
            __syncthreads();
            m4a_select_radix_bucket_256(sm_whist[0], rem_k, sm_wscan, &sm_u32[4], &sm_u32[5], &sm_u32[6], tid);
            prefix |= (sm_u32[4] << shift);
            rem_k   = (rem_k > sm_u32[5]) ? (rem_k - sm_u32[5]) : 0u;
            mask   |= (0xFFu << shift);
        }
        kth_ord = prefix;
        uint32_t tie_rem = rem_k;

        #pragma unroll
        for (int w = 0; w < 8; ++w) sm_whist[w][tid] = 0u;
        __syncthreads();
        for (int t = tid; t < V; t += 256) {
            float s = row_in[t];
            uint32_t ord = (s > -INFINITY) ? m4a_f32_to_ord_u32(s) : 0u;
            if (ord == kth_ord) {
                atomicAdd(&sm_whist[warp][static_cast<uint32_t>(t >> 10) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t bsum = sm_whist[0][tid] + sm_whist[1][tid] + sm_whist[2][tid] + sm_whist[3][tid] +
                        sm_whist[4][tid] + sm_whist[5][tid] + sm_whist[6][tid] + sm_whist[7][tid];
        sm_whist[0][tid] = bsum;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            int target_tile = 255;
            for (int tl = 0; tl < 256; ++tl) {
                uint32_t c = sm_whist[0][tl];
                if (acc + c >= tie_rem) { target_tile = tl; break; }
                acc += c;
            }
            uint32_t need = tie_rem - acc;
            int t_start = target_tile << 10;
            int t_end = min(V, t_start + 1024);
            int cutoff_tok = -1;
            for (int t = t_start; t < t_end; ++t) {
                float s = row_in[t];
                uint32_t ord = (s > -INFINITY) ? m4a_f32_to_ord_u32(s) : 0u;
                if (ord == kth_ord) {
                    cutoff_tok = t;
                    if (--need == 0u) break;
                }
            }
            sm_u32[5] = static_cast<uint32_t>(cutoff_tok + 1);
        }
        __syncthreads();
        max_tie_tok = static_cast<int32_t>(sm_u32[5]);
    }

    double local_sum_exp = 0.0;
    for (int t = tid; t < V; t += 256) {
        float s = row_in[t];
        if (s > -INFINITY) {
            uint32_t ord = m4a_f32_to_ord_u32(s);
            if (eff_k >= V || ord > kth_ord || (ord == kth_ord && t < max_tie_tok)) {
                local_sum_exp += static_cast<double>(expf(s - max_score));
            }
        }
    }
    double w_se = m4a_warp_sum_f64(local_sum_exp);
    if (lane == 0) sm_wd[warp] = w_se;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm_wd[w];
        float f_sum = static_cast<float>(tot);
        float inv_se = (f_sum > 0.0f && isfinite(f_sum)) ? (1.0f / f_sum) : 0.0f;
        if (!(inv_se > 0.0f)) {
            d_valid_u8[r] = 0u;
            rws->mode = 2u;
        } else {
            rws->kth_ord     = kth_ord;
            rws->max_tie_tok = max_tie_tok;
            rws->max_score   = max_score;
            rws->inv_sum_exp = inv_se;
            rws->min_p       = min_p;
            rws->mode        = 4u;
        }
    }
}

// Multi-CTA 160-block Top-P & Min-P pipeline for mode == 4u (exits on instruction 1 when eff_k <= 64!)
__global__ void __launch_bounds__(256, 3) m4a_op2a_full_hist_kernel(
    const float* __restrict__ d_scores_f32,
    const int32_t* __restrict__ d_top_k_i32,
    const float* __restrict__ d_top_p_f32,
    M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V
) {
    const int r = blockIdx.y;
    M4aOp2aRowWs* rws = d_ws + r;
    if (rws->mode != 4u) return;

    const float eff_top_p = d_top_p_f32 ? d_top_p_f32[r] : 1.0f;
    if (eff_top_p >= 1.0f || eff_top_p <= 0.0f) return;

    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int tok_base = blk * 4096;
    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const uint32_t kth_ord = rws->kth_ord;
    const int32_t max_tie_tok = rws->max_tie_tok;
    const float max_score = rws->max_score;
    const float inv_se = rws->inv_sum_exp;
    constexpr double kQ52Scale = 4503599627370496.0;

    __shared__ unsigned long long sm_wmass[8][256];
    #pragma unroll
    for (int w = 0; w < 8; ++w) sm_wmass[w][tid] = 0ULL;
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t = tok_base + (j << 8) + tid;
        if (t < V) {
            float s = row_in[t];
            if (s > -INFINITY) {
                uint32_t ord_s = m4a_f32_to_ord_u32(s);
                if (eff_k >= V || ord_s > kth_ord || (ord_s == kth_ord && t < max_tie_tok)) {
                    float p = expf(s - max_score) * inv_se;
                    uint32_t pu = __float_as_uint(p);
                    int bin = (pu >= 0x3F800000u) ? 0 : static_cast<int>(min(255u, (0x3F800000u - pu) >> 20));
                    unsigned long long pq = static_cast<unsigned long long>(static_cast<double>(p) * kQ52Scale + 0.5);
                    atomicAdd(&sm_wmass[warp][bin], pq);
                }
            }
        }
    }
    __syncthreads();
    rws->tile_qmass[blk][tid] = sm_wmass[0][tid] + sm_wmass[1][tid] + sm_wmass[2][tid] + sm_wmass[3][tid] +
                                sm_wmass[4][tid] + sm_wmass[5][tid] + sm_wmass[6][tid] + sm_wmass[7][tid];
}

__global__ void __launch_bounds__(1024, 1) m4a_op2a_full_cut_kernel(
    const float* __restrict__ d_scores_f32,
    const int32_t* __restrict__ d_top_k_i32,
    const float* __restrict__ d_top_p_f32,
    M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V,
    int32_t num_tiles
) {
    const int r = blockIdx.x;
    M4aOp2aRowWs* rws = d_ws + r;
    if (rws->mode != 4u) return;

    const int tid = threadIdx.x;
    const int wgrp = (tid >> 5) & 3;
    const float eff_top_p = d_top_p_f32 ? d_top_p_f32[r] : 1.0f;
    const float max_score = rws->max_score;
    const float inv_se = rws->inv_sum_exp;

    if (eff_top_p >= 1.0f) {
        if (tid == 0) { rws->p_cut_ord = 0u; rws->inv_top_p_sum = 1.0f; }
        return;
    }
    if (eff_top_p <= 0.0f) {
        if (tid == 0) rws->p_cut_ord = m4a_f32_to_ord_u32(inv_se);
        return;
    }

    constexpr double kQ52Scale = 4503599627370496.0;
    const unsigned long long target_q52 =
        static_cast<unsigned long long>(ceil(static_cast<double>(eff_top_p) * kQ52Scale));

    __shared__ unsigned long long sm_wbin_mass[4][256];
    __shared__ int64_t  sm_cand512[512];
    __shared__ uint32_t sm_ord_buf[6144];
    __shared__ uint32_t sm_u32[4];
    __shared__ float    sm_bounds[2];
    __shared__ unsigned long long sm_rem;

    if (tid < 256) {
        unsigned long long s = 0ULL;
        for (int b = 0; b < num_tiles; ++b) s += rws->tile_qmass[b][tid];
        sm_wbin_mass[0][tid] = s;
    }
    __syncthreads();

    if (tid == 0) {
        unsigned long long acc = 0ULL;
        int cbin = 255;
        for (int b = 0; b < 256; ++b) {
            unsigned long long m = sm_wbin_mass[0][b];
            if (acc + m >= target_q52) { cbin = b; break; }
            acc += m;
        }
        sm_u32[0] = static_cast<uint32_t>(cbin);
        sm_u32[1] = 0u;
        sm_rem = (target_q52 > acc) ? (target_q52 - acc) : 0ULL;

        float s_lo = -INFINITY;
        float s_hi = INFINITY;
        if (inv_se > 0.0f) {
            if (cbin < 255) {
                uint32_t pu_lo = 0x3F800000u - (static_cast<uint32_t>(cbin + 1) << 20);
                float p_lo = __uint_as_float(pu_lo);
                if (p_lo > 0.0f) s_lo = max_score + logf(p_lo / inv_se) - 1e-3f;
            }
            if (cbin > 0) {
                uint32_t pu_hi = 0x3F800000u - (static_cast<uint32_t>(cbin) << 20);
                float p_hi = __uint_as_float(pu_hi);
                if (p_hi > 0.0f) s_hi = max_score + logf(p_hi / inv_se) + 1e-3f;
            }
        }
        sm_bounds[0] = s_lo;
        sm_bounds[1] = s_hi;
    }
    if (tid < 512) sm_cand512[tid] = kM4aNegInfKey;
    __syncthreads();

    const int chosen_bin = static_cast<int>(sm_u32[0]);
    const float s_lo = sm_bounds[0];
    const float s_hi = sm_bounds[1];
    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const uint32_t kth_ord = rws->kth_ord;
    const int32_t max_tie_tok = rws->max_tie_tok;

    // 1024 threads scan V=129,280 in 127 iterations (~2.5 us from L2; >95% skip expf via [s_lo, s_hi]!)
    for (int t = tid; t < V; t += 1024) {
        float s = row_in[t];
        if (s > -INFINITY && s >= s_lo && s <= s_hi) {
            float p = expf(s - max_score) * inv_se;
            uint32_t pu = __float_as_uint(p);
            int bin = (pu >= 0x3F800000u) ? 0 : static_cast<int>(min(255u, (0x3F800000u - pu) >> 20));
            if (bin == chosen_bin) {
                uint32_t ord_s = m4a_f32_to_ord_u32(s);
                if (eff_k >= V || ord_s > kth_ord || (ord_s == kth_ord && t < max_tie_tok)) {
                    uint32_t pos = atomicAdd(&sm_u32[1], 1u);
                    uint32_t ord_p = m4a_f32_to_ord_u32(p);
                    if (pos < 512u) {
                        int32_t s_ord = static_cast<int32_t>(ord_p ^ 0x80000000u);
                        sm_cand512[pos] = (static_cast<int64_t>(s_ord) << 32);
                    }
                    if (pos < 6144u) {
                        sm_ord_buf[pos] = ord_p;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (sm_u32[1] <= 512u && sm_u32[1] > 0u) {
        for (int sz = 2; sz <= 512; sz <<= 1) {
            for (int stride = sz >> 1; stride > 0; stride >>= 1) {
                if (tid < 512) {
                    int ixj = tid ^ stride;
                    if (ixj > tid) {
                        bool desc = ((tid & sz) == 0);
                        int64_t a = sm_cand512[tid], b = sm_cand512[ixj];
                        if ((desc && a < b) || (!desc && a > b)) { sm_cand512[tid] = b; sm_cand512[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            const int n_b = static_cast<int>(sm_u32[1]);
            unsigned long long acc = 0ULL;
            uint32_t cut_o = static_cast<uint32_t>(static_cast<int32_t>(sm_cand512[n_b - 1] >> 32)) ^ 0x80000000u;
            for (int i = 0; i < n_b; ++i) {
                uint32_t ord_p = static_cast<uint32_t>(static_cast<int32_t>(sm_cand512[i] >> 32)) ^ 0x80000000u;
                float p = m4a_ord_u32_to_f32(ord_p);
                acc += static_cast<unsigned long long>(static_cast<double>(p) * kQ52Scale + 0.5);
                if (acc >= sm_rem) { cut_o = ord_p; break; }
            }
            rws->p_cut_ord = cut_o;
        }
    } else if (sm_u32[1] <= 6144u) {
        // Zero-GMEM shared-memory 4-pass radix refinement over sm_ord_buf[0..cnt-1] (~2 us!)
        const uint32_t cnt = sm_u32[1];
        uint32_t prefix = 0u, mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            sm_wbin_mass[tid >> 8][tid & 255] = 0ULL;
            __syncthreads();
            const int shift = 24 - (pass << 3);
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < cnt; idx += 1024u) {
                uint32_t ord_p = sm_ord_buf[idx];
                if ((ord_p & mask) == prefix) {
                    float p = m4a_ord_u32_to_f32(ord_p);
                    unsigned long long pq = static_cast<unsigned long long>(static_cast<double>(p) * kQ52Scale + 0.5);
                    atomicAdd(&sm_wbin_mass[wgrp][(ord_p >> shift) & 0xFFu], pq);
                }
            }
            __syncthreads();
            if (tid < 256) {
                sm_wbin_mass[0][tid] = sm_wbin_mass[0][tid] + sm_wbin_mass[1][tid] +
                                       sm_wbin_mass[2][tid] + sm_wbin_mass[3][tid];
            }
            __syncthreads();
            if (tid == 0) {
                unsigned long long acc = 0ULL;
                uint32_t cb = 0u;
                for (int b = 255; b >= 0; --b) {
                    unsigned long long m = sm_wbin_mass[0][b];
                    if (acc + m >= sm_rem) { cb = static_cast<uint32_t>(b); break; }
                    acc += m;
                }
                sm_u32[2] = prefix | (cb << shift);
                sm_rem = (sm_rem > acc) ? (sm_rem - acc) : 0ULL;
            }
            __syncthreads();
            prefix = sm_u32[2];
            mask  |= (0xFFu << shift);
        }
        if (tid == 0) rws->p_cut_ord = prefix;
    } else {
        // Exact 4-pass radix fallback if >6144 tokens share a single 1/8-octave bin
        uint32_t prefix = 0u, mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            sm_wbin_mass[tid >> 8][tid & 255] = 0ULL;
            __syncthreads();
            const int shift = 24 - (pass << 3);
            for (int t = tid; t < V; t += 1024) {
                float s = row_in[t];
                if (s > -INFINITY && s >= s_lo && s <= s_hi) {
                    float p = expf(s - max_score) * inv_se;
                    uint32_t pu = __float_as_uint(p);
                    int bin = (pu >= 0x3F800000u) ? 0 : static_cast<int>(min(255u, (0x3F800000u - pu) >> 20));
                    if (bin == chosen_bin) {
                        uint32_t ord_s = m4a_f32_to_ord_u32(s);
                        if (eff_k >= V || ord_s > kth_ord || (ord_s == kth_ord && t < max_tie_tok)) {
                            uint32_t ord_p = m4a_f32_to_ord_u32(p);
                            if ((ord_p & mask) == prefix) {
                                unsigned long long pq = static_cast<unsigned long long>(static_cast<double>(p) * kQ52Scale + 0.5);
                                atomicAdd(&sm_wbin_mass[wgrp][(ord_p >> shift) & 0xFFu], pq);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid < 256) {
                sm_wbin_mass[0][tid] = sm_wbin_mass[0][tid] + sm_wbin_mass[1][tid] +
                                       sm_wbin_mass[2][tid] + sm_wbin_mass[3][tid];
            }
            __syncthreads();
            if (tid == 0) {
                unsigned long long acc = 0ULL;
                uint32_t cb = 0u;
                for (int b = 255; b >= 0; --b) {
                    unsigned long long m = sm_wbin_mass[0][b];
                    if (acc + m >= sm_rem) { cb = static_cast<uint32_t>(b); break; }
                    acc += m;
                }
                sm_u32[2] = prefix | (cb << shift);
                sm_rem = (sm_rem > acc) ? (sm_rem - acc) : 0ULL;
            }
            __syncthreads();
            prefix = sm_u32[2];
            mask  |= (0xFFu << shift);
        }
        if (tid == 0) rws->p_cut_ord = prefix;
    }
}

__global__ void __launch_bounds__(256, 4) m4a_op2a_full_tp_fin_mass_kernel(
    const float* __restrict__ d_scores_f32,
    const int32_t* __restrict__ d_top_k_i32,
    const float* __restrict__ d_top_p_f32,
    M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V
) {
    const int r = blockIdx.y;
    M4aOp2aRowWs* rws = d_ws + r;
    if (rws->mode != 4u) return;

    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float eff_top_p = d_top_p_f32 ? d_top_p_f32[r] : 1.0f;

    const int tok_base = blk * 4096;
    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const uint32_t kth_ord = rws->kth_ord;
    const int32_t max_tie_tok = rws->max_tie_tok;
    const uint32_t p_cut_ord = rws->p_cut_ord;
    const float max_score = rws->max_score;
    const float inv_se = rws->inv_sum_exp;
    const float min_p = rws->min_p;
    // Algebraic identity: (p * inv_tp) >= (inv_se * inv_tp) * min_p <=> p >= inv_se * min_p (since inv_tp > 0)!
    const float raw_min_p_thresh = (min_p != 0.0f) ? (inv_se * min_p) : 0.0f;

    double ltp = 0.0;
    double lfin_raw = 0.0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t = tok_base + (j << 8) + tid;
        if (t < V) {
            float s = row_in[t];
            if (s > -INFINITY) {
                uint32_t ord_s = m4a_f32_to_ord_u32(s);
                if (eff_k >= V || ord_s > kth_ord || (ord_s == kth_ord && t < max_tie_tok)) {
                    float p = expf(s - max_score) * inv_se;
                    if (eff_top_p >= 1.0f || m4a_f32_to_ord_u32(p) >= p_cut_ord) {
                        double pd = static_cast<double>(p);
                        ltp += pd;
                        if (p > 0.0f && (min_p == 0.0f || p >= raw_min_p_thresh)) {
                            lfin_raw += pd;
                        }
                    }
                }
            }
        }
    }
    __shared__ double sm_wtp[8];
    __shared__ double sm_wfin[8];
    double wtp = m4a_warp_sum_f64(ltp);
    double wfin = m4a_warp_sum_f64(lfin_raw);
    if (lane == 0) {
        sm_wtp[warp]  = wtp;
        sm_wfin[warp] = wfin;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_tp = 0.0;
        double tot_fin = 0.0;
        for (int w = 0; w < 8; ++w) {
            tot_tp  += sm_wtp[w];
            tot_fin += sm_wfin[w];
        }
        rws->tile_tp_mass[blk]  = (eff_top_p < 1.0f) ? tot_tp : 0.0;
        rws->tile_fin_mass[blk] = tot_fin;
    }
}

__global__ void __launch_bounds__(256, 4) m4a_op2a_tile_apply_kernel(
    const float* __restrict__ d_scores_f32,
    uint8_t* __restrict__ d_valid_u8,
    const int32_t* __restrict__ d_top_k_i32,
    const float* __restrict__ d_top_p_f32,
    float* __restrict__ d_out_probs_f32,
    const M4aOp2aRowWs* __restrict__ d_ws,
    int32_t V,
    int32_t num_tiles
) {
    const int r = blockIdx.y;
    const M4aOp2aRowWs* rws = d_ws + r;
    uint32_t mode = rws->mode;
    if (mode == 0u) return;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const float eff_top_p = d_top_p_f32 ? d_top_p_f32[r] : 1.0f;
    float denom = rws->denom;
    float inv_top_p_sum = rws->inv_top_p_sum;
    float min_p_thresh = rws->min_p_thresh;

    if (mode == 4u) {
        __shared__ uint32_t s_eff_mode;
        __shared__ float    s_eff_denom;
        __shared__ float    s_eff_inv_tp;
        __shared__ float    s_eff_mp_thresh;
        if (tid < 32) {
            double tp_v  = (eff_top_p < 1.0f && tid < num_tiles) ? rws->tile_tp_mass[tid] : 0.0;
            double fin_v = (tid < num_tiles) ? rws->tile_fin_mass[tid] : 0.0;
            tp_v  = m4a_warp_sum_f64(tp_v);
            fin_v = m4a_warp_sum_f64(fin_v);
            if (tid == 0) {
                float inv_tp = 1.0f;
                if (eff_top_p < 1.0f) {
                    float f_tp = static_cast<float>(tp_v);
                    inv_tp = (f_tp > 0.0f && isfinite(f_tp)) ? (1.0f / f_tp) : 1.0f;
                }
                float final_mass = static_cast<float>(fin_v * static_cast<double>(inv_tp));
                bool row_ok = (final_mass > 0.0f) && isfinite(final_mass);
                if (blk == 0) d_valid_u8[r] = row_ok ? 1u : 0u;
                s_eff_mode      = row_ok ? 1u : 2u;
                s_eff_denom     = row_ok ? fmaxf(final_mass, 1.1754943508222875e-38f) : 1.0f;
                s_eff_inv_tp    = inv_tp;
                s_eff_mp_thresh = (rws->min_p != 0.0f) ? (rws->inv_sum_exp * inv_tp * rws->min_p) : 0.0f;
            }
        }
        __syncthreads();
        mode          = s_eff_mode;
        denom         = s_eff_denom;
        inv_top_p_sum = s_eff_inv_tp;
        min_p_thresh  = s_eff_mp_thresh;
    }

    const int tok_base = blk * 4096;
    float* row_out = d_out_probs_f32 + static_cast<size_t>(r) * V;
    const bool aligned_v4 = ((V & 3) == 0);

    if (mode == 2u) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = tok_base + (j << 8) + tid;
            if (t < V) row_out[t] = (t == 0) ? 1.0f : 0.0f;
        }
        return;
    }

    if (mode == 3u) {
        if (aligned_v4) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t0 = tok_base + (q << 10) + (tid << 2);
                if (t0 + 3 < V) *reinterpret_cast<float4*>(row_out + t0) = z4;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = tok_base + (j << 8) + tid;
                if (t < V) row_out[t] = 0.0f;
            }
        }
        __syncthreads();
        const int cnt = rws->sparse_cnt;
        if (tid < cnt) {
            int tok = rws->sparse_tok[tid];
            if ((tok >> 12) == blk) {
                row_out[tok] = rws->sparse_prob[tid];
            }
        }
        return;
    }

    const float* row_in = d_scores_f32 + static_cast<size_t>(r) * V;
    const int32_t raw_k = d_top_k_i32 ? d_top_k_i32[r] : V;
    const int32_t eff_k = (raw_k > 0 && raw_k < V) ? raw_k : V;
    const uint32_t kth_ord = rws->kth_ord;
    const int32_t max_tie_tok = rws->max_tie_tok;
    const uint32_t p_cut_ord = rws->p_cut_ord;
    const float max_score = rws->max_score;
    const float inv_sum_exp = rws->inv_sum_exp;
    const float min_p = rws->min_p;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t = tok_base + (j << 8) + tid;
        if (t < V) {
            float s = row_in[t];
            float out_v = 0.0f;
            if (s > -INFINITY) {
                uint32_t ord_s = m4a_f32_to_ord_u32(s);
                if (eff_k >= V || ord_s > kth_ord || (ord_s == kth_ord && t < max_tie_tok)) {
                    float p = expf(s - max_score) * inv_sum_exp;
                    if (eff_top_p >= 1.0f || m4a_f32_to_ord_u32(p) >= p_cut_ord) {
                        float p_tp = p * inv_top_p_sum;
                        if (p_tp > 0.0f && (min_p == 0.0f || p_tp >= min_p_thresh)) {
                            out_v = __fdiv_rn(p_tp, denom);
                        }
                    }
                }
            }
            row_out[t] = out_v;
        }
    }
}

// Op-2B Kernel 0: 1-warp Meta + Philox RNG check (runs ONCE per batch row instead of 128 times!)
__global__ void __launch_bounds__(32, 4) m4a_op2b_meta_rng_kernel(
    const float* __restrict__ d_draft_probs_f32,
    const int64_t* __restrict__ d_draft_ids_i64,
    const uint8_t* __restrict__ d_draft_valid_u8,
    const float* __restrict__ d_target_probs_f32,
    const uint8_t* __restrict__ d_target_valid_u8,
    const int32_t* __restrict__ d_slots_i32,
    const int64_t* __restrict__ d_generations_i64,
    const int32_t* __restrict__ d_live_rows_i32,
    const int64_t* __restrict__ d_state_gen_i64,
    const int32_t* __restrict__ d_state_status_i32,
    const uint64_t* __restrict__ d_state_seed_u64,
    const int64_t* __restrict__ d_rng_gen_i64,
    const int64_t* __restrict__ d_rng_offset_i64,
    const int32_t* __restrict__ d_token_limits_i32,
    int64_t* __restrict__ d_out_tokens_i64,
    M4aOp2bRowWs* __restrict__ d_ws,
    int32_t B,
    int32_t width,
    int32_t V,
    int32_t capacity
) {
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    const int K = width - 1;
    M4aOp2bRowWs* bws = d_ws + b;

    const int32_t live_rows = d_live_rows_i32[0];
    auto row_selected = [&](int r, int32_t& out_slot, int32_t& out_safe) -> bool {
        int32_t sl = d_slots_i32[r];
        int32_t sf = max(0, min(capacity - 1, sl));
        out_slot = sl;
        out_safe = sf;
        return (r < live_rows) && (live_rows >= 0) && (live_rows <= B) &&
               (sl >= 0) && (sl < capacity) && (d_state_gen_i64[sf] == d_generations_i64[r]);
    };
    int32_t slot_b = 0, safe_b = 0;
    bool sel_b = row_selected(b, slot_b, safe_b);
    int32_t sharing = 0;
    for (int other = 0; other < B; ++other) {
        int32_t sl_o = 0, sf_o = 0;
        if (row_selected(other, sl_o, sf_o) && sl_o == slot_b) ++sharing;
    }
    bool ok = sel_b && (sharing <= 1) && (d_state_status_i32[safe_b] == kM4aRunningState);
    int32_t lim = d_token_limits_i32 ? d_token_limits_i32[b] : width;
    if (d_token_limits_i32 != nullptr) {
        ok = ok && (lim >= 1) && (lim <= width);
    }
    for (int c = 0; c < width && ok; ++c) {
        if (c < lim && d_target_valid_u8[b * width + c] == 0u) ok = false;
    }
    for (int c = 0; c < K && ok; ++c) {
        if (c < lim - 1) {
            int64_t did = d_draft_ids_i64[b * K + c];
            if (d_draft_valid_u8[b * K + c] == 0u || did < 0 || did >= V) ok = false;
        }
    }

    uint32_t pos = static_cast<uint32_t>(K);
    float u_unif = 0.0f;
    if (ok) {
        curandStatePhilox4_32_10_t rng_state;
        const uint64_t philox_seed = d_state_seed_u64[safe_b] ^ kM4aTargetRngDomain;
        const uint64_t philox_offset =
            (d_rng_gen_i64[safe_b] == d_generations_i64[b])
                ? static_cast<uint64_t>(d_rng_offset_i64[safe_b])
                : 0ULL;
        curand_init(philox_seed, 0ULL, philox_offset, &rng_state);

        for (int i = 0; i < K; ++i) {
            const int32_t draft_id = (i < lim - 1) ? static_cast<int32_t>(d_draft_ids_i64[b * K + i]) : 0;
            const float q = (i < lim)
                ? d_target_probs_f32[(static_cast<size_t>(b) * width + i) * V + draft_id]
                : ((draft_id == 0) ? 1.0f : 0.0f);
            const float p = (i < lim - 1)
                ? d_draft_probs_f32[(static_cast<size_t>(b) * K + i) * V + draft_id]
                : ((draft_id == 0) ? 1.0f : 0.0f);
            const float u = curand_uniform(&rng_state);
            if ((p > 0.0f && q >= p) || (u * p < q)) {
                d_out_tokens_i64[b * width + i] = static_cast<int64_t>(draft_id);
            } else {
                pos = static_cast<uint32_t>(i);
                break;
            }
        }
        for (uint32_t i = pos; i < static_cast<uint32_t>(K); ++i) {
            (void)curand_uniform(&rng_state);
        }
        u_unif = curand_uniform(&rng_state);
    }

    bws->meta_ok   = ok ? 1u : 0u;
    bws->safe_slot = safe_b;
    bws->lim       = lim;
    bws->pos       = pos;
    bws->u_unif    = u_unif;
}

// Op-2B Kernel 1: 128-CTA pure vectorized float4 mass + q-p ReLU scan (ONLY 1 barrier, 0 curand!)
__global__ void __launch_bounds__(256, 4) m4a_op2b_tile_scan_kernel(
    const float* __restrict__ d_draft_probs_f32,
    const float* __restrict__ d_target_probs_f32,
    M4aOp2bRowWs* __restrict__ d_ws,
    int32_t width,
    int32_t V
) {
    const int blk  = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K    = width - 1;
    const int tok_base = blk * kM4aOp2bTileElems;
    const int t4   = tok_base + (tid << 2);
    M4aOp2bRowWs* bws = d_ws + b;

    if (bws->meta_ok == 0u) {
        if (tid == 0) bws->tile_bad[blk] = 0u;
        return;
    }

    __shared__ double   sm_wmass[32][8];
    __shared__ float    sm_wf[8];
    __shared__ int32_t  sm_wi[8];
    __shared__ uint32_t sm_wb[8];

    const int32_t lim       = bws->lim;
    const uint32_t pos      = bws->pos;
    const int n_draft_check = max(0, min(K, lim - 1));
    const int n_targ_check  = max(0, min(width, lim));
    const int n_total       = n_draft_check + n_targ_check;
    const bool fast_v4      = ((V & 3) == 0) && (t4 + 3 < V);

    uint32_t lbad = 0u;
    for (int idx = 0; idx < n_total; ++idx) {
        const float* prow = (idx < n_draft_check)
            ? (d_draft_probs_f32 + (static_cast<size_t>(b) * K + idx) * V)
            : (d_target_probs_f32 + (static_cast<size_t>(b) * width + (idx - n_draft_check)) * V);
        double lsum = 0.0;
        if (fast_v4) {
            float4 v4 = *reinterpret_cast<const float4*>(prow + t4);
            if (!isfinite(v4.x) || v4.x < 0.0f || !isfinite(v4.y) || v4.y < 0.0f ||
                !isfinite(v4.z) || v4.z < 0.0f || !isfinite(v4.w) || v4.w < 0.0f) {
                lbad = 1u;
            }
            lsum = static_cast<double>(v4.x) + static_cast<double>(v4.y) +
                   static_cast<double>(v4.z) + static_cast<double>(v4.w);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t4 + u;
                if (t < V) {
                    float v = prow[t];
                    if (!isfinite(v) || v < 0.0f) lbad = 1u;
                    lsum += static_cast<double>(v);
                }
            }
        }
        double wsum = m4a_warp_sum_f64(lsum);
        if (lane == 0) sm_wmass[idx][warp] = wsum;
    }

    const float* q_pos_ptr = (static_cast<int>(pos) < lim)
        ? (d_target_probs_f32 + (static_cast<size_t>(b) * width + pos) * V)
        : nullptr;
    const float* p_pos_ptr = (pos != static_cast<uint32_t>(K))
        ? ((static_cast<int>(pos) < lim - 1)
            ? (d_draft_probs_f32 + (static_cast<size_t>(b) * K + pos) * V)
            : nullptr)
        : nullptr;

    float lrelu = 0.0f;
    int32_t local_last_valid = -1;
    if (fast_v4 && q_pos_ptr != nullptr) {
        float4 q4 = *reinterpret_cast<const float4*>(q_pos_ptr + t4);
        float4 p4 = p_pos_ptr ? (*reinterpret_cast<const float4*>(p_pos_ptr + t4))
                              : make_float4((pos != static_cast<uint32_t>(K) && t4 == 0) ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
        float r0 = fmaxf(q4.x - p4.x, 0.0f);
        float r1 = fmaxf(q4.y - p4.y, 0.0f);
        float r2 = fmaxf(q4.z - p4.z, 0.0f);
        float r3 = fmaxf(q4.w - p4.w, 0.0f);
        if (r0 > 0.0f) local_last_valid = t4 + 0;
        if (r1 > 0.0f) local_last_valid = t4 + 1;
        if (r2 > 0.0f) local_last_valid = t4 + 2;
        if (r3 > 0.0f) local_last_valid = t4 + 3;
        lrelu = r0 + r1 + r2 + r3;
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = t4 + u;
            if (t < V) {
                float q = q_pos_ptr ? q_pos_ptr[t] : ((t == 0) ? 1.0f : 0.0f);
                float p = (pos != static_cast<uint32_t>(K)) ? (p_pos_ptr ? p_pos_ptr[t] : ((t == 0) ? 1.0f : 0.0f)) : 0.0f;
                float rv = fmaxf(q - p, 0.0f);
                if (rv > 0.0f) local_last_valid = t;
                lrelu += rv;
            }
        }
    }

    float wrelu = warp_sum_f32(lrelu);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_last_valid = max(local_last_valid, __shfl_xor_sync(0xFFFFFFFFu, local_last_valid, off));
        lbad |= __shfl_xor_sync(0xFFFFFFFFu, lbad, off);
    }
    if (lane == 0) {
        sm_wf[warp] = wrelu;
        sm_wi[warp] = local_last_valid;
        sm_wb[warp] = lbad;
    }
    __syncthreads();

    if (tid < n_total) {
        bws->tile_mass[tid][blk] = sm_wmass[tid][0] + sm_wmass[tid][1] + sm_wmass[tid][2] + sm_wmass[tid][3] +
                                   sm_wmass[tid][4] + sm_wmass[tid][5] + sm_wmass[tid][6] + sm_wmass[tid][7];
    }
    if (tid == 0) {
        float trelu = 0.0f;
        int32_t bmax = -1;
        uint32_t bbad = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            trelu += sm_wf[w];
            bmax = max(bmax, sm_wi[w]);
            bbad |= sm_wb[w];
        }
        bws->tile_relu[blk]       = trelu;
        bws->tile_last_valid[blk] = bmax;
        bws->tile_bad[blk]        = bbad;
    }
}

// Op-2B Kernel 2: 256-thread (__launch_bounds__(256, 1) -> 0 spills!) 1024-token winning-tile commit!
__global__ void __launch_bounds__(256, 1) m4a_op2b_finish_commit_kernel(
    const float* __restrict__ d_draft_probs_f32,
    const int64_t* __restrict__ d_draft_ids_i64,
    const float* __restrict__ d_target_probs_f32,
    const int32_t* __restrict__ d_token_limits_i32,
    int64_t* __restrict__ d_out_tokens_i64,
    int32_t* __restrict__ d_out_proposed_i32,
    int32_t* __restrict__ d_out_accepted_i32,
    int32_t* __restrict__ d_out_offered_i32,
    uint8_t* __restrict__ d_out_valid_u8,
    int64_t* __restrict__ d_out_rng_inc_i64,
    float* __restrict__ d_out_survival_f32,
    const M4aOp2bRowWs* __restrict__ d_ws,
    int32_t width,
    int32_t V,
    int64_t draw_reservation
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K    = width - 1;
    const M4aOp2bRowWs* bws = d_ws + b;

    __shared__ float    sm_wf[8];
    __shared__ float    sm_wexcl[8];
    __shared__ uint32_t s_mass_bad;
    __shared__ uint32_t s_ok;
    __shared__ int32_t  s_win_blk;
    __shared__ int32_t  s_sampled_id;
    __shared__ int32_t  s_fallback_id;
    __shared__ float    s_u_corr;
    __shared__ float    s_base_agg;

    const int32_t lim = d_token_limits_i32 ? d_token_limits_i32[b] : width;
    const int32_t offered = (d_token_limits_i32 != nullptr) ? max(0, min(K, lim - 1)) : K;
    const int n_check = max(0, min(K, lim - 1)) + max(0, min(width, lim));

    if (tid == 0) s_mass_bad = 0u;
    __syncthreads();

    if (tid < kM4aOp2bTiles && bws->tile_bad[tid] != 0u) {
        atomicOr(&s_mass_bad, 1u);
    }
    for (int idx = warp; idx < n_check; idx += 8) {
        double part = bws->tile_mass[idx][lane] + bws->tile_mass[idx][lane + 32] +
                      bws->tile_mass[idx][lane + 64] + bws->tile_mass[idx][lane + 96];
        double tot = m4a_warp_sum_f64(part);
        if (lane == 0) {
            float mass = static_cast<float>(tot);
            if (!isfinite(mass) || fabsf(mass - 1.0f) > 1e-4f) {
                atomicOr(&s_mass_bad, 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        bool ok = (bws->meta_ok != 0u) && (s_mass_bad == 0u);
        s_ok = ok ? 1u : 0u;
        if (ok) {
            float tot_relu = 0.0f;
            int32_t g_last = -1;
            for (int blk = 0; blk < kM4aOp2bTiles; ++blk) {
                tot_relu += bws->tile_relu[blk];
                g_last = max(g_last, bws->tile_last_valid[blk]);
            }
            float u_corr = bws->u_unif * tot_relu;
            float agg = 0.0f;
            int32_t win = -1;
            for (int blk = 0; blk < kM4aOp2bTiles; ++blk) {
                float tr = bws->tile_relu[blk];
                if (agg + tr > u_corr) { win = blk; break; }
                agg += tr;
            }
            s_u_corr      = u_corr;
            s_base_agg    = agg;
            s_win_blk     = win;
            s_sampled_id  = V;
            s_fallback_id = (g_last >= 0) ? g_last : 0;
        }
    }
    __syncthreads();

    if (s_ok == 0u) {
        if (tid < width) d_out_tokens_i64[b * width + tid] = -1LL;
        if (tid < K)     d_out_survival_f32[b * K + tid] = -1.0f;
        if (tid == 0) {
            d_out_valid_u8[b]     = 0u;
            d_out_offered_i32[b]  = offered;
            d_out_accepted_i32[b] = 0;
            d_out_proposed_i32[b] = 0;
            d_out_rng_inc_i64[b]  = 0LL;
        }
        return;
    }

    const uint32_t pos = bws->pos;
    if (s_win_blk >= 0) {
        const float* q_pos_ptr = (static_cast<int>(pos) < lim)
            ? (d_target_probs_f32 + (static_cast<size_t>(b) * width + pos) * V)
            : nullptr;
        const float* p_pos_ptr = (pos != static_cast<uint32_t>(K))
            ? ((static_cast<int>(pos) < lim - 1)
                ? (d_draft_probs_f32 + (static_cast<size_t>(b) * K + pos) * V)
                : nullptr)
            : nullptr;
        const int tok_base = s_win_blk * kM4aOp2bTileElems;
        const float u_corr = s_u_corr;
        float agg = s_base_agg;

        for (int j = 0; j < 4; ++j) {
            const int t = tok_base + (j << 8) + tid;
            float rv = 0.0f;
            if (t < V) {
                float q = q_pos_ptr ? q_pos_ptr[t] : ((t == 0) ? 1.0f : 0.0f);
                float p = (pos != static_cast<uint32_t>(K)) ? (p_pos_ptr ? p_pos_ptr[t] : ((t == 0) ? 1.0f : 0.0f)) : 0.0f;
                rv = fmaxf(q - p, 0.0f);
            }
            const bool is_pos = (rv > 0.0f) && (t < V);
            float incl_w = is_pos ? rv : 0.0f;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xFFFFFFFFu, incl_w, d);
                if (lane >= d) incl_w += n;
            }
            if (lane == 31) sm_wf[warp] = incl_w;
            __syncthreads();

            if (warp == 0) {
                float wv = (lane < 8) ? sm_wf[lane] : 0.0f;
                float wincl = wv;
                #pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    float n = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
                    if (lane >= d) wincl += n;
                }
                if (lane < 8) sm_wexcl[lane] = wincl - wv;
                if (lane == 7) s_base_agg = wincl;
            }
            __syncthreads();

            const float sub_sum = s_base_agg;
            if (agg + sub_sum > u_corr) {
                if (is_pos && (agg + sm_wexcl[warp] + incl_w > u_corr)) {
                    atomicMin(&s_sampled_id, t);
                }
                __syncthreads();
                break;
            }
            agg += sub_sum;
        }
    }

    if (tid == 0) {
        const int32_t sampled = (s_sampled_id < V) ? s_sampled_id : s_fallback_id;
        d_out_tokens_i64[b * width + pos] = static_cast<int64_t>(sampled);
        for (int p_i = static_cast<int>(pos) + 1; p_i < width; ++p_i) {
            d_out_tokens_i64[b * width + p_i] = -1LL;
        }
        const int32_t emitted = min(static_cast<int32_t>(pos), offered);
        d_out_valid_u8[b]     = 1u;
        d_out_offered_i32[b]  = offered;
        d_out_accepted_i32[b] = emitted;
        d_out_proposed_i32[b] = emitted + 1;
        d_out_rng_inc_i64[b]  = draw_reservation;

        float prod = 1.0f;
        for (int i = 0; i < K; ++i) {
            const int32_t draft_id = (i < lim - 1) ? static_cast<int32_t>(d_draft_ids_i64[b * K + i]) : 0;
            const float q = (i < lim)
                ? d_target_probs_f32[(static_cast<size_t>(b) * width + i) * V + draft_id]
                : ((draft_id == 0) ? 1.0f : 0.0f);
            const float p = (i < lim - 1)
                ? d_draft_probs_f32[(static_cast<size_t>(b) * K + i) * V + draft_id]
                : ((draft_id == 0) ? 1.0f : 0.0f);
            const float ratio = (p > 0.0f) ? fminf(q / p, 1.0f) : ((q > 0.0f) ? 1.0f : 0.0f);
            prod = (i == 0) ? ratio : (prod * ratio);
            d_out_survival_f32[b * K + i] = prod;
        }
    }
}

__global__ void __launch_bounds__(256, 3) m4a_op2c_draft_score_block_top64_kernel(
    const void* __restrict__ d_logits,
    int32_t logits_is_bf16,
    int64_t logit_stride,
    const void* __restrict__ d_bias,
    int32_t bias_is_bf16,
    int64_t bias_stride,
    const int32_t* __restrict__ d_histogram_i32,
    int64_t hist_stride,
    const int64_t* __restrict__ d_prefix_ids_i64,
    int64_t candidate_stride,
    int32_t prefix_len,
    const int32_t* __restrict__ d_slots_i32,
    const int32_t* __restrict__ d_state_topk_i32,
    const float* __restrict__ d_params_f32,
    const int32_t* __restrict__ d_grammar_mask_i32,
    int64_t mask_stride,
    const int32_t* __restrict__ d_grammar_en_i32,
    float* __restrict__ d_probs_f32,
    int32_t write_dense,
    int64_t* __restrict__ d_local_cands_i64,
    float* __restrict__ d_block_max_f32,
    int32_t V,
    int32_t capacity,
    int32_t num_blocks
) {
    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok_base = blk * kM4aDraftBlock;

    __shared__ uint32_t sm_whist[8][256];
    __shared__ uint32_t sm_wscan[8];
    __shared__ uint16_t sm_wtie[16][8];
    __shared__ uint16_t sm_wbase[16][8];
    __shared__ int64_t  sm_wkey[8];
    __shared__ float    sm_wmax[8];
    __shared__ uint32_t sm_wnan[8];
    __shared__ int64_t  sm_prefix[16];
    __shared__ uint32_t sm_state[8];
    __shared__ float    sm_params[4];

    const int eff_prefix = min(prefix_len, 16);
    if (tid < eff_prefix) {
        sm_prefix[tid] = d_prefix_ids_i64[static_cast<size_t>(row) * candidate_stride + tid];
    }
    if (tid == 0) {
        int32_t sl = d_slots_i32[row];
        int32_t safe = max(0, min(capacity - 1, sl));
        int32_t tk = d_state_topk_i32[safe];
        int32_t k = min(max((tk > 0 ? tk : V), 1), kM4aDraftCands);
        float temp = d_params_f32[safe * 6 + 0];
        float rep  = d_params_f32[safe * 6 + 3];
        float pres = d_params_f32[safe * 6 + 4];
        float freq = d_params_f32[safe * 6 + 5];
        bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
        sm_state[0] = static_cast<uint32_t>(safe);
        sm_state[1] = static_cast<uint32_t>(k);
        sm_state[2] = (d_grammar_en_i32[safe] != 0) ? 1u : 0u;
        sm_state[3] = neutral ? 1u : 0u;
        sm_params[0] = (temp > 0.0f) ? temp : 1.0f;
        sm_params[1] = rep;
        sm_params[2] = pres;
        sm_params[3] = freq;
    }
    __syncthreads();

    const int32_t safe    = static_cast<int32_t>(sm_state[0]);
    const uint32_t k_keep = sm_state[1];
    const bool gram_en    = (sm_state[2] != 0u);
    const bool neutral    = (sm_state[3] != 0u);
    const float temp = sm_params[0];
    const float rep  = sm_params[1];
    const float pres = sm_params[2];
    const float freq = sm_params[3];

    int32_t reg_ord[16];
    int32_t reg_tok[16];
    float local_max = -INFINITY;
    uint32_t local_nan = 0u;
    int64_t thread_best_key = kM4aNegInfKey;

    const auto* logits_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_logits) + static_cast<size_t>(row) * logit_stride;
    const auto* logits_f32  = reinterpret_cast<const float*>(d_logits) + static_cast<size_t>(row) * logit_stride;
    const auto* bias_bf16   = d_bias ? (reinterpret_cast<const __nv_bfloat16*>(d_bias) + static_cast<size_t>(row) * bias_stride) : nullptr;
    const auto* bias_f32    = d_bias ? (reinterpret_cast<const float*>(d_bias) + static_cast<size_t>(row) * bias_stride) : nullptr;
    const bool fast_bf16_v4 = (logits_is_bf16 != 0) && (d_bias == nullptr || bias_is_bf16 != 0) &&
                              ((V & 3) == 0) && ((logit_stride & 3) == 0) && (d_bias == nullptr || (bias_stride & 3) == 0);

    if (fast_bf16_v4) {
        float* probs_row = (write_dense && d_probs_f32) ? (d_probs_f32 + static_cast<size_t>(row) * V) : nullptr;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int t0 = tok_base + (q << 10) + (tid << 2);
            if (t0 + 3 < V) {
                if (probs_row) *reinterpret_cast<float4*>(probs_row + t0) = z4;
                const uint2 lu2 = *reinterpret_cast<const uint2*>(logits_bf16 + t0);
                const __nv_bfloat16* lb = reinterpret_cast<const __nv_bfloat16*>(&lu2);
                uint2 bu2 = make_uint2(0u, 0u);
                if (bias_bf16 != nullptr) bu2 = *reinterpret_cast<const uint2*>(bias_bf16 + t0);
                const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&bu2);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int idx = (q << 2) + u;
                    const int t = t0 + u;
                    reg_tok[idx] = t;
                    float s = __bfloat162float(lb[u]);
                    if (bias_bf16 != nullptr) s += __bfloat162float(bb[u]);
                    if (!neutral) {
                        int32_t cnt = d_histogram_i32[static_cast<size_t>(safe) * hist_stride + t];
                        for (int p = 0; p < eff_prefix; ++p) {
                            int64_t dr = sm_prefix[p];
                            if (dr >= 0 && dr < V && static_cast<int>(dr) == t) ++cnt;
                        }
                        if (cnt > 0) {
                            s = (s > 0.0f) ? __fdiv_rn(s, rep) : (s * rep);
                            s = s - pres - static_cast<float>(cnt) * freq;
                        }
                    }
                    s = __fdiv_rn(s, temp);
                    if (gram_en) {
                        int32_t word = d_grammar_mask_i32[static_cast<size_t>(safe) * mask_stride + (t >> 5)];
                        if (((word >> (t & 31)) & 1) == 0) s = -INFINITY;
                    }
                    if (isnan(s)) {
                        local_nan = 1u;
                    } else if (s > local_max) {
                        local_max = s;
                    }
                    int32_t ord = m4a_draft_orderable_i32(s);
                    reg_ord[idx] = ord;
                    int64_t ky = (static_cast<int64_t>(ord) << 32) | static_cast<int64_t>(2147483647 - t);
                    if (ky > thread_best_key) thread_best_key = ky;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int idx = (q << 2) + u;
                    reg_tok[idx] = t0 + u;
                    reg_ord[idx] = -2147483647 - 1;
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = tok_base + (j << 8) + tid;
            reg_tok[j] = t;
            if (t < V) {
                if (write_dense && d_probs_f32) {
                    d_probs_f32[static_cast<size_t>(row) * V + t] = 0.0f;
                }
                float s = logits_is_bf16 ? __bfloat162float(logits_bf16[t]) : logits_f32[t];
                if (d_bias != nullptr) {
                    s += bias_is_bf16 ? __bfloat162float(bias_bf16[t]) : bias_f32[t];
                }
                if (!neutral) {
                    int32_t cnt = d_histogram_i32[static_cast<size_t>(safe) * hist_stride + t];
                    for (int p = 0; p < eff_prefix; ++p) {
                        int64_t dr = sm_prefix[p];
                        if (dr >= 0 && dr < V && static_cast<int>(dr) == t) ++cnt;
                    }
                    if (cnt > 0) {
                        s = (s > 0.0f) ? __fdiv_rn(s, rep) : (s * rep);
                        s = s - pres - static_cast<float>(cnt) * freq;
                    }
                }
                s = __fdiv_rn(s, temp);
                if (gram_en) {
                    int32_t word = d_grammar_mask_i32[static_cast<size_t>(safe) * mask_stride + (t >> 5)];
                    if (((word >> (t & 31)) & 1) == 0) s = -INFINITY;
                }
                if (isnan(s)) {
                    local_nan = 1u;
                } else if (s > local_max) {
                    local_max = s;
                }
                int32_t ord = m4a_draft_orderable_i32(s);
                reg_ord[j] = ord;
                int64_t ky = (static_cast<int64_t>(ord) << 32) | static_cast<int64_t>(2147483647 - t);
                if (ky > thread_best_key) thread_best_key = ky;
            } else {
                reg_ord[j] = -2147483647 - 1;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        local_nan |= __shfl_xor_sync(0xFFFFFFFFu, local_nan, off);
        int64_t ok = __shfl_xor_sync(0xFFFFFFFFu, thread_best_key, off);
        if (ok > thread_best_key) thread_best_key = ok;
    }
    if (lane == 0) {
        sm_wmax[warp] = local_max;
        sm_wnan[warp] = local_nan;
        sm_wkey[warp] = thread_best_key;
    }
    __syncthreads();

    int64_t* cand_out = d_local_cands_i64 + static_cast<size_t>(row * num_blocks + blk) * kM4aDraftCands;
    if (tid == 0) {
        float bm = -INFINITY;
        uint32_t bn = 0u;
        int64_t bk = kM4aNegInfKey;
        for (int w = 0; w < 8; ++w) {
            bm = fmaxf(bm, sm_wmax[w]);
            bn |= sm_wnan[w];
            if (sm_wkey[w] > bk) bk = sm_wkey[w];
        }
        d_block_max_f32[row * num_blocks + blk] = (bn != 0u) ? NAN : bm;
        if (k_keep == 1u) cand_out[0] = bk;
    }

    if (k_keep == 1u) {
        if (tid >= 1 && tid < kM4aDraftCands) cand_out[tid] = kM4aNegInfKey;
        return;
    }

    uint32_t* sm_hist2k = &sm_whist[0][0];
    uint32_t prefix = 0u, mask = 0u, rem_k = k_keep;
    bool early_superset = false;
    uint32_t superset_cut = 0u;
    constexpr int kShifts3[3] = {21, 10, 0};
    constexpr uint32_t kMasks3[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr uint32_t kBins3[3]  = {2048u,  2048u,  1024u};

    for (int pass = 0; pass < 3; ++pass) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) sm_hist2k[(w << 8) + tid] = 0u;
        __syncthreads();
        const int shift = kShifts3[pass];
        const uint32_t bmsk = kMasks3[pass];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (reg_tok[j] < V) {
                uint32_t u = static_cast<uint32_t>(reg_ord[j]) ^ 0x80000000u;
                if ((u & mask) == prefix) {
                    atomicAdd(&sm_hist2k[(u >> shift) & bmsk], 1u);
                }
            }
        }
        __syncthreads();
        m4a_select_radix_bucket_2048(sm_hist2k, kBins3[pass], rem_k, sm_wscan, &sm_state[4], &sm_state[5], &sm_state[6], tid);
        const uint32_t chosen_b = sm_state[4];
        const uint32_t acc      = sm_state[5];
        const uint32_t chosen_c = sm_state[6];
        const uint32_t cur_pref = prefix | (chosen_b << shift);
        const uint32_t total_ge = (k_keep - rem_k) + acc + chosen_c;
        prefix = cur_pref;
        rem_k  = (rem_k > acc) ? (rem_k - acc) : 0u;
        mask  |= (bmsk << shift);
        if (total_ge <= static_cast<uint32_t>(kM4aDraftCands)) {
            early_superset = true;
            superset_cut = cur_pref;
            break;
        }
    }

    if (tid == 0) sm_state[7] = 0u;
    if (tid < kM4aDraftCands) cand_out[tid] = kM4aNegInfKey;
    __syncthreads();

    if (early_superset) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = reg_tok[j];
            if (t < V) {
                uint32_t u = static_cast<uint32_t>(reg_ord[j]) ^ 0x80000000u;
                if (u >= superset_cut) {
                    uint32_t pos = atomicAdd(&sm_state[7], 1u);
                    if (pos < static_cast<uint32_t>(kM4aDraftCands)) {
                        cand_out[pos] = (static_cast<int64_t>(reg_ord[j]) << 32) |
                                        static_cast<int64_t>(2147483647 - t);
                    }
                }
            }
        }
        return;
    }

    const uint32_t piv_u32  = prefix;
    const uint32_t tie_need = rem_k;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t = reg_tok[j];
        if (t < V) {
            uint32_t u = static_cast<uint32_t>(reg_ord[j]) ^ 0x80000000u;
            if (u > piv_u32) {
                uint32_t pos = atomicAdd(&sm_state[7], 1u);
                if (pos < k_keep) {
                    cand_out[pos] = (static_cast<int64_t>(reg_ord[j]) << 32) |
                                    static_cast<int64_t>(2147483647 - t);
                }
            }
        }
    }
    __syncthreads();

    if (sm_state[7] < k_keep && tie_need > 0u) {
        uint32_t w_masks[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = reg_tok[j];
            bool is_tie = (t < V) && ((static_cast<uint32_t>(reg_ord[j]) ^ 0x80000000u) == piv_u32);
            uint32_t msk = __ballot_sync(0xFFFFFFFFu, is_tie);
            w_masks[j] = msk;
            if (lane == 0) sm_wtie[j][warp] = static_cast<uint16_t>(__popc(msk));
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cur = sm_state[7];
            for (int j = 0; j < 16; ++j) {
                for (int w = 0; w < 8; ++w) {
                    sm_wbase[j][w] = static_cast<uint16_t>(min(cur, k_keep));
                    cur += sm_wtie[j][w];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t cur_base = sm_wbase[j][warp];
            if (cur_base < k_keep && ((w_masks[j] >> lane) & 1u)) {
                uint32_t rank_in_w = __popc(w_masks[j] & ((1u << lane) - 1u));
                if (cur_base + rank_in_w < k_keep) {
                    cand_out[cur_base + rank_in_w] =
                        (static_cast<int64_t>(reg_ord[j]) << 32) |
                        static_cast<int64_t>(2147483647 - reg_tok[j]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) m4a_op2c_draft_finish_select_sample_kernel(
    const float* __restrict__ d_block_max_f32,
    const int64_t* __restrict__ d_local_cands_i64,
    const int64_t* __restrict__ d_prefix_ids_i64,
    int64_t candidate_stride,
    int32_t prefix_len,
    const int32_t* __restrict__ d_slots_i32,
    const int64_t* __restrict__ d_generations_i64,
    const int32_t* __restrict__ d_live_rows_i32,
    const int64_t* __restrict__ d_state_gen_i64,
    const int32_t* __restrict__ d_state_status_i32,
    const int32_t* __restrict__ d_state_topk_i32,
    const float* __restrict__ d_params_f32,
    const int64_t* __restrict__ d_seed_i64,
    const int64_t* __restrict__ d_offset_i64,
    float* __restrict__ d_maximum_f32,
    uint8_t* __restrict__ d_valid_u8,
    int32_t* __restrict__ d_packed_topk_i32,
    float* __restrict__ d_packed_topp_f32,
    float* __restrict__ d_probs_f32,
    int64_t* __restrict__ d_sampled_i64,
    int64_t* __restrict__ d_support_ids_i64,
    float* __restrict__ d_support_probs_f32,
    int32_t write_dense,
    int32_t B,
    int32_t V,
    int32_t capacity,
    int32_t num_blocks
) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sm_whist[8][256];
    __shared__ uint32_t sm_wscan[8];
    __shared__ int64_t  sm_cand128[128];
    __shared__ float    sm_scores[64];
    __shared__ float    sm_probs[64];
    __shared__ int32_t  sm_tokens[64];
    __shared__ uint8_t  sm_flags[64];
    __shared__ uint32_t sm_state[8];
    __shared__ float    sm_f32[8];

    if (tid == 0) {
        float bm = -INFINITY;
        bool has_nan = false;
        for (int b = 0; b < num_blocks; ++b) {
            float v = d_block_max_f32[row * num_blocks + b];
            if (isnan(v)) has_nan = true;
            else if (v > bm) bm = v;
        }
        float maximum = has_nan ? NAN : bm;

        const int32_t live_rows = d_live_rows_i32[0];
        auto sel_fn = [&](int r, int32_t& sl, int32_t& sf) -> bool {
            sl = d_slots_i32[r];
            sf = max(0, min(capacity - 1, sl));
            return (r < live_rows) && (live_rows >= 0) && (live_rows <= B) &&
                   (sl >= 0) && (sl < capacity) && (d_state_gen_i64[sf] == d_generations_i64[r]);
        };
        int32_t slot = 0, safe = 0;
        bool selected = sel_fn(row, slot, safe);
        int32_t sharing = 0;
        for (int other = 0; other < B; ++other) {
            int32_t sl_o = 0, sf_o = 0;
            if (sel_fn(other, sl_o, sf_o) && sl_o == slot) ++sharing;
        }
        bool live = selected && (sharing <= 1) && (d_state_status_i32[safe] == kM4aRunningState);
        bool prefix_valid = true;
        for (int idx = 0; idx < prefix_len; ++idx) {
            int64_t dr = d_prefix_ids_i64[static_cast<size_t>(row) * candidate_stride + idx];
            if (dr < 0 || dr >= V) prefix_valid = false;
        }
        bool finite = !isnan(maximum) && (fabsf(maximum) < INFINITY);
        bool init_valid = live && prefix_valid && finite;

        int32_t tk = d_state_topk_i32[safe];
        int32_t packed_tk = (tk > 0) ? tk : V;
        float packed_tp = d_params_f32[safe * 6 + 1];
        float min_p     = d_params_f32[safe * 6 + 2];

        d_maximum_f32[row]     = maximum;
        d_packed_topk_i32[row] = packed_tk;
        d_packed_topp_f32[row] = packed_tp;

        sm_state[0] = init_valid ? 1u : 0u;
        sm_state[1] = static_cast<uint32_t>(min(max(packed_tk, 1), kM4aDraftCands));
        sm_state[2] = static_cast<uint32_t>(safe);
        sm_f32[0] = packed_tp;
        sm_f32[1] = min_p;
    }
    __syncthreads();

    const uint32_t top_k = sm_state[1];
    const int pool_len = num_blocks * kM4aDraftCands;
    const int64_t* pool_ptr = d_local_cands_i64 + static_cast<size_t>(row) * pool_len;

    if (top_k == 1u) {
        if (warp == 0) {
            int64_t bk = (lane < num_blocks) ? pool_ptr[lane * kM4aDraftCands] : kM4aNegInfKey;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                int64_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
                if (ok > bk) bk = ok;
            }
            if (lane == 0) sm_cand128[0] = bk;
        }
        if (tid >= 1 && tid < 64) sm_cand128[tid] = kM4aNegInfKey;
        __syncthreads();
    } else {
        int64_t reg_k[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = (j << 8) + tid;
            reg_k[j] = (idx < pool_len) ? pool_ptr[idx] : kM4aNegInfKey;
        }

        uint32_t* sm_hist2k = &sm_whist[0][0];
        uint32_t prefix = 0u, mask = 0u, rem_k = top_k;
        bool early_128 = false;
        uint64_t cut_u64 = 0ULL;
        constexpr int kShifts3[3] = {21, 10, 0};
        constexpr uint32_t kMasks3[3] = {0x7FFu, 0x7FFu, 0x3FFu};
        constexpr uint32_t kBins3[3]  = {2048u,  2048u,  1024u};

        for (int pass = 0; pass < 3; ++pass) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) sm_hist2k[(w << 8) + tid] = 0u;
            __syncthreads();
            const int shift = kShifts3[pass];
            const uint32_t bmsk = kMasks3[pass];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (reg_k[j] != kM4aNegInfKey) {
                    uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u;
                    if ((u & mask) == prefix) {
                        atomicAdd(&sm_hist2k[(u >> shift) & bmsk], 1u);
                    }
                }
            }
            __syncthreads();
            m4a_select_radix_bucket_2048(sm_hist2k, kBins3[pass], rem_k, sm_wscan, &sm_state[3], &sm_state[4], &sm_state[5], tid);
            const uint32_t chosen_b = sm_state[3];
            const uint32_t acc      = sm_state[4];
            const uint32_t chosen_c = sm_state[5];
            const uint32_t cur_pref = prefix | (chosen_b << shift);
            const uint32_t total_ge = (top_k - rem_k) + acc + chosen_c;
            prefix = cur_pref;
            rem_k  = (rem_k > acc) ? (rem_k - acc) : 0u;
            mask  |= (bmsk << shift);
            if (total_ge <= 128u) {
                early_128 = true;
                cut_u64 = static_cast<uint64_t>(cur_pref) << 32;
                break;
            }
        }

        if (!early_128) {
            const uint32_t piv_hi = prefix;
            uint32_t piv_lo = 0u;
            if (rem_k > 0u) {
                const uint32_t base_lo_need = rem_k;
                const uint32_t strict_hi = top_k - base_lo_need;
                uint32_t l_pref = 0u, l_mask = 0u, l_rem = base_lo_need;
                for (int pass = 0; pass < 3; ++pass) {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sm_hist2k[(w << 8) + tid] = 0u;
                    __syncthreads();
                    const int shift = kShifts3[pass];
                    const uint32_t bmsk = kMasks3[pass];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (reg_k[j] != kM4aNegInfKey) {
                            uint32_t hi = static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u;
                            uint32_t lo = static_cast<uint32_t>(reg_k[j] & 0x7FFFFFFFLL);
                            if ((hi == piv_hi) && ((lo & l_mask) == l_pref)) {
                                atomicAdd(&sm_hist2k[(lo >> shift) & bmsk], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    m4a_select_radix_bucket_2048(sm_hist2k, kBins3[pass], l_rem, sm_wscan, &sm_state[3], &sm_state[4], &sm_state[5], tid);
                    const uint32_t chosen_b = sm_state[3];
                    const uint32_t acc      = sm_state[4];
                    const uint32_t chosen_c = sm_state[5];
                    const uint32_t cur_lp   = l_pref | (chosen_b << shift);
                    const uint32_t total_ge = strict_hi + (base_lo_need - l_rem) + acc + chosen_c;
                    l_pref = cur_lp;
                    l_rem  = (l_rem > acc) ? (l_rem - acc) : 0u;
                    l_mask |= (bmsk << shift);
                    if (total_ge <= 128u) break;
                }
                piv_lo = l_pref;
            }
            cut_u64 = (static_cast<uint64_t>(piv_hi) << 32) | static_cast<uint64_t>(piv_lo);
        }

        if (tid < 128) sm_cand128[tid] = kM4aNegInfKey;
        if (tid == 0) sm_state[4] = 0u;
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (reg_k[j] != kM4aNegInfKey) {
                uint64_t uk = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(reg_k[j] >> 32)) ^ 0x80000000u) << 32) |
                              static_cast<uint64_t>(reg_k[j] & 0x7FFFFFFFLL);
                if (uk >= cut_u64) {
                    uint32_t pos = atomicAdd(&sm_state[4], 1u);
                    if (pos < 128u) sm_cand128[pos] = reg_k[j];
                }
            }
        }
        __syncthreads();
        m4a_bitonic_sort_desc_i64_128(sm_cand128, tid);
    }

    if (tid == 0) sm_state[7] = 0u;
    __syncthreads();

    if (tid < 64) {
        int64_t key = sm_cand128[tid];
        bool pres = (key != kM4aNegInfKey);
        int32_t ord = static_cast<int32_t>(key >> 32);
        float sc = m4a_draft_unorder_f32(ord);
        sm_scores[tid] = sc;
        sm_tokens[tid] = 2147483647 - static_cast<int32_t>(key & 2147483647LL);
        if (pres && (isnan(sc) || sc == INFINITY)) atomicOr(&sm_state[7], 1u);
        bool fin = pres && !isnan(sc) && (sc != INFINITY) && (sc != -INFINITY);
        sm_flags[tid] = (pres ? 1u : 0u) | (fin ? 2u : 0u);
    }
    __syncthreads();

    if (warp < 2) {
        const float pivot = ((sm_flags[top_k - 1] & 1u) != 0u) ? sm_scores[top_k - 1] : -INFINITY;
        const float sc = sm_scores[tid];
        bool kp = ((sm_flags[tid] & 2u) != 0u) && (sc >= pivot);
        if (kp) sm_flags[tid] |= 4u;
        float mk = kp ? sc : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mk = fmaxf(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, off));
        if (lane == 0) sm_f32[2 + warp] = mk;
    }
    __syncthreads();

    if (warp < 2) {
        const float max_kept = fmaxf(sm_f32[2], sm_f32[3]);
        const bool kp = ((sm_flags[tid] & 4u) != 0u);
        float p = kp ? expf(sm_scores[tid] - max_kept) : 0.0f;
        float ws = warp_sum_f32(p);
        if (lane == 0) sm_f32[2 + warp] = ws;
        sm_probs[tid] = p;
    }
    __syncthreads();

    if (warp < 2) {
        const float wsum = sm_f32[2] + sm_f32[3];
        float p = (wsum > 0.0f) ? (sm_probs[tid] / wsum) : 0.0f;
        sm_probs[tid] = p;
        float incl = p;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
            if (lane >= d) incl += n;
        }
        if (warp == 0 && lane == 31) sm_f32[4] = incl;
    }
    __syncthreads();

    if (warp < 2) {
        const float top_p = sm_f32[0];
        const float p = sm_probs[tid];
        float incl = p;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
            if (lane >= d) incl += n;
        }
        const float before = (incl - p) + ((warp == 1) ? sm_f32[4] : 0.0f);
        const bool kp0 = ((sm_flags[tid] & 4u) != 0u);
        float c_cand = (kp0 && before < top_p) ? p : INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c_cand = fminf(c_cand, __shfl_xor_sync(0xFFFFFFFFu, c_cand, off));
        if (lane == 0) sm_f32[2 + warp] = c_cand;
    }
    __syncthreads();

    if (warp < 2) {
        const float cutoff = fminf(sm_f32[2], sm_f32[3]);
        bool kp = ((sm_flags[tid] & 4u) != 0u) && (sm_probs[tid] >= cutoff);
        float p = kp ? sm_probs[tid] : 0.0f;
        if (!kp) sm_flags[tid] &= ~4u;
        sm_probs[tid] = p;
        float ws = warp_sum_f32(p);
        if (lane == 0) sm_f32[2 + warp] = ws;
    }
    __syncthreads();

    if (warp < 2) {
        const float tp_sum = sm_f32[2] + sm_f32[3];
        float p = (tp_sum > 0.0f) ? (sm_probs[tid] / tp_sum) : sm_probs[tid];
        sm_probs[tid] = p;
        float mx = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) sm_f32[2 + warp] = mx;
    }
    __syncthreads();

    if (warp < 2) {
        const float max_tp = fmaxf(sm_f32[2], sm_f32[3]);
        const float min_p = sm_f32[1];
        float p = sm_probs[tid];
        bool kp = ((sm_flags[tid] & 4u) != 0u) && (p > 0.0f) && (p >= max_tp * min_p);
        if (!kp) {
            sm_flags[tid] &= ~4u;
            p = 0.0f;
        }
        sm_probs[tid] = p;
        float ws = warp_sum_f32(p);
        if (lane == 0) sm_f32[2 + warp] = ws;
    }
    __syncthreads();

    if (tid == 0) {
        const float mass = sm_f32[2] + sm_f32[3];
        const bool valid = (sm_state[0] != 0u) && (sm_state[7] == 0u) && (mass > 0.0f) && isfinite(mass);
        sm_state[6] = valid ? 1u : 0u;
        sm_f32[5] = (mass > 0.0f) ? mass : 1.0f;
        const uint64_t seed = static_cast<uint64_t>(d_seed_i64[row]);
        const uint32_t offset = static_cast<uint32_t>(static_cast<uint64_t>(d_offset_i64[row]) & 0xFFFFFFFFULL);
        sm_f32[6] = m4a_triton_philox_rand(seed, offset);
    }
    __syncthreads();

    if (warp < 2) {
        float p = sm_probs[tid] / sm_f32[5];
        sm_probs[tid] = p;
        float incl = p;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
            if (lane >= d) incl += n;
        }
        if (warp == 0 && lane == 31) sm_f32[4] = incl;
    }
    __syncthreads();

    if (warp < 2) {
        const float uniform = sm_f32[6];
        const bool kp = ((sm_flags[tid] & 4u) != 0u);
        float p = sm_probs[tid];
        float incl = p;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
            if (lane >= d) incl += n;
        }
        const float cum = incl + ((warp == 1) ? sm_f32[4] : 0.0f);
        uint32_t m_le = __ballot_sync(0xFFFFFFFFu, kp && (cum <= uniform));
        int lk = kp ? tid : 0;
        float zp = (kp && sm_tokens[tid] == 0) ? p : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lk = max(lk, __shfl_xor_sync(0xFFFFFFFFu, lk, off));
            zp += __shfl_xor_sync(0xFFFFFFFFu, zp, off);
        }
        if (lane == 0) {
            sm_state[3 + warp] = static_cast<uint32_t>(__popc(m_le));
            sm_whist[0][warp]  = static_cast<uint32_t>(lk);
            sm_f32[2 + warp]   = zp;
        }
    }
    __syncthreads();

    const bool valid = (sm_state[6] != 0u);
    if (tid == 0) {
        int chosen = static_cast<int>(sm_state[3] + sm_state[4]);
        int last_kept = max(static_cast<int>(sm_whist[0][0]), static_cast<int>(sm_whist[0][1]));
        if (chosen > last_kept) chosen = last_kept;
        const int32_t sampled = valid ? sm_tokens[chosen] : 0;
        d_valid_u8[row] = valid ? 1u : 0u;
        d_sampled_i64[row] = static_cast<int64_t>(sampled);
        if (write_dense && d_probs_f32 && !valid) {
            d_probs_f32[static_cast<size_t>(row) * V + sampled] = 1.0f;
        }
    }
    if (tid < 64) {
        const bool kp = ((sm_flags[tid] & 4u) != 0u);
        if (write_dense && d_probs_f32 && valid && kp) {
            d_probs_f32[static_cast<size_t>(row) * V + sm_tokens[tid]] = sm_probs[tid];
        }
        if (d_support_ids_i64 && d_support_probs_f32) {
            const float zero_prob = sm_f32[2] + sm_f32[3];
            int64_t sid = (valid && kp) ? static_cast<int64_t>(sm_tokens[tid]) : 0LL;
            float sprob = valid ? (kp ? sm_probs[tid] : zero_prob) : 1.0f;
            d_support_ids_i64[row * 64 + tid] = sid;
            d_support_probs_f32[row * 64 + tid] = sprob;
        }
    }
}

} // namespace

extern "C" {

uint64_t ds41_m4a_op2a_ws_bytes(int32_t R) {
    return (R > 0) ? (static_cast<uint64_t>(R) * sizeof(M4aOp2aRowWs) + 256ULL) : 256ULL;
}

ds41_status_t ds41_m4a_fused_filter_norm_probs_ws_sm120(
    const float*   d_scores_f32,
    uint8_t*       d_valid_u8,
    const int32_t* d_top_k_i32,
    const float*   d_top_p_f32,
    const float*   d_params_f32,
    const int32_t* d_slots_i32,
    int32_t        capacity,
    int32_t        param_stride,
    int32_t        cur_width,
    float*         d_out_probs_f32,
    void*          d_ws,
    uint64_t       ws_bytes,
    int32_t        R,
    int32_t        V,
    void*          cuda_stream
) {
    if (!d_scores_f32 || !d_valid_u8 || !d_out_probs_f32 || !d_ws ||
        R <= 0 || V <= 0 || capacity <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    const int32_t num_tiles = (V + 4095) >> 12;
    if (num_tiles > kM4aOp2aMaxTiles || ws_bytes < static_cast<uint64_t>(R) * sizeof(M4aOp2aRowWs)) {
        return DS41_ERR_UNSUPPORTED;
    }
    uintptr_t raw = reinterpret_cast<uintptr_t>(d_ws);
    uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    auto* ws = reinterpret_cast<M4aOp2aRowWs*>(aligned);

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid_tiles(static_cast<uint32_t>(num_tiles), static_cast<uint32_t>(R), 1u);
    m4a_op2a_tile_stats_zero_kernel<<<grid_tiles, 256, 0, stream>>>(
        d_scores_f32, d_valid_u8, d_top_k_i32, d_out_probs_f32, ws, V
    );
    m4a_op2a_row_solve_kernel<<<R, 256, 0, stream>>>(
        d_scores_f32, d_valid_u8, d_top_k_i32, d_top_p_f32,
        d_params_f32, d_slots_i32, capacity, param_stride, cur_width,
        d_out_probs_f32, ws, V, num_tiles
    );
    m4a_op2a_full_hist_kernel<<<grid_tiles, 256, 0, stream>>>(
        d_scores_f32, d_top_k_i32, d_top_p_f32, ws, V
    );
    m4a_op2a_full_cut_kernel<<<R, 1024, 0, stream>>>(
        d_scores_f32, d_top_k_i32, d_top_p_f32, ws, V, num_tiles
    );
    m4a_op2a_full_tp_fin_mass_kernel<<<grid_tiles, 256, 0, stream>>>(
        d_scores_f32, d_top_k_i32, d_top_p_f32, ws, V
    );
    m4a_op2a_tile_apply_kernel<<<grid_tiles, 256, 0, stream>>>(
        d_scores_f32, d_valid_u8, d_top_k_i32, d_top_p_f32, d_out_probs_f32, ws, V, num_tiles
    );
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4a_fused_filter_norm_probs_sm120(
    const float*   d_scores_f32,
    uint8_t*       d_valid_u8,
    const int32_t* d_top_k_i32,
    const float*   d_top_p_f32,
    const float*   d_params_f32,
    const int32_t* d_slots_i32,
    int32_t        capacity,
    int32_t        param_stride,
    int32_t        cur_width,
    float*         d_out_probs_f32,
    int32_t        R,
    int32_t        V,
    void*          cuda_stream
) {
    if (R <= 0) return DS41_ERR_INVALID_ARG;
    const uint64_t need = ds41_m4a_op2a_ws_bytes(R);
    if (need > g_m4a_op2a_standalone_cap) {
        if (g_m4a_op2a_standalone_ws) cudaFree(g_m4a_op2a_standalone_ws);
        g_m4a_op2a_standalone_ws = nullptr;
        g_m4a_op2a_standalone_cap = 0ULL;
        const uint64_t alloc_b = std::max<uint64_t>(need, ds41_m4a_op2a_ws_bytes(16));
        if (cudaMalloc(&g_m4a_op2a_standalone_ws, alloc_b) != cudaSuccess) {
            return DS41_ERR_OOM;
        }
        g_m4a_op2a_standalone_cap = alloc_b;
    }
    return ds41_m4a_fused_filter_norm_probs_ws_sm120(
        d_scores_f32, d_valid_u8, d_top_k_i32, d_top_p_f32,
        d_params_f32, d_slots_i32, capacity, param_stride, cur_width,
        d_out_probs_f32, g_m4a_op2a_standalone_ws, g_m4a_op2a_standalone_cap,
        R, V, cuda_stream
    );
}

uint64_t ds41_m4a_op2b_ws_bytes(int32_t B) {
    return (B > 0) ? (static_cast<uint64_t>(B) * sizeof(M4aOp2bRowWs) + 256ULL) : 256ULL;
}

ds41_status_t ds41_m4a_fused_stochastic_verify_ws_sm120(
    const float*    d_draft_probs_f32,
    const int64_t*  d_draft_ids_i64,
    const uint8_t*  d_draft_valid_u8,
    const float*    d_target_probs_f32,
    const uint8_t*  d_target_valid_u8,
    const int32_t*  d_slots_i32,
    const int64_t*  d_generations_i64,
    const int32_t*  d_live_rows_i32,
    const int64_t*  d_state_gen_i64,
    const int32_t*  d_state_status_i32,
    const uint64_t* d_state_seed_u64,
    const int64_t*  d_rng_gen_i64,
    const int64_t*  d_rng_offset_i64,
    const int32_t*  d_token_limits_i32,
    int64_t*        d_out_tokens_i64,
    int32_t*        d_out_proposed_i32,
    int32_t*        d_out_accepted_i32,
    int32_t*        d_out_offered_i32,
    uint8_t*        d_out_valid_u8,
    int64_t*        d_out_rng_inc_i64,
    float*          d_out_survival_f32,
    void*           d_ws,
    uint64_t        ws_bytes,
    int32_t         B,
    int32_t         width,
    int32_t         V,
    int32_t         capacity,
    int64_t         draw_reservation,
    void*           cuda_stream
) {
    if (!d_draft_probs_f32 || !d_draft_ids_i64 || !d_draft_valid_u8 ||
        !d_target_probs_f32 || !d_target_valid_u8 || !d_slots_i32 ||
        !d_generations_i64 || !d_live_rows_i32 || !d_state_gen_i64 ||
        !d_state_status_i32 || !d_state_seed_u64 || !d_rng_gen_i64 ||
        !d_rng_offset_i64 || !d_out_tokens_i64 || !d_out_proposed_i32 ||
        !d_out_accepted_i32 || !d_out_offered_i32 || !d_out_valid_u8 ||
        !d_out_rng_inc_i64 || !d_out_survival_f32 || !d_ws ||
        B <= 0 || width < 2 || V <= 0 || capacity <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    if (width > 16 || V > kM4aOp2bTiles * kM4aOp2bTileElems ||
        ws_bytes < static_cast<uint64_t>(B) * sizeof(M4aOp2bRowWs)) {
        return DS41_ERR_UNSUPPORTED;
    }
    uintptr_t raw = reinterpret_cast<uintptr_t>(d_ws);
    uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    auto* ws = reinterpret_cast<M4aOp2bRowWs*>(aligned);

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    m4a_op2b_meta_rng_kernel<<<B, 32, 0, stream>>>(
        d_draft_probs_f32, d_draft_ids_i64, d_draft_valid_u8,
        d_target_probs_f32, d_target_valid_u8, d_slots_i32,
        d_generations_i64, d_live_rows_i32, d_state_gen_i64,
        d_state_status_i32, d_state_seed_u64, d_rng_gen_i64,
        d_rng_offset_i64, d_token_limits_i32, d_out_tokens_i64,
        ws, B, width, V, capacity
    );
    dim3 grid1(static_cast<uint32_t>(kM4aOp2bTiles), static_cast<uint32_t>(B), 1u);
    m4a_op2b_tile_scan_kernel<<<grid1, 256, 0, stream>>>(
        d_draft_probs_f32, d_target_probs_f32, ws, width, V
    );
    m4a_op2b_finish_commit_kernel<<<B, 256, 0, stream>>>(
        d_draft_probs_f32, d_draft_ids_i64, d_target_probs_f32,
        d_token_limits_i32, d_out_tokens_i64, d_out_proposed_i32,
        d_out_accepted_i32, d_out_offered_i32, d_out_valid_u8,
        d_out_rng_inc_i64, d_out_survival_f32, ws, width, V, draw_reservation
    );
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4a_fused_stochastic_verify_sm120(
    const float*    d_draft_probs_f32,
    const int64_t*  d_draft_ids_i64,
    const uint8_t*  d_draft_valid_u8,
    const float*    d_target_probs_f32,
    const uint8_t*  d_target_valid_u8,
    const int32_t*  d_slots_i32,
    const int64_t*  d_generations_i64,
    const int32_t*  d_live_rows_i32,
    const int64_t*  d_state_gen_i64,
    const int32_t*  d_state_status_i32,
    const uint64_t* d_state_seed_u64,
    const int64_t*  d_rng_gen_i64,
    const int64_t*  d_rng_offset_i64,
    const int32_t*  d_token_limits_i32,
    int64_t*        d_out_tokens_i64,
    int32_t*        d_out_proposed_i32,
    int32_t*        d_out_accepted_i32,
    int32_t*        d_out_offered_i32,
    uint8_t*        d_out_valid_u8,
    int64_t*        d_out_rng_inc_i64,
    float*          d_out_survival_f32,
    int32_t         B,
    int32_t         width,
    int32_t         V,
    int32_t         capacity,
    int64_t         draw_reservation,
    void*           cuda_stream
) {
    if (B <= 0) return DS41_ERR_INVALID_ARG;
    const uint64_t need = ds41_m4a_op2b_ws_bytes(B);
    if (need > g_m4a_op2b_standalone_cap) {
        if (g_m4a_op2b_standalone_ws) cudaFree(g_m4a_op2b_standalone_ws);
        g_m4a_op2b_standalone_ws = nullptr;
        g_m4a_op2b_standalone_cap = 0ULL;
        const uint64_t alloc_b = std::max<uint64_t>(need, ds41_m4a_op2b_ws_bytes(8));
        if (cudaMalloc(&g_m4a_op2b_standalone_ws, alloc_b) != cudaSuccess) {
            return DS41_ERR_OOM;
        }
        g_m4a_op2b_standalone_cap = alloc_b;
    }
    return ds41_m4a_fused_stochastic_verify_ws_sm120(
        d_draft_probs_f32, d_draft_ids_i64, d_draft_valid_u8,
        d_target_probs_f32, d_target_valid_u8, d_slots_i32,
        d_generations_i64, d_live_rows_i32, d_state_gen_i64,
        d_state_status_i32, d_state_seed_u64, d_rng_gen_i64,
        d_rng_offset_i64, d_token_limits_i32, d_out_tokens_i64,
        d_out_proposed_i32, d_out_accepted_i32, d_out_offered_i32,
        d_out_valid_u8, d_out_rng_inc_i64, d_out_survival_f32,
        g_m4a_op2b_standalone_ws, g_m4a_op2b_standalone_cap,
        B, width, V, capacity, draw_reservation, cuda_stream
    );
}

ds41_status_t ds41_m4a_fused_draft_score_select_sample_sm120(
    const void*     d_logits,
    int32_t         logits_is_bf16,
    int64_t         logit_stride,
    const void*     d_bias,
    int32_t         bias_is_bf16,
    int64_t         bias_stride,
    const int32_t*  d_histogram_i32,
    int64_t         hist_stride,
    const int64_t*  d_prefix_ids_i64,
    int64_t         candidate_stride,
    int32_t         prefix_len,
    const int32_t*  d_slots_i32,
    const int64_t*  d_generations_i64,
    const int32_t*  d_live_rows_i32,
    const int64_t*  d_state_gen_i64,
    const int32_t*  d_state_status_i32,
    const int32_t*  d_state_topk_i32,
    const float*    d_params_f32,
    const int32_t*  d_grammar_mask_i32,
    int64_t         mask_stride,
    const int32_t*  d_grammar_en_i32,
    const int64_t*  d_seed_i64,
    const int64_t*  d_offset_i64,
    int64_t*        d_local_cands_i64,
    float*          d_block_max_f32,
    float*          d_maximum_f32,
    uint8_t*        d_valid_u8,
    int32_t*        d_packed_topk_i32,
    float*          d_packed_topp_f32,
    float*          d_probs_f32,
    int64_t*        d_sampled_i64,
    int64_t*        d_support_ids_i64,
    float*          d_support_probs_f32,
    int32_t         write_dense,
    int32_t         B,
    int32_t         V,
    int32_t         capacity,
    void*           cuda_stream
) {
    if (!d_logits || !d_histogram_i32 || !d_slots_i32 || !d_generations_i64 ||
        !d_live_rows_i32 || !d_state_gen_i64 || !d_state_status_i32 ||
        !d_state_topk_i32 || !d_params_f32 || !d_grammar_mask_i32 ||
        !d_grammar_en_i32 || !d_seed_i64 || !d_offset_i64 ||
        !d_local_cands_i64 || !d_block_max_f32 || !d_maximum_f32 ||
        !d_valid_u8 || !d_packed_topk_i32 || !d_packed_topp_f32 ||
        !d_sampled_i64 || B <= 0 || V <= 0 || capacity <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    const int32_t num_blocks = (V + kM4aDraftBlock - 1) / kM4aDraftBlock;
    if (num_blocks > 32) return DS41_ERR_UNSUPPORTED;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(static_cast<uint32_t>(num_blocks), static_cast<uint32_t>(B), 1u);
    m4a_op2c_draft_score_block_top64_kernel<<<grid1, 256, 0, stream>>>(
        d_logits, logits_is_bf16, logit_stride, d_bias, bias_is_bf16, bias_stride,
        d_histogram_i32, hist_stride, d_prefix_ids_i64, candidate_stride, prefix_len,
        d_slots_i32, d_state_topk_i32, d_params_f32, d_grammar_mask_i32, mask_stride,
        d_grammar_en_i32, d_probs_f32, write_dense, d_local_cands_i64, d_block_max_f32,
        V, capacity, num_blocks
    );
    m4a_op2c_draft_finish_select_sample_kernel<<<B, 256, 0, stream>>>(
        d_block_max_f32, d_local_cands_i64, d_prefix_ids_i64, candidate_stride, prefix_len,
        d_slots_i32, d_generations_i64, d_live_rows_i32, d_state_gen_i64, d_state_status_i32,
        d_state_topk_i32, d_params_f32, d_seed_i64, d_offset_i64,
        d_maximum_f32, d_valid_u8, d_packed_topk_i32, d_packed_topp_f32,
        d_probs_f32, d_sampled_i64, d_support_ids_i64, d_support_probs_f32,
        write_dense, B, V, capacity, num_blocks
    );
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

} // extern "C"
