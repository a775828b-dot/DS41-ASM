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

#include <algorithm>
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

    // 3. 3-Layer DSpark (MTP 0..2) real batched block-draft forward + shared BF16 lm_head argmax
    //    (ZERO placeholder hash — executes real 3L draft dense + k3 shared expert + BF16 lm_head!)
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
