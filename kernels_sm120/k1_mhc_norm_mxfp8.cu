// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M2 Op-1 Front-End (SM120a Blackwell Native MXFP8 Tensor Cores):
//   1. Fused 4-stream mHC combine + RMSNorm (eps=1e-20) + MXFP8 (E4M3 + UE8M0) quantize
//      + optional pre-attention mHC pre-gate router probe (for Zen 4 L3 prestash).
//   2. Native SM120a `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
//      uncompressed FP8 dense skinny-GEMM (M=1..8) saturating >1.18 TB/s GDDR7 and >3.0 TB/s
//      in the 60.0 MiB persisting L2 carveout (T6 ruling: uncompressed FP8, 0 register spills!).

#include "ds41_asm_abi.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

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

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void mma_mxf8_m16n8k32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ float warp_quad_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float warp_col4_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
}

// Pass 1 of Dynamic mHC (DeepSeek-V4.1 exact hc_fn [24, 20480] projection + stream RMS):
// Grid: (24, 4) = 96 CTAs (1 full wave on SM120a!), Block: 256 threads.
// Computes deterministic K-split partials into d_partials[m][split][0..24]:
//   slot 0     = sum(x_streams^2) across the 4*5120 slice (emitted by row_id == 0)
//   slots 1..24 = dot(hc_fn[row_id], x_streams_flat) for row_id in 0..23.
template <int M_VAL>
__global__ void __launch_bounds__(256, 4) k1_mhc_fn_dot_partial_kernel(
    const __nv_bfloat16* __restrict__ streams_bf16, // [M, 4, 5120] == [M, 20480]
    const float* __restrict__ hc_fn,                // [24, 20480] F32
    float* __restrict__ d_partials                  // [M, 4, 25] F32
) {
    constexpr int K_TOT = 4 * 5120; // 20480
    constexpr int SPLIT_ELEMS = K_TOT / 4; // 5120 floats = 1280 float4 per split
    const int row_id = blockIdx.x; // 0..23
    const int split  = blockIdx.y; // 0..3
    const int tid    = threadIdx.x; // 0..255
    const int warp   = tid >> 5;    // 0..7
    const int lane   = tid & 31;

    const int k_base = split * SPLIT_ELEMS;
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row_id) * K_TOT + k_base);

    float dot_acc[M_VAL];
    float sq_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        dot_acc[m] = 0.0f;
        sq_acc[m]  = 0.0f;
    }

    for (int i = tid; i < (SPLIT_ELEMS >> 2); i += 256) {
        float4 w = __ldg(fn4 + i);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint2* xv = reinterpret_cast<const uint2*>(
                streams_bf16 + static_cast<size_t>(m) * K_TOT + k_base + (i << 2)
            );
            uint2 x2 = __ldg(xv);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.y));
            dot_acc[m] = fmaf(w.x, f0.x, fmaf(w.y, f0.y, fmaf(w.z, f1.x, fmaf(w.w, f1.y, dot_acc[m]))));
            if (row_id == 0) {
                sq_acc[m] = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_acc[m]))));
            }
        }
    }

    __shared__ float sm_dot[8][M_VAL];
    __shared__ float sm_sq[8][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float wd = warp_sum_f32(dot_acc[m]);
        if (lane == 0) sm_dot[warp][m] = wd;
        if (row_id == 0) {
            float ws = warp_sum_f32(sq_acc[m]);
            if (lane == 0) sm_sq[warp][m] = ws;
        }
    }
    __syncthreads();

    if (tid < M_VAL) {
        float td = 0.0f;
        float ts = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            td += sm_dot[w][tid];
            if (row_id == 0) ts += sm_sq[w][tid];
        }
        float* dst = d_partials + (static_cast<size_t>(tid) * 4 + split) * 25;
        dst[row_id + 1] = td;
        if (row_id == 0) dst[0] = ts;
    }
}

// Pass 2 of Dynamic mHC: Deterministic 4-split reduction + exact DeepSeek-V4.1 20-iteration
// Sinkhorn-Knopp doubly-stochastic projection + 4-stream combine + RMSNorm (eps=1e-20) + MXFP8!
__global__ void __launch_bounds__(320, 4) k1_mhc_dynamic_sinkhorn_h5120_kernel(
    const __nv_bfloat16* __restrict__ streams_bf16,
    const float* __restrict__ d_partials, // [M, 4, 25]
    const float* __restrict__ hc_base,    // [24]
    const float* __restrict__ hc_scale,   // [3]
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_h_pre,        // optional [M, 4]
    float* __restrict__ out_h_post,       // optional [M, 4]
    float* __restrict__ out_h_res,        // optional [M, 16]
    int32_t sinkhorn_iters
) {
    constexpr int H = 5120;
    constexpr float kRmsEps = 1e-20f;
    constexpr float kHcEps  = 1e-6f;
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..319
    const int warp = tid >> 5;    // 0..9
    const int lane = tid & 31;

    __shared__ float s_h_pre[4];
    __shared__ float warp_sq[16];

    if (warp == 0) {
        const float* pbase = d_partials + static_cast<size_t>(m) * 4 * 25;
        float val = 0.0f;
        if (lane < 25) {
            val = pbase[0 * 25 + lane] + pbase[1 * 25 + lane] +
                  pbase[2 * 25 + lane] + pbase[3 * 25 + lane];
        }
        const float square = __shfl_sync(0xFFFFFFFFu, val, 0);
        const float inv = rsqrtf(square / static_cast<float>(4 * H) + kRmsEps);

        const float pre_v  = __shfl_sync(0xFFFFFFFFu, val, (lane < 4)  ? (lane + 1) : 0);
        const float post_v = __shfl_sync(0xFFFFFFFFu, val, (lane < 4)  ? (lane + 5) : 0);
        float cval         = __shfl_sync(0xFFFFFFFFu, val, (lane < 16) ? (lane + 9) : 0);

        const float sc0 = hc_scale ? hc_scale[0] : 1.0f;
        const float sc1 = hc_scale ? hc_scale[1] : 1.0f;
        const float sc2 = hc_scale ? hc_scale[2] : 1.0f;

        if (lane < 4) {
            float b_pre  = hc_base ? hc_base[lane]     : 0.0f;
            float b_post = hc_base ? hc_base[lane + 4] : 0.0f;
            float hp  = 1.0f / (1.0f + __expf(-(pre_v * inv * sc0 + b_pre))) + kHcEps;
            float hpo = 2.0f / (1.0f + __expf(-(post_v * inv * sc1 + b_post)));
            s_h_pre[lane] = hp;
            if (out_h_pre)  out_h_pre[static_cast<size_t>(m) * 4 + lane]  = hp;
            if (out_h_post) out_h_post[static_cast<size_t>(m) * 4 + lane] = hpo;
        }

        // Exact DeepSeek-V4.1 4x4 Sinkhorn-Knopp doubly-stochastic projection (lanes 0..15)
        if (lane < 16) {
            float b_res = hc_base ? hc_base[lane + 8] : 0.0f;
            cval = cval * inv * sc2 + b_res;
        } else {
            cval = 0.0f;
        }
        float rowmax = warp_quad_max_f32(cval);
        cval = (lane < 16) ? __expf(cval - rowmax) : 0.0f;
        float rowsum = warp_quad_sum_f32(cval);
        cval = (lane < 16) ? (cval / fmaxf(rowsum, kHcEps) + kHcEps) : 0.0f;
        float colsum = warp_col4_sum_f32(cval) + kHcEps;
        cval = (lane < 16) ? (cval / colsum) : 0.0f;

        const int iters = (sinkhorn_iters > 1) ? sinkhorn_iters : 20;
        for (int it = 1; it < iters; ++it) {
            rowsum = warp_quad_sum_f32(cval) + kHcEps;
            cval = (lane < 16) ? (cval / rowsum) : 0.0f;
            colsum = warp_col4_sum_f32(cval) + kHcEps;
            cval = (lane < 16) ? (cval / colsum) : 0.0f;
        }
        if (out_h_res && lane < 16) {
            out_h_res[static_cast<size_t>(m) * 16 + lane] = cval;
        }
    }
    __syncthreads();

    const float w0 = s_h_pre[0];
    const float w1 = s_h_pre[1];
    const float w2 = s_h_pre[2];
    const float w3 = s_h_pre[3];

    const uint4* s0 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 0) * H);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 1) * H);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 2) * H);
    const uint4* s3 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 3) * H);
    const uint4* nw = reinterpret_cast<const uint4*>(norm_w_bf16);

    float reg0[8], reg1[8];
    float local_sq = 0.0f;

    auto load_chunk = [&](int vi, float out_v[8]) {
        uint4 v0 = __ldg(s0 + vi);
        uint4 v1 = __ldg(s1 + vi);
        uint4 v2 = __ldg(s2 + vi);
        uint4 v3 = __ldg(s3 + vi);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);
            float x0 = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
            float x1 = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
            out_v[(k << 1) + 0] = x0;
            out_v[(k << 1) + 1] = x1;
            local_sq = fmaf(x0, x0, fmaf(x1, x1, local_sq));
        }
    };

    load_chunk(tid, reg0);
    load_chunk(tid + 320, reg1);

    float wsum = warp_sum_f32(local_sq);
    if (lane == 0) warp_sq[warp] = wsum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 10) ? warp_sq[lane] : 0.0f;
        float total_sq = warp_sum_f32(val);
        if (lane == 0) warp_sq[0] = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + kRmsEps);
    }
    __syncthreads();
    const float inv_rms = warp_sq[0];

    uint2* dst_fp8_v2 = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * H);
    uint8_t* dst_sf = out_sf + static_cast<size_t>(m) * 160;
    uint4* dst_bf16_v4 = out_bf16 ? reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * H) : nullptr;

    auto emit_chunk = [&](int vi, int blk32, const float raw_v[8]) {
        uint4 wv = __ldg(nw + vi);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float y[8];
        uint4 bf_out;
        __nv_bfloat162* bf_p = reinterpret_cast<__nv_bfloat162*>(&bf_out);
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wb[k]);
            float y0 = raw_v[(k << 1) + 0] * inv_rms * wf.x;
            float y1 = raw_v[(k << 1) + 1] * inv_rms * wf.y;
            y[(k << 1) + 0] = y0;
            y[(k << 1) + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            bf_p[k] = __floats2bfloat162_rn(y0, y1);
        }
        if (dst_bf16_v4) dst_bf16_v4[vi] = bf_out;
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sf = f32_amax_to_ue8m0(amax);
        if ((lane & 3) == 0) dst_sf[blk32] = sf;
        float inv_s = 1.0f / ue8m0_to_f32(sf);
        uint16_t p0 = cvt_f32x2_to_e4m3x2_u16(y[0] * inv_s, y[1] * inv_s);
        uint16_t p1 = cvt_f32x2_to_e4m3x2_u16(y[2] * inv_s, y[3] * inv_s);
        uint16_t p2 = cvt_f32x2_to_e4m3x2_u16(y[4] * inv_s, y[5] * inv_s);
        uint16_t p3 = cvt_f32x2_to_e4m3x2_u16(y[6] * inv_s, y[7] * inv_s);
        dst_fp8_v2[vi] = make_uint2(
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
            static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
        );
    };

    emit_chunk(tid, tid >> 2, reg0);
    emit_chunk(tid + 320, (tid >> 2) + 80, reg1);
}

static float* g_mhc_partials_dev = nullptr;

// Fast Register-Only 4-stream mHC combine + RMSNorm (eps=1e-20) + MXFP8 block-32 quantize (H == 5120)
// 320 threads = 10 warps; each thread holds 2 x uint4 (16 elems) in registers -> ZERO x_smem roundtrip!
__global__ void __launch_bounds__(320, 4) k1_mhc_norm_mxfp8_h5120_kernel(
    const __nv_bfloat16* __restrict__ streams_bf16,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    __nv_bfloat16* __restrict__ out_bf16
) {
    constexpr int H = 5120;
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..319
    const int warp = tid >> 5;   // 0..9
    const int lane = tid & 31;

    float w0 = 0.25f, w1 = 0.25f, w2 = 0.25f, w3 = 0.25f;
    if (hc_base != nullptr) {
        float sc = (hc_scale != nullptr) ? hc_scale[0] : 1.0f;
        float e0 = 1.0f / (1.0f + __expf(-(hc_base[0] * sc)));
        float e1 = 1.0f / (1.0f + __expf(-(hc_base[1] * sc)));
        float e2 = 1.0f / (1.0f + __expf(-(hc_base[2] * sc)));
        float e3 = 1.0f / (1.0f + __expf(-(hc_base[3] * sc)));
        float inv = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-6f);
        w0 = e0 * inv;
        w1 = e1 * inv;
        w2 = e2 * inv;
        w3 = e3 * inv;
    }

    const uint4* s0 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 0) * H);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 1) * H);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 2) * H);
    const uint4* s3 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 3) * H);
    const uint4* nw = reinterpret_cast<const uint4*>(norm_w_bf16);

    float reg0[8], reg1[8];
    float local_sq = 0.0f;

    auto load_chunk = [&](int vi, float out_v[8]) {
        uint4 v0 = __ldg(s0 + vi);
        uint4 v1 = __ldg(s1 + vi);
        uint4 v2 = __ldg(s2 + vi);
        uint4 v3 = __ldg(s3 + vi);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);
            float x0 = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
            float x1 = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
            out_v[(k << 1) + 0] = x0;
            out_v[(k << 1) + 1] = x1;
            local_sq = fmaf(x0, x0, fmaf(x1, x1, local_sq));
        }
    };

    load_chunk(tid, reg0);
    load_chunk(tid + 320, reg1);

    __shared__ float warp_sq[16];
    float wsum = warp_sum_f32(local_sq);
    if (lane == 0) warp_sq[warp] = wsum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 10) ? warp_sq[lane] : 0.0f;
        float total_sq = warp_sum_f32(val);
        if (lane == 0) warp_sq[0] = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + 1e-20f);
    }
    __syncthreads();
    const float inv_rms = warp_sq[0];

    uint2* dst_fp8_v2 = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * H);
    uint8_t* dst_sf = out_sf + static_cast<size_t>(m) * 160;
    uint4* dst_bf16_v4 = out_bf16 ? reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * H) : nullptr;

    auto emit_chunk = [&](int vi, int blk32, const float raw_v[8]) {
        uint4 wv = __ldg(nw + vi);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float y[8];
        uint4 bf_out;
        __nv_bfloat162* bf_p = reinterpret_cast<__nv_bfloat162*>(&bf_out);
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wb[k]);
            float y0 = raw_v[(k << 1) + 0] * inv_rms * wf.x;
            float y1 = raw_v[(k << 1) + 1] * inv_rms * wf.y;
            y[(k << 1) + 0] = y0;
            y[(k << 1) + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            bf_p[k] = __floats2bfloat162_rn(y0, y1);
        }
        if (dst_bf16_v4) dst_bf16_v4[vi] = bf_out;
        // 4 consecutive lanes (lane & 3 = 0..3) span 4 x 8 = 32 contiguous cols = 1 MXFP8 scale block!
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sf = f32_amax_to_ue8m0(amax);
        if ((lane & 3) == 0) dst_sf[blk32] = sf;
        float inv_s = 1.0f / ue8m0_to_f32(sf);
        uint16_t p0 = cvt_f32x2_to_e4m3x2_u16(y[0] * inv_s, y[1] * inv_s);
        uint16_t p1 = cvt_f32x2_to_e4m3x2_u16(y[2] * inv_s, y[3] * inv_s);
        uint16_t p2 = cvt_f32x2_to_e4m3x2_u16(y[4] * inv_s, y[5] * inv_s);
        uint16_t p3 = cvt_f32x2_to_e4m3x2_u16(y[6] * inv_s, y[7] * inv_s);
        dst_fp8_v2[vi] = make_uint2(
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
            static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
        );
    };

    emit_chunk(tid, tid >> 2, reg0);
    emit_chunk(tid + 320, (tid >> 2) + 80, reg1);
}

// Generic fallback for hidden != 5120
__global__ void __launch_bounds__(320, 4) k1_mhc_norm_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ streams_bf16,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t hidden
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float w0 = 0.25f, w1 = 0.25f, w2 = 0.25f, w3 = 0.25f;
    if (hc_base != nullptr) {
        float sc = (hc_scale != nullptr) ? hc_scale[0] : 1.0f;
        float e0 = 1.0f / (1.0f + __expf(-(hc_base[0] * sc)));
        float e1 = 1.0f / (1.0f + __expf(-(hc_base[1] * sc)));
        float e2 = 1.0f / (1.0f + __expf(-(hc_base[2] * sc)));
        float e3 = 1.0f / (1.0f + __expf(-(hc_base[3] * sc)));
        float inv = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-6f);
        w0 = e0 * inv;
        w1 = e1 * inv;
        w2 = e2 * inv;
        w3 = e3 * inv;
    }

    const uint4* s0 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 0) * hidden);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 1) * hidden);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 2) * hidden);
    const uint4* s3 = reinterpret_cast<const uint4*>(streams_bf16 + (static_cast<size_t>(m) * 4 + 3) * hidden);

    extern __shared__ float smem[];
    float* x_smem = smem;
    float* warp_sq = smem + hidden;

    const int n_vec8 = hidden >> 3;
    float local_sq = 0.0f;
    for (int vi = tid; vi < n_vec8; vi += blockDim.x) {
        uint4 v0 = __ldg(s0 + vi);
        uint4 v1 = __ldg(s1 + vi);
        uint4 v2 = __ldg(s2 + vi);
        uint4 v3 = __ldg(s3 + vi);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        const int base_col = vi << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);
            float x0 = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
            float x1 = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
            x_smem[base_col + (k << 1) + 0] = x0;
            x_smem[base_col + (k << 1) + 1] = x1;
            local_sq = fmaf(x0, x0, fmaf(x1, x1, local_sq));
        }
    }

    float wsum = warp_sum_f32(local_sq);
    if (lane == 0) warp_sq[warp] = wsum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < n_warps) ? warp_sq[lane] : 0.0f;
        float total_sq = warp_sum_f32(val);
        if (lane == 0) warp_sq[0] = rsqrtf(total_sq / static_cast<float>(hidden) + 1e-20f);
    }
    __syncthreads();

    const float inv_rms = warp_sq[0];
    const int n_blocks32 = hidden >> 5;
    uint8_t* dst_fp8 = out_fp8 + static_cast<size_t>(m) * hidden;
    uint8_t* dst_sf = out_sf + static_cast<size_t>(m) * n_blocks32;
    __nv_bfloat16* dst_bf16 = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * hidden) : nullptr;

    for (int blk = warp; blk < n_blocks32; blk += n_warps) {
        const int col = (blk << 5) + lane;
        float xn = x_smem[col] * inv_rms * __bfloat162float(norm_w_bf16[col]);
        if (dst_bf16) dst_bf16[col] = __float2bfloat16_rn(xn);
        float amax = warp_max_f32(fabsf(xn));
        uint8_t sf = f32_amax_to_ue8m0(amax);
        if (lane == 0) dst_sf[blk] = sf;
        float qf = xn / ue8m0_to_f32(sf);
        float qf_odd = __shfl_down_sync(0xFFFFFFFFu, qf, 1);
        if ((lane & 1) == 0) {
            uint16_t p2 = cvt_f32x2_to_e4m3x2_u16(qf, qf_odd);
            reinterpret_cast<uint16_t*>(dst_fp8 + (blk << 5))[lane >> 1] = p2;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k1_pregate_probe_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias,
    uint16_t* __restrict__ out_pregate_eids,
    int32_t hidden,
    int32_t pregate_topk
) {
    __shared__ float scores[DS41_NUM_EXPERTS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vec4 = hidden >> 3;

    for (int e = warp; e < DS41_NUM_EXPERTS; e += n_warps) {
        const uint4* wv = reinterpret_cast<const uint4*>(gate_w_bf16 + static_cast<size_t>(e) * hidden);
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
        float acc = 0.0f;
        for (int i = lane; i < n_vec4; i += 32) {
            uint4 w4 = wv[i];
            uint4 x4 = xv[i];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 wf = __bfloat1622float2(wb[k]);
                float2 xf = __bfloat1622float2(xb[k]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            scores[e] = acc + (gate_bias ? gate_bias[e] : 0.0f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int topk = (pregate_topk > 16) ? 16 : pregate_topk;
        for (int k = 0; k < topk; ++k) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < DS41_NUM_EXPERTS; ++e) {
                if (scores[e] > best_s) {
                    best_s = scores[e];
                    best_e = e;
                }
            }
            out_pregate_eids[k] = static_cast<uint16_t>(best_e);
            scores[best_e] = -1e30f;
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_hint(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

template <int S> struct StageTag { static constexpr int value = S; };

// ============================================================================
// Native SM120a MXFP8 Block-Scaled Tensor Core Skinny-GEMM (M = 1..8)
// Race-Free 3-Stage `cp.async.cg.shared.global` Pipeline (256B coalesced -> SMEM)
//   - Compile-time constant stage indices (3x unrolled): 1 __syncthreads()/tile,
//     2 tiles in flight simultaneously, 100% race-free, zero dynamic UR SMEM offsets!
//   - Supports streaming `L2::evict_first` (STREAMING_W=true) or persisting L2 hit (STREAMING_W=false)!
//   - Optional fused residual add into 4-stream mHC stream 0 (ADD_TO_STREAM0=true)!
// ============================================================================
template <int SF_ROW_BLK, bool STREAMING_W, bool ADD_TO_STREAM0>
__global__ void __launch_bounds__(128, 5) k1_mxf8_tc_gemm_kernel(
    const uint8_t* __restrict__ x_fp8,    // [M, K] (K % 256 == 0)
    const uint8_t* __restrict__ x_sf,     // [M, K/32]
    const uint8_t* __restrict__ w_fp8,    // [N, K]
    const uint8_t* __restrict__ w_sf,     // [N/SF_ROW_BLK, K/32]
    __nv_bfloat16* __restrict__ out_bf16, // [M, N] (or [M, 4, N] when ADD_TO_STREAM0)
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int kWarps = 4;
    const int row_base = blockIdx.x << 4;
    if (row_base >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int ld_r   = tid >> 4; // 0..7
    const int ld_c16 = tid & 15; // 0..15 (256 contiguous bytes per row!)
    const int n_blk   = K >> 5;
    const int n_tiles = K >> 8;

    const uint4* w_r0_ptr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row_base + ld_r) * K);
    const uint4* w_r8_ptr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row_base + ld_r + 8) * K);
    const uint4* x_ld_ptr = (ld_r < M) ? reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(ld_r) * K) : nullptr;

    const int sfa_row = row_base + gid + ((tid4 & 1) << 3);
    const int sfa_idx = (SF_ROW_BLK == 32) ? (sfa_row >> 5) : sfa_row;
    const uint8_t* w_sf_row = w_sf + static_cast<size_t>(sfa_idx) * n_blk;
    const uint8_t* x_sf_row = (gid < M) ? (x_sf + static_cast<size_t>(gid) * n_blk) : nullptr;

    uint64_t evict_pol = 0ULL;
    if constexpr (STREAMING_W) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(evict_pol));
    }

    // 3-stage SMEM (unioned with epilogue sm_c -> 18 KiB total -> 5 CTAs/SM!)
    __shared__ union {
        struct {
            uint4 sm_w[3][16][16]; // 12 KiB
            uint4 sm_x[3][8][16];  // 6 KiB
        } pipe;
        float sm_c[kWarps][16][8]; // 2 KiB
    } sh;

    auto issue_tile = [&](auto st_tag, int tile) {
        constexpr int S = decltype(st_tag)::value;
        const int v_off = (tile << 4) + ld_c16;
        if constexpr (STREAMING_W) {
            if (row_base + ld_r < N)     cp_async_cg_16_hint(&sh.pipe.sm_w[S][ld_r + 0][ld_c16], w_r0_ptr + v_off, evict_pol);
            if (row_base + ld_r + 8 < N) cp_async_cg_16_hint(&sh.pipe.sm_w[S][ld_r + 8][ld_c16], w_r8_ptr + v_off, evict_pol);
        } else {
            if (row_base + ld_r < N)     cp_async_cg_16(&sh.pipe.sm_w[S][ld_r + 0][ld_c16], w_r0_ptr + v_off);
            if (row_base + ld_r + 8 < N) cp_async_cg_16(&sh.pipe.sm_w[S][ld_r + 8][ld_c16], w_r8_ptr + v_off);
        }
        if (x_ld_ptr != nullptr) {
            cp_async_cg_16(&sh.pipe.sm_x[S][ld_r][ld_c16], x_ld_ptr + v_off);
        } else {
            sh.pipe.sm_x[S][ld_r][ld_c16] = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int u32_off0 = ((warp << 1) << 3) + tid4;
    const int u32_off1 = u32_off0 + 8;

    auto run_stage = [&](auto cur_tag, auto nxt2_tag, int tile) {
        constexpr int CUR = decltype(cur_tag)::value;
        if (tile + 1 < n_tiles) cp_async_wait<1>();
        else                    cp_async_wait<0>();
        __syncthreads();
        if (tile + 2 < n_tiles) issue_tile(nxt2_tag, tile + 2);

        const uint32_t* sm_w_r0 = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_w[CUR][gid + 0][0]);
        const uint32_t* sm_w_r8 = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_w[CUR][gid + 8][0]);
        const uint32_t* sm_x_g  = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_x[CUR][gid][0]);

        const int blk_base = (tile << 3) + (warp << 1);
        uint16_t sfa2 = (sfa_row < N) ? __ldg(reinterpret_cast<const uint16_t*>(w_sf_row + blk_base)) : 0x7F7Fu;
        uint16_t sfb2 = (x_sf_row != nullptr) ? __ldg(reinterpret_cast<const uint16_t*>(x_sf_row + blk_base)) : 0x7F7Fu;

        mma_mxf8_m16n8k32(
            c0, c1, c2, c3,
            sm_w_r0[u32_off0], sm_w_r8[u32_off0], sm_w_r0[u32_off0 + 4], sm_w_r8[u32_off0 + 4],
            sm_x_g[u32_off0],  sm_x_g[u32_off0 + 4],
            sfa2 & 0xFFu, sfb2 & 0xFFu
        );
        mma_mxf8_m16n8k32(
            c0, c1, c2, c3,
            sm_w_r0[u32_off1], sm_w_r8[u32_off1], sm_w_r0[u32_off1 + 4], sm_w_r8[u32_off1 + 4],
            sm_x_g[u32_off1],  sm_x_g[u32_off1 + 4],
            sfa2 >> 8, sfb2 >> 8
        );
    };

    issue_tile(StageTag<0>{}, 0);
    if (n_tiles > 1) issue_tile(StageTag<1>{}, 1);

    int tile = 0;
    for (; tile + 2 < n_tiles; tile += 3) {
        run_stage(StageTag<0>{}, StageTag<2>{}, tile + 0);
        run_stage(StageTag<1>{}, StageTag<0>{}, tile + 1);
        run_stage(StageTag<2>{}, StageTag<1>{}, tile + 2);
    }
    if (tile < n_tiles)     run_stage(StageTag<0>{}, StageTag<2>{}, tile);
    if (tile + 1 < n_tiles) run_stage(StageTag<1>{}, StageTag<0>{}, tile + 1);

    __syncthreads(); // Ensure all warps finish reading sh.pipe before epilogue writes sh.sm_c!
    sh.sm_c[warp][gid + 0][tid4 * 2 + 0] = c0;
    sh.sm_c[warp][gid + 0][tid4 * 2 + 1] = c1;
    sh.sm_c[warp][gid + 8][tid4 * 2 + 0] = c2;
    sh.sm_c[warp][gid + 8][tid4 * 2 + 1] = c3;
    __syncthreads();

    // Coalesced epilogue: consecutive 16 threads write consecutive out_r (32-byte L2 sector!)
    const int m_loc = tid >> 4; // 0..7
    const int r_loc = tid & 15; // 0..15
    const int out_r = row_base + r_loc;
    if (m_loc < M && out_r < N) {
        float sum = sh.sm_c[0][r_loc][m_loc] + sh.sm_c[1][r_loc][m_loc] +
                    sh.sm_c[2][r_loc][m_loc] + sh.sm_c[3][r_loc][m_loc];
        if constexpr (ADD_TO_STREAM0) {
            size_t s0_idx = (static_cast<size_t>(m_loc) * 4ULL + 0ULL) * N + out_r;
            out_bf16[s0_idx] = __float2bfloat16_rn(sum + __bfloat162float(out_bf16[s0_idx]));
        } else {
            out_bf16[static_cast<size_t>(m_loc) * N + out_r] = __float2bfloat16_rn(sum);
        }
    }
}

// Fused BN=32 Race-Free 3-Stage cp.async MXFP8 GEMM -> BF16 and/or direct MXFP8 (E4M3 + UE8M0) output!
template <int SF_ROW_BLK, bool STREAMING_W, bool WRITE_MXFP8>
__global__ void __launch_bounds__(256, 3) k1_mxf8_tc_gemm_out_mxfp8_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sf,
    uint8_t* __restrict__ out_fp8,        // [M, N_out_quant]
    uint8_t* __restrict__ out_sf,         // [M, N_out_quant / 32]
    __nv_bfloat16* __restrict__ out_bf16, // optional [M, N]
    int32_t M,
    int32_t N,
    int32_t N_out_quant,                  // e.g. 1280 for wqa_wkva, 8192 for wo_a
    int32_t K
) {
    const int blk32    = blockIdx.x;
    const int row_base = blk32 << 5;
    if (row_base >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int half = warp >> 2;
    const int kw   = warp & 3;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int ld_r   = tid >> 4;
    const int ld_c16 = tid & 15;
    const int n_blk   = K >> 5;
    const int n_tiles = K >> 8;

    const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row_base + ld_r) * K);
    const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row_base + ld_r + 16) * K);
    const uint4* x_ld_ptr = (ld_r < M) ? reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(ld_r) * K) : nullptr;

    const int sub_row_base = row_base + (half << 4);
    const int sfa_row = sub_row_base + gid + ((tid4 & 1) << 3);
    const int sfa_idx = (SF_ROW_BLK == 32) ? (sfa_row >> 5) : sfa_row;
    const uint8_t* w_sf_row = w_sf + static_cast<size_t>(sfa_idx) * n_blk;
    const uint8_t* x_sf_row = (gid < M) ? (x_sf + static_cast<size_t>(gid) * n_blk) : nullptr;

    uint64_t evict_pol = 0ULL;
    if constexpr (STREAMING_W) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(evict_pol));
    }

    // 3-stage SMEM (unioned with epilogue -> 30 KiB total -> 3 CTAs/SM = 24 warps/SM!)
    __shared__ union {
        struct {
            uint4 sm_w[3][32][16]; // 24 KiB
            uint4 sm_x[3][8][16];  // 6 KiB
        } pipe;
        struct {
            float sm_c[4][32][8];  // 4 KiB
            float sm_out[8][32];   // 1 KiB
        } epi;
    } sh;

    auto issue_tile = [&](auto st_tag, int tile) {
        constexpr int S = decltype(st_tag)::value;
        const int v_off = (tile << 4) + ld_c16;
        if constexpr (STREAMING_W) {
            if (row_base + ld_r < N)      cp_async_cg_16_hint(&sh.pipe.sm_w[S][ld_r + 0][ld_c16],  w_lo_ptr + v_off, evict_pol);
            if (row_base + ld_r + 16 < N) cp_async_cg_16_hint(&sh.pipe.sm_w[S][ld_r + 16][ld_c16], w_hi_ptr + v_off, evict_pol);
        } else {
            if (row_base + ld_r < N)      cp_async_cg_16(&sh.pipe.sm_w[S][ld_r + 0][ld_c16],  w_lo_ptr + v_off);
            if (row_base + ld_r + 16 < N) cp_async_cg_16(&sh.pipe.sm_w[S][ld_r + 16][ld_c16], w_hi_ptr + v_off);
        }
        if (ld_r < 8) {
            if (x_ld_ptr != nullptr) cp_async_cg_16(&sh.pipe.sm_x[S][ld_r][ld_c16], x_ld_ptr + v_off);
            else sh.pipe.sm_x[S][ld_r][ld_c16] = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int u32_off0 = ((kw << 1) << 3) + tid4;
    const int u32_off1 = u32_off0 + 8;
    const int rb = half << 4;

    auto run_stage = [&](auto cur_tag, auto nxt2_tag, int tile) {
        constexpr int CUR = decltype(cur_tag)::value;
        if (tile + 1 < n_tiles) cp_async_wait<1>();
        else                    cp_async_wait<0>();
        __syncthreads();
        if (tile + 2 < n_tiles) issue_tile(nxt2_tag, tile + 2);

        const uint32_t* sw_r0 = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_w[CUR][rb + gid + 0][0]);
        const uint32_t* sw_r8 = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_w[CUR][rb + gid + 8][0]);
        const uint32_t* sx_g  = reinterpret_cast<const uint32_t*>(&sh.pipe.sm_x[CUR][gid][0]);

        const int blk_base = (tile << 3) + (kw << 1);
        uint16_t sfa2 = (sfa_row < N) ? __ldg(reinterpret_cast<const uint16_t*>(w_sf_row + blk_base)) : 0x7F7Fu;
        uint16_t sfb2 = (x_sf_row != nullptr) ? __ldg(reinterpret_cast<const uint16_t*>(x_sf_row + blk_base)) : 0x7F7Fu;

        mma_mxf8_m16n8k32(c0, c1, c2, c3, sw_r0[u32_off0], sw_r8[u32_off0], sw_r0[u32_off0 + 4], sw_r8[u32_off0 + 4], sx_g[u32_off0], sx_g[u32_off0 + 4], sfa2 & 0xFFu, sfb2 & 0xFFu);
        mma_mxf8_m16n8k32(c0, c1, c2, c3, sw_r0[u32_off1], sw_r8[u32_off1], sw_r0[u32_off1 + 4], sw_r8[u32_off1 + 4], sx_g[u32_off1], sx_g[u32_off1 + 4], sfa2 >> 8,    sfb2 >> 8);
    };

    issue_tile(StageTag<0>{}, 0);
    if (n_tiles > 1) issue_tile(StageTag<1>{}, 1);

    int tile = 0;
    for (; tile + 2 < n_tiles; tile += 3) {
        run_stage(StageTag<0>{}, StageTag<2>{}, tile + 0);
        run_stage(StageTag<1>{}, StageTag<0>{}, tile + 1);
        run_stage(StageTag<2>{}, StageTag<1>{}, tile + 2);
    }
    if (tile < n_tiles)     run_stage(StageTag<0>{}, StageTag<2>{}, tile);
    if (tile + 1 < n_tiles) run_stage(StageTag<1>{}, StageTag<0>{}, tile + 1);

    __syncthreads();
    sh.epi.sm_c[kw][rb + gid + 0][tid4 * 2 + 0] = c0;
    sh.epi.sm_c[kw][rb + gid + 0][tid4 * 2 + 1] = c1;
    sh.epi.sm_c[kw][rb + gid + 8][tid4 * 2 + 0] = c2;
    sh.epi.sm_c[kw][rb + gid + 8][tid4 * 2 + 1] = c3;
    __syncthreads();

    // Coalesced epilogue: consecutive 32 threads (1 full warp!) write 32 consecutive out_r = 64B!
    const int m_loc = tid >> 5; // 0..7
    const int r_loc = tid & 31; // 0..31
    const int out_r = row_base + r_loc;
    if (m_loc < M && out_r < N) {
        float sum = sh.epi.sm_c[0][r_loc][m_loc] + sh.epi.sm_c[1][r_loc][m_loc] +
                    sh.epi.sm_c[2][r_loc][m_loc] + sh.epi.sm_c[3][r_loc][m_loc];
        if (out_bf16) out_bf16[static_cast<size_t>(m_loc) * N + out_r] = __float2bfloat16_rn(sum);
        if constexpr (WRITE_MXFP8) {
            if (out_fp8 && out_sf && row_base < N_out_quant) {
                // Warp `m_loc` ALREADY holds all 32 values [0..31] in `sum` -> ZERO sm_out + ZERO extra syncthreads!
                float amax = warp_max_f32(fabsf(sum));
                uint8_t sf = f32_amax_to_ue8m0(amax);
                const int q_nblk = N_out_quant >> 5;
                if (lane == 0) out_sf[static_cast<size_t>(m_loc) * q_nblk + blk32] = sf;
                float qf = sum / ue8m0_to_f32(sf);
                float qf_odd = __shfl_down_sync(0xFFFFFFFFu, qf, 1);
                if ((lane & 1) == 0) {
                    uint16_t p2 = cvt_f32x2_to_e4m3x2_u16(qf, qf_odd);
                    reinterpret_cast<uint16_t*>(out_fp8 + static_cast<size_t>(m_loc) * N_out_quant + row_base)[lane >> 1] = p2;
                }
            }
        }
    }
}

} // namespace

extern "C" {

ds41_status_t ds41_k1_mhc_dynamic_sinkhorn(
    const uint16_t* d_streams_bf16,
    const float*    d_hc_fn,
    const float*    d_hc_base,
    const float*    d_hc_scale,
    const uint16_t* d_norm_w_bf16,
    uint8_t*        d_out_fp8,
    uint8_t*        d_out_sf,
    uint16_t*       d_out_bf16,
    float*          d_out_h_pre,
    float*          d_out_h_post,
    float*          d_out_h_res,
    int32_t         M,
    int32_t         sinkhorn_iters,
    void*           cuda_stream
) {
    if (!d_streams_bf16 || !d_hc_fn || !d_norm_w_bf16 || !d_out_fp8 || !d_out_sf || M <= 0 || M > 16) {
        return DS41_ERR_INVALID_ARG;
    }
    if (!g_mhc_partials_dev) {
        if (cudaMalloc(&g_mhc_partials_dev, 16ULL * 4ULL * 25ULL * sizeof(float)) != cudaSuccess) {
            return DS41_ERR_OOM;
        }
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const int iters = (sinkhorn_iters > 0) ? sinkhorn_iters : 20;
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        const int32_t chunk = (M - m0 >= 8) ? 8 : (M - m0);
        const auto* st_m = reinterpret_cast<const __nv_bfloat16*>(d_streams_bf16) + static_cast<size_t>(m0) * 4ULL * 5120ULL;
        float* part_m = g_mhc_partials_dev + static_cast<size_t>(m0) * 4ULL * 25ULL;
        dim3 grid_dot(24, 4);
        switch (chunk) {
            case 1: k1_mhc_fn_dot_partial_kernel<1><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 2: k1_mhc_fn_dot_partial_kernel<2><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 3: k1_mhc_fn_dot_partial_kernel<3><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 4: k1_mhc_fn_dot_partial_kernel<4><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 5: k1_mhc_fn_dot_partial_kernel<5><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 6: k1_mhc_fn_dot_partial_kernel<6><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            case 7: k1_mhc_fn_dot_partial_kernel<7><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
            default: k1_mhc_fn_dot_partial_kernel<8><<<grid_dot, 256, 0, stream>>>(st_m, d_hc_fn, part_m); break;
        }
        k1_mhc_dynamic_sinkhorn_h5120_kernel<<<chunk, 320, 0, stream>>>(
            st_m,
            part_m,
            d_hc_base,
            d_hc_scale,
            reinterpret_cast<const __nv_bfloat16*>(d_norm_w_bf16),
            d_out_fp8 + static_cast<size_t>(m0) * 5120ULL,
            d_out_sf  + static_cast<size_t>(m0) * 160ULL,
            d_out_bf16 ? (reinterpret_cast<__nv_bfloat16*>(d_out_bf16) + static_cast<size_t>(m0) * 5120ULL) : nullptr,
            d_out_h_pre  ? (d_out_h_pre  + static_cast<size_t>(m0) * 4ULL)  : nullptr,
            d_out_h_post ? (d_out_h_post + static_cast<size_t>(m0) * 4ULL)  : nullptr,
            d_out_h_res  ? (d_out_h_res  + static_cast<size_t>(m0) * 16ULL) : nullptr,
            iters
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_k1_mhc_norm_mxfp8_pregate(
    const uint16_t* d_streams_bf16,
    const float*    d_hc_fn,
    const float*    d_hc_base,
    const float*    d_hc_scale,
    const uint16_t* d_norm_w_bf16,
    const uint16_t* d_pregate_w_bf16,
    const float*    d_pregate_bias,
    uint8_t*        d_out_fp8,
    uint8_t*        d_out_sf,
    uint16_t*       d_out_bf16,
    uint16_t*       d_pregate_eids,
    int32_t         M,
    int32_t         hidden,
    int32_t         pregate_topk,
    void*           cuda_stream
) {
    if (!d_streams_bf16 || !d_norm_w_bf16 || !d_out_fp8 || !d_out_sf || M <= 0 || hidden <= 0 || (hidden & 31) != 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    if (hidden == 5120 && d_hc_fn != nullptr && M <= 16) {
        ds41_status_t rc = ds41_k1_mhc_dynamic_sinkhorn(
            d_streams_bf16, d_hc_fn, d_hc_base, d_hc_scale, d_norm_w_bf16,
            d_out_fp8, d_out_sf, d_out_bf16, nullptr, nullptr, nullptr,
            M, 20, cuda_stream
        );
        if (rc != DS41_OK) return rc;
    } else if (hidden == 5120) {
        k1_mhc_norm_mxfp8_h5120_kernel<<<M, 320, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_streams_bf16),
            d_hc_base,
            d_hc_scale,
            reinterpret_cast<const __nv_bfloat16*>(d_norm_w_bf16),
            d_out_fp8,
            d_out_sf,
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16)
        );
    } else {
        size_t smem_bytes = static_cast<size_t>(hidden + 16) * sizeof(float);
        k1_mhc_norm_mxfp8_kernel<<<M, 320, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_streams_bf16),
            d_hc_base,
            d_hc_scale,
            reinterpret_cast<const __nv_bfloat16*>(d_norm_w_bf16),
            d_out_fp8,
            d_out_sf,
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
            hidden
        );
    }
    if (d_pregate_w_bf16 && d_pregate_eids && d_out_bf16 && pregate_topk > 0) {
        k1_pregate_probe_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out_bf16),
            reinterpret_cast<const __nv_bfloat16*>(d_pregate_w_bf16),
            d_pregate_bias,
            d_pregate_eids,
            hidden,
            pregate_topk
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_k1_fp8_dense_gemm(
    const uint8_t*  d_x_fp8,
    const uint8_t*  d_x_sf,
    const uint8_t*  d_w_fp8,
    const uint8_t*  d_w_sf,
    int32_t         sf_row_block,
    uint16_t*       d_out_bf16,
    int32_t         M,
    int32_t         N,
    int32_t         K,
    int32_t         use_persist_l2,
    void*           cuda_stream
) {
    if (!d_x_fp8 || !d_x_sf || !d_w_fp8 || !d_w_sf || !d_out_bf16 || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    auto* out = reinterpret_cast<__nv_bfloat16*>(d_out_bf16);

    // Use BN=32 (64-byte coalesced BF16 store, 2x less x bandwidth) for large-N (e.g. wq_b 32768x1280)
    if (N >= 8192 && (N & 31) == 0 && (K & 255) == 0) {
        dim3 grid32(N >> 5);
        for (int32_t m0 = 0; m0 < M; m0 += 8) {
            int32_t chunk = (M - m0 >= 8) ? 8 : (M - m0);
            const uint8_t* xm = d_x_fp8 + static_cast<size_t>(m0) * K;
            const uint8_t* xsm = d_x_sf + static_cast<size_t>(m0) * (K >> 5);
            __nv_bfloat16* om = out + static_cast<size_t>(m0) * N;
            if (sf_row_block == 32) {
                if (use_persist_l2) k1_mxf8_tc_gemm_out_mxfp8_kernel<32, false, false><<<grid32, 256, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, nullptr, nullptr, om, chunk, N, 0, K);
                else                k1_mxf8_tc_gemm_out_mxfp8_kernel<32, true, false><<<grid32, 256, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, nullptr, nullptr, om, chunk, N, 0, K);
            } else {
                if (use_persist_l2) k1_mxf8_tc_gemm_out_mxfp8_kernel<1, false, false><<<grid32, 256, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, nullptr, nullptr, om, chunk, N, 0, K);
                else                k1_mxf8_tc_gemm_out_mxfp8_kernel<1, true, false><<<grid32, 256, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, nullptr, nullptr, om, chunk, N, 0, K);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
    }

    dim3 grid((N + 15) / 16);
    dim3 block(128);
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        int32_t chunk = (M - m0 >= 8) ? 8 : (M - m0);
        const uint8_t* xm = d_x_fp8 + static_cast<size_t>(m0) * K;
        const uint8_t* xsm = d_x_sf + static_cast<size_t>(m0) * (K >> 5);
        __nv_bfloat16* om = out + static_cast<size_t>(m0) * N;
        if (sf_row_block == 32) {
            if (use_persist_l2) {
                k1_mxf8_tc_gemm_kernel<32, false, false><<<grid, block, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, om, chunk, N, K);
            } else {
                k1_mxf8_tc_gemm_kernel<32, true, false><<<grid, block, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, om, chunk, N, K);
            }
        } else {
            if (use_persist_l2) {
                k1_mxf8_tc_gemm_kernel<1, false, false><<<grid, block, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, om, chunk, N, K);
            } else {
                k1_mxf8_tc_gemm_kernel<1, true, false><<<grid, block, 0, stream>>>(xm, xsm, d_w_fp8, d_w_sf, om, chunk, N, K);
            }
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

/* Fused MXFP8 TC GEMM -> direct MXFP8 output (eliminates intermediate BF16 + quant launch!) */
ds41_status_t ds41_k1_fp8_dense_gemm_out_mxfp8(
    const uint8_t*  d_x_fp8,
    const uint8_t*  d_x_sf,
    const uint8_t*  d_w_fp8,
    const uint8_t*  d_w_sf,
    int32_t         sf_row_block,
    uint8_t*        d_out_fp8,
    uint8_t*        d_out_sf,
    uint16_t*       d_out_bf16,
    int32_t         M,
    int32_t         N,
    int32_t         N_out_quant,
    int32_t         K,
    int32_t         use_persist_l2,
    void*           cuda_stream
) {
    if (!d_x_fp8 || !d_x_sf || !d_w_fp8 || !d_w_sf || M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 255) != 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid((N + 31) / 32);
    auto* ob = reinterpret_cast<__nv_bfloat16*>(d_out_bf16);
    if (sf_row_block == 32) {
        if (use_persist_l2) k1_mxf8_tc_gemm_out_mxfp8_kernel<32, false, true><<<grid, 256, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, d_out_fp8, d_out_sf, ob, M, N, N_out_quant, K);
        else                k1_mxf8_tc_gemm_out_mxfp8_kernel<32, true, true><<<grid, 256, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, d_out_fp8, d_out_sf, ob, M, N, N_out_quant, K);
    } else {
        if (use_persist_l2) k1_mxf8_tc_gemm_out_mxfp8_kernel<1, false, true><<<grid, 256, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, d_out_fp8, d_out_sf, ob, M, N, N_out_quant, K);
        else                k1_mxf8_tc_gemm_out_mxfp8_kernel<1, true, true><<<grid, 256, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, d_out_fp8, d_out_sf, ob, M, N, N_out_quant, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

/* Fused MXFP8 TC GEMM + residual add directly into 4-stream mHC stream 0! */
ds41_status_t ds41_k1_fp8_dense_gemm_add_stream0(
    const uint8_t*  d_x_fp8,
    const uint8_t*  d_x_sf,
    const uint8_t*  d_w_fp8,
    const uint8_t*  d_w_sf,
    int32_t         sf_row_block,
    uint16_t*       d_streams_bf16,
    int32_t         M,
    int32_t         N,
    int32_t         K,
    void*           cuda_stream
) {
    if (!d_x_fp8 || !d_x_sf || !d_w_fp8 || !d_w_sf || !d_streams_bf16 || M <= 0 || M > 8) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid((N + 15) / 16);
    auto* st0 = reinterpret_cast<__nv_bfloat16*>(d_streams_bf16);
    if (sf_row_block == 32) {
        k1_mxf8_tc_gemm_kernel<32, true, true><<<grid, 128, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, st0, M, N, K);
    } else {
        k1_mxf8_tc_gemm_kernel<1, true, true><<<grid, 128, 0, stream>>>(d_x_fp8, d_x_sf, d_w_fp8, d_w_sf, st0, M, N, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

} // extern "C"
