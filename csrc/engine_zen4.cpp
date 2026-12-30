// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M2 Op-3/Op-4: Dual-Socket 8-NUMA Zen 4 ds41_hybrid Barrier-Free Decode Engine
//
// Locked by M0-2 & T4/T14 empirical rulings:
//   - Microkernel: ds41_hybrid (5-op branchless 512-bit L1D LUT unpack + <= 16 ZMM zero-spill
//     single-unpack register tiling across MT=1..8 + 4-way SIMD horizontal reduction + exact
//     AVX-512 BF16 hardware RNE + AVX-512 VBMI 0-ULP XFW2-s2b 2-bit delta/escape scale decoder).
//   - Threading: 8 NUMA nodes x 14 compute lanes = 112 compute threads (leaving 16 I/O CPUs
//     untouched for OS Scheme B; NEVER opens global /dev/cpu_dma_latency).
//   - Synchronization: Barrier-free per-expert atomic pipelining (Down(e) || Gate/Up(e+1))
//     with E-outer core-private L1D stack Down accumulator (<= 24 KiB, zero cross-NUMA RMW).
//   - Pre-attention mHC pre-gate interruptible L3 prestash across all 8 NUMA nodes.
//   - Exports both standalone O_RDONLY XFW2-s2b engine AND zero-copy external-shard worker FFI.

#include "ds41_asm_abi.h"

#include <fcntl.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kNumNodes = DS41_ZEN4_NUM_NODES;
constexpr int kMaxLanes = DS41_ZEN4_MAX_LANES;
constexpr int kMaxGroupM = DS41_ZEN4_MAX_GROUP_M;
constexpr int kMaxGroups = DS41_ZEN4_MAX_GROUPS;
constexpr int kMaxScaleBlocks = 256;
constexpr size_t kXfwV2ExtOffset = 128;
constexpr size_t kXfwV2EscapeMetaOffset = 2848;
constexpr size_t kMaxXfwLayers = 128;
constexpr size_t kS2bChunkBlocks = 80;
constexpr uint32_t kEscapeDynFlag = 0x80000000u;

struct XfwHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t hidden;
    uint32_t inter;
    uint32_t num_nodes;
    uint32_t node_id;
    uint32_t act_kind;
    float act_limit;
    uint64_t expert_stride;
    uint64_t gu_bytes;
    uint64_t dn_bytes;
    uint64_t payload_offset;
    uint64_t total_payload_bytes;
};

struct XfwHeaderV2Ext {
    float act_up_cap;
    uint32_t inter_col_offset;
    uint32_t inter_per_node;
    uint32_t hidden_col_offset;
    uint32_t hidden_per_node;
    uint32_t _pad0;
    uint8_t layer_formats[kMaxXfwLayers];
    uint32_t layer_expert_stride[kMaxXfwLayers];
    uint32_t layer_gu_bytes[kMaxXfwLayers];
    uint32_t layer_dn_bytes[kMaxXfwLayers];
    uint64_t layer_file_offset[kMaxXfwLayers];
};

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Precomputed 8 KiB MXFP4 BF16 LUT: 256 UE8M0 scales x 16 E2M1 nibbles (32 B/scale).
// On real model weights scales cluster into ~10 values (~320 B), staying 100% L1D-hot.
struct alignas(64) Mxfp4Bf16Lut {
    uint16_t tbl[256][16];
};

static Mxfp4Bf16Lut g_lut;
alignas(64) static uint8_t g_vbmi_shift64[64];
alignas(64) static uint8_t g_vbmi_sel64[64];
alignas(64) static uint8_t g_s2b_bit_idx64[64];
static std::once_flag g_tables_once;
static std::atomic<bool> g_tables_ready{false};

static void init_ds41_tables() {
    if (__builtin_expect(g_tables_ready.load(std::memory_order_acquire), 1)) return;
    std::call_once(g_tables_once, []() {
        static const float kFp4[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int s = 0; s < 256; ++s) {
            float scale_f32;
            if (s == 0) {
                uint32_t b = 1u << 23;
                std::memcpy(&scale_f32, &b, 4);
                scale_f32 *= 0.5f;
            } else if (s == 255) {
                uint32_t b = 0x7FC00000u;
                std::memcpy(&scale_f32, &b, 4);
            } else {
                uint32_t b = static_cast<uint32_t>(s) << 23;
                std::memcpy(&scale_f32, &b, 4);
            }
            for (int q = 0; q < 16; ++q) {
                g_lut.tbl[s][q] = (s == 255) ? 0x7FC0u : f32_to_bf16_rne(scale_f32 * kFp4[q]);
            }
        }
        // For _mm512_cvtepu16_epi64: each 64-bit qword holds 2 bytes (4 nibbles) in bits [0..15]
        for (int b = 0; b < 64; ++b) {
            int j_local = (b / 2) % 4;
            g_vbmi_shift64[b] = static_cast<uint8_t>((8 * (j_local / 2) + 4 * (j_local % 2) + 63) & 63);
            g_vbmi_sel64[b] = static_cast<uint8_t>(b & 1);
        }
        for (int i = 0; i < 64; ++i) {
            g_s2b_bit_idx64[i] = static_cast<uint8_t>((i & 31) * 2);
        }
        g_tables_ready.store(true, std::memory_order_release);
    });
}

inline size_t s2b_scale_vec_bytes(size_t n_blocks) {
    size_t rem = n_blocks;
    size_t total = 0;
    while (rem > 0) {
        size_t m = std::min(rem, kS2bChunkBlocks);
        size_t payload = std::max<size_t>((m + 3) / 4, 4);
        total += 1 + payload;
        rem -= m;
    }
    return total;
}

inline size_t s2b_gu_scale_header_bytes(size_t hidden) {
    size_t raw = 2 * s2b_scale_vec_bytes(hidden / 32);
    return (raw + 7) & ~static_cast<size_t>(7);
}

inline size_t s2b_dn_scale_header_bytes(size_t inter) {
    size_t raw = s2b_scale_vec_bytes(inter / 32);
    return (raw + 7) & ~static_cast<size_t>(7);
}

// 5-op branchless 512-bit L1D LUT unpacker (ds41_hybrid frozen ruling: 8.50 TFLOP/s, 0-ULP)
__attribute__((always_inline)) static inline __m512bh unpack_mxfp4_32_lut(
    const uint8_t* __restrict__ p16,
    uint8_t scale,
    __m512i shift64,
    __m512i sel64,
    __m512i mask1e
) {
    __m512i v = _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p16)));
    __m512i shifted = _mm512_multishift_epi64_epi8(shift64, v);
    __m512i idx = _mm512_ternarylogic_epi32(shifted, mask1e, sel64, 0xEA);
    __m512i lut = _mm512_castsi256_si512(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(g_lut.tbl[scale]))
    );
    return (__m512bh)_mm512_permutexvar_epi8(idx, lut);
}

// AVX-512 VBMI 0-ULP XFW2-s2b decoder (handles 64+16=80 and 64+8=72 scales in pure vector ops, 0 scalar loop!)
__attribute__((always_inline)) static inline void decode_s2b_vec_avx512(
    const uint8_t* __restrict__ src_hdr,
    size_t n_blocks,
    const uint8_t* __restrict__ esc_static,
    size_t esc_static_len,
    const uint8_t* __restrict__ esc_dyn,
    size_t esc_dyn_len,
    uint8_t* __restrict__ dst_scales
) {
    const __m512i shift_2b = _mm512_set1_epi64(0x0e0c0a0806040200LL);
    const __m512i v_mask2 = _mm512_set1_epi8(0x03);
    const __m128i shift_2b_xmm = _mm_set1_epi64x(0x0e0c0a0806040200LL);
    const __m128i mask_03_xmm = _mm_set1_epi8(0x03);
    size_t c_off = 0;
    size_t s_off = 0;
    while (c_off < n_blocks) {
        size_t m = std::min(n_blocks - c_off, kS2bChunkBlocks);
        size_t payload_len = std::max<size_t>((m + 3) / 4, 4);
        const uint8_t* cp = src_hdr + s_off;
        uint8_t tag = cp[0];
        if (__builtin_expect(tag != 0xFFu, 1)) {
            size_t done = 0;
            if (m >= 64) {
                __m512i v = _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 1)));
                __m512i sh = _mm512_multishift_epi64_epi8(shift_2b, v);
                __m512i vals = _mm512_add_epi8(_mm512_and_si512(sh, v_mask2), _mm512_set1_epi8(static_cast<char>(tag)));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_scales + c_off), vals);
                done = 64;
            }
            if (m - done == 16) {
                uint32_t packed4 = 0;
                std::memcpy(&packed4, cp + 1 + (done >> 2), 4);
                __m128i qv = _mm_set_epi64x(static_cast<long long>(packed4 >> 16), static_cast<long long>(packed4 & 0xFFFFu));
                __m128i sh = _mm_multishift_epi64_epi8(shift_2b_xmm, qv);
                __m128i vals = _mm_add_epi8(_mm_and_si128(sh, mask_03_xmm), _mm_set1_epi8(static_cast<char>(tag)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_scales + c_off + done), vals);
                done += 16;
            } else if (m - done == 8) {
                uint16_t packed2 = 0;
                std::memcpy(&packed2, cp + 1 + (done >> 2), 2);
                __m128i qv = _mm_cvtsi64_si128(static_cast<long long>(packed2));
                __m128i sh = _mm_multishift_epi64_epi8(shift_2b_xmm, qv);
                __m128i vals = _mm_add_epi8(_mm_and_si128(sh, mask_03_xmm), _mm_set1_epi8(static_cast<char>(tag)));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_scales + c_off + done), vals);
                done += 8;
            }
            while (done < m) {
                uint8_t delta = (cp[1 + (done >> 2)] >> ((done & 3) * 2)) & 0x03u;
                dst_scales[c_off + done] = static_cast<uint8_t>(tag + delta);
                ++done;
            }
        } else {
            uint32_t raw_off = 0;
            std::memcpy(&raw_off, cp + 1, 4);
            const uint8_t* ep = nullptr;
            if ((raw_off & kEscapeDynFlag) != 0u) {
                uint32_t off = raw_off & ~kEscapeDynFlag;
                if (esc_dyn && static_cast<size_t>(off) + m <= esc_dyn_len) {
                    ep = esc_dyn + off;
                }
            } else {
                if (esc_static && static_cast<size_t>(raw_off) + m <= esc_static_len) {
                    ep = esc_static + raw_off;
                }
            }
            if (ep) {
                std::memcpy(dst_scales + c_off, ep, m);
            } else {
                std::memset(dst_scales + c_off, 0x7F, m);
            }
        }
        c_off += m;
        s_off += 1 + payload_len;
    }
}

__attribute__((always_inline)) static inline __m128 fast_exp4_ps(__m128 x) {
    __m128 xc = _mm_max_ps(_mm_min_ps(x, _mm_set1_ps(88.0f)), _mm_set1_ps(-87.3f));
    __m128 kf = _mm_round_ps(
        _mm_mul_ps(xc, _mm_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m128 r = _mm_fnmadd_ps(
        kf, _mm_set1_ps(1.428606765330187045e-6f),
        _mm_fnmadd_ps(kf, _mm_set1_ps(0.693145751953125f), xc)
    );
    __m128 p = _mm_set1_ps(1.38888889e-3f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(8.33333333e-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(4.16666667e-2f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.66666667e-1f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.5f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f));
    __m128i ki = _mm_cvtps_epi32(kf);
    __m128 pow2k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23));
    return _mm_mul_ps(p, pow2k);
}

__attribute__((always_inline)) static inline __m128 fast_tanh4_ps(__m128 z) {
    __m128 sign_bit = _mm_set1_ps(-0.0f);
    __m128 az = _mm_andnot_ps(sign_bit, z);
    __m128 sign = _mm_and_ps(sign_bit, z);
    __m128 e = fast_exp4_ps(_mm_mul_ps(_mm_set1_ps(-2.0f), az));
    __m128 one = _mm_set1_ps(1.0f);
    __m128 big = _mm_or_ps(_mm_div_ps(_mm_sub_ps(one, e), _mm_add_ps(one, e)), sign);
    __m128 z2 = _mm_mul_ps(z, z);
    __m128 small = _mm_mul_ps(z, _mm_fnmadd_ps(z2, _mm_set1_ps(1.0f / 3.0f), one));
    __m128 is_small = _mm_cmplt_ps(az, _mm_set1_ps(0.002f));
    return _mm_blendv_ps(big, small, is_small);
}

__attribute__((always_inline)) static inline __m128 apply_gated_act4(
    uint32_t act_kind,
    float act_limit,
    float act_up_cap,
    __m128 g,
    __m128 u
) {
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 neg_zero = _mm_set1_ps(-0.0f);
    if (act_kind == DS41_ACT_CLAMPED_SWIGLU) {
        if (act_limit > 0.0f) {
            __m128 lim = _mm_set1_ps(act_limit);
            __m128 nlim = _mm_set1_ps(-act_limit);
            u = _mm_max_ps(_mm_min_ps(u, lim), nlim);
            g = _mm_min_ps(g, lim);
        }
        __m128 sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
        return _mm_mul_ps(_mm_mul_ps(g, sig), u);
    } else if (act_kind == DS41_ACT_SITU) {
        __m128 gc = _mm_mul_ps(_mm_set1_ps(act_limit), fast_tanh4_ps(_mm_mul_ps(g, _mm_set1_ps(1.0f / act_limit))));
        __m128 uc = _mm_mul_ps(_mm_set1_ps(act_up_cap), fast_tanh4_ps(_mm_mul_ps(u, _mm_set1_ps(1.0f / act_up_cap))));
        __m128 sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
        return _mm_mul_ps(_mm_mul_ps(gc, sig), uc);
    }
    __m128 sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
    return _mm_mul_ps(_mm_mul_ps(g, sig), u);
}

__attribute__((always_inline)) static inline void store_act_batch_bf16(
    uint32_t act_kind, float act_limit, float act_up_cap,
    const float* __restrict__ gv,
    const float* __restrict__ uv,
    uint16_t* __restrict__ mid_bf16,
    uint32_t row_base,
    uint32_t inter,
    uint32_t node_col_off,
    uint32_t rr,
    int mt,
    int r_rows
) {
    if (r_rows == 4) {
        for (int t = 0; t < mt; ++t) {
            __m128 g4 = _mm_load_ps(gv + t * 4);
            __m128 u4 = _mm_load_ps(uv + t * 4);
            __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, g4, u4);
            __m128bh bh = _mm_cvtneps_pbh(out);
            __m128i bi;
            std::memcpy(&bi, &bh, sizeof(bi));
            uint16_t* dst = mid_bf16 + static_cast<size_t>(row_base + t) * inter + node_col_off + rr;
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), bi);
        }
    } else if (r_rows == 2) {
        for (int t = 0; t < mt; ++t) {
            __m128 gu = _mm_load_ps(gv + t * 4);
            __m128 g = gu;
            __m128 u = _mm_movehl_ps(gu, gu);
            __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, g, u);
            __m128bh bh = _mm_cvtneps_pbh(out);
            __m128i bi;
            std::memcpy(&bi, &bh, sizeof(bi));
            uint32_t packed = static_cast<uint32_t>(_mm_cvtsi128_si32(bi));
            uint16_t* dst = mid_bf16 + static_cast<size_t>(row_base + t) * inter + node_col_off + rr;
            std::memcpy(dst, &packed, sizeof(packed));
        }
    } else {
        int t = 0;
        for (; t + 4 <= mt; t += 4) {
            __m128 g4 = _mm_load_ps(gv + t);
            __m128 u4 = _mm_load_ps(uv + t);
            __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, g4, u4);
            __m128bh bh = _mm_cvtneps_pbh(out);
            alignas(16) uint16_t tmp[8];
            std::memcpy(tmp, &bh, sizeof(tmp));
            for (int k = 0; k < 4; ++k) {
                mid_bf16[static_cast<size_t>(row_base + t + k) * inter + node_col_off + rr] = tmp[k];
            }
        }
        for (; t < mt; ++t) {
            __m128 g4 = _mm_set1_ps(gv[t]);
            __m128 u4 = _mm_set1_ps(uv[t]);
            __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, g4, u4);
            __m128bh bh = _mm_cvtneps_pbh(out);
            __m128i bi;
            std::memcpy(&bi, &bh, sizeof(bi));
            mid_bf16[static_cast<size_t>(row_base + t) * inter + node_col_off + rr] =
                static_cast<uint16_t>(_mm_cvtsi128_si32(bi) & 0xFFFFu);
        }
    }
}

__attribute__((always_inline)) static inline __m128 hsum4_zmm(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    __m256 b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
    __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
    __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps(b3, 1));
    __m128 t0 = _mm_unpacklo_ps(c0, c1);
    __m128 t1 = _mm_unpackhi_ps(c0, c1);
    __m128 t2 = _mm_unpacklo_ps(c2, c3);
    __m128 t3 = _mm_unpackhi_ps(c2, c3);
    __m128 s01 = _mm_add_ps(t0, t1);
    __m128 s23 = _mm_add_ps(t2, t3);
    return _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01));
}

__attribute__((always_inline)) static inline void pack_f32_to_bf16_avx512(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t len
) {
    size_t i = 0;
    while (i + 32 <= len) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), reinterpret_cast<__m512i>(bh));
        i += 32;
    }
    while (i + 16 <= len) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m256bh bh = _mm512_cvtneps_pbh(a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), reinterpret_cast<__m256i>(bh));
        i += 16;
    }
    while (i < len) {
        dst[i] = f32_to_bf16_rne(src[i]);
        ++i;
    }
}

// ============================================================================
// Register-Resident Zero-Spill Gate/Up Microkernel (noinline per MT -> 0 ZMM spills!)
// ============================================================================
template <int MT, int R_ROWS, bool SCALE_2B>
__attribute__((noinline)) static void gu_tile_lut_zmm(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ e_base,
    const uint8_t* __restrict__ esc_static,
    size_t esc_static_len,
    const uint8_t* __restrict__ esc_dyn,
    size_t esc_dyn_len,
    const ds41_zen4_group_t& grp,
    uint32_t m_base,
    uint32_t hidden,
    uint32_t inter,
    uint32_t node_col_off,
    uint32_t r0,
    uint32_t r1,
    uint32_t act_kind,
    float act_limit,
    float act_up_cap
) {
    const size_t n_blocks = hidden / 32;
    const size_t s2b_vec_b = SCALE_2B ? s2b_scale_vec_bytes(n_blocks) : n_blocks;
    const size_t gu_hdr_b = SCALE_2B ? s2b_gu_scale_header_bytes(hidden) : (2 * n_blocks);
    const size_t row_bytes = gu_hdr_b + hidden;

    const uint16_t* xs[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        xs[t] = x_bf16 + static_cast<size_t>(grp.tokens[m_base + t]) * hidden;
    }

    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);

    alignas(64) uint8_t sg_buf[R_ROWS][kMaxScaleBlocks];
    alignas(64) uint8_t su_buf[R_ROWS][kMaxScaleBlocks];

    for (uint32_t rr = r0; rr + R_ROWS <= r1; rr += R_ROWS) {
        const uint8_t* sg[R_ROWS];
        const uint8_t* su[R_ROWS];
        const uint8_t* ws[R_ROWS];

        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            const uint8_t* rowp = e_base + static_cast<size_t>(rr + r) * row_bytes;
            if (rr + R_ROWS + r < r1) {
                const uint8_t* pf = e_base + static_cast<size_t>(rr + R_ROWS + r) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 192), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 320), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 384), _MM_HINT_T0);
            }
            if constexpr (SCALE_2B) {
                decode_s2b_vec_avx512(rowp, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, sg_buf[r]);
                decode_s2b_vec_avx512(rowp + s2b_vec_b, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, su_buf[r]);
                sg[r] = sg_buf[r];
                su[r] = su_buf[r];
            } else {
                sg[r] = rowp;
                su[r] = rowp + n_blocks;
            }
            ws[r] = rowp + gu_hdr_b;
        }

        __m512 ag[R_ROWS][MT];
        __m512 au[R_ROWS][MT];
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                ag[r][t] = _mm512_setzero_ps();
                au[r][t] = _mm512_setzero_ps();
            }
        }

        for (size_t b = 0; b < n_blocks; ++b) {
            if constexpr (R_ROWS == 1) {
                if ((b & 1u) == 0u && b + 12u < n_blocks) {
                    _mm_prefetch(reinterpret_cast<const char*>(ws[0] + b * 32 + 384), _MM_HINT_T0);
                }
                __m512bh wg = unpack_mxfp4_32_lut(ws[0] + b * 32, sg[0][b], shift64, sel64, mask1e);
                __m512bh wu = unpack_mxfp4_32_lut(ws[0] + b * 32 + 16, su[0][b], shift64, sel64, mask1e);
                #pragma GCC unroll 8
                for (int t = 0; t < MT; ++t) {
                    __m512bh xb_t = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(xs[t] + b * 32));
                    ag[0][t] = _mm512_dpbf16_ps(ag[0][t], wg, xb_t);
                    au[0][t] = _mm512_dpbf16_ps(au[0][t], wu, xb_t);
                }
            } else {
                __m512bh xb[MT];
                #pragma GCC unroll 4
                for (int t = 0; t < MT; ++t) {
                    xb[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(xs[t] + b * 32));
                }
                if ((b & 1u) == 0u && b + 12u < n_blocks) {
                    #pragma GCC unroll 4
                    for (int r = 0; r < R_ROWS; ++r) {
                        _mm_prefetch(reinterpret_cast<const char*>(ws[r] + b * 32 + 384), _MM_HINT_T0);
                    }
                }
                #pragma GCC unroll 4
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512bh wg = unpack_mxfp4_32_lut(ws[r] + b * 32, sg[r][b], shift64, sel64, mask1e);
                    __m512bh wu = unpack_mxfp4_32_lut(ws[r] + b * 32 + 16, su[r][b], shift64, sel64, mask1e);
                    #pragma GCC unroll 4
                    for (int t = 0; t < MT; ++t) {
                        ag[r][t] = _mm512_dpbf16_ps(ag[r][t], wg, xb[t]);
                        au[r][t] = _mm512_dpbf16_ps(au[r][t], wu, xb[t]);
                    }
                }
            }
        }

        if constexpr (R_ROWS == 4) {
            alignas(16) float g_tmp[MT * 4];
            alignas(16) float u_tmp[MT * 4];
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                _mm_store_ps(g_tmp + t * 4, hsum4_zmm(ag[0][t], ag[1][t], ag[2][t], ag[3][t]));
                _mm_store_ps(u_tmp + t * 4, hsum4_zmm(au[0][t], au[1][t], au[2][t], au[3][t]));
            }
            store_act_batch_bf16(act_kind, act_limit, act_up_cap, g_tmp, u_tmp, mid_bf16, grp.row_base + m_base, inter, node_col_off, rr, MT, 4);
        } else if constexpr (R_ROWS == 2) {
            alignas(16) float gu_tmp[MT * 4];
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                _mm_store_ps(gu_tmp + t * 4, hsum4_zmm(ag[0][t], ag[1][t], au[0][t], au[1][t]));
            }
            store_act_batch_bf16(act_kind, act_limit, act_up_cap, gu_tmp, nullptr, mid_bf16, grp.row_base + m_base, inter, node_col_off, rr, MT, 2);
        } else {
            alignas(16) float g_tmp[8];
            alignas(16) float u_tmp[8];
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                alignas(16) float v4[4];
                _mm_store_ps(v4, hsum4_zmm(ag[0][t], au[0][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
                g_tmp[t] = v4[0];
                u_tmp[t] = v4[1];
            }
            store_act_batch_bf16(act_kind, act_limit, act_up_cap, g_tmp, u_tmp, mid_bf16, grp.row_base + m_base, inter, node_col_off, rr, MT, 1);
        }
    }
}

template <bool SCALE_2B>
static void dispatch_gu_range(
    const ds41_zen4_ext_worker_ctx_t* ctx,
    const uint8_t* e_base,
    const ds41_zen4_group_t& grp,
    uint32_t r0,
    uint32_t r1
) {
    const uint32_t M = grp.m;
    const uint32_t H = ctx->hidden;
    const uint32_t I = ctx->inter;
    const uint32_t col = ctx->inter_col_off;

    auto run_mt = [&]<int MT>(uint32_t mb) {
        uint32_t r = r0;
        if constexpr (MT <= 2) {
            uint32_t r_end4 = r + ((r1 - r) & ~3u);
            if (r_end4 > r) {
                gu_tile_lut_zmm<MT, 4, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r_end4, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
                r = r_end4;
            }
            uint32_t r_end2 = r + ((r1 - r) & ~1u);
            if (r_end2 > r) {
                gu_tile_lut_zmm<MT, 2, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r_end2, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
                r = r_end2;
            }
            if (r < r1) {
                gu_tile_lut_zmm<MT, 1, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r1, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
            }
        } else if constexpr (MT <= 4) {
            uint32_t r_end2 = r + ((r1 - r) & ~1u);
            if (r_end2 > r) {
                gu_tile_lut_zmm<MT, 2, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r_end2, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
                r = r_end2;
            }
            if (r < r1) {
                gu_tile_lut_zmm<MT, 1, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r1, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
            }
        } else {
            if (r < r1) {
                gu_tile_lut_zmm<MT, 1, SCALE_2B>(ctx->x_bf16, ctx->mid_bf16, e_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, H, I, col, r, r1, ctx->act_kind, ctx->act_limit, ctx->act_up_cap);
            }
        }
    };

    uint32_t mb = 0;
    while (mb < M) {
        uint32_t rem = M - mb;
        if (rem >= 8) { run_mt.template operator()<8>(mb); mb += 8; }
        else if (rem == 7) { run_mt.template operator()<7>(mb); mb += 7; }
        else if (rem == 6) { run_mt.template operator()<6>(mb); mb += 6; }
        else if (rem == 5) { run_mt.template operator()<5>(mb); mb += 5; }
        else if (rem == 4) { run_mt.template operator()<4>(mb); mb += 4; }
        else if (rem == 3) { run_mt.template operator()<3>(mb); mb += 3; }
        else if (rem == 2) { run_mt.template operator()<2>(mb); mb += 2; }
        else { run_mt.template operator()<1>(mb); mb += 1; }
    }
}

// ============================================================================
// Register-Resident Zero-Spill Down Microkernel (noinline per MT -> 0 ZMM spills!)
// ============================================================================
template <int MT, int R_ROWS, bool SCALE_2B>
__attribute__((noinline)) static void dn_tile_lut_zmm(
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ dn_base,
    const uint8_t* __restrict__ esc_static,
    size_t esc_static_len,
    const uint8_t* __restrict__ esc_dyn,
    size_t esc_dyn_len,
    const ds41_zen4_group_t& grp,
    uint32_t m_base,
    uint32_t inter,
    uint32_t r0,
    uint32_t r1,
    uint32_t base_r0,
    float* __restrict__ out_ptr,
    size_t out_stride,
    size_t out_col_base
) {
    const size_t n_blocks = inter / 32;
    const size_t dn_hdr_b = SCALE_2B ? s2b_dn_scale_header_bytes(inter) : n_blocks;
    const size_t row_bytes = dn_hdr_b + (inter / 2);

    const uint16_t* mids[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        mids[t] = mid_bf16 + static_cast<size_t>(grp.row_base + m_base + t) * inter;
    }

    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);

    alignas(64) uint8_t sd_buf[R_ROWS][kMaxScaleBlocks];

    for (uint32_t rr = r0; rr + R_ROWS <= r1; rr += R_ROWS) {
        const uint8_t* sd[R_ROWS];
        const uint8_t* ws[R_ROWS];
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            const uint8_t* rowp = dn_base + static_cast<size_t>(rr + r) * row_bytes;
            if (rr + R_ROWS + r < r1) {
                const uint8_t* pf = dn_base + static_cast<size_t>(rr + R_ROWS + r) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 192), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + 256), _MM_HINT_T0);
            }
            if constexpr (SCALE_2B) {
                decode_s2b_vec_avx512(rowp, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, sd_buf[r]);
                sd[r] = sd_buf[r];
            } else {
                sd[r] = rowp;
            }
            ws[r] = rowp + dn_hdr_b;
        }

        __m512 a[R_ROWS][MT];
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                a[r][t] = _mm512_setzero_ps();
            }
        }

        for (size_t b = 0; b < n_blocks; ++b) {
            if constexpr (MT >= 5 && R_ROWS == 2) {
                if ((b & 3u) == 0u && b + 16u < n_blocks) {
                    _mm_prefetch(reinterpret_cast<const char*>(ws[0] + b * 16 + 256), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ws[1] + b * 16 + 256), _MM_HINT_T0);
                }
                __m512bh wd0 = unpack_mxfp4_32_lut(ws[0] + b * 16, sd[0][b], shift64, sel64, mask1e);
                __m512bh wd1 = unpack_mxfp4_32_lut(ws[1] + b * 16, sd[1][b], shift64, sel64, mask1e);
                #pragma GCC unroll 8
                for (int t = 0; t < MT; ++t) {
                    __m512bh mb_t = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + b * 32));
                    a[0][t] = _mm512_dpbf16_ps(a[0][t], wd0, mb_t);
                    a[1][t] = _mm512_dpbf16_ps(a[1][t], wd1, mb_t);
                }
            } else if constexpr (R_ROWS == 1) {
                if ((b & 3u) == 0u && b + 16u < n_blocks) {
                    _mm_prefetch(reinterpret_cast<const char*>(ws[0] + b * 16 + 256), _MM_HINT_T0);
                }
                __m512bh wd0 = unpack_mxfp4_32_lut(ws[0] + b * 16, sd[0][b], shift64, sel64, mask1e);
                #pragma GCC unroll 8
                for (int t = 0; t < MT; ++t) {
                    __m512bh mb_t = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + b * 32));
                    a[0][t] = _mm512_dpbf16_ps(a[0][t], wd0, mb_t);
                }
            } else {
                __m512bh mb[MT];
                #pragma GCC unroll 4
                for (int t = 0; t < MT; ++t) {
                    mb[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + b * 32));
                }
                if ((b & 3u) == 0u && b + 16u < n_blocks) {
                    #pragma GCC unroll 4
                    for (int r = 0; r < R_ROWS; ++r) {
                        _mm_prefetch(reinterpret_cast<const char*>(ws[r] + b * 16 + 256), _MM_HINT_T0);
                    }
                }
                #pragma GCC unroll 4
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512bh wd = unpack_mxfp4_32_lut(ws[r] + b * 16, sd[r][b], shift64, sel64, mask1e);
                    #pragma GCC unroll 4
                    for (int t = 0; t < MT; ++t) {
                        a[r][t] = _mm512_dpbf16_ps(a[r][t], wd, mb[t]);
                    }
                }
            }
        }

        const size_t out_col = out_col_base + (rr - base_r0);
        if constexpr (R_ROWS == 4) {
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                __m128 sums = hsum4_zmm(a[0][t], a[1][t], a[2][t], a[3][t]);
                __m128 wt = _mm_set1_ps(grp.weights[m_base + t]);
                float* dst = out_ptr + static_cast<size_t>(grp.tokens[m_base + t]) * out_stride + out_col;
                __m128 prev = _mm_loadu_ps(dst);
                _mm_storeu_ps(dst, _mm_fmadd_ps(sums, wt, prev));
            }
        } else if constexpr (R_ROWS == 2) {
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                alignas(16) float dv[4];
                _mm_store_ps(dv, hsum4_zmm(a[0][t], a[1][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
                float wt = grp.weights[m_base + t];
                float* dst = out_ptr + static_cast<size_t>(grp.tokens[m_base + t]) * out_stride + out_col;
                dst[0] = std::fmaf(dv[0], wt, dst[0]);
                dst[1] = std::fmaf(dv[1], wt, dst[1]);
            }
        } else {
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                alignas(16) float dv[4];
                _mm_store_ps(dv, hsum4_zmm(a[0][t], _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()));
                float* dst = out_ptr + static_cast<size_t>(grp.tokens[m_base + t]) * out_stride + out_col;
                dst[0] = std::fmaf(dv[0], grp.weights[m_base + t], dst[0]);
            }
        }
    }
}

template <bool SCALE_2B>
static void dispatch_dn_range(
    const ds41_zen4_ext_worker_ctx_t* ctx,
    const uint8_t* dn_base,
    const ds41_zen4_group_t& grp,
    uint32_t r0,
    uint32_t r1,
    float* out_ptr,
    size_t out_stride,
    size_t out_col_base
) {
    const uint32_t M = grp.m;
    const uint32_t I = ctx->inter;

    auto run_mt = [&]<int MT>(uint32_t mb) {
        uint32_t r = r0;
        if constexpr (MT <= 4) {
            uint32_t r_end4 = r + ((r1 - r) & ~3u);
            if (r_end4 > r) {
                dn_tile_lut_zmm<MT, 4, SCALE_2B>(ctx->mid_bf16, dn_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, I, r, r_end4, r0, out_ptr, out_stride, out_col_base);
                r = r_end4;
            }
            uint32_t r_end2 = r + ((r1 - r) & ~1u);
            if (r_end2 > r) {
                dn_tile_lut_zmm<MT, 2, SCALE_2B>(ctx->mid_bf16, dn_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, I, r, r_end2, r0, out_ptr, out_stride, out_col_base);
                r = r_end2;
            }
            if (r < r1) {
                dn_tile_lut_zmm<MT, 1, SCALE_2B>(ctx->mid_bf16, dn_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, I, r, r1, r0, out_ptr, out_stride, out_col_base);
            }
        } else {
            uint32_t r_end2 = r + ((r1 - r) & ~1u);
            if (r_end2 > r) {
                dn_tile_lut_zmm<MT, 2, SCALE_2B>(ctx->mid_bf16, dn_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, I, r, r_end2, r0, out_ptr, out_stride, out_col_base);
                r = r_end2;
            }
            if (r < r1) {
                dn_tile_lut_zmm<MT, 1, SCALE_2B>(ctx->mid_bf16, dn_base, ctx->esc_static, ctx->esc_static_len, ctx->esc_dyn, ctx->esc_dyn_len, grp, mb, I, r, r1, r0, out_ptr, out_stride, out_col_base);
            }
        }
    };

    uint32_t mb = 0;
    while (mb < M) {
        uint32_t rem = M - mb;
        if (rem >= 8) { run_mt.template operator()<8>(mb); mb += 8; }
        else if (rem == 7) { run_mt.template operator()<7>(mb); mb += 7; }
        else if (rem == 6) { run_mt.template operator()<6>(mb); mb += 6; }
        else if (rem == 5) { run_mt.template operator()<5>(mb); mb += 5; }
        else if (rem == 4) { run_mt.template operator()<4>(mb); mb += 4; }
        else if (rem == 3) { run_mt.template operator()<3>(mb); mb += 3; }
        else if (rem == 2) { run_mt.template operator()<2>(mb); mb += 2; }
        else { run_mt.template operator()<1>(mb); mb += 1; }
    }
}

struct alignas(64) PaddedU64 {
    std::atomic<uint64_t> v{0};
    uint8_t pad[56];
};

struct alignas(64) PaddedU32 {
    std::atomic<uint32_t> v{0};
    uint8_t pad[60];
};

inline bool tok_is_active(const uint64_t mask[4], uint32_t t) {
    uint32_t w = t >> 6;
    if (w >= 4) return true;
    return (mask[w] & (1ULL << (t & 63u))) != 0ULL;
}

inline int cpu_for_node_lane(int node, int lane) {
    // 2x EPYC 9334 (64 physical cores [0..63] + 64 SMT siblings [64..127], 8 NUMA nodes x 8 phys/node):
    // lanes 0..7 = ALL 8 physical cores on this node (64 phys cores total across 8 nodes!);
    // lanes 8..13 = 6 SMT siblings on this node (48 SMT siblings total = 112 compute threads!),
    // leaving 2 SMT siblings/node (16 CPUs total) untouched on schedutil for I/O (OS Scheme B)!
    static const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs == 128 && lane < 16) {
        if (lane < 8) return node * 8 + lane;
        return 64 + node * 8 + (lane - 8);
    }
    // Generic multi-NUMA topology fallback (supports up to DS41_ZEN4_MAX_LANES=48 on 192C/384T hosts!)
    struct bitmask* bm = ::numa_allocate_cpumask();
    int picked = (nprocs > 0) ? ((node * 16 + lane) % static_cast<int>(nprocs)) : lane;
    if (bm && ::numa_node_to_cpus(node, bm) == 0) {
        std::vector<int> cpus;
        const unsigned int nbits = bm->size;
        for (unsigned int c = 0; c < nbits; ++c) {
            if (::numa_bitmask_isbitset(bm, c)) cpus.push_back(static_cast<int>(c));
        }
        if (!cpus.empty()) {
            picked = cpus[static_cast<size_t>(lane) % cpus.size()];
        }
    }
    if (bm) ::numa_free_cpumask(bm);
    return picked;
}

inline void futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected) {
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

inline void futex_wake_all_u32(std::atomic<uint32_t>* addr) {
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
}

// Standalone XFW2-s2b NUMA shard reader (O_RDONLY, MPOL_BIND + MADV_HUGEPAGE, 0 HugePages_Total)
struct Zen4NodeShard {
    int fd{-1};
    int node_id{0};
    XfwHeader hdr{};
    XfwHeaderV2Ext ext{};
    uint8_t* esc_buf{nullptr};
    size_t esc_len{0};
    std::vector<uint8_t*> layer_ram;
    std::vector<size_t> layer_ram_len;

    static bool pread_all(int fd_, uint8_t* dst, size_t nbytes, off_t off) {
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd_, dst + done, std::min<size_t>(nbytes - done, 16ULL << 20), off + static_cast<off_t>(done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }

    static uint8_t* alloc_numa_thp(int node, size_t nbytes) {
        size_t len = (nbytes + 4095ULL) & ~4095ULL;
        if (len == 0) len = 4096;
        void* p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        unsigned long mask = 1UL << node;
        ::mbind(p, len, MPOL_BIND, &mask, 64, 0);
        ::madvise(p, len, MADV_HUGEPAGE);
        return static_cast<uint8_t*>(p);
    }

    bool open_ro(const std::string& path, int node) {
        node_id = node;
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 4096) {
            ::close(fd);
            fd = -1;
            return false;
        }
        std::vector<uint8_t> head(4096);
        if (!pread_all(fd, head.data(), 4096, 0)) {
            ::close(fd);
            fd = -1;
            return false;
        }
        std::memcpy(&hdr, head.data(), sizeof(XfwHeader));
        std::memcpy(&ext, head.data() + kXfwV2ExtOffset, sizeof(XfwHeaderV2Ext));
        uint64_t eo = 0, el = 0;
        std::memcpy(&eo, head.data() + kXfwV2EscapeMetaOffset, 8);
        std::memcpy(&el, head.data() + kXfwV2EscapeMetaOffset + 8, 8);
        esc_len = static_cast<size_t>(el);
        if (esc_len > 0) {
            esc_buf = alloc_numa_thp(node_id, esc_len);
            if (!esc_buf || !pread_all(fd, esc_buf, esc_len, static_cast<off_t>(eo))) {
                close_ro();
                return false;
            }
        }
        layer_ram.assign(hdr.num_layers, nullptr);
        layer_ram_len.assign(hdr.num_layers, 0);
        return true;
    }

    bool ensure_layer(int32_t layer_id) {
        if (layer_id < 0 || layer_id >= static_cast<int32_t>(layer_ram.size())) return false;
        if (layer_ram[layer_id] != nullptr) return true;
        const size_t stride = ext.layer_expert_stride[layer_id];
        const size_t nbytes = static_cast<size_t>(hdr.num_experts) * stride;
        const size_t aligned = (nbytes + 4095ULL) & ~4095ULL;
        uint8_t* p = alloc_numa_thp(node_id, aligned);
        if (!p) return false;
        if (!pread_all(fd, p, nbytes, static_cast<off_t>(ext.layer_file_offset[layer_id]))) {
            ::munmap(p, aligned);
            return false;
        }
        layer_ram[layer_id] = p;
        layer_ram_len[layer_id] = aligned;
        return true;
    }

    const uint8_t* gu_ptr(int32_t layer_id, uint16_t eid) const {
        return layer_ram[layer_id] + static_cast<size_t>(eid) * ext.layer_expert_stride[layer_id];
    }

    const uint8_t* dn_ptr(int32_t layer_id, uint16_t eid) const {
        return gu_ptr(layer_id, eid) + ext.layer_gu_bytes[layer_id];
    }

    void close_ro() {
        for (size_t i = 0; i < layer_ram.size(); ++i) {
            if (layer_ram[i]) {
                ::munmap(layer_ram[i], layer_ram_len[i]);
                layer_ram[i] = nullptr;
            }
        }
        layer_ram.clear();
        layer_ram_len.clear();
        if (esc_buf) {
            ::munmap(esc_buf, (esc_len + 4095ULL) & ~4095ULL);
            esc_buf = nullptr;
            esc_len = 0;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

std::vector<std::string> parse_s2b_manifest_files(const char* manifest_path) {
    std::vector<std::string> out;
    std::ifstream ifs(manifest_path);
    if (!ifs.is_open()) return out;
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t k = s.find("\"shard_files\"");
    if (k == std::string::npos) return out;
    size_t b0 = s.find('[', k);
    size_t b1 = s.find(']', b0);
    if (b0 == std::string::npos || b1 == std::string::npos) return out;
    size_t p = b0 + 1;
    while (p < b1) {
        size_t q1 = s.find('"', p);
        if (q1 == std::string::npos || q1 >= b1) break;
        size_t q2 = s.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= b1) break;
        out.push_back(s.substr(q1 + 1, q2 - q1 - 1));
        p = q2 + 1;
    }
    return out;
}

enum Zen4JobKind : uint32_t {
    ZEN4_JOB_NONE = 0,
    ZEN4_JOB_MOE_FORWARD = 1,
    ZEN4_JOB_PRESTASH_L3 = 2,
    ZEN4_JOB_STOP = 3
};

} // namespace

// ============================================================================
// Public Opaque Pipeline Sync Struct (Barrier-Free Per-Expert Counters)
// ============================================================================
struct ds41_zen4_pipeline_sync_s {
    // Per-expert per-node completed Gate/Up row counters + cross-NUMA ready-node count.
    // Each entry occupies its own 64 B cache line to guarantee zero false sharing.
    PaddedU32 exp_node_rows_done[kMaxGroups][kNumNodes];
    PaddedU32 exp_nodes_ready[kMaxGroups];
    // Full-barrier A/B control counters (used only when barrier_free == 0)
    PaddedU32 node_phase_a_done[kNumNodes];
    PaddedU64 node_phase_a_seq[kNumNodes];
    PaddedU64 node_phase_a_all[kNumNodes];
    int32_t   barrier_free{1};
};

struct ds41_zen4_engine_s {
    Zen4NodeShard shards[kNumNodes];
    int32_t num_nodes{kNumNodes};
    int32_t lanes_per_node{DS41_ZEN4_DEFAULT_LANES};
    int32_t layers_resident{0};
    uint32_t hidden{DS41_HIDDEN_SIZE};
    uint32_t inter{DS41_MOE_INTER_SIZE};
    uint32_t act_kind{DS41_ACT_CLAMPED_SWIGLU};
    float act_limit{10.0f};
    float act_up_cap{0.0f};
    uint32_t scale_2b{1};

    // Shared mid_bf16 [MAX_GROUPS * MAX_GROUP_M, INTER] in interleaved THP RAM
    uint16_t* mid_bf16{nullptr};
    size_t mid_bf16_bytes{0};

    ds41_zen4_pipeline_sync_t sync{};
    ds41_zen4_ext_worker_ctx_t node_ctx[kNumNodes]{};
    uint32_t phase_a_lane_q[kNumNodes][kMaxLanes + 1]{};
    uint32_t phase_b_lane_r[kNumNodes][kMaxLanes + 1]{};

    // Active job dispatch state
    PaddedU64 job_seq;
    PaddedU32 job_kind;
    PaddedU32 futex_word;
    PaddedU32 sleeping_workers;
    PaddedU32 node_done_lanes[kNumNodes];
    PaddedU64 node_done_seq[kNumNodes];

    // Prestash job state
    int32_t prestash_layer{0};
    uint32_t prestash_count{0};
    uint16_t prestash_eids[32]{};
    std::atomic<bool> abort_prestash{false};
    std::atomic<uint64_t> prestash_blackhole{0};

    // Telemetry
    uint64_t total_calls{0};
    uint64_t total_routes{0};
    uint64_t total_prestash_calls{0};
    uint64_t total_prestash_aborts{0};
    double total_call_us{0.0};
    double last_call_us{0.0};

    std::vector<pthread_t> threads;
    struct WorkerSpawnArg {
        ds41_zen4_engine_s* eng;
        int node;
        int lane;
    };
    std::vector<WorkerSpawnArg> spawn_args;
    std::atomic<int> ready_threads{0};
};

namespace {

static void execute_node_worker(
    ds41_zen4_engine_s* eng,
    int node,
    int lane,
    uint64_t seq,
    uint32_t kind
) {
    if (kind == ZEN4_JOB_MOE_FORWARD) {
        const uint32_t q0 = eng->phase_a_lane_q[node][lane];
        const uint32_t q1 = eng->phase_a_lane_q[node][lane + 1];
        const uint32_t r0 = eng->phase_b_lane_r[node][lane];
        const uint32_t r1 = eng->phase_b_lane_r[node][lane + 1];
        ds41_zen4_worker_moe_s2b(
            &eng->node_ctx[node],
            &eng->sync,
            seq,
            static_cast<uint32_t>(node),
            static_cast<uint32_t>(lane),
            static_cast<uint32_t>(eng->lanes_per_node),
            q0, q1, r0, r1
        );
    } else if (kind == ZEN4_JOB_PRESTASH_L3) {
        const Zen4NodeShard& sh = eng->shards[node];
        const int32_t layer_id = eng->prestash_layer;
        if (layer_id >= 0 && layer_id < static_cast<int32_t>(sh.layer_ram.size()) && sh.layer_ram[layer_id]) {
            const size_t stride = sh.ext.layer_expert_stride[layer_id];
            const uint32_t cnt = eng->prestash_count;
            const uint32_t lanes = static_cast<uint32_t>(eng->lanes_per_node);
            uint64_t acc = 0;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (eng->abort_prestash.load(std::memory_order_relaxed)) break;
                const uint8_t* ep = sh.gu_ptr(layer_id, eng->prestash_eids[i]);
                const size_t chunk = ((stride + lanes - 1) / lanes + 63) & ~static_cast<size_t>(63);
                const size_t b0 = std::min<size_t>(static_cast<size_t>(lane) * chunk, stride);
                const size_t b1 = std::min<size_t>(b0 + chunk, stride);
                for (size_t off = b0; off < b1; off += 64) {
                    if ((off & 4095u) == 0u && eng->abort_prestash.load(std::memory_order_relaxed)) break;
                    acc += ep[off];
                }
            }
            eng->prestash_blackhole.fetch_add(acc, std::memory_order_relaxed);
        }
    }

    if (eng->node_done_lanes[node].v.fetch_add(1, std::memory_order_acq_rel) + 1u ==
        static_cast<uint32_t>(eng->lanes_per_node)) {
        eng->node_done_lanes[node].v.store(0, std::memory_order_relaxed);
        eng->node_done_seq[node].v.store(seq, std::memory_order_release);
    }
}

static void* zen4_worker_thread_fn(void* argp) {
    auto* arg = static_cast<ds41_zen4_engine_s::WorkerSpawnArg*>(argp);
    ds41_zen4_engine_s* eng = arg->eng;
    const int node = arg->node;
    const int lane = arg->lane;

    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_for_node_lane(node, lane), &cs);
    ::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);

    eng->ready_threads.fetch_add(1, std::memory_order_release);

    uint64_t seen = 0;
    constexpr int kMaxSpin = 200000;
    for (;;) {
        int spins = 0;
        uint64_t cur = eng->job_seq.v.load(std::memory_order_acquire);
        while (cur == seen) {
            if (++spins < kMaxSpin) {
                _mm_pause();
            } else {
                uint32_t fw = eng->futex_word.v.load(std::memory_order_acquire);
                eng->sleeping_workers.v.fetch_add(1, std::memory_order_acq_rel);
                if (eng->job_seq.v.load(std::memory_order_acquire) == seen) {
                    futex_wait_u32(&eng->futex_word.v, fw);
                }
                eng->sleeping_workers.v.fetch_sub(1, std::memory_order_acq_rel);
                spins = 0;
            }
            cur = eng->job_seq.v.load(std::memory_order_acquire);
        }
        seen = cur;
        uint32_t kind = eng->job_kind.v.load(std::memory_order_acquire);
        if (kind == ZEN4_JOB_STOP) break;
        execute_node_worker(eng, node, lane, cur, kind);
    }
    return nullptr;
}

static void build_static_partitions(
    ds41_zen4_engine_s* eng,
    const ds41_zen4_group_t* groups,
    uint32_t n_groups
) {
    const uint32_t lanes = static_cast<uint32_t>(eng->lanes_per_node);
    // Weight-balanced 4-row-aligned Phase A partitioning across lanes (stack-allocated, 0 heap alloc!)
    uint64_t g_cost[kMaxGroups];
    uint64_t total_w = 0;
    for (uint32_t g = 0; g < n_groups; ++g) {
        // Empirical ds41_hybrid cost model: 1.0 base weight-bandwidth + 0.18 * (m - 1) compute
        uint64_t c = 100 + 18 * static_cast<uint64_t>(groups[g].m > 0 ? groups[g].m - 1 : 0);
        g_cost[g] = c;
        total_w += c;
    }

    for (int n = 0; n < eng->num_nodes; ++n) {
        const uint32_t i_n = eng->node_ctx[n].inter_per_node;
        const uint32_t total_gu = n_groups * i_n;
        eng->phase_a_lane_q[n][0] = 0;
        if (total_gu == 0 || total_w == 0) {
            for (uint32_t l = 1; l <= lanes; ++l) eng->phase_a_lane_q[n][l] = 0;
        } else {
            const uint64_t total_cost = total_w * static_cast<uint64_t>(i_n);
            uint32_t cur_g = 0, cur_r = 0, prev_q = 0;
            uint64_t acc_cost = 0;
            for (uint32_t l = 1; l < lanes; ++l) {
                uint64_t target = (static_cast<uint64_t>(l) * total_cost + lanes / 2) / lanes;
                while (cur_g < n_groups) {
                    uint64_t w = g_cost[cur_g];
                    uint32_t rem_r = i_n - cur_r;
                    uint64_t rem_c = static_cast<uint64_t>(rem_r) * w;
                    if (acc_cost + rem_c <= target) {
                        acc_cost += rem_c;
                        ++cur_g;
                        cur_r = 0;
                    } else {
                        uint64_t need = (target > acc_cost ? (target - acc_cost + w / 2) / w : 0);
                        cur_r = std::min<uint32_t>(i_n, cur_r + static_cast<uint32_t>(need));
                        acc_cost += need * w;
                        break;
                    }
                }
                uint32_t raw_q = std::min<uint32_t>(cur_g * i_n + cur_r, total_gu);
                uint32_t aligned = ((raw_q + 2u) & ~3u);
                aligned = std::clamp(aligned, prev_q, total_gu);
                eng->phase_a_lane_q[n][l] = aligned;
                prev_q = aligned;
            }
            eng->phase_a_lane_q[n][lanes] = total_gu;
        }

        const uint32_t h_n = eng->node_ctx[n].hidden_per_node;
        eng->phase_b_lane_r[n][0] = 0;
        uint32_t prev_r = 0;
        for (uint32_t l = 1; l < lanes; ++l) {
            uint32_t raw_r = (l * h_n + lanes / 2) / lanes;
            uint32_t aligned = ((raw_r + 2u) & ~3u);
            aligned = std::clamp(aligned, prev_r, h_n);
            eng->phase_b_lane_r[n][l] = aligned;
            prev_r = aligned;
        }
        eng->phase_b_lane_r[n][lanes] = h_n;
    }
}

static void dispatch_and_wait_all(ds41_zen4_engine_s* eng, uint32_t kind) {
    const uint64_t next_seq = eng->job_seq.v.load(std::memory_order_relaxed) + 1ULL;
    eng->job_kind.v.store(kind, std::memory_order_release);
    eng->job_seq.v.store(next_seq, std::memory_order_release);
    if (eng->sleeping_workers.v.load(std::memory_order_acquire) > 0u) {
        eng->futex_word.v.fetch_add(1u, std::memory_order_acq_rel);
        futex_wake_all_u32(&eng->futex_word.v);
    }

    for (int n = 0; n < eng->num_nodes; ++n) {
        while (eng->node_done_seq[n].v.load(std::memory_order_acquire) < next_seq) {
            _mm_pause();
        }
    }
}

} // namespace

// ============================================================================
// Public C ABI Implementations
// ============================================================================
extern "C" {

int32_t ds41_zen4_verify_4096_0ulp(void) {
    init_ds41_tables();
    __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    __m512i mask1e = _mm512_set1_epi8(0x1E);

    uint8_t packed16[16];
    for (int i = 0; i < 8; ++i) {
        packed16[i] = static_cast<uint8_t>((2 * i) | ((2 * i + 1) << 4));
        packed16[8 + i] = packed16[i];
    }

    int32_t mismatches = 0;
    for (int s = 0; s < 256; ++s) {
        __m512bh v = unpack_mxfp4_32_lut(packed16, static_cast<uint8_t>(s), shift64, sel64, mask1e);
        alignas(64) uint16_t got[32];
        _mm512_store_si512(reinterpret_cast<__m512i*>(got), reinterpret_cast<__m512i>(v));
        for (int q = 0; q < 16; ++q) {
            if (got[q] != g_lut.tbl[s][q]) ++mismatches;
            if (got[16 + q] != g_lut.tbl[s][q]) ++mismatches;
        }
    }
    return mismatches;
}

ds41_zen4_pipeline_sync_t* ds41_zen4_pipeline_sync_create(void) {
    init_ds41_tables();
    auto* s = new (std::nothrow) ds41_zen4_pipeline_sync_t();
    if (!s) return nullptr;
    s->barrier_free = 1;
    return s;
}

void ds41_zen4_pipeline_sync_reset(ds41_zen4_pipeline_sync_t* sync, uint32_t num_groups, uint64_t /*seq*/) {
    if (!sync) return;
    // Per-node exp_node_rows_done[g][node] is self-cleared locally on its owning node when rows_done == i_n,
    // cutting cross-socket MESI RFOs on the dispatch thread by 9x (only exp_nodes_ready[0..ng-1] needs clearing).
    const uint32_t ng = std::min<uint32_t>(num_groups, kMaxGroups);
    for (uint32_t g = 0; g < ng; ++g) {
        sync->exp_nodes_ready[g].v.store(0u, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_release);
}

void ds41_zen4_pipeline_sync_destroy(ds41_zen4_pipeline_sync_t* sync) {
    delete sync;
}

void ds41_zen4_worker_moe_s2b(
    const ds41_zen4_ext_worker_ctx_t* ctx,
    ds41_zen4_pipeline_sync_t* sync,
    uint64_t seq,
    uint32_t node,
    uint32_t lane,
    uint32_t lanes_per_node,
    uint32_t gu_q0,
    uint32_t gu_q1,
    uint32_t dn_r0,
    uint32_t dn_r1
) {
    (void)lane;
    init_ds41_tables();

    const uint32_t i_n = ctx->inter_per_node;
    const uint32_t n_groups = ctx->num_groups;
    const uint32_t num_nodes = ctx->num_nodes;
    const bool use_barrier_free = (sync->barrier_free != 0);

    // ---- Phase A: Gate/Up + GatedAct with per-expert pipelined completion signaling ----
    uint32_t q = gu_q0;
    while (q < gu_q1) {
        const uint32_t g = q / i_n;
        const uint32_t r0 = q % i_n;
        const uint32_t r1 = std::min<uint32_t>(i_n, r0 + (gu_q1 - q));
        if (ctx->scale_2b) {
            dispatch_gu_range<true>(ctx, ctx->gu_base_ptrs[g], ctx->groups[g], r0, r1);
        } else {
            dispatch_gu_range<false>(ctx, ctx->gu_base_ptrs[g], ctx->groups[g], r0, r1);
        }
        const uint32_t rows_done = r1 - r0;
        if (use_barrier_free) {
            if (r0 == 0u && r1 == i_n) {
                // M6 FAST_SYNC: single lane owns all i_n rows of expert g on this node -> zero exp_node_rows_done atomic RMW!
                sync->exp_nodes_ready[g].v.fetch_add(1u, std::memory_order_release);
            } else if (sync->exp_node_rows_done[g][node].v.fetch_add(rows_done, std::memory_order_acq_rel) + rows_done == i_n) {
                sync->exp_node_rows_done[g][node].v.store(0u, std::memory_order_relaxed);
                sync->exp_nodes_ready[g].v.fetch_add(1u, std::memory_order_release);
            }
        }
        q += rows_done;
    }

    if (!use_barrier_free) {
        // Control baseline mode: 2-level layer-wide Phase A barrier across all 8 NUMA nodes
        if (sync->node_phase_a_done[node].v.fetch_add(1u, std::memory_order_acq_rel) + 1u == lanes_per_node) {
            sync->node_phase_a_done[node].v.store(0u, std::memory_order_relaxed);
            sync->node_phase_a_seq[node].v.store(seq, std::memory_order_release);
            for (uint32_t other = 0; other < num_nodes; ++other) {
                if (other != node) {
                    while (sync->node_phase_a_seq[other].v.load(std::memory_order_acquire) < seq) {
                        _mm_pause();
                    }
                }
            }
            sync->node_phase_a_all[node].v.store(seq, std::memory_order_release);
        } else {
            while (sync->node_phase_a_all[node].v.load(std::memory_order_acquire) < seq) {
                _mm_pause();
            }
        }
    }

    // ---- Phase B: Down projection (E-outer pipelining into core-private L1D stack <= 24 KiB!) ----
    const uint32_t width = dn_r1 - dn_r0;
    if (width == 0) return;

    const uint32_t h = ctx->hidden;
    const uint32_t out_col = ctx->hidden_col_off + dn_r0;
    const uint32_t n_tok = ctx->num_tokens;
    constexpr uint32_t kL1MaxTok = 256;
    constexpr uint32_t kL1BufElems = 6144; // Fixed 24 KiB L1D stack buffer (covers T<=128 at width<=48!)

    if (n_tok <= kL1MaxTok && static_cast<size_t>(n_tok) * static_cast<size_t>(width) <= kL1BufElems) {
        alignas(64) float local_buf[kL1BufElems];
        if (ctx->out_bf16 != nullptr) {
            const __m512 z0 = _mm512_setzero_ps();
            for (uint32_t t = 0; t < n_tok; ++t) {
                if (tok_is_active(ctx->active_tok_mask, t)) {
                    float* zp = local_buf + static_cast<size_t>(t) * width;
                    uint32_t j = 0;
                    for (; j + 16u <= width; j += 16u) {
                        _mm512_storeu_ps(zp + j, z0);
                    }
                    for (; j < width; ++j) zp[j] = 0.0f;
                } else if (!ctx->skip_inactive_zero) {
                    std::memset(ctx->out_bf16 + static_cast<size_t>(t) * h + out_col, 0, width * sizeof(uint16_t));
                }
            }
        } else if (ctx->out_f32 != nullptr) {
            for (uint32_t t = 0; t < n_tok; ++t) {
                if (tok_is_active(ctx->active_tok_mask, t)) {
                    std::memcpy(
                        local_buf + static_cast<size_t>(t) * width,
                        ctx->out_f32 + static_cast<size_t>(t) * h + out_col,
                        width * sizeof(float)
                    );
                }
            }
        }

        for (uint32_t g = 0; g < n_groups; ++g) {
            if (use_barrier_free) {
                while (sync->exp_nodes_ready[g].v.load(std::memory_order_acquire) < num_nodes) {
                    _mm_pause();
                }
            }
            if (ctx->scale_2b) {
                dispatch_dn_range<true>(ctx, ctx->dn_base_ptrs[g], ctx->groups[g], dn_r0, dn_r1, local_buf, width, 0);
            } else {
                dispatch_dn_range<false>(ctx, ctx->dn_base_ptrs[g], ctx->groups[g], dn_r0, dn_r1, local_buf, width, 0);
            }
        }

        if (ctx->out_bf16 != nullptr) {
            for (uint32_t t = 0; t < n_tok; ++t) {
                if (tok_is_active(ctx->active_tok_mask, t)) {
                    pack_f32_to_bf16_avx512(
                        local_buf + static_cast<size_t>(t) * width,
                        ctx->out_bf16 + static_cast<size_t>(t) * h + out_col,
                        width
                    );
                }
            }
        }
        if (ctx->out_f32 != nullptr) {
            for (uint32_t t = 0; t < n_tok; ++t) {
                if (tok_is_active(ctx->active_tok_mask, t)) {
                    std::memcpy(
                        ctx->out_f32 + static_cast<size_t>(t) * h + out_col,
                        local_buf + static_cast<size_t>(t) * width,
                        width * sizeof(float)
                    );
                }
            }
        }
    } else {
        // Fallback path for large token counts / wide slices
        if (ctx->out_f32 != nullptr) {
            if (ctx->out_bf16 != nullptr) {
                for (uint32_t t = 0; t < n_tok; ++t) {
                    if (tok_is_active(ctx->active_tok_mask, t)) {
                        std::memset(ctx->out_f32 + static_cast<size_t>(t) * h + out_col, 0, width * sizeof(float));
                    } else if (!ctx->skip_inactive_zero) {
                        std::memset(ctx->out_bf16 + static_cast<size_t>(t) * h + out_col, 0, width * sizeof(uint16_t));
                    }
                }
            }
            for (uint32_t g = 0; g < n_groups; ++g) {
                if (use_barrier_free) {
                    while (sync->exp_nodes_ready[g].v.load(std::memory_order_acquire) < num_nodes) {
                        _mm_pause();
                    }
                }
                if (ctx->scale_2b) {
                    dispatch_dn_range<true>(ctx, ctx->dn_base_ptrs[g], ctx->groups[g], dn_r0, dn_r1, ctx->out_f32, h, out_col);
                } else {
                    dispatch_dn_range<false>(ctx, ctx->dn_base_ptrs[g], ctx->groups[g], dn_r0, dn_r1, ctx->out_f32, h, out_col);
                }
            }
            if (ctx->out_bf16 != nullptr) {
                for (uint32_t t = 0; t < n_tok; ++t) {
                    if (tok_is_active(ctx->active_tok_mask, t)) {
                        pack_f32_to_bf16_avx512(
                            ctx->out_f32 + static_cast<size_t>(t) * h + out_col,
                            ctx->out_bf16 + static_cast<size_t>(t) * h + out_col,
                            width
                        );
                    }
                }
            }
        }
    }
}

ds41_status_t ds41_zen4_engine_create(
    const char* s2b_manifest_json_path,
    int32_t lanes_per_node,
    int32_t preload_layer_count,
    ds41_zen4_engine_t** out_eng
) {
    if (!out_eng || !s2b_manifest_json_path) return DS41_ERR_INVALID_ARG;
    init_ds41_tables();
    if (lanes_per_node <= 0 || lanes_per_node > kMaxLanes) {
        lanes_per_node = DS41_ZEN4_DEFAULT_LANES;
    }

    auto shard_paths = parse_s2b_manifest_files(s2b_manifest_json_path);
    if (static_cast<int>(shard_paths.size()) != kNumNodes) {
        return DS41_ERR_IO;
    }

    auto* eng = new (std::nothrow) ds41_zen4_engine_t();
    if (!eng) return DS41_ERR_OOM;
    eng->num_nodes = kNumNodes;
    eng->lanes_per_node = lanes_per_node;
    eng->sync.barrier_free = 1;

    for (int n = 0; n < kNumNodes; ++n) {
        if (!eng->shards[n].open_ro(shard_paths[n], n)) {
            ds41_zen4_engine_destroy(eng);
            return DS41_ERR_IO;
        }
    }

    const XfwHeader& h0 = eng->shards[0].hdr;
    const XfwHeaderV2Ext& e0 = eng->shards[0].ext;
    eng->hidden = h0.hidden;
    eng->inter = h0.inter;
    eng->act_kind = h0.act_kind;
    eng->act_limit = h0.act_limit;
    eng->act_up_cap = e0.act_up_cap;
    eng->scale_2b = (e0.layer_formats[0] == 4u) ? 1u : 0u;

    // Allocate shared mid_bf16 [kMaxGroups * 8, inter] in interleaved THP RAM (NOT mlocked!)
    eng->mid_bf16_bytes = (static_cast<size_t>(kMaxGroups) * 8u * eng->inter * sizeof(uint16_t) + 4095ULL) & ~4095ULL;
    void* mp = ::mmap(nullptr, eng->mid_bf16_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp == MAP_FAILED) {
        ds41_zen4_engine_destroy(eng);
        return DS41_ERR_OOM;
    }
    unsigned long all_mask = (1UL << kNumNodes) - 1UL;
    ::mbind(mp, eng->mid_bf16_bytes, MPOL_INTERLEAVE, &all_mask, 64, 0);
    ::madvise(mp, eng->mid_bf16_bytes, MADV_HUGEPAGE);
    eng->mid_bf16 = static_cast<uint16_t*>(mp);

    const int32_t to_load = std::clamp<int32_t>(preload_layer_count, 0, static_cast<int32_t>(h0.num_layers));
    for (int32_t l = 0; l < to_load; ++l) {
        if (ds41_zen4_ensure_layer_resident(eng, l) != DS41_OK) {
            ds41_zen4_engine_destroy(eng);
            return DS41_ERR_IO;
        }
    }

    // Spawn all 8 * lanes_per_node pinned persistent workers (every lane pinned on its NUMA core)
    const int total_workers = kNumNodes * lanes_per_node;
    eng->threads.resize(total_workers);
    eng->spawn_args.resize(total_workers);
    int idx = 0;
    for (int n = 0; n < kNumNodes; ++n) {
        for (int l = 0; l < lanes_per_node; ++l) {
            eng->spawn_args[idx] = {eng, n, l};
            if (::pthread_create(&eng->threads[idx], nullptr, zen4_worker_thread_fn, &eng->spawn_args[idx]) != 0) {
                ds41_zen4_engine_destroy(eng);
                return DS41_ERR_OOM;
            }
            ++idx;
        }
    }
    while (eng->ready_threads.load(std::memory_order_acquire) < total_workers) {
        _mm_pause();
    }

    *out_eng = eng;
    return DS41_OK;
}

ds41_status_t ds41_zen4_ensure_layer_resident(ds41_zen4_engine_t* eng, int32_t layer_id) {
    if (!eng) return DS41_ERR_INVALID_ARG;
    bool newly_loaded = false;
    for (int n = 0; n < eng->num_nodes; ++n) {
        if (layer_id < 0 || layer_id >= static_cast<int32_t>(eng->shards[n].layer_ram.size())) {
            return DS41_ERR_INVALID_ARG;
        }
        if (eng->shards[n].layer_ram[layer_id] == nullptr) newly_loaded = true;
        if (!eng->shards[n].ensure_layer(layer_id)) return DS41_ERR_IO;
    }
    if (newly_loaded) eng->layers_resident += 1;
    return DS41_OK;
}

void ds41_zen4_set_barrier_free(ds41_zen4_engine_t* eng, int32_t enable) {
    if (!eng) return;
    eng->sync.barrier_free = enable ? 1 : 0;
}

ds41_status_t ds41_zen4_forward_layer(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* x_bf16,
    int32_t num_tokens,
    const ds41_zen4_group_t* groups,
    int32_t num_groups,
    float* out_f32,
    uint16_t* out_bf16
) {
    if (!eng || !x_bf16 || !groups || num_tokens <= 0 || num_groups <= 0 || num_groups > kMaxGroups) {
        return DS41_ERR_INVALID_ARG;
    }
    if (ds41_zen4_ensure_layer_resident(eng, layer_id) != DS41_OK) return DS41_ERR_IO;

    // Abort any background L3 prestash immediately
    eng->abort_prestash.store(true, std::memory_order_release);

    uint64_t tok_mask[4] = {0, 0, 0, 0};
    uint64_t routes = 0;
    size_t max_rows = 0;
    for (int32_t g = 0; g < num_groups; ++g) {
        routes += groups[g].m;
        size_t end_row = static_cast<size_t>(groups[g].row_base) + groups[g].m;
        if (end_row > max_rows) max_rows = end_row;
        for (uint8_t t = 0; t < groups[g].m; ++t) {
            uint8_t tid = groups[g].tokens[t];
            tok_mask[tid >> 6] |= (1ULL << (tid & 63u));
        }
    }

    // Lazily grow interleaved THP mid_bf16 for bulk prefill batches (MT up to 64/expert)
    size_t need_mid_bytes = (max_rows * eng->inter * sizeof(uint16_t) + 4095ULL) & ~4095ULL;
    if (need_mid_bytes > eng->mid_bf16_bytes) {
        void* mp = ::mmap(nullptr, need_mid_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED) return DS41_ERR_OOM;
        unsigned long all_mask = (1UL << kNumNodes) - 1UL;
        ::mbind(mp, need_mid_bytes, MPOL_INTERLEAVE, &all_mask, 64, 0);
        ::madvise(mp, need_mid_bytes, MADV_HUGEPAGE);
        if (eng->mid_bf16) ::munmap(eng->mid_bf16, eng->mid_bf16_bytes);
        eng->mid_bf16 = static_cast<uint16_t*>(mp);
        eng->mid_bf16_bytes = need_mid_bytes;
    }

    const uint64_t next_seq = eng->job_seq.v.load(std::memory_order_relaxed) + 1ULL;
    ds41_zen4_pipeline_sync_reset(&eng->sync, static_cast<uint32_t>(num_groups), next_seq);

    for (int n = 0; n < eng->num_nodes; ++n) {
        auto& c = eng->node_ctx[n];
        const Zen4NodeShard& sh = eng->shards[n];
        for (int32_t g = 0; g < num_groups; ++g) {
            c.gu_base_ptrs[g] = sh.gu_ptr(layer_id, groups[g].expert_id);
            c.dn_base_ptrs[g] = sh.dn_ptr(layer_id, groups[g].expert_id);
        }
        c.esc_static = sh.esc_buf;
        c.esc_static_len = sh.esc_len;
        c.esc_dyn = nullptr;
        c.esc_dyn_len = 0;
        c.x_bf16 = x_bf16;
        c.mid_bf16 = eng->mid_bf16;
        c.out_f32 = out_f32;
        c.out_bf16 = out_bf16;
        c.groups = groups;
        c.num_groups = static_cast<uint32_t>(num_groups);
        c.num_tokens = static_cast<uint32_t>(num_tokens);
        c.hidden = eng->hidden;
        c.inter = eng->inter;
        c.inter_col_off = sh.ext.inter_col_offset;
        c.inter_per_node = sh.ext.inter_per_node;
        c.hidden_col_off = sh.ext.hidden_col_offset;
        c.hidden_per_node = sh.ext.hidden_per_node;
        c.act_kind = eng->act_kind;
        c.act_limit = eng->act_limit;
        c.act_up_cap = eng->act_up_cap;
        c.scale_2b = (sh.ext.layer_formats[layer_id] == 4u) ? 1u : 0u;
        c.num_nodes = static_cast<uint32_t>(eng->num_nodes);
        c.skip_inactive_zero = 0;
        for (int w = 0; w < 4; ++w) c.active_tok_mask[w] = tok_mask[w];
    }

    build_static_partitions(eng, groups, static_cast<uint32_t>(num_groups));

    auto t0 = std::chrono::steady_clock::now();
    dispatch_and_wait_all(eng, ZEN4_JOB_MOE_FORWARD);
    auto t1 = std::chrono::steady_clock::now();

    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    eng->last_call_us = us;
    eng->total_call_us += us;
    eng->total_calls += 1;
    eng->total_routes += routes;
    return DS41_OK;
}

// Scalar reference (same BF16 dot-product reduction order per 32-element block -> exact 0-ULP check!)
ds41_status_t ds41_zen4_forward_layer_ref(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* x_bf16,
    int32_t num_tokens,
    const ds41_zen4_group_t* groups,
    int32_t num_groups,
    float* out_f32,
    uint16_t* out_bf16
) {
    if (!eng || !x_bf16 || !groups || num_tokens <= 0 || num_groups <= 0) return DS41_ERR_INVALID_ARG;
    if (ds41_zen4_ensure_layer_resident(eng, layer_id) != DS41_OK) return DS41_ERR_IO;
    init_ds41_tables();

    const uint32_t H = eng->hidden;
    const uint32_t I = eng->inter;
    const size_t n_blk_h = H / 32;
    const size_t n_blk_i = I / 32;
    const bool s2b = (eng->shards[0].ext.layer_formats[layer_id] == 4u);
    const size_t s2b_vec_h = s2b ? s2b_scale_vec_bytes(n_blk_h) : n_blk_h;
    const size_t gu_hdr_b = s2b ? s2b_gu_scale_header_bytes(H) : (2 * n_blk_h);
    const size_t gu_row_b = gu_hdr_b + H;
    const size_t dn_hdr_b = s2b ? s2b_dn_scale_header_bytes(I) : n_blk_i;
    const size_t dn_row_b = dn_hdr_b + (I / 2);

    size_t max_rows = 0;
    for (int32_t g = 0; g < num_groups; ++g) {
        max_rows = std::max<size_t>(max_rows, static_cast<size_t>(groups[g].row_base) + groups[g].m);
    }
    std::vector<uint16_t> mid(max_rows * I, 0);
    std::vector<float> acc_out(static_cast<size_t>(num_tokens) * H, 0.0f);
    if (out_f32 && !out_bf16) {
        std::memcpy(acc_out.data(), out_f32, acc_out.size() * sizeof(float));
    }

    // Scalar exact AVX512-BF16 VDPBF16PS reference (exact single-rounded 3-term FMA per pair)
    auto dot_mxfp4_bf16_exact_dpbf16 = [](const uint16_t* x_row, const uint8_t* w_packed, const uint8_t* scales, size_t n_blocks, size_t w_step) -> float {
        float lane[16] = {};
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* p16 = w_packed + b * w_step;
            uint8_t sc = scales[b];
            for (int pair = 0; pair < 16; ++pair) {
                uint8_t byte_val = p16[pair];
                uint8_t q0 = byte_val & 0x0Fu;
                uint8_t q1 = byte_val >> 4;
                double w0 = static_cast<double>(bf16_to_f32(g_lut.tbl[sc][q0]));
                double w1 = static_cast<double>(bf16_to_f32(g_lut.tbl[sc][q1]));
                double x0 = static_cast<double>(bf16_to_f32(x_row[b * 32 + 2 * pair]));
                double x1 = static_cast<double>(bf16_to_f32(x_row[b * 32 + 2 * pair + 1]));
                lane[pair] = static_cast<float>(static_cast<double>(lane[pair]) + (w0 * x0 + w1 * x1));
            }
        }
        // Exact tree reduction matching hsum4_zmm: (c[0]+c[2]) + (c[1]+c[3])
        float b8[8];
        for (int i = 0; i < 8; ++i) b8[i] = lane[i] + lane[i + 8];
        float c4[4];
        for (int i = 0; i < 4; ++i) c4[i] = b8[i] + b8[i + 4];
        return (c4[0] + c4[2]) + (c4[1] + c4[3]);
    };

    // Phase A across all 8 NUMA shards
    for (int n = 0; n < eng->num_nodes; ++n) {
        const Zen4NodeShard& sh = eng->shards[n];
        alignas(64) uint8_t sg[kMaxScaleBlocks];
        alignas(64) uint8_t su[kMaxScaleBlocks];
        for (int32_t g = 0; g < num_groups; ++g) {
            const auto& grp = groups[g];
            const uint8_t* ep = sh.gu_ptr(layer_id, grp.expert_id);
            for (uint32_t r = 0; r < sh.ext.inter_per_node; ++r) {
                const uint8_t* rp = ep + static_cast<size_t>(r) * gu_row_b;
                const uint8_t* p_sg = rp;
                const uint8_t* p_su = rp + n_blk_h;
                if (s2b) {
                    decode_s2b_vec_avx512(rp, n_blk_h, sh.esc_buf, sh.esc_len, nullptr, 0, sg);
                    decode_s2b_vec_avx512(rp + s2b_vec_h, n_blk_h, sh.esc_buf, sh.esc_len, nullptr, 0, su);
                    p_sg = sg;
                    p_su = su;
                }
                const uint8_t* wp = rp + gu_hdr_b;
                for (uint8_t t = 0; t < grp.m; ++t) {
                    const uint16_t* xr = x_bf16 + static_cast<size_t>(grp.tokens[t]) * H;
                    float gv = dot_mxfp4_bf16_exact_dpbf16(xr, wp, p_sg, n_blk_h, 32);
                    float uv = dot_mxfp4_bf16_exact_dpbf16(xr, wp + 16, p_su, n_blk_h, 32);
                    __m128 g4 = _mm_set1_ps(gv);
                    __m128 u4 = _mm_set1_ps(uv);
                    __m128 out4 = apply_gated_act4(eng->act_kind, eng->act_limit, eng->act_up_cap, g4, u4);
                    float ov = _mm_cvtss_f32(out4);
                    mid[static_cast<size_t>(grp.row_base + t) * I + sh.ext.inter_col_offset + r] = f32_to_bf16_rne(ov);
                }
            }
        }
    }

    // Phase B across all 8 NUMA shards
    for (int n = 0; n < eng->num_nodes; ++n) {
        const Zen4NodeShard& sh = eng->shards[n];
        alignas(64) uint8_t sd[kMaxScaleBlocks];
        for (int32_t g = 0; g < num_groups; ++g) {
            const auto& grp = groups[g];
            const uint8_t* dp = sh.dn_ptr(layer_id, grp.expert_id);
            for (uint32_t r = 0; r < sh.ext.hidden_per_node; ++r) {
                const uint8_t* rp = dp + static_cast<size_t>(r) * dn_row_b;
                const uint8_t* p_sd = rp;
                if (s2b) {
                    decode_s2b_vec_avx512(rp, n_blk_i, sh.esc_buf, sh.esc_len, nullptr, 0, sd);
                    p_sd = sd;
                }
                const uint8_t* wp = rp + dn_hdr_b;
                for (uint8_t t = 0; t < grp.m; ++t) {
                    const uint16_t* mr = mid.data() + static_cast<size_t>(grp.row_base + t) * I;
                    float dv = dot_mxfp4_bf16_exact_dpbf16(mr, wp, p_sd, n_blk_i, 16);
                    acc_out[static_cast<size_t>(grp.tokens[t]) * H + sh.ext.hidden_col_offset + r] =
                        std::fmaf(dv, grp.weights[t], acc_out[static_cast<size_t>(grp.tokens[t]) * H + sh.ext.hidden_col_offset + r]);
                }
            }
        }
    }

    if (out_f32) std::memcpy(out_f32, acc_out.data(), acc_out.size() * sizeof(float));
    if (out_bf16) pack_f32_to_bf16_avx512(acc_out.data(), out_bf16, acc_out.size());
    return DS41_OK;
}

ds41_status_t ds41_zen4_prestash_l3(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* expert_ids,
    int32_t num_experts
) {
    if (!eng || !expert_ids || num_experts <= 0) return DS41_ERR_INVALID_ARG;
    if (ds41_zen4_ensure_layer_resident(eng, layer_id) != DS41_OK) return DS41_ERR_IO;
    eng->abort_prestash.store(false, std::memory_order_release);
    eng->prestash_layer = layer_id;
    eng->prestash_count = static_cast<uint32_t>(std::min<int32_t>(num_experts, 32));
    for (uint32_t i = 0; i < eng->prestash_count; ++i) {
        eng->prestash_eids[i] = expert_ids[i];
    }
    dispatch_and_wait_all(eng, ZEN4_JOB_PRESTASH_L3);
    eng->total_prestash_calls += 1;
    if (eng->abort_prestash.load(std::memory_order_relaxed)) {
        eng->total_prestash_aborts += 1;
    }
    return DS41_OK;
}

void ds41_zen4_abort_prestash(ds41_zen4_engine_t* eng) {
    if (!eng) return;
    eng->abort_prestash.store(true, std::memory_order_release);
}

ds41_status_t ds41_zen4_get_stats(const ds41_zen4_engine_t* eng, ds41_zen4_stats_t* out_stats) {
    if (!eng || !out_stats) return DS41_ERR_INVALID_ARG;
    out_stats->num_nodes = eng->num_nodes;
    out_stats->active_lanes = eng->lanes_per_node;
    out_stats->layers_resident = eng->layers_resident;
    out_stats->total_calls = eng->total_calls;
    out_stats->total_routes = eng->total_routes;
    out_stats->total_prestash_calls = eng->total_prestash_calls;
    out_stats->total_prestash_aborts = eng->total_prestash_aborts;
    out_stats->last_call_us = eng->last_call_us;
    out_stats->avg_us_per_route = (eng->total_routes > 0)
        ? (eng->total_call_us / static_cast<double>(eng->total_routes))
        : 0.0;
    return DS41_OK;
}

void ds41_zen4_engine_destroy(ds41_zen4_engine_t* eng) {
    if (!eng) return;
    if (!eng->threads.empty()) {
        const uint64_t next_seq = eng->job_seq.v.load(std::memory_order_relaxed) + 1ULL;
        eng->job_kind.v.store(ZEN4_JOB_STOP, std::memory_order_release);
        eng->job_seq.v.store(next_seq, std::memory_order_release);
        eng->futex_word.v.fetch_add(1u, std::memory_order_acq_rel);
        futex_wake_all_u32(&eng->futex_word.v);
        for (pthread_t t : eng->threads) {
            if (t) ::pthread_join(t, nullptr);
        }
        eng->threads.clear();
    }
    if (eng->mid_bf16) {
        ::munmap(eng->mid_bf16, eng->mid_bf16_bytes);
        eng->mid_bf16 = nullptr;
    }
    for (int n = 0; n < kNumNodes; ++n) {
        eng->shards[n].close_ro();
    }
    delete eng;
}

} // extern "C"

// ============================================================================
// M6: C++ AVX-512 BulkMoeForward Pre-Unpacked L1D Fused Microkernels (0-ULP!)
//   - Eliminates redundant per-MT MXFP4 LUT unpacking in bulk prefill (M_e = 5..128)
//   - Phase A: L1D-hot 20 KiB pre-unpacked Gate+Up BF16 row x MT=8 pure VDPBF16PS
//   - Phase B: L1D-hot 18 KiB 4-row pre-unpacked Down BF16 x MT=4 pure VDPBF16PS (2.0 FMA/load!)
//     + optional 8-NUMA staggered expert iteration (DS41_ZEN4_BULK_CPP=2)
// ============================================================================
namespace {

template <int MT>
__attribute__((noinline)) static void bulk_gu_preunpacked_1row_mt(
    const uint16_t* __restrict__ wg_u16,
    const uint16_t* __restrict__ wu_u16,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ toks,
    uint32_t hidden,
    uint32_t n_blocks,
    uint16_t* __restrict__ tile_out,
    uint32_t tile_w,
    uint32_t col_rel,
    uint32_t act_kind,
    float act_limit,
    float act_up_cap
) {
    const uint16_t* xs[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        xs[t] = x_bf16 + static_cast<size_t>(toks[t]) * hidden;
    }
    __m512 ag[MT];
    __m512 au[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        ag[t] = _mm512_setzero_ps();
        au[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        const __m512bh wg = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wg_u16 + c));
        const __m512bh wu = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wu_u16 + c));
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            const __m512bh xb = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(xs[t] + c));
            ag[t] = _mm512_dpbf16_ps(ag[t], wg, xb);
            au[t] = _mm512_dpbf16_ps(au[t], wu, xb);
        }
    }
    alignas(16) float g_tmp[8];
    alignas(16) float u_tmp[8];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        alignas(16) float v4[4];
        _mm_store_ps(v4, hsum4_zmm(ag[t], au[t], _mm512_setzero_ps(), _mm512_setzero_ps()));
        g_tmp[t] = v4[0];
        u_tmp[t] = v4[1];
    }
    int t = 0;
    for (; t + 4 <= MT; t += 4) {
        __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, _mm_load_ps(g_tmp + t), _mm_load_ps(u_tmp + t));
        __m128bh bh = _mm_cvtneps_pbh(out);
        alignas(16) uint16_t tmp[8];
        std::memcpy(tmp, &bh, sizeof(tmp));
        for (int j = 0; j < 4; ++j) tile_out[static_cast<size_t>(t + j) * tile_w + col_rel] = tmp[j];
    }
    for (; t < MT; ++t) {
        __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, _mm_set1_ps(g_tmp[t]), _mm_set1_ps(u_tmp[t]));
        __m128bh bh = _mm_cvtneps_pbh(out);
        __m128i bi;
        std::memcpy(&bi, &bh, sizeof(bi));
        tile_out[static_cast<size_t>(t) * tile_w + col_rel] = static_cast<uint16_t>(_mm_cvtsi128_si32(bi) & 0xFFFFu);
    }
}

template <int MT>
__attribute__((noinline)) static void bulk_gu_onthefly_2rows_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ sg0,
    const uint8_t* __restrict__ su0,
    const uint8_t* __restrict__ sg1,
    const uint8_t* __restrict__ su1,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ toks,
    uint32_t hidden,
    uint32_t n_blocks,
    uint16_t* __restrict__ tile_out,
    uint32_t tile_w,
    uint32_t col_rel,
    uint32_t act_kind,
    float act_limit,
    float act_up_cap
) {
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);
    const uint16_t* xs[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) xs[t] = x_bf16 + static_cast<size_t>(toks[t]) * hidden;

    __m512 ag0[MT], au0[MT], ag1[MT], au1[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        ag0[t] = _mm512_setzero_ps();
        au0[t] = _mm512_setzero_ps();
        ag1[t] = _mm512_setzero_ps();
        au1[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        __m512bh xb[MT];
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) xb[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(xs[t] + c));
        const __m512bh wg0 = unpack_mxfp4_32_lut(w0 + c, sg0[b], shift64, sel64, mask1e);
        const __m512bh wu0 = unpack_mxfp4_32_lut(w0 + c + 16, su0[b], shift64, sel64, mask1e);
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) {
            ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, xb[t]);
            au0[t] = _mm512_dpbf16_ps(au0[t], wu0, xb[t]);
        }
        const __m512bh wg1 = unpack_mxfp4_32_lut(w1 + c, sg1[b], shift64, sel64, mask1e);
        const __m512bh wu1 = unpack_mxfp4_32_lut(w1 + c + 16, su1[b], shift64, sel64, mask1e);
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) {
            ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, xb[t]);
            au1[t] = _mm512_dpbf16_ps(au1[t], wu1, xb[t]);
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        __m128 gu = hsum4_zmm(ag0[t], ag1[t], au0[t], au1[t]);
        __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, gu, _mm_movehl_ps(gu, gu));
        __m128bh bh = _mm_cvtneps_pbh(out);
        __m128i bi;
        std::memcpy(&bi, &bh, sizeof(bi));
        uint32_t packed = static_cast<uint32_t>(_mm_cvtsi128_si32(bi));
        std::memcpy(tile_out + static_cast<size_t>(t) * tile_w + col_rel, &packed, sizeof(packed));
    }
}

template <int MT>
__attribute__((noinline)) static void bulk_gu_onthefly_1row_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ sg0,
    const uint8_t* __restrict__ su0,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ toks,
    uint32_t hidden,
    uint32_t n_blocks,
    uint16_t* __restrict__ tile_out,
    uint32_t tile_w,
    uint32_t col_rel,
    uint32_t act_kind,
    float act_limit,
    float act_up_cap
) {
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);
    const uint16_t* xs[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) xs[t] = x_bf16 + static_cast<size_t>(toks[t]) * hidden;
    __m512 ag[MT], au[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        ag[t] = _mm512_setzero_ps();
        au[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        const __m512bh wg = unpack_mxfp4_32_lut(w0 + c, sg0[b], shift64, sel64, mask1e);
        const __m512bh wu = unpack_mxfp4_32_lut(w0 + c + 16, su0[b], shift64, sel64, mask1e);
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            const __m512bh xb = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(xs[t] + c));
            ag[t] = _mm512_dpbf16_ps(ag[t], wg, xb);
            au[t] = _mm512_dpbf16_ps(au[t], wu, xb);
        }
    }
    alignas(16) float g_tmp[8];
    alignas(16) float u_tmp[8];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        alignas(16) float v4[4];
        _mm_store_ps(v4, hsum4_zmm(ag[t], au[t], _mm512_setzero_ps(), _mm512_setzero_ps()));
        g_tmp[t] = v4[0];
        u_tmp[t] = v4[1];
    }
    int t = 0;
    for (; t + 4 <= MT; t += 4) {
        __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, _mm_load_ps(g_tmp + t), _mm_load_ps(u_tmp + t));
        __m128bh bh = _mm_cvtneps_pbh(out);
        alignas(16) uint16_t tmp[8];
        std::memcpy(tmp, &bh, sizeof(tmp));
        for (int j = 0; j < 4; ++j) tile_out[static_cast<size_t>(t + j) * tile_w + col_rel] = tmp[j];
    }
    for (; t < MT; ++t) {
        __m128 out = apply_gated_act4(act_kind, act_limit, act_up_cap, _mm_set1_ps(g_tmp[t]), _mm_set1_ps(u_tmp[t]));
        __m128bh bh = _mm_cvtneps_pbh(out);
        __m128i bi;
        std::memcpy(&bi, &bh, sizeof(bi));
        tile_out[static_cast<size_t>(t) * tile_w + col_rel] = static_cast<uint16_t>(_mm_cvtsi128_si32(bi) & 0xFFFFu);
    }
}

template <int MT>
__attribute__((noinline)) static void bulk_dn_preunpacked_4rows_mt(
    const uint16_t* __restrict__ wd0,
    const uint16_t* __restrict__ wd1,
    const uint16_t* __restrict__ wd2,
    const uint16_t* __restrict__ wd3,
    const uint16_t* __restrict__ mid_base,
    uint32_t tok_off,
    const uint16_t* __restrict__ compact_idx,
    const float* __restrict__ weights,
    uint32_t mid_stride,
    uint32_t n_blocks,
    float* __restrict__ acc_buf,
    uint32_t width,
    uint32_t col_rel
) {
    const uint16_t* mids[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        mids[t] = mid_base + static_cast<size_t>(tok_off + t) * mid_stride;
    }
    __m512 a0[MT], a1[MT], a2[MT], a3[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        a0[t] = _mm512_setzero_ps();
        a1[t] = _mm512_setzero_ps();
        a2[t] = _mm512_setzero_ps();
        a3[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        __m512bh mb[MT];
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) {
            mb[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + c));
        }
        const __m512bh w0 = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wd0 + c));
        const __m512bh w1 = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wd1 + c));
        const __m512bh w2 = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wd2 + c));
        const __m512bh w3 = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(wd3 + c));
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) {
            a0[t] = _mm512_dpbf16_ps(a0[t], w0, mb[t]);
            a1[t] = _mm512_dpbf16_ps(a1[t], w1, mb[t]);
            a2[t] = _mm512_dpbf16_ps(a2[t], w2, mb[t]);
            a3[t] = _mm512_dpbf16_ps(a3[t], w3, mb[t]);
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        __m128 sums = hsum4_zmm(a0[t], a1[t], a2[t], a3[t]);
        __m128 wt = _mm_set1_ps(weights[t]);
        float* dst = acc_buf + static_cast<size_t>(compact_idx[t]) * width + col_rel;
        _mm_storeu_ps(dst, _mm_fmadd_ps(sums, wt, _mm_loadu_ps(dst)));
    }
}

template <int MT>
__attribute__((noinline)) static void bulk_dn_onthefly_4rows_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ sd0,
    const uint8_t* __restrict__ sd1,
    const uint8_t* __restrict__ sd2,
    const uint8_t* __restrict__ sd3,
    const uint16_t* __restrict__ mid_base,
    uint32_t tok_off,
    const uint16_t* __restrict__ compact_idx,
    const float* __restrict__ weights,
    uint32_t mid_stride,
    uint32_t n_blocks,
    float* __restrict__ acc_buf,
    uint32_t width,
    uint32_t col_rel
) {
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);
    const uint16_t* mids[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) mids[t] = mid_base + static_cast<size_t>(tok_off + t) * mid_stride;
    __m512 a0[MT], a1[MT], a2[MT], a3[MT];
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        a0[t] = _mm512_setzero_ps();
        a1[t] = _mm512_setzero_ps();
        a2[t] = _mm512_setzero_ps();
        a3[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        const size_t wb = static_cast<size_t>(b) * 16u;
        __m512bh mb[MT];
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) mb[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + c));
        const __m512bh dw0 = unpack_mxfp4_32_lut(w0 + wb, sd0[b], shift64, sel64, mask1e);
        const __m512bh dw1 = unpack_mxfp4_32_lut(w1 + wb, sd1[b], shift64, sel64, mask1e);
        const __m512bh dw2 = unpack_mxfp4_32_lut(w2 + wb, sd2[b], shift64, sel64, mask1e);
        const __m512bh dw3 = unpack_mxfp4_32_lut(w3 + wb, sd3[b], shift64, sel64, mask1e);
        #pragma GCC unroll 4
        for (int t = 0; t < MT; ++t) {
            a0[t] = _mm512_dpbf16_ps(a0[t], dw0, mb[t]);
            a1[t] = _mm512_dpbf16_ps(a1[t], dw1, mb[t]);
            a2[t] = _mm512_dpbf16_ps(a2[t], dw2, mb[t]);
            a3[t] = _mm512_dpbf16_ps(a3[t], dw3, mb[t]);
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < MT; ++t) {
        __m128 sums = hsum4_zmm(a0[t], a1[t], a2[t], a3[t]);
        __m128 wt = _mm_set1_ps(weights[t]);
        float* dst = acc_buf + static_cast<size_t>(compact_idx[t]) * width + col_rel;
        _mm_storeu_ps(dst, _mm_fmadd_ps(sums, wt, _mm_loadu_ps(dst)));
    }
}

template <int MT>
__attribute__((noinline)) static void bulk_dn_onthefly_2rows_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ sd0,
    const uint8_t* __restrict__ sd1,
    const uint16_t* __restrict__ mid_base,
    uint32_t tok_off,
    const uint16_t* __restrict__ compact_idx,
    const float* __restrict__ weights,
    uint32_t mid_stride,
    uint32_t n_blocks,
    float* __restrict__ acc_buf,
    uint32_t width,
    uint32_t col_rel
) {
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);
    const uint16_t* mids[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) mids[t] = mid_base + static_cast<size_t>(tok_off + t) * mid_stride;
    __m512 a0[MT], a1[MT];
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        a0[t] = _mm512_setzero_ps();
        a1[t] = _mm512_setzero_ps();
    }
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const size_t c = static_cast<size_t>(b) * 32u;
        const size_t wb = static_cast<size_t>(b) * 16u;
        const __m512bh dw0 = unpack_mxfp4_32_lut(w0 + wb, sd0[b], shift64, sel64, mask1e);
        const __m512bh dw1 = unpack_mxfp4_32_lut(w1 + wb, sd1[b], shift64, sel64, mask1e);
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            const __m512bh mb = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(mids[t] + c));
            a0[t] = _mm512_dpbf16_ps(a0[t], dw0, mb);
            a1[t] = _mm512_dpbf16_ps(a1[t], dw1, mb);
        }
    }
    #pragma GCC unroll 8
    for (int t = 0; t < MT; ++t) {
        alignas(16) float dv[4];
        _mm_store_ps(dv, hsum4_zmm(a0[t], a1[t], _mm512_setzero_ps(), _mm512_setzero_ps()));
        float wt = weights[t];
        float* dst = acc_buf + static_cast<size_t>(compact_idx[t]) * width + col_rel;
        dst[0] = std::fmaf(dv[0], wt, dst[0]);
        dst[1] = std::fmaf(dv[1], wt, dst[1]);
    }
}

} // namespace

extern "C" {

void ds41_zen4_bulk_gu_rows(
    const uint8_t*  gu_base,
    const uint8_t*  esc_static,
    uint64_t        esc_static_len,
    const uint8_t*  esc_dyn,
    uint64_t        esc_dyn_len,
    const uint16_t* x_bf16,
    const uint16_t* toks_u16,
    uint16_t*       mid_bf16_base,
    uint32_t        mid_stride,
    uint32_t        m_tot,
    uint32_t        hidden,
    uint32_t        r0,
    uint32_t        r1,
    uint32_t        act_kind,
    float           act_limit,
    float           act_up_cap,
    uint32_t        scale_2b
) {
    if (m_tot == 0u || r0 >= r1) return;
    init_ds41_tables();

    const uint32_t n_blocks = hidden / 32u;
    const size_t s2b_vec_b = scale_2b ? s2b_scale_vec_bytes(n_blocks) : n_blocks;
    const size_t gu_hdr_b = scale_2b ? s2b_gu_scale_header_bytes(hidden) : (2u * n_blocks);
    const size_t row_bytes = gu_hdr_b + hidden;
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);

    constexpr uint32_t kMaxPreH = 5120u;
    alignas(64) uint8_t sg_buf[32][kMaxScaleBlocks];
    alignas(64) uint8_t su_buf[32][kMaxScaleBlocks];
    alignas(64) uint16_t wg_u16[kMaxPreH];
    alignas(64) uint16_t wu_u16[kMaxPreH];

    for (uint32_t rb = r0; rb < r1; rb += 32u) {
        const uint32_t re = std::min<uint32_t>(rb + 32u, r1);
        const uint32_t rw = re - rb;
        const uint32_t col_off = rb - r0;
        const uint8_t* sg_p[32];
        const uint8_t* su_p[32];
        const uint8_t* w_p[32];

        for (uint32_t k = 0; k < rw; ++k) {
            const uint8_t* rp = gu_base + static_cast<size_t>(rb + k) * row_bytes;
            if (scale_2b) {
                decode_s2b_vec_avx512(rp, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, sg_buf[k]);
                decode_s2b_vec_avx512(rp + s2b_vec_b, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, su_buf[k]);
                sg_p[k] = sg_buf[k];
                su_p[k] = su_buf[k];
            } else {
                sg_p[k] = rp;
                su_p[k] = rp + n_blocks;
            }
            w_p[k] = rp + gu_hdr_b;
        }

        if (m_tot > 4u && m_tot <= 128u && hidden <= kMaxPreH) {
            alignas(64) uint16_t tile_out[128 * 32];
            for (uint32_t k = 0; k < rw; ++k) {
                const uint8_t* wp = w_p[k];
                const uint8_t* sg = sg_p[k];
                const uint8_t* su = su_p[k];
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const size_t c = static_cast<size_t>(b) * 32u;
                    const __m512bh wg = unpack_mxfp4_32_lut(wp + c, sg[b], shift64, sel64, mask1e);
                    const __m512bh wu = unpack_mxfp4_32_lut(wp + c + 16u, su[b], shift64, sel64, mask1e);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(wg_u16 + c), reinterpret_cast<__m512i>(wg));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(wu_u16 + c), reinterpret_cast<__m512i>(wu));
                }
                uint32_t m0 = 0;
                while (m0 < m_tot) {
                    const uint32_t mt = std::min<uint32_t>(m_tot - m0, 8u);
                    uint16_t* outp = tile_out + static_cast<size_t>(m0) * 32u;
                    const uint16_t* tp = toks_u16 + m0;
                    switch (mt) {
                        case 8: bulk_gu_preunpacked_1row_mt<8>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 7: bulk_gu_preunpacked_1row_mt<7>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 6: bulk_gu_preunpacked_1row_mt<6>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 5: bulk_gu_preunpacked_1row_mt<5>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 4: bulk_gu_preunpacked_1row_mt<4>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 3: bulk_gu_preunpacked_1row_mt<3>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        case 2: bulk_gu_preunpacked_1row_mt<2>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                        default: bulk_gu_preunpacked_1row_mt<1>(wg_u16, wu_u16, x_bf16, tp, hidden, n_blocks, outp, 32u, k, act_kind, act_limit, act_up_cap); break;
                    }
                    m0 += mt;
                }
            }
            for (uint32_t t = 0; t < m_tot; ++t) {
                uint16_t* dst = mid_bf16_base + static_cast<size_t>(t) * mid_stride + col_off;
                const uint16_t* src = tile_out + static_cast<size_t>(t) * 32u;
                if (rw == 32u) {
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), _mm512_load_si512(reinterpret_cast<const __m512i*>(src)));
                } else {
                    std::memcpy(dst, src, static_cast<size_t>(rw) * sizeof(uint16_t));
                }
            }
        } else {
            alignas(64) uint16_t tile_out[8 * 32];
            uint32_t m0 = 0;
            while (m0 < m_tot) {
                const uint32_t mt = std::min<uint32_t>(m_tot - m0, 8u);
                const uint16_t* tp = toks_u16 + m0;
                if (mt <= 4u) {
                    uint32_t k = 0;
                    for (; k + 2u <= rw; k += 2u) {
                        switch (mt) {
                            case 4: bulk_gu_onthefly_2rows_mt<4>(w_p[k], w_p[k + 1], sg_p[k], su_p[k], sg_p[k + 1], su_p[k + 1], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 3: bulk_gu_onthefly_2rows_mt<3>(w_p[k], w_p[k + 1], sg_p[k], su_p[k], sg_p[k + 1], su_p[k + 1], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 2: bulk_gu_onthefly_2rows_mt<2>(w_p[k], w_p[k + 1], sg_p[k], su_p[k], sg_p[k + 1], su_p[k + 1], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            default: bulk_gu_onthefly_2rows_mt<1>(w_p[k], w_p[k + 1], sg_p[k], su_p[k], sg_p[k + 1], su_p[k + 1], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                        }
                    }
                    for (; k < rw; ++k) {
                        switch (mt) {
                            case 4: bulk_gu_onthefly_1row_mt<4>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 3: bulk_gu_onthefly_1row_mt<3>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 2: bulk_gu_onthefly_1row_mt<2>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            default: bulk_gu_onthefly_1row_mt<1>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                        }
                    }
                } else {
                    for (uint32_t k = 0; k < rw; ++k) {
                        switch (mt) {
                            case 8: bulk_gu_onthefly_1row_mt<8>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 7: bulk_gu_onthefly_1row_mt<7>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            case 6: bulk_gu_onthefly_1row_mt<6>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                            default: bulk_gu_onthefly_1row_mt<5>(w_p[k], sg_p[k], su_p[k], x_bf16, tp, hidden, n_blocks, tile_out, 32u, k, act_kind, act_limit, act_up_cap); break;
                        }
                    }
                }
                for (uint32_t t = 0; t < mt; ++t) {
                    uint16_t* dst = mid_bf16_base + static_cast<size_t>(m0 + t) * mid_stride + col_off;
                    const uint16_t* src = tile_out + static_cast<size_t>(t) * 32u;
                    if (rw == 32u) {
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), _mm512_load_si512(reinterpret_cast<const __m512i*>(src)));
                    } else {
                        std::memcpy(dst, src, static_cast<size_t>(rw) * sizeof(uint16_t));
                    }
                }
                m0 += mt;
            }
        }
    }
}

void ds41_zen4_bulk_dn_strip(
    const uint8_t* const* dn_ptrs,
    const ds41_zen4_bulk_expert_t* exps,
    uint32_t        n_exp,
    uint32_t        start_exp,
    const uint8_t*  esc_static,
    uint64_t        esc_static_len,
    const uint8_t*  esc_dyn,
    uint64_t        esc_dyn_len,
    const uint16_t* mid_base,
    uint32_t        mid_stride,
    const uint16_t* compact_idx,
    const float*    weights,
    float*          acc_buf,
    uint32_t        n_touched,
    uint32_t        inter,
    uint32_t        r0,
    uint32_t        r1,
    uint32_t        scale_2b,
    const uint16_t* unique_toks,
    const uint16_t* tok_to_compact,
    uint16_t*       out_bf16,
    uint32_t        n_tok,
    uint32_t        hidden,
    uint32_t        out_col,
    uint32_t        no_hot_read
) {
    if (r0 >= r1) return;
    init_ds41_tables();

    const uint32_t width = r1 - r0;
    const uint32_t n_blocks = inter / 32u;
    const size_t dn_hdr_b = scale_2b ? s2b_dn_scale_header_bytes(inter) : n_blocks;
    const size_t row_bytes = dn_hdr_b + (inter / 2u);
    const __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64));
    const __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    const __m512i mask1e = _mm512_set1_epi8(0x1E);

    // Zero acc_buf [n_touched * width]
    {
        const size_t total_f = static_cast<size_t>(n_touched) * width;
        const __m512 z0 = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 16u <= total_f; i += 16u) _mm512_storeu_ps(acc_buf + i, z0);
        for (; i < total_f; ++i) acc_buf[i] = 0.0f;
    }

    constexpr uint32_t kMaxPreI = 2304u;
    alignas(64) uint8_t sd_buf[128][kMaxScaleBlocks];
    alignas(64) uint16_t wd_u16[4][kMaxPreI];

    const uint32_t shift_e = (n_exp > 0u) ? (start_exp % n_exp) : 0u;
    for (uint32_t step = 0; step < n_exp; ++step) {
        const uint32_t e = (step + shift_e < n_exp) ? (step + shift_e) : (step + shift_e - n_exp);
        const ds41_zen4_bulk_expert_t be = exps[e];
        const uint32_t m_tot = be.m;
        const uint32_t tok_off = be.tok_off;
        if (m_tot == 0u) continue;
        const uint8_t* dn_base = dn_ptrs[e];

        // Process strip in <=128-row blocks (normal strip width is 44..48 rows, always 1 iteration!)
        for (uint32_t sub = 0; sub < width; sub += 128u) {
            const uint32_t sw = std::min<uint32_t>(width - sub, 128u);
            const uint8_t* sd_p[128];
            const uint8_t* w_p[128];
            for (uint32_t k = 0; k < sw; ++k) {
                const uint8_t* rp = dn_base + static_cast<size_t>(r0 + sub + k) * row_bytes;
                if (scale_2b) {
                    decode_s2b_vec_avx512(rp, n_blocks, esc_static, esc_static_len, esc_dyn, esc_dyn_len, sd_buf[k]);
                    sd_p[k] = sd_buf[k];
                } else {
                    sd_p[k] = rp;
                }
                w_p[k] = rp + dn_hdr_b;
            }

            uint32_t k = 0;
            if (m_tot > 4u && inter <= kMaxPreI) {
                // 4-row pre-unpacked L1D path (18 KiB in L1D, 2.0 FMA/load, zero per-MT LUT unpack!)
                for (; k + 4u <= sw; k += 4u) {
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* wp = w_p[k + r];
                        const uint8_t* sd = sd_p[k + r];
                        for (uint32_t b = 0; b < n_blocks; ++b) {
                            const __m512bh wd = unpack_mxfp4_32_lut(wp + static_cast<size_t>(b) * 16u, sd[b], shift64, sel64, mask1e);
                            _mm512_store_si512(reinterpret_cast<__m512i*>(wd_u16[r] + static_cast<size_t>(b) * 32u), reinterpret_cast<__m512i>(wd));
                        }
                    }
                    uint32_t m0 = 0;
                    while (m0 < m_tot) {
                        const uint32_t mt = std::min<uint32_t>(m_tot - m0, 4u);
                        const uint16_t* cp = compact_idx + tok_off + m0;
                        const float* wp = weights + tok_off + m0;
                        switch (mt) {
                            case 4: bulk_dn_preunpacked_4rows_mt<4>(wd_u16[0], wd_u16[1], wd_u16[2], wd_u16[3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            case 3: bulk_dn_preunpacked_4rows_mt<3>(wd_u16[0], wd_u16[1], wd_u16[2], wd_u16[3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            case 2: bulk_dn_preunpacked_4rows_mt<2>(wd_u16[0], wd_u16[1], wd_u16[2], wd_u16[3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            default: bulk_dn_preunpacked_4rows_mt<1>(wd_u16[0], wd_u16[1], wd_u16[2], wd_u16[3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        }
                        m0 += mt;
                    }
                }
            } else {
                for (; k + 4u <= sw; k += 4u) {
                    uint32_t m0 = 0;
                    while (m0 < m_tot) {
                        const uint32_t mt = std::min<uint32_t>(m_tot - m0, 4u);
                        const uint16_t* cp = compact_idx + tok_off + m0;
                        const float* wp = weights + tok_off + m0;
                        switch (mt) {
                            case 4: bulk_dn_onthefly_4rows_mt<4>(w_p[k], w_p[k + 1], w_p[k + 2], w_p[k + 3], sd_p[k], sd_p[k + 1], sd_p[k + 2], sd_p[k + 3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            case 3: bulk_dn_onthefly_4rows_mt<3>(w_p[k], w_p[k + 1], w_p[k + 2], w_p[k + 3], sd_p[k], sd_p[k + 1], sd_p[k + 2], sd_p[k + 3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            case 2: bulk_dn_onthefly_4rows_mt<2>(w_p[k], w_p[k + 1], w_p[k + 2], w_p[k + 3], sd_p[k], sd_p[k + 1], sd_p[k + 2], sd_p[k + 3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                            default: bulk_dn_onthefly_4rows_mt<1>(w_p[k], w_p[k + 1], w_p[k + 2], w_p[k + 3], sd_p[k], sd_p[k + 1], sd_p[k + 2], sd_p[k + 3], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        }
                        m0 += mt;
                    }
                }
            }
            for (; k + 2u <= sw; k += 2u) {
                uint32_t m0 = 0;
                while (m0 < m_tot) {
                    const uint32_t mt = std::min<uint32_t>(m_tot - m0, 8u);
                    const uint16_t* cp = compact_idx + tok_off + m0;
                    const float* wp = weights + tok_off + m0;
                    switch (mt) {
                        case 8: bulk_dn_onthefly_2rows_mt<8>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 7: bulk_dn_onthefly_2rows_mt<7>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 6: bulk_dn_onthefly_2rows_mt<6>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 5: bulk_dn_onthefly_2rows_mt<5>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 4: bulk_dn_onthefly_2rows_mt<4>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 3: bulk_dn_onthefly_2rows_mt<3>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        case 2: bulk_dn_onthefly_2rows_mt<2>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                        default: bulk_dn_onthefly_2rows_mt<1>(w_p[k], w_p[k + 1], sd_p[k], sd_p[k + 1], mid_base, tok_off + m0, cp, wp, mid_stride, n_blocks, acc_buf, width, sub + k); break;
                    }
                    m0 += mt;
                }
            }
        }
    }

    // Vectorized BF16 epilogue (zero-write or fused hot+cold FP32 add -> RNE BF16)
    if (no_hot_read) {
        const __m256i z256 = _mm256_setzero_si256();
        for (uint32_t t = 0; t < n_tok; ++t) {
            uint16_t* dst = out_bf16 + static_cast<size_t>(t) * hidden + out_col;
            const uint16_t ct = tok_to_compact[t];
            if (ct == 0xFFFFu) {
                uint32_t c = 0;
                for (; c + 16u <= width; c += 16u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), z256);
                for (; c < width; ++c) dst[c] = 0u;
            } else {
                pack_f32_to_bf16_avx512(acc_buf + static_cast<size_t>(ct) * width, dst, width);
            }
        }
    } else {
        for (uint32_t ct = 0; ct < n_touched; ++ct) {
            const uint32_t t = unique_toks[ct];
            uint16_t* dst = out_bf16 + static_cast<size_t>(t) * hidden + out_col;
            const float* src = acc_buf + static_cast<size_t>(ct) * width;
            uint32_t c = 0;
            for (; c + 16u <= width; c += 16u) {
                __m256i hot16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + c));
                __m512 hot_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hot16), 16));
                __m512 cold_f32 = _mm512_loadu_ps(src + c);
                __m256bh sum_bh = _mm512_cvtneps_pbh(_mm512_add_ps(hot_f32, cold_f32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), reinterpret_cast<__m256i>(sum_bh));
            }
            for (; c < width; ++c) {
                dst[c] = f32_to_bf16_rne(bf16_to_f32(dst[c]) + src[c]);
            }
        }
    }
}

} // extern "C"
