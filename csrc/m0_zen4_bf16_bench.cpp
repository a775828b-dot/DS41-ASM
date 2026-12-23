// DS41-ASM M0-2 & M0-0 Bare-Metal 8-NUMA Zen 4 Benchmark & 4,096-Pair 0-ULP Gate (v2: Register-Resident MT=1/2/4/8 + Per-Expert Pipelined Barrier)
#include <immintrin.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int NUM_NODES = 8;
static constexpr int MAX_LANES = 14;
static constexpr int HIDDEN = 5120;
static constexpr int INTER = 2304;
static constexpr int INTER_PER_NODE = INTER / NUM_NODES;   // 288
static constexpr int HIDDEN_PER_NODE = HIDDEN / NUM_NODES; // 640
static constexpr int N_BLOCKS_H = HIDDEN / 32;             // 160
static constexpr int N_BLOCKS_I = INTER / 32;              // 72
static constexpr int MAX_TOK = 32;

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

struct alignas(64) RefMxfp4Lut {
    uint16_t tbl[256][16];
};

static RefMxfp4Lut g_ref_lut;
alignas(64) static uint16_t g_unscaled_e2m1_bf16[16];
alignas(64) static uint16_t g_mag8_e2m1_bf16_zmm[32];
alignas(64) static uint8_t g_vbmi_shift32[32];
alignas(64) static uint8_t g_vbmi_sel32[32];
alignas(64) static uint8_t g_vbmi_shift64_cvtepu16[64];
alignas(64) static uint8_t g_vbmi_sel64[64];

static void init_tables() {
    static const float fp4_vals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (int q = 0; q < 16; ++q) {
        g_unscaled_e2m1_bf16[q] = f32_to_bf16_rne(fp4_vals[q]);
    }
    for (int lane = 0; lane < 4; ++lane) {
        for (int m = 0; m < 8; ++m) {
            g_mag8_e2m1_bf16_zmm[lane * 8 + m] = g_unscaled_e2m1_bf16[m];
        }
    }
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
            g_ref_lut.tbl[s][q] = (s == 255) ? 0x7FC0u : f32_to_bf16_rne(scale_f32 * fp4_vals[q]);
        }
    }
    for (int b = 0; b < 32; ++b) {
        int j = b / 2;
        g_vbmi_shift32[b] = static_cast<uint8_t>((8 * ((j / 2) % 8) + 4 * (j % 2) + 63) & 63);
        g_vbmi_sel32[b] = static_cast<uint8_t>(b & 1);
    }
    // For _mm512_cvtepu16_epi64: each 64-bit qword holds 2 bytes (4 nibbles, j_local = 0..3) in bits 0..15!
    for (int b = 0; b < 64; ++b) {
        int j_local = (b / 2) % 4;
        g_vbmi_shift64_cvtepu16[b] = static_cast<uint8_t>((8 * (j_local / 2) + 4 * (j_local % 2) + 63) & 63);
        g_vbmi_sel64[b] = static_cast<uint8_t>(b & 1);
    }
}

// Baseline v0.6.0 unpacker: 512-bit vpermb zmm + 8 KiB memory LUT load
static inline __m512bh unpack_baseline_512_lut(
    const uint8_t* p16,
    uint8_t scale,
    __m512i shift64,
    __m512i sel64,
    __m512i mask1e
) {
    __m512i v = _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p16)));
    __m512i shifted = _mm512_multishift_epi64_epi8(shift64, v);
    __m512i idx = _mm512_ternarylogic_epi32(shifted, mask1e, sel64, 0xEA);
    __m512i lut = _mm512_castsi256_si512(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(g_ref_lut.tbl[scale]))
    );
    return (__m512bh)_mm512_permutexvar_epi8(idx, lut);
}

// DS41-ASM Op-3 512-bit In-Lane vpshufb + Guarded vpaddw BF16 Unpacker:
// All 8 unsigned E2M1 BF16 magnitudes (8 * 2B = 16B) fit inside ONE 128-bit lane (broadcast 4x in zmm_mag_lut)!
// Uses 512-bit in-lane _mm512_shuffle_epi8 (vpshufb zmm: 0.5-cycle throughput on Zen 4, ZERO cross-lane vpermb penalty,
// ZERO 8 KiB memory LUT reads) + guarded _mm512_mask_add_epi16 exponent injection + sign bit merge, feeding 512-bit _mm512_dpbf16_ps!
static inline __m512bh unpack_ds41_512_inlane_vpshufb_bf16(
    const uint8_t* p16,
    uint8_t s_w,
    __m512i shift64,
    __m512i sel64,
    __m512i mask0e,
    __m512i zmm_mag_lut,
    __m512i mask_8000
) {
    __m512i v = _mm512_cvtepu16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p16)));
    __m512i shifted = _mm512_multishift_epi64_epi8(shift64, v);
    if (__builtin_expect(static_cast<uint8_t>(s_w - 2u) <= 250u, 1)) {
        __m512i idx = _mm512_ternarylogic_epi32(shifted, mask0e, sel64, 0xEA);
        __m512i b_abs = _mm512_shuffle_epi8(zmm_mag_lut, idx);
        __m512i exp_delta = _mm512_set1_epi16(static_cast<int16_t>((static_cast<int>(s_w) - 127) << 7));
        __mmask32 nz = _mm512_test_epi16_mask(b_abs, b_abs);
        __m512i b_scaled = _mm512_mask_add_epi16(b_abs, nz, b_abs, exp_delta);
        __m512i s_hi = _mm512_slli_epi16(shifted, 3);
        return (__m512bh)_mm512_ternarylogic_epi32(s_hi, mask_8000, b_scaled, 0xEA);
    } else {
        __m512i idx1e = _mm512_ternarylogic_epi32(shifted, _mm512_set1_epi8(0x1E), sel64, 0xEA);
        __m512i exact_lut = _mm512_castsi256_si512(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(g_ref_lut.tbl[s_w]))
        );
        return (__m512bh)_mm512_permutexvar_epi8(idx1e, exact_lut);
    }
}

// DS41-ASM Op-3 Unpacker (256-bit YMM variant): Pure 256-bit in-lane vpermb ymm on 1 constant register + guarded vpaddw BF16 exponent injection!
// Zero 8 KiB memory LUT reads, zero 512-bit cross-lane vpermb splits, 100% 0-ULP across all 4,096 (scale, nibble) pairs!
static inline void unpack_ds41_inlane_safe_bf16_x2(
    const uint8_t* p16,
    uint8_t s_w,
    __m256i shift32,
    __m256i sel32,
    __m256i mask1e_256,
    __m256i unscaled_lut_256,
    __m256i mask_7fff,
    __m256bh& out_lo,
    __m256bh& out_hi
) {
    int64_t raw_lo, raw_hi;
    std::memcpy(&raw_lo, p16, 8);
    std::memcpy(&raw_hi, p16 + 8, 8);
    __m256i v0 = _mm256_set1_epi64x(raw_lo);
    __m256i v1 = _mm256_set1_epi64x(raw_hi);
    __m256i idx0 = _mm256_ternarylogic_epi32(_mm256_multishift_epi64_epi8(shift32, v0), mask1e_256, sel32, 0xEA);
    __m256i idx1 = _mm256_ternarylogic_epi32(_mm256_multishift_epi64_epi8(shift32, v1), mask1e_256, sel32, 0xEA);

    if (__builtin_expect(static_cast<uint8_t>(s_w - 2u) <= 250u, 1)) {
        __m256i b0 = _mm256_permutexvar_epi8(idx0, unscaled_lut_256);
        __m256i b1 = _mm256_permutexvar_epi8(idx1, unscaled_lut_256);
        __m256i exp_delta = _mm256_set1_epi16(static_cast<int16_t>((static_cast<int>(s_w) - 127) << 7));
        __mmask16 nz0 = _mm256_test_epi16_mask(b0, mask_7fff);
        __mmask16 nz1 = _mm256_test_epi16_mask(b1, mask_7fff);
        out_lo = (__m256bh)_mm256_mask_add_epi16(b0, nz0, b0, exp_delta);
        out_hi = (__m256bh)_mm256_mask_add_epi16(b1, nz1, b1, exp_delta);
    } else {
        __m256i exact_lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_ref_lut.tbl[s_w]));
        out_lo = (__m256bh)_mm256_permutexvar_epi8(idx0, exact_lut);
        out_hi = (__m256bh)_mm256_permutexvar_epi8(idx1, exact_lut);
    }
}

static int verify_4096_0ulp_gate() {
    __m256i shift32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_vbmi_shift32));
    __m256i sel32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_vbmi_sel32));
    __m256i mask1e = _mm256_set1_epi8(0x1E);
    __m256i unscaled_lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_unscaled_e2m1_bf16));
    __m256i mask7fff = _mm256_set1_epi16(0x7FFF);

    __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64_cvtepu16));
    __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    __m512i mask0e = _mm512_set1_epi8(0x0E);
    __m512i zmm_mag_lut = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_mag8_e2m1_bf16_zmm));
    __m512i mask_8000 = _mm512_set1_epi16(static_cast<int16_t>(0x8000u));

    uint8_t packed16[16];
    for (int i = 0; i < 8; ++i) {
        packed16[i] = static_cast<uint8_t>((2 * i) | ((2 * i + 1) << 4));
        packed16[8 + i] = packed16[i];
    }
    int mismatches = 0;
    for (int s = 0; s < 256; ++s) {
        __m256bh lo, hi;
        unpack_ds41_inlane_safe_bf16_x2(
            packed16, static_cast<uint8_t>(s),
            shift32, sel32, mask1e, unscaled_lut, mask7fff, lo, hi
        );
        __m512bh z512 = unpack_ds41_512_inlane_vpshufb_bf16(
            packed16, static_cast<uint8_t>(s),
            shift64, sel64, mask0e, zmm_mag_lut, mask_8000
        );
        alignas(32) uint16_t got[16];
        alignas(64) uint16_t got512[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(got), (__m256i)lo);
        _mm512_store_si512(reinterpret_cast<__m512i*>(got512), (__m512i)z512);
        for (int q = 0; q < 16; ++q) {
            if (got[q] != g_ref_lut.tbl[s][q]) ++mismatches;
            if (got512[q] != g_ref_lut.tbl[s][q]) ++mismatches;
            if (got512[16 + q] != g_ref_lut.tbl[s][q]) ++mismatches;
        }
    }
    return mismatches;
}

static inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline __m128 hsum4_ymm(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 t0 = _mm_unpacklo_ps(c0, c1);
    __m128 t1 = _mm_unpackhi_ps(c0, c1);
    __m128 t2 = _mm_unpacklo_ps(c2, c3);
    __m128 t3 = _mm_unpackhi_ps(c2, c3);
    __m128 s01 = _mm_add_ps(t0, t1);
    __m128 s23 = _mm_add_ps(t2, t3);
    return _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01));
}

static inline __m128 hsum4_zmm(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    return hsum4_ymm(
        _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1)),
        _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1)),
        _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1)),
        _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1))
    );
}

static constexpr int N_POOL_EXP = 96;
static constexpr size_t GU_ROW_BYTES = 2 * N_BLOCKS_H + HIDDEN;
static constexpr size_t DN_BASE_ROW_BYTES = N_BLOCKS_I + (INTER / 2);

struct NodeShard {
    uint8_t* gu_buf;
    uint8_t* dn_base_buf;
};

struct alignas(64) PaddedAtomic {
    std::atomic<uint64_t> v{0};
    uint8_t pad[56];
};

enum JobMode : int {
    JOB_STOP = 0,
    JOB_PING = 1,
    JOB_BASELINE = 2,
    JOB_DS41_OPT = 3,
    JOB_DS41_LUT_ZMM = 4
};

struct EngineCtx {
    NodeShard shards[NUM_NODES];
    uint16_t x_bf16[MAX_TOK][HIDDEN] alignas(64);
    uint16_t global_mid[16 * MAX_TOK][INTER] alignas(64);
    float final_out[MAX_TOK][HIDDEN] alignas(64);

    int active_lanes{8};
    int n_experts{8};
    int m_per_exp{1};
    int exp_ids[16];

    PaddedAtomic job_seq;
    std::atomic<int> job_mode{JOB_PING};
    PaddedAtomic node_phase_a_done[NUM_NODES];
    PaddedAtomic node_phase_a_seq[NUM_NODES];
    PaddedAtomic node_phase_a_all[NUM_NODES];
    // Per-expert pipelined completion counters for DS41 Op-4 (`down(e) || gate_up(e+1)`)!
    PaddedAtomic exp_node_lanes_done[16][NUM_NODES];
    PaddedAtomic exp_nodes_ready[16];
    PaddedAtomic workers_done;
};

static EngineCtx* g_ctx = nullptr;

static int cpu_for_node_lane(int node, int lane) {
    if (lane < 8) return node * 8 + lane;
    return 64 + node * 8 + (lane - 8);
}

// Compile-time unrolled register-resident DS41 Gate/Up tile (ZERO stack spills, single unpack across MT=1..8 tokens!)
template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_gu_tile_reg(
    const EngineCtx* ctx,
    uint16_t (*global_mid)[INTER],
    const uint8_t* e_base,
    int e_idx,
    int node_col_off,
    int rr,
    int m_base,
    __m256i shift32,
    __m256i sel32,
    __m256i mask1e,
    __m256i unscaled_lut,
    __m256i mask7fff
) {
    __m256 ag[R_ROWS][MT];
    __m256 au[R_ROWS][MT];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            ag[r][t] = _mm256_setzero_ps();
            au[r][t] = _mm256_setzero_ps();
        }
    }

    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = e_base + (rr + r) * GU_ROW_BYTES;
        ws[r] = rows[r] + 2 * N_BLOCKS_H;
    }

    for (int b = 0; b < N_BLOCKS_H; ++b) {
        __m256bh x_lo[MT], x_hi[MT];
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            const uint16_t* xp = &ctx->x_bf16[m_base + t][b * 32];
            x_lo[t] = (__m256bh)_mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
            x_hi[t] = (__m256bh)_mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        }
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            __m256bh wg_lo, wg_hi, wu_lo, wu_hi;
            unpack_ds41_inlane_safe_bf16_x2(ws[r] + b * 32, rows[r][b], shift32, sel32, mask1e, unscaled_lut, mask7fff, wg_lo, wg_hi);
            unpack_ds41_inlane_safe_bf16_x2(ws[r] + b * 32 + 16, rows[r][N_BLOCKS_H + b], shift32, sel32, mask1e, unscaled_lut, mask7fff, wu_lo, wu_hi);
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                ag[r][t] = _mm256_dpbf16_ps(_mm256_dpbf16_ps(ag[r][t], wg_lo, x_lo[t]), wg_hi, x_hi[t]);
                au[r][t] = _mm256_dpbf16_ps(_mm256_dpbf16_ps(au[r][t], wu_lo, x_lo[t]), wu_hi, x_hi[t]);
            }
        }
    }

    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float gv[4];
            alignas(16) float uv[4];
            _mm_store_ps(gv, hsum4_ymm(ag[0][t], ag[1][t], ag[2][t], ag[3][t]));
            _mm_store_ps(uv, hsum4_ymm(au[0][t], au[1][t], au[2][t], au[3][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            for (int k = 0; k < 4; ++k) {
                global_mid[route_row][node_col_off + rr + k] = f32_to_bf16_rne(fast_silu(gv[k]) * uv[k]);
            }
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float v4[4];
            _mm_store_ps(v4, hsum4_ymm(ag[0][t], ag[1][t], au[0][t], au[1][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            global_mid[route_row][node_col_off + rr + 0] = f32_to_bf16_rne(fast_silu(v4[0]) * v4[2]);
            global_mid[route_row][node_col_off + rr + 1] = f32_to_bf16_rne(fast_silu(v4[1]) * v4[3]);
        }
    }
}

// Compile-time unrolled register-resident DS41 Down tile (ZERO stack spills, single unpack across MT=1..8 tokens!)
template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_dn_tile_reg(
    const EngineCtx* ctx,
    const uint8_t* dn_base,
    int e_idx,
    int rr,
    int m_base,
    float (*acc_tok)[4],
    __m256i shift32,
    __m256i sel32,
    __m256i mask1e,
    __m256i unscaled_lut,
    __m256i mask7fff
) {
    __m256 a[R_ROWS][MT];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) a[r][t] = _mm256_setzero_ps();
    }
    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = dn_base + (rr + r) * DN_BASE_ROW_BYTES;
        ws[r] = rows[r] + N_BLOCKS_I;
    }

    for (int b = 0; b < N_BLOCKS_I; ++b) {
        __m256bh m_lo[MT], m_hi[MT];
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            const uint16_t* mp = &ctx->global_mid[e_idx * ctx->m_per_exp + m_base + t][b * 32];
            m_lo[t] = (__m256bh)_mm256_load_si256(reinterpret_cast<const __m256i*>(mp));
            m_hi[t] = (__m256bh)_mm256_load_si256(reinterpret_cast<const __m256i*>(mp + 16));
        }
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            __m256bh wd_lo, wd_hi;
            unpack_ds41_inlane_safe_bf16_x2(ws[r] + b * 16, rows[r][b], shift32, sel32, mask1e, unscaled_lut, mask7fff, wd_lo, wd_hi);
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                a[r][t] = _mm256_dpbf16_ps(_mm256_dpbf16_ps(a[r][t], wd_lo, m_lo[t]), wd_hi, m_hi[t]);
            }
        }
    }

    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_ymm(a[0][t], a[1][t], a[2][t], a[3][t]));
            for (int k = 0; k < 4; ++k) acc_tok[m_base + t][k] += dv[k];
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_ymm(a[0][t], a[1][t], _mm256_setzero_ps(), _mm256_setzero_ps()));
            acc_tok[m_base + t][0] += dv[0];
            acc_tok[m_base + t][1] += dv[1];
        }
    }
}

static void run_baseline_worker(EngineCtx* ctx, int node, int lane, uint64_t seq) {
    const int lanes = ctx->active_lanes;
    const int E = ctx->n_experts;
    const int M = ctx->m_per_exp;
    const NodeShard& sh = ctx->shards[node];

    __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64_cvtepu16));
    __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    __m512i mask1e = _mm512_set1_epi8(0x1E);

    const int total_gu = E * INTER_PER_NODE;
    const int gu_per_lane = ((total_gu + lanes - 1) / lanes + 3) & ~3;
    const int q0 = std::min(lane * gu_per_lane, total_gu);
    const int q1 = std::min(q0 + gu_per_lane, total_gu);

    for (int q = q0; q < q1; ) {
        int e_idx = q / INTER_PER_NODE;
        int r = q % INTER_PER_NODE;
        int r_end = std::min(INTER_PER_NODE, r + (q1 - q));
        int eid = ctx->exp_ids[e_idx];
        const uint8_t* e_base = sh.gu_buf + static_cast<size_t>(eid) * INTER_PER_NODE * GU_ROW_BYTES;

        for (int rr = r; rr + 4 <= r_end; rr += 4) {
            const uint8_t* row0 = e_base + rr * GU_ROW_BYTES;
            const uint8_t* row1 = row0 + GU_ROW_BYTES;
            const uint8_t* row2 = row1 + GU_ROW_BYTES;
            const uint8_t* row3 = row2 + GU_ROW_BYTES;
            for (int m_base = 0; m_base < M; m_base += 4) {
                int mc = std::min(4, M - m_base);
                __m512 ag0[4], au0[4], ag1[4], au1[4], ag2[4], au2[4], ag3[4], au3[4];
                for (int t = 0; t < mc; ++t) {
                    ag0[t] = _mm512_setzero_ps(); au0[t] = _mm512_setzero_ps();
                    ag1[t] = _mm512_setzero_ps(); au1[t] = _mm512_setzero_ps();
                    ag2[t] = _mm512_setzero_ps(); au2[t] = _mm512_setzero_ps();
                    ag3[t] = _mm512_setzero_ps(); au3[t] = _mm512_setzero_ps();
                }
                const uint8_t* w0 = row0 + 2 * N_BLOCKS_H;
                const uint8_t* w1 = row1 + 2 * N_BLOCKS_H;
                const uint8_t* w2 = row2 + 2 * N_BLOCKS_H;
                const uint8_t* w3 = row3 + 2 * N_BLOCKS_H;
                for (int b = 0; b < N_BLOCKS_H; ++b) {
                    __m512bh wg0 = unpack_baseline_512_lut(w0 + b * 32, row0[b], shift64, sel64, mask1e);
                    __m512bh wu0 = unpack_baseline_512_lut(w0 + b * 32 + 16, row0[N_BLOCKS_H + b], shift64, sel64, mask1e);
                    __m512bh wg1 = unpack_baseline_512_lut(w1 + b * 32, row1[b], shift64, sel64, mask1e);
                    __m512bh wu1 = unpack_baseline_512_lut(w1 + b * 32 + 16, row1[N_BLOCKS_H + b], shift64, sel64, mask1e);
                    __m512bh wg2 = unpack_baseline_512_lut(w2 + b * 32, row2[b], shift64, sel64, mask1e);
                    __m512bh wu2 = unpack_baseline_512_lut(w2 + b * 32 + 16, row2[N_BLOCKS_H + b], shift64, sel64, mask1e);
                    __m512bh wg3 = unpack_baseline_512_lut(w3 + b * 32, row3[b], shift64, sel64, mask1e);
                    __m512bh wu3 = unpack_baseline_512_lut(w3 + b * 32 + 16, row3[N_BLOCKS_H + b], shift64, sel64, mask1e);
                    for (int t = 0; t < mc; ++t) {
                        __m512bh xb = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->x_bf16[m_base + t][b * 32]));
                        ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, xb);
                        au0[t] = _mm512_dpbf16_ps(au0[t], wu0, xb);
                        ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, xb);
                        au1[t] = _mm512_dpbf16_ps(au1[t], wu1, xb);
                        ag2[t] = _mm512_dpbf16_ps(ag2[t], wg2, xb);
                        au2[t] = _mm512_dpbf16_ps(au2[t], wu2, xb);
                        ag3[t] = _mm512_dpbf16_ps(ag3[t], wg3, xb);
                        au3[t] = _mm512_dpbf16_ps(au3[t], wu3, xb);
                    }
                }
                for (int t = 0; t < mc; ++t) {
                    alignas(16) float gv[4];
                    alignas(16) float uv[4];
                    _mm_store_ps(gv, hsum4_zmm(ag0[t], ag1[t], ag2[t], ag3[t]));
                    _mm_store_ps(uv, hsum4_zmm(au0[t], au1[t], au2[t], au3[t]));
                    int route_row = e_idx * M + m_base + t;
                    int col = node * INTER_PER_NODE + rr;
                    for (int k = 0; k < 4; ++k) {
                        ctx->global_mid[route_row][col + k] = f32_to_bf16_rne(fast_silu(gv[k]) * uv[k]);
                    }
                }
            }
        }
        q += (r_end - r);
    }

    if (ctx->node_phase_a_done[node].v.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint64_t>(lanes)) {
        ctx->node_phase_a_done[node].v.store(0, std::memory_order_relaxed);
        ctx->node_phase_a_seq[node].v.store(seq, std::memory_order_release);
        for (int other = 0; other < NUM_NODES; ++other) {
            if (other != node) {
                while (ctx->node_phase_a_seq[other].v.load(std::memory_order_acquire) < seq) {
                    _mm_pause();
                }
            }
        }
        ctx->node_phase_a_all[node].v.store(seq, std::memory_order_release);
    } else {
        while (ctx->node_phase_a_all[node].v.load(std::memory_order_acquire) < seq) {
            _mm_pause();
        }
    }

    const int dn_per_lane = ((HIDDEN_PER_NODE + lanes - 1) / lanes + 3) & ~3;
    const int dr0 = std::min(lane * dn_per_lane, HIDDEN_PER_NODE);
    const int dr1 = std::min(dr0 + dn_per_lane, HIDDEN_PER_NODE);
    const int out_col_base = node * HIDDEN_PER_NODE;

    for (int rr = dr0; rr + 4 <= dr1; rr += 4) {
        float acc_tok[MAX_TOK][4];
        for (int t = 0; t < M; ++t) acc_tok[t][0] = acc_tok[t][1] = acc_tok[t][2] = acc_tok[t][3] = 0.0f;
        for (int e_idx = 0; e_idx < E; ++e_idx) {
            int eid = ctx->exp_ids[e_idx];
            const uint8_t* row0 = sh.dn_base_buf + (static_cast<size_t>(eid) * HIDDEN_PER_NODE + rr) * DN_BASE_ROW_BYTES;
            const uint8_t* row1 = row0 + DN_BASE_ROW_BYTES;
            const uint8_t* row2 = row1 + DN_BASE_ROW_BYTES;
            const uint8_t* row3 = row2 + DN_BASE_ROW_BYTES;

            for (int m_base = 0; m_base < M; m_base += 4) {
                int mc = std::min(4, M - m_base);
                __m512 a0[4], a1[4], a2[4], a3[4];
                for (int t = 0; t < mc; ++t) {
                    a0[t] = _mm512_setzero_ps(); a1[t] = _mm512_setzero_ps();
                    a2[t] = _mm512_setzero_ps(); a3[t] = _mm512_setzero_ps();
                }
                const uint8_t* w0 = row0 + N_BLOCKS_I;
                const uint8_t* w1 = row1 + N_BLOCKS_I;
                const uint8_t* w2 = row2 + N_BLOCKS_I;
                const uint8_t* w3 = row3 + N_BLOCKS_I;
                for (int b = 0; b < N_BLOCKS_I; ++b) {
                    __m512bh wd0 = unpack_baseline_512_lut(w0 + b * 16, row0[b], shift64, sel64, mask1e);
                    __m512bh wd1 = unpack_baseline_512_lut(w1 + b * 16, row1[b], shift64, sel64, mask1e);
                    __m512bh wd2 = unpack_baseline_512_lut(w2 + b * 16, row2[b], shift64, sel64, mask1e);
                    __m512bh wd3 = unpack_baseline_512_lut(w3 + b * 16, row3[b], shift64, sel64, mask1e);
                    for (int t = 0; t < mc; ++t) {
                        int route_row = e_idx * M + m_base + t;
                        __m512bh mb = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->global_mid[route_row][b * 32]));
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, mb);
                        a2[t] = _mm512_dpbf16_ps(a2[t], wd2, mb);
                        a3[t] = _mm512_dpbf16_ps(a3[t], wd3, mb);
                    }
                }
                for (int t = 0; t < mc; ++t) {
                    alignas(16) float dv[4];
                    _mm_store_ps(dv, hsum4_zmm(a0[t], a1[t], a2[t], a3[t]));
                    for (int k = 0; k < 4; ++k) acc_tok[m_base + t][k] += dv[k];
                }
            }
        }
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < 4; ++k) ctx->final_out[t][out_col_base + rr + k] = acc_tok[t][k];
        }
    }
}

// Compile-time unrolled 512-bit ZMM register-resident DS41 Gate/Up tile:
// <= 16..24 ZMM accumulators (ZERO stack spills), 1-cycle 512b in-lane vpshufb + guarded vpaddw, 1 _mm512_dpbf16_ps per 32 weights!
template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_gu_tile_zmm_reg(
    const EngineCtx* ctx,
    uint16_t (*global_mid)[INTER],
    const uint8_t* e_base,
    int e_idx,
    int node_col_off,
    int rr,
    int m_base,
    __m512i shift64,
    __m512i sel64,
    __m512i mask0e,
    __m512i zmm_mag_lut,
    __m512i mask_8000
) {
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

    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = e_base + (rr + r) * GU_ROW_BYTES;
        ws[r] = rows[r] + 2 * N_BLOCKS_H;
    }

    for (int b = 0; b < N_BLOCKS_H; ++b) {
        if constexpr (R_ROWS * 2 + MT <= 22) {
            __m512bh xb[MT];
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                xb[t] = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->x_bf16[m_base + t][b * 32]));
            }
            #pragma GCC unroll 4
            for (int r = 0; r < R_ROWS; ++r) {
                __m512bh wg = unpack_ds41_512_inlane_vpshufb_bf16(ws[r] + b * 32, rows[r][b], shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                __m512bh wu = unpack_ds41_512_inlane_vpshufb_bf16(ws[r] + b * 32 + 16, rows[r][N_BLOCKS_H + b], shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                #pragma GCC unroll 8
                for (int t = 0; t < MT; ++t) {
                    ag[r][t] = _mm512_dpbf16_ps(ag[r][t], wg, xb[t]);
                    au[r][t] = _mm512_dpbf16_ps(au[r][t], wu, xb[t]);
                }
            }
        } else {
            #pragma GCC unroll 4
            for (int r = 0; r < R_ROWS; ++r) {
                __m512bh wg = unpack_ds41_512_inlane_vpshufb_bf16(ws[r] + b * 32, rows[r][b], shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                __m512bh wu = unpack_ds41_512_inlane_vpshufb_bf16(ws[r] + b * 32 + 16, rows[r][N_BLOCKS_H + b], shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                #pragma GCC unroll 8
                for (int t = 0; t < MT; ++t) {
                    __m512bh xb = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->x_bf16[m_base + t][b * 32]));
                    ag[r][t] = _mm512_dpbf16_ps(ag[r][t], wg, xb);
                    au[r][t] = _mm512_dpbf16_ps(au[r][t], wu, xb);
                }
            }
        }
    }

    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float gv[4], uv[4];
            _mm_store_ps(gv, hsum4_zmm(ag[0][t], ag[1][t], ag[2][t], ag[3][t]));
            _mm_store_ps(uv, hsum4_zmm(au[0][t], au[1][t], au[2][t], au[3][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            for (int k = 0; k < 4; ++k) {
                global_mid[route_row][node_col_off + rr + k] = f32_to_bf16_rne(fast_silu(gv[k]) * uv[k]);
            }
        }
    } else if constexpr (R_ROWS == 2) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float v4[4];
            _mm_store_ps(v4, hsum4_zmm(ag[0][t], ag[1][t], au[0][t], au[1][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            global_mid[route_row][node_col_off + rr + 0] = f32_to_bf16_rne(fast_silu(v4[0]) * v4[2]);
            global_mid[route_row][node_col_off + rr + 1] = f32_to_bf16_rne(fast_silu(v4[1]) * v4[3]);
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float v4[4];
            _mm_store_ps(v4, hsum4_zmm(ag[0][t], au[0][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            global_mid[route_row][node_col_off + rr] = f32_to_bf16_rne(fast_silu(v4[0]) * v4[1]);
        }
    }
}

template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_dn_tile_zmm_reg(
    const EngineCtx* ctx,
    const uint8_t* dn_base,
    int e_idx,
    int rr,
    int m_base,
    float (*acc_tok)[4],
    __m512i shift64,
    __m512i sel64,
    __m512i mask0e,
    __m512i zmm_mag_lut,
    __m512i mask_8000
) {
    __m512 a[R_ROWS][MT];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) a[r][t] = _mm512_setzero_ps();
    }
    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = dn_base + (rr + r) * DN_BASE_ROW_BYTES;
        ws[r] = rows[r] + N_BLOCKS_I;
    }

    for (int b = 0; b < N_BLOCKS_I; ++b) {
        __m512bh mb[MT];
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            mb[t] = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->global_mid[e_idx * ctx->m_per_exp + m_base + t][b * 32]));
        }
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            __m512bh wd = unpack_ds41_512_inlane_vpshufb_bf16(ws[r] + b * 16, rows[r][b], shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                a[r][t] = _mm512_dpbf16_ps(a[r][t], wd, mb[t]);
            }
        }
    }

    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_zmm(a[0][t], a[1][t], a[2][t], a[3][t]));
            for (int k = 0; k < 4; ++k) acc_tok[m_base + t][k] += dv[k];
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_zmm(a[0][t], a[1][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
            acc_tok[m_base + t][0] += dv[0];
            acc_tok[m_base + t][1] += dv[1];
        }
    }
}

// DS41-ASM Op-3 + Op-4 Optimized Worker (512-bit ZMM In-Lane vpshufb + Guarded vpaddw + Zero-Spill MT=1..8 + Per-Expert Pipelined Counter):
static void run_ds41_opt_worker(EngineCtx* ctx, int node, int lane, uint64_t /*seq*/) {
    const int lanes = ctx->active_lanes;
    const int E = ctx->n_experts;
    const int M = ctx->m_per_exp;
    const NodeShard& sh = ctx->shards[node];

    __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64_cvtepu16));
    __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    __m512i mask0e = _mm512_set1_epi8(0x0E);
    __m512i zmm_mag_lut = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_mag8_e2m1_bf16_zmm));
    __m512i mask_8000 = _mm512_set1_epi16(static_cast<int16_t>(0x8000u));

    // At M <= 2, stripe across total_gu = E * INTER_PER_NODE (eliminates per-expert 24/20-row load imbalance across 14 lanes: 288 % 56 != 0!)
    // while signaling per-expert completion as each lane crosses an expert boundary!
    const int total_gu = E * INTER_PER_NODE;
    const int gu_per_lane = ((total_gu + lanes - 1) / lanes + 3) & ~3;
    const int q0 = std::min(lane * gu_per_lane, total_gu);
    const int q1 = std::min(q0 + gu_per_lane, total_gu);
    const int node_col_off = node * INTER_PER_NODE;

    for (int q = q0; q < q1; ) {
        int e_idx = q / INTER_PER_NODE;
        int gr0 = q % INTER_PER_NODE;
        int gr1 = std::min(INTER_PER_NODE, gr0 + (q1 - q));
        int eid = ctx->exp_ids[e_idx];
        const uint8_t* e_base = sh.gu_buf + static_cast<size_t>(eid) * INTER_PER_NODE * GU_ROW_BYTES;

        if (M == 1) {
            for (int rr = gr0; rr + 4 <= gr1; rr += 4)
                ds41_gu_tile_zmm_reg<1, 4>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
        } else if (M == 2) {
            for (int rr = gr0; rr + 4 <= gr1; rr += 4)
                ds41_gu_tile_zmm_reg<2, 4>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
        } else if (M == 3) {
            for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                ds41_gu_tile_zmm_reg<3, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
        } else if (M == 4) {
            for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                ds41_gu_tile_zmm_reg<4, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
        } else if (M == 6) {
            for (int rr = gr0; rr < gr1; ++rr)
                ds41_gu_tile_zmm_reg<6, 1>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
        } else {
            int m_base = 0;
            for (; m_base + 8 <= M; m_base += 8) {
                for (int rr = gr0; rr < gr1; ++rr)
                    ds41_gu_tile_zmm_reg<8, 1>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, m_base, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            }
            for (; m_base + 4 <= M; m_base += 4) {
                for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                    ds41_gu_tile_zmm_reg<4, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, m_base, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            }
        }
        // Track exact rows completed in expert e_idx on this node (288 rows == expert done on this node!)
        int rows_done = gr1 - gr0;
        if (ctx->exp_node_lanes_done[e_idx][node].v.fetch_add(rows_done, std::memory_order_acq_rel) + rows_done == INTER_PER_NODE) {
            ctx->exp_nodes_ready[e_idx].v.fetch_add(1, std::memory_order_release);
        }
        q += rows_done;
    }

    // Phase B: Down projection on disjoint HIDDEN_PER_NODE = 640 rows (waits per-expert as expert e_idx reaches 8 nodes!)
    const int dn_per_lane = ((HIDDEN_PER_NODE + lanes - 1) / lanes + 3) & ~3;
    const int dr0 = std::min(lane * dn_per_lane, HIDDEN_PER_NODE);
    const int dr1 = std::min(dr0 + dn_per_lane, HIDDEN_PER_NODE);
    const int out_col_base = node * HIDDEN_PER_NODE;

    // Wait until experts 0..E-1 reach 8 nodes, then run rr-outer so acc_tok stays 100% in local stack/registers (writes final_out ONCE!)
    for (int e_idx = 0; e_idx < E; ++e_idx) {
        while (ctx->exp_nodes_ready[e_idx].v.load(std::memory_order_acquire) < NUM_NODES) {
            _mm_pause();
        }
    }
    for (int rr = dr0; rr + 4 <= dr1; rr += 4) {
        float acc_tok[MAX_TOK][4] = {};
        for (int e_idx = 0; e_idx < E; ++e_idx) {
            int eid = ctx->exp_ids[e_idx];
            const uint8_t* dn_base = sh.dn_base_buf + static_cast<size_t>(eid) * HIDDEN_PER_NODE * DN_BASE_ROW_BYTES;
            if (M == 1) {
                ds41_dn_tile_zmm_reg<1, 4>(ctx, dn_base, e_idx, rr, 0, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            } else if (M == 2) {
                ds41_dn_tile_zmm_reg<2, 4>(ctx, dn_base, e_idx, rr, 0, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            } else if (M == 3) {
                ds41_dn_tile_zmm_reg<3, 4>(ctx, dn_base, e_idx, rr, 0, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            } else if (M == 4) {
                ds41_dn_tile_zmm_reg<4, 4>(ctx, dn_base, e_idx, rr, 0, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
            } else if (M == 6) {
                ds41_dn_tile_zmm_reg<6, 2>(ctx, dn_base, e_idx, rr, 0, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                float acc_hi[MAX_TOK][4] = {};
                ds41_dn_tile_zmm_reg<6, 2>(ctx, dn_base, e_idx, rr + 2, 0, acc_hi, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                for (int t = 0; t < 6; ++t) { acc_tok[t][2] += acc_hi[t][0]; acc_tok[t][3] += acc_hi[t][1]; }
            } else {
                int m_base = 0;
                for (; m_base + 8 <= M; m_base += 8) {
                    ds41_dn_tile_zmm_reg<8, 2>(ctx, dn_base, e_idx, rr, m_base, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                    float acc_hi[MAX_TOK][4] = {};
                    ds41_dn_tile_zmm_reg<8, 2>(ctx, dn_base, e_idx, rr + 2, m_base, acc_hi, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                    for (int t = 0; t < 8; ++t) { acc_tok[m_base + t][2] += acc_hi[m_base + t][0]; acc_tok[m_base + t][3] += acc_hi[m_base + t][1]; }
                }
                for (; m_base + 4 <= M; m_base += 4) {
                    ds41_dn_tile_zmm_reg<4, 4>(ctx, dn_base, e_idx, rr, m_base, acc_tok, shift64, sel64, mask0e, zmm_mag_lut, mask_8000);
                }
            }
        }
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < 4; ++k) ctx->final_out[t][out_col_base + rr + k] = acc_tok[t][k];
        }
    }
}

// DS41-ASM Op-3 + Op-4 Hybrid Best-of-Both Worker:
// 5-op branchless L1D-resident 512b unpack + Zero-Spill MT=1..8 single-unpack register tiling + Per-expert pipelined counter + NUMA-local stack Down accumulator!
template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_gu_tile_lut_zmm(
    const EngineCtx* ctx,
    uint16_t (*global_mid)[INTER],
    const uint8_t* e_base,
    int e_idx,
    int node_col_off,
    int rr,
    int m_base,
    __m512i shift64,
    __m512i sel64,
    __m512i mask1e
) {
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
    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = e_base + (rr + r) * GU_ROW_BYTES;
        ws[r] = rows[r] + 2 * N_BLOCKS_H;
    }
    for (int b = 0; b < N_BLOCKS_H; ++b) {
        __m512bh xb[MT];
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            xb[t] = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->x_bf16[m_base + t][b * 32]));
        }
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            __m512bh wg = unpack_baseline_512_lut(ws[r] + b * 32, rows[r][b], shift64, sel64, mask1e);
            __m512bh wu = unpack_baseline_512_lut(ws[r] + b * 32 + 16, rows[r][N_BLOCKS_H + b], shift64, sel64, mask1e);
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                ag[r][t] = _mm512_dpbf16_ps(ag[r][t], wg, xb[t]);
                au[r][t] = _mm512_dpbf16_ps(au[r][t], wu, xb[t]);
            }
        }
    }
    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float gv[4], uv[4];
            _mm_store_ps(gv, hsum4_zmm(ag[0][t], ag[1][t], ag[2][t], ag[3][t]));
            _mm_store_ps(uv, hsum4_zmm(au[0][t], au[1][t], au[2][t], au[3][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            for (int k = 0; k < 4; ++k)
                global_mid[route_row][node_col_off + rr + k] = f32_to_bf16_rne(fast_silu(gv[k]) * uv[k]);
        }
    } else if constexpr (R_ROWS == 2) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float v4[4];
            _mm_store_ps(v4, hsum4_zmm(ag[0][t], ag[1][t], au[0][t], au[1][t]));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            global_mid[route_row][node_col_off + rr + 0] = f32_to_bf16_rne(fast_silu(v4[0]) * v4[2]);
            global_mid[route_row][node_col_off + rr + 1] = f32_to_bf16_rne(fast_silu(v4[1]) * v4[3]);
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float v4[4];
            _mm_store_ps(v4, hsum4_zmm(ag[0][t], au[0][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
            int route_row = e_idx * ctx->m_per_exp + m_base + t;
            global_mid[route_row][node_col_off + rr] = f32_to_bf16_rne(fast_silu(v4[0]) * v4[1]);
        }
    }
}

template <int MT, int R_ROWS>
__attribute__((always_inline)) static inline void ds41_dn_tile_lut_zmm(
    const EngineCtx* ctx,
    const uint8_t* dn_base,
    int e_idx,
    int rr,
    int m_base,
    float (*local_out)[64],
    int local_rr,
    __m512i shift64,
    __m512i sel64,
    __m512i mask1e
) {
    __m512 a[R_ROWS][MT];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) a[r][t] = _mm512_setzero_ps();
    }
    const uint8_t* rows[R_ROWS];
    const uint8_t* ws[R_ROWS];
    #pragma GCC unroll 4
    for (int r = 0; r < R_ROWS; ++r) {
        rows[r] = dn_base + (rr + r) * DN_BASE_ROW_BYTES;
        ws[r] = rows[r] + N_BLOCKS_I;
    }
    for (int b = 0; b < N_BLOCKS_I; ++b) {
        __m512bh mb[MT];
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            mb[t] = (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i*>(&ctx->global_mid[e_idx * ctx->m_per_exp + m_base + t][b * 32]));
        }
        #pragma GCC unroll 4
        for (int r = 0; r < R_ROWS; ++r) {
            __m512bh wd = unpack_baseline_512_lut(ws[r] + b * 16, rows[r][b], shift64, sel64, mask1e);
            #pragma GCC unroll 8
            for (int t = 0; t < MT; ++t) {
                a[r][t] = _mm512_dpbf16_ps(a[r][t], wd, mb[t]);
            }
        }
    }
    if constexpr (R_ROWS == 4) {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_zmm(a[0][t], a[1][t], a[2][t], a[3][t]));
            for (int k = 0; k < 4; ++k) local_out[m_base + t][local_rr + k] += dv[k];
        }
    } else {
        #pragma GCC unroll 8
        for (int t = 0; t < MT; ++t) {
            alignas(16) float dv[4];
            _mm_store_ps(dv, hsum4_zmm(a[0][t], a[1][t], _mm512_setzero_ps(), _mm512_setzero_ps()));
            local_out[m_base + t][local_rr + 0] += dv[0];
            local_out[m_base + t][local_rr + 1] += dv[1];
        }
    }
}

static void run_ds41_lut_zmm_worker(EngineCtx* ctx, int node, int lane, uint64_t /*seq*/) {
    const int lanes = ctx->active_lanes;
    const int E = ctx->n_experts;
    const int M = ctx->m_per_exp;
    const NodeShard& sh = ctx->shards[node];

    __m512i shift64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_shift64_cvtepu16));
    __m512i sel64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(g_vbmi_sel64));
    __m512i mask1e = _mm512_set1_epi8(0x1E);

    const int total_gu = E * INTER_PER_NODE;
    const int gu_per_lane = ((total_gu + lanes - 1) / lanes + 3) & ~3;
    const int q0 = std::min(lane * gu_per_lane, total_gu);
    const int q1 = std::min(q0 + gu_per_lane, total_gu);
    const int node_col_off = node * INTER_PER_NODE;

    for (int q = q0; q < q1; ) {
        int e_idx = q / INTER_PER_NODE;
        int gr0 = q % INTER_PER_NODE;
        int gr1 = std::min(INTER_PER_NODE, gr0 + (q1 - q));
        int eid = ctx->exp_ids[e_idx];
        const uint8_t* e_base = sh.gu_buf + static_cast<size_t>(eid) * INTER_PER_NODE * GU_ROW_BYTES;

        if (M == 1) {
            for (int rr = gr0; rr + 4 <= gr1; rr += 4)
                ds41_gu_tile_lut_zmm<1, 4>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask1e);
        } else if (M == 2) {
            for (int rr = gr0; rr + 4 <= gr1; rr += 4)
                ds41_gu_tile_lut_zmm<2, 4>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask1e);
        } else if (M == 3) {
            for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                ds41_gu_tile_lut_zmm<3, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask1e);
        } else if (M == 4) {
            for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                ds41_gu_tile_lut_zmm<4, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask1e);
        } else if (M == 6) {
            for (int rr = gr0; rr < gr1; ++rr)
                ds41_gu_tile_lut_zmm<6, 1>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, 0, shift64, sel64, mask1e);
        } else {
            int m_base = 0;
            for (; m_base + 8 <= M; m_base += 8)
                for (int rr = gr0; rr < gr1; ++rr)
                    ds41_gu_tile_lut_zmm<8, 1>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, m_base, shift64, sel64, mask1e);
            for (; m_base + 4 <= M; m_base += 4)
                for (int rr = gr0; rr + 2 <= gr1; rr += 2)
                    ds41_gu_tile_lut_zmm<4, 2>(ctx, ctx->global_mid, e_base, e_idx, node_col_off, rr, m_base, shift64, sel64, mask1e);
        }
        int rows_done = gr1 - gr0;
        if (ctx->exp_node_lanes_done[e_idx][node].v.fetch_add(rows_done, std::memory_order_acq_rel) + rows_done == INTER_PER_NODE) {
            ctx->exp_nodes_ready[e_idx].v.fetch_add(1, std::memory_order_release);
        }
        q += rows_done;
    }

    const int dn_per_lane = ((HIDDEN_PER_NODE + lanes - 1) / lanes + 3) & ~3; // <= 64
    const int dr0 = std::min(lane * dn_per_lane, HIDDEN_PER_NODE);
    const int dr1 = std::min(dr0 + dn_per_lane, HIDDEN_PER_NODE);
    const int out_col_base = node * HIDDEN_PER_NODE;

    // E-outer pipelining into 100% NUMA-local stack buffer local_out[MAX_TOK][64] -> ZERO cross-NUMA final_out RMW AND immediate Down(0) || Gate/Up(E-1) overlap!
    alignas(64) float local_out[MAX_TOK][64] = {};
    for (int e_idx = 0; e_idx < E; ++e_idx) {
        while (ctx->exp_nodes_ready[e_idx].v.load(std::memory_order_acquire) < NUM_NODES) {
            _mm_pause();
        }
        int eid = ctx->exp_ids[e_idx];
        const uint8_t* dn_base = sh.dn_base_buf + static_cast<size_t>(eid) * HIDDEN_PER_NODE * DN_BASE_ROW_BYTES;
        for (int rr = dr0; rr + 4 <= dr1; rr += 4) {
            int lrr = rr - dr0;
            if (M == 1) {
                ds41_dn_tile_lut_zmm<1, 4>(ctx, dn_base, e_idx, rr, 0, local_out, lrr, shift64, sel64, mask1e);
            } else if (M == 2) {
                ds41_dn_tile_lut_zmm<2, 4>(ctx, dn_base, e_idx, rr, 0, local_out, lrr, shift64, sel64, mask1e);
            } else if (M == 3) {
                ds41_dn_tile_lut_zmm<3, 4>(ctx, dn_base, e_idx, rr, 0, local_out, lrr, shift64, sel64, mask1e);
            } else if (M == 4) {
                ds41_dn_tile_lut_zmm<4, 4>(ctx, dn_base, e_idx, rr, 0, local_out, lrr, shift64, sel64, mask1e);
            } else if (M == 6) {
                ds41_dn_tile_lut_zmm<6, 2>(ctx, dn_base, e_idx, rr, 0, local_out, lrr, shift64, sel64, mask1e);
                ds41_dn_tile_lut_zmm<6, 2>(ctx, dn_base, e_idx, rr + 2, 0, local_out, lrr + 2, shift64, sel64, mask1e);
            } else {
                int m_base = 0;
                for (; m_base + 8 <= M; m_base += 8) {
                    ds41_dn_tile_lut_zmm<8, 2>(ctx, dn_base, e_idx, rr, m_base, local_out, lrr, shift64, sel64, mask1e);
                    ds41_dn_tile_lut_zmm<8, 2>(ctx, dn_base, e_idx, rr + 2, m_base, local_out, lrr + 2, shift64, sel64, mask1e);
                }
                for (; m_base + 4 <= M; m_base += 4) {
                    ds41_dn_tile_lut_zmm<4, 4>(ctx, dn_base, e_idx, rr, m_base, local_out, lrr, shift64, sel64, mask1e);
                }
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        for (int rr = dr0; rr < dr1; ++rr) ctx->final_out[t][out_col_base + rr] = local_out[t][rr - dr0];
    }
}

struct WorkerArg {
    int node;
    int lane;
};

static void* worker_main(void* vp) {
    auto* wa = static_cast<WorkerArg*>(vp);
    const int node = wa->node;
    const int lane = wa->lane;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_for_node_lane(node, lane), &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    uint64_t last_seq = 0;
    while (true) {
        uint64_t s;
        while ((s = g_ctx->job_seq.v.load(std::memory_order_acquire)) == last_seq) {
            _mm_pause();
        }
        last_seq = s;
        int mode = g_ctx->job_mode.load(std::memory_order_relaxed);
        if (mode == JOB_STOP) break;
        if (lane < g_ctx->active_lanes) {
            if (mode == JOB_BASELINE) {
                run_baseline_worker(g_ctx, node, lane, s);
            } else if (mode == JOB_DS41_OPT) {
                run_ds41_opt_worker(g_ctx, node, lane, s);
            } else if (mode == JOB_DS41_LUT_ZMM) {
                run_ds41_lut_zmm_worker(g_ctx, node, lane, s);
            }
            g_ctx->workers_done.v.fetch_add(1, std::memory_order_release);
        }
    }
    return nullptr;
}

static uint64_t g_seq_counter = 0;

static double run_one_dispatch(JobMode mode) {
    const int total_workers = NUM_NODES * g_ctx->active_lanes;
    if (mode == JOB_DS41_OPT || mode == JOB_DS41_LUT_ZMM) {
        for (int e = 0; e < g_ctx->n_experts; ++e) {
            g_ctx->exp_nodes_ready[e].v.store(0, std::memory_order_relaxed);
            for (int n = 0; n < NUM_NODES; ++n) {
                g_ctx->exp_node_lanes_done[e][n].v.store(0, std::memory_order_relaxed);
            }
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    g_ctx->workers_done.v.store(0, std::memory_order_relaxed);
    g_ctx->job_mode.store(mode, std::memory_order_relaxed);
    uint64_t next_s = ++g_seq_counter;
    g_ctx->job_seq.v.store(next_s, std::memory_order_release);

    if (mode == JOB_BASELINE) {
        run_baseline_worker(g_ctx, 0, 0, next_s);
    } else if (mode == JOB_DS41_OPT) {
        run_ds41_opt_worker(g_ctx, 0, 0, next_s);
    } else if (mode == JOB_DS41_LUT_ZMM) {
        run_ds41_lut_zmm_worker(g_ctx, 0, 0, next_s);
    }
    g_ctx->workers_done.v.fetch_add(1, std::memory_order_release);

    while (g_ctx->workers_done.v.load(std::memory_order_acquire) < static_cast<uint64_t>(total_workers)) {
        _mm_pause();
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static void print_percentiles(const char* label, std::vector<double>& v, double flop_total = 0.0) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    double p50 = v[n / 2];
    double p95 = v[static_cast<size_t>(n * 0.95)];
    double p99 = v[static_cast<size_t>(n * 0.99)];
    double mx = v[n - 1];
    double tflops = (flop_total > 0.0) ? (flop_total / (p50 * 1e-6)) / 1e12 : 0.0;
    std::printf(
        "{\"case\":\"%s\",\"p50_us\":%.2f,\"p95_us\":%.2f,\"p99_us\":%.2f,\"max_us\":%.2f,\"tflops\":%.2f}\n",
        label, p50, p95, p99, mx, tflops
    );
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool perf_only_new_l3 = (argc > 1 && std::strcmp(argv[1], "--perf-new-l3") == 0);
    bool perf_only_base_l3 = (argc > 1 && std::strcmp(argv[1], "--perf-base-l3") == 0);
    bool ping_only = (argc > 1 && std::strcmp(argv[1], "--ping-only") == 0);

    init_tables();
    int ulp_err = verify_4096_0ulp_gate();
    if (!perf_only_new_l3 && !perf_only_base_l3 && !ping_only) {
        std::printf("{\"gate_4096_scale_nibble_0ulp_mismatches\":%d,\"pass\":%s}\n", ulp_err, ulp_err == 0 ? "true" : "false");
    }
    if (ulp_err != 0) return 1;

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_for_node_lane(0, 0), &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    g_ctx = static_cast<EngineCtx*>(aligned_alloc(64, sizeof(EngineCtx)));
    new (g_ctx) EngineCtx();

    for (int t = 0; t < MAX_TOK; ++t) {
        for (int c = 0; c < HIDDEN; ++c) {
            float val = 0.02f * static_cast<float>(((t * 131 + c * 17) % 19) - 9);
            g_ctx->x_bf16[t][c] = f32_to_bf16_rne(val);
        }
    }

    int alloc_pool = ping_only ? 8 : N_POOL_EXP;
    for (int n = 0; n < NUM_NODES; ++n) {
        size_t gu_sz = static_cast<size_t>(alloc_pool) * INTER_PER_NODE * GU_ROW_BYTES;
        size_t dnb_sz = static_cast<size_t>(alloc_pool) * HIDDEN_PER_NODE * DN_BASE_ROW_BYTES;
        g_ctx->shards[n].gu_buf = static_cast<uint8_t*>(numa_alloc_onnode(gu_sz, n));
        g_ctx->shards[n].dn_base_buf = static_cast<uint8_t*>(numa_alloc_onnode(dnb_sz, n));

        std::memset(g_ctx->shards[n].gu_buf, 0x52, gu_sz);
        std::memset(g_ctx->shards[n].dn_base_buf, 0x31, dnb_sz);
        for (int e = 0; e < alloc_pool; ++e) {
            for (int r = 0; r < INTER_PER_NODE; ++r) {
                uint8_t* p = g_ctx->shards[n].gu_buf + (static_cast<size_t>(e) * INTER_PER_NODE + r) * GU_ROW_BYTES;
                std::memset(p, 124, 2 * N_BLOCKS_H);
            }
            for (int r = 0; r < HIDDEN_PER_NODE; ++r) {
                uint8_t* p = g_ctx->shards[n].dn_base_buf + (static_cast<size_t>(e) * HIDDEN_PER_NODE + r) * DN_BASE_ROW_BYTES;
                std::memset(p, 124, N_BLOCKS_I);
            }
        }
    }

    std::vector<pthread_t> tids;
    std::vector<WorkerArg> args;
    args.reserve(NUM_NODES * MAX_LANES);
    for (int n = 0; n < NUM_NODES; ++n) {
        for (int l = 0; l < MAX_LANES; ++l) {
            if (n == 0 && l == 0) continue;
            args.push_back({n, l});
        }
    }
    for (auto& a : args) {
        pthread_t tid;
        pthread_create(&tid, nullptr, worker_main, &a);
        tids.push_back(tid);
    }

    const double flop_per_route = 2.0 * 3.0 * HIDDEN * INTER;

    if (ping_only) {
        for (int lanes : {8, 14}) {
            g_ctx->active_lanes = lanes;
            for (int w = 0; w < 30; ++w) run_one_dispatch(JOB_PING);
            std::vector<double> s_tight, s_gap;
            for (int it = 0; it < 400; ++it) s_tight.push_back(run_one_dispatch(JOB_PING));
            for (int it = 0; it < 200; ++it) {
                usleep(1200);
                s_gap.push_back(run_one_dispatch(JOB_PING));
            }
            char lbl1[64], lbl2[64];
            std::snprintf(lbl1, sizeof(lbl1), "ping_tight_lanes%d", lanes);
            std::snprintf(lbl2, sizeof(lbl2), "ping_after_1200us_idle_lanes%d", lanes);
            print_percentiles(lbl1, s_tight);
            print_percentiles(lbl2, s_gap);
        }
        g_ctx->active_lanes = 14;
        g_ctx->n_experts = 6;
        g_ctx->m_per_exp = 2;
        for (int i = 0; i < 6; ++i) g_ctx->exp_ids[i] = i;
        for (int w = 0; w < 15; ++w) run_one_dispatch(JOB_DS41_OPT);
        std::vector<double> s_moe;
        for (int it = 0; it < 120; ++it) {
            if (it % 4 == 0) usleep(1200);
            s_moe.push_back(run_one_dispatch(JOB_DS41_OPT));
        }
        print_percentiles("moe_6E_Me2_with_idle_gaps_lanes14", s_moe, 6.0 * 2.0 * flop_per_route);

        g_ctx->job_mode.store(JOB_STOP);
        g_ctx->job_seq.v.store(++g_seq_counter, std::memory_order_release);
        for (auto t : tids) pthread_join(t, nullptr);
        return 0;
    }

    if (perf_only_new_l3 || perf_only_base_l3) {
        g_ctx->active_lanes = 14;
        g_ctx->n_experts = 6;
        g_ctx->m_per_exp = 4;
        for (int i = 0; i < 6; ++i) g_ctx->exp_ids[i] = i;
        JobMode jm = perf_only_new_l3 ? JOB_DS41_LUT_ZMM : JOB_BASELINE;
        for (int w = 0; w < 20; ++w) run_one_dispatch(jm);
        for (int it = 0; it < 600; ++it) run_one_dispatch(jm);
        g_ctx->job_mode.store(JOB_STOP);
        g_ctx->job_seq.v.store(++g_seq_counter, std::memory_order_release);
        for (auto t : tids) pthread_join(t, nullptr);
        return 0;
    }

    // Check numerical parity on E=4, M=8!
    g_ctx->active_lanes = 14;
    g_ctx->n_experts = 4;
    g_ctx->m_per_exp = 8;
    for (int i = 0; i < 4; ++i) g_ctx->exp_ids[i] = i;
    run_one_dispatch(JOB_BASELINE);
    std::vector<float> ref_out(8 * HIDDEN);
    std::memcpy(ref_out.data(), g_ctx->final_out, 8 * HIDDEN * sizeof(float));
    run_one_dispatch(JOB_DS41_OPT);
    double diff_sq = 0.0, ref_sq = 0.0;
    for (int t = 0; t < 8; ++t) {
        for (int c = 0; c < HIDDEN; ++c) {
            double a = ref_out[t * HIDDEN + c];
            double b = g_ctx->final_out[t][c];
            diff_sq += (a - b) * (a - b);
            ref_sq += a * a;
        }
    }
    double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    std::printf("{\"e4_m8_ds41_opt_vs_baseline_rel_l2_err\":%.3e,\"pass\":%s}\n", rel_l2, rel_l2 < 1e-6 ? "true" : "false");

    for (int jm_i = 0; jm_i < 2; ++jm_i) {
        JobMode jm = (jm_i == 0) ? JOB_BASELINE : JOB_DS41_LUT_ZMM;
        const char* tag = (jm_i == 0) ? "base" : "ds41_hybrid";
        g_ctx->active_lanes = 14;
        g_ctx->n_experts = 6;
        for (int i = 0; i < 6; ++i) g_ctx->exp_ids[i] = i;
        for (int me : {1, 2, 4, 8, 12, 16}) {
            g_ctx->m_per_exp = me;
            for (int w = 0; w < 15; ++w) run_one_dispatch(jm);
            std::vector<double> samples;
            for (int it = 0; it < 60; ++it) {
                samples.push_back(run_one_dispatch(jm));
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "L3_6E_Me%d_%s_lanes14", me, tag);
            print_percentiles(lbl, samples, 6.0 * me * flop_per_route);
        }
    }

    for (int jm_i = 0; jm_i < 2; ++jm_i) {
        JobMode jm = (jm_i == 0) ? JOB_BASELINE : JOB_DS41_LUT_ZMM;
        const char* tag = (jm_i == 0) ? "base" : "ds41_hybrid";
        g_ctx->active_lanes = 14;
        g_ctx->n_experts = 8;
        for (int me : {1, 2, 3, 4, 6, 8, 12, 16}) {
            g_ctx->m_per_exp = me;
            int cursor = 0;
            for (int w = 0; w < 12; ++w) {
                for (int i = 0; i < 8; ++i) g_ctx->exp_ids[i] = (cursor++) % N_POOL_EXP;
                run_one_dispatch(jm);
            }
            std::vector<double> samples;
            for (int it = 0; it < 48; ++it) {
                for (int i = 0; i < 8; ++i) g_ctx->exp_ids[i] = (cursor++) % N_POOL_EXP;
                samples.push_back(run_one_dispatch(jm));
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "COLD_8E_Me%d_%s_lanes14", me, tag);
            print_percentiles(lbl, samples, 8.0 * me * flop_per_route);
        }
    }

    g_ctx->job_mode.store(JOB_STOP);
    g_ctx->job_seq.v.store(++g_seq_counter, std::memory_order_release);
    for (auto t : tids) pthread_join(t, nullptr);
    return 0;
}
