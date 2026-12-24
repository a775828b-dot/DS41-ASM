// SPDX-License-Identifier: Apache-2.0
// M1 Verification Gate 2:
//   - Official DeepInfer A2 (V41_FP4_FORMAT, 288B) 17.04M-element PTX parity (memcmp == 0)
//   - Official DeepInfer A3 (FP4_INDEX_KV_FORMAT, 68B) 16.78M-element PTX parity (memcmp == 0)
//   - SM120a K2 32-Head MXFP4 Streaming Exact Top-512 standalone latency & NCU profile binary

#include "ds41_asm_abi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err__));                                              \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static uint8_t host_f32_to_e4m3_rne(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < std::ldexp(1.0f, -6)) {
        int m = static_cast<int>(std::rint(std::ldexp(ax, 9)));
        if (m >= 8) return sign | (1u << 3);
        return sign | static_cast<uint8_t>(m);
    }
    int e_unbiased;
    float frac = std::frexp(ax, &e_unbiased) * 2.0f;
    e_unbiased -= 1;
    int m = static_cast<int>(std::rint((frac - 1.0f) * 8.0f));
    if (m == 8) { m = 0; e_unbiased += 1; }
    int e_biased = e_unbiased + 7;
    if (e_biased > 15 || (e_biased == 15 && m >= 7)) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_biased << 3) | m);
}

static float host_e4m3_to_f32(uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0x0F;
    int m = b & 0x07;
    if (e == 0) return sign * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return NAN;
    return sign * std::ldexp(1.0f + m / 8.0f, e - 7);
}

static uint8_t host_f32_to_e2m1_rne(float x) {
    uint8_t sign = std::signbit(x) ? 0x08u : 0x00u;
    float ax = std::fabs(x);
    uint8_t mag;
    if (ax <= 0.25f) mag = 0;
    else if (ax < 0.75f) mag = 1;
    else if (ax <= 1.25f) mag = 2;
    else if (ax < 1.75f) mag = 3;
    else if (ax <= 2.50f) mag = 4;
    else if (ax < 3.50f) mag = 5;
    else if (ax <= 5.00f) mag = 6;
    else mag = 7;
    return sign | mag;
}

__global__ void k_fill_varied_u32(uint32_t* dst, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    dst[i] = x;
}

static double pct(std::vector<float>& v, double q) {
    std::sort(v.begin(), v.end());
    size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::llround((v.size() - 1) * q)));
    return static_cast<double>(v[idx]);
}

int main(int argc, char** argv) {
    bool ncu_mode = false;
    int ncu_m = 6;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) ncu_mode = true;
        else if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) ncu_m = std::atoi(argv[++i]);
    }

    CHECK_CUDA(cudaSetDevice(0));

    if (ncu_mode) {
        // Minimal clean single-launch for ncu kernel profiling at 1M, M=ncu_m
        const int M = ncu_m;
        const int N_kv = 1048576;
        ds41_k2_indexer_ws_t* ws = nullptr;
        ds41_k2_indexer_ws_create(M, N_kv, &ws);
        uint8_t *d_qf4 = nullptr, *d_qsf = nullptr;
        float* d_wh = nullptr;
        uint32_t *d_kf4 = nullptr, *d_ksf = nullptr;
        int32_t* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qf4, M * 32 * 64));
        CHECK_CUDA(cudaMalloc(&d_qsf, M * 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_wh, M * 32 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_kf4, static_cast<size_t>(N_kv) * 64));
        CHECK_CUDA(cudaMalloc(&d_ksf, static_cast<size_t>(N_kv) * 4));
        CHECK_CUDA(cudaMalloc(&d_out, M * 512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_qf4, 0x21, M * 32 * 64));
        CHECK_CUDA(cudaMemset(d_qsf, 0x7F, M * 32 * 4));
        CHECK_CUDA(cudaMemset(d_wh, 0x3E, M * 32 * sizeof(float)));
        k_fill_varied_u32<<<(static_cast<size_t>(N_kv) * 16 + 255) / 256, 256>>>(d_kf4, static_cast<size_t>(N_kv) * 16, 0x12345678u);
        CHECK_CUDA(cudaMemset(d_ksf, 0x7F, static_cast<size_t>(N_kv) * 4));
        CHECK_CUDA(cudaDeviceSynchronize());
        ds41_k2_indexer_decode_top512(ws, d_qf4, d_qsf, d_wh, d_kf4, d_ksf, nullptr, d_out, M, N_kv, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        ds41_k2_indexer_ws_destroy(ws);
        cudaFree(d_qf4); cudaFree(d_qsf); cudaFree(d_wh);
        cudaFree(d_kf4); cudaFree(d_ksf); cudaFree(d_out);
        return 0;
    }

    // 1. Official DeepInfer A2 (V41_FP4_FORMAT, 288B/tok) 17,039,360-element PTX parity
    const int n_groups16 = 1064960; // 17,039,360 elements (>= 17.02M gate!)
    const size_t n_elems_a2 = static_cast<size_t>(n_groups16) * 16;
    std::vector<float> h_in(n_elems_a2);
    static const float exact_mids[16] = {
        0.0f, -0.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.50f, -2.50f, 3.50f, -3.50f, 5.00f, -5.00f
    };
    for (int g = 0; g < n_groups16; ++g) {
        if (g < 65536) {
            float grp_max = 6.0f * std::ldexp(1.0f, (g % 15) - 7);
            uint8_t sf = host_f32_to_e4m3_rne(std::fmin(std::fmax(grp_max, 6.0f * 0.001953125f) / 6.0f, 448.0f));
            float exact_sf = host_e4m3_to_f32(sf);
            for (int i = 0; i < 15; ++i) h_in[g * 16 + i] = exact_mids[i] * exact_sf;
            h_in[g * 16 + 15] = 6.0f * exact_sf;
        } else {
            float grp_max = 0.05f * static_cast<float>(1 + (g % 400));
            for (int i = 0; i < 16; ++i) {
                uint32_t h = static_cast<uint32_t>(g * 16 + i) * 2654435761u;
                float u = (static_cast<int>(h >> 8) - 8388608) / 8388608.0f;
                h_in[g * 16 + i] = u * grp_max;
            }
        }
    }

    float* d_in = nullptr;
    uint8_t *d_data = nullptr, *d_scale = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, n_elems_a2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_data, static_cast<size_t>(n_groups16) * 8));
    CHECK_CUDA(cudaMalloc(&d_scale, n_groups16));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n_elems_a2 * sizeof(float), cudaMemcpyHostToDevice));

    ds41_k2_quantize_a2_v41_fp4(d_in, d_data, d_scale, n_groups16, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> got_data(static_cast<size_t>(n_groups16) * 8);
    std::vector<uint8_t> got_scale(n_groups16);
    CHECK_CUDA(cudaMemcpy(got_data.data(), d_data, got_data.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_scale.data(), d_scale, got_scale.size(), cudaMemcpyDeviceToHost));

    std::vector<uint8_t> ref_data(got_data.size());
    std::vector<uint8_t> ref_scale(got_scale.size());
    size_t a2_sf_err = 0, a2_data_err = 0;
    for (int g = 0; g < n_groups16; ++g) {
        const float* x = &h_in[g * 16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(x[i]));
        uint8_t ref_sf = host_f32_to_e4m3_rne(std::fmin(std::fmax(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f), 448.0f));
        ref_scale[g] = ref_sf;
        if (got_scale[g] != ref_sf) ++a2_sf_err;
        float inv = 1.0f / host_e4m3_to_f32(ref_sf);
        for (int i = 0; i < 8; ++i) {
            uint8_t b = static_cast<uint8_t>(host_f32_to_e2m1_rne(x[2 * i] * inv) |
                                             (host_f32_to_e2m1_rne(x[2 * i + 1] * inv) << 4));
            ref_data[g * 8 + i] = b;
            if (got_data[g * 8 + i] != b) ++a2_data_err;
        }
    }
    int a2_memcmp = (std::memcmp(got_scale.data(), ref_scale.data(), ref_scale.size()) == 0 &&
                     std::memcmp(got_data.data(), ref_data.data(), ref_data.size()) == 0) ? 0 : 1;

    // 2. Official DeepInfer A3 (FP4_INDEX_KV_FORMAT, 68B/tok) 16,777,216-element PTX parity
    const int n_toks_a3 = 131072; // 131072 * 128 = 16,777,216 elements
    ds41_k2_quantize_a3_index_kv(d_in, d_data, d_scale, n_toks_a3, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got_data.data(), d_data, static_cast<size_t>(n_toks_a3) * 64, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_scale.data(), d_scale, static_cast<size_t>(n_toks_a3) * 4, cudaMemcpyDeviceToHost));

    size_t a3_sf_err = 0, a3_data_err = 0;
    for (int g = 0; g < n_toks_a3 * 4; ++g) {
        const float* x = &h_in[static_cast<size_t>(g) * 32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
        amax = std::fmax(amax, 1e-30f);
        int exp_u = std::max(-126, std::min(126, static_cast<int>(std::ceil(std::log2(amax * (1.0f / 6.0f))))));
        uint8_t sf = static_cast<uint8_t>(exp_u + 127);
        if (got_scale[g] != sf) ++a3_sf_err;
        float inv = std::ldexp(1.0f, -exp_u);
        for (int i = 0; i < 16; ++i) {
            uint8_t b = static_cast<uint8_t>(host_f32_to_e2m1_rne(x[2 * i] * inv) |
                                             (host_f32_to_e2m1_rne(x[2 * i + 1] * inv) << 4));
            if (got_data[static_cast<size_t>(g) * 16 + i] != b) ++a3_data_err;
        }
    }
    cudaFree(d_in); cudaFree(d_data); cudaFree(d_scale);

    // 3. Quick CUDA Graph timing check of 4-layer 1M decode Indexer (M=6 and M=8)
    const int N_full = 1048576;
    const int N_half = 524288;
    ds41_k2_indexer_ws_t* ws = nullptr;
    ds41_k2_indexer_ws_create(8, N_full, &ws);
    uint8_t *d_qf4 = nullptr, *d_qsf = nullptr;
    float* d_wh = nullptr;
    uint32_t *d_kf4 = nullptr, *d_ksf = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qf4, 8 * 32 * 64));
    CHECK_CUDA(cudaMalloc(&d_qsf, 8 * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_wh, 8 * 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kf4, static_cast<size_t>(N_full) * 64));
    CHECK_CUDA(cudaMalloc(&d_ksf, static_cast<size_t>(N_full) * 4));
    CHECK_CUDA(cudaMalloc(&d_out, 8 * 512 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_qf4, 0x21, 8 * 32 * 64));
    CHECK_CUDA(cudaMemset(d_qsf, 0x7F, 8 * 32 * 4));
    CHECK_CUDA(cudaMemset(d_wh, 0x3E, 8 * 32 * sizeof(float)));
    k_fill_varied_u32<<<(static_cast<size_t>(N_full) * 16 + 255) / 256, 256>>>(d_kf4, static_cast<size_t>(N_full) * 16, 0x9E3779B9u);
    CHECK_CUDA(cudaMemset(d_ksf, 0x7F, static_cast<size_t>(N_full) * 4));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto bench_4l = [&](int M) -> std::pair<double, double> {
        cudaStream_t st;
        CHECK_CUDA(cudaStreamCreate(&st));
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        const uint8_t* qf4_arr[4] = {d_qf4, d_qf4, d_qf4, d_qf4};
        const uint8_t* qsf_arr[4] = {d_qsf, d_qsf, d_qsf, d_qsf};
        const float* wh_arr[4] = {d_wh, d_wh, d_wh, d_wh};
        const uint32_t* kf4_arr[4] = {d_kf4, d_kf4, d_kf4, d_kf4};
        const uint32_t* ksf_arr[4] = {d_ksf, d_ksf, d_ksf, d_ksf};
        int32_t* out_arr[4] = {d_out, d_out, d_out, d_out};
        int32_t nkv_arr[4] = {N_half, N_half, N_half, N_full};

        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        ds41_k2_indexer_decode_4layer(ws, qf4_arr, qsf_arr, wh_arr, kf4_arr, ksf_arr, out_arr, M, nkv_arr, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int w = 0; w < 8; ++w) CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> times;
        times.reserve(50);
        for (int it = 0; it < 50; ++it) {
            CHECK_CUDA(cudaEventRecord(e0, st));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaEventRecord(e1, st));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            times.push_back(ms);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(st);
        return {pct(times, 0.50), pct(times, 0.95)};
    };

    auto [m6_p50, m6_p95] = bench_4l(6);
    auto [m8_p50, m8_p95] = bench_4l(8);

    ds41_k2_indexer_ws_destroy(ws);
    cudaFree(d_qf4); cudaFree(d_qsf); cudaFree(d_wh);
    cudaFree(d_kf4); cudaFree(d_ksf); cudaFree(d_out);

    bool pass = (a2_memcmp == 0 && a3_sf_err == 0 && a3_data_err == 0 && m6_p50 <= 0.50 && m8_p50 <= 0.50);
    std::printf(
        "{\n"
        "  \"test_id\": \"M1_k2_ptx_parity_and_1m_indexer_smoke\",\n"
        "  \"a2_v41_fp4\": {\"elements\": %zu, \"scale_mismatches\": %zu, \"data_mismatches\": %zu, \"memcmp\": %d},\n"
        "  \"a3_index_kv\": {\"elements\": %zu, \"scale_mismatches\": %zu, \"data_mismatches\": %zu},\n"
        "  \"decode_1m_4layer_M6_ms\": {\"p50\": %.4f, \"p95\": %.4f, \"gate_le_0p50_pass\": %s},\n"
        "  \"decode_1m_4layer_M8_ms\": {\"p50\": %.4f, \"p95\": %.4f, \"gate_le_0p50_pass\": %s},\n"
        "  \"pass\": %s\n"
        "}\n",
        n_elems_a2, a2_sf_err, a2_data_err, a2_memcmp,
        static_cast<size_t>(n_toks_a3) * 128, a3_sf_err, a3_data_err,
        m6_p50, m6_p95, m6_p50 <= 0.50 ? "true" : "false",
        m8_p50, m8_p95, m8_p50 <= 0.50 ? "true" : "false",
        pass ? "true" : "false"
    );
    return pass ? 0 : 1;
}
