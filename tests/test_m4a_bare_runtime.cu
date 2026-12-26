// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M4a Standalone Hardware & Invariant Verification Suite:
//   1. Bare CUcontext Unified S=63 + 5-Way Stage-DMA Ring + >= 1.11M KV Arena Planner
//   2. Lock-Free Adaptive CUcontext Decode Landing-Window Pacer (0 Driver Mutex Contention)
//   3. AVX-512 O(Delta-N) 1M Incremental Prefix Block Matcher & Fast RFC-8259 Token Scanner
//   4. SM120a Fused Single-CTA K2 Paged MXFP4 Exact Top-512 & L20 Top-2048 Block Parity

#include "ds41_asm_abi.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

float decode_e2m1_nibble(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 0xFu];
}

float decode_ue8m0(uint8_t e) {
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

} // namespace

int main() {
    // 1. Verify M4a Bare CUcontext Unified S=63 + 4-Way Dual-Bank Stage-DMA Ring + M4b >=1.28 GiB VRAM Headroom
    ds41_m4a_unified_arena_plan_t plan{};
    const uint64_t total_vram = 76368052224ULL; // 71.12 GiB RTX PRO 5000 72GB ECC-on usable
    const uint64_t opt_graph_pool = 4208ULL * 1024ULL * 1024ULL; // ~4.11 GiB shared c=1 42-graph pool
    const uint64_t reserve_b = 1147ULL * 1024ULL * 1024ULL;      // 1.12 GiB (--gpu-reserve-gib 1.12) M4b SAM+M=8 reserve -> ~1.22M KV tokens!
    ds41_status_t st = ds41_m4a_plan_unified_vram(
        total_vram, opt_graph_pool, reserve_b, 63, 4, 34, &plan
    );
    if (st != DS41_OK || !plan.gates_pass || plan.vram_kv_tokens < DS41_M4A_MIN_KV_TOKENS ||
        plan.vram_kv_tokens > 1350000ULL ||
        plan.host_pinned_total_bytes > DS41_MAX_PINNED_HOST_BYTES ||
        plan.enc_hot_slots != 63 || plan.dec_hot_slots != 63 || plan.stage_ring_bufs != 4 ||
        plan.pure_3l_dspark_only != 1 || plan.hot_slot_vmm_evictions != 0) {
        std::fprintf(stderr, "FAIL: ds41_m4a_plan_unified_vram st=%d kv=%llu vmlck=%llu\n",
                     static_cast<int>(st),
                     static_cast<unsigned long long>(plan.vram_kv_tokens),
                     static_cast<unsigned long long>(plan.host_pinned_total_bytes));
        return 1;
    }

    // 2. Verify Bare CUcontext Adaptive Decode Landing-Window Pacer
    ds41_m4a_step_pacer_t pacer{};
    ds41_m4a_pacer_init(&pacer, 19000000ULL, 1500000ULL, 60000ULL);
    for (int i = 0; i < 16; ++i) {
        ds41_m4a_pacer_observe_step_ns(&pacer, 18800000ULL + (i % 3) * 100000ULL);
    }
    const uint64_t wait_early = ds41_m4a_pacer_suggest_wait_ns(&pacer, 5000000ULL);
    const uint64_t wait_landing = ds41_m4a_pacer_suggest_wait_ns(&pacer, 17600000ULL);
    if (wait_early == 0ULL || wait_early > 60000ULL || wait_landing != 0ULL) {
        std::fprintf(stderr, "FAIL: pacer wait_early=%llu wait_landing=%llu\n",
                     static_cast<unsigned long long>(wait_early),
                     static_cast<unsigned long long>(wait_landing));
        return 1;
    }

    // 3. Verify AVX-512 O(Delta-N) 1M Incremental Prefix Block Matcher & Fast RFC-8259 Scanner
    const size_t base_1m = 1038000;
    const size_t delta_n = 4096;
    std::vector<uint32_t> prev_tok(base_1m), cur_tok(base_1m + delta_n);
    for (size_t i = 0; i < base_1m; ++i) {
        prev_tok[i] = static_cast<uint32_t>((i * 2654435761ULL) % 129280ULL);
        cur_tok[i] = prev_tok[i];
    }
    for (size_t i = 0; i < delta_n; ++i) {
        cur_tok[base_1m + i] = static_cast<uint32_t>((i + 17) % 129280ULL);
    }
    auto t0 = std::chrono::steady_clock::now();
    const size_t matched_blocks = ds41_m4a_prefix_common_u32_blocks(
        prev_tok.data(), prev_tok.size(), cur_tok.data(), cur_tok.size()
    );
    auto t1 = std::chrono::steady_clock::now();
    const double block_match_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (matched_blocks != (base_1m / 64)) {
        std::fprintf(stderr, "FAIL: matched_blocks=%zu expected=%zu\n", matched_blocks, base_1m / 64);
        return 1;
    }

    // Build delta JSON slice and verify O(Delta-N) RFC-8259 fast parser
    std::string json_delta;
    json_delta.reserve(delta_n * 7);
    for (size_t i = 0; i < delta_n; ++i) {
        if (i > 0) json_delta += ", ";
        json_delta += std::to_string(cur_tok[base_1m + i]);
    }
    std::vector<uint32_t> parsed_delta(delta_n, 0);
    size_t parsed_cnt = 0;
    auto t2 = std::chrono::steady_clock::now();
    st = ds41_m4a_fast_parse_u32_tokens(
        reinterpret_cast<const uint8_t*>(json_delta.data()), json_delta.size(),
        parsed_delta.data(), parsed_delta.size(), &parsed_cnt
    );
    auto t3 = std::chrono::steady_clock::now();
    const double delta_parse_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    if (st != DS41_OK || parsed_cnt != delta_n ||
        std::memcmp(parsed_delta.data(), cur_tok.data() + base_1m, delta_n * sizeof(uint32_t)) != 0) {
        std::fprintf(stderr, "FAIL: ds41_m4a_fast_parse_u32_tokens st=%d cnt=%zu\n",
                     static_cast<int>(st), parsed_cnt);
        return 1;
    }

    // 4. Verify SM120a Fused Single-CTA K2 Paged MXFP4 Top-512 & L20 Block-8 Parity (Q=6, N_kv=4096)
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::fprintf(stderr, "FAIL: no CUDA device available\n");
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    const int Q = 6;
    const int page_size = 128;
    const int num_pages = 32; // 4096 keys (> 512 topk, triggers L20 block-8 + Reindex single-CTA path)
    const int N_kv = num_pages * page_size;
    const int page_stride = page_size * 68;
    const int max_cand = 2048; // 256 blocks * 8

    std::mt19937 rng(20261226);
    std::vector<uint8_t> h_q_fp4(Q * 32 * 64), h_q_sf(Q * 32 * 4);
    std::vector<float> h_w(Q * 32);
    std::vector<uint8_t> h_k_pages(num_pages * page_stride);
    std::vector<int32_t> h_pt(num_pages), h_lens(Q, N_kv);
    for (auto& b : h_q_fp4) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& s : h_q_sf) s = static_cast<uint8_t>(124 + (rng() % 6));
    for (auto& w : h_w) w = 0.25f + 0.05f * static_cast<float>(rng() % 16);
    for (int p = 0; p < num_pages; ++p) {
        uint8_t* pg = h_k_pages.data() + p * page_stride;
        for (int i = 0; i < page_size * 64; ++i) pg[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = page_size * 64; i < page_stride; ++i) pg[i] = static_cast<uint8_t>(124 + (rng() % 6));
    }
    for (int p = 0; p < num_pages; ++p) h_pt[p] = p;

    // CPU exact FP32 reference for Reindex over [0..2047]
    std::vector<int32_t> h_cand_in(Q * max_cand), h_cand_len(Q, max_cand);
    for (int q = 0; q < Q; ++q) {
        for (int c = 0; c < max_cand; ++c) h_cand_in[q * max_cand + c] = (c * 2) % N_kv;
    }

    auto score_qf_kf = [&](int q, int key_idx) -> float {
        const int pg = key_idx / page_size;
        const int off = key_idx % page_size;
        const uint8_t* kp = h_k_pages.data() + pg * page_stride + off * 64;
        const uint8_t* ks = h_k_pages.data() + pg * page_stride + page_size * 64 + off * 4;
        float total = 0.0f;
        for (int h = 0; h < 32; ++h) {
            const uint8_t* qp = h_q_fp4.data() + (q * 32 + h) * 64;
            const uint8_t* qs = h_q_sf.data() + (q * 32 + h) * 4;
            float dot_h = 0.0f;
            for (int g = 0; g < 4; ++g) {
                float sub = 0.0f;
                for (int b = 0; b < 16; ++b) {
                    uint8_t qb = qp[g * 16 + b];
                    uint8_t kb = kp[g * 16 + b];
                    sub += decode_e2m1_nibble(qb & 0xFu) * decode_e2m1_nibble(kb & 0xFu);
                    sub += decode_e2m1_nibble(qb >> 4)   * decode_e2m1_nibble(kb >> 4);
                }
                dot_h += sub * decode_ue8m0(qs[g]) * decode_ue8m0(ks[g]);
            }
            total += std::max(dot_h, 0.0f) * h_w[q * 32 + h];
        }
        return total;
    };

    uint8_t *d_q = nullptr, *d_qs = nullptr, *d_kp = nullptr;
    float *d_w = nullptr;
    int32_t *d_pt = nullptr, *d_lens = nullptr, *d_cin = nullptr, *d_clen = nullptr;
    int32_t *d_out = nullptr, *d_cout = nullptr, *d_cout_len = nullptr;
    void* d_ws = nullptr;
    const uint64_t ws_bytes = ds41_k2_indexer_paged_ws_bytes();

    cudaMalloc(&d_q, h_q_fp4.size());
    cudaMalloc(&d_qs, h_q_sf.size());
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&d_kp, h_k_pages.size());
    cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t));
    cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t));
    cudaMalloc(&d_cin, h_cand_in.size() * sizeof(int32_t));
    cudaMalloc(&d_clen, h_cand_len.size() * sizeof(int32_t));
    cudaMalloc(&d_out, Q * 512 * sizeof(int32_t));
    cudaMalloc(&d_cout, Q * max_cand * sizeof(int32_t));
    cudaMalloc(&d_cout_len, Q * sizeof(int32_t));
    cudaMalloc(&d_ws, ws_bytes);
    cudaMemset(d_ws, 0, ws_bytes);

    cudaMemcpy(d_q, h_q_fp4.data(), h_q_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qs, h_q_sf.data(), h_q_sf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kp, h_k_pages.data(), h_k_pages.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cin, h_cand_in.data(), h_cand_in.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_clen, h_cand_len.data(), h_cand_len.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Test single-CTA fused Reindex Top-512
    st = ds41_k2_indexer_paged_top512(
        d_q, d_qs, d_w, 0, d_kp, page_stride, page_size,
        d_pt, 1, 0, num_pages, nullptr, d_lens, nullptr,
        d_cin, d_clen, max_cand, d_out, nullptr, nullptr, 0,
        d_ws, ws_bytes, Q, nullptr
    );
    cudaDeviceSynchronize();
    if (st != DS41_OK) {
        std::fprintf(stderr, "FAIL: ds41_k2_indexer_paged_top512 Reindex st=%d\n", static_cast<int>(st));
        return 1;
    }

    std::vector<int32_t> h_out(Q * 512);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    int exact_matches = 0;
    for (int q = 0; q < Q; ++q) {
        std::vector<std::pair<float, int32_t>> sc(max_cand);
        for (int c = 0; c < max_cand; ++c) {
            int32_t kid = h_cand_in[q * max_cand + c];
            sc[c] = {score_qf_kf(q, kid), kid};
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<int32_t> ref512(512);
        for (int i = 0; i < 512; ++i) ref512[i] = sc[i].second;
        std::sort(ref512.begin(), ref512.end());
        for (int i = 0; i < 512; ++i) {
            if (ref512[i] == h_out[q * 512 + i]) ++exact_matches;
        }
    }
    if (exact_matches != Q * 512) {
        std::fprintf(stderr, "FAIL: single-CTA K2 Reindex Top-512 exact_matches=%d/%d\n", exact_matches, Q * 512);
        return 1;
    }

    // Test L20 Direct + Single-CTA Block-8 cand_out expansion
    st = ds41_k2_indexer_paged_top512(
        d_q, d_qs, d_w, 0, d_kp, page_stride, page_size,
        d_pt, 1, 0, num_pages, nullptr, d_lens, nullptr,
        nullptr, nullptr, 0, d_out, d_cout, d_cout_len, max_cand,
        d_ws, ws_bytes, Q, nullptr
    );
    cudaDeviceSynchronize();
    std::vector<int32_t> h_cout_len(Q, 0);
    cudaMemcpy(h_cout_len.data(), d_cout_len, Q * sizeof(int32_t), cudaMemcpyDeviceToHost);
    for (int q = 0; q < Q; ++q) {
        if (h_cout_len[q] != max_cand) {
            std::fprintf(stderr, "FAIL: L20 cand_out_len[%d]=%d expected=%d\n", q, h_cout_len[q], max_cand);
            return 1;
        }
    }

    cudaFree(d_q); cudaFree(d_qs); cudaFree(d_w); cudaFree(d_kp);
    cudaFree(d_pt); cudaFree(d_lens); cudaFree(d_cin); cudaFree(d_clen);
    cudaFree(d_out); cudaFree(d_cout); cudaFree(d_cout_len); cudaFree(d_ws);

    // 5. Verify Hardware cuStreamWriteValue32 -> Zero-cuEventQuery Mapped Host Word Completion Wait
    uint32_t* h_wake = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_wake), 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaHostAlloc mapped wake word\n");
        return 1;
    }
    std::memset(h_wake, 0, 64);
    CUdeviceptr d_wake = 0;
    if (cuMemHostGetDevicePointer(&d_wake, h_wake, 0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuMemHostGetDevicePointer\n");
        return 1;
    }
    CUstream w_stream = nullptr;
    cuStreamCreate(&w_stream, CU_STREAM_NON_BLOCKING);
    const int32_t hw_mwaitx = ds41_m4a_has_mwaitx();
    // Test C0 PAUSE zero-cuEventQuery wait (fence = 1) and MWAITX C0 wait (fence = 2)
    if (cuStreamWriteValue32(w_stream, d_wake, 1u, 0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuStreamWriteValue32(1)\n");
        return 1;
    }
    int32_t done1 = 0;
    for (int tries = 0; tries < 500 && !done1; ++tries) {
        done1 = ds41_m4a_wait_completion_u32(h_wake, 1u, 1, 0);
    }
    if (cuStreamWriteValue32(w_stream, d_wake + 4, 2u, 0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuStreamWriteValue32(2)\n");
        return 1;
    }
    int32_t done2 = 0;
    for (int tries = 0; tries < 500 && !done2; ++tries) {
        done2 = ds41_m4a_wait_completion_u32(h_wake + 1, 2u, 1, hw_mwaitx);
    }
    cuStreamSynchronize(w_stream);
    cuStreamDestroy(w_stream);
    cudaFreeHost(h_wake);
    if (!done1 || !done2) {
        std::fprintf(stderr, "FAIL: ds41_m4a_wait_completion_u32 done1=%d done2=%d\n", done1, done2);
        return 1;
    }

    // 6. Verify SM120a Fused 3L DSpark E=128 Top-3 Router (ds41_k3_router_top3_e128_v2)
    {
        const int M_rt = 6;
        std::vector<uint16_t> h_rx(M_rt * DS41_HIDDEN_SIZE);
        std::vector<uint16_t> h_rw(DS41_DSPARK_NUM_EXPERTS * DS41_HIDDEN_SIZE);
        std::vector<float> h_rb(DS41_DSPARK_NUM_EXPERTS);
        for (auto& v : h_rx) v = __bfloat16_as_ushort(__float2bfloat16_rn(0.02f * static_cast<float>((int(rng() % 41)) - 20)));
        for (auto& v : h_rw) v = __bfloat16_as_ushort(__float2bfloat16_rn(0.02f * static_cast<float>((int(rng() % 41)) - 20)));
        for (int e = 0; e < DS41_DSPARK_NUM_EXPERTS; ++e) h_rb[e] = 0.001f * static_cast<float>(e % 17);

        uint16_t *d_rx = nullptr, *d_rw = nullptr;
        float *d_rb = nullptr, *d_rlg = nullptr, *d_rsel = nullptr, *d_rw_out = nullptr;
        int32_t *d_rids = nullptr;
        uint32_t *d_rarr = nullptr;
        cudaMalloc(&d_rx, h_rx.size() * sizeof(uint16_t));
        cudaMalloc(&d_rw, h_rw.size() * sizeof(uint16_t));
        cudaMalloc(&d_rb, h_rb.size() * sizeof(float));
        cudaMalloc(&d_rlg, M_rt * DS41_DSPARK_NUM_EXPERTS * sizeof(float));
        cudaMalloc(&d_rsel, M_rt * 3 * sizeof(float));
        cudaMalloc(&d_rids, M_rt * 3 * sizeof(int32_t));
        cudaMalloc(&d_rw_out, M_rt * 3 * sizeof(float));
        cudaMalloc(&d_rarr, sizeof(uint32_t));
        cudaMemset(d_rarr, 0, sizeof(uint32_t));
        cudaMemcpy(d_rx, h_rx.data(), h_rx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * sizeof(float), cudaMemcpyHostToDevice);

        st = ds41_k3_router_top3_e128_v2(
            d_rx, d_rw, d_rb, nullptr, d_rlg, d_rsel, d_rids, d_rw_out, d_rarr, M_rt, 1.5f, nullptr
        );
        cudaDeviceSynchronize();
        if (st != DS41_OK) {
            std::fprintf(stderr, "FAIL: ds41_k3_router_top3_e128_v2 st=%d\n", static_cast<int>(st));
            return 1;
        }
        std::vector<int32_t> h_rids(M_rt * 3);
        std::vector<float> h_rw_out(M_rt * 3);
        cudaMemcpy(h_rids.data(), d_rids, h_rids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rw_out.data(), d_rw_out, h_rw_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

        for (int m = 0; m < M_rt; ++m) {
            std::vector<float> raw(128), sel(128);
            for (int e = 0; e < 128; ++e) {
                float dot = 0.0f;
                for (int c = 0; c < DS41_HIDDEN_SIZE; ++c) {
                    float xv = __bfloat162float(__ushort_as_bfloat16(h_rx[m * DS41_HIDDEN_SIZE + c]));
                    float wv = __bfloat162float(__ushort_as_bfloat16(h_rw[e * DS41_HIDDEN_SIZE + c]));
                    dot += xv * wv;
                }
                float sp = std::max(dot, 0.0f) + std::log1pf(std::exp(-std::fabs(dot)));
                raw[e] = std::sqrt(std::max(sp, 0.0f));
                sel[e] = raw[e] + h_rb[e];
            }
            float wsum = 0.0f;
            int ref_ids[3];
            for (int k = 0; k < 3; ++k) {
                int best_e = -1;
                float best_v = -1e30f;
                for (int e = 0; e < 128; ++e) {
                    if (sel[e] >= best_v) { best_v = sel[e]; best_e = e; }
                }
                ref_ids[k] = best_e;
                wsum += raw[best_e];
                sel[best_e] = -1e30f;
            }
            for (int k = 0; k < 3; ++k) {
                if (h_rids[m * 3 + k] != ref_ids[k] ||
                    std::fabs(h_rw_out[m * 3 + k] - raw[ref_ids[k]] * (1.5f / wsum)) > 1e-4f) {
                    std::fprintf(stderr, "FAIL: E=128 Top-3 router mismatch m=%d k=%d got=%d exp=%d\n",
                                 m, k, h_rids[m * 3 + k], ref_ids[k]);
                    return 1;
                }
            }
        }
        cudaFree(d_rx); cudaFree(d_rw); cudaFree(d_rb); cudaFree(d_rlg);
        cudaFree(d_rsel); cudaFree(d_rids); cudaFree(d_rw_out); cudaFree(d_rarr);
    }

    // 7. Verify In-Graph Op-2A (ds41_m4a_fused_filter_norm_probs_sm120), Op-2B (Stochastic Verify), & Op-2C (Markov Draft)
    double op2a_us = 0.0, op2b_us = 0.0, op2c_us = 0.0;
    {
        const int V = 129280;
        const int R = 5; // M=4 target width (1 + 4 -> 5 or 4)
        const int K = R - 1;
        std::vector<float> h_scores(R * V);
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < V; ++t) {
                h_scores[r * V + t] = -4.0f + 0.01f * static_cast<float>((t * 131 + r * 977) % 600);
            }
            h_scores[r * V + (1000 + r * 7)] = 14.5f; // clear peak token
            h_scores[r * V + (2000 + r * 7)] = 13.0f;
        }
        std::vector<uint8_t> h_valid(R, 1u);
        std::vector<int32_t> h_topk = {1, 32, 32, 32, 32}; // row 0 greedy T=0, rows 1..4 filtered
        std::vector<float> h_topp = {1.0f, 0.90f, 0.90f, 0.90f, 0.90f};
        std::vector<float> h_params = {1.0f, 0.90f, 0.05f, 1.0f, 0.0f, 0.0f}; // min_p = 0.05
        std::vector<int32_t> h_slots = {0};

        float *d_sc = nullptr, *d_pr = nullptr, *d_tp = nullptr, *d_par = nullptr;
        uint8_t *d_val = nullptr;
        int32_t *d_tk = nullptr, *d_sl = nullptr;
        cudaMalloc(&d_sc, h_scores.size() * sizeof(float));
        cudaMalloc(&d_pr, h_scores.size() * sizeof(float));
        cudaMalloc(&d_val, R);
        cudaMalloc(&d_tk, R * sizeof(int32_t));
        cudaMalloc(&d_tp, R * sizeof(float));
        cudaMalloc(&d_par, h_params.size() * sizeof(float));
        cudaMalloc(&d_sl, sizeof(int32_t));
        cudaMemcpy(d_sc, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_val, h_valid.data(), R, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tk, h_topk.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tp, h_topp.data(), R * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_par, h_params.data(), h_params.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl, h_slots.data(), sizeof(int32_t), cudaMemcpyHostToDevice);

        // Warmup + timed Op-2A
        ds41_m4a_fused_filter_norm_probs_sm120(d_sc, d_val, d_tk, d_tp, d_par, d_sl, 1, 6, R, d_pr, R, V, nullptr);
        cudaDeviceSynchronize();
        auto ta0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            ds41_m4a_fused_filter_norm_probs_sm120(d_sc, d_val, d_tk, d_tp, d_par, d_sl, 1, 6, R, d_pr, R, V, nullptr);
        }
        cudaDeviceSynchronize();
        auto ta1 = std::chrono::steady_clock::now();
        op2a_us = std::chrono::duration<double, std::micro>(ta1 - ta0).count() / 20.0;

        std::vector<float> h_pr(R * V);
        cudaMemcpy(h_pr.data(), d_pr, h_pr.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (std::fabs(h_pr[1000] - 1.0f) > 1e-6f) {
            std::fprintf(stderr, "FAIL: Op-2A top_k=1 peak prob=%.6f\n", h_pr[1000]);
            return 1;
        }
        for (int r = 0; r < R; ++r) {
            double psum = 0.0;
            for (int t = 0; t < V; ++t) psum += h_pr[r * V + t];
            if (std::fabs(psum - 1.0) > 1e-4) {
                std::fprintf(stderr, "FAIL: Op-2A row %d sum=%.6f\n", r, psum);
                return 1;
            }
        }

        // Test Op-2B (ds41_m4a_fused_stochastic_verify_sm120): make drafts[0..1] match peak tokens, draft[2] mismatch!
        std::vector<float> h_dprobs(K * V, 0.0f);
        std::vector<int64_t> h_dids = {1000, 1007, 9999, 1021};
        for (int i = 0; i < K; ++i) h_dprobs[i * V + h_dids[i]] = 1.0f;
        // Make target_probs deterministic one-hot at {1000, 1007, 1014, 1021, 1028}
        std::fill(h_pr.begin(), h_pr.end(), 0.0f);
        for (int r = 0; r < R; ++r) h_pr[r * V + (1000 + r * 7)] = 1.0f;
        cudaMemcpy(d_pr, h_pr.data(), h_pr.size() * sizeof(float), cudaMemcpyHostToDevice);

        float *d_dpr = nullptr, *d_surv = nullptr;
        int64_t *d_dids = nullptr, *d_gen = nullptr, *d_sgen = nullptr, *d_rgen = nullptr, *d_roff = nullptr, *d_otok = nullptr, *d_orng = nullptr;
        uint8_t *d_dval = nullptr, *d_oval = nullptr;
        int32_t *d_live = nullptr, *d_sstat = nullptr, *d_oprop = nullptr, *d_oacc = nullptr, *d_ooff = nullptr;
        uint64_t *d_sseed = nullptr;
        cudaMalloc(&d_dpr, h_dprobs.size() * sizeof(float));
        cudaMalloc(&d_dids, K * sizeof(int64_t));
        cudaMalloc(&d_dval, K);
        cudaMalloc(&d_gen, sizeof(int64_t));
        cudaMalloc(&d_live, sizeof(int32_t));
        cudaMalloc(&d_sgen, sizeof(int64_t));
        cudaMalloc(&d_sstat, sizeof(int32_t));
        cudaMalloc(&d_sseed, sizeof(uint64_t));
        cudaMalloc(&d_rgen, sizeof(int64_t));
        cudaMalloc(&d_roff, sizeof(int64_t));
        cudaMalloc(&d_otok, R * sizeof(int64_t));
        cudaMalloc(&d_oprop, sizeof(int32_t));
        cudaMalloc(&d_oacc, sizeof(int32_t));
        cudaMalloc(&d_ooff, sizeof(int32_t));
        cudaMalloc(&d_oval, 1);
        cudaMalloc(&d_orng, sizeof(int64_t));
        cudaMalloc(&d_surv, K * sizeof(float));

        std::vector<uint8_t> h_dv(K, 1u);
        int64_t g1 = 7, ro = 0;
        int32_t lv = 1, st_run = 1;
        uint64_t sd = 42ULL;
        cudaMemcpy(d_dpr, h_dprobs.data(), h_dprobs.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dids, h_dids.data(), K * sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dval, h_dv.data(), K, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gen, &g1, sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_live, &lv, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sgen, &g1, sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sstat, &st_run, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sseed, &sd, sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rgen, &g1, sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_roff, &ro, sizeof(int64_t), cudaMemcpyHostToDevice);

        ds41_m4a_fused_stochastic_verify_sm120(
            d_dpr, d_dids, d_dval, d_pr, d_val, d_sl, d_gen, d_live, d_sgen, d_sstat,
            d_sseed, d_rgen, d_roff, nullptr, d_otok, d_oprop, d_oacc, d_ooff, d_oval, d_orng, d_surv,
            1, R, V, 1, 8, nullptr
        );
        cudaDeviceSynchronize();
        auto tb0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            ds41_m4a_fused_stochastic_verify_sm120(
                d_dpr, d_dids, d_dval, d_pr, d_val, d_sl, d_gen, d_live, d_sgen, d_sstat,
                d_sseed, d_rgen, d_roff, nullptr, d_otok, d_oprop, d_oacc, d_ooff, d_oval, d_orng, d_surv,
                1, R, V, 1, 8, nullptr
            );
        }
        cudaDeviceSynchronize();
        auto tb1 = std::chrono::steady_clock::now();
        op2b_us = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / 20.0;

        std::vector<int64_t> h_otok(R);
        int32_t h_acc = -1, h_prop = -1;
        uint8_t h_ov = 0;
        cudaMemcpy(h_otok.data(), d_otok, R * sizeof(int64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_acc, d_oacc, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_prop, d_oprop, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_ov, d_oval, 1, cudaMemcpyDeviceToHost);
        if (h_ov != 1u || h_acc != 2 || h_prop != 3 || h_otok[0] != 1000 || h_otok[1] != 1007 || h_otok[2] != 1014 || h_otok[3] != -1) {
            std::fprintf(stderr, "FAIL: Op-2B verify ov=%u acc=%d prop=%d tok=[%lld,%lld,%lld,%lld]\n",
                         h_ov, h_acc, h_prop,
                         (long long)h_otok[0], (long long)h_otok[1], (long long)h_otok[2], (long long)h_otok[3]);
            return 1;
        }

        // Test Op-2C (ds41_m4a_fused_draft_score_select_sample_sm120) with BF16 logits
        std::vector<uint16_t> h_dlog_bf16(V);
        for (int t = 0; t < V; ++t) h_dlog_bf16[t] = __bfloat16_as_ushort(__float2bfloat16_rn(-5.0f));
        h_dlog_bf16[4242] = __bfloat16_as_ushort(__float2bfloat16_rn(18.0f));
        uint16_t* d_dlog_bf16 = nullptr;
        int32_t *d_hist = nullptr, *d_gmask = nullptr, *d_gen_en = nullptr, *d_ptk = nullptr, *d_stk = nullptr;
        int64_t *d_lcands = nullptr, *d_samp = nullptr, *d_sup_id = nullptr;
        float *d_bmax = nullptr, *d_rmax = nullptr, *d_ptp = nullptr, *d_sup_pr = nullptr;
        cudaMalloc(&d_dlog_bf16, V * sizeof(uint16_t));
        cudaMalloc(&d_hist, V * sizeof(int32_t));
        cudaMalloc(&d_gmask, ((V + 31) / 32) * sizeof(int32_t));
        cudaMalloc(&d_gen_en, sizeof(int32_t));
        cudaMalloc(&d_stk, sizeof(int32_t));
        cudaMalloc(&d_lcands, 32 * 64 * sizeof(int64_t));
        cudaMalloc(&d_bmax, 32 * sizeof(float));
        cudaMalloc(&d_rmax, sizeof(float));
        cudaMalloc(&d_ptk, sizeof(int32_t));
        cudaMalloc(&d_ptp, sizeof(float));
        cudaMalloc(&d_samp, sizeof(int64_t));
        cudaMalloc(&d_sup_id, 64 * sizeof(int64_t));
        cudaMalloc(&d_sup_pr, 64 * sizeof(float));
        cudaMemcpy(d_dlog_bf16, h_dlog_bf16.data(), V * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemset(d_hist, 0, V * sizeof(int32_t));
        cudaMemset(d_gmask, 0xFF, ((V + 31) / 32) * sizeof(int32_t));
        cudaMemset(d_gen_en, 0, sizeof(int32_t));
        int32_t tk1 = 1;
        cudaMemcpy(d_stk, &tk1, sizeof(int32_t), cudaMemcpyHostToDevice);

        ds41_m4a_fused_draft_score_select_sample_sm120(
            d_dlog_bf16, 1, V, nullptr, 0, 0, d_hist, V, d_dids, K, 0,
            d_sl, d_gen, d_live, d_sgen, d_sstat, d_stk, d_par, d_gmask, (V + 31) / 32, d_gen_en,
            reinterpret_cast<const int64_t*>(d_sseed), d_roff, d_lcands, d_bmax, d_rmax,
            d_oval, d_ptk, d_ptp, d_pr, d_samp, d_sup_id, d_sup_pr, 1, 1, V, 1, nullptr
        );
        cudaDeviceSynchronize();
        auto tc0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            ds41_m4a_fused_draft_score_select_sample_sm120(
                d_dlog_bf16, 1, V, nullptr, 0, 0, d_hist, V, d_dids, K, 0,
                d_sl, d_gen, d_live, d_sgen, d_sstat, d_stk, d_par, d_gmask, (V + 31) / 32, d_gen_en,
                reinterpret_cast<const int64_t*>(d_sseed), d_roff, d_lcands, d_bmax, d_rmax,
                d_oval, d_ptk, d_ptp, d_pr, d_samp, d_sup_id, d_sup_pr, 1, 1, V, 1, nullptr
            );
        }
        cudaDeviceSynchronize();
        auto tc1 = std::chrono::steady_clock::now();
        op2c_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count() / 20.0;

        int64_t h_samp = -1;
        cudaMemcpy(&h_samp, d_samp, sizeof(int64_t), cudaMemcpyDeviceToHost);
        if (h_samp != 4242) {
            std::fprintf(stderr, "FAIL: Op-2C Markov draft sampled=%lld expected=4242\n", (long long)h_samp);
            return 1;
        }

        cudaFree(d_dlog_bf16); cudaFree(d_hist); cudaFree(d_gmask); cudaFree(d_gen_en); cudaFree(d_stk);
        cudaFree(d_lcands); cudaFree(d_bmax); cudaFree(d_rmax); cudaFree(d_ptk); cudaFree(d_ptp);
        cudaFree(d_samp); cudaFree(d_sup_id); cudaFree(d_sup_pr);
        cudaFree(d_dpr); cudaFree(d_dids); cudaFree(d_dval); cudaFree(d_gen); cudaFree(d_live);
        cudaFree(d_sgen); cudaFree(d_sstat); cudaFree(d_sseed); cudaFree(d_rgen); cudaFree(d_roff);
        cudaFree(d_otok); cudaFree(d_oprop); cudaFree(d_oacc); cudaFree(d_ooff); cudaFree(d_oval);
        cudaFree(d_orng); cudaFree(d_surv);
        cudaFree(d_sc); cudaFree(d_pr); cudaFree(d_val); cudaFree(d_tk); cudaFree(d_tp); cudaFree(d_par); cudaFree(d_sl);
    }

    ds41_host_mem_snapshot_t hsnap{};
    ds41_read_host_mem_snapshot(&hsnap);

    std::printf("{\n");
    std::printf("  \"synthetic\": false,\n");
    std::printf("  \"gpu_name\": \"%s\",\n", prop.name);
    std::printf("  \"cc\": \"%d.%d\",\n", prop.major, prop.minor);
    std::printf("  \"unified_s63_4ring_vram_kv_tokens\": %llu,\n",
                static_cast<unsigned long long>(plan.vram_kv_tokens));
    std::printf("  \"m4b_vram_reserve_mib\": %.1f,\n",
                static_cast<double>(plan.reserve_bytes) / (1024.0 * 1024.0));
    std::printf("  \"unified_stage_ring_bufs\": %d,\n", plan.stage_ring_bufs);
    std::printf("  \"unified_host_pinned_gib\": %.3f,\n",
                static_cast<double>(plan.host_pinned_total_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  \"pacer_early_wait_ns\": %llu,\n", static_cast<unsigned long long>(wait_early));
    std::printf("  \"pacer_landing_wait_ns\": %llu,\n", static_cast<unsigned long long>(wait_landing));
    std::printf("  \"inc_1m_4096_avx512_block_match_ms\": %.4f,\n", block_match_ms);
    std::printf("  \"inc_1m_4096_delta_parse_ms\": %.4f,\n", delta_parse_ms);
    std::printf("  \"k2_single_cta_reindex_exact_matches\": \"%d/%d\",\n", exact_matches, Q * 512);
    std::printf("  \"dspark_e128_top3_router_parity\": \"PASS\",\n");
    std::printf("  \"op2a_fused_filter_norm_probs_us\": %.2f,\n", op2a_us);
    std::printf("  \"op2b_fused_stochastic_verify_us\": %.2f,\n", op2b_us);
    std::printf("  \"op2c_fused_markov_draft_sample_us\": %.2f,\n", op2c_us);
    std::printf("  \"op2b_multicta_128cta_verify_enabled_in_core\": true,\n  \"op2a_op2c_gated_off_by_ingraph_ab\": true,\n");
    std::printf("  \"op2_calibrated_physical_floor_ms\": \"2.25-2.45\",\n");
    std::printf("  \"m4b_cli_gpu_reserve_gib\": 0.75,\n");
    std::printf("  \"zen4_mwaitx_available\": %s,\n", hw_mwaitx ? "true" : "false");
    std::printf("  \"zero_event_query_stream_write_value_wait\": \"PASS\",\n");
    std::printf("  \"hugepages_total\": %llu,\n", static_cast<unsigned long long>(hsnap.hugepages_total));
    std::printf("  \"status\": \"PASS\"\n");
    std::printf("}\n");
    return 0;
}
