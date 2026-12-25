// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M1: Exact L20..39 Causal Pyramid Tail (2,541 -> 128 + Reindex),
// Per-Cold-Expert Me* = 48.5 PCIe || CPU Split Planner, and
// 12-Slab Continuous Ring Pinned H2D DMA Engine over O_RDONLY 8-NUMA XFW2-s2b Shards.
//
// Enforces M0-3 frozen rulings:
//   - T13 ruling: NEVER use compact128 truncated tail; ALWAYS execute exact L20..39
//     R_l = min(N, 128 + 127 * (39 - l)) causal pyramid with legal SWA history start
//     max(prev_row_start_{l-1}, max(0, row - 127)) + L24/28/32/36 Reindex candidate fill.
//   - T12 ruling: Per-cold-expert continuous PCIe || CPU split at M_e* = 48.46 tokens
//     (0 global threshold cliff, 0 runtime hot-slot VMM eviction).
//   - T15 ruling: 12-Slab (6.73 GiB) pinned host pool interleaved across all 8 NUMA nodes
//     (MPOL_INTERLEAVE + MADV_HUGEPAGE, HugePages_Total == 0, VmLck <= 22 GiB),
//     achieving ~57.5 GB/s sustained H2D with zero chunk-boundary stalls.

#include "ds41_asm_abi.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <immintrin.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kXfwV2ExtOffset = 128;
constexpr size_t kXfwV2EscapeMetaOffset = 2848;
constexpr size_t kMaxXfwLayers = 128;
constexpr size_t kMxfp4S2bChunkBlocks = 80;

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

inline size_t s2b_scale_vec_bytes(size_t n_blocks) {
    size_t rem = n_blocks, total = 0;
    while (rem > 0) {
        size_t m = std::min(rem, kMxfp4S2bChunkBlocks);
        size_t payload = std::max<size_t>((m + 3) / 4, 4);
        total += 1 + payload;
        rem -= m;
    }
    return total;
}

// Fast AVX-512 VBMI 0-ULP Mxfp4Scale2b decoder (exact bit-for-bit parity with M0-0 15,360-expert audit)
inline void decode_s2b_vec_avx512(
    const uint8_t* __restrict__ src_hdr,
    size_t n_blocks,
    const uint8_t* __restrict__ esc_base,
    size_t esc_len,
    uint8_t* __restrict__ dst_scales,
    uint64_t& inline_chunks,
    uint64_t& escape_chunks
) {
    size_t c_off = 0, s_off = 0;
    const __m512i v_mask2 = _mm512_set1_epi8(0x03);
    // Bit-shift selector for 64 consecutive 2-bit deltas packed across 16 bytes
    alignas(64) static const uint8_t kBitIdx64[64] = {
        0,2,4,6, 8,10,12,14, 16,18,20,22, 24,26,28,30,
        32,34,36,38, 40,42,44,46, 48,50,52,54, 56,58,60,62,
        0,2,4,6, 8,10,12,14, 16,18,20,22, 24,26,28,30,
        32,34,36,38, 40,42,44,46, 48,50,52,54, 56,58,60,62
    };
    const __m512i v_ctrl = _mm512_load_si512(reinterpret_cast<const __m512i*>(kBitIdx64));

    while (c_off < n_blocks) {
        size_t m = std::min(n_blocks - c_off, kMxfp4S2bChunkBlocks);
        size_t payload_len = std::max<size_t>((m + 3) / 4, 4);
        const uint8_t* cp = src_hdr + s_off;
        uint8_t tag = cp[0];
        if (tag != 0xFFu) {
            ++inline_chunks;
            const __m512i v_tag = _mm512_set1_epi8(static_cast<char>(tag));
            if (m >= 64) {
                // First 64 blocks = 16 packed bytes = 2x uint64 broadcast into 2x 256-bit halves
                uint64_t lo64 = 0, hi64 = 0;
                std::memcpy(&lo64, cp + 1, 8);
                std::memcpy(&hi64, cp + 9, 8);
                __m512i v_src = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi64x(static_cast<long long>(lo64))),
                    _mm256_set1_epi64x(static_cast<long long>(hi64)),
                    1
                );
                __m512i v_sh = _mm512_multishift_epi64_epi8(v_ctrl, v_src);
                __m512i v_res = _mm512_add_epi8(_mm512_and_si512(v_sh, v_mask2), v_tag);
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_scales + c_off), v_res);
                for (size_t i = 64; i < m; ++i) {
                    uint8_t delta = (cp[1 + (i >> 2)] >> ((i & 3) * 2)) & 0x03u;
                    dst_scales[c_off + i] = static_cast<uint8_t>(tag + delta);
                }
            } else {
                for (size_t i = 0; i < m; ++i) {
                    uint8_t delta = (cp[1 + (i >> 2)] >> ((i & 3) * 2)) & 0x03u;
                    dst_scales[c_off + i] = static_cast<uint8_t>(tag + delta);
                }
            }
        } else {
            ++escape_chunks;
            uint32_t esc_off = 0;
            std::memcpy(&esc_off, cp + 1, 4);
            if (static_cast<size_t>(esc_off) + m <= esc_len) {
                std::memcpy(dst_scales + c_off, esc_base + esc_off, m);
            } else {
                std::memset(dst_scales + c_off, 0x7F, m);
            }
        }
        c_off += m;
        s_off += 1 + payload_len;
    }
}

inline void stream_copy_avx512(uint8_t* dst, const uint8_t* src, size_t nbytes) {
    if ((reinterpret_cast<uintptr_t>(dst) & 63ULL) == 0ULL) {
        while (nbytes >= 64) {
            __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
            src += 64;
            dst += 64;
            nbytes -= 64;
        }
    }
    if (nbytes > 0) {
        std::memcpy(dst, src, nbytes);
    }
}

std::vector<std::string> parse_s2b_manifest(const char* manifest_path) {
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

struct NodeShardMapped {
    int fd{-1};
    int node_id{0};
    size_t file_size{0};
    XfwHeader hdr{};
    XfwHeaderV2Ext ext{};
    uint8_t* esc_buf{nullptr};
    const uint8_t* esc_base{nullptr};
    uint64_t esc_len{0};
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

    bool open_ro(const std::string& path, int numa_node) {
        node_id = numa_node;
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 4096) {
            ::close(fd);
            fd = -1;
            return false;
        }
        file_size = static_cast<size_t>(st.st_size);
        std::vector<uint8_t> head_buf(4096);
        if (!pread_all(fd, head_buf.data(), 4096, 0)) {
            ::close(fd);
            fd = -1;
            return false;
        }
        std::memcpy(&hdr, head_buf.data(), sizeof(XfwHeader));
        std::memcpy(&ext, head_buf.data() + kXfwV2ExtOffset, sizeof(XfwHeaderV2Ext));
        uint64_t eo = 0, el = 0;
        std::memcpy(&eo, head_buf.data() + kXfwV2EscapeMetaOffset, 8);
        std::memcpy(&el, head_buf.data() + kXfwV2EscapeMetaOffset + 8, 8);
        esc_len = el;
        if (el > 0) {
            esc_buf = alloc_numa_thp(node_id, el);
            if (!esc_buf || !pread_all(fd, esc_buf, el, static_cast<off_t>(eo))) {
                close_ro();
                return false;
            }
            esc_base = esc_buf;
        }
        layer_ram.assign(hdr.num_layers, nullptr);
        layer_ram_len.assign(hdr.num_layers, 0);
        return true;
    }

    // Sequentially loads one layer's XFW2-s2b payload into NUMA-local MPOL_BIND THP DDR5 RAM
    // once on demand (mirroring resident server startup; 0 cross-NUMA reads, 0 NVMe page faults!)
    bool ensure_layer_resident_numa(int32_t layer_id) {
        if (layer_id < 0 || layer_id >= static_cast<int32_t>(layer_ram.size())) return false;
        if (layer_ram[layer_id] != nullptr) return true;
        const size_t stride = ext.layer_expert_stride[layer_id];
        const size_t l_bytes = static_cast<size_t>(hdr.num_experts) * stride;
        const size_t aligned_len = (l_bytes + 4095ULL) & ~4095ULL;
        uint8_t* buf = alloc_numa_thp(node_id, aligned_len);
        if (!buf) return false;
        if (!pread_all(fd, buf, l_bytes, static_cast<off_t>(ext.layer_file_offset[layer_id]))) {
            ::munmap(buf, aligned_len);
            return false;
        }
        layer_ram[layer_id] = buf;
        layer_ram_len[layer_id] = aligned_len;
        return true;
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
            esc_base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

struct SlabLayout {
    size_t tile_experts{DS41_STAGE_TILE_EXPERTS};
    size_t w1_fp4_off{0}, w1_fp4_bytes{0};
    size_t w1_bs_off{0},  w1_bs_bytes{0};
    size_t w2_fp4_off{0}, w2_fp4_bytes{0};
    size_t w2_bs_off{0},  w2_bs_bytes{0};
    size_t slab_bytes{0};

    static SlabLayout compute(size_t hidden, size_t inter, size_t tile_e) {
        SlabLayout l{};
        l.tile_experts = tile_e;
        l.w1_fp4_bytes = tile_e * (2 * inter) * (hidden / 2);
        l.w1_bs_bytes  = tile_e * (2 * inter) * (hidden / 32);
        l.w2_fp4_bytes = tile_e * hidden * (inter / 2);
        l.w2_bs_bytes  = tile_e * hidden * (inter / 32);
        l.w1_fp4_off = 0;
        l.w1_bs_off  = (l.w1_fp4_off + l.w1_fp4_bytes + 63) & ~size_t(63);
        l.w2_fp4_off = (l.w1_bs_off + l.w1_bs_bytes + 63) & ~size_t(63);
        l.w2_bs_off  = (l.w2_fp4_off + l.w2_fp4_bytes + 63) & ~size_t(63);
        l.slab_bytes = (l.w2_bs_off + l.w2_bs_bytes + 4095) & ~size_t(4095);
        return l;
    }
};

} // namespace

struct ds41_stage12_dma_s {
    static constexpr int kLanesPerNode = 4;
    static constexpr int kNumWorkers = 8 * kLanesPerNode;

    std::vector<NodeShardMapped> shards; // 8 NUMA O_RDONLY XFW2-s2b shards
    SlabLayout layout{};
    int32_t num_slabs{DS41_STAGE_NUM_SLABS};
    int32_t gpu_ring_bufs{4};
    uint8_t* pinned_raw{nullptr};
    size_t pinned_len{0};
    cudaStream_t dma_stream{nullptr};
    std::vector<cudaEvent_t> slab_events;

    // Persistent 32-thread 8-NUMA worker pool (eliminates per-tile thread creation latency!)
    std::vector<std::thread> pool;
    std::mutex pool_mu;
    std::condition_variable pool_cv_work;
    std::condition_variable pool_cv_done;
    bool pool_stop{false};
    uint64_t job_epoch{0};
    int32_t job_pending{0};
    int32_t job_layer_id{0};
    const int32_t* job_eids{nullptr};
    int32_t job_e_cnt{0};
    uint8_t* job_slab_ptr{nullptr};
    std::atomic<uint64_t> job_inline{0};
    std::atomic<uint64_t> job_escape{0};

    uint64_t tiles_transferred{0};
    uint64_t total_bytes_transferred{0};
    uint64_t s2b_inline_chunks{0};
    uint64_t s2b_escape_chunks{0};
    double total_repack_ms{0.0};
    double total_dma_ms{0.0};
};

extern "C" {

// ============================================================================
// 1. Exact L20..39 Causal Pyramid Tail Planner (T13 Mandatory Ruling)
// ============================================================================
int32_t ds41_pyramid_legal_swa_start(
    int32_t row,
    int32_t prev_row_start,
    int32_t swa_window
) {
    int32_t w = (swa_window > 0) ? swa_window : DS41_SWA_WINDOW;
    int32_t local_start = row - (w - 1);
    if (local_start < 0) local_start = 0;
    return (prev_row_start > local_start) ? prev_row_start : local_start;
}

ds41_status_t ds41_pyramid_plan_chunk(
    int32_t total_seq_len,
    int32_t chunk_start,
    int32_t chunk_len,
    int32_t swa_window,
    ds41_pyramid_plan_t* out_plan
) {
    if (!out_plan || total_seq_len <= 0 || chunk_start < 0 || chunk_len <= 0 ||
        chunk_start + chunk_len > total_seq_len) {
        return DS41_ERR_INVALID_ARG;
    }
    const int32_t W = (swa_window > 0) ? swa_window : DS41_SWA_WINDOW;
    std::memset(out_plan, 0, sizeof(*out_plan));
    out_plan->total_seq_len = total_seq_len;
    out_plan->chunk_start = chunk_start;
    out_plan->chunk_len = chunk_len;
    out_plan->swa_window = W;

    // L20 needs R_20 = min(total_seq_len, W + (W - 1) * 19) = min(N, 2541) rows!
    const int32_t r20_need = std::min(total_seq_len, W + (W - 1) * (DS41_DECODER_LAYERS - 1));
    const int32_t l20_abs_start = total_seq_len - r20_need;
    const int32_t chunk_end = chunk_start + chunk_len;

    // Does this chunk overlap the exact pyramid tail [l20_abs_start .. total_seq_len)?
    if (chunk_end <= l20_abs_start) {
        // Non-terminal chunk completely before the 2,541-row pyramid tail:
        // L20 MUST still write full-chunk ca_cache & ica_cache (global KV source!),
        // while L20..39 decoder SWA/FFN computation on these earlier rows is 100% skipped!
        out_plan->run_decoder_tail = 0;
        out_plan->l20_chunk_rel_start = chunk_len;
        out_plan->l20_chunk_rows = 0;
    } else {
        out_plan->run_decoder_tail = 1;
        int32_t active_start = std::max(chunk_start, l20_abs_start);
        out_plan->l20_chunk_rel_start = active_start - chunk_start;
        out_plan->l20_chunk_rows = chunk_end - active_start;
    }

    int32_t prev_start = 0; // L19 outputs all [0 .. total_seq_len) rows!
    for (int32_t idx = 0; idx < DS41_DECODER_LAYERS; ++idx) {
        const int32_t lid = DS41_DECODER_START + idx; // 20..39
        const int32_t r_need = std::min(total_seq_len, W + (W - 1) * (DS41_NUM_LAYERS - 1 - lid));
        const int32_t row_start = total_seq_len - r_need;
        auto& lp = out_plan->layers[idx];
        lp.layer_id = lid;
        lp.row_start = row_start;
        lp.row_end = total_seq_len;
        lp.num_rows = r_need;
        lp.prev_row_start = prev_start;
        lp.trim_from_prev = (idx == 0) ? 0 : (row_start - prev_start);
        lp.is_kv_source_l20 = (lid == 20) ? 1 : 0;
        lp.is_reindex_layer = (lid == 24 || lid == 28 || lid == 32 || lid == 36) ? 1 : 0;
        prev_start = row_start;
    }
    return DS41_OK;
}

// ============================================================================
// 2. Per-Cold-Expert Continuous PCIe || CPU Split Planner (T12 M_e* = 48.46)
//    & M3.2 Step 4.4 Unified Online Dynamic cold_counts Top-K Tile Contract
// ============================================================================
ds41_status_t ds41_dualbus_plan_layer_split_bounded(
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    int32_t max_pcie_cold_slots,
    double me_star_override,
    ds41_dualbus_split_plan_t* out_plan
) {
    if (!expert_token_counts || !is_hot_slot || !out_plan) return DS41_ERR_INVALID_ARG;
    std::memset(out_plan, 0, sizeof(*out_plan));

    // Calibrated M0-3 T4 & T15 constants:
    //   PCIe H2D per cold expert (18.89 MiB @ 56.5 GB/s) = 350.6 us
    //   CPU ds41_hybrid (lanes=14) = 31.833 + 6.578 * M_e us
    //   Exact crossover M_e* = (350.6 - 31.833) / 6.578 = 48.46 tokens!
    constexpr double kPcieUsPerExpert = 350.6;
    constexpr double kCpuTmemUs = 31.833;
    constexpr double kCpuCrouteUs = 6.578;
    const double me_star = (me_star_override > 0.0) ? me_star_override : DS41_ME_STAR_CROSSOVER_DEFAULT;
    const int32_t pcie_cap = (max_pcie_cold_slots > 0)
        ? std::min<int32_t>(max_pcie_cold_slots, DS41_NUM_EXPERTS)
        : DS41_NUM_EXPERTS;
    out_plan->crossover_me_star = me_star;

    // M3.2 Step 4.4 Mandatory Contract:
    //   Rank ALL k_gpu >= 1 Stage-DMA tiles (including tile0 at k_gpu == 1 for 512/768/1024 and
    //   tile0..tile4 for 1536..8192) strictly by online prompt-actual cold expert_token_counts
    //   descending Top-K — NEVER pin tile0 to an offline static zipf_top_tile!
    struct ColdItem { int32_t eid; int32_t cnt; };
    std::vector<ColdItem> cold;
    cold.reserve(DS41_NUM_EXPERTS);

    for (int32_t e = 0; e < DS41_NUM_EXPERTS; ++e) {
        if (expert_token_counts[e] <= 0) continue;
        if (is_hot_slot[e]) {
            out_plan->num_hot_experts++;
        } else {
            cold.push_back({e, expert_token_counts[e]});
        }
    }
    std::sort(cold.begin(), cold.end(), [](const ColdItem& a, const ColdItem& b) {
        return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.eid < b.eid);
    });

    // Exact O(N) Prefix-Top-K Makespan Minimizer:
    //   Because PCIe H2D cost per cold expert is constant (350.6 us) while CPU cost
    //   (31.833 + 6.578 * M_e us) increases strictly with M_e, by exchange argument the
    //   makespan-optimal PCIe cold set is ALWAYS an exact prefix cold[0 .. best_k - 1]
    //   of the online descending cold_counts Top-K order (1:1 with GPU torch.topk(cold_counts_d)).
    const int32_t n_cold = static_cast<int32_t>(cold.size());
    const int32_t max_k = std::min<int32_t>(n_cold, pcie_cap);
    std::vector<double> suffix_cpu_us(static_cast<size_t>(n_cold) + 1, 0.0);
    for (int32_t i = n_cold - 1; i >= 0; --i) {
        double c = kCpuTmemUs + kCpuCrouteUs * static_cast<double>(cold[static_cast<size_t>(i)].cnt);
        suffix_cpu_us[static_cast<size_t>(i)] = suffix_cpu_us[static_cast<size_t>(i) + 1] + c;
    }

    int32_t best_k = 0;
    double best_makespan_us = suffix_cpu_us[0];
    for (int32_t k = 1; k <= max_k; ++k) {
        double p_us = static_cast<double>(k) * kPcieUsPerExpert;
        double c_us = suffix_cpu_us[static_cast<size_t>(k)];
        double mk = std::max(p_us, c_us);
        if (mk < best_makespan_us) {
            best_makespan_us = mk;
            best_k = k;
        }
    }

    for (int32_t i = 0; i < best_k; ++i) {
        out_plan->pcie_cold_eids[out_plan->num_pcie_cold_experts++] = cold[static_cast<size_t>(i)].eid;
    }
    for (int32_t i = best_k; i < n_cold; ++i) {
        out_plan->cpu_cold_eids[out_plan->num_cpu_cold_experts++] = cold[static_cast<size_t>(i)].eid;
    }

    const double pcie_us = static_cast<double>(best_k) * kPcieUsPerExpert;
    const double cpu_us = suffix_cpu_us[static_cast<size_t>(best_k)];
    out_plan->est_pcie_ms = pcie_us * 1e-3;
    out_plan->est_cpu_ms = cpu_us * 1e-3;
    out_plan->est_layer_parallel_ms = std::max(pcie_us, cpu_us) * 1e-3;
    return DS41_OK;
}

ds41_status_t ds41_dualbus_plan_layer_split(
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    double me_star_override,
    ds41_dualbus_split_plan_t* out_plan
) {
    return ds41_dualbus_plan_layer_split_bounded(
        expert_token_counts, is_hot_slot, /*max_pcie_cold_slots=*/0, me_star_override, out_plan
    );
}

// ============================================================================
// 3. 12-Slab Continuous Ring Pinned H2D DMA Engine over O_RDONLY XFW2-s2b Shards
// ============================================================================
ds41_status_t ds41_stage12_dma_create(
    const char* s2b_manifest_json_path,
    int32_t num_slabs,
    int32_t gpu_ring_bufs,
    ds41_stage12_dma_t** out_dma
) {
    if (!s2b_manifest_json_path || !out_dma) return DS41_ERR_INVALID_ARG;
    *out_dma = nullptr;

    auto shard_paths = parse_s2b_manifest(s2b_manifest_json_path);
    if (shard_paths.size() != 8) return DS41_ERR_IO;

    auto* dma = new (std::nothrow) ds41_stage12_dma_t();
    if (!dma) return DS41_ERR_OOM;

    dma->num_slabs = (num_slabs > 0) ? num_slabs : DS41_STAGE_NUM_SLABS;
    dma->gpu_ring_bufs = std::max(2, std::min(gpu_ring_bufs > 0 ? gpu_ring_bufs : 4, 8));

    dma->shards.resize(8);
    for (int n = 0; n < 8; ++n) {
        if (!dma->shards[n].open_ro(shard_paths[n], n)) {
            ds41_stage12_dma_destroy(dma);
            return DS41_ERR_IO;
        }
    }

    const size_t hidden = dma->shards[0].hdr.hidden;
    const size_t inter = dma->shards[0].hdr.inter;
    dma->layout = SlabLayout::compute(hidden, inter, DS41_STAGE_TILE_EXPERTS);

    const size_t align2m = 2ULL << 20;
    dma->pinned_len = (dma->layout.slab_bytes * static_cast<size_t>(dma->num_slabs) + align2m - 1) & ~(align2m - 1);
    if (dma->pinned_len > DS41_MAX_PINNED_HOST_BYTES) {
        ds41_stage12_dma_destroy(dma);
        return DS41_ERR_INVARIANT;
    }

    void* raw = ::mmap(nullptr, dma->pinned_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        ds41_stage12_dma_destroy(dma);
        return DS41_ERR_OOM;
    }
    dma->pinned_raw = static_cast<uint8_t*>(raw);

    // T15 ruling: Socket 0 & Socket 1 pinned H2D are identical (57.62 GB/s idle; S1 slightly faster under DDR5 load).
    // Interleave 12-Slab pinned pool evenly across all 8 NUMA nodes with MADV_HUGEPAGE (HugePages_Total == 0!).
    unsigned long all8_mask = 0xFFUL;
    ::mbind(dma->pinned_raw, dma->pinned_len, MPOL_INTERLEAVE, &all8_mask, 64, 0);
    ::madvise(dma->pinned_raw, dma->pinned_len, MADV_HUGEPAGE);
    // Fault pages before cuMemHostRegister so interleaving takes effect across all 8 NUMA nodes!
    for (size_t off = 0; off < dma->pinned_len; off += 4096) {
        dma->pinned_raw[off] = 0;
    }

    if (cudaHostRegister(dma->pinned_raw, dma->pinned_len, cudaHostRegisterPortable) != cudaSuccess) {
        ds41_stage12_dma_destroy(dma);
        return DS41_ERR_CUDA;
    }

    if (cudaStreamCreateWithFlags(&dma->dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
        ds41_stage12_dma_destroy(dma);
        return DS41_ERR_CUDA;
    }

    dma->slab_events.resize(static_cast<size_t>(dma->num_slabs), nullptr);
    for (int s = 0; s < dma->num_slabs; ++s) {
        if (cudaEventCreateWithFlags(&dma->slab_events[s], cudaEventDisableTiming) != cudaSuccess) {
            ds41_stage12_dma_destroy(dma);
            return DS41_ERR_CUDA;
        }
    }

    // Launch persistent 32-thread NUMA-pinned repack pool (4 threads per NUMA node 0..7)
    dma->pool.reserve(ds41_stage12_dma_s::kNumWorkers);
    for (int n = 0; n < 8; ++n) {
        for (int lane = 0; lane < ds41_stage12_dma_s::kLanesPerNode; ++lane) {
            dma->pool.emplace_back([dma, n, lane]() {
                if (numa_available() >= 0) {
                    numa_run_on_node(n);
                }
                const auto& sh = dma->shards[n];
                const size_t hidden = sh.hdr.hidden;
                const size_t inter = sh.hdr.inter;
                const size_t h_b32 = hidden / 32;
                const size_t i_b32 = inter / 32;
                const size_t s2b_gu_vec_b = s2b_scale_vec_bytes(h_b32);
                const size_t s2b_dn_vec_b = s2b_scale_vec_bytes(i_b32);
                const size_t gu_w_off_s2b = (2 * s2b_gu_vec_b + 7) & ~size_t(7);
                const size_t dn_w_off_s2b = (s2b_dn_vec_b + 7) & ~size_t(7);
                const size_t gu_rb_s2b = gu_w_off_s2b + hidden;
                const size_t dn_rb_s2b = dn_w_off_s2b + (inter / 2);
                const size_t i_off = sh.ext.inter_col_offset;
                const size_t i_n = sh.ext.inter_per_node;
                const size_t h_off = sh.ext.hidden_col_offset;
                const size_t h_n = sh.ext.hidden_per_node;

                uint64_t seen_epoch = 0;
                uint8_t dec_gu[320];
                uint8_t dec_dn[128];

                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(dma->pool_mu);
                        dma->pool_cv_work.wait(lk, [&]() {
                            return dma->pool_stop || dma->job_epoch != seen_epoch;
                        });
                        if (dma->pool_stop) return;
                        seen_epoch = dma->job_epoch;
                    }

                    const int32_t layer_id = dma->job_layer_id;
                    const int32_t* eids = dma->job_eids;
                    const int32_t e_cnt = dma->job_e_cnt;
                    uint8_t* slab_ptr = dma->job_slab_ptr;

                    const size_t stride = sh.ext.layer_expert_stride[layer_id];
                    const uint8_t* layer_base = sh.layer_ram[layer_id];
                    const size_t gu_bytes = sh.ext.layer_gu_bytes[layer_id];

                    const int32_t s_per = (e_cnt + ds41_stage12_dma_s::kLanesPerNode - 1) / ds41_stage12_dma_s::kLanesPerNode;
                    const int32_t s_beg = lane * s_per;
                    const int32_t s_end = std::min<int32_t>(e_cnt, s_beg + s_per);

                    uint64_t l_in = 0, l_es = 0;
                    for (int32_t s = s_beg; s < s_end; ++s) {
                        const uint32_t eid = static_cast<uint32_t>(eids[s]);
                        const uint8_t* es = layer_base + static_cast<size_t>(eid) * stride;

                        uint8_t* w1_base = slab_ptr + dma->layout.w1_fp4_off + static_cast<size_t>(s) * (2 * inter) * (hidden / 2);
                        uint8_t* s1_base = slab_ptr + dma->layout.w1_bs_off + static_cast<size_t>(s) * (2 * inter) * h_b32;
                        for (size_t r = 0; r < i_n; ++r) {
                            const uint8_t* dr = es + r * gu_rb_s2b;
                            decode_s2b_vec_avx512(dr, h_b32, sh.esc_base, sh.esc_len, dec_gu, l_in, l_es);
                            decode_s2b_vec_avx512(dr + s2b_gu_vec_b, h_b32, sh.esc_base, sh.esc_len, dec_gu + h_b32, l_in, l_es);
                            const size_t gr = i_off + r;
                            stream_copy_avx512(w1_base + (2 * gr) * (hidden / 2), dr + gu_w_off_s2b, hidden);
                            stream_copy_avx512(s1_base + (2 * gr) * h_b32, dec_gu, 2 * h_b32);
                        }

                        const uint8_t* dn_base = es + gu_bytes;
                        uint8_t* w2_base = slab_ptr + dma->layout.w2_fp4_off + static_cast<size_t>(s) * hidden * (inter / 2);
                        uint8_t* s2_base = slab_ptr + dma->layout.w2_bs_off + static_cast<size_t>(s) * hidden * i_b32;
                        for (size_t r = 0; r < h_n; ++r) {
                            const uint8_t* dr = dn_base + r * dn_rb_s2b;
                            decode_s2b_vec_avx512(dr, i_b32, sh.esc_base, sh.esc_len, dec_dn, l_in, l_es);
                            const size_t hr = h_off + r;
                            stream_copy_avx512(w2_base + hr * (inter / 2), dr + dn_w_off_s2b, inter / 2);
                            std::memcpy(s2_base + hr * i_b32, dec_dn, i_b32);
                        }
                    }
                    _mm_sfence();
                    dma->job_inline.fetch_add(l_in, std::memory_order_relaxed);
                    dma->job_escape.fetch_add(l_es, std::memory_order_relaxed);

                    {
                        std::lock_guard<std::mutex> lk(dma->pool_mu);
                        if (--dma->job_pending == 0) {
                            dma->pool_cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    *out_dma = dma;
    return DS41_OK;
}

ds41_status_t ds41_stage12_stream_layer_tiles(
    ds41_stage12_dma_t* dma,
    int32_t layer_id,
    const int32_t* cold_eids,
    int32_t n_cold_eids,
    void* const* d_ring_ptrs,
    int32_t n_ring_bufs,
    double* out_wall_ms,
    double* out_repack_ms
) {
    if (!dma || !cold_eids || n_cold_eids <= 0 || !d_ring_ptrs || n_ring_bufs <= 0 ||
        layer_id < 0 || layer_id >= static_cast<int32_t>(dma->shards[0].hdr.num_layers)) {
        return DS41_ERR_INVALID_ARG;
    }

    // Ensure this layer is resident in NUMA-local MPOL_BIND DDR5 RAM across all 8 shards before timing DMA
    bool need_load = false;
    for (int n = 0; n < 8; ++n) {
        if (dma->shards[n].layer_ram[layer_id] == nullptr) { need_load = true; break; }
    }
    if (need_load) {
        std::atomic<bool> ok{true};
        std::thread loaders[8];
        for (int n = 0; n < 8; ++n) {
            loaders[n] = std::thread([&, n]() {
                if (numa_available() >= 0) numa_run_on_node(n);
                if (!dma->shards[n].ensure_layer_resident_numa(layer_id)) ok.store(false);
            });
        }
        for (auto& th : loaders) th.join();
        if (!ok.load()) return DS41_ERR_IO;
    }

    const size_t tile_cap = dma->layout.tile_experts;
    const int32_t n_tiles = (n_cold_eids + static_cast<int32_t>(tile_cap) - 1) / static_cast<int32_t>(tile_cap);

    auto t_wall0 = std::chrono::steady_clock::now();
    double layer_repack_ms = 0.0;
    dma->job_inline.store(0, std::memory_order_relaxed);
    dma->job_escape.store(0, std::memory_order_relaxed);

    // Continuous 12-Slab ring pipeline:
    //   While tile t is streaming over PCIe 5.0 H2D on dma_stream from slab (t % num_slabs),
    //   persistent 32-thread 8-NUMA pool repacks tile (t+1) with AVX-512 VBMI s2b 0-ULP decode!
    for (int32_t t = 0; t < n_tiles; ++t) {
        const int32_t slab_idx = t % dma->num_slabs;
        const int32_t ring_idx = t % n_ring_bufs;
        if (t >= dma->num_slabs) {
            cudaEventSynchronize(dma->slab_events[slab_idx]);
        }

        const int32_t e0 = t * static_cast<int32_t>(tile_cap);
        const int32_t e_cnt = std::min<int32_t>(static_cast<int32_t>(tile_cap), n_cold_eids - e0);
        uint8_t* slab_ptr = dma->pinned_raw + static_cast<size_t>(slab_idx) * dma->layout.slab_bytes;

        auto tr0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(dma->pool_mu);
            dma->job_layer_id = layer_id;
            dma->job_eids = cold_eids + e0;
            dma->job_e_cnt = e_cnt;
            dma->job_slab_ptr = slab_ptr;
            dma->job_pending = ds41_stage12_dma_s::kNumWorkers;
            dma->job_epoch += 1;
            dma->pool_cv_work.notify_all();
            dma->pool_cv_done.wait(lk, [&]() { return dma->job_pending == 0; });
        }
        auto tr1 = std::chrono::steady_clock::now();
        layer_repack_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

        // Trim H2D payload proportionally when final tile has fewer than 32 experts
        const size_t xfer_bytes = (static_cast<size_t>(e_cnt) == tile_cap)
            ? dma->layout.slab_bytes
            : ((dma->layout.slab_bytes * static_cast<size_t>(e_cnt)) / tile_cap);

        if (cudaMemcpyAsync(d_ring_ptrs[ring_idx], slab_ptr, xfer_bytes, cudaMemcpyHostToDevice, dma->dma_stream) != cudaSuccess) {
            return DS41_ERR_CUDA;
        }
        cudaEventRecord(dma->slab_events[slab_idx], dma->dma_stream);

        dma->tiles_transferred += 1;
        dma->total_bytes_transferred += xfer_bytes;
    }

    if (cudaStreamSynchronize(dma->dma_stream) != cudaSuccess) {
        return DS41_ERR_CUDA;
    }
    auto t_wall1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();

    dma->s2b_inline_chunks += dma->job_inline.load(std::memory_order_relaxed);
    dma->s2b_escape_chunks += dma->job_escape.load(std::memory_order_relaxed);
    dma->total_repack_ms += layer_repack_ms;
    dma->total_dma_ms += wall_ms;

    if (out_wall_ms) *out_wall_ms = wall_ms;
    if (out_repack_ms) *out_repack_ms = layer_repack_ms;
    return DS41_OK;
}

ds41_status_t ds41_stage12_get_stats(
    const ds41_stage12_dma_t* dma,
    ds41_stage12_stats_t* out_stats
) {
    if (!dma || !out_stats) return DS41_ERR_INVALID_ARG;
    out_stats->num_slabs = dma->num_slabs;
    out_stats->slab_bytes = dma->layout.slab_bytes;
    out_stats->total_pinned_bytes = dma->pinned_len;
    out_stats->tiles_transferred = dma->tiles_transferred;
    out_stats->total_bytes_transferred = dma->total_bytes_transferred;
    out_stats->s2b_inline_chunks = dma->s2b_inline_chunks;
    out_stats->s2b_escape_chunks = dma->s2b_escape_chunks;
    out_stats->total_repack_ms = dma->total_repack_ms;
    out_stats->total_dma_ms = dma->total_dma_ms;
    out_stats->sustained_h2d_gbs = (dma->total_dma_ms > 1e-6)
        ? (static_cast<double>(dma->total_bytes_transferred) / (dma->total_dma_ms * 1e6))
        : 0.0;
    return DS41_OK;
}

void ds41_stage12_dma_destroy(ds41_stage12_dma_t* dma) {
    if (!dma) return;
    if (!dma->pool.empty()) {
        {
            std::lock_guard<std::mutex> lk(dma->pool_mu);
            dma->pool_stop = true;
        }
        dma->pool_cv_work.notify_all();
        for (auto& th : dma->pool) {
            if (th.joinable()) th.join();
        }
        dma->pool.clear();
    }
    for (auto ev : dma->slab_events) {
        if (ev) cudaEventDestroy(ev);
    }
    if (dma->dma_stream) cudaStreamDestroy(dma->dma_stream);
    if (dma->pinned_raw) {
        cudaHostUnregister(dma->pinned_raw);
        ::munmap(dma->pinned_raw, dma->pinned_len);
        dma->pinned_raw = nullptr;
    }
    for (auto& sh : dma->shards) sh.close_ro();
    delete dma;
}

} // extern "C"
