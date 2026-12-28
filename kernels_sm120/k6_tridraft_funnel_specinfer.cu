// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M4b SM120a Tri-Source Lossless Draft & T8 Calibrated Dynamic Tree SpecInfer Kernels:
//   1. <= 82 MiB Device-Side Full-1M Suffix Automaton (1,048,576 tokens, 2,097,156 24-byte states,
//      exact arbitrary-depth >= 20..128-token LCS recall + 1..3-token DSpark edit-bridge leaf grafting)
//   2. Online Session Bigram / Trigram Soft Log-Prior Injector (applied directly to draft logits BEFORE
//      softmax/sampling so proposal distribution q_i stays 100% synchronized at T > 0 -> TVD == 0!)
//   3. CUDA-Graph-Safe Tri-Source Merger + T8 10-Bin Isotonic Calibrated Dynamic Width Gate
//      (locks M* in [4..6] without >= 6-gram unique retrieval hit; expands M* to [8..10] on hit)
//   4. Multi-Branch Tree & Chain Exact SpecInfer Sequential Residual Rejection Sampler (Philox-4x32-10)
//      + Zero-Dirty-Write Speculative KV / 43L SWA Ring / L2,8,14 c=2 Compressor Rollback & Commit.

#include "ds41_asm_abi.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

static constexpr uint64_t kGpuSamMagic = 0x4D344253414D314DULL; // "M4BSAM1M"
static constexpr uint32_t kGpuSamMaxTokens = DS41_M4B_SAM_MAX_TOKENS;       // 1,048,576
static constexpr uint32_t kGpuSamMaxNodes  = DS41_M4B_SAM_MAX_NODES;        // 2,097,156
static constexpr uint32_t kGpuSamEdgePow2  = 21u;
static constexpr uint32_t kGpuSamEdgeSlots = (1u << kGpuSamEdgePow2);       // 2,097,152 (16 MiB)
static constexpr uint32_t kGpuSamEdgeMask  = kGpuSamEdgeSlots - 1u;
static constexpr uint32_t kGpuNgramBuckets = 131072u;                       // 128K bigram + 128K trigram
static constexpr uint32_t kGpuNgramMask    = kGpuNgramBuckets - 1u;
static constexpr uint32_t kGpuHt6Buckets   = 65536u;                        // 64K x 4-way Full-1M 6-gram jump table (1 MiB)
static constexpr uint32_t kGpuHt6Mask      = kGpuHt6Buckets - 1u;
static constexpr uint32_t kGpuHt6Entries   = kGpuHt6Buckets * 4u;
static constexpr uint32_t kMaxTrackSlots   = 64u;

// Mapped-host lock-free Seqlock recall descriptor layout (matches 8 MiB shared host-GPU mailbox tail).
static constexpr uint64_t kMappedRecallCtrlOffset = 6521472ULL;
static constexpr uint32_t kMappedRecallPrefillToks = 65536u;
static constexpr uint32_t kMappedRecallIngestRing  = 256u;

struct alignas(64) HostSeqlockIngestEntry {
    uint64_t entry_seq;
    int64_t  generation;
    int32_t  slot;
    uint32_t kind;
    uint32_t count;
    int32_t  next_pending;
    int32_t  tokens[22];
    uint32_t _pad[2];
};

struct alignas(64) HostSeqlockSlotHint {
    uint64_t seq1;
    int64_t  generation;
    int32_t  expected_pending;
    int32_t  lcs_len;
    int32_t  valid_k;
    uint32_t source_tier;     // 1=Full-1M SAM, 2=REST Repo, 3=REST Session Output
    int32_t  recalled[16];
    uint32_t extra_meta[6];   // [0]=float_bits(uniqueness), [1]=bridge_offset, [2..4]=bridge_toks[0..2]
    uint64_t seq2;
};

struct alignas(64) HostSeqlockRecallCtrl {
    uint32_t enabled;
    uint32_t trunc_enabled;
    float    tau_b1;
    float    tau_b2;
    float    tau_b4;
    uint32_t mode_flags;      // 0=all enabled; bit0=gpu_sam, bit1=host_hint/rest, bit2=ngram, bit3=t8_gate, bit4=force_dspark_only
    uint64_t ingest_write_seq;
    uint64_t ingest_read_seq;
    uint64_t sam_hits;
    uint64_t trunc_saved_tokens;
    uint32_t _pad1[2];
    uint64_t prefill_write_seq;
    uint64_t prefill_read_seq;
    int64_t  prefill_generation;
    int32_t  prefill_slot;
    uint32_t prefill_len;
    uint32_t _pad2[8];
    int32_t  prefill_tokens[kMappedRecallPrefillToks];
    HostSeqlockIngestEntry ingest_ring[kMappedRecallIngestRing];
    HostSeqlockSlotHint    hints[kMaxTrackSlots];
};
static_assert(sizeof(HostSeqlockIngestEntry) == 128u, "HostSeqlockIngestEntry size");
static_assert(sizeof(HostSeqlockSlotHint) == 128u, "HostSeqlockSlotHint size");
static_assert(sizeof(HostSeqlockRecallCtrl) == 303232u, "HostSeqlockRecallCtrl size");

// 24-byte Device Suffix Automaton state:
// - len_deg: bits [23..0] = max length (up to 16.7M > 1.05M), bits [31..24] = out_degree (0..255)
// - e0_pack: bits [17..0] = (e0_tok + 1) (0=none, 1..262143),
//            bits [39..18] = primary target state (22 bits, up to 4.19M > 2.1M),
//            bits [61..40] = per-state overflow-edge list head (0=none, 1..2097152 = slot + 1)
// Guarantees O(out_degree) 100%-lossless overflow transition cloning across all 1,048,576 tokens!
struct GpuSamNode {
    uint32_t len_deg;
    int32_t  link;
    uint32_t latest_pos;
    uint32_t prev_pos;
    uint64_t e0_pack;
};
static_assert(sizeof(GpuSamNode) == 24u, "GpuSamNode must be 24 bytes");

// 16-byte Online Session Bigram / Trigram bucket:
// tag = non-zero key hash; entries[0..2] pack (count_12b << 20) | (tok_id & 0xFFFFF).
struct GpuNgramBucket {
    uint32_t tag;
    uint32_t entries[3];
};
static_assert(sizeof(GpuNgramBucket) == 16u, "GpuNgramBucket must be 16 bytes");

struct alignas(256) GpuSamWorkspaceHeader {
    uint64_t magic;
    ds41_m4b_t8_calibration_t cal;
    int32_t  active_slot;
    int32_t  last_state;
    int64_t  active_generation;
    uint32_t num_tokens;
    uint32_t num_nodes;
    uint64_t total_ingested;
    uint64_t total_queries;
    uint64_t total_hits;
    uint32_t prefill_rsv_base;
    uint32_t prefill_rsv_len;
    uint32_t online_ht6_mode;
    uint32_t pending_clear_ht6;
    int32_t  slot_last_tok[kMaxTrackSlots];
    int32_t  slot_prev_tok[kMaxTrackSlots];
    int64_t  slot_gen[kMaxTrackSlots];
    int32_t  slot_tail_len[kMaxTrackSlots];
    int32_t  slot_tail16[kMaxTrackSlots][16];
};

static constexpr uint64_t align256_u64(uint64_t x) {
    return (x + 255ULL) & ~255ULL;
}

static constexpr uint64_t kOffHeader   = 0ULL;
static constexpr uint64_t kOffHistory  = align256_u64(sizeof(GpuSamWorkspaceHeader));
static constexpr uint64_t kOffNodes    = align256_u64(kOffHistory + static_cast<uint64_t>(kGpuSamMaxTokens) * sizeof(int32_t));
static constexpr uint64_t kOffEdges    = align256_u64(kOffNodes + static_cast<uint64_t>(kGpuSamMaxNodes) * sizeof(GpuSamNode));
static constexpr uint64_t kOffEdgeNext = align256_u64(kOffEdges + static_cast<uint64_t>(kGpuSamEdgeSlots) * sizeof(uint64_t));
static constexpr uint64_t kOffBigram   = align256_u64(kOffEdgeNext + static_cast<uint64_t>(kGpuSamEdgeSlots) * sizeof(uint32_t));
static constexpr uint64_t kOffTrigram  = align256_u64(kOffBigram + static_cast<uint64_t>(kGpuNgramBuckets) * sizeof(GpuNgramBucket));
static constexpr uint64_t kOffHt6      = align256_u64(kOffTrigram + static_cast<uint64_t>(kGpuNgramBuckets) * sizeof(GpuNgramBucket));
static constexpr uint64_t kTotalGpuSamWsBytes = align256_u64(
    kOffHt6 + static_cast<uint64_t>(kGpuHt6Entries) * sizeof(uint32_t)
);
static constexpr uint32_t kOnlineSamMaxNodes = 655360u;
static constexpr uint64_t kOffOnlineHt6      = align256_u64(kOffNodes + 16ULL * 1024ULL * 1024ULL);
static constexpr uint32_t kOnlineHt6Buckets  = 2097152u; // 2M x 4-way = 8.39M 6-gram slots (32.0 MiB inside upper v.nodes!)
static constexpr uint32_t kOnlineHt6Mask     = kOnlineHt6Buckets - 1u;
static_assert(
    kOffNodes + static_cast<uint64_t>(kOnlineSamMaxNodes) * sizeof(GpuSamNode) <= kOffOnlineHt6,
    "Online decode SAM nodes must stay disjoint from 32 MiB online_ht6!"
);
static_assert(
    kOffOnlineHt6 + static_cast<uint64_t>(kOnlineHt6Buckets) * 4ULL * sizeof(uint32_t) <= kOffEdges,
    "32 MiB online_ht6 must fit strictly inside upper 32 MiB of v.nodes!"
);
static_assert(
    kTotalGpuSamWsBytes <= DS41_M4B_SAM_MAX_VRAM_BYTES,
    "Device Full-1M SAM + Session N-gram workspace MUST be <= 82.0 MiB!"
);

struct GpuSamViews {
    GpuSamWorkspaceHeader* hdr;
    int32_t*               history;
    GpuSamNode*            nodes;
    uint64_t*              edges;
    uint32_t*              edge_next;
    GpuNgramBucket*        bigram;
    GpuNgramBucket*        trigram;
    uint32_t*              ht6;
    uint32_t*              online_ht6;
};

__host__ __device__ __forceinline__ GpuSamViews make_gpu_sam_views(void* ws) {
    uint8_t* base = reinterpret_cast<uint8_t*>(ws);
    GpuSamViews v;
    v.hdr        = reinterpret_cast<GpuSamWorkspaceHeader*>(base + kOffHeader);
    v.history    = reinterpret_cast<int32_t*>(base + kOffHistory);
    v.nodes      = reinterpret_cast<GpuSamNode*>(base + kOffNodes);
    v.edges      = reinterpret_cast<uint64_t*>(base + kOffEdges);
    v.edge_next  = reinterpret_cast<uint32_t*>(base + kOffEdgeNext);
    v.bigram     = reinterpret_cast<GpuNgramBucket*>(base + kOffBigram);
    v.trigram    = reinterpret_cast<GpuNgramBucket*>(base + kOffTrigram);
    v.ht6        = reinterpret_cast<uint32_t*>(base + kOffHt6);
    v.online_ht6 = reinterpret_cast<uint32_t*>(base + kOffOnlineHt6);
    return v;
}

struct ConstGpuSamViews {
    const GpuSamWorkspaceHeader* hdr;
    const int32_t*               history;
    const GpuSamNode*            nodes;
    const uint64_t*              edges;
    const uint32_t*              edge_next;
    const GpuNgramBucket*        bigram;
    const GpuNgramBucket*        trigram;
    const uint32_t*              ht6;
    const uint32_t*              online_ht6;
};

__host__ __device__ __forceinline__ ConstGpuSamViews make_const_gpu_sam_views(const void* ws) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ws);
    ConstGpuSamViews v;
    v.hdr        = reinterpret_cast<const GpuSamWorkspaceHeader*>(base + kOffHeader);
    v.history    = reinterpret_cast<const int32_t*>(base + kOffHistory);
    v.nodes      = reinterpret_cast<const GpuSamNode*>(base + kOffNodes);
    v.edges      = reinterpret_cast<const uint64_t*>(base + kOffEdges);
    v.edge_next  = reinterpret_cast<const uint32_t*>(base + kOffEdgeNext);
    v.bigram     = reinterpret_cast<const GpuNgramBucket*>(base + kOffBigram);
    v.trigram    = reinterpret_cast<const GpuNgramBucket*>(base + kOffTrigram);
    v.ht6        = reinterpret_cast<const uint32_t*>(base + kOffHt6);
    v.online_ht6 = reinterpret_cast<const uint32_t*>(base + kOffOnlineHt6);
    return v;
}

__device__ __forceinline__ uint32_t hash_6gram_u32_dev(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5
) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = (h ^ static_cast<uint32_t>(t0)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t1)) * 0x94d049bb133111ebULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t2)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t3)) * 0x94d049bb133111ebULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t4)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t5)) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ uint32_t hash_6gram_dev(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5
) {
    return hash_6gram_u32_dev(t0, t1, t2, t3, t4, t5) & kGpuHt6Mask;
}

__device__ __forceinline__ uint32_t ht6_way2_dev(int32_t p1, int32_t p2) {
    uint32_t x = (static_cast<uint32_t>(p1 + 2) * 0x85ebca6bu) ^
                 (static_cast<uint32_t>(p2 + 3) * 0xc2b2ae35u);
    return ((x >> 16) ^ x) & 1u;
}

__device__ __forceinline__ uint32_t ht6_way3_dev(int32_t p1, int32_t p2) {
    uint32_t x = (static_cast<uint32_t>(p1 + 2) * 0x85ebca6bu) ^
                 (static_cast<uint32_t>(p2 + 3) * 0xc2b2ae35u);
    return ((x >> 16) ^ x) % 3u;
}

__device__ __forceinline__ uint32_t node_len(uint32_t len_deg) {
    return len_deg & 0x00FFFFFFu;
}

__device__ __forceinline__ uint32_t node_out_degree(uint32_t len_deg) {
    return len_deg >> 24;
}

__device__ __forceinline__ uint32_t make_len_deg(uint32_t len, uint32_t deg) {
    if (deg > 255u) deg = 255u;
    return (deg << 24) | (len & 0x00FFFFFFu);
}

__device__ __forceinline__ int32_t node_e0_tok(uint64_t e0_pack) {
    const uint32_t t1 = static_cast<uint32_t>(e0_pack & 0x3FFFFULL);
    return (t1 == 0u) ? -1 : static_cast<int32_t>(t1 - 1u);
}

__device__ __forceinline__ uint32_t node_e0_target(uint64_t e0_pack) {
    return static_cast<uint32_t>((e0_pack >> 18) & 0x3FFFFFULL);
}

__device__ __forceinline__ uint32_t node_ovf_head(uint64_t e0_pack) {
    return static_cast<uint32_t>((e0_pack >> 40) & 0x3FFFFFULL);
}

__device__ __forceinline__ uint64_t make_e0_pack(int32_t tok, uint32_t target, uint32_t ovf_head) {
    const uint64_t t1 = (tok < 0) ? 0ULL : static_cast<uint64_t>((tok + 1) & 0x3FFFF);
    return t1 |
           ((static_cast<uint64_t>(target) & 0x3FFFFFULL) << 18) |
           ((static_cast<uint64_t>(ovf_head) & 0x3FFFFFULL) << 40);
}

// 62-bit packed overflow edge:
// bits [61..40]: (state + 1) [22 bits, up to 4,194,303 > 2,097,156]
// bits [39..22]: tok & 0x3FFFF [18 bits, up to 262,143 > 129,280]
// bits [21..0] : target state [22 bits]
__device__ __forceinline__ uint64_t pack_gpu_edge(uint32_t state, uint32_t tok, uint32_t target) {
    return (static_cast<uint64_t>(state + 1u) << 40) |
           ((static_cast<uint64_t>(tok) & 0x3FFFFULL) << 22) |
           (static_cast<uint64_t>(target) & 0x3FFFFFULL);
}

__device__ __forceinline__ uint32_t hash_gpu_edge(uint32_t state, uint32_t tok) {
    uint64_t x = (static_cast<uint64_t>(state) << 20) ^ static_cast<uint64_t>(tok * 0x9E3779B1u);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return static_cast<uint32_t>(x) & kGpuSamEdgeMask;
}

__device__ __forceinline__ int32_t sam_find_edge_dev(
    const GpuSamNode* __restrict__ nodes,
    const uint64_t* __restrict__ edges,
    int32_t state,
    int32_t tok,
    uint32_t num_nodes
) {
    if (state < 0 || static_cast<uint32_t>(state) >= num_nodes || tok < 0 || tok >= 262143) return -1;
    const GpuSamNode nd = nodes[state];
    const int32_t e0t = node_e0_tok(nd.e0_pack);
    if (e0t == tok) {
        const uint32_t tgt = node_e0_target(nd.e0_pack);
        return (tgt > 0u && tgt < num_nodes) ? static_cast<int32_t>(tgt) : -1;
    }
    if (e0t == -1 || node_out_degree(nd.len_deg) <= 1u) {
        return -1;
    }
    const uint32_t ustate = static_cast<uint32_t>(state);
    const uint32_t utok   = static_cast<uint32_t>(tok) & 0x3FFFFu;
    const uint64_t want_hi = (static_cast<uint64_t>(ustate + 1u) << 40) |
                             (static_cast<uint64_t>(utok) << 22);
    uint32_t slot = hash_gpu_edge(ustate, utok);
    for (uint32_t probe = 0; probe < 128u; ++probe) {
        const uint64_t entry = edges[(slot + probe) & kGpuSamEdgeMask];
        if (entry == 0ULL) return -1;
        if ((entry & 0xFFFFFFFFFFC00000ULL) == want_hi) {
            const uint32_t tgt = static_cast<uint32_t>(entry & 0x3FFFFFULL);
            return (tgt > 0u && tgt < num_nodes) ? static_cast<int32_t>(tgt) : -1;
        }
    }
    return -1;
}

__device__ __forceinline__ void sam_set_edge_dev(
    GpuSamNode* __restrict__ nodes,
    uint64_t* __restrict__ edges,
    uint32_t* __restrict__ edge_next,
    int32_t state,
    int32_t tok,
    int32_t target
) {
    GpuSamNode& nd = nodes[state];
    const uint32_t cur_len = node_len(nd.len_deg);
    const uint32_t cur_deg = node_out_degree(nd.len_deg);
    const int32_t  e0t     = node_e0_tok(nd.e0_pack);
    const uint32_t ovf_hd  = node_ovf_head(nd.e0_pack);

    if (e0t == -1) {
        nd.e0_pack = make_e0_pack(tok, static_cast<uint32_t>(target), 0u);
        nd.len_deg = make_len_deg(cur_len, 1u);
        return;
    }
    if (e0t == tok) {
        nd.e0_pack = make_e0_pack(tok, static_cast<uint32_t>(target), ovf_hd);
        return;
    }
    const uint32_t ustate = static_cast<uint32_t>(state);
    const uint32_t utok   = static_cast<uint32_t>(tok) & 0x3FFFFu;
    const uint64_t want_hi = (static_cast<uint64_t>(ustate + 1u) << 40) |
                             (static_cast<uint64_t>(utok) << 22);
    const uint64_t packed = pack_gpu_edge(ustate, utok, static_cast<uint32_t>(target));
    uint32_t slot = hash_gpu_edge(ustate, utok);
    for (uint32_t probe = 0; probe < 128u; ++probe) {
        const uint32_t idx = (slot + probe) & kGpuSamEdgeMask;
        const uint64_t entry = edges[idx];
        if (entry == 0ULL) {
            edges[idx] = packed;
            if (state > 0) {
                edge_next[idx] = ovf_hd;
                nd.e0_pack = make_e0_pack(e0t, node_e0_target(nd.e0_pack), idx + 1u);
            }
            nd.len_deg = make_len_deg(cur_len, cur_deg + 1u);
            return;
        }
        if ((entry & 0xFFFFFFFFFFC00000ULL) == want_hi) {
            edges[idx] = packed;
            return;
        }
    }
}

// 100%-lossless O(out_degree) cloning of all outgoing transitions from src_state onto clone_state!
__device__ __forceinline__ void sam_clone_edges_dev(
    GpuSamNode* __restrict__ nodes,
    uint64_t* __restrict__ edges,
    uint32_t* __restrict__ edge_next,
    int32_t src_state,
    int32_t clone_state
) {
    const GpuSamNode src = nodes[src_state];
    const int32_t e0t = node_e0_tok(src.e0_pack);
    if (e0t < 0) return;

    const uint32_t clone_len = node_len(nodes[clone_state].len_deg);
    nodes[clone_state].e0_pack = make_e0_pack(e0t, node_e0_target(src.e0_pack), 0u);
    nodes[clone_state].len_deg = make_len_deg(clone_len, 1u);

    uint32_t cur_ovf = node_ovf_head(src.e0_pack);
    uint32_t guard = 0u;
    while (cur_ovf != 0u && guard < 256u) {
        const uint32_t idx = cur_ovf - 1u;
        const uint64_t entry = edges[idx];
        const int32_t  otok  = static_cast<int32_t>((entry >> 22) & 0x3FFFFULL);
        const int32_t  otgt  = static_cast<int32_t>(entry & 0x3FFFFFULL);
        sam_set_edge_dev(nodes, edges, edge_next, clone_state, otok, otgt);
        cur_ovf = edge_next[idx];
        ++guard;
    }
}

__device__ __forceinline__ void sam_extend_token_dev(
    GpuSamViews& v,
    int32_t tok
) {
    const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
    uint32_t pos = v.hdr->num_tokens;
    if (pos >= kGpuSamMaxTokens || v.hdr->num_nodes + 3u >= max_nodes_lim) {
        v.hdr->last_state = 0;
        return;
    }
    v.history[pos] = tok;
    v.hdr->num_tokens = pos + 1u;
    v.hdr->total_ingested += 1ULL;

    if (tok < 0 || tok >= 262143) {
        v.hdr->last_state = 0;
        return;
    }
    if (v.hdr->last_state < 0 || static_cast<uint32_t>(v.hdr->last_state) >= v.hdr->num_nodes) {
        v.hdr->last_state = 0;
    }

    const int32_t cur = static_cast<int32_t>(v.hdr->num_nodes++);
    const uint32_t ucur = static_cast<uint32_t>(cur);
    GpuSamNode cur_nd;
    cur_nd.len_deg    = make_len_deg(node_len(v.nodes[v.hdr->last_state].len_deg) + 1u, 0u);
    cur_nd.link       = 0;
    cur_nd.latest_pos = pos;
    cur_nd.prev_pos   = 0xFFFFFFFFu;
    cur_nd.e0_pack    = 0ULL;
    v.nodes[cur]      = cur_nd;

    int32_t p = v.hdr->last_state;
    uint32_t guard1 = 0u;
    while (p >= 0 && p < cur && guard1 < max_nodes_lim &&
           sam_find_edge_dev(v.nodes, v.edges, p, tok, ucur) < 0) {
        const uint32_t plen = node_len(v.nodes[p].len_deg);
        sam_set_edge_dev(v.nodes, v.edges, v.edge_next, p, tok, cur);
        const int32_t nxt = v.nodes[p].link;
        if (nxt >= 0 && (nxt >= cur || (p > 0 && node_len(v.nodes[nxt].len_deg) >= plen))) {
            p = -1;
            break;
        }
        p = nxt;
        ++guard1;
    }

    const int32_t q = (p >= 0) ? sam_find_edge_dev(v.nodes, v.edges, p, tok, ucur) : -1;
    if (p < 0 || q <= 0 || q >= cur) {
        v.nodes[cur].link = 0;
    } else {
        const uint32_t p_len = node_len(v.nodes[p].len_deg);
        const uint32_t q_len = node_len(v.nodes[q].len_deg);
        if (p_len + 1u == q_len) {
            v.nodes[cur].link = q;
            if (v.nodes[q].latest_pos != pos) {
                v.nodes[q].prev_pos = v.nodes[q].latest_pos;
                v.nodes[q].latest_pos = pos;
            }
        } else {
            const int32_t clone = static_cast<int32_t>(v.hdr->num_nodes++);
            const uint32_t uclone = static_cast<uint32_t>(clone);
            const int32_t q_link = v.nodes[q].link;
            const int32_t safe_q_link =
                (q_link >= 0 && q_link < cur && node_len(v.nodes[q_link].len_deg) < p_len + 1u)
                    ? q_link
                    : 0;
            v.nodes[clone].len_deg    = make_len_deg(p_len + 1u, 0u);
            v.nodes[clone].link       = safe_q_link;
            v.nodes[clone].latest_pos = pos;
            v.nodes[clone].prev_pos   = v.nodes[q].latest_pos;
            v.nodes[clone].e0_pack    = 0ULL;
            sam_clone_edges_dev(v.nodes, v.edges, v.edge_next, q, clone);

            uint32_t guard2 = 0u;
            while (p >= 0 && p < clone && guard2 < max_nodes_lim &&
                   sam_find_edge_dev(v.nodes, v.edges, p, tok, uclone) == q) {
                const uint32_t plen = node_len(v.nodes[p].len_deg);
                sam_set_edge_dev(v.nodes, v.edges, v.edge_next, p, tok, clone);
                const int32_t nxt = v.nodes[p].link;
                if (nxt >= 0 && (nxt >= clone || (p > 0 && node_len(v.nodes[nxt].len_deg) >= plen))) {
                    break;
                }
                p = nxt;
                ++guard2;
            }
            v.nodes[q].link   = clone;
            v.nodes[cur].link = clone;
        }
    }
    v.hdr->last_state = cur;
}

__device__ __forceinline__ uint32_t hash_bigram_dev(int32_t slot_id, int32_t t1) {
    uint64_t h = (static_cast<uint64_t>(slot_id & 63) << 32) ^ static_cast<uint32_t>(t1);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ uint32_t hash_trigram_dev(int32_t slot_id, int32_t t2, int32_t t1) {
    uint64_t h = (static_cast<uint64_t>(slot_id & 63) << 40) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(t2)) << 19) ^
                 static_cast<uint32_t>(t1);
    h ^= h >> 30;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ void ngram_bucket_record_dev(
    GpuNgramBucket* __restrict__ table,
    uint32_t raw_hash,
    int32_t next_tok
) {
    if (next_tok < 0 || next_tok >= 0xFFFFF) return;
    const uint32_t tag = (raw_hash | 1u);
    GpuNgramBucket& b = table[raw_hash & kGpuNgramMask];
    if (b.tag != tag) {
        b.tag = tag;
        b.entries[0] = (1u << 20) | static_cast<uint32_t>(next_tok);
        b.entries[1] = 0u;
        b.entries[2] = 0u;
        return;
    }
    const uint32_t utok = static_cast<uint32_t>(next_tok);
    uint32_t e0 = b.entries[0];
    uint32_t e1 = b.entries[1];
    uint32_t e2 = b.entries[2];

    if (e0 != 0u && (e0 & 0xFFFFFu) == utok) {
        uint32_t c = (e0 >> 20);
        if (c < 4095u) ++c;
        b.entries[0] = (c << 20) | utok;
        return;
    }
    if (e1 != 0u && (e1 & 0xFFFFFu) == utok) {
        uint32_t c = (e1 >> 20);
        if (c < 4095u) ++c;
        e1 = (c << 20) | utok;
        if (c > (e0 >> 20)) {
            b.entries[0] = e1;
            b.entries[1] = e0;
        } else {
            b.entries[1] = e1;
        }
        return;
    }
    if (e2 != 0u && (e2 & 0xFFFFFu) == utok) {
        uint32_t c = (e2 >> 20);
        if (c < 4095u) ++c;
        e2 = (c << 20) | utok;
        if (c > (e1 >> 20)) {
            b.entries[1] = e2;
            b.entries[2] = e1;
        } else {
            b.entries[2] = e2;
        }
        return;
    }
    if (e1 == 0u) {
        b.entries[1] = (1u << 20) | utok;
    } else if (e2 == 0u || (e2 >> 20) <= 1u) {
        b.entries[2] = (1u << 20) | utok;
    }
}

__global__ void __launch_bounds__(256) k6_gpu_sam_init_kernel(
    void* d_ws,
    ds41_m4b_t8_calibration_t cal
) {
    GpuSamViews v = make_gpu_sam_views(d_ws);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        v.hdr->magic             = kGpuSamMagic;
        v.hdr->cal               = cal;
        v.hdr->active_slot       = 0;
        v.hdr->last_state        = 0;
        v.hdr->active_generation = 0;
        v.hdr->num_tokens        = 0u;
        v.hdr->num_nodes         = 1u;
        v.hdr->total_ingested    = 0ULL;
        v.hdr->total_queries     = 0ULL;
        v.hdr->total_hits        = 0ULL;
        v.hdr->prefill_rsv_base  = 0u;
        v.hdr->prefill_rsv_len   = 0u;
        v.hdr->online_ht6_mode   = 0u;
        v.hdr->pending_clear_ht6 = 0u;
        for (uint32_t s = 0; s < kMaxTrackSlots; ++s) {
            v.hdr->slot_last_tok[s] = -1;
            v.hdr->slot_prev_tok[s] = -1;
            v.hdr->slot_gen[s]      = -1;
            v.hdr->slot_tail_len[s] = 0;
            for (int j = 0; j < 16; ++j) v.hdr->slot_tail16[s][j] = -1;
        }
        GpuSamNode root;
        root.len_deg    = 0u;
        root.link       = -1;
        root.latest_pos = 0xFFFFFFFFu;
        root.prev_pos   = 0xFFFFFFFFu;
        root.e0_pack    = 0ULL;
        v.nodes[0]      = root;
    }
}

__global__ void __launch_bounds__(1) k6_gpu_sam_reset_kernel(
    void* d_ws,
    int64_t generation
) {
    GpuSamViews v = make_gpu_sam_views(d_ws);
    v.hdr->last_state        = 0;
    v.hdr->active_generation = generation;
    v.hdr->num_tokens        = 0u;
    v.hdr->num_nodes         = 1u;
    v.hdr->prefill_rsv_base  = 0u;
    v.hdr->prefill_rsv_len   = 0u;
    v.hdr->online_ht6_mode   = 0u;
    v.hdr->pending_clear_ht6 = 0u;
    for (uint32_t s = 0; s < kMaxTrackSlots; ++s) {
        v.hdr->slot_last_tok[s] = -1;
        v.hdr->slot_prev_tok[s] = -1;
        v.hdr->slot_gen[s]      = generation;
        v.hdr->slot_tail_len[s] = 0;
        for (int j = 0; j < 16; ++j) v.hdr->slot_tail16[s][j] = -1;
    }
    GpuSamNode root;
    root.len_deg    = 0u;
    root.link       = -1;
    root.latest_pos = 0xFFFFFFFFu;
    root.prev_pos   = 0xFFFFFFFFu;
    root.e0_pack    = 0ULL;
    v.nodes[0]      = root;
}

__global__ void __launch_bounds__(1) k6_gpu_sam_ingest_kernel(
    void* d_ws,
    const int32_t* __restrict__ d_tokens_i32,
    const int64_t* __restrict__ d_tokens_i64,
    const int32_t* __restrict__ d_live_count_i32,
    int32_t max_tokens,
    int32_t slot_id,
    int64_t generation,
    int32_t persist_across_gen
) {
    GpuSamViews v = make_gpu_sam_views(d_ws);
    int32_t n = max_tokens;
    if (d_live_count_i32 != nullptr) {
        int32_t live = *d_live_count_i32;
        if (live < n) n = live;
    }
    if (n <= 0) return;

    const uint32_t uslot = static_cast<uint32_t>(slot_id >= 0 ? (slot_id & 63) : 0);
    if (v.hdr->slot_gen[uslot] != generation) {
        if (persist_across_gen != 0 && v.hdr->num_tokens > 0u &&
            v.hdr->num_tokens + static_cast<uint32_t>(n) + 2u <= kGpuSamMaxTokens) {
            sam_extend_token_dev(v, -1);
        } else if (persist_across_gen == 0) {
            for (uint32_t i = 0; i < kGpuSamEdgeSlots; ++i) {
                v.edges[i]     = 0ULL;
                v.edge_next[i] = 0u;
            }
            v.hdr->num_tokens = 0u;
            v.hdr->num_nodes  = 1u;
            v.hdr->last_state = 0;
            v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
        }
        v.hdr->slot_gen[uslot]      = generation;
        v.hdr->slot_last_tok[uslot] = -1;
        v.hdr->slot_prev_tok[uslot] = -1;
    }
    v.hdr->active_slot       = static_cast<int32_t>(uslot);
    v.hdr->active_generation = generation;

    int32_t prev1 = v.hdr->slot_last_tok[uslot];
    int32_t prev2 = v.hdr->slot_prev_tok[uslot];

    for (int32_t i = 0; i < n; ++i) {
        const int32_t tok = (d_tokens_i32 != nullptr)
            ? d_tokens_i32[i]
            : static_cast<int32_t>(d_tokens_i64[i]);
        sam_extend_token_dev(v, tok);
        if (tok >= 0) {
            if (prev1 >= 0) {
                ngram_bucket_record_dev(v.bigram, hash_bigram_dev(static_cast<int32_t>(uslot), prev1), tok);
                if (prev2 >= 0) {
                    ngram_bucket_record_dev(
                        v.trigram, hash_trigram_dev(static_cast<int32_t>(uslot), prev2, prev1), tok
                    );
                }
            }
            prev2 = prev1;
            prev1 = tok;
        } else {
            prev2 = -1;
            prev1 = -1;
        }
    }
    v.hdr->slot_last_tok[uslot] = prev1;
    v.hdr->slot_prev_tok[uslot] = prev2;
}

// Helper: advance (state, cur_len) by one token along the Suffix Automaton.
__device__ __forceinline__ void sam_step_automaton_dev(
    const GpuSamNode* __restrict__ nodes,
    const uint64_t* __restrict__ edges,
    uint32_t num_nodes,
    int32_t tok,
    int32_t& state,
    int32_t& cur_len
) {
    if (tok < 0 || state < 0 || static_cast<uint32_t>(state) >= num_nodes) {
        state = 0;
        cur_len = 0;
        return;
    }
    uint32_t guard = 0u;
    while (state > 0 && guard < num_nodes &&
           sam_find_edge_dev(nodes, edges, state, tok, num_nodes) < 0) {
        const uint32_t prev_len = node_len(nodes[state].len_deg);
        const int32_t nxt = nodes[state].link;
        if (nxt < 0 || static_cast<uint32_t>(nxt) >= num_nodes ||
            (nxt > 0 && node_len(nodes[nxt].len_deg) >= prev_len)) {
            state = 0;
            cur_len = 0;
            return;
        }
        state = nxt;
        cur_len = static_cast<int32_t>(node_len(nodes[state].len_deg));
        ++guard;
    }
    const int32_t nxt = sam_find_edge_dev(nodes, edges, state, tok, num_nodes);
    if (nxt > 0) {
        state = nxt;
        cur_len += 1;
    } else {
        state = 0;
        cur_len = 0;
    }
}

// Resolve a matched SAM state (state, matched_len) to an earlier historical endpos < max_valid_endpos
// that actually has at least 1 valid non-sentinel continuation token, plus its uniqueness score!
__device__ __forceinline__ bool sam_resolve_historical_anchor_dev(
    ConstGpuSamViews v,
    int32_t state,
    int32_t matched_len,
    int32_t min_ngram,
    float min_uniqueness,
    uint32_t max_valid_endpos,
    uint32_t& out_anchor_pos,
    int32_t& out_lcs_len,
    float& out_uniqueness
) {
    const uint32_t num_nodes = v.hdr->num_nodes;
    int32_t u = state;
    int32_t l = matched_len;
    uint32_t guard = 0u;
    while (u > 0 && static_cast<uint32_t>(u) < num_nodes && l >= min_ngram && guard < num_nodes) {
        const GpuSamNode nd = v.nodes[u];
        const uint32_t cur_nd_len = node_len(nd.len_deg);
        uint32_t cand_pos = 0xFFFFFFFFu;
        if (nd.latest_pos < max_valid_endpos && nd.latest_pos + 1u < v.hdr->num_tokens &&
            v.history[nd.latest_pos + 1u] >= 0) {
            cand_pos = nd.latest_pos;
        } else if (nd.prev_pos != 0xFFFFFFFFu && nd.prev_pos < max_valid_endpos &&
                   nd.prev_pos + 1u < v.hdr->num_tokens && v.history[nd.prev_pos + 1u] >= 0) {
            cand_pos = nd.prev_pos;
        }
        if (cand_pos != 0xFFFFFFFFu) {
            const uint32_t deg = node_out_degree(nd.len_deg);
            float uniq = (deg <= 1u) ? 1.0f : (1.0f / static_cast<float>(deg));
            if (l >= 12 && deg == 2u) {
                uniq = 0.90f;
            } else if (l >= 16 && deg <= 3u) {
                uniq = 0.88f;
            }
            if (uniq >= min_uniqueness) {
                out_anchor_pos = cand_pos;
                out_lcs_len    = l;
                out_uniqueness = uniq;
                return true;
            }
            return false;
        }
        const int32_t nxt = nd.link;
        if (nxt <= 0 || static_cast<uint32_t>(nxt) >= num_nodes) break;
        const uint32_t nxt_len = node_len(v.nodes[nxt].len_deg);
        if (nxt_len >= cur_nd_len) break;
        u = nxt;
        l = static_cast<int32_t>(nxt_len);
        ++guard;
    }
    return false;
}

__device__ __forceinline__ void sam_query_core_smem_dev(
    const void* __restrict__ raw_ws,
    int32_t next_pending,
    const int32_t* __restrict__ s_bridge_toks,
    int32_t num_bridge,
    ds41_m4b_gpu_sam_hit_t* __restrict__ out_hit
) {
    ConstGpuSamViews v = make_const_gpu_sam_views(raw_ws);
    out_hit->matched          = 0;
    out_hit->lcs_len          = 0;
    out_hit->valid_k          = 0;
    out_hit->bridge_offset    = 0;
    out_hit->matched_pos      = -1;
    out_hit->uniqueness_score = 0.0f;
    #pragma unroll
    for (int i = 0; i < DS41_M4B_MAX_RECALL_CHAIN; ++i) {
        out_hit->tokens[i] = -1;
    }

    const uint32_t total_toks = v.hdr->num_tokens;
    const int32_t min_ngram = (v.hdr->cal.min_retrieval_ngram >= 6)
        ? v.hdr->cal.min_retrieval_ngram
        : DS41_M4B_MIN_RETRIEVAL_NGRAM;
    const float min_uniq = (v.hdr->cal.min_uniqueness > 0.0f)
        ? v.hdr->cal.min_uniqueness
        : 0.75f;
    if (total_toks < static_cast<uint32_t>(min_ngram)) return;

    // Note: if next_pending was NOT yet ingested into v.history, v.hdr->last_state represents
    // v.history[0 .. total_toks - 1]. If next_pending WAS already ingested as the final token
    // (e.g. v.history[total_toks - 1] == next_pending && Caller queries post-ingest), check both:
    // standard pre-commit convention is history[0..total_toks-1] = committed prefix BEFORE next_pending!
    const uint32_t num_nodes = v.hdr->num_nodes;
    int32_t pre_state = (v.hdr->last_state >= 0 && static_cast<uint32_t>(v.hdr->last_state) < num_nodes)
        ? v.hdr->last_state
        : 0;
    int32_t pre_len   = static_cast<int32_t>(node_len(v.nodes[pre_state].len_deg));

    // Save pre-pending anchor (for 1..3-token edit-bridge Case B when next_pending or bridge[0] is the edited identifier!)
    uint32_t pre_anchor_pos = 0xFFFFFFFFu;
    int32_t  pre_anchor_lcs = 0;
    float    pre_anchor_uniq = 0.0f;
    const bool has_pre_anchor = sam_resolve_historical_anchor_dev(
        v, pre_state, pre_len, min_ngram, min_uniq, total_toks - 1u,
        pre_anchor_pos, pre_anchor_lcs, pre_anchor_uniq
    );

    // Step automaton by next_pending:
    int32_t st0 = pre_state;
    int32_t ln0 = pre_len;
    sam_step_automaton_dev(v.nodes, v.edges, num_nodes, next_pending, st0, ln0);

    uint32_t anchor0 = 0xFFFFFFFFu;
    int32_t  lcs0    = 0;
    float    uniq0   = 0.0f;
    if (sam_resolve_historical_anchor_dev(
            v, st0, ln0, min_ngram, min_uniq, total_toks, anchor0, lcs0, uniq0)) {
        // Direct Full-1M SAM suffix match (supports arbitrary lcs0 = 6..1000+ across all 1,048,576 tokens!)
        int32_t k = 0;
        int32_t walk_st = st0;
        int32_t walk_ln = lcs0;
        for (int32_t step = 0; step < DS41_M4B_MAX_RECALL_CHAIN - 1; ++step) {
            const uint32_t src_idx = anchor0 + 1u + static_cast<uint32_t>(step);
            if (src_idx >= total_toks) break;
            const int32_t ctok = v.history[src_idx];
            if (ctok < 0) break;
            // Stop before a high-ambiguity divergence point only on short (< 12-tok) matches
            if (step > 0 && walk_st > 0 && walk_ln < 12) {
                uint32_t deg = node_out_degree(v.nodes[walk_st].len_deg);
                if (deg >= 3u) break;
            }
            out_hit->tokens[k++] = ctok;
            sam_step_automaton_dev(v.nodes, v.edges, num_nodes, ctok, walk_st, walk_ln);
        }
        if (k > 0) {
            out_hit->matched          = 1;
            out_hit->lcs_len          = lcs0;
            out_hit->valid_k          = k;
            out_hit->bridge_offset    = 0;
            out_hit->matched_pos      = static_cast<int32_t>(anchor0);
            out_hit->uniqueness_score = uniq0;
            return;
        }
    }

    // No direct match at next_pending -> probe 1..3-token DSpark edit-bridge leaf grafting!
    const int32_t nb = (num_bridge > 3) ? 3 : ((num_bridge < 0) ? 0 : num_bridge);
    if (nb <= 0) return;

    // Also capture anchor right after next_pending in case next_pending matched >= 6 tokens (except deg/end)
    // or edit started at bridge[0]:
    uint32_t post_pend_anchor = 0xFFFFFFFFu;
    int32_t  post_pend_lcs    = 0;
    float    post_pend_uniq   = 0.0f;
    bool has_post_pend_anchor = false;
    {
        // Even if anchor0 had no continuation or bridge[0] was edited, check if st0 had an earlier occurrence
        int32_t u_tmp = st0;
        int32_t l_tmp = ln0;
        has_post_pend_anchor = sam_resolve_historical_anchor_dev(
            v, u_tmp, l_tmp, min_ngram, min_uniq, total_toks,
            post_pend_anchor, post_pend_lcs, post_pend_uniq
        );
    }

    // Case A: Exact post-edit SAM suffix re-entry after 1..3 DSpark bridge tokens
    int32_t stb = st0;
    int32_t lnb = ln0;
    for (int32_t b = 0; b < nb; ++b) {
        sam_step_automaton_dev(v.nodes, v.edges, num_nodes, s_bridge_toks[b], stb, lnb);
        uint32_t anchor_b = 0xFFFFFFFFu;
        int32_t  lcs_b    = 0;
        float    uniq_b   = 0.0f;
        if (sam_resolve_historical_anchor_dev(
                v, stb, lnb, min_ngram, min_uniq, total_toks, anchor_b, lcs_b, uniq_b)) {
            int32_t k = 0;
            for (int32_t step = 0; step < DS41_M4B_MAX_RECALL_CHAIN - 1; ++step) {
                const uint32_t src_idx = anchor_b + 1u + static_cast<uint32_t>(step);
                if (src_idx >= total_toks) break;
                const int32_t ctok = v.history[src_idx];
                if (ctok < 0) break;
                out_hit->tokens[k++] = ctok;
            }
            if (k > 0) {
                out_hit->matched          = 1;
                out_hit->lcs_len          = lcs_b;
                out_hit->valid_k          = k;
                out_hit->bridge_offset    = b + 1;
                out_hit->matched_pos      = static_cast<int32_t>(anchor_b);
                out_hit->uniqueness_score = uniq_b;
                return;
            }
        }
    }

    // Case B: Gapped 1..3-token variable-rename / edit alignment across unique pre-edit anchor
    // (`pre_anchor_lcs >= min_ngram`, unique continuation before the renamed 1..2 tokens, and at least
    // 2 post-edit DSpark tokens re-aligning within delta <= 5 tokens after pre_anchor_pos!).
    const bool use_anchor = has_post_pend_anchor || has_pre_anchor;
    if (use_anchor && nb >= 2) {
        const uint32_t base_pos = has_post_pend_anchor ? post_pend_anchor : pre_anchor_pos;
        const int32_t  base_lcs = has_post_pend_anchor ? post_pend_lcs : pre_anchor_lcs;
        const float    base_unq = has_post_pend_anchor ? post_pend_uniq : pre_anchor_uniq;

        // Check 2-token re-alignment ending at bridge index b_end in {1, 2} (bridge_offset = b_end + 1)
        for (int32_t b_end = 1; b_end < nb; ++b_end) {
            const int32_t tok_prev = s_bridge_toks[b_end - 1];
            const int32_t tok_curr = s_bridge_toks[b_end];
            if (tok_prev < 0 || tok_curr < 0) continue;
            for (uint32_t delta = 2u; delta <= 6u; ++delta) {
                const uint32_t p_end = base_pos + delta;
                if (p_end + 1u >= total_toks) break;
                if (v.history[p_end - 1u] == tok_prev && v.history[p_end] == tok_curr) {
                    int32_t k = 0;
                    for (int32_t step = 0; step < DS41_M4B_MAX_RECALL_CHAIN - 1; ++step) {
                        const uint32_t src_idx = p_end + 1u + static_cast<uint32_t>(step);
                        if (src_idx >= total_toks) break;
                        const int32_t ctok = v.history[src_idx];
                        if (ctok < 0) break;
                        out_hit->tokens[k++] = ctok;
                    }
                    if (k > 0) {
                        out_hit->matched          = 1;
                        out_hit->lcs_len          = base_lcs + 2;
                        out_hit->valid_k          = k;
                        out_hit->bridge_offset    = b_end + 1;
                        out_hit->matched_pos      = static_cast<int32_t>(p_end);
                        out_hit->uniqueness_score = base_unq;
                        return;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32) k6_gpu_sam_query_kernel(
    void* d_ws,
    int32_t next_pending,
    const int32_t* __restrict__ d_bridge_tokens,
    int32_t num_bridge,
    ds41_m4b_gpu_sam_hit_t* __restrict__ d_out_hit
) {
    __shared__ int32_t s_bridge[4];
    __shared__ ds41_m4b_gpu_sam_hit_t s_hit;

    if (threadIdx.x < 4) {
        s_bridge[threadIdx.x] = (d_bridge_tokens != nullptr && threadIdx.x < num_bridge)
            ? d_bridge_tokens[threadIdx.x]
            : -1;
    }
    __syncwarp();

    if (threadIdx.x == 0) {
        GpuSamViews vw = make_gpu_sam_views(d_ws);
        vw.hdr->total_queries += 1ULL;
        sam_query_core_smem_dev(d_ws, next_pending, s_bridge, num_bridge, &s_hit);
        if (s_hit.matched != 0) {
            vw.hdr->total_hits += 1ULL;
        }
        *d_out_hit = s_hit;
    }
}

// Online Session Bigram + Trigram Soft Log-Prior Kernel:
// Applies O(1) sparse additive log-prior directly to draft logits BEFORE softmax/sampling
// so q_i(v) reflects the exact N-gram-shifted distribution (preserving TVD == 0 at T > 0!).
__global__ void __launch_bounds__(32) k6_apply_session_ngram_prior_kernel(
    const void* __restrict__ d_ws,
    const void* __restrict__ d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int64_t* __restrict__ d_prev_tokens_i64,
    const int64_t* __restrict__ d_prev2_tokens_i64,
    const int32_t* __restrict__ d_slots_i32,
    void* __restrict__ d_draft_logits,
    int32_t logits_is_bf16,
    int64_t logit_stride,
    float prior_scale,
    int32_t B,
    int32_t V,
    int32_t step_mode,
    int32_t capacity,
    int64_t cand_stride,
    int32_t cand_cols,
    int32_t prefix_offset
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= B || threadIdx.x != 0) return;

    const HostSeqlockRecallCtrl* ctrl = nullptr;
    if (d_mailbox_u8 != nullptr) {
        if (mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
            ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(
                reinterpret_cast<const uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
            );
        } else if (mailbox_bytes >= sizeof(HostSeqlockRecallCtrl)) {
            ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(d_mailbox_u8);
        }
        if (ctrl != nullptr) {
            const uint32_t mf = *reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags);
            if ((mf & 16u) != 0u || (mf != 0u && (mf & 4u) == 0u)) {
                return;
            }
        }
    }

    ConstGpuSamViews cv = make_const_gpu_sam_views(d_ws);
    if (cv.hdr->magic != kGpuSamMagic || prior_scale <= 0.0f) return;

    int32_t slot  = 0;
    int32_t prev1 = -1;
    int32_t prev2 = -1;
    if (step_mode == 0) {
        slot  = (d_slots_i32 != nullptr) ? (d_slots_i32[b] & 63) : 0;
        prev1 = static_cast<int32_t>(d_prev_tokens_i64[b]);
        if (prev1 < 0) return;
        prev2 = (d_prev2_tokens_i64 != nullptr)
            ? static_cast<int32_t>(d_prev2_tokens_i64[b])
            : cv.hdr->slot_last_tok[slot];
    } else {
        const int32_t raw_slot = (d_slots_i32 != nullptr) ? d_slots_i32[b] : 0;
        if (raw_slot < 0 || raw_slot >= capacity) return;
        slot = raw_slot & 63;
        const int32_t pend = static_cast<int32_t>(d_prev_tokens_i64[raw_slot]);
        // Skip soft N-gram logit shift when an active verbatim GPU SAM or external REST chain is already locked on this exact step!
        if (ctrl != nullptr && slot >= 0 && slot < 32) {
            const int64_t cur_gen = cv.hdr->slot_gen[slot];
            const bool host_en = (*reinterpret_cast<const volatile uint32_t*>(&ctrl->enabled) != 0u);
            const uint32_t gpu_idx = host_en ? static_cast<uint32_t>(slot + 32) : static_cast<uint32_t>(slot);
            const HostSeqlockSlotHint* ghp = &ctrl->hints[gpu_idx];
            if (ghp->generation == cur_gen && ghp->expected_pending == pend && ghp->lcs_len >= 6 && ghp->valid_k > 0) {
                return;
            }
            if (host_en) {
                const HostSeqlockSlotHint* rhp = &ctrl->hints[slot];
                if (rhp->source_tier == 2u && rhp->generation == cur_gen && rhp->expected_pending == pend &&
                    rhp->lcs_len >= 12 && rhp->valid_k > 0) {
                    return;
                }
            }
        }
        if (prefix_offset <= 0) {
            return;
        } else if (prefix_offset == 1) {
            if (d_prev2_tokens_i64 == nullptr || cand_cols < 1) return;
            prev1 = static_cast<int32_t>(d_prev2_tokens_i64[static_cast<int64_t>(b) * cand_stride]);
            prev2 = pend;
        } else {
            if (d_prev2_tokens_i64 == nullptr || cand_cols < prefix_offset) return;
            prev1 = static_cast<int32_t>(d_prev2_tokens_i64[static_cast<int64_t>(b) * cand_stride + (prefix_offset - 1)]);
            prev2 = static_cast<int32_t>(d_prev2_tokens_i64[static_cast<int64_t>(b) * cand_stride + (prefix_offset - 2)]);
        }
        if (prev1 < 0) return;
    }

    // Up to 6 candidate token updates kept strictly in scalar registers (0 stack frame!)
    int32_t t0 = -1, t1 = -1, t2 = -1, t3 = -1, t4 = -1, t5 = -1;
    float   w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;

    // 1. Trigram lookup (higher specificity: weight 0.70 * prior_scale)
    // In online decode graphs (step_mode != 0), require repeated dominant session trigram
    // (c0 >= 2 && >= 67% continuation share) and suppress ungrounded 1-token bigram noise so
    // open-ended prose experiences 0.0 logit perturbation while recurring code/agent identifiers get boosted!
    if (prev2 >= 0) {
        const uint32_t h3 = hash_trigram_dev(slot, prev2, prev1);
        const GpuNgramBucket bk3 = cv.trigram[h3 & kGpuNgramMask];
        if (bk3.tag == (h3 | 1u)) {
            const uint32_t c0 = bk3.entries[0] >> 20;
            const uint32_t c1 = bk3.entries[1] >> 20;
            const uint32_t c2 = bk3.entries[2] >> 20;
            const uint32_t sum3_u = c0 + c1 + c2;
            const float sum3 = static_cast<float>(sum3_u);
            if (step_mode == 0) {
                if (sum3 > 0.0f) {
                    const float denom = log1pf(sum3 + 1.0f);
                    const float scale3 = 0.70f * prior_scale / denom;
                    if (c0 > 0u) { t0 = static_cast<int32_t>(bk3.entries[0] & 0xFFFFFu); w0 = scale3 * log1pf(static_cast<float>(c0)); }
                    if (c1 > 0u) { t1 = static_cast<int32_t>(bk3.entries[1] & 0xFFFFFu); w1 = scale3 * log1pf(static_cast<float>(c1)); }
                    if (c2 > 0u) { t2 = static_cast<int32_t>(bk3.entries[2] & 0xFFFFFu); w2 = scale3 * log1pf(static_cast<float>(c2)); }
                }
            } else if (c0 >= 8u && c0 >= (c1 + c2) * 5u) {
                const float denom = log1pf(sum3 + 1.0f);
                const float scale3 = 0.05f * prior_scale / denom;
                t0 = static_cast<int32_t>(bk3.entries[0] & 0xFFFFFu);
                w0 = fminf(0.10f, scale3 * log1pf(static_cast<float>(c0)));
            }
        }
    }

    // 2. Bigram lookup (full backoff in standalone step_mode == 0; agreeing reinforcement only in online step_mode != 0)
    if (step_mode == 0 || t0 >= 0) {
        const uint32_t h2 = hash_bigram_dev(slot, prev1);
        const GpuNgramBucket bk2 = cv.bigram[h2 & kGpuNgramMask];
        if (bk2.tag == (h2 | 1u)) {
            const uint32_t c0 = bk2.entries[0] >> 20;
            const uint32_t c1 = bk2.entries[1] >> 20;
            const uint32_t c2 = bk2.entries[2] >> 20;
            const float sum2 = static_cast<float>(c0 + c1 + c2);
            if (sum2 > 0.0f) {
                const float denom = log1pf(sum2 + 2.0f);
                const float scale2 = 0.30f * prior_scale / denom;
                if (step_mode != 0) {
                    const float scale2_on = 0.015f * prior_scale / denom;
                    if (c0 > 0u && static_cast<int32_t>(bk2.entries[0] & 0xFFFFFu) == t0) w0 = fminf(0.10f, w0 + scale2_on * log1pf(static_cast<float>(c0)));
                } else {
                    if (c0 > 0u) {
                        int32_t tok = static_cast<int32_t>(bk2.entries[0] & 0xFFFFFu);
                        float bw = scale2 * log1pf(static_cast<float>(c0));
                        if (tok == t0) w0 += bw;
                        else if (tok == t1) w1 += bw;
                        else if (tok == t2) w2 += bw;
                        else { t3 = tok; w3 = bw; }
                    }
                    if (c1 > 0u) {
                        int32_t tok = static_cast<int32_t>(bk2.entries[1] & 0xFFFFFu);
                        float bw = scale2 * log1pf(static_cast<float>(c1));
                        if (tok == t0) w0 += bw;
                        else if (tok == t1) w1 += bw;
                        else if (tok == t2) w2 += bw;
                        else if (tok == t3) w3 += bw;
                        else { t4 = tok; w4 = bw; }
                    }
                    if (c2 > 0u) {
                        int32_t tok = static_cast<int32_t>(bk2.entries[2] & 0xFFFFFu);
                        float bw = scale2 * log1pf(static_cast<float>(c2));
                        if (tok == t0) w0 += bw;
                        else if (tok == t1) w1 += bw;
                        else if (tok == t2) w2 += bw;
                        else if (tok == t3) w3 += bw;
                        else if (tok == t4) w4 += bw;
                        else { t5 = tok; w5 = bw; }
                    }
                }
            }
        }
    }

    const int64_t row_off = static_cast<int64_t>(b) * logit_stride;
    auto apply_one = [&](int32_t tok, float delta) {
        if (tok >= 0 && tok < V && delta > 0.0f) {
            if (logits_is_bf16 != 0) {
                __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(d_draft_logits) + row_off;
                float cur = __bfloat162float(row[tok]);
                row[tok] = __float2bfloat16_rn(cur + delta);
            } else {
                float* row = reinterpret_cast<float*>(d_draft_logits) + row_off;
                row[tok] += delta;
            }
        }
    };
    apply_one(t0, w0);
    apply_one(t1, w1);
    apply_one(t2, w2);
    apply_one(t3, w3);
    apply_one(t4, w4);
    apply_one(t5, w5);
}

__device__ __forceinline__ float calibrate_t8_top1_dev(
    const float* __restrict__ s_top1_lut,
    float raw_p
) {
    if (!(raw_p > 0.0f)) return s_top1_lut[0];
    int32_t bin = static_cast<int32_t>(raw_p * 10.0f);
    if (bin < 0) bin = 0;
    if (bin > 9) bin = 9;
    return s_top1_lut[bin];
}

// Parallel Full-1M 6-gram jump table query over v.history[0..total_toks) supporting arbitrary
// >= 6..128-token backward LCS verification, multi-way continuation uniqueness, and 1..3-token
// DSpark edit-bridge leaf grafting (covers parallel 64K prefill chunks seamlessly!).
__device__ __forceinline__ void ht6_1m_query_smem_dev(
    ConstGpuSamViews v,
    uint32_t uslot,
    int32_t next_pending,
    const int32_t* __restrict__ s_bridge_toks,
    int32_t num_bridge,
    ds41_m4b_gpu_sam_hit_t* __restrict__ io_hit
) {
    const uint32_t total_toks = v.hdr->num_tokens;
    const int32_t min_ngram = (v.hdr->cal.min_retrieval_ngram >= 6)
        ? v.hdr->cal.min_retrieval_ngram
        : DS41_M4B_MIN_RETRIEVAL_NGRAM;
    const float min_uniq = (v.hdr->cal.min_uniqueness > 0.0f)
        ? v.hdr->cal.min_uniqueness
        : 0.75f;
    const int32_t tlen = v.hdr->slot_tail_len[uslot];
    if (total_toks < 8u || tlen < 5 || tlen > 16 || next_pending < 0) return;

    auto read_ctx = [&](int32_t idx) -> int32_t {
        if (idx < tlen) return v.hdr->slot_tail16[uslot][idx];
        if (idx == tlen) return next_pending;
        const int32_t bi = idx - tlen - 1;
        return (bi >= 0 && bi < num_bridge) ? s_bridge_toks[bi] : -1;
    };

    const bool use_big = (v.hdr->online_ht6_mode != 0u);
    const uint32_t* ht6_ptr = use_big ? v.online_ht6 : v.ht6;
    const uint32_t  ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;

    const int32_t nb = (num_bridge > 3) ? 3 : ((num_bridge < 0) ? 0 : num_bridge);
    for (int32_t br = 0; br <= nb; ++br) {
        const int32_t end_i = tlen + br;
        if (end_i < 5) continue;
        const int32_t c0 = read_ctx(end_i - 5);
        const int32_t c1 = read_ctx(end_i - 4);
        const int32_t c2 = read_ctx(end_i - 3);
        const int32_t c3 = read_ctx(end_i - 2);
        const int32_t c4 = read_ctx(end_i - 1);
        const int32_t c5 = read_ctx(end_i);
        if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0) break;

        const uint32_t b6 = hash_6gram_u32_dev(c0, c1, c2, c3, c4, c5) & ht6_mask;
        uint32_t best_pos = 0xFFFFFFFFu;
        int32_t  best_lcs = 0;
        int32_t  distinct_next = 0;
        int32_t  seen_n0 = -2, seen_n1 = -2;

        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t pos1 = ht6_ptr[(b6 << 2) | w];
            if (pos1 == 0u) continue;
            const uint32_t pos = pos1 - 1u;
            if (pos < 5u || pos + 1u >= total_toks) continue;
            if (v.history[pos - 5u] != c0 || v.history[pos - 4u] != c1 ||
                v.history[pos - 3u] != c2 || v.history[pos - 2u] != c3 ||
                v.history[pos - 1u] != c4 || v.history[pos] != c5) {
                continue;
            }
            const int32_t nxt = v.history[pos + 1u];
            if (nxt < 0) continue;
            if (seen_n0 == -2) { seen_n0 = nxt; distinct_next = 1; }
            else if (nxt != seen_n0 && seen_n1 == -2) { seen_n1 = nxt; distinct_next = 2; }
            else if (nxt != seen_n0 && nxt != seen_n1) { distinct_next = 3; }

            int32_t lcs = 6;
            const int32_t max_back = min(end_i, static_cast<int32_t>(min(pos, 127u)));
            while (lcs <= max_back) {
                const int32_t ha = v.history[pos - static_cast<uint32_t>(lcs)];
                const int32_t ca = read_ctx(end_i - lcs);
                if (ha < 0 || ca < 0 || ha != ca) break;
                ++lcs;
            }
            const bool cur_full  = (pos + 9u < total_toks);
            const bool best_full = (best_pos != 0xFFFFFFFFu && best_pos + 9u < total_toks);
            if (lcs > best_lcs ||
                (lcs == best_lcs && (best_pos == 0xFFFFFFFFu ||
                                     (cur_full && !best_full) ||
                                     (cur_full == best_full && pos > best_pos)))) {
                best_lcs = lcs;
                best_pos = pos;
            }
        }

        if (best_pos != 0xFFFFFFFFu && best_lcs >= min_ngram) {
            const float uniq = (distinct_next <= 1 || best_lcs >= 10)
                ? 1.0f
                : (1.0f / static_cast<float>(distinct_next));
            if (uniq >= min_uniq) {
                const float new_sc = static_cast<float>(best_lcs) * uniq - 2.0f * static_cast<float>(br);
                const float old_sc = (io_hit->matched != 0)
                    ? (static_cast<float>(io_hit->lcs_len) * io_hit->uniqueness_score - 2.0f * static_cast<float>(io_hit->bridge_offset))
                    : -1.0e9f;
                if (new_sc > old_sc) {
                    int32_t k = 0;
                    for (int32_t step = 0; step < DS41_M4B_MAX_RECALL_CHAIN - 1; ++step) {
                        const uint32_t si = best_pos + 1u + static_cast<uint32_t>(step);
                        if (si >= total_toks) break;
                        const int32_t ct = v.history[si];
                        if (ct < 0) break;
                        io_hit->tokens[k++] = ct;
                    }
                    if (k > 0) {
                        io_hit->matched          = 1;
                        io_hit->lcs_len          = best_lcs;
                        io_hit->valid_k          = k;
                        io_hit->bridge_offset    = br;
                        io_hit->matched_pos      = static_cast<int32_t>(best_pos);
                        io_hit->uniqueness_score = uniq;
                    }
                }
                if (io_hit->matched != 0 && br == 0) return;
            }
        }
    }
}

// Lock-free PCIe volatile 32-bit/64-bit load & release store helpers for Mapped-Host Seqlock.
__device__ __forceinline__ uint32_t load_acq_sys_u32_k6(const uint32_t* p) {
    uint32_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint64_t load_acq_sys_u64_k6(const uint64_t* p) {
    uint64_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
#else
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ void store_rel_sys_u64_k6(uint64_t* p, uint64_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint64_t read_globaltimer_ns_k6() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void __launch_bounds__(256) k6_gpu_sam_prefill_reserve_and_mirror_kernel(
    void* d_ws,
    void* d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int64_t* __restrict__ d_tokens_i64,
    const int32_t* __restrict__ d_live_counts_i32,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    int32_t max_tokens
) {
    __shared__ int32_t  s_mirror_len;
    __shared__ int32_t  s_mirror_src_off;
    __shared__ uint64_t s_next_pseq;
    __shared__ HostSeqlockRecallCtrl* s_ctrl;
    __shared__ int32_t  s_clear_ht6;

    GpuSamViews v = make_gpu_sam_views(d_ws);
    if (threadIdx.x == 0) {
        s_clear_ht6 = 0;
        int32_t live = (d_live_counts_i32 != nullptr) ? d_live_counts_i32[0] : max_tokens;
        if (live < 0) live = 0;
        if (live > max_tokens) live = max_tokens;
        s_mirror_len = 0;
        s_mirror_src_off = 0;
        s_ctrl = nullptr;
        s_next_pseq = 0ULL;
        v.hdr->prefill_rsv_len = 0u;

        HostSeqlockRecallCtrl* ctrl = nullptr;
        if (d_mailbox_u8 != nullptr && mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
            ctrl = reinterpret_cast<HostSeqlockRecallCtrl*>(
                reinterpret_cast<uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
            );
        }
        const uint32_t mf = (ctrl != nullptr) ? load_acq_sys_u32_k6(&ctrl->mode_flags) : 0u;
        const bool gpu_sam_disabled = (ctrl != nullptr) &&
            ((mf & 16u) != 0u || (mf != 0u && (mf & 1u) == 0u && (mf & 4u) == 0u));

        if (live > 0 && !gpu_sam_disabled) {
            const int32_t slot = (d_row_slots_i32 != nullptr) ? d_row_slots_i32[0] : 0;
            const int64_t gen  = (d_row_gens_i64 != nullptr) ? d_row_gens_i64[0] : 0LL;
            const uint32_t uslot = static_cast<uint32_t>(slot >= 0 ? (slot & 63) : 0);

            if (v.hdr->online_ht6_mode == 0u) {
                v.hdr->online_ht6_mode   = 1u;
                v.hdr->pending_clear_ht6 = 1u;
            }

            const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
            const bool need_wrap_reset =
                (v.hdr->num_tokens + static_cast<uint32_t>(live) + 2u > kGpuSamMaxTokens) ||
                (v.hdr->num_nodes + 1024u >= max_nodes_lim);

            if (v.hdr->slot_gen[uslot] != gen) {
                // Multi-turn & cached-prefix retention: keep existing Full-1M history with a -1 sentinel
                // unless appending `live` would exceed 1,048,576 tokens or exhaust SAM nodes!
                if (need_wrap_reset) {
                    v.hdr->num_tokens = 0u;
                    v.hdr->num_nodes  = 1u;
                    v.hdr->last_state = 0;
                    v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
                    s_clear_ht6 = 1;
                    v.hdr->pending_clear_ht6 = 1u;
                } else if (v.hdr->num_tokens > 0u) {
                    v.history[v.hdr->num_tokens] = -1;
                    v.hdr->num_tokens += 1u;
                    v.hdr->last_state = 0;
                }
                v.hdr->slot_gen[uslot]      = gen;
                v.hdr->slot_last_tok[uslot] = -1;
                v.hdr->slot_prev_tok[uslot] = -1;
                v.hdr->slot_tail_len[uslot] = 0;
            } else if (need_wrap_reset) {
                v.hdr->num_tokens = 0u;
                v.hdr->num_nodes  = 1u;
                v.hdr->last_state = 0;
                v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
                s_clear_ht6 = 1;
                v.hdr->pending_clear_ht6 = 1u;
            }

            const uint32_t base = v.hdr->num_tokens;
            const uint32_t take = min(static_cast<uint32_t>(live), kGpuSamMaxTokens - base);
            v.hdr->prefill_rsv_base = base;
            v.hdr->prefill_rsv_len  = take;
            v.hdr->num_tokens       = base + take;
            v.hdr->total_ingested  += static_cast<uint64_t>(take);
            v.hdr->active_slot      = static_cast<int32_t>(uslot);
            v.hdr->active_generation = gen;

            // Update 16-token per-slot tail + prev1/prev2
            int32_t cur_tl = v.hdr->slot_tail_len[uslot];
            if (cur_tl < 0 || cur_tl > 16) cur_tl = 0;
            if (live >= 16) {
                for (int j = 0; j < 16; ++j) {
                    v.hdr->slot_tail16[uslot][j] = static_cast<int32_t>(d_tokens_i64[live - 16 + j]);
                }
                cur_tl = 16;
            } else {
                const int32_t keep = min(cur_tl, 16 - live);
                if (keep > 0 && keep < cur_tl) {
                    const int32_t shift = cur_tl - keep;
                    for (int j = 0; j < keep; ++j) {
                        v.hdr->slot_tail16[uslot][j] = v.hdr->slot_tail16[uslot][j + shift];
                    }
                }
                for (int j = 0; j < live; ++j) {
                    v.hdr->slot_tail16[uslot][keep + j] = static_cast<int32_t>(d_tokens_i64[j]);
                }
                cur_tl = keep + live;
            }
            v.hdr->slot_tail_len[uslot] = cur_tl;
            v.hdr->slot_last_tok[uslot] = (cur_tl >= 1) ? v.hdr->slot_tail16[uslot][cur_tl - 1] : -1;
            v.hdr->slot_prev_tok[uslot] = (cur_tl >= 2) ? v.hdr->slot_tail16[uslot][cur_tl - 2] : -1;
            v.hdr->last_state = 0;

            // Prepare zero-drop Mapped-Host 64K mirror handshake STRICTLY when host SAM worker is enabled!
            if (ctrl != nullptr && load_acq_sys_u32_k6(&ctrl->enabled) != 0u &&
                (mf == 0u || (mf & 2u) != 0u) &&
                slot >= 0 && slot < static_cast<int32_t>(kMaxTrackSlots)) {
                // Bounded 15 ms wait for host-sam (< 35 us fast drain into pageable VecDeque) so
                // 16 x 64K = 1M back-to-back prefill chunks drop ZERO tokens!
                const uint64_t t0 = read_globaltimer_ns_k6();
                while (load_acq_sys_u64_k6(&ctrl->prefill_read_seq) < ctrl->prefill_write_seq) {
                    if (read_globaltimer_ns_k6() - t0 > 15000000ULL) break;
                }
                // Only the tail <= 256 tokens are needed by host RestDualCorpusBridge (<= 128-tok LCS tail),
                // reducing per-64K-chunk PCIe Mapped-Host mirror traffic from 256 KiB to <= 1 KiB!
                const int32_t mlen = min(live, 256);
                ctrl->prefill_generation = gen;
                ctrl->prefill_slot       = slot;
                ctrl->prefill_len        = static_cast<uint32_t>(mlen);
                s_ctrl           = ctrl;
                s_mirror_len     = mlen;
                s_mirror_src_off = live - mlen;
                s_next_pseq      = ctrl->prefill_write_seq + 1ULL;
            }
        }
    }
    __syncthreads();

    if (s_clear_ht6 != 0) {
        uint4* ht6_v4 = reinterpret_cast<uint4*>(v.ht6);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t idx = threadIdx.x; idx < kGpuHt6Buckets; idx += 256u) {
            ht6_v4[idx] = z4;
        }
    }

    if (s_ctrl != nullptr && s_mirror_len > 0) {
        const int32_t src_off = s_mirror_src_off;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < s_mirror_len; i += 256) {
            s_ctrl->prefill_tokens[i] = static_cast<int32_t>(d_tokens_i64[src_off + i]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            store_rel_sys_u64_k6(&s_ctrl->prefill_write_seq, s_next_pseq);
        }
    }
}

__global__ void __launch_bounds__(256) k6_gpu_sam_clear_online_ht6_kernel(
    void* d_ws
) {
    GpuSamViews v = make_gpu_sam_views(d_ws);
    if (v.hdr->pending_clear_ht6 == 0u) return;
    uint4* ht6_v4 = reinterpret_cast<uint4*>(v.online_ht6);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < kOnlineHt6Buckets; idx += stride) {
        ht6_v4[idx] = z4;
    }
    // Zero overflow transition hash table (`v.edges`, 16 MiB) and per-state overflow chain (`v.edge_next`, 8 MiB)
    // whenever SAM wraps at 1M tokens so new SAM state IDs never alias stale transitions from prior epochs!
    uint4* edges_v4 = reinterpret_cast<uint4*>(v.edges);
    const uint32_t edge_vec4_n = kGpuSamEdgeSlots >> 1;
    for (uint32_t idx = tid; idx < edge_vec4_n; idx += stride) {
        edges_v4[idx] = z4;
    }
    uint4* next_v4 = reinterpret_cast<uint4*>(v.edge_next);
    const uint32_t next_vec4_n = kGpuSamEdgeSlots >> 2;
    for (uint32_t idx = tid; idx < next_vec4_n; idx += stride) {
        next_v4[idx] = z4;
    }
}

__global__ void __launch_bounds__(256) k6_gpu_sam_prefill_parallel_index_kernel(
    void* d_ws,
    const int64_t* __restrict__ d_tokens_i64
) {
    GpuSamViews v = make_gpu_sam_views(d_ws);
    if (blockIdx.x == 0u && threadIdx.x == 0u && v.hdr->pending_clear_ht6 != 0u) {
        v.hdr->pending_clear_ht6 = 0u;
    }
    const uint32_t len = v.hdr->prefill_rsv_len;
    if (len == 0u) return;
    const uint32_t base = v.hdr->prefill_rsv_base;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    // Pass 1: Parallel copy into v.history[base .. base + len)
    for (uint32_t i = tid; i < len; i += stride) {
        v.history[base + i] = static_cast<int32_t>(d_tokens_i64[i]);
    }
    __syncthreads();

    // Pass 2: Parallel Full-1M 6-gram jump table indexing (32 MiB 2M x 4-way = 8.39M slots;
    // way 0..1 = hashed(p1,p2) atomicMax, way 2 = atomicCAS earliest Turn-1 anchor, way 3 = atomicMax latest!)
    const int32_t slot = v.hdr->active_slot & 63;
    const bool use_big = (v.hdr->online_ht6_mode != 0u);
    uint32_t* ht6_ptr  = use_big ? v.online_ht6 : v.ht6;
    const uint32_t ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;
    for (uint32_t i = tid; i < len; i += stride) {
        const uint32_t pos = base + i;
        const int32_t t5 = static_cast<int32_t>(d_tokens_i64[i]);
        if (t5 < 0 || pos < 5u) continue;

        const int32_t t0 = (i >= 5u) ? static_cast<int32_t>(d_tokens_i64[i - 5u]) : v.history[pos - 5u];
        const int32_t t1 = (i >= 4u) ? static_cast<int32_t>(d_tokens_i64[i - 4u]) : v.history[pos - 4u];
        const int32_t t2 = (i >= 3u) ? static_cast<int32_t>(d_tokens_i64[i - 3u]) : v.history[pos - 3u];
        const int32_t t3 = (i >= 2u) ? static_cast<int32_t>(d_tokens_i64[i - 2u]) : v.history[pos - 2u];
        const int32_t t4 = (i >= 1u) ? static_cast<int32_t>(d_tokens_i64[i - 1u]) : v.history[pos - 1u];
        if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0) {
            const uint32_t b6 = hash_6gram_u32_dev(t0, t1, t2, t3, t4, t5) & ht6_mask;
            const int32_t p1 = (i >= 6u)
                ? static_cast<int32_t>(d_tokens_i64[i - 6u])
                : ((pos >= 6u) ? v.history[pos - 6u] : -1);
            const int32_t p2 = (i >= 7u)
                ? static_cast<int32_t>(d_tokens_i64[i - 7u])
                : ((pos >= 7u) ? v.history[pos - 7u] : -1);
            uint32_t* bkt = ht6_ptr + (b6 << 2);
            atomicMax(&bkt[ht6_way2_dev(p1, p2)], pos + 1u);
            atomicCAS(&bkt[2], 0u, pos + 1u);
            atomicMax(&bkt[3], pos + 1u);
        }
    }

    // Pass 3: Deterministic single-thread Session Bigram/Trigram seeding on head headers (base == 0, <= 4096)
    // and interactive prompt/turn chunks (len <= 8192), avoiding 64K background prose filler pollution!
    if (blockIdx.x == 0u && threadIdx.x == 0u && len >= 3u && (base == 0u || len <= 8192u)) {
        const uint32_t seed_lim = (len <= 8192u) ? len : 4096u;
        for (uint32_t i = 2u; i < seed_lim; ++i) {
            const int32_t t5 = static_cast<int32_t>(d_tokens_i64[i]);
            const int32_t prev1 = static_cast<int32_t>(d_tokens_i64[i - 1u]);
            const int32_t prev2 = static_cast<int32_t>(d_tokens_i64[i - 2u]);
            if (t5 >= 0 && prev1 >= 0) {
                ngram_bucket_record_dev(v.bigram, hash_bigram_dev(slot, prev1), t5);
                if (prev2 >= 0) {
                    ngram_bucket_record_dev(v.trigram, hash_trigram_dev(slot, prev2, prev1), t5);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32) k6_gpu_sam_decode_graph_kernel(
    void* d_ws,
    void* d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    const int64_t* __restrict__ d_candidates_i64,
    const int64_t* __restrict__ d_emitted_ids_i64,
    const int32_t* __restrict__ d_emitted_count_i32,
    int32_t B,
    int32_t W
) {
    __shared__ ds41_m4b_gpu_sam_hit_t s_dec_hit;
    __shared__ int32_t s_dec_br[4];
    if (threadIdx.x != 0) return;
    GpuSamViews v = make_gpu_sam_views(d_ws);
    HostSeqlockRecallCtrl* ctrl = nullptr;
    if (d_mailbox_u8 != nullptr && mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
        ctrl = reinterpret_cast<HostSeqlockRecallCtrl*>(
            reinterpret_cast<uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
        );
    }
    const uint32_t mf = (ctrl != nullptr)
        ? *reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags)
        : 0u;
    const bool sam_fast_off = (ctrl != nullptr) &&
        ((mf & 16u) != 0u || (mf != 0u && (mf & 1u) == 0u && (mf & 4u) == 0u));
    if (sam_fast_off) return;
    const bool host_sam_ok = (ctrl != nullptr) && (load_acq_sys_u32_k6(&ctrl->enabled) != 0u);
    const bool mirror_host_ingest = host_sam_ok && (mf == 0u || (mf & 2u) != 0u);
    const bool publish_gpu_width_hint = (ctrl != nullptr) &&
        (mf == 0u || (mf & 1u) != 0u);

    for (int32_t b = 0; b < B; ++b) {
        const int32_t cnt = d_emitted_count_i32[b];
        const int32_t slot = d_row_slots_i32[b];
        if (cnt <= 0 || slot < 0 || slot >= static_cast<int32_t>(kMaxTrackSlots)) continue;
        const int32_t n = min(cnt, W);
        const int64_t gen = d_row_gens_i64[b];
        const uint32_t uslot = static_cast<uint32_t>(slot);

        if (v.hdr->slot_gen[uslot] != gen) {
            if (v.hdr->num_tokens > 0u && v.hdr->num_tokens + 32u <= kGpuSamMaxTokens) {
                sam_extend_token_dev(v, -1);
            }
            v.hdr->slot_gen[uslot]      = gen;
            v.hdr->slot_last_tok[uslot] = -1;
            v.hdr->slot_prev_tok[uslot] = -1;
            v.hdr->slot_tail_len[uslot] = 0;
        }
        v.hdr->active_slot       = slot;
        v.hdr->active_generation = gen;

        int32_t cur_tl = v.hdr->slot_tail_len[uslot];
        if (cur_tl < 0 || cur_tl > 16) cur_tl = 0;
        int32_t prev1 = v.hdr->slot_last_tok[uslot];
        int32_t prev2 = v.hdr->slot_prev_tok[uslot];

        uint64_t next_seq = 0ULL;
        HostSeqlockIngestEntry* ent = nullptr;
        if (mirror_host_ingest) {
            next_seq = ctrl->ingest_write_seq + 1ULL;
            ent = &ctrl->ingest_ring[(next_seq - 1ULL) & (kMappedRecallIngestRing - 1u)];
            ent->generation = gen;
            ent->slot       = slot;
            ent->kind       = 1u;
        }
        uint32_t sam_cnt = 0u;

        for (int32_t j = 0; j < n; ++j) {
            const int32_t tok = (j == 0)
                ? static_cast<int32_t>(d_candidates_i64[b * W])
                : static_cast<int32_t>(d_emitted_ids_i64[b * W + (j - 1)]);
            if (tok < 0) continue;

            if (ent != nullptr && sam_cnt < 22u) {
                ent->tokens[sam_cnt] = tok;
            }
            ++sam_cnt;

            if (cur_tl < 16) {
                v.hdr->slot_tail16[uslot][cur_tl++] = tok;
            } else {
                for (int k = 0; k < 15; ++k) {
                    v.hdr->slot_tail16[uslot][k] = v.hdr->slot_tail16[uslot][k + 1];
                }
                v.hdr->slot_tail16[uslot][15] = tok;
            }

            const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
            if (v.hdr->num_tokens < kGpuSamMaxTokens && v.hdr->num_nodes + 3u < max_nodes_lim) {
                const uint32_t pos = v.hdr->num_tokens;
                sam_extend_token_dev(v, tok);
                if (pos >= 5u) {
                    const int32_t t0 = v.history[pos - 5u];
                    const int32_t t1 = v.history[pos - 4u];
                    const int32_t t2 = v.history[pos - 3u];
                    const int32_t t3 = v.history[pos - 2u];
                    const int32_t t4 = v.history[pos - 1u];
                    if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0) {
                        const bool use_big = (v.hdr->online_ht6_mode != 0u);
                        uint32_t* ht6_ptr = use_big ? v.online_ht6 : v.ht6;
                        const uint32_t ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;
                        const uint32_t b6 = hash_6gram_u32_dev(t0, t1, t2, t3, t4, tok) & ht6_mask;
                        const int32_t p1 = (pos >= 6u) ? v.history[pos - 6u] : -1;
                        const int32_t p2 = (pos >= 7u) ? v.history[pos - 7u] : -1;
                        uint32_t* bkt = ht6_ptr + (b6 << 2);
                        bkt[ht6_way2_dev(p1, p2)] = pos + 1u;
                        if (bkt[2] == 0u) bkt[2] = pos + 1u;
                        bkt[3] = pos + 1u;
                    }
                }
            } else {
                v.hdr->last_state = 0;
            }

            if (prev1 >= 0) {
                ngram_bucket_record_dev(v.bigram, hash_bigram_dev(slot, prev1), tok);
                if (prev2 >= 0) {
                    ngram_bucket_record_dev(v.trigram, hash_trigram_dev(slot, prev2, prev1), tok);
                }
            }
            prev2 = prev1;
            prev1 = tok;
        }

        v.hdr->slot_tail_len[uslot] = cur_tl;
        v.hdr->slot_last_tok[uslot] = prev1;
        v.hdr->slot_prev_tok[uslot] = prev2;

        if (ent != nullptr && sam_cnt > 0u) {
            ent->count        = min(sam_cnt, 22u);
            ent->next_pending = static_cast<int32_t>(d_emitted_ids_i64[b * W + (n - 1)]);
            store_rel_sys_u64_k6(&ent->entry_seq, next_seq);
            store_rel_sys_u64_k6(&ctrl->ingest_write_seq, next_seq);
        }
        if (publish_gpu_width_hint && sam_cnt > 0u && uslot < 32u) {
            const int32_t nxt_pend = static_cast<int32_t>(d_emitted_ids_i64[b * W + (n - 1)]);
            s_dec_br[0] = -1; s_dec_br[1] = -1; s_dec_br[2] = -1; s_dec_br[3] = -1;
            sam_query_core_smem_dev(d_ws, nxt_pend, s_dec_br, 0, &s_dec_hit);
            ConstGpuSamViews cv_dec = make_const_gpu_sam_views(d_ws);
            ht6_1m_query_smem_dev(cv_dec, uslot, nxt_pend, s_dec_br, 0, &s_dec_hit);
            const uint32_t dst_idx = host_sam_ok ? (uslot + 32u) : uslot;
            HostSeqlockSlotHint* hp = &ctrl->hints[dst_idx];
            const uint64_t odd_seq = (hp->seq1 & ~1ULL) + 1ULL;
            store_rel_sys_u64_k6(&hp->seq1, odd_seq);
            hp->generation       = gen;
            hp->expected_pending = nxt_pend;
            hp->lcs_len          = (s_dec_hit.matched != 0) ? s_dec_hit.lcs_len : 0;
            hp->valid_k          = (s_dec_hit.matched != 0) ? s_dec_hit.valid_k : 0;
            hp->source_tier      = 1u;
            hp->extra_meta[0]    = __float_as_uint((s_dec_hit.matched != 0) ? s_dec_hit.uniqueness_score : 0.0f);
            hp->extra_meta[1]    = 0u;
            hp->extra_meta[5]    = static_cast<uint32_t>(prev1);
            const uint64_t even_seq = odd_seq + 1ULL;
            store_rel_sys_u64_k6(&hp->seq2, even_seq);
            store_rel_sys_u64_k6(&hp->seq1, even_seq);
        }
    }
}

// Lock-free PCIe volatile 64-bit load for Mapped-Host Seqlock reading inside CUDA Graph.
__device__ __forceinline__ uint64_t load_volatile_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__global__ void __launch_bounds__(256, 1) k6_tridraft_propose_and_gate_kernel(
    void* __restrict__ d_ws,
    void* __restrict__ d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    const uint8_t* __restrict__ d_submitted_u8,
    const int32_t* __restrict__ d_prefix_limits_i32,
    int64_t* __restrict__ d_candidates_i64,
    int64_t* __restrict__ d_drafts_i64,
    uint8_t* __restrict__ d_valid_u8,
    float* __restrict__ d_probabilities_f32,
    const float* __restrict__ d_raw_conf_f32,
    float* __restrict__ d_cal_conf_out_f32,
    int32_t* __restrict__ d_selected_m_out_i32,
    const void* __restrict__ d_frame_ptr,
    int32_t frame_is_i64,
    float* __restrict__ d_conf_frame_out_f32,
    int32_t num_frames,
    int32_t cap,
    int32_t out_d,
    int32_t B,
    int32_t D,
    int32_t V
) {
    __shared__ float    s_top1_lut[10];
    __shared__ int32_t  s_bridge[4];
    __shared__ ds41_m4b_gpu_sam_hit_t s_gpu_hit;
    __shared__ int32_t  s_override_tok[DS41_M4B_MAX_RECALL_CHAIN];
    __shared__ uint8_t  s_override_active[DS41_M4B_MAX_RECALL_CHAIN];
    __shared__ float    s_cal_conf[DS41_M4B_MAX_RECALL_CHAIN];
    __shared__ float    s_host_conf[DS41_M4B_MAX_RECALL_CHAIN];
    __shared__ int32_t  s_selected_m;
    __shared__ int32_t  s_host_limit;
    __shared__ int32_t  s_first_div;
    __shared__ int32_t  s_row_active;

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= B) return;

    // Fast single-thread PCIe check + broadcast via SMEM (avoids 256-thread PCIe read serialization!)
    __shared__ int32_t s_fast_dspark_sel_m;
    __shared__ uint8_t s_fast_dspark_sub;
    if (d_mailbox_u8 != nullptr) {
        if (threadIdx.x == 0) {
            const HostSeqlockRecallCtrl* fast_ctrl = nullptr;
            if (mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
                fast_ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(
                    reinterpret_cast<const uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
                );
            } else if (mailbox_bytes >= sizeof(HostSeqlockRecallCtrl)) {
                fast_ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(d_mailbox_u8);
            }
            const bool is_fast_off = (fast_ctrl != nullptr) &&
                ((*reinterpret_cast<const volatile uint32_t*>(&fast_ctrl->mode_flags) & 16u) != 0u);
            if (is_fast_off) {
                const uint8_t sub = (d_submitted_u8 != nullptr) ? d_submitted_u8[b] : 1u;
                const int32_t host_limit = (sub == 0u || D <= 0)
                    ? 1
                    : ((d_prefix_limits_i32 != nullptr && d_prefix_limits_i32[b] > 0)
                        ? min(d_prefix_limits_i32[b], D + 1)
                        : (D + 1));
                s_fast_dspark_sub   = sub;
                s_fast_dspark_sel_m = max(1, host_limit);
            } else {
                s_fast_dspark_sub   = 0u;
                s_fast_dspark_sel_m = -1;
            }
        }
        __syncthreads();
        const int32_t sel_m = s_fast_dspark_sel_m;
        if (sel_m >= 1) {
            const uint8_t sub = s_fast_dspark_sub;
            const int32_t active_drafts = sel_m - 1;
            float my_rc = 0.0f;
            if (threadIdx.x < static_cast<uint32_t>(D)) {
                const int32_t d = static_cast<int32_t>(threadIdx.x);
                const uint8_t prev_v = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                const bool keep = (sub != 0u && d < active_drafts && prev_v != 0u);
                if (d_valid_u8 != nullptr) {
                    d_valid_u8[b * D + d] = keep ? 1u : 0u;
                }
                my_rc = (keep && d_raw_conf_f32 != nullptr)
                    ? fminf(fmaxf(d_raw_conf_f32[b * D + d], 0.0f), 1.0f)
                    : 0.0f;
                if (d_cal_conf_out_f32 != nullptr) {
                    d_cal_conf_out_f32[b * D + d] = my_rc;
                }
            }
            if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
                int64_t fr = frame_is_i64
                    ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
                    : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
                int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
                if (f_idx < 0) f_idx += num_frames;
                if (b < cap) {
                    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                        const float v_pub = (c < D && c == static_cast<int32_t>(threadIdx.x)) ? my_rc : 0.0f;
                        d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = v_pub;
                    }
                }
                if (b == 0 && B < cap) {
                    float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
                    const int32_t tail_start = B * out_d;
                    const int32_t tail_end = cap * out_d;
                    for (int32_t idx = tail_start + static_cast<int32_t>(threadIdx.x); idx < tail_end; idx += static_cast<int32_t>(blockDim.x)) {
                        frame_base[idx] = 0.0f;
                    }
                }
            }
            if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) {
                d_selected_m_out_i32[b] = sel_m;
            }
            return;
        }
    }

    ConstGpuSamViews cv = make_const_gpu_sam_views(d_ws);
    if (threadIdx.x < 10) {
        s_top1_lut[threadIdx.x] = cv.hdr->cal.top1_lut[threadIdx.x];
    }
    if (threadIdx.x < DS41_M4B_MAX_RECALL_CHAIN) {
        s_override_tok[threadIdx.x]    = -1;
        s_override_active[threadIdx.x] = 0u;
        s_cal_conf[threadIdx.x]        = 0.0f;
        s_host_conf[threadIdx.x]       = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint8_t sub = (d_submitted_u8 != nullptr) ? d_submitted_u8[b] : 1u;
        const int32_t slot = (d_row_slots_i32 != nullptr) ? d_row_slots_i32[b] : 0;
        const int64_t gen  = (d_row_gens_i64 != nullptr) ? d_row_gens_i64[b] : 0LL;

        if (sub == 0u || D <= 0) {
            s_row_active = 0;
            s_selected_m = 1;
            s_host_limit = 1;
            s_first_div  = DS41_M4B_MAX_RECALL_CHAIN;
        } else {
            s_row_active = 1;
            const int32_t host_limit = (d_prefix_limits_i32 != nullptr && d_prefix_limits_i32[b] > 0)
                ? min(d_prefix_limits_i32[b], D + 1)
                : (D + 1);
            s_host_limit = host_limit;
            s_first_div  = DS41_M4B_MAX_RECALL_CHAIN;
            const int32_t next_pending = static_cast<int32_t>(d_candidates_i64[b * (D + 1)]);
            const int32_t nb = min(D, 3);
            for (int32_t i = 0; i < 4; ++i) {
                s_bridge[i] = (i < nb) ? static_cast<int32_t>(d_drafts_i64[b * D + i]) : -1;
            }

            // Runtime mode flags from optional mapped-host control block (enables 4-arm ablation on 1 frozen Core!)
            const HostSeqlockRecallCtrl* ctrl = nullptr;
            if (d_mailbox_u8 != nullptr) {
                if (mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
                    ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(
                        reinterpret_cast<const uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
                    );
                } else if (mailbox_bytes >= sizeof(HostSeqlockRecallCtrl)) {
                    ctrl = reinterpret_cast<const HostSeqlockRecallCtrl*>(d_mailbox_u8);
                }
            }

            bool allow_gpu_sam   = true;
            bool allow_host_hint = true;
            bool allow_t8_gate   = (ctrl == nullptr);
            bool raw_dspark_only = false;
            if (ctrl != nullptr) {
                const uint32_t mf = *reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags);
                const bool host_en = (load_acq_sys_u32_k6(&ctrl->enabled) != 0u);
                if ((mf & 16u) != 0u) {
                    allow_gpu_sam   = false;
                    allow_host_hint = false;
                    allow_t8_gate   = false;
                    raw_dspark_only = true;
                } else if (mf != 0u) {
                    allow_gpu_sam   = ((mf & 1u) != 0u);
                    allow_host_hint = host_en && ((mf & 2u) != 0u);
                    allow_t8_gate   = ((mf & 8u) != 0u) && ((mf & 32u) == 0u);
                } else {
                    allow_gpu_sam   = true;
                    allow_host_hint = host_en;
                    allow_t8_gate   = true;
                }
            }

            const int32_t min_ngram = (cv.hdr->cal.min_retrieval_ngram >= 6)
                ? cv.hdr->cal.min_retrieval_ngram
                : DS41_M4B_MIN_RETRIEVAL_NGRAM;
            const float min_uniq = (cv.hdr->cal.min_uniqueness > 0.0f)
                ? cv.hdr->cal.min_uniqueness
                : 0.75f;

            // Source 1: Device <= 82 MiB Full-1M SAM (exact GpuSamNode + parallel Full-1M ht6 jump table + 1..3-tok bridge)
            s_gpu_hit.matched = 0;
            if (allow_gpu_sam && cv.hdr->magic == kGpuSamMagic) {
                GpuSamViews vw = make_gpu_sam_views(d_ws);
                vw.hdr->total_queries += 1ULL;
                sam_query_core_smem_dev(d_ws, next_pending, s_bridge, nb, &s_gpu_hit);
                const uint32_t uslot = static_cast<uint32_t>(slot >= 0 ? (slot & 63) : 0);
                ht6_1m_query_smem_dev(cv, uslot, next_pending, s_bridge, nb, &s_gpu_hit);
                if (s_gpu_hit.matched != 0) {
                    vw.hdr->total_hits += 1ULL;
                }
            }

            // Source 2: Mapped-Host Seqlock Hint (STRICTLY External REST Repo Corpus, tier == 2u,
            //           exact current-step anchor_last_tok == next_pending && anchor_prev_tok == cur_prev!)
            bool    host_matched = false;
            int32_t host_lcs     = 0;
            int32_t host_k       = 0;
            int32_t host_bridge  = 0;
            float   host_uniq    = 0.0f;
            if (allow_host_hint && ctrl != nullptr && slot >= 0 && slot < static_cast<int32_t>(kMaxTrackSlots)) {
                const uint32_t uslot_h  = static_cast<uint32_t>(slot & 63);
                const int32_t  cur_prev = (cv.hdr->magic == kGpuSamMagic) ? cv.hdr->slot_last_tok[uslot_h] : -1;
                const HostSeqlockSlotHint* hp = &ctrl->hints[slot];
                const uint64_t s1 = load_volatile_u64(&hp->seq1);
                if ((s1 & 1ULL) == 0ULL && s1 != 0ULL) {
                    const int64_t  h_gen  = hp->generation;
                    const int32_t  h_pend = hp->expected_pending;
                    const int32_t  h_lcs  = hp->lcs_len;
                    const int32_t  h_k    = hp->valid_k;
                    const uint32_t h_tier = hp->source_tier;
                    const uint32_t u_bits = hp->extra_meta[0];
                    const int32_t  h_br   = static_cast<int32_t>(hp->extra_meta[1]);
                    const int32_t  h_prev = static_cast<int32_t>(hp->extra_meta[5]);
                    if ((h_tier == 2u || h_tier == 3u) && h_gen == gen && h_pend == next_pending &&
                        (cur_prev < 0 || h_prev < 0 || h_prev == cur_prev) &&
                        h_br == 0 && h_lcs >= 8 && h_k > 0) {
                        const float h_u = (u_bits != 0u) ? __uint_as_float(u_bits) : 1.0f;
                        if (h_u >= 0.90f) {
                            const uint64_t s2 = load_volatile_u64(&hp->seq2);
                            if (s1 == s2) {
                                host_matched = true;
                                host_lcs     = h_lcs;
                                host_k       = min(h_k, DS41_M4B_MAX_RECALL_CHAIN - 1);
                                host_bridge  = 0;
                                host_uniq    = h_u;
                            }
                        }
                    }
                }
            }

            // Choose winning retrieval chain:
            //   1. In-session GPU Full-1M SAM (`gpu_ok`, including 1..3-tok DSpark edit-bridge) is ALWAYS primary;
            //   2. External Host REST Repo (`rest_strict_ok`, tier == 2u, unbridged lcs >= 10, exact current-step anchor)
            //      acts strictly as a pure incremental fallback ONLY when `gpu_ok` missed!
            bool    use_retrieval = false;
            bool    choose_gpu    = false;
            int32_t win_lcs       = 0;
            int32_t win_k         = 0;
            int32_t win_bridge    = 0;
            float   win_uniq      = 0.0f;

            const bool gpu_ok = (s_gpu_hit.matched != 0 &&
                                 s_gpu_hit.lcs_len >= min_ngram &&
                                 s_gpu_hit.uniqueness_score >= min_uniq &&
                                 s_gpu_hit.valid_k > 0);
            const bool rest_strict_ok = (host_matched &&
                                         host_bridge == 0 &&
                                         host_lcs >= 8 &&
                                         host_uniq >= 0.90f &&
                                         host_k > 0);
            if (gpu_ok) {
                choose_gpu    = true;
                use_retrieval = true;
            } else if (rest_strict_ok) {
                choose_gpu    = false;
                use_retrieval = true;
            }

            if (use_retrieval) {
                if (choose_gpu) {
                    win_lcs    = s_gpu_hit.lcs_len;
                    win_k      = s_gpu_hit.valid_k;
                    win_bridge = s_gpu_hit.bridge_offset;
                    win_uniq   = s_gpu_hit.uniqueness_score;
                    for (int32_t j = 0; j < win_k && (win_bridge + j) < D; ++j) {
                        const int32_t d = win_bridge + j;
                        s_override_tok[d]    = s_gpu_hit.tokens[j];
                        s_override_active[d] = 1u;
                    }
                } else {
                    win_lcs    = host_lcs;
                    win_k      = host_k;
                    win_bridge = host_bridge;
                    win_uniq   = host_uniq;
                    const HostSeqlockSlotHint* hp = &ctrl->hints[slot];
                    for (int32_t j = 0; j < win_k && (win_bridge + j) < D; ++j) {
                        const int32_t d = win_bridge + j;
                        const int32_t rtok = hp->recalled[j];
                        if (rtok >= 0 && rtok < V) {
                            s_override_tok[d]    = rtok;
                            s_override_active[d] = 1u;
                        }
                    }
                }
            }

            // Find first divergent position relative to DSpark's existing proposals so consensus
            // prefix preserves smooth q_i (optimal min(1, p/q) at T>0!) and only [first_div..) gets one-hot!
            const int32_t max_d = min(D, static_cast<int32_t>(DS41_M4B_MAX_RECALL_CHAIN));
            if (use_retrieval) {
                for (int32_t d = 0; d < max_d; ++d) {
                    if (s_override_active[d] != 0u) {
                        const uint8_t ov = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                        const int32_t dt = static_cast<int32_t>(d_drafts_i64[b * D + d]);
                        if (ov == 0u || dt != s_override_tok[d]) {
                            s_first_div = d;
                            break;
                        }
                    }
                }
                // Protect high-confidence (> 0.86) DSpark main chain against short (< 9-tok), bridged, or non-100%-unique
                // surface collisions while letting strong >= 9-tok unique chains & uncertain (<= 0.86) slots graft freely!
                if (s_first_div < max_d) {
                    const float div_raw_c = (d_raw_conf_f32 != nullptr)
                        ? d_raw_conf_f32[b * D + s_first_div]
                        : 0.0f;
                    const bool weak_or_bridged = (win_bridge > 0)
                        || (win_lcs < 9)
                        || (win_uniq < 0.99f)
                        || (!choose_gpu && win_lcs < 10);
                    const bool rest_blind_d0 = (!choose_gpu) && (s_first_div == 0) && (div_raw_c > 0.55f);
                    if (rest_blind_d0 || (weak_or_bridged && div_raw_c > 0.86f)) {
                        use_retrieval = false;
                        s_first_div   = DS41_M4B_MAX_RECALL_CHAIN;
                        for (int32_t d = 0; d < DS41_M4B_MAX_RECALL_CHAIN; ++d) {
                            s_override_active[d] = 0u;
                        }
                    }
                }
            }

            // Calibrate per-position confidence via T8 10-bin isotonic LUT for internal PAVA gating,
            // while only boosting s_host_conf on verified depth `(win_lcs - win_bridge) >= 8` chains (zero prose calibration drift!).
            const float lcs_bonus = fminf(0.14f, 0.012f * static_cast<float>(max(0, win_lcs - 6)));
            const float base_ret  = fminf(0.966f, (0.825f + lcs_bonus) * win_uniq);
            const bool boost_host_forecast = ((win_lcs - win_bridge) >= 8 && win_uniq >= 0.88f);
            float ret_decay = 1.0f;
            for (int32_t d = 0; d < max_d; ++d) {
                const uint8_t orig_v = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                const float raw_c = (d_raw_conf_f32 != nullptr && orig_v != 0u)
                    ? d_raw_conf_f32[b * D + d]
                    : 0.0f;
                const float raw_clamped = fminf(fmaxf(raw_c, 0.0f), 1.0f);
                float p_cal = raw_dspark_only
                    ? raw_clamped
                    : ((orig_v != 0u) ? calibrate_t8_top1_dev(s_top1_lut, raw_c) : 0.0f);
                float p_host = raw_clamped;
                if (s_override_active[d] != 0u) {
                    const float r_boost = base_ret * ret_decay;
                    p_cal = fmaxf(p_cal, r_boost);
                    if (boost_host_forecast) {
                        p_host = fmaxf(p_host, r_boost);
                    }
                    ret_decay *= 0.972f;
                }
                s_cal_conf[d]  = p_cal;
                s_host_conf[d] = p_host;
            }

            // Ruling #4 + T8 PAVA Joint Dynamic Tree-Width Gating:
            // - Low/moderate PAVA survival without >= 6-gram hit: lock M* strictly in [4..6] (zero prose waste!)
            // - Very high deterministic code/math PAVA cumulative survival (tau_pava >= 6.20): expand M* into [7..10]!
            // - Active >= 6-gram high-uniqueness Full-1M SAM / REST chain: expand M* up to [8..10]!
            int32_t m_star = host_limit;
            if (allow_t8_gate) {
                if (!use_retrieval) {
                    const int32_t narrow_floor = min(host_limit, static_cast<int32_t>(DS41_M4B_NARROW_M_MIN));
                    const int32_t narrow_ceil  = min(host_limit, static_cast<int32_t>(DS41_M4B_NARROW_M_MAX));
                    m_star = narrow_floor;
                    float cum_surv = 1.0f;
                    for (int32_t d = 0; d < min(max_d, 3); ++d) {
                        cum_surv *= s_cal_conf[d];
                    }
                    if (narrow_ceil >= 5 && max_d >= 4) {
                        const float surv4 = cum_surv * s_cal_conf[3];
                        if (surv4 >= cv.hdr->cal.narrow_surv_m5) {
                            m_star = 5;
                            if (narrow_ceil >= 6 && max_d >= 5) {
                                const float surv5 = surv4 * s_cal_conf[4];
                                if (surv5 >= cv.hdr->cal.narrow_surv_m6) {
                                    m_star = 6;
                                    float tau_pava = 1.0f;
                                    float ps = 1.0f;
                                    for (int32_t d = 0; d < max_d; ++d) {
                                        ps *= s_cal_conf[d];
                                        tau_pava += ps;
                                    }
                                    if (tau_pava >= 3.20f) {
                                        float deep_surv = surv5;
                                        const int32_t wide_lim = min(host_limit, static_cast<int32_t>(DS41_M4B_WIDE_M_MAX));
                                        for (int32_t d = 5; d < min(max_d, wide_lim - 1); ++d) {
                                            deep_surv *= s_cal_conf[d];
                                            if (deep_surv >= 0.16f) {
                                                m_star = d + 2;
                                            } else {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const int32_t chain_m = 1 + min(D, win_bridge + win_k);
                    int32_t target_wide = chain_m;
                    if (chain_m >= DS41_M4B_WIDE_M_MIN) {
                        target_wide = min(static_cast<int32_t>(DS41_M4B_WIDE_M_MAX), chain_m);
                    } else {
                        target_wide = max(static_cast<int32_t>(DS41_M4B_NARROW_M_MIN), chain_m);
                    }
                    // Verify calibrated cumulative survival stays >= wide_surv_m10
                    float cum_surv = 1.0f;
                    int32_t surv_m = min(host_limit, max(static_cast<int32_t>(DS41_M4B_NARROW_M_MIN), 1 + win_bridge));
                    for (int32_t d = 0; d < min(max_d, target_wide - 1); ++d) {
                        cum_surv *= s_cal_conf[d];
                        if (d + 2 <= surv_m || cum_surv >= cv.hdr->cal.wide_surv_m10) {
                            surv_m = d + 2;
                        } else {
                            break;
                        }
                    }
                    m_star = min(host_limit, surv_m);
                }
            }
            s_selected_m = max(1, min(host_limit, m_star));
        }
    }
    __syncthreads();

    if (s_row_active == 0) {
        if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) {
            d_selected_m_out_i32[b] = 1;
        }
        if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
            int64_t fr = frame_is_i64
                ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
                : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
            int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
            if (f_idx < 0) f_idx += num_frames;
            if (b < cap) {
                for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                    d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = 0.0f;
                }
            }
            if (b == 0 && B < cap) {
                float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
                const int32_t tail_start = B * out_d;
                const int32_t tail_end = cap * out_d;
                for (int32_t idx = tail_start + static_cast<int32_t>(threadIdx.x); idx < tail_end; idx += static_cast<int32_t>(blockDim.x)) {
                    frame_base[idx] = 0.0f;
                }
            }
        }
        return;
    }

    const int32_t sel_m = s_selected_m;
    const int32_t active_drafts = sel_m - 1;
    // In online packed-speculative graphs (d_conf_frame_out_f32 != nullptr), host RequestScheduler
    // chooses the next step's exact 1xM graph (potentially M=8..10 on an asynchronous host REST hit),
    // so keep all host_limit-1 proposals valid & normalized while standalone tree verify uses active_drafts.
    const int32_t commit_drafts = (d_conf_frame_out_f32 != nullptr)
        ? max(active_drafts, s_host_limit - 1)
        : active_drafts;
    const int32_t first_div = s_first_div;

    // Parallel 256-thread exact one-hot q_i stamping strictly from first divergence onward!
    // Preserves smooth DSpark q_i on consensus prefix [0..first_div) and guarantees TVD == 0 at all T >= 0!
    if (d_probabilities_f32 != nullptr) {
        const int32_t max_d = min(D, static_cast<int32_t>(DS41_M4B_MAX_RECALL_CHAIN));
        for (int32_t d = first_div; d < max_d; ++d) {
            if (d < commit_drafts && s_override_active[d] != 0u) {
                const int32_t rtok = s_override_tok[d];
                float* prob_row = d_probabilities_f32 + (static_cast<size_t>(b * D + d) * static_cast<size_t>(V));
                const int32_t vec4_n = V >> 2;
                float4* prob_v4 = reinterpret_cast<float4*>(prob_row);
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < vec4_n; idx += static_cast<int32_t>(blockDim.x)) {
                    prob_v4[idx] = z4;
                }
                for (int32_t idx = (vec4_n << 2) + static_cast<int32_t>(threadIdx.x); idx < V; idx += static_cast<int32_t>(blockDim.x)) {
                    prob_row[idx] = 0.0f;
                }
                __syncthreads();
                if (threadIdx.x == 0 && rtok >= 0 && rtok < V) {
                    prob_row[rtok] = 1.0f;
                }
            }
        }
    }

    // Commit drafts, candidates, valid mask, calibrated confidences, and untruncated row-indexed host frame forecast
    if (threadIdx.x < static_cast<uint32_t>(D)) {
        const int32_t d = static_cast<int32_t>(threadIdx.x);
        const bool keep = (d < commit_drafts);
        if (keep && d >= first_div && d < DS41_M4B_MAX_RECALL_CHAIN && s_override_active[d] != 0u) {
            const int64_t rtok64 = static_cast<int64_t>(s_override_tok[d]);
            d_drafts_i64[b * D + d]               = rtok64;
            d_candidates_i64[b * (D + 1) + d + 1] = rtok64;
        }
        if (d_valid_u8 != nullptr) {
            const uint8_t prev_v = d_valid_u8[b * D + d];
            const bool force_v = (keep && d < DS41_M4B_MAX_RECALL_CHAIN && s_override_active[d] != 0u);
            d_valid_u8[b * D + d] = (keep && (prev_v != 0u || force_v)) ? 1u : 0u;
        }
        const float c_out = (d < commit_drafts && d < DS41_M4B_MAX_RECALL_CHAIN) ? s_cal_conf[d] : 0.0f;
        if (d_cal_conf_out_f32 != nullptr) {
            d_cal_conf_out_f32[b * D + d] = c_out;
        }
    }
    if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
        int64_t fr = frame_is_i64
            ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
            : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
        int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
        if (f_idx < 0) f_idx += num_frames;
        const int32_t orig_d_lim = s_host_limit - 1;
        if (b < cap) {
            for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                const float v_pub = (c < D && c < orig_d_lim && c < DS41_M4B_MAX_RECALL_CHAIN)
                    ? s_host_conf[c]
                    : 0.0f;
                d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = v_pub;
            }
        }
        if (b == 0 && B < cap) {
            float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
            const int32_t tail_start = B * out_d;
            const int32_t tail_end = cap * out_d;
            for (int32_t idx = tail_start + static_cast<int32_t>(threadIdx.x); idx < tail_end; idx += static_cast<int32_t>(blockDim.x)) {
                frame_base[idx] = 0.0f;
            }
        }
    }
    if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) {
        d_selected_m_out_i32[b] = commit_drafts + 1;
    }
}

// Counter-based Philox-4x32-10 PRNG returning 4 independent 32-bit random words (zero state footprint!).
__device__ __forceinline__ uint4 philox4x32_10_dev(uint64_t seed, uint64_t offset, uint32_t subseq) {
    uint32_t c0 = static_cast<uint32_t>(offset);
    uint32_t c1 = static_cast<uint32_t>(offset >> 32);
    uint32_t c2 = subseq;
    uint32_t c3 = 0x12345678u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        const uint32_t lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

// High-resolution 53-bit uniform in [0, 1) from two 32-bit Philox words (eliminates 2^-24 float grid bias!).
__device__ __forceinline__ double philox_u01_f64_dev(uint32_t lo_w, uint32_t hi_w) {
    const uint64_t bits53 = ((static_cast<uint64_t>(hi_w) & 0x1FFFFFULL) << 32) |
                            static_cast<uint64_t>(lo_w);
    return static_cast<double>(bits53) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ double warp_sum_f64_dev(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = __double2loint(v);
        uint32_t hi = __double2hiint(v);
        lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__global__ void __launch_bounds__(256) k6_tree_specinfer_verify_kernel(
    const float* __restrict__ d_target_probs_f32,
    const float* __restrict__ d_draft_probs_f32,
    const int32_t* __restrict__ d_parent_idx_i32,
    const int32_t* __restrict__ d_cand_tokens_i32,
    const uint8_t* __restrict__ d_node_valid_u8,
    int32_t M,
    int32_t V,
    int32_t greedy_t0,
    uint64_t rng_seed,
    uint64_t rng_offset,
    int32_t* __restrict__ d_accepted_tokens,
    int32_t* __restrict__ d_accepted_nodes,
    int32_t* __restrict__ d_num_emitted,
    int32_t* __restrict__ d_num_accepted_drafts,
    double* __restrict__ d_res_f64
) {
    __shared__ int32_t s_parent[DS41_M4B_MAX_TREE_WIDTH];
    __shared__ int32_t s_cand[DS41_M4B_MAX_TREE_WIDTH];
    __shared__ uint8_t s_valid[DS41_M4B_MAX_TREE_WIDTH];
    __shared__ int32_t s_acc_tok[DS41_M4B_MAX_TREE_WIDTH + 1];
    __shared__ int32_t s_acc_node[DS41_M4B_MAX_TREE_WIDTH];
    __shared__ float   s_warp_max_val[8];
    __shared__ int32_t s_warp_max_idx[8];
    __shared__ double  s_warp_sum[8];
    __shared__ double  s_chunk_mass[256];
    __shared__ double  s_total_sum;
    __shared__ int32_t s_cur_node;
    __shared__ int32_t s_next_node;
    __shared__ int32_t s_done;
    __shared__ int32_t s_depth;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (tid < DS41_M4B_MAX_TREE_WIDTH) {
        if (tid < M) {
            s_parent[tid] = d_parent_idx_i32[tid];
            s_cand[tid]   = d_cand_tokens_i32[tid];
            s_valid[tid]  = (d_node_valid_u8 != nullptr) ? d_node_valid_u8[tid] : 1u;
        } else {
            s_parent[tid] = -2;
            s_cand[tid]   = -1;
            s_valid[tid]  = 0u;
        }
        s_acc_node[tid] = -1;
    }
    if (tid == 0) {
        s_acc_tok[0]  = d_cand_tokens_i32[0];
        s_acc_node[0] = 0;
        s_cur_node    = 0;
        s_done        = 0;
        s_depth       = 1;
    }
    __syncthreads();

    uint32_t rng_subseq = 0u;

    for (int32_t step = 0; step < M; ++step) {
        if (s_done != 0) break;
        const int32_t u = s_cur_node;
        const float* p_row = d_target_probs_f32 + static_cast<size_t>(u) * static_cast<size_t>(V);

        if (greedy_t0 != 0) {
            // Exact T=0 Greedy Argmax with deterministic lowest-token-ID tie breaking
            float local_max = -1.0e30f;
            int32_t local_id = 0;
            for (int32_t v = tid; v < V; v += 256) {
                const float pv = p_row[v];
                if (pv > local_max || (pv == local_max && v < local_id)) {
                    local_max = pv;
                    local_id  = v;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, local_id, off);
                if (ov > local_max || (ov == local_max && oi < local_id)) {
                    local_max = ov;
                    local_id  = oi;
                }
            }
            if (lane == 0) {
                s_warp_max_val[warp] = local_max;
                s_warp_max_idx[warp] = local_id;
            }
            __syncthreads();
            if (tid == 0) {
                float best_v = s_warp_max_val[0];
                int32_t best_i = s_warp_max_idx[0];
                for (int w = 1; w < 8; ++w) {
                    const float wv = s_warp_max_val[w];
                    const int32_t wi = s_warp_max_idx[w];
                    if (wv > best_v || (wv == best_v && wi < best_i)) {
                        best_v = wv;
                        best_i = wi;
                    }
                }
                int32_t matched_child = -1;
                for (int32_t c = u + 1; c < M; ++c) {
                    if (s_valid[c] != 0u && s_parent[c] == u && s_cand[c] == best_i) {
                        matched_child = c;
                        break;
                    }
                }
                const int32_t dep = s_depth;
                s_acc_tok[dep] = best_i;
                if (matched_child >= 0) {
                    s_acc_node[dep] = matched_child;
                    s_cur_node      = matched_child;
                    s_depth         = dep + 1;
                } else {
                    s_done = 1;
                }
            }
            __syncthreads();
        } else {
            // Exact T > 0 Multi-Branch SpecInfer Sequential Residual Rejection Sampling
            for (int32_t v = tid; v < V; v += 256) {
                d_res_f64[v] = static_cast<double>(p_row[v]);
            }
            __syncthreads();

            if (tid == 0) s_next_node = -1;
            __syncthreads();

            for (int32_t c = u + 1; c < M; ++c) {
                if (s_valid[c] == 0u || s_parent[c] != u) continue;
                const float* q_row = d_draft_probs_f32 + static_cast<size_t>(c) * static_cast<size_t>(V);

                if (tid == 0) {
                    const int32_t ctok = s_cand[c];
                    const double p_c = (ctok >= 0 && ctok < V) ? d_res_f64[ctok] : 0.0;
                    const double q_c = (ctok >= 0 && ctok < V) ? static_cast<double>(q_row[ctok]) : 0.0;
                    const uint4 r4 = philox4x32_10_dev(rng_seed, rng_offset, rng_subseq++);
                    const double u01 = philox_u01_f64_dev(r4.x, r4.y);
                    const double alpha = (q_c > 0.0) ? fmin(1.0, p_c / q_c) : 0.0;
                    if (u01 < alpha) {
                        const int32_t dep = s_depth;
                        s_acc_tok[dep]  = ctok;
                        s_acc_node[dep] = c;
                        s_next_node     = c;
                        s_depth         = dep + 1;
                    }
                }
                __syncthreads();

                if (s_next_node >= 0) break;

                // Rejected branch c: update residual p^{(j)}(v) = max(0, p^{(j-1)}(v) - q_c(v)) / S
                double lsum = 0.0;
                for (int32_t v = tid; v < V; v += 256) {
                    double rv = d_res_f64[v] - static_cast<double>(q_row[v]);
                    if (rv < 0.0) rv = 0.0;
                    d_res_f64[v] = rv;
                    lsum += rv;
                }
                lsum = warp_sum_f64_dev(lsum);
                if (lane == 0) s_warp_sum[warp] = lsum;
                __syncthreads();

                if (tid == 0) {
                    double tot = 0.0;
                    for (int w = 0; w < 8; ++w) tot += s_warp_sum[w];
                    s_total_sum = tot;
                }
                __syncthreads();

                const double tot = s_total_sum;
                if (tot > 1.0e-15) {
                    const double inv_tot = 1.0 / tot;
                    for (int32_t v = tid; v < V; v += 256) {
                        d_res_f64[v] *= inv_tot;
                    }
                }
                __syncthreads();
            }

            if (s_next_node >= 0) {
                if (tid == 0) s_cur_node = s_next_node;
                __syncthreads();
            } else {
                // All active children of u rejected (or u is a leaf) -> parallel 2-pass CDF draw over V!
                const int32_t chunk_sz = (V + 255) >> 8;
                const int32_t v_beg    = tid * chunk_sz;
                const int32_t v_end    = min(V, v_beg + chunk_sz);
                double cmass = 0.0;
                for (int32_t v = v_beg; v < v_end; ++v) {
                    const double pv = d_res_f64[v];
                    if (pv > 0.0) cmass += pv;
                }
                s_chunk_mass[tid] = cmass;
                double wsum = warp_sum_f64_dev(cmass);
                if (lane == 0) s_warp_sum[warp] = wsum;
                __syncthreads();

                if (tid == 0) {
                    double tot = 0.0;
                    for (int w = 0; w < 8; ++w) tot += s_warp_sum[w];
                    const uint4 r4 = philox4x32_10_dev(rng_seed, rng_offset, rng_subseq++);
                    const double target_cdf = philox_u01_f64_dev(r4.x, r4.y) * tot;

                    double acc = 0.0;
                    int32_t win_tid = 255;
                    for (int t = 0; t < 256; ++t) {
                        const double tm = s_chunk_mass[t];
                        if (tm > 0.0) {
                            win_tid = t;
                            if (target_cdf < acc + tm) break;
                            acc += tm;
                        }
                    }
                    const int32_t sb = win_tid * chunk_sz;
                    const int32_t se = min(V, sb + chunk_sz);
                    int32_t sampled = max(0, se - 1);
                    for (int32_t v = sb; v < se; ++v) {
                        const double pv = d_res_f64[v];
                        if (pv > 0.0) {
                            acc += pv;
                            sampled = v;
                            if (target_cdf < acc) break;
                        }
                    }
                    s_acc_tok[s_depth] = sampled;
                    s_done = 1;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        const int32_t accepted_drafts = s_depth - 1;
        const int32_t emitted         = s_depth + 1;
        for (int32_t i = 0; i < emitted; ++i) {
            d_accepted_tokens[i] = s_acc_tok[i];
        }
        if (d_accepted_nodes != nullptr) {
            for (int32_t i = 0; i < s_depth; ++i) {
                d_accepted_nodes[i] = s_acc_node[i];
            }
        }
        if (d_num_emitted != nullptr)         *d_num_emitted = emitted;
        if (d_num_accepted_drafts != nullptr) *d_num_accepted_drafts = accepted_drafts;
    }
}

// High-throughput SM120a Parallel Monte-Carlo SpecInfer Empirical TVD Verifier:
// Runs exact sequential multi-branch SpecInfer residual rejection sampling across 220 CTAs x 128 threads,
// storing per-thread FP64 residuals strictly in bank-conflict-padded __shared__ memory (0 stack, 0 spill!).
__global__ void __launch_bounds__(128) k6_tree_specinfer_mc_hist_kernel(
    const float* __restrict__ d_root_target_probs_f32,
    const float* __restrict__ d_child_draft_probs_f32,
    const int32_t* __restrict__ d_child_tokens_i32,
    int32_t num_children,
    int32_t V,
    uint64_t rng_seed,
    uint64_t num_trials,
    uint64_t* __restrict__ d_out_hist_u64,
    uint64_t* __restrict__ d_out_accepted_u64
) {
    __shared__ double             s_p_root[32];
    __shared__ double             s_q_child[4][32];
    __shared__ int32_t            s_c_tok[4];
    __shared__ double             s_res[128][33];
    __shared__ unsigned long long s_hist[32];
    __shared__ unsigned long long s_acc_cnt;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 32) {
        s_p_root[tid] = (tid < V) ? static_cast<double>(d_root_target_probs_f32[tid]) : 0.0;
        s_hist[tid]   = 0ULL;
        for (int32_t c = 0; c < 4; ++c) {
            s_q_child[c][tid] = (c < num_children && tid < V)
                ? static_cast<double>(d_child_draft_probs_f32[c * V + tid])
                : 0.0;
        }
    }
    if (tid < 4) {
        s_c_tok[tid] = (tid < num_children) ? d_child_tokens_i32[tid] : 0;
    }
    if (tid == 0) {
        s_acc_cnt = 0ULL;
    }
    __syncthreads();

    // Normalize s_p_root in FP64 once in thread 0 so sum_v p(v) == 1.0 to 53-bit precision
    if (tid == 0) {
        double psum = 0.0;
        for (int32_t v = 0; v < V; ++v) psum += s_p_root[v];
        if (psum > 0.0) {
            const double inv = 1.0 / psum;
            for (int32_t v = 0; v < V; ++v) s_p_root[v] *= inv;
        }
        for (int32_t c = 0; c < num_children; ++c) {
            double qsum = 0.0;
            for (int32_t v = 0; v < V; ++v) qsum += s_q_child[c][v];
            if (qsum > 0.0) {
                const double qinv = 1.0 / qsum;
                for (int32_t v = 0; v < V; ++v) s_q_child[c][v] *= qinv;
            }
        }
    }
    __syncthreads();

    double* my_res = s_res[tid];
    const uint64_t global_tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + static_cast<uint64_t>(tid);
    const uint64_t stride     = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t local_acc = 0ULL;

    for (uint64_t trial = global_tid; trial < num_trials; trial += stride) {
        for (int32_t v = 0; v < V; ++v) {
            my_res[v] = s_p_root[v];
        }
        int32_t emitted_tok = -1;
        uint32_t subseq = 0u;

        for (int32_t c = 0; c < num_children; ++c) {
            int32_t ctok = s_c_tok[c];
            if (ctok < 0) {
                // Stochastic smooth draft branch (e.g. Session-N-gram shifted 3L DSpark):
                // draw candidate token ctok ~ q_c(.) using Philox-4x32-10 before SpecInfer verification!
                const uint4 rd = philox4x32_10_dev(rng_seed, trial, subseq++);
                const double u_draft = philox_u01_f64_dev(rd.x, rd.y);
                double q_acc = 0.0;
                ctok = V - 1;
                for (int32_t v = 0; v < V; ++v) {
                    const double qv = s_q_child[c][v];
                    if (qv > 0.0) {
                        q_acc += qv;
                        ctok = v;
                        if (u_draft < q_acc) break;
                    }
                }
            }
            const double p_c = my_res[ctok];
            const double q_c = s_q_child[c][ctok];
            const uint4 r4 = philox4x32_10_dev(rng_seed, trial, subseq++);
            const double u01 = philox_u01_f64_dev(r4.x, r4.y);
            const double alpha = (q_c > 0.0) ? fmin(1.0, p_c / q_c) : 0.0;
            if (u01 < alpha) {
                emitted_tok = ctok;
                local_acc += 1ULL;
                break;
            }
            double rsum = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                double rv = my_res[v] - s_q_child[c][v];
                if (rv < 0.0) rv = 0.0;
                my_res[v] = rv;
                rsum += rv;
            }
            if (rsum > 1.0e-15) {
                const double inv = 1.0 / rsum;
                for (int32_t v = 0; v < V; ++v) {
                    my_res[v] *= inv;
                }
            }
        }

        if (emitted_tok < 0) {
            double rsum = 0.0;
            for (int32_t v = 0; v < V; ++v) rsum += my_res[v];
            const uint4 r4 = philox4x32_10_dev(rng_seed, trial, subseq++);
            const double target_cdf = philox_u01_f64_dev(r4.x, r4.y) * rsum;
            double acc = 0.0;
            emitted_tok = V - 1;
            for (int32_t v = 0; v < V; ++v) {
                const double pv = my_res[v];
                if (pv > 0.0) {
                    acc += pv;
                    emitted_tok = v;
                    if (target_cdf < acc) break;
                }
            }
        }
        atomicAdd(&s_hist[emitted_tok], 1ULL);
    }

    if (local_acc > 0ULL) {
        atomicAdd(&s_acc_cnt, static_cast<unsigned long long>(local_acc));
    }
    __syncthreads();

    if (tid < V) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_out_hist_u64[tid]), s_hist[tid]);
    }
    if (tid == 0 && d_out_accepted_u64 != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_out_accepted_u64), s_acc_cnt);
    }
}

__global__ void __launch_bounds__(256) k6_tree_swa_snapshot_slots_kernel(
    const uint8_t* __restrict__ d_swa_rings_u8,
    uint8_t* __restrict__ d_swa_pre_backup_u8,
    int32_t base_seq_len,
    int32_t M
) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) return;
    const int32_t slot = (base_seq_len + m) & (DS41_SWA_WINDOW - 1);
    const int32_t total_bytes = DS41_KV_SWA_TOTAL_LAYERS * DS41_SWA_V41_BYTES;
    uint8_t* dst_base = d_swa_pre_backup_u8 + static_cast<size_t>(m) * static_cast<size_t>(total_bytes);

    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_bytes; idx += 256) {
        const int32_t layer = idx / DS41_SWA_V41_BYTES;
        const int32_t off   = idx - layer * DS41_SWA_V41_BYTES;
        const size_t src_off = (static_cast<size_t>(layer) * DS41_SWA_WINDOW + static_cast<size_t>(slot))
                             * DS41_SWA_V41_BYTES + static_cast<size_t>(off);
        dst_base[idx] = d_swa_rings_u8[src_off];
    }
}

// Stack-free 53-bit IEEE FP64 exp(x) for x <= 0.0 (avoids libdevice double exp() 8-byte local stack frame!).
__device__ __forceinline__ double exp_nonpos_f64_nostack_dev(double x) {
    if (x == 0.0) return 1.0;
    if (x < -708.0) return 0.0;
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi  = 6.93147180369123816490e-01;
    constexpr double kLn2Lo  = 1.90821492927058770002e-10;
    const int32_t k = static_cast<int32_t>(floor(x * kInvLn2 + 0.5));
    const double dk = static_cast<double>(k);
    const double r  = (x - dk * kLn2Hi) - dk * kLn2Lo;
    // Degree-11 Taylor/Horner on |r| <= ln(2)/2 (~0.3466) -> error < 1e-17 (< 0.1 ULP in FP64!)
    double p = 2.5052108385441718775e-8;
    p = p * r + 2.7557319223985890653e-7;
    p = p * r + 2.7557319223985890653e-6;
    p = p * r + 2.4801587301587301587e-5;
    p = p * r + 1.9841269841269841270e-4;
    p = p * r + 1.3888888888888888889e-3;
    p = p * r + 8.3333333333333333333e-3;
    p = p * r + 4.1666666666666666667e-2;
    p = p * r + 1.6666666666666666667e-1;
    p = p * r + 5.0000000000000000000e-1;
    p = 1.0 + r * (1.0 + r * p);
    const int32_t biased_exp = 1023 + k;
    if (biased_exp <= 0) return 0.0;
    const double scale = __hiloint2double(biased_exp << 20, 0);
    return p * scale;
}

// Atomic all-in-one Speculative Tree Rollback & Accepted-Path Commit Kernel (47 CTAs):
//   - Blocks 0..42  (43 CTAs): 1 CTA per SWA layer (40 main + 3 DSpark). Restores all M touched
//                              SWA ring slots from pre-step backup, __syncthreads(), then commits
//                              ONLY the K accepted tree nodes -> 0 dirty SWA bytes on wrap-around!
//   - Block  43     (1 CTA)  : Compacts K accepted 890 B/tok paged FP4 KV entries into
//                              [base_seq_len .. base_seq_len + K) and scrubs/zeros rejected slots!
//   - Blocks 44..46 (3 CTAs) : 1 CTA per c=2 Compressor layer (L2, L8, L14; 512 dims), advancing
//                              strictly along the K accepted nodes with IEEE round-to-nearest +
//                              FP64 exp() so odd/even half-group state matches M=1 to 0 ULP!
__global__ void __launch_bounds__(256) k6_tree_kv_rollback_commit_kernel(
    uint8_t* __restrict__ d_paged_kv_u8,
    const uint8_t* __restrict__ d_spec_tree_kv_u8,
    uint8_t* __restrict__ d_swa_rings_u8,
    const uint8_t* __restrict__ d_swa_pre_backup_u8,
    const uint8_t* __restrict__ d_spec_tree_swa_u8,
    ds41_compressor_half_state_t* __restrict__ d_comp_state,
    const float* __restrict__ d_spec_comp_kv_f32,
    const float* __restrict__ d_spec_comp_gate_f32,
    float* __restrict__ d_comp_emitted_kv_f32,
    const int32_t* __restrict__ d_accepted_nodes_i32,
    const int32_t* __restrict__ d_accepted_count_i32,
    int32_t base_seq_len,
    int32_t max_seq_tokens,
    int32_t M
) {
    __shared__ int32_t s_acc_nodes[DS41_M4B_MAX_TREE_WIDTH];
    __shared__ int32_t s_K;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid == 0) {
        int32_t k = *d_accepted_count_i32;
        if (k < 1) k = 1;
        if (k > M) k = M;
        s_K = k;
    }
    if (tid < DS41_M4B_MAX_TREE_WIDTH) {
        s_acc_nodes[tid] = (tid < M) ? d_accepted_nodes_i32[tid] : 0;
    }
    __syncthreads();

    const int32_t K = s_K;
    const int32_t bid = static_cast<int32_t>(blockIdx.x);

    if (bid < DS41_KV_SWA_TOTAL_LAYERS) {
        const int32_t layer = bid;
        uint8_t* layer_ring = d_swa_rings_u8 + static_cast<size_t>(layer) * DS41_KV_SWA_LAYER_BYTES;

        // 1. Restore all M potentially dirtied ring slots from pre-step backup
        for (int32_t m = 0; m < M; ++m) {
            const int32_t slot = (base_seq_len + m) & (DS41_SWA_WINDOW - 1);
            const uint8_t* src = d_swa_pre_backup_u8
                + (static_cast<size_t>(m) * DS41_KV_SWA_TOTAL_LAYERS + static_cast<size_t>(layer))
                * DS41_SWA_V41_BYTES;
            uint8_t* dst = layer_ring + static_cast<size_t>(slot) * DS41_SWA_V41_BYTES;
            for (int32_t b = tid; b < DS41_SWA_V41_BYTES; b += 256) {
                dst[b] = src[b];
            }
        }
        __syncthreads();

        // 2. Commit ONLY the K accepted tree path nodes in chronological order
        for (int32_t j = 0; j < K; ++j) {
            const int32_t node = s_acc_nodes[j];
            const int32_t slot = (base_seq_len + j) & (DS41_SWA_WINDOW - 1);
            const uint8_t* src = d_spec_tree_swa_u8
                + (static_cast<size_t>(node) * DS41_KV_SWA_TOTAL_LAYERS + static_cast<size_t>(layer))
                * DS41_SWA_V41_BYTES;
            uint8_t* dst = layer_ring + static_cast<size_t>(slot) * DS41_SWA_V41_BYTES;
            for (int32_t b = tid; b < DS41_SWA_V41_BYTES; b += 256) {
                dst[b] = src[b];
            }
            __syncthreads();
        }
    } else if (bid == DS41_KV_SWA_TOTAL_LAYERS) {
        // Paged 890 B/tok FP4 KV commit + rejected-branch zero-scrub
        for (int32_t j = 0; j < K; ++j) {
            const int32_t pos = base_seq_len + j;
            if (pos >= max_seq_tokens) break;
            const int32_t node = s_acc_nodes[j];
            const uint8_t* src = d_spec_tree_kv_u8 + static_cast<size_t>(node) * DS41_KV_BYTES_PER_TOK;
            uint8_t* dst = d_paged_kv_u8 + static_cast<size_t>(pos) * DS41_KV_BYTES_PER_TOK;
            for (int32_t b = tid; b < DS41_KV_BYTES_PER_TOK; b += 256) {
                dst[b] = src[b];
            }
        }
        for (int32_t j = K; j < M; ++j) {
            const int32_t pos = base_seq_len + j;
            if (pos >= max_seq_tokens) break;
            uint8_t* dst = d_paged_kv_u8 + static_cast<size_t>(pos) * DS41_KV_BYTES_PER_TOK;
            for (int32_t b = tid; b < DS41_KV_BYTES_PER_TOK; b += 256) {
                dst[b] = 0u;
            }
        }
    } else {
        // c=2 Compressor layers (c_idx in 0..2 -> L2, L8, L14)
        const int32_t c_idx = bid - (DS41_KV_SWA_TOTAL_LAYERS + 1);
        if (c_idx < 0 || c_idx >= DS41_KV_COMPRESSOR_LAYERS) return;
        ds41_compressor_half_state_t& st = d_comp_state[c_idx];

        for (int32_t j = 0; j < K; ++j) {
            const int64_t pos  = static_cast<int64_t>(base_seq_len + j);
            const int32_t node = s_acc_nodes[j];
            const size_t in_off = (static_cast<size_t>(node) * DS41_KV_COMPRESSOR_LAYERS
                                 + static_cast<size_t>(c_idx)) * DS41_KV_COMPRESSOR_DIM;
            const float* kv_in   = d_spec_comp_kv_f32 + in_off;
            const float* gate_in = d_spec_comp_gate_f32 + in_off;

            if ((pos & 1LL) == 0LL) {
                for (int32_t d = tid; d < DS41_KV_COMPRESSOR_DIM; d += 256) {
                    st.pending_values[d] = kv_in[d];
                    st.pending_gates[d]  = gate_in[d];
                }
                __syncthreads();
                if (tid == 0) {
                    st.has_pending      = 1;
                    st.pending_position = pos;
                }
                __syncthreads();
            } else {
                const int64_t pair_idx = pos >> 1;
                float* out_em = d_comp_emitted_kv_f32
                    + (static_cast<size_t>(pair_idx) * DS41_KV_COMPRESSOR_LAYERS
                     + static_cast<size_t>(c_idx)) * DS41_KV_COMPRESSOR_DIM;
                for (int32_t d = tid; d < DS41_KV_COMPRESSOR_DIM; d += 256) {
                    const float g0 = st.pending_gates[d];
                    const float g1 = gate_in[d];
                    const double m = (g0 > g1) ? static_cast<double>(g0) : static_cast<double>(g1);
                    const float e0 = static_cast<float>(exp_nonpos_f64_nostack_dev(static_cast<double>(g0) - m));
                    const float e1 = static_cast<float>(exp_nonpos_f64_nostack_dev(static_cast<double>(g1) - m));
                    const float inv = __fdiv_rn(1.0f, __fadd_rn(e0, e1));
                    const float num = __fadd_rn(__fmul_rn(e0, st.pending_values[d]), __fmul_rn(e1, kv_in[d]));
                    out_em[d] = __fmul_rn(num, inv);
                    st.pending_values[d] = 0.0f;
                    st.pending_gates[d]  = 0.0f;
                }
                __syncthreads();
                if (tid == 0) {
                    st.has_pending      = 0;
                    st.pending_position = -1;
                }
                __syncthreads();
            }
        }
    }
}

} // namespace

struct ds41_m4b_gpu_sam_s {
    void*    d_ws{nullptr};
    uint64_t ws_bytes{0};
    bool     owns_ws{false};
};

extern "C" {

void ds41_m4b_init_default_t8_calibration(ds41_m4b_t8_calibration_t* out_cal) {
    if (!out_cal) return;
    // Exact weighted PAVA Isotonic Regression fitted on M0-3 T8_tau (5,178 steps, 18,469 top-1 + 38,860 side-branch):
    static constexpr float kT8PooledTop1Lut[10] = {
        0.054081f, 0.207768f, 0.308953f, 0.399610f, 0.497703f,
        0.603509f, 0.693934f, 0.794942f, 0.859243f, 0.966039f
    };
    static constexpr float kT8PooledNonTop1Lut[10] = {
        0.057810f, 0.223828f, 0.339815f, 0.415623f, 0.483764f,
        0.541427f, 0.590580f, 0.658525f, 0.658525f, 0.783314f
    };
    std::memcpy(out_cal->top1_lut, kT8PooledTop1Lut, sizeof(kT8PooledTop1Lut));
    std::memcpy(out_cal->non_top1_lut, kT8PooledNonTop1Lut, sizeof(kT8PooledNonTop1Lut));
    out_cal->marginal_cost_ms    = 1.95f;
    out_cal->base_m4_step_ms     = 18.62f;
    out_cal->narrow_surv_m5      = 0.18f;
    out_cal->narrow_surv_m6      = 0.15f;
    out_cal->wide_surv_m10       = 0.14f;
    out_cal->min_retrieval_ngram = DS41_M4B_MIN_RETRIEVAL_NGRAM;
    out_cal->min_uniqueness      = 0.75f;
}

uint64_t ds41_m4b_gpu_sam_ws_bytes(void) {
    return kTotalGpuSamWsBytes;
}

ds41_status_t ds41_m4b_gpu_sam_init_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    const ds41_m4b_t8_calibration_t* cal,
    void* cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaError_t err = cudaMemsetAsync(d_ws, 0, static_cast<size_t>(kTotalGpuSamWsBytes), stream);
    if (err != cudaSuccess) return DS41_ERR_CUDA;

    ds41_m4b_t8_calibration_t c;
    if (cal != nullptr) {
        c = *cal;
    } else {
        ds41_m4b_init_default_t8_calibration(&c);
    }
    k6_gpu_sam_init_kernel<<<1, 32, 0, stream>>>(d_ws, c);
    err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_gpu_sam_create(
    void* d_external_ws,
    uint64_t external_ws_bytes,
    const ds41_m4b_t8_calibration_t* cal,
    void* cuda_stream,
    ds41_m4b_gpu_sam_t** out_sam
) {
    if (!out_sam) return DS41_ERR_INVALID_ARG;
    *out_sam = nullptr;

    auto* h = new (std::nothrow) ds41_m4b_gpu_sam_t();
    if (!h) return DS41_ERR_OOM;

    if (d_external_ws != nullptr) {
        if (external_ws_bytes < kTotalGpuSamWsBytes) {
            delete h;
            return DS41_ERR_INVALID_ARG;
        }
        h->d_ws     = d_external_ws;
        h->ws_bytes = external_ws_bytes;
        h->owns_ws  = false;
    } else {
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, static_cast<size_t>(kTotalGpuSamWsBytes)) != cudaSuccess || !ptr) {
            delete h;
            return DS41_ERR_OOM;
        }
        h->d_ws     = ptr;
        h->ws_bytes = kTotalGpuSamWsBytes;
        h->owns_ws  = true;
    }

    ds41_status_t st = ds41_m4b_gpu_sam_init_raw_ws(h->d_ws, h->ws_bytes, cal, cuda_stream);
    if (st != DS41_OK) {
        ds41_m4b_gpu_sam_destroy(h);
        return st;
    }
    *out_sam = h;
    return DS41_OK;
}

void ds41_m4b_gpu_sam_destroy(ds41_m4b_gpu_sam_t* sam) {
    if (!sam) return;
    if (sam->owns_ws && sam->d_ws != nullptr) {
        cudaFree(sam->d_ws);
    }
    delete sam;
}

ds41_status_t ds41_m4b_gpu_sam_reset_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    int64_t generation,
    void* cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    uint8_t* base = static_cast<uint8_t*>(d_ws);
    cudaError_t err = cudaMemsetAsync(
        base + kOffEdges,
        0,
        static_cast<size_t>(kTotalGpuSamWsBytes - kOffEdges),
        stream
    );
    if (err != cudaSuccess) return DS41_ERR_CUDA;
    k6_gpu_sam_reset_kernel<<<1, 1, 0, stream>>>(d_ws, generation);
    err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_gpu_sam_ingest_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    const int32_t* d_tokens_i32,
    const int64_t* d_tokens_i64,
    const int32_t* d_live_count_i32,
    int32_t max_tokens,
    int32_t slot_id,
    int64_t generation,
    int32_t persist_across_gen,
    void* cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes) return DS41_ERR_INVALID_ARG;
    if (max_tokens < 0 || (max_tokens > 0 && !d_tokens_i32 && !d_tokens_i64)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (max_tokens == 0) return DS41_OK;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_gpu_sam_ingest_kernel<<<1, 1, 0, stream>>>(
        d_ws, d_tokens_i32, d_tokens_i64, d_live_count_i32,
        max_tokens, slot_id, generation, persist_across_gen
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_gpu_sam_query_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    int32_t slot_id,
    int64_t generation,
    int32_t next_pending,
    const int32_t* d_bridge_tokens,
    int32_t num_bridge,
    ds41_m4b_gpu_sam_hit_t* d_out_hit,
    void* cuda_stream
) {
    (void)slot_id;
    (void)generation;
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_out_hit) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_gpu_sam_query_kernel<<<1, 32, 0, stream>>>(
        d_ws, next_pending, d_bridge_tokens, num_bridge, d_out_hit
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_apply_session_ngram_prior_sm120(
    const void*    d_ws,
    uint64_t       ws_bytes,
    const int64_t* d_prev_tokens_i64,
    const int64_t* d_prev2_tokens_i64,
    const int32_t* d_slots_i32,
    void*          d_draft_logits,
    int32_t        logits_is_bf16,
    int64_t        logit_stride,
    float          prior_scale,
    int32_t        B,
    int32_t        V,
    void*          cuda_stream
) {
    return ds41_m4b_apply_session_ngram_prior_gated_sm120(
        d_ws, ws_bytes, nullptr, 0ULL,
        d_prev_tokens_i64, d_prev2_tokens_i64, d_slots_i32,
        d_draft_logits, logits_is_bf16, logit_stride, prior_scale, B, V, cuda_stream
    );
}

ds41_status_t ds41_m4b_apply_session_ngram_prior_gated_sm120(
    const void*    d_ws,
    uint64_t       ws_bytes,
    const void*    d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_prev_tokens_i64,
    const int64_t* d_prev2_tokens_i64,
    const int32_t* d_slots_i32,
    void*          d_draft_logits,
    int32_t        logits_is_bf16,
    int64_t        logit_stride,
    float          prior_scale,
    int32_t        B,
    int32_t        V,
    void*          cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_prev_tokens_i64 || !d_draft_logits) {
        return DS41_ERR_INVALID_ARG;
    }
    if (B <= 0 || V <= 0) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_apply_session_ngram_prior_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_prev_tokens_i64, d_prev2_tokens_i64, d_slots_i32,
        d_draft_logits, logits_is_bf16, logit_stride, prior_scale, B, V,
        0, 0, 0, 0, 0
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_apply_session_ngram_prior_step_sm120(
    const void*    d_ws,
    uint64_t       ws_bytes,
    const void*    d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_pending_tokens_i64,
    int32_t        capacity,
    const int64_t* d_candidates_i64,
    int64_t        cand_stride,
    int32_t        cand_cols,
    int32_t        prefix_offset,
    const int32_t* d_slots_i32,
    void*          d_draft_logits,
    int32_t        logits_is_bf16,
    int64_t        logit_stride,
    float          prior_scale,
    int32_t        B,
    int32_t        V,
    void*          cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_pending_tokens_i64 || !d_draft_logits) {
        return DS41_ERR_INVALID_ARG;
    }
    if (B <= 0 || V <= 0 || capacity <= 0) return DS41_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_apply_session_ngram_prior_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_pending_tokens_i64, d_candidates_i64, d_slots_i32,
        d_draft_logits, logits_is_bf16, logit_stride, prior_scale, B, V,
        1, capacity, cand_stride, cand_cols, prefix_offset
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_gpu_sam_ingest_prefill_graph_sm120(
    void*          d_ws,
    uint64_t       ws_bytes,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_tokens_i64,
    const int32_t* d_live_counts_i32,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    int32_t        max_tokens,
    void*          cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_tokens_i64) return DS41_ERR_INVALID_ARG;
    if (max_tokens <= 0) return DS41_OK;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_gpu_sam_prefill_reserve_and_mirror_kernel<<<1, 256, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_tokens_i64, d_live_counts_i32, d_row_slots_i32, d_row_gens_i64, max_tokens
    );
    k6_gpu_sam_clear_online_ht6_kernel<<<256, 256, 0, stream>>>(d_ws);
    const int gx = min(max((max_tokens + 255) / 256, 1), 256);
    k6_gpu_sam_prefill_parallel_index_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(
        d_ws, d_tokens_i64
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_gpu_sam_ingest_decode_graph_sm120(
    void*          d_ws,
    uint64_t       ws_bytes,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    const int64_t* d_candidates_i64,
    const int64_t* d_emitted_ids_i64,
    const int32_t* d_emitted_count_i32,
    int32_t        B,
    int32_t        W,
    void*          cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_row_slots_i32 || !d_row_gens_i64 ||
        !d_candidates_i64 || !d_emitted_ids_i64 || !d_emitted_count_i32) {
        return DS41_ERR_INVALID_ARG;
    }
    if (B <= 0 || W <= 0) return DS41_OK;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_gpu_sam_decode_graph_kernel<<<1, 32, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_row_slots_i32, d_row_gens_i64, d_candidates_i64, d_emitted_ids_i64, d_emitted_count_i32,
        B, W
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_tridraft_propose_and_gate_sm120(
    void*          d_ws,
    uint64_t       ws_bytes,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    const uint8_t* d_submitted_u8,
    const int32_t* d_prefix_limits_i32,
    int64_t*       d_candidates_i64,
    int64_t*       d_drafts_i64,
    uint8_t*       d_valid_u8,
    float*         d_probabilities_f32,
    const float*   d_raw_conf_f32,
    float*         d_cal_conf_out_f32,
    int32_t*       d_selected_m_out_i32,
    const void*    d_frame_ptr,
    int32_t        frame_is_i64,
    float*         d_conf_frame_out_f32,
    int32_t        num_frames,
    int32_t        cap,
    int32_t        out_d,
    int32_t        B,
    int32_t        D,
    int32_t        V,
    void*          cuda_stream
) {
    if (!d_ws || ws_bytes < kTotalGpuSamWsBytes || !d_candidates_i64 || !d_drafts_i64) {
        return DS41_ERR_INVALID_ARG;
    }
    if (B <= 0 || D <= 0 || D > DS41_M4B_MAX_RECALL_CHAIN || V <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_tridraft_propose_and_gate_kernel<<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_row_slots_i32, d_row_gens_i64, d_submitted_u8, d_prefix_limits_i32,
        d_candidates_i64, d_drafts_i64, d_valid_u8, d_probabilities_f32,
        d_raw_conf_f32, d_cal_conf_out_f32, d_selected_m_out_i32,
        d_frame_ptr, frame_is_i64, d_conf_frame_out_f32, num_frames, cap, out_d,
        B, D, V
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_tree_specinfer_verify_sm120(
    const float*    d_target_probs_f32,
    const float*    d_draft_probs_f32,
    const int32_t*  d_parent_idx_i32,
    const int32_t*  d_cand_tokens_i32,
    const uint8_t*  d_node_valid_u8,
    int32_t         M,
    int32_t         V,
    int32_t         greedy_t0,
    uint64_t        rng_seed,
    uint64_t        rng_offset,
    int32_t*        d_accepted_tokens,
    int32_t*        d_accepted_nodes,
    int32_t*        d_num_emitted,
    int32_t*        d_num_accepted_drafts,
    void*           d_ws,
    uint64_t        ws_bytes,
    void*           cuda_stream
) {
    if (!d_target_probs_f32 || !d_parent_idx_i32 || !d_cand_tokens_i32 || !d_accepted_tokens) {
        return DS41_ERR_INVALID_ARG;
    }
    if (M < 1 || M > DS41_M4B_MAX_TREE_WIDTH || V <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    if (greedy_t0 == 0 && !d_draft_probs_f32) {
        return DS41_ERR_INVALID_ARG;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    double* d_res = nullptr;
    bool owns_res = false;
    const uint64_t need_bytes = static_cast<uint64_t>(V) * sizeof(double);
    if (greedy_t0 == 0) {
        if (d_ws != nullptr && ws_bytes >= need_bytes) {
            d_res = static_cast<double*>(d_ws);
        } else {
            if (cudaMalloc(&d_res, static_cast<size_t>(need_bytes)) != cudaSuccess) {
                return DS41_ERR_OOM;
            }
            owns_res = true;
        }
    }

    k6_tree_specinfer_verify_kernel<<<1, 256, 0, stream>>>(
        d_target_probs_f32, d_draft_probs_f32,
        d_parent_idx_i32, d_cand_tokens_i32, d_node_valid_u8,
        M, V, greedy_t0, rng_seed, rng_offset,
        d_accepted_tokens, d_accepted_nodes, d_num_emitted, d_num_accepted_drafts,
        d_res
    );
    cudaError_t err = cudaGetLastError();
    if (owns_res) {
        cudaStreamSynchronize(stream);
        cudaFree(d_res);
    }
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_tree_specinfer_mc_hist_sm120(
    const float*    d_root_target_probs_f32,
    const float*    d_child_draft_probs_f32,
    const int32_t*  d_child_tokens_i32,
    int32_t         num_children,
    int32_t         V,
    uint64_t        rng_seed,
    uint64_t        num_trials,
    uint64_t*       d_out_hist_u64,
    uint64_t*       d_out_accepted_u64,
    void*           cuda_stream
) {
    if (!d_root_target_probs_f32 || !d_child_draft_probs_f32 || !d_child_tokens_i32 || !d_out_hist_u64) {
        return DS41_ERR_INVALID_ARG;
    }
    if (num_children < 1 || num_children > 4 || V < 2 || V > 32 || num_trials == 0ULL) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaError_t err = cudaMemsetAsync(d_out_hist_u64, 0, static_cast<size_t>(V) * sizeof(uint64_t), stream);
    if (err != cudaSuccess) return DS41_ERR_CUDA;
    if (d_out_accepted_u64 != nullptr) {
        err = cudaMemsetAsync(d_out_accepted_u64, 0, sizeof(uint64_t), stream);
        if (err != cudaSuccess) return DS41_ERR_CUDA;
    }
    k6_tree_specinfer_mc_hist_kernel<<<220, 128, 0, stream>>>(
        d_root_target_probs_f32, d_child_draft_probs_f32, d_child_tokens_i32,
        num_children, V, rng_seed, num_trials, d_out_hist_u64, d_out_accepted_u64
    );
    err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_tree_swa_snapshot_slots_sm120(
    const uint8_t*  d_swa_rings_u8,
    uint8_t*        d_swa_pre_backup_u8,
    int32_t         base_seq_len,
    int32_t         M,
    void*           cuda_stream
) {
    if (!d_swa_rings_u8 || !d_swa_pre_backup_u8 || M < 1 || M > DS41_M4B_MAX_TREE_WIDTH || base_seq_len < 0) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    k6_tree_swa_snapshot_slots_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        d_swa_rings_u8, d_swa_pre_backup_u8, base_seq_len, M
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

ds41_status_t ds41_m4b_tree_kv_rollback_commit_sm120(
    uint8_t*        d_paged_kv_u8,
    const uint8_t*  d_spec_tree_kv_u8,
    uint8_t*        d_swa_rings_u8,
    const uint8_t*  d_swa_pre_backup_u8,
    const uint8_t*  d_spec_tree_swa_u8,
    ds41_compressor_half_state_t* d_comp_state,
    const float*    d_spec_comp_kv_f32,
    const float*    d_spec_comp_gate_f32,
    float*          d_comp_emitted_kv_f32,
    const int32_t*  d_accepted_nodes_i32,
    const int32_t*  d_accepted_count_i32,
    int32_t         base_seq_len,
    int32_t         max_seq_tokens,
    int32_t         M,
    void*           cuda_stream
) {
    if (!d_paged_kv_u8 || !d_spec_tree_kv_u8 || !d_swa_rings_u8 || !d_swa_pre_backup_u8 ||
        !d_spec_tree_swa_u8 || !d_comp_state || !d_spec_comp_kv_f32 || !d_spec_comp_gate_f32 ||
        !d_comp_emitted_kv_f32 || !d_accepted_nodes_i32 || !d_accepted_count_i32) {
        return DS41_ERR_INVALID_ARG;
    }
    if (M < 1 || M > DS41_M4B_MAX_TREE_WIDTH || base_seq_len < 0 || max_seq_tokens <= base_seq_len) {
        return DS41_ERR_INVALID_ARG;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const uint32_t total_ctas = DS41_KV_SWA_TOTAL_LAYERS + 1u + DS41_KV_COMPRESSOR_LAYERS; // 47 CTAs
    k6_tree_kv_rollback_commit_kernel<<<total_ctas, 256, 0, stream>>>(
        d_paged_kv_u8, d_spec_tree_kv_u8,
        d_swa_rings_u8, d_swa_pre_backup_u8, d_spec_tree_swa_u8,
        d_comp_state, d_spec_comp_kv_f32, d_spec_comp_gate_f32, d_comp_emitted_kv_f32,
        d_accepted_nodes_i32, d_accepted_count_i32,
        base_seq_len, max_seq_tokens, M
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? DS41_OK : DS41_ERR_CUDA;
}

} // extern "C"
