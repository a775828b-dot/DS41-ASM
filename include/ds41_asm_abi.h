// SPDX-License-Identifier: Apache-2.0
// DS41-ASM Zero-Copy C ABI (M1..M5)
// Bare-metal SM120a Blackwell + Dual-Socket Zen 4 8-NUMA c=1 1M Super Single-Stream Engine.
#ifndef DS41_ASM_ABI_H
#define DS41_ASM_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Frozen DeepSeek-V4.1-Flash Model & Hardware Constants (M0-3 Calibrated)
// ============================================================================
#define DS41_NUM_LAYERS               40
#define DS41_ENCODER_LAYERS           20
#define DS41_DECODER_START            20
#define DS41_DECODER_LAYERS           20
#define DS41_NUM_EXPERTS              384
#define DS41_DSPARK_NUM_EXPERTS       128
#define DS41_HIDDEN_SIZE              5120
#define DS41_MOE_INTER_SIZE           2304
#define DS41_TOPK_EXPERTS             6
#define DS41_DSPARK_TOPK_EXPERTS      3
#define DS41_SWA_WINDOW               128
#define DS41_PYRAMID_MAX_ROWS         2541  /* 128 + 127 * (39 - 20) */
#define DS41_INDEX_N_HEADS            32
#define DS41_INDEX_HEAD_DIM           128
#define DS41_INDEX_TOPK               512
#define DS41_KV_BYTES_PER_TOK         890   /* 4 source layers: L2,L8,L14 (c=2) + L20 (c=1) */
#define DS41_A2_V41_FP4_BYTES         288   /* 256B E2M1 + 32B E4M3 (per-16) */
#define DS41_A3_INDEX_KV_BYTES        68    /* 64B E2M1 + 4B UE8M0 (per-32) */
#define DS41_SWA_V41_BYTES            528   /* 512B E4M3 + 16B UE8M0 (per-32) */
#define DS41_STAGE_NUM_SLABS          12
#define DS41_STAGE_TILE_EXPERTS       32
#define DS41_ME_STAR_CROSSOVER_DEFAULT 48.46
#define DS41_PERSIST_L2_TARGET_BYTES  (60ULL * 1024ULL * 1024ULL) /* SM120a hw max = 60.0 MiB */
#define DS41_MAX_PINNED_HOST_BYTES    (22ULL * 1024ULL * 1024ULL * 1024ULL)
#define DS41_ENGRAM_HEAD_DIM          256
#define DS41_ENGRAM_SCALE_DIM         8

// ============================================================================
// Status Codes
// ============================================================================
typedef enum ds41_status_e {
    DS41_OK = 0,
    DS41_ERR_INVALID_ARG = -1,
    DS41_ERR_CUDA = -2,
    DS41_ERR_OOM = -3,
    DS41_ERR_IO = -4,
    DS41_ERR_INVARIANT = -5,
    DS41_ERR_UNSUPPORTED = -6
} ds41_status_t;

// ============================================================================
// 1. Bare CUcontext 70.50 GiB Static VRAM Layout, L2 Clamp & OS Scheme B
// ============================================================================
typedef enum ds41_vram_tier_e {
    DS41_TIER_AUTO = 0,
    DS41_TIER_64K_S61 = 1,  /* Uncompressed FP8 dense + BF16 lm_head + 64K-LM + S=61 */
    DS41_TIER_64K_S63 = 2,  /* Uncompressed FP8 dense + BF16 lm_head + 64K-LM + S=63 */
    DS41_TIER_128K_S59 = 3  /* Uncompressed FP8 dense + BF16 lm_head + 128K-LM + S=59 */
} ds41_vram_tier_t;

typedef struct ds41_host_mem_snapshot_s {
    uint64_t mem_total_kb;
    uint64_t mem_available_kb;
    uint64_t mlocked_kb;
    uint64_t hugepages_total;
    uint64_t swap_total_kb;
    uint64_t swap_free_kb;
} ds41_host_mem_snapshot_t;

typedef struct ds41_vram_layout_info_s {
    int32_t device_id;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;
    uint64_t total_vram_bytes;
    uint64_t bare_ctx_free_bytes;
    uint64_t l2_cache_bytes;
    uint64_t persisting_l2_max_bytes;
    uint64_t persisting_l2_active_bytes;

    /* Partition sizes (bytes) - uncompressed dense & lm_head per T6 ruling */
    uint64_t part_a_dense_uncomp_bytes; /* 40L FP8 dense + BF16 lm_head + G16 + Engram wkv + ViT */
    uint64_t part_b_dspark_bytes;       /* 3L DSpark draft weights */
    uint64_t part_c_kv_sam_bytes;       /* 1.11M 890 B/tok FP4 KV + Full-1M SAM + StateBlock */
    uint64_t part_d_hot_slots_bytes;    /* S_hot permanently pinned hot experts */
    uint64_t part_e_workspace_bytes;    /* Static Layer-Major workspace + GPU Stage Ring */
    uint64_t total_allocated_bytes;
    uint64_t driver_headroom_bytes;

    ds41_vram_tier_t active_tier;
    int32_t hot_slots_per_layer;
    int32_t prefill_chunk_tokens;
    int32_t gpu_stage_ring_bufs;
    uint64_t hot_slot_vmm_evictions;    /* Hard invariant: MUST remain 0 */
} ds41_vram_layout_info_t;

typedef struct ds41_vram_pool_s ds41_vram_pool_t;

/* Create bare-metal static VRAM pool. Set dry_run_probe=0 for full physical allocation. */
ds41_status_t ds41_vram_pool_create(
    int32_t device_id,
    ds41_vram_tier_t requested_tier,
    uint64_t want_persist_l2_bytes,
    int32_t allocate_physical,
    ds41_vram_pool_t** out_pool
);

ds41_status_t ds41_vram_pool_get_info(
    const ds41_vram_pool_t* pool,
    ds41_vram_layout_info_t* out_info
);

/* Access statically allocated device pointers (NULL if allocate_physical==0) */
void* ds41_vram_pool_part_ptr(const ds41_vram_pool_t* pool, int32_t part_idx);

/* Dynamically clamp persisting L2 carveout to min(want_bytes, prop.persistingL2CacheMaxSize). */
ds41_status_t ds41_vram_pool_set_persisting_l2(
    ds41_vram_pool_t* pool,
    uint64_t want_bytes,
    uint64_t* out_actual_bytes
);

/* Explicitly assert hot_slot_vmm_evictions == 0 (fail-closed guard). */
uint64_t ds41_vram_pool_eviction_count(const ds41_vram_pool_t* pool);

void ds41_vram_pool_destroy(ds41_vram_pool_t* pool);

/* Read /proc/meminfo invariants (HugePages_Total, Mlocked, SwapFree). */
ds41_status_t ds41_read_host_mem_snapshot(ds41_host_mem_snapshot_t* out_snap);

/* OS Scheme B controller (T14 ruling: 112 compute CPUs performance + pm_qos=2..10 us,
 * 16 I/O CPUs left on schedutil; NEVER opens global /dev/cpu_dma_latency). */
typedef struct ds41_os_scheme_b_s ds41_os_scheme_b_t;

ds41_status_t ds41_os_scheme_b_apply(
    int32_t num_compute_cpus,
    int32_t pm_qos_us,
    ds41_os_scheme_b_t** out_ctrl
);
ds41_status_t ds41_os_scheme_b_restore(ds41_os_scheme_b_t* ctrl);

// ============================================================================
// 2. SM120a K2: DeepInfer A2/A3 FP4 KV + 32-Head Streaming Exact Top-512 Indexer
// ============================================================================
typedef struct ds41_k2_indexer_ws_s ds41_k2_indexer_ws_t;

/* Official DeepInfer A2 (V41_FP4_FORMAT, 288B/tok = 32 groups x 16 elems) PTX quantizer. */
ds41_status_t ds41_k2_quantize_a2_v41_fp4(
    const float* d_in,
    uint8_t* d_out_data,
    uint8_t* d_out_scale,
    int32_t n_groups16,
    void* cuda_stream
);

/* Official DeepInfer A3 (FP4_INDEX_KV_FORMAT, 68B/tok = 4 groups x 32 elems) PTX quantizer. */
ds41_status_t ds41_k2_quantize_a3_index_kv(
    const float* d_in,
    uint8_t* d_out_fp4,
    uint8_t* d_out_ue8m0,
    int32_t n_tokens,
    void* cuda_stream
);

/* Create reusable workspace for M1 K2 32-head MXFP4 exact Top-512 indexer. */
ds41_status_t ds41_k2_indexer_ws_create(
    int32_t max_m,
    int32_t max_n_kv,
    ds41_k2_indexer_ws_t** out_ws
);

void ds41_k2_indexer_ws_destroy(ds41_k2_indexer_ws_t* ws);

/* Single-layer 32-head weights_proj + ReLU + SM120a m16n8k64 MXFP4 streaming exact Top-512.
 * - Direct decode mode: d_cand_idx == NULL (scans [0 .. N_kv-1])
 * - Reindex mode (L24/28/32/36): d_cand_idx != NULL (gathers N_kv candidate physical slots) */
ds41_status_t ds41_k2_indexer_decode_top512(
    ds41_k2_indexer_ws_t* ws,
    const uint8_t* d_q_fp4,      /* [M, 32, 64] uint8 packed E2M1 */
    const uint8_t* d_q_sf,       /* [M, 32, 4]  uint8 UE8M0 */
    const float* d_w_head,       /* [M, 32]     float32 weights_proj */
    const uint32_t* d_k_fp4,     /* [N_pool, 16] uint32 packed E2M1 (64B/key) */
    const uint32_t* d_k_sf,      /* [N_pool]    uint32 (4x UE8M0 packed) */
    const int32_t* d_cand_idx,   /* NULL or [N_kv] candidate indices */
    int32_t* d_top512_out,       /* [M, 512]    int32 exact top-512 indices */
    int32_t M,
    int32_t N_kv,
    void* cuda_stream
);

/* Batched 4-source-layer decode indexer (L2/L8/L14 at N_half, L20 at N_full). */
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
);

/* Causal prefill chunk 32-head MXFP4 streaming exact Top-512:
 * For query index q_rel in [0..Q_len-1] at absolute position q_pos = q_pos_start + q_rel,
 * scores only keys k in [0..min(N_kv-1, q_pos)] (or k_pos <= q_pos) and emits exact Top-512. */
ds41_status_t ds41_k2_indexer_prefill_causal_top512(
    ds41_k2_indexer_ws_t* ws,
    const uint8_t* d_q_fp4,      /* [Q_len, 32, 64] */
    const uint8_t* d_q_sf,       /* [Q_len, 32, 4] */
    const float* d_w_head,       /* [Q_len, 32] */
    const uint32_t* d_k_fp4,     /* [N_kv, 16] */
    const uint32_t* d_k_sf,      /* [N_kv] */
    int32_t* d_top512_out,       /* [Q_len, 512] */
    int32_t Q_len,
    int32_t q_pos_start,
    int32_t N_kv,
    int32_t k_compress_ratio,    /* 2 for L2/L8/L14, 1 for L20 */
    void* cuda_stream
);

/* Required byte size for caller-owned CoreStorage/device workspace of ds41_k2_indexer_paged_top512. */
uint64_t ds41_k2_indexer_paged_ws_bytes(void);

/* Native SM120a Paged MXFP4 Streaming Exact Top-512 Indexer (M3.1 E2E Production Path):
 * Drop-in CUDA-Graph-safe replacement for b12x DSAFusedIndexerKernel across decode,
 * prefill/incremental, L24/28/32/36 Reindex, and L20 hierarchical block-8 candidate publication.
 * Paged index_k_cache layout: [num_pages, page_size * 68] uint8
 *   -> [page_size, 64] packed E2M1 bytes followed by [page_size, 4] UE8M0 scale bytes. */
ds41_status_t ds41_k2_indexer_paged_top512(
    const uint8_t*  d_q_fp4,          /* [Q, 32, 64] uint8 packed E2M1 */
    const uint8_t*  d_q_sf,           /* [Q, 32, 4]  uint8 UE8M0 */
    const void*     d_w_head,         /* [Q, 32]     BF16 (w_is_bf16=1) or FP32 (w_is_bf16=0) */
    int32_t         w_is_bf16,
    const uint8_t*  d_k_cache_pages,  /* [num_pages, page_stride_bytes] uint8 */
    int64_t         page_stride_bytes,/* page_size * 68 (4352 for ps=64, 8704 for ps=128) */
    int32_t         page_size,        /* 64 (L2/8/14 c=2) or 128 (L20 c=1) */
    const int32_t*  d_page_table,     /* [pt_rows, max_pages] int32 */
    int32_t         pt_rows,
    int32_t         pt_stride0,       /* stride(0) of page_table (0 = broadcast single row) */
    int32_t         max_pages,
    const int32_t*  d_request_ids,    /* optional [Q] int32 request index into page_table */
    const int32_t*  d_cache_lengths,  /* [Q] int32 exact per-query causal KV key count */
    const int32_t*  d_active_width,   /* optional [1] int32 active max width */
    const int32_t*  d_cand_in,        /* optional [Q, max_cand] int32 (L24/28/32/36 Reindex) */
    const int32_t*  d_cand_in_len,    /* optional [Q] int32 */
    int32_t         max_cand_in,
    int32_t*        d_top512_out,     /* [Q, 512] int32 exact Top-512 (-1 padded if len < 512) */
    int32_t*        d_cand_out,       /* optional [Q, max_cand_out] int32 (L20 top-2048 blocks * 8) */
    int32_t*        d_cand_out_len,   /* optional [Q] int32 */
    int32_t         max_cand_out,
    void*           d_ws_bytes,       /* caller-owned zero-init CoreStorage workspace (>= ws_bytes) */
    uint64_t        ws_bytes,
    int32_t         Q,
    void*           cuda_stream
);

// ============================================================================
// 3. Dual-Optane 4-Ring io_uring READ_FIXED + 5.72 GiB RAM Scale Engram Prefetcher
// ============================================================================
typedef struct ds41_engram_config_s {
    const char* optane_l1_safetensors_path;   /* O_RDONLY | O_DIRECT */
    const char* optane_l14_safetensors_path;  /* O_RDONLY | O_DIRECT */
    int32_t rings_per_drive;                  /* default 2 (4 rings total across 2 Optanes) */
    int32_t queue_depth;                      /* default 256 per ring */
    int32_t load_ram_scales;                  /* 1 = load 5.72 GiB F8_E8M0 scales into THP RAM */
    int32_t numa_node;                        /* physical NUMA node for bounce buffers (e.g., 5) */
    uint32_t max_rows_per_batch;              /* e.g. 65536 */
} ds41_engram_config_t;

typedef struct ds41_engram_stats_s {
    uint64_t l1_num_embeddings;
    uint64_t l14_num_embeddings;
    uint64_t ram_scale_bytes_loaded;
    uint64_t total_rows_requested;
    uint64_t total_unique_disk_reads;
    uint64_t total_ram_scale_hits;
    double last_prefetch_wall_ms;
    double last_effective_iops;
    double last_avg_io_us;
} ds41_engram_stats_t;

typedef struct ds41_engram_engine_s ds41_engram_engine_t;

ds41_status_t ds41_engram_create(
    const ds41_engram_config_t* cfg,
    ds41_engram_engine_t** out_eng
);

/* Submit asynchronous prefetch for L1 and/or L14 row IDs into caller-provided buffers:
 * out_w_fp8: [n_rows, 256] uint8 (F8_E4M3 weights from Optane READ_FIXED)
 * out_s_e8m0: [n_rows, 8]  uint8 (F8_E8M0 scales from 5.72 GiB THP RAM, 0 Optane IOPS!) */
ds41_status_t ds41_engram_submit_prefetch(
    ds41_engram_engine_t* eng,
    const uint64_t* l1_row_ids,
    uint32_t l1_n_rows,
    uint8_t* l1_out_w_fp8,
    uint8_t* l1_out_s_e8m0,
    const uint64_t* l14_row_ids,
    uint32_t l14_n_rows,
    uint8_t* l14_out_w_fp8,
    uint8_t* l14_out_s_e8m0,
    uint64_t* out_ticket
);

ds41_status_t ds41_engram_wait_ready(
    ds41_engram_engine_t* eng,
    uint64_t ticket,
    double* out_wait_ms
);

ds41_status_t ds41_engram_get_stats(
    const ds41_engram_engine_t* eng,
    ds41_engram_stats_t* out_stats
);

void ds41_engram_destroy(ds41_engram_engine_t* eng);

// ============================================================================
// 4. Exact L20..39 Causal Pyramid Tail (2,541 -> 128) + 12-Slab Ring DMA + Me*=48.5 Split
// ============================================================================
typedef struct ds41_pyramid_layer_plan_s {
    int32_t layer_id;           /* 20..39 */
    int32_t row_start;          /* absolute start token index in sequence [0..total_seq_len) */
    int32_t row_end;            /* exclusive end token index (= total_seq_len) */
    int32_t num_rows;           /* R_l = min(total_seq_len, 128 + 127 * (39 - layer_id)) */
    int32_t prev_row_start;     /* valid start index from layer l-1 (0 for L20) */
    int32_t trim_from_prev;     /* row_start - prev_row_start (127 in full pyramid) */
    int32_t is_kv_source_l20;   /* 1 for L20 (must write full chunk ca_cache & ica_cache first!) */
    int32_t is_reindex_layer;   /* 1 for L24, L28, L32, L36 (requires L20 candidate key fill) */
} ds41_pyramid_layer_plan_t;

typedef struct ds41_pyramid_plan_s {
    int32_t total_seq_len;
    int32_t chunk_start;
    int32_t chunk_len;
    int32_t swa_window;
    int32_t run_decoder_tail;   /* 1 if this chunk overlaps [total_seq_len - 2541 .. total_seq_len) */
    int32_t l20_chunk_rel_start;/* relative offset inside current chunk to slice at L20 entry */
    int32_t l20_chunk_rows;     /* rows of current chunk fed into L20 (<= 2541) */
    ds41_pyramid_layer_plan_t layers[DS41_DECODER_LAYERS];
} ds41_pyramid_plan_t;

/* Compute exact causal pyramid schedule for a sequence / prefill chunk. */
ds41_status_t ds41_pyramid_plan_chunk(
    int32_t total_seq_len,
    int32_t chunk_start,
    int32_t chunk_len,
    int32_t swa_window,
    ds41_pyramid_plan_t* out_plan
);

/* Compute exact legal SWA history window start: max(prev_row_start, max(0, row - (W - 1))). */
int32_t ds41_pyramid_legal_swa_start(
    int32_t row,
    int32_t prev_row_start,
    int32_t swa_window
);

/* Per-cold-expert continuous PCIe || CPU split decision at M_e* = 48.5 (T12 ruling). */
typedef struct ds41_dualbus_split_plan_s {
    int32_t num_hot_experts;
    int32_t num_pcie_cold_experts;
    int32_t num_cpu_cold_experts;
    int32_t pcie_cold_eids[DS41_NUM_EXPERTS];
    int32_t cpu_cold_eids[DS41_NUM_EXPERTS];
    double crossover_me_star;
    double est_pcie_ms;
    double est_cpu_ms;
    double est_layer_parallel_ms;
} ds41_dualbus_split_plan_t;

ds41_status_t ds41_dualbus_plan_layer_split(
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    double me_star_override,  /* <= 0 uses calibrated 48.46 */
    ds41_dualbus_split_plan_t* out_plan
);

/* Bounded CUDA-Graph-fixed Stage-DMA tile planner (M3.2 Step 4.4 ruling):
 * For any bucket with max_pcie_cold_slots > 0 (all k_gpu >= 1 tiles, e.g. 16 / 24 / 32 at
 * 512 / 768 / 1024 and 64..160 at 1536..8192), ranks ALL PCIe Stage-DMA slots strictly from
 * online prompt-actual cold expert_token_counts descending Top-K (NEVER pinning tile0 to an
 * offline static zipf_top_tile, eliminating the k_gpu==1 1M+1024 cold-route leak onto CPU).
 * When max_pcie_cold_slots <= 0, runs the unbounded continuous Me* = 48.46 makespan split. */
ds41_status_t ds41_dualbus_plan_layer_split_bounded(
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    int32_t max_pcie_cold_slots,
    double me_star_override,
    ds41_dualbus_split_plan_t* out_plan
);

/* 12-Slab Continuous Ring Pinned DMA Engine for XFW2-s2b 8-NUMA expert shards. */
typedef struct ds41_stage12_dma_s ds41_stage12_dma_t;

typedef struct ds41_stage12_stats_s {
    int32_t num_slabs;
    uint64_t slab_bytes;
    uint64_t total_pinned_bytes;
    uint64_t tiles_transferred;
    uint64_t total_bytes_transferred;
    uint64_t s2b_inline_chunks;
    uint64_t s2b_escape_chunks;
    double total_repack_ms;
    double total_dma_ms;
    double sustained_h2d_gbs;
} ds41_stage12_stats_t;

ds41_status_t ds41_stage12_dma_create(
    const char* s2b_manifest_json_path, /* O_RDONLY XFW2-s2b manifest.json */
    int32_t num_slabs,                  /* default 12 */
    int32_t gpu_ring_bufs,              /* e.g. 4..8 GPU staging ring buffers */
    ds41_stage12_dma_t** out_dma
);

/* Stream an entire encoder layer's cold-expert tiles (e.g. 11 tiles x 32 experts)
 * from 8-NUMA XFW2-s2b into device ring buffers with AVX-512 s2b 0-ULP repack + H2D overlap. */
ds41_status_t ds41_stage12_stream_layer_tiles(
    ds41_stage12_dma_t* dma,
    int32_t layer_id,
    const int32_t* cold_eids,
    int32_t n_cold_eids,
    void* const* d_ring_ptrs,
    int32_t n_ring_bufs,
    double* out_wall_ms,
    double* out_repack_ms
);

ds41_status_t ds41_stage12_get_stats(
    const ds41_stage12_dma_t* dma,
    ds41_stage12_stats_t* out_stats
);

void ds41_stage12_dma_destroy(ds41_stage12_dma_t* dma);

// ============================================================================
// 5. M2 Op-3/Op-4: Dual-Socket 8-NUMA Zen 4 ds41_hybrid Barrier-Free Engine
// ============================================================================
#define DS41_ZEN4_NUM_NODES       8
#define DS41_ZEN4_DEFAULT_LANES   14  /* 112 compute threads; leaves 16 I/O CPUs for OS Scheme B */
#define DS41_ZEN4_MAX_LANES       48
#define DS41_ZEN4_MAX_GROUP_M     64
#define DS41_ZEN4_MAX_GROUPS      256

typedef enum ds41_gated_act_e {
    DS41_ACT_SWIGLU = 0,
    DS41_ACT_CLAMPED_SWIGLU = 1,  /* DeepSeek-V4.1-Flash: limit=10.0 */
    DS41_ACT_SITU = 2
} ds41_gated_act_t;

typedef struct ds41_zen4_group_s {
    uint16_t expert_id;           /* local layer expert id [0..383] or global id in external mode */
    uint8_t  m;                   /* tokens routed to this expert [1..DS41_ZEN4_MAX_GROUP_M] */
    uint8_t  is_l3_hot;           /* 1 if prestashed into L3 */
    uint16_t row_base;            /* offset into mid_bf16[row_base .. row_base + m) */
    uint16_t _pad;
    uint8_t  tokens[DS41_ZEN4_MAX_GROUP_M];
    float    weights[DS41_ZEN4_MAX_GROUP_M];
} ds41_zen4_group_t;

typedef struct ds41_zen4_stats_s {
    int32_t  num_nodes;
    int32_t  active_lanes;
    int32_t  layers_resident;
    uint64_t total_calls;
    uint64_t total_routes;
    uint64_t total_prestash_calls;
    uint64_t total_prestash_aborts;
    double   last_call_us;
    double   avg_us_per_route;
} ds41_zen4_stats_t;

typedef struct ds41_zen4_engine_s ds41_zen4_engine_t;

/* Exhaustive 4,096-pair (256 UE8M0 scales x 16 E2M1 nibbles) 0-ULP gate. Returns 0 on PASS. */
int32_t ds41_zen4_verify_4096_0ulp(void);

/* Create persistent 8-NUMA Zen 4 ds41_hybrid engine over O_RDONLY XFW2-s2b shards.
 * Set manifest_path=NULL for external-shard / synthetic-test mode. */
ds41_status_t ds41_zen4_engine_create(
    const char* s2b_manifest_json_path,
    int32_t lanes_per_node,       /* default 14 (112 compute threads, OS Scheme B safe) */
    int32_t preload_layer_count,  /* 0=on-demand, 40=all layers into NUMA THP RAM */
    ds41_zen4_engine_t** out_eng
);

ds41_status_t ds41_zen4_ensure_layer_resident(
    ds41_zen4_engine_t* eng,
    int32_t layer_id
);

/* Execute one MoE layer across all 8 NUMA nodes using ds41_hybrid barrier-free
 * per-expert atomic pipelining (Down(e) || Gate/Up(e+1)) + E-outer local stack Down.
 * - out_f32: [num_tokens, hidden] float32 (may be NULL if out_bf16 != NULL and single-pass)
 * - out_bf16: optional [num_tokens, hidden] uint16 BF16 packed directly from L1D stack. */
ds41_status_t ds41_zen4_forward_layer(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* x_bf16,
    int32_t num_tokens,
    const ds41_zen4_group_t* groups,
    int32_t num_groups,
    float* out_f32,
    uint16_t* out_bf16
);

/* Scalar FP32 bit-exact reference for single-layer XFW2-s2b MoE (for 0-ULP auditing). */
ds41_status_t ds41_zen4_forward_layer_ref(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* x_bf16,
    int32_t num_tokens,
    const ds41_zen4_group_t* groups,
    int32_t num_groups,
    float* out_f32,
    uint16_t* out_bf16
);

/* Toggle barrier-free per-expert pipelining (1=default ON, 0=full-barrier A/B control). */
void ds41_zen4_set_barrier_free(ds41_zen4_engine_t* eng, int32_t enable);

/* Pre-attention mHC pre-gate interruptible L3 prestash across all 8 NUMA nodes. */
ds41_status_t ds41_zen4_prestash_l3(
    ds41_zen4_engine_t* eng,
    int32_t layer_id,
    const uint16_t* expert_ids,
    int32_t num_experts
);

void ds41_zen4_abort_prestash(ds41_zen4_engine_t* eng);

ds41_status_t ds41_zen4_get_stats(
    const ds41_zen4_engine_t* eng,
    ds41_zen4_stats_t* out_stats
);

void ds41_zen4_engine_destroy(ds41_zen4_engine_t* eng);

/* Zero-copy external-shard worker FFI so an external 8-NUMA thread pool executes
 * the EXACT same csrc/engine_zen4.cpp ds41_hybrid barrier-free microkernel. */
typedef struct ds41_zen4_ext_worker_ctx_s {
    const uint8_t* gu_base_ptrs[DS41_ZEN4_MAX_GROUPS];
    const uint8_t* dn_base_ptrs[DS41_ZEN4_MAX_GROUPS];
    const uint8_t* esc_static;
    uint64_t       esc_static_len;
    const uint8_t* esc_dyn;
    uint64_t       esc_dyn_len;
    const uint16_t* x_bf16;
    uint16_t*      mid_bf16;
    float*         out_f32;
    uint16_t*      out_bf16;
    const ds41_zen4_group_t* groups;
    uint32_t       num_groups;
    uint32_t       num_tokens;
    uint32_t       hidden;
    uint32_t       inter;
    uint32_t       inter_col_off;
    uint32_t       inter_per_node;
    uint32_t       hidden_col_off;
    uint32_t       hidden_per_node;
    uint32_t       act_kind;
    float          act_limit;
    float          act_up_cap;
    uint32_t       scale_2b;
    uint32_t       num_nodes;
    uint32_t       skip_inactive_zero;
    uint64_t       active_tok_mask[4];
} ds41_zen4_ext_worker_ctx_t;

/* Shared cross-NUMA per-expert pipeline counters for external-pool barrier-free FFI. */
typedef struct ds41_zen4_pipeline_sync_s ds41_zen4_pipeline_sync_t;

ds41_zen4_pipeline_sync_t* ds41_zen4_pipeline_sync_create(void);
void ds41_zen4_pipeline_sync_reset(ds41_zen4_pipeline_sync_t* sync, uint32_t num_groups, uint64_t seq);
void ds41_zen4_pipeline_sync_destroy(ds41_zen4_pipeline_sync_t* sync);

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
);

/* M6: C++ AVX-512 BulkMoeForward pre-unpacked L1D fused microkernels (0-ULP bit-exact) */
typedef struct ds41_zen4_bulk_expert_s {
    uint16_t expert_id;
    uint16_t _pad;
    uint32_t tok_off;
    uint32_t m;
} ds41_zen4_bulk_expert_t;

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
);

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
);

// ============================================================================
// 6. M2 Op-1/Op-2: SM120a Persistent L2 Fused Kernels & Decode Megakernel
// ============================================================================

/* K1: Fused 4-stream dynamic mHC (hc_fn [24, 20480] + 20-iter Sinkhorn-Knopp) + RMSNorm (eps=1e-20)
 *     + MXFP8 quantize + optional H_post [M, 4] / doubly-stochastic H_res [M, 16] outputs */
ds41_status_t ds41_k1_mhc_dynamic_sinkhorn(
    const uint16_t* d_streams_bf16,   /* [M, 4, 5120] BF16 4-stream mHC state */
    const float*    d_hc_fn,          /* [24, 20480] F32 dynamic projection matrix */
    const float*    d_hc_base,        /* [24] F32 (pre[0..3], post[4..7], res[8..23]) */
    const float*    d_hc_scale,       /* [3] F32 (alpha_pre, alpha_post, alpha_res) */
    const uint16_t* d_norm_w_bf16,    /* [5120] BF16 RMSNorm weight */
    uint8_t*        d_out_fp8,        /* [M, 5120] E4M3 quantized normalized input */
    uint8_t*        d_out_sf,         /* [M, 160]  UE8M0 block-32 scales */
    uint16_t*       d_out_bf16,       /* optional [M, 5120] BF16 normalized input */
    float*          d_out_h_pre,      /* optional [M, 4]  F32 dynamic H_pre */
    float*          d_out_h_post,     /* optional [M, 4]  F32 dynamic H_post */
    float*          d_out_h_res,      /* optional [M, 16] F32 20-iter Sinkhorn doubly-stochastic 4x4 */
    int32_t         M,
    int32_t         sinkhorn_iters,   /* default 20 */
    void*           cuda_stream
);

/* K1: Fused 4-stream mHC combine + RMSNorm (eps=1e-20) + MXFP8 quantize + pre-gate probe
 *     Automatically executes full dynamic hc_fn 20-iter Sinkhorn when d_hc_fn != NULL. */
ds41_status_t ds41_k1_mhc_norm_mxfp8_pregate(
    const uint16_t* d_streams_bf16,   /* [M, 4, 5120] BF16 4-stream mHC state */
    const float*    d_hc_fn,          /* [24, 20480] F32 (or precomputed weights [M, 4]) */
    const float*    d_hc_base,        /* [24] F32 */
    const float*    d_hc_scale,       /* [3] F32 */
    const uint16_t* d_norm_w_bf16,    /* [5120] BF16 RMSNorm weight */
    const uint16_t* d_pregate_w_bf16, /* optional [384, 5120] BF16 router weight for pre-gate */
    const float*    d_pregate_bias,   /* optional [384] F32 router bias */
    uint8_t*        d_out_fp8,        /* [M, 5120] E4M3 quantized normalized input */
    uint8_t*        d_out_sf,         /* [M, 160]  UE8M0 block-32 scales */
    uint16_t*       d_out_bf16,       /* optional [M, 5120] BF16 normalized input */
    uint16_t*       d_pregate_eids,   /* optional [16] top pre-gate expert IDs for L3 prestash */
    int32_t         M,
    int32_t         hidden,
    int32_t         pregate_topk,
    void*           cuda_stream
);

/* K1: Uncompressed FP8 E4M3 + UE8M0 GEMV/GEMM (wqa_wkva [1856, 5120], wq_b [32768, 1280], etc.)
 * Exploits 60.0 MiB persisting L2 carveout when weights are prefetched during gpu_wait_cpu. */
ds41_status_t ds41_k1_fp8_dense_gemm(
    const uint8_t*  d_x_fp8,          /* [M, K] E4M3 */
    const uint8_t*  d_x_sf,           /* [M, K/32] UE8M0 */
    const uint8_t*  d_w_fp8,          /* [N, K] E4M3 row-major */
    const uint8_t*  d_w_sf,           /* [N/32, K/32] or [N, K/32] UE8M0 */
    int32_t         sf_row_block,     /* 32 for 32x32 checkpoint scales, 1 for 1x32 per-row */
    uint16_t*       d_out_bf16,       /* [M, N] BF16 */
    int32_t         M,
    int32_t         N,
    int32_t         K,
    int32_t         use_persist_l2,
    void*           cuda_stream
);

/* K3: Fused Shared Expert w13 -> Clamped SwiGLU (limit=10.0) -> MXFP8 -> shared_w2
 * Replaces low-bandwidth shared_w2_mxfp8 (~464 GB/s) with >1.05 TB/s fused SM120a kernel. */
ds41_status_t ds41_k3_fused_shared_expert(
    const uint8_t*  d_x_fp8,          /* [M, 5120] E4M3 */
    const uint8_t*  d_x_sf,           /* [M, 160]  UE8M0 */
    const uint8_t*  d_w13_fp8,        /* [4608, 5120] E4M3 (w1=[0..2304), w3=[2304..4608)) */
    const uint8_t*  d_w13_sf,         /* [144, 160] UE8M0 (32x32) or [4608, 160] (1x32) */
    const uint8_t*  d_w2_fp8,         /* [5120, 2304] E4M3 */
    const uint8_t*  d_w2_sf,          /* [160, 72] UE8M0 (32x32) or [5120, 72] (1x32) */
    int32_t         sf_row_block,
    uint8_t*        d_mid_fp8,        /* [M, 2304] workspace */
    uint8_t*        d_mid_sf,         /* [M, 72]   workspace */
    uint16_t*       d_out_bf16,       /* [M, 5120] BF16 shared expert output */
    int32_t         M,
    float           swiglu_limit,     /* 10.0 */
    int32_t         accumulate_into_out,
    void*           cuda_stream
);

/* K3: CUDA-Graph-safe BF16-input Fused Shared Expert (quantizes BF16 -> MXFP8 + w13 + SwiGLU + w2,
 * L2::evict_first, caller-owned 256 KiB scratch d_ws_u8, zero cudaMalloc, M=1..16). */
ds41_status_t ds41_k3_fused_shared_expert_bf16(
    const uint16_t* d_x_bf16,         /* [M, 5120] BF16 */
    const uint8_t*  d_w13_fp8,        /* [4608, 5120] E4M3 */
    const uint8_t*  d_w13_sf,         /* [144, 160] (32x32) or [4608, 160] (1x32) UE8M0 */
    const uint8_t*  d_w2_fp8,         /* [5120, 2304] E4M3 */
    const uint8_t*  d_w2_sf,          /* [160, 72] (32x32) or [5120, 72] (1x32) UE8M0 */
    int32_t         sf_row_block,
    uint8_t*        d_ws_u8,          /* >= 262144 B persistent workspace */
    uint16_t*       d_out_bf16,       /* [M, 5120] BF16 */
    int32_t         M,
    float           swiglu_limit,
    int32_t         accumulate_into_out,
    void*           cuda_stream
);

/* K3: Fast SM120a Router Gate (BF16 [384, 5120]) + sqrtsoftplus + bias + Top-6 selection */
ds41_status_t ds41_k3_router_top6(
    const uint16_t* d_x_bf16,         /* [M, 5120] BF16 */
    const uint16_t* d_gate_w_bf16,    /* [384, 5120] BF16 */
    const float*    d_gate_bias_f32,  /* [384] F32 */
    int32_t*        d_topk_ids,       /* [M, 6] int32 */
    float*          d_topk_weights,   /* [M, 6] float32 (scaled by routed_scaling_factor=1.5) */
    int32_t         M,
    float           routed_scaling_factor,
    void*           cuda_stream
);

/* K3: CUDA-Graph-safe Fused Single-Launch Router Gate + Top-6 (uses caller-owned CoreStorage counter) */
ds41_status_t ds41_k3_router_top6_fused(
    const uint16_t* d_x_bf16,
    const uint16_t* d_gate_w_bf16,
    const float*    d_gate_bias_f32,
    const int32_t*  d_num_valid_tokens,
    float*          d_logits_ws,
    float*          d_selected_logits,
    int32_t*        d_topk_ids,
    float*          d_topk_weights,
    uint32_t*       d_arrive_counter,   /* [1] zero-initialized persistent CoreStorage counter */
    int32_t         M,
    float           routed_scaling_factor,
    void*           cuda_stream
);

/* K3: CUDA-Graph-safe Single-Launch Fused Pre-Attention mHC Pre-Gate (caller-owned CoreStorage counter) */
ds41_status_t ds41_k3_mhc_pregate_hint_fused_sm120(
    const uint16_t* d_x_pre_bf16,
    const uint16_t* d_router_w_bf16,
    const float*    d_router_bias_f32,
    const int32_t*  d_hot_slot_map,
    float*          d_scores_f32,
    uint32_t*       d_pregate_seq_u32,
    uint32_t*       mb_abort_pad_u32,
    uint32_t*       d_arrive_counter,   /* [1] zero-initialized persistent CoreStorage counter */
    int32_t         layer_id,
    int32_t         T,
    void*           cuda_stream
);

/* K3: CUDA-Graph-safe Router Gate + Top-6 with optional device valid-token count (M=1..16). */
ds41_status_t ds41_k3_router_top6_v2(
    const uint16_t* d_x_bf16,
    const uint16_t* d_gate_w_bf16,
    const float*    d_gate_bias_f32,
    const int32_t*  d_num_valid_tokens, /* optional [1] int32 */
    float*          d_logits_ws,        /* [M, 384] caller-owned scratch */
    float*          d_selected_logits,  /* optional [M, 6] F32 */
    int32_t*        d_topk_ids,         /* [M, 6] int32 */
    float*          d_topk_weights,     /* [M, 6] float32 */
    int32_t         M,
    float           routed_scaling_factor,
    void*           cuda_stream
);

/* K3 (M4a): CUDA-Graph-safe Single-Wave Fused 3L DSpark Draft Router (BF16 [128, 5120] + sqrtsoftplus + bias + Top-3). */
ds41_status_t ds41_k3_router_top3_e128_v2(
    const uint16_t* d_x_bf16,
    const uint16_t* d_gate_w_bf16,      /* [128, 5120] BF16 */
    const float*    d_gate_bias_f32,    /* optional [128] F32 */
    const int32_t*  d_num_valid_tokens, /* optional [1] int32 */
    float*          d_logits_ws,        /* [M, 128] caller-owned scratch */
    float*          d_selected_logits,  /* optional [M, 3] F32 */
    int32_t*        d_topk_ids,         /* [M, 3] int32 */
    float*          d_topk_weights,     /* [M, 3] float32 */
    uint32_t*       d_arrive_counter,   /* optional [1] zero-init persistent CoreStorage counter for 1-launch 64-CTA wave */
    int32_t         M,
    float           routed_scaling_factor,
    void*           cuda_stream
);

/* K3: Async 60.0 MiB Persisting L2 Prefetch of next layer's uncompressed FP8 dense weights
 * (wqa_wkva + wq_b) launched on low-priority stream / inside gpu_wait_cpu idle window. */
ds41_status_t ds41_k3_configure_persist_l2_window(
    void*           cuda_stream,
    const void*     base_ptr,
    uint64_t        num_bytes,
    float           hit_ratio
);

ds41_status_t ds41_k3_l2_prefetch_next_layer(
    const void*     d_wqa_wkva,
    uint64_t        wqa_wkva_bytes,
    const void*     d_wqb,
    uint64_t        wqb_bytes,
    uint32_t*       d_sink_u32,
    void*           cuda_stream
);

/* Cooperative zero-overhead decode combine + optional fused shared_out add +
 * 109-SM GPU-L2-synchronized cpu_done-aborting L2 prefetch of Layer l+1 (wqa_wkva + wq_b + wo_a).
 * - Block 0 performs the exact bit-identical CPU mailbox spin-wait, immediately publishes
 *   d_seq_state[2] = expected in GPU L2 (ZERO PCIe polling from Blocks 1..109!), and fuses
 *   out += cpu_out (+ shared_out).
 * - Blocks 1..109 prefetch Layer l+1 wqa_wkva -> wq_b -> wo_a (<= 82.25 MiB <= 96 MiB L2)
 *   using 32-byte-sector ld.global.ca.v4.u32 while GPU-L2 d_seq_state[2] < expected,
 *   aborting within ~2.8 us when CPU finishes. */
ds41_status_t ds41_k3_combine_l2_prefetch_sm120(
    uint64_t*       mb_done_seq,
    uint32_t*       mb_done_status,
    uint32_t*       mb_abort_flag,
    uint64_t*       mb_gpu_wait_ns,
    uint32_t*       mb_combine_calls,
    uint32_t*       mb_cpu_early_calls,
    const uint32_t* mb_door_flags,
    const uint64_t* mb_active_tok_mask,
    const uint16_t* mb_cpu_out_bf16,
    uint64_t*       d_seq_state,       /* [1]=expected_seq, [2]=gpu_done_seq (L2 flag) */
    uint16_t*       d_out_bf16,        /* [T, H] in/out */
    const uint16_t* d_shared_out_bf16, /* optional [T, H] BF16 fused add (may be NULL) */
    const void*     d_next_wqa_wkva,   /* optional Layer l+1 wqa_wkva (may be NULL) */
    uint64_t        next_wqa_bytes,
    const void*     d_next_wqb,        /* optional Layer l+1 wq_b (may be NULL) */
    uint64_t        next_wqb_bytes,
    const void*     d_next_woa,        /* optional Layer l+1 wo_a (may be NULL) */
    uint64_t        next_woa_bytes,
    uint32_t*       d_l2_sink_u32,
    int32_t         T,
    int32_t         H,
    uint64_t        timeout_ns,
    void*           cuda_stream
);

/* Pre-attention mHC Pre-Gate Cold-Expert Predictor (Op-4, ~4 us on SM120a):
 * Runs right after Layer l attention mHC norm (~140 us BEFORE hybrid_moe_dispatch),
 * computes exact sqrtsoftplus(x @ router_w^T) + router_bias (skipping hot_slot_map[e] >= 0),
 * selects top-8 cold expert IDs, and publishes them with coalesced PCIe stores into
 * mailbox AbortLine._pad[0..7] so the idle 8-NUMA Zen 4 CPU workers immediately prestash
 * those exact experts into L3 during Attention+WO. */
ds41_status_t ds41_k3_mhc_pregate_hint_sm120(
    const uint16_t* d_x_pre_bf16,      /* [T, 5120] pre-attention mHC normalized input */
    const uint16_t* d_router_w_bf16,   /* [384, 5120] BF16 router weight */
    const float*    d_router_bias_f32, /* [384] optional FP32 correction bias (may be NULL) */
    const int32_t*  d_hot_slot_map,    /* [384] >=0 means GPU-hot (skip), <0 means CPU-cold */
    float*          d_scores_f32,      /* [384] device scratch */
    uint32_t*       d_pregate_seq_u32, /* [1] monotonic device counter */
    uint32_t*       mb_abort_pad_u32,  /* [8] Mapped-Host AbortLine._pad[0..7] */
    int32_t         layer_id,
    int32_t         T,
    void*           cuda_stream
);

/* Lightweight SM120a 32-byte-sector L2 prefetch for a single weight buffer (e.g. 40 MiB wo_b)
 * launched with bounded CTA count (e.g. 28/110 SMs) on a side stream during sparse MLA decode. */
ds41_status_t ds41_k3_l2_prefetch_buffer_sm120(
    const void*     d_buf,
    uint64_t        num_bytes,
    int32_t         num_ctas,
    uint32_t*       d_l2_sink_u32,
    void*           cuda_stream
);

/* K5: SM120a MXFP4 Hot-Slot Grouped MoE with mandatory ld.global.L2::evict_first
 * streaming cache hints (prevents hot-slot experts from thrashing the 60 MiB persisting L2!)
 * + Deterministic EBD (Exact Bit-Deterministic) FP32 ordered route accumulation. */
ds41_status_t ds41_k5_hot_moe_mxfp4_evict_first(
    const uint16_t* d_x_bf16,         /* [M, 5120] BF16 */
    const uint8_t*  d_hot_w13_fp4,    /* [S_hot, 4608, 2560] packed E2M1 */
    const uint8_t*  d_hot_w13_sf,     /* [S_hot, 4608, 160]  UE8M0 */
    const uint8_t*  d_hot_w2_fp4,     /* [S_hot, 5120, 1152] packed E2M1 */
    const uint8_t*  d_hot_w2_sf,      /* [S_hot, 5120, 72]   UE8M0 */
    const int32_t*  d_hot_slot_ids,   /* [M, 6] hot slot index in [0..S_hot-1], or -1 for CPU miss */
    const float*    d_route_weights,  /* [M, 6] float32 */
    uint16_t*       d_mid_bf16,       /* [M * 6, 2304] workspace */
    float*          d_ebd_f32,        /* [M, 5120] deterministic FP32 accum buffer */
    uint16_t*       d_out_bf16,       /* [M, 5120] BF16 output */
    int32_t         M,
    int32_t         S_hot,
    float           swiglu_limit,
    int32_t         use_evict_first,  /* 1=mandatory L2::evict_first, 0=A/B control */
    void*           cuda_stream
);

/* Megakernel Op-1 (40L Dense + Router + L2 Prefetch) & Op-2 (3L DSpark + BF16 lm_head + Verify) */
typedef struct ds41_m2_layer_dense_ptrs_s {
    const uint16_t* attn_norm_bf16;
    const uint8_t*  wqa_wkva_fp8;
    const uint8_t*  wqa_wkva_sf;
    const uint8_t*  wqb_fp8;
    const uint8_t*  wqb_sf;
    const uint8_t*  woa_fp8;
    const uint8_t*  woa_sf;
    const uint8_t*  wob_fp8;
    const uint8_t*  wob_sf;
    const uint16_t* ffn_norm_bf16;
    const uint8_t*  shared_w13_fp8;
    const uint8_t*  shared_w13_sf;
    const uint8_t*  shared_w2_fp8;
    const uint8_t*  shared_w2_sf;
    const uint16_t* gate_w_bf16;
    const float*    gate_bias_f32;
    const float*    hc_attn_fn;
    const float*    hc_attn_base;
    const float*    hc_attn_scale;
    const float*    hc_ffn_fn;
    const float*    hc_ffn_base;
    const float*    hc_ffn_scale;
    int32_t         sf_row_block;
} ds41_m2_layer_dense_ptrs_t;

typedef struct ds41_m2_op2_ptrs_s {
    const uint16_t* final_norm_bf16;  /* [5120] BF16 */
    const uint16_t* lm_head_bf16;     /* [129280, 5120] uncompressed BF16 (T6 ruling!) */
    int32_t         vocab_size;       /* 129280 */
    int32_t         num_draft_layers; /* 3 (DSpark MTP 0..2) */
    ds41_m2_layer_dense_ptrs_t draft_layers[3];
    const uint8_t*  draft_main_proj_fp8[3]; /* [5120, 15360] or [5120, 5120] */
    const uint8_t*  draft_main_proj_sf[3];
} ds41_m2_op2_ptrs_t;

typedef struct ds41_m2_megakernel_ws_s ds41_m2_megakernel_ws_t;

ds41_status_t ds41_m2_megakernel_ws_create(
    int32_t max_m,
    int32_t enable_persist_l2,
    ds41_m2_megakernel_ws_t** out_ws
);

void ds41_m2_megakernel_ws_destroy(ds41_m2_megakernel_ws_t* ws);

/* Execute 40-layer Op-1 dense + router pipeline with 60.0 MiB persisting L2 prefetch. */
ds41_status_t ds41_m2_run_op1_40l_dense(
    ds41_m2_megakernel_ws_t* ws,
    const ds41_m2_layer_dense_ptrs_t layers[DS41_NUM_LAYERS],
    const uint16_t* d_in_streams_bf16, /* [M, 4, 5120] */
    uint16_t*       d_out_hidden_bf16, /* [M, 5120] */
    int32_t*        d_last_topk_ids,   /* [M, 6] */
    float*          d_last_topk_w,     /* [M, 6] */
    int32_t         M,
    int32_t         enable_l2_prefetch,
    void*           cuda_stream
);

/* Execute Op-2 device-side closed loop:
 * uncompressed BF16 lm_head (argmax/verify) + accept + KV commit + 3-layer DSpark draft step. */
ds41_status_t ds41_m2_run_op2_interstep(
    ds41_m2_megakernel_ws_t* ws,
    const ds41_m2_op2_ptrs_t* op2,
    const uint16_t* d_hidden_bf16,     /* [M, 5120] */
    const int32_t*  d_draft_tokens,    /* [M] candidate tokens */
    int32_t*        d_accepted_tokens, /* [M] accepted tokens */
    int32_t*        d_accept_len,      /* [1] device accept count */
    int32_t*        d_kv_pos,          /* [1] device KV sequence cursor */
    int32_t*        d_next_draft_out,  /* [K_draft] next draft token IDs */
    int32_t         M,
    int32_t         K_draft,
    void*           cuda_stream
);

// ============================================================================
// 7. M3: Tiered KV Store (16 GiB DDR5 ZKV1 + 100 GiB 4xNVMe io_uring) &
//        Non-128-Aligned Exact Turn-End Snapshot (L2/8/14 c=2 Compressor)
// ============================================================================
#define DS41_KV_PAGE_TOKENS             128
#define DS41_KV_PAGE_BYTES              113920   /* 128 * 890 B/tok (L2,8,14 c=2 + L20 c=1) */
#define DS41_KV_NVME_SLOT_BYTES         114688   /* 28 * 4096 B (O_DIRECT 4K aligned) */
#define DS41_KV_NUM_NVME_DRIVES         4
#define DS41_KV_COMPRESSOR_LAYERS       3        /* L2, L8, L14 (c=2 ratio) */
#define DS41_KV_COMPRESSOR_DIM          512
#define DS41_KV_SWA_TOTAL_LAYERS        43       /* 40 main + 3 DSpark draft */
#define DS41_KV_SWA_LAYER_BYTES         (DS41_SWA_WINDOW * DS41_SWA_V41_BYTES) /* 67,584 B */
#define DS41_SNAPSHOT_MAGIC             0x315353445334314DU /* "M14SDSS1" */

/* Non-128-aligned exact turn-end continuation snapshot (~2.902 MiB).
 * Bit-exact parity with DeepSeek-V4.1-Flash continuation_layout:
 *   - 40 main + 3 DSpark SWA windows (128 * 528 B/layer)
 *   - L2 / L8 / L14 c=2 Compressor half-group residual state (pending_values, pending_gates, pending_position)
 *   - Partial tail page (seq_len % 128 tokens, 113,920 B max)
 *   - last_hidden[5120] BF16 + consumed_tokens + engram_history[3] + SHA-256 digest */
typedef struct ds41_compressor_half_state_s {
    int32_t layer_id;                            /* 2, 8, or 14 */
    int32_t has_pending;                         /* 1 iff seq_len is odd (half-group residual active) */
    int64_t pending_position;                    /* exact token position of pending half-pair */
    float   pending_values[DS41_KV_COMPRESSOR_DIM];
    float   pending_gates[DS41_KV_COMPRESSOR_DIM];
} ds41_compressor_half_state_t;

typedef struct ds41_exact_snapshot_s {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    int64_t  consumed_tokens;                    /* arbitrary odd / non-128-aligned token count */
    int64_t  engram_history[3];
    uint32_t num_full_pages;                     /* consumed_tokens / 128 */
    uint32_t tail_tokens;                        /* consumed_tokens % 128 */
    uint8_t  sha256[32];                         /* SHA-256 over payload fields below */
    ds41_compressor_half_state_t comp[DS41_KV_COMPRESSOR_LAYERS];
    uint8_t  tail_page_kv[DS41_KV_PAGE_BYTES];   /* residual tail page (890 B/tok) */
    uint8_t  swa_windows[DS41_KV_SWA_TOTAL_LAYERS][DS41_KV_SWA_LAYER_BYTES];
    uint16_t last_hidden_bf16[DS41_HIDDEN_SIZE];
} ds41_exact_snapshot_t;

typedef struct ds41_tiered_kv_config_s {
    uint64_t    ram_tier_bytes;                  /* default 16 GiB DDR5 ZKV1 (MPOL_INTERLEAVE, HugePages=0) */
    uint64_t    nvme_tier_bytes;                 /* default 100 GiB logical across 4xNVMe */
    const char* nvme_dirs[DS41_KV_NUM_NVME_DRIVES]; /* 4 NVMe mount dirs; MUST NOT be on root '/' */
    int32_t     num_nvme_drives;                 /* 1..4 (default 4) */
    int32_t     uring_qd;                        /* default 256 per drive */
    int32_t     preallocate_nvme;                /* 0=sparse fallocate-on-demand, 1=eager */
} ds41_tiered_kv_config_t;

typedef struct ds41_tiered_kv_stats_s {
    uint64_t ram_capacity_pages;
    uint64_t ram_used_pages;
    uint64_t nvme_capacity_pages;
    uint64_t nvme_used_pages;
    uint64_t ram_hits;
    uint64_t nvme_hits;
    uint64_t misses;
    uint64_t evictions_to_nvme;
    uint64_t bytes_written_nvme;
    uint64_t bytes_read_nvme;
    double   last_nvme_write_gbs;
    double   last_nvme_read_gbs;
    double   last_ram_load_ms;
    int32_t  root_fs_guard_passed;               /* 1 iff zero NVMe paths reside on root '/' */
} ds41_tiered_kv_stats_t;

typedef struct ds41_tiered_kvstore_s ds41_tiered_kvstore_t;

ds41_status_t ds41_tiered_kv_create(
    const ds41_tiered_kv_config_t* cfg,
    ds41_tiered_kvstore_t** out_store
);

/* Put a batch of 128-token KV pages (113,920 B each) into Tier-1 DDR5 ZKV1 (evicting LRU to 4xNVMe). */
ds41_status_t ds41_tiered_kv_put_pages(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    const uint8_t* const* src_pages,
    int32_t num_pages,
    int32_t force_spill_nvme
);

/* Get a batch of 128-token KV pages from Tier-1 DDR5 ZKV1 or Tier-2 4xNVMe io_uring O_DIRECT. */
ds41_status_t ds41_tiered_kv_get_pages(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    uint8_t* const* dst_pages,
    int32_t num_pages,
    int32_t* out_found_count
);

/* Direct 4xNVMe striped io_uring batch write/read benchmark & persistence helper. */
ds41_status_t ds41_tiered_kv_nvme_write_batch(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    const uint8_t* contiguous_src,  /* [num_pages, DS41_KV_PAGE_BYTES] */
    int32_t num_pages,
    double* out_wall_ms
);

ds41_status_t ds41_tiered_kv_nvme_read_batch(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    uint8_t* contiguous_dst,        /* [num_pages, DS41_KV_PAGE_BYTES] */
    int32_t num_pages,
    double* out_wall_ms
);

/* Compute deterministic SHA-256 (FIPS 180-4) over arbitrary byte buffer. */
void ds41_sha256(const void* data, size_t len, uint8_t out_digest[32]);

/* Finalize (stamp magic + SHA-256) and verify/persist non-128-aligned exact turn-end snapshot. */
ds41_status_t ds41_snapshot_seal(ds41_exact_snapshot_t* snap);
ds41_status_t ds41_snapshot_verify(const ds41_exact_snapshot_t* snap);
ds41_status_t ds41_tiered_kv_save_snapshot(
    ds41_tiered_kvstore_t* store,
    uint64_t session_key,
    const ds41_exact_snapshot_t* snap
);
ds41_status_t ds41_tiered_kv_load_snapshot(
    ds41_tiered_kvstore_t* store,
    uint64_t session_key,
    ds41_exact_snapshot_t* out_snap
);

/* Exact c=2 Compressor reference step (pairs even/odd tokens, emits compressed KV + updates half-group state). */
ds41_status_t ds41_compressor_c2_step(
    ds41_compressor_half_state_t* state,
    int64_t token_pos,
    const float* kv_in_512,
    const float* gate_in_512,
    float* out_compressed_512,
    int32_t* out_emitted
);

ds41_status_t ds41_tiered_kv_get_stats(
    const ds41_tiered_kvstore_t* store,
    ds41_tiered_kv_stats_t* out_stats
);

void ds41_tiered_kv_destroy(ds41_tiered_kvstore_t* store);

// ============================================================================
// 8. M3: All-40-Layer <16K Dual-Bus PCIe || CPU Engine, W-TinyLFU (ds=4)
//        Zero-Eviction Hot-Slot Swapper & EBD SHA-256 Determinism Verifier
// ============================================================================
#define DS41_M3_FINE_BUCKET_COUNT 10
/* Fine-grained < 16K buckets eliminating 1K-4K crater:
 * 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192 */

typedef struct ds41_m3_bucket_plan_s {
    int32_t bucket_tokens;          /* selected bucket in {256..8192} */
    int32_t num_hot_experts;
    int32_t num_pcie_cold_experts;
    int32_t num_cpu_cold_experts;
    int32_t num_pcie_tiles;         /* ceil(num_pcie_cold / 32) */
    int32_t pcie_cold_eids[DS41_NUM_EXPERTS];
    int32_t cpu_cold_eids[DS41_NUM_EXPERTS];
    double  crossover_me_star;
    double  est_pcie_ms;
    double  est_cpu_ms;
    double  est_layer_ms;
} ds41_m3_bucket_plan_t;

/* Select smallest fine-grained < 16K bucket >= n_tokens (never jumps to 2048 global cliff!). */
int32_t ds41_m3_select_fine_bucket(int32_t n_tokens);

/* Canonical all-40-layer 5-Tile CUDA-Graph Stage-DMA slot budget for < 16K fine buckets:
 *   256->0, 512->16, 768->24, 1024->32 (k_gpu=1), 1536->64, 2048->64 (k_gpu=2),
 *   3072->96 (k_gpu=3), 4096->128, 6144->128 (k_gpu=4), 8192->160 (k_gpu=5).
 * Every slot in k_gpu >= 1 is populated via online dynamic cold_counts Top-K. */
int32_t ds41_m3_default_5tile_pcie_cap(int32_t n_tokens);

/* Plan continuous PCIe || CPU split for ANY layer l in [0..39] and ANY token count T < 16K. */
ds41_status_t ds41_m3_plan_all40l_dualbus(
    int32_t layer_id,
    int32_t n_tokens,
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    double me_star_override,
    ds41_m3_bucket_plan_t* out_plan
);

/* Execute one full layer concurrently: 12-Slab PCIe 5.0 H2D for heavy cold experts
 * IN PARALLEL WITH 8-NUMA Zen 4 ds41_hybrid BulkMoeForward for light cold experts! */
ds41_status_t ds41_m3_exec_dualbus_layer(
    ds41_stage12_dma_t* stage_dma,
    ds41_zen4_engine_t* zen4_eng,
    int32_t layer_id,
    const ds41_m3_bucket_plan_t* plan,
    const uint16_t* x_bf16,
    int32_t num_tokens,
    const ds41_zen4_group_t* cpu_groups,
    int32_t num_cpu_groups,
    void* const* d_ring_ptrs,
    int32_t n_ring_bufs,
    float* cpu_out_f32,
    uint16_t* cpu_out_bf16,
    double* out_pcie_ms,
    double* out_cpu_ms,
    double* out_parallel_wall_ms
);

/* Zero-blocking background W-TinyLFU (ds=4) hot-slot swapper with hard 0-eviction VMM guard. */
typedef struct ds41_wtinylfu_swapper_s ds41_wtinylfu_swapper_t;

typedef struct ds41_wtinylfu_stats_s {
    int32_t  num_layers;
    int32_t  hot_slots_per_layer;
    int32_t  max_swaps_per_step;
    uint64_t total_steps;
    uint64_t total_routes_observed;
    uint64_t total_hot_hits;
    uint64_t total_cold_misses;
    uint64_t total_swaps_committed;
    uint64_t hot_slot_vmm_evictions; /* HARD INVARIANT: MUST REMAIN 0 (never cuMemUnmap!) */
    double   hit_rate_pct;
} ds41_wtinylfu_stats_t;

ds41_status_t ds41_wtinylfu_create(
    int32_t num_layers,
    int32_t hot_slots_per_layer,
    int32_t max_swaps_per_step,     /* default 4 (ds=4) */
    ds41_wtinylfu_swapper_t** out_sw
);

/* Observe routed experts for one layer and update W-TinyLFU sketch + EMA scores. */
ds41_status_t ds41_wtinylfu_observe_layer(
    ds41_wtinylfu_swapper_t* sw,
    int32_t layer_id,
    const int32_t* expert_ids,
    int32_t num_routes
);

/* Plan & commit up to max_swaps_per_step in-place slot replacements (0 VMM unmap, 0 blocking).
 * If d_hot_pool_base != NULL and stage_dma != NULL, performs real async H2D weight swap on dma_stream. */
ds41_status_t ds41_wtinylfu_step_commit(
    ds41_wtinylfu_swapper_t* sw,
    ds41_stage12_dma_t* stage_dma,
    void* d_hot_slot_scratch,       /* optional GPU destination slot buffer */
    int32_t* out_swaps_this_step
);

/* Query hot-slot bitmask for a layer (1 iff expert is resident in one of the S=63 hot slots). */
ds41_status_t ds41_wtinylfu_get_hot_mask(
    const ds41_wtinylfu_swapper_t* sw,
    int32_t layer_id,
    uint8_t out_is_hot[DS41_NUM_EXPERTS]
);

ds41_status_t ds41_wtinylfu_get_stats(
    const ds41_wtinylfu_swapper_t* sw,
    ds41_wtinylfu_stats_t* out_stats
);

void ds41_wtinylfu_destroy(ds41_wtinylfu_swapper_t* sw);

// ============================================================================
// 9. M4a: Bare CUcontext Unified Runtime Minimal Vertical Slice
//         - Uniform S=63 + 5-Way Stage-DMA Ring + >= 1.11M KV Unified Arena Planner
//         - Lock-Free Adaptive CUcontext Decode Landing-Window Pacer (0 Driver Mutex Spam)
//         - AVX-512 O(Delta-N) 1M Incremental Prefix Block Matcher & RFC-8259 Token Parser
// ============================================================================
#define DS41_M4A_STAGE_RING_BUFS_MIN       4
#define DS41_M4A_STAGE_RING_BUFS_DEFAULT   4
#define DS41_M4A_UNIFIED_HOT_SLOTS         63
#define DS41_M4A_MIN_KV_TOKENS             1110000ULL
#define DS41_M4A_STAGE_TILE_BYTES          601620480ULL /* 32 experts x 18,796,544 B aligned */
#define DS41_M4A_PREFIX_BLOCK_TOKENS       64

typedef struct ds41_m4a_unified_arena_plan_s {
    uint64_t total_vram_bytes;
    uint64_t weights_bytes;             /* Uniform S=63 + uncompressed FP8 dense + BF16 lm_head + 3L DSpark */
    uint64_t graph_pool_bytes;          /* Shared c=1 CUDA Graph pool (max_split_size_mb:32 + disjoint Step A/B/C) */
    uint64_t stage_ring_bytes;          /* stage_ring_bufs * 601,620,480 B (5-way ring = 2.8015 GiB) */
    uint64_t engram_persistent_bytes;   /* L1 + L14 persistent Engram device buffers */
    uint64_t reserve_bytes;             /* Bare CUcontext driver reserve */
    uint64_t kv_cache_budget_bytes;     /* Remaining bare CUcontext VRAM dedicated to paged KV + snapshots */
    uint64_t vram_kv_pages;             /* 128-token paged KV capacity */
    uint64_t vram_kv_tokens;            /* Hard gate: MUST be >= 1,110,000 */
    uint64_t host_pinned_stage_bytes;   /* host_stage_slabs * 601,620,480 B */
    uint64_t host_pinned_total_bytes;   /* stage + swap + cpushare + mailbox (MUST be <= 22.0 GiB) */
    int32_t  enc_hot_slots;             /* 63 */
    int32_t  dec_hot_slots;             /* 63 */
    int32_t  stage_ring_bufs;           /* 5 */
    int32_t  host_stage_slabs;          /* e.g. 34..35 (<= 22.0 GiB total VmLck) */
    int32_t  all_40l_5tile_enabled;     /* 1 */
    int32_t  exact_pyramid_tail_enabled;/* 1 (L20..39 2,541 -> 128 + Reindex) */
    int32_t  pure_3l_dspark_only;       /* 1 (strictly NO M4b SAM/REST/N-gram retrieval draft override) */
    uint64_t hot_slot_vmm_evictions;    /* Hard invariant: 0 */
    int32_t  gates_pass;                /* 1 iff all M4a memory & boundary invariants hold */
} ds41_m4a_unified_arena_plan_t;

/* Compute and fail-closed validate the M4a bare CUcontext unified single-core memory budget. */
ds41_status_t ds41_m4a_plan_unified_vram(
    uint64_t total_vram_bytes,
    uint64_t graph_pool_bytes,
    uint64_t reserve_bytes,
    int32_t  hot_slots,
    int32_t  stage_ring_bufs,
    int32_t  host_stage_slabs,
    ds41_m4a_unified_arena_plan_t* out_plan
);

/* Lock-free bare CUcontext adaptive decode landing-window pacer:
 * Eliminates ~750,000/sec cuEventQuery driver-mutex acquisitions during the first ~88% of a
 * c=1 speculative decode step (preventing CUcontext mutex contention against background
 * W-TinyLFU H2D swaps and 4-stream Engram prefetches), then enters a zero-sleep tight landing
 * spin across the final landing_margin_ns window for < 5 us completion turnaround. */
typedef struct ds41_m4a_step_pacer_s {
    uint64_t ewma_step_ns;
    uint64_t min_recent_step_ns;
    uint64_t landing_margin_ns;
    uint64_t max_coarse_backoff_ns;
    uint64_t completed_steps;
} ds41_m4a_step_pacer_t;

void ds41_m4a_pacer_init(
    ds41_m4a_step_pacer_t* pacer,
    uint64_t initial_est_ns,
    uint64_t landing_margin_ns,
    uint64_t max_coarse_backoff_ns
);

/* Returns 0 when inside the tight landing window (caller should tight-spin poll immediately),
 * or a bounded backoff duration in nanoseconds (<= max_coarse_backoff_ns) before next poll. */
uint64_t ds41_m4a_pacer_suggest_wait_ns(
    const ds41_m4a_step_pacer_t* pacer,
    uint64_t elapsed_since_dispatch_ns
);

void ds41_m4a_pacer_observe_step_ns(
    ds41_m4a_step_pacer_t* pacer,
    uint64_t actual_gpu_step_ns
);

/* AVX-512 64-byte SIMD exact prefix block matcher for 64-token PrefixHistory blocks (256 B/block):
 * Returns the exact number of leading identical 64-token blocks in [0 .. min_blocks], reducing
 * 1M+Delta-N incremental prefix hashing from O(N) (16,250 Blake2b blocks) to O(Delta-N / 64). */
size_t ds41_m4a_prefix_common_u32_blocks(
    const uint32_t* prev_tokens,
    size_t prev_len,
    const uint32_t* cur_tokens,
    size_t cur_len
);

/* Fast RFC-8259 unsigned 32-bit integer array scanner for pre-tokenized JSON slices
 * (content inside `[ ... ]`), writing parsed u32 tokens into out_tokens[0..max_tokens).
 * Returns DS41_OK and *out_count on valid RFC-8259 integer list, or DS41_ERR_INVALID_ARG on syntax fallback. */
ds41_status_t ds41_m4a_fast_parse_u32_tokens(
    const uint8_t* json_inner_bytes,
    size_t nbytes,
    uint32_t* out_tokens,
    size_t max_tokens,
    size_t* out_count
);

/* Probe hardware MONITORX/MWAITX availability on bare-metal AuthenticAMD Zen 4 hosts
 * (CPUID.1:ECX[31] hypervisor == 0 && CPUID.0x80000001:ECX[29] MWAITX == 1). */
int32_t ds41_m4a_has_mwaitx(void);

/* Zero-cuEventQuery mapped completion-word wait primitive paired with cuStreamWriteValue32_v2:
 * Polls a 4-byte aligned device-mapped pinned host word written by GPU stream MemOp, avoiding
 * CUcontext mutex contention with background async H2D hot-slot swaps during decode steps.
 * Defaults to C0 PAUSE cacheline spin (allow_mwaitx == 0) so Linux amd_pstate/schedutil keeps
 * APERF at full boost frequency on unpinned host worker cores; supports bounded MONITORX/MWAITX
 * C0 wait when allow_mwaitx != 0 on pinned performance-governor cores. Returns 1 if completed. */
int32_t ds41_m4a_wait_completion_u32(
    const volatile uint32_t* mapped_word,
    uint32_t required_fence,
    int32_t tight_landing,
    int32_t allow_mwaitx
);

/* Op-2A (M4a In-Graph): Deterministic Single-Launch Fused Invalid-Score Mask + Top-K + Softmax +
 * Top-P + Min-P + Renormalization over [R, V] logits (replaces 15 fragmented Triton/FlashInfer
 * sampling launches and ~25.8 MiB DRAM traffic per decode step; safe both in-place and out-of-place). */
ds41_status_t ds41_m4a_fused_filter_norm_probs_sm120(
    const float*   d_scores_f32,        /* [R, V] float32 input scores */
    uint8_t*       d_valid_u8,          /* [R] bool (uint8_t in/out) */
    const int32_t* d_top_k_i32,         /* [R] int32 (<=0 or >=V disables Top-K) */
    const float*   d_top_p_f32,         /* [R] float32 ((0, 1]) */
    const float*   d_params_f32,        /* [capacity, param_stride] float32 (min_p at +2) */
    const int32_t* d_slots_i32,         /* optional [batch] int32 physical slot map (NULL uses r / cur_width) */
    int32_t        capacity,            /* DeviceRequestState capacity */
    int32_t        param_stride,        /* row stride of d_params_f32 (6) */
    int32_t        cur_width,           /* columns per batch row */
    float*         d_out_probs_f32,     /* [R, V] float32 normalized probabilities (may alias d_scores_f32) */
    int32_t        R,                   /* batch * cur_width */
    int32_t        V,                   /* 129280 */
    void*          cuda_stream
);

/* Op-2B (M4a In-Graph): Single-Launch Fused Speculative Distribution Validation + Philox-4x32-10
 * ChainSpeculativeSampling + Monotonic Survival Prefix Product + SpeculativeAcceptance Commit
 * (replaces 38 fragmented PyTorch/Triton/FlashInfer launches and eliminates 4.65 MiB safe_probs copy). */
ds41_status_t ds41_m4a_fused_stochastic_verify_sm120(
    const float*    d_draft_probs_f32,  /* [B, K, V] float32 */
    const int64_t*  d_draft_ids_i64,    /* [B, K] int64 */
    const uint8_t*  d_draft_valid_u8,   /* [B, K] bool (uint8_t) */
    const float*    d_target_probs_f32, /* [B, K + 1, V] float32 */
    const uint8_t*  d_target_valid_u8,  /* [B, K + 1] bool (uint8_t) */
    const int32_t*  d_slots_i32,        /* [B] int32 */
    const int64_t*  d_generations_i64,  /* [B] int64 */
    const int32_t*  d_live_rows_i32,    /* [1] int32 */
    const int64_t*  d_state_gen_i64,    /* [capacity] int64 */
    const int32_t*  d_state_status_i32, /* [capacity] int32 (RUNNING == 1) */
    const uint64_t* d_state_seed_u64,   /* [capacity] uint64 */
    const int64_t*  d_rng_gen_i64,      /* [capacity] int64 */
    const int64_t*  d_rng_offset_i64,   /* [capacity] int64 */
    const int32_t*  d_token_limits_i32, /* optional [B] int32 (NULL when unbounded) */
    int64_t*        d_out_tokens_i64,   /* [B, K + 1] int64 */
    int32_t*        d_out_proposed_i32, /* [B] int32 */
    int32_t*        d_out_accepted_i32, /* [B] int32 */
    int32_t*        d_out_offered_i32,  /* [B] int32 */
    uint8_t*        d_out_valid_u8,     /* [B] bool (uint8_t) */
    int64_t*        d_out_rng_inc_i64,  /* [B] int64 */
    float*          d_out_survival_f32, /* [B, K] float32 */
    int32_t         B,                  /* batch */
    int32_t         width,              /* K + 1 (>= 2) */
    int32_t         V,                  /* 129280 */
    int32_t         capacity,           /* DeviceRequestState capacity */
    int64_t         draw_reservation,   /* 4 * ((width + 4) / 4) */
    void*           cuda_stream
);

/* Op-2C (M4a In-Graph): Fused 3-Step Markov Draft Candidate Scoring + Top-64 Selection +
 * Softmax/Top-P/Min-P + Triton-Bit-Exact Philox-4x32-10 Sampling (directly consumes BF16 or FP32
 * logits without intermediate .float() copy, replacing _draft_score_candidates + _draft_scores_finish
 * + _select_and_sample across all Markov steps). */
ds41_status_t ds41_m4a_fused_draft_score_select_sample_sm120(
    const void*     d_logits,           /* [B, logit_stride] BF16 (logits_is_bf16=1) or FP32 (0) */
    int32_t         logits_is_bf16,
    int64_t         logit_stride,
    const void*     d_bias,             /* optional [B, bias_stride] BF16 (bias_is_bf16=1) or FP32 (0) */
    int32_t         bias_is_bf16,
    int64_t         bias_stride,
    const int32_t*  d_histogram_i32,    /* [capacity, hist_stride] int32 */
    int64_t         hist_stride,
    const int64_t*  d_prefix_ids_i64,   /* [B, candidate_stride] int64 */
    int64_t         candidate_stride,
    int32_t         prefix_len,         /* PREFIX >= 0 */
    const int32_t*  d_slots_i32,        /* [B] int32 */
    const int64_t*  d_generations_i64,  /* [B] int64 */
    const int32_t*  d_live_rows_i32,    /* [1] int32 */
    const int64_t*  d_state_gen_i64,    /* [capacity] int64 */
    const int32_t*  d_state_status_i32, /* [capacity] int32 */
    const int32_t*  d_state_topk_i32,   /* [capacity] int32 */
    const float*    d_params_f32,       /* [capacity, 6] float32 */
    const int32_t*  d_grammar_mask_i32, /* [capacity, mask_stride] int32 */
    int64_t         mask_stride,
    const int32_t*  d_grammar_en_i32,   /* [capacity] int32 */
    const int64_t*  d_seed_i64,         /* [B] int64 / uint64 */
    const int64_t*  d_offset_i64,       /* [B] int64 */
    int64_t*        d_local_cands_i64,  /* [B * 32 * 64] int64 scratch */
    float*          d_block_max_f32,    /* [B * 32] float32 scratch */
    float*          d_maximum_f32,      /* [B] float32 out */
    uint8_t*        d_valid_u8,         /* [B] bool (uint8_t) out */
    int32_t*        d_packed_topk_i32,  /* [B] int32 out */
    float*          d_packed_topp_f32,  /* [B] float32 out */
    float*          d_probs_f32,        /* optional [B, V] float32 dense probs out (NULL if write_dense==0) */
    int64_t*        d_sampled_i64,      /* [B] int64 sampled token out */
    int64_t*        d_support_ids_i64,  /* optional [B, 64] int64 support token IDs out */
    float*          d_support_probs_f32,/* optional [B, 64] float32 support probs out */
    int32_t         write_dense,        /* 1 = zero & write dense Probabilities[B, V] */
    int32_t         B,                  /* batch */
    int32_t         V,                  /* 129280 */
    int32_t         capacity,           /* DeviceRequestState capacity */
    void*           cuda_stream
);

uint64_t ds41_m4a_op2a_ws_bytes(int32_t R);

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
);

uint64_t ds41_m4a_op2b_ws_bytes(int32_t B);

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
);

// ============================================================================
// 10. M4b: Tri-Source Lossless Draft Engine (<= 82 MiB Device Full-1M SAM +
//          256-512 MiB Pageable Host REST Dual-Corpus + Session N-gram Prior) &
//          T8 10-Bin Isotonic Calibrated Dynamic Tree-Width SpecInfer (M*=4..10)
// ============================================================================
#define DS41_M4B_SAM_MAX_TOKENS          1048576
#define DS41_M4B_SAM_MAX_NODES           2097156
#define DS41_M4B_SAM_MAX_VRAM_BYTES      (82ULL * 1024ULL * 1024ULL)
#define DS41_M4B_REST_MIN_BYTES          (256ULL * 1024ULL * 1024ULL)
#define DS41_M4B_REST_MAX_BYTES          (512ULL * 1024ULL * 1024ULL)
#define DS41_M4B_REST_DEFAULT_BYTES      (288ULL * 1024ULL * 1024ULL)
#define DS41_M4B_MIN_RETRIEVAL_NGRAM     6
#define DS41_M4B_MAX_RECALL_CHAIN        16
#define DS41_M4B_MAX_TREE_WIDTH          16
#define DS41_M4B_NARROW_M_MIN            4
#define DS41_M4B_NARROW_M_MAX            6
#define DS41_M4B_WIDE_M_MIN              8
#define DS41_M4B_WIDE_M_MAX              10
#define DS41_M4B_IDLE_IO_SMT_COUNT       16

/* Canonical 16 non-compute idle SMT logical CPUs on Dual-Socket 64C/128T Zen 4 8-NUMA:
 * [70, 71, 78, 79, 86, 87, 94, 95, 102, 103, 110, 111, 118, 119, 126, 127].
 * Zero overlap with the 112 ds41_hybrid compute CPUs ([base+0..7, 64+base+0..5]). */
ds41_status_t ds41_m4b_get_idle_io_smt_cpus(int32_t out_cpus[DS41_M4B_IDLE_IO_SMT_COUNT]);
int32_t ds41_m4b_is_idle_io_smt_cpu(int32_t logical_cpu);

/* 10.1 Host 256-512 MiB Pageable-Memory REST Dual-Corpus Suffix Index (0 VmLck!). */
typedef enum ds41_m4b_rest_source_e {
    DS41_REST_SRC_NONE = 0,
    DS41_REST_SRC_REPO = 1,
    DS41_REST_SRC_SESSION_OUT = 2
} ds41_m4b_rest_source_t;

typedef struct ds41_m4b_rest_config_s {
    uint64_t target_pageable_bytes;  /* 256..512 MiB (0 uses DS41_M4B_REST_DEFAULT_BYTES) */
    uint32_t max_repo_tokens;        /* 0 -> auto from pageable budget (~2M tokens) */
    uint32_t max_session_tokens;     /* 0 -> auto from pageable budget (~512K tokens) */
    int32_t  min_ngram_len;          /* >= 6 (default 6) */
    float    min_uniqueness;         /* [0, 1], default 0.75f */
} ds41_m4b_rest_config_t;

typedef struct ds41_m4b_rest_hit_s {
    int32_t  matched;                /* 1 iff unambiguous >= min_ngram_len match found */
    int32_t  source_corpus;          /* ds41_m4b_rest_source_t */
    int32_t  lcs_len;                /* exact matched suffix length (>= 6) */
    int32_t  valid_k;                /* continuation length in [1..15] */
    int32_t  bridge_offset;          /* 0 = direct match, 1..3 = after DSpark edit-bridge */
    float    uniqueness_score;       /* [0.0, 1.0] continuation uniqueness */
    int32_t  tokens[DS41_M4B_MAX_RECALL_CHAIN];
    uint64_t query_elapsed_ns;
} ds41_m4b_rest_hit_t;

typedef struct ds41_m4b_rest_stats_s {
    uint64_t pageable_allocated_bytes; /* MUST reside in [256 MiB, 512 MiB] */
    int64_t  vmlck_delta_bytes;        /* HARD INVARIANT: MUST BE 0 (zero mlock / pinned RAM) */
    uint64_t repo_tokens_indexed;
    uint64_t session_tokens_indexed;
    uint64_t total_queries;
    uint64_t repo_hits;
    uint64_t session_hits;
    uint64_t ambiguous_rejects;
    uint64_t last_query_ns;
    double   avg_query_us;
} ds41_m4b_rest_stats_t;

typedef struct ds41_m4b_rest_engine_s ds41_m4b_rest_engine_t;

ds41_status_t ds41_m4b_rest_create(
    const ds41_m4b_rest_config_t* cfg,
    ds41_m4b_rest_engine_t** out_eng
);

void ds41_m4b_rest_destroy(ds41_m4b_rest_engine_t* eng);

/* Replace/load workspace repository token corpus (use negative token IDs as file boundaries). */
ds41_status_t ds41_m4b_rest_load_repo_tokens(
    ds41_m4b_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens
);

/* Streamingly append cross-turn / retry / self-correction output tokens into Session Output Corpus. */
ds41_status_t ds41_m4b_rest_append_session_tokens(
    ds41_m4b_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens,
    int32_t insert_boundary_sentinel
);

ds41_status_t ds41_m4b_rest_reset_session(ds41_m4b_rest_engine_t* eng);

/* < 15 us dual-corpus suffix lookup with >= 6-gram uniqueness scoring, ambiguity rejection,
 * and optional 1..3-token DSpark edit-bridge leaf probing. Thread-safe concurrent read/append. */
ds41_status_t ds41_m4b_rest_query(
    ds41_m4b_rest_engine_t* eng,
    const int32_t* ctx_history,
    size_t ctx_len,
    int32_t next_pending,
    const int32_t* dspark_bridge_tokens, /* optional [0..num_bridge), may be NULL */
    int32_t num_bridge_tokens,           /* 0..3 */
    ds41_m4b_rest_hit_t* out_hit
);

ds41_status_t ds41_m4b_rest_get_stats(
    const ds41_m4b_rest_engine_t* eng,
    ds41_m4b_rest_stats_t* out_stats
);

/* 10.2 T8 10-Bin Isotonic Calibrated ConfidenceHead & Device Full-1M SAM + Session N-gram + SpecInfer */
typedef struct ds41_m4b_t8_calibration_s {
    float   top1_lut[10];           /* Monotone PAVA isotonic calibrated top-1 acceptance probabilities */
    float   non_top1_lut[10];       /* Monotone PAVA isotonic calibrated side-branch probabilities */
    float   marginal_cost_ms;       /* ~1.95 ms/tok at S=63 (T3 + T4 calibrated) */
    float   base_m4_step_ms;        /* ~18.62 ms baseline M=4 step time */
    float   narrow_surv_m5;         /* >= 0.18 marginal survival to expand M=4 -> M=5 without 6-gram */
    float   narrow_surv_m6;         /* >= 0.15 marginal survival to expand M=5 -> M=6 without 6-gram */
    float   wide_surv_m10;          /* >= 0.14 marginal survival along >= 6-gram SAM/REST chain */
    int32_t min_retrieval_ngram;    /* 6 */
    float   min_uniqueness;         /* 0.75f */
} ds41_m4b_t8_calibration_t;

void ds41_m4b_init_default_t8_calibration(ds41_m4b_t8_calibration_t* out_cal);

/* Exact byte size of persistent device-side Full-1M SAM + Session Bigram/Trigram + T8 workspace
 * (guaranteed <= DS41_M4B_SAM_MAX_VRAM_BYTES = 82.0 MiB). */
uint64_t ds41_m4b_gpu_sam_ws_bytes(void);

typedef struct ds41_m4b_gpu_sam_s ds41_m4b_gpu_sam_t;

/* Initialize device Full-1M SAM + Session N-gram workspace either standalone (d_external_ws == NULL)
 * or zero-allocation in-place over a caller-owned persistent CoreStorage buffer. */
ds41_status_t ds41_m4b_gpu_sam_create(
    void* d_external_ws,
    uint64_t external_ws_bytes,
    const ds41_m4b_t8_calibration_t* cal,
    void* cuda_stream,
    ds41_m4b_gpu_sam_t** out_sam
);

/* Initialize a raw device workspace buffer directly for CUDA-Graph persistent tensor bindings. */
ds41_status_t ds41_m4b_gpu_sam_init_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    const ds41_m4b_t8_calibration_t* cal,
    void* cuda_stream
);

void ds41_m4b_gpu_sam_destroy(ds41_m4b_gpu_sam_t* sam);

ds41_status_t ds41_m4b_gpu_sam_reset_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    int64_t generation,
    void* cuda_stream
);

/* Streamingly ingest prefill chunks or committed decode tokens into the <= 82 MiB device Full-1M SAM
 * (up to 1,048,576 tokens, <= 2,097,156 exact SAM states + deep jump index + Session Bigram/Trigram table). */
ds41_status_t ds41_m4b_gpu_sam_ingest_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    const int32_t* d_tokens_i32,     /* [num_tokens] int32 (or NULL if d_tokens_i64 != NULL) */
    const int64_t* d_tokens_i64,     /* [num_tokens] int64 (optional) */
    const int32_t* d_live_count_i32, /* optional [1] device count (NULL uses max_tokens) */
    int32_t max_tokens,
    int32_t slot_id,
    int64_t generation,
    int32_t persist_across_gen,      /* 1 = multi-turn persistent Full-1M SAM (-1 boundary on new gen) */
    void* cuda_stream
);

typedef struct ds41_m4b_gpu_sam_hit_s {
    int32_t matched;                 /* 1 iff >= min_ngram match found */
    int32_t lcs_len;                 /* exact matched suffix length across full 1M history */
    int32_t valid_k;                 /* recalled continuation tokens [1..15] */
    int32_t bridge_offset;           /* 0 = direct suffix match, 1..3 = DSpark edit-bridge leaf graft */
    int32_t matched_pos;             /* exact 0..1048575 historical endpos in Full-1M SAM */
    float   uniqueness_score;        /* [0.0, 1.0] */
    int32_t tokens[DS41_M4B_MAX_RECALL_CHAIN];
} ds41_m4b_gpu_sam_hit_t;

/* Device-side < 5 us Full-1M SAM query supporting arbitrary >= 20..128-token deep LCS across all
 * 1,048,576 tokens AND 1..3-token DSpark edit-bridge leaf grafting. */
ds41_status_t ds41_m4b_gpu_sam_query_raw_ws(
    void* d_ws,
    uint64_t ws_bytes,
    int32_t slot_id,
    int64_t generation,
    int32_t next_pending,
    const int32_t* d_bridge_tokens,  /* optional [num_bridge] device int32 DSpark draft tokens */
    int32_t num_bridge,              /* 0..3 */
    ds41_m4b_gpu_sam_hit_t* d_out_hit,
    void* cuda_stream
);

/* Inject Online Session Bigram/Trigram soft log-prior directly into draft logits/bias BEFORE
 * draft softmax/sampling so at T > 0 the proposal distribution q_i incorporates the exact same
 * N-gram log-bias (preserving SpecInfer target distribution parity with TVD == 0!). */
ds41_status_t ds41_m4b_apply_session_ngram_prior_sm120(
    const void*    d_ws,             /* persistent Full-1M SAM + Session N-gram device workspace */
    uint64_t       ws_bytes,
    const int64_t* d_prev_tokens_i64,/* [B] immediate predecessor token (pending or draft_{d-1}) */
    const int64_t* d_prev2_tokens_i64,/* optional [B] 2-back token for Trigram (NULL uses slot tail) */
    const int32_t* d_slots_i32,      /* [B] int32 request slot */
    void*          d_draft_logits,   /* [B, logit_stride] in/out BF16 (is_bf16=1) or FP32 (is_bf16=0) */
    int32_t        logits_is_bf16,
    int64_t        logit_stride,
    float          prior_scale,      /* e.g. 0.45f soft log-prior weight */
    int32_t        B,
    int32_t        V,
    void*          cuda_stream
);

/* Mailbox-gated CUDA-Graph variant of Session Bigram/Trigram soft log-prior (checks mode_flags bit 2). */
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
);

/* Zero-copy in-graph step-indexed Session Bigram/Trigram soft log-prior (reads pending_token[slot]
 * and candidates[b, prefix_offset-1..prefix_offset-2] directly inside the kernel with 0 copy ops,
 * applying onto fresh activation tensor eff_src_bias or eff_src_logits unconditionally in c=1 graphs). */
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
);

/* CUDA-Graph-safe parallel Full-1M prefill ingestion + zero-drop Mapped-Host mirror (< 25 us / 64K). */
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
);

/* CUDA-Graph-safe decode commit ingestion into Device Full-1M SAM + Session N-gram + Host Seqlock ring. */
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
);

/* CUDA-Graph-Safe In-Graph Tri-Source Merger + T8 10-Bin Isotonic Calibrated Dynamic Width Gate:
 * - Merges (1) Device <= 82 MiB Full-1M SAM (direct + 1..3-tok DSpark edit-bridge grafting),
 *          (2) Host Seqlock REST Dual-Corpus / Host Full-1M SAM hint, and
 *          (3) Session Bigram/Trigram-enhanced 3L DSpark proposals;
 * - Calibrates raw ConfidenceHead probabilities through the T8 10-bin isotonic LUT;
 * - Enforces Ruling #4 dynamic width gating: locks M* in [4..6] when no >= 6-gram high-uniqueness
 *   retrieval chain hits (0 prose regression!), and dynamically expands M* to [8..10] on >= 6-gram
 *   high-uniqueness Full-1M SAM or REST hits;
 * - Preserves smooth q_i on consensus prefix and stamps exact one-hot q_i = 1.0 from first divergence
 *   onward so SpecInfer verification is 100% mathematically lossless at T=0 and T>0! */
ds41_status_t ds41_m4b_tridraft_propose_and_gate_sm120(
    void*          d_ws,                /* persistent Full-1M SAM + N-gram + T8 workspace */
    uint64_t       ws_bytes,
    void*          d_mailbox_u8,        /* optional Mapped-Host Seqlock mailbox (may be NULL) */
    uint64_t       mailbox_bytes,
    const int32_t* d_row_slots_i32,     /* [B] */
    const int64_t* d_row_gens_i64,      /* [B] */
    const uint8_t* d_submitted_u8,      /* [B] bool */
    const int32_t* d_prefix_limits_i32, /* [B] host physical ceiling */
    int64_t*       d_candidates_i64,    /* [B, D + 1] in/out ([0]=pending, [1..D]=drafts) */
    int64_t*       d_drafts_i64,        /* [B, D] in/out */
    uint8_t*       d_valid_u8,          /* [B, D] in/out bool */
    float*         d_probabilities_f32, /* [B, D, V] in/out proposal distributions q_i */
    const float*   d_raw_conf_f32,      /* [B, D] raw ConfidenceHead output */
    float*         d_cal_conf_out_f32,  /* [B, D] calibrated F_{i-1}-measurable confidence out */
    int32_t*       d_selected_m_out_i32,/* [B] selected dynamic verification width M* in [1..D+1] */
    const void*    d_frame_ptr,         /* optional [1] int32/int64 frame index */
    int32_t        frame_is_i64,
    float*         d_conf_frame_out_f32,/* optional [num_frames, cap, out_d] host forecast publish */
    int32_t        num_frames,
    int32_t        cap,
    int32_t        out_d,
    int32_t        B,
    int32_t        D,
    int32_t        V,
    void*          cuda_stream
);

/* General Multi-Branch Tree & Chain Exact SpecInfer Residual Rejection Sampling Kernel (SM120a):
 * Verifies a candidate tree of M nodes (node 0 = root / pending token; nodes 1..M-1 = speculative
 * candidates with parent_idx[i] in [0..i-1], token_id[i], and proposal distribution q[i, 0..V)).
 * - At greedy_t0 != 0 (T = 0): exact greedy argmax walk along tree children -> 100% bit-exact to M=1!
 * - At greedy_t0 == 0 (T > 0): exact multi-round SpecInfer sequential residual rejection sampling
 *   p^{(j)}(v) = normalize(max(0, p^{(j-1)}(v) - q^{(j)}(v))) using Philox-4x32-10 PRNG -> TVD == 0! */
ds41_status_t ds41_m4b_tree_specinfer_verify_sm120(
    const float*    d_target_probs_f32, /* [M, V] target distributions p(. | node u) */
    const float*    d_draft_probs_f32,  /* [M, V] proposal distributions q_u(.) for node u in 1..M-1 */
    const int32_t*  d_parent_idx_i32,   /* [M] parent node index (-1 for root 0, 0..i-1 for i>=1) */
    const int32_t*  d_cand_tokens_i32,  /* [M] candidate token at node ([0]=root pending token) */
    const uint8_t*  d_node_valid_u8,    /* [M] 1 if node active in current M* tree, 0 if pruned */
    int32_t         M,                  /* total tree capacity (e.g. 4..10, up to 16) */
    int32_t         V,                  /* vocabulary size (e.g. 129280 or compact test vocab) */
    int32_t         greedy_t0,          /* 1 = T=0 greedy bit-exact, 0 = T>0 SpecInfer residual sampling */
    uint64_t        rng_seed,
    uint64_t        rng_offset,
    int32_t*        d_accepted_tokens,  /* [M + 1] out: [root_tok, acc_1, ..., bonus_tok] */
    int32_t*        d_accepted_nodes,   /* [M] out: accepted tree node indices [0, n_1, n_2, ...] */
    int32_t*        d_num_emitted,      /* [1] out: total emitted tokens (>= 2 when M>=1, or 1+accepted+bonus) */
    int32_t*        d_num_accepted_drafts, /* [1] out: accepted speculative edges in [0..M-1] */
    void*           d_ws,               /* optional [2 * V] float32 residual scratch (allocated if NULL) */
    uint64_t        ws_bytes,
    void*           cuda_stream
);

/* Parallel SM120a Monte-Carlo Empirical TVD Verifier for Multi-Branch SpecInfer Sampling:
 * Runs `num_trials` independent Philox-4x32-10 multi-branch SpecInfer sequential residual rejection
 * sampling trials (p^{(j)}(v) = normalize(max(0, p^{(j-1)}(v) - q^{(j)}(v)))) across smooth
 * Session-N-gram DSpark proposals and deterministic SAM/REST one-hot branches, accumulating the
 * empirical emitted token histogram into d_out_hist_u64[0..V) and accepted branch count into
 * d_out_accepted_u64[1]. */
ds41_status_t ds41_m4b_tree_specinfer_mc_hist_sm120(
    const float*    d_root_target_probs_f32, /* [V] target distribution p(. | root) */
    const float*    d_child_draft_probs_f32, /* [num_children, V] proposal q_c(.) per child branch */
    const int32_t*  d_child_tokens_i32,      /* [num_children] proposed token ID per child branch */
    int32_t         num_children,            /* 1..4 sibling branches */
    int32_t         V,                       /* active vocabulary support size (<= 32 fast SMEM path) */
    uint64_t        rng_seed,
    uint64_t        num_trials,
    uint64_t*       d_out_hist_u64,          /* [V] out empirical emitted token counts */
    uint64_t*       d_out_accepted_u64,      /* [1] out total accepted speculative branch count */
    void*           cuda_stream
);

/* Tree-Fork Speculative KV / SWA / c=2 Compressor Commit & Zero-Dirty-Write Rollback Kernel:
 * Given M speculative tree nodes transiently written at sequence offsets [base_seq_len .. base_seq_len + M)
 * and the verified accepted node path `d_accepted_nodes[0 .. accepted_tree_nodes)` (1 <= K <= M):
 * - Compacts ONLY the accepted path's 890 B/tok paged FP4 KV entries into canonical positions
 *   [base_seq_len .. base_seq_len + K), and scrubs/zeros all rejected speculative slots [base_seq_len + K .. base_seq_len + M);
 * - Restores/updates the 43-layer 128-slot SWA ring buffers (528 B/slot) from pre-step backup + accepted path
 *   so wrapped SWA slots touched by rejected tree branches leave ZERO dirty bytes;
 * - Advances the 3 c=2 Compressor layers (L2, L8, L14) strictly along the K accepted tokens from the
 *   pre-step half-group residual state (exact odd/even parity, 0 rejected-branch contamination!). */
ds41_status_t ds41_m4b_tree_kv_rollback_commit_sm120(
    uint8_t*        d_paged_kv_u8,          /* [max_seq_tokens, DS41_KV_BYTES_PER_TOK] */
    const uint8_t*  d_spec_tree_kv_u8,      /* [M, DS41_KV_BYTES_PER_TOK] transient per-node KV */
    uint8_t*        d_swa_rings_u8,         /* [DS41_KV_SWA_TOTAL_LAYERS, DS41_SWA_WINDOW, DS41_SWA_V41_BYTES] */
    const uint8_t*  d_swa_pre_backup_u8,    /* [M, DS41_KV_SWA_TOTAL_LAYERS, DS41_SWA_V41_BYTES] backup of overwritten ring slots */
    const uint8_t*  d_spec_tree_swa_u8,     /* [M, DS41_KV_SWA_TOTAL_LAYERS, DS41_SWA_V41_BYTES] transient per-node SWA */
    ds41_compressor_half_state_t* d_comp_state, /* [DS41_KV_COMPRESSOR_LAYERS] in/out live c=2 state */
    const float*    d_spec_comp_kv_f32,     /* [M, DS41_KV_COMPRESSOR_LAYERS, DS41_KV_COMPRESSOR_DIM] */
    const float*    d_spec_comp_gate_f32,   /* [M, DS41_KV_COMPRESSOR_LAYERS, DS41_KV_COMPRESSOR_DIM] */
    float*          d_comp_emitted_kv_f32,  /* [max_seq_tokens / 2 + 2, DS41_KV_COMPRESSOR_LAYERS, DS41_KV_COMPRESSOR_DIM] */
    const int32_t*  d_accepted_nodes_i32,   /* [M] accepted node indices (node 0, n_1, ..., n_{K-1}) */
    const int32_t*  d_accepted_count_i32,   /* [1] K = 1 + num_accepted_drafts in [1..M] */
    int32_t         base_seq_len,           /* sequence length BEFORE this verify step */
    int32_t         max_seq_tokens,
    int32_t         M,
    void*           cuda_stream
);

/* Capture pre-step SWA ring slots that transient tree verification at [base_seq_len .. base_seq_len + M)
 * might touch, enabling O(M) exact rollback on branch rejection. */
ds41_status_t ds41_m4b_tree_swa_snapshot_slots_sm120(
    const uint8_t*  d_swa_rings_u8,
    uint8_t*        d_swa_pre_backup_u8,
    int32_t         base_seq_len,
    int32_t         M,
    void*           cuda_stream
);

// ============================================================================
// 10. M5 Pure-Rust AOT Gateway & Bare Runtime Driver C ABI (Zero Toolchain)
// ============================================================================
#define DS41_M5_ABI_VERSION             1
#define DS41_M5_VISION_SENTINEL_PREFIX  0xFEu /* 8-bit out-of-vocab tag + 248-bit blake3 digest */
#define DS41_M5_VISION_SENTINEL_WORDS   8     /* 8 x u32 out-of-vocab words >= 0xFE000000 */

#define DS41_RT_EV_FIRST_TOKEN          1u
#define DS41_RT_EV_TOKEN                2u
#define DS41_RT_EV_FINISHED             3u
#define DS41_RT_EV_ERROR                4u

#define DS41_RT_FINISH_STOP             0u
#define DS41_RT_FINISH_LENGTH           1u
#define DS41_RT_FINISH_TOOL_CALLS       2u
#define DS41_RT_FINISH_ERROR            3u

typedef struct ds41_rt_handle_s ds41_rt_handle_t;

typedef struct ds41_rt_config_s {
    uint32_t    abi_version;
    const char* core_dir;
    const char* pool_manifest;
    const char* seed_profile;
    const char* model_dir;
    const char* served_model;
    const char* rest_repo_dir;
    int32_t     hot_slots;
    int32_t     lanes_per_node;
    int32_t     prestash_k;
    int32_t     dyn_swaps;
    int32_t     engram_cache_gib;
    int32_t     engram_workers;
    int32_t     host_kv_gib;
    int32_t     enable_vision;
    int32_t     no_warmup;
    uint32_t    flags;
} ds41_rt_config_t;

typedef struct ds41_rt_image_input_s {
    const uint8_t* raw_bytes;           /* encoded PNG/JPEG/WebP/GIF bytes (optional) */
    size_t         raw_len;
    const char*    mime_type;           /* e.g. "image/png", "image/jpeg" */
    const uint8_t* rgb_bytes;           /* canonical RGB8 pixels [height * width * 3] */
    uint32_t       width;
    uint32_t       height;
    uint8_t        sentinel_id[32];     /* [0]=0xFE, [1..31]=248-bit blake3 RGB digest */
    uint32_t       placeholder_pos;     /* token index of <image> placeholder in prompt */
} ds41_rt_image_input_t;

typedef struct ds41_rt_request_s {
    const uint32_t*              prompt_tokens;
    size_t                       num_prompt_tokens;
    const uint64_t*              message_boundaries;
    size_t                       num_message_boundaries;
    const ds41_rt_image_input_t* images;
    size_t                       num_images;
    uint32_t                     max_new_tokens;
    float                        temperature;
    float                        top_p;
    uint64_t                     seed;
    int32_t                      top_logprobs;
    uint8_t                      want_logprobs;
    uint8_t                      ignore_eos;
    uint8_t                      is_thinking;
    uint8_t                      reserved;
    const char*                  cache_salt;
} ds41_rt_request_t;

typedef struct ds41_rt_event_s {
    uint32_t    kind;                   /* DS41_RT_EV_* */
    uint32_t    token_id;
    float       logprob;
    uint64_t    reused_prompt_tokens;
    uint64_t    ts_ns;
    uint32_t    finish_reason;          /* DS41_RT_FINISH_* */
    uint32_t    generated_tokens;
    const char* error_msg;
} ds41_rt_event_t;

/* Callback invoked inline on each generated token with zero intermediate buffering.
 * Return 0 to continue streaming, non-zero to cancel generation cleanly. */
typedef int (*ds41_rt_event_cb_t)(void* user_ctx, const ds41_rt_event_t* ev);

typedef ds41_status_t (*ds41_rt_open_fn)(
    const ds41_rt_config_t* cfg,
    ds41_rt_handle_t**      out_handle
);

typedef ds41_status_t (*ds41_rt_self_check_fn)(
    ds41_rt_handle_t* handle,
    char*             out_json,
    size_t            out_cap
);

typedef ds41_status_t (*ds41_rt_generate_stream_fn)(
    ds41_rt_handle_t*        handle,
    const ds41_rt_request_t* req,
    ds41_rt_event_cb_t       cb,
    void*                    user_ctx
);

typedef ds41_status_t (*ds41_rt_metrics_json_fn)(
    ds41_rt_handle_t* handle,
    char*             out_json,
    size_t            out_cap
);

typedef ds41_status_t (*ds41_rt_reset_cache_fn)(ds41_rt_handle_t* handle);
typedef void (*ds41_rt_close_fn)(ds41_rt_handle_t* handle);

#ifdef __cplusplus
}
#endif

#endif /* DS41_ASM_ABI_H */
