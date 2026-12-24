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
#define DS41_HIDDEN_SIZE              5120
#define DS41_MOE_INTER_SIZE           2304
#define DS41_TOPK_EXPERTS             6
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

#ifdef __cplusplus
}
#endif

#endif /* DS41_ASM_ABI_H */
