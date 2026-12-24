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

// ============================================================================
// 5. M2 Op-3/Op-4: Dual-Socket 8-NUMA Zen 4 ds41_hybrid Barrier-Free Engine
// ============================================================================
#define DS41_ZEN4_NUM_NODES       8
#define DS41_ZEN4_DEFAULT_LANES   14  /* 112 compute threads; leaves 16 I/O CPUs for OS Scheme B */
#define DS41_ZEN4_MAX_LANES       16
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

// ============================================================================
// 6. M2 Op-1/Op-2: SM120a Persistent L2 Fused Kernels & Decode Megakernel
// ============================================================================

/* K1: Fused 4-stream mHC combine + RMSNorm (eps=1e-20) + MXFP8 quantize + pre-gate probe */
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

#ifdef __cplusplus
}
#endif

#endif /* DS41_ASM_ABI_H */
