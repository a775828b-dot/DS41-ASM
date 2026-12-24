// SPDX-License-Identifier: Apache-2.0
// M1 Verification Gate 1: Bare CUcontext 70.50 GiB Static VRAM Pool,
// Dynamic 60.0 MiB Persisting L2 Clamp, S=61..63 Zero-Eviction Invariant & /proc/meminfo Guard.

#include "ds41_asm_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static double to_gib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
}
static double to_mib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

int main(int argc, char** argv) {
    bool test_os_b = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--test-os-scheme-b") == 0) test_os_b = true;
    }

    ds41_host_mem_snapshot_t mem_before{}, mem_after{};
    ds41_read_host_mem_snapshot(&mem_before);

    // Deliberately request 80 MiB persisting L2 to verify dynamic clamp to prop.persistingL2CacheMaxSize (60.0 MiB)!
    const uint64_t req_l2_80m = 80ULL * 1024ULL * 1024ULL;
    ds41_vram_pool_t* pool = nullptr;
    ds41_status_t st = ds41_vram_pool_create(0, DS41_TIER_AUTO, req_l2_80m, 1, &pool);
    if (st != DS41_OK || !pool) {
        std::fprintf(stderr, "FAIL: ds41_vram_pool_create returned %d\n", static_cast<int>(st));
        return 1;
    }

    ds41_vram_layout_info_t info{};
    ds41_vram_pool_get_info(pool, &info);
    uint64_t evictions = ds41_vram_pool_eviction_count(pool);

    bool all_ptrs_valid = true;
    for (int p = 0; p < 5; ++p) {
        if (ds41_vram_pool_part_ptr(pool, p) == nullptr) all_ptrs_valid = false;
    }
    bool l2_clamped_ok = (info.persisting_l2_active_bytes == info.persisting_l2_max_bytes) &&
                         (info.persisting_l2_active_bytes <= req_l2_80m) &&
                         (info.persisting_l2_active_bytes > 0);
    bool s_hot_ok = (info.hot_slots_per_layer >= 61 && info.hot_slots_per_layer <= 63);
    bool evict_ok = (evictions == 0);

    ds41_vram_pool_destroy(pool);
    pool = nullptr;

    // Also verify Tier 128K-LM + S=59 physical allocation cleanly succeeds without OOM
    ds41_vram_pool_t* pool_128k = nullptr;
    ds41_status_t st_128k = ds41_vram_pool_create(0, DS41_TIER_128K_S59, DS41_PERSIST_L2_TARGET_BYTES, 1, &pool_128k);
    ds41_vram_layout_info_t info_128k{};
    bool tier_128k_ok = false;
    if (st_128k == DS41_OK && pool_128k) {
        ds41_vram_pool_get_info(pool_128k, &info_128k);
        tier_128k_ok = (info_128k.hot_slots_per_layer == 59 && ds41_vram_pool_eviction_count(pool_128k) == 0);
        ds41_vram_pool_destroy(pool_128k);
    }

    bool os_b_tested = false;
    bool os_b_ok = true;
    if (test_os_b) {
        os_b_tested = true;
        ds41_os_scheme_b_t* os_ctrl = nullptr;
        ds41_status_t ost = ds41_os_scheme_b_apply(112, 10, &os_ctrl);
        if (ost == DS41_OK && os_ctrl) {
            os_b_ok = (ds41_os_scheme_b_restore(os_ctrl) == DS41_OK);
        } else {
            os_b_ok = false;
        }
    }

    ds41_read_host_mem_snapshot(&mem_after);
    int64_t swap_used_delta_kb = static_cast<int64_t>(mem_before.swap_free_kb) - static_cast<int64_t>(mem_after.swap_free_kb);
    bool mem_inv_ok = (mem_after.hugepages_total == 0) && (swap_used_delta_kb <= 0);

    bool overall_pass = all_ptrs_valid && l2_clamped_ok && s_hot_ok && evict_ok && tier_128k_ok && mem_inv_ok && os_b_ok;

    std::printf(
        "{\n"
        "  \"test_id\": \"M1_vram_c1_1m_layout\",\n"
        "  \"synthetic\": false,\n"
        "  \"cc\": \"%d.%d\",\n"
        "  \"sm_count\": %d,\n"
        "  \"total_vram_gib\": %.4f,\n"
        "  \"bare_ctx_free_gib\": %.4f,\n"
        "  \"l2_cache_mib\": %.1f,\n"
        "  \"persisting_l2_requested_mib\": %.1f,\n"
        "  \"persisting_l2_hw_max_mib\": %.1f,\n"
        "  \"persisting_l2_active_mib\": %.1f,\n"
        "  \"persisting_l2_dynamic_clamp_ok\": %s,\n"
        "  \"auto_tier\": {\n"
        "    \"tier_id\": %d,\n"
        "    \"hot_slots_per_layer\": %d,\n"
        "    \"prefill_chunk_tokens\": %d,\n"
        "    \"part_a_uncompressed_dense_lmhead_vit_gib\": %.3f,\n"
        "    \"part_b_dspark_3l_gib\": %.3f,\n"
        "    \"part_c_1m_fp4_kv_sam_gib\": %.3f,\n"
        "    \"part_d_hot_slots_gib\": %.3f,\n"
        "    \"part_e_static_workspace_gib\": %.3f,\n"
        "    \"total_allocated_gib\": %.3f,\n"
        "    \"driver_headroom_gib\": %.3f,\n"
        "    \"all_5_partitions_allocated\": %s,\n"
        "    \"hot_slot_vmm_evictions\": %llu\n"
        "  },\n"
        "  \"tier_128k_s59_allocated_gib\": %.3f,\n"
        "  \"tier_128k_s59_ok\": %s,\n"
        "  \"os_scheme_b_tested\": %s,\n"
        "  \"os_scheme_b_apply_restore_ok\": %s,\n"
        "  \"host_mem_invariants\": {\n"
        "    \"hugepages_total\": %llu,\n"
        "    \"mlocked_kb_after\": %llu,\n"
        "    \"swap_free_before_kb\": %llu,\n"
        "    \"swap_free_after_kb\": %llu,\n"
        "    \"swap_delta_bytes\": %lld\n"
        "  },\n"
        "  \"pass\": %s\n"
        "}\n",
        info.cc_major, info.cc_minor, info.sm_count,
        to_gib(info.total_vram_bytes), to_gib(info.bare_ctx_free_bytes),
        to_mib(info.l2_cache_bytes),
        to_mib(req_l2_80m), to_mib(info.persisting_l2_max_bytes), to_mib(info.persisting_l2_active_bytes),
        l2_clamped_ok ? "true" : "false",
        static_cast<int>(info.active_tier),
        info.hot_slots_per_layer,
        info.prefill_chunk_tokens,
        to_gib(info.part_a_dense_uncomp_bytes),
        to_gib(info.part_b_dspark_bytes),
        to_gib(info.part_c_kv_sam_bytes),
        to_gib(info.part_d_hot_slots_bytes),
        to_gib(info.part_e_workspace_bytes),
        to_gib(info.total_allocated_bytes),
        to_gib(info.driver_headroom_bytes),
        all_ptrs_valid ? "true" : "false",
        static_cast<unsigned long long>(evictions),
        to_gib(info_128k.total_allocated_bytes),
        tier_128k_ok ? "true" : "false",
        os_b_tested ? "true" : "false",
        os_b_ok ? "true" : "false",
        static_cast<unsigned long long>(mem_after.hugepages_total),
        static_cast<unsigned long long>(mem_after.mlocked_kb),
        static_cast<unsigned long long>(mem_before.swap_free_kb),
        static_cast<unsigned long long>(mem_after.swap_free_kb),
        static_cast<long long>(swap_used_delta_kb * 1024LL),
        overall_pass ? "true" : "false"
    );

    return overall_pass ? 0 : 1;
}
