// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M1: Bare CUcontext 70.50 GiB Static VRAM Layout Pool,
// Hardware-Clamped Persisting L2 (60.0 MiB max on SM120a), and OS Scheme B Controller.
//
// Enforces M0-3 frozen rulings:
//   - T6 ruling: Uncompressed FP8 dense (6.41 GiB) + uncompressed BF16 lm_head (1.23 GiB).
//   - Hardware constant #2: cudaLimitPersistingL2CacheSize strictly clamped to
//     min(want_bytes, prop.persistingL2CacheMaxSize) (60.0 MiB on RTX PRO 5000 Blackwell).
//   - Ruling #6: Static boot-time workspace reservation; hot_slot_vmm_evictions == 0 forever.
//   - T14 ruling (OS Scheme B): 112 compute CPUs -> performance + pm_qos=2..10 us,
//     16 I/O CPUs left on schedutil; NEVER opens global /dev/cpu_dma_latency.

#include "ds41_asm_abi.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Exact single-hot-expert footprint across 40 layers (all 40L x 1 slot = 40 experts):
// 1 MXFP4 expert (w13 [4608, 5120] + w2 [5120, 2304] + block-32 UE8M0 scales)
// = (4608*2560 + 4608*160 + 5120*1152 + 5120*72) = 18,796,544 B (~17.926 MiB)
// Across 40 layers = 751,861,760 B = 0.700226 GiB per hot slot!
constexpr uint64_t kSingleExpertBytes =
    (4608ULL * (5120ULL / 2ULL)) + (4608ULL * (5120ULL / 32ULL)) +
    (5120ULL * (2304ULL / 2ULL)) + (5120ULL * (2304ULL / 32ULL));
constexpr uint64_t kHotSlot40LBytes = 40ULL * kSingleExpertBytes; // 751,861,760 B (~0.7002 GiB)

// Partition A (uncompressed per T6 ruling):
//   40L non-routed dense FP8 + BF16/F32 = 6.4113 GiB
//   BF16 lm_head [129280, 5120]         = 1.2329 GiB
//   G16 + Engram wkv + 32L ViT          = 1.4700 GiB
//   Total Partition A                   = 9.1142 GiB
constexpr uint64_t kPartABytes = 9786300000ULL; // ~9.114 GiB (2 MiB aligned below)

// Partition B: 3-layer DSpark draft weights (mtp.0..2) = 7.39 GiB
constexpr uint64_t kPartBBytes = 7934951424ULL; // 7.390 GiB

// Partition C: 1.11M x 890 B/tok FP4 KV (0.923 GiB) + Full-1M SAM (82 MiB) + StateBlock (27 MiB)
constexpr uint64_t kPartCBytes = 1106000000ULL; // 1.030 GiB

// Partition E: Static Layer-Major Prefill Workspace + GPU Stage Ring (NO dynamic VMM eviction!)
constexpr uint64_t kPartE64KBytes  = 5712306176ULL; // 5.320 GiB (64K-LM + GPU stage ring)
constexpr uint64_t kPartE128KBytes = 9416716288ULL; // 8.770 GiB (128K-LM + GPU stage ring)

inline uint64_t align_up_2m(uint64_t x) {
    return (x + (2ULL * kMiB - 1ULL)) & ~(2ULL * kMiB - 1ULL);
}

bool write_sysfs_string(const std::string& path, const std::string& val) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << val;
    ofs.flush();
    return ofs.good();
}

std::string read_sysfs_string(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    return line;
}

std::mutex g_os_restore_mu;
ds41_os_scheme_b_t* g_active_os_ctrl = nullptr;

} // namespace

struct ds41_vram_pool_s {
    CUdevice cu_dev{0};
    CUcontext cu_ctx{nullptr};
    bool owns_primary_retain{false};
    bool physical_allocated{false};

    ds41_vram_layout_info_t info{};
    CUdeviceptr part_ptrs[5]{0, 0, 0, 0, 0};
    uint64_t part_sizes[5]{0, 0, 0, 0, 0};
    std::atomic<uint64_t> hot_slot_vmm_evictions{0};
};

struct ds41_os_scheme_b_s {
    int32_t total_cpus{0};
    int32_t num_compute_cpus{0};
    int32_t pm_qos_us{10};
    bool applied{false};
    std::vector<int32_t> modified_cpus;
    std::vector<std::string> orig_governor;
    std::vector<std::string> orig_pm_qos;
};

static void ds41_os_restore_internal(ds41_os_scheme_b_t* ctrl) {
    if (!ctrl || !ctrl->applied) return;
    for (size_t i = 0; i < ctrl->modified_cpus.size(); ++i) {
        int cpu = ctrl->modified_cpus[i];
        std::string gov_p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/cpufreq/scaling_governor";
        std::string qos_p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/power/pm_qos_resume_latency_us";
        write_sysfs_string(gov_p, ctrl->orig_governor[i].empty() ? "schedutil" : ctrl->orig_governor[i]);
        write_sysfs_string(qos_p, ctrl->orig_pm_qos[i].empty() ? "n/a" : ctrl->orig_pm_qos[i]);
    }
    ctrl->applied = false;
}

static void ds41_atexit_restore_hook() {
    std::lock_guard<std::mutex> lk(g_os_restore_mu);
    if (g_active_os_ctrl) {
        ds41_os_restore_internal(g_active_os_ctrl);
    }
}

extern "C" {

ds41_status_t ds41_read_host_mem_snapshot(ds41_host_mem_snapshot_t* out_snap) {
    if (!out_snap) return DS41_ERR_INVALID_ARG;
    std::memset(out_snap, 0, sizeof(*out_snap));
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) return DS41_ERR_IO;

    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t val = 0;
        if (!(iss >> key >> val)) continue;
        if (key == "MemTotal:") out_snap->mem_total_kb = val;
        else if (key == "MemAvailable:") out_snap->mem_available_kb = val;
        else if (key == "Mlocked:") out_snap->mlocked_kb = val;
        else if (key == "HugePages_Total:") out_snap->hugepages_total = val;
        else if (key == "SwapTotal:") out_snap->swap_total_kb = val;
        else if (key == "SwapFree:") out_snap->swap_free_kb = val;
    }
    return DS41_OK;
}

ds41_status_t ds41_vram_pool_create(
    int32_t device_id,
    ds41_vram_tier_t requested_tier,
    uint64_t want_persist_l2_bytes,
    int32_t allocate_physical,
    ds41_vram_pool_t** out_pool
) {
    if (!out_pool) return DS41_ERR_INVALID_ARG;
    *out_pool = nullptr;

    CUresult cres = cuInit(0);
    if (cres != CUDA_SUCCESS) return DS41_ERR_CUDA;

    auto* pool = new (std::nothrow) ds41_vram_pool_t();
    if (!pool) return DS41_ERR_OOM;

    if (cuDeviceGet(&pool->cu_dev, device_id) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&pool->cu_ctx, pool->cu_dev) != CUDA_SUCCESS ||
        cuCtxSetCurrent(pool->cu_ctx) != CUDA_SUCCESS) {
        delete pool;
        return DS41_ERR_CUDA;
    }
    pool->owns_primary_retain = true;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        ds41_vram_pool_destroy(pool);
        return DS41_ERR_CUDA;
    }

    size_t free_b = 0, total_b = 0;
    if (cuMemGetInfo(&free_b, &total_b) != CUDA_SUCCESS) {
        ds41_vram_pool_destroy(pool);
        return DS41_ERR_CUDA;
    }

    pool->info.device_id = device_id;
    pool->info.cc_major = prop.major;
    pool->info.cc_minor = prop.minor;
    pool->info.sm_count = prop.multiProcessorCount;
    pool->info.total_vram_bytes = static_cast<uint64_t>(total_b);
    pool->info.bare_ctx_free_bytes = static_cast<uint64_t>(free_b);
    pool->info.l2_cache_bytes = static_cast<uint64_t>(prop.l2CacheSize);
    pool->info.persisting_l2_max_bytes = static_cast<uint64_t>(prop.persistingL2CacheMaxSize);
    pool->info.hot_slot_vmm_evictions = 0;

    // Select static tier honoring bare CUcontext allocatable envelope (~70.50 GiB)
    // and T6 ruling (uncompressed FP8 dense + BF16 lm_head).
    const uint64_t part_a = align_up_2m(kPartABytes);
    const uint64_t part_b = align_up_2m(kPartBBytes);
    const uint64_t part_c = align_up_2m(kPartCBytes);
    const uint64_t fixed_abc = part_a + part_b + part_c; // ~17.53 GiB

    // Keep >= 1.25 GiB driver/kernel/CUDA-graph safety margin below free_b.
    const uint64_t safe_budget = (free_b > (1280ULL * kMiB)) ? (free_b - 1280ULL * kMiB) : 0ULL;

    ds41_vram_tier_t tier = requested_tier;
    int32_t s_hot = 63;
    uint64_t part_e = align_up_2m(kPartE64KBytes);
    int32_t prefill_chunk = 65536;
    int32_t gpu_ring_bufs = 4;

    if (tier == DS41_TIER_AUTO) {
        // Prefer Tier 64K-LM + S=63 if it fits with >= 1.25 GiB safety headroom; else S=61.
        uint64_t need_s63 = fixed_abc + align_up_2m(63ULL * kHotSlot40LBytes) + align_up_2m(kPartE64KBytes);
        uint64_t need_s61 = fixed_abc + align_up_2m(61ULL * kHotSlot40LBytes) + align_up_2m(kPartE64KBytes);
        if (need_s63 <= safe_budget) {
            tier = DS41_TIER_64K_S63;
        } else if (need_s61 <= safe_budget) {
            tier = DS41_TIER_64K_S61;
        } else {
            tier = DS41_TIER_128K_S59;
        }
    }

    switch (tier) {
        case DS41_TIER_64K_S63:
            s_hot = 63;
            part_e = align_up_2m(kPartE64KBytes);
            prefill_chunk = 65536;
            gpu_ring_bufs = 5;
            break;
        case DS41_TIER_64K_S61:
            s_hot = 61;
            part_e = align_up_2m(kPartE64KBytes);
            prefill_chunk = 65536;
            gpu_ring_bufs = 4;
            break;
        case DS41_TIER_128K_S59:
            s_hot = 59;
            part_e = align_up_2m(kPartE128KBytes);
            prefill_chunk = 131072;
            gpu_ring_bufs = 6;
            break;
        default:
            ds41_vram_pool_destroy(pool);
            return DS41_ERR_INVALID_ARG;
    }

    const uint64_t part_d = align_up_2m(static_cast<uint64_t>(s_hot) * kHotSlot40LBytes);
    const uint64_t total_req = part_a + part_b + part_c + part_d + part_e;
    if (total_req > free_b) {
        ds41_vram_pool_destroy(pool);
        return DS41_ERR_OOM;
    }

    pool->part_sizes[0] = part_a;
    pool->part_sizes[1] = part_b;
    pool->part_sizes[2] = part_c;
    pool->part_sizes[3] = part_d;
    pool->part_sizes[4] = part_e;

    pool->info.part_a_dense_uncomp_bytes = part_a;
    pool->info.part_b_dspark_bytes = part_b;
    pool->info.part_c_kv_sam_bytes = part_c;
    pool->info.part_d_hot_slots_bytes = part_d;
    pool->info.part_e_workspace_bytes = part_e;
    pool->info.total_allocated_bytes = total_req;
    pool->info.driver_headroom_bytes = (free_b > total_req) ? (free_b - total_req) : 0ULL;
    pool->info.active_tier = tier;
    pool->info.hot_slots_per_layer = s_hot;
    pool->info.prefill_chunk_tokens = prefill_chunk;
    pool->info.gpu_stage_ring_bufs = gpu_ring_bufs;

    // Hardware constant #2: ALWAYS clamp persisting L2 to prop.persistingL2CacheMaxSize (60.0 MiB on SM120a)
    uint64_t actual_l2 = 0;
    ds41_status_t l2_st = ds41_vram_pool_set_persisting_l2(pool, want_persist_l2_bytes, &actual_l2);
    if (l2_st != DS41_OK) {
        ds41_vram_pool_destroy(pool);
        return l2_st;
    }

    if (allocate_physical) {
        for (int i = 0; i < 5; ++i) {
            if (cuMemAlloc(&pool->part_ptrs[i], pool->part_sizes[i]) != CUDA_SUCCESS) {
                ds41_vram_pool_destroy(pool);
                return DS41_ERR_OOM;
            }
        }
        pool->physical_allocated = true;
    }

    *out_pool = pool;
    return DS41_OK;
}

ds41_status_t ds41_vram_pool_set_persisting_l2(
    ds41_vram_pool_t* pool,
    uint64_t want_bytes,
    uint64_t* out_actual_bytes
) {
    // Allow cross-GPU override via DS41_PERSISTING_L2_MIB (always clamped to hardware persistingL2CacheMaxSize).
    uint64_t eff_want = want_bytes;
    if (const char* env_mib = std::getenv("DS41_PERSISTING_L2_MIB")) {
        char* endp = nullptr;
        double mib = std::strtod(env_mib, &endp);
        if (endp != env_mib && mib >= 0.0) {
            eff_want = static_cast<uint64_t>(mib * static_cast<double>(kMiB));
        }
    }
    if (!pool) {
        // Standalone active-CUcontext clamp mode (for bare CUcontext servers without PyTorch)
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return DS41_ERR_CUDA;
        int hw_max_i = 0;
        if (cuDeviceGetAttribute(&hw_max_i, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev) != CUDA_SUCCESS || hw_max_i <= 0) {
            return DS41_ERR_UNSUPPORTED;
        }
        const uint64_t clamped = std::min<uint64_t>(eff_want, static_cast<uint64_t>(hw_max_i));
        if (cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, static_cast<size_t>(clamped)) != CUDA_SUCCESS) {
            return DS41_ERR_CUDA;
        }
        size_t verify_val = 0;
        if (cuCtxGetLimit(&verify_val, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) != CUDA_SUCCESS) {
            return DS41_ERR_CUDA;
        }
        if (out_actual_bytes) *out_actual_bytes = static_cast<uint64_t>(verify_val);
        return DS41_OK;
    }
    const uint64_t hw_max = pool->info.persisting_l2_max_bytes;
    const uint64_t clamped = std::min<uint64_t>(eff_want, hw_max);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(clamped)) != cudaSuccess) {
        return DS41_ERR_CUDA;
    }
    size_t verify_val = 0;
    if (cudaDeviceGetLimit(&verify_val, cudaLimitPersistingL2CacheSize) != cudaSuccess) {
        return DS41_ERR_CUDA;
    }
    pool->info.persisting_l2_active_bytes = static_cast<uint64_t>(verify_val);
    if (out_actual_bytes) *out_actual_bytes = pool->info.persisting_l2_active_bytes;
    return DS41_OK;
}

ds41_status_t ds41_vram_pool_get_info(
    const ds41_vram_pool_t* pool,
    ds41_vram_layout_info_t* out_info
) {
    if (!pool || !out_info) return DS41_ERR_INVALID_ARG;
    *out_info = pool->info;
    out_info->hot_slot_vmm_evictions = pool->hot_slot_vmm_evictions.load(std::memory_order_acquire);
    return DS41_OK;
}

void* ds41_vram_pool_part_ptr(const ds41_vram_pool_t* pool, int32_t part_idx) {
    if (!pool || part_idx < 0 || part_idx >= 5) return nullptr;
    return reinterpret_cast<void*>(pool->part_ptrs[part_idx]);
}

uint64_t ds41_vram_pool_eviction_count(const ds41_vram_pool_t* pool) {
    if (!pool) return 0;
    return pool->hot_slot_vmm_evictions.load(std::memory_order_acquire);
}

void ds41_vram_pool_destroy(ds41_vram_pool_t* pool) {
    if (!pool) return;
    if (pool->cu_ctx) {
        cuCtxSetCurrent(pool->cu_ctx);
        for (int i = 4; i >= 0; --i) {
            if (pool->part_ptrs[i]) {
                cuMemFree(pool->part_ptrs[i]);
                pool->part_ptrs[i] = 0;
            }
        }
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        if (pool->owns_primary_retain) {
            cuDevicePrimaryCtxRelease(pool->cu_dev);
        }
        pool->cu_ctx = nullptr;
    }
    delete pool;
}

ds41_status_t ds41_os_scheme_b_apply(
    int32_t num_compute_cpus,
    int32_t pm_qos_us,
    ds41_os_scheme_b_t** out_ctrl
) {
    if (!out_ctrl || num_compute_cpus <= 0 || pm_qos_us < 2 || pm_qos_us > 100) {
        return DS41_ERR_INVALID_ARG;
    }
    *out_ctrl = nullptr;

    auto* ctrl = new (std::nothrow) ds41_os_scheme_b_t();
    if (!ctrl) return DS41_ERR_OOM;

    // Detect total online logical CPUs via sysfs
    int32_t total = 0;
    for (int32_t c = 0; c < 1024; ++c) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/power/pm_qos_resume_latency_us";
        std::ifstream f(p);
        if (!f.is_open()) break;
        total = c + 1;
    }
    ctrl->total_cpus = total;
    ctrl->num_compute_cpus = std::min(num_compute_cpus, total);
    ctrl->pm_qos_us = pm_qos_us;

    // Select compute CPUs: leave the last 2 threads of each of 8 NUMA nodes (16 I/O threads total)
    // untouched on schedutil + n/a (T14 Scheme B: 112 compute CPUs, 16 I/O CPUs).
    // For 128-CPU 8-NUMA (each NUMA has 8 physical + 8 SMT sibling = 16 logical CPUs),
    // reserve top 2 logical CPUs of each 8-thread SMT half -> total 16 I/O CPUs.
    auto is_io_cpu = [total](int32_t cpu) -> bool {
        if (total == 128) {
            // Reserve 2 SMT threads per NUMA node (e.g., 70,71; 78,79; 86,87; 94,95; 102,103; 110,111; 118,119; 126,127)
            return (cpu >= 64) && ((cpu % 8) >= 6);
        }
        return cpu >= (total - 16);
    };

    const std::string qos_str = std::to_string(pm_qos_us);
    int32_t applied_cnt = 0;
    for (int32_t cpu = 0; cpu < total && applied_cnt < ctrl->num_compute_cpus; ++cpu) {
        if (is_io_cpu(cpu)) continue;
        std::string gov_p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/cpufreq/scaling_governor";
        std::string qos_p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/power/pm_qos_resume_latency_us";
        std::string og = read_sysfs_string(gov_p);
        std::string oq = read_sysfs_string(qos_p);

        bool ok_g = write_sysfs_string(gov_p, "performance");
        bool ok_q = write_sysfs_string(qos_p, qos_str);
        if (!ok_g || !ok_q) {
            // Roll back any partial writes immediately on permission failure (fail-closed!)
            ctrl->applied = true;
            ds41_os_restore_internal(ctrl);
            delete ctrl;
            return DS41_ERR_IO;
        }
        ctrl->modified_cpus.push_back(cpu);
        ctrl->orig_governor.push_back(og);
        ctrl->orig_pm_qos.push_back(oq);
        ++applied_cnt;
    }

    ctrl->applied = true;
    {
        std::lock_guard<std::mutex> lk(g_os_restore_mu);
        g_active_os_ctrl = ctrl;
        std::atexit(ds41_atexit_restore_hook);
    }
    *out_ctrl = ctrl;
    return DS41_OK;
}

ds41_status_t ds41_os_scheme_b_restore(ds41_os_scheme_b_t* ctrl) {
    if (!ctrl) return DS41_OK;
    {
        std::lock_guard<std::mutex> lk(g_os_restore_mu);
        ds41_os_restore_internal(ctrl);
        if (g_active_os_ctrl == ctrl) {
            g_active_os_ctrl = nullptr;
        }
    }
    delete ctrl;
    return DS41_OK;
}

// ============================================================================
// M4a: Bare CUcontext Unified Arena Planner, Lock-Free Step Pacer & O(Delta-N) Scanner
// ============================================================================
ds41_status_t ds41_m4a_plan_unified_vram(
    uint64_t total_vram_bytes,
    uint64_t graph_pool_bytes,
    uint64_t reserve_bytes,
    int32_t  hot_slots,
    int32_t  stage_ring_bufs,
    int32_t  host_stage_slabs,
    ds41_m4a_unified_arena_plan_t* out_plan
) {
    if (!out_plan || hot_slots <= 0 || hot_slots > DS41_NUM_EXPERTS ||
        stage_ring_bufs < 2 || stage_ring_bufs > 8 || host_stage_slabs < 2) {
        return DS41_ERR_INVALID_ARG;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));

    // Bare CUcontext fixed footprint for uniform S=63 + 3L DSpark + uncompressed FP8 dense + BF16 lm_head:
    // At S=63: weights_bytes = 65,714,985,727 B (scales by kHotSlot40LBytes per slot delta from 63).
    constexpr uint64_t kS63WeightsBytes = 65714985727ULL;
    const int64_t slot_delta = static_cast<int64_t>(hot_slots) - 63LL;
    const uint64_t weights_b = static_cast<uint64_t>(
        static_cast<int64_t>(kS63WeightsBytes) + slot_delta * static_cast<int64_t>(kHotSlot40LBytes)
    );
    const uint64_t ring_b = align_up_2m(static_cast<uint64_t>(stage_ring_bufs) * DS41_M4A_STAGE_TILE_BYTES);
    const uint64_t engram_b = 814ULL * kMiB;      // 2x 384 MiB weights + hashes/scales + I/O state
    const uint64_t ctx_exec_b = 660ULL * kMiB;    // Bare CUcontext + 41 SM120a CUDA Graph executables

    const uint64_t fixed_loaded = weights_b + graph_pool_bytes + ring_b + engram_b + ctx_exec_b;
    const uint64_t needed_with_reserve = fixed_loaded + reserve_bytes;
    if (needed_with_reserve >= total_vram_bytes) {
        return DS41_ERR_OOM;
    }
    const uint64_t kv_budget = total_vram_bytes - needed_with_reserve;
    // Account ~3.2% shared snapshot slot reserve alongside 113,920 B/page (128 tokens/page)
    const uint64_t eff_kv_bytes = (kv_budget * 968ULL) / 1000ULL;
    const uint64_t kv_pages = eff_kv_bytes / DS41_KV_PAGE_BYTES;
    const uint64_t kv_tokens = kv_pages * DS41_KV_PAGE_TOKENS;

    // Host pinned RAM budget: stage slabs + swap slabs (16 * 18.79 MiB = ~301 MiB) + cpushare (1,284 MiB) + mailbox (56 MiB)
    const uint64_t host_stage_b = static_cast<uint64_t>(host_stage_slabs) * DS41_M4A_STAGE_TILE_BYTES;
    const uint64_t host_aux_b = (301ULL + 1284ULL + 56ULL) * kMiB;
    const uint64_t host_total_b = host_stage_b + host_aux_b;

    out_plan->total_vram_bytes = total_vram_bytes;
    out_plan->weights_bytes = weights_b;
    out_plan->graph_pool_bytes = graph_pool_bytes;
    out_plan->stage_ring_bytes = ring_b;
    out_plan->engram_persistent_bytes = engram_b;
    out_plan->reserve_bytes = reserve_bytes;
    out_plan->kv_cache_budget_bytes = kv_budget;
    out_plan->vram_kv_pages = kv_pages;
    out_plan->vram_kv_tokens = kv_tokens;
    out_plan->host_pinned_stage_bytes = host_stage_b;
    out_plan->host_pinned_total_bytes = host_total_b;
    out_plan->enc_hot_slots = hot_slots;
    out_plan->dec_hot_slots = hot_slots;
    out_plan->stage_ring_bufs = stage_ring_bufs;
    out_plan->host_stage_slabs = host_stage_slabs;
    out_plan->all_40l_5tile_enabled = 1;
    out_plan->exact_pyramid_tail_enabled = 1;
    out_plan->pure_3l_dspark_only = 1;
    out_plan->hot_slot_vmm_evictions = 0;
    out_plan->gates_pass = (
        kv_tokens >= DS41_M4A_MIN_KV_TOKENS &&
        host_total_b <= DS41_MAX_PINNED_HOST_BYTES &&
        stage_ring_bufs >= DS41_M4A_STAGE_RING_BUFS_MIN &&
        hot_slots >= DS41_M4A_UNIFIED_HOT_SLOTS &&
        out_plan->hot_slot_vmm_evictions == 0
    ) ? 1 : 0;

    return out_plan->gates_pass ? DS41_OK : DS41_ERR_INVARIANT;
}

void ds41_m4a_pacer_init(
    ds41_m4a_step_pacer_t* pacer,
    uint64_t initial_est_ns,
    uint64_t landing_margin_ns,
    uint64_t max_coarse_backoff_ns
) {
    if (!pacer) return;
    pacer->ewma_step_ns = initial_est_ns;
    pacer->min_recent_step_ns = initial_est_ns;
    pacer->landing_margin_ns = (landing_margin_ns > 0) ? landing_margin_ns : 1500000ULL; // 1.5 ms default
    pacer->max_coarse_backoff_ns = (max_coarse_backoff_ns > 0) ? max_coarse_backoff_ns : 80000ULL; // 80 us max
    pacer->completed_steps = 0;
}

uint64_t ds41_m4a_pacer_suggest_wait_ns(
    const ds41_m4a_step_pacer_t* pacer,
    uint64_t elapsed_since_dispatch_ns
) {
    if (!pacer || pacer->completed_steps < 2 || pacer->min_recent_step_ns == 0) {
        return 0ULL;
    }
    const uint64_t ref_ns = std::min(pacer->ewma_step_ns, pacer->min_recent_step_ns);
    if (ref_ns <= pacer->landing_margin_ns) return 0ULL;
    const uint64_t landing_start_ns = ref_ns - pacer->landing_margin_ns;
    if (elapsed_since_dispatch_ns >= landing_start_ns) {
        return 0ULL; // Inside tight landing window -> zero backoff!
    }
    const uint64_t rem_to_landing = landing_start_ns - elapsed_since_dispatch_ns;
    return std::min(rem_to_landing >> 1, pacer->max_coarse_backoff_ns);
}

void ds41_m4a_pacer_observe_step_ns(
    ds41_m4a_step_pacer_t* pacer,
    uint64_t actual_gpu_step_ns
) {
    if (!pacer || actual_gpu_step_ns == 0) return;
    if (pacer->completed_steps == 0 || pacer->ewma_step_ns == 0) {
        pacer->ewma_step_ns = actual_gpu_step_ns;
        pacer->min_recent_step_ns = actual_gpu_step_ns;
    } else {
        // Fast downward adaptation (1/4), conservative upward drift (1/8) so we never overshoot landing!
        if (actual_gpu_step_ns < pacer->ewma_step_ns) {
            pacer->ewma_step_ns = (pacer->ewma_step_ns * 3ULL + actual_gpu_step_ns) >> 2;
        } else {
            pacer->ewma_step_ns = (pacer->ewma_step_ns * 7ULL + actual_gpu_step_ns) >> 3;
        }
        if (actual_gpu_step_ns <= pacer->min_recent_step_ns) {
            pacer->min_recent_step_ns = actual_gpu_step_ns;
        } else {
            // Gentle 0.4% upward decay per step so transient fast steps don't permanently shrink min
            pacer->min_recent_step_ns += (actual_gpu_step_ns - pacer->min_recent_step_ns) >> 8;
        }
    }
    pacer->completed_steps += 1;
}

size_t ds41_m4a_prefix_common_u32_blocks(
    const uint32_t* prev_tokens,
    size_t prev_len,
    const uint32_t* cur_tokens,
    size_t cur_len
) {
    if (!prev_tokens || !cur_tokens) return 0;
    const size_t max_blocks = std::min(prev_len, cur_len) / DS41_M4A_PREFIX_BLOCK_TOKENS;
    size_t b = 0;
#if defined(__AVX512F__)
    for (; b < max_blocks; ++b) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(prev_tokens + b * DS41_M4A_PREFIX_BLOCK_TOKENS);
        const uint8_t* c = reinterpret_cast<const uint8_t*>(cur_tokens + b * DS41_M4A_PREFIX_BLOCK_TOKENS);
        // 64 u32 tokens = 256 bytes = 4 x 64-byte AVX-512 vectors
        const __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 0));
        const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(c + 0));
        const __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 64));
        const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(c + 64));
        const __m512i p2 = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 128));
        const __m512i c2 = _mm512_loadu_si512(reinterpret_cast<const void*>(c + 128));
        const __m512i p3 = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 192));
        const __m512i c3 = _mm512_loadu_si512(reinterpret_cast<const void*>(c + 192));
        const __m512i d01 = _mm512_or_si512(_mm512_xor_si512(p0, c0), _mm512_xor_si512(p1, c1));
        const __m512i d23 = _mm512_or_si512(_mm512_xor_si512(p2, c2), _mm512_xor_si512(p3, c3));
        const __m512i dall = _mm512_or_si512(d01, d23);
        if (_mm512_test_epi64_mask(dall, dall) != 0) {
            break;
        }
    }
#else
    for (; b < max_blocks; ++b) {
        if (std::memcmp(
                prev_tokens + b * DS41_M4A_PREFIX_BLOCK_TOKENS,
                cur_tokens + b * DS41_M4A_PREFIX_BLOCK_TOKENS,
                DS41_M4A_PREFIX_BLOCK_TOKENS * sizeof(uint32_t)) != 0) {
            break;
        }
    }
#endif
    return b;
}

ds41_status_t ds41_m4a_fast_parse_u32_tokens(
    const uint8_t* json_inner_bytes,
    size_t nbytes,
    uint32_t* out_tokens,
    size_t max_tokens,
    size_t* out_count
) {
    if (!out_count || (nbytes > 0 && !json_inner_bytes) || (max_tokens > 0 && !out_tokens)) {
        return DS41_ERR_INVALID_ARG;
    }
    *out_count = 0;
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < nbytes) {
            uint8_t ch = json_inner_bytes[i];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') ++i;
            else break;
        }
    };
    skip_ws();
    if (i == nbytes) return DS41_OK;

    size_t cnt = 0;
    while (i < nbytes) {
        uint8_t first = json_inner_bytes[i];
        if (first < '0' || first > '9') return DS41_ERR_INVALID_ARG;
        if (first == '0' && (i + 1 < nbytes) && json_inner_bytes[i + 1] >= '0' && json_inner_bytes[i + 1] <= '9') {
            return DS41_ERR_INVALID_ARG; // RFC-8259 forbids leading zeros
        }
        uint64_t val = static_cast<uint64_t>(first - '0');
        ++i;
        while (i < nbytes) {
            uint8_t d = json_inner_bytes[i];
            if (d >= '0' && d <= '9') {
                val = val * 10ULL + static_cast<uint64_t>(d - '0');
                if (val > 0xFFFFFFFFULL) return DS41_ERR_INVALID_ARG;
                ++i;
            } else {
                break;
            }
        }
        if (cnt >= max_tokens) return DS41_ERR_OOM;
        out_tokens[cnt++] = static_cast<uint32_t>(val);

        // Fast common case: ", " or "," immediately following digit
        if (i < nbytes && json_inner_bytes[i] == ',') {
            ++i;
            if (i < nbytes && json_inner_bytes[i] == ' ') ++i;
            skip_ws();
            if (i >= nbytes) return DS41_ERR_INVALID_ARG; // trailing comma invalid in RFC-8259
        } else {
            skip_ws();
            if (i == nbytes) break;
            if (json_inner_bytes[i] == ',') {
                ++i;
                skip_ws();
                if (i >= nbytes) return DS41_ERR_INVALID_ARG;
            } else {
                return DS41_ERR_INVALID_ARG;
            }
        }
    }
    *out_count = cnt;
    return DS41_OK;
}

int32_t ds41_m4a_has_mwaitx(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0));
    if (eax < 1u) return 0;
    const bool is_amd = (ebx == 0x68747541u && edx == 0x69746e65u && ecx == 0x444d4163u); // "AuthenticAMD"
    if (!is_amd) return 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1));
    if ((ecx & (1u << 31)) != 0u) return 0; // hypervisor present
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000000u));
    if (eax < 0x80000001u) return 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000001u));
    return ((ecx & (1u << 29)) != 0u) ? 1 : 0;
#else
    return 0;
#endif
}

int32_t ds41_m4a_wait_completion_u32(
    const volatile uint32_t* mapped_word,
    uint32_t required_fence,
    int32_t tight_landing,
    int32_t allow_mwaitx
) {
    if (!mapped_word) return 0;
    auto is_done = [&](uint32_t seen) -> bool {
        return static_cast<int32_t>(seen - required_fence) >= 0;
    };
    uint32_t seen = __atomic_load_n(const_cast<const uint32_t*>(mapped_word), __ATOMIC_ACQUIRE);
    if (is_done(seen)) return 1;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (allow_mwaitx && ds41_m4a_has_mwaitx()) {
        // MONITORX (0F 01 FA) + MWAITX C0 hint EAX=0xF0, ECX=0x2 (timer enabled), EBX=75000 cycles (~20 us)
        const void* addr = const_cast<const void*>(reinterpret_cast<const volatile void*>(mapped_word));
        __asm__ __volatile__(
            ".byte 0x0f, 0x01, 0xfa\n\t"
            :
            : "a"(addr), "c"(0u), "d"(0u)
            : "memory"
        );
        seen = __atomic_load_n(const_cast<const uint32_t*>(mapped_word), __ATOMIC_ACQUIRE);
        if (is_done(seen)) return 1;
        const uint32_t hint_c0 = 0xF0u;
        const uint32_t ext_timer = 0x2u;
        const uint32_t cycles = tight_landing ? 15000u : 75000u;
        __asm__ __volatile__(
            ".byte 0x0f, 0x01, 0xfb\n\t"
            :
            : "a"(hint_c0), "b"(cycles), "c"(ext_timer)
            : "memory"
        );
        seen = __atomic_load_n(const_cast<const uint32_t*>(mapped_word), __ATOMIC_ACQUIRE);
        return is_done(seen) ? 1 : 0;
    }
    const int outer_iters = tight_landing ? 2048 : 64;
    const int inner_pauses = tight_landing ? 4 : 16;
    for (int o = 0; o < outer_iters; ++o) {
        for (int p = 0; p < inner_pauses; ++p) {
            _mm_pause();
        }
        seen = __atomic_load_n(const_cast<const uint32_t*>(mapped_word), __ATOMIC_ACQUIRE);
        if (is_done(seen)) return 1;
    }
#endif
    seen = __atomic_load_n(const_cast<const uint32_t*>(mapped_word), __ATOMIC_ACQUIRE);
    return is_done(seen) ? 1 : 0;
}

} // extern "C"
