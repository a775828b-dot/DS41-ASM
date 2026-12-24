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
            gpu_ring_bufs = 4;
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
    if (!pool) {
        // Standalone active-CUcontext clamp mode (for bare CUcontext servers such as Helios)
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return DS41_ERR_CUDA;
        int hw_max_i = 0;
        if (cuDeviceGetAttribute(&hw_max_i, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev) != CUDA_SUCCESS || hw_max_i <= 0) {
            return DS41_ERR_UNSUPPORTED;
        }
        const uint64_t clamped = std::min<uint64_t>(want_bytes, static_cast<uint64_t>(hw_max_i));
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
    const uint64_t clamped = std::min<uint64_t>(want_bytes, hw_max);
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

} // extern "C"
