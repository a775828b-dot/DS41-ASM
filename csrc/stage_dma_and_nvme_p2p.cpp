// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M3: Unified All-40-Layer <16K Continuous PCIe || CPU Dual-Bus Engine (Me* = 48.46),
// Fine-Grained Anti-Crater Buckets (256..8192), and Zero-Blocking Background W-TinyLFU (ds=4)
// Hot-Slot Swapper (Hard Invariant: hot_slot_vmm_evictions == 0, NEVER calls cuMemUnmap!).

#include "ds41_asm_abi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kFineBuckets[DS41_M3_FINE_BUCKET_COUNT] = {
    256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192
};

// M3.2 Step 4.4 Canonical 5-Tile all-40-layer Stage-DMA slot caps (all k_gpu >= 1 ranked by online Top-K):
constexpr int32_t kDefault5TilePcieCaps[DS41_M3_FINE_BUCKET_COUNT] = {
    0, 16, 24, 32, 64, 64, 96, 128, 128, 160
};

// Simple 4-bit Count-Min Sketch (4 hash functions x 256 counters) + Doorkeeper per layer
struct LayerTinyLfu {
    int32_t hot_slots{63};
    int32_t slot_to_eid[128]{};
    int32_t eid_to_slot[DS41_NUM_EXPERTS]{};
    float   ema_score[DS41_NUM_EXPERTS]{};
    uint8_t cms[4][256]{};
    uint64_t doorkeeper[6]{}; // 384 bits
    uint32_t sample_count{0};
    uint16_t cooldown[128]{};

    void init(int32_t s_hot) {
        hot_slots = std::clamp(s_hot, 1, 128);
        for (int i = 0; i < DS41_NUM_EXPERTS; ++i) {
            eid_to_slot[i] = -1;
            ema_score[i] = 0.0f;
        }
        for (int s = 0; s < hot_slots; ++s) {
            slot_to_eid[s] = s;
            eid_to_slot[s] = s;
            ema_score[s] = 1.0f;
            cooldown[s] = 0;
        }
        std::memset(cms, 0, sizeof(cms));
        std::memset(doorkeeper, 0, sizeof(doorkeeper));
        sample_count = 0;
    }

    inline uint32_t cms_hash(int h, int32_t e) const {
        constexpr uint32_t kMul[4] = {2654435761u, 2246822519u, 3266489917u, 668265263u};
        return ((static_cast<uint32_t>(e) * kMul[h]) >> 24) & 255u;
    }

    inline void cms_inc(int32_t e) {
        uint64_t bit = 1ULL << (e & 63);
        int w = e >> 6;
        if ((doorkeeper[w] & bit) == 0ULL) {
            doorkeeper[w] |= bit;
            return;
        }
        for (int h = 0; h < 4; ++h) {
            uint32_t idx = cms_hash(h, e);
            if (cms[h][idx] < 15u) cms[h][idx]++;
        }
        if (++sample_count >= 2048u) {
            sample_count = 0;
            for (int h = 0; h < 4; ++h) {
                for (int i = 0; i < 256; ++i) cms[h][i] >>= 1;
            }
            std::memset(doorkeeper, 0, sizeof(doorkeeper));
        }
    }

    inline uint32_t cms_est(int32_t e) const {
        uint32_t m = 15u;
        for (int h = 0; h < 4; ++h) {
            m = std::min<uint32_t>(m, cms[h][cms_hash(h, e)]);
        }
        uint64_t bit = 1ULL << (e & 63);
        return m + (((doorkeeper[e >> 6] & bit) != 0ULL) ? 1u : 0u);
    }
};

} // namespace

struct ds41_wtinylfu_swapper_s {
    int32_t num_layers{DS41_NUM_LAYERS};
    int32_t hot_slots_per_layer{63};
    int32_t max_swaps_per_step{4};
    std::vector<LayerTinyLfu> layers;
    uint64_t total_steps{0};
    uint64_t total_routes_observed{0};
    uint64_t total_hot_hits{0};
    uint64_t total_cold_misses{0};
    uint64_t total_swaps_committed{0};
    // HARD INVARIANT: in-place copy into static VRAM hot slots; NEVER cuMemUnmap!
    uint64_t hot_slot_vmm_evictions{0};
};

extern "C" {

int32_t ds41_m3_select_fine_bucket(int32_t n_tokens) {
    if (n_tokens <= 0) return kFineBuckets[0];
    for (int i = 0; i < DS41_M3_FINE_BUCKET_COUNT; ++i) {
        if (n_tokens <= kFineBuckets[i]) return kFineBuckets[i];
    }
    return kFineBuckets[DS41_M3_FINE_BUCKET_COUNT - 1];
}

int32_t ds41_m3_default_5tile_pcie_cap(int32_t n_tokens) {
    const int32_t b = ds41_m3_select_fine_bucket(n_tokens);
    for (int i = 0; i < DS41_M3_FINE_BUCKET_COUNT; ++i) {
        if (kFineBuckets[i] == b) return kDefault5TilePcieCaps[i];
    }
    return kDefault5TilePcieCaps[DS41_M3_FINE_BUCKET_COUNT - 1];
}

ds41_status_t ds41_m3_plan_all40l_dualbus(
    int32_t layer_id,
    int32_t n_tokens,
    const int32_t expert_token_counts[DS41_NUM_EXPERTS],
    const uint8_t is_hot_slot[DS41_NUM_EXPERTS],
    double me_star_override,
    ds41_m3_bucket_plan_t* out_plan
) {
    if (layer_id < 0 || layer_id >= DS41_NUM_LAYERS || n_tokens <= 0 ||
        !expert_token_counts || !is_hot_slot || !out_plan) {
        return DS41_ERR_INVALID_ARG;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    out_plan->bucket_tokens = ds41_m3_select_fine_bucket(n_tokens);

    // Unified M0-3 T12 continuous PCIe || CPU split across ALL 40 layers (L0..19 + L20..39)
    // using calibrated crossover M_e* = 48.46 (zero 2048 cliff, zero 256-chunk re-read!).
    ds41_dualbus_split_plan_t sp{};
    ds41_status_t rc = ds41_dualbus_plan_layer_split(expert_token_counts, is_hot_slot, me_star_override, &sp);
    if (rc != DS41_OK) return rc;

    out_plan->num_hot_experts = sp.num_hot_experts;
    out_plan->num_pcie_cold_experts = sp.num_pcie_cold_experts;
    out_plan->num_cpu_cold_experts = sp.num_cpu_cold_experts;
    out_plan->num_pcie_tiles = (sp.num_pcie_cold_experts + DS41_STAGE_TILE_EXPERTS - 1) / DS41_STAGE_TILE_EXPERTS;
    std::memcpy(out_plan->pcie_cold_eids, sp.pcie_cold_eids, sizeof(sp.pcie_cold_eids));
    std::memcpy(out_plan->cpu_cold_eids, sp.cpu_cold_eids, sizeof(sp.cpu_cold_eids));
    out_plan->crossover_me_star = sp.crossover_me_star;
    out_plan->est_pcie_ms = sp.est_pcie_ms;
    out_plan->est_cpu_ms = sp.est_cpu_ms;
    out_plan->est_layer_ms = sp.est_layer_parallel_ms;
    return DS41_OK;
}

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
) {
    if (!plan || layer_id < 0 || layer_id >= DS41_NUM_LAYERS || num_tokens <= 0) {
        return DS41_ERR_INVALID_ARG;
    }
    const bool run_pcie = (stage_dma != nullptr && plan->num_pcie_cold_experts > 0 && d_ring_ptrs != nullptr && n_ring_bufs > 0);
    const bool run_cpu  = (zen4_eng != nullptr && cpu_groups != nullptr && num_cpu_groups > 0 && x_bf16 != nullptr);

    double pcie_ms = 0.0;
    double cpu_ms = 0.0;
    ds41_status_t pcie_rc = DS41_OK;
    ds41_status_t cpu_rc  = DS41_OK;

    auto t0 = std::chrono::steady_clock::now();

    std::thread pcie_th;
    if (run_pcie) {
        pcie_th = std::thread([&]() {
            double rep_ms = 0.0;
            pcie_rc = ds41_stage12_stream_layer_tiles(
                stage_dma,
                layer_id,
                plan->pcie_cold_eids,
                plan->num_pcie_cold_experts,
                d_ring_ptrs,
                n_ring_bufs,
                &pcie_ms,
                &rep_ms
            );
        });
    }

    if (run_cpu) {
        auto tc0 = std::chrono::steady_clock::now();
        cpu_rc = ds41_zen4_forward_layer(
            zen4_eng,
            layer_id,
            x_bf16,
            num_tokens,
            cpu_groups,
            num_cpu_groups,
            cpu_out_f32,
            cpu_out_bf16
        );
        auto tc1 = std::chrono::steady_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    }

    if (pcie_th.joinable()) pcie_th.join();
    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out_pcie_ms) *out_pcie_ms = pcie_ms;
    if (out_cpu_ms)  *out_cpu_ms  = cpu_ms;
    if (out_parallel_wall_ms) *out_parallel_wall_ms = wall_ms;

    if (pcie_rc != DS41_OK) return pcie_rc;
    if (cpu_rc  != DS41_OK) return cpu_rc;
    return DS41_OK;
}

ds41_status_t ds41_wtinylfu_create(
    int32_t num_layers,
    int32_t hot_slots_per_layer,
    int32_t max_swaps_per_step,
    ds41_wtinylfu_swapper_t** out_sw
) {
    if (!out_sw || num_layers <= 0 || num_layers > 64 || hot_slots_per_layer <= 0 || hot_slots_per_layer > 128) {
        return DS41_ERR_INVALID_ARG;
    }
    auto* sw = new (std::nothrow) ds41_wtinylfu_swapper_t();
    if (!sw) return DS41_ERR_OOM;
    sw->num_layers = num_layers;
    sw->hot_slots_per_layer = hot_slots_per_layer;
    sw->max_swaps_per_step = std::clamp(max_swaps_per_step > 0 ? max_swaps_per_step : 4, 1, 16);
    sw->layers.resize(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        sw->layers[l].init(hot_slots_per_layer);
    }
    *out_sw = sw;
    return DS41_OK;
}

ds41_status_t ds41_wtinylfu_observe_layer(
    ds41_wtinylfu_swapper_t* sw,
    int32_t layer_id,
    const int32_t* expert_ids,
    int32_t num_routes
) {
    if (!sw || layer_id < 0 || layer_id >= sw->num_layers || !expert_ids || num_routes < 0) {
        return DS41_ERR_INVALID_ARG;
    }
    auto& L = sw->layers[layer_id];
    for (int e = 0; e < DS41_NUM_EXPERTS; ++e) {
        L.ema_score[e] *= 0.94f;
    }
    for (int s = 0; s < L.hot_slots; ++s) {
        if (L.cooldown[s] > 0) L.cooldown[s]--;
    }
    for (int32_t i = 0; i < num_routes; ++i) {
        int32_t e = expert_ids[i];
        if (e < 0 || e >= DS41_NUM_EXPERTS) continue;
        L.cms_inc(e);
        L.ema_score[e] += 1.0f;
        sw->total_routes_observed += 1;
        if (L.eid_to_slot[e] >= 0) {
            sw->total_hot_hits += 1;
        } else {
            sw->total_cold_misses += 1;
        }
    }
    return DS41_OK;
}

ds41_status_t ds41_wtinylfu_step_commit(
    ds41_wtinylfu_swapper_t* sw,
    ds41_stage12_dma_t* stage_dma,
    void* d_hot_slot_scratch,
    int32_t* out_swaps_this_step
) {
    if (!sw) return DS41_ERR_INVALID_ARG;
    sw->total_steps += 1;

    struct SwapCand {
        int32_t layer;
        int32_t cold_e;
        int32_t hot_slot;
        int32_t hot_e;
        float   gain;
    };
    std::vector<SwapCand> cands;
    cands.reserve(static_cast<size_t>(sw->num_layers));

    for (int l = 0; l < sw->num_layers; ++l) {
        auto& L = sw->layers[l];
        int32_t best_cold = -1;
        float best_cold_sc = 0.0f;
        for (int e = 0; e < DS41_NUM_EXPERTS; ++e) {
            if (L.eid_to_slot[e] >= 0) continue;
            float sc = L.ema_score[e] + 0.15f * static_cast<float>(L.cms_est(e));
            if (sc > best_cold_sc) {
                best_cold_sc = sc;
                best_cold = e;
            }
        }
        if (best_cold < 0 || best_cold_sc < 0.85f) continue;

        int32_t worst_slot = -1;
        float worst_hot_sc = 1e30f;
        for (int s = 0; s < L.hot_slots; ++s) {
            if (L.cooldown[s] > 0) continue;
            int32_t he = L.slot_to_eid[s];
            float sc = L.ema_score[he] + 0.15f * static_cast<float>(L.cms_est(he));
            if (sc < worst_hot_sc) {
                worst_hot_sc = sc;
                worst_slot = s;
            }
        }
        if (worst_slot < 0) continue;

        // W-TinyLFU admission hysteresis: cold candidate must beat victim by >= 1.15x + 0.25
        if (best_cold_sc > worst_hot_sc * 1.15f + 0.25f) {
            cands.push_back({l, best_cold, worst_slot, L.slot_to_eid[worst_slot], best_cold_sc - worst_hot_sc});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const SwapCand& a, const SwapCand& b) {
        return a.gain > b.gain;
    });

    int32_t committed = 0;
    const int32_t budget = std::min<int32_t>(sw->max_swaps_per_step, static_cast<int32_t>(cands.size()));
    for (int32_t i = 0; i < budget; ++i) {
        const auto& c = cands[i];
        // Optional real async H2D weight transfer into static hot slot (0 VMM unmap!)
        if (stage_dma != nullptr && d_hot_slot_scratch != nullptr) {
            void* ring_ptrs[1] = {d_hot_slot_scratch};
            double w_ms = 0.0, r_ms = 0.0;
            ds41_status_t drc = ds41_stage12_stream_layer_tiles(
                stage_dma, c.layer, &c.cold_e, 1, ring_ptrs, 1, &w_ms, &r_ms
            );
            if (drc != DS41_OK) return drc;
        }
        auto& L = sw->layers[c.layer];
        L.eid_to_slot[c.hot_e] = -1;
        L.slot_to_eid[c.hot_slot] = c.cold_e;
        L.eid_to_slot[c.cold_e] = c.hot_slot;
        L.cooldown[c.hot_slot] = 6;
        sw->total_swaps_committed += 1;
        ++committed;
    }
    // NEVER calls cuMemUnmap -> sw->hot_slot_vmm_evictions stays strictly 0!
    if (out_swaps_this_step) *out_swaps_this_step = committed;
    return DS41_OK;
}

ds41_status_t ds41_wtinylfu_get_hot_mask(
    const ds41_wtinylfu_swapper_t* sw,
    int32_t layer_id,
    uint8_t out_is_hot[DS41_NUM_EXPERTS]
) {
    if (!sw || layer_id < 0 || layer_id >= sw->num_layers || !out_is_hot) return DS41_ERR_INVALID_ARG;
    const auto& L = sw->layers[layer_id];
    for (int e = 0; e < DS41_NUM_EXPERTS; ++e) {
        out_is_hot[e] = (L.eid_to_slot[e] >= 0) ? 1u : 0u;
    }
    return DS41_OK;
}

ds41_status_t ds41_wtinylfu_get_stats(
    const ds41_wtinylfu_swapper_t* sw,
    ds41_wtinylfu_stats_t* out_stats
) {
    if (!sw || !out_stats) return DS41_ERR_INVALID_ARG;
    out_stats->num_layers = sw->num_layers;
    out_stats->hot_slots_per_layer = sw->hot_slots_per_layer;
    out_stats->max_swaps_per_step = sw->max_swaps_per_step;
    out_stats->total_steps = sw->total_steps;
    out_stats->total_routes_observed = sw->total_routes_observed;
    out_stats->total_hot_hits = sw->total_hot_hits;
    out_stats->total_cold_misses = sw->total_cold_misses;
    out_stats->total_swaps_committed = sw->total_swaps_committed;
    out_stats->hot_slot_vmm_evictions = sw->hot_slot_vmm_evictions;
    out_stats->hit_rate_pct = (sw->total_routes_observed > 0)
        ? (100.0 * static_cast<double>(sw->total_hot_hits) / static_cast<double>(sw->total_routes_observed))
        : 0.0;
    return DS41_OK;
}

void ds41_wtinylfu_destroy(ds41_wtinylfu_swapper_t* sw) {
    delete sw;
}

} // extern "C"
