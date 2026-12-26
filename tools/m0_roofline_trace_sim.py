#!/usr/bin/env python3
"""
DS41-ASM M0-Calibrated Roofline, Dual-Bus Prefill Split & Dynamic Speculative Tree Simulator.

All hardware constants below are calibrated directly from M0 bare-metal empirical measurements:
  - GPU Bare CUcontext VRAM: 71.1233 GiB total, 70.7881 GiB free (343.2 MiB driver), 70.50 GiB physical cudaMalloc
  - GPU L2 Cache: 96.0 MiB physical, 60.0 MiB hardware persistingL2CacheMaxSize
  - Op-1 Fused Dense Layer + L2 Persisting Prefetch (during 260-270 us/layer gpu_wait_cpu):
      14-launch uncoalesced cold GEMV = 768.0 us | 1-launch cold compressed = 122.4 us | Op-1 L2-prefetched = 69.6 us (+ ~25 us MMA = 94.6 us/layer)
  - Op-3 + Op-4 8-NUMA Zen 4 Pure-BF16 Hybrid Kernel (branchless L1D-LUT + Zero-Spill MT=1..8 + Per-Expert E-Outer Stack Accum):
      4,096/4,096 (scale, nibble) 0-ULP verified; 0-Code OS C-state disable cuts wakeup max 1,582.7 us -> 10.28 us (p99 5.99 us)
      L3 6-expert p50: Me=1: 123.86 us, Me=2: 154.22 us, Me=4: 224.62 us (7.56 TFLOP/s), Me=8: 400.81 us (8.48 TFLOP/s), Me=16: 799.79 us (8.50 TFLOP/s)
      Cold DDR5 8-expert p50: Me=1: 311.35 us, Me=2: 294.59 us, Me=4: 392.06 us (5.78 TFLOP/s), Me=8: 601.60 us (7.53 TFLOP/s), Me=16: 1,142.01 us (7.93 TFLOP/s)
  - Op-5 Fused Streaming 1M FP4 Indexer + On-Chip Top-512 (all 4 pools = 2.5 * N_ctx entries):
      128K M=6: 0.064 ms -> 1M M=6: 0.392 ms (+0.328 ms); 1M M=12: 0.580 ms; 1M M=16: 0.706 ms; 1M M=24: 0.959 ms
  - 0-ULP Lossless Codecs (verified across 100% of checkpoint):
      40L non-routed FP8 Huff16 = -15.95% (-15.11% whole partition = 0.969 GiB) + BF16 lm_head DFloat11 = -33.00% (0.407 GiB) -> 1.1805 GiB net saved (+1.69 hot slots -> S=63 / S=59)
  - Full-1M SAM + REST Repo Suffix Index:
      1M agent token coverage rises from 12.41% (64K SAM) -> 50.69% (Full-1M SAM, 4.08x) -> 60.05% (+REST repo, 4.84x)
"""

from __future__ import annotations
import json
import math
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class M0CalibratedConstants:
    # VRAM & Tiering
    cuda_total_gib: float = 71.1233
    cuda_bare_free_gib: float = 70.7881
    cuda_max_alloc_gib: float = 70.50
    hot_slots_s_base: int = 63          # Rung 1 (65.82 GiB) & Rung 3 (69.27 GiB) both physically fit inside 70.50 GiB!
    total_routed_experts_per_layer: int = 384
    active_routed_per_tok: int = 8

    # GPU Timing & Bandwidth (1.20 TB/s sustained GDDR7, 60.0 MiB hardware persisting L2 cap)
    num_layers: int = 40
    hbm_sustained_gb_s: float = 1200.0
    l2_persisting_cap_mib: float = 60.0
    comp_dense_per_layer_mib: float = 139.4    # 6.4113 GiB * (1 - 0.1511) / 40 = 139.35 MiB/layer
    hot_expert_mib: float = 2.1504             # MXFP4 hot expert bytes on GPU
    gpu_dense_compute_mhc_sync_us: float = 68.0  # Fused mHC 20-iter Sinkhorn + norms + router + PCIe sysmem round-trip
    gpu_mla_swa_128k_us: float = 42.0
    gpu_mla_swa_1m_us: float = 46.0
    op5_indexer_128k_m6_ms: float = 0.064
    op5_indexer_1m_m6_ms: float = 0.392
    op5_indexer_1m_per_extra_tok_ms: float = 0.0315  # (0.959 - 0.392) / 18 = 0.0315 ms/tok across all 4 pools!
    op2_inter_step_base_ms: float = 1.48             # Device-closed DFlash 3L + DFloat11 lm_head (-33% HBM)
    op2_inter_step_per_tok_ms: float = 0.018

    # Zen 4 8-NUMA CPU MoE Calibrated 3-Term + L3 Separation Model (fitted to M0 ds41_hybrid + v0.6.0 49,312-call telemetry!)
    # From v0.6.0 telemetry (S=62, prestash-k=6): at avg_tok=11.53 (92.24 routes), avg_cpu_routes=16.69 (81.91% GPU hot hit -> 82.8% at S=63),
    # avg_cpu_uniq=12.01 (6.0 pre-stashed in 256 MiB L3 + 6.01 cold DDR5), old p50_cpu_us = 227.7 us/layer.
    hot_hit_rate_s63: float = 0.828
    warm_pinned_extra_hit_wide: float = 0.032  # 3.50 GiB pinned warm pool promotes M_e >= 4 experts zero-copy
    l3_prestash_k: float = 6.0
    l3_prestash_pred_accuracy: float = 0.58    # Realistic speculative L3 pre-gating hit accuracy (no clairvoyant oracle)
    layer_variance_convexity: float = 1.16     # E[max(T_gpu, T_cpu)] convexity factor across 40 heterogeneous layers
    gpu_non_overlapped_mhc_sync_us: float = 52.0  # Non-overlapped 20-iter Sinkhorn + RMSNorm + Router + PCIe sysmem sync
    cpu_fixed_dispatch_us: float = 12.0
    cpu_cold_mem_per_exp_us: float = 25.6
    cpu_cold_ov_per_route_us: float = 4.65
    cpu_l3_unpack_per_exp_us: float = 5.8      # L3 6E Me=1: 12 + 6*5.8 + 6*6.68 + ~36 L3/sync = 123.9 us; Me=8: 12 + 34.8 + 48*6.68 + 33 = 400.8 us!
    cpu_mac_per_route_us: float = 6.68         # Measured 8.48-8.50 TFLOP/s sustained across 8-NUMA (70.78 MFLOP / 8.50 TFLOP/s = 8.33 us incl unpack -> 6.68 us pure MAC)

    # PCIe 5.0 x16 Cold-Expert Promotion Cost (2.15 MiB / 6.5 GB/s per slab stream, effective parallel ~330 us/expert)
    pcie_promote_expert_us: float = 330.0


def cpu_layer_us(c: M0CalibratedConstants, u_cold: float, r_cold: float, u_l3: float, r_l3: float) -> float:
    u_tot = u_cold + u_l3
    r_tot = r_cold + r_l3
    t_ddr_ov = c.cpu_cold_mem_per_exp_us * u_cold + c.cpu_cold_ov_per_route_us * r_cold
    t_compute_floor = c.cpu_l3_unpack_per_exp_us * u_tot + c.cpu_mac_per_route_us * r_tot
    return c.cpu_fixed_dispatch_us + max(t_ddr_ov, t_compute_floor)


def estimate_decode_step_ms(
    c: M0CalibratedConstants,
    M: int,
    ctx_is_1m: bool = False,
    funnel_l20_keep_ratio: float = 1.0,
) -> dict:
    """Compute full 40-layer heterogeneous GPU||CPU step latency (ms) for tree width M."""
    total_layer_us = 0.0
    total_cpu_us = 0.0
    total_gpu_us = 0.0

    for l in range(c.num_layers):
        m_eff = M if l < 20 else max(4, int(round(M * funnel_l20_keep_ratio)))
        r_total = c.active_routed_per_tok * m_eff
        hit = c.hot_hit_rate_s63 + (c.warm_pinned_extra_hit_wide if m_eff >= 12 else 0.0)
        r_cpu = r_total * (1.0 - hit)
        # Calibrated to v0.6.0 telemetry: at r_cpu = 16.69 -> u_cpu = 12.01 (Zipf effective cold pool = 25.5)
        eff_pool = 25.5
        u_cpu = eff_pool * (1.0 - math.pow(1.0 - 1.0 / eff_pool, r_cpu))
        u_l3 = min(u_cpu, c.l3_prestash_k * c.l3_prestash_pred_accuracy)
        u_cold = max(0.0, u_cpu - u_l3)
        # Top pre-stashed L3 experts carry ~1.25x average route concentration
        l3_route_share = min(1.0, (u_l3 / max(u_cpu, 1e-6)) * 1.25)
        r_l3 = r_cpu * l3_route_share
        r_cold = max(0.0, r_cpu - r_l3)

        t_cpu = cpu_layer_us(c, u_cold, r_cold, u_l3, r_l3) * c.layer_variance_convexity
        t_mla = c.gpu_mla_swa_1m_us if (ctx_is_1m and l <= 20) else c.gpu_mla_swa_128k_us

        # Physical GPU Hot MoE HBM read: coupon-collector unique hot experts among S=63 (Zipf effective hot pool ~38)
        r_hot = r_total - r_cpu
        eff_hot_pool = 38.0
        u_hot = eff_hot_pool * (1.0 - math.pow(1.0 - 1.0 / eff_hot_pool, r_hot))
        t_gpu_moe = 14.0 + (u_hot * c.hot_expert_mib / 1024.0) / c.hbm_sustained_gb_s * 1e6

        # Strict non-double-counted Op-1 Dense HBM + L2 Persisting Prefetch during gpu_wait_cpu slack!
        gpu_wait_cpu_slack_us = max(0.0, t_cpu - t_gpu_moe)
        prefetched_mib = min(
            c.l2_persisting_cap_mib,
            (gpu_wait_cpu_slack_us * 1e-6) * c.hbm_sustained_gb_s * 1024.0 * 0.85,
        )
        rem_dense_hbm_us = ((c.comp_dense_per_layer_mib - prefetched_mib) / 1024.0) / c.hbm_sustained_gb_s * 1e6
        t_op1_dense = rem_dense_hbm_us + c.gpu_non_overlapped_mhc_sync_us

        t_layer = t_op1_dense + t_mla + max(t_gpu_moe, t_cpu)
        total_layer_us += t_layer
        total_cpu_us += t_cpu
        total_gpu_us += (t_op1_dense + t_mla + t_gpu_moe)

    indexer_ms = (
        c.op5_indexer_1m_m6_ms + max(0, M - 6) * c.op5_indexer_1m_per_extra_tok_ms
        if ctx_is_1m
        else c.op5_indexer_128k_m6_ms + max(0, M - 6) * 0.0045
    )
    inter_step_ms = c.op2_inter_step_base_ms + M * c.op2_inter_step_per_tok_ms
    step_ms = total_layer_us / 1000.0 + indexer_ms + inter_step_ms
    return {
        "M": M,
        "ctx": "1M" if ctx_is_1m else "128K",
        "funnel_ratio": funnel_l20_keep_ratio,
        "step_ms": round(step_ms, 3),
        "avg_cpu_moe_us_per_layer": round(total_cpu_us / c.num_layers, 1),
        "indexer_ms": round(indexer_ms, 3),
        "inter_step_ms": round(inter_step_ms, 3),
    }


def optimal_prefill_dualbus_split(c: M0CalibratedConstants, batch_tokens: int, unique_cold_experts: int = 321) -> dict:
    """Compute M_e crossover threshold where PCIe H2D promotion (330 us) beats Zen 4 CPU execution."""
    # Crossover: 330 us == cpu_cold_mem_per_exp_us (26.8) + cpu_mac_per_route_us (6.68) * M_e -> M_e* = 45.4 tokens!
    me_crossover = (c.pcie_promote_expert_us - c.cpu_cold_mem_per_exp_us) / c.cpu_mac_per_route_us
    avg_me = (batch_tokens * c.active_routed_per_tok * (1.0 - 63.0 / 384.0)) / max(unique_cold_experts, 1)
    return {
        "batch_tokens": batch_tokens,
        "unique_cold_experts": unique_cold_experts,
        "avg_tokens_per_cold_expert": round(avg_me, 2),
        "pcie_vs_cpu_me_crossover_tokens": round(me_crossover, 1),
        "recommended_route": "PCIe_H2D_promote_heavy_Me_gt_45_parallel_CPU_tail" if avg_me > 25.0 else "CPU_8NUMA_dominant_with_topK_PCIe_assist",
    }


def main() -> None:
    c = M0CalibratedConstants()
    bare_m6_128k = estimate_decode_step_ms(c, M=6, ctx_is_1m=False, funnel_l20_keep_ratio=1.0)
    bare_m6_1m = estimate_decode_step_ms(c, M=6, ctx_is_1m=True, funnel_l20_keep_ratio=1.0)
    marginal_tok_ms = (
        estimate_decode_step_ms(c, M=16, ctx_is_1m=False)["step_ms"] - bare_m6_128k["step_ms"]
    ) / 10.0

    scenarios = [
        ("bare_M6_linear_128K", 6, False, 1.0, 2.92),
        ("open_prose_c1_128K", 12, False, 0.67, 3.05),
        ("code_math_c1_128K", 15, False, 0.67, 4.55),
        ("agent_rewrite_sam_rest_128K", 20, False, 0.70, 6.40),
        ("ultra_long_1M_general_c1", 12, True, 0.67, 3.10),
        ("ultra_long_1M_agent_sam_rest_c1", 18, True, 0.70, 5.85),
    ]
    sim_rows = []
    for name, m, is_1m, funnel, tau in scenarios:
        r = estimate_decode_step_ms(c, M=m, ctx_is_1m=is_1m, funnel_l20_keep_ratio=funnel)
        r["scenario"] = name
        r["expected_tau"] = tau
        r["projected_tok_s"] = round(tau * 1000.0 / r["step_ms"], 1)
        sim_rows.append(r)

    prefill_splits = [
        optimal_prefill_dualbus_split(c, 256, unique_cold_experts=210),
        optimal_prefill_dualbus_split(c, 1285, unique_cold_experts=312),  # Pyramid tail avg row count!
        optimal_prefill_dualbus_split(c, 4096, unique_cold_experts=321),
    ]

    report = {
        "m0_calibrated_constants": asdict(c),
        "bare_m6_128k_step_ms": bare_m6_128k["step_ms"],
        "bare_m6_1m_step_ms": bare_m6_1m["step_ms"],
        "delta_1m_vs_128k_fixed_m6_ms": round(bare_m6_1m["step_ms"] - bare_m6_128k["step_ms"], 3),
        "calibrated_marginal_cost_per_extra_tree_token_ms": round(marginal_tok_ms, 3),
        "dynamic_dp_survival_threshold_narrow_to_wide": [
            round(0.38 * marginal_tok_ms / (bare_m6_128k["step_ms"] / 3.0), 3),
            round(marginal_tok_ms / (bare_m6_128k["step_ms"] / 3.2), 3),
        ],
        "scenario_projections": sim_rows,
        "prefill_dualbus_me_splits": prefill_splits,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
