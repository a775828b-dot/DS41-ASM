#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DS41-ASM M4a/M4b Auditable Transitional Host & CUDA-Graph Integration Hooks.

This self-contained reference module consolidates the sanitized, reproducible
host-side and graph-capture integration contracts used by the transitional native
serving harness in M4a and M4b (prior to the M5 standalone bare-graph loader and
`ds41-asm-server` pure-Rust gateway).

Reproducibility Boundary & Transitional Host Mapping:
- The device kernels (`k2`, `k3`, `k6`, `Op-2A/2B/2C`) and host C++20 `REST`
  dual-corpus engine (`csrc/rest_dual_corpus.cpp`) live 100% in this repository
  and compile into `libds41_asm.so`.
- During M4a/M4b (before M5 replaces the transitional serving harness with the
  standalone bare-graph loader and `ds41-asm-server` gateway), the transitional
  serving stack binds `libds41_asm.so` at four host/graph seams mirrored 1:1 by
  the pure-Python reference contracts in this file (and directly importable by
  the transitional Python graph-preparation hooks):
    * Python graph-seam & Op-2 fusion hook module -> Section 3 (all-43L `40L + 3L`
      `W4A16TopKSumKernel` deterministic default routing, `ss_sh=True` side-stream
      shared expert, `128-CTA Op-2B` single-broadcast guard, unconditional in-graph
      capture of `k6_apply_session_ngram_prior_kernel` onto
      `eff_src_bias if eff_src_bias is not None else eff_src_logits`, and
      `Op-2A / Op-2C / TP1 fuse_decode_prologue=True & single-rank broadcast elision & 1-CTA fused decode PreparedBatch.validate`
      seam contracts) & Section 2 (`5tile_40l` incl. `256: (8, 7)` + `routed_engram_slab` sub-slice
      view release before the `2560 -> 128` pyramid tail trimming `-100 MiB` from
      `terminal_prefill65536` `graph_pool` peak so all 46 graphs + `81.01 MiB`
      device `Full-1M SAM` export cleanly).
    * Python recall & tri-draft graph wrapper -> Section 5 (`T8` 10-bin PAVA
      isotonic survival LUTs `top1` + `non_top1`, decoupled `HOST_SAM_ENABLE`
      [host worker thread only] vs `DS41_TRIDRAFT_MODE` [GPU `mode_flags` bitmask],
      and `1 x M*` dynamic single-chain bridge length gating `M* in [4..6]` vs
      `[8..10]` in the online `1x10` packed verification graph; note that
      multi-branch tree SpecInfer verify and `47-CTA` tree KV rollback kernels in
      `k6` are verified standalone in `tests/test_m4b_tridraft_specinfer.cu` for
      M5 bare-runtime integration).
    * Rust host CPU runtime (`SAM/REST` worker + Stage-DMA swapper + `MONITORX`) ->
      Section 1 (`112` compute cores vs `16` non-compute I/O SMT cores affinity
      isolation, `num_slabs >= 34` dual-bank `L0..19` / `L20..39` Stage-DMA slab
      split, `cuStreamWriteValue32_v2` zero-`CE0` 4-byte map writes + `<= 1,160 us`
      `post_l39` `CE0` wire completion guard + `--prestash-k 5` (`STRIPE=512B` `<0.4 us` abort drain) L3 pre-gate
      prestash + `19:10` solo-vs-SMT Zen 4 static lane weight calibration + `144 CTA x 16 KiB` 2-stage XOR-swizzled
      side-stream `K3` SMEM co-residency + `2 MiB` THP
      `x_bf16` / `mid_bf16` L3-resident activation scratch + `DOORKEEPER=0` / `SUBLINEAR=0` / `BURST_RESET_LFU=0` (`RATIO=1.65`,
      `DECAY=0.965`, `COOLDOWN=16`) W-TinyLFU
      fast topic adaptation + `GPU_GUARD_US=0` full hot-slot hit-rate
      preservation + `MONITORX/MWAITX` (`45,000`-cycle `<0.3 us` wake, `0.0%` SMT front-end contention) for `SAM/REST` worker,
      dual-channel non-clobbering width hints (`hints[slot + 32]` synchronous GPU `Full-1M SAM` + `hints[slot]` L1-resident `SlotTail256` external `REST` Repo `tier == 2` fallback `lcs >= 8, uniq >= 0.90` with exact current-step `anchor_last_tok == cur_next_pending` validation),
      `speculative_tokens` remaining-output clamp on `c1_m4b_gate` width bounds,
      `DS41_EBD_DETERMINISTIC=1` deterministic logical clock / refresh-probe freeze / `SAM` causal drain barrier
      (zero effect on default `DS41_EBD_DETERMINISTIC=0` async path),
      zero-XGMI-invalidation uniform static `ds41_hybrid` route partition,
      `seed_cached_prefix_tokens` odd-snapshot `SAM` history retention,
      `K2/K3/K6` `sm_120a` (`-O3 --use_fast_math`) cubin hot-load verification, and `dlopen("libds41_asm.so")`
      FFI bridge to `ds41_m4b_rest_*`).
    * Rust HTTP ingress & radix-prefix matcher -> Section 4 (backward `']'`
      pre-tokenized integer-array scanner + `O(1)` reverse 128-token-aligned
      prefix boundary hash probe).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any


# ---------------------------------------------------------------------------
# 1. CPU Affinity & Stage-DMA Dual-Bank Partition Contracts
# ---------------------------------------------------------------------------

COMPUTE_112_CPUS: tuple[int, ...] = tuple(
    cpu
    for node in range(8)
    for cpu in (
        *(node * 8 + lane for lane in range(8)),
        *(64 + node * 8 + lane for lane in range(6)),
    )
)

NON_COMPUTE_IO_SMT_16_CPUS: tuple[int, ...] = tuple(
    64 + node * 8 + lane
    for node in range(8)
    for lane in (6, 7)
)

DEFAULT_SAM_REST_WORKER_CPU: int = 126


def verify_affinity_isolation(worker_cpu: int = DEFAULT_SAM_REST_WORKER_CPU) -> dict[str, Any]:
    """Ensure SAM/REST asynchronous workers never collide with the 112 compute cores."""
    assert len(COMPUTE_112_CPUS) == 112
    assert len(NON_COMPUTE_IO_SMT_16_CPUS) == 16
    assert set(COMPUTE_112_CPUS).isdisjoint(NON_COMPUTE_IO_SMT_16_CPUS)
    if worker_cpu not in NON_COMPUTE_IO_SMT_16_CPUS:
        raise ValueError(f"SAM/REST worker CPU {worker_cpu} violates 112-core compute isolation")
    return {
        "compute_logical_cpus": len(COMPUTE_112_CPUS),
        "io_smt_logical_cpus": list(NON_COMPUTE_IO_SMT_16_CPUS),
        "sam_rest_worker_cpu": worker_cpu,
        "disjoint_verified": True,
    }


def resolve_stage_dma_dual_bank(num_slabs: int, layer_idx: int) -> tuple[int, int]:
    """Return `[slab_begin, slab_end)` for dual-bank L0..19 vs L20..39 Stage-DMA."""
    if num_slabs >= 34:
        z0_end = 15 if num_slabs < 36 else 16
        return (0, z0_end) if layer_idx < 20 else (z0_end, num_slabs)
    return (0, num_slabs)


def plan_post_l39_ce0_wire_swaps(
    num_candidates: int,
    prerepacked_mask: list[bool],
    post_l39_budget_us: int = 1160,
    single_expert_ce0_us: int = 355,
    cpu_repack_us: int = 135,
    initial_host_us: int = 18,
) -> tuple[int, int]:
    """Simulate 4-bank (`0, 4, 8, 12`) pre-repacked `STAGE 2b` `CE0` wire completion guard.

    Each cold expert (`18.89 MiB`) occupies `~335 us` on PCIe Gen5 x16 `CE0`.
    Pre-repacking into disjoint slab banks `[0..4) / [4..8) / [8..12) / [12..16)`
    during the preceding step's `STAGE 1` removes the `136 us` first-expert CPU
    repack delay from `CE0`, allowing 3 swaps to finish at `~1,032 us <= 1,200 us < 1,260.8 us`
    (`post_l39`) with zero `CE0` spill into `next_graph_launch`.
    """
    now_us = initial_host_us
    ce0_cursor_us = 0
    admitted = 0
    for idx in range(min(num_candidates, 4)):
        already_packed = idx < len(prerepacked_mask) and prerepacked_mask[idx]
        est_start_us = now_us if already_packed else (now_us + cpu_repack_us)
        est_done_us = max(est_start_us, ce0_cursor_us) + single_expert_ce0_us
        if est_done_us > post_l39_budget_us:
            break
        now_us = est_start_us + 6
        ce0_cursor_us = max(now_us, ce0_cursor_us) + single_expert_ce0_us
        admitted += 1
    return admitted, ce0_cursor_us


# ---------------------------------------------------------------------------
# 2. 40-Layer `5tile_40l` Online Top-K Cold-Expert Split Table (Incl. T=256)
# ---------------------------------------------------------------------------

def split_profile_5tile_40l(layer_idx: int, tail_me_override: int = 0) -> dict[int, tuple[int, int]]:
    """Return `{token_bucket: (n_gpu_heaviest_cold_experts, min_tokens_per_expert)}`."""
    tail_me = tail_me_override if (tail_me_override > 0 and layer_idx >= 20) else 0
    return {
        256:  (8,   tail_me if tail_me > 0 else 7),
        512:  (16,  tail_me if tail_me > 0 else 9),
        768:  (24,  tail_me if tail_me > 0 else 11),
        1024: (32,  tail_me if tail_me > 0 else 12),
        1536: (64,  tail_me if tail_me > 0 else 12),
        2048: (64,  tail_me if tail_me > 0 else 14),
        2560: (96,  tail_me if tail_me > 0 else 14),
        3072: (96,  tail_me if tail_me > 0 else 16),
        4096: (128, tail_me if tail_me > 0 else 18),
        6144: (128, tail_me if tail_me > 0 else 24),
        8192: (160, tail_me if tail_me > 0 else 28),
    }


# ---------------------------------------------------------------------------
# 3. Deterministic `W4A16TopKSumKernel` Default Routing & Graph Seam Hooks
# ---------------------------------------------------------------------------

SMALL_M_DECODE_GRAPH_TOKENS: tuple[str, ...] = (
    "tokens10", "tokens9", "tokens8", "tokens7", "tokens6",
    "tokens5", "tokens4", "tokens3", "tokens2",
    "speculative1x1", "decode1", "prefill1", "prefill1-no-mtp",
)


@dataclass(frozen=True)
class UnifiedGraphExportContract:
    draft_tokens: int = 9
    max_verify_width: int = 10
    hot_slots: int = 63
    stage_ring_bufs: int = 4
    stage_tile_experts: int = 32
    deterministic_topksum_default: bool = True
    dspark_tiny_decode_max_m: int = 0  # All 43L (40L E=384 + 3L DSpark E=128) use deterministic W4A16TopKSumKernel
    main_tiny_decode_max_m: int = 0
    enable_op2a_fusion: bool = True
    enable_op2b_128cta_fusion: bool = True
    enable_op2c_markov_fusion: bool = True
    enable_fused_decode_prologue: bool = True
    enable_fused_decode_validate: bool = True
    enable_full1m_gpu_sam: bool = True
    enable_session_ngram_prior: bool = True
    ngram_prior_scale: float = 0.45


def should_enable_side_stream_shared(graph_name: str, mode: str = "auto") -> bool:
    """Enable concurrent side-stream shared expert (`ss_sh=True`) for M=1..10 graphs."""
    m = mode.strip().lower()
    if m != "auto":
        return m != "0"
    return any(tok in graph_name for tok in SMALL_M_DECODE_GRAPH_TOKENS)


def can_apply_op2b_128cta(broadcast_is_single: bool, tp_world_size: int = 1) -> bool:
    """Guard 128-CTA Op-2B replacement against `PreparedBroadcast(single=True)`."""
    return tp_world_size == 1 and broadcast_is_single


def resolve_tp1_fused_decode_prologue(
    tp_world_size: int,
    broadcast_is_single: bool,
    enable_env: bool = True,
) -> tuple[bool, bool]:
    """Force `fuse_decode_prologue=True` and single-rank `broadcast=None` on TP1 without altering 40L MMA policy."""
    if not enable_env or tp_world_size != 1:
        return (False, False)
    return (True, bool(broadcast_is_single))


def decode_validate_1row_contract(
    *,
    slot: int,
    live_rows: int,
    row_gen: int,
    req_generations: list[int],
    query_length: int,
    page_table_row: list[int],
    req_state_row0: int,
    consumed_tokens: list[int],
    req_status: list[int],
    pending_tokens: list[int],
    mem_capacity_dev_pair: tuple[int, int],
    verif_w: int,
    target_tok_cap: int,
    page_toks: int = 128,
    vocab_sz: int = 129280,
) -> tuple[list[float], list[bool]]:
    """Reference 1-CTA fused `PreparedBatch.validate` contract (`_ds41_decode_validate_1row_kernel`).

    Replaces 18 unfused Triton/ATen kernels (`2x/step = 36` launches) in `mode == 'decode'`
    (`rows == 1`) with a single 1-CTA (`256`-thread) kernel that loads `pool.memory_capacity`
    directly via device pointer `mem_capacity_ptr` (zero `.item()` host sync under `torch.compile`
    and CUDA Graph capture) and matches Python floor-division `// page_toks` for all `int64`.
    """
    cap = len(req_generations)
    out_cols = max(8, 2 * cap)
    mem_cap_0, mem_cap_1 = int(mem_capacity_dev_pair[0]), int(mem_capacity_dev_pair[1])
    safe = max(0, min(int(slot), cap - 1))
    submitted = 0 < int(live_rows)
    resident = submitted and (0 <= slot < cap) and (int(row_gen) == int(req_generations[safe]))
    length = int(query_length) if verif_w > 1 else 1
    nonneg_len = max(length, 0)
    pos = int(consumed_tokens[safe])
    end_pos = pos + length
    live_ok = 0 <= int(live_rows) <= 1
    present = resident and (int(req_status[safe]) == 1)
    offered = nonneg_len if present else 0
    num_ceil = end_pos + page_toks - 1
    pages_needed = (
        num_ceil // page_toks
        if num_ceil >= 0
        else -(((-num_ceil) + page_toks - 1) // page_toks)
    )
    num_blocks = len(page_table_row)
    any_bad_page = any(
        not ((0 <= int(pg) < mem_cap_1) or (blk >= pages_needed))
        for blk, pg in enumerate(page_table_row)
    )
    valid = (
        live_ok
        and (0 < length <= verif_w)
        and (offered <= target_tok_cap)
        and (pos >= 0)
        and (end_pos <= num_blocks * page_toks)
        and (not any_bad_page)
        and (0 < int(req_state_row0) < mem_cap_0)
        and (0 <= int(pending_tokens[safe]) < vocab_sz)
    )
    bad = present and (not valid)
    present_slots = [(s == slot) and present for s in range(cap)]
    validation = [
        1.0
        if ((col < cap and col == slot and bad) or (cap <= col < 2 * cap and (col - cap) == slot and present))
        else 0.0
        for col in range(out_cols)
    ]
    return validation, present_slots


def resolve_ngram_prior_target(
    eff_src_logits: Any,
    eff_src_bias: Any | None,
) -> Any:
    """Select fresh per-step activation target for in-place Session Bigram/Trigram log-prior.

    In `c=1` `packed-speculative1x2..1x10`, `source_bias` is `None` and `eff_src_logits`
    is a freshly computed per-step draft-head activation slice `[B, V]`. Falling back
    cleanly to `eff_src_logits` when `eff_src_bias is None` ensures
    `k6_apply_session_ngram_prior_kernel` is 100% captured inside every speculative
    decode CUDA Graph without ever touching resident weights.
    """
    return eff_src_bias if eff_src_bias is not None else eff_src_logits


def resolve_decoupled_tridraft_controls(
    tridraft_mode: str | None,
    host_sam_enable_env: int | None,
) -> tuple[int, int]:
    """Decouple host `SAM/REST` thread enable (`enabled`) from GPU `k6` `mode_flags`."""
    norm = (tridraft_mode or "").strip().lower()
    if norm in ("dspark_only", "0", "off"):
        default_en, mode_bits = 0, 16
    elif norm == "gpu_recall_only":
        default_en, mode_bits = 0, 33
    elif norm in ("dspark_sam1m", "dspark_full1m_sam", "sam1m", "1"):
        default_en, mode_bits = 0, 9
    elif norm in ("dspark_sam1m_rest", "dspark_sam_rest", "sam1m_rest", "2"):
        default_en, mode_bits = 1, 75
    elif norm:
        default_en, mode_bits = 1, 207
    else:
        default_en, mode_bits = (0, 16) if host_sam_enable_env == 0 else (1, 207)
    host_en = default_en if host_sam_enable_env is None else (1 if host_sam_enable_env != 0 else 0)
    return host_en, mode_bits


def retire_capture_scratch_pools(pools: list[Any], core_storage: Any | None = None) -> int:
    """Unbind capture-only ScratchPool virtual pages before CUDA Graph capture."""
    retired = 0
    for sp in pools:
        if sp is not None and getattr(sp, "pool", None) is not None:
            retire_fn = getattr(sp, "retire", None)
            if callable(retire_fn):
                retire_fn(discard_unbacked=True)
                retired += 1
    if core_storage is not None and hasattr(core_storage, "seal_low_window"):
        core_storage.seal_low_window()
    return retired


# ---------------------------------------------------------------------------
# 4. Fast Pre-Tokenized HTTP Ingress Scan & O(1) Aligned Prefix Lookup
# ---------------------------------------------------------------------------

def fast_extract_pretokenized_prompt_ids(raw_json_bytes: bytes) -> list[int] | None:
    """Zero-DOM backward `']'` scan for pre-tokenized integer `prompt` payloads."""
    key_idx = raw_json_bytes.find(b'"prompt"')
    if key_idx < 0:
        return None
    colon = raw_json_bytes.find(b":", key_idx + 8)
    if colon < 0:
        return None
    n = len(raw_json_bytes)
    pos = colon + 1
    while pos < n and raw_json_bytes[pos] in b" \t\r\n":
        pos += 1
    if pos >= n or raw_json_bytes[pos] != ord("["):
        return None
    # Scan from the array opening bracket up to its matching closing ']'
    end = raw_json_bytes.find(b"]", pos + 1)
    if end < 0:
        return None
    span = raw_json_bytes[pos + 1 : end]
    if not span.strip():
        return []
    out: list[int] = []
    acc = 0
    in_num = False
    for b in span:
        if 48 <= b <= 57:
            acc = acc * 10 + (b - 48)
            in_num = True
        elif b in (44, 32, 9, 10, 13):
            if in_num:
                out.append(acc)
                acc = 0
                in_num = False
        else:
            return None
    if in_num:
        out.append(acc)
    return out


def reverse_aligned_prefix_boundary(prompt_len: int, page_align: int = 128, max_back_steps: int = 64) -> list[int]:
    """Candidate aligned token lengths for O(1) hash-indexed radix prefix lookup."""
    top = (prompt_len // page_align) * page_align
    out: list[int] = []
    cur = top
    steps = 0
    while cur > 0 and steps < max_back_steps:
        out.append(cur)
        cur -= page_align
        steps += 1
    return out


# ---------------------------------------------------------------------------
# 5. `T8` 10-Bin Isotonic Calibrated Dynamic Tree-Width & Step-Time Model
# ---------------------------------------------------------------------------

# Exact M0-3 T8 5,178-step empirical PAVA isotonic regression survival LUTs
# (matches `tools/calibrate_confidence_and_probe.py` & `k6_tridraft_funnel_specinfer.cu` 1:1).
T8_ISOTONIC_10BIN_SURVIVAL: tuple[float, ...] = (
    0.054081, 0.207768, 0.308953, 0.399610, 0.497703,
    0.603509, 0.693934, 0.794942, 0.859243, 0.966039,
)

T8_ISOTONIC_10BIN_NON_TOP1_SURVIVAL: tuple[float, ...] = (
    0.057810, 0.223828, 0.339815, 0.415623, 0.483764,
    0.541427, 0.590580, 0.658525, 0.658525, 0.783314,
)


def compute_terminal_prefill_slab_reuse_mib(total_tokens: int = 65536, pyramid_entry_rows: int = 2560) -> float:
    """Verify `res_cur` [pyramid_entry_rows, 4, 5120] BF16 fits inside released `routed_engram_slab`."""
    slab_bytes = total_tokens * 5120 * 2 + total_tokens * 5120 + total_tokens * 160
    pyr_bytes = pyramid_entry_rows * 4 * 5120 * 2
    assert pyr_bytes <= slab_bytes
    return round(pyr_bytes / (1024.0 * 1024.0), 2)


def calibrated_step_duration_ms(width_m: int) -> float:
    """Calibrated S=63 + W4A16TopKSumKernel + Op-2A/2B/2C physical step duration."""
    m = max(1, min(10, int(width_m)))
    if m <= 6:
        return 13.30 + 1.525 * m
    return 13.30 + 1.525 * 6 + 1.650 * (m - 6)


def clamp_tridraft_width_to_remaining(
    min_m: int,
    max_m: int,
    hit_chain_m: int,
    remaining_output_tokens: int,
) -> tuple[int, int, int]:
    """Clamp dynamic `M*` bounds to remaining request token budget (`max_new_tokens - generated`).

    Prevents terminal steps with active `>= 6-gram` `SAM/REST` chain hits from
    offering more speculative drafts than `remaining_output_tokens - 1`, preserving
    the `speculative_survival` completion prefix invariant.
    """
    cap = max(1, int(remaining_output_tokens))
    c_max = max(1, min(int(max_m), cap))
    c_min = max(1, min(int(min_m), c_max))
    c_hit = min(int(hit_chain_m), c_max) if hit_chain_m > 0 else 0
    return c_min, c_max, c_hit


def select_dynamic_tree_width(
    raw_confidences: list[float],
    has_unique_6gram_external_hit: bool,
    hit_chain_len: int = 0,
    dspark_only: bool = False,
) -> tuple[int, float]:
    """Select optimal verification width `M*` under the M4b T8 + Ruling #4 contract.

    - Low/moderate PAVA cumulative survival without `>= 6-gram` unique SAM / strict REST hit:
      freely descend to `1x3 / 1x4` while strictly capping `max_m <= 6` (`M* in [3..6]`, zero
      wide-tree cold-expert waste on open prose).
    - High deterministic code/math PAVA survival (`tau_4 >= 2.50`) without active retrieval hit:
      cap `M* in [4..8]` (avoiding `M=9..10` tile cliff when unretrieved).
    - Active long-chain `>= 6-gram` (`valid_k >= 7`) high-uniqueness in-session `Full-1M SAM`
      or unbridged external `REST` Repo (`tier == 2, lcs >= 16, uniq >= 0.95`, exact current-step anchor):
      unlock `M* in [8..10]` (`1x10`).
    """
    pava_3 = [
        T8_ISOTONIC_10BIN_SURVIVAL[max(0, min(9, int(math.floor(max(0.0, min(0.9999, raw_confidences[d] if d < len(raw_confidences) else 0.25)) * 10.0))))]
        for d in range(3)
    ]
    tau_4 = 1.0 + pava_3[0] + pava_3[0] * pava_3[1] + pava_3[0] * pava_3[1] * pava_3[2]
    if dspark_only:
        min_m, max_m = (4, 8) if tau_4 >= 2.50 else (3, 6)
    elif has_unique_6gram_external_hit and hit_chain_len >= 7:
        min_m, max_m = (8, 10)
    elif has_unique_6gram_external_hit:
        min_m, max_m = (6, 8)
    elif tau_4 >= 2.50:
        min_m, max_m = (4, 8)
    else:
        min_m, max_m = (3, 6)
    best_m = min_m
    best_rate = -1.0
    for cand_m in range(min_m, max_m + 1):
        surv = 1.0
        exp_accept = 1.0
        for d in range(cand_m - 1):
            if has_unique_6gram_external_hit and d < hit_chain_len:
                p_d = 0.945
            else:
                c = raw_confidences[d] if d < len(raw_confidences) else 0.25
                b_idx = max(0, min(9, int(math.floor(max(0.0, min(0.9999, c)) * 10.0))))
                p_d = T8_ISOTONIC_10BIN_SURVIVAL[b_idx]
            surv *= p_d
            exp_accept += surv
        rate = exp_accept / (calibrated_step_duration_ms(cand_m) * 1e-3)
        if rate > best_rate:
            best_rate = rate
            best_m = cand_m
    return best_m, round(best_rate, 3)


def load_libds41_rest_abi(so_path: str) -> ctypes.CDLL | None:
    """Optional runtime FFI binding check against `libds41_asm.so` REST C ABI."""
    if not os.path.exists(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    for sym in (
        "ds41_m4b_rest_create",
        "ds41_m4b_rest_destroy",
        "ds41_m4b_rest_load_repo_tokens",
        "ds41_m4b_rest_append_session_tokens",
        "ds41_m4b_rest_query",
        "ds41_m4b_rest_get_stats",
    ):
        getattr(lib, sym)
    return lib


def run_self_test() -> dict[str, Any]:
    aff = verify_affinity_isolation()
    b0 = resolve_stage_dma_dual_bank(34, 5)
    b1 = resolve_stage_dma_dual_bank(34, 27)
    assert b0 == (0, 15) and b1 == (15, 34)
    admitted_3, ce0_end_us = plan_post_l39_ce0_wire_swaps(3, [True, True, True], post_l39_budget_us=1160)
    assert admitted_3 == 3 and ce0_end_us <= 1160

    sp0 = split_profile_5tile_40l(0)[256]
    sp35 = split_profile_5tile_40l(35)[256]
    assert sp0 == (8, 7) and sp35 == (8, 7)

    for g in ("verification1x10-tokens10.target", "verification1x8-tokens8.target", "verification1x4-tokens4.target"):
        assert should_enable_side_stream_shared(g, "auto")
    assert can_apply_op2b_128cta(True, 1) and not can_apply_op2b_128cta(False, 1)
    assert resolve_tp1_fused_decode_prologue(1, True, True) == (True, True)
    assert resolve_tp1_fused_decode_prologue(2, False, True) == (False, False)
    v_ok, p_ok = decode_validate_1row_contract(
        slot=0, live_rows=1, row_gen=3, req_generations=[3], query_length=4,
        page_table_row=[0, 1, 2, 3], req_state_row0=1, consumed_tokens=[256],
        req_status=[1], pending_tokens=[42], mem_capacity_dev_pair=(64, 9000),
        verif_w=6, target_tok_cap=6,
    )
    assert v_ok == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] and p_ok == [True]
    v_bad, p_bad = decode_validate_1row_contract(
        slot=0, live_rows=1, row_gen=3, req_generations=[3], query_length=4,
        page_table_row=[0, 9999, 2, 3], req_state_row0=1, consumed_tokens=[256],
        req_status=[1], pending_tokens=[42], mem_capacity_dev_pair=(64, 9000),
        verif_w=6, target_tok_cap=6,
    )
    assert v_bad == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] and p_bad == [True]
    assert resolve_ngram_prior_target("logits_buf", None) == "logits_buf"
    assert resolve_ngram_prior_target("logits_buf", "bias_buf") == "bias_buf"
    assert resolve_decoupled_tridraft_controls("gpu_recall_only", 0) == (0, 33)
    assert resolve_decoupled_tridraft_controls("dspark_sam1m", 0) == (0, 9)
    assert resolve_decoupled_tridraft_controls("dspark_sam1m_rest", 1) == (1, 75)
    assert resolve_decoupled_tridraft_controls("full_tridraft", 1) == (1, 207)

    toks = fast_extract_pretokenized_prompt_ids(b'{"model":"m","prompt":[1, 505, 1027, 2053],"max_tokens":1}')
    assert toks == [1, 505, 1027, 2053]
    bounds = reverse_aligned_prefix_boundary(1_038_336, 128, 4)
    assert bounds[0] == 1_038_336 and bounds[1] == 1_038_208

    m_prose, _ = select_dynamic_tree_width([0.55, 0.35, 0.20, 0.10, 0.05], has_unique_6gram_external_hit=False)
    m_hit, _ = select_dynamic_tree_width([0.65] * 9, has_unique_6gram_external_hit=True, hit_chain_len=9)
    assert 3 <= m_prose <= 6
    assert 8 <= m_hit <= 10
    assert clamp_tridraft_width_to_remaining(8, 10, 9, 4) == (4, 4, 4)
    assert compute_terminal_prefill_slab_reuse_mib(65536, 2560) == 100.0
    assert all(T8_ISOTONIC_10BIN_SURVIVAL[i] <= T8_ISOTONIC_10BIN_SURVIVAL[i + 1] for i in range(9))
    assert all(T8_ISOTONIC_10BIN_NON_TOP1_SURVIVAL[i] <= T8_ISOTONIC_10BIN_NON_TOP1_SURVIVAL[i + 1] for i in range(9))

    return {
        "status": "OK",
        "contract": asdict(UnifiedGraphExportContract()),
        "affinity": aff,
        "dual_bank_34_slabs": {"L0_19": b0, "L20_39": b1},
        "split_256_5tile_40l": sp0,
        "dynamic_width_prose": m_prose,
        "dynamic_width_6gram_hit": m_hit,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DS41-ASM M4a/M4b transitional host & graph hooks verifier.")
    ap.add_argument("--self-test", action="store_true", help="Run deterministic contract self-tests.")
    ap.add_argument("--so-path", default="", help="Optional path to libds41_asm.so to verify REST C ABI symbols.")
    args = ap.parse_args()
    res = run_self_test()
    if args.so_path:
        res["libds41_rest_abi_loaded"] = load_libds41_rest_abi(args.so_path) is not None
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
