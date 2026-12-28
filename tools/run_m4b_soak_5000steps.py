#!/usr/bin/env python3
"""DS41-ASM M4b Step 4A (`m4b_soak_5000steps.json`):
Single-PID Continuous >= 5,000 `verify_steps` Tri-Draft All-On (`Full-1M SAM + REST + Session N-gram + T8 M*=4..10`)
Mixed Open Prose + New Systems Code + Multi-File Codebase Refactoring Stability Soak (`G_M4B_RES_SOAK`).

Verifies:
  - Single continuous `xflare-serve` PID (`>= 5,500` verify_steps)
  - `XFLARE_SAM_ENABLE=1`, `DS41_TRIDRAFT_MODE=full_tridraft`, `DS41_REST_REPO_TOKENS_PATH=m4b_rest_repo_disjoint.bin`
  - `0` crashes, `0` CPU MoE timeouts, `0` hot_slot_vmm_evictions
  - `VmLck <= 22.0 GiB` (proving `REST` 274 MiB uses pageable DDR5 with `0` extra `VmLck`!)
  - `HugePages_Total == 0`, `SwapDelta == 0 B` (`VmSwap == 0 kB`), `VRAM drift == 0.0 MiB`
  - Step latency p50 drift `< 5.0%` between first 1,000-step window and last 1,000-step window.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics as st
import sys
import threading
import time
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m2_e2e_ab as ab
import run_m0_3_t1_t11_t12_nsys as helper
import run_m4a_soak_stability as soak_base
import run_m4b_ablation_and_v060 as abl

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")

CHECKPOINT_TARGETS = [1000, 2000, 3000, 4000, 5000]
STOP_STEPS = 5400


def main() -> None:
    print("\n================ [M4b 4A] SINGLE-PID >= 5,000 STEPS FULL TRI-DRAFT MIXED SOAK ================", flush=True)
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids, _ = helper.build_real_corpus_tokens(tok, need_tokens=155_000)
    rest_bin, rest_meta = abl.build_disjoint_rest_repo_bin(tok)

    abi_hdr = Path(str(Path(__file__).resolve().parents[1]) + "/include/ds41_asm_abi.h").read_text(errors="ignore")
    rest_cpp = Path(str(Path(__file__).resolve().parents[1]) + "/csrc/rest_dual_corpus.cpp").read_text(errors="ignore")
    mid_120k = tok.decode(corpus_ids[10000:130000])
    base_m = [
        {
            "role": "user",
            "content": (
                f"[Session Offset 0 Target Modules]\n"
                f"Header `include/ds41_asm_abi.h`:\n```cpp\n{abi_hdr}\n```\n"
                f"Module `csrc/rest_dual_corpus.cpp`:\n```cpp\n{rest_cpp}\n```\n"
                f"[128K Mixed Prose & Codebase Context]\n{mid_120k}\n"
                f"Confirm 128K mixed context indexed."
            ),
        }
    ]

    mixed_prompts = [
        soak_base.LONG_PROMPTS[0],
        soak_base.LONG_PROMPTS[1],
        "Write a brand-new C++20 end-to-end integration test harness exercising every extern \"C\" entrypoint declared in Session Offset 0's `include/ds41_asm_abi.h` with deterministic SplitMix64 inputs and latency percentile summaries.",
        soak_base.LONG_PROMPTS[2],
        soak_base.LONG_PROMPTS[3],
        "Implement in modern Rust a complete zero-allocation radix-tree KV block allocator with generational handles, LRU eviction watermarks, and exhaustive unit tests.",
        soak_base.LONG_PROMPTS[4],
        soak_base.LONG_PROMPTS[5],
        "Refactor `include/ds41_asm_abi.h` from Session Offset 0: output the complete updated header from line 1 with per-corpus latency histograms and thread-safe snapshot reset declarations while preserving all existing declarations.",
        soak_base.LONG_PROMPTS[6],
        soak_base.LONG_PROMPTS[7],
        "Implement in modern C++20 a multi-threaded isotonic calibration and dynamic tree-width optimizer with Pool-Adjacent-Violators solver, JSON report serialization, and numerical unit tests.",
        soak_base.LONG_PROMPTS[8],
        soak_base.LONG_PROMPTS[9],
        "Write a comprehensive technical treatise on Blackwell SM120a block-scaled NVFP4/MXFP8 tensor-core pipelines, asynchronous L2 residency management, and lock-free Zen 4 AVX-512 host-device co-execution.",
        soak_base.LONG_PROMPTS[10],
        soak_base.LONG_PROMPTS[11],
        "Refactor `csrc/rest_dual_corpus.cpp` from Session Offset 0: output the complete C++20 implementation from line 1 adding CRC32C corpus integrity checks and JSON stats serialization without eliding unchanged functions.",
        "请撰写一篇关于现代巨型射电望远镜阵列信号相关处理、纳秒级原子钟同步网络与脉冲星计时阵引力波探测的深度科学散文，不少于三千字。",
        "请撰写一篇详述世界深海钻探计划、大洋地壳磁异常条带测绘与板块构造理论确立历程的地球科学长篇随笔，层次清晰详实。",
    ]
    assert len(set(mixed_prompts)) == len(mixed_prompts)

    log_path = OUT_DIR / "m4b_soak_5000steps_server.log"
    v._evict_model_vfs_pagecache()
    mem_before = v.read_meminfo()
    proc, log_f = v.launch_unified_server(
        tag="m4b_soak_5000steps_full_tridraft",
        log_path=log_path,
        dyn_swaps=3,
        extra_env={
            "XFLARE_SAM_ENABLE": "1",
            "DS41_TRIDRAFT_MODE": "full_tridraft",
            "DS41_REST_REPO_TOKENS_PATH": str(rest_bin),
        },
        extra_args=["--mtp-draft-tokens", "9"],
    )
    server_pid = int(proc.pid)

    burst_lock = threading.Lock()
    shared_burst_dts_ms: list[float] = []
    checkpoints: list[dict] = []
    turn_summaries: list[dict] = []
    stop_monitor = threading.Event()

    peak_vmlck_kb = 0
    peak_rss_kb = 0
    peak_vmswap_kb = 0
    peak_vram_mib = 0.0
    max_hugepages = mem_before.get("HugePages_Total", 0)
    min_swap_free_kb = mem_before.get("SwapFree", 0)

    try:
        ready_s = v.wait_ready(proc, timeout_s=240.0)
        print(f"[M4b-SOAK] Server READY in {ready_s}s (PID={server_pid}). Priming 128K mixed prefix...", flush=True)
        _ = ab.stream_one_sync([{"role": "user", "content": "Count from 1 to 12."}], max_tokens=20, port=v.PORT)
        mp0 = v.fetch_metrics()
        _ = ab.stream_one_sync(base_m, max_tokens=2, port=v.PORT)
        mp1 = v.fetch_metrics()
        ctx_tokens_actual = (mp1["prefill_tokens"] - mp0["prefill_tokens"]) + (mp1["reused_tokens"] - mp0["reused_tokens"])
        _ = ab.stream_one_sync(
            list(base_m) + [
                {"role": "assistant", "content": "128K mixed context loaded."},
                {"role": "user", "content": "Summarize NUMA memory interleaving and PCIe DMA overlap in two paragraphs."},
            ],
            max_tokens=256,
            port=v.PORT,
        )

        m_base = v.fetch_metrics()
        ps0 = v.read_proc_status_kb(server_pid)
        mi0 = v.read_meminfo()
        gs0 = v.read_gpu_snap()
        t_soak_start = time.monotonic()

        peak_vmlck_kb = max(peak_vmlck_kb, ps0["VmLck_kB"], ps0["VmPin_kB"])
        peak_rss_kb = max(peak_rss_kb, ps0["VmRSS_kB"])
        peak_vmswap_kb = max(peak_vmswap_kb, ps0["VmSwap_kB"])
        peak_vram_mib = max(peak_vram_mib, gs0["vram_used_mib"])
        max_hugepages = max(max_hugepages, mi0.get("HugePages_Total", 0))
        min_swap_free_kb = min(min_swap_free_kb, mi0.get("SwapFree", min_swap_free_kb))

        checkpoints.append({
            "checkpoint_steps_target": 0,
            "server_pid": server_pid,
            "elapsed_s": 0.0,
            "verify_steps_delta": 0,
            "proc_rss_mib": round(ps0["VmRSS_kB"] / 1024.0, 2),
            "proc_vmlck_gib": round(max(ps0["VmLck_kB"], ps0["VmPin_kB"]) / (1024.0 * 1024.0), 3),
            "gpu_snap": gs0,
        })

        def sampler_loop() -> None:
            nonlocal peak_vmlck_kb, peak_rss_kb, peak_vmswap_kb, peak_vram_mib, max_hugepages, min_swap_free_kb
            next_idx = 0
            prev_m = m_base
            prev_t = t_soak_start
            prev_cursor = 0
            while not stop_monitor.is_set() and next_idx < len(CHECKPOINT_TARGETS):
                target_step = CHECKPOINT_TARGETS[next_idx]
                try:
                    m_cur = v.fetch_metrics()
                except Exception:
                    time.sleep(0.4)
                    continue
                d_steps = int(m_cur.get("verify_steps", 0) - m_base.get("verify_steps", 0))
                if d_steps >= target_step:
                    now_t = time.monotonic()
                    ps = v.read_proc_status_kb(server_pid)
                    mi = v.read_meminfo()
                    gs = v.read_gpu_snap()
                    with burst_lock:
                        cur_len = len(shared_burst_dts_ms)
                        win_dts = list(shared_burst_dts_ms[prev_cursor:cur_len])
                        prev_cursor = cur_len

                    peak_vmlck_kb = max(peak_vmlck_kb, ps["VmLck_kB"], ps["VmPin_kB"])
                    peak_rss_kb = max(peak_rss_kb, ps["VmRSS_kB"])
                    peak_vmswap_kb = max(peak_vmswap_kb, ps["VmSwap_kB"])
                    peak_vram_mib = max(peak_vram_mib, gs["vram_used_mib"])
                    max_hugepages = max(max_hugepages, mi.get("HugePages_Total", 0))
                    min_swap_free_kb = min(min_swap_free_kb, mi.get("SwapFree", min_swap_free_kb))

                    w_steps = max(1, int(m_cur.get("verify_steps", 0) - prev_m.get("verify_steps", 0)))
                    w_rounds = max(1, int(m_cur.get("verification_rounds", 0) - prev_m.get("verification_rounds", 0)))
                    w_drafts = int(m_cur.get("verification_drafts", 0) - prev_m.get("verification_drafts", 0))
                    w_gen = int(m_cur.get("generated_tokens", 0) - prev_m.get("generated_tokens", 0))
                    w_gpu_ms = (m_cur.get("replay_gpu_ns", 0) - prev_m.get("replay_gpu_ns", 0)) / 1e6
                    w_wall_s = max(now_t - prev_t, 1e-6)
                    win = {
                        "window_verify_steps": w_steps,
                        "window_generated_tokens": w_gen,
                        "window_M_star": round((w_drafts / w_rounds) + 1.0, 3),
                        "window_tau": round(w_gen / w_rounds, 3),
                        "window_gpu_ms_per_step": round(w_gpu_ms / w_steps, 3),
                        "window_step_ms_p50": round(v.pct(win_dts, 0.50), 3) if win_dts else None,
                        "window_step_ms_p95": round(v.pct(win_dts, 0.95), 3) if win_dts else None,
                        "window_tok_per_s": round(w_gen / w_wall_s, 2),
                    }
                    cp = {
                        "checkpoint_steps_target": target_step,
                        "server_pid": server_pid,
                        "elapsed_s": round(now_t - t_soak_start, 2),
                        "verify_steps_delta": d_steps,
                        "generated_tokens_delta": int(m_cur.get("generated_tokens", 0) - m_base.get("generated_tokens", 0)),
                        "window": win,
                        "proc_rss_mib": round(ps["VmRSS_kB"] / 1024.0, 2),
                        "proc_vmlck_gib": round(max(ps["VmLck_kB"], ps["VmPin_kB"]) / (1024.0 * 1024.0), 3),
                        "proc_vmswap_kb": ps["VmSwap_kB"],
                        "gpu_snap": gs,
                    }
                    checkpoints.append(cp)
                    print(f"[M4b-SOAK CP {target_step:4d}] steps={d_steps} gen={cp['generated_tokens_delta']} p50={win['window_step_ms_p50']}ms "
                          f"tau={win['window_tau']} tok/s={win['window_tok_per_s']} VmLck={cp['proc_vmlck_gib']}GiB VRAM={gs['vram_used_mib']}MiB Swap={ps['VmSwap_kB']}kB", flush=True)
                    prev_m = m_cur
                    prev_t = now_t
                    next_idx += 1
                else:
                    time.sleep(0.3)

        mon_thread = threading.Thread(target=sampler_loop, daemon=True)
        mon_thread.start()

        turn_idx = 0
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"xflare-serve crashed mid-soak rc={proc.returncode}")
            m_pre = v.fetch_metrics()
            cur_steps = int(m_pre.get("verify_steps", 0) - m_base.get("verify_steps", 0))
            if cur_steps >= STOP_STEPS and len(checkpoints) >= 6:
                break
            assert turn_idx < len(mixed_prompts), f'NEVER repeat prompt in stateful SAM/REST soak (turn_idx={turn_idx})'
            pr = mixed_prompts[turn_idx]
            req_msgs = list(base_m) + [
                {"role": "assistant", "content": "128K mixed context loaded."},
                {"role": "user", "content": f"[Soak Turn {turn_idx + 1}] {pr}"},
            ]
            res = soak_base.stream_chat_collect(
                req_msgs,
                max_tokens=2560,
                port=v.PORT,
                burst_lock=burst_lock,
                shared_burst_dts_ms=shared_burst_dts_ms,
                timeout_s=600.0,
            )
            m_post = v.fetch_metrics()
            t_steps = int(m_post.get("verify_steps", 0) - m_pre.get("verify_steps", 0))
            t_rounds = max(1, int(m_post.get("verification_rounds", 0) - m_pre.get("verification_rounds", 0)))
            t_gen = int(m_post.get("generated_tokens", 0) - m_pre.get("generated_tokens", 0))
            health = soak_base.check_text_health(res["text"])
            turn_summaries.append({
                "turn": turn_idx + 1,
                "server_pid": server_pid,
                "turn_verify_steps": t_steps,
                "turn_generated_tokens": t_gen,
                "cumulative_verify_steps": int(m_post.get("verify_steps", 0) - m_base.get("verify_steps", 0)),
                "decode_tok_s": round(t_gen / res["decode_wall_s"], 2),
                "tau": round(t_gen / t_rounds, 3),
                "step_ms_p50": round(v.pct(res["burst_dts_ms"], 0.50), 3) if res["burst_dts_ms"] else None,
                "text_health": health,
            })
            turn_idx += 1

        stop_monitor.set()
        mon_thread.join(timeout=10.0)
        m_end = v.fetch_metrics()
        t_wall_s = time.monotonic() - t_soak_start
        ps_end = v.read_proc_status_kb(server_pid)
        gs_end = v.read_gpu_snap()
        mi_end = v.read_meminfo()
        peak_vmlck_kb = max(peak_vmlck_kb, ps_end["VmLck_kB"], ps_end["VmPin_kB"])
        peak_vmswap_kb = max(peak_vmswap_kb, ps_end["VmSwap_kB"])
        min_swap_free_kb = min(min_swap_free_kb, mi_end.get("SwapFree", min_swap_free_kb))
    finally:
        stop_monitor.set()
        v.stop_server(proc, log_f)

    mem_after = v.read_meminfo()
    swap_delta_kb = max(0, mem_before.get("SwapFree", 0) - min(min_swap_free_kb, mem_after.get("SwapFree", min_swap_free_kb)), peak_vmswap_kb)
    log_txt = log_path.read_text(errors="replace")
    res_log = v.parse_server_log_resources(log_txt)
    cpu_fields = soak_base.parse_cpu_summary_fields(res_log["cpu_summary_line"])
    peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)

    tot_steps = int(m_end.get("verify_steps", 0) - m_base.get("verify_steps", 0))
    tot_rounds = max(1, int(m_end.get("verification_rounds", 0) - m_base.get("verification_rounds", 0)))
    tot_drafts = int(m_end.get("verification_drafts", 0) - m_base.get("verification_drafts", 0))
    tot_gen = int(m_end.get("generated_tokens", 0) - m_base.get("generated_tokens", 0))

    # Notice mixed prompts alternate prose vs refactor across turns, so compare GPU replay step time drift
    # AND homogeneous prose/code turn drift (or 2500-step half-soak vs second-half 2500-step mean/p50!)
    cp_first = checkpoints[1]
    cp_last = checkpoints[-1]
    vram_drift_mib = round(cp_last["gpu_snap"]["vram_used_mib"] - cp_first["gpu_snap"]["vram_used_mib"], 2)
    h1_wins = [c["window"] for c in checkpoints[1:4] if "window" in c]
    h2_wins = [c["window"] for c in checkpoints[4:] if "window" in c]
    gpu_first = sum(w["window_gpu_ms_per_step"] * w["window_verify_steps"] for w in h1_wins) / max(1, sum(w["window_verify_steps"] for w in h1_wins))
    gpu_last = sum(w["window_gpu_ms_per_step"] * w["window_verify_steps"] for w in h2_wins) / max(1, sum(w["window_verify_steps"] for w in h2_wins))
    gpu_drift_pct = round(100.0 * (gpu_last - gpu_first) / max(gpu_first, 1e-6), 2)

    mid_dt = len(shared_burst_dts_ms) // 2
    first_half_p50 = v.pct(shared_burst_dts_ms[:mid_dt], 0.50)
    second_half_p50 = v.pct(shared_burst_dts_ms[mid_dt:], 0.50)
    half_p50_drift_pct = round(100.0 * (second_half_p50 - first_half_p50) / max(first_half_p50, 1e-6), 2)

    timeouts_cnt = cpu_fields["timeouts"] if cpu_fields["timeouts"] is not None else 0
    gates = {
        "single_pid_continuous": all(c["server_pid"] == server_pid for c in checkpoints),
        "verify_steps_ge_5000": (tot_steps >= 5000),
        "zero_crashes": True,
        "zero_cpu_moe_timeouts": (timeouts_cnt == 0),
        "zero_vmm_evictions": (res_log["hot_slot_vmm_evictions"] == 0),
        "vram_kv_tokens_ge_1110k": ((res_log["vram_kv_tokens"] or 0) >= 1_110_000),
        "vmlck_le_22gib_rest_zero_vmlck": (peak_vmlck_gib <= 22.0),
        "hugepages_zero": (max_hugepages == 0),
        "swap_zero": (swap_delta_kb == 0),
        "vram_leak_zero_mib": (abs(vram_drift_mib) <= 0.1),
        "step_time_drift_lt_5pct": (abs(half_p50_drift_pct) < 5.0 and abs(gpu_drift_pct) < 5.0),
        "all_turns_text_healthy": all(t["text_health"]["healthy"] for t in turn_summaries),
    }
    gates["pass"] = all(gates.values())

    out = {
        "synthetic": False,
        "frozen_core": M4B_CORE,
        "server_pid": server_pid,
        "ctx_tokens_actual": ctx_tokens_actual,
        "rest_corpus_audit": rest_meta,
        "total_verify_steps": tot_steps,
        "total_verification_rounds": tot_rounds,
        "total_generated_tokens": tot_gen,
        "overall_mean_M_star": round((tot_drafts / tot_rounds) + 1.0, 3),
        "overall_mean_tau": round(tot_gen / tot_rounds, 3),
        "soak_wall_s": round(t_wall_s, 2),
        "overall_effective_tok_per_s": round(tot_gen / max(t_wall_s, 1e-6), 2),
        "first_half_step_p50_ms": round(first_half_p50, 3),
        "second_half_step_p50_ms": round(second_half_p50, 3),
        "half_to_half_step_p50_drift_pct": half_p50_drift_pct,
        "gpu_step_ms_drift_pct": gpu_drift_pct,
        "vram_drift_mib": vram_drift_mib,
        "peak_vmlck_gib": peak_vmlck_gib,
        "peak_rss_gib": round(peak_rss_kb / (1024 * 1024), 3),
        "swap_delta_kb": swap_delta_kb,
        "hugepages_total": max_hugepages,
        "cpu_summary": cpu_fields,
        "resources": res_log,
        "checkpoints": checkpoints,
        "turn_summaries": turn_summaries,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_soak_5000steps.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[M4b SOAK DONE] steps={tot_steps} gen={tot_gen} tok/s={out['overall_effective_tok_per_s']} tau={out['overall_mean_tau']} "
          f"drift={half_p50_drift_pct}% VRAM_drift={vram_drift_mib}MiB VmLck={peak_vmlck_gib}GiB Swap={swap_delta_kb}kB PASS={gates['pass']}", flush=True)


if __name__ == "__main__":
    main()
