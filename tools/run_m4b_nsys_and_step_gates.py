#!/usr/bin/env python3
"""DS41-ASM M4b Step 3A:
1. nsys Node-Level CUDA Graph Audit on frozen `m4b_unified_core` (`m4b_nsys_audit.json`):
   - DSAFusedIndexerKernel == 0, k2 single-CTA fused select > 0, legacy combine == 0
   - W4A16TopKSumKernel > 0 (production default deterministic reduction)
   - Op-2A > 0, 128-CTA Op-2B > 0, Op-2C > 0 (all 3 inter-step fusions live in graph!)
   - k6 Tri-Draft / Full-1M GPU SAM / Session N-gram kernels > 0
   - host_inter_graph_gap_p50_us <= 35.0 us
   - vram_kv_tokens >= 1,110,000, hot_slot_vmm_evictions == 0
2. M=4 @ 128K (<= 19.45 ms) & M=6 @ 128K (<= 23.29 ms) Hard Step Latency Gate (`m4b_m4_m6_step_gate.json`):
   - >= 1,600 verify_steps across 6 symmetric 128K open-prose segments, zero attribution deduction.
"""
from __future__ import annotations

import json
import os
import sqlite3
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m2_e2e_ab as ab
import run_m0_3_t1_t11_t12_nsys as helper

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")

NSYS = os.environ.get("NSYS_BIN", "nsys")
TMP_NSYS = Path(os.environ.get("DS41_TMP_NSYS", "/tmp/ds41_nsys"))


def run_nsys_audit(M: int = 4) -> dict:
    TMP_NSYS.mkdir(parents=True, exist_ok=True)
    rep_base = TMP_NSYS / f"m4b_unified_M{M}"
    if os.environ.get("KEEP_NSYS_SQLITE") != "1":
        for p in TMP_NSYS.glob(f"m4b_unified_M{M}.*"):
            p.unlink(missing_ok=True)

    nsys_prefix = [
        NSYS, "profile", "--trace=cuda", "--cuda-graph-trace=node",
        "--sample=none", "--cpuctxsw=none", "--force-overwrite=true",
        "--export=sqlite", "-o", str(rep_base),
    ]
    log_path = OUT_DIR / f"m4b_nsys_M{M}.log"
    proc, log_f = v.launch_unified_server(
        tag=f"m4b_nsys_M{M}",
        log_path=log_path,
        dyn_swaps=3,
        extra_env={
            "TMPDIR": str(TMP_NSYS),
            "XFLARE_SAM_ENABLE": "1",
            "DS41_TRIDRAFT_MODE": "full_tridraft",
            "M03_FORCE_EXACT_PACKED": f"1:{M}",
        },
        extra_args=["--mtp-draft-tokens", "9", "--mtp-token-budget", str(M), "--adaptive-alpha", "0.01"],
        nsys_prefix=nsys_prefix,
    )
    try:
        boot = v.wait_ready(proc, timeout_s=210.0)
        gpu_loaded = v.read_gpu_snap()
        print(f"[M4b-NSYS] READY in {boot}s (VRAM used={gpu_loaded['vram_used_mib']} MiB, free={gpu_loaded['vram_free_mib']} MiB), running 260-tok decode...", flush=True)
        _ = ab.stream_one_sync(
            [{"role": "user", "content": "Write a comprehensive systems guide on Blackwell SM120a PTX optimization, 8-NUMA DDR5 memory hierarchy, and lock-free ring buffers with C++20 code examples."}],
            max_tokens=260,
            port=v.PORT,
        )
        print("[M4b-NSYS] Decode done, sending SIGTERM to xflare-serve for sqlite export...", flush=True)
        subprocess.run(["pkill", "-TERM", "-x", "xflare-serve"], check=False)
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
        log_f.close()
        v.stop_server(proc, log_f)

    sq = Path(f"{rep_base}.sqlite")
    if not sq.exists():
        raise RuntimeError(f"sqlite missing: {sq}")
    con = sqlite3.connect(str(sq))
    cur = con.cursor()

    all_rows = cur.execute("""
        SELECT s.value, COUNT(*), SUM(k.end - k.start)/1e6, AVG(k.end - k.start)/1e3
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        GROUP BY s.value
        ORDER BY SUM(k.end - k.start) DESC
    """).fetchall()

    b12x_indexer_cnt = sum(c for n, c, _, _ in all_rows if "DSAFusedIndexerKernel" in n)
    k2_kernels = [
        {"name": n, "count": c, "total_ms": round(tm, 3), "avg_us": round(au, 2)}
        for n, c, tm, au in all_rows
        if "k_k2_paged" in n or "ds41_k2" in n
    ]
    k2_total_cnt = sum(x["count"] for x in k2_kernels)

    t_decode_start = cur.execute("""
        SELECT MIN(k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        WHERE s.value LIKE '%k3_combine_l2_prefetch%'
    """).fetchone()[0] or 0

    dec_rows = cur.execute("""
        SELECT s.value, COUNT(*), SUM(k.end - k.start)/1e6, AVG(k.end - k.start)/1e3
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        WHERE k.start >= ?
        GROUP BY s.value
        ORDER BY SUM(k.end - k.start) DESC
    """, (t_decode_start,)).fetchall()

    t_rows = cur.execute("""
        SELECT k.start, k.end, k.correlationId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        ORDER BY k.start ASC
    """).fetchall()
    con.close()

    disp_cnt = sum(c for n, c, _, _ in dec_rows if "hybrid_moe_dispatch_v5" in n)
    n_steps = max(1.0, disp_cnt / 40.0)
    dec_legacy_combine_cnt = sum(c for n, c, _, _ in dec_rows if "hybrid_moe_combine_kernel" in n)
    dec_k3_pregate_cnt = sum(c for n, c, _, _ in dec_rows if "k3_mhc_pregate" in n)
    dec_k3_router_cnt = sum(c for n, c, _, _ in dec_rows if "k3_router_gemv" in n or "k3_router_top6_fused" in n)
    dec_k3_shared_cnt = sum(c for n, c, _, _ in dec_rows if "k3_shared_w13_tc_swiglu" in n or "k3_shared_w2_tc" in n)
    dec_k3_combine_cnt = sum(c for n, c, _, _ in dec_rows if "k3_combine_l2_prefetch" in n)
    dec_topksum_cnt = sum(c for n, c, _, _ in dec_rows if "TopKSum" in n)
    dec_moe_tiny_cnt = sum(c for n, c, _, _ in dec_rows if "MoETinyDecode" in n)
    dec_draft_rtr_e128_cnt = sum(c for n, c, _, _ in dec_rows if "k3_router_e128" in n or "k3_router_top3_e128" in n or "k3_router_fused_top3_e128" in n)
    dec_k2_cnt = sum(c for n, c, _, _ in dec_rows if "k_k2_paged" in n)
    dec_op2a_cnt = sum(c for n, c, _, _ in dec_rows if "m4a_op2a_" in n)
    dec_op2b_cnt = sum(c for n, c, _, _ in dec_rows if "m4a_op2b_" in n)
    dec_op2c_cnt = sum(c for n, c, _, _ in dec_rows if "m4a_op2c_" in n)
    dec_k6_tridraft_cnt = sum(c for n, c, _, _ in dec_rows if "k6_tridraft" in n)
    dec_k6_sam_cnt = sum(c for n, c, _, _ in all_rows if "k6_gpu_sam" in n)
    dec_k6_ngram_cnt = sum(c for n, c, _, _ in dec_rows if "session_ngram_prior" in n)

    combs = [i for i, r in enumerate(t_rows) if "k3_combine_l2_prefetch_kernel" in r[3]]
    n_full = len(combs) // 40
    l0_to_l39, post_l39_gpu, host_gap, pre_l0_gpu, l39_to_next_l0 = [], [], [], [], []
    sample_boundary = []
    for s_i in range(max(2, n_full - 40), max(2, n_full - 1)):
        i0 = combs[s_i * 40]
        i39 = combs[s_i * 40 + 39]
        inext0 = combs[(s_i + 1) * 40]
        g_cur = t_rows[i39][2]
        g_nxt = t_rows[inext0][2]
        last_cur = i39
        for k_i in range(i39, inext0):
            if t_rows[k_i][2] == g_cur:
                last_cur = k_i
        first_nxt = last_cur + 1
        for k_i in range(last_cur + 1, inext0 + 1):
            if t_rows[k_i][2] == g_nxt:
                first_nxt = k_i
                break
        l0_to_l39.append((t_rows[i39][1] - t_rows[i0][0]) / 1e3)
        post_l39_gpu.append((t_rows[last_cur][1] - t_rows[i39][1]) / 1e3)
        host_gap.append((t_rows[first_nxt][0] - t_rows[last_cur][1]) / 1e3)
        pre_l0_gpu.append((t_rows[inext0][0] - t_rows[first_nxt][0]) / 1e3)
        l39_to_next_l0.append((t_rows[inext0][0] - t_rows[i39][1]) / 1e3)
        if s_i == n_full - 5:
            tb = t_rows[i39][1]
            for k_i in range(i39, inext0 + 1):
                sn, en, gid, nm = t_rows[k_i]
                gp = (sn - t_rows[k_i - 1][1]) / 1e3 if k_i > i39 else 0.0
                sample_boundary.append({
                    "rel_start_us": round((sn - tb) / 1e3, 1),
                    "dur_us": round((en - sn) / 1e3, 1),
                    "gap_us": round(gp, 1),
                    "gid": gid,
                    "name": nm[:72],
                })

    res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
    gap_p50 = round(st.median(host_gap), 1) if host_gap else 0.0

    top30 = [
        {
            "name": n,
            "count": c,
            "per_step_cnt": round(c / n_steps, 2),
            "avg_us": round(au, 2),
            "ms_per_step": round(tm / n_steps, 3),
        }
        for n, c, tm, au in dec_rows[:30]
    ]

    gates = {
        "b12x_DSAFusedIndexerKernel_zero": (b12x_indexer_cnt == 0),
        "ds41_k2_single_cta_fused_select_in_graph": (sum(c for n, c, _, _ in dec_rows if "fused_select_single_cta" in n) > 0),
        "steady_decode_legacy_combine_zero": (dec_legacy_combine_cnt == 0),
        "w4a16_topksum_production_default_active": (dec_topksum_cnt >= int(39.5 * n_steps)),
        "op2a_fused_in_graph": (dec_op2a_cnt > 0),
        "op2b_128cta_fused_in_graph": (dec_op2b_cnt > 0),
        "op2c_fused_in_graph": (dec_op2c_cnt > 0),
        "k6_tridraft_and_full1m_sam_in_graph": (dec_k6_tridraft_cnt > 0 and dec_k6_sam_cnt > 0 and dec_k6_ngram_cnt > 0),
        "host_inter_graph_gap_le_35us": (gap_p50 <= 35.0),
        "vram_kv_tokens_ge_1110k": ((res_log.get("vram_kv_tokens") or 0) >= 1_110_000),
        "hot_slot_vmm_evictions_zero": (res_log.get("hot_slot_vmm_evictions") == 0),
    }
    gates["pass"] = all(gates.values())

    out = {
        "synthetic": False,
        "core": M4B_CORE,
        "M": M,
        "steady_decode_steps": round(n_steps, 2),
        "full_run_b12x_DSAFusedIndexerKernel_count": b12x_indexer_cnt,
        "steady_decode_w4a16_topksum_count": dec_topksum_cnt,
        "steady_decode_moe_tiny_decode_count": dec_moe_tiny_cnt,
        "steady_decode_dspark_k3_router_e128_count": dec_draft_rtr_e128_cnt,
        "steady_decode_op2a_count": dec_op2a_cnt,
        "steady_decode_op2b_128cta_count": dec_op2b_cnt,
        "steady_decode_op2c_count": dec_op2c_cnt,
        "steady_decode_k6_tridraft_propose_count": dec_k6_tridraft_cnt,
        "full_run_k6_gpu_sam_ingest_count": dec_k6_sam_cnt,
        "steady_decode_k6_session_ngram_prior_count": dec_k6_ngram_cnt,
        "inter_step_timeline_us": {
            "n_measured_transitions": len(host_gap),
            "l0_to_l39_p50_us": round(st.median(l0_to_l39), 1) if l0_to_l39 else 0.0,
            "post_l39_in_graph_p50_us": round(st.median(post_l39_gpu), 1) if post_l39_gpu else 0.0,
            "host_inter_graph_gap_p50_us": gap_p50,
            "host_inter_graph_gap_mean_us": round(st.mean(host_gap), 1) if host_gap else 0.0,
            "next_graph_start_to_l0_p50_us": round(st.median(pre_l0_gpu), 1) if pre_l0_gpu else 0.0,
            "l39_end_to_next_l0_start_p50_us": round(st.median(l39_to_next_l0), 1) if l39_to_next_l0 else 0.0,
            "sample_boundary": sample_boundary,
        },
        "nvidia_smi_loaded_snap": gpu_loaded,
        "server_log_resources": res_log,
        "top_30_steady_decode_kernels": top30,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_nsys_audit.json"
    out_p.write_text(json.dumps(out, indent=2))
    if os.environ.get("DEBUG_NSYS_GAP") == "1":
        con_dbg = sqlite3.connect(str(sq))
        c_dbg = con_dbg.cursor()
        tbls = [r[0] for r in c_dbg.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        print("[GAP-DBG] tables:", tbls, flush=True)
        s_i = max(2, n_full - 5)
        i39 = combs[s_i * 40 + 39]
        inext0 = combs[(s_i + 1) * 40]
        g_cur, g_nxt = t_rows[i39][2], t_rows[inext0][2]
        last_cur = max(k for k in range(i39, inext0) if t_rows[k][2] == g_cur)
        first_nxt = min(k for k in range(last_cur + 1, inext0 + 1) if t_rows[k][2] == g_nxt)
        t0, t1 = t_rows[last_cur][1], t_rows[first_nxt][0]
        print(f"[GAP-DBG] last_cur={t_rows[last_cur][3]} -> first_nxt={t_rows[first_nxt][3]} gap={(t1-t0)/1e3:.1f}us", flush=True)
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tbls:
            for r in c_dbg.execute("SELECT start, end, copyKind, bytes, streamId, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end >= ? AND start <= ? ORDER BY start", (t0 - 1400000, t1 + 100000)).fetchall():
                print(f"  [MEMCPY] [{(r[0]-t0)/1e3:+.1f}..{(r[1]-t0)/1e3:+.1f}us] dur={(r[1]-r[0])/1e3:.1f}us kind={r[2]} B={r[3]} stream={r[4]} corr={r[5]}", flush=True)
        for dt in ["CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"]:
            if dt in tbls:
                for r in c_dbg.execute(f"SELECT d.start, d.end, s.value, d.correlationId, d.globalTid FROM {dt} d JOIN StringIds s ON d.nameId = s.id WHERE d.end >= ? AND d.start <= ? ORDER BY d.start", (t0 - 200000, t1 + 50000)).fetchall():
                    print(f"  [{dt[-6:]}] [{(r[0]-t0)/1e3:+.1f}..{(r[1]-t0)/1e3:+.1f}us] dur={(r[1]-r[0])/1e3:.1f}us tid={r[4]&0xffff} corr={r[3]} {r[2]}", flush=True)
        con_dbg.close()
    for p in TMP_NSYS.glob(f"m4b_unified_M{M}.*"):
        p.unlink(missing_ok=True)
    print(f"[M4b-NSYS RESULT] Op2A={dec_op2a_cnt} Op2B={dec_op2b_cnt} Op2C={dec_op2c_cnt} k6={dec_k6_tridraft_cnt}/{dec_k6_sam_cnt}/{dec_k6_ngram_cnt} TopKSum={dec_topksum_cnt} gap={gap_p50}us l39_to_l0={out['inter_step_timeline_us']['l39_end_to_next_l0_start_p50_us']}us kv={res_log.get('vram_kv_tokens')} PASS={gates['pass']}", flush=True)
    return out


def run_m4_m6_step_gates() -> dict:
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids, _ = helper.build_real_corpus_tokens(tok, need_tokens=140_000)
    base_m = ab.build_nested_prefix_messages(tok, corpus_ids, ["128K"])["128K"]

    warmup_prompt = "请用流畅的中文撰写一篇关于深海热液喷口生态系统演化的科普长文，详述化能合成细菌、管状蠕虫、热液虾与地质板块运动之间的共生关系。"
    prompts = [
        "继续以散文笔调描写现代海洋科考船在马里亚纳海沟执行深潜任务的昼夜见闻，刻画科研人员在极端海况下的细致观察与思考，展开六个自然段。",
        "写一篇详尽的历史随笔，探讨丝绸之路沿线绿洲城邦在唐宋时期的贸易网络、水利灌溉工程、手工业传播与多元文化交融，层次清晰详实。",
        "请深入剖析人工智能大语言模型在长文本推理、科学文献综述与跨学科知识迁移中的认知局限与工程突破方向，行文流畅详实。",
        "以纪实散文风格叙述青藏高原冰川水文观测站四季轮转的自然景象、冻土生态演变与高原科考队员的日常观测细节。",
        "撰写一篇关于文艺复兴时期佛罗伦萨建筑工程、透视法数学原理、手工工坊制度与城市公共空间美学的深度人文随笔。",
        "系统阐述现代深空探测任务中行星际轨道转移、自主导航控制、深空测控通信链路与科学载荷协同工作的工程脉络。",
    ]

    def run_fixed_m(M: int, min_verify_steps: int = 1600) -> dict:
        log_path = OUT_DIR / f"m4b_decode_128k_M{M}.log"
        mem_before = v.read_meminfo()
        proc, log_f = v.launch_unified_server(
            tag=f"m4b_decode_128k_M{M}",
            log_path=log_path,
            dyn_swaps=3,
            extra_env={
                "XFLARE_SAM_ENABLE": "0",
                "DS41_TRIDRAFT_MODE": "dspark_only",
                "M03_FORCE_EXACT_PACKED": f"1:{M}",
            },
            extra_args=["--mtp-draft-tokens", "9", "--mtp-token-budget", str(M), "--adaptive-alpha", "0.01"],
        )
        max_tok = 768 if M == 4 else 960
        rounds = []
        all_dts: list[float] = []
        total_vsteps = 0
        total_vrounds = 0
        total_gen = 0
        total_gpu_ms = 0.0
        peak_vmlck_kb = 0
        ctx_actual = 0
        gpu_loaded_snap = {}
        try:
            v.wait_ready(proc)
            gpu_loaded_snap = v.read_gpu_snap()
            _ = ab.stream_one_sync([{"role": "user", "content": "Count from 1 to 15."}], max_tokens=24, port=v.PORT)
            mp0 = v.fetch_metrics()
            _ = ab.stream_one_sync(base_m, max_tokens=1, port=v.PORT)
            mp1 = v.fetch_metrics()
            ctx_actual = (mp1["prefill_tokens"] - mp0["prefill_tokens"]) + (mp1["reused_tokens"] - mp0["reused_tokens"])
            warm_msgs = list(base_m) + [
                {"role": "assistant", "content": "上下文已就绪，请给出任务。"},
                {"role": "user", "content": warmup_prompt},
            ]
            _ = ab.stream_one_sync(warm_msgs, max_tokens=512, port=v.PORT)
            seg_idx = 0
            while seg_idx < len(prompts) or total_vsteps < min_verify_steps:
                pr = prompts[seg_idx % len(prompts)]
                req_msgs = list(base_m) + [
                    {"role": "assistant", "content": "上下文已就绪，请给出任务。"},
                    {"role": "user", "content": pr},
                ]
                mb = v.fetch_metrics()
                box = ab.stream_one_sync(req_msgs, max_tokens=max_tok, port=v.PORT)
                ma = v.fetch_metrics()
                pv = v.read_proc_status_kb(proc.pid)
                peak_vmlck_kb = max(peak_vmlck_kb, pv["VmLck_kB"], pv["VmPin_kB"])
                gpu_s = v.read_gpu_snap()
                d_vsteps = ma.get("verify_steps", 0) - mb.get("verify_steps", 0)
                d_vrounds = ma.get("verification_rounds", 0) - mb.get("verification_rounds", 0)
                d_vdrafts = ma.get("verification_drafts", 0) - mb.get("verification_drafts", 0)
                d_gen = ma.get("generated_tokens", 0) - mb.get("generated_tokens", 0)
                d_gpu_ms = (ma.get("replay_gpu_ns", 0) - mb.get("replay_gpu_ns", 0)) / 1e6
                bt = box["burst_times"]
                dts = [(bt[i] - bt[i - 1]) * 1000.0 for i in range(2, max(2, len(bt) - 1))]
                all_dts.extend(dts)
                total_vsteps += d_vsteps
                total_vrounds += d_vrounds
                total_gen += d_gen
                total_gpu_ms += d_gpu_ms
                actual_M = ((d_vdrafts / d_vrounds) + 1.0) if d_vrounds > 0 else 1.0
                tau = (d_gen / d_vrounds) if d_vrounds > 0 else 1.0
                dec_s = max(box["t_end"] - box["t_first"], 1e-6)
                rd = {
                    "segment": seg_idx + 1,
                    "prompt_id": (seg_idx % len(prompts)) + 1,
                    "ctx_tokens_actual": ctx_actual,
                    "n_verify_steps": d_vsteps,
                    "n_verify_rounds": d_vrounds,
                    "n_burst_intervals": len(dts),
                    "generated_tokens": d_gen,
                    "actual_M": round(actual_M, 3),
                    "tau": round(tau, 3),
                    "step_ms_p50": round(v.pct(dts, 0.50), 3),
                    "step_ms_p95": round(v.pct(dts, 0.95), 3),
                    "step_ms_p99": round(v.pct(dts, 0.99), 3),
                    "step_ms_mean": round(st.mean(dts), 3) if dts else 0.0,
                    "replay_gpu_ms_per_step": round(d_gpu_ms / max(d_vsteps, 1), 3),
                    "decode_tok_s": round(d_gen / dec_s, 2),
                    "gpu_snap": gpu_s,
                }
                rounds.append(rd)
                seg_idx += 1
                print(
                    f"  [M={M} steady seg{seg_idx} cum_steps={total_vsteps}] M={rd['actual_M']:.2f} "
                    f"p50={rd['step_ms_p50']:.3f}ms p95={rd['step_ms_p95']:.3f}ms "
                    f"gpu={rd['replay_gpu_ms_per_step']:.3f}ms tau={rd['tau']:.2f} tok/s={rd['decode_tok_s']}",
                    flush=True,
                )
        finally:
            v.stop_server(proc, log_f)

        mem_after = v.read_meminfo()
        res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
        pooled_p50 = round(v.pct(all_dts, 0.50), 3)
        pooled_p95 = round(v.pct(all_dts, 0.95), 3)
        pooled_p99 = round(v.pct(all_dts, 0.99), 3)
        pooled_mean = round(st.mean(all_dts), 3) if all_dts else 0.0
        seg_med_p50 = round(st.median([x["step_ms_p50"] for x in rounds]), 3)
        peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)
        return {
            "target_M": M,
            "total_verify_steps": total_vsteps,
            "total_verify_rounds": total_vrounds,
            "total_burst_intervals": len(all_dts),
            "total_generated_tokens": total_gen,
            "overall_tau": round(total_gen / max(total_vrounds, 1), 3),
            "overall_replay_gpu_ms_per_step": round(total_gpu_ms / max(total_vsteps, 1), 3),
            "pooled_step_ms_p50": pooled_p50,
            "pooled_step_ms_p95": pooled_p95,
            "pooled_step_ms_p99": pooled_p99,
            "pooled_step_ms_mean": pooled_mean,
            "segment_median_step_ms_p50": seg_med_p50,
            "rounds": rounds,
            "gpu_loaded_snap": gpu_loaded_snap,
            "resources": res_log,
            "peak_vmlck_gib": peak_vmlck_gib,
            "swap_delta_kb": max(0, mem_before.get("SwapFree", 0) - mem_after.get("SwapFree", 0)),
            "hugepages_total": mem_after.get("HugePages_Total", 0),
        }

    m4 = run_fixed_m(4)
    m6 = run_fixed_m(6)
    gates = {
        "m4_128k_verify_steps_ge_1500": m4["total_verify_steps"] >= 1500,
        "m4_128k_pooled_p50_le_19_45ms": m4["pooled_step_ms_p50"] <= 19.45,
        "m4_128k_segment_median_p50_le_19_45ms": m4["segment_median_step_ms_p50"] <= 19.45,
        "m6_128k_verify_steps_ge_1500": m6["total_verify_steps"] >= 1500,
        "m6_128k_pooled_p50_le_23_29ms": m6["pooled_step_ms_p50"] <= 23.29,
        "m6_128k_segment_median_p50_le_23_29ms": m6["segment_median_step_ms_p50"] <= 23.29,
        "vmlck_le_22gib": max(m4["peak_vmlck_gib"], m6["peak_vmlck_gib"]) <= 22.0,
        "evictions_zero": (m4["resources"]["hot_slot_vmm_evictions"] == 0 and m6["resources"]["hot_slot_vmm_evictions"] == 0),
        "vram_kv_tokens_ge_1110k": ((m4["resources"]["vram_kv_tokens"] or 0) >= 1_110_000 and (m6["resources"]["vram_kv_tokens"] or 0) >= 1_110_000),
        "swap_zero": (m4["swap_delta_kb"] == 0 and m6["swap_delta_kb"] == 0),
        "hugepages_zero": (m4["hugepages_total"] == 0 and m6["hugepages_total"] == 0),
    }
    gates["pass"] = all(gates.values())
    out = {
        "synthetic": False,
        "core": M4B_CORE,
        "mode": "dspark_only + W4A16TopKSumKernel default + Op-2A/2B/2C in-graph",
        "m4_128k": m4,
        "m6_128k": m6,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_m4_m6_step_gate.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[M4b STEP GATE] M=4 pooled={m4['pooled_step_ms_p50']}ms seg_med={m4['segment_median_step_ms_p50']}ms (<=19.45) | "
          f"M=6 pooled={m6['pooled_step_ms_p50']}ms seg_med={m6['segment_median_step_ms_p50']}ms (<=23.29) | PASS={gates['pass']}", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "nsys"):
        run_nsys_audit(4)
    if mode in ("all", "steps"):
        run_m4_m6_step_gates()
