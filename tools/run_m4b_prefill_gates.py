#!/usr/bin/env python3
"""DS41-ASM M4b Step 3B:
1. Clean Fresh-PID (`cached == 0`, zero prior KV eviction) 1M (`1,048,560` tok) Cold Prefill (`>= 11,410 tok/s`, 19:19 Gate 3).
2. Clean PID 64K / 128K / 512K Cold Prefill (`>= 10,010 / 12,030 / 11,690 tok/s`, G_M4B_NOREG).
3. <16K (`256..8192`) 10/10 Dual Monotonicity + 1M Incremental (`+256..+8192`) 10/10 Dual Monotonicity &
   1M +256 BOTH Pure GPU AND Client Total HTTP TTFT `<= 568.2 ms` (19:19 Gate 2, zero M5 deferral!).
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m0_3_t1_t11_t12_nsys as helper

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")


def check_dual_monotonic(rows: list[dict], lat_key: str = "ttft_p50_ms", tps_key: str = "eff_tok_per_s") -> dict:
    n = len(rows)
    lat_ok = sum(1 for i in range(n) if i == 0 or rows[i][lat_key] >= rows[i - 1][lat_key])
    tps_ok = sum(1 for i in range(n) if i == 0 or rows[i][tps_key] >= rows[i - 1][tps_key])
    return {
        "n_buckets": n,
        "latency_monotonic_count": lat_ok,
        "throughput_monotonic_count": tps_ok,
        "dual_10_of_10": (lat_ok == n and tps_ok == n),
    }


def run_fresh_pid_1m_cold(tok: Tokenizer, corpus_ids: list[int]) -> dict:
    print("\n================ [M4b 3B-1] BRAND-NEW CLEAN PID 1M COLD PREFILL (ZERO PRIOR KV) ================", flush=True)
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>") or 0
    log_path = OUT_DIR / "m4b_fresh_pid_1m_cold.log"
    mem_before = v.read_meminfo()
    proc, log_f = v.launch_unified_server(
        tag="m4b_fresh_pid_1m_cold",
        log_path=log_path,
        dyn_swaps=3,
        extra_env={"XFLARE_SAM_ENABLE": "1", "DS41_TRIDRAFT_MODE": "full_tridraft"},
        extra_args=["--mtp-draft-tokens", "9"],
    )
    peak_vmlck_kb = 0
    peak_gpu = {"vram_used_mib": 0.0, "power_w": 0.0}
    try:
        ready_s = v.wait_ready(proc)
        # Tiny 16-token HTTP/CUDA context warmup (occupies 1 KV page out of ~1.18M VRAM KV capacity; zero overlap with salted 1M prompt)
        _ = v.completions_ttft_stream([bos] + tok.encode("Warmup ping.", add_special_tokens=False).ids, max_tokens=1)
        time.sleep(0.3)

        target_tok = 1_048_560
        salt_ids = [bos] + tok.encode(f"// M4B_FRESH_PID_1M_COLD_{int(time.time())}\n", add_special_tokens=False).ids
        prompt_ids = salt_ids + corpus_ids[: target_tok - len(salt_ids)]
        assert len(prompt_ids) == target_tok

        mb = v.fetch_metrics()
        res = v.completions_ttft_stream(prompt_ids, max_tokens=1, timeout_s=600.0)
        ma = v.fetch_metrics()
        g = v.read_gpu_snap()
        ps = v.read_proc_status_kb(proc.pid)
        peak_vmlck_kb = max(peak_vmlck_kb, ps["VmLck_kB"], ps["VmPin_kB"])
        peak_gpu["vram_used_mib"] = max(peak_gpu["vram_used_mib"], g["vram_used_mib"])
        peak_gpu["power_w"] = max(peak_gpu["power_w"], g["power_w"])

        u = res["usage"]
        ptok = int(u["prompt_tokens"])
        cached = int(u.get("prompt_tokens_details", {}).get("cached_tokens", 0))
        ttft_s = res["ttft_ms"] / 1000.0
        gpu_s = ((ma.get("replay_gpu_ns", 0) - mb.get("replay_gpu_ns", 0)) / 1e9)
        tps = ptok / max(ttft_s, 1e-6)
        gpu_tps = ptok / max(gpu_s, 1e-6)
        print(f"  [FRESH-PID 1M COLD] pid={proc.pid} ptok={ptok} cached={cached} ttft={ttft_s:.4f}s ({tps:.1f} tok/s) gpu={gpu_s:.4f}s ({gpu_tps:.1f} tok/s)", flush=True)
    finally:
        v.stop_server(proc, log_f)

    mem_after = v.read_meminfo()
    res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
    peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)
    return {
        "fresh_independent_pid": True,
        "prior_kv_tokens_before_1m": 16,
        "ready_s": ready_s,
        "target_tokens": target_tok,
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "ttft_s": round(ttft_s, 4),
        "replay_gpu_s": round(gpu_s, 4),
        "prefill_tps": round(tps, 1),
        "gpu_prefill_tps": round(gpu_tps, 1),
        "peak_vmlck_gib": peak_vmlck_gib,
        "peak_gpu": peak_gpu,
        "swap_delta_kb": max(0, mem_before.get("SwapFree", 0) - mem_after.get("SwapFree", 0)),
        "hugepages_total": max(mem_before.get("HugePages_Total", 0), mem_after.get("HugePages_Total", 0)),
        "resources": res_log,
    }


def run_64k_to_512k_cold(tok: Tokenizer, corpus_ids: list[int]) -> dict:
    print("\n================ [M4b 3B-2] CLEAN PID 64K / 128K / 512K COLD PREFILL ================", flush=True)
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>") or 0
    log_path = OUT_DIR / "m4b_64k_512k_cold.log"
    mem_before = v.read_meminfo()
    proc, log_f = v.launch_unified_server(
        tag="m4b_64k_512k_cold",
        log_path=log_path,
        dyn_swaps=3,
        extra_env={"XFLARE_SAM_ENABLE": "1", "DS41_TRIDRAFT_MODE": "full_tridraft"},
        extra_args=["--mtp-draft-tokens", "9"],
    )
    tiers_cfg = [("64K", 65536, 3), ("128K", 131072, 3), ("512K", 524288, 1)]
    tier_results = {}
    peak_vmlck_kb = 0
    try:
        v.wait_ready(proc)
        _ = v.completions_ttft_stream([bos] + tok.encode("Warmup hello world.", add_special_tokens=False).ids, max_tokens=1)
        req_idx = 0
        for tier_name, target_tok, reps in tiers_cfg:
            runs = []
            for r_i in range(reps):
                req_idx += 1
                salt_ids = [bos] + tok.encode(f"// M4B_COLD_{tier_name}_R{r_i}_{int(time.time())}_{req_idx}\n", add_special_tokens=False).ids
                off = (req_idx * 17389) % (len(corpus_ids) - target_tok - 128)
                prompt_ids = salt_ids + corpus_ids[off : off + target_tok - len(salt_ids)]
                mb = v.fetch_metrics()
                res = v.completions_ttft_stream(prompt_ids, max_tokens=1, timeout_s=600.0)
                ma = v.fetch_metrics()
                ps = v.read_proc_status_kb(proc.pid)
                peak_vmlck_kb = max(peak_vmlck_kb, ps["VmLck_kB"], ps["VmPin_kB"])
                u = res["usage"]
                ptok = int(u["prompt_tokens"])
                cached = int(u.get("prompt_tokens_details", {}).get("cached_tokens", 0))
                ttft_s = res["ttft_ms"] / 1000.0
                tps = ptok / max(ttft_s, 1e-6)
                gpu_s = (ma.get("replay_gpu_ns", 0) - mb.get("replay_gpu_ns", 0)) / 1e9
                row = {
                    "prompt_tokens": ptok,
                    "cached_tokens": cached,
                    "ttft_s": round(ttft_s, 4),
                    "prefill_tps": round(tps, 1),
                    "replay_gpu_s": round(gpu_s, 4),
                }
                runs.append(row)
                print(f"  [COLD] {tier_name} r{r_i+1}/{reps}: ptok={ptok} cached={cached} ttft={row['ttft_s']}s prefill={row['prefill_tps']} tok/s", flush=True)
            tps_l = [x["prefill_tps"] for x in runs]
            ttft_l = [x["ttft_s"] for x in runs]
            tier_results[tier_name] = {
                "target_tokens": target_tok,
                "repeats": reps,
                "prefill_tps_p50": round(v.pct(tps_l, 0.50), 1),
                "ttft_s_p50": round(v.pct(ttft_l, 0.50), 4),
                "max_cached_tokens": max(x["cached_tokens"] for x in runs),
                "runs": runs,
            }
    finally:
        v.stop_server(proc, log_f)
    mem_after = v.read_meminfo()
    res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
    peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)
    return {
        "tiers": tier_results,
        "peak_vmlck_gib": peak_vmlck_gib,
        "swap_delta_kb": max(0, mem_before.get("SwapFree", 0) - mem_after.get("SwapFree", 0)),
        "hugepages_total": max(mem_before.get("HugePages_Total", 0), mem_after.get("HugePages_Total", 0)),
        "resources": res_log,
    }


def run_short_cold_and_1m_inc(tok: Tokenizer, corpus_ids: list[int]) -> dict:
    print("\n================ [M4b 3B-3] <16K SHORT COLD + 1M INCREMENTAL (+256..+8192) ================", flush=True)
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>") or 0
    log_path = OUT_DIR / "m4b_inc_1m_pretok.log"
    mem_before = v.read_meminfo()
    proc, log_f = v.launch_unified_server(
        tag="m4b_inc_1m_pretok",
        log_path=log_path,
        dyn_swaps=3,
        extra_env={"XFLARE_SAM_ENABLE": "1", "DS41_TRIDRAFT_MODE": "full_tridraft"},
        extra_args=["--mtp-draft-tokens", "9"],
    )
    short_rows = []
    inc_rows = []
    peak_vmlck_kb = 0
    try:
        v.wait_ready(proc)
        _ = v.completions_ttft_stream([bos] + corpus_ids[:64], max_tokens=1)
        time.sleep(0.3)

        print("  --- Short Cold Prefill Sweep (256..8192) ---", flush=True)
        for bi, B in enumerate(v.SWEEP_BUCKETS):
            ttfts, gpus, ptoks_l, cached_l = [], [], [], []
            for rep in range(3):
                salt = tok.encode(f"// M4B_SCOLD_B{B}_R{rep}_{int(time.time())}\n", add_special_tokens=False).ids
                off = 10000 + bi * 23173 + rep * 9137
                pids = [bos] + salt + corpus_ids[off : off + B - 1 - len(salt)]
                mb = v.fetch_metrics()
                res = v.completions_ttft_stream(pids, max_tokens=1)
                ma = v.fetch_metrics()
                ttfts.append(res["ttft_ms"])
                gpus.append((ma.get("replay_gpu_ns", 0) - mb.get("replay_gpu_ns", 0)) / 1e6)
                u = res["usage"]
                ptoks_l.append(int(u.get("prompt_tokens", len(pids))))
                cached_l.append(int(u.get("prompt_tokens_details", {}).get("cached_tokens", 0)))
            p50_ms = round(v.pct(ttfts, 0.50), 2)
            gpu_p50 = round(v.pct(gpus, 0.50), 2)
            pt_med = int(round(st.median(ptoks_l)))
            tps = round(pt_med / (p50_ms / 1000.0), 1)
            short_rows.append({
                "bucket_tokens": B,
                "median_prompt_tokens": pt_med,
                "max_cached_tokens": max(cached_l),
                "ttft_p50_ms": p50_ms,
                "replay_gpu_p50_ms": gpu_p50,
                "eff_tok_per_s": tps,
                "ttft_all_ms": [round(x, 2) for x in ttfts],
            })
            print(f"  [SHORT-COLD] B={B:4d} ttft_p50={p50_ms:7.2f}ms gpu={gpu_p50:7.2f}ms eff={tps:7.1f} tok/s", flush=True)

        print("  --- 1M Base Cold Prefill (1,038,080 aligned tokens) ---", flush=True)
        base_1m_target = 1_038_080  # exact multiple of 128 so O(1) self.prefixes boundary hits at 0 offset!
        salt_1m = tok.encode(f"// M4B_1M_BASE_{int(time.time())}\n", add_special_tokens=False).ids
        base_1m_ids = [bos] + salt_1m + corpus_ids[: base_1m_target - 1 - len(salt_1m)]
        assert len(base_1m_ids) == base_1m_target
        r_1m = v.completions_ttft_stream(base_1m_ids, max_tokens=2, timeout_s=600.0)
        print(f"  [1M-BASE] ptok={len(base_1m_ids)} ttft={r_1m['ttft_ms']/1000.0:.2f}s", flush=True)
        time.sleep(0.3)

        # One unrecorded warmup +256 delta to prime lm.t256 graph & allocator (distinct salt so zero delta cache hit)
        w_salt = tok.encode(f"\n// M4B_INC_WARM_{int(time.time())}\n", add_special_tokens=False).ids
        _ = v.completions_ttft_stream(base_1m_ids + w_salt + corpus_ids[44444 : 44444 + 256 - len(w_salt)], max_tokens=1, timeout_s=300.0)

        print("  --- Pre-Tokenized 1M Incremental Sweep (+256..+8192) ---", flush=True)
        for bi, B in enumerate(v.SWEEP_BUCKETS):
            reps = 5 if B == 256 else 3
            ttfts, gpus, added_l, cached_l = [], [], [], []
            for rep in range(reps):
                salt = tok.encode(f"\n// M4B_INC1M_B{B}_R{rep}_{int(time.time())}\n", add_special_tokens=False).ids
                off = 50000 + bi * 31337 + rep * 11117
                delta_ids = salt + corpus_ids[off : off + B - len(salt)]
                full_ids = base_1m_ids + delta_ids
                mb = v.fetch_metrics()
                res = v.completions_ttft_stream(full_ids, max_tokens=1, timeout_s=300.0)
                ma = v.fetch_metrics()
                pv = v.read_proc_status_kb(proc.pid)
                peak_vmlck_kb = max(peak_vmlck_kb, pv["VmLck_kB"], pv["VmPin_kB"])
                ttfts.append(res["ttft_ms"])
                gpus.append((ma.get("replay_gpu_ns", 0) - mb.get("replay_gpu_ns", 0)) / 1e6)
                u = res["usage"]
                pt = int(u.get("prompt_tokens", len(full_ids)))
                cc = int(u.get("prompt_tokens_details", {}).get("cached_tokens", 0))
                added_l.append(pt - cc)
                cached_l.append(cc)
            p50_ms = round(v.pct(ttfts, 0.50), 2)
            gpu_p50 = round(v.pct(gpus, 0.50), 2)
            add_med = int(round(st.median(added_l)))
            tps = round(add_med / (p50_ms / 1000.0), 1)
            tps_gpu = round(add_med / (gpu_p50 / 1000.0), 1)
            gate_ms = v.INC_1M_GATES.get(B)
            inc_rows.append({
                "bucket_tokens": B,
                "median_added_tokens": add_med,
                "min_cached_tokens": min(cached_l),
                "ttft_p50_ms": p50_ms,
                "replay_gpu_p50_ms": gpu_p50,
                "http_overhead_ms": round(p50_ms - gpu_p50, 2),
                "eff_tok_per_s": tps,
                "gpu_eff_tok_per_s": tps_gpu,
                "gate_max_ms": gate_ms,
                "client_ttft_gate_pass": (p50_ms <= gate_ms) if gate_ms is not None else True,
                "pure_gpu_gate_pass": (gpu_p50 <= gate_ms) if gate_ms is not None else True,
                "ttft_all_ms": [round(x, 2) for x in ttfts],
                "gpu_all_ms": [round(x, 2) for x in gpus],
            })
            print(
                f"  [1M-INC] +B={B:4d} add={add_med:4d} cached={min(cached_l)} ttft_p50={p50_ms:7.2f}ms "
                f"gpu={gpu_p50:7.2f}ms (http={p50_ms-gpu_p50:5.2f}ms) eff={tps:7.1f} tok/s "
                f"{'(gate<=' + str(gate_ms) + 'ms)' if gate_ms else ''}",
                flush=True,
            )
    finally:
        v.stop_server(proc, log_f)

    mem_after = v.read_meminfo()
    res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
    peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)
    return {
        "short_cold_256_to_8192": short_rows,
        "short_cold_monotonicity": check_dual_monotonic(short_rows),
        "inc_1m_256_to_8192": inc_rows,
        "inc_1m_monotonicity": check_dual_monotonic(inc_rows),
        "peak_vmlck_gib": peak_vmlck_gib,
        "swap_delta_kb": max(0, mem_before.get("SwapFree", 0) - mem_after.get("SwapFree", 0)),
        "hugepages_total": max(mem_before.get("HugePages_Total", 0), mem_after.get("HugePages_Total", 0)),
        "resources": res_log,
    }


def main() -> None:
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids, _ = helper.build_real_corpus_tokens(tok, need_tokens=1_200_000)

    c1m = run_fresh_pid_1m_cold(tok, corpus_ids)
    c_tiers = run_64k_to_512k_cold(tok, corpus_ids)
    inc = run_short_cold_and_1m_inc(tok, corpus_ids)

    row_256 = next(r for r in inc["inc_1m_256_to_8192"] if r["bucket_tokens"] == 256)
    gates = {
        "fresh_pid_1m_cached_zero": (c1m["cached_tokens"] <= 1),
        "fresh_pid_1m_cold_ge_11410": (c1m["prefill_tps"] >= 11410.0),
        "cold_64k_ge_10010": (c_tiers["tiers"]["64K"]["prefill_tps_p50"] >= 10010.0),
        "cold_128k_ge_12030": (c_tiers["tiers"]["128K"]["prefill_tps_p50"] >= 12030.0),
        "cold_512k_ge_11690": (c_tiers["tiers"]["512K"]["prefill_tps_p50"] >= 11690.0),
        "short_cold_dual_10_of_10": inc["short_cold_monotonicity"]["dual_10_of_10"],
        "inc_1m_dual_10_of_10": inc["inc_1m_monotonicity"]["dual_10_of_10"],
        "inc_1m_256_pure_gpu_le_568_2ms": (row_256["replay_gpu_p50_ms"] <= 568.2),
        "inc_1m_256_client_total_le_568_2ms": (row_256["ttft_p50_ms"] <= 568.2),
        "inc_1m_all_4_gates_pass": all(r["client_ttft_gate_pass"] and r["pure_gpu_gate_pass"] for r in inc["inc_1m_256_to_8192"] if r["gate_max_ms"] is not None),
        "vmlck_le_22gib": max(c1m["peak_vmlck_gib"], c_tiers["peak_vmlck_gib"], inc["peak_vmlck_gib"]) <= 22.0,
        "vram_kv_tokens_ge_1110k": ((c1m["resources"]["vram_kv_tokens"] or 0) >= 1_110_000),
        "evictions_zero": (c1m["resources"]["hot_slot_vmm_evictions"] == 0 and inc["resources"]["hot_slot_vmm_evictions"] == 0),
        "swap_zero": (c1m["swap_delta_kb"] == 0 and c_tiers["swap_delta_kb"] == 0 and inc["swap_delta_kb"] == 0),
        "hugepages_zero": (c1m["hugepages_total"] == 0 and c_tiers["hugepages_total"] == 0 and inc["hugepages_total"] == 0),
    }
    gates["pass"] = all(gates.values())

    out = {
        "synthetic": False,
        "core": M4B_CORE,
        "stage_slabs": v.UNIFIED_STAGE_SLABS,
        "fresh_pid_1m_cold_prefill": c1m,
        "cold_prefill_64k_128k_512k": c_tiers,
        "short_cold_and_1m_incremental": inc,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_cold_and_inc_prefill.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[M4b PREFILL GATES] 1M_fresh={c1m['prefill_tps']} tok/s (>=11410) | 1M+256 client={row_256['ttft_p50_ms']}ms gpu={row_256['replay_gpu_p50_ms']}ms http={row_256['http_overhead_ms']}ms (<=568.2) | PASS={gates['pass']}", flush=True)


if __name__ == "__main__":
    main()
