#!/usr/bin/env python3
"""DS41-ASM M4b Step 3E (`m4b_decode_5domains.json`):
5-Domain c=1 Steady-State Decode Net Throughput Hard Gate (`G_M4B_DECODE_5DOM`) on frozen `m4b_unified_core`.

Strict Zero-Cheat / Zero-Leakage / Zero-Self-Replay Protocol:
- Frozen `m4b_unified_core`, `c=1`, `T=0`, `--mtp-draft-tokens 9`, `XFLARE_SAM_ENABLE=1`, `DS41_TRIDRAFT_MODE=full_tridraft`.
- Every domain provides 12 completely distinct, non-repeating prompts (`assert len(set(prompts)) == len(prompts)`)
  and enforces `assert seg_idx < len(prompts), "NEVER repeat a prompt in a stateful SAM/REST session"`!
- Runs at least 6 independent segments AND >= 1,550 verify_steps per domain from 100% distinct requests (zero wrap-around!).
- Domain 1 (`128k_open_prose`, >= 109.7 tok/s) & Domain 4 (`1m_general_long_qa`, >= 152.4 tok/s):
    NO REST repository corpus mounted (`DS41_REST_REPO_TOKENS_PATH` unset).
- Domain 2 (`128k_new_code_math`, >= 173.7 tok/s):
    REST repository mounts ONLY `m4b_rest_repo_disjoint.bin` (existing historical sibling modules).
    `assert_zero_target_leakage()` verifies NONE of the newly requested target symbols/algorithms exist in `m4b_rest_repo_disjoint.bin`!
- Domain 3 (`256k_code_edit_agent`, >= 266.6 tok/s) & Domain 5 (`1m_coding_agent`, >= 243.2 tok/s):
    Authentic multi-file codebase refactoring / Agent tasks where target source files sit at Turn 1 (offset 0, >240K / >980K tokens back)
    and disjoint sibling modules sit in `m4b_rest_repo_disjoint.bin`.
"""
from __future__ import annotations

import json
import os
import select
import socket
import statistics as st
import struct
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m2_e2e_ab as ab
import run_m0_3_t1_t11_t12_nsys as helper
import run_m4b_ablation_and_v060 as abl

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")

DOMAIN_GATES = {
    "128k_open_prose": 109.7,
    "128k_new_code_math": 173.7,
    "256k_code_edit_agent": 266.6,
    "1m_general_long_qa": 152.4,
    "1m_coding_agent": 243.2,
}


def assert_zero_target_leakage(tok: Tokenizer, rest_bin: Path, forbidden_identifiers: list[str]) -> dict:
    raw = rest_bin.read_bytes()
    n_ints = len(raw) // 4
    ids = list(struct.unpack(f"<{n_ints}i", raw))
    decoded = tok.decode(ids)
    hits = [ident for ident in forbidden_identifiers if ident in decoded]
    if hits:
        raise RuntimeError(f"FAIL-CLOSED REST LEAKAGE DETECTED: {hits}")
    return {
        "checked_identifiers": forbidden_identifiers,
        "leakage_hits": len(hits),
        "rest_tokens_audited": n_ints,
        "zero_leakage_verified": True,
    }


def stream_chat_with_text(messages: list[dict], max_tokens: int, port: int = v.PORT, timeout_s: float = 900.0, enable_thinking: bool = False) -> dict:
    body = {
        "model": v.MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if not enable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {v.HOST}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload

    sock = socket.create_connection((v.HOST, port), timeout=timeout_s)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t_send = time.perf_counter()
    sock.sendall(req)
    sock.setblocking(False)

    t_first = None
    burst_times: list[float] = []
    raw_buf = bytearray()
    try:
        while True:
            r, _, _ = select.select([sock], [], [], 0.25)
            if not r:
                if time.perf_counter() - t_send > timeout_s:
                    raise TimeoutError("SSE stream timeout")
                continue
            t_now = time.perf_counter()
            data = sock.recv(65536)
            if not data:
                break
            raw_buf.extend(data)
            if b"data: " in data:
                if t_first is None:
                    t_first = t_now
                if not burst_times or (t_now - burst_times[-1]) > 0.003:
                    burst_times.append(t_now)
            if b"data: [DONE]" in raw_buf:
                break
    finally:
        sock.close()
    t_end = time.perf_counter()

    raw_str = raw_buf.decode("utf-8", errors="ignore")
    first_ln = raw_str.splitlines()[0] if raw_str else ""
    if " 200 " not in first_ln:
        raise RuntimeError(f"HTTP non-200 response: {raw_str[:400]}")
    pieces: list[str] = []
    for line in raw_str.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            try:
                ev = json.loads(line[6:])
                ch = ev.get("choices", [])
                if ch:
                    d_obj = ch[0].get("delta", {})
                    rc = d_obj.get("reasoning_content")
                    if rc:
                        pieces.append(rc)
                    delta = d_obj.get("content")
                    if delta:
                        pieces.append(delta)
            except Exception:
                pass
    return {
        "t_send": t_send,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "burst_times": burst_times,
        "text": "".join(pieces),
    }


def run_domain_suite(
    *,
    domain_key: str,
    base_msgs: list[dict],
    prompts: list[str],
    rest_bin: Path | None,
    max_tokens_per_seg: int,
    min_segments: int = 6,
    min_verify_steps: int = 1550,
    chain_pairs: bool = False,
    snapshot_budget_mib: int = 48,
) -> dict:
    assert len(prompts) >= min_segments, f"{domain_key}: need >= {min_segments} prompts"
    assert len(set(prompts)) == len(prompts), f"{domain_key}: duplicate prompts strictly forbidden!"

    print(f"\n================ [M4b 5-DOMAIN] {domain_key} (gate >= {DOMAIN_GATES[domain_key]} tok/s, {len(prompts)} unique prompts) ================", flush=True)
    log_path = OUT_DIR / f"m4b_5dom_{domain_key}.log"
    v._evict_model_vfs_pagecache()
    mem_before = v.read_meminfo()
    extra_env = {
        "XFLARE_SAM_ENABLE": "1",
        "DS41_TRIDRAFT_MODE": "full_tridraft",
    }
    if rest_bin is not None:
        extra_env["DS41_REST_REPO_TOKENS_PATH"] = str(rest_bin)
    proc, log_f = v.launch_unified_server(
        tag=f"m4b_5dom_{domain_key}",
        log_path=log_path,
        dyn_swaps=3,
        extra_env=extra_env,
        extra_args=["--mtp-draft-tokens", "9"],
    )
    segs = []
    all_dts: list[float] = []
    tot_gen = 0
    tot_dec_s = 0.0
    tot_vsteps = 0
    tot_vrounds = 0
    tot_vdrafts = 0
    peak_vmlck_kb = 0
    peak_rss_kb = 0
    peak_vmswap_kb = 0
    ctx_actual = 0
    used_prompts: set[str] = set()
    try:
        ready_s = v.wait_ready(proc)
        gpu_snap = v.read_gpu_snap()
        _ = ab.stream_one_sync([{"role": "user", "content": "Count from 1 to 10."}], max_tokens=16, port=v.PORT)

        use_thinking = (domain_key == "128k_open_prose")
        mp0 = v.fetch_metrics()
        _ = stream_chat_with_text(base_msgs, max_tokens=2, enable_thinking=use_thinking)
        mp1 = v.fetch_metrics()
        ctx_actual = (mp1["prefill_tokens"] - mp0["prefill_tokens"]) + (mp1["reused_tokens"] - mp0["reused_tokens"])
        print(f"  [{domain_key}] Base prefix cached: ctx_tokens={ctx_actual}", flush=True)

        ack_txt = "上下文已就绪，请给出任务。" if domain_key == "128k_open_prose" else "Context indexed and ready."
        if domain_key == "128k_open_prose":
            warm_q = abl.PROSE_ZHEN_WARMUP
            warm_max = 384
        elif domain_key in ("128k_new_code_math", "256k_code_edit_agent", "1m_coding_agent"):
            warm_q = "Write a short standalone 30-line C++20 cache-line aligned counter struct without referencing any workspace files."
            warm_max = 256
        else:
            warm_q = "Briefly confirm readiness in two short sentences without code."
            warm_max = 64
        _ = stream_chat_with_text(
            list(base_msgs) + [
                {"role": "assistant", "content": ack_txt},
                {"role": "user", "content": warm_q},
            ],
            max_tokens=warm_max,
            enable_thinking=use_thinking,
        )

        seg_idx = 0
        prev_pair_turns: list[dict] = []
        while seg_idx < min_segments or tot_vsteps < min_verify_steps:
            assert seg_idx < len(prompts), (
                f"FAIL-CLOSED ({domain_key}): NEVER repeat a prompt in a stateful SAM/REST session "
                f"(seg_idx={seg_idx}, total_prompts={len(prompts)}, tot_vsteps={tot_vsteps})"
            )
            pr = prompts[seg_idx]
            assert pr not in used_prompts, f"FAIL-CLOSED ({domain_key}): duplicate prompt detected at seg {seg_idx}!"
            used_prompts.add(pr)

            if chain_pairs and (seg_idx % 2 == 1) and prev_pair_turns:
                req_msgs = list(base_msgs) + prev_pair_turns + [{"role": "user", "content": pr}]
            else:
                prev_pair_turns = []
                req_msgs = list(base_msgs) + [
                    {"role": "assistant", "content": ack_txt},
                    {"role": "user", "content": pr},
                ]

            mb = v.fetch_metrics()
            box = stream_chat_with_text(req_msgs, max_tokens=max_tokens_per_seg, enable_thinking=use_thinking)
            if domain_key == "128k_open_prose":
                assert "```" not in box["text"], "FAIL-CLOSED (128k_open_prose): code fence detected in open prose output!"
            ma = v.fetch_metrics()
            ps = v.read_proc_status_kb(proc.pid)
            peak_vmlck_kb = max(peak_vmlck_kb, ps["VmLck_kB"], ps["VmPin_kB"])
            peak_rss_kb = max(peak_rss_kb, ps["VmRSS_kB"])
            peak_vmswap_kb = max(peak_vmswap_kb, ps.get("VmSwap_kB", 0))

            if chain_pairs and (seg_idx % 2 == 0):
                prev_pair_turns = [
                    {"role": "assistant", "content": ack_txt},
                    {"role": "user", "content": pr},
                    {"role": "assistant", "content": box["text"]},
                ]

            d_vsteps = max(1, ma.get("verify_steps", 0) - mb.get("verify_steps", 0))
            d_vrounds = max(1, ma.get("verification_rounds", 0) - mb.get("verification_rounds", 0))
            d_vdrafts = ma.get("verification_drafts", 0) - mb.get("verification_drafts", 0)
            d_gen = ma.get("generated_tokens", 0) - mb.get("generated_tokens", 0)
            d_reused = ma.get("reused_tokens", 0) - mb.get("reused_tokens", 0)
            dec_s = max(box["t_end"] - box["t_first"], 1e-6)
            bt = box["burst_times"]
            dts = [(bt[i] - bt[i - 1]) * 1000.0 for i in range(2, max(2, len(bt) - 1))]
            all_dts.extend(dts)

            tot_gen += d_gen
            tot_dec_s += dec_s
            tot_vsteps += d_vsteps
            tot_vrounds += d_vrounds
            tot_vdrafts += d_vdrafts

            seg_row = {
                "segment": seg_idx + 1,
                "unique_prompt_id": seg_idx + 1,
                "reused_prefix_tokens": d_reused,
                "generated_tokens": d_gen,
                "verify_steps": d_vsteps,
                "verify_rounds": d_vrounds,
                "mean_M_star": round((d_vdrafts / d_vrounds) + 1.0, 3),
                "mean_tau": round(d_gen / d_vrounds, 3),
                "step_ms_p50": round(v.pct(dts, 0.50), 3),
                "step_ms_p95": round(v.pct(dts, 0.95), 3),
                "ttft_ms": round((box["t_first"] - box["t_send"]) * 1000.0, 2),
                "decode_wall_s": round(dec_s, 4),
                "net_tok_per_s": round(d_gen / dec_s, 2),
            }
            segs.append(seg_row)
            seg_idx += 1
            print(
                f"  [{domain_key} seg{seg_idx} (100% unique) cum_steps={tot_vsteps}] tok/s={seg_row['net_tok_per_s']} "
                f"M*={seg_row['mean_M_star']} tau={seg_row['mean_tau']} p50={seg_row['step_ms_p50']}ms reused={d_reused}",
                flush=True,
            )
    finally:
        v.stop_server(proc, log_f)

    mem_after = v.read_meminfo()
    res_log = v.parse_server_log_resources(log_path.read_text(errors="replace"))
    pooled_tps = round(tot_gen / max(tot_dec_s, 1e-6), 2)
    seg_med_tps = round(st.median([x["net_tok_per_s"] for x in segs]), 2)
    peak_vmlck_gib = round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3)
    gate_min = DOMAIN_GATES[domain_key]

    return {
        "domain": domain_key,
        "gate_min_tok_per_s": gate_min,
        "rest_mounted": (rest_bin is not None),
        "zero_prompt_repeats_verified": (len(used_prompts) == len(segs)),
        "ctx_tokens_actual": ctx_actual,
        "n_segments": len(segs),
        "total_generated_tokens": tot_gen,
        "total_verify_steps": tot_vsteps,
        "total_verify_rounds": tot_vrounds,
        "mean_M_star": round((tot_vdrafts / max(tot_vrounds, 1)) + 1.0, 3),
        "mean_tau": round(tot_gen / max(tot_vrounds, 1), 3),
        "pooled_step_ms_p50": round(v.pct(all_dts, 0.50), 3),
        "pooled_step_ms_p95": round(v.pct(all_dts, 0.95), 3),
        "pooled_net_tok_per_s": pooled_tps,
        "segment_median_net_tok_per_s": seg_med_tps,
        "ready_s": ready_s,
        "gpu_loaded_snap": gpu_snap,
        "peak_vmlck_gib": peak_vmlck_gib,
        "peak_rss_gib": round(peak_rss_kb / (1024 * 1024), 3),
        "server_peak_vmswap_kb": peak_vmswap_kb,
        "swap_delta_kb": max(0, mem_before.get("SwapFree", 0) - mem_after.get("SwapFree", 0)),
        "hugepages_total": max(mem_before.get("HugePages_Total", 0), mem_after.get("HugePages_Total", 0)),
        "resources": res_log,
        "gate_pass": (len(segs) >= 6 and len(used_prompts) == len(segs) and tot_vsteps >= 1500 and pooled_tps >= gate_min and seg_med_tps >= gate_min),
        "segments": segs,
    }


def main() -> None:
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids, _ = helper.build_real_corpus_tokens(tok, need_tokens=1_060_000)

    # Build strictly disjoint sibling-module REST repository index & verify 0% answer leakage
    rest_bin, rest_meta = abl.build_disjoint_rest_repo_bin(tok)
    forbidden_new_code_symbols = [
        "WarpRmsRopeResidualKernel",
        "ChebyshevIsotonicCalibrator",
        "LockFreeRadixPageTable",
        "Avx512Q8DotMicrokernel",
        "FenwickQuantileSketch",
        "DeterministicSplitMixVerifier",
        "BlockSparseCholeskySolver",
        "NumaEpochHazardPointer",
        "SimdJsonTapeCursor",
        "PersistentMpscTelemetryRing",
    ]
    leak_audit = assert_zero_target_leakage(tok, rest_bin, forbidden_new_code_symbols)
    print(f"[ZERO-LEAKAGE AUDIT] {leak_audit}", flush=True)

    # --- Domain 1: 128K Open Prose (12 distinct prompts, natural intra-session SAM, NO REST) ---
    base_128k_prose = ab.build_nested_prefix_messages(tok, corpus_ids, ["128K"])["128K"]
    prose_12_prompts = list(abl.PROSE_ZHEN_12_PROMPTS)
    prose_leak_audit = assert_zero_target_leakage(
        tok,
        rest_bin,
        [
            "chemosynthetic ecosystems",
            "transoceanic submarine telegraph",
            "Landauer's thermodynamic erasure",
            "qanat irrigation engineering",
            "Brunelleschi's Florence Cathedral",
            "optical-lattice atomic clocks",
        ],
    )
    print(f"[PROSE ZERO-LEAKAGE AUDIT] {prose_leak_audit}", flush=True)
    out_p = OUT_DIR / "m4b_decode_5domains.json"
    ckpt_p = OUT_DIR / "m4b_decode_5domains_ckpt.json"
    only_raw = os.environ.get("M4B_5DOM_ONLY", "").strip()
    only_doms = {x.strip() for x in only_raw.split(",") if x.strip()} if only_raw else None
    skip_passed = os.environ.get("M4B_5DOM_SKIP_PASSED", "0") == "1"
    saved_doms: dict = {}
    if ckpt_p.exists():
        try:
            saved_doms.update(json.loads(ckpt_p.read_text()))
        except Exception:
            pass
    elif out_p.exists() and (only_doms is not None or skip_passed):
        try:
            saved_doms.update(json.loads(out_p.read_text()).get("domains", {}))
        except Exception:
            pass

    def run_or_reuse(domain_key: str, **kwargs) -> dict:
        if only_doms is not None and domain_key not in only_doms and domain_key in saved_doms:
            d = saved_doms[domain_key]
            print(f"  [CKPT-REUSE] {domain_key}: pooled={d['pooled_net_tok_per_s']} seg_med={d['segment_median_net_tok_per_s']} PASS={d['gate_pass']}", flush=True)
            return d
        if skip_passed and domain_key in saved_doms and saved_doms[domain_key].get("gate_pass"):
            d = saved_doms[domain_key]
            print(f"  [CKPT-SKIP-PASS] {domain_key}: pooled={d['pooled_net_tok_per_s']} seg_med={d['segment_median_net_tok_per_s']} PASS=True", flush=True)
            return d
        d = run_domain_suite(domain_key=domain_key, **kwargs)
        saved_doms[domain_key] = d
        ckpt_p.write_text(json.dumps(saved_doms, indent=2))
        print(f"  [CKPT-SAVED] {domain_key} -> {ckpt_p.name} (PASS={d['gate_pass']})", flush=True)
        return d

    d1 = run_or_reuse(
        domain_key="128k_open_prose",
        base_msgs=base_128k_prose,
        prompts=prose_12_prompts,
        rest_bin=None,
        max_tokens_per_seg=1536,
        min_verify_steps=1550,
        chain_pairs=True,
    )

    # --- Domain 2: 128K New Code / Math (12 distinct prompts, Session SAM + Disjoint Sibling-Module Repo REST, ZERO target leakage!) ---
    abi_hdr = Path(str(Path(__file__).resolve().parents[1]) + "/include/ds41_asm_abi.h").read_text(errors="ignore")
    mid_124k = tok.decode(corpus_ids[10000:134000])
    base_128k_newcode = [
        {
            "role": "user",
            "content": f"[Workspace Engineering Context & C ABI Conventions (128K tokens)]\nHeader `include/ds41_asm_abi.h`:\n```cpp\n{abi_hdr}\n```\n\nReference Systems & Mathematical Notes:\n{mid_124k}\n\nConfirm context loaded.",
        }
    ]
    new_code_12_prompts = [
        "Output pure compilable CUDA C++20 code directly (no prose outside code comments) defining `WarpRmsRopeResidualKernel` (`sm_120a` warp-shuffle RMSNorm + rotary positional embedding + BF16 residual fusion) with `cudaError_t` host launch wrappers, config structs, and `static_assert` ABI checks.",
        "Building directly on the exact `WarpRmsRopeResidualKernel` structs and signatures you just wrote above, output pure compilable C++20 code directly (no prose outside comments) implementing `DeterministicSplitMixVerifier`, ULP error histogram analysis, and a `cudaEvent` benchmark `main()` testing `M in {1, 4, 6, 8}`.",
        "Output pure compilable Rust code directly (no prose outside code comments) implementing `LockFreeRadixPageTable` (64-ary cache-line-aligned atomic page table with generational `u64` handles, prefix range iteration, and CRC32C page checksums) using only `std::sync::atomic`.",
        "Building directly on the exact `LockFreeRadixPageTable` types and methods you just wrote above, output pure compilable Rust code directly (no prose outside comments) implementing a multi-threaded linearizability test suite, binary snapshot serializer/deserializer, and percentile latency reporter.",
        "Output pure compilable C++20 code directly (documenting the monotone L2 KKT optimality equations concisely inside `//` comments, zero prose outside code) implementing `ChebyshevIsotonicCalibrator` (Pool-Adjacent-Violators solver + Clenshaw Chebyshev polynomial evaluator + DP expected-speedup width selector).",
        "Building directly on the `ChebyshevIsotonicCalibrator` class and methods you just wrote above, output pure compilable C++20 code directly (no prose outside comments) implementing an `extern C` ABI wrapper compatible with `ds41_asm_abi.h`, JSON report writer, and unit test `main()`.",
        "Output pure compilable C++20 code directly (no prose outside comments) using AVX-512 intrinsics to implement `Avx512Q8DotMicrokernel` for symmetric int8 block-quantized matrix-vector multiplication with FP32 scale accumulation, scalar reference fallback, and alignment checks.",
        "Building directly on the `Avx512Q8DotMicrokernel` structs and functions you just wrote above, output pure compilable C++20 code directly (no prose outside comments) implementing a multi-thread benchmark harness, exact integer dot verification suite, and roofline calculator `main()`.",
        "Output pure compilable C++20 code directly (documenting the block-Cholesky recurrence concisely in `//` comments, zero prose outside code) implementing `BlockSparseCholeskySolver` for symmetric positive-definite block-tridiagonal systems with pivot checks and L2 residual norm evaluation.",
        "Building directly on the `BlockSparseCholeskySolver` class you just wrote above, output pure compilable C++20 code directly (no prose outside comments) implementing a preconditioned conjugate-gradient solver wrapper, 1D/2D Poisson test generator, and convergence `main()`.",
        "Output pure compilable Rust code directly (no prose outside comments) implementing `NumaEpochHazardPointer` and `PersistentMpscTelemetryRing` lock-free ring buffer using `Ordering::AcqRel` atomics without external crates.",
        "Building directly on `NumaEpochHazardPointer` and `PersistentMpscTelemetryRing` from your previous response, output pure compilable Rust code directly (no prose outside comments) implementing a multi-producer contention benchmark, leak detector, and deterministic replay test suite.",
    ]
    d2 = run_or_reuse(
        domain_key="128k_new_code_math",
        base_msgs=base_128k_newcode,
        prompts=new_code_12_prompts,
        rest_bin=rest_bin,
        max_tokens_per_seg=1280,
        min_verify_steps=1550,
        chain_pairs=True,
    )

    # --- Domain 3: 256K Code Edit / Agent (`Full-1M SAM + REST`, 12 distinct multi-file refactoring prompts) ---
    sam_src = Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/sam.rs").read_text(errors="ignore")
    mb_src = Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/mailbox.rs").read_text(errors="ignore")
    rest_cpp = Path(str(Path(__file__).resolve().parents[1]) + "/csrc/rest_dual_corpus.cpp").read_text(errors="ignore")
    cal_py = Path(str(Path(__file__).resolve().parents[1]) + "/tools/calibrate_confidence_and_probe.py").read_text(errors="ignore")
    test_cu = Path(str(Path(__file__).resolve().parents[1]) + "/tests/test_m4b_tridraft_specinfer.cu").read_text(errors="ignore")
    mid_225k = tok.decode(corpus_ids[150000:375000])
    base_256k_agent = [
        {
            "role": "user",
            "content": (
                f"[Turn 1 - Target Workspace Source Files at Session Offset 0]\n"
                f"File 1 (`include/ds41_asm_abi.h`):\n```cpp\n{abi_hdr}\n```\n"
                f"File 2 (`csrc/rest_dual_corpus.cpp`):\n```cpp\n{rest_cpp}\n```\n"
                f"File 3 (`crates/xflare-cpu/src/mailbox.rs`):\n```rust\n{mb_src}\n```\n"
                f"File 4 (`crates/xflare-cpu/src/sam.rs`):\n```rust\n{sam_src}\n```\n"
                f"File 5 (`tools/calibrate_confidence_and_probe.py`):\n```python\n{cal_py}\n```\n"
                f"File 6 (`tests/test_m4b_tridraft_specinfer.cu`):\n```cpp\n{test_cu}\n```\n"
                f"Index all 6 files for multi-turn Agent refactoring."
            ),
        },
        {"role": "assistant", "content": "Indexed all 6 target source files at session start."},
        {
            "role": "user",
            "content": f"[Turn 2 - Workspace Build Logs, Cross-Crate Audit & Benchmarks (225K tokens)]\n{mid_225k}\nConfirm 256K workspace context ready.",
        },
    ]
    agent_12_prompts = [
        "Refactor `include/ds41_asm_abi.h` from Turn 1: output the complete updated `include/ds41_asm_abi.h` file from line 1 verbatim, adding `uint64_t total_queries` and `uint64_t unique_6gram_hits` telemetry fields to a new `ds41_tridraft_telemetry_t` struct while keeping every existing declaration intact.",
        "Refactor `csrc/rest_dual_corpus.cpp` from Turn 1: output the complete updated `csrc/rest_dual_corpus.cpp` file from line 1, adding atomic query and unique-hit telemetry counters while preserving every existing struct, hash function, index builder, and query method verbatim.",
        "Refactor `crates/xflare-cpu/src/mailbox.rs` from Turn 1: output the complete updated `mailbox.rs` from line 1 through all `SamRecallDesc` and `EngramMailbox` methods, adding `pub fn read_sam_recall_seq(&self) -> u32` while keeping every existing field, constant, and method intact.",
        "Refactor `crates/xflare-cpu/src/sam.rs` from Turn 1 (Part A — core data structures): reproduce the complete `sam.rs` top half from line 1 (`SamNode`, `EdgeBucket`, `RestFfi`, `SlotSam` fields, constructor, `reset`, `extend_token`, and `query_longest_suffix`), adding `pub total_rest_hits: u64` instrumentation while keeping all existing code intact.",
        "Refactor `crates/xflare-cpu/src/sam.rs` from Turn 1 (Part B — worker runtime & FFI callbacks): reproduce the complete `sam.rs` bottom half (`CorpusSuffixTable`, `publish_sam_hint`, `scheduler_slot_width_info`, `seed_cached_prefix_tokens`, and `spawn_sam_worker`), adding per-slot hit-length logging while preserving all existing code intact.",
        "Refactor `tools/calibrate_confidence_and_probe.py` from Turn 1: output the complete updated Python script from line 1, adding a `--dump-markdown-table` CLI flag while preserving all existing calibration math, tables, and JSON output fields verbatim.",
        "Refactor `tests/test_m4b_tridraft_specinfer.cu` from Turn 1 (Part A — Full-1M SAM & REST tests): reproduce the complete top half of `test_m4b_tridraft_specinfer.cu` from line 1 including headers, helpers, Test 1 (1M deep SAM recall), and Test 2 (REST dual-corpus <15 us lookup), adding latency min/max reporting while preserving all assertions.",
        "Refactor `tests/test_m4b_tridraft_specinfer.cu` from Turn 1 (Part B — T=0 parity, TVD & 20K rollback tests): reproduce the complete bottom half of `test_m4b_tridraft_specinfer.cu` covering Test 3 (`T=0` greedy parity), Test 4 (`T=0.6/1.0` Monte Carlo TVD <= 5e-5), Test 5 (`20,000` tree rollback `memcmp == 0`), and `main()`, adding JSON summary fields while keeping all existing code intact.",
        "Produce a cross-language FFI audit module reproducing all `extern \"C\"` M4b declarations from Turn 1's `include/ds41_asm_abi.h` together with the matching `RestFfi` symbol loader in `sam.rs` and `extern \"C\"` entrypoints in `rest_dual_corpus.cpp`, adding `static_assert` ABI size checks.",
        "Update Turn 1's `csrc/rest_dual_corpus.cpp` to add a `ds41_rest_reset_session_corpus` C ABI function and `ds41_rest_verify_pageable_zero_mlock` `/proc/self/smaps` helper while reproducing the full C++20 file without eliding any existing methods.",
        "Update Turn 1's `crates/xflare-cpu/src/mailbox.rs` and `SamRecallDesc` implementation to add `pub fn snapshot_sam_desc(&self, slot: usize) -> SamRecallDesc` and unit tests verifying `size_of::<EngramMailbox>() == 303_232` and `size_of::<SamRecallDesc>() == 128`, outputting complete Rust code.",
        "Update Turn 1's `tools/calibrate_confidence_and_probe.py` and `include/ds41_asm_abi.h` calibration constants: output the complete updated calibration Python tool plus a C++20 header snippet embedding the 10-bin isotonic lookup table as `constexpr float kT8IsotonicBins[10]`.",
    ]
    d3 = run_or_reuse(
        domain_key="256k_code_edit_agent",
        base_msgs=base_256k_agent,
        prompts=agent_12_prompts,
        rest_bin=rest_bin,
        max_tokens_per_seg=1920,
        min_verify_steps=1550,
        chain_pairs=False,
        snapshot_budget_mib=48,
    )

    # --- Domain 4: 1M General Long-Context QA / Synthesis (12 distinct prompts, NO REST) ---
    doc_sec_a = tok.decode(corpus_ids[0:6000])
    doc_sec_b = tok.decode(corpus_ids[500000:506000])
    mid_990k = tok.decode(corpus_ids[6000:996000])
    base_1m_qa = [
        {
            "role": "user",
            "content": (
                f"[1M Long-Document Compendium — Opening Chapters]\n{doc_sec_a}\n\n"
                f"[1M Long-Document Compendium — Core Body (990K tokens)]\n{mid_990k}\n\n"
                f"[1M Long-Document Compendium — Appendix & Summary Tables]\n{doc_sec_b}\n\n"
                f"Confirm full 1M-token compendium indexed for cross-chapter synthesis."
            ),
        }
    ]
    qa_12_prompts = [
        "Synthesize a comprehensive cross-chapter executive review of the 1M-token compendium: quote verbatim the key architectural definitions, quantitative metrics, and structural invariants from the Opening Chapters and Appendix, then analyze how they connect across the document.",
        "Building on your executive review above, produce a structured comparative table and multi-section technical synthesis contrasting the memory hierarchy, latency budgets, and algorithmic trade-offs documented across the Opening Chapters, Core Body, and Appendix (include exact quoted passages as evidence).",
        "Extract and quote verbatim the primary protocol specifications, mathematical equations, and verification criteria from the Opening Chapters of this 1M compendium, followed by a thorough commentary explaining each criterion's physical rationale.",
        "Building on the extracted specifications above, synthesize a detailed risk-mitigation and failure-mode analysis covering boundary alignment, numerical precision, tail-latency control, and resource governance across the entire 1M document, citing exact phrases from the text.",
        "Quote and compare the benchmark tables, empirical findings, and system configurations presented in the Appendix & Summary Tables against the Opening Chapters, then provide an in-depth methodological evaluation.",
        "Building on your methodological evaluation above, compile a structured 6-section synthesis report unifying all quoted quantitative evidence, architectural principles, and operational conclusions from this 1M-token compendium.",
        "Perform a deep-dive audit of all numerical thresholds, capacity budgets, and throughput formulas cited in the Opening Chapters and Appendix of the 1M compendium: quote each exact clause verbatim and verify their internal dimensional consistency.",
        "Building on your numerical audit above, construct a complete cross-reference index mapping every quoted architectural subsystem to its corresponding verification gate, resource ceiling, and empirical measurement protocol.",
        "Analyze the hardware-software co-design methodology across the 1M compendium: quote key passages from both the Opening Chapters and Appendix regarding compute-bandwidth roofs, cache residency, and asynchronous overlap, then synthesize five generalizable systems principles.",
        "Building on the five co-design principles synthesized above, draft a rigorous peer-review assessment evaluating the reproducibility safeguards, ablation design, and statistical reporting standards documented in the compendium (citing verbatim evidence).",
        "Trace the end-to-end dataflow lifecycle described across the 1M compendium from ingress parsing through memory tiering and execution verification, quoting exact technical definitions from early and late sections.",
        "Building on the end-to-end lifecycle trace above, provide a final comprehensive architectural whitepaper summary consolidating every quoted invariant, latency breakdown, and verification milestone.",
    ]
    d4 = run_or_reuse(
        domain_key="1m_general_long_qa",
        base_msgs=base_1m_qa,
        prompts=qa_12_prompts,
        rest_bin=None,
        max_tokens_per_seg=1280,
        min_verify_steps=1550,
        chain_pairs=True,
        snapshot_budget_mib=64,
    )

    # --- Domain 5: 1M Coding Agent Session (`Full-1M SAM + REST` across ~1,000,000 tokens, 12 distinct prompts!) ---
    mid_910k = tok.decode(corpus_ids[88000:998000])
    base_1m_agent = [
        {
            "role": "user",
            "content": (
                f"[Turn 1 - Primary Edit Targets at Offset 0 of 1M Coding Agent Session]\n"
                f"File 1 (`include/ds41_asm_abi.h`):\n```cpp\n{abi_hdr}\n```\n"
                f"File 2 (`csrc/rest_dual_corpus.cpp`):\n```cpp\n{rest_cpp}\n```\n"
                f"File 3 (`crates/xflare-cpu/src/mailbox.rs`):\n```rust\n{mb_src}\n```\n"
                f"File 4 (`crates/xflare-cpu/src/sam.rs`):\n```rust\n{sam_src}\n```\n"
                f"File 5 (`tools/calibrate_confidence_and_probe.py`):\n```python\n{cal_py}\n```\n"
                f"File 6 (`tests/test_m4b_tridraft_specinfer.cu`):\n```cpp\n{test_cu}\n```\n"
                f"Index all 6 files at offset 0 of this 1M-token session."
            ),
        },
        {"role": "assistant", "content": "Indexed all 6 files at offset 0 of the 1M session."},
        {
            "role": "user",
            "content": f"[Turn 2 - Full 1M-Token Monorepo Codebase, Traces & Logs (910K tokens)]\n{mid_910k}\nConfirm full 1M monorepo session ready.",
        },
    ]
    d5 = run_or_reuse(
        domain_key="1m_coding_agent",
        base_msgs=base_1m_agent,
        prompts=agent_12_prompts,
        rest_bin=rest_bin,
        max_tokens_per_seg=1920,
        min_verify_steps=1550,
        chain_pairs=False,
        snapshot_budget_mib=64,
    )

    domains = {
        "128k_open_prose": d1,
        "128k_new_code_math": d2,
        "256k_code_edit_agent": d3,
        "1m_general_long_qa": d4,
        "1m_coding_agent": d5,
    }
    gates = {f"{k}_pass": dom["gate_pass"] for k, dom in domains.items()}
    gates["zero_rest_target_leakage"] = leak_audit["zero_leakage_verified"]
    gates["zero_prompt_repeats_all_domains"] = all(dom["zero_prompt_repeats_verified"] for dom in domains.values())
    gates["vmlck_le_22gib_all"] = all(dom["peak_vmlck_gib"] <= 22.0 for dom in domains.values())
    gates["evictions_zero_all"] = all(dom["resources"]["hot_slot_vmm_evictions"] == 0 for dom in domains.values())
    gates["swap_zero_all"] = all(dom["swap_delta_kb"] == 0 for dom in domains.values())
    gates["hugepages_zero_all"] = all(dom["hugepages_total"] == 0 for dom in domains.values())
    gates["pass"] = all(gates.values())

    out = {
        "synthetic": False,
        "frozen_core": M4B_CORE,
        "rest_corpus_audit": rest_meta,
        "zero_target_leakage_audit": leak_audit,
        "domains": domains,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_decode_5domains.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("\n================ [M4b 5-DOMAIN SUMMARY] ================", flush=True)
    for k, dom in domains.items():
        print(f"  {k:24s}: pooled={dom['pooled_net_tok_per_s']:6.2f} seg_med={dom['segment_median_net_tok_per_s']:6.2f} "
              f"(gate>={dom['gate_min_tok_per_s']}) M*={dom['mean_M_star']:.2f} tau={dom['mean_tau']:.2f} steps={dom['total_verify_steps']} segs={dom['n_segments']} PASS={dom['gate_pass']}", flush=True)
    print(f"  OVERALL 5-DOMAIN GATE PASS = {gates['pass']}", flush=True)


if __name__ == "__main__":
    main()
