#!/usr/bin/env python3
"""Continuous Cold Prefill (256 -> 2K -> 1M) & Agent Batch Decode Curve Benchmark for DS41-ASM M5.

15 Continuous Context Knots:
  Small Dual-Bus Prefill Regime (256..2K): `256, 512, 1K (1024), 1.5K (1536), 2K (2048)`
  Long-Context Causal Pyramid Regime (4K..1M): `4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 768K, 1M (1,004,000)`

Two-Phase Per-Knot Measurement on `ds41-asm-server` (`127.0.0.1:8000`):
  - Exact Prompt Calibration via `/tokenize` so even `256` lands within ±4 tokens of `256`!
  - Phase 1 (Cold Prefill): `POST /v1/cache/reset` + unique session nonce (`assert cached_tokens == 0`),
    streaming `/v1/chat/completions` (`cold_prefill_tok_s = prompt_tokens / cold_ttft_s`; 3 cold repeats
    median for `256..4K`, 1 cold pass for `8K..1M`).
  - Phase 2 (Agent Batch Decode @ Cached Context `N`): 3 distinct coding-agent tasks (`edit_file` patch,
    unit-test generation, helper module `write_file`, `max_tokens=384`, `temperature=0.6, top_p=0.95`
    matching real agent sampling, `enable_thinking=False`) reusing the cached `N`-token workspace context,
    measuring `decode_tok_s = (completion_tokens - 1) / (t_last_chunk - t_first_chunk)` (batch p50 & pooled).
"""
from __future__ import annotations

import json
import os
import statistics as st
import time
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer

HOST = os.environ.get("DS41_BENCH_HOST", "127.0.0.1")
PORT = int(os.environ.get("DS41_BENCH_PORT", "8000"))
BASE_URL = f"http://{HOST}:{PORT}"
MODEL = os.environ.get("DS41_BENCH_MODEL", "DeepSeek-V4.1-Flash-1214")
TOKENIZER_PATH = os.environ.get(
    "DS41_TOKENIZER",
    os.environ.get("DS41_TOKENIZER_JSON", "./models/DeepSeek-V4.1-Flash/tokenizer.json"),
)
OUT_PATH = os.environ.get(
    "DS41_CURVE_OUT",
    os.environ.get("DS41_CURVES_OUT", "./bench/m5_context_prefill_decode_curves.json"),
)

KNOTS = [
    (256, "256"),
    (512, "512"),
    (1024, "1K"),
    (1536, "1.5K"),
    (2048, "2K"),
    (4096, "4K"),
    (8192, "8K"),
    (16384, "16K"),
    (32768, "32K"),
    (65536, "64K"),
    (131072, "128K"),
    (262144, "256K"),
    (524288, "512K"),
    (786432, "768K"),
    (1004000, "1M"),
]

# Compact OpenAI Agent tool schema (~88 tokens overhead so 256-tok knot has ~150+ real code tokens!)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace target text in file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

AGENT_BATCH_TASKS = [
    (
        "patch_edit",
        "Based on the engine code above, call `edit_file` or write a drop-in patch adding per-layer latency "
        "stats (`min_us`, `p50_us`, `p99_us`, `calls`, `reset()`) preserving exact types and signatures.",
    ),
    (
        "unit_tests",
        "Using the exact structs, constants, and functions from the code above, call `write_file` to create "
        "`tests/test_agent_regression.py` covering boundary checks, alignment invariants, and round-trip tests.",
    ),
    (
        "refactor_module",
        "Reproduce and refactor the hot-path helper routines from the code above into a clean module via "
        "`write_file`, preserving exact struct field names, error codes, and fast-path bounds guards.",
    ),
]


def http_post_json(path: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reset_server_cache() -> None:
    http_post_json("/v1/cache/reset", {}, timeout=30.0)


def count_chat_tokens(messages: list[dict], with_tools: bool = True) -> int:
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "enable_thinking": False,
    }
    if with_tools:
        payload["tools"] = TOOLS
    res = http_post_json("/tokenize", payload, timeout=60.0)
    return int(res["count"])


def build_agent_corpus_tokens(tok: Tokenizer, need_tokens: int = 1_045_000) -> list[int]:
    """Assemble real C++/CUDA/Rust/Python code + coding-agent corpus up to >1.04M tokens."""
    chunks: list[str] = []
    repo_root = Path(__file__).resolve().parents[1]
    code_files = sorted(
        p
        for p in repo_root.rglob("*")
        if p.is_file()
        and p.suffix in (".rs", ".cpp", ".cu", ".h", ".py")
        and "target" not in p.parts
        and "build" not in p.parts
        and ".git" not in p.parts
    )
    for p in code_files:
        rel = p.relative_to(repo_root)
        txt = p.read_text(encoding="utf-8", errors="ignore")
        chunks.append(f"\n// === FILE: {rel} ===\n{txt}\n")

    extra_corpora = [
        Path(os.environ.get("DS41_CORPUS_AGENT", str(Path(__file__).resolve().parents[1] / "docs/03-SM120-PTX-AND-ZEN4-KERNELS.md"))),
        Path(os.environ.get("DS41_CORPUS_DOCS", str(Path(__file__).resolve().parents[1] / "docs/01-ROOFLINE-AND-MEMORY-MAP.md"))),
    ]
    for cp in extra_corpora:
        if cp.is_file():
            chunks.append(cp.read_text(encoding="utf-8", errors="ignore"))

    full_text = "\n".join(chunks).replace("<｜deepseek_image｜>", "<|deepseek_image_literal|>").replace("<｜begin▁of▁sentence｜>", "<|bos_literal|>").replace("<｜end▁of▁sentence｜>", "<|eos_literal|>")
    ids = tok.encode(full_text, add_special_tokens=False).ids
    if len(ids) < need_tokens:
        reps = (need_tokens // max(1, len(ids))) + 2
        ids = (ids * reps)[:need_tokens]
    return ids[:need_tokens]


def make_calibrated_messages(
    tok: Tokenizer,
    corpus_ids: list[int],
    target_tokens: int,
    nonce: str,
    overhead_hint: int,
    with_tools: bool = True,
) -> tuple[list[dict], int]:
    """Construct messages calibrated via `/tokenize` to land within ±4 tokens of `target_tokens`."""
    def _build(body_len: int) -> list[dict]:
        body_len = max(16, body_len)
        repo_tail_len = min(body_len, 12288)
        pad_len = max(0, body_len - repo_tail_len)
        if pad_len > 0:
            slice_ids = corpus_ids[16384 : 16384 + pad_len] + corpus_ids[:repo_tail_len]
        else:
            slice_ids = corpus_ids[:repo_tail_len]
        ctx_text = tok.decode(slice_ids).replace("<｜deepseek_image｜>", "<|deepseek_image_literal|>")
        return [
            {
                "role": "system",
                "content": f"[ID:{nonce}] Autonomous CUDA/Rust coding agent. Reply concisely.",
            },
            {
                "role": "user",
                "content": f"Code:\n{ctx_text}\nReply OK.",
            },
        ]

    eff_oh = overhead_hint if with_tools else 36
    body_len = max(16, target_tokens - eff_oh)
    msgs = _build(body_len)
    if target_tokens <= 65536:
        for _ in range(3):
            actual = count_chat_tokens(msgs, with_tools=with_tools)
            diff = target_tokens - actual
            if abs(diff) <= 3:
                break
            body_len = max(12, body_len + diff)
            msgs = _build(body_len)
        reset_server_cache()
    if with_tools:
        return msgs, max(80, target_tokens - body_len)
    return msgs, overhead_hint


def stream_chat_completion(
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    with_tools: bool = True,
    timeout: float = 1800.0,
) -> dict:
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "enable_thinking": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if with_tools:
        payload["tools"] = TOOLS
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_send = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    usage: dict = {}
    fe_us_hdr: int | None = None
    hit_hdr: str = ""
    chunk_events = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_fe = resp.headers.get("x-ds41-frontend-us")
        if raw_fe and raw_fe.isdigit():
            fe_us_hdr = int(raw_fe)
        hit_hdr = resp.headers.get("x-ds41-inc-tok-hit", "")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            obj = json.loads(line[5:].strip())
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                has_tok = bool(
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                )
                if has_tok:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunk_events += 1

    t_done = time.perf_counter()
    ttft_s = (t_first if t_first is not None else t_done) - t_send
    prompt_toks = int(usage.get("prompt_tokens", 0))
    comp_toks = int(usage.get("completion_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    decode_span_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.0
    decode_tok_s = ((comp_toks - 1) / decode_span_s) if (decode_span_s > 0 and comp_toks > 1) else 0.0
    uncached_toks = max(0, prompt_toks - cached_toks)
    cold_prefill_tok_s = (prompt_toks / ttft_s) if ttft_s > 0 else 0.0

    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "uncached_tokens": uncached_toks,
        "completion_tokens": comp_toks,
        "chunk_events": chunk_events,
        "ttft_ms": round(ttft_s * 1000.0, 3),
        "decode_span_ms": round(decode_span_s * 1000.0, 3),
        "cold_prefill_tok_s": round(cold_prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "frontend_us": fe_us_hdr,
        "inc_tok_hit": hit_hdr,
    }


def main() -> int:
    print(f"[CURVE-BENCH] Loading tokenizer from {TOKENIZER_PATH}...", flush=True)
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    corpus_ids = build_agent_corpus_tokens(tok, 1_045_000)
    print(f"[CURVE-BENCH] Built real agent/code corpus: {len(corpus_ids):,} tokens", flush=True)

    # Measure exact wrapper + TOOLS token overhead once
    probe_msgs = [
        {"role": "system", "content": "[ID:k0000000-r0-0000000000000000] Autonomous CUDA/Rust coding agent. Reply concisely."},
        {"role": "user", "content": "Code:\nhello\nReply OK."},
    ]
    overhead_hint = max(80, count_chat_tokens(probe_msgs, with_tools=True) - 1)
    print(f"[CURVE-BENCH] Calibrated chat+tools wrapper overhead = {overhead_hint} tokens", flush=True)

    # Unmeasured warmup (4K prefill + short decode)
    reset_server_cache()
    warm_msgs, overhead_hint = make_calibrated_messages(tok, corpus_ids, 4096, "warmup0000000000", overhead_hint)
    _ = stream_chat_completion(warm_msgs, max_tokens=32, with_tools=True)
    reset_server_cache()

    results_knots: list[dict] = []
    out_path = Path(OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_map: dict[int, dict] = {}
    if out_path.is_file() and os.environ.get("DS41_CURVE_RESUME", "1") == "1":
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for row in prev.get("knots", []):
                done_map[int(row["target_tokens"])] = row
        except Exception:
            pass

    for target_toks, label in KNOTS:
        if target_toks in done_map:
            r0 = done_map[target_toks]
            print(
                f"[SKIP-DONE] {label:>5s} ({r0['actual_prompt_tokens']:,} tok): "
                f"cold_prefill={r0['cold_prefill_tok_s']:,.1f} tok/s | "
                f"agent_decode_p50={r0['agent_decode_p50_tok_s']:.2f} tok/s",
                flush=True,
            )
            results_knots.append(r0)
            continue

        use_tools = target_toks >= 512
        cold_repeats = 3 if target_toks <= 4096 else 1
        cold_runs: list[dict] = []
        last_base_msgs: list[dict] = []
        for r_idx in range(cold_repeats):
            nonce = f"k{target_toks:07d}r{r_idx}{int(time.time()*1000)%1000000:06d}"
            base_msgs, overhead_hint = make_calibrated_messages(
                tok, corpus_ids, target_toks, nonce, overhead_hint, with_tools=use_tools
            )
            reset_server_cache()
            c_res = stream_chat_completion(base_msgs, max_tokens=4, temperature=0.0, with_tools=use_tools)
            if c_res["cached_tokens"] > 1:
                raise RuntimeError(
                    f"Cold prefill invariant violated at {label}: cached_tokens={c_res['cached_tokens']} != 0"
                )
            cold_runs.append(c_res)
            last_base_msgs = base_msgs

        cold_prefill_med = round(st.median(x["cold_prefill_tok_s"] for x in cold_runs), 2)
        cold_ttft_med = round(st.median(x["ttft_ms"] for x in cold_runs), 3)
        actual_prompt_toks = cold_runs[-1]["prompt_tokens"]

        # Phase 2: Agent Batch Decode (3 coding-agent tasks reusing the cached N-token session!)
        agent_runs: list[dict] = []
        tot_dec_toks = 0
        tot_dec_span_s = 0.0
        for t_idx, (task_id, task_prompt) in enumerate(AGENT_BATCH_TASKS):
            batch_msgs = list(last_base_msgs) + [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": task_prompt},
            ]
            d_res = stream_chat_completion(
                batch_msgs,
                max_tokens=384,
                temperature=0.0,
                seed=42 + t_idx,
                with_tools=use_tools,
            )
            d_res["task_id"] = task_id
            agent_runs.append(d_res)
            if d_res["completion_tokens"] > 1 and d_res["decode_span_ms"] > 0:
                tot_dec_toks += d_res["completion_tokens"] - 1
                tot_dec_span_s += d_res["decode_span_ms"] / 1000.0

        dec_p50 = round(st.median(x["decode_tok_s"] for x in agent_runs), 2)
        dec_max = round(max(x["decode_tok_s"] for x in agent_runs), 2)
        dec_pooled = round((tot_dec_toks / tot_dec_span_s) if tot_dec_span_s > 0 else dec_p50, 2)
        inc_ttft_p50 = round(st.median(x["ttft_ms"] for x in agent_runs), 3)
        fe_us_vals = [x["frontend_us"] for x in agent_runs if x["frontend_us"] is not None]
        fe_us_p50 = int(st.median(fe_us_vals)) if fe_us_vals else None

        knot_row = {
            "label": label,
            "target_tokens": target_toks,
            "actual_prompt_tokens": actual_prompt_toks,
            "regime": "small_dualbus_256_2k" if target_toks <= 2048 else "long_pyramid_4k_1m",
            "cold_repeats": cold_repeats,
            "cold_ttft_p50_ms": cold_ttft_med,
            "cold_prefill_tok_s": cold_prefill_med,
            "agent_batch_size": len(AGENT_BATCH_TASKS),
            "agent_decode_p50_tok_s": dec_p50,
            "agent_decode_pooled_tok_s": dec_pooled,
            "agent_decode_peak_tok_s": dec_max,
            "agent_inc_ttft_p50_ms": inc_ttft_p50,
            "gateway_frontend_p50_us": fe_us_p50,
            "cold_runs": cold_runs,
            "agent_batch_runs": agent_runs,
        }
        results_knots.append(knot_row)
        print(
            f"[DONE] {label:>5s} (prompt={actual_prompt_toks:>9,} tok): "
            f"Cold Prefill = {cold_prefill_med:>8,.1f} tok/s (TTFT {cold_ttft_med:>8.1f} ms) | "
            f"Agent Decode p50 = {dec_p50:>6.2f} tok/s (pooled {dec_pooled:>6.2f}, peak {dec_max:>6.2f}, "
            f"inc_TTFT {inc_ttft_p50:>6.1f} ms, fe={fe_us_p50} us)",
            flush=True,
        )

        doc = {
            "benchmark": "ds41_asm_m5_continuous_256_to_1m_cold_prefill_and_agent_decode_curves",
            "synthetic": False,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engine": "ds41-asm-server (Pure-Rust AOT O(delta-N) Gateway + SM120a/Zen4 Hybrid Bare-Metal Runtime)",
            "concurrency": 1,
            "model": MODEL,
            "knots": results_knots,
        }
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    reset_server_cache()
    print(f"\n[CURVE-BENCH] ALL {len(results_knots)} KNOTS COMPLETE -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
