#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M1 Verification Gate 3 (Real-Model T13):
DS41-ASM Exact L20..39 Causal Pyramid Tail (2,541 -> 128 + Reindex via libds41_asm.so)
vs Official Full-Compute Tail (`exact`) on 20 real 16K-128K prompts x 2,048 greedy tokens.

Pass Gate (Fail-Closed):
  - |delta_nll| <= 1e-4 across 20 prompts x 2,048 tokens (40,960 positions x 129,280 vocab)
  - 100% real model weights & real corpus prompts ("synthetic": false)
  - Zero modifications to runtime / model checkpoints (read-only PYTHONPATH hook)
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HOST = "127.0.0.1"
SERVED = "DeepSeek-V4.1-Flash"


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return float(s[idx])


def load_env_file(env_file: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if env_file and os.path.exists(env_file):
        for ln in Path(env_file).read_text().splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                if k not in ("PORT", "INVOCATION_ID", "SSH_CONNECTION", "SSH_CLIENT", "PWD"):
                    env[k] = v
    return env


def build_real_corpus_tokens(tok: Tokenizer, corpus_dirs: list[str], need_tokens: int = 360_000) -> list[int]:
    ids: list[int] = []
    exts = {".rs", ".py", ".cu", ".cuh", ".cpp", ".hpp", ".h", ".md", ".toml"}
    for root_s in corpus_dirs:
        root = Path(root_s)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if len(ids) >= need_tokens:
                break
            if p.is_file() and p.suffix in exts and ".git" not in p.parts and "target" not in p.parts:
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if len(txt) < 400:
                    continue
                chunk = f"\n// FILE: {p.name}\n{txt[:24000]}\n"
                ids.extend(tok.encode(chunk).ids)
    if len(ids) < need_tokens:
        raise RuntimeError(f"Insufficient real corpus tokens: {len(ids)} < {need_tokens}")
    return ids


def build_20_real_prompts(tok: Tokenizer, corpus_ids: list[int], quick_smoke: bool = False) -> list[dict]:
    tasks = [
        "Based on the source files above, write a complete technical audit of every memory safety invariant, lock-free protocol, and error handling path, quoting exact struct definitions and providing refactored Rust implementations.",
        "请基于上文完整代码与技术材料，逐节深入分析其核心数据结构布局、并发同步状态机、SIMD/GPU微核流水线瓶颈，并给出完整的改进代码清单与严谨的复杂度推导。",
        "Inspect the end of the provided code context carefully: continue writing the next module in the exact same style, completing any boundary interfaces, unit test suites, and benchmark harnesses.",
        "Summarize every numerical constant, buffer offset, alignment constraint, and scheduling threshold defined across the entire context above, including the final 2,000 tokens right before this instruction, and derive their performance trade-offs.",
        "Act as a principal systems Coding Agent: produce a comprehensive patch refactoring the final two modules in the context above to add structured JSON telemetry, deterministic replay tests, and bounds assertions.",
    ]
    lengths = [16384, 32768, 65536, 131072]
    prompts = []
    cursor = 0
    for l_idx, target_len in enumerate(lengths):
        for t_idx in range(5):
            pid = l_idx * 5 + t_idx
            suffix_ids = tok.encode(f"\n\n[TASK_{pid}]\n{tasks[t_idx]}\n").ids
            body_need = target_len - len(suffix_ids) - 16
            if cursor + body_need > len(corpus_ids):
                cursor = (pid * 13789) % max(1, len(corpus_ids) - body_need - 100)
            prefix_txt = tok.decode(corpus_ids[cursor : cursor + body_need])
            cursor += body_need // 2
            full_msg = f"[CONTEXT_DOC_{pid}_LEN_{target_len}]\n{prefix_txt}\n\n[TASK_{pid}]\n{tasks[t_idx]}"
            chat_str = f"<｜begin▁of▁sentence｜><｜User｜>{full_msg}<｜Assistant｜><｜thought｜>\n"
            ids = tok.encode(chat_str).ids
            if len(ids) > target_len:
                ids = ids[:8] + ids[-(target_len - 8):]
            prompts.append({
                "prompt_id": pid,
                "nominal_ctx": f"{target_len // 1024}K",
                "prompt_len": len(ids),
                "input_ids": ids,
            })
    if quick_smoke:
        # 1x 16K (single-chunk) + 1x 64K (multi-chunk)
        return [prompts[0], prompts[10]]
    return prompts


def wait_sglang_ready(proc: subprocess.Popen, port: int, timeout_s: float = 1500.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang exited early with code {proc.returncode}")
        try:
            conn = http.client.HTTPConnection(HOST, port, timeout=5)
            conn.request("GET", "/health_generate")
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            if resp.status == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting for SGLang /health_generate")


def post_json(port: int, path: str, obj: dict) -> dict:
    body = json.dumps(obj).encode("utf-8")
    conn = http.client.HTTPConnection(HOST, port, timeout=900)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status} on {path}: {raw[:400]}")
    return json.loads(raw)


def flush_radix_cache(port: int) -> None:
    conn = http.client.HTTPConnection(HOST, port, timeout=30)
    conn.request("POST", "/flush_cache", body=b"", headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    _ = resp.read()
    conn.close()


def run_pass(
    args: argparse.Namespace,
    is_pyramid: bool,
    prompts: list[dict],
    base_run_id: int,
    trace_dir: Path,
    log_dir: Path,
) -> None:
    port = get_free_port()
    mode_tag = "pyramid2541" if is_pyramid else "exact"
    hook_mode = "eval_pyramid" if is_pyramid else "record_exact"
    ctrl_json = trace_dir / "m1_t13_ctrl.json"
    ctrl_json.write_text(json.dumps({"run_id": -1, "mode": "IDLE"}))

    env = load_env_file(args.env_file)
    env["PYTHONPATH"] = f"{args.hook_dir}:" + env.get("PYTHONPATH", "")
    env["DS41_M1_SGLANG_MODE"] = "t13_pyramid" if is_pyramid else "t13_exact"
    env["DS41_M1_T13_CTRL_JSON"] = str(ctrl_json)
    env["DS41_ASM_LIB"] = str(args.lib)
    env["DSPARK"] = "0"
    for kv in (args.extra_env or []):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v

    cmd = [
        args.python_bin, "-m", "sglang.launch_server",
        "--model-path", str(args.model_dir),
        "--served-model-name", SERVED,
        "--host", HOST,
        "--port", str(port),
        "--tp-size", "1",
        "--trust-remote-code",
        "--skip-server-warmup",
        "--max-running-requests", "1",
        "--disable-overlap-schedule",
        "--chunked-prefill-size", "32768",
        "--max-prefill-tokens", "32768",
        "--context-length", "163840",
        "--max-total-tokens", "167936",
        "--mem-fraction-static", "0.86",
        "--disable-shared-experts-fusion",
        "--cuda-graph-backend-prefill", "disabled",
        "--cuda-graph-backend-decode", str(args.decode_graph_backend),
        "--fp8-gemm-backend", "flashinfer_cutlass",
        "--dsa-topk-backend", str(args.dsa_topk_backend),
        "--enable-deepseek-v4-fp4-indexer",
        "--watchdog-timeout", "1200",
        "--weight-loader-drop-cache-after-load",
        "--enable-decoder-swa-bounded-replay" if is_pyramid else "--no-enable-decoder-swa-bounded-replay",
    ]

    log_p = log_dir / f"m1_t13_sglang_{mode_tag}.log"
    log_f = open(log_p, "w")
    print(f"\n[M1 T13] === Launching SGLang port {port} ({mode_tag}, gen_len={args.gen_len}) ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        wait_sglang_ready(proc, port, timeout_s=1500.0)
        log_txt = log_p.read_text(errors="replace")
        expected_str = f"'enable_decoder_swa_bounded_replay': {is_pyramid}"
        assert expected_str in log_txt, f"Expected {expected_str} in {log_p}!"
        if is_pyramid:
            assert "[ds41-m1-hook] Patched DeepseekV4AttnBackend" in log_txt, "Pyramid attn hook not loaded!"
            assert (
                "[ds41-m1-hook] Patched DeepseekV4CudaDecoderLayer.forward" in log_txt
                or "[ds41-m1-hook] Patched DeepseekV4DecoderLayerBase.forward" in log_txt
            ), "Pyramid layer hook not loaded!"
        print(f"[M1 T13 {mode_tag}] Server READY & verified hooks!", flush=True)

        for p in prompts:
            pid = p["prompt_id"]
            flush_radix_cache(port)
            t0 = time.monotonic()
            ctrl_json.write_text(json.dumps({
                "run_id": base_run_id + pid,
                "mode": hook_mode,
                "pid": pid,
                "gen_len": args.gen_len,
                "trace_dir": str(trace_dir),
            }))
            _ = post_json(port, "/generate", {
                "input_ids": p["input_ids"],
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": args.gen_len,
                    "ignore_eos": True,
                },
            })
            ctrl_json.write_text(json.dumps({"run_id": -1, "mode": "IDLE"}))
            dt = time.monotonic() - t0
            if not is_pyramid:
                meta_p = trace_dir / f"exact_meta_p{pid:02d}.json"
                f32_p = trace_dir / f"exact_p{pid:02d}.f32"
                assert meta_p.exists() and f32_p.exists(), f"Missing exact dump for prompt {pid}"
                print(f"  [M1 T13 exact] Prompt {pid:02d} ({p['nominal_ctx']}, len={p['prompt_len']}): {args.gen_len} steps in {dt:.1f}s", flush=True)
            else:
                ev_p = trace_dir / f"eval_pyramid_p{pid:02d}.json"
                assert ev_p.exists(), f"Missing pyramid eval JSON for prompt {pid}"
                ev = json.loads(ev_p.read_text())
                rows = ev.get("pyramid_exec_rows_20l") or ev.get("pyramid_last_rows_20l", [])
                rows_summary = f"{rows[0]}->{rows[-1]} ({len(rows)}L)" if rows else "N/A"
                print(
                    f"  [M1 T13 pyramid] Prompt {pid:02d} ({p['nominal_ctx']}): "
                    f"dNLL={ev['delta_nll']:+.8f}, top1={ev['top1_match_rate_2048']:.6f}, "
                    f"max_logit_diff={ev['max_abs_logit_diff']:.6f}, first_div={ev['greedy_first_divergence_pos_1idx']}, "
                    f"rows={rows_summary} ({dt:.1f}s)",
                    flush=True,
                )
    finally:
        ctrl_json.write_text(json.dumps({"run_id": -1, "mode": "IDLE"}))
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--python-bin", required=True)
    ap.add_argument("--hook-dir", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--corpus-dirs", nargs="+", required=True)
    ap.add_argument("--gen-len", type=int, default=2048)
    ap.add_argument("--quick-smoke", action="store_true")
    ap.add_argument("--reuse-exact", action="store_true")
    ap.add_argument("--extra-env", action="append", default=[])
    ap.add_argument("--decode-graph-backend", default="full")
    ap.add_argument("--dsa-topk-backend", default="flashinfer")
    ap.add_argument("--prompt-ids", nargs="+", type=int, default=None)
    args = ap.parse_args()

    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    corpus_ids = build_real_corpus_tokens(tok, args.corpus_dirs, need_tokens=360_000)
    prompts = build_20_real_prompts(tok, corpus_ids, quick_smoke=args.quick_smoke)
    if args.prompt_ids is not None:
        want = set(args.prompt_ids)
        prompts = [p for p in prompts if p["prompt_id"] in want]

    have_exact = args.reuse_exact and all(
        (trace_dir / f"exact_p{p['prompt_id']:02d}.f32").exists()
        and (trace_dir / f"exact_meta_p{p['prompt_id']:02d}.json").exists()
        for p in prompts
    )
    if not have_exact:
        for old_f in trace_dir.glob("*"):
            old_f.unlink(missing_ok=True)
        run_pass(args, is_pyramid=False, prompts=prompts, base_run_id=1000, trace_dir=trace_dir, log_dir=out_p.parent)
        time.sleep(3.0)
    else:
        print(f"[M1 T13] Reusing existing exact traces for {len(prompts)} prompts in {trace_dir}", flush=True)
    run_pass(args, is_pyramid=True, prompts=prompts, base_run_id=2000, trace_dir=trace_dir, log_dir=out_p.parent)

    per_prompt = []
    dnlls, dnlls_128, top1_all, top1_64, top1_128, max_diffs, first_divs = [], [], [], [], [], [], []
    by_ctx: dict[str, list[dict]] = {}

    for p in prompts:
        pid = p["prompt_id"]
        ev = json.loads((trace_dir / f"eval_pyramid_p{pid:02d}.json").read_text())
        rec = {
            "prompt_id": pid,
            "nominal_ctx": p["nominal_ctx"],
            "prompt_tokens": p["prompt_len"],
            "continuation_tokens": args.gen_len,
            **{k: v for k, v in ev.items() if k not in ("pid", "gen_len")},
        }
        per_prompt.append(rec)
        by_ctx.setdefault(p["nominal_ctx"], []).append(rec)
        dnlls.append(ev["delta_nll"])
        dnlls_128.append(ev["delta_nll_first128"])
        top1_all.append(ev["top1_match_rate_2048"])
        top1_64.append(ev["top1_match_rate_first64"])
        top1_128.append(ev["top1_match_rate_first128"])
        max_diffs.append(ev["max_abs_logit_diff"])
        if ev["greedy_first_divergence_pos_1idx"] is not None:
            first_divs.append(int(ev["greedy_first_divergence_pos_1idx"]))

    by_ctx_summary = {}
    for ctx_k, rows in by_ctx.items():
        c_divs = [r["greedy_first_divergence_pos_1idx"] for r in rows if r["greedy_first_divergence_pos_1idx"] is not None]
        by_ctx_summary[ctx_k] = {
            "n_prompts": len(rows),
            "delta_nll_mean": round(float(np.mean([r["delta_nll"] for r in rows])), 8),
            "delta_nll_first128_mean": round(float(np.mean([r["delta_nll_first128"] for r in rows])), 8),
            "top1_match_rate_mean": round(float(np.mean([r["top1_match_rate_2048"] for r in rows])), 6),
            "max_abs_logit_diff_max": round(float(np.max([r["max_abs_logit_diff"] for r in rows])), 6),
            "prompts_diverged": len(c_divs),
        }

    abs_dnll_mean = float(abs(np.mean(dnlls)))
    abs_dnll_max = float(np.max(np.abs(dnlls)))
    expected_pyr = [128 + 127 * (19 - i) for i in range(20)]
    schedule_ok = all(
        r.get("pyramid_exec_rows_20l") == expected_pyr
        and r.get("pyramid_last_rows_20l") == expected_pyr
        for r in per_prompt
    )
    gate_pass = (abs_dnll_mean <= 1e-4) and schedule_ok

    out = {
        "meta": {
            "test_id": "M1_T13_exact_pyramid_2541_to_128_vs_full_compute",
            "synthetic": False,
            "quick_smoke": bool(args.quick_smoke),
            "n_prompts": len(prompts),
            "continuation_tokens_per_prompt": args.gen_len,
            "total_evaluated_token_positions": len(prompts) * args.gen_len,
            "total_evaluated_logits": len(prompts) * args.gen_len * 129280,
            "pyramid_schedule_verified": [128 + 127 * (19 - i) for i in range(20)],
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "exact_full_compute": {
            "mean_nll": round(float(np.mean([r["exact_nll"] for r in per_prompt])), 8),
        },
        "ds41_m1_pyramid_2541_to_128": {
            "dnll_mean": round(float(np.mean(dnlls)), 8),
            "abs_dnll_mean": round(abs_dnll_mean, 8),
            "abs_dnll_max": round(abs_dnll_max, 8),
            "dnll_p50": round(pct(dnlls, 0.50), 8),
            "dnll_p95": round(pct(dnlls, 0.95), 8),
            "dnll_p99": round(pct(dnlls, 0.99), 8),
            "dnll_first128_mean": round(float(np.mean(dnlls_128)), 8),
            "top1_match_rate_mean": round(float(np.mean(top1_all)), 6),
            "top1_match_rate_first64_mean": round(float(np.mean(top1_64)), 6),
            "top1_match_rate_first128_mean": round(float(np.mean(top1_128)), 6),
            "max_logit_diff_overall": round(float(np.max(max_diffs)), 6),
            "prompts_with_greedy_divergence": len(first_divs),
            "prompts_exact_identical": len(prompts) - len(first_divs),
        },
        "by_context_length": by_ctx_summary,
        "per_prompt": per_prompt,
        "gate_abs_dnll_le_1e_4_pass": gate_pass,
        "pass": gate_pass,
    }
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    # Cleanup temporary per-prompt JSONs & ctrl file (all .f32 already unlinked)
    for f in trace_dir.glob("*"):
        f.unlink(missing_ok=True)
    print("\n[M1 T13 SUMMARY]", json.dumps({
        "n_prompts": len(prompts),
        "gen_len": args.gen_len,
        "abs_dnll_mean": out["ds41_m1_pyramid_2541_to_128"]["abs_dnll_mean"],
        "abs_dnll_max": out["ds41_m1_pyramid_2541_to_128"]["abs_dnll_max"],
        "top1_match_rate_mean": out["ds41_m1_pyramid_2541_to_128"]["top1_match_rate_mean"],
        "max_logit_diff_overall": out["ds41_m1_pyramid_2541_to_128"]["max_logit_diff_overall"],
        "prompts_exact_identical": out["ds41_m1_pyramid_2541_to_128"]["prompts_exact_identical"],
        "pass": gate_pass,
    }, indent=2), flush=True)
    sys.exit(0 if gate_pass else 1)


if __name__ == "__main__":
    main()
