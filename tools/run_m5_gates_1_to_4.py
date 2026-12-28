#!/usr/bin/env python3
"""M5 Gates 1..4 Verification Suite (env -i PATH='' ds41-asm-server + m5_vl_core).

Produces 4 real ("synthetic": false) JSON originals under ./bench/results/m5/:
  1. m5_toolchain_and_zero_dep_audit.json   (G_M5_ZERO_TOOLCHAIN)
  2. m5_inc_tokenizer_parity_and_perf.json  (G_M5_INC_TOK)
  3. m5_dsml_sse_and_tool_eval.json         (G_M5_DSML_SSE)
  4. m5_vision_sentinel_and_vit.json        (G_M5_VISION_SENTINEL)

Supports M5_GATES=1,2,3,4 selective checkpointed execution.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_server_ctrl as ctrl

OUT_DIR = ctrl.M5_OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("M5_PORT", str(ctrl.TEST_PORT)))
BASE = f"http://127.0.0.1:{PORT}"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_preboot_audits() -> tuple[dict, dict]:
    """Run env -i PATH='' --self-check, --bench-inc-tok, ELF sm_120a & ldd audit on idle GPU."""
    env = ctrl.zero_path_env()
    # 1. --self-check under env -i PATH=""
    sc = subprocess.run(
        [ctrl.DS41_SERVER_BIN, "--self-check", "--model-dir", ctrl.MODEL_DIR],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    sc_json = json.loads(sc.stdout) if sc.returncode == 0 else {"pass": False, "rc": sc.returncode, "stderr": sc.stderr[-1000:]}

    # 2. --bench-inc-tok under env -i PATH=""
    bench_out = OUT_DIR / "m5_inc_tok_rust_bench.json"
    bt = subprocess.run(
        [
            ctrl.DS41_SERVER_BIN,
            "--bench-inc-tok",
            "--model-dir", ctrl.MODEL_DIR,
            "--bench-out", str(bench_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    bt_json = json.loads(bench_out.read_text(encoding="utf-8")) if bt.returncode == 0 and bench_out.is_file() else {"pass": False, "rc": bt.returncode, "stderr": bt.stderr[-1000:]}

    # 3. sm_120a ELF & stack/spill audit on libds41_asm.so
    so_path = Path(ctrl.DS41_ASM_LIB_DIR) / "libds41_asm.so"
    cuobj_bin = os.environ.get("CUOBJDUMP", "cuobjdump")
    elf_flags = []
    stack_spill_violations = []
    num_kernels = 0
    if Path(cuobj_bin).is_file() and so_path.is_file():
        r_elf = subprocess.run([cuobj_bin, "-elf", str(so_path)], capture_output=True, text=True, timeout=60)
        for m in re.finditer(r"flags\s*[:=]\s*(0x[0-9a-fA-F]+)", r_elf.stdout):
            elf_flags.append(m.group(1).lower())
        r_res = subprocess.run([cuobj_bin, "--dump-resource-usage", str(so_path)], capture_output=True, text=True, timeout=60)
        for line in r_res.stdout.splitlines():
            if "Function " in line:
                num_kernels += 1
            m_st = re.search(r"STACK:(\d+)", line)
            m_sp = re.search(r"SPILL:(\d+)", line)
            if (m_st and int(m_st.group(1)) > 0) or (m_sp and int(m_sp.group(1)) > 0):
                stack_spill_violations.append(line.strip())

    # 4. ldd zero-Python/zero-Torch audit
    ldd_audit = {}
    for label, path in [
        ("ds41-asm-server", ctrl.DS41_SERVER_BIN),
        ("libds41_rt_backend.so", ctrl.DS41_BACKEND_LIB),
        ("libds41_asm.so", str(so_path)),
    ]:
        r_ldd = subprocess.run(["ldd", path], env={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"]}, capture_output=True, text=True, timeout=15)
        libs = [ln.strip() for ln in r_ldd.stdout.splitlines() if ln.strip()]
        bad = [ln for ln in libs if any(x in ln.lower() for x in ("libpython", "libtorch", "librustc", "not found"))]
        ldd_audit[label] = {
            "path": path,
            "size_bytes": Path(path).stat().st_size,
            "sha256": sha256_file(Path(path)),
            "linked_libs": libs,
            "forbidden_or_missing": bad,
            "clean": len(bad) == 0,
        }

    # 5. Remote public-repo source SHA-256 manifest
    repo_root = Path(__file__).resolve().parents[1]
    src_hashes = {}
    if (repo_root / "CMakeLists.txt").is_file():
        src_hashes["CMakeLists.txt"] = sha256_file(repo_root / "CMakeLists.txt")
    for sub in ("include", "kernels_sm120", "csrc", "rust_gateway"):
        d = repo_root / sub
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and "target" not in p.parts and p.suffix in (".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".rs", ".toml", ".txt"):
                rel = str(p.relative_to(repo_root)).replace("\\", "/")
                src_hashes[rel] = sha256_file(p)

    preboot = {
        "self_check_zero_path": sc_json,
        "sm120a_elf_audit": {
            "lib_path": str(so_path),
            "elf_flags_unique": sorted(set(elf_flags)),
            "all_sm120a_0x6007802": bool(elf_flags) and all(f == "0x6007802" for f in elf_flags),
            "num_kernels": num_kernels,
            "stack_spill_violations": stack_spill_violations,
            "zero_stack_zero_spill": len(stack_spill_violations) == 0 and num_kernels > 0,
        },
        "ldd_audit": ldd_audit,
        "remote_source_sha256": src_hashes,
        "remote_source_count": len(src_hashes),
    }
    return preboot, bt_json


def run_gate1_live(proc, health: dict, boot_s: float, preboot: dict) -> dict:
    print("\n================ [M5 Gate 1] G_M5_ZERO_TOOLCHAIN (env -i PATH='') ================", flush=True)
    proc_audit = ctrl.verify_zero_path_process(proc.pid)
    _, _, models_resp = ctrl.http_json(f"{BASE}/v1/models")
    listed_ids = [m["id"] for m in models_resp.get("data", [])]
    expected_ids = ["DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017"]

    alias_checks = []
    for req_model, exp_echo in [
        ("DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214"),
        ("DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash"),
        ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1017"),
        ("auto", "DeepSeek-V4.1-Flash-1214"),
        ("DeepSeek-V4.1-Flash-1214[1m]", "DeepSeek-V4.1-Flash-1214"),
    ]:
        res = ctrl.http_sse_stream(
            f"{BASE}/v1/chat/completions",
            {
                "model": req_model,
                "messages": [{"role": "user", "content": "Reply with exactly one word: PONG"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "thinking_mode": "chat",
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        ok = (res["model"] == exp_echo) and ("PONG" in res["content"].upper())
        alias_checks.append({
            "requested_model": req_model,
            "expected_echo": exp_echo,
            "actual_echo": res["model"],
            "content": res["content"].strip(),
            "ttft_ms": res["ttft_ms"],
            "frontend_us": int(res["headers"].get("x-ds41-frontend-us", "0")),
            "pass": ok,
        })
        print(f"  alias {req_model:30s} -> echo={res['model']} content={res['content'].strip()!r} ttft={res['ttft_ms']}ms ok={ok}", flush=True)

    all_pass = (
        bool(preboot["self_check_zero_path"].get("pass"))
        and preboot["sm120a_elf_audit"]["all_sm120a_0x6007802"]
        and preboot["sm120a_elf_audit"]["zero_stack_zero_spill"]
        and all(v["clean"] for v in preboot["ldd_audit"].values())
        and proc_audit["path_is_empty"]
        and proc_audit["zero_toolchain_children"]
        and proc_audit["zero_python_or_torch_mapped"]
        and all(m in listed_ids for m in expected_ids)
        and all(a["pass"] for a in alias_checks)
        and bool(health.get("vision_enabled"))
    )
    out = {
        "gate": "G_M5_ZERO_TOOLCHAIN",
        "timestamp": now_iso(),
        "synthetic": False,
        "core_dir": ctrl.M5_VL_CORE,
        "boot_elapsed_s": boot_s,
        "health": health,
        "models_listed": listed_ids,
        "process_zero_path_audit": proc_audit,
        "alias_streaming_checks": alias_checks,
        "gpu_after_boot": ctrl.read_gpu_mem(),
        "meminfo_after_boot": ctrl.read_meminfo(),
        "vmlck_gib": round(ctrl.read_proc_vmlck_kb(proc.pid) / (1024 * 1024), 3),
        **preboot,
        "pass": all_pass,
    }
    (OUT_DIR / "m5_toolchain_and_zero_dep_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  => Gate 1 G_M5_ZERO_TOOLCHAIN PASS={all_pass}", flush=True)
    return out


def run_gate2_inc_tok(bt_json: dict) -> dict:
    print("\n================ [M5 Gate 2] G_M5_INC_TOK (100-Turn Parity + Live 1M+256 HTTP E2E) ================", flush=True)
    # Part A: 100-turn live HTTP /tokenize under PATH='' vs official Python encoding.py
    sys.path.insert(0, f"{ctrl.MODEL_DIR}/encoding")
    import encoding as official_enc
    from tokenizers import Tokenizer as HfTok

    from types import SimpleNamespace
    hf_tok = HfTok.from_file(f"{ctrl.MODEL_DIR}/tokenizer.json")
    hf_tok_wrap = SimpleNamespace(backend_tokenizer=hf_tok)
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file contents by path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        }
    ]
    msgs = [{"role": "developer", "content": "You are a precise systems engineering assistant."}]
    mismatches = 0
    first_mismatch = None
    turn_frontend_us = []
    hit_kinds = {}

    for t in range(1, 101):
        if t % 10 == 1:
            msgs.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}},
                    {"type": "text", "text": f"Turn {t}: Inspect image #{t} and report metrics alpha={t*7}."},
                ],
            })
        elif t % 5 == 0:
            msgs.append({
                "role": "user",
                "content": f"Turn {t}: Inspect /src/mod_{t}.rs line {t*13}.",
            })
        else:
            msgs.append({
                "role": "user",
                "content": f"Turn {t}: Compute checksum delta for segment {t} with 中文注释 & symbols <tag>.",
            })

        req_body = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": msgs,
            "tools": tools_schema,
            "thinking_mode": "thinking" if (t % 3 != 0) else "chat",
            "drop_thinking": True,
            "reasoning_effort": "high" if (t % 4 != 0) else "max",
        }
        # Official Python reference (encoding.py expects tools inside the developer/system message)
        py_msgs = [dict(m) for m in msgs]
        py_msgs[0] = {**py_msgs[0], "role": "system", "tools": tools_schema}
        py_prompt = official_enc.encode_messages(
            py_msgs,
            thinking_mode=req_body["thinking_mode"],
            drop_thinking=True,
            reasoning_effort=req_body["reasoning_effort"],
        )
        py_ids = official_enc.tokenize_prompt(py_prompt, hf_tok_wrap)

        _, _, rust_res = ctrl.http_json(f"{BASE}/tokenize", req_body)
        rs_ids = rust_res["tokens"]
        turn_frontend_us.append(int(rust_res.get("frontend_us", 0)))
        hk = rust_res.get("hit_kind", "unknown")
        hit_kinds[hk] = hit_kinds.get(hk, 0) + 1
        if rs_ids != py_ids:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = {"turn": t, "py_len": len(py_ids), "rs_len": len(rs_ids)}

        # Append assistant turn (with thinking & tool call on tool turns)
        if t % 5 == 0:
            msgs.append({
                "role": "assistant",
                "reasoning_content": f"Thinking step for turn {t} before calling read_file.",
                "content": f"Reading mod_{t}.rs",
                "tool_calls": [
                    {
                        "id": f"call_{t}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"/src/mod_{t}.rs", "limit": 120})},
                    }
                ],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": f"call_{t}",
                "content": json.dumps({"ok": True, "lines": 120, "crc": t * 997}),
            })
            msgs.append({
                "role": "assistant",
                "reasoning_content": f"Analyzed mod_{t}.rs.",
                "content": f"File mod_{t}.rs verified with crc={t*997}.",
            })
        else:
            msgs.append({
                "role": "assistant",
                "reasoning_content": f"Internal chain-of-thought for turn {t}.",
                "content": f"Result for turn {t}: delta={t*31}.",
            })

    print(f"  100-turn HTTP /tokenize parity vs official encoding.py: {100-mismatches}/100 (mismatches={mismatches}, hits={hit_kinds})", flush=True)

    # Part B: Live HTTP E2E 1M + 256 TTFT & gateway CPU
    ctrl.http_json(f"{BASE}/v1/cache/reset", {})
    corpus_paths = [
        Path(os.environ.get("DS41_CORPUS_DOCS", str(Path(__file__).resolve().parents[1] / "docs/01-ROOFLINE-AND-MEMORY-MAP.md"))),
        Path(os.environ.get("DS41_CORPUS_AGENT", str(Path(__file__).resolve().parents[1] / "docs/03-SM120-PTX-AND-ZEN4-KERNELS.md"))),
        Path(os.environ.get("DS41_CORPUS_ZH", str(Path(__file__).resolve().parents[1] / "README.md"))),
    ]
    raw_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in corpus_paths if p.is_file()]
    combined = "\n\n".join(raw_texts)
    # Build ~1,004,000-token unique real-corpus base prompt (zero exact duplicate chunks)
    base_tokens_target = 1_004_000
    chunk_chars = 16000
    pieces = []
    tok_est = 0
    idx = 0
    while tok_est < base_tokens_target:
        off = (idx * 7919) % max(1, len(combined) - chunk_chars)
        seg = f"\n### SECTION_{idx:05d} (offset={off})\n" + combined[off:off + chunk_chars]
        pieces.append(seg)
        tok_est += len(hf_tok.encode(seg, add_special_tokens=False).ids)
        idx += 1
    big_doc = "".join(pieces)
    actual_doc_toks = len(hf_tok.encode(big_doc, add_special_tokens=False).ids)
    print(f"  Built unique real-corpus 1M base document: {actual_doc_toks:,} tokens ({len(big_doc)/1e6:.2f} MB)", flush=True)

    # Construct raw JSON string so incremental turns preserve exact prefix bytes -> Tier-1 RawBlake3FastPath!
    msg0_json = json.dumps({"role": "user", "content": big_doc + "\n\nAcknowledge ingestion with READY."}, ensure_ascii=False)
    turn1_raw = (
        '{"model":"DeepSeek-V4.1-Flash-1214","thinking_mode":"chat","drop_thinking":true,'
        '"max_tokens":16,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true},'
        '"messages":[' + msg0_json + "]}"
    ).encode("utf-8")

    print("  Sending Live 1M Cold Prefill Turn 1 to ds41-asm-server...", flush=True)
    t1 = ctrl.http_sse_stream(f"{BASE}/v1/chat/completions", turn1_raw, timeout=600.0)
    t1_prompt_toks = (t1["usage"] or {}).get("prompt_tokens", actual_doc_toks)
    t1_cached = ((t1["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    t1_cold_tps = round(t1_prompt_toks / max(0.001, t1["ttft_ms"] / 1000.0), 1)
    print(f"  1M Cold Prefill Turn 1: prompt={t1_prompt_toks:,} cached={t1_cached} ttft={t1['ttft_ms']:.1f}ms ({t1_cold_tps} tok/s)", flush=True)

    # Build 3 consecutive +256-token incremental turns preserving exact prefix JSON bytes
    delta_words = (
        "Please analyze the architectural trade-offs across the sections ingested above, focusing on "
        "NUMA memory channel saturation, NVFP4 dequantization register pressure, asynchronous DMA ring "
        "overlap, speculative verification depth calibration, and deterministic prefix cache invariance "
        "under single-stream 1M context execution. Summarize the three highest-impact invariants concisely "
        "while citing section numbers, latency budgets, memory bandwidth envelopes, and cache line behavior "
        "across all eight NUMA domains, dual Optane embedding storage, and four PCIe 5.0 striped pools. "
    )
    # Pad/trim delta_words to ~250 tokens
    d_ids = hf_tok.encode(delta_words * 3, add_special_tokens=False).ids[:248]
    delta_text_base = hf_tok.decode(d_ids)

    asst_base_json = json.dumps({"role": "assistant", "content": t1["content"] or "READY."}, ensure_ascii=False)
    inc_runs = []
    for k in range(1, 6):
        usr_json = json.dumps({"role": "user", "content": f"Follow-up #{k}: {delta_text_base}"}, ensure_ascii=False)
        req_raw = (
            '{"model":"DeepSeek-V4.1-Flash-1214","thinking_mode":"chat","drop_thinking":true,'
            '"max_tokens":16,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true},'
            '"messages":[' + msg0_json + "," + asst_base_json + "," + usr_json + "]}"
        ).encode("utf-8")
        rk = ctrl.http_sse_stream(f"{BASE}/v1/chat/completions", req_raw, timeout=180.0)
        u = rk["usage"] or {}
        pt = u.get("prompt_tokens", 0)
        ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        fe_us = int(rk["headers"].get("x-ds41-frontend-us", "0"))
        hk = rk["headers"].get("x-ds41-inc-tok-hit", "unknown")
        inc_runs.append({
            "turn": k + 1,
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "delta_tokens": pt - ct,
            "client_e2e_ttft_ms": rk["ttft_ms"],
            "gateway_frontend_ms": round(fe_us / 1000.0, 3),
            "inc_tok_hit": hk,
            "reused_header_tokens": int(rk["headers"].get("x-ds41-reused-tokens", "0")),
        })
        last_reply = rk["content"] or f"Summary {k}."
        print(
            f"  1M+256 Inc Turn {k+1}: prompt={pt:,} cached={ct:,} delta={pt-ct} "
            f"e2e_ttft={rk['ttft_ms']:.2f}ms fe_cpu={fe_us/1000.0:.3f}ms hit={hk}",
            flush=True,
        )

    med_ttft = round(st.median([r["client_e2e_ttft_ms"] for r in inc_runs]), 3)
    med_fe_ms = round(st.median([r["gateway_frontend_ms"] for r in inc_runs]), 3)
    rust_p50_ms = float(bt_json.get("perf_1m_plus_256", {}).get("frontend_total_cpu_p50_ms", 999.0))
    all_pass = (
        mismatches == 0
        and rust_p50_ms <= 3.0
        and med_fe_ms <= 3.0
        and med_ttft <= 568.2
        and all(r["cached_tokens"] >= 1_000_000 for r in inc_runs)
    )
    out = {
        "gate": "G_M5_INC_TOK",
        "timestamp": now_iso(),
        "synthetic": False,
        "http_100turn_parity_vs_official_encoding_py": {
            "turns": 100,
            "mismatches": mismatches,
            "first_mismatch": first_mismatch,
            "hit_kinds": hit_kinds,
            "frontend_us_p50": round(st.median(turn_frontend_us), 2),
            "pass": mismatches == 0,
        },
        "rust_bench_1m_plus_256": bt_json,
        "live_http_1m_cold_and_inc_e2e": {
            "cold_1m": {
                "prompt_tokens": t1_prompt_toks,
                "cached_tokens": t1_cached,
                "client_e2e_ttft_ms": t1["ttft_ms"],
                "prefill_tok_s": t1_cold_tps,
            },
            "inc_1m_plus_256_runs": inc_runs,
            "median_client_e2e_ttft_ms": med_ttft,
            "gate_ttft_ms_max": 568.2,
            "median_gateway_frontend_ms": med_fe_ms,
            "gate_frontend_ms_max": 3.0,
            "pass": (med_ttft <= 568.2) and (med_fe_ms <= 3.0) and all(r["cached_tokens"] >= 1_000_000 for r in inc_runs),
        },
        "pass": all_pass,
    }
    (OUT_DIR / "m5_inc_tokenizer_parity_and_perf.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  => Gate 2 G_M5_INC_TOK PASS={all_pass} (rust_p50={rust_p50_ms}ms, live_fe={med_fe_ms}ms, 1M+256_ttft={med_ttft}ms)", flush=True)
    return out


def run_gate3_dsml_and_9_eval() -> dict:
    print("\n================ [M5 Gate 3] G_M5_DSML_SSE (Zero-Buffer <1ms Flush + 9/9 Eval) ================", flush=True)
    ctrl.http_json(f"{BASE}/v1/cache/reset", {})
    cases = []

    # 1. Multi-parameter streaming <｜DSML｜> tool call verifying immediate flush BEFORE later params finish
    tools_deploy = [{
        "type": "function",
        "function": {
            "name": "create_deployment_plan",
            "description": "Create a deployment plan with all four required fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {"type": "string"},
                    "region": {"type": "string"},
                    "replicas": {"type": "integer"},
                    "notes": {"type": "string"},
                },
                "required": ["service_name", "region", "replicas", "notes"],
            },
        },
    }]
    r1 = ctrl.http_sse_stream(
        f"{BASE}/v1/chat/completions",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [
                {"role": "system", "content": "Always call the requested tool directly with exact parameter values."},
                {"role": "user", "content": "Call create_deployment_plan with service_name='payments-api', region='us-west-2', replicas=6, and notes='Detailed canary rollout plan with 10 percent initial traffic split, automated latency rollback thresholds, and zero-downtime blue-green verification across availability zones'."},
            ],
            "tools": tools_deploy,
            "temperature": 0.0,
            "max_tokens": 256,
            "thinking_mode": "chat",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    arg_events = [e for e in r1["tool_events"] if (e["tool_calls"][0].get("function") or {}).get("arguments")]
    assembled_args = "".join((e["tool_calls"][0].get("function") or {}).get("arguments", "") for e in arg_events)
    parsed1 = {}
    try:
        parsed1 = json.loads(assembled_args)
    except Exception:
        pass
    span_ms = round((arg_events[-1]["t_ms"] - arg_events[0]["t_ms"]), 3) if len(arg_events) >= 2 else 0.0
    c1_ok = (
        r1["finish_reason"] == "tool_calls"
        and parsed1.get("service_name") == "payments-api"
        and parsed1.get("region") == "us-west-2"
        and parsed1.get("replicas") == 6
        and len(arg_events) >= 3
        and span_ms > 5.0
    )
    cases.append({
        "id": "1_dsml_stream_multiparam_zero_buffer",
        "pass": c1_ok,
        "finish_reason": r1["finish_reason"],
        "num_arg_sse_frames": len(arg_events),
        "first_param_sse_ms": arg_events[0]["t_ms"] if arg_events else None,
        "last_param_sse_ms": arg_events[-1]["t_ms"] if arg_events else None,
        "stream_spread_ms": span_ms,
        "parsed_args": parsed1,
    })
    print(f"  [1/9] dsml_stream_multiparam ok={c1_ok} frames={len(arg_events)} spread={span_ms}ms args={parsed1}", flush=True)

    # 2. Parallel 2-tool streaming call
    tools_par = [
        {
            "type": "function",
            "function": {
                "name": "get_cpu_temp",
                "description": "Read CPU temperature for a socket ID.",
                "parameters": {"type": "object", "properties": {"socket": {"type": "integer"}}, "required": ["socket"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_gpu_mem",
                "description": "Read GPU memory usage for a GPU index.",
                "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}}, "required": ["gpu_id"]},
            },
        },
    ]
    r2 = ctrl.http_sse_stream(
        f"{BASE}/v1/chat/completions",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [
                {"role": "user", "content": "Call BOTH get_cpu_temp(socket=0) and get_gpu_mem(gpu_id=0) in parallel right now."},
            ],
            "tools": tools_par,
            "temperature": 0.0,
            "max_tokens": 256,
            "thinking_mode": "chat",
            "stream": True,
        },
    )
    by_idx = {}
    for e in r2["tool_events"]:
        tc = e["tool_calls"][0]
        idx = tc.get("index", 0)
        entry = by_idx.setdefault(idx, {"name": "", "args": ""})
        fn = tc.get("function") or {}
        if fn.get("name"):
            entry["name"] = fn["name"]
        if fn.get("arguments"):
            entry["args"] += fn["arguments"]
    names2 = {v["name"] for v in by_idx.values()}
    c2_ok = r2["finish_reason"] == "tool_calls" and names2 == {"get_cpu_temp", "get_gpu_mem"}
    cases.append({"id": "2_dsml_stream_parallel_2tools", "pass": c2_ok, "calls": by_idx})
    print(f"  [2/9] dsml_parallel_2tools ok={c2_ok} calls={by_idx}", flush=True)

    # 3. Multi-turn tool call -> tool result -> final synthesis
    tools_calc = [{
        "type": "function",
        "function": {
            "name": "compute_compound",
            "description": "Compute compound interest amount.",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {"type": "number"},
                    "rate": {"type": "number"},
                    "years": {"type": "integer"},
                },
                "required": ["principal", "rate", "years"],
            },
        },
    }]
    m3 = [{"role": "user", "content": "Use compute_compound to calculate 10000 at rate 0.08 for 5 years."}]
    _, _, r3a = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": m3,
        "tools": tools_calc,
        "temperature": 0.0,
        "max_tokens": 200,
        "thinking_mode": "chat",
        "stream": False,
    })
    tcs3 = r3a["choices"][0]["message"].get("tool_calls") or []
    c3_ok = False
    r3b_text = ""
    if tcs3:
        tc0 = tcs3[0]
        m3.append(r3a["choices"][0]["message"])
        m3.append({"role": "tool", "tool_call_id": tc0["id"], "content": json.dumps({"final_amount": 14693.28})})
        _, _, r3b = ctrl.http_json(f"{BASE}/v1/chat/completions", {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": m3,
            "tools": tools_calc,
            "temperature": 0.0,
            "max_tokens": 128,
            "thinking_mode": "chat",
            "stream": False,
        })
        r3b_text = r3b["choices"][0]["message"].get("content") or ""
        c3_ok = ("14693.28" in r3b_text.replace(",", ""))
    cases.append({"id": "3_dsml_multiturn_tool_loop", "pass": c3_ok, "turn1_calls": tcs3, "turn2_reply": r3b_text})
    print(f"  [3/9] dsml_multiturn_loop ok={c3_ok} reply={r3b_text[:100]!r}", flush=True)

    # 4. Non-streaming tool call
    _, _, r4 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "Call get_gpu_mem with gpu_id=0."}],
        "tools": tools_par,
        "temperature": 0.0,
        "max_tokens": 128,
        "thinking_mode": "chat",
        "stream": False,
    })
    tc4 = (r4["choices"][0]["message"].get("tool_calls") or [])
    c4_ok = (
        r4["choices"][0]["finish_reason"] == "tool_calls"
        and len(tc4) == 1
        and tc4[0]["function"]["name"] == "get_gpu_mem"
        and json.loads(tc4[0]["function"]["arguments"]).get("gpu_id") == 0
    )
    cases.append({"id": "4_dsml_nonstream_tool", "pass": c4_ok, "tool_calls": tc4})
    print(f"  [4/9] dsml_nonstream ok={c4_ok}", flush=True)

    # 5. Deep reasoning math (thinking_mode=thinking)
    _, _, r5 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": "Compute the last two digits of 17^23 (i.e. 17^23 mod 100). End with 'ANSWER: <number>'."}],
        "temperature": 0.0,
        "max_tokens": 1024,
        "thinking_mode": "thinking",
        "stream": False,
    })
    m5 = r5["choices"][0]["message"]
    rc5 = m5.get("reasoning_content") or ""
    ct5 = m5.get("content") or ""
    c5_ok = bool(rc5.strip()) and bool(re.search(r"\b13\b", ct5))
    cases.append({"id": "5_reasoning_modular_math", "pass": c5_ok, "reasoning_chars": len(rc5), "content": ct5[-200:]})
    print(f"  [5/9] reasoning_math ok={c5_ok} rc_len={len(rc5)} ans={ct5[-80:]!r}", flush=True)

    # 6. Algorithmic coding task (executed with unit tests)
    _, _, r6 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] integer intervals and returns them sorted. Output ONLY a ```python code block."}],
        "temperature": 0.0,
        "max_tokens": 512,
        "thinking_mode": "chat",
        "stream": False,
    })
    ct6 = r6["choices"][0]["message"].get("content") or ""
    m_code = re.search(r"```(?:python)?\s*(.*?)```", ct6, re.S)
    code6 = m_code.group(1) if m_code else ct6
    c6_ok = False
    c6_err = None
    try:
        ns = {}
        exec(code6, ns)
        fn = ns["merge_intervals"]
        norm = lambda res: [[a, b] for a, b in res]
        assert norm(fn([])) == [], f"empty: {fn([])}"
        assert norm(fn([[1, 3], [2, 6], [8, 10], [15, 18]])) == [[1, 6], [8, 10], [15, 18]], f"basic: {fn([[1, 3], [2, 6], [8, 10], [15, 18]])}"
        assert norm(fn([[5, 7], [1, 4], [4, 5]])) == [[1, 7]], f"touch: {fn([[5, 7], [1, 4], [4, 5]])}"
        assert norm(fn([[1, 10], [2, 3], [4, 5]])) == [[1, 10]], f"nested: {fn([[1, 10], [2, 3], [4, 5]])}"
        c6_ok = True
    except Exception as e:
        c6_err = f"{type(e).__name__}: {e} | code={code6[:240]!r}" 
    cases.append({"id": "6_coding_exec_merge_intervals", "pass": c6_ok, "error": c6_err})
    print(f"  [6/9] coding_exec ok={c6_ok} err={c6_err}", flush=True)

    # 7. Logic constraint puzzle
    _, _, r7 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": "Alice, Bob, and Carol live in Paris, Tokyo, and Rome (one each). Alice does not live in Paris or Tokyo. Bob does not live in Tokyo. Who lives in Tokyo? Reply with ONLY the person's name."}],
        "temperature": 0.0,
        "max_tokens": 512,
        "thinking_mode": "thinking",
        "stream": False,
    })
    ct7 = r7["choices"][0]["message"].get("content") or ""
    c7_ok = "carol" in ct7.lower()
    cases.append({"id": "7_logic_deduction", "pass": c7_ok, "content": ct7.strip()})
    print(f"  [7/9] logic_deduction ok={c7_ok} content={ct7.strip()!r}", flush=True)

    # 8. OpenAI /v1/responses non-streaming
    _, _, r8 = ctrl.http_json(f"{BASE}/v1/responses", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "instructions": "Be terse.",
        "input": "What is 144 divided by 12? Answer with digits only.",
        "temperature": 0.0,
        "max_output_tokens": 32,
        "thinking_mode": "chat",
        "stream": False,
    })
    c8_ok = (
        r8.get("object") == "response"
        and r8.get("status") == "completed"
        and "12" in str(r8.get("output_text", ""))
    )
    cases.append({"id": "8_responses_api_nonstream", "pass": c8_ok, "output_text": r8.get("output_text")})
    print(f"  [8/9] responses_nonstream ok={c8_ok} out={r8.get('output_text')!r}", flush=True)

    # 9. OpenAI /v1/responses streaming
    r9 = ctrl.http_sse_stream(f"{BASE}/v1/responses", {
        "model": "DeepSeek-V4.1-Flash",
        "input": "What is the chemical symbol for Gold? Reply with the symbol only.",
        "temperature": 0.0,
        "max_output_tokens": 32,
        "thinking_mode": "chat",
        "stream": True,
    })
    ev_names9 = [e["event"] for e in r9["raw_sse_events"]]
    out_txt9 = ""
    for e in r9["raw_sse_events"]:
        if e["event"] == "response.output_text.delta":
            out_txt9 += e["data"].get("delta", "")
    c9_ok = (
        "response.created" in ev_names9
        and "response.completed" in ev_names9
        and "Au" in out_txt9
    )
    cases.append({"id": "9_responses_api_stream", "pass": c9_ok, "events": ev_names9, "output_text": out_txt9.strip()})
    print(f"  [9/9] responses_stream ok={c9_ok} events={ev_names9} out={out_txt9.strip()!r}", flush=True)

    _, _, metrics = ctrl.http_json(f"{BASE}/metrics?format=json")
    dsml_m = metrics.get("dsml_sse", {})
    p99_us = float(dsml_m.get("param_close_to_sse_us_p99", 999999.0))
    max_us = float(dsml_m.get("param_close_to_sse_us_max", 999999.0))
    passed_count = sum(1 for c in cases if c["pass"])
    all_pass = (passed_count == 9) and (dsml_m.get("params_flushed", 0) >= 4) and (p99_us < 1000.0) and (max_us < 1000.0)
    out = {
        "gate": "G_M5_DSML_SSE",
        "timestamp": now_iso(),
        "synthetic": False,
        "passed_cases": passed_count,
        "total_cases": len(cases),
        "dsml_param_close_to_sse_us": dsml_m,
        "gate_flush_us_max": 1000.0,
        "cases": cases,
        "pass": all_pass,
    }
    (OUT_DIR / "m5_dsml_sse_and_tool_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  => Gate 3 G_M5_DSML_SSE PASS={all_pass} ({passed_count}/9, dsml_flush_p99={p99_us}us, max={max_us}us)", flush=True)
    return out


def _img_to_data_url(img, fmt: str = "PNG", **save_kwargs) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _load_font(size: int):
    from PIL import ImageFont
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def run_gate4_vision() -> dict:
    print("\n================ [M5 Gate 4] G_M5_VISION_SENTINEL (6/6 32L ViT QA + 65-Turn Sentinel) ================", flush=True)
    from PIL import Image, ImageDraw

    ctrl.http_json(f"{BASE}/v1/cache/reset", {})
    f_lg = _load_font(44)
    f_md = _load_font(28)
    f_sm = _load_font(22)

    qa_cases = []

    # 1. Shapes & colors
    im1 = Image.new("RGB", (640, 320), (255, 255, 255))
    d = ImageDraw.Draw(im1)
    d.ellipse([40, 80, 180, 220], fill=(220, 20, 20))
    d.rectangle([250, 80, 390, 220], fill=(20, 60, 220))
    d.polygon([(530, 80), (460, 220), (600, 220)], fill=(20, 170, 40))
    u1 = _img_to_data_url(im1, "PNG")
    _, _, r1 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u1}},
            {"type": "text", "text": "List the three shapes from left to right along with their exact colors."},
        ]}],
        "temperature": 0.0, "max_tokens": 128, "thinking_mode": "chat",
    })
    t1 = (r1["choices"][0]["message"].get("content") or "").lower()
    ok1 = all(w in t1 for w in ("red", "circle", "blue", "square", "green", "triangle"))
    qa_cases.append({"id": "1_shapes_and_colors", "pass": ok1, "reply": r1["choices"][0]["message"].get("content")})
    print(f"  [ViT 1/6] shapes_colors ok={ok1} reply={t1[:90]!r}", flush=True)

    # 2. OCR Banner
    im2 = Image.new("RGB", (760, 220), (250, 250, 250))
    d = ImageDraw.Draw(im2)
    d.rectangle([20, 20, 740, 200], outline=(10, 10, 10), width=4)
    d.text((60, 80), "TOKEN: DS41-ASM-M5-7842", fill=(10, 10, 10), font=f_lg)
    u2 = _img_to_data_url(im2, "PNG")
    _, _, r2 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u2}},
            {"type": "text", "text": "Transcribe the exact token string shown in this image."},
        ]}],
        "temperature": 0.0, "max_tokens": 64, "thinking_mode": "chat",
    })
    t2 = r2["choices"][0]["message"].get("content") or ""
    ok2 = "DS41-ASM-M5-7842" in t2
    qa_cases.append({"id": "2_ocr_token_code", "pass": ok2, "reply": t2})
    print(f"  [ViT 2/6] ocr_code ok={ok2} reply={t2[:90]!r}", flush=True)

    # 3. Bar chart
    im3 = Image.new("RGB", (700, 420), (255, 255, 255))
    d = ImageDraw.Draw(im3)
    d.text((220, 18), "Benchmark Scores", fill=(0, 0, 0), font=f_md)
    bars = [("Alpha", 35, (70, 130, 180)), ("Beta", 92, (220, 80, 40)), ("Gamma", 58, (60, 170, 90))]
    for i, (lbl, val, col) in enumerate(bars):
        x0 = 100 + i * 200
        h = int(val * 2.6)
        d.rectangle([x0, 340 - h, x0 + 90, 340], fill=col)
        d.text((x0 + 20, 340 - h - 34), str(val), fill=(0, 0, 0), font=f_md)
        d.text((x0 + 8, 352), lbl, fill=(0, 0, 0), font=f_md)
    u3 = _img_to_data_url(im3, "PNG")
    _, _, r3 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u3}},
            {"type": "text", "text": "Which bar is the tallest and what is its numeric value?"},
        ]}],
        "temperature": 0.0, "max_tokens": 96, "thinking_mode": "chat",
    })
    t3 = r3["choices"][0]["message"].get("content") or ""
    ok3 = ("beta" in t3.lower()) and ("92" in t3)
    qa_cases.append({"id": "3_bar_chart_reading", "pass": ok3, "reply": t3})
    print(f"  [ViT 3/6] bar_chart ok={ok3} reply={t3[:90]!r}", flush=True)

    # 4. Code bug screenshot (JPEG)
    im4 = Image.new("RGB", (760, 280), (24, 28, 36))
    d = ImageDraw.Draw(im4)
    code_lines = [
        "def sum_even(nums):",
        "    total = 0",
        "    for n in nums:",
        "        if n % 2 == 1:",
        "            total += n",
        "    return total",
    ]
    for i, ln in enumerate(code_lines):
        d.text((32, 24 + i * 38), ln, fill=(235, 240, 245), font=f_md)
    u4 = _img_to_data_url(im4, "JPEG", quality=95)
    _, _, r4 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u4}},
            {"type": "text", "text": "Identify the bug in the Python function shown in this screenshot."},
        ]}],
        "temperature": 0.0, "max_tokens": 160, "thinking_mode": "chat",
    })
    t4 = r4["choices"][0]["message"].get("content") or ""
    ok4 = ("% 2 == 1" in t4 or "odd" in t4.lower()) and ("% 2 == 0" in t4 or "even" in t4.lower())
    qa_cases.append({"id": "4_code_screenshot_jpeg", "pass": ok4, "reply": t4})
    print(f"  [ViT 4/6] code_bug_jpeg ok={ok4} reply={t4[:90]!r}", flush=True)

    # 5. Multi-image comparison (2 images in 1 turn)
    im5a = Image.new("RGB", (400, 260), (255, 255, 255))
    d = ImageDraw.Draw(im5a)
    d.ellipse([60, 80, 160, 180], fill=(220, 30, 30))
    d.ellipse([220, 80, 320, 180], fill=(220, 30, 30))
    im5b = Image.new("RGB", (400, 260), (255, 255, 255))
    d = ImageDraw.Draw(im5b)
    for j in range(4):
        x0 = 20 + j * 92
        d.rectangle([x0, 90, x0 + 70, 160], fill=(30, 70, 220))
    u5a = _img_to_data_url(im5a, "PNG")
    u5b = _img_to_data_url(im5b, "PNG")
    _, _, r5 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u5a}},
            {"type": "image_url", "image_url": {"url": u5b}},
            {"type": "text", "text": "Between Image 1 and Image 2, which image contains more shapes, how many shapes does it have, and what color are they?"},
        ]}],
        "temperature": 0.0, "max_tokens": 128, "thinking_mode": "chat",
    })
    t5 = (r5["choices"][0]["message"].get("content") or "").lower()
    ok5 = ("2" in t5 or "second" in t5) and ("4" in t5 or "four" in t5) and ("blue" in t5)
    qa_cases.append({"id": "5_multi_image_compare", "pass": ok5, "reply": r5["choices"][0]["message"].get("content")})
    print(f"  [ViT 5/6] multi_image ok={ok5} reply={t5[:90]!r}", flush=True)

    # 6. Structured KPI table
    im6 = Image.new("RGB", (720, 300), (255, 255, 255))
    d = ImageDraw.Draw(im6)
    rows = [
        ("Server", "Latency", "Status"),
        ("Node-A", "12 ms", "OK"),
        ("Node-B", "89 ms", "WARN"),
        ("Node-C", "4 ms", "OK"),
    ]
    for r_i, (c1, c2, c3) in enumerate(rows):
        y = 30 + r_i * 62
        d.rectangle([30, y, 690, y + 58], outline=(80, 80, 80), width=2)
        col = (200, 30, 30) if c3 == "WARN" else (10, 10, 10)
        d.text((55, y + 14), c1, fill=col, font=f_md)
        d.text((290, y + 14), c2, fill=col, font=f_md)
        d.text((510, y + 14), c3, fill=col, font=f_md)
    u6 = _img_to_data_url(im6, "PNG")
    _, _, r6 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u6}},
            {"type": "text", "text": "Which server has status WARN and what is its latency?"},
        ]}],
        "temperature": 0.0, "max_tokens": 96, "thinking_mode": "chat",
    })
    t6 = r6["choices"][0]["message"].get("content") or ""
    ok6 = ("Node-B" in t6) and ("89" in t6)
    qa_cases.append({"id": "6_kpi_table_reading", "pass": ok6, "reply": t6})
    print(f"  [ViT 6/6] kpi_table ok={ok6} reply={t6[:90]!r}", flush=True)

    # Part B: Re-encoded container invariance test (compress_level=1 vs compress_level=9 -> DIFFERENT base64, SAME canonical RGB -> 0 false invalidations!)
    ctrl.http_json(f"{BASE}/v1/cache/reset", {})
    u_fast = _img_to_data_url(im3, "PNG", compress_level=1)
    u_best = _img_to_data_url(im3, "PNG", compress_level=9)
    assert u_fast != u_best, "PNG compress_level=1 and 9 should produce different base64 payloads"
    _, h_re1, re1 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u_fast}},
            {"type": "text", "text": "Remember this chart. Reply OK."},
        ]}],
        "temperature": 0.0, "max_tokens": 12, "thinking_mode": "chat",
    })
    re1_reply = re1["choices"][0]["message"].get("content") or "OK"
    _, h_re2, re2 = ctrl.http_json(f"{BASE}/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": u_best}},
                {"type": "text", "text": "Remember this chart. Reply OK."},
            ]},
            {"role": "assistant", "content": re1_reply},
            {"role": "user", "content": "What was the value of Beta in the chart above?"},
        ],
        "temperature": 0.0, "max_tokens": 24, "thinking_mode": "chat",
    })
    re2_cached = (re2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    re2_sent_hits = int(h_re2.get("x-ds41-sentinel-hits", "0"))
    reencode_ok = (re2_cached > 0) and (re2_sent_hits >= 1) and ("92" in (re2["choices"][0]["message"].get("content") or ""))
    print(f"  Re-encode invariance (PNG lvl1 vs lvl9, diff_b64=True): cached_tokens={re2_cached} sentinel_hits={re2_sent_hits} ok={reencode_ok}", flush=True)

    # Part C: 65-turn multimodal long session verifying 0 false prefix invalidations!
    ctrl.http_json(f"{BASE}/v1/cache/reset", {})
    imgs_cycle = [u1, u2, u3, u6]
    msgs_65 = []
    false_inval = 0
    prev_prompt_tokens = 0
    turn_stats = []
    for turn in range(1, 66):
        if turn in (1, 16, 31, 46):
            img_u = imgs_cycle[(turn - 1) // 15]
            msgs_65.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_u}},
                {"type": "text", "text": f"Turn {turn}: Register visual checkpoint #{turn}. Reply ACK-{turn}."},
            ]})
        else:
            msgs_65.append({"role": "user", "content": f"Turn {turn}: Confirm session continuity step {turn}. Reply ACK-{turn}."})

        t0 = time.perf_counter()
        _, hdrs, resp = ctrl.http_json(f"{BASE}/v1/chat/completions", {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": msgs_65,
            "temperature": 0.0,
            "max_tokens": 12,
            "thinking_mode": "chat",
        })
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        u = resp["usage"]
        pt = u["prompt_tokens"]
        ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        sh = int(hdrs.get("x-ds41-sentinel-hits", "0"))
        if turn > 1:
            # Must reuse at least (prev_prompt_tokens - 32) so Turn-1..prev images were NEVER invalidated!
            if ct < max(1, prev_prompt_tokens - 64):
                false_inval += 1
        turn_stats.append({"turn": turn, "prompt_tokens": pt, "cached_tokens": ct, "sentinel_hits": sh, "lat_ms": lat_ms})
        prev_prompt_tokens = pt
        msgs_65.append({"role": "assistant", "content": resp["choices"][0]["message"].get("content") or f"ACK-{turn}"})

    qa_passed = sum(1 for c in qa_cases if c["pass"])
    all_pass = (qa_passed == 6) and reencode_ok and (false_inval == 0)
    out = {
        "gate": "G_M5_VISION_SENTINEL",
        "timestamp": now_iso(),
        "synthetic": False,
        "vit_qa_passed": qa_passed,
        "vit_qa_total": len(qa_cases),
        "vit_qa_cases": qa_cases,
        "reencode_container_invariance": {
            "png_lvl1_b64_len": len(u_fast),
            "png_lvl9_b64_len": len(u_best),
            "base64_changed": u_fast != u_best,
            "turn2_cached_tokens": re2_cached,
            "turn2_sentinel_hits": re2_sent_hits,
            "turn2_reply": re2["choices"][0]["message"].get("content"),
            "pass": reencode_ok,
        },
        "multimodal_65turn_session": {
            "total_turns": 65,
            "images_injected": 4,
            "false_prefix_invalidations": false_inval,
            "final_prompt_tokens": turn_stats[-1]["prompt_tokens"],
            "final_cached_tokens": turn_stats[-1]["cached_tokens"],
            "median_continuation_ms": round(st.median([x["lat_ms"] for x in turn_stats[1:]]), 2),
            "sample_turns": [turn_stats[0], turn_stats[1], turn_stats[15], turn_stats[30], turn_stats[45], turn_stats[-1]],
            "pass": false_inval == 0,
        },
        "pass": all_pass,
    }
    (OUT_DIR / "m5_vision_sentinel_and_vit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  => Gate 4 G_M5_VISION_SENTINEL PASS={all_pass} (ViT {qa_passed}/6, reencode={reencode_ok}, 65-turn false_inval={false_inval})", flush=True)
    return out


def main() -> int:
    want = {int(x) for x in os.environ.get("M5_GATES", "1,2,3,4").split(",") if x.strip()}
    print(f"[M5] Running Gates {sorted(want)} on {ctrl.M5_VL_CORE} (port {PORT})", flush=True)
    ctrl.apply_os_scheme_b(True)

    preboot, bt_json = run_preboot_audits() if (1 in want or 2 in want) else ({}, {})
    if 2 in want and not bt_json:
        bt_path = OUT_DIR / "m5_inc_tok_rust_bench.json"
        if bt_path.is_file():
            bt_json = json.loads(bt_path.read_text(encoding="utf-8"))

    proc, log_f, health, boot_s = ctrl.start_ds41_server(
        port=PORT,
        core_dir=ctrl.M5_VL_CORE,
        hot_slots=61,
        host_kv_gib=16.0,
        engram_cache_gib=16.0,
        dyn_swaps=3,
        prestash_k=2,
        lanes_per_node=14,
        enable_vision=True,
        log_path=OUT_DIR / "ds41_gates1_4.log",
    )
    summary = {}
    try:
        if 1 in want:
            summary["G_M5_ZERO_TOOLCHAIN"] = run_gate1_live(proc, health, boot_s, preboot)["pass"]
        if 2 in want:
            summary["G_M5_INC_TOK"] = run_gate2_inc_tok(bt_json)["pass"]
        if 3 in want:
            summary["G_M5_DSML_SSE"] = run_gate3_dsml_and_9_eval()["pass"]
        if 4 in want:
            summary["G_M5_VISION_SENTINEL"] = run_gate4_vision()["pass"]
    finally:
        ctrl.stop_ds41_server(proc, log_f)
        ctrl.apply_os_scheme_b(False)

    print(f"\n[M5] Gates 1..4 summary: {json.dumps(summary)}", flush=True)
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
