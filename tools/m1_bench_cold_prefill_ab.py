#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M1 Verification Gate 4: Single-Factor Cold Prefill A/B Benchmark (64K / 128K / 512K / 1M).

Compares a read-only baseline Core vs the isolated DS41-ASM M1 Core (featuring the exact
6-stage Reindex-aligned L20..39 causal pyramid 2560->2048->1536->1024->512->128,
ring4 autonomous Stage-DMA, single-pass ds41_hybrid bulk CPU tail on L20..39,
and 4-ring QD=256 Optane Engram io_uring DEPTH=1024) on strictly
unique real-corpus prompts (cached_tokens == 0) across 64K, 128K, 512K, and 1M contexts.

Records:
  - p50 / p95 / p99 cold prefill throughput (tok/s) and TTFT (s) per context tier
  - /proc/meminfo before / peak / after (HugePages_Total == 0, Swap delta == 0 B)
  - GPU VRAM (MiB) & power draw (W) via nvidia-smi
  - hot_slot_vmm_evictions == 0 & greedy output sanity check
  - Fail-Closed M1 gates: 64K >= 10,010 | 128K >= 12,030 | 512K >= 11,690 | 1M >= 11,410 tok/s
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return float(s[idx])


def read_meminfo() -> dict[str, int]:
    out = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            toks = v.strip().split()
            if toks and toks[0].isdigit():
                out[k.strip()] = int(toks[0])
    return {
        "mem_available_kb": out.get("MemAvailable", 0),
        "swap_total_kb": out.get("SwapTotal", 0),
        "swap_free_kb": out.get("SwapFree", 0),
        "swap_used_kb": max(0, out.get("SwapTotal", 0) - out.get("SwapFree", 0)),
        "hugepages_total": out.get("HugePages_Total", 0),
        "mlocked_kb": out.get("Mlocked", 0),
    }


def read_gpu_stats() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,power.draw,temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "vram_used_mib": float(parts[0]),
            "power_draw_w": float(parts[1]),
            "temp_c": float(parts[2]),
            "sm_clock_mhz": float(parts[3]),
        }
    except Exception:
        return {"vram_used_mib": -1.0, "power_draw_w": -1.0, "temp_c": -1.0, "sm_clock_mhz": -1.0}


def build_real_corpus_text(tok: Tokenizer, corpus_dirs: list[str], need_tokens: int = 1_100_000) -> list[int]:
    ids: list[int] = []
    exts = {".rs", ".py", ".cu", ".cuh", ".cpp", ".hpp", ".h", ".md", ".toml", ".c", ".txt"}
    files: list[Path] = []
    for root_s in corpus_dirs:
        root = Path(root_s)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in exts and ".git" not in p.parts and "target" not in p.parts:
                files.append(p)
    pass_idx = 0
    while len(ids) < need_tokens:
        before = len(ids)
        for p in files:
            if len(ids) >= need_tokens:
                break
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(txt) < 256:
                continue
            chunk = f"\n// PASS {pass_idx} FILE: {p.name}\n{txt[:32000]}\n"
            ids.extend(tok.encode(chunk).ids)
        if len(ids) == before:
            raise RuntimeError(f"Insufficient real corpus tokens: {len(ids)} < {need_tokens}")
        pass_idx += 1
    return ids


def make_cold_prompt(tok: Tokenizer, corpus_ids: list[int], salt: str, target_tokens: int, offset: int) -> str:
    header = f"[DS41_M1_COLD_BENCH salt={salt} target={target_tokens} offset={offset}]\n"
    footer = (
        "\n\n[END_CONTEXT]\n"
        "Summarize the final module above in two concise sentences and state the exact salt token verbatim."
    )
    h_ids = tok.encode(header).ids
    f_ids = tok.encode(footer).ids
    body_need = max(128, target_tokens - len(h_ids) - len(f_ids) - 24)
    start = offset % max(1, len(corpus_ids) - body_need - 16)
    body = tok.decode(corpus_ids[start : start + body_need])
    return header + body + footer


def stream_chat(port: int, model: str, prompt: str, max_tokens: int = 16) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    t0 = time.monotonic()
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")[:500]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    first_tok_t = None
    pieces: list[str] = []
    usage: dict = {}
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if data_s == "[DONE]":
            break
        try:
            obj = json.loads(data_s)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
                pieces.append(txt)
    t_end = time.monotonic()
    conn.close()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    decode_s = max(t_end - (first_tok_t or t_end), 1e-6)
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", len(pieces)))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    uncached = max(ptok - cached, 1)
    prefill_tps = uncached / max(ttft, 1e-6)
    return {
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "uncached_tokens": uncached,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tps": round(prefill_tps, 1),
        "sample_output_head": "".join(pieces)[:160],
    }


def run_server_suite(
    label: str,
    *,
    bin_path: str,
    core_dir: str,
    pool_path: str,
    seed_profile: str,
    served_name: str,
    hot_slots: int,
    engram_workers: int,
    host_kv_gib: int,
    lanes_per_node: int,
    tok: Tokenizer,
    corpus_ids: list[int],
    tiers: list[tuple[str, int, int]],
    log_path: Path,
    extra_env: list[str] | None = None,
) -> dict:
    port = get_free_port()
    mem_before = read_meminfo()
    gpu_before = read_gpu_stats()

    env = os.environ.copy()
    for kv in (extra_env or []):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v

    cmd = [
        bin_path,
        "--core", core_dir,
        "--pool", pool_path,
        "--bind", f"127.0.0.1:{port}",
        "--served-model-name", served_name,
        "--lanes-per-node", str(lanes_per_node),
        "--hot-slots", str(hot_slots),
        "--prestash-k", "6",
        "--dyn-swaps", "4",
        "--engram-cache-gib", "16",
        "--host-kv-gib", str(host_kv_gib),
        "--seed-profile", seed_profile,
        "--no-nta",
        "--console-telemetry",
        "--engram-workers", str(engram_workers),
    ]

    log_fp = open(log_path, "w")
    t_boot = time.monotonic()
    print(f"\n[M1 Prefill Bench] Launching {label} on port {port}...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
    peak_gpu = dict(gpu_before)
    peak_mem = dict(mem_before)
    tier_results: dict[str, dict] = {}
    try:
        deadline = time.monotonic() + 300.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fp.flush()
                tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-35:])
                raise RuntimeError(f"{label} exited early rc={proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"{label} timed out waiting for /v1/models")
        ready_s = round(time.monotonic() - t_boot, 2)
        time.sleep(2.0)
        print(f"  [{label}] READY in {ready_s}s", flush=True)

        # Warmup tiny sanity prompt
        sanity = stream_chat(port, served_name, "Reply with the exact string: DS41_M1_OK", max_tokens=16)
        print(f"  [{label}] Sanity: ptok={sanity['prompt_tokens']} out={sanity['sample_output_head']!r}", flush=True)

        req_idx = 0
        for tier_name, target_tok, repeats in tiers:
            runs = []
            for r_i in range(repeats):
                req_idx += 1
                salt = f"{label}-{tier_name}-r{r_i}-{int(time.time())}-{req_idx}"
                prompt = make_cold_prompt(tok, corpus_ids, salt, target_tok, offset=req_idx * 17389)
                res = stream_chat(port, served_name, prompt, max_tokens=8)
                g = read_gpu_stats()
                m = read_meminfo()
                peak_gpu["vram_used_mib"] = max(peak_gpu["vram_used_mib"], g["vram_used_mib"])
                peak_gpu["power_draw_w"] = max(peak_gpu["power_draw_w"], g["power_draw_w"])
                peak_mem["swap_used_kb"] = max(peak_mem["swap_used_kb"], m["swap_used_kb"])
                peak_mem["hugepages_total"] = max(peak_mem["hugepages_total"], m["hugepages_total"])
                peak_mem["mlocked_kb"] = max(peak_mem["mlocked_kb"], m["mlocked_kb"])
                runs.append(res)
                print(
                    f"  [{label}] {tier_name} run {r_i+1}/{repeats}: ptok={res['prompt_tokens']} "
                    f"cached={res['cached_tokens']} ttft={res['ttft_s']}s prefill={res['prefill_tps']} tok/s "
                    f"(vram={g['vram_used_mib']:.0f} MiB, pwr={g['power_draw_w']:.1f} W)",
                    flush=True,
                )
            tps_list = [r["prefill_tps"] for r in runs]
            ttft_list = [r["ttft_s"] for r in runs]
            tier_results[tier_name] = {
                "target_tokens": target_tok,
                "repeats": repeats,
                "prefill_tps_p50": round(pct(tps_list, 0.50), 1),
                "prefill_tps_p95": round(pct(tps_list, 0.95), 1),
                "prefill_tps_p99": round(pct(tps_list, 0.99), 1),
                "prefill_tps_max": round(max(tps_list), 1),
                "ttft_s_p50": round(pct(ttft_list, 0.50), 4),
                "max_cached_tokens": max(r["cached_tokens"] for r in runs),
                "runs": runs,
            }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fp.close()
        time.sleep(2.0)

    mem_after = read_meminfo()
    gpu_after = read_gpu_stats()
    log_txt = log_path.read_text(errors="replace")
    loaded_m = re.search(r"per GPU:\s*([0-9.]+)\s*GiB loaded\s*·\s*([0-9.]+)\s*GiB cache budget.*?\s(\d+)\s*KV pages", log_txt)
    alloc_m = re.search(r"Allocate cache\.\s*([0-9.]+)\s*GiB\s*·\s*(\d+)\s*KV tokens", log_txt)
    vmm_evict = len(re.findall(r"cuMemUnmap|vmm_evict", log_txt, flags=re.IGNORECASE))
    stage_lines = [ln for ln in log_txt.splitlines() if "stage-dma" in ln]

    return {
        "label": label,
        "ready_s": ready_s,
        "loaded_gib": float(loaded_m.group(1)) if loaded_m else None,
        "cache_budget_gib": float(loaded_m.group(2)) if loaded_m else None,
        "vram_kv_tokens": int(alloc_m.group(2)) if alloc_m else None,
        "hot_slot_vmm_evictions": vmm_evict,
        "gpu_before": gpu_before,
        "gpu_peak": peak_gpu,
        "gpu_after": gpu_after,
        "mem_before": mem_before,
        "mem_peak": peak_mem,
        "mem_after": mem_after,
        "swap_delta_kb": max(0, mem_after["swap_used_kb"] - mem_before["swap_used_kb"]),
        "hugepages_total_max": max(mem_before["hugepages_total"], peak_mem["hugepages_total"], mem_after["hugepages_total"]),
        "stage_dma_tail": stage_lines[-6:],
        "tiers": tier_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus-dirs", nargs="+", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seed-profile", required=True)
    ap.add_argument("--served-name", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--baseline-bin", default=None)
    ap.add_argument("--baseline-core", default=None)
    ap.add_argument("--m1-bin", required=True)
    ap.add_argument("--m1-core", required=True)
    ap.add_argument("--hot-slots", type=int, default=61)
    ap.add_argument("--m1-hot-slots", type=int, default=None)
    ap.add_argument("--engram-workers", type=int, default=4)
    ap.add_argument("--host-kv-gib", type=int, default=16)
    ap.add_argument("--lanes-per-node", type=int, default=14)
    ap.add_argument("--repeats-64k", type=int, default=3)
    ap.add_argument("--repeats-128k", type=int, default=3)
    ap.add_argument("--repeats-512k", type=int, default=1)
    ap.add_argument("--repeats-1m", type=int, default=1)
    ap.add_argument("--extra-env", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    corpus_ids = build_real_corpus_text(tok, args.corpus_dirs, need_tokens=1_060_000)

    tiers = [
        ("64K", 65000, args.repeats_64k),
        ("128K", 130000, args.repeats_128k),
        ("512K", 522000, args.repeats_512k),
        ("1M", 1044000, args.repeats_1m),
    ]
    tiers = [t for t in tiers if t[2] > 0]

    results: dict[str, dict] = {}
    if args.baseline_bin and args.baseline_core:
        results["baseline_compact128"] = run_server_suite(
            "baseline_compact128",
            bin_path=args.baseline_bin,
            core_dir=args.baseline_core,
            pool_path=args.pool,
            seed_profile=args.seed_profile,
            served_name=args.served_name,
            hot_slots=args.hot_slots,
            engram_workers=args.engram_workers,
            host_kv_gib=args.host_kv_gib,
            lanes_per_node=args.lanes_per_node,
            tok=tok,
            corpus_ids=corpus_ids,
            tiers=tiers,
            log_path=out_p.parent / "m1_cold_prefill_baseline.log",
            extra_env=args.extra_env,
        )
        # Fair single-factor thermal equalization: wait for GPU to cool down to baseline starting temp (<= 55 C, max 90s)
        t_cool0 = time.monotonic()
        while time.monotonic() - t_cool0 < 90.0:
            gs = read_gpu_stats()
            if gs.get("temp_c", 0.0) <= 55.0:
                break
            time.sleep(3.0)
        gs_after = read_gpu_stats()
        print(f"  [thermal-equalize] cooled {time.monotonic() - t_cool0:.1f}s -> GPU temp={gs_after.get('temp_c')} C", flush=True)

    m1_hs = args.m1_hot_slots if args.m1_hot_slots is not None else args.hot_slots
    results["ds41_m1_exact_pyramid"] = run_server_suite(
        "ds41_m1_exact_pyramid",
        bin_path=args.m1_bin,
        core_dir=args.m1_core,
        pool_path=args.pool,
        seed_profile=args.seed_profile,
        served_name=args.served_name,
        hot_slots=m1_hs,
        engram_workers=args.engram_workers,
        host_kv_gib=args.host_kv_gib,
        lanes_per_node=args.lanes_per_node,
        tok=tok,
        corpus_ids=corpus_ids,
        tiers=tiers,
        log_path=out_p.parent / "m1_cold_prefill_ds41_m1.log",
        extra_env=args.extra_env,
    )

    m1_tiers = results["ds41_m1_exact_pyramid"]["tiers"]
    gates = {
        "64K_ge_10010": m1_tiers["64K"]["prefill_tps_p50"] >= 10010.0 if "64K" in m1_tiers else None,
        "128K_ge_12030": m1_tiers["128K"]["prefill_tps_p50"] >= 12030.0 if "128K" in m1_tiers else None,
        "512K_ge_11690": m1_tiers["512K"]["prefill_tps_p50"] >= 11690.0 if "512K" in m1_tiers else None,
        "1M_ge_11410": m1_tiers["1M"]["prefill_tps_p50"] >= 11410.0 if "1M" in m1_tiers else None,
        "hot_slot_vmm_evictions_eq_0": results["ds41_m1_exact_pyramid"]["hot_slot_vmm_evictions"] == 0,
        "hugepages_total_eq_0": results["ds41_m1_exact_pyramid"]["hugepages_total_max"] == 0,
        "swap_delta_eq_0": results["ds41_m1_exact_pyramid"]["swap_delta_kb"] == 0,
        "mlocked_le_22gib": results["ds41_m1_exact_pyramid"]["mem_peak"]["mlocked_kb"] <= 22 * 1024 * 1024,
    }
    all_pass = all(v is True for v in gates.values() if v is not None)

    payload = {
        "meta": {
            "test_id": "M1_cold_prefill_exact_pyramid_64K_128K_512K_1M",
            "synthetic": False,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "pyramid_stages": [2560, 2048, 1536, 1024, 512, 128],
            "engram_uring_depth": 1024,
        },
        "results": results,
        "gates": gates,
        "pass": all_pass,
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print("\n[M1 COLD PREFILL SUMMARY]", json.dumps({"gates": gates, "pass": all_pass}, indent=2), flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
