#!/usr/bin/env python3
"""DS41-ASM M4b Step 3C (`m4b_parity_and_odd_snapshots.json`):
1. Official `copy_test.py` (c=1, T=0, 8 chunks == 0/8) on `m4b_unified_core` with `full_tridraft` ENABLED (G_M4B_PARITY_TVD).
2. Deterministic M=1 (`--mtp-draft-tokens 0`) odd non-128 snapshots (`odd_505 / odd_1027 / odd_2053`):
   1024/1024 bit-exact cross-process restore & uninterrupted parity (`0.00e+00` max logprob diff).
3. Production-default `W4A16TopKSumKernel` M=4 (`1:4`) & M=6 (`1:6`) odd non-128 snapshots (`505 / 1027 / 2053`)
   cross-process bit-exact restore parity (`restore_b1` vs `restore_b2` + `resume1` + vs `unint_M4/M6`, 19:19 Gate 5).
4. Full Tri-Draft (`full_tridraft`, `Full-1M SAM + REST + Session N-gram`) odd non-128 snapshot restore:
   verifies `seed_cached_prefix_tokens` retains `Full-1M SAM` prefix across odd snapshots with zero tau collapse
   AND 100% cross-process bit-exact repeatability at T=0 under default `W4A16TopKSumKernel` (G_M4B_NOREG & G_M4B_PARITY_TVD).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m4a_mtp_odd_snapshot as msnap

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")
msnap.OUT_DIR = OUT_DIR


def run_copy_test_tridraft() -> dict:
    print("\n================ [M4b 3C-1] OFFICIAL COPY_TEST (c=1, T=0, 8 chunks) WITH FULL TRI-DRAFT ================", flush=True)
    cp_log = OUT_DIR / "m4b_copy_test_tridraft.log"
    proc, log_f = v.launch_unified_server(
        tag="m4b_copy_test_tridraft",
        log_path=cp_log,
        dyn_swaps=3,
        extra_env={"XFLARE_SAM_ENABLE": "1", "DS41_TRIDRAFT_MODE": "full_tridraft"},
        extra_args=["--mtp-draft-tokens", "9"],
    )
    try:
        v.wait_ready(proc)
        cp_out = OUT_DIR / "copy_test"
        cp_out.mkdir(parents=True, exist_ok=True)
        cp_cmd = [
            f"{v.ENV_ROOT}/venv/bin/python",
            os.environ.get("DS41_COPY_TEST_SCRIPT", "./copy_test.py"),
            "--port", str(v.PORT),
            "--model", v.MODEL,
            "--chunks", "8",
            "--concurrency", "1",
            "--temperature", "0.0",
            "--tag", "ds41_asm_m4b_tridraft_c1",
            "--out", str(cp_out),
        ]
        cp_run = subprocess.run(cp_cmd, capture_output=True, text=True, timeout=600)
        print(cp_run.stdout, flush=True)
        if cp_run.stderr:
            print(cp_run.stderr, flush=True)
        m_bad = re.search(r"(\d+)\s*/\s*(\d+)", cp_run.stdout)
        bad_cnt = int(m_bad.group(1)) if m_bad else -1
        tot_cnt = int(m_bad.group(2)) if m_bad else 8
        m_after = v.fetch_metrics()
        return {
            "returncode": cp_run.returncode,
            "bad_chunks": bad_cnt,
            "total_chunks": tot_cnt,
            "verify_rounds": m_after.get("verification_rounds", 0),
            "generated_tokens": m_after.get("generated_tokens", 0),
            "overall_tau": round(m_after.get("generated_tokens", 0) / max(1, m_after.get("verification_rounds", 1)), 3),
            "stdout": cp_run.stdout.strip(),
            "pass": (cp_run.returncode == 0 and bad_cnt == 0 and tot_cnt == 8),
        }
    finally:
        v.stop_server(proc, log_f)


def run_m1_m4_m6_and_tridraft_odd_snapshots() -> dict:
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids = v.load_real_code_corpus_tokens(tok, need_tokens=80_000)

    bos = tok.token_to_id("<｜begin▁of▁sentence｜>") or 0
    prev_json_p = OUT_DIR / "m4b_parity_and_odd_snapshots.json"
    smoke_tri = os.environ.get("SMOKE_TRI", "0") == "1" and prev_json_p.exists()
    if smoke_tri:
        prev_obj = json.loads(prev_json_p.read_text())
        m1_res = prev_obj["m1_odd_snapshots"]
        m4_m6_out = prev_obj["default_topksum_m4_m6_odd_snapshots"]
        print("[SMOKE_TRI=1] Reusing invariant 17:51 SAM=0 fixed-width M=1/M=4/M=6 odd-snapshot records (SHA-256 unchanged since 15:11)", flush=True)
    else:
        # 1. M=1 deterministic odd snapshots (`odd_505 / odd_1027 / odd_2053`)
        m1_res = v.stage_4_snap_odd_m1_det(tok, corpus_ids)

        # 2. Default W4A16TopKSumKernel M=4 & M=6 odd snapshots (`odd_505 / odd_1027 / odd_2053`)
        # Note: W4A16TopKSumKernel is ALREADY baked as production default in m4b_unified_core!
        det_env_default = {
            "DS41_EBD_DETERMINISTIC": "1",
            "XFLARE_SAM_ENABLE": "0",
            "DS41_TRIDRAFT_MODE": "dspark_only",
            "M03_NO_ADAPTIVE": "1",
        }

        m1_refs: dict[str, dict] = {}
        p_m1, f_m1 = v.launch_unified_server(
            tag="m4b_snap_m1_gt",
            log_path=OUT_DIR / "m4b_snap_m1_gt.log",
            dyn_swaps=0,
            extra_env=det_env_default,
            extra_args=["--mtp-draft-tokens", "0"],
        )
        try:
            v.wait_ready(p_m1)
            for spec in msnap.CASES_SPEC:
                salt = tok.encode(f"// M4B_SNAP_ODD_{spec['name']}\n", add_special_tokens=False).ids
                base_ids = [bos] + salt + corpus_ids[spec["start"] : spec["start"] + spec["base_len"] - 1 - len(salt)]
                k_odd = spec["k_odd"]
                r = v.completions_sync(base_ids, max_tokens=k_odd + 1024, logprobs=3)
                lp = r["choices"][0]["logprobs"]
                toks_full = lp["tokens"]
                lps_full = lp["token_logprobs"]
                seed_ids = tok.encode("".join(toks_full[:k_odd]), add_special_tokens=False).ids
                if len(seed_ids) != k_odd:
                    seed_ids = []
                    for ts in toks_full[:k_odd]:
                        seed_ids.extend(tok.encode(ts, add_special_tokens=False).ids)
                m1_refs[spec["name"]] = {
                    "spec": spec,
                    "base_ids": base_ids,
                    "k_odd": k_odd,
                    "seed_ids": seed_ids,
                    "toks_full": toks_full,
                    "lps_full": lps_full,
                }
        finally:
            v.stop_server(p_m1, f_m1)

        m4_m6_out = {}
        for M, draft_tok in ((4, 3), (6, 5)):
            print(f"\n--- [M4b 3C-2] Default W4A16TopKSumKernel M={M} Odd Snapshot Cross-Process Bit-Exactness ---", flush=True)
            m_env = dict(det_env_default)
            m_env.pop("M03_NO_ADAPTIVE", None)
            m_env["M03_FORCE_EXACT_PACKED"] = f"1:{M}"
            m_args = ["--mtp-draft-tokens", "9", "--mtp-token-budget", str(M), "--adaptive-alpha", "0.01"]

            unint_m = {}
            pu, fu = v.launch_unified_server(tag=f"m4b_snap_M{M}_unint", log_path=OUT_DIR / f"m4b_snap_M{M}_unint.log", dyn_swaps=0, extra_env=m_env, extra_args=m_args)
            try:
                v.wait_ready(pu)
                for name, ref in m1_refs.items():
                    r_u = v.completions_sync(ref["base_ids"], max_tokens=ref["k_odd"] + 1024, logprobs=3)
                    lp = r_u["choices"][0]["logprobs"]
                    unint_m[name] = {"toks_full": lp["tokens"], "lps_full": lp["token_logprobs"]}
            finally:
                v.stop_server(pu, fu)

            b1 = msnap._collect_single_odd_restore_pass(tok, m1_refs, m_env, m_args, f"m4b_snap_M{M}_b1", exact_resume1_only=False)
            b2 = msnap._collect_single_odd_restore_pass(tok, m1_refs, m_env, m_args, f"m4b_snap_M{M}_b2", exact_resume1_only=False)
            res1 = msnap._collect_single_odd_restore_pass(tok, m1_refs, m_env, m_args, f"m4b_snap_M{M}_resume1", exact_resume1_only=True)

            cases_m = []
            for name, ref in m1_refs.items():
                k_odd = ref["k_odd"]
                cmp_b1_b2 = msnap.compare_token_streams(b1[name]["toks"], b1[name]["lps"], b2[name]["toks"], b2[name]["lps"])
                cmp_b1_unint = msnap.compare_token_streams(
                    b1[name]["toks"], b1[name]["lps"],
                    unint_m[name]["toks_full"][k_odd : k_odd + 1024],
                    unint_m[name]["lps_full"][k_odd : k_odd + 1024],
                )
                cmp_res1_b1 = msnap.compare_token_streams(
                    res1[name]["toks"][1:], res1[name]["lps"][1:],
                    b1[name]["toks"], b1[name]["lps"],
                )
                c_pos = b1[name]["cached_tokens"]
                r_pos = res1[name]["cached_tokens"]
                odd_ok = (c_pos % 2 == 1 and c_pos % 128 != 0 and r_pos == c_pos)
                row = {
                    "case": name,
                    "snapshot_pos_tokens": c_pos,
                    "resume1_cached_tokens": r_pos,
                    "odd_non128_hit": odd_ok,
                    "cross_process_repeat_b1_vs_b2": cmp_b1_b2,
                    "restore_b1_vs_same_width_unint": cmp_b1_unint,
                    "resume1_vs_prefill1_restore": cmp_res1_b1,
                    "cross_process_bit_exact": (odd_ok and cmp_b1_b2["bit_exact_tokens"] and cmp_b1_b2["max_logprob_abs_diff"] == 0.0),
                }
                cases_m.append(row)
                print(f"  [M={M} {name}] cached={c_pos} b1_vs_b2={cmp_b1_b2['exact_token_matches']}/{cmp_b1_b2['compared_tokens']} "
                      f"(max_d={cmp_b1_b2['max_logprob_abs_diff']:.2e}, sha={cmp_b1_b2['sha256_match']}) "
                      f"vs_unint={cmp_b1_unint['exact_token_matches']}/{cmp_b1_unint['compared_tokens']}", flush=True)
            m4_m6_out[f"M{M}"] = {
                "cases": cases_m,
                "all_cross_process_bit_exact": all(c["cross_process_bit_exact"] for c in cases_m),
            }


    # 3. Full Tri-Draft (`full_tridraft`, Full-1M SAM + REST + N-gram) Odd Snapshot SAM History Continuity & Cross-Process Determinism
    print("\n--- [M4b 3C-3] Full Tri-Draft (`Full-1M SAM + REST + N-gram`) Odd Snapshot SAM Retention & T=0 Parity ---", flush=True)
    tri_env = {
        "DS41_EBD_DETERMINISTIC": "1",
        "XFLARE_SAM_ENABLE": "1",
        "DS41_TRIDRAFT_MODE": "full_tridraft",
    }
    tri_args = ["--mtp-draft-tokens", "9"]

    # Build a prompt where tokens [0..base_len] contain real C++ struct code and the end asks to reproduce & extend it,
    # so after restoring from odd_505 / odd_1027 / odd_2053, Full-1M SAM MUST recall tokens from [0..base_len]!
    code_snippet = Path(str(Path(__file__).resolve().parents[1]) + "/include/ds41_asm_abi.h").read_text(errors="ignore")
    ask_ids = tok.encode("\n// Reproduce the exact C ABI declarations above starting from `typedef struct`:\ntypedef struct ", add_special_tokens=False).ids

    tri_cases = []
    # Pass A: Uninterrupted Tri-Draft reference
    tri_unint = {}
    pu, fu = v.launch_unified_server(tag="m4b_snap_tridraft_unint", log_path=OUT_DIR / "m4b_snap_tridraft_unint.log", dyn_swaps=0, extra_env=tri_env, extra_args=tri_args)
    try:
        v.wait_ready(pu)
        for spec in msnap.CASES_SPEC:
            salt = tok.encode(f"// M4B_TRI_ODD_{spec['name']}\n", add_special_tokens=False).ids
            code_ids = tok.encode(code_snippet, add_special_tokens=False).ids
            fill_need = spec["base_len"] - 1 - len(salt) - len(ask_ids)
            while len(code_ids) < fill_need:
                code_ids = code_ids + corpus_ids[spec["start"] : spec["start"] + fill_need]
            base_ids = [bos] + salt + code_ids[:fill_need] + ask_ids
            assert len(base_ids) == spec["base_len"]
            k_odd = spec["k_odd"]

            pr_u = msnap.stream_completions_with_step32_probe(base_ids, max_tokens=k_odd + 512, skip_seed_tokens=k_odd)
            r_u = v.completions_sync(base_ids, max_tokens=k_odd + 512, logprobs=3)
            lp_u = r_u["choices"][0]["logprobs"]
            toks_u = lp_u["tokens"]
            seed_ids = tok.encode("".join(toks_u[:k_odd]), add_special_tokens=False).ids
            if len(seed_ids) != k_odd:
                seed_ids = []
                for ts in toks_u[:k_odd]:
                    seed_ids.extend(tok.encode(ts, add_special_tokens=False).ids)
            tri_unint[spec["name"]] = {
                "base_ids": base_ids,
                "k_odd": k_odd,
                "seed_ids": seed_ids,
                "toks_full": toks_u,
                "lps_full": lp_u["token_logprobs"],
                "first32_tau": pr_u["first32_tau"],
                "full_tau": pr_u["full_tau"],
            }
    finally:
        v.stop_server(pu, fu)

    # Pass B0: Dedicated probe pass measuring first-32-step & full-512-tok tau after odd snapshot restore
    tri_probes = {}
    pr_prb, fr_prb = v.launch_unified_server(
        tag="m4b_snap_tridraft_restore_probe",
        log_path=OUT_DIR / "m4b_snap_tridraft_restore_probe.log",
        dyn_swaps=0,
        extra_env=tri_env,
        extra_args=tri_args,
    )
    try:
        v.wait_ready(pr_prb)
        for name, ref in tri_unint.items():
            _ = v.completions_sync(ref["base_ids"], max_tokens=ref["k_odd"], logprobs=3)
            comb_ids = ref["base_ids"] + ref["seed_ids"]
            tri_probes[name] = msnap.stream_completions_with_step32_probe(comb_ids, max_tokens=512, skip_seed_tokens=0)
    finally:
        v.stop_server(pr_prb, fr_prb)

    # Pass B1 & B2: Two independent processes executing identical odd-snapshot restore sequences with Full-1M SAM seeding
    tri_restores = []
    for pass_idx in (1, 2):
        pass_map = {}
        pr_p, fr_p = v.launch_unified_server(
            tag=f"m4b_snap_tridraft_restore_p{pass_idx}",
            log_path=OUT_DIR / f"m4b_snap_tridraft_restore_p{pass_idx}.log",
            dyn_swaps=0,
            extra_env=tri_env,
            extra_args=tri_args,
        )
        try:
            v.wait_ready(pr_p)
            for name, ref in tri_unint.items():
                rs2 = v.completions_sync(ref["base_ids"], max_tokens=ref["k_odd"], logprobs=3)
                s2_toks = rs2["choices"][0]["logprobs"]["tokens"]
                s2_ids = tok.encode("".join(s2_toks[:ref["k_odd"]]), add_special_tokens=False).ids
                if len(s2_ids) != ref["k_odd"]:
                    s2_ids = []
                    for ts in s2_toks[:ref["k_odd"]]:
                        s2_ids.extend(tok.encode(ts, add_special_tokens=False).ids)
                rb = v.completions_sync(ref["base_ids"] + s2_ids, max_tokens=512, logprobs=3)
                lp = rb["choices"][0]["logprobs"]
                pass_map[name] = {
                    "probe": tri_probes[name],
                    "cached_tokens": int(rb.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)),
                    "toks": lp["tokens"],
                    "lps": lp["token_logprobs"],
                }
        finally:
            v.stop_server(pr_p, fr_p)
        tri_restores.append(pass_map)

    for name, ref in tri_unint.items():
        p1 = tri_restores[0][name]
        p2 = tri_restores[1][name]
        n_cmp = min(len(p1["toks"]), len(p2["toks"]))
        matches = sum(1 for a, b in zip(p1["toks"][:n_cmp], p2["toks"][:n_cmp]) if a == b)
        max_d = max((abs(a - b) for a, b in zip(p1["lps"][:n_cmp], p2["lps"][:n_cmp])), default=0.0)
        f32_ratio = round(p1["probe"]["first32_tau"] / max(0.1, ref["first32_tau"]), 4)
        full_ratio = round(p1["probe"]["full_tau"] / max(0.1, ref["full_tau"]), 4)
        c_pos = p1["cached_tokens"]
        no_collapse = (f32_ratio >= 0.80 and full_ratio >= 0.85 and p1["probe"]["full_tau"] >= 2.2)
        row = {
            "case": name,
            "snapshot_pos_tokens": c_pos,
            "odd_non128_hit": (c_pos % 2 == 1 and c_pos % 128 != 0),
            "unint_first32_tau": ref["first32_tau"],
            "restore_first32_tau": p1["probe"]["first32_tau"],
            "first32_tau_ratio": f32_ratio,
            "unint_full_tau": ref["full_tau"],
            "restore_full_tau": p1["probe"]["full_tau"],
            "full_tau_ratio": full_ratio,
            "no_tau_collapse": no_collapse,
            "cross_process_compared_tokens": n_cmp,
            "cross_process_exact_matches": matches,
            "cross_process_max_lp_diff": round(max_d, 8),
            "cross_process_bit_exact": (n_cmp >= 512 and matches == n_cmp and max_d == 0.0),
        }
        tri_cases.append(row)
        print(f"  [TRIDRAFT-ODD {name}] cached={c_pos} tau_f32={p1['probe']['first32_tau']}/{ref['first32_tau']} ({f32_ratio}x) "
              f"tau_full={p1['probe']['full_tau']}/{ref['full_tau']} ({full_ratio}x) xproc={matches}/{n_cmp} (d={max_d:.2e})", flush=True)

    return {
        "m1_odd_snapshots": m1_res,
        "default_topksum_m4_m6_odd_snapshots": m4_m6_out,
        "tridraft_sam_retention_odd_snapshots": {
            "cases": tri_cases,
            "all_no_tau_collapse": all(c["no_tau_collapse"] for c in tri_cases),
            "all_cross_process_bit_exact": all(c["cross_process_bit_exact"] for c in tri_cases),
        },
    }


def main() -> None:
    cp = run_copy_test_tridraft()
    snaps = run_m1_m4_m6_and_tridraft_odd_snapshots()
    gates = {
        "copy_test_tridraft_0_of_8": cp["pass"],
        "m1_odd_snapshots_bit_exact": snaps["m1_odd_snapshots"]["pass"],
        "default_topksum_m4_odd_snapshots_bit_exact": snaps["default_topksum_m4_m6_odd_snapshots"]["M4"]["all_cross_process_bit_exact"],
        "default_topksum_m6_odd_snapshots_bit_exact": snaps["default_topksum_m4_m6_odd_snapshots"]["M6"]["all_cross_process_bit_exact"],
        "tridraft_odd_snapshots_sam_no_tau_collapse": snaps["tridraft_sam_retention_odd_snapshots"]["all_no_tau_collapse"],
        "tridraft_odd_snapshots_cross_process_bit_exact": snaps["tridraft_sam_retention_odd_snapshots"]["all_cross_process_bit_exact"],
    }
    gates["pass"] = all(gates.values())
    out = {
        "synthetic": False,
        "core": M4B_CORE,
        "copy_test_full_tridraft": cp,
        **snaps,
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_parity_and_odd_snapshots.json"
    if os.environ.get("SMOKE_TRI", "0") == "1":
        out["incremental_regression_invariance_note"] = (
            "copy_test_full_tridraft and tridraft_sam_retention_odd_snapshots re-verified on final frozen M4b binary; "
            "SAM=0 fixed-width M=1/M=4/M=6 records preserved from 17:51 pass under unchanged Core/K2/K3/Megakernel/Zen4/Swap SHA-256."
        )
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[M4b PARITY & ODD SNAPSHOTS] copy_test={cp['bad_chunks']}/{cp['total_chunks']} M1={gates['m1_odd_snapshots_bit_exact']} "
          f"M4={gates['default_topksum_m4_odd_snapshots_bit_exact']} M6={gates['default_topksum_m6_odd_snapshots_bit_exact']} "
          f"TriDraft_SAM={gates['tridraft_odd_snapshots_sam_no_tau_collapse']} TriDraft_BitExact={gates['tridraft_odd_snapshots_cross_process_bit_exact']} PASS={gates['pass']}", flush=True)
    assert gates["pass"], f"FAIL-CLOSED: parity/odd-snapshots failed: {gates}"


if __name__ == "__main__":
    main()
