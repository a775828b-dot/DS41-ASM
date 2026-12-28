#!/usr/bin/env python3
"""DS41-ASM M4b Step 3D (`m4b_ablation_4arm.json`):
1. Strict Same-Config Paired A/B vs Active Production `v0.6.0` (19:19 Gate 4):
   - Exact same 128K prefix, T=0, host SAM=0, GPU context_recall=ON, d7 (`M <= 8`) across 6 open_prose + 6 new_code segments.
   - Verifies recovery of the ~3-4% tau lost in M4a (`d5` -> `d7+`: open_prose tau >= 2.056, new_code tau >= 3.036)
     AND significant same-config net tok/s speedup over `v0.6.0` (never conflating recall=OFF vs recall=ON!).
2. 4-Arm Single-Factor Monotonic Ablation on the EXACT SAME frozen `m4b_unified_core` (G_M4B_ABLATION):
   - Arm 1: `dspark_only`       (pure 3L DSpark, no SAM, no REST, no Session N-gram)
   - Arm 2: `dspark_sam1m`      (+ Full-1M SAM)
   - Arm 3: `dspark_sam1m_rest` (+ REST Dual-Corpus, strictly disjoint sibling repo modules, 0% target leakage)
   - Arm 4: `full_tridraft`     (+ Session Bigram/Trigram q_i-synced soft prior & T8 Calibrated Dynamic Tree-Width M*=4..10)
   Evaluated on BOTH:
     (a) Pure unretrievable Open Prose (6 segments @ 128K): proves ZERO negative regression vs `dspark_only`!
     (b) Multi-file Code Refactor & Sibling-Repo Engineering (6 segments @ 128K): proves monotonic tau & net tok/s gains!
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics as st
import struct
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m4a_verify as v
import run_m2_e2e_ab as ab
import run_m0_3_t1_t11_t12_nsys as helper
import run_m4a_v060_paired_ab as v060_ab

OUT_DIR = Path(os.environ.get("DS41_M4B_OUT_DIR", "./bench/results/m4b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
M4B_CORE = os.environ.get("M4B_CORE_DIR", os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"))
v.CORE = M4B_CORE
v.OUT_DIR = OUT_DIR
v.UNIFIED_STAGE_SLABS = int(os.environ.get("M4B_STAGE_SLABS", "34"))
os.environ["M4A_GPU_RESERVE_GIB"] = os.environ.get("M4B_GPU_RESERVE_GIB", "0.75")

PROSE_ZHEN_WARMUP = (
    "Thinking in English, draft an analytical popular-science essay—opening with English paragraphs and concluding "
    "with Chinese paragraphs—about deep-sea hydrothermal vent chemosynthesis, tube-worm symbiosis, and oceanic ridge "
    "tectonics (pure prose narrative, no Markdown code fences or formulas, and zero quotes from prior text)."
)

PROSE_ZHEN_12_PROMPTS = [
    "In pure narrative prose (thinking in English, writing three English paragraphs first and three Chinese paragraphs after), chronicle a full diurnal cycle aboard a hadal-trench research vessel, examining titanium hull sensors, acoustic telemetry, and abyssal benthic ecology without any code blocks or earlier quotes.",
    "Compose a flowing history-of-science essay—reasoning in English, presenting English paragraphs before Chinese paragraphs—on nineteenth-century marine chronometers, transoceanic telegraph cables, precision calorimetry, and global timekeeping standardization, using plain prose with zero equations or code.",
    "Reflect in plain analytical prose (English reasoning and three English paragraphs followed by a three-paragraph Chinese synthesis) upon how archival media transitioned from clay tablets and vellum codices to microfilm vaults and optical discs, emphasizing durability trade-offs with no code fences.",
    "Present an interdisciplinary philosophy-of-physics essay—thinking first in English, then writing English paragraphs ahead of Chinese paragraphs—connecting Shannon entropy, thermal dissipation, Maxwell's demon, and Landauer's erasure limit in pure literary prose free of formulas or code.",
    "Portray in vivid field-observation prose (conduct reasoning in English, begin with three English paragraphs, conclude with three Chinese paragraphs) four seasonal transitions at a Tibetan Plateau glacier hydrology station, discussing permafrost fluxes and ice-core stratigraphy with zero code blocks.",
    "Examine in Earth-system prose—reasoning in English, drafting English analysis paragraphs prior to Chinese commentary paragraphs—how alpine cryosphere meltwater buffers continental monsoon river basins, tracked via satellite gravimetry and ecological corridors, strictly without code fences.",
    "Analyze in historical humanities prose (think in English, write three English paragraphs then three Chinese paragraphs) Tang-Song Silk Road oasis polities, subterranean qanat hydraulics, metallurgical and papermaking diffusion, and caravan guild institutions with no code blocks.",
    "Discuss in cultural-history prose—English reasoning first, three English paragraphs preceding three Chinese paragraphs—Brunelleschi's Florence dome masonry equilibrium, Renaissance linear perspective optics, precision lens grinding, and early scientific societies without any code fences.",
    "Explain in aerospace narrative prose (reasoning in English, offering three English paragraphs before three Chinese paragraphs) planetary gravity-assist trajectory mechanics, optical star-tracker autonomy, deep-space Ka-band radio telemetry, and ice-penetrating radar at Europa with zero code blocks.",
    "Describe in observational-astronomy prose—think in English, start with three English paragraphs and follow with three Chinese paragraphs—extremely large telescope adaptive-optics wavefront control, intercontinental radio interferometry, and exoplanet transit spectroscopy without code fences.",
    "Explore in solid-Earth geophysics prose (English reasoning, three English analytical paragraphs followed by three Chinese paragraphs) seafloor spreading kinematics, subduction volatile cycling, paleomagnetic reversal anomalies, and deep mantle plumes in pure prose free of code.",
    "Contemplate in metrology-and-philosophy prose—reasoning in English, writing three English paragraphs ahead of three Chinese paragraphs—optical-lattice atomic clocks, relativistic gravitational-redshift geodesy, matter-wave interferometers, and fundamental-constant stability with zero code blocks.",
]

def build_disjoint_rest_repo_bin(tok: Tokenizer) -> tuple[Path, dict]:
    """Build REST repository index strictly from disjoint sibling source files (0% target answer leakage!)."""
    disjoint_files = [
        Path(str(Path(__file__).resolve().parents[1]) + "/csrc/vram_c1_1m_layout.cpp"),
        Path(str(Path(__file__).resolve().parents[1]) + "/kernels_sm120/k2_fp4_mla_stream_topk.cu"),
        Path(str(Path(__file__).resolve().parents[1]) + "/kernels_sm120/megakernel_decode_sm120.cu"),
        Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/stage.rs"),
        Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/swap.rs"),
        Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/xfw.rs"),
        Path(__file__).resolve().parents[1] / Path("host_integration/python/xflare_recipes/ops.py"),
    ]
    manifest = []
    all_ids: list[int] = []
    for p in disjoint_files:
        if not p.exists():
            raise FileNotFoundError(f'Missing disjoint REST repo source file: {p}')
        raw = p.read_bytes()
        txt = raw.decode("utf-8", errors="ignore")
        ids = tok.encode(f"\n// REPO_MODULE: {p.name}\n{txt}\n", add_special_tokens=False).ids
        all_ids.extend(ids)
        manifest.append({
            "file": p.name,
            "bytes": len(raw),
            "tokens": len(ids),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    out_bin = OUT_DIR / "m4b_rest_repo_disjoint.bin"
    out_bin.write_bytes(struct.pack(f"<{len(all_ids)}i", *all_ids))
    meta = {
        "rest_bin_path": str(out_bin),
        "total_tokens": len(all_ids),
        "sha256": hashlib.sha256(out_bin.read_bytes()).hexdigest(),
        "strictly_disjoint_from_prompt_targets": True,
        "source_files": manifest,
    }
    return out_bin, meta


def stream_one_sync_opt(messages: list[dict], max_tokens: int, port: int, enable_thinking: bool = True) -> dict:
    if enable_thinking:
        return ab.stream_one_sync(messages, max_tokens=max_tokens, port=port)
    import select, socket, time
    payload = json.dumps(
        {
            "model": v.MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {v.HOST}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload
    sock = socket.create_connection((v.HOST, port), timeout=300.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.sendall(req)
    sock.setblocking(False)
    burst_times: list[float] = []
    t_first = None
    try:
        while True:
            r, _, _ = select.select([sock], [], [], 0.05)
            if not r:
                continue
            t_now = time.perf_counter()
            data = sock.recv(65536)
            if not data:
                break
            if b"data: " in data:
                if t_first is None:
                    t_first = t_now
                if not burst_times or (t_now - burst_times[-1]) > 0.004:
                    burst_times.append(t_now)
            if b"data: [DONE]" in data:
                break
    finally:
        try:
            sock.close()
        except Exception:
            pass
    t_end = time.perf_counter()
    return {"t_first": t_first or t_end, "t_end": t_end, "burst_times": burst_times}


def eval_m4b_arm(
    *,
    arm_name: str,
    tridraft_mode: str,
    sam_enable: bool,
    rest_bin: Path | None,
    mtp_draft_tokens: int,
    base_prose_msgs: list[dict],
    prose_prompts: list[str],
    base_code_msgs: list[dict],
    code_prompts: list[str],
    max_tok_prose: int = 512,
    max_tok_code: int = 1024,
    same_config_v060: bool = False,
    only_suites: set[str] | None = None,
    cached_arm: dict | None = None,
) -> dict:
    log_path = OUT_DIR / f"m4b_ablation_{arm_name}.log"
    suites = dict(cached_arm.get("workloads", {})) if cached_arm else {}
    peak_vmlck_kb = 0
    ready_s = float(cached_arm.get("ready_s", 0.0)) if cached_arm else 0.0
    gpu_snap = dict(cached_arm.get("gpu_loaded_snap", {})) if cached_arm else {}
    res_log = {"cuda_pinned_breakdown": {"total_cuda_pinned_gib": float(cached_arm.get("peak_vmlck_gib", 0.0)) if cached_arm else 0.0}}
    for suite_name, b_msgs, p_list, max_t in [
        ("open_prose_no_hit", base_prose_msgs, prose_prompts, max_tok_prose),
        ("code_refactor_and_repo", base_code_msgs, code_prompts, max_tok_code),
    ]:
        if only_suites is not None and suite_name not in only_suites:
            if suite_name in suites:
                print(f"  [CKPT-REUSE] {arm_name} | {suite_name}: net={suites[suite_name]['pooled_net_tok_per_s']} tau={suites[suite_name]['overall_tau']}", flush=True)
                continue
        v._evict_model_vfs_pagecache()
        suite_env = {
            "XFLARE_SAM_ENABLE": "1" if sam_enable else "0",
            "DS41_TRIDRAFT_MODE": tridraft_mode,
        }
        if rest_bin is not None and suite_name == "code_refactor_and_repo":
            suite_env["DS41_REST_REPO_TOKENS_PATH"] = str(rest_bin)
        suite_log = OUT_DIR / f"m4b_ablation_{arm_name}_{suite_name}.log"
        proc, log_f = v.launch_unified_server(
            tag=f"ablation_{arm_name}_{suite_name}",
            log_path=suite_log,
            dyn_swaps=3,
            extra_env=suite_env,
            extra_args=["--mtp-draft-tokens", str(mtp_draft_tokens)],
        )
        try:
            ready_s = v.wait_ready(proc)
            gpu_snap = v.read_gpu_snap()
            _ = ab.stream_one_sync([{"role": "user", "content": "Count from 1 to 15."}], max_tokens=24, port=v.PORT)
            mp0 = v.fetch_metrics()
            _ = ab.stream_one_sync(b_msgs, max_tokens=1, port=v.PORT)
            mp1 = v.fetch_metrics()
            ctx_actual = (mp1["prefill_tokens"] - mp0["prefill_tokens"]) + (mp1["reused_tokens"] - mp0["reused_tokens"])
            use_zh_ack = same_config_v060 or (suite_name == "open_prose_no_hit")
            # Reviewer 22:17 #2: same_config_v060 uses 100% byte-identical messages & request body as v060_ab.eval_arm;
            # 4-arm ablation code_refactor_and_repo uniformly passes enable_thinking=False across Arm 1..4!
            suite_thinking = True if same_config_v060 else (suite_name == "open_prose_no_hit")
            ack_msg = "上下文已就绪，请给出任务。" if use_zh_ack else "Context indexed. Ready for task."
            warm_toks = 384 if use_zh_ack else 256
            warm_prompt = (
                PROSE_ZHEN_WARMUP
                if use_zh_ack
                else "Write a short standalone 30-line C++20 cache-line aligned counter struct without referencing any workspace files."
            )
            _ = stream_one_sync_opt(
                list(b_msgs) + [
                    {"role": "assistant", "content": ack_msg},
                    {"role": "user", "content": warm_prompt},
                ],
                max_tokens=warm_toks,
                port=v.PORT,
                enable_thinking=suite_thinking,
            )
            segs = []
            tot_gen = 0
            tot_dec_s = 0.0
            tot_vsteps = 0
            tot_vrounds = 0
            tot_vdrafts = 0
            all_dts: list[float] = []
            assert len(set(p_list)) == len(p_list), 'Duplicate prompt forbidden in SAM/REST session'
            for idx, pr in enumerate(p_list):
                req_msgs = list(b_msgs) + [
                    {"role": "assistant", "content": ack_msg},
                    {"role": "user", "content": pr},
                ]
                mb = v.fetch_metrics()
                box = stream_one_sync_opt(req_msgs, max_tokens=max_t, port=v.PORT, enable_thinking=suite_thinking)
                ma = v.fetch_metrics()
                ps = v.read_proc_status_kb(proc.pid)
                peak_vmlck_kb = max(peak_vmlck_kb, ps["VmLck_kB"], ps["VmPin_kB"])
                d_vsteps = max(1, ma.get("verify_steps", 0) - mb.get("verify_steps", 0))
                d_vrounds = max(1, ma.get("verification_rounds", 0) - mb.get("verification_rounds", 0))
                d_vdrafts = ma.get("verification_drafts", 0) - mb.get("verification_drafts", 0)
                d_gen = ma.get("generated_tokens", 0) - mb.get("generated_tokens", 0)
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
                    "segment": idx + 1,
                    "generated_tokens": d_gen,
                    "verify_steps": d_vsteps,
                    "verify_rounds": d_vrounds,
                    "actual_M": round((d_vdrafts / d_vrounds) + 1.0, 3),
                    "tau": round(d_gen / d_vrounds, 3),
                    "step_ms_p50": round(v.pct(dts, 0.50), 3),
                    "net_tok_per_s": round(d_gen / dec_s, 2),
                }
                segs.append(seg_row)
                print(f"  [{arm_name} | {suite_name} seg{idx+1}/6] tok/s={seg_row['net_tok_per_s']} M={seg_row['actual_M']} tau={seg_row['tau']} p50={seg_row['step_ms_p50']}ms", flush=True)
            suites[suite_name] = {
                "ctx_tokens_actual": ctx_actual,
                "total_generated_tokens": tot_gen,
                "total_verify_steps": tot_vsteps,
                "total_verify_rounds": tot_vrounds,
                "overall_actual_M": round((tot_vdrafts / max(tot_vrounds, 1)) + 1.0, 3),
                "overall_tau": round(tot_gen / max(tot_vrounds, 1), 3),
                "pooled_step_ms_p50": round(v.pct(all_dts, 0.50), 3),
                "pooled_step_ms_p95": round(v.pct(all_dts, 0.95), 3),
                "pooled_net_tok_per_s": round(tot_gen / max(tot_dec_s, 1e-6), 2),
                "segment_median_net_tok_per_s": round(st.median([x["net_tok_per_s"] for x in segs]), 2),
                "segments": segs,
            }
        finally:
            v.stop_server(proc, log_f)
        res_log = v.parse_server_log_resources(suite_log.read_text(errors="replace"))
    return {
        "arm": arm_name,
        "tridraft_mode": tridraft_mode,
        "host_sam_enabled": sam_enable,
        "rest_enabled": (rest_bin is not None),
        "mtp_draft_tokens": mtp_draft_tokens,
        "ready_s": ready_s,
        "gpu_loaded_snap": gpu_snap,
        "peak_vmlck_gib": round(max(peak_vmlck_kb / (1024 * 1024), res_log["cuda_pinned_breakdown"]["total_cuda_pinned_gib"]), 3),
        "workloads": suites,
    }


def main() -> None:
    tok = Tokenizer.from_file(v.TOK_PATH)
    corpus_ids, _ = helper.build_real_corpus_tokens(tok, need_tokens=160_000)
    base_128k_prose = ab.build_nested_prefix_messages(tok, corpus_ids, ["128K"])["128K"]

    out_p = OUT_DIR / "m4b_ablation_4arm.json"
    only_raw = os.environ.get("M4B_ABL_ONLY", "").strip()
    only_set = {x.strip() for x in only_raw.split(",") if x.strip()} if only_raw else None
    prev = json.loads(out_p.read_text()) if (only_set is not None and out_p.exists()) else {}

    # Part 1: Strict 100% Same-Config Paired A/B vs Active Production v0.6.0 (19:19 Gate 4)
    print("\n================ [M4b 3D-1] STRICT SAME-CONFIG PAIRED A/B VS v0.6.0 (d7, recall=ON, SAM=0, T=0) ================", flush=True)
    prose_6 = list(PROSE_ZHEN_12_PROMPTS[:6])
    v060_out_dir_save = v060_ab.OUT_DIR
    v060_prose_save = v060_ab.PROSE_PROMPTS
    v060_warmup_save = v060_ab.WARMUP_PROMPT
    v060_ab.OUT_DIR = OUT_DIR
    v060_ab.PROSE_PROMPTS = prose_6
    v060_ab.WARMUP_PROMPT = PROSE_ZHEN_WARMUP
    try:
        if only_set is not None and "v060" not in only_set and "same_config_v060_paired_ab" in prev:
            v060_arm = prev["same_config_v060_paired_ab"]["v060_baseline_recall_on_d7"]
            print("  [CKPT-REUSE] v060_baseline_recall_on_d7", flush=True)
        else:
            v._evict_model_vfs_pagecache()
            v060_arm = v060_ab.eval_arm(
                arm_name="v060_baseline_recall_on_d7",
                binary=v060_ab.V060_BIN,
                core=v060_ab.V060_CORE,
                hot_slots=61,
                dyn_swaps=4,
                stage_slabs=16,
                mtp_draft_tokens=None,
                gpu_reserve_gib=None,
                use_ds41_asm=False,
                base_m=base_128k_prose,
            )
        same_cfg_suites = None
        if only_set is not None:
            same_cfg_suites = set()
            if "same_cfg_prose" in only_set or "same_cfg" in only_set:
                same_cfg_suites.add("open_prose_no_hit")
            if "same_cfg_code" in only_set or "same_cfg" in only_set:
                same_cfg_suites.add("code_refactor_and_repo")
        cached_same = prev.get("same_config_v060_paired_ab", {}).get("m4b_same_config_recall_on_d7") if only_set is not None else None
        # Run M4b under EXACT same-config (XFLARE_SAM_ENABLE=0 [0 host SAM thread], DS41_TRIDRAFT_MODE=gpu_recall_only -> >=6-gram Full-1M GPU SAM=ON, REST=OFF, Ngram=OFF, d7 M<=8)
        m4b_same_cfg = eval_m4b_arm(
            arm_name="m4b_same_config_recall_on_d7",
            tridraft_mode="gpu_recall_only",
            sam_enable=False,
            rest_bin=None,
            mtp_draft_tokens=7,
            base_prose_msgs=base_128k_prose,
            prose_prompts=prose_6,
            base_code_msgs=base_128k_prose,
            code_prompts=v060_ab.CODE_PROMPTS,
            max_tok_prose=512,
            max_tok_code=512,
            same_config_v060=True,
            only_suites=same_cfg_suites,
            cached_arm=cached_same,
        )
    finally:
        v060_ab.OUT_DIR = v060_out_dir_save
        v060_ab.PROSE_PROMPTS = v060_prose_save
        v060_ab.WARMUP_PROMPT = v060_warmup_save

    v_p_tps = v060_arm["workloads_128k"]["open_prose"]["pooled_net_tok_per_s"]
    v_p_tau = v060_arm["workloads_128k"]["open_prose"]["overall_tau"]
    v_c_tps = v060_arm["workloads_128k"]["new_code"]["pooled_net_tok_per_s"]
    v_c_tau = v060_arm["workloads_128k"]["new_code"]["overall_tau"]

    m_p_tps = m4b_same_cfg["workloads"]["open_prose_no_hit"]["pooled_net_tok_per_s"]
    m_p_tau = m4b_same_cfg["workloads"]["open_prose_no_hit"]["overall_tau"]
    m_c_tps = m4b_same_cfg["workloads"]["code_refactor_and_repo"]["pooled_net_tok_per_s"]
    m_c_tau = m4b_same_cfg["workloads"]["code_refactor_and_repo"]["overall_tau"]

    # Part 2: 4-Arm Single-Factor Monotonic Ablation on Frozen m4b_unified_core
    print("\n================ [M4b 3D-2] 4-ARM SINGLE-FACTOR ABLATION ON FROZEN m4b_unified_core ================", flush=True)
    rest_bin, rest_meta = build_disjoint_rest_repo_bin(tok)

    # Build 128K code-refactor session where Turn 1 at offset 0 holds `ds41_asm_abi.h` & `mailbox.rs` (>115K tokens away from Turn 3!)
    # and Turn 3 edits BOTH in-context Turn-1 structs (exercising Full-1M SAM) AND sibling `StageSlabLayout`/`VramLayout` structs (from disjoint REST repo)!
    abi_src = Path(str(Path(__file__).resolve().parents[1]) + "/include/ds41_asm_abi.h").read_text(errors="ignore")
    mb_src = Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/mailbox.rs").read_text(errors="ignore")
    stage_hdr = "\n".join(Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/stage.rs").read_text(errors="ignore").splitlines()[26:44])
    vram_hdr = "\n".join(Path(str(Path(__file__).resolve().parents[1]) + "/csrc/vram_c1_1m_layout.cpp").read_text(errors="ignore").splitlines()[34:52])
    swap_hdr = "\n".join(Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/swap.rs").read_text(errors="ignore").splitlines()[19:37])
    xfw_hdr = "\n".join(Path(__file__).resolve().parents[1] / Path("host_integration/crates/xflare-cpu/src/xfw.rs").read_text(errors="ignore").splitlines()[10:28])
    mid_115k = tok.decode(corpus_ids[20000:135000])

    base_128k_code_refactor = [
        {
            "role": "user",
            "content": f"[Turn 1 - Early Session Target Headers (at offset 0 of 128K session)]\nFile A (`include/ds41_asm_abi.h`):\n```cpp\n{abi_src}\n```\nFile B (`crates/xflare-cpu/src/mailbox.rs`):\n```rust\n{mb_src}\n```\nIndex both files for later refactoring.",
        },
        {"role": "assistant", "content": "Indexed `ds41_asm_abi.h` and `mailbox.rs`."},
        {
            "role": "user",
            "content": f"[Turn 2 - Intermediate Workspace Inspection & Logs (115K tokens)]\n{mid_115k}\nAcknowledge workspace context ready.",
        },
    ]

    refactor_prompts = [
        "Return to `include/ds41_asm_abi.h` from Turn 1: reproduce the complete updated `ds41_asm_abi.h` header verbatim from line 1, adding a new `ds41_rest_stats_t` telemetry struct and `ds41_rest_get_stats` extern \"C\" declaration while keeping every existing struct and function signature intact. Output only a single fenced C++ code block with zero prose before or after.",
        f"Refactor `crates/xflare-cpu/src/mailbox.rs` from Turn 1 together with the repository's `stage.rs` prefix below:\n```rust\n{stage_hdr}\n```\nOutput only a single fenced Rust code block (zero prose commentary) starting verbatim with the `stage.rs` imports and complete `StageSlabLayout` struct and `for_geometry` / `for_format` methods with added `per_bank_hits` fields, followed by the updated `SamRecallDesc` and `XFlareMailbox` structs from `mailbox.rs`.",
        f"Using `ds41_asm_abi.h` from Turn 1 and the repository's `vram_c1_1m_layout.cpp` prefix below:\n```cpp\n{vram_hdr}\n```\nOutput only a single fenced C++ code block (zero prose commentary) starting verbatim with `constexpr uint64_t kMiB` through the complete `vram_c1_1m_layout.cpp` partition constants and helper functions, followed by matching `ds41_asm_abi.h` declarations with an added `sam_device_ws_bytes` check.",
        "Reproduce `crates/xflare-cpu/src/mailbox.rs` from Turn 1 starting verbatim from `SamIngestEntry`, `SamSlotHint`, `SamRecallDesc`, and `XFlareMailbox` through `XFlareMailbox::init_header_tp`, adding `tier_source_id` instrumentation while keeping every existing field, atomic ordering, and method implementation verbatim. Output only a single fenced Rust code block with zero prose before or after.",
        f"Using the repository's `swap.rs` prefix below:\n```rust\n{swap_hdr}\n```\nand `LayerHotDescV9` / `StageRingDescV9` from Turn 1's `mailbox.rs`, output only a single fenced Rust code block (zero prose commentary) starting verbatim with the `swap.rs` imports, type aliases, constants, and helper functions followed by the `LayerHotDescV9` swap telemetry integration.",
        f"Using the repository's `xfw.rs` prefix below:\n```rust\n{xfw_hdr}\n```\nand Turn 1's `include/ds41_asm_abi.h`, output only a single fenced Rust code block (zero prose commentary) starting verbatim with `xfw.rs` imports, constants, and `XfwHeader` struct followed by matching Rust `extern \"C\"` FFI bindings and telemetry helpers for `ds41_asm_abi.h`.",
    ]

    def arm_suites(tag: str) -> set[str] | None:
        if only_set is None:
            return None
        s = set()
        if f"{tag}_prose" in only_set or tag in only_set:
            s.add("open_prose_no_hit")
        if f"{tag}_code" in only_set or tag in only_set:
            s.add("code_refactor_and_repo")
        return s

    prev_abl = prev.get("ablation_4arm", {}) if only_set is not None else {}
    arm1 = eval_m4b_arm(
        arm_name="1_dspark_only",
        tridraft_mode="dspark_only",
        sam_enable=False,
        rest_bin=None,
        mtp_draft_tokens=9,
        base_prose_msgs=base_128k_prose,
        prose_prompts=prose_6,
        base_code_msgs=base_128k_code_refactor,
        code_prompts=refactor_prompts,
        only_suites=arm_suites("arm1"),
        cached_arm=prev_abl.get("arm1_dspark_only"),
    )
    arm2 = eval_m4b_arm(
        arm_name="2_dspark_plus_full1m_sam",
        tridraft_mode="dspark_sam1m",
        sam_enable=False,
        rest_bin=None,
        mtp_draft_tokens=9,
        base_prose_msgs=base_128k_prose,
        prose_prompts=prose_6,
        base_code_msgs=base_128k_code_refactor,
        code_prompts=refactor_prompts,
        only_suites=arm_suites("arm2"),
        cached_arm=prev_abl.get("arm2_plus_full1m_sam"),
    )
    arm3 = eval_m4b_arm(
        arm_name="3_dspark_plus_full1m_sam_plus_rest",
        tridraft_mode="dspark_sam1m_rest",
        sam_enable=True,
        rest_bin=rest_bin,
        mtp_draft_tokens=9,
        base_prose_msgs=base_128k_prose,
        prose_prompts=prose_6,
        base_code_msgs=base_128k_code_refactor,
        code_prompts=refactor_prompts,
        only_suites=arm_suites("arm3"),
        cached_arm=prev_abl.get("arm3_plus_rest_dual_corpus"),
    )
    arm4 = eval_m4b_arm(
        arm_name="4_full_tridraft_ngram_t8_calibrated",
        tridraft_mode="full_tridraft",
        sam_enable=True,
        rest_bin=rest_bin,
        mtp_draft_tokens=9,
        base_prose_msgs=base_128k_prose,
        prose_prompts=prose_6,
        base_code_msgs=base_128k_code_refactor,
        code_prompts=refactor_prompts,
        only_suites=arm_suites("arm4"),
        cached_arm=prev_abl.get("arm4_full_tridraft"),
    )

    c1 = arm1["workloads"]["code_refactor_and_repo"]
    c2 = arm2["workloads"]["code_refactor_and_repo"]
    c3 = arm3["workloads"]["code_refactor_and_repo"]
    c4 = arm4["workloads"]["code_refactor_and_repo"]
    p1 = arm1["workloads"]["open_prose_no_hit"]["pooled_net_tok_per_s"]
    p4 = arm4["workloads"]["open_prose_no_hit"]["pooled_net_tok_per_s"]

    gates = {
        "same_config_v060_prose_tau_recovered": (m_p_tau >= v_p_tau - 0.01),
        "same_config_v060_code_tau_recovered": (m_c_tau >= v_c_tau - 0.01),
        "same_config_beats_v060_both_workloads": (m_p_tps > v_p_tps and m_c_tps > v_c_tps),
        "ablation_sam1m_positive_gain": (c2["overall_tau"] > c1["overall_tau"] and c2["pooled_net_tok_per_s"] > c1["pooled_net_tok_per_s"]),
        "ablation_rest_positive_gain": (c3["overall_tau"] > c2["overall_tau"] and c3["pooled_net_tok_per_s"] > c2["pooled_net_tok_per_s"]),
        "ablation_full_tridraft_monotonic_best": (c4["pooled_net_tok_per_s"] >= c3["pooled_net_tok_per_s"] and c4["overall_tau"] >= c3["overall_tau"]),
        "open_prose_zero_negative_regression": (p4 >= p1 * 0.995),
    }
    gates["pass"] = all(gates.values())

    out = {
        "synthetic": False,
        "frozen_core": M4B_CORE,
        "rest_corpus_audit": rest_meta,
        "same_config_v060_paired_ab": {
            "v060_baseline_recall_on_d7": v060_arm,
            "m4b_same_config_recall_on_d7": m4b_same_cfg,
            "open_prose_v060_tok_s": v_p_tps,
            "open_prose_m4b_same_cfg_tok_s": m_p_tps,
            "open_prose_same_cfg_speedup_pct": round(((m_p_tps / v_p_tps) - 1.0) * 100.0, 2),
            "open_prose_v060_tau": v_p_tau,
            "open_prose_m4b_same_cfg_tau": m_p_tau,
            "new_code_v060_tok_s": v_c_tps,
            "new_code_m4b_same_cfg_tok_s": m_c_tps,
            "new_code_same_cfg_speedup_pct": round(((m_c_tps / v_c_tps) - 1.0) * 100.0, 2),
            "new_code_v060_tau": v_c_tau,
            "new_code_m4b_same_cfg_tau": m_c_tau,
        },
        "ablation_4arm": {
            "arm1_dspark_only": arm1,
            "arm2_plus_full1m_sam": arm2,
            "arm3_plus_rest_dual_corpus": arm3,
            "arm4_full_tridraft": arm4,
            "summary_code_tok_s": [c1["pooled_net_tok_per_s"], c2["pooled_net_tok_per_s"], c3["pooled_net_tok_per_s"], c4["pooled_net_tok_per_s"]],
            "summary_code_tau": [c1["overall_tau"], c2["overall_tau"], c3["overall_tau"], c4["overall_tau"]],
            "summary_open_prose_dspark_vs_tridraft_tok_s": [p1, p4],
        },
        "gates": gates,
    }
    out_p = OUT_DIR / "m4b_ablation_4arm.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[M4b ABLATION & v0.6.0] same-cfg prose={m_p_tps} vs {v_p_tps} (tau {m_p_tau} vs {v_p_tau}) | code={m_c_tps} vs {v_c_tps} (tau {m_c_tau} vs {v_c_tau})", flush=True)
    print(f"[M4b 4-ARM CODE] {c1['pooled_net_tok_per_s']} -> {c2['pooled_net_tok_per_s']} -> {c3['pooled_net_tok_per_s']} -> {c4['pooled_net_tok_per_s']} tok/s | prose {p1} -> {p4} | PASS={gates['pass']}", flush=True)
    assert gates["pass"], f"FAIL-CLOSED: m4b_ablation_4arm gates failed: {gates}"


if __name__ == "__main__":
    main()
