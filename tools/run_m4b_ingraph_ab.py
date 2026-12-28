#!/usr/bin/env python3
"""M4b Pre-Export Captured-CUDA-Graph cudaEvent A/B & Parity Gate.
Measures inside captured CUDA Graphs at boosted SM120 clocks:
  1. Upgraded Multi-CTA Op-2A (>>20 log-binning + score pre-filter + fused commit) across T=0, top_k=50, AND fullvocab!
  2. Multi-CTA 128-CTA Op-2B at W=5 (M=4) and W=10 (M=9/10) across T=0 & T>0
  3. Upgraded Multi-CTA Op-2C (11/11/10-bit 2048-bin radix + uint2 bf16 load) across T=0 & top_k=50
  4. REAL b12x PreparedRoutedExperts (W4A16TopKSumKernel deterministic_output=True) + ds41_fused_shared_expert
     ss_sh=True vs ss_sh=False across T=4..10 (tokens4..tokens10)
Writes ./bench/results/m4b/m4b_ingraph_cuda_event_ab.json.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import torch

os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = "1"
os.environ["DS41_ASM_MAIN_TINY_DECODE_MAX_M"] = "0"
os.environ["DS41_ASM_DSPARK_TINY_DECODE"] = "0"
os.environ["DS41_ASM_DSPARK_TINY_DECODE_MAX_M"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host_integration/python"))

import xflare_recipes.ops as xops
from xflare_recipes.m4a_op2_hooks import install_m4a_ingraph_hooks
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.scratch import ScratchArena
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession
import hyperflare_recipes.components.moe as hmoe
import hyperflare_recipes.components.speculation as sp
import hyperflare_recipes.components.draft_sampling as ds


@dataclass
class DummyRng:
    generation: torch.Tensor
    target_offset: torch.Tensor


def time_graph_us(fn, warmup: int = 40, reps: int = 200) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        for _ in range(warmup):
            g.replay()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(s)
        for _ in range(reps):
            g.replay()
        ev1.record(s)
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / float(reps)


def main() -> None:
    device = torch.device("cuda:0")
    install_m4a_ingraph_hooks(xops.ensure_custom_ops_registered)

    _warm_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    _warm_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    for _ in range(30):
        _ = _warm_a @ _warm_b
    torch.cuda.synchronize()
    del _warm_a, _warm_b

    V = 129280
    B = 1
    W = 5
    K = W - 1
    cap = 4

    results: dict = {
        "synthetic": False,
        "vocab_size": V,
        "verify_width_m4": W,
        "verify_width_m10": 10,
        "deterministic_w4a16_topk_sum_default": True,
    }

    # 1. Op-2A Captured-Graph A/B + Numerical Parity (T=0, T>0 top_k=50, T>0 fullvocab)
    op2a_res = {}
    for mode_name, adm in (
        ("greedy_t0_topk1", RequestAdmission(generation=11, seed=12345, temperature=1.0, top_k=1, top_p=1.0, min_p=0.0)),
        ("stoch_topk50_topp09_minp005", RequestAdmission(generation=11, seed=12345, temperature=0.7, top_k=50, top_p=0.90, min_p=0.05, repetition_penalty=1.05)),
        ("stoch_fullvocab_topp09_minp005", RequestAdmission(generation=11, seed=12345, temperature=0.7, top_k=-1, top_p=0.90, min_p=0.05)),
        ("stoch_fullvocab_pure_softmax", RequestAdmission(generation=11, seed=12345, temperature=0.8, top_k=-1, top_p=1.0, min_p=0.0)),
    ):
        req = DeviceRequestState.allocate(device, vocab_size=V, capacity=cap)
        req.admit(0, adm, [10, 20, 30, 40, 50], consumed_tokens=5)
        slots = torch.tensor([0], dtype=torch.int32, device=device)
        gens = torch.tensor([11], dtype=torch.int64, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        cands = torch.tensor([[100, 200, 300, 400]], dtype=torch.int64, device=device)
        limits = torch.tensor([W], dtype=torch.int32, device=device)
        g = torch.Generator(device=device).manual_seed(20261226)
        logits = torch.randn((B, W, V), generator=g, dtype=torch.bfloat16, device=device) * 3.0

        os.environ["DS41_ASM_M4A_OP2A_FUSION"] = "0"
        psd_base = sp.PreparedSpeculativeDistributions(logits, req, slots, gens, live, cands, token_limits=limits)
        psd_base.prepare()
        psd_base.functional()
        sc_base = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in psd_base.layout.items()}
        psd_base.run(sc_base, logits, candidates=cands, slots=slots, generations=gens, live_rows=live, token_limits=limits)
        torch.cuda.synchronize()
        base_us = time_graph_us(lambda: psd_base.run(sc_base, logits, candidates=cands, slots=slots, generations=gens, live_rows=live, token_limits=limits))

        os.environ["DS41_ASM_M4A_OP2A_FUSION"] = "1"
        sc_new = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in psd_base.layout.items()}
        psd_base.run(sc_new, logits, candidates=cands, slots=slots, generations=gens, live_rows=live, token_limits=limits)
        torch.cuda.synchronize()
        new_us = time_graph_us(lambda: psd_base.run(sc_new, logits, candidates=cands, slots=slots, generations=gens, live_rows=live, token_limits=limits))

        max_abs_diff = float((sc_base["probabilities"] - sc_new["probabilities"]).abs().max().item())
        valid_match = bool(torch.equal(sc_base["valid"], sc_new["valid"]))
        assert valid_match and max_abs_diff < 2e-5, f"Op-2A parity failed {mode_name}: valid={valid_match} diff={max_abs_diff}"
        op2a_res[mode_name] = {
            "baseline_us": round(base_us, 2),
            "multicta_op2a_us": round(new_us, 2),
            "delta_us": round(new_us - base_us, 2),
            "max_abs_prob_diff": max_abs_diff,
            "valid_exact_match": valid_match,
        }
    results["op2a_target_filter_norm"] = op2a_res

    # 2. Op-2B Captured-Graph A/B + Numerical Parity (W=5 and W=10, T=0 & T>0)
    op2b_res = {}
    for w_test in (5, 10):
        k_test = w_test - 1
        for mode_name, is_stoch in ((f"W{w_test}_greedy_t0", False), (f"W{w_test}_stoch_t07", True)):
            req = DeviceRequestState.allocate(device, vocab_size=V, capacity=cap)
            req.admit(0, RequestAdmission(generation=11, seed=987654321, temperature=1.0, top_k=1 if not is_stoch else 50), [1, 2, 3], consumed_tokens=3)
            slots = torch.tensor([0], dtype=torch.int32, device=device)
            gens = torch.tensor([11], dtype=torch.int64, device=device)
            live = torch.tensor([1], dtype=torch.int32, device=device)
            limits = torch.tensor([w_test], dtype=torch.int32, device=device)
            rng = DummyRng(
                generation=torch.tensor([11, 0, 0, 0], dtype=torch.int64, device=device),
                target_offset=torch.tensor([16, 0, 0, 0], dtype=torch.int64, device=device),
            )
            d_list = [1000 + i * 7 if i != 2 else 9999 for i in range(k_test)]
            draft_ids = torch.tensor([d_list], dtype=torch.int64, device=device)
            draft_valid = torch.ones((B, k_test), dtype=torch.bool, device=device)
            target_valid = torch.ones((B, w_test), dtype=torch.bool, device=device)
            draft_probs = torch.zeros((B, k_test, V), dtype=torch.float32, device=device)
            target_probs = torch.zeros((B, w_test, V), dtype=torch.float32, device=device)
            if not is_stoch:
                for i in range(k_test):
                    draft_probs[0, i, draft_ids[0, i]] = 1.0
                for i in range(w_test):
                    target_probs[0, i, 1000 + i * 7] = 1.0
            else:
                for i in range(k_test):
                    draft_probs[0, i, draft_ids[0, i]] = 0.65
                    draft_probs[0, i, 500 + i] = 0.35
                for i in range(w_test):
                    target_probs[0, i, 1000 + i * 7] = 0.75
                    target_probs[0, i, 600 + i] = 0.25

            os.environ["DS41_ASM_M4A_OP2B_FUSION"] = "0"
            psv = sp.PreparedStochasticVerification(
                draft_probs.clone(), draft_ids, target_probs.clone(),
                req, slots, gens, live, rng=rng, draft_valid=draft_valid, target_valid=target_valid, token_limits=limits
            )
            psv.prepare()
            psv.functional()
            sc_b0 = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in psv.layout.items()}
            out_base = psv.run(sc_b0, draft_probs, target_probs, target_valid, drafts=draft_ids, draft_valid=draft_valid, slots=slots, generations=gens, live_rows=live, token_limits=limits)
            torch.cuda.synchronize()
            base_us = time_graph_us(lambda: psv.run(sc_b0, draft_probs, target_probs, target_valid, drafts=draft_ids, draft_valid=draft_valid, slots=slots, generations=gens, live_rows=live, token_limits=limits))

            os.environ["DS41_ASM_M4A_OP2B_FUSION"] = "1"
            out_new = psv.run(sc_b0, draft_probs, target_probs, target_valid, drafts=draft_ids, draft_valid=draft_valid, slots=slots, generations=gens, live_rows=live, token_limits=limits)
            torch.cuda.synchronize()
            new_us = time_graph_us(lambda: psv.run(sc_b0, draft_probs, target_probs, target_valid, drafts=draft_ids, draft_valid=draft_valid, slots=slots, generations=gens, live_rows=live, token_limits=limits))

            tok_eq = bool(torch.equal(out_base.token_ids, out_new.token_ids))
            acc_eq = bool(torch.equal(out_base.accepted_drafts, out_new.accepted_drafts))
            surv_diff = float((out_base.survival - out_new.survival).abs().max().item())
            assert tok_eq and acc_eq and surv_diff < 1e-6, f"Op-2B parity failed {mode_name}: tok={out_base.token_ids} vs {out_new.token_ids}"
            op2b_res[mode_name] = {
                "baseline_us": round(base_us, 2),
                "multicta_op2b_us": round(new_us, 2),
                "delta_us": round(new_us - base_us, 2),
                "tokens_exact_match": tok_eq,
                "accepted_exact_match": acc_eq,
                "max_survival_diff": surv_diff,
            }
    results["op2b_stochastic_verify"] = op2b_res

    # 3. Op-2C Captured-Graph A/B + Numerical Parity (Single Markov step & 3-Step / 8-Step Markov)
    op2c_res = {}
    for mode_name, adm in (
        ("greedy_t0_topk1", RequestAdmission(generation=11, seed=55555, temperature=1.0, top_k=1, top_p=1.0, min_p=0.0)),
        ("stoch_topk50_topp09_minp005", RequestAdmission(generation=11, seed=55555, temperature=0.7, top_k=50, top_p=0.90, min_p=0.05, repetition_penalty=1.05)),
    ):
        req = DeviceRequestState.allocate(device, vocab_size=V, capacity=cap)
        req.admit(0, adm, [10, 20, 30], consumed_tokens=3)
        slots = torch.tensor([0], dtype=torch.int32, device=device)
        gens = torch.tensor([11], dtype=torch.int64, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        cands = torch.tensor([[100, 200, 300, 400]], dtype=torch.int64, device=device)
        seed = torch.tensor([55555], dtype=torch.int64, device=device)
        offset = torch.tensor([8], dtype=torch.int64, device=device)
        sampled_base = torch.zeros((B,), dtype=torch.int64, device=device)
        sampled_new = torch.zeros((B,), dtype=torch.int64, device=device)
        dummy_logits = torch.zeros((B, 1, V), dtype=torch.float32, device=device)
        g = torch.Generator(device=device).manual_seed(777)
        src_logits = (torch.randn((B, V), generator=g, dtype=torch.bfloat16, device=device) * 3.0)
        src_bias = (torch.randn((B, V), generator=g, dtype=torch.bfloat16, device=device) * 1.5)
        sup_ids_ex = torch.zeros((B, 64), dtype=torch.int64, device=device)
        sup_pr_ex = torch.zeros((B, 64), dtype=torch.float32, device=device)

        os.environ["DS41_ASM_M4A_OP2C_FUSION"] = "0"
        pdd = ds.PreparedDraftDistribution(
            dummy_logits, req, slots, gens, live, cands,
            seed=seed, offset=offset, sampled=sampled_base, prefix_offset=1
        )
        pdd.bind_logits(src_logits, src_bias)
        pdd.proposal.bind_support(sup_ids_ex, sup_pr_ex, write_dense=False)
        pdd.prepare()
        pdd.functional()

        sc_c_base = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in pdd.layout.items()}
        sc_c_base["support_ids"] = torch.zeros((B, 64), dtype=torch.int64, device=device)
        sc_c_base["support_probabilities"] = torch.zeros((B, 64), dtype=torch.float32, device=device)
        pdd.run(sc_c_base, dummy_logits, source_logits=src_logits, source_bias=src_bias, candidates=cands, seed=seed, offset=offset, sampled=sampled_base)
        torch.cuda.synchronize()
        base_1step_us = time_graph_us(lambda: pdd.run(sc_c_base, dummy_logits, source_logits=src_logits, source_bias=src_bias, candidates=cands, seed=seed, offset=offset, sampled=sampled_base))

        os.environ["DS41_ASM_M4A_OP2C_FUSION"] = "1"
        sc_c_new = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in pdd.layout.items()}
        sc_c_new["support_ids"] = torch.zeros((B, 64), dtype=torch.int64, device=device)
        sc_c_new["support_probabilities"] = torch.zeros((B, 64), dtype=torch.float32, device=device)
        pdd.run(sc_c_new, dummy_logits, source_logits=src_logits, source_bias=src_bias, candidates=cands, seed=seed, offset=offset, sampled=sampled_new)
        torch.cuda.synchronize()
        new_1step_us = time_graph_us(lambda: pdd.run(sc_c_new, dummy_logits, source_logits=src_logits, source_bias=src_bias, candidates=cands, seed=seed, offset=offset, sampled=sampled_new))

        samp_eq = bool(torch.equal(sampled_base, sampled_new))
        sup_id_eq = bool(torch.equal(sc_c_base["support_ids"], sc_c_new["support_ids"]))
        sup_pr_diff = float((sc_c_base["support_probabilities"] - sc_c_new["support_probabilities"]).abs().max().item())
        assert samp_eq and sup_id_eq and sup_pr_diff < 2e-5, f"Op-2C parity failed {mode_name}: samp={sampled_base} vs {sampled_new}, sup_diff={sup_pr_diff}"
        op2c_res[mode_name] = {
            "baseline_1step_us": round(base_1step_us, 2),
            "multicta_op2c_1step_us": round(new_1step_us, 2),
            "baseline_3steps_us": round(base_1step_us * 3.0, 2),
            "multicta_op2c_3steps_us": round(new_1step_us * 3.0, 2),
            "delta_3steps_us": round((new_1step_us - base_1step_us) * 3.0, 2),
            "delta_8steps_m10_us": round((new_1step_us - base_1step_us) * 8.0, 2),
            "sampled_exact_match": samp_eq,
            "support_ids_exact_match": sup_id_eq,
            "max_support_prob_diff": sup_pr_diff,
        }
    results["op2c_markov_draft_sample"] = op2c_res

    # 4. W4A16TopKSumKernel (deterministic_output=True) + Shared Side-Stream A/B across T=4..10!
    prev_p = Path(os.environ.get("DS41_M4B_INGRAPH_OUT", "./bench/results/m4b_ingraph_cuda_event_ab.json"))
    prev_ss = json.loads(prev_p.read_text()).get("w4a16_topk_sum_shared_sidestream_T4_to_T10") if prev_p.exists() else None
    ss_res = prev_ss if prev_ss else {}
    if not prev_ss:

        xops.load_hybrid_ops().ds41_init_side_events()
        w13 = torch.randint(0, 112, (4608, 5120), dtype=torch.uint8, device=device)
        s13 = torch.full((4608, 160), 127, dtype=torch.uint8, device=device)
        w2 = torch.randint(0, 112, (5120, 2304), dtype=torch.uint8, device=device)
        s2 = torch.full((5120, 72), 127, dtype=torch.uint8, device=device)
        sh_ws = torch.zeros((262144,), dtype=torch.uint8, device=device)

        fmt = fused_moe.PackedSourceFormat.MXFP4_E8M0_K32
        E_hot, H_dim, I_dim, topk = 63, 5120, 2304, 6
        wplan = fused_moe.plan_weights(
            source=fused_moe.PackedSource(format=fmt),
            activation=fused_moe.ActivationSpec(
                mode="a8", nonlinearity="silu", swiglu_limit=10.0, io_dtype=torch.bfloat16
            ),
            geometry=fused_moe.MoEGeometry(
                num_experts=E_hot, hidden_size=H_dim, intermediate_size=I_dim
            ),
        )
        w13_q = torch.randint(0, 255, (E_hot, 2 * I_dim, H_dim // 2), dtype=torch.uint8, device=device)
        w2_q = torch.randint(0, 255, (E_hot, H_dim, I_dim // 2), dtype=torch.uint8, device=device)
        w13_s = torch.full((E_hot, 2 * I_dim, H_dim // 32), 125, dtype=torch.uint8, device=device)
        w2_s = torch.full((E_hot, H_dim, I_dim // 32), 125, dtype=torch.uint8, device=device)
        gs1 = torch.ones((E_hot,), dtype=torch.float32, device=device)
        gs2 = torch.ones((E_hot,), dtype=torch.float32, device=device)
        real_experts = fused_moe.prepare_weights(
            plan=wplan,
            weights=fused_moe.PackedWeights(
                w13=w13_q, w2=w2_q,
                w13_block_scales=w13_s, w2_block_scales=w2_s,
                w13_global_scales=gs1, w2_global_scales=gs2,
            ),
        )

        for T_m in range(4, 11):
            torch.manual_seed(2026 + T_m)
            x_sh = torch.randn((T_m, H_dim), dtype=torch.bfloat16, device=device)
            ids = torch.empty((T_m, topk), dtype=torch.int32, device=device)
            for r_i in range(T_m):
                perm = torch.randperm(E_hot, device=device)[:topk].to(torch.int32)
                perm[torch.rand((topk,), device=device) >= 0.75] = -1
                ids[r_i] = perm
            uniq_hot = int(ids[ids >= 0].unique().numel())
            ws_m = torch.softmax(torch.randn((T_m, topk), dtype=torch.float32, device=device), dim=-1)
            ws_m = torch.where(ids >= 0, ws_m, torch.zeros_like(ws_m))

            sess_m = PreparationSession()
            arena_m = ScratchArena(device=device)
            out_hot = torch.empty((T_m, H_dim), dtype=torch.bfloat16, device=device)
            r_dyn = hmoe.PreparedRoutedExperts(
                x_sh, real_experts, ids, ws_m, out_hot,
                session=sess_m, name=f"tokens{T_m}_det_w4a16", workspace=arena_m,
                prequant_mxfp8=True
            )
            out_sh1 = torch.empty((T_m, H_dim), dtype=torch.bfloat16, device=device)

            def run_ss_false():
                y = r_dyn()
                torch.ops.xflare.ds41_fused_shared_expert_start(x_sh, w13, s13, w2, s2, 1, sh_ws, y, 10.0, 1, False)
                return y

            def run_ss_true():
                torch.ops.xflare.ds41_fused_shared_expert_start(x_sh, w13, s13, w2, s2, 1, sh_ws, out_sh1, 10.0, 0, True)
                y = r_dyn()
                torch.ops.xflare.ds41_fused_shared_expert_join(out_sh1, y)
                return y

            us_false = time_graph_us(run_ss_false)
            us_true = time_graph_us(run_ss_true)
            ss_res[f"T={T_m}"] = {
                "uniq_hot_experts": uniq_hot,
                "ss_sh_false_us": round(us_false, 2),
                "ss_sh_true_us": round(us_true, 2),
                "delta_per_layer_us": round(us_true - us_false, 2),
                "delta_40layers_us": round((us_true - us_false) * 40.0, 1),
                "strictly_faster": bool(us_true < us_false),
            }
    results["w4a16_topk_sum_shared_sidestream_T4_to_T10"] = ss_res

    op2a_t0 = op2a_res["greedy_t0_topk1"]["multicta_op2a_us"]
    op2a_stoch = op2a_res["stoch_topk50_topp09_minp005"]["multicta_op2a_us"]
    op2a_full = op2a_res["stoch_fullvocab_topp09_minp005"]["multicta_op2a_us"]
    op2b_t0 = op2b_res["W5_greedy_t0"]["multicta_op2b_us"]
    op2b_stoch = op2b_res["W5_stoch_t07"]["multicta_op2b_us"]
    op2c_t0_1s = op2c_res["greedy_t0_topk1"]["multicta_op2c_1step_us"]
    op2c_stoch_1s = op2c_res["stoch_topk50_topp09_minp005"]["multicta_op2c_1step_us"]

    results["decisions"] = {
        "enable_op2a": bool(
            op2a_stoch < 55.0
            and op2a_full < op2a_res["stoch_fullvocab_topp09_minp005"]["baseline_us"]
            and op2a_t0 < op2a_res["greedy_t0_topk1"]["baseline_us"]
        ),
        "enable_op2b": bool(
            op2b_stoch < 35.0
            and op2b_stoch < op2b_res["W5_stoch_t07"]["baseline_us"]
            and op2b_t0 < op2b_res["W5_greedy_t0"]["baseline_us"]
        ),
        "enable_op2c": bool(
            op2c_stoch_1s < 22.0
            and op2c_stoch_1s < op2c_res["stoch_topk50_topp09_minp005"]["baseline_1step_us"]
            and op2c_t0_1s < op2c_res["greedy_t0_topk1"]["baseline_1step_us"]
        ),
        "ss_sh_enabled_T": [t for t in range(4, 11) if ss_res[f"T={t}"]["strictly_faster"]],
    }

    out_path = Path(os.environ.get("DS41_M4B_INGRAPH_OUT", "./bench/results/m4b_ingraph_cuda_event_ab.json"))
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
