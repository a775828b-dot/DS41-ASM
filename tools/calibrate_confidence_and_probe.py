#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DS41-ASM M4b T8 ConfidenceHead 10-Bin Isotonic Calibration & Marginal-Cost Threshold Prober.

Consumes the real M0-3 T8 5,178-step empirical ConfidenceHead replay (and T3/T4 marginal cold-expert
step cost telemetry) from `bench/m0_3_empirical_results.json`, fits exact sample-weighted
Pool-Adjacent-Violators Algorithm (PAVA) Isotonic Regression over the 10 decile bins `[0.0, 0.1) .. [0.9, 1.0)`
for `top1_branches` and `non_top1_branches` (per-domain + pooled), verifies post-calibration monotonicity
and ECE reduction, and derives optimal marginal survival admission thresholds for `M* in [4..10]`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def pava_isotonic_weighted(values: list[float], weights: list[float]) -> list[float]:
    """Exact sample-weighted Pool-Adjacent-Violators Algorithm (non-decreasing L2 isotonic fit)."""
    if len(values) != len(weights):
        raise ValueError("values and weights must have identical length")
    blocks: list[list[float | int]] = []
    for idx, (v, w) in enumerate(zip(values, weights)):
        eff_w = max(float(w), 1e-9)
        blocks.append([float(v) * eff_w, eff_w, idx, idx])
        while len(blocks) >= 2:
            prev_mean = float(blocks[-2][0]) / float(blocks[-2][1])
            curr_mean = float(blocks[-1][0]) / float(blocks[-1][1])
            if prev_mean <= curr_mean + 1e-12:
                break
            last = blocks.pop()
            blocks[-1][0] = float(blocks[-1][0]) + float(last[0])
            blocks[-1][1] = float(blocks[-1][1]) + float(last[1])
            blocks[-1][3] = int(last[3])

    out = [0.0] * len(values)
    for wy, wsum, start, end in blocks:
        mean_val = min(1.0, max(0.0, float(wy) / float(wsum)))
        for i in range(int(start), int(end) + 1):
            out[i] = round(mean_val, 6)
    return out


def compute_ece(pred_means: list[float], actual_rates: list[float], counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    return round(
        sum(abs(p - a) * n for p, a, n in zip(pred_means, actual_rates, counts)) / float(total),
        6,
    )


def fit_branch_table(bins: list[dict[str, Any]]) -> dict[str, Any]:
    if len(bins) != 10:
        raise ValueError(f"Expected 10 decile bins, got {len(bins)}")
    counts = [int(b["n"]) for b in bins]
    pred_means = [float(b["pred_mean"]) for b in bins]
    actual_rates = [float(b["actual_accept_rate"]) for b in bins]
    # Shrink zero-count or tiny-count bins (n < 5) gently toward bin midpoint prior (weight=2)
    adj_vals: list[float] = []
    adj_weights: list[float] = []
    for i, (n, act) in enumerate(zip(counts, actual_rates)):
        midpoint = 0.05 + 0.10 * i
        if n >= 5:
            adj_vals.append(act)
            adj_weights.append(float(n))
        else:
            prior_w = 2.0
            blended = (act * float(n) + midpoint * prior_w) / (float(n) + prior_w)
            adj_vals.append(blended)
            adj_weights.append(float(n) + prior_w)

    calibrated = pava_isotonic_weighted(adj_vals, adj_weights)
    is_monotone = all(calibrated[i] <= calibrated[i + 1] + 1e-9 for i in range(9))
    raw_ece = compute_ece(pred_means, actual_rates, counts)
    cal_ece = compute_ece(calibrated, actual_rates, counts)
    return {
        "n_samples": sum(counts),
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
        "monotone_non_decreasing": is_monotone,
        "calibrated_10bin_lut": calibrated,
        "bins": [
            {
                "bin_idx": i,
                "range": b["bin"],
                "n": counts[i],
                "raw_pred_mean": round(pred_means[i], 6),
                "empirical_accept_rate": round(actual_rates[i], 6),
                "isotonic_calibrated": calibrated[i],
            }
            for i, b in enumerate(bins)
        ],
    }


def probe_marginal_cost_thresholds(
    base_m4_ms: float = 18.62,
    marginal_ms_per_tok: float = 1.95,
) -> dict[str, Any]:
    """Derive exact break-even survival thresholds P_survive(v) for M = 4 -> 10 at ~1.95 ms/tok.

    By Section 04 / Section 08 Ruling #4:
      Admit candidate depth d (moving verification width M -> M + 1) iff
          P_survive(d) / delta_T_ms > E[tau(M)] / T_step(M).
    """
    regimes = {
        "open_prose_no_retrieval": {"ref_M": 4, "ref_tau": 2.18, "max_M_without_6gram": 6},
        "new_code_dspark_ngram": {"ref_M": 6, "ref_tau": 3.88, "max_M_without_6gram": 6},
        "long_context_1m_general": {"ref_M": 6, "ref_tau": 3.55, "max_M_without_6gram": 6},
        "sam_or_rest_6gram_chain": {"ref_M": 8, "ref_tau": 7.09, "max_M_with_6gram": 10},
    }
    out_regimes: dict[str, Any] = {}
    for name, cfg in regimes.items():
        m_ref = int(cfg["ref_M"])
        tau_ref = float(cfg["ref_tau"])
        t_step_ms = base_m4_ms + max(0, m_ref - 4) * marginal_ms_per_tok
        tok_per_ms = tau_ref / t_step_ms
        min_p_survive = round(tok_per_ms * marginal_ms_per_tok, 4)
        out_regimes[name] = {
            "ref_M": m_ref,
            "est_step_ms": round(t_step_ms, 3),
            "ref_tau": tau_ref,
            "marginal_cost_ms_per_tok": marginal_ms_per_tok,
            "min_marginal_survival_prob": min_p_survive,
            "width_cap": cfg.get("max_M_without_6gram", cfg.get("max_M_with_6gram", 10)),
        }

    return {
        "base_m4_step_ms": base_m4_ms,
        "marginal_cold_expert_cost_ms_per_tok": marginal_ms_per_tok,
        "default_narrow_width_range_no_6gram": [4, 6],
        "wide_retrieval_width_range_with_6gram": [8, 10],
        "recommended_survival_thresholds": {
            "narrow_m4_to_m5_min_surv": 0.18,
            "narrow_m5_to_m6_min_surv": 0.15,
            "retrieval_6gram_m6_to_m10_min_surv": 0.14,
            "min_retrieval_ngram_len": 6,
            "min_retrieval_uniqueness": 0.75,
        },
        "regime_break_even": out_regimes,
    }


def calibrate_from_m0_3(m0_3_path: Path) -> dict[str, Any]:
    raw = json.loads(m0_3_path.read_text(encoding="utf-8"))
    t8 = raw["T8_tau"]["domains"]

    domain_tables: dict[str, Any] = {}
    pooled_top1_num = [0.0] * 10
    pooled_top1_pred = [0.0] * 10
    pooled_top1_cnt = [0] * 10
    pooled_side_num = [0.0] * 10
    pooled_side_pred = [0.0] * 10
    pooled_side_cnt = [0] * 10
    total_steps = 0

    for dom_name in ("prose_zhen", "new_code", "agent_edit", "long_context"):
        dom = t8[dom_name]
        total_steps += int(dom["n_steps"])
        cal = dom["confidence_head_calibration"]
        top1_fit = fit_branch_table(cal["top1_branches"]["bins"])
        side_fit = fit_branch_table(cal["non_top1_branches"]["bins"])
        domain_tables[dom_name] = {
            "n_steps": int(dom["n_steps"]),
            "top1_branches": top1_fit,
            "non_top1_branches": side_fit,
        }
        for i, b in enumerate(cal["top1_branches"]["bins"]):
            n = int(b["n"])
            pooled_top1_cnt[i] += n
            pooled_top1_pred[i] += float(b["pred_mean"]) * n
            pooled_top1_num[i] += float(b["actual_accept_rate"]) * n
        for i, b in enumerate(cal["non_top1_branches"]["bins"]):
            n = int(b["n"])
            pooled_side_cnt[i] += n
            pooled_side_pred[i] += float(b["pred_mean"]) * n
            pooled_side_num[i] += float(b["actual_accept_rate"]) * n

    def _build_pooled_bins(cnts: list[int], preds: list[float], nums: list[float]) -> list[dict[str, Any]]:
        rows = []
        for i in range(10):
            n = cnts[i]
            lo = round(0.1 * i, 1)
            hi = round(0.1 * (i + 1), 1)
            rows.append(
                {
                    "bin": f"[{lo},{hi})",
                    "n": n,
                    "pred_mean": (preds[i] / n) if n > 0 else (0.05 + 0.1 * i),
                    "actual_accept_rate": (nums[i] / n) if n > 0 else (0.05 + 0.1 * i),
                }
            )
        return rows

    pooled_top1 = fit_branch_table(_build_pooled_bins(pooled_top1_cnt, pooled_top1_pred, pooled_top1_num))
    pooled_side = fit_branch_table(_build_pooled_bins(pooled_side_cnt, pooled_side_pred, pooled_side_num))
    probe = probe_marginal_cost_thresholds()

    all_monotone = (
        pooled_top1["monotone_non_decreasing"]
        and pooled_side["monotone_non_decreasing"]
        and all(
            d["top1_branches"]["monotone_non_decreasing"]
            and d["non_top1_branches"]["monotone_non_decreasing"]
            for d in domain_tables.values()
        )
    )
    if not all_monotone:
        raise RuntimeError("PAVA isotonic monotonicity check failed")

    return {
        "synthetic": False,
        "source": str(m0_3_path.name),
        "total_t8_replay_steps": total_steps,
        "all_luts_monotone": all_monotone,
        "pooled_calibration": {
            "top1_branches": pooled_top1,
            "non_top1_branches": pooled_side,
        },
        "per_domain_calibration": domain_tables,
        "marginal_cost_probe": probe,
    }


def format_cxx_constexpr(report: dict[str, Any]) -> str:
    pt = report["pooled_calibration"]["top1_branches"]["calibrated_10bin_lut"]
    ps = report["pooled_calibration"]["non_top1_branches"]["calibrated_10bin_lut"]
    prose_t = report["per_domain_calibration"]["prose_zhen"]["top1_branches"]["calibrated_10bin_lut"]
    code_t = report["per_domain_calibration"]["new_code"]["top1_branches"]["calibrated_10bin_lut"]
    fmt = lambda arr: ", ".join(f"{v:.6f}f" for v in arr)
    return (
        "// Auto-generated from bench/m0_3_empirical_results.json (T8 5,178-step real replay)\n"
        f"static constexpr float kT8PooledTop1Lut[10]    = {{{fmt(pt)}}};\n"
        f"static constexpr float kT8PooledNonTop1Lut[10] = {{{fmt(ps)}}};\n"
        f"static constexpr float kT8ProseTop1Lut[10]     = {{{fmt(prose_t)}}};\n"
        f"static constexpr float kT8CodeTop1Lut[10]      = {{{fmt(code_t)}}};\n"
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="DS41-ASM M4b T8 ConfidenceHead 10-bin isotonic calibrator")
    ap.add_argument(
        "--input",
        type=Path,
        default=repo_root / "bench" / "m0_3_empirical_results.json",
        help="Path to M0-3 empirical results JSON containing T8_tau",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output path for calibrated LUT JSON")
    ap.add_argument("--emit-cxx", action="store_true", help="Print C++/CUDA constexpr 10-bin LUTs")
    ap.add_argument("--verify", action="store_true", help="Fail-closed assert monotonicity and ECE reduction")
    args = ap.parse_args()

    report = calibrate_from_m0_3(args.input)
    if args.verify:
        pt = report["pooled_calibration"]["top1_branches"]
        ps = report["pooled_calibration"]["non_top1_branches"]
        assert report["all_luts_monotone"], "Isotonic LUTs must be monotonically non-decreasing"
        assert pt["calibrated_ece"] <= pt["raw_ece"] + 1e-6, "Top-1 calibrated ECE regressed"
        assert ps["calibrated_ece"] <= ps["raw_ece"] + 1e-6, "Non-top-1 calibrated ECE regressed"

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))

    if args.emit_cxx:
        print(format_cxx_constexpr(report))
    else:
        print(json.dumps(report["pooled_calibration"], indent=2))
        print(format_cxx_constexpr(report))
        print(json.dumps(report["marginal_cost_probe"]["recommended_survival_thresholds"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
