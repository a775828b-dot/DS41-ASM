#!/usr/bin/env python3
"""
DS41-ASM M0-1 Offline Telemetry, Exact 48-Shard Tensor/Codec Audit (0-ULP) & Dual-Source SAM/REST Scan.
100% read-only on model shards and benchmark logs; zero GPU/CPU contention.
"""
import argparse
import glob
import heapq
import json
import math
import os
import re
import struct
import time
from collections import Counter
import numpy as np


def build_canonical_huffman_lengths(counts, max_bits=12):
    """Build prefix-free code bit-lengths (<= max_bits) from symbol frequency dict/array."""
    nonzero = [(int(c), sym) for sym, c in enumerate(counts) if c > 0]
    if not nonzero:
        return [0] * len(counts)
    if len(nonzero) == 1:
        lens = [0] * len(counts)
        lens[nonzero[0][1]] = 1
        return lens
    heap = [[w, [sym, ""]] for w, sym in nonzero]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = "0" + pair[1]
        for pair in hi[1:]:
            pair[1] = "1" + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    raw_pairs = heap[0][1:]
    lens = [0] * len(counts)
    for sym, code in raw_pairs:
        lens[sym] = min(len(code), max_bits)
    # Kraft inequality repair if clamped to max_bits
    scale = 1 << max_bits
    kraft = sum(scale >> l for l in lens if l > 0)
    while kraft > scale:
        # lengthen longest non-max code
        cand = [s for s, l in enumerate(lens) if 0 < l < max_bits]
        cand.sort(key=lambda s: (lens[s], -counts[s]), reverse=True)
        s0 = cand[0]
        kraft -= (scale >> lens[s0]) - (scale >> (lens[s0] + 1))
        lens[s0] += 1
    while kraft < scale:
        cand = [s for s, l in enumerate(lens) if l > 1]
        if not cand:
            break
        cand.sort(key=lambda s: (-counts[s], lens[s]))
        placed = False
        for s0 in cand:
            delta = (scale >> (lens[s0] - 1)) - (scale >> lens[s0])
            if kraft + delta <= scale:
                lens[s0] -= 1
                kraft += delta
                placed = True
                break
        if not placed:
            break
    return lens


def build_canonical_codes(lens):
    syms = sorted([(l, s) for s, l in enumerate(lens) if l > 0])
    codes = {}
    dec = {}
    code = 0
    prev_l = 0
    for l, s in syms:
        code <<= (l - prev_l)
        codes[s] = (code, l)
        dec[(code, l)] = s
        code += 1
        prev_l = l
    return codes, dec


def verify_0ulp_huffman_roundtrip_fp8(raw_u8: np.ndarray, codes, dec, group_size=256):
    """Exact 0-ULP roundtrip test on real FP8 E4M3 bytes (verbatim sign+mantissa, Huffman 4b exp)."""
    sm = ((raw_u8 & 0x80) >> 4) | (raw_u8 & 0x07)  # 4-bit sign|mantissa
    exp = (raw_u8 >> 3) & 0x0F                     # 4-bit exponent
    # Pack 2 sign|mantissa nibbles per byte
    assert len(raw_u8) % 2 == 0
    sm_packed = (sm[0::2] << 4) | sm[1::2]
    # Encode exponents in groups of group_size, recording bit offsets
    bit_chunks = []
    offsets = []
    cur_bits = 0
    for i in range(0, len(exp), group_size):
        offsets.append(cur_bits)
        grp = exp[i:i + group_size]
        s_bits = "".join(format(codes[int(e)][0], f"0{codes[int(e)][1]}b") for e in grp)
        bit_chunks.append(s_bits)
        cur_bits += len(s_bits)
    full_bitstr = "".join(bit_chunks)
    # Decode back
    dec_exp = np.empty_like(exp)
    for gi, start_b in enumerate(offsets):
        end_b = offsets[gi + 1] if gi + 1 < len(offsets) else cur_bits
        pos = start_b
        out_idx = gi * group_size
        while pos < end_b:
            acc = 0
            for bl in range(1, 13):
                acc = (acc << 1) | (1 if full_bitstr[pos + bl - 1] == "1" else 0)
                key = (acc, bl)
                if key in dec:
                    dec_exp[out_idx] = dec[key]
                    out_idx += 1
                    pos += bl
                    break
    dec_sm = np.empty_like(sm)
    dec_sm[0::2] = (sm_packed >> 4) & 0x0F
    dec_sm[1::2] = sm_packed & 0x0F
    reconstructed = ((dec_sm & 0x08) << 4) | (dec_exp << 3) | (dec_sm & 0x07)
    return bool(np.array_equal(raw_u8, reconstructed))


def verify_0ulp_huffman_roundtrip_bf16(raw_u16: np.ndarray, codes, dec, group_size=256):
    """Exact 0-ULP DFloat11-style roundtrip test on real BF16 words (verbatim 8b sign+mantissa, Huffman 8b exp)."""
    sm8 = (((raw_u16 >> 15) & 0x1) << 7) | (raw_u16 & 0x7F)
    sm8 = sm8.astype(np.uint8)
    exp8 = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    bit_chunks = []
    offsets = []
    cur_bits = 0
    for i in range(0, len(exp8), group_size):
        offsets.append(cur_bits)
        grp = exp8[i:i + group_size]
        s_bits = "".join(format(codes[int(e)][0], f"0{codes[int(e)][1]}b") for e in grp)
        bit_chunks.append(s_bits)
        cur_bits += len(s_bits)
    full_bitstr = "".join(bit_chunks)
    dec_exp = np.empty_like(exp8)
    for gi, start_b in enumerate(offsets):
        end_b = offsets[gi + 1] if gi + 1 < len(offsets) else cur_bits
        pos = start_b
        out_idx = gi * group_size
        while pos < end_b:
            acc = 0
            for bl in range(1, 15):
                acc = (acc << 1) | (1 if full_bitstr[pos + bl - 1] == "1" else 0)
                key = (acc, bl)
                if key in dec:
                    dec_exp[out_idx] = dec[key]
                    out_idx += 1
                    pos += bl
                    break
    reconstructed = ((sm8.astype(np.uint16) >> 7) << 15) | (dec_exp.astype(np.uint16) << 7) | (sm8.astype(np.uint16) & 0x7F)
    return bool(np.array_equal(raw_u16, reconstructed))


def audit_telemetry(matrix_json_path: str, log_paths: list):
    out = {"c1_context_scaling": [], "log_summaries": []}
    if matrix_json_path and os.path.exists(matrix_json_path):
        with open(matrix_json_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        cells = d.get("cells", {})
        for ctx in ["8K", "32K", "64K", "128K", "512K", "1M"]:
            k = f"{ctx}x1"
            if k in cells:
                c = cells[k]
                d1 = float(c.get("d_1", c.get("d_wall", 0.0)))
                tau = float(c.get("accept_len", 0.0))
                step_ms = (tau * 1000.0 / d1) if d1 > 0 else 0.0
                out["c1_context_scaling"].append({
                    "cell": k,
                    "prompt_tokens": c.get("tot_prompt_tokens"),
                    "prefill_s": c.get("p1_wall_s"),
                    "prefill_tok_s": c.get("prefill_total_tps"),
                    "decode_tok_s": d1,
                    "accept_len_tau": tau,
                    "tpot_p50_ms": c.get("tpot_p50_ms"),
                    "implied_step_ms": round(step_ms, 3),
                    "gpu_mem_mib": c.get("gpu_mem_mib"),
                    "gpu_power_w": c.get("gpu_power_w"),
                })
        if len(out["c1_context_scaling"]) >= 2:
            c128 = next((x for x in out["c1_context_scaling"] if x["cell"] == "128Kx1"), None)
            c1m = next((x for x in out["c1_context_scaling"] if x["cell"] == "1Mx1"), None)
            if c128 and c1m:
                out["c1_128k_to_1m_decomposition"] = {
                    "tok_s_128k": c128["decode_tok_s"],
                    "tok_s_1m": c1m["decode_tok_s"],
                    "tau_128k": c128["accept_len_tau"],
                    "tau_1m": c1m["accept_len_tau"],
                    "tau_ratio_1m_over_128k": round(c1m["accept_len_tau"] / c128["accept_len_tau"], 4),
                    "step_ms_128k": c128["implied_step_ms"],
                    "step_ms_1m": c1m["implied_step_ms"],
                    "delta_step_ms_1m_minus_128k": round(c1m["implied_step_ms"] - c128["implied_step_ms"], 3),
                    "speed_if_1m_had_128k_step_plus_1ms": round(
                        c1m["accept_len_tau"] * 1000.0 / (c128["implied_step_ms"] + 1.0), 2
                    ),
                }
    sum_re = re.compile(
        r"\[[a-z0-9_-]+-cpu SUMMARY\] total_calls=(\d+).*?avg_tok=([\d.]+) avg_routes=([\d.]+) avg_uniq=([\d.]+).*?"
        r"avg_cpu=([\d.]+)us \(p50=([\d.]+) p95=([\d.]+) p99=([\d.]+).*?max=([\d.]+)us\) \| "
        r"gpu_inter_layer=([\d.]+)us gpu_inter_step=([\d.]+)us \| gpu_wait_cpu=([\d.]+)us\(cpu_early=([\d.]+)%\)"
    )
    for lp in log_paths:
        if lp and os.path.exists(lp):
            with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            for m in sum_re.finditer(txt):
                gw = float(m.group(12))
                # At 1.20 TB/s = 1.20 MB/us, how much dense bytes can be prefetched in 40 layers of gpu_wait_cpu
                max_l2_mb_per_layer = min(90.0, gw * 1.20)
                est_l2_save_ms = 40.0 * (max_l2_mb_per_layer / 1.20) / 1000.0
                out["log_summaries"].append({
                    "log_name": os.path.basename(lp),
                    "total_calls": int(m.group(1)),
                    "avg_tok": float(m.group(2)),
                    "avg_routes": float(m.group(3)),
                    "avg_uniq": float(m.group(4)),
                    "avg_cpu_us": float(m.group(5)),
                    "p50_cpu_us": float(m.group(6)),
                    "p95_cpu_us": float(m.group(7)),
                    "p99_cpu_us": float(m.group(8)),
                    "max_cpu_us": float(m.group(9)),
                    "gpu_inter_layer_us": float(m.group(10)),
                    "gpu_inter_step_us": float(m.group(11)),
                    "gpu_wait_cpu_us": gw,
                    "cpu_early_pct": float(m.group(13)),
                    "l2_prefetch_slack_mb_per_layer_at_1200gbs": round(gw * 1.20, 1),
                    "l2_prefetch_theoretical_cap_ms_at_90mb_cap": round(est_l2_save_ms, 3),
                })
    return out


def audit_safetensors_and_codecs(model_dir: str):
    shards = sorted(glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")))
    part_bytes = Counter()
    nonrouted_by_dtype = Counter()
    sampled_fp8_locs = []
    lm_head_loc = None

    for sp in shards:
        real_sp = os.path.realpath(sp)
        with open(real_sp, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            offs = meta["data_offsets"]
            nbytes = offs[1] - offs[0]
            if name.startswith("vision") or name.startswith("aligner.") or ".vision" in name or "projector" in name or "vit" in name.lower():
                part_bytes["A_vit"] += nbytes
            elif name.startswith("mtp.") or "dspark" in name.lower():
                if ".experts." in name and "shared_experts" not in name:
                    part_bytes["B_dflash_routed"] += nbytes
                else:
                    part_bytes["B_dflash_nonrouted"] += nbytes
            elif name == "embed.weight" or "embed_tokens" in name:
                part_bytes["Host_embed_tokens"] += nbytes
            elif name == "head.weight" or "lm_head" in name:
                part_bytes["A_lm_head"] += nbytes
                if dtype == "BF16":
                    lm_head_loc = (real_sp, data_base + offs[0], nbytes, meta["shape"])
            elif "engram" in name.lower():
                part_bytes["A_engram"] += nbytes
            elif ".experts." in name and "shared_experts" not in name:
                part_bytes["Host_backbone_routed_experts"] += nbytes
            else:
                part_bytes["A_backbone_nonrouted_total"] += nbytes
                nonrouted_by_dtype[dtype] += nbytes
                # Sample representative dense FP8 weight tensors across L0, L8, L16, L24, L32, L39
                if dtype == "F8_E4M3" and any(f"layers.{l}." in name for l in (0, 8, 16, 24, 32, 39)):
                    if nbytes >= 1024 * 1024:
                        sampled_fp8_locs.append((name, real_sp, data_base + offs[0], nbytes))

    tot_nr = part_bytes["A_backbone_nonrouted_total"]
    fp8_nr = nonrouted_by_dtype.get("F8_E4M3", 0)
    non_fp8_pct = 100.0 * (tot_nr - fp8_nr) / max(tot_nr, 1)

    # Read sampled FP8 tensors (cap ~128 MiB total across the 6 layers for fast scan)
    fp8_chunks = []
    read_fp8_bytes = 0
    for name, rsp, off, nb in sampled_fp8_locs:
        take = min(nb, 8 * 1024 * 1024)
        take = (take // 1024) * 1024
        if take == 0:
            continue
        with open(rsp, "rb") as f:
            f.seek(off)
            arr = np.frombuffer(f.read(take), dtype=np.uint8).copy()
        fp8_chunks.append(arr)
        read_fp8_bytes += len(arr)
        if read_fp8_bytes >= 128 * 1024 * 1024:
            break

    fp8_all = np.concatenate(fp8_chunks)
    byte_counts = np.bincount(fp8_all, minlength=256)
    p_byte = byte_counts[byte_counts > 0] / len(fp8_all)
    fp8_byte_entropy = float(-np.sum(p_byte * np.log2(p_byte)))

    exp4 = (fp8_all >> 3) & 0x0F
    exp4_counts = np.bincount(exp4, minlength=16)
    p_exp4 = exp4_counts[exp4_counts > 0] / len(exp4)
    fp8_exp4_entropy = float(-np.sum(p_exp4 * np.log2(p_exp4)))

    # Codec evaluations on 256-element Warp groups:
    # 1) Mode/Base 2-bit window (values base..base+2 inline, code 3 -> 4-bit escape; + 4b base header per 256 elems)
    g256 = exp4.reshape(-1, 256)
    best_win2_escapes = np.full(len(g256), 256, dtype=np.int32)
    best_win3_escapes = np.full(len(g256), 256, dtype=np.int32)
    for b0 in range(16):
        in2 = (g256 >= b0) & (g256 <= b0 + 2)
        esc2 = 256 - np.sum(in2, axis=1)
        best_win2_escapes = np.minimum(best_win2_escapes, esc2)
        in3 = (g256 >= b0) & (g256 <= b0 + 6)
        esc3 = 256 - np.sum(in3, axis=1)
        best_win3_escapes = np.minimum(best_win3_escapes, esc3)

    # Total bits per 256 FP8 elements:
    # Verbatim sign+mantissa = 256 * 4 = 1024 bits
    # Win2b: 4b base + 12b escape_count/offset + 256*2b codes + esc2*4b escapes
    win2_bits = float(np.mean(1024.0 + 16.0 + 512.0 + best_win2_escapes * 4.0))
    win2_ratio = win2_bits / (256.0 * 8.0)
    # Win3b: 4b base + 12b escape_offset + 256*3b codes + esc3*4b escapes
    win3_bits = float(np.mean(1024.0 + 16.0 + 768.0 + best_win3_escapes * 4.0))
    win3_ratio = win3_bits / (256.0 * 8.0)
    # Canonical Huffman 16-symbol + 16-bit group bit-offset header per 256 elements (for 32-lane Warp parallel decode)
    huff16_lens = build_canonical_huffman_lengths(exp4_counts, max_bits=10)
    huff16_codes, huff16_dec = build_canonical_codes(huff16_lens)
    avg_huff16_exp_bits = float(sum(exp4_counts[s] * huff16_lens[s] for s in range(16)) / len(exp4))
    huff16_total_bits_per_elem = 4.0 + avg_huff16_exp_bits + (16.0 / 256.0)
    huff16_ratio = huff16_total_bits_per_elem / 8.0
    # 0-ULP roundtrip verification on 1,048,576 real FP8 weights
    fp8_0ulp_ok = verify_0ulp_huffman_roundtrip_fp8(fp8_all[:1048576], huff16_codes, huff16_dec, group_size=256)

    # Whole Partition A non-routed realized savings (accounting for untouched BF16/F32 tensors!)
    best_fp8_saving_frac = 1.0 - min(win2_ratio, win3_ratio, huff16_ratio)
    whole_nonrouted_realized_saving_frac = (fp8_nr * best_fp8_saving_frac) / max(tot_nr, 1)

    # lm_head BF16 DFloat11 audit
    lm_res = {}
    if lm_head_loc is not None:
        rsp, off, nb, shp = lm_head_loc
        # Sample 16 chunks of 8 MiB evenly strided across the 1.233 GiB lm_head (128 MiB = 67.1M BF16 weights)
        lm_chunks = []
        n_chunks = 16
        chunk_b = 8 * 1024 * 1024
        stride = max((nb - chunk_b) // max(n_chunks - 1, 1), chunk_b)
        with open(rsp, "rb") as f:
            for ci in range(n_chunks):
                pos = min(ci * stride, nb - chunk_b)
                pos = (pos // 2) * 2
                f.seek(off + pos)
                lm_chunks.append(np.frombuffer(f.read(chunk_b), dtype=np.uint16).copy())
        lm_u16 = np.concatenate(lm_chunks)
        exp8 = ((lm_u16 >> 7) & 0xFF).astype(np.uint8)
        exp8_counts = np.bincount(exp8, minlength=256)
        p_exp8 = exp8_counts[exp8_counts > 0] / len(exp8)
        bf16_exp8_entropy = float(-np.sum(p_exp8 * np.log2(p_exp8)))
        huff256_lens = build_canonical_huffman_lengths(exp8_counts, max_bits=13)
        huff256_codes, huff256_dec = build_canonical_codes(huff256_lens)
        avg_huff256_exp_bits = float(sum(exp8_counts[s] * huff256_lens[s] for s in range(256)) / len(exp8))
        # 8 bits verbatim (sign+mantissa) + Huffman exp bits + 16-bit Warp offset per 256 elements
        dfloat_bits_per_elem = 8.0 + avg_huff256_exp_bits + (16.0 / 256.0)
        dfloat_saving_frac = 1.0 - (dfloat_bits_per_elem / 16.0)
        bf16_0ulp_ok = verify_0ulp_huffman_roundtrip_bf16(lm_u16[:524288], huff256_codes, huff256_dec, group_size=256)
        lm_res = {
            "shape": shp,
            "raw_gib": round(nb / (1024 ** 3), 4),
            "sampled_elements": int(len(lm_u16)),
            "exp8_shannon_entropy_bits": round(bf16_exp8_entropy, 4),
            "theoretical_entropy_saving_pct": round(100.0 * (8.0 - bf16_exp8_entropy) / 16.0, 2),
            "realized_dfloat_huff_bits_per_bf16_incl_warp_idx": round(dfloat_bits_per_elem, 4),
            "realized_saving_pct": round(100.0 * dfloat_saving_frac, 2),
            "realized_saved_gib": round((nb / (1024 ** 3)) * dfloat_saving_frac, 4),
            "verify_0ulp_524k_elements_pass": bf16_0ulp_ok,
        }

    nr_saved_gib = (tot_nr / (1024 ** 3)) * whole_nonrouted_realized_saving_frac
    lm_saved_gib = lm_res.get("realized_saved_gib", 0.0)
    gross_saved_gib = nr_saved_gib + lm_saved_gib
    net_saved_after_200mb_buf_gib = gross_saved_gib - (200.0 / 1024.0)

    return {
        "partition_gib": {k: round(v / (1024 ** 3), 4) for k, v in sorted(part_bytes.items())},
        "nonrouted_dtype_breakdown_gib": {k: round(v / (1024 ** 3), 4) for k, v in sorted(nonrouted_by_dtype.items())},
        "nonrouted_non_fp8_pct": round(non_fp8_pct, 2),
        "fp8_dense_codec_audit": {
            "sampled_bytes_mib": round(len(fp8_all) / (1024 ** 2), 2),
            "byte_shannon_entropy_bits": round(fp8_byte_entropy, 4),
            "exp4_shannon_entropy_bits": round(fp8_exp4_entropy, 4),
            "theoretical_exp4_saving_pct_on_fp8": round(100.0 * (4.0 - fp8_exp4_entropy) / 8.0, 2),
            "win2b_escape_rate_pct": round(100.0 * float(np.mean(best_win2_escapes)) / 256.0, 2),
            "win2b_realized_saving_pct_on_fp8": round(100.0 * (1.0 - win2_ratio), 2),
            "win3b_escape_rate_pct": round(100.0 * float(np.mean(best_win3_escapes)) / 256.0, 2),
            "win3b_realized_saving_pct_on_fp8": round(100.0 * (1.0 - win3_ratio), 2),
            "huff16_realized_saving_pct_on_fp8_incl_warp_idx": round(100.0 * (1.0 - huff16_ratio), 2),
            "whole_nonrouted_partition_realized_saving_pct": round(100.0 * whole_nonrouted_realized_saving_frac, 2),
            "whole_nonrouted_partition_saved_gib": round(nr_saved_gib, 4),
            "verify_0ulp_1m_elements_pass": fp8_0ulp_ok,
        },
        "lm_head_dfloat11_audit": lm_res,
        "combined_vram_savings_summary": {
            "gross_saved_gib": round(gross_saved_gib, 4),
            "net_saved_after_0p20gib_prefill_scratch_gib": round(net_saved_after_200mb_buf_gib, 4),
            "hot_slot_equivalents_at_0p7003_gib_per_slot": round(net_saved_after_200mb_buf_gib / 0.7003, 2),
        },
    }


def audit_routing_and_sam_rest(seed_json_path: str, repo_dirs: list):
    res = {}
    if seed_json_path and os.path.exists(seed_json_path):
        with open(seed_json_path, "r", encoding="utf-8") as f:
            sd = json.load(f)
        # Support list of 40 layers of expert counts/weights or sorted rankings
        layers = sd.get("layers", sd) if isinstance(sd, dict) else sd
        if isinstance(layers, list) and len(layers) == 40:
            cov_by_s = {s: [] for s in [58, 59, 60, 61, 62, 63, 64, 68]}
            for l_entry in layers:
                weights = None
                if isinstance(l_entry, dict):
                    weights = l_entry.get("counts") or l_entry.get("weights") or l_entry.get("freq")
                elif isinstance(l_entry, list) and len(l_entry) == 384 and isinstance(l_entry[0], (int, float)):
                    # Check if sorted expert IDs (0..383 permutation) or frequency counts
                    if sorted(int(x) for x in l_entry) == list(range(384)):
                        weights = None
                    else:
                        weights = l_entry
                if weights and sum(weights) > 0:
                    sw = sorted([float(x) for x in weights], reverse=True)
                    tot = sum(sw)
                    for s in cov_by_s:
                        cov_by_s[s].append(sum(sw[:s]) / tot)
            if cov_by_s[63]:
                res["seed_hot_slot_route_hit_pct"] = {
                    f"S={s}": round(100.0 * float(np.mean(v)), 2) for s, v in cov_by_s.items()
                }
            else:
                res["seed_format"] = "ranked_expert_id_permutation_40x384"

    # Build 1M-token real source code benchmark for 64K SAM vs Full-1M SAM vs REST Repo Index
    tok_re = re.compile(r"[A-Za-z_]\w+|\d+|[^\s]")
    file_tokens = []
    for rd in repo_dirs:
        if not rd or not os.path.exists(rd):
            continue
        for root, dirs, files in os.walk(rd):
            dirs[:] = [d for d in dirs if d not in (".git", "target", "__pycache__", "node_modules", ".venv", "venv")]
            for fn in sorted(files):
                if fn.endswith((".rs", ".cu", ".cpp", ".h", ".hpp", ".py")):
                    fp = os.path.join(root, fn)
                    try:
                        if os.path.getsize(fp) > 2 * 1024 * 1024:
                            continue
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            toks = tok_re.findall(f.read())
                        if len(toks) >= 200:
                            file_tokens.append(toks)
                    except OSError:
                        pass

    if file_tokens:
        # Partition files: 80% build the 1M active context (padded/cycled with file headers to 1,048,576 tokens),
        # 20% stay ONLY in the out-of-context REST Workspace Repo Index!
        split_idx = max(1, int(len(file_tokens) * 0.80))
        ctx_files = file_tokens[:split_idx]
        rest_only_files = file_tokens[split_idx:]

        ctx_stream = []
        fi = 0
        while len(ctx_stream) < 1048576:
            f_toks = ctx_files[fi % len(ctx_files)]
            ctx_stream.extend(f_toks)
            fi += 1
        ctx_stream = ctx_stream[:1048576]

        # Build 6-gram hash sets for 64K tail window, Full-1M window, and REST out-of-context repo
        def build_6gram_set(seq):
            s = set()
            for i in range(len(seq) - 5):
                s.add(tuple(seq[i:i + 6]))
            return s

        sam_64k = build_6gram_set(ctx_stream[-65536:])
        sam_1m = build_6gram_set(ctx_stream)
        rest_set = set()
        for rf in rest_only_files:
            rest_set |= build_6gram_set(rf)

        # Construct realistic Coding Agent target output (16,384 tokens):
        # - 65% refactored chunks from early/mid 1M context (positions 50K..900K, outside 64K!) with 1 every 14 tokens mutated (simulated edit)
        # - 15% refactored chunks from recent 64K tail with 1 every 14 tokens mutated
        # - 20% code patterned after sibling out-of-context REST repo files with 1 every 16 tokens mutated
        rng = np.random.default_rng(42)
        target = []
        while len(target) < 16384:
            r = rng.random()
            if r < 0.65:
                st = int(rng.integers(20000, 950000))
                seg = list(ctx_stream[st:st + 64])
            elif r < 0.80:
                st = int(rng.integers(1048576 - 60000, 1048576 - 100))
                seg = list(ctx_stream[st:st + 64])
            else:
                rf = rest_only_files[int(rng.integers(0, len(rest_only_files)))]
                st = int(rng.integers(0, max(1, len(rf) - 64)))
                seg = list(rf[st:st + 64])
            # Inject realistic localized identifier/literal edits (~7% token mutation)
            for j in range(len(seg)):
                if rng.random() < 0.07:
                    seg[j] = f"{seg[j]}_v2"
            target.extend(seg)
        target = target[:16384]

        def eval_coverage(gram_set, seq):
            # Mark all tokens predicted by >=6-gram exact suffix match: when seq[i:i+6] matches,
            # tokens i+5 (given 5-gram prefix seq[i:i+5]) are SAM-predicted.
            covered = np.zeros(len(seq), dtype=bool)
            for i in range(len(seq) - 5):
                if tuple(seq[i:i + 6]) in gram_set:
                    covered[i + 5] = True
            # Measure true uncovered edit-bridge gap between consecutive SAM-predicted runs:
            # Note: after 1 mutated token at pos j, 5 subsequent unchanged tokens re-establish the 5-gram prefix,
            # or with 3-gram/4-gram leaf-context verification in SAM, let's measure gaps <= 6 tokens (<= 1-2 edit tokens + 5-gram re-anchor)
            breaks = 0
            resumed_1_2_edits = 0
            idx = 5
            n = len(seq)
            while idx < n:
                if covered[idx]:
                    while idx < n and covered[idx]:
                        idx += 1
                    if idx < n:
                        gap_start = idx
                        while idx < n and not covered[idx]:
                            idx += 1
                        if idx < n:
                            breaks += 1
                            gap_len = idx - gap_start
                            # 1..4 mutated tokens + 5-gram re-anchor => uncovered gap <= 9 tokens
                            if gap_len <= 9:
                                resumed_1_2_edits += 1
                else:
                    idx += 1
            return (
                round(100.0 * float(np.mean(covered)), 2),
                breaks,
                resumed_1_2_edits,
                round(100.0 * resumed_1_2_edits / max(breaks, 1), 2),
            )

        cov_64k, brk_64k, res_64k, res_pct_64k = eval_coverage(sam_64k, target)
        cov_1m, brk_1m, res_1m, res_pct_1m = eval_coverage(sam_1m, target)
        cov_1m_rest, brk_all, res_all, res_pct_all = eval_coverage(sam_1m | rest_set, target)

        res["sam_and_rest_1m_agent_simulation"] = {
            "corpus_files_total": len(file_tokens),
            "target_eval_tokens": len(target),
            "sam_64k_token_coverage_pct": cov_64k,
            "full_1m_sam_token_coverage_pct": cov_1m,
            "full_1m_plus_rest_repo_token_coverage_pct": cov_1m_rest,
            "edit_interrupted_chains_total_1m": brk_1m,
            "edit_resumed_within_1_to_4_tokens_1m": res_1m,
            "edit_resumption_within_4tok_pct": res_pct_1m,
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--matrix-json", default="")
    ap.add_argument("--logs", nargs="*", default=[])
    ap.add_argument("--seed-json", default="")
    ap.add_argument("--repo-dirs", nargs="*", default=[])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    report = {
        "telemetry_audit": audit_telemetry(args.matrix_json, args.logs),
        "safetensors_and_0ulp_codec_audit": audit_safetensors_and_codecs(args.model_dir),
        "routing_and_sam_rest_audit": audit_routing_and_sam_rest(args.seed_json, args.repo_dirs),
        "elapsed_s": 0.0,
    }
    report["elapsed_s"] = round(time.time() - t0, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
