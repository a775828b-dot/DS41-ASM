# SPDX-License-Identifier: Apache-2.0
"""Read-only runtime hook for M1 T13 Exact L20..39 Causal Pyramid Tail (2,541 -> 128 + Reindex).

Loaded via PYTHONPATH (sitecustomize.py) with ZERO edits to SGLang or model checkpoints.
Calls the compiled libds41_asm.so C ABI `ds41_pyramid_plan_chunk()` directly via ctypes
to schedule and execute the exact progressive 20-layer decoder pyramid:
  L20: 2,541 -> L21: 2,414 -> ... -> L38: 255 -> L39: 128 rows
with full-chunk L20 global KV source writes and L24/28/32/36 Reindex candidate lookups.
"""
from __future__ import annotations

import ctypes
import importlib.abc
import json
import os
import sys
from pathlib import Path

MODE = os.environ.get("DS41_M1_SGLANG_MODE", "").strip()

if MODE in ("t13_exact", "t13_pyramid"):
    _PATCHED = set()
    _TAIL_LEN_OVERRIDE = {"val": None}
    _PYRAMID_TELEMETRY = {
        "chunks_planned": 0,
        "last_rows_20l": [],
        "last_exec_rows_20l": [],
        "lib_path": "",
    }
    _T13_STATE = {
        "run_id": -1,
        "mode": "IDLE",
        "pid": -1,
        "step": 0,
        "buf": None,
        "gold_ids": [],
        "pred_ids": [],
        "trace_dir": "",
    }

    # --- C ABI bindings for libds41_asm.so::ds41_pyramid_plan_chunk ---
    class _Ds41PyramidLayerPlan(ctypes.Structure):
        _fields_ = [
            ("layer_id", ctypes.c_int32),
            ("row_start", ctypes.c_int32),
            ("row_end", ctypes.c_int32),
            ("num_rows", ctypes.c_int32),
            ("prev_row_start", ctypes.c_int32),
            ("trim_from_prev", ctypes.c_int32),
            ("is_kv_source_l20", ctypes.c_int32),
            ("is_reindex_layer", ctypes.c_int32),
        ]

    class _Ds41PyramidPlan(ctypes.Structure):
        _fields_ = [
            ("total_seq_len", ctypes.c_int32),
            ("chunk_start", ctypes.c_int32),
            ("chunk_len", ctypes.c_int32),
            ("swa_window", ctypes.c_int32),
            ("run_decoder_tail", ctypes.c_int32),
            ("l20_chunk_rel_start", ctypes.c_int32),
            ("l20_chunk_rows", ctypes.c_int32),
            ("layers", _Ds41PyramidLayerPlan * 20),
        ]

    _LIB_CACHE = {"lib": None}

    def _get_ds41_lib():
        if _LIB_CACHE["lib"] is not None:
            return _LIB_CACHE["lib"]
        lib_path = os.environ.get("DS41_ASM_LIB", "")
        if not lib_path or not os.path.exists(lib_path):
            raise RuntimeError(f"DS41_ASM_LIB missing or not found: {lib_path!r}")
        lib = ctypes.CDLL(lib_path)
        lib.ds41_pyramid_plan_chunk.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_Ds41PyramidPlan),
        ]
        lib.ds41_pyramid_plan_chunk.restype = ctypes.c_int32
        _LIB_CACHE["lib"] = lib
        _PYRAMID_TELEMETRY["lib_path"] = lib_path
        return lib

    def _plan_pyramid_rows(seq_len: int, extend_len: int, swa_window: int = 128) -> list[int]:
        lib = _get_ds41_lib()
        plan = _Ds41PyramidPlan()
        chunk_start = max(0, seq_len - extend_len)
        rc = lib.ds41_pyramid_plan_chunk(
            int(seq_len),
            int(chunk_start),
            int(extend_len),
            int(swa_window),
            ctypes.byref(plan),
        )
        if rc != 0:
            raise RuntimeError(f"ds41_pyramid_plan_chunk failed with rc={rc}")
        return [int(plan.layers[idx].num_rows) for idx in range(20)]

    def _wrap_tail_layout_fn(orig_fn):
        if getattr(orig_fn, "_ds41_m1_wrapped", False):
            return orig_fn

        def wrapped_tail_layout(*args, **kwargs):
            ov = _TAIL_LEN_OVERRIDE["val"]
            if ov is not None:
                if "tail_len" in kwargs:
                    kwargs = dict(kwargs)
                    kwargs["tail_len"] = int(ov)
                elif len(args) >= 3:
                    args = list(args)
                    args[2] = int(ov)
                    args = tuple(args)
            return orig_fn(*args, **kwargs)

        wrapped_tail_layout._ds41_m1_wrapped = True
        return wrapped_tail_layout

    def _patch_hc_combine_norm(mod):
        if "hc_combine_norm" in _PATCHED:
            return
        if not hasattr(mod, "hc_combine_norm") or not hasattr(mod, "_hc_combine_norm_prefill"):
            return
        _PATCHED.add("hc_combine_norm")
        orig_hcn = mod.hc_combine_norm
        prefill_k = mod._hc_combine_norm_prefill

        def wrapped_hcn(x, pre, weight, eps):
            import torch
            m = x.shape[0]
            if m >= 64 and x.shape == (m, 20480) and x.dtype == torch.bfloat16:
                y = torch.empty((m, 5120), dtype=x.dtype, device=x.device)
                prefill_k[(m,)](
                    x, pre, weight, y, x.stride(0), pre.stride(0), eps, num_warps=4
                )
                return y
            return orig_hcn(x, pre, weight, eps)

        mod.hc_combine_norm = wrapped_hcn
        sys.stderr.write("[ds41-m1-hook] Patched hc_combine_norm (uniform num_warps=4 prefill kernel for M>=64)\n")

    def _patch_mhc_post_fusion(mod):
        if "mhc_post_fusion" in _PATCHED:
            return
        if not hasattr(mod, "_post_fusion"):
            return
        _PATCHED.add("mhc_post_fusion")
        orig_pf = mod._post_fusion

        def wrapped_post_fusion(hc, y, residual, coefficients, next):
            if y.shape[0] >= 64:
                next = None
            return orig_pf(hc, y, residual, coefficients, next)

        mod._post_fusion = wrapped_post_fusion

        if hasattr(mod, "_combine"):
            orig_comb = mod._combine

            def wrapped_combine(hc, state, quantized):
                if state.residual.shape[0] >= 64:
                    quantized = None
                return orig_comb(hc, state, quantized)

            mod._combine = wrapped_combine

        if hasattr(mod, "post"):
            orig_post = mod.post

            def wrapped_post(cfg, x, residual, post_mix, comb):
                if x.shape[0] >= 64:
                    return (
                        post_mix.unsqueeze(-1) * x.unsqueeze(1)
                        + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
                    ).type_as(x)
                return orig_post(cfg, x, residual, post_mix, comb)

            mod.post = wrapped_post

        sys.stderr.write("[ds41-m1-hook] Patched deepseek_v4_mhc (_post_fusion, _combine, post) for uniform M>=64 parity\n")

    def _patch_topk_selector(mod):
        if "topk_selector" in _PATCHED:
            return
        if not hasattr(mod, "TopKSelector"):
            return
        _PATCHED.add("topk_selector")
        cls = mod.TopKSelector
        orig_amax = cls.amax_blocks
        orig_paged = cls.paged_from_metadata
        orig_raw = cls.raw
        amax_block_keys = mod.amax_block_keys

        def wrapped_amax_blocks(self, logits, seq_lens, nblocks, topk_blocks):
            if logits.shape[0] <= 16:
                import torch
                keys = amax_block_keys(logits, seq_lens)
                nb_max = keys.shape[1]
                cols = torch.arange(nb_max, device=keys.device, dtype=torch.int32)
                masked = torch.where(cols < nblocks[:, None], keys, float("-inf"))
                k = min(int(topk_blocks), nb_max)
                vals, idx = torch.topk(masked, k, dim=-1, largest=True, sorted=True)
                idx = idx.to(torch.int32)
                kcols = torch.arange(k, device=keys.device, dtype=torch.int32)
                idx = torch.where((kcols < nblocks[:, None]) & (vals != float("-inf")), idx, -1)
                if k < int(topk_blocks):
                    pad = idx.new_full((idx.shape[0], int(topk_blocks) - k), -1)
                    idx = torch.cat([idx, pad], dim=-1)
                return idx
            return orig_amax(self, logits, seq_lens, nblocks, topk_blocks)

        def wrapped_paged_from_metadata(self, logits, metadata, out, *, rows=None, plan=None):
            if logits.shape[0] <= 16:
                import torch
                seq_lens, page_table = metadata.compressed_seq_lens, metadata.page_table
                out_t = out
                if rows is not None:
                    seq_lens, page_table, out_t = seq_lens[rows], page_table[rows], out[rows]
                page_size = int(metadata.compressed_page_size)
                w = logits.shape[1]
                k_out = out_t.shape[1]
                k = min(k_out, w)
                if k == 0 or logits.shape[0] == 0:
                    out_t.fill_(-1)
                    return
                cols = torch.arange(w, device=logits.device, dtype=torch.int32)
                masked = torch.where(cols < seq_lens[:, None], logits.float(), float("-inf"))
                vals, idx = torch.topk(masked, k, dim=-1, largest=True, sorted=True)
                pidx = (idx // page_size).clamp(min=0, max=max(0, page_table.shape[1] - 1))
                poff = (idx % page_size).to(torch.int32)
                slots = page_table.gather(1, pidx).to(torch.int32) * page_size + poff
                kcols = torch.arange(k, device=logits.device, dtype=torch.int32)
                valid = (kcols < seq_lens[:, None]) & (vals != float("-inf"))
                out_t[:, :k].copy_(torch.where(valid, slots, -1))
                if k < k_out:
                    out_t[:, k:].fill_(-1)
                return
            return orig_paged(self, logits, metadata, out, rows=rows, plan=plan)

        def wrapped_raw(self, scores, lens, *, out, plan):
            if scores.shape[0] <= 16:
                import torch
                w = scores.shape[1]
                k_out = out.shape[1]
                k = min(k_out, w)
                if k == 0 or scores.shape[0] == 0:
                    out.fill_(-1)
                    return
                cols = torch.arange(w, device=scores.device, dtype=torch.int32)
                masked = torch.where(cols < lens[:, None], scores.float(), float("-inf"))
                vals, idx = torch.topk(masked, k, dim=-1, largest=True, sorted=True)
                idx = idx.to(torch.int32)
                kcols = torch.arange(k, device=scores.device, dtype=torch.int32)
                valid = (kcols < lens[:, None]) & (vals != float("-inf"))
                out[:, :k].copy_(torch.where(valid, idx, -1))
                if k < k_out:
                    out[:, k:].fill_(-1)
                return
            return orig_raw(self, scores, lens, out=out, plan=plan)

        cls.amax_blocks = wrapped_amax_blocks
        cls.paged_from_metadata = wrapped_paged_from_metadata
        cls.raw = wrapped_raw
        sys.stderr.write("[ds41-m1-hook] Patched TopKSelector (deterministic torch.topk decode for B<=16)\n")

    def _patch_flash_mla_sm120(mod):
        if "flash_mla_sm120" in _PATCHED:
            return
        if not hasattr(mod, "_flash_mla_sm120_prefill"):
            return
        _PATCHED.add("flash_mla_sm120")
        _cols_cache = {}
        _inf_cache = {}

        def _canonical_sort_extra(extra_indices, extra_topk_length):
            if extra_indices is None:
                return None
            import torch
            dev = extra_indices.device
            w = extra_indices.shape[-1]
            if extra_topk_length is not None:
                cols = torch.arange(w, device=dev, dtype=torch.int32)
                len_view = extra_topk_length.view(-1, *([1] * (extra_indices.ndim - 1)))
                valid = (extra_indices >= 0) & (cols < len_view)
            else:
                valid = extra_indices >= 0
            key = torch.where(valid, extra_indices, 0x7FFFFFFF)
            sorted_key, _ = torch.sort(key, dim=-1)
            return torch.where(sorted_key == 0x7FFFFFFF, -1, sorted_key)

        orig_prefill = mod._flash_mla_sm120_prefill

        def wrapped_prefill(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_k_cache,
            extra_indices,
            extra_topk_length,
        ):
            extra_indices = _canonical_sort_extra(extra_indices, extra_topk_length)
            return orig_prefill(
                q,
                k_cache,
                indices,
                topk_length,
                attn_sink,
                head_dim_v,
                softmax_scale,
                extra_k_cache,
                extra_indices,
                extra_topk_length,
            )

        mod._flash_mla_sm120_prefill = wrapped_prefill

        if hasattr(mod, "_flash_mla_flashinfer"):
            orig_decode = mod._flash_mla_flashinfer

            def wrapped_decode(
                q,
                k_cache,
                indices,
                topk_length,
                attn_sink,
                head_dim_v,
                softmax_scale,
                extra_k_cache,
                extra_indices,
                extra_topk_length,
            ):
                extra_indices = _canonical_sort_extra(extra_indices, extra_topk_length)
                return orig_decode(
                    q,
                    k_cache,
                    indices,
                    topk_length,
                    attn_sink,
                    head_dim_v,
                    softmax_scale,
                    extra_k_cache,
                    extra_indices,
                    extra_topk_length,
                )

            mod._flash_mla_flashinfer = wrapped_decode

        sys.stderr.write("[ds41-m1-hook] Patched _flash_mla_sm120_prefill & _flash_mla_flashinfer with canonical Top-512 index ordering\n")

    def _patch_attn_kernels(mod):
        if "attn_kernels" in _PATCHED:
            return
        if hasattr(mod, "late_layer_tail_layout"):
            _PATCHED.add("attn_kernels")
            mod.late_layer_tail_layout = _wrap_tail_layout_fn(mod.late_layer_tail_layout)

    def _patch_attn_backend(mod):
        if "attn_backend" in _PATCHED:
            return
        if not hasattr(mod, "DeepseekV4AttnBackend"):
            return
        _PATCHED.add("attn_backend")

        if hasattr(mod, "late_layer_tail_layout"):
            mod.late_layer_tail_layout = _wrap_tail_layout_fn(mod.late_layer_tail_layout)

        cls = mod.DeepseekV4AttnBackend
        orig_build_tail = cls._build_late_layer_tail_metadata
        orig_enter_tail = cls.enter_late_layer_tail
        orig_exit_tail = cls.exit_late_layer_tail

        def wrapped_build_tail(self, forward_batch, *, for_prefill_graph=False, max_seq_len_override=None):
            if for_prefill_graph or MODE != "t13_pyramid":
                self._ds41_pyramid_metas = None
                self._ds41_pyramid_final_tail = None
                return orig_build_tail(
                    self,
                    forward_batch,
                    for_prefill_graph=for_prefill_graph,
                    max_seq_len_override=max_seq_len_override,
                )

            extend_lens_cpu = forward_batch.extend_seq_lens_cpu
            seq_lens_cpu = forward_batch.seq_lens_cpu
            if not extend_lens_cpu or seq_lens_cpu is None or len(extend_lens_cpu) != 1:
                self._ds41_pyramid_metas = None
                self._ds41_pyramid_final_tail = None
                return orig_build_tail(
                    self,
                    forward_batch,
                    for_prefill_graph=for_prefill_graph,
                    max_seq_len_override=max_seq_len_override,
                )

            ext_len = int(extend_lens_cpu[0])
            seq_len = int(seq_lens_cpu[0].item()) if hasattr(seq_lens_cpu[0], "item") else int(seq_lens_cpu[0])
            req_rows_20l = _plan_pyramid_rows(seq_len, ext_len, swa_window=int(mod.SWA_WINDOW))

            # Ensure current module-level reference (even if wrapped later) honors _TAIL_LEN_OVERRIDE
            if hasattr(mod, "late_layer_tail_layout") and not getattr(
                mod.late_layer_tail_layout, "_ds41_m1_wrapped", False
            ):
                mod.late_layer_tail_layout = _wrap_tail_layout_fn(mod.late_layer_tail_layout)

            meta_cache = {}
            metas_by_layer = {}
            eff_rows_20l = []
            for idx, r_need in enumerate(req_rows_20l):
                lid = 20 + idx
                if r_need not in meta_cache:
                    _TAIL_LEN_OVERRIDE["val"] = r_need
                    try:
                        meta_cache[r_need] = orig_build_tail(
                            self,
                            forward_batch,
                            for_prefill_graph=False,
                            max_seq_len_override=max_seq_len_override,
                        )
                    finally:
                        _TAIL_LEN_OVERRIDE["val"] = None
                m_l = meta_cache[r_need]
                metas_by_layer[lid] = m_l
                eff_rows_20l.append(int(m_l.late_layer_tail.extend_seq_lens_cpu[0]))

            self._ds41_pyramid_metas = metas_by_layer
            self._ds41_pyramid_final_tail = metas_by_layer[39].late_layer_tail
            self._ds41_pyramid_active = False
            self._ds41_pyramid_exec_rows = []
            _PYRAMID_TELEMETRY["chunks_planned"] += 1
            _PYRAMID_TELEMETRY["last_rows_20l"] = eff_rows_20l
            return metas_by_layer[20]

        def wrapped_enter_tail(self, forward_batch):
            saved = orig_enter_tail(self, forward_batch)
            if getattr(self, "_ds41_pyramid_metas", None) is not None:
                self._ds41_pyramid_active = True
                self._ds41_pyramid_exec_rows = []
            return saved

        def wrapped_exit_tail(self, saved, forward_batch):
            if getattr(self, "_ds41_pyramid_active", False):
                exec_rows = list(getattr(self, "_ds41_pyramid_exec_rows", []))
                if exec_rows:
                    _PYRAMID_TELEMETRY["last_exec_rows_20l"] = exec_rows
            self._ds41_pyramid_active = False
            self._ds41_pyramid_metas = None
            return orig_exit_tail(self, saved, forward_batch)

        cls._build_late_layer_tail_metadata = wrapped_build_tail
        cls.enter_late_layer_tail = wrapped_enter_tail
        cls.exit_late_layer_tail = wrapped_exit_tail
        sys.stderr.write("[ds41-m1-hook] Patched DeepseekV4AttnBackend for exact 2541->128 causal pyramid tail\n")

    def _patch_dv4_model(mod):
        if "dv4_model" in _PATCHED:
            return
        layer_cls = getattr(mod, "DeepseekV4CudaDecoderLayer", None) or getattr(
            mod, "DeepseekV4DecoderLayerBase", None
        )
        if layer_cls is None or not hasattr(mod, "DeepseekV4Model"):
            return
        _PATCHED.add("dv4_model")
        dump_hidden = os.environ.get("DS41_M1_DUMP_HIDDEN", "0") == "1"
        sort_topk = os.environ.get("DS41_M1_SORT_TOPK", "0") == "1"
        det_decode_topk = os.environ.get("DS41_M1_DET_DECODE_TOPK", "0") == "1"
        unfused_mhc = os.environ.get("DS41_M1_UNFUSED_MHC", "0") == "1"
        if MODE != "t13_pyramid" and not dump_hidden and not sort_topk and not det_decode_topk and not unfused_mhc:
            return

        from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
            rebind_eager_tail_moe_counts,
        )

        # Safety net: guarantee backend/flashmla/mhc patches run even if imported last
        orig_model_init = mod.DeepseekV4Model.__init__

        def wrapped_model_init(self, *args, **kwargs):
            if MODE == "t13_pyramid":
                m_b = sys.modules.get("sglang.srt.layers.attention.deepseek_v4_backend")
                if m_b is not None:
                    _patch_attn_backend(m_b)
                m_k = sys.modules.get("sglang.kernels.ops.attention.dsv4.attn_metadata_kernels")
                if m_k is not None:
                    _patch_attn_kernels(m_k)
            if sort_topk:
                m_mla = sys.modules.get("sglang.kernels.ops.attention.flash_mla_sm120")
                if m_mla is None:
                    try:
                        import sglang.kernels.ops.attention.flash_mla_sm120 as m_mla
                    except Exception:
                        m_mla = None
                if m_mla is not None:
                    _patch_flash_mla_sm120(m_mla)
            if det_decode_topk:
                m_sel = sys.modules.get("sglang.srt.layers.attention.dsv4.v41_indexer.selector")
                if m_sel is None:
                    try:
                        import sglang.srt.layers.attention.dsv4.v41_indexer.selector as m_sel
                    except Exception:
                        m_sel = None
                if m_sel is not None:
                    _patch_topk_selector(m_sel)
            if unfused_mhc:
                m_mhc = sys.modules.get("sglang.srt.models.deepseek_v4_mhc")
                if m_mhc is not None:
                    _patch_mhc_post_fusion(m_mhc)
                m_hcn = sys.modules.get("sglang.kernels.ops.layernorm.hc_combine_norm")
                if m_hcn is None:
                    try:
                        import sglang.kernels.ops.layernorm.hc_combine_norm as m_hcn
                    except Exception:
                        m_hcn = None
                if m_hcn is not None:
                    _patch_hc_combine_norm(m_hcn)
            return orig_model_init(self, *args, **kwargs)

        mod.DeepseekV4Model.__init__ = wrapped_model_init

        # Progressive per-layer row trimming inside DeepseekV4CudaDecoderLayer.forward
        orig_layer_fwd = layer_cls.forward

        def wrapped_layer_fwd(
            self,
            positions,
            hidden_states,
            input_ids,
            forward_batch,
            input_ids_global,
            *args,
            **kwargs,
        ):
            lid = getattr(self, "layer_id", -1)
            if MODE == "t13_pyramid" and lid >= 20 and mod._is_cuda:
                attn_backend = mod.get_attn_backend()
                if getattr(attn_backend, "_ds41_pyramid_active", False):
                    pyr_metas = getattr(attn_backend, "_ds41_pyramid_metas", None)
                    if pyr_metas is not None and lid in pyr_metas:
                        next_meta = pyr_metas[lid]
                        next_rows = int(next_meta.late_layer_tail.extend_seq_lens_cpu[0])
                        if lid > 20:
                            # Materialize previous layer's pending mHC post update before slicing rows
                            state = mod.hc_boundary.materialize(
                                hidden_states, forward_batch, next=None
                            )
                            cur_rows = int(state.residual.shape[0])
                            if next_rows < cur_rows:
                                prev_meta = attn_backend.forward_metadata
                                trim = cur_rows - next_rows
                                state = state.take_rows(lambda t, k=trim: t[k:])
                                hidden_states = mod.residual_batch.set_written(state, forward_batch)
                                positions = positions[-next_rows:]
                                input_ids = input_ids[-next_rows:]
                                if input_ids_global is not None:
                                    input_ids_global = input_ids_global[-next_rows:]
                                # Carry L20's candidate table and the active index source's Top-512
                                # sparse indices into next_meta, sliced to the exact last `next_rows`.
                                if prev_meta is not None:
                                    if getattr(prev_meta, "candidate_metadata", None) is not None:
                                        next_meta.candidate_metadata = prev_meta.candidate_metadata.tail(
                                            next_meta.late_layer_tail.extend_seq_lens_cpu
                                        )
                                    prev_core = prev_meta.core_attn_metadata
                                    next_core = next_meta.core_attn_metadata
                                    for attr in (
                                        "c1_sparse_page_indices",
                                        "c1_sparse_raw_indices",
                                        "c1_sparse_topk_lengths",
                                    ):
                                        src_t = getattr(prev_core, attr, None)
                                        dst_t = getattr(next_core, attr, None)
                                        if src_t is not None and src_t.shape[0] >= next_rows:
                                            if dst_t is not None and dst_t.shape[0] >= next_rows:
                                                dst_t[:next_rows].copy_(src_t[-next_rows:])
                                            else:
                                                setattr(next_core, attr, src_t[-next_rows:].contiguous())
                                next_meta.sparse_prefill_cache = None
                                attn_backend.forward_metadata = next_meta
                                if attn_backend.token_to_kv_pool.request_window is not None:
                                    attn_backend.token_to_kv_pool.request_window.activate(
                                        next_meta.core_attn_metadata.request_window_layout
                                    )
                                rebind_eager_tail_moe_counts(
                                    forward_batch,
                                    next_meta.late_layer_tail.extend_seq_lens_cpu,
                                )
                            else:
                                hidden_states = mod.residual_batch.set_written(state, forward_batch)
                                if positions.shape[0] > cur_rows:
                                    positions = positions[-cur_rows:]
                                    input_ids = input_ids[-cur_rows:]
                                    if input_ids_global is not None:
                                        input_ids_global = input_ids_global[-cur_rows:]
                        attn_backend._ds41_pyramid_exec_rows.append(int(positions.shape[0]))
                        if os.environ.get("DS41_M1_DIAG", "0") == "1" and lid in (20, 21, 24, 39):
                            fm = attn_backend.forward_metadata
                            ca = fm.core_attn_metadata
                            p0 = int(positions[0].item())
                            p1 = int(positions[-1].item())
                            sl = ca.swa_topk_lengths
                            sp = ca.swa_page_indices
                            neg_last = int((sp[-1, :128] < 0).sum().item()) if sp is not None else -1
                            c1p = getattr(ca, "c1_sparse_page_indices", None)
                            c1_ok = int((c1p[-1] >= 0).sum().item()) if c1p is not None else -1
                            sys.stderr.write(
                                f"[ds41-m1-diag] L{lid} rows={positions.shape[0]} pos=[{p0}..{p1}] "
                                f"swa_len=[{int(sl[0].item())},{int(sl[-1].item())}] swa_neg1_last={neg_last} "
                                f"cand={fm.candidate_metadata is not None} c1_valid_last={c1_ok}\n"
                            )
            if (
                dump_hidden
                and mod._is_cuda
                and forward_batch.forward_mode.is_extend()
                and positions.shape[0] >= 128
                and lid in (20, 21)
                and not getattr(self, "_ds41_l20_probed", False)
            ):
                self._ds41_l20_probed = True
                _orig_rba = self._run_boundary_attention
                _orig_mlp = self.mlp.forward
                _plid = lid

                def _probe_rba(hs_in, pos_in, fb_in, q_in, _o=_orig_rba, _layer=self, _lid=_plid):
                    ctrl_p = os.environ.get("DS41_M1_T13_CTRL_JSON", "")
                    do_p = False
                    if (
                        ctrl_p
                        and os.path.exists(ctrl_p)
                        and fb_in.forward_mode.is_extend()
                        and pos_in.shape[0] >= 128
                    ):
                        cfg = json.loads(Path(ctrl_p).read_text())
                        if cfg.get("mode") in ("record_exact", "eval_pyramid"):
                            do_p = True
                    out_a = _o(hs_in, pos_in, fb_in, q_in)
                    if do_p:
                        import torch
                        tag = "ex" if MODE == "t13_exact" else "pyr"
                        pid = int(cfg["pid"])
                        p_end = int(pos_in[-1].item())
                        tdir = Path(cfg["trace_dir"])
                        torch.save(hs_in[-128:].detach().float().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_01_attn_in.pt")
                        a_t = out_a[0] if isinstance(out_a, tuple) else out_a
                        torch.save(a_t[-128:].detach().float().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_02_attn_out.pt")
                        ab = mod.get_attn_backend()
                        ca = ab.forward_metadata.core_attn_metadata
                        if getattr(ca, "c1_sparse_raw_indices", None) is not None:
                            torch.save(ca.c1_sparse_raw_indices[-128:].detach().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_03_c1_raw.pt")
                        if getattr(ca, "c1_sparse_page_indices", None) is not None:
                            torch.save(ca.c1_sparse_page_indices[-128:].detach().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_04_c1_page.pt")
                    return out_a

                def _probe_mlp(hs_in, fb_in, *m_args, _o=_orig_mlp, _lid=_plid, **m_kwargs):
                    ctrl_p = os.environ.get("DS41_M1_T13_CTRL_JSON", "")
                    do_p = False
                    if (
                        ctrl_p
                        and os.path.exists(ctrl_p)
                        and fb_in.forward_mode.is_extend()
                        and hs_in.shape[0] >= 128
                    ):
                        cfg = json.loads(Path(ctrl_p).read_text())
                        if cfg.get("mode") in ("record_exact", "eval_pyramid"):
                            do_p = True
                    out_m = _o(hs_in, fb_in, *m_args, **m_kwargs)
                    if do_p:
                        import torch
                        tag = "ex" if MODE == "t13_exact" else "pyr"
                        pid = int(cfg["pid"])
                        ab = mod.get_attn_backend()
                        p_end = int(ab.forward_metadata.core_attn_metadata.positions_casual[-1].item())
                        tdir = Path(cfg["trace_dir"])
                        torch.save(hs_in[-128:].detach().float().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_06_mlp_in.pt")
                        m_t = out_m[0] if isinstance(out_m, tuple) else out_m
                        torch.save(m_t[-128:].detach().float().cpu(), tdir / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{_lid:02d}_07_mlp_out.pt")
                    return out_m

                self._run_boundary_attention = _probe_rba
                self.mlp.forward = _probe_mlp
            out_hs = orig_layer_fwd(
                self,
                positions,
                hidden_states,
                input_ids,
                forward_batch,
                input_ids_global,
                *args,
                **kwargs,
            )
            if (
                dump_hidden
                and mod._is_cuda
                and forward_batch.forward_mode.is_extend()
                and positions.shape[0] >= 128
                and lid in (19, 20, 21, 24, 28, 32, 36, 37, 38, 39)
            ):
                ctrl_p = os.environ.get("DS41_M1_T13_CTRL_JSON", "")
                if ctrl_p and os.path.exists(ctrl_p):
                    cfg = json.loads(Path(ctrl_p).read_text())
                    if cfg.get("mode") in ("record_exact", "eval_pyramid"):
                        import torch
                        st = mod.hc_boundary.materialize(out_hs, forward_batch, next=None)
                        out_hs = mod.residual_batch.set_written(st, forward_batch)
                        r_last = st.residual[-128:].detach().float().cpu()
                        tag = "ex" if MODE == "t13_exact" else "pyr"
                        pid = int(cfg["pid"])
                        p_end = int(positions[-1].item())
                        dp = Path(cfg["trace_dir"]) / f"hdump_{tag}_p{pid:02d}_end{p_end}_L{lid:02d}.pt"
                        torch.save(r_last, dp)
                        if lid == 19 and st.pre is not None:
                            torch.save(st.pre[-128:].detach().float().cpu(), Path(cfg["trace_dir"]) / f"hdump_{tag}_p{pid:02d}_end{p_end}_L19_pre.pt")
                        if lid == 20 and st.residual.shape[0] >= 256:
                            torch.save(st.residual[-256:-128].detach().float().cpu(), Path(cfg["trace_dir"]) / f"hdump_{tag}_p{pid:02d}_end{p_end}_L20_prev128.pt")
            if (
                dump_hidden
                and mod._is_cuda
                and forward_batch.forward_mode.is_decode()
                and positions.shape[0] == 1
                and _T13_STATE["step"] in (1, 2)
                and _T13_STATE["mode"] in ("record_exact", "eval_pyramid")
            ):
                import torch
                st = mod.hc_boundary.materialize(out_hs, forward_batch, next=None)
                out_hs = mod.residual_batch.set_written(st, forward_batch)
                tag = "ex" if MODE == "t13_exact" else "pyr"
                pid = int(_T13_STATE["pid"])
                dstep = int(_T13_STATE["step"])
                tdir = Path(_T13_STATE["trace_dir"])
                torch.save(st.residual.detach().float().cpu(), tdir / f"ddump_{tag}_p{pid:02d}_step{dstep}_L{lid:02d}.pt")
            return out_hs

        layer_cls.forward = wrapped_layer_fwd

        # Ensure final scatter uses L39's 128-row tail descriptor matching the trimmed output rows
        if MODE == "t13_pyramid":
            orig_scatter = mod._scatter_tail_rows

            def wrapped_scatter_tail_rows(*, tail, rows, num_tokens, zero=False):
                if tail is not None and rows.shape[0] != tail.positions.shape[0]:
                    attn_backend = mod.get_attn_backend()
                    final_tail = getattr(attn_backend, "_ds41_pyramid_final_tail", None)
                    if final_tail is not None and rows.shape[0] == final_tail.positions.shape[0]:
                        tail = final_tail
                return orig_scatter(tail=tail, rows=rows, num_tokens=num_tokens, zero=zero)

            mod._scatter_tail_rows = wrapped_scatter_tail_rows
        sys.stderr.write(
            f"[ds41-m1-hook] Patched {layer_cls.__name__}.forward (mode={MODE}, dump_hidden={dump_hidden})\n"
        )

    def _finalize_t13_eval(device):
        import numpy as np
        import torch

        pid = _T13_STATE["pid"]
        tdir = Path(_T13_STATE["trace_dir"])
        gen_len = _T13_STATE["step"]
        buf_pyr = _T13_STATE["buf"][:gen_len]
        ex_f32_p = tdir / f"exact_p{pid:02d}.f32"
        buf_ex = np.fromfile(ex_f32_p, dtype=np.float32).reshape(gen_len, 129280)
        gold_ids = _T13_STATE["gold_ids"][:gen_len]
        pred_pyr = _T13_STATE["pred_ids"][:gen_len]

        first_div = None
        for ti in range(gen_len):
            if pred_pyr[ti] != gold_ids[ti]:
                first_div = ti + 1
                break

        gold_gpu = torch.tensor(gold_ids, dtype=torch.long, device=device)
        nll_ex_vec, nll_pyr_vec, top1_eq_vec, max_diff_vec = [], [], [], []
        with torch.no_grad():
            for r0 in range(0, gen_len, 128):
                r1 = min(gen_len, r0 + 128)
                le = torch.from_numpy(buf_ex[r0:r1]).to(device=device, dtype=torch.float32)
                lp = buf_pyr[r0:r1].to(device=device, dtype=torch.float32)
                max_diff_vec.extend((lp - le).abs().max(dim=-1).values.cpu().tolist())
                lse_e = torch.logsumexp(le, dim=-1)
                lse_p = torch.logsumexp(lp, dim=-1)
                gsub = gold_gpu[r0:r1].unsqueeze(1)
                nll_ex_vec.extend((lse_e - le.gather(1, gsub).squeeze(1)).cpu().tolist())
                nll_pyr_vec.extend((lse_p - lp.gather(1, gsub).squeeze(1)).cpu().tolist())
                eq = (torch.argmax(le, dim=-1) == torch.argmax(lp, dim=-1)).cpu().tolist()
                top1_eq_vec.extend([1 if b else 0 for b in eq])

        nll_ex_arr = np.array(nll_ex_vec, dtype=np.float64)
        nll_pyr_arr = np.array(nll_pyr_vec, dtype=np.float64)
        eq_arr = np.array(top1_eq_vec, dtype=np.float64)
        md_arr = np.array(max_diff_vec, dtype=np.float64)

        res = {
            "pid": pid,
            "gen_len": gen_len,
            "exact_nll": round(float(nll_ex_arr.mean()), 8),
            "pyramid_2541_nll": round(float(nll_pyr_arr.mean()), 8),
            "delta_nll": round(float((nll_pyr_arr - nll_ex_arr).mean()), 8),
            "delta_nll_first64": round(float((nll_pyr_arr[:64] - nll_ex_arr[:64]).mean()), 8),
            "delta_nll_first128": round(float((nll_pyr_arr[:128] - nll_ex_arr[:128]).mean()), 8),
            "delta_nll_129_to_2048": round(float((nll_pyr_arr[128:] - nll_ex_arr[128:]).mean()), 8) if gen_len > 128 else 0.0,
            "top1_match_rate_2048": round(float(eq_arr.mean()), 6),
            "top1_match_rate_first64": round(float(eq_arr[:64].mean()), 6),
            "top1_match_rate_first128": round(float(eq_arr[:128].mean()), 6),
            "top1_match_rate_129_to_2048": round(float(eq_arr[128:].mean()), 6) if gen_len > 128 else 1.0,
            "max_abs_logit_diff": round(float(md_arr.max()), 6),
            "max_abs_logit_diff_first128": round(float(md_arr[:128].max()), 6),
            "max_abs_logit_diff_129_to_2048": round(float(md_arr[128:].max()), 6) if gen_len > 128 else 0.0,
            "greedy_first_divergence_pos_1idx": first_div,
            "greedy_exact_2048_identical": first_div is None,
            "pyramid_chunks_planned": int(_PYRAMID_TELEMETRY["chunks_planned"]),
            "pyramid_last_rows_20l": list(_PYRAMID_TELEMETRY["last_rows_20l"]),
            "pyramid_exec_rows_20l": list(_PYRAMID_TELEMETRY["last_exec_rows_20l"]),
        }
        if os.environ.get("DS41_M1_DUMP_HIDDEN", "0") == "1":
            import torch
            first_steps = [round(float(x), 6) for x in md_arr[:16]]
            sys.stderr.write(f"[ds41-m1-hdiff] pid={pid} first16_max_logit_diff={first_steps}\n")
            for ex_p in sorted(tdir.glob(f"hdump_ex_p{pid:02d}_*.pt")):
                pyr_p = tdir / ex_p.name.replace("hdump_ex_", "hdump_pyr_")
                if pyr_p.exists():
                    a = torch.load(ex_p, map_location="cpu")
                    b = torch.load(pyr_p, map_location="cpu")
                    if a.dtype in (torch.int32, torch.int64, torch.uint8, torch.int8):
                        neq = (a != b)
                        n_neq = int(neq.sum().item())
                        last1_neq = int(neq[-1].sum().item())
                        if "c1_raw" in ex_p.name or "c1_page" in ex_p.name:
                            # Also check set-equality per row (unordered top-512)
                            set_diff_last = len(set(a[-1].tolist()) ^ set(b[-1].tolist()))
                            set_diff_rows = sum(
                                1 for ri in range(a.shape[0])
                                if set(a[ri].tolist()) != set(b[ri].tolist())
                            )
                            sys.stderr.write(
                                f"[ds41-m1-hdiff] {ex_p.name}: neq_elems={n_neq} last1_neq={last1_neq} "
                                f"set_symdiff_last1={set_diff_last} set_diff_rows={set_diff_rows}/128\n"
                            )
                        else:
                            sys.stderr.write(
                                f"[ds41-m1-hdiff] {ex_p.name}: neq_bytes={n_neq}/{a.numel()} last1_neq={last1_neq}\n"
                            )
                    else:
                        diff = (a - b).abs()
                        last1 = diff[-1].max().item()
                        all128 = diff.max().item()
                        mean128 = diff.mean().item()
                        row_max = diff.reshape(diff.shape[0], -1).max(dim=-1).values
                        argmax_r = int(row_max.argmax().item())
                        a_absmax = float(a.abs().max().item())
                        a_lastmax = float(a[-1].abs().max().item())
                        r0, r63, r126, r127 = (
                            float(row_max[0].item()),
                            float(row_max[63].item()),
                            float(row_max[126].item()),
                            float(row_max[127].item()),
                        )
                        sys.stderr.write(
                            f"[ds41-m1-hdiff] {ex_p.name}: max_last1={last1:.6f} (|a|={a_lastmax:.2f}) "
                            f"max_128={all128:.6f} (|a|={a_absmax:.2f}, argmax_row={argmax_r}) "
                            f"mean_128={mean128:.6f} rows[0,63,126,127]=[{r0:.4f},{r63:.4f},{r126:.4f},{r127:.4f}]\n"
                        )
            for ex_p in sorted(tdir.glob(f"ddump_ex_p{pid:02d}_*.pt")):
                pyr_p = tdir / ex_p.name.replace("ddump_ex_", "ddump_pyr_")
                if pyr_p.exists():
                    a = torch.load(ex_p, map_location="cpu")
                    b = torch.load(pyr_p, map_location="cpu")
                    dmax = float((a - b).abs().max().item())
                    if dmax > 0.0:
                        sys.stderr.write(f"[ds41-m1-ddiff] {ex_p.name}: max={dmax:.6f} (|a|={float(a.abs().max().item()):.2f})\n")
        (tdir / f"eval_pyramid_p{pid:02d}.json").write_text(json.dumps(res, indent=2))
        ex_f32_p.unlink(missing_ok=True)

    def _patch_sampler(mod):
        if "sampler" in _PATCHED:
            return
        _PATCHED.add("sampler")
        import torch

        cls = mod.Sampler
        orig_fwd = cls.forward

        def wrapped_sampler_fwd(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            *args,
            **kwargs,
        ):
            orig_ids = orig_fwd(
                self,
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
                *args,
                **kwargs,
            )
            try:
                ctrl_p = os.environ.get("DS41_M1_T13_CTRL_JSON", "")
                if (
                    ctrl_p
                    and os.path.exists(ctrl_p)
                    and logits_output.next_token_logits is not None
                    and logits_output.next_token_logits.shape[0] == 1
                ):
                    cfg = json.loads(Path(ctrl_p).read_text())
                    run_id = int(cfg.get("run_id", -1))
                    mode = cfg.get("mode", "IDLE")
                    if mode == "IDLE":
                        return orig_ids
                    if run_id != _T13_STATE["run_id"]:
                        target_len = int(cfg.get("gen_len", 2048))
                        if _T13_STATE["buf"] is None or _T13_STATE["buf"].shape[0] < target_len:
                            _T13_STATE["buf"] = torch.empty((target_len, 129280), dtype=torch.float32)
                        _T13_STATE["run_id"] = run_id
                        _T13_STATE["mode"] = mode
                        _T13_STATE["pid"] = int(cfg["pid"])
                        _T13_STATE["step"] = 0
                        _T13_STATE["pred_ids"] = []
                        _T13_STATE["trace_dir"] = cfg["trace_dir"]
                        if mode == "eval_pyramid":
                            meta_p = Path(cfg["trace_dir"]) / f"exact_meta_p{int(cfg['pid']):02d}.json"
                            _T13_STATE["gold_ids"] = json.loads(meta_p.read_text())["gold_ids"]
                        else:
                            _T13_STATE["gold_ids"] = []

                    t = _T13_STATE["step"]
                    target_len = int(cfg.get("gen_len", 2048))
                    if t < target_len:
                        logits_1d = logits_output.next_token_logits[0].detach().float()
                        _T13_STATE["buf"][t].copy_(logits_1d)
                        pred_id = int(orig_ids[0].item())
                        _T13_STATE["pred_ids"].append(pred_id)
                        _T13_STATE["step"] = t + 1

                        if mode == "record_exact":
                            _T13_STATE["gold_ids"].append(pred_id)
                            if _T13_STATE["step"] == target_len:
                                pid = _T13_STATE["pid"]
                                tdir = Path(_T13_STATE["trace_dir"])
                                _T13_STATE["buf"][:target_len].numpy().tofile(tdir / f"exact_p{pid:02d}.f32")
                                (tdir / f"exact_meta_p{pid:02d}.json").write_text(
                                    json.dumps({"pid": pid, "gold_ids": _T13_STATE["gold_ids"], "steps": target_len})
                                )
                            return orig_ids
                        elif mode == "eval_pyramid":
                            gold_tok = int(_T13_STATE["gold_ids"][t])
                            forced = orig_ids.clone()
                            forced[0] = gold_tok
                            if _T13_STATE["step"] == target_len:
                                _finalize_t13_eval(logits_1d.device)
                            return forced
            except Exception as e:
                sys.stderr.write(f"[ds41-m1-hook] WARN in Sampler.forward: {e}\n")
            return orig_ids

        cls.forward = wrapped_sampler_fwd
        sys.stderr.write("[ds41-m1-hook] Patched Sampler.forward for M1 T13 exact vs pyramid audit\n")

    class _Ds41M1ImportWatcher(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if os.environ.get("DS41_M1_BATCH_INVARIANT", "0") == "1" and "batch_inv" not in _PATCHED:
                m_bi = sys.modules.get("sglang.srt.batch_invariant_ops")
                if m_bi is not None and hasattr(m_bi, "enable_batch_invariant_mode"):
                    _PATCHED.add("batch_inv")
                    m_bi.enable_batch_invariant_mode()
                    sys.stderr.write("[ds41-m1-hook] Enabled SGLang batch_invariant_mode for exact parity\n")
            if os.environ.get("DS41_M1_UNFUSED_MHC", "0") == "1":
                if "mhc_post_fusion" not in _PATCHED:
                    m_mhc = sys.modules.get("sglang.srt.models.deepseek_v4_mhc")
                    if m_mhc is not None:
                        _patch_mhc_post_fusion(m_mhc)
                if "hc_combine_norm" not in _PATCHED:
                    m_hcn = sys.modules.get("sglang.kernels.ops.layernorm.hc_combine_norm")
                    if m_hcn is not None:
                        _patch_hc_combine_norm(m_hcn)
            if os.environ.get("DS41_M1_SORT_TOPK", "0") == "1" and "flash_mla_sm120" not in _PATCHED:
                m_mla = sys.modules.get("sglang.kernels.ops.attention.flash_mla_sm120")
                if m_mla is not None:
                    _patch_flash_mla_sm120(m_mla)
            if os.environ.get("DS41_M1_DET_DECODE_TOPK", "0") == "1" and "topk_selector" not in _PATCHED:
                m_sel = sys.modules.get("sglang.srt.layers.attention.dsv4.v41_indexer.selector")
                if m_sel is not None:
                    _patch_topk_selector(m_sel)
            m_s = sys.modules.get("sglang.srt.layers.sampler")
            if m_s is not None and hasattr(m_s, "Sampler"):
                _patch_sampler(m_s)
            if MODE == "t13_pyramid":
                m_k = sys.modules.get("sglang.kernels.ops.attention.dsv4.attn_metadata_kernels")
                if m_k is not None:
                    _patch_attn_kernels(m_k)
                m_b = sys.modules.get("sglang.srt.layers.attention.deepseek_v4_backend")
                if m_b is not None:
                    _patch_attn_backend(m_b)
                m_m = sys.modules.get("sglang.srt.models.deepseek_v4")
                if m_m is not None:
                    _patch_dv4_model(m_m)
            elif (
                os.environ.get("DS41_M1_DUMP_HIDDEN", "0") == "1"
                or os.environ.get("DS41_M1_SORT_TOPK", "0") == "1"
                or os.environ.get("DS41_M1_UNFUSED_MHC", "0") == "1"
            ):
                m_m = sys.modules.get("sglang.srt.models.deepseek_v4")
                if m_m is not None:
                    _patch_dv4_model(m_m)
            return None

    sys.meta_path.insert(0, _Ds41M1ImportWatcher())
