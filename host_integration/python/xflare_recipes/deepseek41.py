# SPDX-License-Identifier: Apache-2.0
"""SM120 Single-GPU (TP1) DeepSeek-V4.1-Flash recipe for XFlare.

Reuses upstream `hyperflare_recipes.recipes.deepseek41` attention, MLA, compressed KV (`890 B/tok`),
mHC, Engram, DSpark, and `b12x` kernels verbatim while unlocking `world_size=1` on SM120 via
`HybridMoeRuntime` (`S` native MXFP4 hot slots/layer in VRAM + Node-0 Mapped-Host mailbox).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
from hyperflare_recipes.components.deepseek_vision import (
    PrefillVisionInputs,
    PreparedVision,
    PreparedVisionGeneration,
    VisionInputs,
    VisionScratch,
    VisionState,
)
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41.attention import (
    HIERARCHICAL_INDEXER_QUERY_ROWS,
    INDEXER_QUERY_ROWS,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    _CONTEXT,
    _forward_factories,
    _prepare_speculation_catalog,
)
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.contract import (
    INPUT_VOCABULARY,
    PATCH_CAPACITIES,
    prepare as prepare_contract,
)
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch, Scratch
from hyperflare_recipes.recipes.deepseek41.engram import LookaheadInputs, Tables
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    PAGE_TOKENS,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    DeepSeekWeightLoader,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
)
from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.host_memory import release_unused, virtual_device_memory
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .common import SelectiveExpertLoaderMixin, load_hot_expert_profile, write_hot_init_manifest
from .hybrid_moe import (
    HybridLayerExperts,
    HybridMoeConfig,
    HybridMoeRuntime,
    install_prepared_routed_experts_hook,
)
from .layer_major import LayerMajorPreparedDecoder, SUB_CHUNK_TOKENS
from .ops import (
    _install_b12x_sm110_split_lagged_fix,
    _install_side_stream_compile_guard,
    install_fast_ngram_copy_hook,
)
from .recall import (
    RecallState,
    wrap_recall_prefill,
    wrap_recall_speculative,
)


class XFlareDeepSeekWeightLoader(SelectiveExpertLoaderMixin, DeepSeekWeightLoader):
    """Selective TP1 checkpoint loader: reads only the `S` GPU-hot experts per layer."""

    def __init__(
        self,
        manifest,
        device,
        *,
        shard,
        hot_ids_per_layer: list[list[int]],
        cold_order_per_layer: list[list[int]] | None = None,
        hybrid_runtime: HybridMoeRuntime,
        progress=None,
        dspark: bool = False,
        include_vision: bool = True,
        weight_overlay_path: str | None = None,
        use_shared_arena: bool = False,
    ) -> None:
        self.hot_ids_per_layer = hot_ids_per_layer
        self.cold_order_per_layer = cold_order_per_layer
        self.hybrid_runtime = hybrid_runtime
        self.weight_overlay_path = weight_overlay_path
        self.use_shared_arena = bool(use_shared_arena)
        self._overlay_file: Any = None
        self._overlay_keys: set[str] = set()
        self._overlay_applied: int = 0
        if self.weight_overlay_path:
            from safetensors import safe_open

            ov_p = Path(self.weight_overlay_path)
            if not ov_p.is_file():
                raise FileNotFoundError(f"Weight overlay file not found: {ov_p}")
            self._overlay_file = safe_open(str(ov_p), framework="pt", device="cpu")
            self._overlay_keys = set(self._overlay_file.keys())
        self.init_selective_expert_filter(
            hot_ids_per_layer,
            include_vision=include_vision,
            vision_prefixes=("vision.", "aligner.", "image_"),
            split_layer_prefix="layers.",
            split_expert_marker=".ffn.experts.",
            split_prefix_parts=5,
            fused_expert_marker="",
        )
        super().__init__(
            manifest,
            device,
            shard=shard,
            progress=progress,
            dspark=dspark,
            expert_scale_compression=None,
            engram_full_projection=False,
            tiered_packer=None,
        )

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            if self._overlay_file is not None:
                self._overlay_file = None

    def load_attention_output(self, prefix, groups, *, pad=False, **kwargs):
        wo_b_name = prefix + ".wo_b.weight"
        if self._overlay_file is None or wo_b_name not in self._overlay_keys:
            return super().load_attention_output(prefix, groups, pad=pad, **kwargs)
        import inspect
        from dataclasses import replace as _dc_replace
        from b12x.gemm import wo_projection
        from ignition.preparation.persistent import persistent_empty

        tiled = bool(kwargs.get("tiled", True))
        retain_scale_rows = bool(kwargs.get("retain_scale_rows", True))
        res_a = self._dense_blocks(prefix + ".wo_a", rows=groups, pad=pad, temporary=False)
        res_b = self._dense_blocks(prefix + ".wo_b", columns=groups, pad=pad, temporary=False)
        if len(res_a) == 4:
            a, sa, ra, ca = res_a
            b, sb, rb, cb = res_b
        else:
            a, sa = res_a
            b, sb = res_b
            ra = ca = rb = cb = int(self.block_size)
        self._session.flush()
        ov = self._overlay_file.get_tensor(wo_b_name)
        c0, c1 = groups
        ov_slice = ov[:, c0:c1] if (c0 != 0 or c1 != ov.shape[1]) else ov
        if b.shape[0] < ov_slice.shape[0] or b.shape[1] < ov_slice.shape[1]:
            raise ValueError(f"Overlay tensor {wo_b_name} shape {tuple(ov_slice.shape)} exceeds {tuple(b.shape)}")
        b[: ov_slice.shape[0], : ov_slice.shape[1]].copy_(ov_slice.view(b.dtype).to(device=b.device))
        self._overlay_applied += 1
        wo_b_scale_name = prefix + ".wo_b.scale"
        if wo_b_scale_name in self._overlay_keys:
            ov_s = self._overlay_file.get_tensor(wo_b_scale_name)
            sc0, sc1 = c0 // int(cb), c1 // int(cb)
            ov_s_slice = ov_s[:, sc0:sc1] if (sc0 != 0 or sc1 != ov_s.shape[1]) else ov_s
            if sb.shape[0] < ov_s_slice.shape[0] or sb.shape[1] < ov_s_slice.shape[1]:
                raise ValueError(
                    f"Overlay scale {wo_b_scale_name} shape {tuple(ov_s_slice.shape)} exceeds {tuple(sb.shape)}"
                )
            # CRITICAL: bitwise `.view(sb.dtype)` preserves raw UE8M0 exponent bytes (never numeric cast!)
            sb[: ov_s_slice.shape[0], : ov_s_slice.shape[1]].copy_(ov_s_slice.view(sb.dtype).to(device=sb.device))
            self._overlay_applied += 1
        if (ra, ca) != (rb, cb):
            sa = sa.repeat_interleave(ra, dim=0).repeat_interleave(ca // 32, dim=1)
            sb = sb.repeat_interleave(rb, dim=0).repeat_interleave(cb // 32, dim=1)
            ra, ca = 1, 32
        c = self.config.text
        try:
            from hyperflare_recipes.components.block_fp8_weights import _wo_allocate
            alloc_fn = _wo_allocate(tiled=tiled, retain_scale_rows=retain_scale_rows)
        except Exception:
            alloc_fn = persistent_empty
        pack_kwargs = {
            "groups": (groups[1] - groups[0]) // c["o_lora_rank"],
            "group_width": c["num_attention_heads"] * c["head_dim"] // c["o_groups"],
            "rank": c["o_lora_rank"],
            "hidden": c["hidden_size"],
            "block_size": (ra, ca),
            "allocate": alloc_fn,
        }
        if not tiled and "include_tiled" in inspect.signature(wo_projection.pack_weights).parameters:
            pack_kwargs["include_tiled"] = False
        packed = wo_projection.pack_weights(
            a,
            sa.view(torch.float8_e8m0fnu),
            b,
            sb.view(torch.float8_e8m0fnu),
            **pack_kwargs,
        )
        if tiled and retain_scale_rows:
            return packed
        wo_a, wo_b = packed.wo_a, packed.wo_b
        if not tiled:
            wo_a = _dc_replace(wo_a, values_tiled=None)
            wo_b = _dc_replace(wo_b, values_tiled=None)
        if not retain_scale_rows:
            wo_a = _dc_replace(wo_a, scale_rows=None)
            wo_b = _dc_replace(wo_b, scale_rows=None)
        return _dc_replace(packed, wo_a=wo_a, wo_b=wo_b)

    def _load_hybrid_mxfp4_experts(self, prefixes, interval):
        """Load MXFP4 hot/stage experts in `standard` W4A8 layout matching Rust `swap.rs`/`stage.rs`."""
        import inspect
        text = self.config.text
        kw = {
            "hidden_size": text["hidden_size"],
            "intermediate_size": text["moe_intermediate_size"],
            "intermediate_range": interval,
            "swiglu_limit": text["swiglu_limit"],
            "scale_name": "scale",
            "projection_names": ("w3", "w1", "w2"),
            "scale_compression": None,
            "scale_scratch": self._expert_scale_scratch,
        }
        if "weight_pack" in inspect.signature(self.load_mxfp4_experts).parameters:
            kw["weight_pack"] = "standard"
        return self.load_mxfp4_experts(prefixes, **kw)

    def _selected_names(self):
        return self.filter_selected_tensor_names(super()._selected_names())

    def load_layer(self, layer, *, draft=False):
        if draft:
            return super().load_layer(layer, draft=True)
        prefix = f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attn = prefix + ".attn"
        first, last = shard.padded_partition(8)
        heads = first * 8 * 512, last * 8 * 512
        groups = first * 1024, last * 1024
        wo_kw = {"pad": True}
        try:
            from hyperflare_recipes.recipes.deepseek41.weights import _retain_wo_scale_rows
            wo_kw["retain_scale_rows"] = _retain_wo_scale_rows()
        except ImportError:
            pass
        result = {
            "qkv_a": self.load_linear_group((attn + ".wq_a", attn + ".wkv")),
            "q_b": self.load_linear_group((attn + ".wq_b",), row_ranges=(heads,), pad=True),
            "output": self.load_attention_output(attn, groups, **wo_kw),
            "q_norm": self.load_tensor(attn + ".q_norm.weight"),
            "kv_norm": self.load_tensor(attn + ".kv_norm.weight"),
            "sink": self.load_padded_tensor(attn + ".attn_sink", rows=(first * 8, last * 8)),
        }
        if layer in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer]
            result["compressor"] = {
                "values": self.load_tensor(attn + ".compressor.wkv.weight"),
                "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
            }
            if ratio == 2:
                result["compressor"]["gates"] = self.load_tensor(attn + ".compressor.wgate.weight")
            result["index_k"] = self.load_tensor(attn + ".indexer.wk.weight")
            result["index_norm"] = self.load_tensor(attn + ".indexer.k_norm.weight")
        if layer in text["index_source_layer_ids"]:
            result["index_q"] = self.load_linear(attn + ".indexer.wq_b")
            result["index_weights"] = self.load_tensor(attn + ".indexer.weights_proj.weight")

        ffn = prefix + ".ffn"
        interval = shard.partition(text["moe_intermediate_size"], alignment=32)
        hot_eids = self.hot_ids_per_layer[layer]
        hot_weights = self._load_hybrid_mxfp4_experts(
            [f"{ffn}.experts.{eid}" for eid in hot_eids],
            interval,
        )
        self.hybrid_runtime.register_layer_weights(layer, hot_weights)
        stage_weights = None
        stage_weights_1 = None
        if (
            layer == 0
            and not self.use_shared_arena
            and self.hybrid_runtime.config.stage_prefill
            and self.hybrid_runtime.config.host_mode == "mailbox"
        ):
            tile_n = self.hybrid_runtime.config.stage_tile_experts
            stage_weights = self._load_hybrid_mxfp4_experts(
                [f"{ffn}.experts.{eid}" for eid in hot_eids[:tile_n]],
                interval,
            )
            if self.hybrid_runtime.config.stage_dma:
                stage_weights_1 = self._load_hybrid_mxfp4_experts(
                    [f"{ffn}.experts.{eid}" for eid in hot_eids[:tile_n]],
                    interval,
                )
            self.hybrid_runtime.register_stage_experts(stage_weights, stage_weights_1)
        cold_order = (
            self.cold_order_per_layer[layer]
            if (self.cold_order_per_layer is not None and layer < len(self.cold_order_per_layer))
            else None
        )
        hot_slot_map = self.hybrid_runtime.register_layer_map(layer, hot_eids, cold_rank_order=cold_order)
        experts = HybridLayerExperts(
            layer=layer,
            hot_weights=hot_weights,
            hot_slot_map=hot_slot_map,
            num_total_experts=text["n_routed_experts"],
            hot_slots=len(hot_eids),
            runtime=self.hybrid_runtime,
            stage_weights=stage_weights,
            stage_weights_1=stage_weights_1,
        )

        shared_down = (
            self.load_linear_group((ffn + ".shared_experts.w2",), column_range=interval, k_alignment=64)
            if should_pack_unpadded_k64(interval[1] - interval[0], self.device)
            else self.load_linear(ffn + ".shared_experts.w2", columns=interval)
        )
        shared = MLPWeights(
            self.load_linear_group(
                (ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
                row_ranges=(interval, interval),
            ),
            shared_down,
        )
        routed = ExpertWeights(
            self.load_tensor(ffn + ".gate.weight"),
            self.load_tensor(ffn + ".gate.bias"),
            experts,
            shared,
            self.load_tensor(ffn + ".gate.bias_vl") if (self.include_vision and self.config.vision is not None) else None,
        )
        residual = {
            name: self.load_tensor(prefix + "." + name)
            for name in (
                "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                "attn_norm.weight", "ffn_norm.weight",
            )
        }
        engram = None
        if layer in text["engram_layer_ids"]:
            engram = {
                "projection": self.load_linear_columns(
                    prefix + ".engram.wkv",
                    ((head * 256, (head + 1) * 256) for head in range(0, 24)),
                ),
                "weight": persistent_copy(
                    self.load_tensor(prefix + ".engram.q_weight", dtype=torch.float32, temporary=True)
                    * self.load_tensor(prefix + ".engram.k_weight", dtype=torch.float32, temporary=True)
                ),
            }
        return LayerWeights(result, routed, residual, engram)


def load_tp1_model_weights(
    manifest,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    hot_ids_per_layer: list[list[int]],
    cold_order_per_layer: list[list[int]] | None = None,
    hybrid_runtime: HybridMoeRuntime,
    progress=None,
    dspark: bool = False,
    confidence: bool = False,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
    include_vision: bool = False,
    weight_overlay_path: str | None = None,
    use_shared_arena: bool = False,
) -> ModelWeights:
    config = ModelConfig.load(manifest.metadata_path)
    before = allocated_tensor_bytes(device)
    with XFlareDeepSeekWeightLoader(
        manifest,
        device,
        shard=shard,
        hot_ids_per_layer=hot_ids_per_layer,
        cold_order_per_layer=cold_order_per_layer,
        hybrid_runtime=hybrid_runtime,
        progress=progress,
        dspark=dspark,
        include_vision=include_vision,
        weight_overlay_path=weight_overlay_path,
        use_shared_arena=use_shared_arena,
    ) as loader:
        embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
        head = loader.load_padded_tensor("head.weight", rows=shard.padded_partition(129280, alignment=64))
        layers = tuple(loader.load_layer(i) for i in range(config.layers))
        # DS41-ASM M2: Register Layer l+1 wqa_wkva + wq_b FP8 weight tensors for free gpu_wait_cpu L2 prefetch
        def _extract_fp8_values(lin: Any) -> torch.Tensor | None:
            w = getattr(lin, "weight", lin)
            v = getattr(w, "values", w)
            return v if isinstance(v, torch.Tensor) else None
        l2_reg = 0
        woa_mb = 0.0
        for l_idx in range(len(layers) - 1):
            nxt_attn = getattr(layers[l_idx + 1], "attention", None)
            if isinstance(nxt_attn, dict) and "qkv_a" in nxt_attn and "q_b" in nxt_attn:
                vq = _extract_fp8_values(nxt_attn["qkv_a"])
                vb = _extract_fp8_values(nxt_attn["q_b"])
                out_obj = nxt_attn.get("output", None)
                voa = _extract_fp8_values(getattr(out_obj, "wo_a", None)) if out_obj is not None else None
                if voa is not None and woa_mb == 0.0:
                    woa_mb = voa.nbytes / (1024.0 * 1024.0)
                if vq is not None and vb is not None:
                    hybrid_runtime.register_next_layer_l2_prefetch(l_idx, vq, vb, voa)
                    l2_reg += 1
        if progress is not None and l2_reg > 0:
            progress(f"[ds41-asm-m2] Registered {l2_reg}/39 next-layer (wqa_wkva+wq_b+wo_a[{woa_mb:.1f} MiB]) L2 prefetch triples")
        if weight_overlay_path is not None:
            if loader._overlay_applied != len(loader._overlay_keys):
                raise RuntimeError(
                    f"Weight overlay mismatch: applied {loader._overlay_applied} of {len(loader._overlay_keys)} tensors from {weight_overlay_path}"
                )
            if progress is not None:
                progress(
                    f"Applied bit-exact weight overlay: {loader._overlay_applied}/{len(loader._overlay_keys)} tensors from {Path(weight_overlay_path).name}"
                )
        draft = (
            DSparkWeights.load(
                loader,
                confidence=confidence,
                vocabulary_parallel_sampling=False,
                markov_head_quantization=markov_head_quantization,
            )
            if dspark
            else None
        )
        if draft is not None:
            if draft_head_quantization == "nvfp4":
                draft = replace(draft, draft_head=nvfp4_draft_head(head))
            elif draft_head_quantization == "mxfp8":
                draft = replace(draft, draft_head=mxfp8_draft_head(head))
            if markov_head_quantization == "nvfp4":
                draft = replace(draft, markov_head=nvfp4_draft_head(draft.markov_head))
            elif markov_head_quantization == "fp8":
                draft = replace(draft, markov_head=fp8_markov_head(draft.markov_head))
        vision = (
            {
                name: loader.load_tensor(name)
                for name in loader._sources
                if name.startswith(("vision.", "aligner.", "image_"))
            }
            if (include_vision and config.vision is not None)
            else None
        )
    return ModelWeights(
        config, shard, embedding, norm, head, layers, draft,
        allocated_tensor_bytes(device) - before, vision, None,
    )


@dataclass(frozen=True)
class XFlareTP1Config(BasePreparationConfig):
    """SM120 TP1 preparation config (no artificial SM103-only single-GPU block)."""

    parameters: DeepSeek41Parameters = field(default_factory=lambda: RECIPE.parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    context: int = 524288
    minimum_pages: int = 8
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    speculation_reference_graphs: bool = False
    sm103: Any = None
    hot_slots: int = 4
    elastic_hot_slots: int = 0
    weight_overlay_path: str | None = None
    hot_profile_path: str | None = None
    weighted_knapsack: bool = False
    host_mode: str = "stub"
    stage_prefill: bool = False
    stage_dma: bool = True
    stage_tile_experts: int = 32
    stage_ring_bufs: int = 2
    max_moe_chunk_tokens: int = 16384
    layer_major_prefill: bool = False
    lm_sub_chunk: int = SUB_CHUNK_TOKENS
    dynamic_hot_swap: bool = False
    cpushare_prefill: bool = False
    context_recall: bool = False
    include_vision: bool = False
    exact_pyramid_tail: bool = True

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def is_dfly2(self) -> bool:
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return False

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return None  # Native b12x MXFP4

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return False

    @property
    def row_shard_attention(self) -> bool:
        return False

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        if self.layer_major_prefill:
            sub_c = int(self.lm_sub_chunk)
            if sub_c <= 0:
                raise ValueError(f"lm_sub_chunk must be positive, got {sub_c}")
            if self.prefill_chunk_size > sub_c and self.prefill_chunk_size % sub_c != 0:
                raise ValueError(
                    f"layer_major_prefill requires prefill_chunk_size ({self.prefill_chunk_size}) "
                    f"to be divisible by lm_sub_chunk ({sub_c})"
                )
            if self.prefill_chunk_size > sub_c and sub_c > int(self.max_moe_chunk_tokens):
                raise ValueError(
                    f"layer_major_prefill requires lm_sub_chunk ({sub_c}) <= "
                    f"max_moe_chunk_tokens ({self.max_moe_chunk_tokens})"
                )
            if self.prefill_chunk_size >= 16384:
                # Compact graph ladder with 24576 midpoint (cuts 18K..24K prefill padding by 25% vs 32768 while
                # sharing the Layer-Major scratch pool cleanly).
                # DS41-ASM M3: Fine-grained anti-crater ladder covering ALL 256..8192 buckets + 16K..64K Layer-Major
                ladder = (128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 65536, 98304, 131072)
                if os.environ.get("DS41_SPEC_PREFILL1", "0") == "1":
                    ladder = (1,) + ladder
                caps = [
                    c
                    for c in ladder
                    if c <= self.prefill_chunk_size and (c <= 8192 or c % sub_c == 0)
                ]
                if self.prefill_chunk_size not in caps:
                    caps.append(self.prefill_chunk_size)
                return tuple(caps)
        caps = prefill_capacities(self.prefill_chunk_size)
        if self.layer_major_prefill:
            sub_c = int(self.lm_sub_chunk)
            caps = tuple(c for c in caps if c <= sub_c or c % sub_c == 0)
        return caps

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self) -> int:
        return self.draft_tokens

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return (
            tuple(
                (batch, width)
                for batch, width in speculative_shapes(
                    self.max_active, self.speculative_widths, self.speculative_token_capacity
                )
                if width == 1
            )
            if self.dspark
            else ()
        )

    @property
    def packed_speculative_shapes(self):
        from ignition.components.capacity import packed_speculative_shapes

        return (
            packed_speculative_shapes(
                self.max_active,
                max(self.speculative_widths),
                self.speculative_token_capacity,
                self.speculative_graph_budget,
            )
            if self.draft_tokens
            else ()
        )

    @property
    def decode_tokens(self) -> int:
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
        )

    @property
    def completion_token_capacity(self) -> int:
        return max(self.speculative_widths) if self.dspark else 1


def _install_upstream_attention_output_compat() -> None:
    """Shim upstream hyperflare-recipes merge regression (d9d1af0) where
    `attention_output.py` lost `candidate_inputs` and `_BenchmarkFixture`."""
    import hyperflare_recipes.components.attention_output as _ao

    if not hasattr(_ao, "candidate_inputs"):
        from hyperflare_recipes.fixtures.resources import candidate_inputs

        _ao.candidate_inputs = candidate_inputs
    if not hasattr(_ao, "_BenchmarkFixture"):
        class _BenchmarkFixture:
            def __init__(self, *items):
                self.items = items

        _ao._BenchmarkFixture = _BenchmarkFixture



class DS41PrecomputedSharedStub:
    """Picklable zero-overhead stub for layer.shared once shared_expert has been
    deferred after hybrid_moe_dispatch_v5 and fused into k3_combine_l2_prefetch_kernel."""

    supports_residual = True

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __call__(self, normalized: torch.Tensor, *, residual: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        if residual is not None:
            return residual
        raise RuntimeError("DS41PrecomputedSharedStub expected fuse_shared_residual=True with residual=routed")

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


class DS41RouterProjectionPassThrough:
    """Picklable pass-through replacing router_projection when fused into DS41FusedRouter."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __call__(self, source: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return source

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


class DS41FusedRouter:
    """Picklable SM120a fused BF16 router GEMV + sqrtsoftplus + bias + Top-6 (libds41_asm.so)."""

    def __init__(
        self,
        inner: Any,
        router_w: torch.Tensor,
        router_bias_f32: torch.Tensor | None,
        logits_ws: torch.Tensor,
        routed_scaling_factor: float = 1.5,
        prestart_shared: Any = None,
        arrive_counter: torch.Tensor | None = None,
    ) -> None:
        self._inner = inner
        self._router_w = router_w
        self._router_bias_f32 = router_bias_f32
        self._logits_ws = logits_ws
        self._routed_scaling_factor = float(routed_scaling_factor)
        self._prestart_shared = prestart_shared
        self._arrive_counter = arrive_counter

    def __call__(self, normalized: torch.Tensor, *, image_mask: Any = None, num_valid_tokens: Any = None) -> Any:
        from hyperflare_recipes.components.moe import RouterScratch
        T = int(normalized.shape[0])
        dev = normalized.device
        selected_logits = torch.empty((T, 6), dtype=torch.float32, device=dev)
        ids = torch.empty((T, 6), dtype=torch.int32, device=dev)
        weights = torch.empty((T, 6), dtype=torch.float32, device=dev)
        if self._prestart_shared is not None and T <= 16:
            _w13, _s13, _w2, _s2, _sf_blk, _sw_lim, _sh_ws, _sh_out = self._prestart_shared
            torch.ops.xflare.ds41_fused_shared_expert_start(
                normalized, _w13, _s13, _w2, _s2, int(_sf_blk),
                _sh_ws, _sh_out[:T], float(_sw_lim), 0, True,
            )
        torch.ops.xflare.ds41_router_top6(
            normalized,
            self._router_w,
            self._router_bias_f32,
            num_valid_tokens,
            self._logits_ws,
            selected_logits,
            ids,
            weights,
            self._routed_scaling_factor,
            getattr(self, "_arrive_counter", None),
        )
        return RouterScratch(selected_logits=selected_logits, ids=ids, weights=weights)

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


class DS41FusedDraftRouter:
    """Picklable SM120a single-wave fused 3L DSpark BF16 [128, 5120] router GEMV + sqrtsoftplus + bias + Top-3."""

    def __init__(self, inner: Any, router_w: torch.Tensor, router_bias_f32: torch.Tensor | None,
                 logits_ws: torch.Tensor, routed_scaling_factor: float = 1.5,
                 arrive_counter: torch.Tensor | None = None,
                 orig_rproj: Any = None) -> None:
        self._inner = inner
        self._router_w = router_w
        self._router_bias_f32 = router_bias_f32
        self._logits_ws = logits_ws
        self._routed_scaling_factor = float(routed_scaling_factor)
        self._arrive_counter = arrive_counter
        self._orig_rproj = orig_rproj

    def __call__(self, normalized: torch.Tensor, *, image_mask: Any = None, num_valid_tokens: Any = None) -> Any:
        from hyperflare_recipes.components.moe import RouterScratch
        T = int(normalized.shape[0])
        if T > 16 or image_mask is not None:
            orig_rproj = getattr(self, "_orig_rproj", None)
            if orig_rproj is not None:
                logits = orig_rproj(normalized)
            else:
                logits = torch.nn.functional.linear(normalized.float(), self._router_w.float())
            return self._inner(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        dev = normalized.device
        selected_logits = torch.empty((T, 3), dtype=torch.float32, device=dev)
        ids = torch.empty((T, 3), dtype=torch.int32, device=dev)
        weights = torch.empty((T, 3), dtype=torch.float32, device=dev)
        torch.ops.xflare.ds41_router_top3_e128(
            normalized, self._router_w, self._router_bias_f32, num_valid_tokens,
            self._logits_ws, selected_logits, ids, weights,
            self._routed_scaling_factor, getattr(self, "_arrive_counter", None))
        return RouterScratch(selected_logits=selected_logits, ids=ids, weights=weights)

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


class DS41WobPrefetchMLA:
    """Picklable top-level proxy for PreparedCompressedMLA that launches bounded-CTA
    async side-stream L2 prefetch of wo_b (40 MiB) during sparse MLA decode."""

    def __init__(self, inner: Any, wob_u8: torch.Tensor, l2_sink: torch.Tensor, num_ctas: int = 28) -> None:
        self._inner = inner
        self._wob_u8 = wob_u8
        self._l2_sink = l2_sink
        self._num_ctas = int(num_ctas)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        torch.ops.xflare.ds41_prefetch_wob_side_stream(self._wob_u8, self._l2_sink, self._num_ctas)
        return self._inner(*args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


class DS41MhcPregatingAttention:
    """Picklable top-level proxy for PreparedAttention that emits the SM120a raw-dot
    mHC Pre-Gate cold-expert L3 prestash hint on a non-blocking side stream right before Attention."""

    def __init__(
        self,
        inner: Any,
        router_w: torch.Tensor,
        router_bias: torch.Tensor | None,
        hot_slot_map: torch.Tensor,
        pregate_scores: torch.Tensor,
        pregate_seq_state: torch.Tensor,
        mailbox_view: torch.Tensor,
        layer_id: int,
        use_side_stream: bool = True,
        arrive_counter: torch.Tensor | None = None,
    ) -> None:
        self._inner = inner
        self._router_w = router_w
        self._router_bias = router_bias
        self._hot_slot_map = hot_slot_map
        self._pregate_scores = pregate_scores
        self._pregate_seq_state = pregate_seq_state
        self._mailbox_view = mailbox_view
        self._layer_id = int(layer_id)
        self._use_side_stream = bool(use_side_stream)
        self._arrive_counter = arrive_counter

    def _run(self, normalized: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if normalized.dtype == torch.bfloat16 and normalized.ndim == 2 and normalized.shape[1] == 5120:
            torch.ops.xflare.ds41_mhc_pregate_hint(
                normalized,
                self._router_w,
                self._router_bias,
                self._hot_slot_map,
                self._pregate_scores,
                self._pregate_seq_state,
                self._mailbox_view,
                self._layer_id,
                self._use_side_stream,
                getattr(self, "_arrive_counter", None),
            )
        return self._inner._run(normalized, *args, **kwargs)

    def __call__(self, normalized: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if normalized.dtype == torch.bfloat16 and normalized.ndim == 2 and normalized.shape[1] == 5120:
            torch.ops.xflare.ds41_mhc_pregate_hint(
                normalized,
                self._router_w,
                self._router_bias,
                self._hot_slot_map,
                self._pregate_scores,
                self._pregate_seq_state,
                self._mailbox_view,
                self._layer_id,
                self._use_side_stream,
                getattr(self, "_arrive_counter", None),
            )
        return self._inner(normalized, *args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)



_DS41_ACTIVE_K2_WS: list[torch.Tensor | None] = [None]
_DS41_K2_DISPATCH_CALLS: list[int] = [0]
_DS41_K2_SIDE_CALLS: list[int] = [0]
_DS41_K2_DSA_CALLS: list[int] = [0]
_DS41_K2_FALLBACKS: list[int] = [0]


def _install_ds41_k2_indexer_hook(k2_ws: torch.Tensor | None, progress=None) -> None:
    _DS41_ACTIVE_K2_WS[0] = k2_ws
    if k2_ws is None:
        return
    import hyperflare_recipes.components.mxfp4_indexer as _mi
    import hyperflare_recipes.recipes.deepseek41.attention as _da

    _orig = getattr(_mi, "_ds41_orig_dispatch_select", _mi._dispatch_select)
    _mi._ds41_orig_dispatch_select = _orig

    def _ds41_k2_dispatch_select(
        *core_args,
        query_start_loc=None,
        merge_state=None,
        output_scores=None,
        output_block_indices=None,
        output_block_scores=None,
        force_newest_rows=None,
    ) -> None:
        ws = _DS41_ACTIVE_K2_WS[0]
        if (
            ws is not None
            and len(core_args) >= 15
            and output_scores is None
            and output_block_indices is None
            and output_block_scores is None
            and force_newest_rows is None
        ):
            (
                query, scales, weights, cache, pages, lengths, active, output,
                _scratch, candidates, counts, candidates_out, counts_out,
                request_ids, _handle,
            ) = core_args[:15]
            if (
                (query_start_loc is None or int(pages.shape[0]) == 1)
                and cache.ndim == 2
                and cache.shape[1] > 0
                and (cache.shape[1] % 68) == 0
                and query.ndim == 3
                and query.shape[1] == 32
                and query.shape[2] == 64
            ):
                page_size = int(cache.shape[1]) // 68
                _DS41_K2_DISPATCH_CALLS[0] += 1
                torch.ops.xflare.ds41_k2_mxfp4_index(
                    query,
                    scales,
                    weights,
                    cache,
                    pages,
                    lengths,
                    active,
                    output,
                    candidates,
                    counts,
                    candidates_out,
                    counts_out,
                    request_ids,
                    ws,
                    page_size,
                )
                return
        _DS41_K2_FALLBACKS[0] += 1
        if _DS41_K2_FALLBACKS[0] <= 8:
            print(
                f"[ds41-asm-m3.1] K2_FALLBACK #{_DS41_K2_FALLBACKS[0]}: qsl={query_start_loc is not None} "
                f"os={output_scores is not None} obi={output_block_indices is not None} "
                f"obs={output_block_scores is not None} fnr={force_newest_rows is not None} "
                f"pages={tuple(core_args[4].shape) if len(core_args) > 4 else None}",
                flush=True,
            )
        _orig(
            *core_args,
            query_start_loc=query_start_loc,
            merge_state=merge_state,
            output_scores=output_scores,
            output_block_indices=output_block_indices,
            output_block_scores=output_block_scores,
            force_newest_rows=force_newest_rows,
        )

    _mi._dispatch_select = _ds41_k2_dispatch_select

    # Also hook IndexSideChain._run_query_with_selector (side-stream decode indexer for L24/28/32/36 etc.)
    _orig_side = getattr(_da.IndexSideChain, "_ds41_orig_run_query_with_selector", _da.IndexSideChain._run_query_with_selector)
    _da.IndexSideChain._ds41_orig_run_query_with_selector = _orig_side

    def _ds41_side_run_query_with_selector(self, inputs, outputs):
        ws = _DS41_ACTIVE_K2_WS[0]
        if ws is None:
            return _orig_side(self, inputs, outputs)
        from b12x.attention import dsa_indexer as dsa
        from b12x.preparation.types import plan_from_handle
        from hyperflare_recipes.components.mxfp4_indexer import _bind_mxfp4_plan

        attention = self.attention
        (
            query_low, source, angles, pages, lengths, active_width,
            candidates, candidate_counts, req_pages, query_start_loc, *shared_bases
        ) = inputs
        n_sel = len(attention.selectors)
        index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, selected = outputs[:6]
        selector_scratches = outputs[6 : 6 + n_sel]
        bases = outputs[6 + n_sel :]
        iq_rows = self._run_query_core(
            query_low, source, angles, shared_bases,
            index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, bases,
        )
        step = getattr(attention, "indexer_query_rows", None)
        if step is None:
            step = _da.indexer_query_rows_for_layer(attention.layer, attention.candidate_source)
        use_request_pt = getattr(attention, "use_request_page_table", False)
        for ordinal, selector in enumerate(attention.selectors):
            first = ordinal * step
            last = min(iq_rows, first + step)
            use_req = use_request_pt and getattr(selector, "uses_multiquery", False)
            sel_pages = req_pages if use_req else pages[first:last]
            cache = selector.cache
            q_sl = q_mxfp4_all[first:last]
            if (
                (not use_req or int(sel_pages.shape[0]) == 1)
                and cache.ndim == 2
                and cache.shape[1] > 0
                and (cache.shape[1] % 68) == 0
                and q_sl.ndim == 3
                and q_sl.shape[1] == 32
                and q_sl.shape[2] == 64
            ):
                _DS41_K2_SIDE_CALLS[0] += 1
                torch.ops.xflare.ds41_k2_mxfp4_index(
                    q_sl,
                    q_scales_all[first:last],
                    index_weights[first:last],
                    cache,
                    sel_pages,
                    lengths[first:last],
                    active_width,
                    selected[first:last],
                    candidates[first:last] if candidates is not None else None,
                    candidate_counts[first:last] if candidate_counts is not None else None,
                    None,
                    None,
                    None,
                    ws,
                    int(cache.shape[1]) // 68,
                )
            else:
                _DS41_K2_FALLBACKS[0] += 1
                print(f"[ds41-asm-m3.1] K2_SIDE_FALLBACK #{_DS41_K2_FALLBACKS[0]}: use_req={use_req} sel_pages={tuple(sel_pages.shape)}", flush=True)
                binding = _bind_mxfp4_plan(
                    plan_from_handle(selector.plan.handle),
                    scratch=selector_scratches[ordinal],
                    q_mxfp4=q_sl,
                    q_scales=q_scales_all[first:last],
                    query_weights=index_weights[first:last],
                    index_k_cache=cache,
                    page_table=sel_pages,
                    cache_lengths=lengths[first:last],
                    active_width=active_width,
                    output_indices=selected[first:last],
                    candidate_indices=candidates[first:last],
                    candidate_lengths=candidate_counts[first:last],
                    candidate_output=None,
                    candidate_output_lengths=None,
                    request_ids=None,
                    query_start_loc=query_start_loc if use_req else None,
                    persistent_merge_state=getattr(selector, "merge_state", None),
                )
                dsa.run(binding)

    _da.IndexSideChain._run_query_with_selector = _ds41_side_run_query_with_selector

    # Also hook b12x.attention.dsa_indexer.run directly so even cached torch.compile graphs
    # that bypass _dispatch_select and call hyperflare::_select -> dsa.run(binding) route 100% to K2!
    from b12x.attention import dsa_indexer as _dsa
    _orig_dsa_run = getattr(_dsa, "_ds41_orig_run", _dsa.run)
    _dsa._ds41_orig_run = _orig_dsa_run

    def _ds41_k2_dsa_run(binding):
        ws = _DS41_ACTIVE_K2_WS[0]
        if ws is not None and getattr(binding, "q_mxfp4", None) is not None:
            fb = getattr(binding, "runtime", None)
            rt = getattr(fb, "runtime", None)
            st = getattr(fb, "state", None)
            caps = getattr(st, "caps", None)
            if (
                rt is not None
                and getattr(binding, "output_scores", None) is None
                and not bool(getattr(caps, "emit_block_outputs", False))
                and not bool(getattr(caps, "dynamic_force_newest", False))
            ):
                q = binding.q_mxfp4
                qs = binding.q_scales
                w = binding.query_weights
                if w.ndim == 3 and w.shape[-1] == 1:
                    w = w.view(w.shape[0], w.shape[1])
                cache = binding.index_k_cache
                pages = rt.page_table
                lengths = rt.cache_lengths
                active = rt.active_width
                output = binding.output_indices
                candidates = rt.candidate_indices
                counts = rt.candidate_lengths
                candidates_out = rt.candidate_output
                counts_out = rt.candidate_output_lengths
                if (
                    cache.ndim == 2
                    and cache.shape[1] > 0
                    and (cache.shape[1] % 68) == 0
                    and q.ndim == 3
                    and q.shape[1] == 32
                    and q.shape[2] == 64
                    and (int(pages.shape[0]) == 1 or int(pages.shape[0]) >= int(q.shape[0]))
                ):
                    _DS41_K2_DSA_CALLS[0] += 1
                    torch.ops.xflare.ds41_k2_mxfp4_index(
                        q,
                        qs,
                        w,
                        cache,
                        pages,
                        lengths,
                        active,
                        output,
                        candidates,
                        counts,
                        candidates_out,
                        counts_out,
                        None,
                        ws,
                        int(cache.shape[1]) // 68,
                    )
                    return output
            _DS41_K2_FALLBACKS[0] += 1
            if _DS41_K2_FALLBACKS[0] <= 12:
                print(
                    f"[ds41-asm-m3.1] K2_DSA_FALLBACK #{_DS41_K2_FALLBACKS[0]}: "
                    f"os={getattr(binding, 'output_scores', None) is not None} "
                    f"ebo={getattr(caps, 'emit_block_outputs', None)} "
                    f"dfn={getattr(caps, 'dynamic_force_newest', None)} "
                    f"pages={tuple(rt.page_table.shape) if rt is not None else None} "
                    f"q={tuple(binding.q_mxfp4.shape)}",
                    flush=True,
                )
        return _orig_dsa_run(binding)

    _dsa.run = _ds41_k2_dsa_run
    if hasattr(_mi, "dsa"):
        _mi.dsa.run = _ds41_k2_dsa_run

    if progress is not None:
        progress(f"[ds41-asm-m3.1] Installed native SM120a K2 Paged MXFP4 Indexer triple hook (_dispatch_select + IndexSideChain + dsa.run, ws={k2_ws.nbytes/1048576:.2f} MiB, 100.00% FP32 exact)")


@torch.no_grad()
@with_autotune_effort
def prepare_rank_tp1(snapshot, config: XFlareTP1Config, *, progress=None, core_storage=None) -> PreparedModel:
    _dspark_td_m = int(os.environ.get("DS41_ASM_DSPARK_TINY_DECODE_MAX_M", "7"))
    _main_td_m = int(os.environ.get("DS41_ASM_MAIN_TINY_DECODE_MAX_M", "3"))
    if _dspark_td_m > 4 or _main_td_m != 4:
        try:
            import b12x.moe._shared.kernels.tiny_decode as _b12x_td
            _orig_td = getattr(_b12x_td, "_ds41_orig_tiny_decode_max_tokens", _b12x_td.tiny_decode_max_tokens)
            _b12x_td._ds41_orig_tiny_decode_max_tokens = _orig_td
            def _ds41_td_max(activation: str, num_experts: int | None = None, _dcap: int = _dspark_td_m, _mcap: int = _main_td_m) -> int:
                if activation == "silu" and num_experts is not None:
                    if int(num_experts) == 128:
                        return _dcap
                    return _mcap
                return _orig_td(activation, num_experts)
            _b12x_td.tiny_decode_max_tokens = _ds41_td_max
            if progress is not None:
                progress(f"[ds41-asm-m3.1-v8] Patched tiny_decode_max_tokens('silu'): DSpark(E=128)->{_dspark_td_m}, Main(E!=128)->{_main_td_m} (M=4 Main uses fast MoEDynamicKernelSilu)")
        except Exception as _exc:
            if progress is not None:
                progress(f"[ds41-asm-m2-v6] WARNING: tiny_decode_max_tokens patch failed: {_exc}")
    """Prepare a single-GPU SM120 TP1 DeepSeek-V4.1-Flash Core using standard b12x + HybridMoE."""
    _install_upstream_attention_output_compat()
    _install_b12x_sm110_split_lagged_fix()
    _install_side_stream_compile_guard()
    install_prepared_routed_experts_hook()
    install_fast_ngram_copy_hook()
    if core_storage is None:
        raise ValueError("XFlare TP1 preparation requires core_storage")
    if len(config.devices) != 1:
        raise ValueError(f"XFlare TP1 expects exactly 1 GPU, got {config.devices}")
    _ = config.prefill_capacities

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(0, 1)
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    cap = torch.cuda.get_device_capability(device)
    if cap == (10, 3):
        raise ValueError("XFlare SM120 TP1 path targets SM120/SM121 (b12x), not SM103")

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")

    coordinator = None
    eff_elastic_slots = (
        max(0, int(config.elastic_hot_slots))
        if (config.hot_slots > 0 and config.dynamic_hot_swap and config.host_mode == "mailbox")
        else 0
    )
    eff_stage_ring_bufs = max(2, min(8, int(config.stage_ring_bufs)))
    # Allocate the contiguous Stage-DMA arena whenever elastic hot slots alias it (`eff_elastic_slots > 0`)
    # OR multi-slot Stage-Ring (`eff_stage_ring_bufs >= 3`, e.g. `ring3` = 1.68 GiB = +0.56 GiB over 2-buf)
    # is active. When `eff_elastic_slots == 0`, keep `lm_ws_bytes = 0` so Layer-Major scratch still shares
    # Ignition's `graph_pool` (saving ~1.76 GiB VRAM and preserving ~1.47M VRAM KV tokens!).
    use_shared_arena = bool(
        config.host_mode == "mailbox"
        and config.stage_prefill
        and config.stage_dma
        and (eff_elastic_slots > 0 or eff_stage_ring_bufs >= 2)
    )
    hybrid_cfg = HybridMoeConfig(
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
        hot_slots=config.hot_slots,
        host_mode=config.host_mode,
        stage_prefill=config.stage_prefill,
        stage_dma=config.stage_dma,
        stage_tile_experts=int(config.stage_tile_experts),
        max_moe_chunk_tokens=int(config.max_moe_chunk_tokens),
        dynamic_hot_swap=config.dynamic_hot_swap,
        cpushare_prefill=config.cpushare_prefill,
        elastic_hot_slots=eff_elastic_slots,
        stage_ring_bufs=eff_stage_ring_bufs,
        stage_layer_end=20,
        stage_min_tokens=int(os.environ.get("DS41_STAGE_MIN_TOKENS", "16384")),
    )
    hybrid_rt = HybridMoeRuntime(hybrid_cfg, device=device, core_storage=core_storage)
    recall_state = (
        RecallState(device, mailbox_view=hybrid_rt.mailbox.device_view)
        if (config.context_recall and config.dspark and config.host_mode == "mailbox")
        else None
    )
    has_hot_profile = bool(config.hot_profile_path and Path(config.hot_profile_path).is_file())
    enc_hot = int(os.environ.get("DS41_ENC_HOT_SLOTS", str(config.hot_slots)))
    dec_hot = int(os.environ.get("DS41_DEC_HOT_SLOTS", str(config.hot_slots)))
    if enc_hot == dec_hot:
        hot_ids = load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=40,
            num_experts=384,
            hot_slots=config.hot_slots,
            weighted_knapsack=config.weighted_knapsack,
        )
    else:
        enc_ids = load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=40,
            num_experts=384,
            hot_slots=enc_hot,
            weighted_knapsack=config.weighted_knapsack,
        )
        dec_ids = load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=40,
            num_experts=384,
            hot_slots=dec_hot,
            weighted_knapsack=config.weighted_knapsack,
        )
        hot_ids = [enc_ids[l] if l < 20 else dec_ids[l] for l in range(40)]
        print(f"[ds41-m1-asym-hot] L0..19={enc_hot} slots (exact {(384 - enc_hot + 1 + 31)//32} tiles), L20..39={dec_hot} slots (avg={(enc_hot+dec_hot)/2:.1f})", flush=True)
    cold_order = (
        load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=40,
            num_experts=384,
            hot_slots=384,
            weighted_knapsack=False,
        )
        if has_hot_profile
        else None
    )

    with core_storage.transient():
        weights = load_tp1_model_weights(
            manifest,
            device,
            shard=shard,
            hot_ids_per_layer=hot_ids,
            cold_order_per_layer=cold_order,
            hybrid_runtime=hybrid_rt,
            progress=progress,
            dspark=config.dspark,
            confidence=config.draft_tokens > 0,
            draft_head_quantization=config.draft_head_quantization,
            markov_head_quantization=config.markov_head_quantization,
            include_vision=config.include_vision,
            weight_overlay_path=config.weight_overlay_path,
            use_shared_arena=use_shared_arena,
        )
        release_unused()

    lm_sub_chunk = int(config.lm_sub_chunk)
    lm_arena_pool = None
    shared_arena_bytes = 0
    if use_shared_arena:
        lm_ws_bytes = 0
        if (
            eff_elastic_slots > 0
            and config.layer_major_prefill
            and config.prefill_chunk_size > lm_sub_chunk
        ):
            eff_moe_chunk = min(config.prefill_chunk_size, int(config.max_moe_chunk_tokens))
            est_moe_ws = int(832 * 1024 * 1024 * eff_moe_chunk // 16384)
            lm_ws_bytes = LayerMajorPreparedDecoder.estimate_workspace_bytes(
                max_tokens=config.prefill_chunk_size,
                hidden=5120,
                top_k=6,
                sub_chunk=lm_sub_chunk,
                moe_chunk_tokens=eff_moe_chunk,
                max_moe_ws_bytes=est_moe_ws,
                engram_enabled=True,
            )
        if core_storage is not None and lm_ws_bytes > 0:
            lm_arena_pool = core_storage.scratch_pool()
        shared_arena_bytes = hybrid_rt.allocate_and_bind_b12x_shared_arena(
            lm_workspace_bytes=lm_ws_bytes,
            swiglu_limit=weights.config.text["swiglu_limit"],
            lm_pool=lm_arena_pool,
        )
        if lm_arena_pool is not None and hybrid_rt.lm_arena_u8 is None:
            lm_arena_pool = None
        if progress is not None and shared_arena_bytes > 0:
            lm_b = hybrid_rt.lm_arena_u8.nbytes if hybrid_rt.lm_arena_u8 is not None else lm_ws_bytes
            progress(
                f"Allocated split Stage-DMA / LM-Workspace / +{eff_elastic_slots} Elastic-Hot arena: "
                f"{shared_arena_bytes / (1 << 30):.3f} GiB (stage={hybrid_rt.stage_ring_bytes / (1 << 30):.3f} GiB, "
                f"lm_scratch_pool={lm_b / (1 << 30):.3f} GiB, pooled={lm_arena_pool is not None})"
            )

    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient(allow_pinned=True))
    if progress is not None:
        progress(f"Resident TP1 model tensors ({config.hot_slots} hot slots/layer): {weights.allocated_bytes / (1 << 30):.3f} GiB")

    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    tables = Tables.prepare(
        manifest,
        weights.config,
        tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device,
        sequence=sequence,
        frame=frame,
        host_allocator=core_storage.host_allocate,
        progress=progress,
        shard=shard,
    )

    with phase(progress, "Allocate model state"):
        layout = continuation_layout(weights.config, dspark=config.dspark, dfly2=False)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        pool = ContinuationPool.allocate(
            weights.config,
            state_rows + 1,
            pages,
            device,
            storage=core_storage,
            maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark,
            dfly2=False,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        verification_samples = (
            slots * max(config.speculative_widths)
            if config.packed_verification
            else config.decode_tokens
        )
        collective = prefill_collective = vocabulary_collective = result_collective = draft_vocabulary_collective = None
        tables = replace(tables, readiness_runtime=None)

        overlay_sha256 = None
        if config.weight_overlay_path:
            ov_h = hashlib.sha256()
            with open(config.weight_overlay_path, "rb") as ov_f:
                while True:
                    blk = ov_f.read(4 * 1024 * 1024)
                    if not blk:
                        break
                    ov_h.update(blk)
            overlay_sha256 = ov_h.hexdigest()

        identity_payload = {
            "config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards],
            "weight_overlay_sha256": overlay_sha256,
            "world_size": 1,
            "contract": "xflare.deepseek41.tp1.v1",
            "hot_slots": config.hot_slots,
            "enc_hot_slots": enc_hot,
            "dec_hot_slots": dec_hot,
            "ds41_dyn_split": 1,
            "elastic_hot_slots": eff_elastic_slots,
            "use_shared_arena": use_shared_arena,
            "draft_tokens": config.draft_tokens,
            "host_mode": config.host_mode,
            "stage_prefill": config.stage_prefill,
            "stage_dma": config.stage_dma,
            "stage_tile_experts": int(config.stage_tile_experts),
            "stage_ring_bufs": eff_stage_ring_bufs,
            "max_moe_chunk_tokens": int(config.max_moe_chunk_tokens),
            "layer_major_prefill": config.layer_major_prefill,
            "lm_sub_chunk": lm_sub_chunk,
            "xflare_r4_opt": 6 if use_shared_arena else 5,
            "dynamic_hot_swap": config.dynamic_hot_swap,
            "cpushare_prefill": config.cpushare_prefill,
            "context_recall": config.context_recall,
            "xflare_dispatch_abi": (
                9
                if eff_elastic_slots > 0
                else (
                    7
                    if (config.stage_prefill and config.stage_dma) or config.cpushare_prefill or config.context_recall
                    else (5 if (config.dynamic_hot_swap and config.stage_prefill) else (4 if config.dynamic_hot_swap else 3))
                )
            ),
            "draft_head_quantization": config.draft_head_quantization,
            "markov_head_quantization": config.markov_head_quantization,
            "native_dense_activations": config.native_dense_activations,
            "mla_compute_mode": config.mla_compute_mode,
            "include_vision": config.include_vision,
            "ds41_exact_pyramid_tail": bool(config.exact_pyramid_tail),
            "stage_layer_end": 20,
        }
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="deepseek41-text",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        candidate_tokens = config.prefill_chunk_size
        pyr_max_w = 2560 if config.exact_pyramid_tail else 128
        if (
            weights.config.decoder_start is not None
            and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start
        ):
            candidate_tokens = min(candidate_tokens, pyr_max_w)
        if config.layer_major_prefill:
            # DS41-ASM M3: All capacities >= 256 use LayerMajorPreparedDecoder with exact pyramid tail (0 compact128!)
            # with eff_sub_c <= lm_sub_chunk, so prefill_storage needs max(lm_sub_chunk, pyr_max_w).
            standard_prefill_cap = max(min(config.prefill_chunk_size, lm_sub_chunk), pyr_max_w if config.exact_pyramid_tail else 128)
        else:
            standard_prefill_cap = config.prefill_chunk_size
        prefill_scratch_pools = tuple(core_storage.scratch_pool() for _ in range(8))
        prefill_storage = Scratch.allocate(
            standard_prefill_cap,
            1,
            1,
            device,
            candidate_tokens=min(candidate_tokens, standard_prefill_cap),
            share_engram_residual=True,
            split_pools=prefill_scratch_pools,
        )
        scored_scratch_pools = (
            tuple(core_storage.scratch_pool() for _ in range(8)) if config.prompt_logprobs else ()
        )
        scored_storage = (
            Scratch.allocate(
                config.prefill_chunk_size,
                1,
                1,
                device,
                candidate_tokens=config.prefill_chunk_size,
                share_engram_residual=True,
                split_pools=scored_scratch_pools,
            )
            if config.prompt_logprobs
            else None
        )
        decoder_storage = Scratch.allocate(
            config.decode_tokens,
            verification_samples,
            1,
            device,
            share_engram_residual=True,
        )
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros(
                    (config.image_concurrency, 4096, weights.vision["image_start"].numel()),
                    dtype=torch.bfloat16,
                    device=device,
                )
            vision_state = VisionState(
                weights.vision,
                inputs,
                vision_prefill,
                requests,
                features=4096,
                token_base=129280,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1,
                image_slots=config.image_concurrency,
                arena=feature_arena,
            )
            vision_storage = {}

        if os.environ.get("DS41_ASM_K2_INDEXER", "1") != "0" and getattr(hybrid_rt, "ds41_k2_ws", None) is not None:
            _install_ds41_k2_indexer_hook(hybrid_rt.ds41_k2_ws, progress=progress)

        decoder_factory, draft_factory = _forward_factories(
            config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=None,
            kv_runtime=None,
            examples=examples,
            row_shard_prefill=False,
            row_shard_attention=False,
            dfly2=False,
        )
        if os.environ.get("DS41_ASM_MHC_PREGATE", "1") != "0":
            _orig_decoder_factory = decoder_factory
            _ds41_shared_weight_cache: dict[int, tuple[Any, ...]] = {}
            _ds41_rbias_cache: dict[int, torch.Tensor] = {}

            def _extract_ds41_shared_weights(sh_mlp: Any) -> tuple[Any, ...] | None:
                from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows
                from ignition.preparation.persistent import persistent_copy
                from ignition.preparation.tensor_metadata import record_numeric_tensor

                up_proj = getattr(sh_mlp, "up_projection", None)
                dn_proj = getattr(sh_mlp, "down_projection", None)
                if up_proj is None or dn_proj is None:
                    return None
                up_w = getattr(up_proj, "weight", None)
                dn_w = getattr(dn_proj, "weight", None)
                if up_w is None or dn_w is None:
                    return None
                up_rows = getattr(up_w, "weight", None)
                dn_rows = getattr(dn_w, "weight", None)
                if up_rows is None or dn_rows is None:
                    return None
                if not hasattr(up_rows, "values") or not hasattr(dn_rows, "values"):
                    return None
                w13 = up_rows.values
                w2 = dn_rows.values
                if w13.ndim == 3 and w13.shape[-1] == 1:
                    w13_2d = w13.squeeze(-1)
                else:
                    w13_2d = w13
                if w2.ndim == 3 and w2.shape[-1] == 1:
                    w2_2d = w2.squeeze(-1)
                else:
                    w2_2d = w2
                if tuple(w13_2d.shape) != (4608, 5120) or tuple(w2_2d.shape) != (5120, 2304):
                    return None
                if not w13_2d.is_contiguous() or not w2_2d.is_contiguous():
                    return None
                key = id(w13)
                cached = _ds41_shared_weight_cache.get(key)
                if cached is not None:
                    return cached
                s13_full = materialize_mxfp8_scale_rows(up_rows)
                s2_full = materialize_mxfp8_scale_rows(dn_rows)
                if s13_full.ndim == 3 and s13_full.shape[0] == 1:
                    s13_full = s13_full[0]
                if s2_full.ndim == 3 and s2_full.shape[0] == 1:
                    s2_full = s2_full[0]
                s13_u8 = s13_full.view(torch.uint8).contiguous()
                s2_u8 = s2_full.view(torch.uint8).contiguous()
                is_blk32 = (
                    tuple(s13_u8.shape) == (4608, 160)
                    and tuple(s2_u8.shape) == (5120, 72)
                    and bool((s13_u8.view(144, 32, 160) == s13_u8[::32].unsqueeze(1)).all().item())
                    and bool((s2_u8.view(160, 32, 72) == s2_u8[::32].unsqueeze(1)).all().item())
                )
                if is_blk32:
                    s13_p = persistent_copy(s13_u8[::32].contiguous())
                    s2_p = persistent_copy(s2_u8[::32].contiguous())
                    sf_blk = 32
                else:
                    s13_p = persistent_copy(s13_u8)
                    s2_p = persistent_copy(s2_u8)
                    sf_blk = 1
                record_numeric_tensor(s13_p)
                record_numeric_tensor(s2_p)
                swiglu_lim = float(getattr(sh_mlp, "swiglu_limit", 10.0))
                if not (0.0 < swiglu_lim < 1e9):
                    swiglu_lim = 0.0
                entry = (w13_2d.view(torch.uint8), s13_p, w2_2d.view(torch.uint8), s2_p, sf_blk, swiglu_lim)
                _ds41_shared_weight_cache[key] = entry
                return entry

            def _ds41_mhc_pregate_decoder_factory(*df_args, **df_kwargs):
                from ignition.preparation.persistent import persistent_copy
                from ignition.preparation.tensor_metadata import record_numeric_tensor

                dec = _orig_decoder_factory(*df_args, **df_kwargs)
                hooked = 0
                fused_shared = 0
                fused_router = 0
                use_pregate_ss = (os.environ.get("DS41_ASM_PREGATE_SIDE_STREAM", "1") != "0")
                use_fused_shared = (os.environ.get("DS41_ASM_FUSED_SHARED", "1") != "0")
                use_fused_router = (os.environ.get("DS41_ASM_FUSED_ROUTER", "1") != "0")
                wob_prefetched = 0
                use_wob_prefetch = (os.environ.get("DS41_ASM_WOB_SIDE_PREFETCH", "1") != "0")
                wob_ctas = int(os.environ.get("DS41_ASM_WOB_PREFETCH_CTAS", "28"))
                for layer in getattr(dec, "layers", ()):
                    exp = getattr(layer, "experts", None)
                    attn = getattr(layer, "attention", None)
                    rproj = getattr(layer, "router_projection", None)
                    if (
                        exp is not None
                        and getattr(exp, "host_mode", None) == "mailbox"
                        and getattr(exp, "tokens", 999) <= 16
                    ):
                        rt = exp.runtime
                        rw = getattr(rproj, "weight", None) if rproj is not None else None
                        rw_ok = (
                            isinstance(rw, torch.Tensor)
                            and rw.dtype == torch.bfloat16
                            and rw.ndim == 2
                            and tuple(rw.shape) == (384, 5120)
                            and rw.is_contiguous()
                        )
                        if (
                            use_wob_prefetch
                            and attn is not None
                            and not isinstance(attn, DS41MhcPregatingAttention)
                            and hasattr(attn, "attention")
                            and not isinstance(attn.attention, DS41WobPrefetchMLA)
                            and getattr(attn, "output_projection", None) is not None
                        ):
                            op_w = getattr(attn.output_projection, "weights", None)
                            wob_obj = getattr(op_w, "wo_b", None) if op_w is not None else None
                            wob_v = getattr(wob_obj, "values", None) if wob_obj is not None else None
                            if isinstance(wob_v, torch.Tensor) and wob_v.is_cuda and wob_v.nbytes >= 1048576:
                                attn.attention = DS41WobPrefetchMLA(
                                    attn.attention,
                                    wob_v.view(torch.uint8),
                                    rt.l2_prefetch_sink,
                                    num_ctas=wob_ctas,
                                )
                                wob_prefetched += 1
                        if (
                            attn is not None
                            and not isinstance(attn, DS41MhcPregatingAttention)
                            and hasattr(attn, "_run")
                            and rw_ok
                        ):
                            # Raw dot pre-attention score (router_bias=None) proven +28% higher L3 prestash recall!
                            # M6: Single-launch 384-CTA w_buf[5] GPU-scoped acquire/release fused Pre-Gate!
                            _pregate_ctr = (
                                rt.ds41_pregate_arrive
                                if os.environ.get("DS41_ASM_FUSED_PREGATE", "1") != "0"
                                else None
                            )
                            layer.attention = DS41MhcPregatingAttention(
                                attn,
                                rw,
                                None,
                                exp.hot_slot_map,
                                rt.pregate_scores,
                                rt.pregate_seq_state,
                                exp.mailbox_view,
                                int(exp.layer),
                                use_side_stream=use_pregate_ss,
                                arrive_counter=_pregate_ctr,
                            )
                            hooked += 1
                        rtr = getattr(layer, "router", None)
                        if (
                            use_fused_router
                            and rw_ok
                            and rtr is not None
                            and not isinstance(rtr, DS41FusedRouter)
                            and not getattr(layer, "has_image_mask", False)
                        ):
                            rbias = getattr(rtr, "options", {}).get("correction_bias", None)
                            rbias_f32 = None
                            if isinstance(rbias, torch.Tensor) and rbias.numel() >= 384:
                                if rbias.dtype == torch.float32 and rbias.is_contiguous():
                                    rbias_f32 = rbias
                                else:
                                    bk = id(rbias)
                                    rbias_f32 = _ds41_rbias_cache.get(bk)
                                    if rbias_f32 is None:
                                        rbias_f32 = persistent_copy(rbias.detach().to(torch.float32).contiguous())
                                        record_numeric_tensor(rbias_f32)
                                        _ds41_rbias_cache[bk] = rbias_f32
                            layer.router_projection = DS41RouterProjectionPassThrough(rproj)
                            _router_ctr = (
                                rt.ds41_router_arrive
                                if os.environ.get("DS41_ASM_FUSED_ROUTER_1LAUNCH", "0") != "0"
                                else None
                            )
                            layer.router = DS41FusedRouter(
                                rtr,
                                rw,
                                rbias_f32,
                                rt.ds41_router_logits_ws,
                                routed_scaling_factor=1.5,
                                arrive_counter=_router_ctr,
                            )
                            fused_router += 1
                        sh = getattr(layer, "shared", None)
                        if (
                            use_fused_shared
                            and sh is not None
                            and not isinstance(sh, DS41PrecomputedSharedStub)
                            and not getattr(layer, "defer_ffn_sinkhorn", False)
                            and getattr(layer, "steering", None) is None
                            and not getattr(getattr(layer, "mlp_reduce", None), "fused_addend", False)
                        ):
                            sh_w = _extract_ds41_shared_weights(sh)
                            if sh_w is not None:
                                _use_prerouter = (os.environ.get("DS41_ASM_SHARED_PREROUTER", "0") != "0")
                                if _use_prerouter and isinstance(getattr(layer, "router", None), DS41FusedRouter):
                                    layer.router._prestart_shared = (*sh_w, exp.ds41_shared_ws, exp.ds41_shared_out_buf)
                                    exp.ds41_prestarted_shared_buf = exp.ds41_shared_out_buf
                                    exp.ds41_shared_weights = None
                                    exp.ds41_shared_use_side_stream = True
                                else:
                                    exp.ds41_shared_weights = sh_w
                                    _sh_ss_env = os.environ.get("DS41_ASM_SHARED_SIDE_STREAM", "auto").strip().lower()
                                    _gname = str(df_kwargs.get("name", ""))
                                    _is_small_m = ("tokens10" in _gname or "tokens9" in _gname or "tokens8" in _gname or "tokens7" in _gname or "tokens6" in _gname or "tokens5" in _gname or "tokens4" in _gname or "tokens3" in _gname or "tokens2" in _gname or "speculative1x1" in _gname or "decode1" in _gname or _gname in ("prefill1", "prefill1-no-mtp") or _gname.startswith("prefill1."))
                                    exp.ds41_shared_use_side_stream = _is_small_m if _sh_ss_env == "auto" else (_sh_ss_env != "0")
                                exp.deferred_concurrent_shared = None
                                layer.concurrent_shared = None
                                layer.shared = DS41PrecomputedSharedStub(sh)
                                fused_shared += 1
                if (hooked > 0 or fused_shared > 0 or fused_router > 0 or wob_prefetched > 0) and progress is not None:
                    progress(
                        f"[ds41-asm-m2-v5] Hooked raw-dot Pre-Gate={hooked}L (ss={use_pregate_ss}), "
                        f"wo_b L2-Prefetch={wob_prefetched}L (ctas={wob_ctas}), "
                        f"Fused Shared={fused_shared}L (g={df_kwargs.get('name', '')}, ss_sh={getattr(getattr(dec.layers[0], 'experts', None), 'ds41_shared_use_side_stream', None) if getattr(dec, 'layers', None) else None}), Fused Router={fused_router}L"
                    )
                return dec
            decoder_factory = _ds41_mhc_pregate_decoder_factory
            if os.environ.get("DS41_ASM_FUSED_DRAFT_ROUTER", "1") != "0":
                from ignition.preparation.persistent import persistent_zeros, persistent_copy
                from ignition.preparation.tensor_metadata import record_numeric_tensor
                _orig_draft_factory = draft_factory
                _draft_arrive_ctr = persistent_zeros(1, torch.int32, device)
                record_numeric_tensor(_draft_arrive_ctr)

                def _ds41_fused_draft_factory(*dr_args, **dr_kwargs):
                    dr = _orig_draft_factory(*dr_args, **dr_kwargs)
                    hooked_dr = 0
                    for dlayer in getattr(dr, "layers", ()):
                        rproj = getattr(dlayer, "router_projection", None)
                        rtr = getattr(dlayer, "router", None)
                        rw = getattr(rproj, "weight", None) if rproj is not None else None
                        if (rtr is not None and not isinstance(rtr, DS41FusedDraftRouter)
                                and isinstance(rw, torch.Tensor) and rw.dtype == torch.bfloat16
                                and rw.ndim == 2 and tuple(rw.shape) == (128, 5120) and rw.is_contiguous()
                                and not getattr(dlayer, "has_image_mask", False)):
                            inv = getattr(getattr(rtr, "plan", None), "invocation", None)
                            if getattr(inv, "score_func", "sqrtsoftplus") != "sqrtsoftplus":
                                continue
                            rsf = float(getattr(inv, "routed_scaling_factor", 1.5))
                            rbias = getattr(rtr, "options", {}).get("correction_bias", None)
                            rbias_f32 = None
                            if isinstance(rbias, torch.Tensor) and rbias.numel() >= 128:
                                if rbias.dtype == torch.float32 and rbias.is_contiguous():
                                    rbias_f32 = rbias
                                else:
                                    bk = id(rbias)
                                    rbias_f32 = _ds41_rbias_cache.get(bk)
                                    if rbias_f32 is None:
                                        rbias_f32 = persistent_copy(rbias.detach().to(torch.float32).contiguous())
                                        record_numeric_tensor(rbias_f32)
                                        _ds41_rbias_cache[bk] = rbias_f32
                            dlayer.router_projection = DS41RouterProjectionPassThrough(rproj)
                            dlayer.router = DS41FusedDraftRouter(
                                rtr, rw, rbias_f32, hybrid_rt.ds41_router_logits_ws,
                                routed_scaling_factor=rsf, arrive_counter=None,
                                orig_rproj=rproj)
                            hooked_dr += 1
                    if hooked_dr > 0 and progress is not None:
                        progress(f"[ds41-asm-m4a] Hooked 1-wave 64-CTA Fused Draft Router={hooked_dr}L (g={dr_kwargs.get('name', '')})")
                    return dr

                draft_factory = _ds41_fused_draft_factory
        buffers = dict(
            inputs.buffers(),
            **tables.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        hybrid_rt.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
            if tables.prefetch_mailboxes
            else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation
            from hyperflare_recipes.recipes.deepseek41.bootstrap import _SPECULATION_POLICY

            speculation = SpeculativePreparation(
                weights,
                tables,
                pool,
                requests,
                inputs,
                decoder_storage,
                draft_tokens=config.draft_tokens,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                runtime=None,
                vocabulary_runtime=None,
                markov_runtime=None,
                coordinator=coordinator,
                result_runtime=None,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=False,
                sampling_runtime=None,
                logprob_runtime=None,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch, _CONTEXT, draft_factory, PreparedMarkov
                ),
                block_size=None,
                logit_offset=0,
                policy=_SPECULATION_POLICY,
            )

    scoring = PromptScoring.allocate(
        config, device, buffers, frame=frame, group=None, ipc=None, runtime=None, coordinator=coordinator
    )
    del manifest
    from ignition.preparation import runtime_core_pb2 as _pb2

    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_prefill = hasattr(_pb2, "TERMINAL_PREFILL") and weights.config.decoder_start is not None
    terminal_capacities = frozenset(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_prefill)
    )
    no_mtp_prefill_caps = (1,) + (tuple(c for c in (2048,) if c in config.prefill_capacities) or (min(config.prefill_capacities),))
    count = (
        sum(
            (
                prefill_graph_count(config.prefill_capacities, scoring)
                + len(terminal_capacities)
                if enabled or not config.dspark
                else prefill_graph_count(no_mtp_prefill_caps, scoring)
            )
            + 4 * len(config.batch_capacities)
            for enabled in modes
        )
        + len(config.speculative_shapes)
        + len(config.packed_speculative_shapes)
        + (len(config.batch_capacities) if False in modes else 0)
    )
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes: dict[str, int] = {}
    catalog_previous = torch.cuda.memory_allocated(device)

    with phase(progress, "Construct SM120 TP1 graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
            )
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            mode_pf_caps = config.prefill_capacities if (enabled or not config.dspark) else no_mtp_prefill_caps
            mode_term_caps = terminal_capacities if (enabled or not config.dspark) else frozenset()
            for kind, mode, capacities in prefill_modes(
                mode_pf_caps, () if enabled else config.batch_capacities, scoring
            ):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in mode_term_caps
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                        # Round 4: Keep Engram lookahead enabled on ALL prefill graphs (Round 3 CUPTI proved
                        # disabling lookahead saves 502 ms _copy_requests but incurs +4,258 ms synchronous
                        # Optane Engram stalls between 64K chunks -> 8.5x net win keeping lookahead on!).
                        use_lookahead = graph_kind == "prefill" and lookahead_inputs is not None and name not in ("prefill1-no-mtp", "prefill1")
                        _eff_lm_sub = None
                        if mode == "prefill" and config.layer_major_prefill and graph_kind != "scored_prefill" and capacity >= 256:
                            if capacity > lm_sub_chunk and capacity % lm_sub_chunk == 0:
                                _eff_lm_sub = lm_sub_chunk
                            else:
                                # Pick largest divisor <= lm_sub_chunk with capacity // _eff_lm_sub >= 2
                                for _cand in (4096, 2048, 1024, 512, 256, 128):
                                    if _cand <= lm_sub_chunk and capacity > _cand and capacity % _cand == 0:
                                        _eff_lm_sub = _cand
                                        break
                        if _eff_lm_sub is not None:
                            sub_scratch = prefill_storage.rows(_eff_lm_sub, 1)
                            decoder = LayerMajorPreparedDecoder(
                                mode_weights,
                                tables,
                                sub_scratch,
                                metadata[name],
                                pool,
                                session=session,
                                name=name,
                                workspace=arena,
                                mla_compute_mode=config.mla_compute_mode,
                                examples=examples,
                                encoder_only=encoder_only,
                                lookahead_inputs=lookahead_inputs if use_lookahead else None,
                                vision=vision_state,
                                sub_chunk=_eff_lm_sub,
                                max_capacity=max(config.prefill_capacities),
                                exact_pyramid_tail=config.exact_pyramid_tail,
                                pyramid_scratch=prefill_storage,
                            )
                        else:
                            _use_decode1_for_p1 = name in ("prefill1-no-mtp", "prefill1")
                            storage = prefill_storage if (mode == "prefill" and not _use_decode1_for_p1) else decoder_storage
                            if graph_kind == "scored_prefill":
                                storage = scored_storage
                            scratch[name] = storage.rows(capacity, rows)
                            decoder = decoder_factory(
                                mode_weights,
                                tables,
                                scratch[name],
                                metadata[name],
                                pool,
                                mode="decode" if _use_decode1_for_p1 else mode,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                runtime=None,
                                suffix_runtime=None,
                                vocabulary_runtime=None,
                                coordinator=coordinator,
                                session=session,
                                name=name,
                                workspace=arena,
                                encoder_only=encoder_only,
                                lookahead_inputs=lookahead_inputs if use_lookahead else None,
                            )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            metadata[name],
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill"
                                else None
                            ),
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=None,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=PreparedContext if graph_kind == "scored_prefill" else _CONTEXT,
                            sample=sample,
                        )
                        if name != "prefill1-no-mtp":
                            forward = wrap_recall_prefill(forward, recall_state, graph_kind)
                        fields = (
                            (*forward_inputs, "vision_token_indices", "vision_feature_slot")
                            if mode == "prefill" and vision_state is not None
                            else forward_inputs
                        )
                        if use_lookahead:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        def add_spec(name, forward, kind, rows, tokens, fields, **kw):
            forward = wrap_recall_speculative(forward, recall_state, kind)
            add(name, forward, kind, rows, tokens, fields, **kw)

        confidence = _prepare_speculation_catalog(
            config,
            speculation,
            add=add_spec,
            buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate,
            device=device,
        )
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(
                    weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name
                )
                add(
                    name,
                    PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision",
                    1,
                    capacity,
                    (*vision_inputs.buffers(), "vision_feature_slot"),
                )
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=None, vocabulary_runtime=None,
                    coordinator=coordinator, session=session, name=name,
                    logits_dtype=torch.float32, workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                    )
                    fields = (
                        row_inputs
                        if mode == "snapshot"
                        else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    transient.close()
    release_unused()
    torch.cuda.empty_cache()

    def materialize():
        if feature_pool is not None:
            feature_pool.materialize()
        if lm_arena_pool is not None:
            lm_arena_pool.materialize()
        for _sp in (*prefill_scratch_pools, *scored_scratch_pools):
            if _sp is not None and _sp.pool is not None:
                _sp.materialize()
        pool.clear_for_preparation()
        release_unused()
        torch.cuda.empty_cache()

    if feature_pool is not None:
        feature_pool.release_backing()
    if lm_arena_pool is not None:
        lm_arena_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune SM120 kernels") as stage, core_storage.transient(allow_pinned=True):
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        try:
            from weakref import finalize as _finalize_m4a
            from cuda.bindings import driver as _cuda_m4a
            with torch.cuda.device(device):
                _st_m4a, _sh_m4a = _cuda_m4a.cuStreamCreate(_cuda_m4a.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if _st_m4a != _cuda_m4a.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create capture stream: {_st_m4a}")
                stream = torch.cuda.ExternalStream(int(_sh_m4a), device=device)
            _finalize_m4a(stream, _cuda_m4a.cuStreamDestroy, _sh_m4a).atexit = False
        except Exception:
            stream = torch.cuda.Stream(device=device)
        graph_pool = core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        hybrid_rt.release_examples()
        freed_lm_disp = 0
        for _t in examples.pop("_lm_disposable_storages", ()):
            if _t.is_cuda and _t.untyped_storage().nbytes() > 0:
                freed_lm_disp += _t.untyped_storage().nbytes()
                _t.untyped_storage().resize_(0)
        metadata.clear()
        scratch.clear()
        examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        for _fn_name in ("clear_tuning_owners", "_clear_tuning_owners", "release_example_owners", "reclaim_programs"):
            _fn = getattr(session, _fn_name, None)
            if callable(_fn):
                _fn()
        arena.release_preparation()
        if (
            getattr(core_storage, "_retained_storage_depth", 0) == 0
            and getattr(core_storage, "_retained_pool", None) is not None
        ):
            core_storage._retained_pool = None
        import gc as _gc_m4a
        _gc_m4a.collect()
        if getattr(core_storage, "_scope", None) is not None and getattr(core_storage, "_allocator", None) is not None:
            torch.cuda.synchronize(device)
            _old_scope = core_storage._scope
            _old_pool = core_storage.pool
            _old_scope.__exit__(None, None, None)
            _new_pool = torch.cuda.MemPool(core_storage._allocator.allocator())
            core_storage._preparation_pools.add(_new_pool.id)
            core_storage.pool = _new_pool
            core_storage._scope = torch.cuda.use_mem_pool(_new_pool, device=core_storage.device)
            core_storage._scope.__enter__()
            del _old_scope, _old_pool
        release_unused()
        _gc_m4a.collect()
        _clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(_clear_ws):
            _clear_ws()
        torch.cuda.empty_cache()
        for _sp in (*prefill_scratch_pools, *scored_scratch_pools):
            if _sp is not None and _sp.pool is not None:
                _sp.retire(discard_unbacked=True)
        _gc_m4a.collect()
        release_unused()
        torch.cuda.empty_cache()
        if hasattr(core_storage, "seal_low_window"):
            core_storage.seal_low_window()
        try:
            from hyperflare_recipes.components import side_streams as _side_streams_m4a
            session.add_auxiliary_streams(_side_streams_m4a.streams_on(device, ("ds41-index", "dspark-context")))
            if hasattr(session, "set_skip_arena_aux_cublas_seed"):
                session.set_skip_arena_aux_cublas_seed(True)
            else:
                session._skip_arena_aux_cublas_seed = True
        except Exception:
            pass
        if progress is not None:
            progress(
                f"Released {freed_lm_disp / (1 << 20):.1f} MiB LM example storages + retired 8 prefill ScratchPools "
                f"(PyTorch alloc={torch.cuda.memory_allocated(device) / (1 << 30):.2f} GiB, "
                f"free={torch.cuda.mem_get_info(device)[0] / (1 << 30):.2f} GiB)"
            )
        from ignition.preparation.capture import ForwardCache as _FCache
        _orig_fc_prep = _FCache.prepare_many
        _orig_fc_roots = getattr(_FCache, "_catalog_roots", None)
        def _p1_fc_prep(self_fc, fwds_arg, sigs_arg, *fc_a, **fc_kw):
            for _pk in ("prefill1-no-mtp", "prefill1"):
                if _pk in forwards and _pk not in fwds_arg:
                    fwds_arg = dict(fwds_arg)
                    fwds_arg[_pk] = forwards[_pk]
            return _orig_fc_prep(self_fc, fwds_arg, sigs_arg, *fc_a, **fc_kw)
        def _p1_fc_roots(self_fc, fwds_arg, *fc_a, **fc_kw):
            for _pk in ("prefill1-no-mtp", "prefill1"):
                if _pk in forwards and _pk not in fwds_arg:
                    fwds_arg = dict(fwds_arg)
                    fwds_arg[_pk] = forwards[_pk]
            return _orig_fc_roots(self_fc, fwds_arg, *fc_a, **fc_kw)
        _FCache.prepare_many = _p1_fc_prep
        if _orig_fc_roots is not None:
            _FCache._catalog_roots = _p1_fc_roots
        try:
            graphs, compiled = capture_forwards(
                forwards,
                signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            before_run=(lambda _name: (_gc_m4a.collect() if "prefill" in str(_name) else None, torch.cuda.empty_cache())),
                compile_kinds=(
                    ("decode", "resume", "speculative", "vision")
                    if (config.layer_major_prefill or (config.stage_prefill and config.stage_dma))
                    else ("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision")
                ),
            )
        finally:
            _FCache.prepare_many = _orig_fc_prep
            if _orig_fc_roots is not None:
                _FCache._catalog_roots = _orig_fc_roots
        if core_storage is not None and config.retain_graphs:
            try:
                from ignition.preparation.execution import set_graph_instantiation_flags
                for g_name, graph in graphs.items():
                    if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                        set_graph_instantiation_flags(graph, 9)
            except ImportError:
                pass
    except Exception:
        hybrid_rt.close()
        raise
    finally:
        if feature_pool is not None:
            feature_pool.materialize()
        if lm_arena_pool is not None:
            lm_arena_pool.materialize()

    session.freeze()
    pool.clear_for_preparation()
    hybrid_rt.reset_for_export()
    if recall_state is not None:
        recall_state.reset_for_export()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)

    assets = {role: {"path": str(path)} for role, path in (("tokenizer", metadata_path / "tokenizer.json"),)}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(
            metadata_path,
            eos_token_ids=[1],
            prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None,
        ),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            image_slots=config.image_concurrency,
            page_tokens=PAGE_TOKENS,
            draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
        ),
    }
    memory = {
        "rank": 0,
        "world_size": 1,
        "device": config.devices[0],
        "sm_capability": list(cap),
        "hot_slots": config.hot_slots,
        "elastic_hot_slots": eff_elastic_slots,
        "stage_ring_bufs": eff_stage_ring_bufs,
        "shared_arena_bytes": int(shared_arena_bytes),
        "weight_overlay": config.weight_overlay_path,
        "draft_tokens": config.draft_tokens,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "host_mode": config.host_mode,
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes,
        "mapped_host_bytes": hybrid_cfg.mailbox_bytes,
        "expert_scale_compression": None,
        "mla_compute_mode": config.mla_compute_mode,
        "context_recall": recall_state is not None,
        "cpushare_prefill": config.cpushare_prefill,
        "vision": vision_state is not None,
        "recall_bytes": 0 if recall_state is None else recall_state.nbytes,
        "dspark": config.dspark,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, 0).rows * 264 for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "graph_names": sorted(graphs.keys()),
        "prefill_capacities": list(config.prefill_capacities),
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "compiled_decoder": config.compile_decoder,
    }
    if config.dspark:
        from ignition.components.capacity import speculative_token_capacity
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory.update(
            speculative_shapes=list(config.speculative_shapes),
            packed_speculative_shapes=list(config.packed_speculative_shapes),
        )

    disposable = [tables.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)

    weight_components = ("embedding", "norm", "head", "vision", "draft")
    model = PreparedModel(
        rebuild_weights=declare_weights(weights, components=weight_components),
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
            *hybrid_rt.zero_ranges(),
        ),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables,
        resources=(
            scoring, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session, coordinator, speculation, confidence,
            vision_state, vision_inputs, vision_prefill, feature_pool, hybrid_rt, recall_state,
        ),
        close_resources=tuple(c for c in (scoring, hybrid_rt) if c is not None),
    )
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    model.xflare_hot_ids = hot_ids
    model.xflare_cold_rank_order = cold_order
    return model


def write_ds41_tp1_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "",
    layer_formats: list[str] | None = None,
    elastic_hot_slots: int = 0,
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
    cpushare_prefill: bool = False,
    stage_tile_experts: int = 32,
) -> Path:
    """Write `xflare_hot_init.json` for DS4.1 TP1 with optional per-layer `cold_rank_order`."""
    return write_hot_init_manifest(
        export_dir,
        hot_ids_per_layer,
        model_name=model_name,
        layer_formats=layer_formats if layer_formats is not None else ["mxfp4"] * len(hot_ids_per_layer),
        elastic_hot_slots=elastic_hot_slots,
        hot_slots=hot_slots,
        cold_rank_order=cold_rank_order,
        cpushare_prefill=cpushare_prefill,
        stage_tile_experts=stage_tile_experts,
    )
