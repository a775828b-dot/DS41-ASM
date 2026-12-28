#!/usr/bin/env bash
# Export the full 51-graph multimodal DS41-ASM Unified Core (`m5_vl_core`):
#   - S=61 resident hot slots/layer + resident 32L ViT (vision576..9216)
#   - K2 SM120a native FP4 indexer + K3 fused invrope/woa/wob/mHC pre-gate + 60 MiB L2 prefetch
#   - 43L deterministic W4A16TopKSumKernel + Op-2A / 128-CTA Op-2B / Op-2C + 1-CTA decode_validate_1row
#   - K6 81.01 MiB Full-1M GPU SAM + Session N-gram soft prior + T8 dynamic width gate
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HI_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${HI_ROOT}/.." && pwd)"

if [ -f "${DS41_UPSTREAM_ENV:-${REPO_ROOT}/.upstream_env}/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${DS41_UPSTREAM_ENV:-${REPO_ROOT}/.upstream_env}/env.sh"
fi

MODEL_DIR="${DS41_MODEL_DIR:?Set DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash}"
EXPORT_DIR="${DS41_EXPORT_DIR:-${REPO_ROOT}/cores/m5_vl_core}"
ATOM_DIR="${DS41_ATOM_DIR:-${REPO_ROOT}/cores/m5_vl_atoms}"
CACHE_DIR="${DS41_CORE_CACHE_DIR:-${REPO_ROOT}/cores/core_cache}"
STAGING_DIR="${DS41_STAGING_DIR:-/dev/shm/ds41-asm-staging-m5-vl}"
REPORT_OUT="${DS41_REPORT_OUT:-${REPO_ROOT}/cores/m5_vl_core_report.json}"
HOT_PROFILE="${DS41_HOT_PROFILE:-${HI_ROOT}/profiles/ds41-1214-40l-hot-seed.json}"
HOT_SLOTS="${DS41_HOT_SLOTS:-61}"
SERVED_NAME="${DS41_SERVED_MODEL:-DeepSeek-V4.1-Flash}"

ulimit -n 65536 || true
unset PYTORCH_CUDA_ALLOC_CONF || true

export DS41_ASM_ROOT="${REPO_ROOT}"
export DS41_ASM_BUILD_DIR="${REPO_ROOT}/build"
export CARGO_TARGET_DIR="${HI_ROOT}/target"
export PYTHONPATH="${HI_ROOT}/python:${PYTHONPATH:-}"
export XFLARE_ENV_ROOT="${REPO_ROOT}"
export XFLARE_EXT_BUILD_DIR="${HI_ROOT}/ext_build"
export LD_LIBRARY_PATH="${REPO_ROOT}/build:${LD_LIBRARY_PATH:-}"

export DS41_ENC_HOT_SLOTS="${HOT_SLOTS}"
export DS41_DEC_HOT_SLOTS="${HOT_SLOTS}"
export DS41_STAGE_MIN_TOKENS=16384
export DS41_EXACT_PYRAMID_TAIL=1
export DS41_ASM_K2_INDEXER=1
export DS41_ASM_MHC_PREGATE=1
export DS41_ASM_FUSED_ROUTER=1
export DS41_ASM_FUSED_SHARED=1
export DS41_ASM_SHARED_PREROUTER=0
export DS41_ASM_SHARED_SIDE_STREAM=auto
export DS41_ASM_L2_PREFETCH=1
export DS41_ASM_WOB_SIDE_PREFETCH=0
export DS41_ASM_PREGATE_SIDE_STREAM=1

export DS41_DET_SPEC_AND_SMALL_PREFILL=1
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
export B12X_DENSE_SPLITK_TURBO=0
export DS41_ASM_DSPARK_TINY_DECODE=0
export DS41_ASM_DSPARK_TINY_DECODE_MAX_M=10
export DS41_ASM_MAIN_TINY_DECODE_MAX_M=0

export DS41_ASM_M4A_OP2_FUSION=1
export DS41_ASM_M4A_OP2A_FUSION=1
export DS41_ASM_M4A_OP2B_FUSION=1
export DS41_ASM_M4A_OP2C_FUSION=1
export DS41_ASM_FUSE_DECODE_PROLOGUE=1
export DS41_ASM_ZERO_COPY_BF16_MARKOV=1
export DS41_ASM_FUSED_DRAFT_ROUTER=1

export DS41_M4B_TRIDRAFT=1
export DS41_M4B_SESSION_NGRAM=1
export DS41_M4B_NGRAM_PRIOR_SCALE=0.45

export DS41_ALLOW_NO_MTP=1
export DS41_SPLIT_PROFILE=5tile_40l
export DS41_SPEC_PREFILL1=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

rm -rf "$STAGING_DIR" "$EXPORT_DIR"
mkdir -p "$STAGING_DIR" "$ATOM_DIR" "$CACHE_DIR" "$(dirname "$REPORT_OUT")"
trap 'rm -rf "$STAGING_DIR"' EXIT

EXTRA_ARGS=()
if [ -n "${DS41_WEIGHT_OVERLAY:-}" ]; then
  EXTRA_ARGS+=(--weight-overlay "$DS41_WEIGHT_OVERLAY")
fi

echo "[export_m5_vl_core] Exporting 51-graph 32L-ViT unified core -> ${EXPORT_DIR} (S=${HOT_SLOTS}) at $(date -Is)"
python3 "${HI_ROOT}/tools/t06a_sm120_tp1_spike.py"   --mode full   --autotune-effort default   --model "$MODEL_DIR"   "${EXTRA_ARGS[@]}"   --hot-profile "$HOT_PROFILE"   --hot-slots "$HOT_SLOTS"   --elastic-hot-slots 0   --host-mode mailbox   --context 1048576   --prefill-chunk 65536   --kv-pages 16   --max-active 1   --vision   --image-concurrency 1   --dspark   --draft-tokens 9   --context-recall   --draft-head-quant nvfp4   --markov-head-quant nvfp4   --mla-compute-mode bf16   --stage-prefill   --stage-tile-experts 32   --stage-ring-bufs 4   --max-moe-chunk 8192   --layer-major-prefill   --lm-sub-chunk 2048   --dynamic-hot-swap   --snapshot-budget-mib 4   --reserve-mib 160   --no-core-cache   --lcm-atom-dir "$ATOM_DIR"   --staging-dir "$STAGING_DIR"   --core-cache-dir "$CACHE_DIR"   --export-dir "$EXPORT_DIR"   --report-out "$REPORT_OUT"   --served-name "$SERVED_NAME"
echo "[export_m5_vl_core] DONE -> ${EXPORT_DIR} at $(date -Is)"
