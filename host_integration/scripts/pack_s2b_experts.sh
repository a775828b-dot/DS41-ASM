#!/usr/bin/env bash
# Pack DeepSeek-V4.1-Flash MoE routed experts into 0-ULP lossless XFW2-s2b format (mxfp4_s2b).
# Supports either:
#   1. Packing directly from HuggingFace safetensors checkpoint:
#      DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_OUT_DIRS=/mnt/nvme0/s2b,/mnt/nvme1/s2b bash pack_s2b_experts.sh
#   2. Converting an existing XFW1/XFW2 pool into XFW2-s2b:
#      DS41_FROM_XFW_POOL=/path/to/xfw_pool/manifest.json DS41_OUT_DIRS=/mnt/nvme0/s2b bash pack_s2b_experts.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HI_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${HI_ROOT}/.." && pwd)"

PACK_BIN="${DS41_PACK_BIN:-${HI_ROOT}/target/release/xflare_pack}"
if [ ! -x "$PACK_BIN" ]; then
  echo "[pack_s2b_experts] ERROR: $PACK_BIN not found; run build_backend.sh first." >&2
  exit 1
fi

OUT_DIRS="${DS41_OUT_DIRS:-${REPO_ROOT}/pools/DeepSeek-V4.1-Flash-s2b}"
NUM_NODES="${DS41_NUM_NODES:-8}"
WORKERS="${DS41_PACK_WORKERS:-32}"
export LD_LIBRARY_PATH="${REPO_ROOT}/build:${LD_LIBRARY_PATH:-}"

if [ -n "${DS41_FROM_XFW_POOL:-}" ]; then
  echo "[pack_s2b_experts] Converting existing XFW pool ${DS41_FROM_XFW_POOL} -> XFW2-s2b (${OUT_DIRS})"
  exec "$PACK_BIN"     --from-xfw-pool "$DS41_FROM_XFW_POOL"     --scale-2b     --out-dirs "$OUT_DIRS"
fi

MODEL_DIR="${DS41_MODEL_DIR:?Set DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash (or DS41_FROM_XFW_POOL=...)}"
echo "[pack_s2b_experts] Packing ${MODEL_DIR} -> 0-ULP XFW2-s2b (${OUT_DIRS}, num_nodes=${NUM_NODES})"
exec "$PACK_BIN"   --model-dir "$MODEL_DIR"   --out-dirs "$OUT_DIRS"   --scale-2b   --num-nodes "$NUM_NODES"   --workers "$WORKERS"
