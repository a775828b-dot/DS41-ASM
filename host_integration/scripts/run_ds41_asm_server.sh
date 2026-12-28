#!/usr/bin/env bash
# Production launcher for DS41-ASM (`ds41-asm-server`, pure-Rust AOT O(ΔN) gateway under `env -i PATH=""`).
# Lifecycle:
#   1. Optional zero-copy Optane/NVMe Engram bind-mount (if DS41_ENGRAM_SHARD0 & DS41_ENGRAM_SHARD1 are set)
#   2. Drop stale clean page cache on core/pool files via POSIX_FADV_DONTNEED to keep SwapDelta == 0 B
#   3. Apply OS Scheme B governor & pm_qos tuning (and auto-restore on EXIT/INT/TERM)
#   4. Launch ds41-asm-server under clean `env -i PATH=""` with calibrated M4b/M5 hot-swap & Tri-Draft settings
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HI_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${HI_ROOT}/.." && pwd)"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DS41_SERVER_BIN="${DS41_SERVER_BIN:-${REPO_ROOT}/rust_gateway/target/release/ds41-asm-server}"
DS41_ASM_LIB_DIR="${DS41_ASM_LIB_DIR:-${REPO_ROOT}/build}"
DS41_BACKEND_LIB="${DS41_BACKEND_LIB:-${HI_ROOT}/target/release/libds41_rt_backend.so}"
DS41_MODEL_DIR="${DS41_MODEL_DIR:?Set DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash}"
DS41_CORE="${DS41_CORE:-${REPO_ROOT}/cores/m5_vl_core}"
DS41_POOL="${DS41_POOL:?Set DS41_POOL=/path/to/DeepSeek-V4.1-Flash-s2b/manifest.json}"
DS41_SEED_PROFILE="${DS41_SEED_PROFILE:-${HI_ROOT}/profiles/ds41-1214-40l-hot-seed.json}"
DS41_SERVED_MODEL="${DS41_SERVED_MODEL:-DeepSeek-V4.1-Flash}"
DS41_MODEL_ALIASES="${DS41_MODEL_ALIASES:-DeepSeek-V4.1-Flash-1214,DeepSeek-V4.1-Flash-1017}"
DS41_HOT_SLOTS="${DS41_HOT_SLOTS:-61}"
DS41_LANES_PER_NODE="${DS41_LANES_PER_NODE:-14}"
DS41_PRESTASH_K="${DS41_PRESTASH_K:-2}"
DS41_DYN_SWAPS="${DS41_DYN_SWAPS:-3}"
DS41_HOST_KV_GIB="${DS41_HOST_KV_GIB:-16}"
DS41_ENGRAM_CACHE_GIB="${DS41_ENGRAM_CACHE_GIB:-16}"
DS41_ENGRAM_WORKERS="${DS41_ENGRAM_WORKERS:-4}"
DS41_ENABLE_VISION="${DS41_ENABLE_VISION:-1}"
DS41_TRIDRAFT="${DS41_TRIDRAFT:-1}"
DS41_REST_REPO="${DS41_REST_REPO:-}"
DS41_ENGRAM_PIN_BASE="${DS41_ENGRAM_PIN_BASE:-70,71,78,79,86,87,94,95}"
DS41_PUBLISHER_KEY_FILE="${DS41_PUBLISHER_KEY_FILE:-${HOME}/.config/flare/development-publisher.json}"
OS_SCHEME_B_SCRIPT="${DS41_OS_SCHEME_B_SCRIPT:-${SCRIPT_DIR}/os_scheme_b.sh}"

if [[ -n "${DS41_ENGRAM_SHARD0:-}" && -n "${DS41_ENGRAM_SHARD1:-}" ]]; then
  bash "${SCRIPT_DIR}/bind_engram_optane.sh" --ensure-hf     "$DS41_CORE" "$DS41_ENGRAM_SHARD0" "$DS41_ENGRAM_SHARD1" || true
fi

ulimit -c 0 || true
ulimit -n 65536 || true

if command -v python3 >/dev/null 2>&1; then
  python3 - "$DS41_CORE" "$(dirname "$DS41_POOL")" <<'PY' >/dev/null 2>&1 || true
import ctypes, os, sys
from pathlib import Path
libc = ctypes.CDLL("libc.so.6")
fadv = libc.posix_fadvise
fadv.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
for root in sys.argv[1:]:
    p = Path(root)
    if not p.exists():
        continue
    for f in p.rglob("*"):
        if f.is_file() and f.stat().st_size >= 1048576:
            try:
                fd = os.open(str(f), os.O_RDONLY)
                fadv(fd, 0, 0, 4)
                os.close(fd)
            except OSError:
                pass
PY
fi

CHILD_PID=""
RESTORED=0
cleanup() {
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [[ "$RESTORED" -eq 0 ]]; then
    RESTORED=1
    if [[ -x "$OS_SCHEME_B_SCRIPT" ]]; then
      sudo -n bash "$OS_SCHEME_B_SCRIPT" restore || true
    fi
  fi
}
trap cleanup EXIT INT TERM

if [[ -x "$OS_SCHEME_B_SCRIPT" ]]; then
  sudo -n bash "$OS_SCHEME_B_SCRIPT" apply || true
fi

ARGS=(
  "--host" "$HOST"
  "--port" "$PORT"
  "--model-dir" "$DS41_MODEL_DIR"
  "--core" "$DS41_CORE"
  "--pool" "$DS41_POOL"
  "--seed-profile" "$DS41_SEED_PROFILE"
  "--backend-lib" "$DS41_BACKEND_LIB"
  "--served-model-name" "$DS41_SERVED_MODEL"
  "--model-aliases" "$DS41_MODEL_ALIASES"
  "--hot-slots" "$DS41_HOT_SLOTS"
  "--lanes-per-node" "$DS41_LANES_PER_NODE"
  "--prestash-k" "$DS41_PRESTASH_K"
  "--dyn-swaps" "$DS41_DYN_SWAPS"
  "--engram-cache-gib" "$DS41_ENGRAM_CACHE_GIB"
  "--engram-workers" "$DS41_ENGRAM_WORKERS"
  "--host-kv-gib" "$DS41_HOST_KV_GIB"
)
if [[ "$DS41_ENABLE_VISION" == "1" ]]; then
  ARGS+=("--enable-vision")
fi

TRIDRAFT_MODE="full_tridraft"
SAM_EN="1"
if [[ "$DS41_TRIDRAFT" == "0" ]]; then
  TRIDRAFT_MODE="dspark_only"
  SAM_EN="0"
fi

CUDA_LIB_DIR="${CUDA_HOME:-/usr/local/cuda}/lib64"
if [[ ! -d "$CUDA_LIB_DIR" && -d "${CUDA_HOME:-/usr/local/cuda}/lib" ]]; then
  CUDA_LIB_DIR="${CUDA_HOME:-/usr/local/cuda}/lib"
fi

echo "[run_ds41_asm_server] Launching ds41-asm-server on ${HOST}:${PORT} (core=${DS41_CORE}, S=${DS41_HOT_SLOTS}, vision=${DS41_ENABLE_VISION}, tridraft=${TRIDRAFT_MODE})"
env -i   PATH=""   LD_LIBRARY_PATH="${DS41_ASM_LIB_DIR}:$(dirname "$DS41_BACKEND_LIB"):${CUDA_LIB_DIR}:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"   CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   DS41_ASM_BUILD_DIR="${DS41_ASM_LIB_DIR}"   DS41_PUBLISHER_KEY_FILE="${DS41_PUBLISHER_KEY_FILE}"   XFLARE_SAM_ENABLE="${SAM_EN}"   DS41_TRIDRAFT_MODE="${TRIDRAFT_MODE}"   DS41_M4B_TRIDRAFT="${DS41_TRIDRAFT}"   DS41_REST_REPO_DIR="${DS41_REST_REPO}"   XFLARE_EAGER_CPUSHARE="1"   XFLARE_PRIOR_MODEL="v2"   XFLARE_ENGRAM_PIN_BASE="${DS41_ENGRAM_PIN_BASE}"   XFLARE_PRESTASH_TOPK="${DS41_PRESTASH_K}"   XFLARE_SWAP_DOORKEEPER="0"   XFLARE_SWAP_GPU_GUARD_US="0"   XFLARE_SWAP_BUDGET_US="1500"   XFLARE_SWAP_BURST_BUDGET_US="1550"   XFLARE_SWAP_BURST_MAX="10"   XFLARE_SWAP_BURST_RESET_LFU="0"   "$DS41_SERVER_BIN" "${ARGS[@]}" &
CHILD_PID=$!
wait "$CHILD_PID"
RC=$?
cleanup
exit "$RC"
