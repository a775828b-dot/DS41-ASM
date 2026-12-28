#!/usr/bin/env bash
# Zero-copy read-only Linux file bind-mount helper for DeepSeek-V4.1-Flash L1/L14 Engram shards.
# Presents regular-file inodes (`O_NOFOLLOW`-safe, passes SHA-256 verification) backed directly by
# dedicated low-latency NVMe / Optane drives without duplicating ~183 GiB on the export disk.
#
# Usage:
#   bash bind_engram_optane.sh --ensure-hf <CORE_DIR> <HF_SHARD_00047> <HF_SHARD_00048>
set -euo pipefail

bind_one_hf_file() {
  local src="$1"
  local target="$2"
  if findmnt -rn --target "${target}" --output TARGET 2>/dev/null | grep -Fxq "${target}"; then
    return 0
  fi
  if [[ ! -f "${src}" ]]; then
    echo "[bind_engram_optane] FATAL: backing HF shard missing: ${src}" >&2
    exit 1
  fi
  local sz_s
  sz_s="$(stat -c %s "${src}")"
  if (( sz_s < 1073741824 )); then
    echo "[bind_engram_optane] FATAL: HF shard unexpectedly small (${sz_s} B): ${src}" >&2
    exit 1
  fi
  if [[ -f "${target}" ]]; then
    local sz_t
    sz_t="$(stat -c %s "${target}")"
    if [[ "${sz_t}" != "0" ]]; then
      if (( sz_s < sz_t )); then
        echo "[bind_engram_optane] FATAL: HF shard (${sz_s} B) smaller than target (${sz_t} B)" >&2
        exit 1
      fi
      rm -f "${target}"
    fi
  fi
  if [[ ! -e "${target}" ]]; then
    install -m 0444 /dev/null "${target}"
  fi
  sudo -n mount --bind "${src}" "${target}"
  sudo -n mount -o remount,bind,ro "${target}"
  echo "[bind_engram_optane] Bound (ro, zero-copy HF) ${target} -> ${src}"
}

case "${1:-}" in
  --bind-hf|--ensure-hf)
    CORE_DIR="${2:?core_dir required}"
    SHARD0="${3:?shard0 (model-00047-of-00048.safetensors) required}"
    SHARD1="${4:?shard1 (model-00048-of-00048.safetensors) required}"
    if [[ ! -d "${CORE_DIR}/weights" ]]; then
      echo "[bind_engram_optane] FATAL: invalid core dir ${CORE_DIR}" >&2
      exit 1
    fi
    bind_one_hf_file "${SHARD0}" "${CORE_DIR}/weights/engram-0-weights.safetensors"
    bind_one_hf_file "${SHARD1}" "${CORE_DIR}/weights/engram-1-weights.safetensors"
    ;;
  *)
    echo "Usage: $0 --ensure-hf <CORE_DIR> <HF_SHARD_00047> <HF_SHARD_00048>" >&2
    exit 2
    ;;
esac
