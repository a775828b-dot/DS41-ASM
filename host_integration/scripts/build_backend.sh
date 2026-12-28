#!/usr/bin/env bash
# End-to-end native builder for DS41-ASM:
#   1. Builds libds41_asm.so + standalone {k2,k3,k6}.sm_120a.cubin (CMake)
#   2. Stages clean Helios from $HYPERFLARE_INFERENCE_DIR and applies patches/helios-ds41-asm.patch
#   3. Builds libds41_rt_backend.so, xflare-serve, xflare_pack, and ds41-asm-server (Cargo Release)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HI_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${HI_ROOT}/.." && pwd)"
JOBS="${JOBS:-16}"

if [ -f "${DS41_UPSTREAM_ENV:-${REPO_ROOT}/.upstream_env}/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${DS41_UPSTREAM_ENV:-${REPO_ROOT}/.upstream_env}/env.sh"
fi

UPSTREAM_HI="${HYPERFLARE_INFERENCE_DIR:-${REPO_ROOT}/.upstream_env/src/hyperflare-inference}"
if [ ! -d "${UPSTREAM_HI}/helios" ] || [ ! -d "${UPSTREAM_HI}/eos" ] || [ ! -d "${UPSTREAM_HI}/selene" ]; then
  echo "[build_backend] ERROR: HYPERFLARE_INFERENCE_DIR (${UPSTREAM_HI}) missing helios/eos/selene." >&2
  echo "  Run: bash host_integration/scripts/setup_upstream_env.sh" >&2
  echo "  Or set: HYPERFLARE_INFERENCE_DIR=/path/to/hyperflare-inference" >&2
  exit 1
fi

echo "=== [1/4] Building libds41_asm.so + standalone SM120a .cubin targets ==="
CMAKE_ARGS=(-S "$REPO_ROOT" -B "$REPO_ROOT/build" -DCMAKE_BUILD_TYPE=Release)
if command -v nvcc >/dev/null 2>&1; then
  CMAKE_ARGS+=("-DCMAKE_CUDA_COMPILER=$(command -v nvcc)")
fi
cmake "${CMAKE_ARGS[@]}"
cmake --build "$REPO_ROOT/build" -j "$JOBS"

export DS41_ASM_BUILD_DIR="$REPO_ROOT/build"

echo "=== [2/4] Staging patched Helios runtime tree -> ${HI_ROOT}/helios ==="
rm -rf "${HI_ROOT}/helios"
mkdir -p "${HI_ROOT}/helios"
cp -a "${UPSTREAM_HI}/helios/." "${HI_ROOT}/helios/"
rm -rf "${HI_ROOT}/helios/target"

git -C "${HI_ROOT}" apply --whitespace=nowarn "${HI_ROOT}/patches/helios-ds41-asm.patch"

python3 - "${HI_ROOT}/helios/Cargo.toml" "${UPSTREAM_HI}" <<'PY'
import sys
from pathlib import Path

cargo_toml = Path(sys.argv[1])
up = Path(sys.argv[2]).resolve().as_posix()
txt = cargo_toml.read_text(encoding="utf-8")
txt = txt.replace('path = "../eos"', f'path = "{up}/eos"')
txt = txt.replace('path = "../selene"', f'path = "{up}/selene"')
txt = txt.replace('path = "../selene-manager"', f'path = "{up}/selene-manager"')
cargo_toml.write_text(txt, encoding="utf-8")
PY

echo "=== [3/4] Building libds41_rt_backend.so, xflare_pack, and xflare-serve ==="
export CARGO_TARGET_DIR="${HI_ROOT}/target"
cargo build --release --manifest-path "${HI_ROOT}/crates/ds41-rt-backend/Cargo.toml" -j "$JOBS"
cargo build --release --manifest-path "${HI_ROOT}/crates/xflare-cpu/Cargo.toml" --bin xflare_pack -j "$JOBS"
cargo build --release --manifest-path "${HI_ROOT}/crates/xflare-runtime/Cargo.toml" -j "$JOBS"

echo "=== [4/4] Building pure-Rust AOT gateway ds41-asm-server ==="
CARGO_TARGET_DIR="${REPO_ROOT}/rust_gateway/target"   cargo build --release --manifest-path "${REPO_ROOT}/rust_gateway/Cargo.toml" -j "$JOBS"

echo "[build_backend] ALL DONE:"
echo "  libds41_asm.so        : ${REPO_ROOT}/build/libds41_asm.so"
echo "  SM120a cubins         : ${REPO_ROOT}/build/{k2,k3,k6}_*.sm_120a.cubin"
echo "  libds41_rt_backend.so : ${HI_ROOT}/target/release/libds41_rt_backend.so"
echo "  xflare_pack           : ${HI_ROOT}/target/release/xflare_pack"
echo "  xflare-serve          : ${HI_ROOT}/target/release/xflare-serve"
echo "  ds41-asm-server       : ${REPO_ROOT}/rust_gateway/target/release/ds41-asm-server"
