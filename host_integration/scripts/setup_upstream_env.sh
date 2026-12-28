#!/usr/bin/env bash
# Set up pinned upstream build/export dependencies for DS41-ASM host graph capture:
#   - NVIDIA/hyperflare-inference @ e6ec8ebc0601c218cd01148a430903c5cbec4835
#   - local-inference-lab/hyperflare-recipes @ 62f71150dd919afb8bdc3291df4fd0da568c26d7
#   - Python 3.12 + CUDA 13 (sm_120a nvcc) + Ignition + FlashInfer/b12x
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${DS41_UPSTREAM_ENV:-${REPO_ROOT}/.upstream_env}"
HI_SHA="${HI_SHA:-e6ec8ebc0601c218cd01148a430903c5cbec4835}"
HR_SHA="${HR_SHA:-62f71150dd919afb8bdc3291df4fd0da568c26d7}"

mkdir -p "$BASE"/{bin,src,uv-cache,tmp}
export UV_CACHE_DIR="$BASE/uv-cache"
export TMPDIR="$BASE/tmp"
export PATH="$BASE/bin:$HOME/.cargo/bin:$PATH"

echo "=== [1/5] Check protoc & Rust toolchain ==="
if ! command -v protoc >/dev/null 2>&1; then
  echo "protoc not found; attempting apt-get install protobuf-compiler..."
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq protobuf-compiler
fi
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
  source "$HOME/.cargo/env"
fi

echo "=== [2/5] Ensure uv ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh
fi

echo "=== [3/5] Clone & checkout pinned upstream repositories ==="
if [ ! -d "$BASE/src/hyperflare-inference/.git" ]; then
  git clone https://github.com/NVIDIA/hyperflare-inference.git "$BASE/src/hyperflare-inference"
fi
git -C "$BASE/src/hyperflare-inference" fetch --all --tags || true
git -C "$BASE/src/hyperflare-inference" checkout "$HI_SHA"

if [ ! -d "$BASE/src/hyperflare-recipes/.git" ]; then
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$BASE/src/hyperflare-recipes"
fi
git -C "$BASE/src/hyperflare-recipes" fetch --all --tags || true
git -C "$BASE/src/hyperflare-recipes" checkout "$HR_SHA"

echo "=== [4/5] Create isolated Python 3.12 + CUDA 13 + Ignition + b12x venv ==="
pushd "$BASE/src/hyperflare-recipes" >/dev/null
UV_PROJECT_ENVIRONMENT="$BASE/venv" uv sync --python 3.12 --frozen || UV_PROJECT_ENVIRONMENT="$BASE/venv" uv sync --python 3.12
UV_PROJECT_ENVIRONMENT="$BASE/venv" uv pip install --python "$BASE/venv/bin/python" --no-deps -e "$BASE/src/hyperflare-inference"
UV_PROJECT_ENVIRONMENT="$BASE/venv" uv pip install --python "$BASE/venv/bin/python" nvidia-cuda-nvcc-cu13 nvidia-cuda-runtime-cu13
popd >/dev/null

CU13_DIR=$("$BASE/venv/bin/python" -c "import os, nvidia.cu13; print(os.path.dirname(nvidia.cu13.__file__))" 2>/dev/null || find "$BASE/venv/lib" -maxdepth 4 -type d -name 'cu13' | head -n 1)
CUTLASS_LIB=$(find "$BASE/venv/lib" -maxdepth 5 -type d -path '*/nvidia_cutlass_dsl/cu13/lib' 2>/dev/null | head -n 1 || true)
NVCC_BIN=$(find "$BASE/venv/lib" -name nvcc -type f 2>/dev/null | head -n 1)

cat > "$BASE/env.sh" <<EOF
export DS41_UPSTREAM_ENV="$BASE"
export HYPERFLARE_INFERENCE_DIR="$BASE/src/hyperflare-inference"
export HYPERFLARE_RECIPES_DIR="$BASE/src/hyperflare-recipes"
export CUDA_HOME="$CU13_DIR"
export LD_LIBRARY_PATH="$CU13_DIR/lib${CUTLASS_LIB:+:$CUTLASS_LIB}:\${LD_LIBRARY_PATH:-}"
export PATH="$BASE/venv/bin:$(dirname "$NVCC_BIN"):$BASE/bin:\$HOME/.cargo/bin:\$PATH"
export HI_SHA="$HI_SHA"
export HR_SHA="$HR_SHA"
EOF

echo "=== [5/5] Smoke check nvcc sm_120a & Python imports ==="
source "$BASE/env.sh"
nvcc --version
python3 -c "import torch, flashinfer, ignition, hyperflare_recipes; print('OK:', torch.__version__, 'CUDA:', torch.version.cuda)"
echo "[setup_upstream_env] Environment ready. Activate with: source $BASE/env.sh"
