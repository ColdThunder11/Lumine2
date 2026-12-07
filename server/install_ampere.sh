#!/usr/bin/env bash
# Ampere SM80/SM86 (e.g. RTX 3080 Ti / 3090) WSL2 / Linux setup for Lumine 2 SASH Server.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
mkdir -p "$CACHE_DIR"

export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
export UV_MANAGED_PYTHON=1
export UV_CACHE_DIR="$CACHE_DIR/uv-cache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TMPDIR="$CACHE_DIR/tmp"
mkdir -p "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

CUDA_ROOT="${CUDA_HOME:-/usr/local/cuda-13.3}"
if [[ ! -x "$CUDA_ROOT/bin/nvcc" ]]; then
    for cand in /usr/local/cuda-13.3 /usr/local/cuda-13.0 /usr/local/cuda; do
        if [[ -x "$cand/bin/nvcc" ]]; then CUDA_ROOT="$cand"; break; fi
    done
fi
[[ -x "$CUDA_ROOT/bin/nvcc" ]] || { echo "Install CUDA Toolkit 13.3 (recommended on Ubuntu 26.04/glibc 2.43) or 13.0 first." >&2; exit 1; }
export CUDA_HOME="$CUDA_ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if command -v g++-14 >/dev/null 2>&1; then
    export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-86}"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAX_JOBS="${MAX_JOBS:-8}"

if ! command -v uv >/dev/null; then
    curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$CACHE_DIR/install-uv.sh"
    UV_INSTALL_DIR="$CACHE_DIR/uv" UV_NO_MODIFY_PATH=1 sh "$CACHE_DIR/install-uv.sh"
    UV_BIN="$CACHE_DIR/uv/uv"
else
    UV_BIN=$(command -v uv)
fi

if [[ ! -e "$APP_DIR/.venv" ]]; then
    "$UV_BIN" venv --python 3.13 --seed "$APP_DIR/.venv"
fi
PYTHON="$APP_DIR/.venv/bin/python"

"$PYTHON" -m pip install --upgrade pip "setuptools<82" wheel packaging==26.2 ninja
"$PYTHON" -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
"$PYTHON" -m pip install triton==3.7.0 transformers==5.14.1 tokenizers==0.22.2 \
    flash-linear-attention==0.5.0 fla-core==0.5.0 safetensors==0.8.0 Pillow==12.2.0 \
    numpy==2.4.6 fastapi==0.136.3 uvicorn==0.49.0 huggingface-hub==1.24.0 \
    einops==0.8.2 orjson==3.11.9
"$PYTHON" -m pip install --no-build-isolation --no-deps causal-conv1d==1.6.2.post1
"$PYTHON" -m pip install --no-build-isolation --no-deps flash-attn==2.8.3
"$PYTHON" -m pip install --no-build-isolation --no-deps -e "$APP_DIR"
"$PYTHON" -m sash.check_install --smoke

umask 077
printf 'LUMINE_CUDA_HOME=%q\n' "$CUDA_HOME" > "$CACHE_DIR/launch.env"
echo "Ampere/12GB+ server setup complete. Run: MODEL_PATH=/path/to/model bash start_ampere.sh"
