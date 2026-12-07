#!/usr/bin/env bash
# Low-memory NVFP4 preset for an SM120 GPU sharing VRAM with a game.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export NVFP4_MODE="${NVFP4_MODE:-native}"
export NVFP4_VRAM_BUDGET_GIB="${NVFP4_VRAM_BUDGET_GIB:-0}"
export PINNED_EMBED_OFFLOAD="${PINNED_EMBED_OFFLOAD:-1}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
# Keep the server's context, action history and reasoning history defaults.
export PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
export FUSED_FP8_DECODE="${FUSED_FP8_DECODE:-1}"
exec bash "$SCRIPT_DIR/start.sh" "$@"
