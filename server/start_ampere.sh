#!/usr/bin/env bash
# 12 GB+ GPU (Ampere SM80/SM86 and newer) launcher for Lumine 2 mixed INT8 + GPTQ-W4A16 checkpoint.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-bf16}"
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-fa2}"
export PINNED_EMBED_OFFLOAD="${PINNED_EMBED_OFFLOAD:-1}"
export MAX_LEN="${MAX_LEN:-32768}"
export MTP_KV_LEN="${MTP_KV_LEN:-8192}"
export ACTION_WINDOW_FRAMES="${ACTION_WINDOW_FRAMES:-75}"
export FORCE_THINKING_STEPS="${FORCE_THINKING_STEPS:-75}"
export REASONING_HISTORY_ROUNDS="${REASONING_HISTORY_ROUNDS:-12}"

exec bash "$SCRIPT_DIR/start.sh" --idle-reset-secs 3600 "$@"
