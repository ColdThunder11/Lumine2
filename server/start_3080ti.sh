#!/usr/bin/env bash
# Backwards-compatible alias for start_ampere.sh (12 GB+ GPUs).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/start_ampere.sh" "$@"
