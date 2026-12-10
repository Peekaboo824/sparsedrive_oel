#!/usr/bin/env bash
# Independent posterior reliability ablation; use --dry-run to preview.
# Usage: bash scripts/train_ctrv_v2_posterior_reliability.sh [--dry-run]
set -euo pipefail
CTRV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CTRV_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_posterior_reliability.py"
export LAMBDA_DYN=0.01
export PORT="${PORT:-29757}"
export WORK_DIR="${WORK_DIR:-$CTRV_ROOT/work_dirs/ctrv_v2_posterior_reliability/$(date -u +%Y%m%d_%H%M%S_%N)}"
exec bash "$CTRV_ROOT/scripts/train_ctrv_e1.sh" "$@"
