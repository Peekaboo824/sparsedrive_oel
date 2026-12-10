#!/usr/bin/env bash
# Same Top-20/R=2 experiment with lambda_dyn=0.01 instead of 0.1.
# Usage: bash scripts/train_ctrv_v2_top20_r2_lambda001.sh [--dry-run]
set -euo pipefail
CTRV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CTRV_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001.py"
export LAMBDA_DYN=0.01
export WORK_DIR="${WORK_DIR:-$CTRV_ROOT/work_dirs/ctrv_v2_top20_r2_lambda001/$(date -u +%Y%m%d_%H%M%S_%N)}"
exec bash "$CTRV_ROOT/scripts/train_ctrv_e1.sh" "$@"
