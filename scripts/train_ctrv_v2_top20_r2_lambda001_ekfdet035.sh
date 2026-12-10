#!/usr/bin/env bash
# Only lower the EKF history-observation detection threshold from 0.4 to 0.35.
# Usage: bash scripts/train_ctrv_v2_top20_r2_lambda001_ekfdet035.sh [--dry-run]
set -euo pipefail
CTRV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CTRV_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py"
export LAMBDA_DYN=0.01
export WORK_DIR="${WORK_DIR:-$CTRV_ROOT/work_dirs/ctrv_v2_top20_r2_lambda001_ekfdet035/$(date -u +%Y%m%d_%H%M%S_%N)}"
exec bash "$CTRV_ROOT/scripts/train_ctrv_e1.sh" "$@"
