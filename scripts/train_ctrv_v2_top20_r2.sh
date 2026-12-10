#!/usr/bin/env bash
# Posterior Dynamics experiment: Dynamics Top-K 20, EKF R=[2,2] m².
# Usage: bash scripts/train_ctrv_v2_top20_r2.sh [--dry-run]
set -euo pipefail
CTRV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CTRV_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2.py"
export WORK_DIR="${WORK_DIR:-$CTRV_ROOT/work_dirs/ctrv_v2_top20_r2/$(date -u +%Y%m%d_%H%M%S_%N)}"
exec bash "$CTRV_ROOT/scripts/train_ctrv_e1.sh" "$@"
