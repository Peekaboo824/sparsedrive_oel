#!/usr/bin/env bash
# Evaluate the Singapore two-stage pretrained Stage2 checkpoint on Boston val.
# No training or checkpoint writing. Usage: bash scripts/test_singapore_stage2_zeroshot.sh [--dry-run]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CHECKPOINT="$REPO_ROOT/ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth"
export CTRV_TEST_CONFIG="projects/configs/sparsedrive_small_stage2_zeroshot_rescore_fixed.py"
export EVAL_DIR="${EVAL_DIR:-$REPO_ROOT/work_dirs/zeroshot_singapore_stage2/eval_boston_$(date -u +%Y%m%d_%H%M%S_%N)}"

exec bash "$REPO_ROOT/scripts/test_ctrv_v2.sh" \
    "$REPO_ROOT/work_dirs/zeroshot_singapore_stage2" "$@"
