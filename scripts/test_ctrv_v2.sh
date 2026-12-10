#!/usr/bin/env bash
# Evaluate the trained V2 posterior model on the complete Boston validation split.
# Usage: bash scripts/test_ctrv_v2.sh [RUN_DIR] [--dry-run]
# Defaults to the 2026-10-26 completed run; RUN_DIR can select a later V2 run.
# Environment: CUDA_VISIBLE_DEVICES (default 0), CTRV_PYTHON, PORT, EVAL_DIR,
# WORKERS_PER_GPU, CHECKPOINT, CTRV_TEST_CONFIG, SEED (default 0).
# --dry-run validates the split and prints the command without GPU inference.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
RUN_DIR="$REPO_ROOT/work_dirs/ctrv_v2/20261026_074217_129455186"
if [[ $# -gt 0 && "$1" != --dry-run ]]; then RUN_DIR="$1"; shift; fi
DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
if (( $# )); then echo "Unexpected argument: $1" >&2; exit 2; fi
if [[ "$RUN_DIR" != /* ]]; then RUN_DIR="$REPO_ROOT/$RUN_DIR"; fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
GPU_COUNT=${#GPU_IDS[@]}
CTRV_PYTHON="${CTRV_PYTHON:-$REPO_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
# Source V2 config has the same model/test settings as the saved run config,
# with Detection/Motion evaluation disabled and Planning evaluation retained.
CONFIG="${CTRV_TEST_CONFIG:-projects/configs/sparsedrive_small_stage2_ctrv_v2.py}"
CHECKPOINT="${CHECKPOINT:-$RUN_DIR/latest.pth}"
EVAL_DIR="${EVAL_DIR:-$RUN_DIR/eval_boston_$(date -u +%Y%m%d_%H%M%S_%N)}"
if [[ "$EVAL_DIR" != /* ]]; then EVAL_DIR="$REPO_ROOT/$EVAL_DIR"; fi
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
PORT="${PORT:-29749}"
SEED="${SEED:-0}"

for required in "$CTRV_PYTHON" "$CONFIG" "$CHECKPOINT"; do
    if [[ ! -f "$required" ]]; then echo "Required file not found: $required" >&2; exit 1; fi
done
TEST=("$CTRV_PYTHON" -m torch.distributed.run
    --nproc_per_node="$GPU_COUNT" --master_port="$PORT"
    tools/ctrv_v1/test_boston.py "$CONFIG" "$CHECKPOINT"
    --launcher pytorch --seed "$SEED" --deterministic --eval bbox
    --cfg-options "work_dir=$EVAL_DIR"
    "data.workers_per_gpu=$WORKERS_PER_GPU" data.test.samples_per_gpu=1)

if [[ "$DRY_RUN" == 1 ]]; then
    "$CTRV_PYTHON" tools/ctrv_v1/test_boston.py "$CONFIG" "$CHECKPOINT" --check-only
    printf '%q ' "${TEST[@]}"; printf '\n'
    exit 0
fi
if [[ -e "$EVAL_DIR" ]]; then echo "Output already exists; choose a new EVAL_DIR: $EVAL_DIR" >&2; exit 1; fi
mkdir -p "$EVAL_DIR/tmp"
# Keep Unix socket paths short, with temporary data on workspace storage.
CTRV_TMP_ROOT="$(mktemp -d /tmp/ctrv-eval.XXXXXX)"
cleanup_tmp_alias() {
    rm -f -- "$CTRV_TMP_ROOT/tmp"
    rmdir -- "$CTRV_TMP_ROOT" || true
}
trap cleanup_tmp_alias EXIT
ln -s -- "$EVAL_DIR/tmp" "$CTRV_TMP_ROOT/tmp"
export TMPDIR="$CTRV_TMP_ROOT/tmp"
printf 'Checkpoint: %s\nOutput: %s\nGPUs: %s\n' "$CHECKPOINT" "$EVAL_DIR" "$CUDA_VISIBLE_DEVICES"
"${TEST[@]}" 2>&1 | tee "$EVAL_DIR/eval.log"
