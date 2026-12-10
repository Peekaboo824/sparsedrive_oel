#!/usr/bin/env bash
# Singapore Stage2 checkpoint -> Boston adaptation, with loss_evo + loss_dyn.
# Run: bash scripts/train_ctrv_e1.sh
# Preview without creating files or starting training:
#   bash scripts/train_ctrv_e1.sh --dry-run
# Examples:
#   CUDA_VISIBLE_DEVICES=2,3 bash scripts/train_ctrv_e1.sh
#   VALIDATE=1 bash scripts/train_ctrv_e1.sh
#   MAX_ITERS=4 LOG_INTERVAL=1 bash scripts/train_ctrv_e1.sh
# Optional environment settings: CTRV_PYTHON, CTRV_CONFIG, WORK_DIR, TRAIN_ANN, PORT, SEED,
# SAMPLES_PER_GPU, WORKERS_PER_GPU, EPOCHS, MAX_ITERS, LOG_INTERVAL, VALIDATE,
# LAMBDA_DYN (default 0.1).
# TRAIN_ANN, when provided, must be a path-resolved copy of the same Boston split.
# Keep seed, batch, update budget and LR schedule identical in an E0 comparison.
# Remote baseline: global batch 12, Evo .5, LR 7.5e-5, seed 0, 10 full epochs.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
case "${1:-}" in
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) sed -n '2,14p' "$REPO_ROOT/scripts/train_ctrv_e1.sh"; exit 0 ;;
esac
if (( $# )); then
    echo "Unexpected argument: $1 (use --help or --dry-run)" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
GPU_COUNT=${#GPU_IDS[@]}
if [[ -z "${SAMPLES_PER_GPU:-}" ]] && (( GPU_COUNT == 0 || 12 % GPU_COUNT != 0 )); then
    echo "Default total batch 12 must be divisible by the GPU count; set SAMPLES_PER_GPU explicitly." >&2
    exit 2
fi
SAMPLES_PER_GPU="${SAMPLES_PER_GPU:-$((12 / GPU_COUNT))}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-3}"
EPOCHS="${EPOCHS:-10}"
SEED="${SEED:-0}"
PORT="${PORT:-29747}"
LOG_INTERVAL="${LOG_INTERVAL:-51}"
VALIDATE="${VALIDATE:-0}"
LAMBDA_DYN="${LAMBDA_DYN:-0.1}"
for value in "$GPU_COUNT" "$SAMPLES_PER_GPU" "$EPOCHS" "$LOG_INTERVAL"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "GPU count, batch size, epochs and log interval must be positive integers." >&2
        exit 2
    fi
done
if [[ ! "$WORKERS_PER_GPU" =~ ^[0-9]+$ || ! "$VALIDATE" =~ ^[01]$ ]]; then
    echo "WORKERS_PER_GPU must be nonnegative; VALIDATE must be 0 or 1." >&2
    exit 2
fi
TOTAL_BATCH=$((GPU_COUNT * SAMPLES_PER_GPU))
# Match the inherited floor-based schedule for the 15,058-frame Boston train set.
ITERS_PER_EPOCH=$((15058 / TOTAL_BATCH))
MAX_ITERS="${MAX_ITERS:-$((ITERS_PER_EPOCH * EPOCHS))}"
if [[ ! "$MAX_ITERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_ITERS must be a positive integer." >&2
    exit 2
fi

CTRV_PYTHON="${CTRV_PYTHON:-$REPO_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
CONFIG="${CTRV_CONFIG:-projects/configs/sparsedrive_small_stage2_ctrv_v1.py}"
CHECKPOINT="ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth"
SOURCE_ANN="data/infos/custom_split_boston/nuscenes_boston_infos_train.pkl"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work_dirs/ctrv_e1/$(date -u +%Y%m%d_%H%M%S_%N)}"
if [[ "$WORK_DIR" != /* ]]; then
    WORK_DIR="$REPO_ROOT/$WORK_DIR"
fi
TRAIN_ANN="${TRAIN_ANN:-$WORK_DIR/boston_train_runtime.pkl}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PREPARE=("$CTRV_PYTHON" tools/ctrv_v1/prepare_runtime_annotations.py
    --input "$SOURCE_ANN" --output "$TRAIN_ANN" --data-root data/nuscenes)
TRAIN=("$CTRV_PYTHON" -m torch.distributed.run
    --nproc_per_node="$GPU_COUNT" --master_port="$PORT"
    tools/train.py "$CONFIG" --launcher pytorch --work-dir "$WORK_DIR"
    --seed "$SEED" --deterministic)
if [[ "$VALIDATE" == 0 ]]; then
    TRAIN+=(--no-validate)
fi
TRAIN+=(--cfg-options
    "load_from=$CHECKPOINT"
    "data.train.ann_file=$TRAIN_ANN"
    "num_gpus=$GPU_COUNT" "total_batch_size=$TOTAL_BATCH"
    "batch_size=$SAMPLES_PER_GPU" "num_epochs=$EPOCHS"
    "num_iters_per_epoch=$ITERS_PER_EPOCH"
    "data.samples_per_gpu=$SAMPLES_PER_GPU"
    "data.workers_per_gpu=$WORKERS_PER_GPU"
    "runner.max_iters=$MAX_ITERS"
    checkpoint_epoch_interval=10
    "checkpoint_config.interval=$((ITERS_PER_EPOCH * 10))"
    "evaluation.interval=$MAX_ITERS"
    "log_config.interval=$LOG_INTERVAL"
    optimizer.lr=7.5e-5
    model.evo_cfg.loss_weight=0.5
    model.evo_cfg.enable_dynamics_loss=True
    "model.evo_cfg.lambda_dyn=$LAMBDA_DYN")

printf 'E1: GPUs=%s, global batch=%s, updates=%s, validation=%s\n' \
    "$CUDA_VISIBLE_DEVICES" "$TOTAL_BATCH" "$MAX_ITERS" "$VALIDATE"
printf 'Checkpoint: %s\nTrain infos: %s\nOutput: %s\n' \
    "$CHECKPOINT" "$TRAIN_ANN" "$WORK_DIR"
if [[ "$DRY_RUN" == 1 ]]; then
    if [[ ! -f "$TRAIN_ANN" ]]; then printf '%q ' "${PREPARE[@]}"; printf '\n'; fi
    printf '%q ' "${TRAIN[@]}"; printf '\n'
    exit 0
fi

for required in "$CTRV_PYTHON" "$CONFIG" "$CHECKPOINT" "$SOURCE_ANN"; do
    if [[ ! -f "$required" ]]; then
        echo "Required file not found: $required" >&2
        exit 1
    fi
done
if [[ -e "$WORK_DIR" ]]; then
    echo "Output already exists; choose a new WORK_DIR: $WORK_DIR" >&2
    exit 1
fi
mkdir -p "$WORK_DIR/tmp"
# multiprocessing creates AF_UNIX sockets under TMPDIR. The long WORK_DIR can
# exceed Linux's socket-path limit. Keep its spelling short while storing the
# temporary contents on the large workspace filesystem (local /tmp is small).
CTRV_TMP_ROOT="$(mktemp -d /tmp/ctrv-e1.XXXXXX)"
cleanup_tmp_alias() {
    rm -f -- "$CTRV_TMP_ROOT/tmp"
    rmdir -- "$CTRV_TMP_ROOT" || true
}
trap cleanup_tmp_alias EXIT
ln -s -- "$WORK_DIR/tmp" "$CTRV_TMP_ROOT/tmp"
export TMPDIR="$CTRV_TMP_ROOT/tmp"
printf 'TMPDIR: %s -> %s\n' "$TMPDIR" "$WORK_DIR/tmp"
if [[ ! -f "$TRAIN_ANN" ]]; then
    "${PREPARE[@]}" 2>&1 | tee "$WORK_DIR/prepare_annotations.log"
fi
# The runner writes its merged config, logs and checkpoints into WORK_DIR.
"${TRAIN[@]}" 2>&1 | tee "$WORK_DIR/console.log"
