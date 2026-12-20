#!/usr/bin/env bash
# Train for 10 epochs on one Boston scene split, then evaluate its complement.
# Usage: bash experiments/boston_data_scaling/run_one.sh CAMPAIGN_DIR p10
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
CAMPAIGN_DIR="${1:?campaign directory required}"
SPLIT="${2:?split name required}"
if [[ "$CAMPAIGN_DIR" != /* ]]; then CAMPAIGN_DIR="$REPO_ROOT/$CAMPAIGN_DIR"; fi
if [[ ! "$SPLIT" =~ ^p(10|30|50|70|90)$ ]]; then
    echo "Invalid split: $SPLIT" >&2; exit 2
fi
SPLIT_DIR="$CAMPAIGN_DIR/splits/$SPLIT"
TRAIN_ANN="$SPLIT_DIR/train.pkl"
VAL_ANN="$SPLIT_DIR/val.pkl"
MANIFEST="$CAMPAIGN_DIR/splits/manifest.json"
for required in "$TRAIN_ANN" "$VAL_ANN" "$MANIFEST"; do
    if [[ ! -f "$required" ]]; then echo "Missing: $required" >&2; exit 1; fi
done

CTRV_PYTHON="${CTRV_PYTHON:-$REPO_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
TRAIN_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py"
TEST_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035_rescore_fixed.py"
CHECKPOINT="ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth"
for required in "$CTRV_PYTHON" "$TRAIN_CONFIG" "$TEST_CONFIG" "$CHECKPOINT"; do
    if [[ ! -f "$required" ]]; then echo "Missing: $required" >&2; exit 1; fi
done
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
GPU_COUNT=${#GPU_IDS[@]}
if (( GPU_COUNT == 0 || 12 % GPU_COUNT != 0 )); then
    echo 'Global batch 12 must be divisible by GPU count' >&2; exit 2
fi
SAMPLES_PER_GPU=$((12 / GPU_COUNT))
WORKERS_PER_GPU="${WORKERS_PER_GPU:-3}"
TEST_WORKERS_PER_GPU="${TEST_WORKERS_PER_GPU:-2}"
TRAIN_PORT="${TRAIN_PORT:-29817}"
TEST_PORT="${TEST_PORT:-29819}"
SEED=0
EPOCHS=10
TRAIN_FRAMES=$("$CTRV_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["splits"][sys.argv[2]]["train_frames"])' "$MANIFEST" "$SPLIT")
ITERS_PER_EPOCH=$((TRAIN_FRAMES / 12))
if (( ITERS_PER_EPOCH < 1 )); then echo 'Too few training frames' >&2; exit 1; fi
MAX_ITERS=$((ITERS_PER_EPOCH * EPOCHS))

# Validate the exact held-out scenes and their GT tokens before starting a long run.
"$CTRV_PYTHON" tools/ctrv_v1/test_boston.py "$TEST_CONFIG" "$CHECKPOINT" \
    --check-only --cfg-options "data.test.ann_file=$VAL_ANN" \
    "data.test.eval_config.ann_file=$VAL_ANN" "eval_config.ann_file=$VAL_ANN"

mkdir -p "$CAMPAIGN_DIR/$SPLIT"
RUN_DIR="$CAMPAIGN_DIR/$SPLIT/run_$(date -u +%Y%m%d_%H%M%S_%N)"
mkdir "$RUN_DIR"
mkdir "$RUN_DIR/tmp"
printf '%s\n' "$RUN_DIR" > "$RUN_DIR/run_dir.txt"
printf 'Split: %s; train frames: %s; global batch: 12; epochs: 10; steps: %s\n' \
    "$SPLIT" "$TRAIN_FRAMES" "$MAX_ITERS" | tee "$RUN_DIR/experiment.log"
printf 'Train infos: %s\nValidation infos: %s\nCheckpoint: %s\n' \
    "$TRAIN_ANN" "$VAL_ANN" "$CHECKPOINT" | tee -a "$RUN_DIR/experiment.log"

# Avoid the AF_UNIX socket path limit while retaining temporary contents on VEPFS.
TMP_ALIAS="$(mktemp -d /tmp/ctrv-scale.XXXXXX)"
cleanup_tmp_alias() {
    rm -f -- "$TMP_ALIAS/tmp"
    rmdir -- "$TMP_ALIAS" || true
}
trap cleanup_tmp_alias EXIT
ln -s -- "$RUN_DIR/tmp" "$TMP_ALIAS/tmp"
export TMPDIR="$TMP_ALIAS/tmp"

"$CTRV_PYTHON" -m torch.distributed.run --nproc_per_node="$GPU_COUNT" \
    --master_port="$TRAIN_PORT" tools/train.py "$TRAIN_CONFIG" \
    --launcher pytorch --work-dir "$RUN_DIR" --seed "$SEED" \
    --deterministic --no-validate --cfg-options \
    "load_from=$CHECKPOINT" \
    "data.train.ann_file=$TRAIN_ANN" \
    "data.val.ann_file=$VAL_ANN" \
    "data.test.ann_file=$VAL_ANN" \
    "data.val.eval_config.ann_file=$VAL_ANN" \
    "data.test.eval_config.ann_file=$VAL_ANN" \
    "eval_config.ann_file=$VAL_ANN" \
    "num_gpus=$GPU_COUNT" "total_batch_size=12" \
    "batch_size=$SAMPLES_PER_GPU" "num_epochs=$EPOCHS" \
    "num_iters_per_epoch=$ITERS_PER_EPOCH" \
    "data.samples_per_gpu=$SAMPLES_PER_GPU" \
    "data.workers_per_gpu=$WORKERS_PER_GPU" \
    "runner.max_iters=$MAX_ITERS" \
    "checkpoint_config.interval=$MAX_ITERS" \
    "evaluation.interval=$MAX_ITERS" \
    "log_config.interval=51" \
    "optimizer.lr=7.5e-5" \
    "model.evo_cfg.loss_weight=0.5" \
    "model.evo_cfg.enable_dynamics_loss=True" \
    "model.evo_cfg.lambda_dyn=0.01" \
    2>&1 | tee "$RUN_DIR/train.log"

if [[ ! -f "$RUN_DIR/latest.pth" ]]; then
    echo "Training completed without latest.pth: $RUN_DIR" >&2; exit 1
fi
printf 'train_complete\n' >> "$RUN_DIR/experiment.log"

EVAL_DIR="$RUN_DIR/eval_$(date -u +%Y%m%d_%H%M%S_%N)"
mkdir "$EVAL_DIR"
mkdir "$EVAL_DIR/tmp"
rm -f -- "$TMP_ALIAS/tmp"
ln -s -- "$EVAL_DIR/tmp" "$TMP_ALIAS/tmp"
export CUDA_VISIBLE_DEVICES="${TEST_CUDA_VISIBLE_DEVICES:-${GPU_IDS[0]}}"
"$CTRV_PYTHON" -m torch.distributed.run --nproc_per_node=1 \
    --master_port="$TEST_PORT" tools/ctrv_v1/test_boston.py \
    "$TEST_CONFIG" "$RUN_DIR/latest.pth" \
    --launcher pytorch --seed "$SEED" --deterministic --eval bbox \
    --cfg-options "work_dir=$EVAL_DIR" \
    "data.test.ann_file=$VAL_ANN" \
    "data.test.eval_config.ann_file=$VAL_ANN" \
    "eval_config.ann_file=$VAL_ANN" \
    "data.workers_per_gpu=$TEST_WORKERS_PER_GPU" \
    data.test.samples_per_gpu=1 \
    2>&1 | tee "$EVAL_DIR/eval.log"
printf 'eval_complete %s\n' "$EVAL_DIR" >> "$RUN_DIR/experiment.log"
echo "Completed $SPLIT: $RUN_DIR"
