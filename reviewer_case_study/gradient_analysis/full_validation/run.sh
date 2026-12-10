#!/usr/bin/env bash
set -euo pipefail
FULL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FULL_ROOT="$(cd -- "$FULL_DIR/../../.." && pwd)"
FULL_PYTHON="${FULL_PYTHON:-$FULL_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
cd "$FULL_ROOT"
if [ ! -f "$FULL_DIR/training_replay.json" ]; then
    CUDA_VISIBLE_DEVICES=0 "$FULL_PYTHON" -u "$FULL_DIR/run_full_validation.py" --prepare > "$FULL_DIR/preparation.log" 2>&1
fi
FULL_PIDS=()
for FULL_GPU in 0 1; do
    for FULL_PART in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$FULL_GPU" "$FULL_PYTHON" -u "$FULL_DIR/run_full_validation.py" --worker "$FULL_GPU" --partition "$FULL_PART" --partitions 4 > "$FULL_DIR/inference_worker${FULL_GPU}_part${FULL_PART}.log" 2>&1 &
        FULL_PIDS+=("$!")
    done
done
for FULL_GPU in 0 1; do
    CUDA_VISIBLE_DEVICES="$FULL_GPU" "$FULL_PYTHON" -u "$FULL_DIR/replay_validation_noise.py" --worker "$FULL_GPU" > "$FULL_DIR/noise_worker${FULL_GPU}.log" 2>&1 &
    FULL_PIDS+=("$!")
done
for FULL_PID in "${FULL_PIDS[@]}"; do
    wait "$FULL_PID"
done
"$FULL_PYTHON" -u "$FULL_DIR/summarize_full_validation.py" > "$FULL_DIR/summary.log" 2>&1
