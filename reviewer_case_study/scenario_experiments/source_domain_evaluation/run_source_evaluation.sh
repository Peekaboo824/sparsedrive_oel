#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/../../.." && pwd)"
study="$project_root/reviewer_case_study/scenario_experiments/source_domain_evaluation"
python_bin="${SPARSEDRIVE_PYTHON:-$project_root/../Anaconda/envs/sparsedrive/bin/python}"
cd "$project_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$python_bin" -u "$study/prepare.py" > "$study/prepare.log" 2>&1
# Reproduce the frozen 37-scene calibration set. Existing verified B=1 outputs
# from the initial smoke run are reused; scenes are never chosen by GT error.
CUDA_VISIBLE_DEVICES=0 "$python_bin" -u "$study/infer_source.py" --worker 0 --batch-size 1 --memory-fraction .06 --calibration > "$study/calibration_worker0.log" 2>&1 &
calib0=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u "$study/infer_source.py" --worker 1 --batch-size 1 --memory-fraction .06 --calibration > "$study/calibration_worker1.log" 2>&1 &
calib1=$!
wait "$calib0"
wait "$calib1"
CUDA_VISIBLE_DEVICES=0 "$python_bin" -u "$study/infer_source.py" --worker 0 --batch-size 4 --memory-fraction .10 > "$study/inference_worker0.log" 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u "$study/infer_source.py" --worker 1 --batch-size 8 --memory-fraction .16 > "$study/inference_worker1.log" 2>&1 &
worker1=$!
"$python_bin" -u "$study/evaluate_source.py" --watch > "$study/evaluation.log" 2>&1 &
metrics=$!
cleanup() { kill "$worker0" "$worker1" "$metrics" 2>/dev/null || true; }
trap cleanup EXIT
wait "$worker0"
wait "$worker1"
wait "$metrics"
trap - EXIT
"$python_bin" -u "$study/apply_batch_rechecks.py" > "$study/batch_rechecks.log" 2>&1
"$python_bin" -u "$study/plot_source_comparison.py" > "$study/plot.log" 2>&1
"$python_bin" -u "$study/report_source_comparison.py" > "$study/report.log" 2>&1
"$python_bin" -u "$study/validate_source_comparison.py" > "$study/validation.log" 2>&1
cat "$study/validation.log"
