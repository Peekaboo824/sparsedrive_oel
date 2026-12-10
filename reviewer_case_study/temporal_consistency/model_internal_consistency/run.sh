#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/../../.." && pwd)"
study="$project_root/reviewer_case_study/temporal_consistency/model_internal_consistency"
raw_study="$project_root/reviewer_case_study/temporal_consistency/topk_analysis"
python_bin="${SPARSEDRIVE_PYTHON:-$project_root/../Anaconda/envs/sparsedrive/bin/python}"
cd "$project_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
# Raw 900-query continuous inputs are reused from the preceding real-model
# extraction. This step never invokes the preceding GT-associated analyzer.
if [[ ! -f "$raw_study/protocol.json" ]]; then
 "$python_bin" -u "$raw_study/prepare.py" > "$raw_study/prepare.log" 2>&1
fi
CUDA_VISIBLE_DEVICES=0 "$python_bin" -u "$raw_study/infer_attention.py" --worker 0 --memory-fraction .24 > "$study/continuous_cache_worker0.log" 2>&1 &
cache0=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u "$raw_study/infer_attention.py" --worker 1 --memory-fraction .24 > "$study/continuous_cache_worker1.log" 2>&1 &
cache1=$!
wait "$cache0"
wait "$cache1"
"$python_bin" -u "$study/prepare.py" > "$study/prepare.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$python_bin" -u "$study/replay_native.py" --worker 0 > "$study/worker0.log" 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" -u "$study/replay_native.py" --worker 1 > "$study/worker1.log" 2>&1 &
worker1=$!
"$python_bin" -u "$study/analyze_outputs.py" --watch > "$study/analysis.log" 2>&1 &
analysis=$!
cleanup() { kill "$worker0" "$worker1" "$analysis" 2>/dev/null || true; }
trap cleanup EXIT
wait "$worker0"
wait "$worker1"
wait "$analysis"
trap - EXIT
"$python_bin" -u "$study/summarize_results.py" > "$study/summarize.log" 2>&1
"$python_bin" -u "$study/plot_and_report.py" > "$study/plot_report.log" 2>&1
"$python_bin" -u "$study/validate_results.py" > "$study/validation.log" 2>&1
cat "$study/validation.log"
