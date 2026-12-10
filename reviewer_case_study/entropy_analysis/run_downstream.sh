#!/usr/bin/env bash
# Recompute only this experiment's new artifacts from actual saved raw exports.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$TASK_ROOT"
TASK_PYTHON="${ENTROPY_PYTHON:-$TASK_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
TASK_OUT="$TASK_ROOT/reviewer_case_study/entropy_analysis"
if [[ "${1:-}" == "--wait-for-export" ]]; then
  while [[ ! -f "$TASK_OUT/export_rank0.json" || ! -f "$TASK_OUT/export_rank1.json" ]]; do
    if rg -q 'Traceback|CUDA out of memory' "$TASK_OUT/export_rank0.log" "$TASK_OUT/export_rank1.log"; then
      echo 'Export failed; inspect rank logs.' >&2
      exit 1
    fi
    sleep 10
  done
fi
"$TASK_PYTHON" "$TASK_OUT/evaluate_per_sample.py" > "$TASK_OUT/evaluation.log" 2>&1
"$TASK_PYTHON" "$TASK_OUT/analyze_statistics.py" --bootstrap 10000 --seed 20261105 > "$TASK_OUT/statistics.log" 2>&1
"$TASK_PYTHON" "$TASK_OUT/plot_results.py" > "$TASK_OUT/plot.log" 2>&1
"$TASK_PYTHON" "$TASK_OUT/write_report.py" > "$TASK_OUT/report.log" 2>&1
"$TASK_PYTHON" "$TASK_OUT/validate_results.py" > "$TASK_OUT/validation.log" 2>&1
