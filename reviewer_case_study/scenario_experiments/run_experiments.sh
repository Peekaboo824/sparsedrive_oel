#!/usr/bin/env bash
set -euo pipefail
SCENARIO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCENARIO_PROJECT="$(dirname -- "$(dirname -- "$SCENARIO_DIR")")"
SCENARIO_PYTHON="${SCENARIO_PYTHON:-$SCENARIO_PROJECT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$SCENARIO_PROJECT/reviewer_case_study/native_runtime/matplotlib_cache"
"$SCENARIO_PYTHON" "$SCENARIO_DIR/evaluate_planning.py"
"$SCENARIO_PYTHON" "$SCENARIO_DIR/evaluate_consistency.py"
"$SCENARIO_PYTHON" "$SCENARIO_DIR/render_case.py"
"$SCENARIO_PYTHON" "$SCENARIO_DIR/plot_and_report.py"
"$SCENARIO_PYTHON" "$SCENARIO_DIR/validate_experiments.py"
