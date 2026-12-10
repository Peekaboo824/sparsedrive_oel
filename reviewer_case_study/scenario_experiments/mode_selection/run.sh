#!/usr/bin/env bash
set -euo pipefail
MODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE_PROJECT="$(cd -- "$MODE_DIR/../../.." && pwd)"
MODE_PYTHON="${MODE_PYTHON:-$MODE_PROJECT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
for MODE_SCRIPT in analyze_modes audit_rescore_support audit_zero_score_oracle_collision plot_modes write_report validate_modes; do
    "$MODE_PYTHON" "$MODE_DIR/$MODE_SCRIPT.py"
done
