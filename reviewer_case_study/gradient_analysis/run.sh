#!/usr/bin/env bash
set -euo pipefail
GRADIENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GRADIENT_PROJECT="$(cd -- "$GRADIENT_DIR/../.." && pwd)"
GRADIENT_PYTHON="${GRADIENT_PYTHON:-$GRADIENT_PROJECT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
for GRADIENT_SCRIPT in run_diagnostic score_directional_derivative summarize_results plot_results write_report validate_results; do
    "$GRADIENT_PYTHON" "$GRADIENT_DIR/$GRADIENT_SCRIPT.py"
done
