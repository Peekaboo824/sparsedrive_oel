#!/usr/bin/env bash
set -euo pipefail
ENTROPY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENTROPY_PROJECT="$(cd -- "$ENTROPY_DIR/../../../.." && pwd)"
ENTROPY_PYTHON="${ENTROPY_PYTHON:-$ENTROPY_PROJECT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
for ENTROPY_SCRIPT in analyze_entropy plot_entropy write_report validate_entropy; do
    "$ENTROPY_PYTHON" "$ENTROPY_DIR/$ENTROPY_SCRIPT.py"
done
