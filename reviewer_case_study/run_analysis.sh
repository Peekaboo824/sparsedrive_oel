#!/usr/bin/env bash
set -euo pipefail
CASE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname -- "$CASE_DIR")"
CASE_PYTHON="${CASE_PYTHON:-$PROJECT_DIR/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
"$CASE_PYTHON" "$CASE_DIR/audit_inputs.py"
"$CASE_PYTHON" "$CASE_DIR/analyze.py"
"$CASE_PYTHON" "$CASE_DIR/verify_gt.py"
"$CASE_PYTHON" "$CASE_DIR/additional_analysis.py"
"$CASE_PYTHON" "$CASE_DIR/visualize.py"
"$CASE_PYTHON" "$CASE_DIR/run_native_visualization.py"
"$CASE_PYTHON" "$CASE_DIR/validate_native_visualization.py"
"$CASE_PYTHON" "$CASE_DIR/report.py"
"$CASE_PYTHON" "$CASE_DIR/validate_artifacts.py"
