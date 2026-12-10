#!/usr/bin/env bash
set -euo pipefail
MATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MATCH_ROOT="$(dirname -- "$(dirname -- "$MATCH_DIR")")"
MATCH_PYTHON="${MATCH_PYTHON:-$MATCH_ROOT/../Anaconda/envs/sparsedrive/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$MATCH_DIR/.mplconfig"
cd "$MATCH_ROOT"
"$MATCH_PYTHON" "$MATCH_DIR/prepare.py"
CUDA_VISIBLE_DEVICES="${MATCH_GPU0:-0}" "$MATCH_PYTHON" -u "$MATCH_DIR/export_native.py" --worker 0 --method oel --batch-size 8 --memory-fraction .18 > "$MATCH_DIR/export_worker0.log" 2>&1 &
MATCH_PID0=$!
CUDA_VISIBLE_DEVICES="${MATCH_GPU1:-1}" "$MATCH_PYTHON" -u "$MATCH_DIR/export_native.py" --worker 1 --method oel --batch-size 8 --memory-fraction .18 > "$MATCH_DIR/export_worker1.log" 2>&1 &
MATCH_PID1=$!
wait "$MATCH_PID0"
wait "$MATCH_PID1"
"$MATCH_PYTHON" "$MATCH_DIR/analyze_matching.py"
"$MATCH_PYTHON" "$MATCH_DIR/analyze_matching.py" --identity-distance 1
"$MATCH_PYTHON" "$MATCH_DIR/audit_dataset.py"
"$MATCH_PYTHON" "$MATCH_DIR/audit_model.py"
"$MATCH_PYTHON" "$MATCH_DIR/validate_results.py"
"$MATCH_PYTHON" "$MATCH_DIR/plot_matching.py"
"$MATCH_PYTHON" "$MATCH_DIR/plot_error_examples.py"
"$MATCH_PYTHON" "$MATCH_DIR/write_report.py"
"$MATCH_PYTHON" "$MATCH_DIR/finalize.py"
