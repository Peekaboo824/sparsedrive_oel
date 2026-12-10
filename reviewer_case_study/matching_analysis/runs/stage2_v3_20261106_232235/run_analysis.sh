#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code"
PY="/vepfs-mlp2/c20250505/240906016/jjy/Anaconda/envs/sparsedrive/bin/python"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$DIR/.mplconfig"
CUDA_VISIBLE_DEVICES=0 "$PY" -u "$DIR/export_native.py" --worker 0 --method v3 --batch-size 8 --memory-fraction .18 > "$DIR/export_worker0.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/export_native.py" --worker 1 --method v3 --batch-size 8 --memory-fraction .18 > "$DIR/export_worker1.log" 2>&1 &
PID1=$!
wait "$PID0"
wait "$PID1"
"$PY" "$DIR/analyze_matching.py"
"$PY" "$DIR/analyze_matching.py" --identity-distance 1
"$PY" "$DIR/validate_results.py"
"$PY" "$DIR/plot_matching.py"
