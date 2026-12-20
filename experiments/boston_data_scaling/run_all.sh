#!/usr/bin/env bash
# Create five nested Boston splits, then train and evaluate each sequentially.
# Usage: bash experiments/boston_data_scaling/run_all.sh [NEW_CAMPAIGN_DIR]
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
CAMPAIGN_DIR="${1:-$REPO_ROOT/work_dirs/boston_data_scaling/$(date -u +%Y%m%d_%H%M%S_%N)}"
if [[ "$CAMPAIGN_DIR" != /* ]]; then CAMPAIGN_DIR="$REPO_ROOT/$CAMPAIGN_DIR"; fi
if [[ -e "$CAMPAIGN_DIR" ]]; then
    echo "Campaign directory already exists: $CAMPAIGN_DIR" >&2; exit 1
fi
mkdir -p "$CAMPAIGN_DIR"
printf 'Campaign: %s\n' "$CAMPAIGN_DIR"
git rev-parse HEAD > "$CAMPAIGN_DIR/code_commit.txt"
"${CTRV_PYTHON:-$REPO_ROOT/../Anaconda/envs/sparsedrive/bin/python}" \
    experiments/boston_data_scaling/make_splits.py \
    --train-source data/infos/custom_split_boston/nuscenes_boston_infos_train.pkl \
    --val-source data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl \
    --data-root data/nuscenes --output "$CAMPAIGN_DIR/splits" --seed 0
for split in p10 p30 p50 p70 p90; do
    bash experiments/boston_data_scaling/run_one.sh "$CAMPAIGN_DIR" "$split"
done
printf 'All five training and evaluation runs completed.\n' | tee "$CAMPAIGN_DIR/complete.txt"
