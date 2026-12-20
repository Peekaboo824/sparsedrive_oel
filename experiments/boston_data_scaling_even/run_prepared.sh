#!/usr/bin/env bash
# Continue with a newly generated, validated campaign directory.
# Usage: bash experiments/boston_data_scaling_even/run_prepared.sh CAMPAIGN_DIR
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
CAMPAIGN_DIR="${1:?campaign directory required}"
if [[ "$CAMPAIGN_DIR" != /* ]]; then CAMPAIGN_DIR="$REPO_ROOT/$CAMPAIGN_DIR"; fi
if [[ ! -f "$CAMPAIGN_DIR/splits/manifest.json" ]]; then
    echo "Missing split manifest: $CAMPAIGN_DIR" >&2; exit 1
fi
if [[ -e "$CAMPAIGN_DIR/complete.txt" ]]; then
    echo "Campaign already complete: $CAMPAIGN_DIR" >&2; exit 1
fi
for split in p20 p40 p60; do
    if [[ -e "$CAMPAIGN_DIR/$split" ]]; then
        echo "Split already has a run; refusing to overwrite or duplicate: $split" >&2
        exit 1
    fi
    bash experiments/boston_data_scaling_even/run_one.sh "$CAMPAIGN_DIR" "$split"
done
printf 'All three training and evaluation runs completed.\n' > "$CAMPAIGN_DIR/complete.txt"
