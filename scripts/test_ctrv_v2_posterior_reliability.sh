#!/usr/bin/env bash
# Usage: bash scripts/test_ctrv_v2_posterior_reliability.sh RUN_DIR [--dry-run]
set -euo pipefail
if [[ $# -lt 1 || "$1" == --dry-run ]]; then
    echo "Usage: bash $0 RUN_DIR [--dry-run]" >&2
    exit 2
fi
CTRV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CTRV_TEST_CONFIG="projects/configs/sparsedrive_small_stage2_ctrv_v2_posterior_reliability_rescore_fixed.py"
exec bash "$CTRV_ROOT/scripts/test_ctrv_v2.sh" "$@"
