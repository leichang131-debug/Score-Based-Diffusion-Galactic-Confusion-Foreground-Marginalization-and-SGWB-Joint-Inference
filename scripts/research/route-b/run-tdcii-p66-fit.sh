#!/usr/bin/env bash
# Use the same independent verification and RNG gates for fits and retries.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    printf 'Usage: %s EVIDENCE_DIR TARGET RUN_DIR [PROPOSAL]\n' "$0" >&2
    exit 2
fi
export P66_EVIDENCE=$1
export P66_WORKERS=${P66_WORKERS:-1}
proposal=${4:-results/research/route-b/p6-tdcii-sampler-r4/physical/proposal.json}
exec bash "$(dirname "$0")/run-tdcii-p66-retry.sh" "$2" "$3" "$proposal"
