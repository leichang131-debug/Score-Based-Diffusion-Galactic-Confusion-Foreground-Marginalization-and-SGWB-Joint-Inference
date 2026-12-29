#!/bin/bash
set -euo pipefail
root=/home/disk/sgwb-research/runs/v193-step065a-a800-20261229
cd "$root/repo-frozen"
log="$root/production/worker-1/worker.log"
set +e
TDCII_BLAS_THREADS=8 bash "$root/tools/launch-lane.sh" 1 >>"$log" 2>&1
worker_status=$?
set -e
printf '%s %s\n' "$(date -u +%FT%TZ)" "$worker_status" > "$root/lane-1-terminal"
if [[ "$worker_status" == 0 || "$worker_status" == 2 ]]; then
  bash "$root/tools/python-frozen.sh" "$root/tools/audit-tdcii-v193-step065a-split-host.py" collect \
    --plan configs/research/route-b/v193-step065a/formal-executor.json \
    --pilot results/research/route-b/v193-step065a-formal-execution/control-checkpoint/pilot --pilot-compact \
    --production "$root/production" --lane worker-1 --host-label A800 --out "$root/final-worker-1" \
    >"$root/final-worker-1-audit.log" 2>&1
fi
exit "$worker_status"
