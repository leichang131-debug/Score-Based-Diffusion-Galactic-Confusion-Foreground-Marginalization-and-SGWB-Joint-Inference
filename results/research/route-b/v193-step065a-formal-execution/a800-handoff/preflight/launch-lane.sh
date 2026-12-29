#!/bin/bash
set -euo pipefail
root=/home/disk/sgwb-research/runs/v193-step065a-a800-20261229
lane=${1:?expected worker lane}
case "$lane" in 0|1) ;; *) exit 2 ;; esac
cd "$root/repo-frozen"
worker="$root/production/worker-$lane"
plan=configs/research/route-b/v193-step065a/formal-executor.json
admission=results/research/route-b/v193-step065a-formal-execution/admission.json
python="$root/tools/python-frozen.sh"
# Verify the full signed checkpoint tree before submitting any numerical work.
bash "$python" "$root/tools/check-handoff.py" "$root" "$lane"
mapfile -t centers < <(bash "$python" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["production_lanes"][int(sys.argv[2])],sep="\n")' "$plan" "$lane")
[[ "${#centers[@]}" == 26 ]]
exec bash "$python" scripts/research/route-b/run-tdcii-v193-step065a-development-executor.py \
  --mode production --plan "$plan" --bank "$root/primary" --out "$worker" --center "${centers[@]}" \
  --control-runtime "$root/control-runtime" --reference-sheets "$root/reference-sheets" --resume-evidence "$admission"
