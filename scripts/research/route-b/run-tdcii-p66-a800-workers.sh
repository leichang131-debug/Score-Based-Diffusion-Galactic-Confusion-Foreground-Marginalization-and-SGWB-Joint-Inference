#!/bin/bash
set -euo pipefail
cd "$1"
export PYTHONPATH=src:p66-pinned-site JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset LD_LIBRARY_PATH
export P66_PYTHON=/home/disk/sgwb-research/environments/route-b-linux-gpu/bin/python
ev=results/research/route-b/p66-tdcii
base=runs/p66-chains.fKvF25
mkdir -p trials
for key in G-A-matched P-A-original; do
  (
    stem="$key-linux"
    "$P66_PYTHON" scripts/research/route-b/fit-tdcii-p66-ensemble-proposal.py --observation "$ev/observation" --admission "$ev/admission.json" --receipt "$ev/targets/$key.json" --seed-proposal "$base/$key-chain-fit-v2.json" --output "trials/$stem.json" --seed 2606690
    bash scripts/research/route-b/run-tdcii-p66-fit.sh "$ev" "$key" "trials/$stem" "trials/$stem.json"
  ) > "trials/$key-linux.log" 2>&1 &
  jobs+=($!)
done
status=0
for job in "${jobs[@]}"; do wait "$job" || status=1; done
printf '%s\n' "$status" > trials/exit-status
exit "$status"
