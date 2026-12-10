#!/usr/bin/env bash
set -euo pipefail
cd /home/disk/sgwb-research/runs/p66-joint-20261209
attempt=joint-retry-20261209/G-B-linear-joint-v4
export PYTHONPATH=src:p66-pinned-site:diagnostics-site JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/home/disk/sgwb-research/runs/p66-joint-20261209/$attempt/mpl"
export P66_PYTHON=/home/disk/sgwb-research/environments/route-b-linux-gpu/bin/python
export P66_RNG_PLAN="$attempt/rng-plan.json"
export P66_WORKERS=4
export P66_STREAM=production
exec bash scripts/research/route-b/run-tdcii-p66-retry.sh G-B-linear "$attempt" "$attempt/proposal.json"
