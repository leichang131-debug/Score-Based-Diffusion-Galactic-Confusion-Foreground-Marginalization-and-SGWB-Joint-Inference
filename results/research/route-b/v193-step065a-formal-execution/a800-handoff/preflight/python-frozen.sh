#!/bin/bash
set -euo pipefail
remote=/home/disk/sgwb-research/runs/v193-step065a-a800-20261229
cd "$remote/repo-frozen"
export PYTHONPATH="$remote/tools/pylib:src:scripts/research/route-b:scripts/research/route-a"
export OPENBLAS_NUM_THREADS="${TDCII_BLAS_THREADS:-4}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS" MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS" PYTHONDONTWRITEBYTECODE=1
export PATH="$remote/tools/sysroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$remote/tools/sysroot/usr/lib/x86_64-linux-gnu:$remote/tools/sysroot/usr/lib/llvm-14/lib"
exec /home/disk/sgwb-research/environments/taiji-sgwb-linux-cpu/bin/python "$@"
