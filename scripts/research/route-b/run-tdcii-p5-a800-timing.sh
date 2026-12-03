#!/usr/bin/env bash
set -euo pipefail
cd "$1"
python_bin="$2"
export PYTHONPATH="$PWD/src" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset LD_LIBRARY_PATH
cohort=runs/route-b/tdcii-p5-cohort-64-16
selection=results/research/route-b/p5-tdcii-validation-timing/validation.json
mkdir output
sha256sum -c SHA256SUMS > output/input-verification.txt
{
  date -u +%FT%TZ
  uname -srmo
  lscpu | awk -F: '$1 ~ /^Model name$/ {print}'
  free -h
  df -h /home/disk
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu --format=csv,noheader
  "$python_bin" --version
} > output/resources-before.txt
JAX_PLATFORMS=cpu "$python_bin" -c 'import numpy,scipy,jax; print(numpy.__version__, scipy.__version__, jax.__version__, jax.devices())' > output/cpu-environment.txt
JAX_PLATFORMS=cuda "$python_bin" -c 'import numpy,scipy,jax; print(numpy.__version__, scipy.__version__, jax.__version__, jax.devices())' > output/gpu-environment.txt
JAX_PLATFORMS=cpu "$python_bin" scripts/research/route-b/run-tdcii-p5-validation-timing.py \
  --cohort "$cohort" --benchmark-selection "$selection" --benchmark-output output/cpu-timing.json --backend cpu
"$python_bin" scripts/research/route-b/monitor-tdcii-p5-gpu-timing.py \
  --cohort "$cohort" --selection "$selection" --output-dir output/gpu
nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader > output/resources-after.txt
