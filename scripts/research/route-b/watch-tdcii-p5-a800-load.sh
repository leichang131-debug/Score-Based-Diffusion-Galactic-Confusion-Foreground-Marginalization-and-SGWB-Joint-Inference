#!/usr/bin/env bash
set -euo pipefail
cd "$1"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
unset LD_LIBRARY_PATH
streak=0
printf 'timestamp_utc,utilization_percent,free_mib\n' > followup/idle-samples.csv
for i in {1..12}; do
  read -r util memory < <(nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits | head -1 | tr -d ',')
  printf '%s,%s,%s\n' "$(date -u +%FT%TZ)" "$util" "$memory" >> followup/idle-samples.csv
  if (( util <= 10 )); then streak=$((streak+1)); else streak=0; fi
  if (( streak == 3 )); then
    /home/disk/sgwb-research/environments/route-b-linux-gpu/bin/python scripts/research/route-b/monitor-tdcii-p5-gpu-timing.py       --cohort runs/route-b/tdcii-p5-cohort-64-16 --selection results/research/route-b/p5-tdcii-validation-timing/validation.json       --output-dir followup/low-start
    printf '%s\n' low_load_at_launch > followup/idle-status.txt
    exit
  fi
  if (( i < 12 )); then sleep 5; fi
done
printf '%s\n' no_low_load_window_observed > followup/idle-status.txt
