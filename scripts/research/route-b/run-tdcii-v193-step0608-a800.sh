#!/usr/bin/env bash
# Run from the frozen repository on the A800 host. All output goes to a new directory.
set -euo pipefail

if [[ $# != 2 || "$1" != /* || "$2" != /* ]]; then
  printf 'Usage: %s /absolute/python /absolute/new-output-directory\n' "$0" >&2
  exit 2
fi
py=$1
out=$2
s=scripts/research/route-b
p=configs/research/route-b/v193-step0608/protocol.json
mkdir -- "$out"
mkdir -- "$out/logs" "$out/synthetic" "$out/physical" "$out/chains"
export PYTHONPATH="$PWD/src:$PWD/$s:$PWD/scripts/research/route-a:$PWD/external/triangle-simulator${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$out/mpl"
unset XLA_PYTHON_CLIENT_PREALLOCATE
export XLA_PYTHON_CLIENT_PREALLOCATE=false

run() {
  local label=$1 code=0
  shift
  printf '%s\t%s\tstart\n' "$(date -u +%FT%TZ)" "$label" >> "$out/progress.tsv"
  "$@" > "$out/logs/$label.log" 2>&1 || code=$?
  printf '%s\t%s\t%d\n' "$(date -u +%FT%TZ)" "$label" "$code" >> "$out/progress.tsv"
  return "$code"
}

run preflight "$py" "$s/preflight-tdcii-v193-step0608-host.py" --protocol "$p" \
  --workspace "$out" --out "$out/host.json"
# The scientific reference uses NumPy/SciPy on the A800 host's CPUs. CUDA
# operator timings, if available, are separate from normalized D/B calls.
for tier in d02-f395 d04-f395 d08-f395 d08-f946 d30-f946 d90-f395 d90-f946; do
  run "cpu-$tier" "$py" "$s/bench-tdcii-v193-step0608-stationary.py" \
    --protocol "$p" --tier "$tier" --backend cpu --host-receipt "$out/host.json" --out "$out/synthetic/$tier-cpu.json" || :
done

if run cuda-availability "$py" -c 'import torch; assert torch.cuda.is_available()'; then
  for tier in d02-f395 d04-f395 d08-f395 d08-f946 d30-f946 d90-f395 d90-f946; do
    run "cuda-$tier" "$py" "$s/bench-tdcii-v193-step0608-stationary.py" \
      --protocol "$p" --tier "$tier" --backend cuda --host-receipt "$out/host.json" --out "$out/synthetic/$tier-cuda.json" || :
  done
fi

for model in D60 B1-60 B2-60; do
  for law in G P; do
    run "physical-$model-$law" "$py" "$s/benchmark-tdcii-v193-step0608-physical.py" \
      --protocol "$p" --out "$out/physical/$model-$law" --target "$model" --law "$law" || :
  done
done

run physical-D4740 "$py" "$s/benchmark-tdcii-v193-step0608-physical.py" --protocol "$p" \
  --out "$out/physical/D4740" --target D4740 --full-reference rebuild || :

for model in D60 B1-60 B2-60; do
  for law in G P; do
    receipt="$out/physical/$model-$law/physical-calls.json"
    if [[ -s "$receipt" ]] && "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$receipt"; then
      run "chains-$model-$law" "$py" "$s/bench-tdcii-v193-step0608-chains.py" \
        --protocol "$p" --out "$out/chains/$model-$law" --target "$model" --law "$law" || :
    else
      printf '%s\tchains-%s-%s\tblocked-by-per-call-receipt\n' "$(date -u +%FT%TZ)" "$model" "$law" >> "$out/progress.tsv"
    fi
  done
done
run resources-after "$py" "$s/preflight-tdcii-v193-step0608-host.py" --protocol "$p" \
  --workspace "$out" --out "$out/host-after.json" || :
run decision "$py" "$s/verify-tdcii-v193-step0608-release.py" --protocol "$p" \
  --root "$out" --out "$out/decision.json"
