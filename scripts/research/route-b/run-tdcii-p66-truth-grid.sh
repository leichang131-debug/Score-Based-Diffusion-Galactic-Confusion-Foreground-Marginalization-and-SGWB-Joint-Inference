#!/usr/bin/env bash
# Run the frozen likelihood diagnostic; this script never starts a sampler.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$repo"
out="${1:-results/research/route-b/p66-tdcii-truth-grid}"
runtime="${P66_PYTHON:-$repo/environments/taiji-sgwb-time-domain/.venv/bin/python}"
if [[ ! -x "$runtime" ]]; then
  runtime="$repo/../.python-runtimes/cpython-3.12.14-macos-aarch64-none/bin/python3.12"
fi
[[ -x "$runtime" ]] || { echo 'Set P66_PYTHON to the pinned P6 Python interpreter.' >&2; exit 2; }
export PYTHONPATH="$repo/src:$repo/environments/taiji-sgwb-time-domain/.venv/lib/python3.12/site-packages:$repo/runs/research/route-b/p6-tdcii/p6.5/diagnostics-site${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/p66-truth-grid-mpl}"
if [[ ! -f "$out/registry.json" ]]; then
  "$runtime" scripts/research/route-b/scan-tdcii-p66-truth-grid.py register --output "$out"
fi
mkdir -p "$out/logs"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
date -u +%FT%TZ > "$out/logs/start-$stamp.txt"
for stage in 1d all; do
  pids=()
  for cell in G P; do
    for seed in 0 1; do
      # A completed pass is read-only on replay: retain its original timing.
      if "$runtime" - "$out" "$cell" "$seed" "$stage" <<'PY'
import json
from pathlib import Path
import sys
folder, cell, seed, stage = sys.argv[1:]
folder = Path(folder)
registry = json.loads((folder / 'registry.json').read_text())
path = folder / 'rows' / f'{cell}-seed{seed}.jsonl'
seen = {json.loads(line)['point_id'] for line in path.read_text().splitlines()} if path.exists() else set()
wanted = set(registry['one_d_ids'] if stage == '1d' else registry['points'])
sys.exit(0 if wanted <= seen else 1)
PY
      then
        continue
      fi
      "$runtime" scripts/research/route-b/scan-tdcii-p66-truth-grid.py "$stage" \
        --output "$out" --cell "$cell" --weight-index "$seed" \
        > "$out/logs/$cell-seed$seed-$stage-$stamp.log" 2>&1 &
      pids+=("$!")
    done
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  [[ "$failed" == 0 ]] || exit 1
done
date -u +%FT%TZ > "$out/logs/end-$stamp.txt"
"$runtime" scripts/research/route-b/verify-tdcii-p66-truth-grid.py \
  --root "$repo" --output "$out" --scope all \
  --receipt "$out/verification.json" --axis-summary "$out/per_axis_summary.json"
"$runtime" scripts/research/route-b/plot-tdcii-p66-truth-grid.py --input "$out"
