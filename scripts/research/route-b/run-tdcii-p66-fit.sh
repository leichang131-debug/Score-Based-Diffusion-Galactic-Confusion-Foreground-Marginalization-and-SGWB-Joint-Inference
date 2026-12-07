#!/usr/bin/env bash
# A trial is finished only when its JSON audit passes, regardless of exit status.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  printf 'Usage: %s EVIDENCE_DIR TARGET RUN_DIR [PROPOSAL]\n' "$0" >&2
  exit 2
fi
evidence=$1
target=$2
out=$3
python_bin=${P66_PYTHON:-environments/taiji-sgwb-time-domain/.venv/bin/python}
cmd=("$python_bin" scripts/research/route-b/sample-tdcii-p66.py
     --observation "$evidence/observation" --admission "$evidence/admission.json"
     --receipt "$evidence/targets/$target.json" --workers "${P66_WORKERS:-1}")
if (( $# == 4 )); then cmd+=(--proposal "$4"); fi
# In each stage an existing checkpoint is continued with the same identity.
# A completed audit is retained and serves as the gate for the next stage.
resume_flags() {
  flags=()
  if [[ -f "$1/checkpoint.npz" ]]; then flags=(--resume); fi
}

if [[ ! -f "$out/restart/audit.json" ]]; then
  resume_flags "$out/continuous"
  "${cmd[@]}" --stage pilot --reference-run --output "$out/continuous" ${flags[@]+"${flags[@]}"}
  if [[ ! -f "$out/restart/checkpoint.npz" ]]; then
    "${cmd[@]}" --stage pilot --stop-after 137 --output "$out/restart"
  fi
  "${cmd[@]}" --stage pilot --resume --uninterrupted "$out/continuous/checkpoint.npz" --output "$out/restart"
fi
if [[ ! -f "$out/formal/audit.json" ]] &&
   "$python_bin" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$out/restart/audit.json"; then
  resume_flags "$out/formal"
  "${cmd[@]}" --stage formal --pilot "$out/restart/audit.json" --output "$out/formal" ${flags[@]+"${flags[@]}"}
fi
