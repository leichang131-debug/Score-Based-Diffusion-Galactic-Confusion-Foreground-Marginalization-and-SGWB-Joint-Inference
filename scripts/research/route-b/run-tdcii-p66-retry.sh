#!/usr/bin/env bash
# Check numerical identity, qualify restart, and run only a registered budget.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: $0 TARGET ATTEMPT PROPOSAL" >&2
    exit 2
fi
key=$1
attempt=$2
proposal=$3
[[ "$key" =~ ^[GP]-(A-original|A-matched|B-linear|B-affine-VP|Hybrid)$ ]]
ev=${P66_EVIDENCE:-results/research/route-b/p66-tdcii}
py=${P66_PYTHON:-environments/taiji-sgwb-time-domain/.venv/bin/python}
workers=${P66_WORKERS:-4}
mkdir -p "$attempt"
cmd=("$py" "${P66_SAMPLER:-scripts/research/route-b/sample-tdcii-p66.py}"
     --observation "$ev/observation" --admission "$ev/admission.json"
     --receipt "$ev/targets/$key.json" --workers "$workers" --proposal "$proposal")

if [[ ! -f "$attempt/restart/audit.json" ]]; then
    reference=()
    [[ ! -f "$attempt/continuous/checkpoint.npz" ]] || reference=(--resume)
    "${cmd[@]}" --stage pilot --reference-run --output "$attempt/continuous" ${reference[@]+"${reference[@]}"}
    if [[ ! -f "$attempt/restart/checkpoint.npz" ]]; then
        split=$("$py" -c 'import json; print(json.load(open("configs/research/route-b/tdcii-p66-sampling.json"))["pilot_split"])')
        "${cmd[@]}" --stage pilot --stop-after "$split" --output "$attempt/restart"
    fi
    "${cmd[@]}" --stage pilot --resume --uninterrupted "$attempt/continuous/checkpoint.npz" --output "$attempt/restart"
fi
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$attempt/restart/audit.json"; then
    echo "Pilot gate failed; no formal run was admitted"
    exit 3
fi

formal=("${cmd[@]}" --stage formal --pilot "$attempt/restart/audit.json" --output "$attempt/formal")
if [[ -f "$attempt/formal-first-budget/audit.json" ]] &&
   cmp -s "$attempt/formal-first-budget/audit.json" "$attempt/formal/audit.json"; then
    "${formal[@]}" --resume --extend
elif [[ ! -f "$attempt/formal/audit.json" ]]; then
    resume=()
    [[ ! -f "$attempt/formal/checkpoint.npz" ]] || resume=(--resume)
    "${formal[@]}" ${resume[@]+"${resume[@]}"}
fi
"$py" - "$attempt" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys
p = Path(sys.argv[1]) / "formal"
audit = json.loads((p / "audit.json").read_text())
with (p / "checkpoint.npz").open("rb") as f:
    assert file_digest(f, "sha256").hexdigest() == audit["checkpoint_sha256"]
PY
if "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["extend_eligible"])' "$attempt/formal/audit.json"; then
    copy=$(mktemp -d "$attempt/.first-budget.XXXXXX")
    cp -p "$attempt/formal/"{audit.json,checkpoint.npz} "$copy/"
    if [[ ! -d "$attempt/formal-first-budget" ]]; then
        mv "$copy" "$attempt/formal-first-budget"
    else
        cmp "$copy/audit.json" "$attempt/formal-first-budget/audit.json"
        rm "$copy/"{audit.json,checkpoint.npz}
        rmdir "$copy"
    fi
    "${formal[@]}" --resume --extend
fi
"$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$attempt/formal/audit.json"
