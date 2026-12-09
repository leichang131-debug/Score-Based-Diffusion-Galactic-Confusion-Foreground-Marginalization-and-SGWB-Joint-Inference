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
stream=${P66_STREAM:-production}
rng=()
if [[ -n "${P66_RNG_PLAN:-}" ]]; then
    rng=(--rng-plan "$P66_RNG_PLAN")
elif [[ ! -f "$attempt/restart/checkpoint.npz" ]]; then
    echo "Set P66_RNG_PLAN for a new attempt" >&2
    exit 2
fi
mkdir -p "$attempt"
cmd=("$py" "${P66_SAMPLER:-scripts/research/route-b/sample-tdcii-p66.py}"
     --observation "$ev/observation" --admission "$ev/admission.json"
     --receipt "$ev/targets/$key.json" --workers "$workers" --proposal "$proposal"
     --stream "$stream" ${rng[@]+"${rng[@]}"})
verify=("$py" scripts/research/route-b/verify-tdcii-p66-retry.py --admission "$ev/admission.json"
        --target "$ev/targets/$key.json" --observation "$ev/observation" --proposal "$proposal"
        --sampler "${P66_VERIFICATION_SAMPLER:-${P66_SAMPLER:-scripts/research/route-b/sample-tdcii-p66.py}}" --stream "$stream"
        ${rng[@]+"${rng[@]}"})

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
"${verify[@]}" --audit "$attempt/restart/audit.json"
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$attempt/restart/audit.json"; then
    echo "Pilot gate failed; no formal run was admitted"
    exit 3
fi

formal=("${cmd[@]}" --stage formal --pilot "$attempt/restart/audit.json" --output "$attempt/formal")
if [[ -f "$attempt/formal-first-budget/audit.json" ]] &&
   cmp -s "$attempt/formal-first-budget/audit.json" "$attempt/formal/audit.json"; then
    "${verify[@]}" --audit "$attempt/formal-first-budget/audit.json"
    "${formal[@]}" --resume --extend
elif [[ ! -f "$attempt/formal/audit.json" ]]; then
    resume=()
    [[ ! -f "$attempt/formal/checkpoint.npz" ]] || resume=(--resume)
    "${formal[@]}" ${resume[@]+"${resume[@]}"}
fi
"${verify[@]}" --audit "$attempt/formal/audit.json"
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
    "${verify[@]}" --audit "$attempt/formal-first-budget/audit.json"
    "${formal[@]}" --resume --extend
    "${verify[@]}" --audit "$attempt/formal/audit.json"
fi
"$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$attempt/formal/audit.json"
