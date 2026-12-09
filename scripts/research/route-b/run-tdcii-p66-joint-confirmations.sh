#!/usr/bin/env bash
# Run both frozen confirmation streams after the chosen production pass.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: $0 TARGET ATTEMPT" >&2
    exit 2
fi
key=$1
attempt=$2
py=${P66_PYTHON:-environments/taiji-sgwb-time-domain/.venv/bin/python}
ev=${P66_EVIDENCE:-results/research/route-b/p66-tdcii}
export P66_RNG_PLAN="$attempt/rng-plan.json"
verify=("$py" scripts/research/route-b/verify-tdcii-p66-retry.py
        --admission "$ev/admission.json" --target "$ev/targets/$key.json"
        --observation "$ev/observation" --proposal "$attempt/proposal.json" --rng-plan "$P66_RNG_PLAN")
"${verify[@]}" --stream production --audit "$attempt/formal/audit.json"
"$py" - "$attempt/formal/audit.json" <<'PY'
from sys import argv
from sgwb_diffusion.inference.p66_evidence import require_receipt
if not require_receipt(argv[1])["passed"]:
    raise SystemExit("Production failed. Confirmation is not admitted.")
PY
for stream in confirm-1 confirm-2; do
    run="$attempt/$stream"
    mkdir -p "$run"
    for stage in continuous restart; do
        for path in "$attempt/$stage/"*; do
            [[ -f "$path" ]] || continue
            dest="$run/$stage/${path##*/}"
            mkdir -p "$run/$stage"
            if [[ -f "$dest" ]]; then cmp "$path" "$dest"; else cp -p "$path" "$dest"; fi
        done
    done
    if P66_STREAM="$stream" bash scripts/research/route-b/run-tdcii-p66-retry.sh \
            "$key" "$run" "$attempt/proposal.json"; then
        printf '0\n' > "$run/exit-status"
    else
        rc=$?
        printf '%s\n' "$rc" > "$run/exit-status"
        # A completed formal failure has a receipt and belongs in the final comparison.
        [[ -f "$run/formal/verification-receipt.json" ]] || exit "$rc"
    fi
done
"$py" scripts/research/route-b/verify-tdcii-p66-joint-confirmation.py \
    "$attempt" --output "$attempt/independent-confirmation.json"
