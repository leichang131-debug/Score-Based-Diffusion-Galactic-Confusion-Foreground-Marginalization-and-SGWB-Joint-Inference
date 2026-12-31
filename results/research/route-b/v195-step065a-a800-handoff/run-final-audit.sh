#!/usr/bin/env bash
# Run next to original A800 production. Everything written stays in the audit tree.
set -euo pipefail
if [[ $# != 3 ]]; then
  printf 'Usage: %s AUDIT_REPO ORIGINAL_PRODUCTION OUTPUT_ROOT\n' "$0" >&2
  exit 2
fi
audit_repo=$1
production=$2
output=$3
audit_python=${AUDIT_PYTHON:-python3.12}
cd "$audit_repo"
export PYTHONPATH="$PWD/scripts/research/route-b:$PWD/scripts/research/route-a:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
script_dir=scripts/research/route-b
prior=results/research/route-b/v194-step065a-joint-whitening-followup

# Require terminal receipts and a balanced start/exit journal in each lane.
# The frozen verifier subsequently checks all journal contents and timings.
ready() {
  "$audit_python" -B - "$production" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
for parity in range(2):
    lane = root / f"worker-{parity}"
    if not all((lane / f"a-{i:03d}" / "receipt.json").is_file() for i in range(parity, 52, 2)):
        sys.exit(1)
    try:
        rows = [json.loads(row) for row in (lane / "invocations.jsonl").read_text().splitlines()]
    except (ValueError, OSError):
        sys.exit(1)
    active = set()
    for row in rows:
        if row["event"] == "start":
            active.add(row["pid"])
        elif row["event"] == "exit":
            active.discard(row["pid"])
    if not rows or rows[-1]["event"] != "exit" or active:
        sys.exit(1)
PY
}

while ! ready; do
  sleep 20
done
printf '%s 52 terminal receipts and exit records observed\n' "$(date -u +%FT%TZ)"
audit="$output/evidence"
mkdir "$audit"
nice -n 16 ionice -c 3 "$audit_python" -B "$script_dir/audit-tdcii-v194-step065a-compact-status.py" \
  collect --production "$production" --out "$audit/status"
"$audit_python" -B "$script_dir/audit-tdcii-v194-step065a-compact-status.py" \
  replay --bundle "$audit/status" --out "$audit/latest-status.json"
mkdir "$audit/local-replays"
for center in a-008 a-022; do
  cp -R "$prior/original-replays/$center/local-replays/$center" "$audit/local-replays/"
done
"$audit_python" -B "$script_dir/merge-tdcii-v194-step065a-archive-proofs.py" \
  --status "$audit/status/status-capture.json" --registration "$prior/compact-registration.json" \
  --outputs "$prior/original-replays" --out "$audit/matrix-proof.json"
nice -n 16 ionice -c 3 "$audit_python" -B "$script_dir/audit-tdcii-v194-step065a-joint-status.py" \
  --bundle "$audit/status" --replayed-status "$audit/latest-status.json" \
  --local-replays "$audit/local-replays" --matrix-proof "$audit/matrix-proof.json" --out "$audit/latest-joint.json"
snapshot_pin=$(sha256sum "$audit/status/status-capture.json" | cut -d ' ' -f1)
nice -n 16 ionice -c 3 "$audit_python" -B "$script_dir/verify-tdcii-v195-step065a-actual-handoff.py" preflight \
  --evidence "$audit" --snapshot-sha256 "$snapshot_pin" --out "$output/preflight.json"
# Publish a transport pack even if original-byte checks find a blocker.
tar -C "$audit" -czf "$output/evidence.tar.gz.part" status latest-status.json latest-joint.json matrix-proof.json local-replays
mv "$output/evidence.tar.gz.part" "$output/evidence.tar.gz"
sha256sum "$output/evidence.tar.gz" "$output/preflight.json" > "$output/compact.sha256"
wc -c "$output/evidence.tar.gz"
printf '%s starting independent origin-byte rehash\n' "$(date -u +%FT%TZ)"
args=()
for ((i=0;i<52;i++)); do
  printf -v center 'a-%03d' "$i"
  args+=(--center "$center")
done
nice -n 16 ionice -c 3 "$audit_python" -B "$script_dir/verify-tdcii-v194-step065a-origin-stages.py" \
  --production "$production" --snapshot "$audit/status" "${args[@]}" > "$output/origin-rehash.json.part"
mv "$output/origin-rehash.json.part" "$output/origin-rehash.json"
origin_pin=$(sha256sum "$output/origin-rehash.json" | cut -d ' ' -f1)
printf '%s starting complete numerical handoff audit\n' "$(date -u +%FT%TZ)"
nice -n 16 ionice -c 3 "$audit_python" -B "$script_dir/verify-tdcii-v195-step065a-actual-handoff.py" complete \
  --evidence "$audit" --snapshot-sha256 "$snapshot_pin" --production "$production" \
  --origin-rehash "$output/origin-rehash.json" --origin-rehash-sha256 "$origin_pin" \
  --out "$output/numerical-handoff.json"
sha256sum "$output/evidence.tar.gz" "$output/preflight.json" "$output/origin-rehash.json" \
  "$output/numerical-handoff.json" > "$output/complete.sha256"
printf '%s numerical handoff audit finished\n' "$(date -u +%FT%TZ)"
