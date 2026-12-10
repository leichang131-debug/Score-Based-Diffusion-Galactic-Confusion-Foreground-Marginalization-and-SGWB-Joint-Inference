set -euo pipefail
prev=$1
a=$2
while [[ ! -f "$prev/exit-status" ]]; do
    kill -0 "$(cat "$prev/runner.pid")" 2>/dev/null || exit 4
    sleep 20
done
python3 - "$prev" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
r=json.loads((p/'restart/verification-receipt.json').read_text())
if (p/'exit-status').read_text().strip()!='3' or r['passed'] or r['minimum_crossings']['-2.95']>=2:
    raise SystemExit('v4 deferred: v3 did not fail the registered crossing gate')
PY
exec bash "$a/launch.sh"
