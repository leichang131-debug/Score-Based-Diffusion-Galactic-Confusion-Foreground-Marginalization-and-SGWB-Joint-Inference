#!/bin/zsh
set -euo pipefail
repo_dir=${1:?repo}
runtime_dir=${2:?source runtime}
formal_dir=${3:?formal runtime}
sheets_dir=${4:?control sheets}
mode=${5:?mode}
lane=${6:-}
cd "$repo_dir"
export PYTHONPATH="runs/research/route-b/p6-tdcii/p6.5/diagnostics-site:src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator:environments/triangle-gb/.venv/lib/python3.11/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=1
python_exe="../.python-runtimes/cpython-3.11.14-macos-aarch64-none/bin/python3.11"
plan="configs/research/route-b/v193-step065a/formal-executor.json"
evidence="results/research/route-b/v193-step065a-formal-execution"
route="scripts/research/route-b"
common=(--plan "$plan" --bank "$runtime_dir/primary" --control-runtime "$runtime_dir" --reference-sheets "$sheets_dir")
case "$mode" in
  pilot)
    exec /usr/bin/caffeinate -is "$python_exe" "$route/exercise-tdcii-v193-step065a-formal-resume.py" "${common[@]}" --out "$formal_dir/pilot"
    ;;
  production)
    case "$lane" in 0|1) ;; *) exit 2 ;; esac
    IFS=" " read -rA centers <<< "$("$python_exe" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["production_lanes"][int(sys.argv[2])])' "$plan" "$lane")"
    [[ "${#centers[@]}" == 26 ]]
    exec /usr/bin/caffeinate -is "$python_exe" "$route/run-tdcii-v193-step065a-development-executor.py" "${common[@]}" --mode production --center "${centers[@]}" --out "$formal_dir/production/worker-$lane" --resume-evidence "$evidence/admission.json"
    ;;
  *) exit 2 ;;
esac
