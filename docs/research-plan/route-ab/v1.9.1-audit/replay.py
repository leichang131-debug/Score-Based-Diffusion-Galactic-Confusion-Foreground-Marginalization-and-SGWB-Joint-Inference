"""Recompute the retrospective v1.9.1 results without overwriting the archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STEPS = ("audit_archive", "audit_dev", "verify_phases", "tensor", "check_tensor",
         "fold_projections", "figure", "contrast")
PRODUCTS = ("archive.json", "quadrature.json", "tensor_unit.json", "loo.csv",
            "own_axes.csv", "score_variances.csv", "tensor.csv", "fit_contracted.csv",
            "fold_projections.csv", "rotation.png", "targets.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New empty path outside the repository")
    args = parser.parse_args()
    out = args.output.resolve()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run without -O and unset PYTHONOPTIMIZE")
    if not Path("results/research/route-b/v19-step02/cumulants.npz").is_file():
        parser.error("Run from the repository root")
    if out.is_relative_to(Path.cwd().resolve()):
        parser.error("Choose a fresh path outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    for name in (*STEPS, "fit_contracted"):
        shutil.copyfile(ROOT / f"{name}.py", out / f"{name}.py")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MPLCONFIGDIR=str(out / "mpl"))
    timings = {}

    def run(source, *arguments):
        start = time.monotonic()
        subprocess.run([sys.executable, "-B", str(source), *arguments], env=env, check=True)
        timings[source.stem] = round(time.monotonic()-start, 3)

    for name in STEPS:
        run(out / f"{name}.py")
    run(ROOT / "verify.py", "--data-dir", str(out))
    hashes = {}
    for name in PRODUCTS:
        data = (out / name).read_bytes()
        if name.endswith(".csv"):
            data = data.replace(b"\r\n", b"\n")
            (out / name).write_bytes(data)
        hashes[name] = dict(sha256=hashlib.sha256(data).hexdigest(),
                            matches_archive_bytes=data == (ROOT / name).read_bytes())
    receipt = dict(scope="Historical replay only, no new evaluation, training or chains",
                   checks="verify.py --data-dir passed", seconds=timings,
                   python=sys.version.split()[0], files=hashes)
    (out / "replay.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print("PASS", out / "replay.json")


if __name__ == "__main__":
    main()
