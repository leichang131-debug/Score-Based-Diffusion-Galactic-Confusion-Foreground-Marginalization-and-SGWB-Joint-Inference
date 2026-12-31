"""Replay v1.9.6 evidence without writing to the checkout or opening held streams."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def compare(a, b, path, approx=False):
    if type(a) is not type(b):
        raise ValueError(f"type mismatch at {path}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"key mismatch at {path}")
        for key in a:
            if path.startswith("tail_stream.") and key.startswith("cpu_"):
                continue
            compare(a[key], b[key], path + "." + key, approx)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}[{i}]", approx)
    elif approx and isinstance(a, float):
        if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-13):
            raise ValueError(f"float mismatch at {path}")
    elif a != b:
        raise ValueError(f"mismatch at {path}")


def main():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed file {name}")
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory() as work:
        for case in ("centres", "planning", "linear_checks", "tail_stream"):
            cmd = [sys.executable, "-B", str(HERE / (case + ".py"))]
            if case == "tail_stream":
                out = Path(work) / "tail.json"
                subprocess.run(cmd + ["--root", str(ROOT), "--out", str(out)],
                               cwd=ROOT, env=env, check=True)
                actual = json.loads(out.read_bytes())
            else:
                actual = json.loads(subprocess.check_output(cmd, cwd=ROOT, env=env))
            expected = json.loads((HERE / (case + ".json")).read_bytes())
            compare(expected, actual, case + ".result", case == "linear_checks")
            print(case, "OK", flush=True)


if __name__ == "__main__":
    main()
