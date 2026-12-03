#!/usr/bin/env python3
"""Stage only the frozen first validation pair and selected checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = Path("results/research/route-b/p5-tdcii-validation-timing")
COHORT = Path("runs/route-b/tdcii-p5-cohort-64-16")
MATRIX = Path("results/research/route-b/p5-tdcii-likelihood-matrix/matrix.json")
HANDOFF = Path("results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json")


def read(path):
    return json.loads((ROOT/path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    matrix, handoff, selection = map(read, (MATRIX, HANDOFF, EVIDENCE/"validation.json"))
    smoke, = [row for row in matrix["observations"] if row["smoke"]]
    files = [
        *(p.relative_to(ROOT) for p in (ROOT/"src/sgwb_diffusion").rglob("*.py")),
        *(Path("scripts/research/route-b")/name for name in (
            "run-tdcii-p5-validation-timing.py", "train-tdcii-p5-physical-smoke.py",
            "monitor-tdcii-p5-gpu-timing.py")),
        *(Path("configs/research/route-b")/name for name in (
            "tdcii-p5-validation-timing.json", "tdcii-p5-physical-training-smoke.json")),
        Path("configs/research/shared/parameters.json"), MATRIX, HANDOFF,
        EVIDENCE/"validation.json",
        *(EVIDENCE/r["path"] for r in selection["selected"].values()),
        *map(Path, handoff["observation"]["paths"].values()),
        COHORT/"fit-manifest.json", COHORT/"whitening-frequency.npz", COHORT/smoke["archive"],
    ]
    expected = {COHORT/smoke["archive"]: smoke["sha256"],
                COHORT/"fit-manifest.json": matrix["fit_manifest_sha256"],
                COHORT/"whitening-frequency.npz": matrix["whitening_file_sha256"]}
    expected.update({EVIDENCE/r["path"]: r["weights_sha256"] for r in selection["selected"].values()})
    args.output.mkdir(parents=True, exist_ok=False)
    entries = []
    for path in sorted(set(files)):
        if path.is_absolute() or ".." in path.parts or "locked_test" in path.parts:
            raise ValueError(f"Invalid timing input: {path}")
        target = args.output/path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/path, target)
        checksum = sha256(target.read_bytes()).hexdigest()
        if path in expected and checksum != expected[path]:
            raise ValueError(f"Frozen timing file changed: {path}")
        entries.append(f"{checksum}  {path.as_posix()}")
    (args.output/"SHA256SUMS").write_text("\n".join(entries)+"\n")
    print(f"Staged {len(entries)} verified inputs")


if __name__ == "__main__":
    main()
