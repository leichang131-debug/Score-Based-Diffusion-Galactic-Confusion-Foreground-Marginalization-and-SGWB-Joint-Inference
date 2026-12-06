#!/usr/bin/env python3
"""Preserve completed P6.6 attempts and their exact restart evidence."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np


def archive(work, output):
    output.mkdir(parents=True, exist_ok=True)
    index = {}
    for report in sorted(work.glob("*/*/audit.json")):
        data = json.loads(report.read_text())
        identity = data["identity"]
        key = "/".join(identity[k] for k in ("id", "cell", "method"))
        attempt = report.parent.parent.name
        dest = output / attempt / report.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("audit.json", "checkpoint.npz"):
            shutil.copy2(report.with_name(name), dest / name)
        index.setdefault(key, []).append(str(dest / "audit.json"))
        if identity["stage"] == "pilot":
            reference = work / attempt / "continuous/checkpoint.npz"
            with np.load(reference, allow_pickle=False) as a, np.load(dest / "checkpoint.npz", allow_pickle=False) as b:
                fields = [k for k in a.files if k != "wall_seconds"]
                for field in fields:
                    np.testing.assert_array_equal(a[field], b[field])
            replay = dest / "uninterrupted.npz"
            shutil.copy2(reference, replay)
            (dest / "replay.json").write_text(json.dumps({"equal_fields": fields}, indent=2)+"\n")
        proposal = work / f"{attempt}.json"
        if proposal.is_file():
            shutil.copy2(proposal, dest.parent / "proposal.json")
    for log in sorted(work.glob("*.log")):
        if log.stat().st_size:
            (output / "logs").mkdir(exist_ok=True)
            shutil.copy2(log, output / "logs" / log.with_suffix(".txt").name)
    (output / "attempt-index.json").write_text(json.dumps(index,indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    archive(args.work,args.output)
