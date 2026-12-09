#!/usr/bin/env python3
"""Preserve completed P6.6 attempts and their exact restart evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


def archive(work, output):
    output.mkdir(parents=True, exist_ok=True)
    index = {}
    for report in sorted(work.glob("*/*/audit.json")):
        audit = report.read_bytes()
        data = json.loads(audit)
        identity = data["identity"]
        key = "/".join(identity[k] for k in ("id", "cell", "method"))
        attempt = report.parent.parent.name
        checkpoint_path = report.with_name("checkpoint.npz")
        if not checkpoint_path.is_file():
            continue  # A remote audit may arrive before the chain transfer finishes.
        checkpoint = checkpoint_path.read_bytes()
        if sha256(checkpoint).hexdigest() != data["checkpoint_sha256"]:
            first = report.parent.parent / "formal-first-budget" / "audit.json"
            if report.parent.name == "formal" and data["extend_eligible"] and first.is_file():
                if first.read_bytes() == report.read_bytes():
                    continue  # The extension updates its checkpoint before its final audit.
                if json.loads(report.read_bytes())["checkpoint_sha256"] != data["checkpoint_sha256"]:
                    continue  # The final audit was written during this snapshot.
            raise ValueError(f"Checkpoint does not match audit: {report}")
        dest = output / attempt / report.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "audit.json").write_bytes(audit)
        (dest / "checkpoint.npz").write_bytes(checkpoint)
        receipt = report.with_name("verification-receipt.json")
        if receipt.is_file():
            shutil.copy2(receipt, dest / receipt.name)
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
