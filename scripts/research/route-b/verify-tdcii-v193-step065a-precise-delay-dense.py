#!/usr/bin/env python3
"""Bind the historical dense reference replay to authenticated precise-delay banks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

PLAN = Path("configs/research/route-b/v193-step065a/high-precision-delay-repair.json")
HELPER = Path("scripts/research/route-b/verify-tdcii-v193-step065a-rebuilt-dense-anchors.py")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    pinned = plan["pinned_files"]
    require(not args.out.exists() and plan["new_observation_draws"] == 0
            and not plan["held_out_physical_confirmation_opened"], "Invalid replay scope or output")
    require(digest(HELPER) == pinned[HELPER.as_posix()], "Historical solver changed")
    bank_hashes = []
    plan_sha = digest(PLAN)
    for bank, label in ((args.source, "A"), (args.reference, "B")):
        path = bank/"source-bank.json"
        manifest = json.loads(path.read_text())
        require(manifest["stable_response_protocol_sha256"] == plan_sha
                and manifest["stable_response_copy"] == label
                and not manifest["original_custody_gate_passed"], "Incorrect precise-delay bank")
        bank_hashes.append(digest(path))
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        receipt = Path(tmp)/"dense.json"
        runpy.run_path(str(HELPER))["run"](args.source, args.reference, receipt)
        result = json.loads(receipt.read_text())
    result["delay_protocol_sha256"] = plan_sha
    result["A_manifest_sha256"], result["B_manifest_sha256"] = bank_hashes
    result["runner_sha256"] = digest(Path(__file__))
    result["held_out_physical_confirmation_opened"] = False
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write(chr(10))


if __name__ == "__main__":
    main()
