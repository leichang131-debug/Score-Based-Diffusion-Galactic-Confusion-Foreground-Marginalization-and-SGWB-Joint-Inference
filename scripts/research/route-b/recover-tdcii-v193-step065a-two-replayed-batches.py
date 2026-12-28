#!/usr/bin/env python3
"""Preserve the two legacy-rendered batches whose bytes match the old SHA."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

import numpy as np

CONFIG = Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
ARCHIVE = Path("results/research/route-b/v193-step063/source-bank.json")
LEGACY = Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")
FIXED = (51, 163)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy-replay-receipt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    plan = json.loads(CONFIG.read_text())
    history = json.loads(args.legacy_replay_receipt.read_text())
    require(history["protocol_sha256"] == digest(CONFIG)
            and not history["original_sha256_gate_passed"]
            and not history["held_out_physical_confirmation_opened"], "Wrong historical replay")
    records = json.loads(ARCHIVE.read_text())["coefficient_files"]
    require(digest(ARCHIVE) == plan["pinned_files"][str(ARCHIVE)]
            and digest(LEGACY) == plan["pinned_files"][str(LEGACY)], "Input archive changed")
    frozen = {records[i]["file"]: records[i]["sha256"] for i in FIXED}
    matching = {b["file"]: b["original_sha256"] for p in history["bands"] for b in p["batch_records"]
                if not b["original_available"] and b["replay_sha256_matches_archive"]}
    require(frozen == matching, "Reselected matching historical batches")
    args.out.mkdir(parents=True, exist_ok=False)
    context, core, model, dim, bins, _, ids, _, _ = runpy.run_path(str(LEGACY))["layout_setup"]()
    renderer = core["coefficient_batches"]
    renderer.__globals__["DIM"] = dim
    verified = []
    for i, (band, rows, cols, pos, neg) in enumerate(renderer(context, model, np.arange(len(bins)))):
        if i not in FIXED:
            continue
        cosine, sine = (core["pack"](x).reshape(len(rows), -1) for x in (pos + neg, 1j*(pos - neg)))
        archive = records[i]
        require(band == archive["band_index"] and len(rows) == archive["count"], "Changed batch shape")
        buffer = BytesIO()
        np.savez(buffer, columns=cols, source_rows=rows, source_ids=ids[rows], cosine=cosine, sine=sine)
        require(sha256(buffer.getbuffer()).hexdigest() == archive["sha256"], "Replay bytes changed")
        target = args.out/Path(archive["file"]).name
        target.write_bytes(buffer.getbuffer())
        require(digest(target) == archive["sha256"], "Persisted legacy bytes changed")
        verified.append(archive)
        if i == FIXED[-1]:
            break
    require(len(verified) == 2, "Incomplete historical output")
    receipt = {
        "schema": "tdcii-v193-step065a-separate-replayed-original-payloads-v1",
        "protocol_sha256": digest(CONFIG),
        "prior_replay_sha256": digest(args.legacy_replay_receipt),
        "runner_sha256": digest(Path(__file__)),
        "matched_records": verified,
        "inserted_into_registered_source_banks": False,
        "original_sha256_gate_passed": False,
        "held_out_physical_confirmation_opened": False,
        "new_observation_draws": 0,
    }
    (args.out/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
