#!/usr/bin/env python3
"""Recover only the independently parseable inventory from an interrupted transfer."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import zlib

PRIOR = Path("results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527/latest-status.json")
EXECUTOR = Path("configs/research/route-b/v193-step065a/formal-executor.json")
STAGES = ["chart", "contraction", "coordinates"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def evaluate(prefix, spec):
    payload = prefix.read_bytes()
    require(len(payload) == spec["retrieved_bytes"] < spec["origin_archive_bytes"],
            "Not the registered truncated transfer")
    require(sha256(payload).hexdigest() == spec["retrieved_prefix_sha256"], "Changed received bytes")
    decoder = zlib.decompressobj(31)
    raw = decoder.decompress(payload, 512*1024)
    require(not decoder.eof and not decoder.unconsumed_tail, "Unexpected gzip prefix")
    require(raw[:7] == b"status/" and raw[512:538].rstrip(b"\0") == b"status/status-capture.json",
            "Unexpected first tar entries")
    marker = b'"checkpoint_inventory": '
    start = raw.index(marker, 1024) + len(marker)
    end = raw.index(b',\n  "', start)
    inventory = json.loads(raw[start:end])
    cutoff = re.search(rb'"capture_cutoff_utc": "([^"]+)"', raw)[1].decode()
    require(cutoff == spec["capture_cutoff_utc"], "Capture time changed")
    plan = json.loads(EXECUTOR.read_text())
    roster = set(plan["centers"])
    require(len(roster) == 52 and set(inventory) <= roster, "Changed registered center roster")
    counts = Counter()
    stages = Counter()
    prior = json.loads(PRIOR.read_text())
    old = {r["center"]: r["receipt_sha256"] for r in prior["ledger"] if r["passed"] is not None}
    require(all(inventory.get(c,{}).get("receipt_sha256") == h for c,h in old.items()),
            "Prior terminal pointers changed")
    for center in sorted(roster):
        item = inventory.get(center)
        if item is None:
            counts["missing_from_committed_inventory"] += 1
            continue
        stage = item["completed_stages"]
        received = item["receipt_sha256"]
        require(stage == STAGES[:len(stage)], "Out-of-order stages at "+center)
        if received is not None:
            require(stage == STAGES and re.fullmatch(r"[0-9a-f]{64}", received),
                    "Invalid terminal pointer at "+center)
        counts["terminal" if received is not None else "in_progress" if stage else "no_committed_stage"] += 1
        stages.update(stage)
    return {
        "schema":"tdcii-v195-a800-inventory-partial-recovery-v1", "capture_cutoff_utc":cutoff,
        "archive_fully_verified":False, "retrieved_prefix_sha256":spec["retrieved_prefix_sha256"],
        "counts":dict(counts), "committed_stage_counts":dict(stages),
        "prior_terminal_pointers_matched":len(old),
        "new_terminal_pointers":sorted(c for c,x in inventory.items() if x["receipt_sha256"] and c not in old),
        "absent_committed_centers":sorted(roster-set(inventory)), "inventory":inventory,
        "expected_direction_witnesses_from_stage_count":stages["contraction"]*6,
        "expected_model_witnesses_from_terminal_count":counts["terminal"]*24,
        "pass_fail_counts_independently_recomputed":False, "formal_handoff_issued":False,
        "sealed_streams":plan["sealed_streams"], "legacy_sampling":plan["legacy_sampling"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.source, json.loads(args.transfer.read_text()))
    with args.out.open("x") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
