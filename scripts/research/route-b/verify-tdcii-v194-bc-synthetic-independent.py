#!/usr/bin/env python3
"""Independently verify the B complete synthetic panel emitted by the readiness CLI."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from decimal import Decimal, localcontext


SOURCE, WHITE, ARITH, TOTAL = ("source_relative", "whitening_relative",
                              "arithmetic_relative", "total_relative")


def check(condition, label):
    if not condition:
        raise ValueError(label)


def raw(path, digest=None):
    content = path.read_bytes()
    value = hashlib.sha256(content).hexdigest()
    check(digest is None or digest == value, f"File digest differs: {path.name}")
    return json.loads(content), value


def interval(values, limits):
    bounds = {key: Decimal(values["limits"][key]) for key in limits}
    q = Decimal(values["q_lower"])
    ql, qh = map(Decimal, values["q_interval"])
    cl, ch = map(Decimal, values["cross_interval"])
    check(0 < q <= ql <= qh and cl <= ch and bounds[TOTAL] >= bounds[SOURCE] + bounds[WHITE] + bounds[ARITH],
          "Invalid exact source envelope")
    margin = q * bounds[TOTAL]
    return (ql + cl - margin, qh + ch + margin), all(bounds[key] <= limits[key] and bounds[key] >= 0 for key in limits)


def sign(interval):
    low, top = interval
    if low > 0:
        return "positive"
    if top < 0:
        return "negative"
    return "unresolved"


def independent(root, proto, index_hash):
    index, _ = raw(root / "index.json", index_hash)
    registration, _ = raw(root / "registration.json", index["registration_sha256"])
    bindings = {item["center"]: item["binding"] for item in registration["centers"]}
    limits = {key: Decimal(number) for key, number in proto["thresholds"].items()}
    rows = {}
    counts = Counter()
    for center_item in index["centers"]:
        center = center_item["center"]
        check(center not in rows, "Duplicate center")
        directory = root / center
        receipt, _ = raw(directory / "receipt.json", center_item["receipt_sha256"])
        check(receipt["center"] == center and receipt["binding"] == bindings[center], "Center binding differs")
        witness = {}
        prior = None
        for stage_row in receipt["stages"]:
            stage = stage_row["stage"]
            stage_entry, sha = raw(directory / (stage + ".json"), stage_row["sha256"])
            check(stage not in witness and stage_entry["binding"] == bindings[center]
                  and stage_entry["previous_stage_sha256"] == prior, "Stage binding differs")
            witness[stage], _ = raw(directory / (stage + "-witness.json"), stage_entry["witness_sha256"])
            prior = sha
        check(list(witness) == proto["b"]["stages"], "Stage order differs")
        direction_names = [item["model"] for item in witness["contraction"]["directions"]]
        check(len(direction_names) == len(set(direction_names)) == 6, "Direction denominator differs")
        old_passes, new_passes = [], []
        paths = set()
        for item in witness["coordinates"]["endpoints"]:
            key = item["model"], item["family"]
            check(key not in paths, "Duplicate endpoint")
            paths.add(key)
            original, old_pass = interval(item["original"], limits)
            candidate, accepted = interval(item["candidate"], limits)
            check(original[0] <= candidate[0] <= candidate[1] <= original[1], "Enclosure expands")
            if sign(candidate) == "unresolved":
                fallback = item["fallback"]
                check(fallback["evaluated_batches"] == 720, "Incomplete fallback")
                exact, fallback_passed = interval(fallback["exact"], limits)
                check(candidate[0] <= exact[0] <= exact[1] <= candidate[1]
                      and sign(exact) != "unresolved", "Exact fallback cannot resolve sign")
                candidate, accepted = exact, bool(accepted and fallback_passed)
                counts["resolved_fallbacks"] += 1
            new_passes.append(accepted)
            old_passes.append(old_pass)
            counts[sign(candidate)] += 1
        check(len(paths) == 24 and all(any((name, kind) in paths for name in direction_names)
                                       for kind in ("direction", "mixed", "diagonal", "full")), "Wrong endpoint family")
        check(receipt["original_pass"] is all(old_passes), "Original result differs")
        check(all(new_passes), "Synthetic supplemental numeric gate failed")
        rows[center] = receipt["original_pass"]
        counts["directions"] += len(direction_names)
        counts["models"] += len(paths)
    return {
        "independent_arithmetic": "Independent Decimal at precision 320, with independent hashing and lineage checks",
        "index_sha256": index_hash,
        "centers": len(rows),
        "directions": counts["directions"],
        "model_endpoints": counts["models"],
        "supplemental_signs": {k: counts[k] for k in ("positive", "negative", "unresolved")},
        "resolved_exact_fallbacks": counts["resolved_fallbacks"],
        "retained_original_failures": sorted(key for key, passed in rows.items() if not passed),
        "scope": "synthetic_complete_panel_only",
        "formal_handoff_issued": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    proto, pin = raw(args.protocol, "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7")
    with localcontext() as context:
        context.prec = 320
        result = independent(args.bundle, proto, args.index_sha256)
    requirements = {"centers": "centers", "directions": "directions", "model_endpoints": "model_endpoints",
                    "retained_original_failures": "original_failure_controls"}
    check(all(result[k] == proto["b"][v] for k, v in requirements.items()), "Frozen denominator differs")
    result["protocol_sha256"] = pin
    with args.out.open("x") as sink:
        json.dump(result, sink, indent=2, allow_nan=False)
        sink.write("\n")


if __name__ == "__main__":
    main()
