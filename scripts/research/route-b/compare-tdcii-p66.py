#!/usr/bin/env python3
"""Compare accepted P6.6 slots on shared observations with explicit denominators."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from sgwb_diffusion.inference.p66_evidence import digest, require_receipt


def compare(ledger, matrix, development_id, proposal_priority=None):
    proposal_priority = proposal_priority or {}
    primary = matrix["acceptance"]["metrics"]["primary_parameters"]
    order = matrix["prior"]["parameter_order"]
    by_cell = defaultdict(dict)
    formal_passed = 0
    development_passed = 0
    for slot in ledger["slots"]:
        group, law, method = slot["key"].split("/")
        accepted = [x for x in slot["attempts"] if x["stage"] == "formal" and x["passed"]
                    and not x.get("stream", "legacy").startswith("confirm-")]
        if not accepted:
            continue
        for row in accepted:
            if not row.get("audit_path") or not row.get("verification_receipt_sha256"):
                raise ValueError(f"Regenerate the ledger with independent receipts for {slot['key']}")
            path = Path(row["audit_path"])
            receipt = require_receipt(path)
            identity = receipt["identity"]
            if (not receipt["passed"] or receipt["stage"] != "formal"
                    or [identity[k] for k in ("id", "cell", "method")] != [group, law, method]
                    or identity.get("rng_plan", {}).get("purpose", "legacy") != row.get("stream")
                    or receipt["audit_sha256"] != row["audit_sha256"]
                    or receipt["checkpoint_sha256"] != row["checkpoint_sha256"]
                    or identity["proposal_sha256"] != row["proposal_sha256"]
                    or digest(path.with_name("verification-receipt.json")) != row["verification_receipt_sha256"]):
                raise ValueError(f"Ledger does not match the independent receipt for {slot['key']}")
        formal_passed += 1
        if group == development_id:
            development_passed += 1
            continue
        if len(accepted) > 1:
            priority = proposal_priority.get(slot["key"], [])
            shas = [row["proposal_sha256"] for row in accepted]
            if len(set(shas)) != len(shas) or not set(shas) <= set(priority):
                raise ValueError(f"Select a single registered final fit for {slot['key']}")
            accepted.sort(key=lambda row: priority.index(row["proposal_sha256"]))
        by_cell[law, method][group] = accepted[0]

    records = []
    methods = list(matrix["cells"]["G"]["methods"])
    name_pairs = list(zip(methods, methods[1:]))
    for contrast in (("A-matched", "B-linear"), ("A-original", "Hybrid")):
        if contrast not in name_pairs:
            name_pairs.append(contrast)
    for law in ("G", "P"):
        for left, right in name_pairs:
            a, b = by_cell[law, left], by_cell[law, right]
            groups = sorted(set(a) & set(b))
            parameters = {}
            for name in order:
                i = order.index(name)
                def values(metric):
                    return [float(b[g][metric][i])-float(a[g][metric][i]) for g in groups]

                parameters[name] = {
                    "median_shift_delta": values("signed_median_error"),
                    "absolute_error_delta": values("absolute_median_error"),
                    "interval_width_68_delta": values("width_68"),
                    "interval_width_95_delta": values("width_95"),
                    "rmse": [float(np.sqrt(np.mean([v[g]["signed_median_error"][i]**2 for g in groups])))
                             for v in (a,b)] if groups else [None,None],
                    "included_68": [sum(bool(v[g]["inside_68"][i]) for g in groups) for v in (a,b)],
                    "included_95": [sum(bool(v[g]["inside_95"][i]) for g in groups) for v in (a,b)],
                }
            records.append(dict(law=law, methods=[left,right], paired_ids=groups, valid_pairs=len(groups),
                                planned_pairs=matrix["cohorts"]["gp_development"]["count"]-1, parameters=parameters))
    return dict(formal_passed=formal_passed, historical_development_passed=development_passed,
                formal_failed=ledger["formal_failed"], formal_pending=ledger["formal_pending"],
                primary_parameter_order=primary, pairs=records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger","matrix","output"):
        cli.add_argument(f"--{key}",type=Path,required=True)
    cli.add_argument("--development-id",default="tdcii-p6-gp-development-000000")
    cli.add_argument("--proposal-priority", type=Path)
    a = cli.parse_args()
    priority = json.loads(a.proposal_priority.read_text()) if a.proposal_priority else None
    result = compare(json.loads(a.ledger.read_text()), json.loads(a.matrix.read_text()), a.development_id, priority)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
