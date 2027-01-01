#!/usr/bin/env python3
"""Verify a trace receipt with Decimal and archived identity ledgers."""
import argparse
from decimal import Decimal, localcontext
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/research/route-b")
PIN = "a8d9477ce28559d87c11a5fd910a20cc8d5d4ab85ce6bf190df064fa7a39b0ab"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def matrix_ledgers(protocol, report):
    original = report["identity"]
    spec = protocol["search"]
    old = read(ROOT / "v1961-first-parallel/cache/history-identity.json")["nodes"]
    expected_rows = [(family, n) for family in spec["families"] for n in spec["nodes"]]
    actual_rows = [(row["family"], row["node"]) for row in original["rows"]]
    need(actual_rows == expected_rows, "Original matrix search roster changed")
    have_original = 0
    rechecked = 0
    for row in original["rows"]:
        family, node = row["family"], row["node"]
        pin = old[family][str(node)]
        need(row["expected_sha256"] == pin["expected"] and
             row["registered_original_basename"] == spec["families"][family]["file_template"].format(node=node),
             "Matrix identity changed")
        if row["reconstruction_sha256"]:
            rechecked += 1
            need(row["reconstruction_sha256"] == pin["actual"], "Prior reconstruction changed")
        need(row["reconstruction_matches_original"] == (row["reconstruction_sha256"] == pin["expected"]),
             "Wrong reconstruction match")
        local = sorted(k for k, q in original["candidates"].items() if q["sha256"] == pin["expected"])
        archived = [f"{item['archive']}::{member['member']}" for item in original["archive_metadata"]
                    for member in item.get("checked_sha256", []) if member["sha256"] == pin["expected"]]
        need(row["local_byte_exact_matches"] == local and row["archive_byte_exact_matches"] == archived,
             "Wrong local or archive match")
        have_original += bool(local or archived)
    need(rechecked == original["rehashed_prior_reconstructions"] and
         have_original == original["originals_recovered"] and not original["formal_history_gate_issued"],
         "Wrong identity decision")
    return rechecked, have_original


def independent_curvature(protocol, report):
    with np.load(ROOT / "v193-step062/solver-witness.npz", allow_pickle=False) as witness:
        steps = witness["steps"]
        roster = witness["near"]
        direct, lu = [witness[f"f395-0__dense__relative_{mode}"] for mode in ("cholesky", "lu")]
    with np.load(ROOT / "p66-tdcii-lc54/curvature.npz", allow_pickle=False) as witness:
        prior = witness["full_stable_reference"]
    nodes = [json.loads(line)["value"]["D"] for line in
             (ROOT / "v196-first-parallel/cache/raw/nodes.jsonl").read_text().splitlines()]
    r8 = {i["node"]:i["normalized_D"] for i in read(ROOT / "v1961-d2-round8/cache/receipt.json")["nodes"]}
    spec = protocol["curvature"]
    data = report["curvature"]
    cutoff = Decimal(str(spec["limit"]))
    largest = (Decimal("-1"), None)
    original_exceeds = 0
    r8_exceeds = 0
    with localcontext() as ctx:
        ctx.prec = 90
        case_rows = iter(data["original_rows"])
        r8_rows = iter(data["r8_open_template_rows"])
        for direction in range(spec["directions"]):
            for step, h in enumerate(steps):
                minus, plus = (int(x) for x in roster[direction, step])
                scale = Decimal.from_float(float(h)) ** -2
                for column in range(spec["historical_columns"]):
                    def apply(matrix):
                        x, y, z = (Decimal.from_float(float(matrix[i][column])) for i in (minus, plus, 0))
                        return scale * (x + y - 2*z)
                    reference = apply(direct)
                    norm = max(Decimal(1), abs(reference))
                    a = abs(apply(prior)-reference)/norm
                    b = abs(apply(lu)-reference)/norm
                    c = (apply(nodes)-reference)/norm
                    total = a+b+abs(c)
                    position = [direction, step, column]
                    row = next(case_rows)
                    got = [row["direction"], row["step_index"], row["observation"]]
                    check = {k:float(v) for k, v in (("legacy_abs",a),("lu_abs",b),("compared_abs",abs(c)),
                                                     ("compared_signed",c),("total",total))}
                    need(got == position and all(row[k] == v for k,v in check.items()) and
                         row["within_unchanged_gate"] == (total <= cutoff), "Historical row mismatch")
                    largest = max(largest, (total, position))
                    original_exceeds += total > cutoff
                    if position[:2] == spec["index"][:2]:
                        test = next(r8_rows)
                        r8_c = (apply(r8)-reference)/norm
                        r8_total = a+b+abs(r8_c)
                        need(test["observation"] == column and test["total"] == float(r8_total) and
                             test["within_unchanged_gate"] == (r8_total <= cutoff), "R8 row mismatch")
                        r8_exceeds += r8_total > cutoff
        need(next(case_rows, None) is None and next(r8_rows, None) is None,
             "Denominator of reference rows changed")
    want = dict(n=spec["directions"]*spec["steps"]*spec["historical_columns"], exceeds=original_exceeds,
                max_original_budget=float(largest[0]), max_row=largest[1])
    need(want == data["original_historical_templates"] and data["r8_open_template_exceeds"] == r8_exceeds and
         data["existing_historical_failure_retained"] and not data["formal_history_gate_issued"],
         "Original decision changed")
    return want, r8_exceeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "search", "curvature", "implementation", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    original, curved = read(args.search), read(args.curvature)
    impl = sha(args.implementation)
    need(sha(args.protocol) == PIN, "Trace protocol changed")
    for path, expected in protocol["frozen_inputs_sha256"].items():
        need(sha(path) == expected, f"Trace input changed: {path}")
    for report in (original, curved):
        need(report["protocol_sha256"] == PIN and report["implementation_sha256"] == impl and
             report["restrictions"] == protocol["scope"], "Receipt is not bound to expected inputs and scope")
    rechecked, recovered = matrix_ledgers(protocol, original)
    history, r8_exceeds = independent_curvature(protocol, curved)
    result = dict(protocol_sha256=PIN, search_sha256=sha(args.search),
                  curvature_sha256=sha(args.curvature), implementation_sha256=impl,
                  verification_sha256=sha(__file__),
                  candidate_file_count=len(original["identity"]["candidates"]),
                  rechecked_original_reconstructions=rechecked,
                  byte_identical_originals_recovered=recovered,
                  historical=history, r8_64_column_template_exceeds=r8_exceeds,
                  physical_reserved_streams_opened=False, formal_history_gate_issued=False)
    with args.out.open("x") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
