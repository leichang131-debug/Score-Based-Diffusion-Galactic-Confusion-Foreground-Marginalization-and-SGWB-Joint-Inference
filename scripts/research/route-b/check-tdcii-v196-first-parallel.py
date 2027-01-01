#!/usr/bin/env python3
"""Summarize signed receipts for the frozen first v1.9.6 execution batch."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

PLAN = Path("configs/research/route-b/v196-first-parallel/protocol.json")
RECEIPTS = Path("results/research/route-b/v196-first-parallel")
HANDOFF = Path("results/research/route-b/v195-step065a-a800-handoff/final/numerical-handoff.json")
PIN = "96682c80b036a428efb0a7e82107760a76edc3a586b9f581f1b0ed9421888590"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def report(repo, batch):
    plan = batch / PLAN
    check(sha(plan) == PIN, "Umbrella protocol changed")
    contract = load(plan)
    for name, digest in contract["pinned_sha256"].items():
        check(sha(repo / name) == digest, f"Changed parent input {name}")
    evidence = batch / RECEIPTS
    paths = {
        "handoff": repo / HANDOFF,
        "basis": evidence / "capacity/reachability.json",
        "basis_recount": evidence / "capacity/verification.json",
        "d2": evidence / "d2-round5/closeout.json",
        "d2_recount": evidence / "d2-round5/independent-audit.json",
        "cache": evidence / "cache/verification.json",
        "tail": evidence / "tail/cost-review.json",
    }
    receipts = {name: load(path) for name, path in paths.items()}
    keys = {name: sha(path) for name, path in paths.items()}
    handoff, basis, qp_check, d2, recount, cache, tail = (receipts[k] for k in paths)
    check(handoff["numerical_handoff_issued"]
          and handoff["coverage"]["terminal_centers_all_components_valid"] == 52
          and handoff["coverage"]["joint_directions_in_budget"] == 312
          and handoff["coverage"]["terminal_model_intervals_in_budget"] == 1248,
          "Incomplete .3/.4 numerical handoff")
    check(not handoff["formal_streams_opened"] and not basis["physical_held_streams_opened"]
          and not cache["held_streams_opened"] and tail["held"] == contract["held"],
          "Held streams changed")
    covered = set(basis["adjudicated_new_centres"])
    missing = set(basis["missing"])
    check(basis["registered_centres"] == 52 and not (covered & missing)
          and covered | missing == {f"a-{index:03d}" for index in range(52)}
          and covered == {"a-010", "a-012", "a-013", "a-040"}
          and not basis["physical_fit_admitted"], "Basis roster or scope")
    check(qp_check["rows_verified"] == 20 and qp_check["result_sha256"] == keys["basis"],
          "Independent reachability audit does not match")
    for center in sorted(covered):
        row = basis["controls"][center]
        artifact = evidence / "capacity" / (center + "-labels.npz")
        check(row["numerical_gate_pass"] and row["label_receipt"]["passed"] == 256
              and row["label_receipt"]["npz_sha256"] == sha(artifact), "Missing control labels")
    d2_state = d2["independent_synthetic_confirmation"]
    check(recount["passed"] and recount["closeout_sha256"] == keys["d2"]
          and recount["confirmation_opened"] == d2_state["opened"]
          and recount["development"]["updates"] == 10800,
          "Independent D2 audit does not match")
    check(not d2["D3_authorized"] and cache["preserved_D_bank_coverage"]["registered_plus_additional"] == 30
          and tail["historical_wall_reconciliation"]["timer_hashes_checked"] == 156,
          "Cache, tail or training scope differs")
    # This batch contains control labels and no signed physical fit / selection / retest release.
    # The two corresponding D3 requirements remain pending for that registered population.
    view = {
        "full_065a_3_and_4_signed": True,
        "independent_synthetic_candidate_confirmed": d2_state["opened"] and d2_state["passed"],
        "256_matching_axis_labels_and_joint_certificate": False,
        "disjoint_fit_selection_retest_manifest": False,
    }
    check(list(view) == contract["d3_admission"], "D3 conditions changed")
    return dict(schema="tdcii-v196-first-parallel-closeout-v1", protocol_sha256=PIN,
                inputs_sha256=keys, d3=view, may_start_d3=all(view.values()),
                basis_scope={"archived_centres":basis["registered_centres"],
                             "qualified_control_centres":basis["adjudicated_new_centres"],
                             "physical_fit_manifest_admitted":False},
                cache_same_chart_repair=cache["numerical_cache_coordinate_repair_pass"],
                c6_2a_admitted=cache["c6_2a_admitted"],
                physical_tail_cost_upper_certified=tail["all_cost_upper_certified"],
                development_b_admitted=tail["may_open_development_b"], held=contract["held"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--staged-batch", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = report(args.repo, args.staged_batch or args.repo)
    with args.out.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
