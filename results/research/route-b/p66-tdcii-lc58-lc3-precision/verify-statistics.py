#!/usr/bin/env python3
"""Replay the independently registered LC3 precision retest from archived scores."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy

import numpy as np


ROUTE_B = Path("results/research/route-b")
ORIGINAL_PLAN = ROUTE_B / "p66-tdcii-lc58-prep/confirmation-plan.json"
ORIGINAL_REPORT = ROUTE_B / "p66-tdcii-lc58-lc3"
ORIGINAL_SCORES = ORIGINAL_REPORT / "lc3/lc3-scores.npz"
REPLAY = runpy.run_path(str(ORIGINAL_REPORT / "verify-statistics.py"))
require, sha256, is_sha256 = (REPLAY[k] for k in ("require", "sha256", "is_sha256"))
STATUSES = REPLAY["STATUSES"]
FOLLOWUP_PLAN_SHA256 = "9782ca2aac2a6b74c7dde0b467b66c842ce00ab3cc259630557c7531bb146e45"


def load_json(path):
    return json.loads(path.read_text())


def original_targets(scores_path):
    old = load_json(ORIGINAL_REPORT / "acceptance.json")
    require(old["independent_replay_passed"] and not old["lc3_passed"], "Original LC3 verdict mismatch")
    require(old["lc3_scores_sha256"] == sha256(scores_path), "Original formal score SHA-256 mismatch")
    original_failures = old["nonpassing_tests"]
    require(len(original_failures) == 2 and all(
        row["status"] == "insufficient_evidence" and row["nonpassing_reasons"] == ["buffered_halfwidth"]
        and row["center"] == 3 and row["law"] == "G" and row["direction"] == "acc_ast"
        for row in original_failures), "Target is not the frozen pair of original precision misses")
    with np.load(scores_path, allow_pickle=False) as source:
        old_ids = {
            str(value) for key in source.files if key.endswith("/observation_hash")
            for value in source[key]
        }
    require(len(old_ids) == 19200, "Original LC3 cohort mismatch")
    return old_ids, {row["seed"] for row in original_failures}


def frozen_inputs(plan_path, scores_path, receipt_path, seed_set):
    plan, receipt = load_json(plan_path), load_json(receipt_path)
    result = receipt["result"]
    require(sha256(plan_path) == FOLLOWUP_PLAN_SHA256, "Follow-up preregistration SHA-256 mismatch")
    for name, expected in plan["hashes"].items():
        require(sha256(Path(name)) == expected, f"Pinned input changed: {name}")
    original = load_json(ORIGINAL_PLAN)
    require(sha256(ORIGINAL_PLAN) == REPLAY["PLAN_SHA256"], "Original frozen LC3 plan mismatch")
    n, center, law, direction = (plan[k] for k in ("n", "center", "law", "direction"))
    seeds = tuple(plan["seeds"])
    require((center, law, direction, plan["direction_index"]) == (3, "G", "acc_ast", 1)
            and original["direction_names"][1] == direction and len(seeds) == len(seed_set) == 2
            and set(seeds) == seed_set == {int(k) for k in original["weights"]["physical"]},
            "Follow-up changed the original two-test target")
    require(plan["thresholds"] == original["thresholds"]
            and plan["alpha_family"] == original["alpha_family"] == .05
            and plan["reference_family_size"] == original["formal_family_size"] == 48,
            "Follow-up changed v1.8 thresholds or family adjustment")
    require(n == 3200 and result["n"] == n, "Fixed larger denominator mismatch")
    require(type(plan["namespace"]) is int and plan["namespace"] not in
            {*original["namespace"].values(), original["historical_sealed_namespace"]},
            "Follow-up random namespace overlaps the original plan")
    require(receipt.get("error") is None and receipt["bindings"]["plan_sha256"] == sha256(plan_path),
            "Unbound or failed follow-up receipt")
    require(receipt["artifacts"][scores_path.name] == sha256(scores_path), "Retest score archive changed")

    block_size = original["streaming"]["chunk_rows"]
    blocks = {f"{center}-{law}-{start:05d}-{min(start + block_size, n):05d}"
              for start in range(0, n, block_size)}
    block_count = len(blocks)
    require(block_size == plan["chunk_rows"] == 512 and block_count == 7, "Wrong new block plan")
    inputs, outputs = (receipt["bindings"][k] for k in ("chunk_receipts", "score_receipts"))
    require(set(inputs) == set(outputs) == blocks
            and all(len(set(group.values())) == block_count and
                    all(is_sha256(sha) for sha in group.values()) for group in (inputs, outputs)),
            "Incomplete or invalid block bindings")
    require(receipt["bindings"]["original_lc3"] ==
            sha256(ORIGINAL_REPORT / "lc3/receipt.json"),
            "Original LC3 receipt binding changed")
    require(result["namespace"] == plan["namespace"] and
            result["p66_long_chains_paused"] and not result["lc4_executed"],
            "Follow-up receipt declared unauthorized scope")
    require(set(result["fingerprint_overlap"]) == {"observation_hash", "noise_hash", "foreground_hash"}
            and all(counts == {"original": 0, "rehearsal": 0}
                    for counts in result["fingerprint_overlap"].values()),
            "Follow-up generation fingerprint overlap")
    return plan, result, receipt, block_count


def replay_ode(witnesses, ids):
    roles, failures, errors, terminals = {}, [], [], []
    for row in witnesses:
        replica, role = row["replicate"], row["role"]
        require(0 <= replica < len(ids) and row["observation_hash"] == ids[replica],
                "ODE witness observation hash mismatch")
        require(role == ("first" if replica == 0 else "max_white_norm") and role not in roles,
                "Unexpected ODE witness role")
        roles[role] = (replica, row["observation_hash"])
        if "failure" in row:
            failures.append(row["failure"])
            continue
        delta = np.asarray([row["tighter_vs_analytic_nat_per_u"],
                            row["strict_vs_tighter_nat_per_u"]], dtype=float)
        terminal = row["normal_terminal_sensitivity_nat"]
        require(delta.shape == (2, 1) and np.isfinite(delta).all() and np.all(delta >= 0)
                and np.isfinite(terminal) and terminal >= 0, "Invalid ODE numerical differences")
        errors.append(float(delta.max()))
        terminals.append(terminal)
    require("first" in roles, "Missing first ODE witness")
    return roles, None if failures else max(errors), max(terminals, default=None), failures


def verify(plan_path, scores_path, receipt_path, original_scores_path):
    old_ids, seed_set = original_targets(original_scores_path)
    plan, result, receipt, blocks = frozen_inputs(plan_path, scores_path, receipt_path, seed_set)
    n, seeds = plan["n"], plan["seeds"]
    with np.load(scores_path, allow_pickle=False) as data:
        require(set(data.files) == {"replicate", "observation_hash", "analytic", "finite"},
                "Unexpected archived score arrays")
        ids, analytic, finite = (data[key] for key in ("observation_hash", "analytic", "finite"))
        np.testing.assert_array_equal(data["replicate"], np.arange(n))
    require(ids.shape == (n,) and ids.dtype.kind == "U" and all(is_sha256(value) for value in ids)
            and len(set(ids)) == n and not old_ids.intersection(ids),
            "Missing, duplicate, or reused observations")
    require(analytic.shape == (n, 3) and finite.shape == (2, n, 3)
            and analytic.dtype == finite.dtype == np.float64
            and np.isfinite(analytic).all() and np.isfinite(finite).all(), "Invalid scores")

    archived = {row["seed"]: row for row in result["required_tests"]}
    require(len(archived) == len(result["required_tests"]) == 2 and set(archived) == seed_set,
            "Retest did not contain exactly the two registered tests")
    witnesses = defaultdict(list)
    for row in result["ode_audits"]:
        require((row.get("center", plan["center"]), row.get("law", plan["law"])) ==
                (plan["center"], plan["law"]), "ODE witness outside registered scope")
        witnesses[row["seed"]].append(row)
    require(set(witnesses) == seed_set, "ODE witness seeds mismatch")

    previous_roles = None
    rows = []
    alpha = plan["alpha_family"] / (2 * plan["reference_family_size"])
    for index, seed in enumerate(seeds, 1):
        row = archived[seed]
        require((row["center"], row["law"], row["direction"]) ==
                (plan["center"], plan["law"], plan["direction"])
                and row["intended_n"] == row["received_n"] == row["valid_n"] == n,
                "Missing or unexpected test identity")
        roles, ode, terminal, failures = replay_ode(witnesses[seed], ids)
        require(previous_roles is None or previous_roles == roles,
                "Seeds did not use the same first and tail ODE witnesses")
        previous_roles = roles
        metrics = REPLAY["test_metrics"](
            row, finite[1, :, 0], finite[1, :, index], analytic[:, index], finite[0, :, index],
            ode, terminal, alpha, plan["thresholds"],
        )
        rows.append(dict(center=row["center"], law=row["law"], direction=row["direction"], seed=seed,
                         n=n, ode_witness_failures=failures, **metrics))

    status_counts = {key: 0 for key in STATUSES}
    status_counts.update(Counter(row["status"] for row in rows))
    require(all(key in status_counts for key in result["status_counts"])
            and status_counts == {key: result["status_counts"].get(key, 0) for key in STATUSES},
            "Retest classification counts disagree")
    passed = status_counts["passed_equivalent"] == 2
    require(result["passed"] is passed and result["lc4_supplemental_grid_eligible"] is passed,
            "Retest verdict mismatch")
    return dict(
        independent_replay_passed=True,
        retest_passed=passed,
        original_lc3_passed=False,
        original_observations_added=0,
        original_observation_hash_overlap=0,
        n=n,
        chunks_per_stream=blocks,
        required_tests=rows,
        status_counts=status_counts,
        ode_witness_selection_ids=previous_roles,
        bonferroni_alpha_each_tail=alpha,
        plan_sha256=sha256(plan_path),
        score_array_sha256=sha256(scores_path),
        receipt_sha256=sha256(receipt_path),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "scores", "receipt"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--original-scores", type=Path, default=ORIGINAL_SCORES)
    args = parser.parse_args()
    print(json.dumps(verify(args.plan, args.scores, args.receipt, args.original_scores), indent=2,
                     sort_keys=True, allow_nan=False))
