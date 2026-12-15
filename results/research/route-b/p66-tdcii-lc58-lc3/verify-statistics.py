#!/usr/bin/env python3
"""Recompute formal LC3 statistics from the frozen plan and archived scores."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import string

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2, t


PLAN_SHA256 = "01b7d8de08742ab4b490900ea9543230d6a393d4fe4ac9a1fd21684040a597ae"
STATUSES = (
    "passed_equivalent",
    "failed_material_shift",
    "insufficient_evidence",
    "numerical_budget_failed",
    "numerical_or_incomplete_cohort",
)
POWER_ATOL = 2e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_sha256(value):
    return len(value) == 64 and all(letter in string.hexdigits.lower() for letter in value)


def compare(observed, archived, label, atol=1e-11):
    np.testing.assert_allclose(observed, archived, atol=atol, rtol=0, err_msg=label)


def independent_power(n, sd, critical, shift):
    """Integrate the normal rejection probability against the chi-square PDF."""
    if sd == 0:
        return 1.0
    df = n - 1
    chi_scale = np.sqrt(2 * df)
    noncentrality = shift * np.sqrt(n) / sd
    lower, upper = chi2.ppf([1e-13, 1 - 1e-13], df)
    bounds = (np.array([lower, upper]) - df) / chi_scale

    def conditional(z):
        chi = df + chi_scale * z
        cutoff = critical * np.sqrt(chi / df)
        tails = ndtr(noncentrality - cutoff) + ndtr(-noncentrality - cutoff)
        return float(tails * np.exp(chi2.logpdf(chi, df)) * chi_scale)

    power, uncertainty = quad(conditional, *bounds, epsabs=2e-12, epsrel=2e-12)
    require(uncertainty < 1e-9 and -1e-12 <= power <= 1 + 1e-11,
            "Independent noncentral-t integration did not converge")
    return float(np.clip(power, 0, 1))


def read_frozen(plan_path, scores_path, receipt_path):
    plan_hash, scores_hash = sha256(plan_path), sha256(scores_path)
    require(plan_hash == PLAN_SHA256, "Unexpected frozen LC3 plan SHA-256")
    plan = json.loads(plan_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    result = receipt["result"]
    require(receipt["error"] is None and not result["rehearsal"], "Formal result required")
    require(receipt["artifacts"] == {scores_path.name: scores_hash} and
            result["archive"] == {"path": scores_path.name, "sha256": scores_hash},
            "LC3 raw score SHA-256 mismatch")
    controls = {(row["center"], row["law"]): row for row in plan["controls"]
                if "projected_count" in row}
    require(set(controls) == set(product(range(4), ("G", "P"))), "Unregistered LC3 cell")
    seeds = tuple(int(seed) for seed in plan["weights"]["physical"])
    directions = tuple(plan["direction_names"])
    expected = len(controls) * len(seeds) * len(directions)
    require(expected == result["formal_family_size"] == plan["formal_family_size"] == 48,
            "Incorrect frozen statistical family")
    require(sum(row["projected_count"] for row in controls.values()) ==
            plan["formal_count_total"] == 19200, "Incorrect formal observation count")
    return plan, receipt, result, controls, seeds, directions, plan_hash, scores_hash


def validate_counts_and_bindings(plan, receipt, result, controls):
    counts = {(row["center"], row["law"]): row for row in result["sample_counts"]}
    require(len(counts) == len(result["sample_counts"]) == len(controls) and
            set(counts) == set(controls), "Incorrect cohort ledger")
    for cell, plan_row in controls.items():
        expected = plan_row["projected_count"]
        row = counts[cell]
        require(row["intended_n"] == row["received_n"] == row["valid_n"] == expected,
                f"Incomplete or wrong cohort {cell}")
    chunk_rows = plan["streaming"]["chunk_rows"]
    keys = set()
    for (center, law), row in controls.items():
        n = row["projected_count"]
        for start in range(0, n, chunk_rows):
            keys.add(f"{center}-{law}-{start:05d}-{min(start + chunk_rows, n):05d}")
    require(len(keys) == plan["resources"]["projected_chunk_count"] == 40,
            "Incorrect frozen chunk count")
    bindings = receipt["bindings"]
    for label in ("chunk_receipts", "score_receipts"):
        hashes = bindings[label]
        require(set(hashes) == keys and len(set(hashes.values())) == len(keys) and
                all(is_sha256(sha) for sha in hashes.values()), f"Invalid {label} inventory")
    require(all(is_sha256(bindings[label]) for label in ("run_sha256", "lc1", "lc2")),
            "Invalid stage bindings")
    return len(keys)


def replay_witnesses(witnesses, ids):
    roles = {}
    ode_terms, terminal_terms = [], []
    failures = []
    for witness in witnesses:
        i, role = witness["replicate"], witness["role"]
        require(0 <= i < len(ids) and witness["observation_hash"] == ids[i],
                "ODE witness does not match its archived scored realization")
        require(role == ("first" if i == 0 else "max_white_norm") and role not in roles,
                "Invalid or duplicate ODE witness role")
        roles[role] = (i, witness["observation_hash"])
        if "failure" in witness:
            failures.append(witness["failure"])
            continue
        values = np.array([witness["tighter_vs_analytic_nat_per_u"],
                           witness["strict_vs_tighter_nat_per_u"]], dtype=float)
        terminal = witness["normal_terminal_sensitivity_nat"]
        require(values.shape == (2, 3) and np.isfinite(values).all() and (values >= 0).all() and
                np.isfinite(terminal) and terminal >= 0, "Invalid ODE witness magnitudes")
        ode_terms.append(values.max(axis=0))
        terminal_terms.append(terminal)
    require("first" in roles, "Missing first ODE witness")
    ode = np.max(ode_terms, axis=0) if not failures else [None] * 3
    return roles, ode, max(terminal_terms, default=None), failures


def archive_cell(data, cell, n, hashes):
    center, law = cell
    prefix = f"center-{center}/{law}"
    ids = data[f"{prefix}/observation_hash"]
    np.testing.assert_array_equal(data[f"{prefix}/replicate"], np.arange(n))
    require(ids.shape == (n,) and ids.dtype.kind == "U" and
            all(is_sha256(v) for v in ids), f"Invalid score observation IDs {cell}")
    local_ids = set(ids.tolist())
    require(len(local_ids) == n and not local_ids.intersection(hashes),
            f"Duplicate observation IDs {cell}")
    hashes.update(local_ids)
    analytic, finite = (data[f"{prefix}/{name}"] for name in ("analytic", "finite"))
    require(analytic.shape == (n, 3, 3) and finite.shape == (2, n, 3, 3) and
            analytic.dtype == finite.dtype == np.dtype("float64") and
            np.isfinite(analytic).all() and np.isfinite(finite).all(), f"Invalid scores {cell}")
    return ids, analytic, finite


def test_metrics(archived, ref, main, deriv, coarse, ode, terminal, alpha, limits):
    n = len(main)
    step = float(np.max(np.abs(main - coarse)))
    derivative = float(np.max(np.abs(deriv - main)))
    numerical = (ode is not None and
                 max(step, derivative, ode) <= limits["derivative_numerical_budget_each"] and
                 terminal is not None and terminal < limits["lc1_refinement_and_terminal_sensitivity_nat"])
    mean, sd = float(main.mean()), float(main.std(ddof=1))
    mcse = float(sd / np.sqrt(n))
    critical = float(t.ppf(1 - alpha, n - 1))
    bound = limits["equivalence_abs_nat_per_u"]
    power = independent_power(n, sd, critical, bound)
    statistical = critical * mcse
    width = None if ode is None else statistical + step + ode
    interval = None if width is None else [mean - width, mean + width]
    reasons = []
    if not numerical:
        status = "numerical_budget_failed"
        reasons.append("numerical_gate")
    elif interval[0] > bound or interval[1] < -bound:
        status = "failed_material_shift"
        reasons.append("buffered_interval_entirely_outside_equivalence")
    else:
        if interval[0] < -bound or interval[1] > bound:
            reasons.append("buffered_interval_not_inside_equivalence")
        if width > limits["buffered_halfwidth"]:
            reasons.append("buffered_halfwidth")
        if power < limits["target_power"]:
            reasons.append("detection_power")
        status = "insufficient_evidence" if reasons else "passed_equivalent"
    fields = dict(mean_nat_per_u=mean, sd_nat_per_u=sd, mcse_nat_per_u=mcse,
                  bonferroni_t=critical, statistical_halfwidth=statistical,
                  interval_with_numeric_buffer=interval, buffered_halfwidth=width,
                  halfstep_vs_fullstep_max=step, analytic_vs_halfstep_max=derivative,
                  ode_buffer=ode, terminal_probe_max=terminal,
                  gaussian_mean_nat_per_u=float(ref.mean()),
                  paired_B_minus_G_mean_nat_per_u=float((main-ref).mean()),
                  paired_B_minus_G_sd_nat_per_u=float((main-ref).std(ddof=1)))
    for name, expected in fields.items():
        if expected is None:
            require(archived[name] is None, f"{name} should be unavailable")
        else:
            compare(expected, archived[name], name)
    compare(power, archived["two_sided_power_at_0_5_shift"], "noncentral-t detection power", POWER_ATOL)
    require(archived["status"] == status and archived["numeric_passed"] == numerical and
            archived["passed"] == (status == "passed_equivalent"), "LC3 test verdict mismatch")
    return dict(fields, status=status, numeric_passed=numerical, nonpassing_reasons=reasons,
                two_sided_power_at_0_5_shift=power,
                power_solver_absolute_difference=abs(power - archived["two_sided_power_at_0_5_shift"]))


def verify(plan_path, scores_path, receipt_path):
    plan, receipt, result, controls, seeds, directions, plan_hash, scores_hash = read_frozen(
        plan_path, scores_path, receipt_path)
    chunk_count = validate_counts_and_bindings(plan, receipt, result, controls)
    alpha = plan["alpha_family"] / (2 * plan["formal_family_size"])
    limits = plan["thresholds"]
    tests = {(row["center"], row["law"], row["seed"], row["direction"]): row
             for row in result["required_tests"]}
    keys = {(*cell, seed, direction) for cell, seed, direction in product(controls, seeds, directions)}
    require(set(tests) == keys and len(tests) == len(result["required_tests"]),
            "Missing, duplicate or unregistered tests")
    witnesses = defaultdict(list)
    for row in result["ode_audits"]:
        witnesses[row["center"], row["law"], row["seed"]].append(row)
    require(set(witnesses) == {(*cell, seed) for cell, seed in product(controls, seeds)},
            "ODE witness family mismatch")

    rows, witness_rows, hashes = [], [], set()
    with np.load(scores_path, allow_pickle=False) as data:
        names = {f"center-{center}/{law}/{suffix}" for (center, law), suffix in
                 product(controls, ("observation_hash", "replicate", "analytic", "finite"))}
        require(set(data.files) == names, "Unexpected score arrays")
        for cell, control in controls.items():
            n = control["projected_count"]
            ids, analytic, finite = archive_cell(data, cell, n, hashes)
            previous_roles = None
            for m, seed in enumerate(seeds, 1):
                witness = witnesses[(*cell, seed)]
                roles, ode, terminal, failures = replay_witnesses(witness, ids)
                require(previous_roles is None or roles == previous_roles,
                        "Seeds did not share the same witnesses")
                previous_roles = roles
                witness_rows.append(dict(center=cell[0], law=cell[1], seed=seed,
                                         roles=roles, failures=failures))
                for j, direction in enumerate(directions):
                    archived = tests[(*cell, seed, direction)]
                    require(archived["condition"] == control["name"] and
                            archived["intended_n"] == archived["received_n"] == archived["valid_n"] == n,
                            "Test-level cohort mismatch")
                    fields = test_metrics(archived, finite[1, :, 0, j], finite[1, :, m, j],
                                          analytic[:, m, j], finite[0, :, m, j], ode[j], terminal, alpha, limits)
                    rows.append(dict(center=cell[0], condition=control["name"], law=cell[1],
                                     seed=seed, direction=direction, n=n, **fields))

    statuses = Counter(row["status"] for row in rows)
    status_counts = {name: statuses[name] for name in STATUSES}
    scientific = status_counts["passed_equivalent"] == len(rows)
    numerical = all(row["numeric_passed"] for row in rows)
    require(status_counts == result["status_counts"] and result["complete_family"] and
            result["execution_passed"] == numerical and result["passed"] == scientific,
            "LC3 stage verdict mismatch")
    require(len(hashes) == plan["formal_count_total"], "LC3 global observation coverage")
    maxima = {}
    for key in ("halfstep_vs_fullstep_max", "analytic_vs_halfstep_max", "ode_buffer",
                "terminal_probe_max", "buffered_halfwidth", "power_solver_absolute_difference"):
        maxima[key] = max((row[key] for row in rows if row[key] is not None), default=None)
    return dict(
        independent_replay_passed=True, lc3_passed=scientific, numerical_checks_passed=numerical,
        lc4_eligible=scientific, cohort_observations=len(hashes), chunk_count=chunk_count,
        tests=len(rows), status_counts=status_counts, extrema=maxima,
        minimum_detection_power=min(row["two_sided_power_at_0_5_shift"] for row in rows),
        formal_plan_sha256=plan_hash, lc3_scores_sha256=scores_hash,
        lc3_receipt_sha256=sha256(receipt_path),
        frozen_thresholds=limits, bonferroni_alpha_each_tail=alpha,
        status_counts_by_law={law: dict(Counter(row["status"] for row in rows if row["law"] == law))
                              for law in ("G", "P")},
        nonpassing_tests=[row for row in rows if row["status"] != "passed_equivalent"],
        ode_witness_selection_ids=witness_rows,
        required_tests=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "scores", "receipt"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.plan, args.scores, args.receipt), sort_keys=True,
                     allow_nan=False, indent=2))
