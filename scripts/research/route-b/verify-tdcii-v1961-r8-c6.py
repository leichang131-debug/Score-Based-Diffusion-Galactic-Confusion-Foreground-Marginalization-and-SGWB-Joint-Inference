#!/usr/bin/env python3
"""Recompute every C6.2a open-node gate independently from archive receipts."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
PIN = "d126098a9f3eda77183dceb9955622c4900bb8b97e7a895d0a0114490ccc4da0"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def array(value, shape):
    result = np.asarray(value, dtype=float)
    require(result.shape == shape and np.isfinite(result).all(), "Incomplete or non-finite results")
    return result


def maximum(value):
    return float(np.abs(value).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "parent", "receipt", "runner", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    protocol, receipt = read(args.protocol), read(args.receipt)
    require(digest(args.protocol) == receipt["protocol_sha256"] == PIN, "Subprotocol changed")
    require(digest(args.parent) == protocol["parent_protocol_sha256"] ==
            receipt["parent_protocol_sha256"], "Parent protocol changed")
    require(digest(args.runner) == receipt["runner_sha256"], "Runner changed")
    for path, expected in protocol["governing_protocols"].items():
        require(digest(path) == expected, f"An archived input changed at {path}")

    spec, limits = protocol["engineering"], protocol["original_thresholds"]
    dimensionality, n = spec["dimension"], spec["observations"]
    archive = RESULTS / "v1961-first-parallel/cache"
    history = read(archive / "history-identity.json")["nodes"]
    nodes = receipt["nodes"]
    require([r["node"] for r in nodes] == spec["nodes"], "Altered node roster")
    require(receipt["source_rhs_sha256"] == read(archive / "source.json")["rhs"], "RHS changed")
    target_path = RESULTS / "v196-first-parallel/cache/raw/nodes.jsonl"
    targets = {row["index"]: row["reference"] for row in map(json.loads, target_path.read_text().splitlines())}
    summary = []
    errors = {}
    expected_algebra = {
        "whitening_roundtrip_relative", "whitening_adjoint_relative",
        "represented_white_congruence_relative", "represented_solve_residual_relative",
        "true_white_congruence_relative", "true_solve_residual_relative",
    }
    grid = np.arange(1, dimensionality+1, dtype=float)
    vectors = {
        "original_sin": np.sin(grid[:, None]/spec["old_probe_divisors"])/np.sqrt(dimensionality),
        "r7_cos": np.cos(grid[:, None]/spec["r7_probe_divisors"])/np.sqrt(dimensionality),
    }
    for row in nodes:
        node = row["node"]
        inputs = read(archive / f"input-{node:02}.json")
        target = targets[node]
        require(row["covariance_and_factors"] == inputs["artifacts"], "Missing covariance/factors")
        require(row["white_reference_sha256"] == inputs["white_sha256"] ==
                target["white_sha256"], "Reference white changed")
        d = array(row["normalized_D"], (n,))
        b = array(row["normalized_B"], (2, n))
        rho = array(row["normalized_log_ratio"], (2, n))
        require(np.array_equal(b, d + rho), "D and B not computed in one chart")
        error = row["column_errors"]
        direct = {"D_nat": d - target["D"], "B_nat": b - target["B"],
                  "ratio_nat": rho - target["rho"]}
        for key, val in direct.items():
            require(np.array_equal(val, array(error[key], val.shape)), f"Difference replay failed for {key}")
        white = array(error["white_relative"], (n,))
        projected = array(error["projection_absolute"], (2, n))
        zeros = array(error["zero_correction_nat"], (2, n))
        d_oracle = array(error["independent_D_nat"], (n,))
        b_oracle = array(error["independent_B_nat"], (2, n))
        ratio_oracle = array(error["independent_ratio_nat"], (2, n))

        algebra = {}
        require(set(row["probes"]) == set(vectors), "Probe suite is incomplete")
        for name, probe in row["probes"].items():
            require(hashlib.sha256(np.ascontiguousarray(vectors[name]).view(np.uint8)).hexdigest()
                    == probe["vectors_sha256"], "Probe order changed")
            require(set(probe["native"]) == expected_algebra, "Missing native probe")
            native_max = maximum(array(list(probe["native"].values()), (6,)))
            expected_actions = {f"{triangular}_{endpoint}"
                                for triangular in ("ordinary", "one_refinement")
                                for endpoint in ("white_congruence", "solve_residual")}
            require(set(probe["actions"]) == expected_actions, "Missing independent matrix action")
            action_max = {"original_blas_relative": 0.0, "compensated_relative": 0.0,
                          "action_roundoff_relative": 0.0}
            for action in probe["actions"].values():
                for label, current in action_max.items():
                    values = array(action[label], (4,))
                    require((values >= 0).all(), "Negative norm")
                    action_max[label] = max(current, maximum(values))
                radius = action["compensated_dot_radius_max"]
                require(0 <= radius < float("inf"), "Invalid dot radius")
            algebra[name] = dict(native=native_max, **action_max)
        maxima = {
            "white_relative": maximum(white),
            "projection_absolute": maximum(projected),
            "D_nat": maximum(direct["D_nat"]),
            "B_nat": maximum(direct["B_nat"]),
            "ratio_nat": maximum(direct["ratio_nat"]),
            "independent_D_nat": maximum(d_oracle),
            "independent_B_nat": maximum(b_oracle),
            "independent_ratio_nat": maximum(ratio_oracle),
            "zero_correction_nat": maximum(zeros),
            "native_matrix_algebra": max(a["native"] for a in algebra.values()),
            "original_blas_probe": max(a["original_blas_relative"] for a in algebra.values()),
            "compensated_probe": max(a["compensated_relative"] for a in algebra.values()),
        }
        checks = dict(
            white=maxima["white_relative"] <= limits["per_rhs_white_relative"],
            original_algebra=max(maxima["native_matrix_algebra"], maxima["original_blas_probe"],
                                 maxima["compensated_probe"]) <= limits["original_algebra_relative"],
            projection=maxima["projection_absolute"] <= limits["projection_absolute"],
            density=max(maxima["D_nat"], maxima["B_nat"]) <= limits["density_absolute_nat"],
            ratio=maxima["ratio_nat"] <= limits["logratio_absolute_nat"],
            independent_density=max(maxima["independent_D_nat"], maxima["independent_B_nat"])
            <= limits["dual_reference_nat"],
            independent_ratio=maxima["independent_ratio_nat"] <= limits["logratio_absolute_nat"],
            zero_correction=maxima["zero_correction_nat"] == 0,
        )
        summary.append(dict(node=node, observations=n, algebra=algebra,
                            metric_maxima=maxima, checks=checks, open_node_passed=all(checks.values())))
        errors[node] = direct

    known = receipt["compensated_known_answer"]
    require(known["passed"] and known["known_answer_comparisons"] == 4, "Compensated kernel untested")
    recorded_pairs = receipt["open_pair_diagnostics"]
    require(len(recorded_pairs) == 10, "Expected ten pair diagnostics")
    all_pairs = []
    for record, pair in zip(recorded_pairs, combinations(spec["nodes"], 2), strict=True):
        require(record["nodes"] == list(pair), "Pair changed")
        for label in ("D_nat", "B_nat"):
            gap = errors[pair[0]][label] - errors[pair[1]][label]
            require(record[label] == {
                "maximum": maximum(gap), "rmse": float(np.sqrt(np.mean(np.square(gap))))
            }, "Pair difference did not replay")
        all_pairs.append(record)
    controls = receipt["analytic_controls"]
    require(controls["one_dimensional_S0"] != 1.0
            and abs(controls["gaussian_xyz_integral"]-1.0) <= limits["projection_absolute"]
            and abs(controls["grouped_xyz_integral"]-1.0) <= limits["projection_absolute"],
            "Known-answer normalizations failed")
    for key, value in controls.items():
        if key not in ("one_dimensional_S0", "gaussian_xyz_integral", "grouped_xyz_integral"):
            require(0.0 <= value <= limits["original_algebra_relative"], "Known answer failed")
    historical_rows = receipt["historical_identity"]["rows"]
    expected_pairs = [(family, node) for family in protocol["historical"]["families"]
                      for node in protocol["historical"]["ids"]]
    require([(r["family"], r["node"]) for r in historical_rows] == expected_pairs,
            "Missing historical matrix identities")
    for row in historical_rows:
        known_row = history[row["family"]][str(row["node"])]
        require(row["prior_reconstruction_rehashed"] and not row["matches_original"]
                and row["original_manifest_sha256"] == known_row["expected"]
                and row["reconstruction_sha256"] == known_row["actual"] != known_row["expected"],
                "Historical unrecovered identity was altered")
    original_calc = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-r7-c6.py"))["original_templates"]
    original = original_calc(limits["curvature"])
    require(original == receipt["original_historical_templates"]
            and original["n"] == 576 and original["exceeds"] == 1,
            "Original 576-entry curvature outcome altered")
    for key in ("scalar_centered_reference_used_as_production_density", "formal_c6_2a_issued",
                "full_panel_started", "held_streams_opened"):
        require(receipt[key] is False, f"Invalid scope expansion in {key}")
    result = dict(
        protocol_sha256=PIN, receipt_sha256=digest(args.receipt), verifier_sha256=digest(__file__),
        nodes=summary, open_nodes_total=len(summary), open_node_passes=sum(r["open_node_passed"] for r in summary),
        compensated_probe_action_count=len(summary) * 2 * 4 * 4,
        observation_columns_rechecked=len(summary)*n,
        head_seeds=spec["head_seeds"],
        open_pair_maxima={label: max(row[label]["maximum"] for row in all_pairs)
                          for label in ("D_nat", "B_nat")},
        historical_original_matches=0, historical_reconstructions_rehashed=len(historical_rows),
        original_historical_templates=original,
        formal_c6_2a_issued=False, full_panel_started=False,
        held_streams_opened=False,
    )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
