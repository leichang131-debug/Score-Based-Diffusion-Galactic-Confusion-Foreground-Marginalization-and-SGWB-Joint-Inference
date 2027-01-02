#!/usr/bin/env python3
"""Verify the four D3 receipts and join physical evidence at the whole-center level."""

import argparse
import csv
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path


RESULTS = Path("results/research/route-b")
WORK = RESULTS / "v1961-d3-admission"
PROTOCOL = Path("configs/research/route-b/v1961-d3-admission/protocol.json")
HANDOFF = RESULTS / "v195-step065a-a800-handoff/final/numerical-handoff.json"
D2 = RESULTS / "v1961-d2-independent-confirmation/closeout.json"
SCRIPTS = Path("scripts/research/route-b")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inherited_gates(protocol):
    for path, expected in protocol["input_sha256"].items():
        require(digest(Path(path)) == expected, f"Frozen input changed: {path}")
    handoff = read(HANDOFF)
    coverage = handoff["coverage"]
    require(handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"]
            and not handoff["held"]["original_sha256_gate_passed"]
            and all(handoff["held"]["legacy_sampling"].values())
            and handoff["counts"]["failed"] == 3
            and coverage["terminal_centers_all_components_valid"] == 52
            and coverage["joint_directions_in_budget"] == 312
            and coverage["terminal_model_intervals_in_budget"] == 1248,
            "Reconstructed-bank numerical handoff is incomplete")
    confirmed = read(D2)
    require(confirmed["confirmed"] and confirmed["confirmation_completed_once"]
            and confirmed["no_candidate_change"] and confirmed["no_size_change"]
            and not confirmed["new_physical_observations"], "Frozen D2 confirmation is incomplete")
    for name, expected in confirmed["files_sha256"].items():
        require(digest(D2.parent / name) == expected, f"D2 confirmation artifact changed: {name}")


def check_endpoints(work, protocol, centers, isolation, axes):
    limits = {key: protocol["numerical"][key] for key in ("arithmetic", "whitening", "source", "total")}
    path = work / "axes/axis-bounds.csv"
    require(digest(path) == axes["axis_csv_sha256"] and axes["limits"] == limits,
            "Changed endpoint proof or numerical budgets")
    closed = axes["centers"]
    require(set(closed) <= set(centers) and axes["expected_centers"] == len(centers)
            and axes["terminal_centers"] == len(closed) and axes["expected_axis_count"] == 256 * len(centers)
            and set(axes["missing_centers"]) == set(centers) - set(closed), "Axis roster or denominator changed")

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = set()
    maxima = {key: 0. for key in limits}
    passes = {center: 0 for center in closed}
    failed = []
    for row in rows:
        center, axis = row["center"], int(row["axis"])
        key = center, axis
        require(center in closed and 0 <= axis < 256 and key not in keys
                and row["role"] == centers[center]["role"] and row["layer"] == centers[center]["layer"]
                and (int(row["group"]), int(row["axis_within_group"])) == divmod(axis, 128),
                f"Unexpected or repeated endpoint: {key}")
        keys.add(key)
        valid = row["arithmetic_intervals_overlap"] == "True"
        for method in ("phase", "four_ray"):
            lower = float(row[f"{method}_lower"])
            require(math.isfinite(lower), f"Nonfinite endpoint: {key}")
            valid &= lower > 0
            for component, maximum in limits.items():
                value = row[f"{method}_{component}_relative"]
                if not value:
                    require(lower <= 0, f"Missing error bound on positive endpoint: {key}")
                    valid = False
                    continue
                radius = float(value)
                require(math.isfinite(radius) and radius >= 0, f"Invalid radius: {key}")
                maxima[component] = max(maxima[component], radius)
                valid &= Fraction(value) <= Fraction(str(maximum))
        require(row["passed"] == str(valid), f"Independent budget check disagrees: {key}")
        passes[center] += valid
        if not valid:
            failed.append({"center": center, "axis": axis})

    require(len(rows) == axes["audited_axis_count"] == 256 * len(closed)
            and sum(passes.values()) == axes["axes_passed"], "Incomplete endpoint table")
    for center, signed in closed.items():
        receipt_path = work / "centers" / center / "receipt.json"
        raw = read(receipt_path)
        proof = signed["white_chart"]
        identity = isolation["centers"][center]
        require(digest(receipt_path) == signed["observation_receipt_sha256"]
                and identity["receipt_sha256"] == signed["observation_receipt_sha256"]
                and identity["raw_GP_sha256"] == signed["raw_gp_sha256"]
                and identity["stationary_sha256"] == proof["covariance"]
                and identity["foreground_weights_sha256"] == proof["weights"]
                and raw["center"] == centers[center] and raw["raw_GP_sha256"] == signed["raw_gp_sha256"]
                and proof["covariance"] == raw["stationary_sha256"]
                and proof["weights"] == raw["foreground_weights_sha256"]
                and proof["axes"] == protocol["chart"]["axes_payload_sha256"]
                and digest(work / "axes" / f"{center}-axes.json") == signed["axis_receipt_sha256"]
                and digest(work / "axes" / f"{center}-axes.npz") == signed["axis_file_sha256"]
                and signed["axes_passed"] == passes[center],
                f"Role, raw data, axis evidence or white chart changed: {center}")

    passed = len(closed) == len(centers) and not failed
    require(passed == axes["formal_axis_condition_passed"], "Numerical gate differs across auditors")
    return passed, maxima, failed


def verify(work):
    protocol = read(PROTOCOL)
    protocol_sha = digest(PROTOCOL)
    registry_path = work / "registry.json"
    registry_sha = digest(registry_path)
    registry = read(registry_path)
    require(registry["protocol_sha256"] == protocol_sha, "Roster does not bind the frozen protocol")
    centers = {row["id"]: row for row in registry["centers"]}
    require(len(centers) == len(registry["centers"]) == protocol["total_centers"], "Incomplete whole-center roster")
    inherited_gates(protocol)
    generation_path = work / "generation.json"
    generation = read(generation_path)
    require(generation["protocol_sha256"] == protocol_sha and generation["registry_sha256"] == registry_sha
            and generation["centers"] == len(centers) and generation["pairs"] == protocol["total_gp_pairs"]
            and generation["held"] == protocol["held"]
            and set(generation["center_receipts_sha256"]) == set(centers), "Observations are incomplete")
    isolation_path = work / "isolation.json"
    axes_path = work / "axes/formal-axis-audit.json"
    isolation, axes = read(isolation_path), read(axes_path)
    for receipt in (isolation, axes):
        require(receipt["protocol_sha256"] == protocol_sha and receipt["registry_sha256"] == registry_sha
                and not receipt["physical_fit_started"], "Receipt belongs to another or already used cohort")
    projected_protocol = PROTOCOL.with_name("projected-axes-protocol.json")
    hybrid = axes.get("prior_projected_axis_protocol_sha256") is not None
    numerical_protocol = PROTOCOL.with_name("hybrid-axes-protocol.json") if hybrid else projected_protocol
    projection = read(numerical_protocol)
    if hybrid:
        require(axes["prior_projected_axis_protocol_sha256"] == digest(projected_protocol)
                == projection["prior_projected_protocol_sha256"], "Hybrid proof changed the prior proof")
    verifier = ("audit-tdcii-v1961-d3-hybrid-axes.py" if hybrid
                else "audit-tdcii-v1961-d3-projected-axes.py")
    require(axes["supplemental_axis_protocol_sha256"] == digest(numerical_protocol)
            and projection["registry_sha256"] == registry_sha, "Axis proof uses a different frozen roster")
    require(isolation["auditor_sha256"] == digest(SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py")
            and isolation["observation_generator_sha256"] == digest(SCRIPTS / "run-tdcii-v1961-d3-cohort.py")
            and axes["verifier_sha256"] == digest(SCRIPTS / verifier),
            "Receipt implementation changed")
    require(set(isolation["centers"]) == set(centers) and isolation["identity_duplicates"] == 0
            and not isolation["opens_held_streams"] and not axes["any_held_prior_stream_opened"]
            and isolation["original_sealed_streams"] == protocol["sealed_streams"]
            and isolation["held"] == protocol["held"] and axes["original_sha256_failure_preserved"],
            "Physical role, reserved-stream or custody policy violated")
    roles = isolation["observed_role_denominators"]
    require(set(roles) == set(protocol["role_order"]) and all(
        row["centers"] == protocol["centers_per_role"]
        and row["pairs"] == protocol["draws_per_center"] * row["centers"]
        and row["observations"] == 2 * row["pairs"]
        and row["strata"] == {layer["id"]: protocol["centers_per_role_per_layer"] for layer in protocol["center_layers"]}
        for row in roles.values()), "Physical isolation did not cover every role and stratum")
    instrument = isolation["shared_transformed_stationary"]
    require(instrument["checked_new_GP_pairs"] == protocol["total_gp_pairs"]
            and instrument["duplicates"] == 0, "Actual transformed stationary fingerprints are incomplete")
    for center, item in isolation["centers"].items():
        folder = work / "centers" / center
        require(item["receipt_sha256"] == generation["center_receipts_sha256"][center] == digest(folder / "receipt.json")
                and item["witness_sha256"] == digest(folder / "observations.npz"),
                f"Raw observations differ between generation and isolation: {center}")
    roles_passed = isolation["formal_fit_selection_and_independent_retest_isolation"]
    axes_passed, max_bounds, failed = check_endpoints(work, protocol, centers, isolation, axes)
    cost_path = work / "axes/execution-cost-audit.json"
    if axes_passed or cost_path.is_file():
        cost = read(cost_path)
        require(cost["verifier_sha256"] == digest(SCRIPTS / "summarize-tdcii-v1961-d3-axis-execution.py")
                and cost["registry_sha256"] == registry_sha and cost["audited_centers"] == axes["terminal_centers"]
                and cost["accepted_axes"] == axes["axes_passed"] and cost["expected_axes"] == axes["expected_axis_count"]
                and cost["full_coverage"] == axes_passed and not cost["physical_fit_started"],
                "Independent raw-array axis recount differs")
    gates = dict(full_065a_3_4_numerical_handoff=True,
                 independent_synthetic_confirmation_same_candidate_optimizer=True,
                 actual_physical_set_per_center_256_axis_same_white_joint_receipts=axes_passed,
                 formal_fit_selection_and_independent_retest_isolation=roles_passed)
    input_receipts = [HANDOFF, D2, generation_path, isolation_path, numerical_protocol, axes_path]
    if cost_path.is_file():
        input_receipts.append(cost_path)
    return {
        "schema": "tdcii-v1961-d3-admission-closeout-v1",
        "protocol_sha256": protocol_sha,
        "registry_sha256": registry_sha,
        "verifier_sha256": digest(Path(__file__)),
        "input_receipts_sha256": {str(path): digest(path) for path in input_receipts},
        "gates": gates,
        "gates_met": sum(gates.values()),
        "gates_required": len(gates),
        "may_start_d3_physical_fit": all(gates.values()),
        "role_denominators": isolation["observed_role_denominators"],
        "registered_centers": len(centers),
        "audited_centers": axes["terminal_centers"],
        "missing_axis_centers": axes["missing_centers"],
        "axes_passed": axes["axes_passed"],
        "axes_required": axes["expected_axis_count"],
        "axis_method_denominators": axes["method_denominators"],
        "center_wall_seconds_sum": axes["completed_node_seconds"],
        "center_cpu_seconds_sum": math.fsum(row["cpu_seconds"] for row in axes["centers"].values()),
        "maximum_relative_component_bounds": max_bounds,
        "failed_endpoints": failed,
        "physical_fit_started": False,
        "scope": "D3 development on the frozen two-day chart",
        "historical_source_sha256_failed": True,
        "sealed_physical_streams": protocol["sealed_streams"],
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.work)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"D3 admission: {report['gates_met']}/{report['gates_required']} gates")


if __name__ == "__main__":
    main()
