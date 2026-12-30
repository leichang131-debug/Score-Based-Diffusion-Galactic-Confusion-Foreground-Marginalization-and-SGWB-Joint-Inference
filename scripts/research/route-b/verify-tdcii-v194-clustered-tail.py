#!/usr/bin/env python3
"""Reproduce synthetic known answers and fail-closed tests for workline E."""

from __future__ import annotations

import argparse
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import tdcii_v194_clustered_tail as evaluator
from tdcii_v194_clustered_tail import canonical_digest, evaluate, precision_gate


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def key(*parts: object) -> str:
    payload = json.dumps(parts, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def fixture(protocol: dict) -> tuple[dict, dict]:
    synthetic = protocol["synthetic"]
    root = synthetic["root"]
    scope = synthetic["known_answer_scope"]
    draws = synthetic["draws_per_center"]
    windows = synthetic["windows"]
    laws = protocol["laws"]
    projections = protocol["projections"]
    registration = {
        "scope": scope,
        "root": root,
        "windows": list(windows),
        "draws_per_center": draws,
        "layers": {},
    }
    rows = []
    for layer_index, layer in enumerate(synthetic["layers"]):
        registered_centers = []
        for center in range(synthetic["centers_per_layer"]):
            coordinate = (layer_index, center)
            identity = {
                "id": f"synthetic-{layer_index:02d}-{center:02d}",
                "center_key": key(root, "center", *coordinate),
                "theta_key": key(root, "theta", *coordinate),
                "pair_keys": [key(root, "pair", *coordinate, draw) for draw in range(draws)],
            }
            registered_centers.append(identity)
            observations = {}
            for window_index, window in enumerate(windows):
                observations[window] = {}
                for law_index, law in enumerate(laws):
                    projection_rows = []
                    for draw in range(draws):
                        # Four events per center in every projection, with the first
                        # two exceeding together. Rotate row membership across centers.
                        is_event = (draw + center + 3 * layer_index + 7 * window_index) % draws < 4
                        magnitude = 8.0 if is_event else 0.25
                        projection_rows.append([
                            magnitude * (-1 if (draw + projection + law_index) % 2 else 1)
                            for projection in range(projections)
                        ])
                    observations[window][law] = projection_rows
            rows.append({**deepcopy(identity), "layer": layer, "windows": observations})
        registration["layers"][layer] = registered_centers
    panel = {
        "scope": scope,
        "root": root,
        "registration_sha256": canonical_digest(registration),
        "rows": rows,
    }
    return registration, panel


def membership_failures(protocol: dict, registration: dict, panel: dict) -> list[dict]:
    first_layer, second_layer = protocol["synthetic"]["layers"]
    first_window = protocol["synthetic"]["windows"][0]
    order = protocol["synthetic"]["centers_per_layer"]
    results = []

    def try_rejection(label, mutator, *, update_digest=True):
        reg, data = deepcopy(registration), deepcopy(panel)
        mutator(reg, data)
        if update_digest:
            data["registration_sha256"] = canonical_digest(reg)
        try:
            evaluate(protocol, reg, data)
        except ValueError as error:
            results.append({"case": label, "rejected": True, "reason": str(error)})
        else:
            raise AssertionError(f"Accepted invalid synthetic input: {label}")

    def identity_duplicate(field, row_from, row_to, pair_from=None, pair_to=None):
        def mutate(reg, data):
            source, target = (data["rows"][index] for index in (row_from, row_to))
            enrolled_target = reg["layers"][target["layer"]][row_to % order]
            if pair_from is None:
                enrolled_target[field] = target[field] = source[field]
            else:
                enrolled_target[field][pair_to] = target[field][pair_to] = source[field][pair_from]
        return mutate

    def missing_layer(reg, data):
        del reg["layers"][second_layer]
        data["rows"] = [row for row in data["rows"] if row["layer"] != second_layer]

    def changed_stream(reg, data):
        reg["root"] += 1
        data["root"] = reg["root"]

    def changed_scope(reg, data):
        reg["scope"] = data["scope"] = "development_b"

    def malformed_fingerprint(reg, data):
        reg["layers"][first_layer][0]["center_key"] = "z" * 64
        data["rows"][0]["center_key"] = "z" * 64

    def unregistered_replacement(reg, data):
        data["rows"][0]["id"] = "replacement-center"
        data["rows"][0]["center_key"] = key("new-center")

    def changed_pair_alignment(reg, data):
        pair_keys = data["rows"][0]["pair_keys"]
        pair_keys[0], pair_keys[1] = pair_keys[1], pair_keys[0]

    def inject_nonfinite(reg, data):
        data["rows"][0]["windows"][first_window]["P"][0][0] = float("nan")

    try_rejection("duplicate_center_id", identity_duplicate("id", 0, order))
    try_rejection("duplicate_center_key_under_distinct_id", identity_duplicate("center_key", 0, order))
    try_rejection("duplicate_theta_across_layers", identity_duplicate("theta_key", 0, order))
    try_rejection("duplicate_realization_within_center", identity_duplicate("pair_keys", 0, 0, 0, 1))
    try_rejection("duplicate_realization_across_centers", identity_duplicate("pair_keys", 0, order, 0, 0))
    try_rejection("missing_registered_center", lambda reg, data: data["rows"].pop())
    try_rejection("missing_registered_layer", missing_layer)
    try_rejection("missing_window", lambda reg, data: data["rows"][0]["windows"].pop(first_window))
    try_rejection("missing_law", lambda reg, data: data["rows"][0]["windows"][first_window].pop("P"))
    try_rejection("wrong_per_center_draw_count", lambda reg, data: data["rows"][0]["windows"][first_window]["P"].pop())
    try_rejection("wrong_number_of_projections", lambda reg, data: data["rows"][0]["windows"][first_window]["P"][0].pop())
    try_rejection("changed_registered_window_order", lambda reg, data: reg["windows"].reverse())
    try_rejection("changed_random_stream", changed_stream)
    try_rejection("sealed_scope", changed_scope)
    try_rejection("malformed_fingerprint", malformed_fingerprint)
    try_rejection("unregistered_center_replacement", unregistered_replacement)
    try_rejection("changed_pair_alignment", changed_pair_alignment)
    try_rejection("nonfinite_amplitude", inject_nonfinite)
    try_rejection(
        "changed_registration_digest",
        lambda reg, data: data.update(registration_sha256=key("different-registration")),
        update_digest=False,
    )
    return results


def endpoint_key(row: dict) -> tuple:
    return (
        row["layer"],
        row["window"],
        row["law"],
        -1 if row["projection"] is None else row["projection"],
        -1.0 if row["probability"] is None else float(row["probability"]),
    )


def endpoint_summary(row: dict) -> dict:
    return {name: row[name] for name in (
        "layer", "window", "law", "projection", "probability",
        "events", "contributing_centers", "probability_interval",
        "probability_halfwidth", "quantile_interval", "passed",
    )}


def gate_boundaries(protocol: dict) -> list[dict]:
    limits = sorted({
        *protocol["thresholds"]["max_probability_halfwidth"].values(),
        protocol["comparison"]["joint_probability_halfwidth"],
    })
    results = []
    for limit in limits:
        greater = math.nextafter(limit, math.inf)
        cases = [
            (40, 12, limit, True),
            (40, 12, greater, False),
            (39, 12, 0.0, False),
            (40, 11, 0.0, False),
        ]
        for events, centers, halfwidth, expected in cases:
            actual = precision_gate(events, centers, halfwidth, limit)
            require(bool(actual) == expected, f"Precision boundary changed: {(events, centers, halfwidth, limit)}")
            results.append({
                "events": events,
                "contributing_centers": centers,
                "halfwidth": halfwidth,
                "limit": limit,
                "passed": bool(actual),
            })
    return results


def binomial_oracle(protocol: dict, result: dict, layer: str, window: str) -> dict:
    # The eight centers with twelve events all have four values at amplitude
    # 12. The other eight have four events. On an independent-center bootstrap
    # each of the sixteen positions selects a twelve-event center with p=1/2.
    n = 16
    population = 16 * 64

    def inverse_binomial(probability: Fraction) -> int:
        cumulative = 0
        for count in range(n + 1):
            cumulative += math.comb(n, count)
            if Fraction(cumulative, 2**n) >= probability:
                return count
        raise AssertionError("Binomial probability mass is incomplete")

    def theoretical_bounds(family_size: int) -> tuple[int, int]:
        tail = Fraction(str(protocol["comparison"]["alpha"])) / (2 * family_size)
        return inverse_binomial(tail), inverse_binomial(1 - tail)

    rate_low, rate_high = theoretical_bounds(result["probability_family_size"])
    quantile_low, quantile_high = theoretical_bounds(result["amplitude_family_size"])
    expected_rate_interval = [(16 * 4 + 8 * count) / population for count in (rate_low, rate_high)]
    known = []
    for ep in result["endpoints"]:
        if (ep["layer"], ep["window"], ep["law"], ep["projection"]) != (layer, window, "P", 6):
            continue
        require(ep["events"] == 128 and ep["contributing_centers"] == 16, "Wrong variable-center denominator")
        require(ep["probability_estimate"] == 0.125, "Wrong variable-center event estimate")
        require(
            list(ep["probability_interval"]) == expected_rate_interval,
            "Cluster interval disagrees with the exact binomial oracle",
        )
        require(not bool(ep["passed"]), "Wide variable-center endpoint passed the precision gate")
        rank = math.ceil(population * Fraction(str(ep["probability"])))
        expected_quantile = [
            12.0 if population - 4 * count < rank else 8.0
            for count in (quantile_low, quantile_high)
        ]
        require(list(ep["quantile_interval"]) == expected_quantile, "Wrong cluster amplitude interval")
        known.append(endpoint_summary(ep))
    require(len(known) == 2, "Missing binomial reference endpoint")
    return {
        "centers_in_each_event_count": 8,
        "events_per_center_by_group": [4, 12],
        "expected_rate_interval": expected_rate_interval,
        "expected_bootstrap_group_counts": [rate_low, rate_high],
        "endpoints": known,
    }


def cli_failures(protocol_path: Path, registration: dict) -> list[dict]:
    results = []
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        reg = temp / "registration.json"
        panel = temp / "panel.json"
        panel.write_text("{}")
        modified = temp / "protocol.json"
        modified.write_bytes(protocol_path.read_bytes() + b"\n")
        output = temp / "output.json"

        def rejected(label, candidate, reason):
            process = subprocess.run(
                [
                    sys.executable, str(evaluator.__file__), "--protocol", str(candidate),
                    "--registration", str(reg), "--panel", str(panel), "--output", str(output),
                ],
                capture_output=True, text=True, check=False,
            )
            require(process.returncode == 2 and reason in process.stderr, f"CLI did not reject {label}")
            require(not output.exists(), f"CLI wrote an acceptance report for {label}")
            results.append({"case": label, "rejected": True, "reason": process.stderr.strip()})

        reg.write_text(json.dumps(registration))
        rejected("modified_protocol_bytes", modified, "frozen protocol SHA-256 mismatch")
        reg.write_text('{"scope":"other",' + json.dumps(registration)[1:])
        rejected("duplicate_json_field", protocol_path, "duplicate JSON field: scope")
    return results


def verify(protocol: dict) -> dict:
    registration, panel = fixture(protocol)
    rejections = membership_failures(protocol, registration, panel)
    known = evaluate(protocol, registration, panel)
    num_centers = protocol["synthetic"]["centers_per_layer"]
    draws = protocol["synthetic"]["draws_per_center"]
    known_total = len(protocol["synthetic"]["layers"]) * len(protocol["synthetic"]["windows"])
    known_total *= len(protocol["laws"]) * (protocol["projections"] * len(protocol["probabilities"]) + 1)
    endpoints = known["endpoints"]
    require(len(endpoints) == known_total, "Incomplete endpoint denominator")
    require(len({endpoint_key(item) for item in endpoints}) == known_total, "Duplicate endpoint records")
    require(bool(known["precision_passed"]), "Strong positive fixture has failed precision")
    require(known["formal_handoff_ready"] is False, "Synthetic report opened formal handoff")
    for endpoint in endpoints:
        require(bool(endpoint["passed"]), "Independent-center endpoint should pass")
        require(endpoint["events"] == num_centers * 4, "Incorrect exceedance count")
        require(endpoint["contributing_centers"] == num_centers, "Incorrect contributor count")
        require(list(endpoint["probability_interval"]) == [4 / draws] * 2, "Incorrect probability interval")
        require(endpoint["probability_halfwidth"] == 0.0, "Incorrect probability halfwidth")
        if endpoint["projection"] is None:
            require(endpoint["quantile_interval"] is None, "Joint endpoint unexpectedly has a quantile")
        else:
            require(list(endpoint["quantile_interval"]) == [8.0, 8.0], "Incorrect absolute quantile interval")
    # A synchronized cyclic permutation of pair IDs and G/P observations leaves
    # the statistics unchanged. Center-table order is irrelevant as well.
    permuted_registration, permuted_panel = deepcopy(registration), deepcopy(panel)
    permuted_panel["rows"].reverse()
    for row in permuted_panel["rows"]:
        registered = next(item for item in permuted_registration["layers"][row["layer"]] if item["id"] == row["id"])
        shift = int(row["id"].rsplit("-", 1)[1]) + 1
        for item in (registered, row):
            original = item["pair_keys"]
            item["pair_keys"] = original[shift:] + original[:shift]
        for values_by_law in row["windows"].values():
            for law, original in values_by_law.items():
                values_by_law[law] = original[shift:] + original[:shift]
    permuted_panel["registration_sha256"] = canonical_digest(permuted_registration)
    permuted = evaluate(protocol, permuted_registration, permuted_panel)
    comparable = sorted(map(endpoint_summary, endpoints), key=endpoint_key)
    require(
        comparable == sorted(map(endpoint_summary, permuted["endpoints"]), key=endpoint_key),
        "Synchronized G/P realization permutation changed an endpoint",
    )
    # Forty total events are insufficient when their realization IDs belong to
    # only ten independent parameter centers. Other projections remain unchanged.
    sparse_panel = deepcopy(panel)
    layer = protocol["synthetic"]["layers"][0]
    window = protocol["synthetic"]["windows"][0]
    for center, row in enumerate(sparse_panel["rows"][:num_centers]):
        for amplitude in row["windows"][window]["P"]:
            amplitude[5] = 0.25
            if center >= 10:
                amplitude[4] = 0.25
        if center >= 8:
            quiet_rows = [amplitude for amplitude in row["windows"][window]["P"] if abs(amplitude[6]) == 0.25]
            for index, amplitude in enumerate(quiet_rows[:8]):
                amplitude[6] = 12.0 if index < 4 else 8.0
    sparse = evaluate(protocol, registration, sparse_panel)
    require(not bool(sparse["precision_passed"]), "Concentrated/empty fixture reported precise evidence")
    failing = {
        endpoint["projection"]: endpoint
        for endpoint in sparse["endpoints"]
        if endpoint["layer"] == layer and endpoint["window"] == window
        and endpoint["law"] == "P" and endpoint["probability"] in (0.999, "0.999")
    }
    concentrated, empty = failing[4], failing[5]
    require(
        concentrated["events"] == 40 and concentrated["contributing_centers"] == 10
        and not bool(concentrated["passed"]),
        "Concentrated fixture did not reproduce 40 events in ten clusters",
    )
    require(
        empty["events"] == 0 and empty["contributing_centers"] == 0 and not bool(empty["passed"]),
        "Empty endpoint was accepted despite no events",
    )
    return {
        "authorization": protocol["authorization"],
        "scope": registration["scope"],
        "formal_handoff_ready": False,
        "strong_fixture": {
            "num_endpoints": known_total,
            "passed": True,
            "events_per_endpoint": num_centers * 4,
            "contributing_centers_per_endpoint": num_centers,
            "probability_interval": [4 / draws] * 2,
            "quantile_interval": [8.0, 8.0],
        },
        "paired_permutation_invariance": True,
        "event_guard_cases": [endpoint_summary(concentrated), endpoint_summary(empty)],
        "binomial_cluster_oracle": binomial_oracle(protocol, sparse, layer, window),
        "precision_boundaries": gate_boundaries(protocol),
        "structural_rejections": rejections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    report = verify(protocol)
    report["cli_rejections"] = cli_failures(args.protocol, fixture(protocol)[0])
    report["protocol_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(
        f"Passed {report['strong_fixture']['num_endpoints']} endpoint known answers, "
        f"{len(report['structural_rejections']) + len(report['cli_rejections'])} rejection tests, "
        "paired permutation and binomial cluster oracle checks."
    )


if __name__ == "__main__":
    main()
