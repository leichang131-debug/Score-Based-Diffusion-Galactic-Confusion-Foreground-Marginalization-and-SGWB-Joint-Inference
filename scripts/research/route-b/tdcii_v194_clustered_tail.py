#!/usr/bin/env python3
"""Independent-center tail intervals for the frozen Workline E development panel."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


PROTOCOL_SHA256 = "4677823e1a13cc5d9f336cf35ed054aadd1b93752798e2a65384d12b9e3170fc"
HEX_KEY = re.compile(r"[0-9a-f]{64}")


def canonical_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def precision_gate(events, contributing_centers, halfwidth, limit):
    """Require both effective support checks together with the precision check."""
    return events >= 40 and contributing_centers >= 12 and 0 <= halfwidth <= limit


def _exact_fields(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label} has missing or unexpected fields")


def _unique_string(value, seen, label, hexadecimal=False):
    if not isinstance(value, str) or not value or (hexadecimal and not HEX_KEY.fullmatch(value)):
        raise ValueError(f"invalid {label}")
    if value in seen:
        raise ValueError(f"duplicate {label}")
    seen.add(value)


def _panel_arrays(protocol, registration, panel):
    _exact_fields(registration, ("scope", "root", "windows", "draws_per_center", "layers"), "registration")
    _exact_fields(panel, ("scope", "root", "registration_sha256", "rows"), "panel")
    settings = protocol["synthetic"]
    for value in (registration, panel):
        if value["scope"] != settings["known_answer_scope"] or type(value["root"]) is not int or value["root"] != settings["root"]:
            raise ValueError("unauthorized scope or random stream")
    windows = settings["windows"]
    repeats = settings["draws_per_center"]
    n = settings["centers_per_layer"]
    laws = protocol["laws"]
    shape = (repeats, protocol["projections"])
    if registration["windows"] != windows or registration["draws_per_center"] != repeats:
        raise ValueError("registration has different windows or repeat count")
    if panel["registration_sha256"] != canonical_digest(registration):
        raise ValueError("registration fingerprint mismatch")
    _exact_fields(registration["layers"], settings["layers"], "registered layers")

    registered = {}
    center_ids, center_keys, theta_keys, pair_keys = set(), set(), set(), set()
    for layer in settings["layers"]:
        entries = registration["layers"][layer]
        if not isinstance(entries, list) or len(entries) != n:
            raise ValueError(f"incomplete center denominator in {layer}")
        for entry in entries:
            _exact_fields(entry, ("id", "center_key", "theta_key", "pair_keys"), "center registration")
            _unique_string(entry["id"], center_ids, "center ID")
            _unique_string(entry["center_key"], center_keys, "center key", hexadecimal=True)
            _unique_string(entry["theta_key"], theta_keys, "parameter key", hexadecimal=True)
            if not isinstance(entry["pair_keys"], list) or len(entry["pair_keys"]) != repeats:
                raise ValueError("incomplete pair denominator")
            for key in entry["pair_keys"]:
                _unique_string(key, pair_keys, "pair key", hexadecimal=True)
            registered[entry["id"]] = (layer, entry)

    if not isinstance(panel["rows"], list) or len(panel["rows"]) != len(registered):
        raise ValueError("incomplete panel denominator")
    seen = set()
    arrays = {}
    for row in panel["rows"]:
        _exact_fields(row, ("id", "center_key", "theta_key", "layer", "pair_keys", "windows"), "panel row")
        _unique_string(row["id"], seen, "panel center ID")
        record = registered.get(row["id"])
        if record is None or row["layer"] != record[0]:
            raise ValueError("unregistered center or inconsistent layer")
        if any(row[key] != record[1][key] for key in ("center_key", "theta_key", "pair_keys")):
            raise ValueError("center identity or ordered pair list does not match registration")
        _exact_fields(row["windows"], windows, "center windows")
        for window in windows:
            _exact_fields(row["windows"][window], laws, "observation laws")
            for law in laws:
                values = np.asarray(row["windows"][window][law])
                if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
                    raise ValueError("expected finite real repeats by projection matrix")
                arrays[row["id"], window, law] = np.abs(values.astype(np.float64))

    return {
        layer: {
            (window, law): np.stack(
                [arrays[entry["id"], window, law] for entry in registration["layers"][layer]]
            )
            for window in windows
            for law in laws
        }
        for layer in settings["layers"]
    }


def _empirical_rank(size, probability):
    return math.ceil(size * probability)


class ClusterPercentiles:
    """One shared multinomial center resample matrix for a complete layer."""

    def __init__(self, centers, draws, root, layer_index):
        self.draws = draws
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, layer_index, 0])))
        self.weights = rng.multinomial(centers, np.full(centers, 1 / centers), size=draws)
        self.event_distribution = {}

    def count_interval(self, counts, left_rank, right_rank):
        key = counts.tobytes()
        if key not in self.event_distribution:
            totals = self.weights @ counts
            positions = np.array([left_rank - 1, right_rank - 1])
            ordered = np.partition(totals, positions)
            self.event_distribution[key] = tuple(int(ordered[index]) for index in positions)
        return self.event_distribution[key]

    def quantile_interval(self, values, rank, left_rank, right_rank):
        nodes = np.unique(values)
        cdf = {}

        def cumulative_count(index):
            if index not in cdf:
                counts = np.count_nonzero(values <= nodes[index], axis=1).astype(np.int64)
                if np.all(counts == counts[0]):
                    cdf[index] = self.draws if counts.sum() >= rank else 0
                else:
                    cdf[index] = int(np.count_nonzero(self.weights @ counts >= rank))
            return cdf[index]

        def first_at_least(target):
            low, high = 0, len(nodes) - 1
            while low < high:
                mid = (low + high) // 2
                if cumulative_count(mid) >= target:
                    high = mid
                else:
                    low = mid + 1
            return float(nodes[low])

        return [first_at_least(left_rank), first_at_least(right_rank)]


def _summarize(layers, protocol, windows, n, repeats, root, draws):
    """Reduce previously validated, equally replicated center arrays."""
    scoring = protocol["comparison"]
    size = n * repeats
    probabilities = protocol["probabilities"]
    thresholds = protocol["thresholds_gaussian_absolute"]
    marginal_count = len(layers) * len(windows) * len(protocol["laws"]) * protocol["projections"] * len(probabilities)
    probability_count = marginal_count + len(layers) * len(windows) * len(protocol["laws"])
    alpha = Fraction(str(scoring["alpha"]))

    def interval_ranks(family_size):
        tail = alpha / (2 * family_size)
        return _empirical_rank(draws, tail), _empirical_rank(draws, 1 - tail)

    rate_ranks = interval_ranks(probability_count)
    quantile_ranks = interval_ranks(marginal_count)
    low_axis, high_axis = scoring["joint_projections"]
    joint_threshold = thresholds[str(scoring["joint_threshold_probability"])]
    endpoints = []
    for layer_index, (layer, cells) in enumerate(layers.items()):
        bootstrap = ClusterPercentiles(n, draws, root, layer_index)
        for (window, law), values in cells.items():
            quantiles = {}
            for projection in range(protocol["projections"]):
                amplitude = values[:, :, projection]
                for probability in probabilities:
                    rank = _empirical_rank(size, Fraction(str(probability)))
                    quantiles[projection, probability] = (
                        amplitude > thresholds[str(probability)],
                        protocol["thresholds"]["max_probability_halfwidth"][str(probability)],
                        float(np.partition(amplitude.ravel(), rank - 1)[rank - 1]),
                        bootstrap.quantile_interval(amplitude, rank, *quantile_ranks),
                    )
            joint = (values[:, :, low_axis] > joint_threshold) & (values[:, :, high_axis] > joint_threshold)
            quantiles[None, None] = joint, scoring["joint_probability_halfwidth"], None, None
            for (projection, probability), (event, limit, quantile, quantile_interval) in quantiles.items():
                per_center = np.count_nonzero(event, axis=1).astype(np.int64)
                lower, upper = bootstrap.count_interval(per_center, *rate_ranks)
                events = int(per_center.sum())
                contributing = int(np.count_nonzero(per_center))
                exact_halfwidth = Fraction(upper - lower, 2 * size)
                endpoints.append({
                    "layer": layer, "window": window, "law": law, "projection": projection,
                    "probability": probability, "events": events,
                    "contributing_centers": contributing, "denominator": size,
                    "probability_estimate": events / size,
                    "probability_interval": [lower / size, upper / size],
                    "probability_halfwidth": float(exact_halfwidth), "probability_halfwidth_limit": limit,
                    "quantile": quantile, "quantile_interval": quantile_interval,
                    "passed": precision_gate(events, contributing, exact_halfwidth, Fraction(str(limit))),
                })

    return {
        "independent_centers_per_layer": n,
        "repeats_per_center": repeats, "bootstrap_draws_per_layer": draws,
        "probability_family_size": probability_count, "amplitude_family_size": marginal_count,
        "minimum_expected_resamples_per_probability_tail": float(draws * alpha / (2 * probability_count)),
        "precision_passed": all(endpoint["passed"] for endpoint in endpoints),
        "endpoints": endpoints,
    }


def evaluate(protocol, registration, panel):
    """Validate the complete synthetic panel before computing any endpoint."""
    if protocol.get("schema") != "tdcii-v194-step065a-workline-e-v1" or protocol.get("authorization") != "synthetic_and_read_only_design":
        raise ValueError("protocol does not authorize this development verifier")
    layers = _panel_arrays(protocol, registration, panel)
    settings = protocol["synthetic"]
    result = _summarize(
        layers, protocol, settings["windows"], settings["centers_per_layer"],
        settings["draws_per_center"], settings["root"], settings["bootstrap_draws"],
    )
    return {
        "scope": settings["known_answer_scope"],
        "bootstrap_resolution_is_formal": False,
        "formal_handoff_ready": False,
        **result,
    }


def _reject_repeated_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _read_json(data):
    return json.loads(data, object_pairs_hook=_reject_repeated_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        protocol_data = args.protocol.read_bytes()
        if hashlib.sha256(protocol_data).hexdigest() != PROTOCOL_SHA256:
            raise ValueError("frozen protocol SHA-256 mismatch")
        result = evaluate(_read_json(protocol_data), _read_json(args.registration.read_bytes()), _read_json(args.panel.read_bytes()))
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
