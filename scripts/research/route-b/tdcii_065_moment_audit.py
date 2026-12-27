"""Independent paired fourth-moment statistics for the v1.9.3 migration gate."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


FIELDS = ("diagonal", "mixed", "projection", "full")
MACHINE_TOL = 2e-11


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, shape, label):
    value = np.asarray(value, dtype=float)
    require(value.shape == shape and np.isfinite(value).all(), f"Invalid {label}: {value.shape}")
    return value


def verified_endpoint_row(record, window, candidate_names, theta):
    """Reconstruct the projection and full errors from their separate terms.

    Every error is the paired difference in squared errors with D. The spectral
    simulator provides optional enclosing intervals and a coordinate-refinement
    bound where projecting all sources into every native coordinate is costly.
    """
    dimension = int(window["dimension"])
    require(record["dimension"] == dimension, "Unexpected coordinate dimension")
    require(np.array_equal(record["theta"], theta), "Raw contractions do not bind the center")
    physical = record["physical"]
    candidates = record["candidates"]
    references = physical["directional_k4"]
    projection_count = len(references)
    require(projection_count >= 24 and projection_count == window["projection_count"],
            "Independent projections are incomplete")
    reference = finite(references, (projection_count,), "independent physical k4")
    coordinate_counts = (dimension, dimension * (dimension - 1) // 2)
    require(tuple(physical["coordinate_counts"]) == coordinate_counts,
            "Full diagonal or mixed denominator changed")
    require(physical["source_count"] > 0 and physical["full_source_contraction_count"] == physical["source_count"],
            "Full-tensor contraction lost unpruned physical sources")
    scales = finite(window["positive_scales"], (4,), "independent positive scales")
    require(np.all(scales > 0), "All four normalizations must be positive")
    denominators = np.asarray((*coordinate_counts, projection_count, 1), dtype=float)
    normalizer = denominators * np.square(scales)
    require(np.isfinite(normalizer).all() and np.all(normalizer > 0), "Degenerate normalization")
    raw_lower = []
    raw_upper = []
    raw_central = []
    raw_allowance = []
    for name in candidate_names:
        candidate = candidates[name]
        projection = finite(candidate["directional_k4"], (projection_count,), f"{name} independent k4")
        projection_terms = projection**2 - 2.0 * (projection * reference)
        projection_delta = math.fsum(projection_terms.tolist())
        norm_square = float(candidate["full_model_squared_norm"])
        inner = float(candidate["full_model_physical_inner"])
        full_delta = math.fsum((norm_square, -2.0 * inner))
        require(norm_square >= 0 and np.isfinite(full_delta), f"{name} invalid full tensor terms")
        # Relative comparison to contraction terms, not their cancellation.
        scale = max(norm_square, abs(2 * inner), abs(full_delta), 1e-300)
        require(abs(candidate["full_raw_squared_error_delta"] - full_delta) <= MACHINE_TOL * scale,
                f"{name} full contraction subtraction disagrees")
        lower = finite(candidate["coordinate_delta_lower"], (2,), f"{name} coordinate lower")
        upper = finite(candidate["coordinate_delta_upper"], (2,), f"{name} coordinate upper")
        point = finite(candidate["coordinate_delta_estimate"], (2,), f"{name} coordinate estimate")
        require(np.all(lower <= point) and np.all(point <= upper), f"{name} inconsistent coordinate enclosure")
        allowance = finite(candidate["numerical_absolute_allowance"], (4,), f"{name} numerical bounds")
        require(np.all(allowance >= 0), f"{name} negative numerical allowance")
        raw_lower.append(np.r_[lower, projection_delta, full_delta])
        raw_upper.append(np.r_[upper, projection_delta, full_delta])
        raw_central.append(np.r_[point, projection_delta, full_delta])
        raw_allowance.append(allowance)
    raw_lower, raw_upper, raw_central, raw_allowance = map(
        np.asarray, (raw_lower, raw_upper, raw_central, raw_allowance)
    )
    return {
        "lower": (raw_lower - raw_allowance) / normalizer,
        "upper": (raw_upper + raw_allowance) / normalizer,
        "estimate": raw_central / normalizer,
        "numerical": raw_allowance / normalizer,
        "enclosure_width": (raw_upper - raw_lower) / normalizer,
        "exact_coordinate_contraction": bool(physical["coordinate_contraction_exact"]),
    }


def paired_bootstrap_means(frame, iterations, seed, chunk_size=128):
    """Share the same whole-center resample across endpoints and windows."""
    frame = np.asarray(frame, dtype=float)
    n, endpoints = frame.shape
    require(n >= 2 and np.isfinite(frame).all(), "Too few independent finite centers")
    require(iterations >= 16_000, "Too few whole-center resamples")
    rng = np.random.Generator(np.random.PCG64(seed))
    results = np.empty((iterations, endpoints))
    digest = hashlib.sha256()
    offsets = np.arange(chunk_size, dtype=np.int64)[:, None] * n
    for start in range(0, iterations, chunk_size):
        size = min(chunk_size, iterations - start)
        ids = rng.integers(0, n, size=(size, n), dtype=np.int64)
        digest.update(ids.astype("<u4", copy=False).tobytes())
        counts = np.bincount((ids + offsets[:size]).ravel(), minlength=size * n).reshape(size, n)
        results[start:start + size] = counts @ frame / n
    return results, digest.hexdigest()


def gate_result(endpoint_means, iterations, alpha):
    """One-sided numerical-enclosed percentile bounds and MC tail resolution."""
    lower_sample = endpoint_means[:, 0]
    upper_sample = endpoint_means[:, 1]
    high = np.quantile(upper_sample, 1.0 - alpha, axis=0, method="linear")
    low = np.quantile(lower_sample, alpha, axis=0, method="linear")
    # Conditional bootstrap simulation resolution. Coverage design is separate.
    expected_tail_draws = iterations * alpha
    return {
        "lower_descriptive": low.tolist(),
        "upper": high.tolist(),
        "alpha_each": alpha,
        "expected_tail_draws": expected_tail_draws,
    }


def validate_registration(protocol, panel):
    require(panel["plan_id"] == protocol["plan_id"] and panel["phase"] == protocol["phase"],
            "Wrong development or formal panel")
    names = tuple(protocol["candidate_names"])
    require(len(names) == 2 and len(set(names)) == 2, "Both frozen training seeds are required")
    window_ids = [w["id"] for w in protocol["windows"]]
    strata = [x["id"] for x in protocol["strata"]]
    require(window_ids and len(window_ids) == len(set(window_ids)) and
            strata and len(strata) == len(set(strata)), "Duplicate or absent registration groups")
    require(panel["weights"] == protocol["weights"], "Frozen weights differ")
    require(len(protocol["weights"]) == 2, "Both weight receipts required")
    pooling_weights = finite([x["weight"] for x in protocol["strata"]], (len(strata),), "stratum weights")
    require(np.all(pooling_weights > 0) and math.isclose(float(pooling_weights.sum()), 1, abs_tol=1e-12),
            "Frozen strata weights must be positive and sum to one")
    require(protocol["bootstrap_draws"] >= 16000, "Insufficient bootstrap draws")
    require(protocol["phase"] in ("development_A", "development_B", "known_answer"),
            "Formal statistics are sealed pending a separately signed sample-size protocol")
    return names


def audit(protocol, panel):
    candidate_names = validate_registration(protocol, panel)
    windows = protocol["windows"]
    window_ids = set(w["id"] for w in windows)
    strata = protocol["strata"]
    by_layer = {layer["id"]: [] for layer in strata}
    ids = set()
    points = set()
    missing = []
    for center in panel["centers"]:
        require(center["layer"] in by_layer, "Undeclared parameter layer")
        theta = finite(center["theta"], (10,), "center")
        tid = center["id"]
        require(tid not in ids and tuple(theta) not in points, "Duplicate center ID or point")
        require(np.isfinite(center["nearest_training_distance"]) and center["nearest_training_distance"] > 0,
                "Invalid nearest-training distance")
        require(set(center["windows"]).issubset(window_ids), "Undeclared frequency window")
        ids.add(tid)
        points.add(tuple(theta))
        by_layer[center["layer"]].append(center)

    comparisons = len(strata) * len(windows)
    iterations = int(protocol["bootstrap_draws"])
    alpha_original = 0.05 / (4 * comparisons)
    alpha_expanded = 0.05 / (8 * comparisons)
    require(alpha_expanded * iterations >= protocol.get("minimum_expected_tail_draws", 50),
            "Bootstrap quantile does not meet registered tail resolution")
    reports = {}
    for layer_number, layer in enumerate(strata):
        layer_id = layer["id"]
        registered = int(layer["centers"])
        centers = sorted(by_layer[layer_id], key=lambda row: row["id"])
        require(len(centers) <= registered, "Extra centers outside frozen denominator")
        complete = []
        for window in windows:
            wid = window["id"]
            observed = sum(wid in row["windows"] for row in centers)
            complete.append(observed == registered and registered >= 2)
            if not complete[-1]:
                missing.append([layer_id, wid, registered, observed])
        report = {
            "registered_centers": registered, "observed_centers": len(centers),
            "effective_centers_each_endpoint": len(centers),
            "nearest_training_distance_minimum": min(
                (x["nearest_training_distance"] for x in centers), default=None
            ),
            "nearest_training_distance_maximum": max(
                (x["nearest_training_distance"] for x in centers), default=None
            ),
            "windows": {},
        }
        reports[layer_id] = report
        if not any(complete):
            continue
        active_windows = [window for window, ready in zip(windows, complete) if ready]
        rows = [
            [verified_endpoint_row(row["windows"][window["id"]], window, candidate_names, row["theta"])
             for window in active_windows]
            for row in centers
        ]
        def field(key):
            return np.asarray([[record[key] for record in center] for center in rows])
        estimate, lower, upper = map(field, ("estimate", "lower", "upper"))
        frame = np.stack((lower, upper), axis=1)
        boot, index_sha = paired_bootstrap_means(
            frame.reshape(registered, -1), iterations,
            np.random.SeedSequence([protocol["bootstrap_seed"], layer_number])
        )
        boot = boot.reshape(iterations, 2, len(active_windows), 2, 4)
        report["bootstrap_index_sha256"] = index_sha
        empirical_extreme_atom = 1.0 / registered**registered
        report["smallest_extreme_resample_mass"] = empirical_extreme_atom
        report["expanded_tail_below_extreme_resampling_atom"] = alpha_expanded < empirical_extreme_atom
        report["original_tail_below_extreme_resampling_atom"] = alpha_original < empirical_extreme_atom
        for window_index, window in enumerate(active_windows):
            values = boot[:, :, window_index]
            original = gate_result(values[..., :2], iterations, alpha_original)
            expanded = gate_result(values, iterations, alpha_expanded)
            original_upper = np.asarray(original["upper"])
            expanded_upper = np.asarray(expanded["upper"])
            report["windows"][window["id"]] = {
                "means_by_seed": estimate[:, window_index].mean(axis=0).tolist(),
                "minimum_by_seed": estimate[:, window_index].min(axis=0).tolist(),
                "maximum_by_seed": estimate[:, window_index].max(axis=0).tolist(),
                "counts_point_delta_gt_zero_by_seed": (estimate[:, window_index] > 0).sum(axis=0).tolist(),
                "maximum_numerical_padding_by_seed": field("numerical")[:, window_index].max(axis=0).tolist(),
                "maximum_coordinate_width_by_seed": field("enclosure_width")[:, window_index].max(axis=0).tolist(),
                "complete_exact_coordinate_count": sum(
                    row[window_index]["exact_coordinate_contraction"] for row in rows
                ),
                "original": original,
                "expanded": expanded,
                "original_pass": bool(np.all(original_upper <= 0)),
                "expanded_pass": bool(np.all(expanded_upper <= 0) and np.all(expanded_upper[:, -1] < 0)),
            }
    both = (not missing) and all(
        record["original_pass"] and record["expanded_pass"]
        for report in reports.values() for record in report["windows"].values()
    )
    return {
        "family_fields": FIELDS,
        "candidates": candidate_names,
        "stage": protocol["phase"],
        "planned_stratum_windows": comparisons,
        "paired_centers_observed": len(ids),
        "missing_denominator": missing,
        "status_by_stratum": reports,
        "moment_statistical_gates_pass": bool(both),
        "formal_065a_eligible": False,
        "independent_power_and_diagnostic_receipts_required": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [p.read_bytes() for p in (args.plan, args.panel)]
    output = audit(*map(json.loads, inputs))
    output["plan_sha256"], output["panel_sha256"] = [hashlib.sha256(x).hexdigest() for x in inputs]
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
