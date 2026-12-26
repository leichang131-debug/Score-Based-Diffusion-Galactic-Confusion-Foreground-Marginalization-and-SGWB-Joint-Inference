#!/usr/bin/env python3
"""Replay archived 60-coordinate D and normalized B density calculations."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_item04_grid import independent_density
from tdcii_item05_target import Target


CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
BASE = CONFIG / "tdcii-v191-step05-acc-formal.json"
STEPS = CONFIG / "tdcii-p66-lc54.json"
POINTS = RESULTS / "p66-tdcii-lc54/known-answer.npz"
PROBES = RESULTS / "v191-step04-confirmation/probe-physical.npz"
PROTOCOL = CONFIG / "v193-step0601/protocol.json"


def pair_budget(nominal, reference):
    pairs = np.array(list(combinations(range(len(nominal)), 2)))
    delta = nominal - reference
    error = delta[pairs[:, 0]] - delta[pairs[:, 1]]
    near = pairs[:, 1] < 19
    return {
        "near_pairs": int(near.sum()), "far_pairs": int((~near).sum()),
        "observation_count": error.shape[1],
        "max_near_nat": float(np.max(abs(error[near]))),
        "max_far_nat": float(np.max(abs(error[~near]))),
        "rmse_nat": float(np.sqrt(np.mean(error**2))),
    }


def gaussian(covariance, y, log_scale):
    factor = np.linalg.cholesky(covariance)
    z = solve_triangular(factor, y.T, lower=True, check_finite=False)
    return (-.5 * (z*z).sum(axis=0) - np.log(np.diag(factor)).sum()
            - .5 * y.shape[-1] * np.log(2 * np.pi) - log_scale)


def preflight(protocol_path):
    base = json.loads(BASE.read_text())
    config = json.loads(STEPS.read_text())
    protocol = json.loads(protocol_path.read_text())
    numerical = protocol["numerical"]
    thresholds = config["thresholds"]
    if protocol["difference_panel"]["steps"] != config["steps"]:
        raise ValueError("The finite-difference stencil changed")
    seeds = [2612692931, 2612692932]
    models = [Target({**base, "seed": seed}, "G").model for seed in seeds]
    exact = independent_density()
    with np.load(POINTS, allow_pickle=False) as f:
        theta, near = f["theta"], f["near"]
        archived, matched = f["marginal_reference"], f["marginal_matched"]
        ids = np.arange(4740).reshape(2, 395, 6)[:, base["positions"]].ravel()
        y = f["G_observations"][:, ids] / models[0].scale
    with np.load(PROBES, allow_pickle=False) as f:
        observations, probe_theta = f["obs"].reshape(-1, 60), f["theta"]

    actual = np.stack([gaussian(models[0].kernel.evaluate(point)[0], y, models[0].log_scale)
                       for point in theta])
    reference = np.stack([exact.at(point, y)[:, 0] for point in theta])
    # LC5.4 normalized in raw XYZ. Item 05 uses the stable XYZ basis.
    jacobian = 4 * len(base["positions"]) * np.log(6)

    def derivatives(values):
        minus, plus = values[near[..., 0]], values[near[..., 1]]
        step = np.array(config["steps"])[None, :, None]
        return (plus - minus) / (2 * step), (minus + plus - 2 * values[0]) / step**2

    score, curvature = derivatives(actual)
    ref_score, ref_curvature = derivatives(reference)
    e0 = pair_budget(matched, archived)["rmse_nat"]
    dense = {
        "absolute_nat": float(np.max(abs(actual - reference))),
        "worst_score_nat_per_u": float(np.max(abs(score - ref_score))),
        "worst_scaled_curvature": float(np.max(
            abs(curvature - ref_curvature) / np.maximum(1, abs(ref_curvature))
        )),
        **pair_budget(actual, reference),
        "e0_historical_marginal_matched_nat": e0,
        "allowed_pair_rmse_nat": min(thresholds["correlated_rmse_cap_nat"],
                                     thresholds["correlated_fraction_of_a_matched"] * e0),
    }
    residuals = []
    for point in np.concatenate((probe_theta, theta)):
        first, second = [m.clean_log_likelihood(observations, point) for m in models]
        np.testing.assert_array_equal(first[:, 0], second[:, 0])
        residuals.append(np.column_stack((first, second[:, 1])) - exact.at(point, observations))
    delta = np.asarray(residuals)
    historic = pair_budget(actual, archived - jacobian)
    gates = {
        "absolute_density": dense["absolute_nat"] <= numerical["local_density_witness_max_nat"],
        "near_and_far_pairs": max(dense["max_near_nat"], dense["max_far_nat"]) <= numerical["pointwise_strict_reference_pair_max_nat"],
        "relative_to_matched": dense["rmse_nat"] <= dense["allowed_pair_rmse_nat"],
        "direction_score": dense["worst_score_nat_per_u"] <= thresholds["approx_direction_rmse_nat_per_u"],
        "scaled_curvature": dense["worst_scaled_curvature"] <= thresholds["approx_curvature_scaled_rmse"],
        "same_observation_targets": bool(np.max(abs(delta)) <= numerical["local_density_witness_max_nat"]),
    }
    return {
        "passed": all(gates.values()),
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "gates": gates,
        "scope": "Historical 60-coordinate validation; no blind observations.",
        "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (BASE, POINTS, STEPS, PROBES)},
        "projected_dense": dense,
        "historical_comparison": {
            "removed_fixed_XYZ_jacobian_nat": float(jacobian),
            "absolute_nat": float(np.max(abs(actual - (archived - jacobian)))),
            **historic,
        },
        "both_weights_fixed_observation": {
            "observations": len(observations), "parameter_nodes": len(delta),
            "models": ["D", *[f"B-{seed}" for seed in seeds]],
            "max_absolute_nat": np.max(abs(delta), axis=(0, 1)).tolist(),
            "max_pair_nat": np.ptp(delta, axis=0).max(axis=0).tolist(),
        },
        "ode_error": "Analytic normalized dictionary density. No ODE call.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = parser.parse_args()
    result = preflight(args.protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if not result["passed"]:
        raise SystemExit("Numerical preflight did not pass")


if __name__ == "__main__":
    main()
