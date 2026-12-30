#!/usr/bin/env python3
"""Confirm the selected synthetic D2 objective and unchanged normalized density."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np
import torch

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v194_d2_axis_loss import axis_projection_loss
from tdcii_v194_d2_stability_common import (
    axis_weight_array, load_protocol, phase_rng, selection_for_phase,
)


DENSITY_ORACLE = Path("scripts/research/route-b/verify-tdcii-v194-step065a-d2-density.py")
DENSITY_ORACLE_PIN = "629e2da53b8e6b59f44eaada5a65065e095b00b8ed53055a4a93930bd1b35728"
NORMALIZED_DENSITY = Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
CONFIRMATION_ROLE = 430
ABSOLUTE_SQUARED_FLOOR = 1e-12


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def maximum_absolute(array):
    return float(np.max(np.abs(array)))


def invariant_errors(model, points, rng):
    groups, rank = model.deltas.shape
    permutation = np.stack([rng.permutation(rank) for _ in range(groups)])
    order = np.arange(groups - 1, -1, -1)
    signs = rng.choice([-1., 1.], size=(groups, rank))
    axes = np.take_along_axis(model.directions, permutation[:, :, None], axis=1)
    changed = GroupedNormalization(
        (axes * signs[:, :, None])[order],
        np.take_along_axis(model.deltas, permutation, axis=1)[order],
        model.weights[order],
        model.strength,
    )
    rows = [(model.evaluate(points, alpha=alpha), changed.evaluate(points, alpha=alpha))
            for alpha in (0., .29, .77, 1.)]
    return {
        "group_axis_sign_invariant_log_ratio_nat": max(
            maximum_absolute(a.log_ratio - b.log_ratio) for a, b in rows),
        "group_axis_sign_invariant_white_score_abs": max(
            maximum_absolute(a.white_score_correction - b.white_score_correction) for a, b in rows),
    }


def mass_gradient_check(gram, m, labels, radius, axis_coefficient, ridge, rng, spec):
    """Independent gradient in amplitude coordinates for one normalized objective."""
    dimension = len(m)
    scale = max(math.fsum(float(x) ** 2 for x in labels), ABSOLUTE_SQUARED_FLOOR)
    weights = axis_weight_array(labels, label_radius=radius)
    independently_computed = np.array([
        1. / max(float(b) ** 2, ABSOLUTE_SQUARED_FLOOR, scale / dimension, float(u) ** 2)
        for b, u in zip(labels, radius, strict=True)
    ])
    weight_error = maximum_absolute(weights / independently_computed - 1.)
    residual = gram @ m - labels
    expected_tensor = 2. * residual / scale
    expected_axis = (2. / dimension) * (gram.T @ (weights * residual))
    expected_ridge = (2. * ridge / dimension) * m
    reference = expected_tensor + axis_coefficient * expected_axis + expected_ridge
    gram_t = f64(gram)
    m_t = f64(m).requires_grad_(True)
    b_t = f64(labels)
    actual_tensor = ((m_t @ gram_t) * m_t - 2. * b_t * m_t).sum() / scale
    actual_axis = axis_projection_loss(m_t, b_t, gram_t, f64(weights))
    actual = actual_tensor + axis_coefficient * actual_axis + ridge * m_t.square().mean()
    axis_gradient, = torch.autograd.grad(actual_axis, m_t, retain_graph=True)
    base_gradient, = torch.autograd.grad(actual_tensor, m_t, retain_graph=True)
    off_objective = actual_tensor + 0. * actual_axis + 0. * m_t.square().mean()
    off_gradient, = torch.autograd.grad(off_objective, m_t, retain_graph=True)
    gradient, = torch.autograd.grad(actual, m_t)
    g = gradient.detach().numpy()
    g_axis = axis_gradient.detach().numpy()
    cap_mass_ratio = float(np.linalg.norm(expected_axis) / max(np.linalg.norm(expected_tensor), 1e-300))
    radius_bound_over = float(np.max(weights) - dimension / scale)
    # A finite difference in scaled amplitude coordinates keeps the stencil
    # physical at both tiny and O(1) targets. The analytical/AD check is still
    # evaluated in the original mass coordinates.
    direction = rng.normal(size=dimension)
    direction *= math.sqrt(scale) / np.linalg.norm(direction)

    def axis_objective(vector):
        remainder = gram @ vector - labels
        return float(np.mean(independently_computed * remainder ** 2))

    def objective(vector):
        tensor = float(vector @ (gram @ vector - 2. * labels)) / scale
        return tensor + axis_coefficient * axis_objective(vector) + ridge * float(np.mean(vector ** 2))

    def finite_difference_errors(function, gradient):
        directional = np.dot(gradient, direction)
        errors = []
        for step in spec["gradient_steps"]:
            derivative = (
                -function(m + 2. * step * direction) + 8. * function(m + step * direction)
                - 8. * function(m - step * direction) + function(m - 2. * step * direction)
            ) / (12. * step)
            errors.append(abs(float(derivative - directional)))
        return errors

    errors = finite_difference_errors(objective, g)
    axis_errors = finite_difference_errors(axis_objective, g_axis)
    axis_gradient_error = maximum_absolute(g_axis - expected_axis)
    gram_max = float(np.linalg.eigvalsh(gram)[-1])
    maximum_cap_excess = max(0., radius_bound_over * scale / dimension)
    checks = {
        "weights_independent_relative_error": weight_error <= 1e-14,
        "max_weight_bound": maximum_cap_excess <= 1e-14,
        "mass_gradient_bound": cap_mass_ratio <= gram_max + 1e-12 <= 2. + 2e-12,
        "torch_and_analytic_mass_gradient": maximum_absolute(g - reference) <= spec["gradient_abs"],
        "finite_difference_mass_gradient": max(errors) <= spec["gradient_abs"],
        "standalone_axis_torch_and_analytic_gradient": axis_gradient_error <= spec["gradient_abs"],
        "standalone_axis_finite_difference_gradient": max(axis_errors) <= spec["gradient_abs"],
        "zero_coefficient_control_matches_baseline_exactly": bool(
            torch.equal(actual_tensor, off_objective) and torch.equal(base_gradient, off_gradient)),
    }
    return {
        "center_squared_scale": scale,
        "floored_axes": int(np.count_nonzero(labels ** 2 <= max(ABSOLUTE_SQUARED_FLOOR, scale / dimension))),
        "label_radius_active_axes": int(np.count_nonzero(radius ** 2 > np.maximum(
            labels ** 2, max(ABSOLUTE_SQUARED_FLOOR, scale / dimension)))),
        "weights_independent_relative_error": weight_error,
        "maximum_weight": float(np.max(weights)),
        "gradient_axis_to_tensor_mass_norm_ratio": cap_mass_ratio,
        "gram_spectral_norm_bound": gram_max,
        "maximum_mass_gradient_abs_error": maximum_absolute(g - reference),
        "mass_gradient_fd_error": errors,
        "standalone_axis_gradient_abs_error": axis_gradient_error,
        "standalone_axis_gradient_fd_error": axis_errors,
        "checks": checks,
        "passed": all(checks.values()),
    }


def cap_checks(axes, rng, eta, rho, spec):
    rank = axes.shape[1]
    vectors = axes.reshape(2 * rank, -1)
    gram = (vectors @ vectors.T) ** 4
    # Exact-zero, very weak, and mixed-dynamic-range targets are known labels.
    # A positive radius on several weak axes exercises the fourth floor term.
    count = len(vectors)
    main_labels = np.zeros(count)
    active = rng.choice(count, size=9, replace=False)
    main_labels[active] = 10. ** rng.uniform(-8., -1., len(active))
    main_labels[active[0]] = .04
    k = 2. * spec["lambda"] * .25 * spec["delta_cap"] ** 4
    origins = rng.uniform(.01, .07, count)
    exact_zero = np.zeros(count)
    radius = np.zeros(count)
    radius[rng.choice(np.flatnonzero(main_labels == 0.), size=5, replace=False)] = .012
    cases = {
        "zero_labels": (origins * 1.e-6, exact_zero, exact_zero),
        "weak_labels": (origins * 1.e-6, main_labels * 1.e-6, exact_zero),
        "strong_weak_labels_with_registered_radius": (origins * k, main_labels, radius),
    }
    return {
        name: mass_gradient_check(gram, m, b, u, eta, rho, rng, spec)
        for name, (m, b, u) in cases.items()
    }


def weight_refusals():
    labels = np.zeros(256)
    invalid = {
        "wrong_axis_count": lambda: axis_weight_array(labels[:-1]),
        "nonfinite_label": lambda: axis_weight_array(labels + np.inf),
        "negative_radius": lambda: axis_weight_array(labels, labels - 1.),
        "bad_radius_shape": lambda: axis_weight_array(labels, labels[:-1]),
        "nonfinite_radius": lambda: axis_weight_array(labels, labels + np.inf),
    }
    results = {}
    for name, attempt in invalid.items():
        try:
            attempt()
        except ValueError:
            results[name] = True
        else:
            results[name] = False
    return results


def full_band_check(oracle, protocol, spec, rng, eta, ridge):
    frame_path = Path("results/research/route-b/v193-step064/frames.npz")
    with np.load(frame_path, allow_pickle=False) as frame_archive:
        axes = frame_archive["f395-0__axis"]
    frame_receipt = Path("results/research/route-b/v193-step064/panel-receipt.json")
    declared = json.loads(frame_receipt.read_bytes())["frames"]["f395-0"]["axis_sha256"]
    observed = sha256(np.ascontiguousarray(axes, dtype="<f8")).hexdigest()
    require(axes.shape == (2, 128, 4740) and observed == declared, "Changed signed 06.4 frame")
    rank, n = axes.shape[1:]
    cap = np.nextafter(spec["delta_cap"], 0.)
    delta = rng.uniform(.025, .66, size=(2, rank))
    delta[0, 0] = cap
    pi = rng.uniform(.28, .43)
    model = GroupedNormalization(axes, delta, [pi, 1. - pi], spec["lambda"])
    points = rng.normal(0., .81, size=(7, n))
    measured = model.evaluate(points)
    terminal = model.evaluate(points, alpha=0.)
    independent_density = oracle["dense_log_reference"](model, points)
    invariants = invariant_errors(model, points, rng)
    errors = {
        "full_dense_vs_independent_signed_log_ratio_nat": maximum_absolute(measured.log_ratio - independent_density),
        "vp_terminal_log_ratio_abs_nat": maximum_absolute(terminal.log_ratio),
        "vp_terminal_white_score_abs": maximum_absolute(terminal.white_score_correction),
        **invariants,
    }
    limits = oracle["limits_for"](errors, spec)
    caps = cap_checks(axes, rng, eta, ridge, spec)
    return {
        "source_sha256": protocol["input_sha256"][str(frame_path)],
        "signed_axes_sha256": observed,
        "axis_shape": list(axes.shape),
        "synthetic_observations_and_labels_only": True,
        "observation_sha256": oracle["array_sha"](points),
        "metrics": errors,
        "frozen_thresholds": limits,
        "objective": caps,
        "passed": bool(all(np.isfinite(errors[key]) and 0. <= errors[key] <= limit
                           for key, limit in limits.items()) and all(r["passed"] for r in caps.values())),
    }


def run(protocol, selection, protocol_path, selection_path):
    require(all(os.environ.get(name) == "1" for name in THREADS), "Freeze numerical thread count before launch")
    require(digest(DENSITY_ORACLE) == DENSITY_ORACLE_PIN, "Changed original independent density oracle")
    oracle = runpy.run_path(str(DENSITY_ORACLE))
    original = json.loads(oracle["REGISTERED"].read_bytes())["models"]
    spec = protocol["d2"]
    require((spec["groups"], spec["rank_per_group"], spec["lambda"], spec["delta_cap"])
            == (original["groups"], original["ranks"]["f395-0"], original["lambda"], original["delta_cap"]),
            "Density family changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rank, n = spec["rank_per_group"], spec["synthetic_dimension"]
    followup = protocol["followup"]
    require(followup["roles"]["density"] == CONFIRMATION_ROLE, "Changed independent density role")
    rng = phase_rng(protocol, "confirmation", CONFIRMATION_ROLE)
    candidate = selection["candidate"]
    eta = float(candidate["eta"])
    ridge = float(candidate["ridge"])
    cap = np.nextafter(spec["delta_cap"], 0.)
    points = rng.normal(0., .81, size=(7, n))
    points[:3, :2] = [[0., 0.], [2.2, -1.55], [-1.19, .91]]
    delta = np.zeros((2, rank))
    delta[:, :2] = rng.uniform(.48, .83, size=(2, 2))
    delta[0, 0] = cap
    p = rng.uniform(.27, .46)
    weight = np.asarray([p, 1. - p])
    dense_delta = cap * rng.uniform(.08, .997, size=delta.shape)
    dense_delta[0, 0] = cap
    angle_labels = ("cross_group_overlap", "near_singular", "duplicated_groups")
    angles = dict(zip(angle_labels, followup["confirmation_rotations"], strict=True))
    results = {}
    for name, angle in angles.items():
        axes = oracle["make_axes"](rank, n, angle)
        model = GroupedNormalization(axes, delta, weight, spec["lambda"])
        dense = GroupedNormalization(axes, dense_delta, weight, spec["lambda"])
        model_sha = oracle["array_sha"](model.directions, model.deltas, model.weights)
        errors, min_cov_eigenvalue, component_count = oracle["density_checks"](model, dense, points)
        derivatives, obs_sha = oracle["derivative_checks"](
            model, points, spec["gradient_steps"], spec["delta_cap"])
        errors.update(derivatives)
        errors.update(invariant_errors(dense, points, rng))
        limits = oracle["limits_for"](errors, spec)
        orthogonality = maximum_absolute(axes @ axes.transpose(0, 2, 1) - np.eye(rank))
        after = oracle["array_sha"](model.directions, model.deltas, model.weights)
        caps = cap_checks(axes, rng, eta, ridge, spec)
        checks = {
            "independent_density_and_derivative_thresholds": all(
                np.isfinite(errors[label]) and 0. <= errors[label] <= limit for label, limit in limits.items()),
            "ordered_axes_and_density_input_unchanged": model_sha == after,
            "orthogonality": orthogonality <= spec["orthogonality_abs"],
            "positive_conditional_covariance": min_cov_eigenvalue > 0.,
            "cap_and_mass_gradient_independent_checks": all(record["passed"] for record in caps.values()),
        }
        results[name] = {
            "rotation_radians": angle,
            "axes_sha256": oracle["array_sha"](axes),
            "model_sha256_before": model_sha,
            "model_sha256_after": after,
            "fixed_y_sha256": obs_sha,
            "quadrature_active_dimension": 2,
            "explicit_oracle_components": component_count,
            "minimum_dense_conditional_covariance_eigenvalue": min_cov_eigenvalue,
            "frozen_thresholds": limits,
            "metrics": errors,
            "within_group_orthogonality_abs": orthogonality,
            "objective": caps,
            "checks": checks,
            "passed": all(checks.values()),
        }
    rejected = oracle["rejection_checks"](model, points)
    full_band = full_band_check(oracle, protocol, spec, rng, eta, ridge)
    rejected_weights = weight_refusals()
    return {
        "schema": "tdcii-v194-d2-stability-independent-confirmation-v1",
        "scope": "synthetic_only_no_physical_qualification",
        "protocol_sha256": digest(protocol_path),
        "selection_sha256": digest(selection_path),
        "implementation_sha256": digest(Path(__file__)),
        "original_oracle_sha256": DENSITY_ORACLE_PIN,
        "unchanged_density_sha256": digest(NORMALIZED_DENSITY),
        "candidate": candidate,
        "selection_status": selection["status"],
        "confirmation_role": CONFIRMATION_ROLE,
        "stream_key": [followup["synthetic_root"], followup["phase_keys"]["confirmation"], CONFIRMATION_ROLE],
        "independent_observation_sha256": oracle["array_sha"](points),
        "quadrature": {"active_range": [-12., 12.], "orders": [192, 256], "gaussian_complement": n - 2},
        "cases": results,
        "full_band_signed_frame": full_band,
        "density_rejections": rejected,
        "weight_rejections": rejected_weights,
        "passed": bool(all(record["passed"] for record in results.values())
                       and all(rejected.values()) and all(rejected_weights.values()) and full_band["passed"]),
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    selection = selection_for_phase(args.selection, protocol)
    receipt = run(protocol, selection, args.protocol, args.selection)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")
    require(receipt["passed"], "Independent synthetic confirmation did not pass")


if __name__ == "__main__":
    main()
