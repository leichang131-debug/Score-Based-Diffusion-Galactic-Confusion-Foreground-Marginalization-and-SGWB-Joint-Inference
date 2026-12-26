#!/usr/bin/env python3
"""Recompute both frozen 60D mixture likelihoods with a shared exact Gaussian solve."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, ndtr, roots_hermitenorm

from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import (
    FrequencyGaussianLayout,
    TDCIIFrequencyGaussian,
)
from sgwb_diffusion.likelihoods.tdcii_normalized_correction import mix_gaussian_log_ratios
from sgwb_diffusion.likelihoods.tdcii_shared_gaussian import solve_shared
from tdcii_dictionary_training import chart
from tdcii_item04_grid import independent_density
from tdcii_item05_target import Target

CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
BASE = CONFIG / "tdcii-v191-step05-acc-formal.json"
PROTOCOL = CONFIG / "v193-step0606/protocol.json"
LAYOUT = CONFIG / "v193-step0605/protocol.json"
MODEL = CONFIG / "tdcii-v191-step028-redo.json"
KERNEL = RESULTS / "p66-tdcii-lc57/kernel/kernel.npz"
POINTS = RESULTS / "p66-tdcii-lc54/known-answer.npz"
PROBES = RESULTS / "v191-step04-confirmation/probe-physical.npz"
REDO = RESULTS / "v191-step028-redo"
ANCHOR = REDO / "weights/physical-anchor.npz"
GEOMETRY = REDO / "physical.npz"
MODEL_DECISION = REDO / "decision.json"
SEEDS = (2612692931, 2612692932)
WEIGHTS = tuple(REDO / "weights" / f"physical-B-{seed}.npz" for seed in SEEDS)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def max_abs(value):
    return float(np.max(np.abs(value)))


def signed_terms(projections, delta):
    """Each shifted, rescaled Normal divided by a unit Normal."""
    variance = 1 - delta**2
    offsets = projections[..., None] - delta * np.array([-1.0, 1.0])
    return -.5 * (np.log(variance) + offsets**2 / variance - projections[..., None]**2)


def log_mixture(projections, delta, weights, mass):
    # The two signs and each axis are separate components, including any
    # nonorthogonal axes. Integrating a component only needs its marginal.
    axis_log_ratio = logsumexp(signed_terms(projections, delta), axis=-1) - np.log(2.0)
    return mix_gaussian_log_ratios(axis_log_ratio, weights, mass)


def normalization(delta, weights, mass, rules, cut):
    integrals = np.array([
        np.sum(quadrature_weight[:, None] * np.exp(signed_terms(nodes, delta)), axis=0)
        for nodes, quadrature_weight in rules
    ])
    total = 1 - mass + mass * weights.sum() * integrals.mean(axis=1)
    means = delta * np.array([-1., 1.])
    sigma = np.sqrt(1 - delta**2)
    tails = ndtr((-cut - means) / sigma) + ndtr((means - cut) / sigma)
    reference_tail = 2 * ndtr(-cut)
    inside = (1 - mass) * (1 - reference_tail) + mass * weights.sum() * (1 - tails).mean()
    omitted = (1 - mass) * reference_tail + mass * weights.sum() * tails.mean()
    return integrals, total, inside, omitted


def stencils(values, near, steps, center):
    minus, plus = values[near[..., 0]], values[near[..., 1]]
    h = steps[None, :, None, None]
    return (plus - minus) / (2 * h), (minus + plus - 2 * values[center]) / h**2


def preflight(protocol):
    inputs = (BASE, LAYOUT, MODEL, KERNEL, POINTS, PROBES, GEOMETRY, ANCHOR, MODEL_DECISION, *WEIGHTS)
    identity = {str(path): digest(path) for path in inputs}
    if any(protocol["pinned_sha256"].get(path) != value for path, value in identity.items()):
        raise ValueError("Frozen input digest mismatch in B replay")
    spec = protocol["archived_model"]
    if (
        tuple(spec["training_seeds"]) != SEEDS
        or spec["dictionary_axes_per_seed"] != read(MODEL_DECISION)["dictionary_selected"]
        or protocol["layout"]["rank"] is not None
    ):
        raise ValueError("Frozen model identities or factor rank changed")
    return identity, spec


def audit(protocol_path):
    start = perf_counter()
    protocol = read(protocol_path)
    identity, spec = preflight(protocol)
    limits = protocol["gates"]
    base = read(BASE)
    prior_plan = read(LAYOUT)
    prior_error = prior_plan["error_budget"]
    models = [Target({**base, "seed": seed}, "G").model for seed in SEEDS]
    model = models[0]
    for field in ("templates", "scale", "basis"):
        np.testing.assert_array_equal(getattr(model, field), getattr(models[1], field))
    independent = independent_density()
    shape = runpy.run_path("scripts/research/route-b/verify-tdcii-risk-development.py")["frozen_shape"]
    mass = model.fit_opt["lambda_value"]
    options = {"cap": model.fit_opt["delta_cap"],
               "residual_logit_limit": model.fit_opt["residual_logit_limit"]}
    if mass != spec["lambda"] or not 0 < mass < 1:
        raise ValueError("Archived null-component weight changed")

    with np.load(PROBES, allow_pickle=False) as archive:
        anchors = archive["theta"]
        observations = archive["obs"][:, 0].reshape(-1, 60)
        np.testing.assert_array_equal(archive["scale"], model.scale)
    with np.load(POINTS, allow_pickle=False) as archive:
        historic, near = archive["theta"], archive["near"]
    theta = np.vstack((anchors, historic))
    near += len(anchors)

    layout_spec = protocol["layout"]
    if (observations.shape != (spec["probe_count"], layout_spec["projected_dimensions"])
            or len(theta) != spec["point_count"] or len(anchors) != 4 or len(historic) != 26
            or base["positions"] != layout_spec["projection_positions"]):
        raise ValueError("Archived model replay denominator or mask differs from the fixed plan")
    layout = FrequencyGaussianLayout.from_window(
        layout_spec["fft_samples"], layout_spec["days"], np.array(layout_spec["projection_bins"]),
    )
    scale = model.scale
    y = observations.T * scale[:, None]
    v = model.templates.T * scale[:, None]
    if v.shape[1] != spec["dictionary_axes_per_seed"]:
        raise ValueError("Frozen template count changed")

    rules = []
    for order in spec["normalization_quadrature_orders"]:
        nodes, weight = roots_hermitenorm(order)
        rules.append((nodes, weight / np.sqrt(2 * np.pi)))
    density, history, reference, projection_errors, ratios = [], [], [], [], []
    signed_norm, quadrature_mass, enclosed, tail_bound = [], [], [], []
    displacement, mixture_weights, factor_seconds, batch_seconds = [], [], [], []
    zero_error, raw_xyz_gap = [], []
    for point in theta:
        scaled_c, *_ = model.kernel.evaluate(point)
        physical_c = scaled_c * scale[:, None] * scale[None, :]
        before = perf_counter()
        factor = TDCIIFrequencyGaussian.factor(
            layout, physical_c, rank=None, leaf_width=layout_spec["projected_leaf_max_bins"],
        )
        factor_seconds.append(perf_counter() - before)
        before = perf_counter()
        batch = solve_shared(factor, y, v)
        projected = batch.scalar_projections()
        batch_seconds.append(perf_counter() - before)
        if projected.shape != (v.shape[1], y.shape[1]):
            raise ValueError("Template scalar projection orientation changed")

        triangular = np.linalg.cholesky(scaled_c)
        legacy_y = solve_triangular(triangular, observations.T, lower=True).T @ model.basis
        legacy_v = solve_triangular(triangular, model.templates.T, lower=True).T @ model.basis
        legacy_v /= np.linalg.norm(legacy_v, axis=1)[:, None]
        projection_errors.append(projected - legacy_v @ legacy_y.T)
        zero_error.append(batch.corrected_logpdf(0.0) - batch.gaussian_logpdf)
        raw = factor.logpdf_from_whitened(batch.observation_white, raw_xyz_measure=True)
        raw_xyz_gap.append(raw - batch.gaussian_logpdf - y.shape[0] / 3 * np.log(6.0))

        q = chart(model.cfg, point)
        row = [batch.gaussian_logpdf]
        shifts, weights, log_ratios, sign_rows, total_rows, bounds, tails = [], [], [], [], [], [], []
        for candidate in models:
            delta, _, w, _ = shape(q, np.zeros(10), model.anchor, candidate.states[0], options)
            if not (0 <= delta < 1) or not (np.isfinite(w).all() and np.all(w > 0)):
                raise ValueError("The frozen mixture has an invalid component")
            log_ratio = log_mixture(projected, delta, w, mass)
            row.append(batch.corrected_logpdf(log_ratio))
            shifts.append(delta)
            weights.append(w)
            log_ratios.append(log_ratio)
            sign_mass, total_mass, cumulative, omitted = normalization(
                delta, w, mass, rules, spec["normalization_tail_cut"],
            )
            sign_rows.append(sign_mass)
            total_rows.append(total_mass)
            bounds.append(cumulative)
            tails.append(omitted)
        density.append(np.column_stack(row))
        first, second = [candidate.clean_log_likelihood(observations, point) for candidate in models]
        np.testing.assert_array_equal(first[:, 0], second[:, 0])
        history.append(np.column_stack((first, second[:, 1])))
        reference.append(independent.at(point, observations))
        ratios.append(log_ratios)
        displacement.append(shifts)
        mixture_weights.append(weights)
        signed_norm.append(sign_rows)
        quadrature_mass.append(total_rows)
        enclosed.append(bounds)
        tail_bound.append(tails)

    density, history, reference = map(np.asarray, (density, history, reference))
    finite = np.isfinite(density).all()
    error = density - reference
    ratios = np.asarray(ratios).swapaxes(1, 2)
    weights, quadrature_mass, signed_norm, enclosed, tail_bound = map(
        np.asarray, (mixture_weights, quadrature_mass, signed_norm, enclosed, tail_bound),
    )
    steps = np.array(prior_plan["full_matrix"]["steps"])
    score, curvature = stencils(density, near, steps, len(anchors))
    score_ref, curvature_ref = stencils(reference, near, steps, len(anchors))
    score_error = np.abs(score - score_ref)
    curvature_error = np.abs(curvature - curvature_ref) / np.maximum(1, np.abs(curvature_ref))
    closure = max_abs(density[..., 1:] - density[..., :1] - ratios)
    ratio_values = np.exp(ratios)
    metrics = {
        "max_abs_projection": max_abs(projection_errors),
        "max_abs_historical_density_nat": np.max(np.abs(density - history), axis=(0, 1)).tolist(),
        "max_abs_independent_density_nat": np.max(np.abs(error), axis=(0, 1)).tolist(),
        "max_parameter_pair_discrepancy_nat": np.max(np.ptp(error, axis=0), axis=0).tolist(),
        "max_formula_closure_nat": closure,
        "max_zero_correction_gap_nat": max_abs(zero_error),
        "max_abs_raw_xyz_jacobian_gap_nat": max_abs(raw_xyz_gap),
        "max_fixed_observation_score_gap_nat_per_u": score_error.max(axis=(0, 1, 2)).tolist(),
        "max_fixed_observation_scaled_curvature_gap": curvature_error.max(axis=(0, 1, 2)).tolist(),
        "max_mass_error_by_gauss_hermite_order": np.max(np.abs(quadrature_mass - 1), axis=(0, 1)).tolist(),
        "max_signed_component_norm_error_final_gauss_hermite_order": max_abs(signed_norm[..., -1, :] - 1),
        "max_exact_normal_cdf_closure_error": max_abs(enclosed + tail_bound - 1),
        "max_omitted_mass_bound": float(tail_bound.max()),
        "max_convex_weight_sum_error": max_abs(weights.sum(axis=-1) - 1),
        "min_learned_positive_convex_weight": float(mass * weights.min()),
        "min_positive_ratio_observed": float(ratio_values.min()),
        "theoretical_ratio_floor": float(1 - mass),
        "conditional_displacement_min_max": [float(np.min(displacement)), float(np.max(displacement))],
    }
    gates = {
        "projection_replay": metrics["max_abs_projection"] <= limits["small_projection_max_abs"],
        "stable_measure_density": max(max(metrics["max_abs_historical_density_nat"]),
                                      max(metrics["max_abs_independent_density_nat"]),
                                      closure, max_abs(raw_xyz_gap)) <= limits["archived_model_replay_max_abs_nat"],
        "zero_correction": max_abs(zero_error) <= limits["zero_correction_max_abs_nat"],
        "parameter_reevaluation": bool(score_error.max() <= prior_error["direction_max_nat_per_u"]
                                       and curvature_error.max() <= prior_error["scaled_curvature_max"]),
        "density_finite_positive": bool(finite and np.isfinite(ratio_values).all() and (ratio_values > 0).all()
                                        and (ratio_values >= 1 - mass - np.finfo(float).eps).all()),
        "normalized_convex_mixture": max(max_abs(quadrature_mass[..., -1] - 1),
                                          metrics["max_signed_component_norm_error_final_gauss_hermite_order"],
                                          metrics["max_exact_normal_cdf_closure_error"], float(tail_bound.max()),
                                          metrics["max_convex_weight_sum_error"]) <= limits["numerical_integral_max_abs"],
    }
    result = {
        "passed": all(gates.values()),
        "scope": "Shared exact Gaussian solver replay of two frozen 60-real-coordinate B densities.",
        "model_seeds": list(SEEDS),
        "parameter_nodes": len(theta),
        "observations": len(observations),
        "laws": ["G", "P"],
        "density_columns": ["D", *[f"B-{seed}" for seed in SEEDS]],
        "physical_templates_per_factor": v.shape[1],
        "factor_count": len(theta),
        "batch_count": len(theta),
        "batch_rhs_per_point": v.shape[1] + y.shape[1],
        "stencil_steps": steps.tolist(),
        "normalization": {
            "law": "R=(1-lambda)+lambda*sum_i w_i*(N(t_i;delta,1-delta**2)+N(t_i;-delta,1-delta**2))/(2*N(t_i;0,1))",
            "proof": "Every t_i is marginal N(0,1) under D. Integration against D cancels its 1D denominator and leaves one per normalized signed component, regardless of cross-axis overlap. The convex weights including the reference component sum to one.",
            "measure": "Physical stable XYZ; the legacy fixed per-coordinate scale is represented in the full covariance determinant once.",
            "gauss_hermite_orders": spec["normalization_quadrature_orders"],
            "normalization_tail_cut": spec["normalization_tail_cut"],
        },
        "metrics": metrics,
        "gates": gates,
        "identity": identity,
        "protocol_sha256": digest(protocol_path),
        "timing_seconds": {"factor_total": float(sum(factor_seconds)), "factor_median": float(np.median(factor_seconds)),
                           "shared_batch_total": float(sum(batch_seconds)),
                           "shared_batch_median": float(np.median(batch_seconds)),
                           "audit_elapsed": perf_counter() - start},
    }
    arrays = dict(theta=theta, observations_scaled=observations, scale=scale, near=near, steps=steps,
                  density=density, history=history, independently_replayed=reference, ratios_log=ratios,
                  projection_errors=projection_errors, component_normalizers=signed_norm,
                  mixture_normalizers=quadrature_mass, enclosed=enclosed, tail_bound=tail_bound,
                  shifts=displacement, weights=weights, factor_seconds=factor_seconds, batch_seconds=batch_seconds)
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {extension: args.out / f"frozen-b.{extension}" for extension in ("json", "npz")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Refusing to overwrite a frozen B replay receipt")
    receipt, arrays = audit(args.protocol)
    with paths["npz"].open("xb") as evidence:
        np.savez_compressed(evidence, **arrays)
    receipt["arrays_sha256"] = digest(paths["npz"])
    with paths["json"].open("x") as log:
        json.dump(receipt, log, indent=2, allow_nan=False)
        log.write("\n")
    if not receipt["passed"]:
        raise SystemExit("Frozen B replay did not meet acceptance")


if __name__ == "__main__":
    main()
