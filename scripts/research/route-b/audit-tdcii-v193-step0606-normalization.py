#!/usr/bin/env python3
"""Check normalized correction controls and explicit two-day DWD phase integrals."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, roots_hermitenorm

from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import (
    FrequencyGaussianLayout,
    TDCIIFrequencyGaussian,
)
from sgwb_diffusion.likelihoods.tdcii_normalized_correction import (
    integrate_random_phase_log_ratio,
    mix_gaussian_log_ratios,
    moment_matched_gaussian_mixture_log_ratio,
    unit_phase_grid,
)
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.likelihoods.tdcii_shared_gaussian import (
    DegenerateTemplateGram,
    solve_shared,
)


WAVEFORMS = "results/research/route-b/v193-step0602/waveform-quadratures.npz"
PROBES = "results/research/route-b/v191-step04-confirmation/probe-physical.npz"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def symmetric_log_ratio(projected, offsets):
    offsets = np.atleast_1d(offsets)
    covariance = np.eye(len(offsets)) - np.outer(offsets, offsets)
    return moment_matched_gaussian_mixture_log_ratio(
        projected, [.5, .5], np.stack([-offsets, offsets]), covariance,
    )


def expectation(ratios, white, weights):
    coeff = np.exp(ratios) * weights
    return np.r_[coeff.sum(), white @ coeff, ((white * coeff) @ white.T).ravel()]


def repeated_axis_integral(delta):
    """Evaluate integral q_delta^2 / phi_1 by completing each pair's square."""
    variance = 1 - delta**2
    means = np.array([-delta, delta])
    precision = 2 / variance - 1
    exponent = (means[:, None] + means[None, :])**2 / (2 * precision * variance**2)
    exponent -= (means[:, None]**2 + means[None, :]**2) / (2 * variance)
    return np.exp(exponent).mean() / (variance * np.sqrt(precision))


def check_normalization(protocol):
    settings = protocol["ratio_controls"]
    order = settings["quadrature_order"]
    nodes, weights = roots_hermitenorm(order)
    white = np.stack(np.meshgrid(nodes, nodes, indexing="ij")).reshape(2, -1)
    weights = np.outer(weights, weights).ravel() / (2 * np.pi)
    rho = settings["overlap_axis_correlation"]
    direction = np.array([rho, np.sqrt(1 - rho**2)])
    delta1, delta2, delta3 = settings["positive_scalar_shifts"]
    delta_joint = settings["joint_block_shifts"]
    group_log_ratios = np.stack([
        symmetric_log_ratio(white[:1], delta1) + symmetric_log_ratio(white[1:], delta2),
        symmetric_log_ratio((direction @ white)[None], delta3),
        symmetric_log_ratio(white, delta_joint),
    ])
    mixing_weights = settings["weights"]
    strengths = settings["lambda"]
    mixture_log_ratios = np.stack([
        mix_gaussian_log_ratios(group_log_ratios, mixing_weights, strength)
        for strength in strengths
    ])
    log_ratios = np.vstack([group_log_ratios, mixture_log_ratios])
    names = ["orthogonal_product", "overlapping_rotated_axis", "dependent_joint_block"]
    names.extend(["zero_correction", "strength_half_mixture", "strength_one_mixture"])
    expected_moments = np.r_[1, 0, 0, np.eye(2).ravel()]
    actual_moments = np.array([expectation(r, white, weights) for r in log_ratios])
    tolerance = protocol["gates"]["numerical_integral_max_abs"]
    minimum_ratios = np.exp(log_ratios.min(axis=1))
    near = settings["near_collinear_axis_correlation"]
    correlated = np.array([near, np.sqrt(1 - near**2)])
    correlated_pairs = np.array([direction @ white, correlated @ white, white[0]])
    incorrect_product = symmetric_log_ratio(white[:1], delta3)[None] + np.stack([
        symmetric_log_ratio(pair[None], delta3) for pair in correlated_pairs
    ])
    incorrect_mass = np.exp(incorrect_product) @ weights
    incorrect_duplicate_expected = repeated_axis_integral(delta3)
    invalid_group_weights_rejected = False
    try:
        mix_gaussian_log_ratios(group_log_ratios, [-.2, .9, .3], .5)
    except ValueError:
        invalid_group_weights_rejected = True
    if not (
        np.max(np.abs(actual_moments - expected_moments)) <= tolerance
        and np.min(minimum_ratios) > 0
        and np.max(np.abs(mixture_log_ratios[0])) == 0
        and np.all(incorrect_mass > 1 + tolerance)
        and abs(incorrect_mass[-1] - incorrect_duplicate_expected) <= tolerance
        and invalid_group_weights_rejected
    ):
        raise RuntimeError("Normalized density controls did not meet frozen tests")
    result = {
        "passed": True,
        "quadrature": f"{order} x {order} standard-normal Gauss-Hermite nodes",
        "tolerance": tolerance,
        "lambda": strengths,
        "group_weights": mixing_weights,
        "rotated_axis_rho": rho,
        "delta": [delta1, delta2, delta3, delta_joint],
        "case": names,
        "moment_order": ["mass", "mean1", "mean2", "cov11", "cov12", "cov21", "cov22"],
        "moment_errors": np.abs(actual_moments - expected_moments).tolist(),
        "minimum_grid_ratios": minimum_ratios.tolist(),
        "invalid_group_weights_rejected": invalid_group_weights_rejected,
        "incorrect_correlated_product": {
            "axis_correlations": [rho, near, 1.],
            "integrals": incorrect_mass.tolist(),
            "duplicate_analytic_integral": incorrect_duplicate_expected,
        },
    }
    return result, {"ratio_moments": actual_moments, "incorrect_product_integrals": incorrect_mass}


def direct_gaussian_phase_logpdf(white_base, observations, columns, order):
    """Independent higher-grid integration of each shifted 60D Gaussian density."""
    phases = unit_phase_grid(columns.shape[1] // 2, order)
    shifts = columns @ phases.T
    normalizer = observations.shape[0] * np.log(2 * np.pi)
    normalizer += 2 * np.log(np.diag(white_base)).sum()
    logpdf = []
    for observation in observations.T:
        white = solve_triangular(white_base, observation[:, None] - shifts, lower=True)
        logpdf.append(logsumexp(-.5 * (normalizer + np.sum(white**2, axis=0))) - np.log(len(phases)))
    return np.asarray(logpdf)


def packed_quadratures(waveforms, selected_bins, scale, ids):
    indices = np.searchsorted(waveforms["fft_bins"], selected_bins)
    np.testing.assert_array_equal(waveforms["fft_bins"][indices], selected_bins)
    columns = []
    for source_id in ids:
        source = int(np.flatnonzero(waveforms["source_ids"] == source_id).item())
        for name in ("a", "b"):
            stable = waveforms[name][source][:, indices] @ XYZ_BASIS.T
            packed = np.concatenate((stable.real, -stable.imag), axis=-1).ravel()
            columns.append(packed / scale)
    return np.column_stack(columns)


def check_phases(repo, protocol):
    settings = protocol["phase_controls"]
    layout = protocol["layout"]
    gates = protocol["gates"]
    sources = settings["source_ids"]
    phase_order = settings["periodic_nodes_per_axis"]
    direct_order = settings["direct_nodes_per_axis"]
    strip = settings["complex_strip_width"]
    target_norm = settings["individual_source_whitened_frobenius_norm"]
    center = settings["center"]
    if sources[0] != settings["single_source_id"] or settings["observation_laws"] != ["G", "P"]:
        raise ValueError("Single-source, paired cases or observation order mismatch")
    frequency_bins = np.array(layout["projection_bins"])
    with np.load(repo / WAVEFORMS) as waveforms, np.load(repo / PROBES) as probes:
        scale = probes["scale"]
        observations = probes["obs"][center, 0].T
        covariance = probes["covariance"][center] - probes["foreground_covariance"][center]
        columns = packed_quadratures(waveforms, frequency_bins, scale, sources)
    covariance = .5 * (covariance + covariance.T)
    lower = np.linalg.cholesky(covariance)
    white_columns = solve_triangular(lower, columns, lower=True)
    original_norms = np.linalg.norm(white_columns.T.reshape(2, -1), axis=1)
    factors = target_norm / original_norms
    columns *= np.repeat(factors, 2)[None, :]
    fixed_window_layout = FrequencyGaussianLayout.from_window(layout["fft_samples"], layout["days"], frequency_bins)
    chart_det = np.log(scale).sum()
    start = perf_counter()
    factor = TDCIIFrequencyGaussian.factor(
        fixed_window_layout, covariance * scale[:, None] * scale[None, :], leaf_width=layout["projected_leaf_max_bins"], rank=layout["rank"],
    )
    factor_seconds = perf_counter() - start
    start = perf_counter()
    shared = solve_shared(factor, observations * scale[:, None], columns * scale[:, None])
    batch_seconds = perf_counter() - start
    precision_shift = columns.T @ (shared.observation_solution * scale[:, None])
    gram = columns.T @ (shared.template_solution * scale[:, None])
    gram = .5 * (gram + gram.T)
    gram_ref = solve_triangular(lower, columns, lower=True)
    gram_ref = gram_ref.T @ gram_ref
    gram_error = np.max(np.abs(gram - gram_ref))
    m_ref = solve_triangular(lower, columns, lower=True).T @ solve_triangular(lower, observations, lower=True)
    m_error = np.max(np.abs(precision_shift - m_ref))
    log_background_raw = shared.gaussian_logpdf
    achieved_norms = np.sqrt(np.diag(gram).reshape(2, 2).sum(axis=1))
    rho = protocol["ratio_controls"]["near_collinear_axis_correlation"]
    near_axes = np.eye(layout["projected_dimensions"])[:, :2]
    near_axes[:, 1] = rho * near_axes[:, 0] + np.sqrt(1 - rho**2) * near_axes[:, 1]
    near_lift = factor.unwhiten(near_axes)
    near_shared = solve_shared(factor, observations * scale[:, None], near_lift)
    near_rejected = False
    try:
        near_shared.joint_projection(min_rcond=gates["normalized_gram_rcond_min"])
    except DegenerateTemplateGram:
        near_rejected = True
    if not near_rejected:
        raise RuntimeError("Shared solver accepted the near-collinear negative control")

    cases = []
    arrays = {
        "phase_observations_scaled": observations,
        "phase_covariance_c0_scaled": covariance,
        "phase_quadratures_scaled": columns,
        "phase_chart_scale": scale,
        "phase_gram": gram,
        "phase_m": precision_shift,
        "phase_gram_direct": gram_ref,
        "phase_m_direct": m_ref,
    }
    for count in (1, 2):
        size = 2 * count
        H = columns[:, :size]
        current_gram = gram[:size, :size]
        cov_matched = covariance + .5 * H @ H.T
        begin = perf_counter()
        matched = TDCIIFrequencyGaussian.factor(
            fixed_window_layout, cov_matched * scale[:, None] * scale[None, :],
            leaf_width=layout["projected_leaf_max_bins"], rank=layout["rank"],
        )
        log_matched_raw = matched.logpdf(observations * scale[:, None])
        matched_seconds = perf_counter() - begin
        begin = perf_counter()
        integration = integrate_random_phase_log_ratio(
            precision_shift[:size], current_gram, nodes_per_source=phase_order, strip=strip,
        )
        integration_seconds = perf_counter() - begin
        log_reference = direct_gaussian_phase_logpdf(lower, observations, H, direct_order) - chart_det
        dense_matched_factor = np.linalg.cholesky(cov_matched)
        white_matched = solve_triangular(dense_matched_factor, observations, lower=True)
        dense_matched_logpdf = -0.5 * (
            len(cov_matched) * np.log(2 * np.pi)
            + 2 * np.log(np.diag(dense_matched_factor)).sum()
            + np.sum(white_matched**2, axis=0)
        ) - chart_det
        matched_density_error = np.max(np.abs(log_matched_raw - dense_matched_logpdf))
        log_true_raw = shared.corrected_logpdf(integration.log_ratio)
        log_ratio_matched = log_true_raw - log_matched_raw
        direct_ratio_matched = log_reference - dense_matched_logpdf
        check_back = log_matched_raw + log_ratio_matched
        nodes = unit_phase_grid(count, phase_order)
        centered = nodes - nodes.mean(axis=0)
        shifts = H @ centered.T
        moment_rel = np.linalg.norm(covariance + shifts @ shifts.T / len(nodes) - cov_matched)
        moment_rel /= np.linalg.norm(cov_matched)
        mean_max = np.max(np.abs(H @ nodes.mean(axis=0)))
        reference_error = np.max(np.abs(log_true_raw - log_reference))
        normalized_ratio = bool(np.all(np.isfinite(log_ratio_matched)) and np.all(np.exp(log_ratio_matched) > 0))
        block_overlap = float(np.linalg.norm(current_gram[:2, 2:])) if count == 2 else 0.
        difference = np.zeros_like(log_true_raw)
        if count == 2:
            independent = current_gram.copy()
            independent[:2, 2:] = independent[2:, :2] = 0
            missing_cross_block = integrate_random_phase_log_ratio(
                precision_shift, independent, nodes_per_source=phase_order, strip=strip,
            )
            difference = integration.log_ratio - missing_cross_block.log_ratio
        if not (
            max(integration.log_density_error_bound) <= gates["phase_ref_max_abs_nat"]
            and max(reference_error, matched_density_error) <= gates["phase_ref_max_abs_nat"]
            and max(gram_error, m_error, moment_rel, mean_max) <= gates["numerical_integral_max_abs"]
            and normalized_ratio
            and np.max(np.abs(check_back - log_reference)) <= gates["phase_ref_max_abs_nat"]
            and (count == 1 or block_overlap > 1e-10 and max(abs(difference)) > 1e-10)
        ):
            raise RuntimeError(f"Explicit phase control {count} failed the frozen checks")
        cases.append({
            "source_ids": sources[:count],
            "matched_D_factors": 1,
            "matched_D_factor_and_logpdf_seconds": matched_seconds,
            "phase_grid_nodes_per_source": integration.nodes_per_source,
            "direct_reference_nodes_per_source": direct_order,
            "phase_grid_seconds": integration_seconds,
            "phase_grid_log_error_bound_nat": integration.log_density_error_bound.tolist(),
            "phase_grid_log_absolute_integral_error_bound": integration.log_absolute_integral_error_bound.tolist(),
            "matched_moment_relative_error": float(moment_rel),
            "phase_mean_max_abs_scaled": float(mean_max),
            "direct_gaussian_logpdf_difference_nat": float(reference_error),
            "matched_D_direct_logpdf_difference_nat": float(matched_density_error),
            "joint_gram_cross_block_frobenius": block_overlap,
            "joint_minus_ignore_crossblock_log_ratio_nat": difference.tolist(),
            "log_ratio_matched_D_nat": log_ratio_matched.tolist(),
            "direct_ratio_matched_D_nat": direct_ratio_matched.tolist(),
            "positive_finite_ratios": normalized_ratio,
        })
        suffix = f"_{count}_sources"
        arrays["phase_log_ratio" + suffix] = integration.log_ratio
        arrays["phase_base_raw" + suffix] = log_background_raw
        arrays["phase_matched_raw" + suffix] = log_matched_raw
        arrays["phase_direct_matched_raw" + suffix] = dense_matched_logpdf
        arrays["phase_direct_raw" + suffix] = log_reference
        arrays["phase_log_ratio_matched" + suffix] = log_ratio_matched
        arrays["phase_grid_log_error_bound" + suffix] = integration.log_density_error_bound
    return {
        "passed": True,
        "reference_chart": "packed stable XYZ, 2 days x 5 bins x 6 real coordinates",
        "covariance_C0": "Probe-0 covariance minus its entire archived Galactic foreground covariance",
        "covariance_D": "Add each controlled phase-randomized source once by D=C0+HH^T/2",
        "observations": ["probe-0/G", "probe-0/P"],
        "source_amplitude_multipliers": factors.tolist(),
        "source_original_white_frobenius": original_norms.tolist(),
        "source_final_white_frobenius": achieved_norms.tolist(),
        "strip_width": strip,
        "frozen_log_error_gate_nat": gates["phase_ref_max_abs_nat"],
        "near_collinear_rejected_at_frozen_rcond": near_rejected,
        "near_collinear_independent_control_batches": 1,
        "base_C0_factors": 1,
        "base_C0_factor_seconds": factor_seconds,
        "base_C0_batch_solves": 1,
        "base_C0_batch_observations": 2,
        "base_C0_batch_templates": 4,
        "base_C0_batch_seconds": batch_seconds,
        "gram_difference_max_abs": float(gram_error),
        "phase_projection_difference_max_abs": float(m_error),
        "cases": cases,
    }, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol["stage"] != "v1.9.3 06.0.6":
        raise ValueError("Expected the v1.9.3 06.0.6 protocol")
    input_hashes = {p: digest(args.repo / p) for p in (WAVEFORMS, PROBES)}
    if any(h != protocol["pinned_sha256"][p] for p, h in input_hashes.items()):
        raise ValueError("Input SHA-256 disagrees with the frozen protocol")
    ratio_out, ratio_arrays = check_normalization(protocol)
    phase_out, phase_arrays = check_phases(args.repo, protocol)
    args.output.mkdir(exist_ok=True, parents=True)
    evidence = args.output / "normalization-audit.npz"
    np.savez_compressed(evidence, **ratio_arrays, **phase_arrays)
    report = {
        "stage": "v1.9.3 06.0.6",
        "passed": True,
        "protocol_sha256": digest(args.protocol),
        "input_sha256": input_hashes,
        "normalized_controls": ratio_out,
        "phase_marginalization": phase_out,
        "evidence_sha256": digest(evidence),
    }
    output = args.output / "normalization-audit.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
