#!/usr/bin/env python3
"""Audit 60- and 4,740-dimensional shared solves on fixed TDC II inputs."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import (
    FrequencyGaussianLayout, TDCIIFrequencyGaussian,
)
from sgwb_diffusion.likelihoods.tdcii_shared_gaussian import (
    DegenerateTemplateGram, solve_shared,
)
from sgwb_diffusion.physics.tdcii_coherent_foreground import pack_xyz


PROTOCOL = Path("configs/research/route-b/v193-step0606/protocol.json")
RESULTS = Path("results/research/route-b")
PARENT = Path("configs/research/route-b/v193-step0605/protocol.json")
PHYSICAL_MANIFEST = RESULTS / "v193-step0604/physical-reference.json"
QUADRATURES = RESULTS / "v193-step0602/waveform-quadratures.npz"
SMALL_INPUT = RESULTS / "v191-step04-confirmation/probe-physical.npz"
FULL_INPUT = RESULTS / "p66-tdcii-lc54/known-answer.npz"
WINDOW_HASHES = {
    "projected": "5037c36335ebff0cd0c31b26335c3198cb17445f93bbec6d40b5e6c366874b23",
    "full": "884bf392da02e6e9b617c31a32ccd4b387dc10dd95a3cb50b4ee464610d19792",
}


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def array_digest(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8")).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def require(passed, label):
    if not passed:
        raise ValueError(label)


def max_abs(left, right):
    return float(np.max(np.abs(left-right)))


def column_error(result, reference):
    return float(np.max(np.linalg.norm(result-reference, axis=0)/np.linalg.norm(reference, axis=0)))


def values_error(result, reference):
    return float(np.linalg.norm(result-reference)/np.linalg.norm(reference))


def measured(call, count=5):
    samples = []
    for _ in range(count):
        started = perf_counter()
        output = call()
        samples.append(perf_counter()-started)
    return output, samples


class CountedFactor:
    """Delegate to the exact factor while measuring shared pass counts."""

    def __init__(self, factor):
        self.factor = factor
        self.calls = {"whiten": 0, "whiten_adjoint": 0, "density_from_whitened": 0}

    @property
    def tree(self):
        return self.factor.tree

    def whiten(self, rhs):
        self.calls["whiten"] += 1
        return self.factor.whiten(rhs)

    def whiten_adjoint(self, rhs):
        self.calls["whiten_adjoint"] += 1
        return self.factor.whiten_adjoint(rhs)

    def logpdf_from_whitened(self, white, *, raw_xyz_measure):
        self.calls["density_from_whitened"] += 1
        return self.factor.logpdf_from_whitened(white, raw_xyz_measure=raw_xyz_measure)


def check_group(shared, start, end, reference_white, min_rcond, prefix, arrays):
    selected = np.arange(start, end)
    projections = shared.joint_projection(selected, min_rcond=min_rcond)
    white = shared.template_white[:, selected]
    white_axes = solve_triangular(projections.lower, white.T, lower=True, check_finite=False)
    direct_gram = white_axes @ white_axes.T
    independently_whitened = reference_white[:, shared.observation_white.shape[1]+selected]
    reference_lower = cholesky(independently_whitened.T@independently_whitened, lower=True)
    reference_projection = solve_triangular(
        reference_lower, independently_whitened.T @ reference_white[:, :shared.observation_white.shape[1]],
        lower=True, check_finite=False,
    )
    arrays[f"{prefix}_scores"] = projections.scores
    arrays[f"{prefix}_gram"] = direct_gram
    arrays[f"{prefix}_direct_white_scores"] = white_axes @ shared.observation_white
    arrays[f"{prefix}_dense_scores"] = reference_projection
    arrays[f"{prefix}_cholesky"] = projections.lower
    return {
        "column_indices": selected.tolist(),
        "normalized_gram_rcond": projections.reciprocal_condition,
        "score_max_direct_white_abs": max_abs(projections.scores, arrays[f"{prefix}_direct_white_scores"]),
        "score_max_dense_abs": max_abs(projections.scores, reference_projection),
        "score_relative_dense": values_error(projections.scores, reference_projection),
        "unit_gram_max_abs": max_abs(direct_gram, np.eye(len(selected))),
        "minimum_cholesky_diagonal": float(projections.lower.diagonal().min()),
    }


def zero_external_core(cross, positions, left, right):
    """Supply a rank-one external cross block for rejection testing."""
    return np.eye(cross.shape[0], 1), np.zeros(1), np.eye(cross.shape[1], 1)


def check_reject(factor, observed, physical, gates, target_correlation, matrix, layout, leaf):
    # Build the near-collinear group in exact covariance-white coordinates.
    white = factor.whiten(physical[:, :2])
    independent, _ = np.linalg.qr(white, mode="reduced")
    rho = target_correlation
    pair_white = np.column_stack((
        independent[:, 0],
        rho*independent[:, 0]+np.sqrt(1-rho*rho)*independent[:, 1],
    ))
    pair = factor.unwhiten(pair_white)
    batch = solve_shared(factor, observed[:, :1], pair)
    condition_message = ""
    try:
        batch.joint_projection(min_rcond=gates["normalized_gram_rcond_min"])
    except DegenerateTemplateGram as exc:
        condition_message = str(exc)
    require(condition_message != "", "The near-collinear group must be rejected intact")

    exact_equal_rejection = False
    try:
        solve_shared(factor, observed[:, :1], pair[:, [0, 0]]).joint_projection()
    except DegenerateTemplateGram:
        exact_equal_rejection = True

    truncated_rejection = False
    truncated = TDCIIFrequencyGaussian.factor(layout, matrix, leaf_width=leaf, rank=1)
    try:
        solve_shared(truncated, observed[:, :1], pair)
    except ValueError as exc:
        truncated_rejection = "full-rank" in str(exc)

    reduced_core_rejection = False
    frozen = TDCIIFrequencyGaussian.factor(layout, matrix, leaf_width=leaf, cross_builder=zero_external_core)
    try:
        solve_shared(frozen, observed[:, :1], pair)
    except ValueError as exc:
        reduced_core_rejection = "full-rank" in str(exc)

    mismatch_rejection = False
    try:
        solve_shared(factor, observed[:, :1], pair[:-1])
    except ValueError:
        mismatch_rejection = True
    require(exact_equal_rejection and truncated_rejection and reduced_core_rejection and mismatch_rejection,
            "Shared interface accepted an inadmissible solve")
    return {
        "expected_rcond": (1-rho)/(1+rho),
        "two_scalar_projections_still_finite": bool(np.isfinite(batch.scalar_projections()).all()),
        "near_collinear_group_rejection": condition_message,
        "duplicate_group_rejected": exact_equal_rejection,
        "truncated_factor_rejected": truncated_rejection,
        "reduced_external_core_rejected": reduced_core_rejection,
        "chart_dimension_mismatch_rejected": mismatch_rejection,
    }


def audit_dimension(label, covariance, observed, templates, bins, leaf, cfg, parent, arrays):
    spec = cfg["layout"]
    gates = cfg["gates"]
    dimension = len(covariance)
    observed_count, template_count = observed.shape[1], templates.shape[1]
    started = perf_counter()
    layout = FrequencyGaussianLayout.from_window(spec["fft_samples"], spec["days"], bins)
    require(layout.window.fingerprint == WINDOW_HASHES[label], "Frozen Hann map fingerprint changed")
    layout_seconds = perf_counter()-started
    started = perf_counter()
    factor = TDCIIFrequencyGaussian.factor(layout, covariance, leaf_width=leaf, rank=spec["rank"])
    factor_seconds = perf_counter()-started

    counted = CountedFactor(factor)
    shared = solve_shared(counted, observed, templates, raw_xyz_measure=True)
    require(counted.calls == {"whiten": 1, "whiten_adjoint": 1, "density_from_whitened": 1},
            "Gaussian batch used separate whitening or normalization calls")
    _, timings = measured(lambda: solve_shared(factor, observed, templates, raw_xyz_measure=True))
    rhs = np.concatenate((observed, templates), axis=1)
    _, observed_timings = measured(lambda: factor.solve(observed))
    _, template_timings = measured(lambda: factor.solve(templates))
    separate, separate_timings = measured(
        lambda: np.column_stack([factor.solve(col) for col in rhs.T]), count=1)
    combined = np.column_stack((shared.observation_solution, shared.template_solution))
    forward = np.column_stack((shared.observation_white, shared.template_white))

    started = perf_counter()
    balanced_cov = layout.covariance(covariance) / factor.scales[:, None] / factor.scales[None, :]
    dense_lower = cholesky(balanced_cov, lower=True, check_finite=False)
    dense_factor_seconds = perf_counter()-started

    permuted = layout.to_frequency(rhs)
    balanced_rhs = permuted / factor.scales[:, None]
    started = perf_counter()
    ref_white = solve_triangular(dense_lower, balanced_rhs, lower=True, check_finite=False)
    ref_solve = cho_solve((dense_lower, True), balanced_rhs, check_finite=False)
    dense_actions_seconds = perf_counter()-started
    result_balanced = factor.tree.solve(balanced_rhs)
    transform_ref_solve = layout.frequency_adjoint(ref_solve / factor.scales[:, None])
    white_gram = forward.T @ forward
    gram = rhs.T @ combined
    expected_gram = ref_white.T @ ref_white

    expected_template_white = ref_white[:, observed_count:]
    direct_scalar = shared.template_white.T @ shared.observation_white
    direct_scalar /= np.linalg.norm(shared.template_white, axis=0)[:, None]
    expected_scalar = expected_template_white.T @ ref_white[:, :observed_count]
    expected_scalar /= np.linalg.norm(expected_template_white, axis=0)[:, None]
    projected = shared.scalar_projections()

    zero = shared.corrected_logpdf(np.zeros(observed_count))
    standalone_raw = factor.logpdf(observed, raw_xyz_measure=True)
    standalone_stable = factor.logpdf(observed)
    channel_jacobian = (dimension//3)*np.log(6.)
    dense_logdet = 2*(np.log(dense_lower.diagonal()).sum()+np.log(factor.scales).sum()-layout.window.logabsdet)
    reference_density = (
        -.5*(dimension*np.log(2*np.pi)+dense_logdet+np.sum(ref_white[:, :observed_count]**2, axis=0))
        + channel_jacobian
    )
    balanced_residual = factor.tree.matvec(result_balanced)
    raw_residual = covariance @ combined

    arrays.update({
        f"{label}_obs": observed,
        f"{label}_templates": templates,
        f"{label}_shared_precision": combined,
        f"{label}_dense_precision": transform_ref_solve,
        f"{label}_shared_white": forward,
        f"{label}_dense_white": ref_white,
        f"{label}_shared_balanced_precision": result_balanced,
        f"{label}_dense_balanced_precision": ref_solve,
        f"{label}_balanced_rhs": balanced_rhs,
        f"{label}_balanced_restored_rhs": balanced_residual,
        f"{label}_raw_restored_rhs": raw_residual,
        f"{label}_scalar_scores": projected,
        f"{label}_direct_white_scalar_scores": direct_scalar,
        f"{label}_dense_scalar_scores": expected_scalar,
        f"{label}_raw_density": shared.gaussian_logpdf,
        f"{label}_stable_density": standalone_stable,
        f"{label}_dense_raw_density": reference_density,
        f"{label}_standalone_raw_density": standalone_raw,
        f"{label}_zero_correction_density": zero,
        f"{label}_bins": bins,
    })
    groups = [(16, 24), (24, 32)] if label == "projected" else [(0, 16)]
    group_timings = []
    group_metrics = []
    for first, last in groups:
        started = perf_counter()
        group_metrics.append(check_group(shared, first, last, ref_white,
                                         gates["normalized_gram_rcond_min"], f"{label}_group_{first}", arrays))
        group_timings.append(perf_counter()-started)

    metrics = {
        "batch_vs_column_precision_relative": column_error(combined, separate),
        "dense_precision_balanced_relative": column_error(result_balanced, ref_solve),
        "dense_precision_input_chart_relative": column_error(combined, transform_ref_solve),
        "dense_shared_gram_relative": values_error(gram, expected_gram),
        "dense_whitened_gram_relative": values_error(white_gram, expected_gram),
        "balanced_restored_rhs_relative": column_error(balanced_residual, balanced_rhs),
        "input_chart_restored_rhs_relative": column_error(raw_residual, rhs),
        "scalar_scores_max_direct_white_abs": max_abs(projected, direct_scalar),
        "scalar_scores_max_dense_abs": max_abs(projected, expected_scalar),
        "scalar_scores_dense_relative": values_error(projected, expected_scalar),
        "zero_correction_max_abs_nat": max_abs(zero, standalone_raw),
        "xyz_jacobian_once_max_abs_nat": max_abs(standalone_raw-standalone_stable, channel_jacobian),
        "dense_logdet_max_abs_nat": max_abs(factor.logdet, dense_logdet),
        "dense_raw_logpdf_max_abs_nat": max_abs(shared.gaussian_logpdf, reference_density),
    }
    relative_gate = gates["full_shared_balanced_reference_relative"]
    zero_gate = gates["zero_correction_max_abs_nat"]
    passed = (
        all(metrics[name] <= relative_gate for name in (
            "batch_vs_column_precision_relative", "dense_precision_balanced_relative",
            "dense_precision_input_chart_relative", "dense_shared_gram_relative",
            "dense_whitened_gram_relative", "balanced_restored_rhs_relative", "scalar_scores_dense_relative",
        ))
        and all(metrics[name] <= zero_gate for name in ("zero_correction_max_abs_nat", "xyz_jacobian_once_max_abs_nat"))
    )
    errors = {}
    if label == "projected":
        passed = (
            passed
            and max(metrics["scalar_scores_max_direct_white_abs"], metrics["scalar_scores_max_dense_abs"],
                    *(g["score_max_direct_white_abs"] for g in group_metrics),
                    *(g["score_max_dense_abs"] for g in group_metrics)) <= gates["small_projection_max_abs"]
            and max(g["unit_gram_max_abs"] for g in group_metrics) <= gates["small_whitened_gram_max_abs"]
            and metrics["dense_raw_logpdf_max_abs_nat"] <= zero_gate
        )
        errors = check_reject(factor, observed, templates, gates,
                              cfg["ratio_controls"]["near_collinear_axis_correlation"],
                              covariance, layout, leaf)
    else:
        inherited_full_absolute_gate = parent["error_budget"]["full_direct_reference_absolute_nat_max"]
        passed = (
            passed
            and max(g["unit_gram_max_abs"] for g in group_metrics) <= relative_gate
            and max(g["score_relative_dense"] for g in group_metrics) <= relative_gate
            and max(metrics["dense_raw_logpdf_max_abs_nat"], metrics["dense_logdet_max_abs_nat"])
            <= inherited_full_absolute_gate
        )
    return {
        "passed": bool(passed),
        "real_dimension": dimension,
        "observation_columns": observed_count,
        "template_columns": template_count,
        "scalar_projections": observed_count*template_count,
        "factorizations_in_shared_batch": 1,
        "factor_actions_in_shared_batch": counted.calls,
        "fixed_window_fingerprint": layout.window.fingerprint,
        "leaf_width_bins": leaf,
        "relative_covariance_truncation_bound": factor.tree.relative_covariance_error_bound,
        "factor_storage_bytes": factor.tree.storage_bytes,
        "observation_array_sha256": array_digest(observed),
        "template_array_sha256": array_digest(templates),
        "timings_seconds": {
            "fixed_window_setup": layout_seconds,
            "exact_covariance_and_factor_setup": factor_seconds,
            "shared_batch": timings,
            "data_only_solve": observed_timings,
            "template_only_solve": template_timings,
            "serial_solve_one_column_at_time": separate_timings,
            "independent_dense_factor_setup": dense_factor_seconds,
            "independent_dense_whitening_and_solve": dense_actions_seconds,
            "joint_gram_and_projection_with_reference": group_timings,
        },
        "comparisons": metrics,
        "joint_groups": group_metrics,
        "negative_controls": errors,
    }


def run(protocol, physical_cache, out):
    cfg = load_json(protocol)
    for name in (PARENT, PHYSICAL_MANIFEST, QUADRATURES, SMALL_INPUT, FULL_INPUT):
        require(digest(name) == cfg["pinned_sha256"][str(name)], f"Input changed: {name}")
    parent = load_json(PARENT)
    covariance_identity = cfg["public_covariance_anchor"]
    require(covariance_identity == load_json(PHYSICAL_MANIFEST)["matrices"][0], "Changed anchor registration")
    covariance_file = physical_cache / covariance_identity["file"]
    require(digest(covariance_file) == covariance_identity["sha256"], "Changed exact covariance anchor")

    spec = cfg["layout"]
    full_d, small_d = spec["full_dimensions"], spec["projected_dimensions"]
    bins = np.arange(spec["inclusive_full_bins"][0], spec["inclusive_full_bins"][1]+1)
    mini = np.arange(full_d).reshape(spec["days"], len(bins), 6)[:, spec["projection_positions"]].ravel()
    require(len(mini) == small_d and np.array_equal(bins[spec["projection_positions"]], spec["projection_bins"]),
            "Changed 60-dimensional projection")
    anchor = np.load(covariance_file, mmap_mode="r", allow_pickle=False)
    require(anchor.shape == (full_d, full_d), "Changed covariance shape")
    small_anchor = anchor[np.ix_(mini, mini)]
    with np.load(QUADRATURES, allow_pickle=False) as f:
        ids = f["source_ids"]
        require(np.array_equal(ids, cfg["shared_solve"]["physical_template_source_ids"])
                and np.array_equal(f["fft_bins"], bins), "Wrong source ordering or FFT grid")
        templates = pack_xyz(np.stack((f["a"], f["b"]), axis=1)).reshape(len(ids)*2, full_d).T
    require(templates.shape[1] == cfg["shared_solve"]["full_physical_template_count"], "Template count changed")
    with np.load(SMALL_INPUT, allow_pickle=False) as f:
        scaled = f["obs"]
        require(scaled.shape == (4, 1, 2, small_d), "Changed 60-dimensional G/P probes")
        small_observed = (scaled.reshape(8, small_d)*f["scale"]).T
    with np.load(FULL_INPUT, allow_pickle=False) as f:
        g = f["G_observations"]
        require(g.shape == (64, full_d), "Changed historical G probe array")
        full_observed = g[:8].T.copy()
    random = cfg["development_randomness"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([
        random["root"], random["roles"]["shared_templates"],
    ])))
    generated = rng.standard_normal((small_d, cfg["shared_solve"]["simulated_single_templates"]))
    generated *= np.sqrt(small_anchor.diagonal())[:, None]
    small_templates = np.column_stack((templates[mini], generated))
    require(small_templates.shape[1] == cfg["shared_solve"]["small_single_templates"]
            and small_templates.shape[1]*small_observed.shape[1] == cfg["shared_solve"]["small_scalar_projections"],
            "Small template denominator differs from the frozen plan")
    arrays = {"physical_source_ids": ids, "small_projection_indices": mini, "small_covariance": small_anchor}
    small = audit_dimension("projected", small_anchor, small_observed, small_templates,
                            bins[spec["projection_positions"]], spec["projected_leaf_max_bins"], cfg, parent, arrays)
    full = audit_dimension("full", anchor, full_observed, templates,
                           bins, spec["full_leaf_max_bins"], cfg, parent, arrays)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "shared-solve.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)

    report = {
        "schema": "TDC II v1.9.3 06.0.6 exact shared Gaussian solve",
        "passed": small["passed"] and full["passed"],
        "protocol_sha256": digest(protocol),
        "covariance_sha256": digest(covariance_file),
        "physical_templates": [
            {"column": 2*i+phase, "source_id": int(source), "phase_rad": phase*np.pi/2}
            for i, source in enumerate(ids) for phase in (0, 1)
        ],
        "coordinate_scope": "Exact covariance at the public engineering anchor applied to fixed observed and template right-hand sides",
        "shared_solve_counts_by_phase": {"projected": small, "full": full},
        "reference_arrays_sha256": digest(path),
        "legacy_sampling": cfg["legacy_sampling"],
        "independent_physical_confirmation_opened": False,
        "sampling_or_training_started": False,
    }
    with (out / "shared-solve.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    require(report["passed"], "An exact shared Gaussian check exceeded its registered tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--physical-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.protocol, args.physical_cache, args.out)


if __name__ == "__main__":
    main()
