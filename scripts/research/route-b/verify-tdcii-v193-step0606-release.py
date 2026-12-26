#!/usr/bin/env python3
"""Recompute 06.0.6 gates from the archived arrays and issue a narrow handoff."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp, ndtr, roots_hermitenorm


PROTOCOL = Path("configs/research/route-b/v193-step0606/protocol.json")
RESULTS = Path("results/research/route-b/v193-step0606")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def check_archive(root, stem, protocol_digest, archive_key):
    summary = load(root / f"{stem}.json")
    array_path = root / f"{stem}.npz"
    require(summary["passed"] and summary["protocol_sha256"] == protocol_digest,
            f"{stem} did not pass the frozen protocol")
    require(digest(array_path) == summary[archive_key], f"{stem} archive changed")
    with np.load(array_path, allow_pickle=False) as data:
        return summary, dict(data)


def upper(values):
    result = float(np.max(np.abs(values)))
    require(np.isfinite(result), "Non-finite verification statistic")
    return result


def gaussian_logpdf(lower, values, log_scale):
    white = solve_triangular(lower, values, lower=True)
    normalization = np.log(np.diag(lower)).sum() + log_scale
    normalization += .5 * len(lower) * np.log(2 * np.pi)
    return -.5 * np.sum(white**2, axis=0) - normalization


def verify_normalization(root, protocol, protocol_digest):
    summary, arrays = check_archive(root, "normalization-audit", protocol_digest, "evidence_sha256")
    gates = protocol["gates"]
    bound = gates["numerical_integral_max_abs"]
    moment_error = upper(arrays["ratio_moments"] - np.r_[1, 0, 0, 1, 0, 0, 1])
    rejected_masses = arrays["incorrect_product_integrals"]
    require(arrays["ratio_moments"].shape == (6, 7)
            and moment_error <= bound and rejected_masses.shape == (3,)
            and np.min(rejected_masses) > 1 + bound,
            "Grouped normalization controls or misnormalized product not reproduced")

    observations = arrays["phase_observations_scaled"]
    background = arrays["phase_covariance_c0_scaled"]
    templates = arrays["phase_quadratures_scaled"]
    scale = arrays["phase_chart_scale"]
    control = protocol["phase_controls"]
    with np.load("results/research/route-b/v191-step04-confirmation/probe-physical.npz",
                 allow_pickle=False) as physical:
        index = control["center"]
        np.testing.assert_array_equal(observations, physical["obs"][index, 0].T)
        np.testing.assert_array_equal(scale, physical["scale"])
        raw = physical["covariance"][index] - physical["foreground_covariance"][index]
        np.testing.assert_array_equal(background, .5 * (raw + raw.T))

    lower = cholesky(background, lower=True)
    white_templates = solve_triangular(lower, templates, lower=True)
    np.testing.assert_allclose(np.linalg.norm(white_templates.T.reshape(2, -1), axis=1),
                               control["individual_source_whitened_frobenius_norm"],
                               rtol=0, atol=bound)
    white_y = solve_triangular(lower, observations, lower=True)
    gram = white_templates.T @ white_templates
    linear = white_templates.T @ white_y
    require(upper(gram - arrays["phase_gram"]) <= bound
            and upper(linear - arrays["phase_m"]) <= bound,
            "Dense phase Gram or projection changed")
    log_scale = np.log(scale).sum()
    background_logpdf = gaussian_logpdf(lower, observations, log_scale)
    comparisons = []
    for count, report in enumerate(summary["phase_marginalization"]["cases"], start=1):
        suffix = f"_{count}_sources"
        use = slice(None, 2 * count)
        columns = templates[:, use]
        matched = cholesky(background + .5 * columns @ columns.T, lower=True)
        log_matched = gaussian_logpdf(matched, observations, log_scale)

        n = control["direct_nodes_per_axis"]
        grid = 2 * np.pi * np.arange(n) / n
        if count == 1:
            phase = np.stack((np.cos(grid), np.sin(grid)))
        else:
            first, second = np.meshgrid(grid, grid, indexing="ij")
            phase = np.stack((np.cos(first.ravel()), np.sin(first.ravel()),
                              np.cos(second.ravel()), np.sin(second.ravel())))
        white_signals = white_templates[:, use] @ phase
        log_conditionals = -.5 * np.sum(
            (white_y[:, None, :] - white_signals[:, :, None])**2, axis=0,
        )
        log_conditionals -= .5 * len(lower) * np.log(2 * np.pi) + np.log(np.diag(lower)).sum() + log_scale
        direct = logsumexp(log_conditionals, axis=0) - np.log(phase.shape[1])

        tested = arrays["phase_log_ratio_matched" + suffix]
        abs_error = upper(direct - (log_matched + tested))
        limit = gates["phase_ref_max_abs_nat"]
        local_gram = gram[use, use]
        width = control["complex_strip_width"]
        order = control["periodic_nodes_per_axis"]
        strip_norm_square = count * np.cosh(2 * width)
        alias_bound = (2 * count / np.expm1(width * order)
                       * np.exp(np.linalg.norm(linear[use], axis=0) * np.sqrt(strip_norm_square)
                                + .5 * np.linalg.norm(local_gram, ord=2) * strip_norm_square
                                + np.trace(local_gram) / 4))
        registered_bound = arrays["phase_grid_log_error_bound" + suffix]
        np.testing.assert_allclose(registered_bound, alias_bound, rtol=1e-10, atol=0)
        require(upper(background_logpdf - arrays["phase_base_raw" + suffix]) <= limit
                and upper(direct - arrays["phase_direct_raw" + suffix]) <= limit
                and upper(log_matched - arrays["phase_matched_raw" + suffix]) <= limit
                and abs_error <= limit and upper(alias_bound) <= limit,
                f"{count}-source normalized ratio or phase bound mismatch")
        expected_ids = control["source_ids"][:count]
        require(report["source_ids"] == expected_ids
                and report["phase_grid_nodes_per_source"] == order,
                f"{count}-source case registration changed")
        if count == 2:
            require(upper(gram[:2, 2:]) > bound
                    and upper(report["joint_minus_ignore_crossblock_log_ratio_nat"]) > bound,
                    "Overlapping-source counterexample lost its cross contribution")
        comparisons.append({"sources": count, "direct_ratio_max_abs_nat": abs_error,
                            "trapezoid_log_error_bound_max_nat": upper(alias_bound)})

    return {
        "moment_error_max_abs": moment_error,
        "incorrect_correlated_product_masses": rejected_masses.tolist(),
        "cases": comparisons,
    }


def max_column_relative(actual, reference):
    numerator = np.linalg.norm(actual - reference, axis=0)
    return upper(numerator / np.linalg.norm(reference, axis=0))


def verify_shared(root, protocol, protocol_digest):
    summary, arrays = check_archive(root, "shared-solve", protocol_digest, "reference_arrays_sha256")
    shared = protocol["shared_solve"]
    layout = protocol["layout"]
    gates = protocol["gates"]
    require(summary["covariance_sha256"] == protocol["public_covariance_anchor"]["sha256"],
            "Shared actions used a different covariance anchor")
    np.testing.assert_array_equal(arrays["physical_source_ids"], shared["physical_template_source_ids"])
    mini = np.arange(layout["full_dimensions"]).reshape(2, 395, 6)[:, layout["projection_positions"]].ravel()
    np.testing.assert_array_equal(arrays["small_projection_indices"], mini)
    with np.load("results/research/route-b/v193-step0602/waveform-quadratures.npz",
                 allow_pickle=False) as waveforms:
        basis = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]])
        spectra = np.stack((waveforms["a"], waveforms["b"]), axis=1) @ basis.T
        packed = np.concatenate((spectra.real, -spectra.imag), axis=-1)
        np.testing.assert_allclose(arrays["full_templates"],
                                   packed.reshape(16, layout["full_dimensions"]).T,
                                   atol=0, rtol=1e-15)
    np.testing.assert_array_equal(arrays["projected_templates"][:, :16], arrays["full_templates"][mini])
    negatives = summary["shared_solve_counts_by_phase"]["projected"]["negative_controls"]
    require(negatives["expected_rcond"] < gates["normalized_gram_rcond_min"]
            and bool(negatives["near_collinear_group_rejection"])
            and all(negatives[k] for k in ("duplicate_group_rejected", "truncated_factor_rejected",
                                          "reduced_external_core_rejected",
                                          "chart_dimension_mismatch_rejected")),
            "An inadmissible shared factor or template group was accepted")
    with np.load("results/research/route-b/p66-tdcii-lc54/known-answer.npz", allow_pickle=False) as hist:
        np.testing.assert_array_equal(arrays["full_obs"], hist["G_observations"][:8].T)
    with np.load("results/research/route-b/v191-step04-confirmation/probe-physical.npz",
                 allow_pickle=False) as probes:
        np.testing.assert_array_equal(arrays["projected_obs"], (probes["obs"].reshape(8, 60) * probes["scale"]).T)

    result = {}
    for label, dimension, template_count in (("projected", 60, 64), ("full", 4740, 16)):
        details = summary["shared_solve_counts_by_phase"][label]
        spec = f"{label}_"
        num_obs = 8
        require(details["real_dimension"] == dimension and details["template_columns"] == template_count
                and details["observation_columns"] == num_obs
                and details["scalar_projections"] == template_count * num_obs
                and details["factorizations_in_shared_batch"] == 1
                and details["factor_actions_in_shared_batch"] ==
                {"whiten": 1, "whiten_adjoint": 1, "density_from_whitened": 1}
                and details["relative_covariance_truncation_bound"] == 0,
                f"Invalid denominator or repeated factor action for {label}")
        rhs = np.concatenate((arrays[spec + "obs"], arrays[spec + "templates"]), axis=1)
        precision = arrays[spec + "shared_precision"]
        white = arrays[spec + "shared_white"]
        dense_white = arrays[spec + "dense_white"]
        require(rhs.shape == precision.shape == white.shape == dense_white.shape ==
                (dimension, num_obs + template_count), f"Incomplete {label} batch")
        gram_solve = rhs.T @ precision
        gram_white = white.T @ white
        gram_dense = dense_white.T @ dense_white
        shared_scalars = gram_solve[num_obs:, :num_obs] / np.sqrt(np.diag(gram_solve)[num_obs:, None])
        white_scalars = gram_white[num_obs:, :num_obs] / np.sqrt(np.diag(gram_white)[num_obs:, None])
        dense_scalars = gram_dense[num_obs:, :num_obs] / np.sqrt(np.diag(gram_dense)[num_obs:, None])
        near_roundoff = gates["full_shared_balanced_reference_relative"]
        projection_gap = max(upper(shared_scalars - white_scalars), upper(shared_scalars - dense_scalars))
        pair_gap = upper(shared_scalars - arrays[spec + "scalar_scores"])
        balanced_gap = max_column_relative(arrays[spec + "shared_balanced_precision"],
                                           arrays[spec + "dense_balanced_precision"])
        residual = max_column_relative(arrays[spec + "balanced_restored_rhs"], arrays[spec + "balanced_rhs"])
        raw_residual = max_column_relative(arrays[spec + "raw_restored_rhs"], rhs)
        zero_gap = upper(arrays[spec + "zero_correction_density"] - arrays[spec + "standalone_raw_density"])
        jacobian_gap = upper(arrays[spec + "raw_density"] - arrays[spec + "stable_density"]
                             - dimension // 3 * np.log(6.))
        require(max(balanced_gap, residual) <= near_roundoff
                and max(zero_gap, jacobian_gap) <= gates["zero_correction_max_abs_nat"]
                and pair_gap <= gates["small_projection_max_abs"],
                f"Shared algebra or measure failed for {label}")

        group_max_gram = 0.
        group_max_projection = 0.
        for entry in details["joint_groups"]:
            group = np.array(entry["column_indices"])
            key = f"{label}_group_{group[0]}_"
            index = num_obs + group
            lower = arrays[key + "cholesky"]
            white_axes = solve_triangular(lower, white[:, index].T, lower=True)
            np.testing.assert_allclose(white_axes @ white_axes.T, arrays[key + "gram"],
                                       rtol=0, atol=near_roundoff)
            gram = gram_dense[np.ix_(index, index)]
            dense_lower = cholesky(gram, lower=True)
            dense_score = solve_triangular(dense_lower, gram_dense[index, :num_obs], lower=True)
            group_max_projection = max(group_max_projection,
                                       upper(dense_score - arrays[key + "scores"]),
                                       upper(white_axes @ white[:, :num_obs] - arrays[key + "scores"]))
            group_max_gram = max(group_max_gram, upper(white_axes @ white_axes.T - np.eye(len(group))))
        if label == "projected":
            require(max(projection_gap, group_max_projection) <= gates["small_projection_max_abs"]
                    and group_max_gram <= gates["small_whitened_gram_max_abs"],
                    "Small-dimensional projection or unit Gram gate failed")
        else:
            require(group_max_gram <= near_roundoff
                    and np.linalg.norm(shared_scalars - dense_scalars) / np.linalg.norm(dense_scalars)
                    <= near_roundoff, "Full-band template normalization failed")
        result[label] = {"batch_rhs": num_obs + template_count,
                         "scalar_projections": num_obs * template_count,
                         "projection_max_abs": projection_gap,
                         "joint_projection_max_abs": group_max_projection,
                         "white_gram_max_abs": group_max_gram,
                         "balanced_precision_max_relative": balanced_gap,
                         "balanced_residual_max_relative": residual,
                         "raw_residual_max_relative": raw_residual,
                         "zero_max_abs_nat": zero_gap,
                         "xyz_jacobian_max_abs_nat": jacobian_gap,
                         "dense_logpdf_max_abs_nat": upper(arrays[spec + "raw_density"]
                                                          - arrays[spec + "dense_raw_density"])}
    return result


def verify_frozen_model(root, protocol, protocol_digest):
    summary, arrays = check_archive(root, "frozen-b", protocol_digest, "arrays_sha256")
    spec = protocol["archived_model"]
    gates = protocol["gates"]
    y_count = spec["probe_count"]
    n_points = spec["point_count"]
    rank = spec["dictionary_axes_per_seed"]
    seeds = spec["training_seeds"]
    with np.load("results/research/route-b/v191-step04-confirmation/probe-physical.npz", allow_pickle=False) as probes:
        np.testing.assert_array_equal(arrays["observations_scaled"], probes["obs"].reshape(y_count, 60))
        np.testing.assert_array_equal(arrays["scale"], probes["scale"])
        with np.load("results/research/route-b/p66-tdcii-lc54/known-answer.npz", allow_pickle=False) as hist:
            np.testing.assert_array_equal(arrays["theta"], np.concatenate((probes["theta"], hist["theta"])))
    density = arrays["density"]
    require(summary["model_seeds"] == seeds and density.shape == (n_points, y_count, 3)
            and arrays["weights"].shape == (n_points, len(seeds), rank)
            and arrays["projection_errors"].shape == (n_points, rank, y_count)
            and summary["batch_rhs_per_point"] == rank + y_count
            and summary["batch_count"] == summary["factor_count"] == n_points,
            "Frozen-B point, probe or dictionary denominator changed")
    ratios = arrays["ratios_log"]
    require(ratios.shape == (n_points, y_count, len(seeds)) and np.isfinite(ratios).all()
            and np.min(np.exp(ratios)) >= 1 - spec["lambda"] - 1e-15,
            "Frozen positive mixture floor changed")
    eps = gates["archived_model_replay_max_abs_nat"]
    history_error = upper(density - arrays["history"])
    exact_error = upper(density - arrays["independently_replayed"])
    closure = upper(density[..., 1:] - density[..., :1] - ratios)
    projection = upper(arrays["projection_errors"])
    require(max(history_error, exact_error, closure) <= eps
            and projection <= gates["small_projection_max_abs"], "Frozen-B likelihood replay failed")
    order = spec["normalization_quadrature_orders"]
    require(summary["normalization"]["gauss_hermite_orders"] == order
            and arrays["component_normalizers"].shape == (n_points, len(seeds), len(order), 2),
            "Incomplete signed-component normalizer")
    mass = max(upper(arrays["mixture_normalizers"][..., -1] - 1),
               upper(arrays["component_normalizers"][..., -1, :] - 1),
               upper(arrays["enclosed"] + arrays["tail_bound"] - 1),
               upper(arrays["weights"].sum(axis=-1) - 1))
    require(max(mass, upper(arrays["tail_bound"])) <= gates["numerical_integral_max_abs"]
            and np.min(arrays["weights"]) >= 0 and np.min(arrays["tail_bound"]) >= 0,
            "Frozen-B mixture is not normalized")
    variance = 1 - arrays["shifts"]**2
    require(np.min(variance) > 0, "Archived component covariance is invalid")
    nodes, function_weights = roots_hermitenorm(order[-1])
    signs = np.array([-1., 1.])
    mean = arrays["shifts"][..., None, None] * signs[:, None]
    ratio_at_nodes = np.exp(.5 * (nodes**2 - (nodes - mean)**2 / variance[..., None, None]))
    ratio_at_nodes /= np.sqrt(variance[..., None, None])
    sign_norm = ratio_at_nodes @ (function_weights / np.sqrt(2 * np.pi))
    np.testing.assert_allclose(sign_norm, arrays["component_normalizers"][..., -1, :],
                               rtol=0, atol=gates["numerical_integral_max_abs"])
    tail = spec["normalization_tail_cut"]
    sigma = np.sqrt(variance)
    delta = arrays["shifts"]
    tail_bound = ndtr((-tail - delta) / sigma) + ndtr((delta - tail) / sigma)
    require(upper(tail_bound) <= gates["numerical_integral_max_abs"],
            "Frozen-B signed component tail mass exceeds the registered tolerance")

    denominator = 2 * arrays["steps"][None, :, None, None]
    stencil = arrays["near"]
    negative, positive = stencil[..., 0], stencil[..., 1]
    history = arrays["independently_replayed"]
    gradient_difference = upper(((density[positive] - density[negative])
                                 - (history[positive] - history[negative])) / denominator)
    step_squared = (denominator / 2)**2
    curvature = (density[positive] + density[negative] - 2 * density[4]) / step_squared
    curvature_ref = (history[positive] + history[negative] - 2 * history[4]) / step_squared
    curvature_difference = upper((curvature - curvature_ref) / np.maximum(1, abs(curvature_ref)))
    parent = load(Path("configs/research/route-b/v193-step0605/protocol.json"))["error_budget"]
    require(gradient_difference <= parent["direction_max_nat_per_u"]
            and curvature_difference <= parent["scaled_curvature_max"],
            "Synchronized parameter reevaluation failed")
    return {"point_count": n_points, "obs_count": y_count, "training_seeds": seeds,
            "score_max_discrepancy_nat_per_u": gradient_difference,
            "curvature_max_scaled_discrepancy": curvature_difference,
            "projection_max_abs": projection, "historical_density_max_abs_nat": history_error,
            "independent_density_max_abs_nat": exact_error, "ratio_closure_max_abs_nat": closure,
            "normalization_max_abs": mass, "tail_mass_bound_max": upper(arrays["tail_bound"]),
            "minimum_positive_ratio": float(np.min(np.exp(ratios)))}


def verify(root, protocol_path):
    protocol = load(protocol_path)
    protocol_digest = digest(protocol_path)
    parent = load(protocol["parent_decision"])
    require(parent["eligible_for_06_0_6"] and parent["exact_solver_handoff"]
            and not parent["fast_frozen_projection_qualified"],
            "Invalid 06.0.5 handoff")
    mismatches = [path for path, fingerprint in protocol["pinned_sha256"].items()
                  if digest(path) != fingerprint]
    require(not mismatches, f"Pinned input changed: {mismatches}")
    amendment = protocol["input_metadata_correction"]
    refusal = load(root / "frozen-b-registration-refusal.json")
    require(refusal["initial_protocol_sha256"] == amendment["prior_protocol_sha256"]
            and refusal["corrected_protocol_sha256"] == protocol_digest
            and refusal["initial_attempt"]["outcome"] == "refused"
            and refusal["initial_attempt"]["completed_density_points"] == 0
            and refusal["frozen_dictionary_shape"] ==
            [protocol["archived_model"]["dictionary_axes_per_seed"], protocol["layout"]["projected_dimensions"]],
            "Frozen-model identity preflight refusal is missing")
    shared = verify_shared(root, protocol, protocol_digest)
    normalization = verify_normalization(root, protocol, protocol_digest)
    frozen_model = verify_frozen_model(root, protocol, protocol_digest)
    return {
        "stage": protocol["stage"],
        "protocol_sha256": protocol_digest,
        "independent_archive_replay_passed": True,
        "shared_gaussian": shared,
        "normalized_corrections": normalization,
        "frozen_60d_model": frozen_model,
        "eligible_for_06_0_7": True,
        "handoff": "Develop fixed-target delayed acceptance on synthetic controls and the existing exact 60D target. The full 4740D solver is available as a D-only engineering reference.",
        "item_06_0_7_started": False,
        "full_4740D_learned_model_accepted": False,
        "fast_approximate_target_accepted": False,
        "production_90_day_accepted": False,
        "independent_physical_confirmation_opened": False,
        "sampling_or_training_started": False,
        "legacy_sampling": protocol["legacy_sampling"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        for row in (args.root / "SHA256SUMS").read_text().splitlines():
            expected, filename = row.split("  ", maxsplit=1)
            require(digest(args.root / filename) == expected, f"Release file changed: {filename}")
    report = verify(args.root, args.protocol)
    if args.manifest:
        recorded = load(args.root / "decision.json")
        for key, value in report.items():
            if key not in ("shared_gaussian", "normalized_corrections", "frozen_60d_model"):
                require(recorded[key] == value, f"Released decision changed: {key}")
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
