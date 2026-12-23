"""Independently reduce the published formal 02.9 observations and percentile bank."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr, ndtri


def read(path):
    return json.loads(path.read_text())


def arrays(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(actual, expected, label, checks, absolute=2e-11):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    require(actual.shape == expected.shape, f"{label} shape mismatch")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), f"{label} nonfinite")
    error = float(np.max(np.abs(actual - expected)))
    checks[label] = error
    require(error <= absolute, f"{label}: maximum absolute error {error} exceeds {absolute}")


def percentile_upper(trials, alpha):
    ordered = np.sort(trials, axis=0)
    position = (len(ordered) - 1) * (1 - alpha)
    index = int(position)
    return ordered[index] + (position - index) * (ordered[index + 1] - ordered[index])


def symmetric_ratio(x, displacement):
    """Log ratio of an equally weighted symmetric pair to a unit Gaussian."""
    variance = 1.0 - displacement**2
    z = x * displacement / variance
    log_cosh = np.logaddexp(z, -z) - np.log(2.0)
    return -0.5 * (np.log(variance) + displacement**2 * (1.0 + x**2) / variance) + log_cosh


def frozen_mixture_ratio(y, q, anchor, weight, policy, residual_limit):
    hidden = np.tanh(q @ weight["hidden_in"] + weight["hidden_bias"])
    response = weight["residual_bias"] + q @ weight["residual_linear"] + hidden @ weight["hidden_out"]
    features = (anchor["anchor_bias"] + q @ anchor["anchor_linear"] +
                q**2 @ anchor["anchor_square"] + residual_limit * np.tanh(response))
    displacement = np.nextafter(policy["delta_cap"], 0.0) * expit(features[:, 0])**0.25
    log_weights = features[:, 1:] - np.logaddexp.reduce(features[:, 1:], axis=1, keepdims=True)
    projected_y = y[..., policy["axes_indices"]]
    values = symmetric_ratio(projected_y, displacement[:, None, None]) + log_weights[:, None, :]
    correction = np.logaddexp.reduce(values, axis=-1)
    mass = policy["lambda_value"]
    if mass < 1:
        correction = np.logaddexp(np.log1p(-mass), np.log(mass) + correction)
    return correction


def replay_mixture(repo, formal, config, prior, recorded, checks):
    settings = config["mixture"]
    m = arrays(formal / "mixture.npz", "q", "z", "axis", "q_tangent", "pair_q",
               "candidate_pair", "exact_pair", "mixture", "zero", "seeds")
    centers, repeats, dimension = 64, 16, 60
    require(m["q"].shape == (centers, 10) and m["z"].shape == (centers, repeats, dimension),
            "Known-mixture denominators")
    np.testing.assert_array_equal(m["seeds"], config["physical"]["seed_order"])
    prior_directory = repo / config["previous_redo"]
    parent = arrays(prior_directory / "mixture.npz", "axis", "q_tangent")
    verify(m["axis"], parent["axis"], "mixture_reference_axis", checks, 1e-14)
    verify(m["q_tangent"], parent["q_tangent"], "mixture_reference_directions", checks, 1e-14)
    q, y = m["q"], m["z"]
    require(np.all(q >= settings["q_interval"][0]) and np.all(q <= settings["q_interval"][1]),
            "Known-mixture center outside frozen range")
    offsets = np.asarray(settings["offsets"])
    q_grid = q[:, None, None, :] + offsets[None, None, :, None] * m["q_tangent"][None, :3, None, :]
    verify(q_grid, m["pair_q"], "mixture_fixed_observation_grid", checks, 1e-14)

    def known(centers):
        return 0.72 + 0.24 * np.tanh(2.0 * (centers @ m["axis"]))

    truth = symmetric_ratio(y[..., 0, None, None], known(q_grid)[:, None])
    truth -= symmetric_ratio(y[..., 0], known(q)[:, None])[..., None, None]
    verify(truth, m["exact_pair"], "mixture_exact_pair_likelihood", checks, 1e-12)
    weights = prior_directory / "weights"
    anchor = arrays(weights / "mixture-anchor.npz", "anchor_bias", "anchor_linear", "anchor_square")
    policy = prior["post_screen"]["mixture_definition"]
    residual_limit = prior["post_screen"]["residual_logit_limit"]
    predictions = []
    for seed in config["physical"]["seed_order"]:
        state = arrays(weights / f"mixture-B-{seed}.npz", "hidden_in", "hidden_bias", "hidden_out",
                       "residual_bias", "residual_linear")
        center = frozen_mixture_ratio(y, q, anchor, state, policy, residual_limit)
        results = np.empty_like(truth)
        for edge in np.ndindex(q_grid.shape[1:3]):
            results[..., edge[0], edge[1]] = (
                frozen_mixture_ratio(y, q_grid[:, edge[0], edge[1]], anchor, state, policy, residual_limit)
                - center)
        predictions.append(results)
    prediction = np.stack(predictions)
    verify(prediction, m["candidate_pair"], "mixture_frozen_seed_predictions", checks, 2e-12)
    squared = np.square(prediction - truth)
    verify(squared.mean(axis=(-2, -1)).transpose(1, 2, 0), m["mixture"],
           "mixture_squared_pair_residual", checks, 2e-12)
    verify(np.square(truth).mean(axis=(-2, -1)), m["zero"], "mixture_zero_squared_residual", checks, 2e-12)
    rmse = np.sqrt(squared.mean(axis=(1, 2, 3, 4)))
    zero = float(np.sqrt(np.mean(truth**2)))
    gate = config["sample_lock"]
    limit = min(gate["mixture_rmse_max"], zero * gate["mixture_rmse_relative_max"])
    near = np.sqrt(squared[..., np.abs(offsets) < 0.1].mean(axis=(1, 2, 3, 4)))
    far = np.sqrt(squared[..., np.abs(offsets) > 0.1].mean(axis=(1, 2, 3, 4)))
    passed = rmse <= limit
    result = dict(centers=centers, repeats=repeats, point_pairs_per_center_and_repeat=truth.shape[2]*truth.shape[3],
                  rmse_by_seed=rmse.tolist(), zero_rmse=zero, limit=limit,
                  near_rmse_by_seed=near.tolist(), far_rmse_by_seed=far.tolist(),
                  passed_by_seed=passed.tolist(), passed=bool(passed.all()))
    for key in ("rmse_by_seed", "zero_rmse", "limit", "near_rmse_by_seed", "far_rmse_by_seed"):
        verify(result[key], recorded[key], "mixture_receipt_" + key, checks)
    require(result["passed_by_seed"] == recorded["passed_by_seed"] and result["passed"] == recorded["passed"],
            "Archived same-moment gate differs")
    return result


def fourth_losses(physical, diag, scales, checks):
    truth = physical["physical_K"]
    axes = diag["own_directions"]
    strength = diag["candidate_strength"]
    independent = diag["projection_directions"]
    directions = np.concatenate((
        np.broadcast_to(independent, (len(axes), *independent.shape)),
        axes, np.broadcast_to(diag["tail_directions"], (len(axes), *diag["tail_directions"].shape))), axis=1)
    correlations = axes @ directions.transpose(0, 2, 1)
    correlations_fourth = correlations**4
    k4 = -(strength @ correlations_fourth)
    k6 = 8.0 * diag["candidate_displacement"][..., None]**2 * (strength @ correlations**6)
    verify(k4, diag["candidate_k4"], "all_seed_projected_fourth", checks, 2e-12)
    verify(k6, diag["candidate_k6"], "all_seed_projected_sixth", checks, 2e-12)
    n_projection = len(independent)
    n_axes = axes.shape[1]
    projected_truth = diag["physical_k4"][:, :n_projection]
    verify(diag["physical_k4"][:, n_projection:n_projection+n_axes], -physical["physical_b"],
           "source_fourth_on_dictionary", checks, 2e-12)
    squares = axes**2
    kernel = -(squares[:, None].transpose(0, 1, 3, 2) @ (strength[..., None] * squares[:, None]))
    kernel_difference = (kernel - truth[:, None])**2 - truth[:, None]**2
    i, j = np.triu_indices(truth.shape[1], 1)
    diag_delta = np.diagonal(kernel_difference, axis1=-2, axis2=-1).mean(axis=-1)
    mix_delta = kernel_difference[:, :, i, j].mean(axis=-1)
    projection_delta = ((k4[:, :, :n_projection] - projected_truth[:, None])**2
                        - projected_truth[:, None]**2).mean(axis=-1)
    gram4 = correlations_fourth[:, :, n_projection:n_projection+n_axes]
    quadratic = ((strength @ gram4) * strength).sum(axis=-1)
    self_product = np.square(strength).sum(axis=-1)
    cross_truth = (strength * physical["physical_b"][:, None]).sum(axis=-1)
    for key, v in (("gram_quadratic", quadratic), ("gram_diag", self_product),
                   ("gram_cross", quadratic-self_product), ("reference_inner_products", cross_truth)):
        verify(v, diag[key], key, checks, 2e-12)
    result = np.stack((diag_delta, mix_delta, projection_delta, quadratic - 2 * cross_truth), axis=-1) / scales**2
    verify(result, physical["fourth"], "raw_fourth_minus_dense_absolute", checks)
    return result, correlations


def moment_diagnostics(physical, diag, correlations, risk, config, prior, recorded, checks):
    p = diag["physical_tail"]
    d = diag["dense_tail"]
    b = diag["candidate_tail"]
    expected_tail = np.array((ndtri(0.975), ndtri(0.995), 2*ndtr(-3.0)))
    verify(d, np.broadcast_to(expected_tail, d.shape), "dense_folded_tail_analytic", checks, 2e-11)
    require(np.all(p[..., 0] < p[..., 1]) and np.all((p[..., 2] > 0) & (p[..., 2] < 1)),
            "Physical tail quantiles and probabilities")
    cutoff = config["diagnostics"]["fixed_tail_roles"]
    v = correlations[..., -cutoff:].transpose(0, 2, 1)
    amplitude = diag["candidate_displacement"][..., None, None]
    shift = amplitude * v[:, None]
    sigma = np.sqrt(1.0 - shift**2)
    strength = diag["candidate_strength"]
    weight = strength / strength.sum(axis=-1, keepdims=True)
    mass = prior["dictionary"]["lambda_value"]

    def survival_at(x):
        cdf_sum = ndtr((shift - x[..., None])/sigma) + ndtr((-shift - x[..., None])/sigma)
        return (1-mass)*2*ndtr(-x) + mass*(cdf_sum*weight[..., None, :]).sum(axis=-1)

    verify(survival_at(b[..., 0]), np.full(b.shape[:-1], 0.05), "model_q95_survival", checks, 2e-12)
    verify(survival_at(b[..., 1]), np.full(b.shape[:-1], 0.01), "model_q99_survival", checks, 2e-12)
    verify(survival_at(np.full(b.shape[:-1], 3.0)), b[..., 2], "model_folded_survival_at_three", checks, 2e-12)

    n, r = physical["obs"].shape[:2]
    decompose = np.linalg.cholesky(physical["covariance"])
    raw = physical["obs"].reshape(n, 2*r, 60).transpose(0, 2, 1)
    white = np.linalg.solve(decompose, raw).transpose(0, 2, 1) @ physical["basis"]
    projected = (white @ diag["tail_directions"].T).reshape(n, r, 2, cutoff)
    counts = (np.abs(projected) > 3.0).sum(axis=1)
    np.testing.assert_array_equal(counts, diag["empirical_tail_exceedances"])
    numerical_refinement = diag["tail_refinement_abs"].max(axis=(0, 1))
    tails = dict(
        D_MAE_to_P_by_role=np.abs(d - p).mean(axis=0).tolist(),
        B_MAE_to_P_by_seed_and_role=np.abs(b - p[:, None]).mean(axis=0).tolist(),
        largest_numerical_refinement_by_metric=numerical_refinement.tolist(),
        observed_exceedances_by_law_and_role=counts.sum(axis=0).tolist(),
        observed_exceedance_rates_by_law_and_role=(counts.sum(axis=0)/(n*r)).tolist(),
        law_order=["G", "P"], observations_per_law=n*r,
        coordinates=config["diagnostics"]["analytic_tail_coordinates"])
    for key, actual in tails.items():
        if key in ("coordinates", "law_order"):
            require(actual == recorded["folded_tails"][key], f"Folded tail labels {key}")
        else:
            verify(actual, recorded["folded_tails"][key], "folded_tail_" + key, checks)

    k4, k6 = (diag[f"physical_k{q}"] for q in (4, 6))
    k4b, k6b = (diag[f"candidate_k{q}"] for q in (4, 6))
    moments = {}
    num_independent, num_own = config["diagnostics"]["independent_axes"], config["diagnostics"]["own_axes"]
    groups = (
        ("independent_24", slice(0, num_independent)),
        ("own_64", slice(num_independent, num_independent+num_own)),
        ("fixed_tail_8", slice(num_independent+num_own, None)),
    )
    for name, indices in groups:
        moments[name] = {}
        for order, truth, pred in ((4, k4, k4b), (6, k6, k6b)):
            samples = truth[:, indices]
            residual = (pred[:, :, indices] - samples[:, None]).transpose(1, 0, 2).reshape(2, -1)
            baseline = float(np.linalg.norm(samples) / np.sqrt(samples.size))
            learned = np.linalg.norm(residual, axis=1) / np.sqrt(residual.shape[1])
            label = f"kappa{order}"
            moments[name][label] = dict(D_rmse_to_P=baseline, B_rmse_to_P_by_seed=learned.tolist(),
                                        B_over_D=(learned/baseline).tolist())
            reference = recorded["projection_moments"][name][label]
            verify(baseline, reference["D_rmse_to_P"], f"{name}_{label}_D", checks)
            verify(learned, reference["B_rmse_to_P_by_seed"], f"{name}_{label}_B", checks)

    theta = physical["theta"]
    opts = config["diagnostics"]["profile_thresholds"]
    low = theta[:, 0] <= opts["low_acc"]
    shallow = (theta[:, 6] >= opts["high_ast_log_amplitude"]) & (theta[:, 7] <= opts["shallow_ast_slope"])
    profiles = {}
    predicates = (
        ("low_acc_only", low & ~shallow), ("high_shallow_ast_only", ~low & shallow),
        ("overlap", low & shallow), ("all_other_broad_centers", ~low & ~shallow),
    )
    for group, subset in predicates:
        ids = np.argwhere(subset).ravel().tolist()
        profiles[group] = dict(centers=len(ids), center_indices=ids,
                               mean_risk=risk[subset].mean(axis=0).tolist() if ids else None)
        reference = recorded["broad_pressure_profiles"][group]
        require(reference["centers"] == len(ids) and reference["center_indices"] == ids,
                f"Pressure-layer result does not match {group}")
        if ids:
            verify(profiles[group]["mean_risk"], reference["mean_risk"], "pooled_risk_" + group, checks)
        else:
            require(reference["mean_risk"] is None, "Missing subgroup must carry a null estimate")
    bounds = np.asarray(prior["design"]["bounds"])
    support = bounds[:, :1] + np.ptp(bounds, axis=1)[:, None] * config["physical"]["prior_fraction_interval"]
    require(np.all(theta >= support[:, 0]) and np.all(theta <= support[:, 1]), "Formal broad support")
    rounded_edges = dict(acc=support[0].tolist(), alpha_ast=support[7].tolist())
    values = risk[:, 0]
    squared_influence = (values - values.mean())**2
    influential = int(np.argmax(squared_influence))
    omitted = (values.sum() - values) / (n-1)
    influence = dict(
        center_index_zero_based=influential,
        variance_fraction=float(squared_influence[influential] / squared_influence.sum()),
        leave_one_mean_range=[float(omitted.min()), float(omitted.max())])
    original = recorded["pooled_risk_leverage"]
    require(influential == original["most_influential_center"][0], "Center leverage index")
    verify(influence["variance_fraction"], original["largest_variance_fraction"][0], "max_ACC_AST_leverage", checks)
    verify(influence["leave_one_mean_range"], np.asarray(original["leave_one_mean_range"])[:, 0],
           "leave_one_ACC_AST_mean_range", checks)
    role_summary = {
        "D_mean_MAE": np.abs(d-p).mean(axis=(0, 1)).tolist(),
        "B_mean_MAE_by_seed": np.abs(b-p[:, None]).mean(axis=(0, 2)).tolist(),
        "metric_order": tails["coordinates"],
    }
    return dict(projection_moments=moments, folded_tails=tails, folded_tail_role_average=role_summary,
                broad_pressure_profiles=profiles, broad_support_selected_axes=rounded_edges,
                observed_minimum_acc=float(theta[:, 0].min()), observed_minimum_alpha_ast=float(theta[:, 7].min()),
                broad_pressure_thresholds=opts, acc_ast_influence=influence,
                sixth_and_tail_descriptive_only=True, pressure_gates_not_evaluated=not bool((low | shallow).any()))


def descriptive_tail_intervals(diag, bank):
    truth = diag["physical_tail"]
    d = np.abs(diag["dense_tail"] - truth)
    b = np.abs(diag["candidate_tail"] - truth[:, None])
    paired = b - d[:, None]
    models = (d[:, None], b, paired)
    mae_values = np.concatenate([value.mean(axis=2) for value in models], axis=1)
    signed_tail_values = np.concatenate((truth[:, None], np.broadcast_to(diag["dense_tail"], truth.shape)[:, None],
                                         diag["candidate_tail"]), axis=1).mean(axis=2)
    center_values = np.concatenate((mae_values, signed_tail_values), axis=1)
    draws = np.concatenate([center_values[chunk].mean(axis=1) for chunk in np.array_split(bank, len(bank)//64)])
    bands = np.stack((percentile_upper(draws, 0.975), percentile_upper(draws, 0.025)), axis=-1)
    counts = diag["empirical_tail_exceedances"].sum(axis=0)
    opportunities = bank.shape[1] * 32
    return dict(model_order=["D", "B_seed_1", "B_seed_2", "B_seed_1_minus_D", "B_seed_2_minus_D"],
                metric_order=["abs_q95", "abs_q99", "prob_abs_gt_3"],
                mae_center_and_role_means=mae_values.mean(axis=0).tolist(),
                two_sided_95_percentile_bounds=bands[:mae_values.shape[1]].tolist(),
                tail_distribution_model_order=["P_reference", "D", "B_seed_1", "B_seed_2"],
                tail_statistics_center_and_role_means=signed_tail_values.mean(axis=0).tolist(),
                tail_statistics_two_sided_95_percentile_bounds=bands[mae_values.shape[1]:].tolist(),
                bootstrap_centers_equal_weight=True,
                interval_policy="Descriptive pointwise intervals using the original common index bank",
                exceedance_counts=counts.tolist(), exceedance_opportunities_per_law_and_role=opportunities,
                nonexceedance_counts=(opportunities-counts).tolist(), observed_laws=["G", "P"])


def replay(repo, formal, config):
    """Derive all four frozen gates and diagnostics from published arrays, with no new cohorts."""
    repo, formal = Path(repo), Path(formal)
    formal = formal if formal.is_absolute() else repo / formal
    config = config if isinstance(config, dict) else read(Path(config))
    lock, rule = config["sample_lock"], config["statistics"]
    n, r = lock["physical_centers"], lock["physical_pairs_per_center"]
    draws = lock["bootstrap_resamples"]
    require((n, r, draws, lock["physical_dimension"], lock["mixture_centers"], lock["mixture_repeats"])
            == (512, 32, 16000, 60, 64, 16), "Signed sample denominators")
    require(lock["risk_interval"] == "percentile" and rule["methods"] == ["percentile"]
            and rule["bootstrap_chunk_size"] == 256
            and rule["fourth_original_alpha"] == lock["original_fourth_endpoint_alpha"] == 0.05/4
            and rule["fourth_expanded_alpha"] == lock["expanded_fourth_endpoint_alpha"] == 0.05/8
            and rule["risk_alpha"] == lock["physical_risk_endpoint_alpha"] == 0.05/24
            and rule["strict_both_complete_tensor"] and lock["require_strict_complete_tensor_upper_both_seeds"],
            "Frozen quantile or multiplicity policy")
    for formal_key, lock_key in (
        ("fourth_allowance", "fourth_numerical_allowance"),
        ("risk_allowance", "physical_risk_numerical_allowance"),
        ("risk_margins", "physical_risk_margins"),
    ):
        require(rule[formal_key] == lock[lock_key], f"Signed {formal_key} differs")
    require(config["streams"] == lock["formal_streams"], "Resample namespace differs")
    recorded = read(formal / "screening.json")
    checks = {}
    p = arrays(formal / "physical.npz", "physical", "obs", "teacher", "base_score", "candidate_score",
               "base_loglike", "candidate_loglike", "theta", "physical_K", "physical_b", "fourth",
               "seeds", "covariance", "basis", "projection_directions")
    require(p["obs"].shape == (n, r, 2, 60) and p["physical"].shape == (n, r, 2, 3)
            and p["theta"].shape == (n, 10) and p["fourth"].shape == (n, 2, 4)
            and np.isfinite(p["obs"]).all(), "Every registered physical center and observation")
    np.testing.assert_array_equal(p["seeds"], config["physical"]["seed_order"])
    h = arrays(formal / "moment-tail-diagnostics.npz", "theta", "projection_directions", "own_directions",
               "tail_directions", "physical_k4", "physical_k6", "candidate_k4", "candidate_k6",
               "candidate_strength", "candidate_displacement", "gram_quadratic", "gram_diag", "gram_cross",
               "reference_inner_products", "physical_tail", "dense_tail", "candidate_tail",
               "tail_refinement_abs", "empirical_tail_exceedances")
    np.testing.assert_array_equal(p["theta"], h["theta"])
    np.testing.assert_array_equal(p["projection_directions"], h["projection_directions"])
    prior = read(repo / config["previous_config"])
    scale_doc = read(repo / config["previous_redo"] / "fit-scales.json")["screening"]
    scales = np.array([scale_doc[k] for k in ("diag", "mixed", "projection", "tensor")])
    require(np.isfinite(scales).all() and np.all(scales > 0.), "Frozen positive development RMS")
    fourth, correlations = fourth_losses(p, h, scales, checks)
    truth_score = p["teacher"][:, :, 1, None]
    learned_score, dense_score = p["candidate_score"][:, :, 1], p["base_score"][:, :, 1, None]
    score_excess = np.square(learned_score-truth_score) - np.square(dense_score-truth_score)
    nll_excess = (p["base_loglike"][..., None] - p["candidate_loglike"]) / lock["physical_dimension"]
    risk = np.stack((score_excess, nll_excess[:, :, 1], nll_excess[:, :, 0]), axis=-1)
    verify(risk, p["physical"], "raw_physical_risk_from_scores_and_loglikelihoods", checks)
    by_seed = risk.mean(axis=1)
    pooled = by_seed.mean(axis=1)
    input_frame = np.hstack((fourth.reshape(n, -1), pooled, by_seed.reshape(n, -1)))

    canonical = arrays(formal / "screening-statistics.npz", "bootstrap_indices", "bootstrap_means",
                       "center_fourth", "center_risk_pooled", "center_risk_by_seed",
                       "fourth_original_upper", "fourth_expanded_upper", "risk_upper_pooled", "risk_upper_by_seed")
    verify(fourth, canonical["center_fourth"], "all_screened_center_fourth", checks)
    verify(by_seed, canonical["center_risk_by_seed"], "all_screened_center_risk_by_seed", checks)
    verify(pooled, canonical["center_risk_pooled"], "all_screened_center_risk_pooled", checks)
    bank = canonical["bootstrap_indices"]
    require(bank.shape == (draws, n) and bank.dtype == np.dtype("<u2"), "Complete uint16 bootstrap index bank")
    rng = np.random.Generator(np.random.PCG64(config["streams"]["inference"]))
    # These are the already archived draws, regenerated only to attest their identity.
    expected = rng.integers(n, size=(draws, n), dtype=np.uint16)
    np.testing.assert_array_equal(bank, expected)
    digest = sha256(bank.tobytes()).hexdigest()
    require(digest == recorded["bootstrap_index_sha256"], "Registered resampling bytes differ")
    means = np.vstack([input_frame[part].mean(axis=1) for part in np.array_split(bank, draws//64)])
    verify(means, canonical["bootstrap_means"], "all_bootstrap_means", checks)

    original_cols = [0, 1, 4, 5]
    fourth_pad = np.asarray(lock["fourth_numerical_allowance"])
    original = percentile_upper(means[:, original_cols], lock["original_fourth_endpoint_alpha"]).reshape(2, 2) + fourth_pad[:2]
    expanded = percentile_upper(means[:, :8], lock["expanded_fourth_endpoint_alpha"]).reshape(2, 4) + fourth_pad
    risk_bounds = percentile_upper(means[:, 8:], lock["physical_risk_endpoint_alpha"]).reshape(3, 3) + lock["physical_risk_numerical_allowance"]
    bounds = dict(fourth_original_upper=original, fourth_expanded_upper=expanded,
                  risk_upper_pooled=risk_bounds[0], risk_upper_by_seed=risk_bounds[1:])
    for key, value in bounds.items():
        verify(value, recorded[key], "receipt_" + key, checks)
        verify(value, canonical[key], "reduced_array_" + key, checks)
    verify(pooled.mean(axis=0), recorded["risk_mean_pooled"], "risk_mean_pooled", checks)
    verify(by_seed.mean(axis=0), recorded["risk_mean_by_seed"], "risk_mean_by_seed", checks)
    verify(fourth.mean(axis=0), recorded["fourth_expanded_means"], "fourth_expanded_means", checks)
    verify(fourth.mean(axis=0)[:, :2], recorded["fourth_original_means"], "fourth_original_means", checks)

    historic = read(repo / "results/research/route-b/v19-step02/development.json")["error_scales"]
    upper_on_original_scale = (original - fourth_pad[:2]) * (scales[:2]/historic)**2 + fourth_pad[:2]
    require(np.all(upper_on_original_scale <= 0) == np.all(original <= 0), "Historical normalization reverses original gate")
    worse = (fourth[..., 3] > 0).sum(axis=0)
    positive = [np.flatnonzero(t > 0).tolist() for t in fourth[..., 3].T]
    np.testing.assert_array_equal(worse, recorded["complete_tensor_positive_center_counts"])
    mixture = replay_mixture(repo, formal, config, prior, recorded["mixture"], checks)
    diagnostics = moment_diagnostics(p, h, correlations, pooled, config, prior,
                                     read(formal / "risk-and-tail-diagnostics.json"), checks)
    diagnostics["descriptive_tail_intervals"] = descriptive_tail_intervals(h, bank)
    independent = config["diagnostics"]["independent_axes"]
    truth = h["physical_k6"][:, :independent]
    error = h["candidate_k6"][:, :, :independent] - truth[:, None]
    center_mse = np.column_stack(((truth**2).mean(axis=1), (error**2).mean(axis=2)))
    sampled_mse = np.vstack([center_mse[part].mean(axis=1) for part in np.array_split(bank, draws//64)])
    diagnostics["independent_kappa6_center_intervals"] = dict(
        model_order=["D", "B_seed_1", "B_seed_2"],
        descriptive_95_percentile_bounds=np.sqrt(
            np.stack((percentile_upper(sampled_mse, .975), percentile_upper(sampled_mse, .025)), axis=-1)).tolist())
    gates = dict(fourth_original=bool(np.all(original <= 0)), fourth_expanded=bool(np.all(expanded <= 0) and np.all(expanded[:, -1] < 0)),
                 physical_risk=bool(np.all(risk_bounds[0] <= lock["physical_risk_margins"])),
                 mixture_two_seeds=mixture["passed"])
    require(gates == recorded["gates"] and all(gates.values()) == recorded["passed_statistical_screen"],
            "Independently recomputed gate differs from published decision")
    return dict(
        seeds=p["seeds"].tolist(), gates=gates, passed_statistical_screen=all(gates.values()),
        **{key: value.tolist() for key, value in bounds.items()},
        complete_tensor_positive_center_counts=worse.tolist(), complete_tensor_positive_center_indices=positive,
        risk_margins=lock["physical_risk_margins"], risk_mean_pooled=pooled.mean(axis=0).tolist(),
        mixture=mixture, diagnostics=diagnostics, archive_differences=checks,
        bootstrap=dict(resamples=draws, centers_per_resample=n, indices_verified=int(bank.size),
                       bootstrap_index_sha256=digest, quantile="ordinary linear percentile"),
        fourth_scales=dict(formal_development_rms=scales.tolist(), historical_diagonal_and_mixed=historic,
                           historical_original_fourth_upper=upper_on_original_scale.tolist(),
                           historical_replay_is_diagnostic=True),
    )
