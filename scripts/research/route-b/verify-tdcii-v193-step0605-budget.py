#!/usr/bin/env python3
"""Replay the 06.0.5 full-reference and truncation error budgets."""

import argparse
from hashlib import file_digest, sha256
import gzip
import json
from pathlib import Path

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
ROOT = Path("results/research/route-b")
KNOWN = ROOT / "p66-tdcii-lc54/known-answer.npz"
HISTORICAL = ROOT / "p66-tdcii-lc54/curvature.npz"
WINDOW_RECEIPT = ROOT / "v193-step0604/density-conservation.json"

OPERATION_CHECKS = (
    "solve_relative_residual",
    "roundtrip_relative",
    "white_congruence_relative",
    "whitening_adjoint_relative",
)
TRUE_OPERATION_CHECKS = (
    "true_solve_relative_residual",
    "true_white_congruence_relative",
    "solution_vs_dense_relative",
    "inverse_action_agreement_relative",
)
REPARTITION_CHECKS = (
    "absolute", "quadratic", "logdet",
    "exact_absolute", "exact_quadratic", "exact_logdet",
    "eta_bound", "development_gp_absolute",
    *OPERATION_CHECKS, *TRUE_OPERATION_CHECKS,
)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def load_run_receipt(array_path):
    """Load a plain or losslessly archived tree ledger, preserving its byte identity."""
    path = Path(array_path).with_name("tree-run.json")
    packed = path.with_suffix(".json.gz")
    require(path.is_file() != packed.is_file(),f"Expected exactly one tree ledger for {array_path}")
    if path.is_file():
        raw = path.read_bytes()
    else:
        with gzip.open(packed,"rb") as stream:
            raw = stream.read()
    return json.loads(raw), sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def input_fingerprint(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def rms(values):
    return float(np.sqrt(np.mean(values * values)))


def on_grid(values, near, steps):
    lower, upper = near.transpose(2, 0, 1)
    step = steps[None, :, None]
    low, high = values[lower], values[upper]
    center = values[0]
    return (high - low) / (2 * step), ((high - center) + (low - center)) / step**2


def propagated_endpoint_bound(bound, near, steps):
    lower, upper = near.transpose(2, 0, 1)
    step = steps[None, :, None]
    low, high = bound[lower], bound[upper]
    return (high + low) / (2 * step), (high + low + 2 * bound[0]) / step**2


def measure_pairs(errors, close):
    return {
        "rmse_nat": rms(errors),
        "near_max_nat": float(np.max(np.abs(errors[close]))),
        "far_max_nat": float(np.max(np.abs(errors[~close]))),
    }


def measure_grid(score, curvature, curvature_scale):
    scaled = np.abs(curvature) / curvature_scale
    return {
        "score_max_nat_per_u": float(np.max(np.abs(score))),
        "scaled_curvature_max": float(np.max(scaled)),
        "score_max_by_direction_and_step_nat_per_u": np.max(np.abs(score), axis=-1).tolist(),
        "scaled_curvature_max_by_direction_and_step": np.max(scaled, axis=-1).tolist(),
        "score_rmse_nat_per_u": rms(score),
        "scaled_curvature_rmse": rms(scaled),
    }


def budget_gates(pair, grid, limits, e0):
    return {
        "paired_RMSE": pair["rmse_nat"] <= min(limits["pair_rmse_nat_cap"], limits["pair_relative_to_E0_cap"] * e0),
        "near_pair_max": pair["near_max_nat"] <= limits["near_max_nat"],
        "far_pair_max": pair["far_max_nat"] <= limits["far_max_nat"],
        "directional_score": grid["score_max_nat_per_u"] <= limits["direction_max_nat_per_u"],
        "scaled_curvature": grid["scaled_curvature_max"] <= limits["scaled_curvature_max"],
    }


def checks_for_mode(prefix, arrays, phase, setup):
    keys = {name: arrays[f"{prefix}_{name}"] for name in REPARTITION_CHECKS}
    size = setup["size"]
    nobs = setup["nobs"]
    dimension = setup["dimension"]
    scalar = set(keys) - {"absolute", "quadratic", "exact_absolute", "exact_quadratic", "development_gp_absolute"}
    for key, data in keys.items():
        shape = (size,) if key in scalar else (size, nobs)
        if key == "development_gp_absolute":
            shape = (len(setup["development_nodes"]), 2)
        require(data.shape == shape, f"{prefix} has an invalid {key} denominator or shape")
    completed = np.isfinite(keys["absolute"]).all(axis=1)
    require(np.array_equal(completed, np.asarray([row["completed"] for row in phase["runs"]])),
            f"{prefix} completion bookkeeping disagrees")
    require(int(completed.sum()) == phase["completed_num_points"], f"{prefix} inconsistent factorization count")
    for name in REPARTITION_CHECKS:
        if name == "development_gp_absolute":
            continue
        require(np.isfinite(keys[name][completed]).all(), f"{prefix} nonfinite {name} at a completed point")
    bounds = keys["eta_bound"]
    require(np.all(bounds[completed] >= 0), f"{prefix} negative structure envelope")
    require(np.all(keys["quadratic"][completed] >= 0), f"{prefix} negative Gaussian quadratic")
    require(np.all(keys["exact_quadratic"][completed] >= 0), f"{prefix} negative dense Gaussian quadratic")
    normalization = dimension * np.log(2 * np.pi)
    jac = setup["window_logabsdet"] + setup["xyz_logabsdet"]
    for aux in ("", "exact_"):
        expected = jac - .5 * (
            normalization + keys[aux+"quadratic"][completed] + keys[aux+"logdet"][completed, None]
        )
        require(np.allclose(expected, keys[aux+"absolute"][completed], atol=1e-9, rtol=0),
                f"{prefix} Gaussian absolute density decomposition disagrees")
    return keys, completed


def certify_tree_nodes(phase, completed, values, setup):
    """Recompute the tree certificate from its archived singular-value tails."""
    width, leaf_width = setup["coordinate_width"], setup["leaf_width"]
    bands = setup["dimension"] // width
    rank = phase["rank"]

    def layout(start, stop):
        if stop - start <= leaf_width:
            return [(start, stop)]
        mid = (start + stop) // 2
        return layout(start, mid) + layout(mid, stop) + [(start, mid, stop)]

    expected = layout(0, bands)
    for row, success, global_eta in zip(phase["runs"], completed, values, strict=True):
        if not success:
            continue
        collected = row["tree_nodes"]
        actual = [tuple(item["frequency_positions"]) for item in collected]
        require(actual == expected, f"Candidate {row['node']} changed the frozen tree topology")
        certificates = {}
        bytes_used = 0
        for positions, item in zip(expected, collected, strict=True):
            bytes_used += item["storage_bytes"]
            start, stop = positions[0], positions[-1]
            eta = 0.
            if len(positions) == 2:
                require(item["kind"] == "leaf" and item["min_cholesky_pivot"] > 0
                        and item["dimension"] == (stop - start) * width, "Invalid exact leaf")
            else:
                mid = positions[1]
                left, right = certificates[start, mid], certificates[mid, stop]
                left_dim, right_dim = (mid - start) * width, (stop - mid) * width
                available = min(left_dim, right_dim)
                retained = available if rank is None else min(int(rank), available)
                require(item["kind"] == "coupling" and item["cross_shape"] == [left_dim, right_dim]
                        and item["available_rank"] == available and item["retained_rank"] == retained,
                        "Candidate changed the dimension of its split or retained rank")
                singular = np.asarray(item["tail_singular_values"])
                omitted = float(singular[0]) if len(singular) else 0.
                rho = item["rho_retained"]
                require(np.isfinite(singular).all() and np.all(singular >= 0)
                        and np.all(singular[:-1] >= singular[1:])
                        and len(singular) == available - retained and 0 <= omitted <= rho < 1,
                        "Invalid or unarchived tail spectrum")
                require(item["rho_max"] == rho and item["first_discarded"] == omitted
                        and item["local_tail_spectral_upper"] == omitted
                        and np.isclose(item["tail_frobenius"], np.linalg.norm(singular), rtol=1e-13, atol=1e-14),
                        "Candidate changed a structural bound ingredient")
                envelope = np.array([[left, omitted], [omitted, right]])
                eta = float(np.linalg.eigvalsh(envelope)[1]) / (1 - rho)
            require(np.isclose(eta, item["relative_covariance_error_bound"], rtol=1e-12, atol=1e-15),
                    f"Structural error recursion failed at {positions}")
            certificates[start, stop] = eta
        require(np.isclose(global_eta, certificates[0,bands], rtol=1e-12, atol=1e-15)
                and bytes_used == row["storage_bytes"], "Root structure or tree storage receipt mismatch")


def structural_point_bound(eta, q, dimension):
    """Return the exact-arithmetic bound; NaN denotes unbounded/unsupported."""
    valid = (eta >= 0) & (eta < 1) & np.isfinite(eta)
    bounds = np.full_like(q, np.nan)
    rho = eta[valid, None]
    bounds[valid] = .5 * (-dimension * np.log1p(-rho) + rho * q[valid] / (1 - rho))
    return bounds, valid


def analyze_mode(prefix, arrays, phase, setup):
    """Evaluate all original gates without discarding failed nodes or observations."""
    dims = setup["dimension"]
    limits = setup["limits"]
    keys, completed = checks_for_mode(prefix, arrays, phase, setup)
    certify_tree_nodes(phase, completed, keys["eta_bound"], setup)
    pairs = setup["pairs"]
    a, b = pairs.T
    eligible = completed[a] & completed[b]
    main = {
        "complete_points": int(completed.sum()),
        "expected_points": setup["size"],
        "evaluated_parameter_pairs": int(eligible.sum()),
        "expected_parameter_pairs": int(len(a)),
        "evaluated_point_pairs_times_observation_count": int(eligible.sum()) * setup["nobs"],
        "denominator_complete": bool(completed.all()),
    }
    detail = {"completed": completed, "pair_completed":eligible}
    if not completed.all():
        for name in ("factor_s", "storage_bytes"):
            main[f"{name}_successful_max"] = max((row[name] for row in phase["runs"] if row["completed"]), default=None)
        main["failed_nodes"] = [record["node"] for record in phase["runs"] if not record["completed"]]
        main.update(
            empirical_finite_design={"admitted":False}, algebra_passed=False,
            universal_structural={"admitted":False, "scope":"incomplete registered denominator"},
            exact_handoff_valid=False, fixed_rank_target_admitted=False,
        )
        return main, detail

    reference = setup["raw_density"]
    absolute = keys["absolute"]
    independently_dense = keys["exact_absolute"]
    selected_density = absolute
    if prefix == "full":
        center = arrays["full_center_absolute"]
        relative = arrays["full_centered"]
        require(relative.shape == absolute.shape and np.isfinite(relative).all()
                and np.array_equal(relative[0], np.zeros_like(center)), "Missing full-rank centered reference")
        require(np.allclose(center, absolute[0], atol=1e-9, rtol=0), "Full center measure mismatch")
        selected_density = center + relative

    model = selected_density - reference
    exact_eval_discrepancy = independently_dense - reference
    same_matrix_structural = (
        np.zeros_like(absolute) if prefix == "full" else absolute - independently_dense
    )
    direct_error = absolute - independently_dense
    arithmetic = (
        model if prefix == "full" else exact_eval_discrepancy
    )
    decomp_gap = model - same_matrix_structural - arithmetic
    require(np.max(np.abs(decomp_gap)) <= 1e-9, f"{prefix} split model/round-off error inconsistent")
    require(np.max(np.abs(reference - setup["historical_density"])) <= limits["full_direct_reference_absolute_nat_max"],
            "Historical independent reference exceeds the frozen absolute check")

    # A signed difference is evaluated against two solved dense references.
    # Add absolute discrepancies only after forming the same pair or stencil.
    pair_model = model[b] - model[a]
    pair_arithmetic = np.abs(arithmetic[b] - arithmetic[a])
    pair_structured = same_matrix_structural[b] - same_matrix_structural[a]
    reference_pair_bound = setup["reference_pair_bound"]
    pair_budget = np.abs(pair_structured) + pair_arithmetic + reference_pair_bound
    signed_grid = on_grid(model, setup["near"], setup["steps"])
    structural_grid = on_grid(same_matrix_structural, setup["near"], setup["steps"])
    arithmetic_grid = on_grid(arithmetic, setup["near"], setup["steps"])
    score_bound = np.abs(structural_grid[0]) + np.abs(arithmetic_grid[0]) + setup["reference_score_bound"]
    curvature_bound = np.abs(structural_grid[1]) + np.abs(arithmetic_grid[1]) + setup["reference_curvature_bound"]
    measured_pair = measure_pairs(pair_model, setup["close"])
    measured_grid = measure_grid(*signed_grid, setup["curvature_scale"])
    combined_pair = measure_pairs(pair_budget, setup["close"])
    combined_grid = measure_grid(score_bound, curvature_bound, setup["curvature_scale"])
    gates = budget_gates(combined_pair, combined_grid, limits, setup["e0"])

    eta = keys["eta_bound"]
    bound, valid_eta = structural_point_bound(eta, keys["quadratic"], dims)
    universal = {
        "exact_arithmetic_eta_max": float(eta.max()),
        "finite_eta_under_one_points": int(valid_eta.sum()),
        "scope": "each registered covariance, any observation for the analytical eta law; "
                 "tabulated likelihood bounds evaluated on the 64 fixed observations",
        "formula": "eta is the recursive envelope for the relative covariance operator. "
                   "A bounded mode uses half of [-d log(1-eta) + eta*q/(1-eta)]. "
                   "Add both endpoint bounds and independent numerical/reference uncertainty. "
                   "Derivatives propagate absolute stencil coefficients.",
        "bounded_for_all_nodes": bool(valid_eta.all()),
    }
    if valid_eta.all():
        sb, cb = propagated_endpoint_bound(bound, setup["near"], setup["steps"])
        up_pairs = measure_pairs(bound[a] + bound[b] + pair_arithmetic + reference_pair_bound, setup["close"])
        up_grid = measure_grid(
            sb + np.abs(arithmetic_grid[0]) + setup["reference_score_bound"],
            cb + np.abs(arithmetic_grid[1]) + setup["reference_curvature_bound"],
            setup["curvature_scale"],
        )
        up_gates = budget_gates(up_pairs, up_grid, limits, setup["e0"])
        detail.update(
            theoretical_eta_pair_budget=bound[a] + bound[b] + pair_arithmetic + reference_pair_bound,
            theoretical_eta_score_budget=sb + np.abs(arithmetic_grid[0]) + setup["reference_score_bound"],
            theoretical_eta_scaled_curvature_budget=(
                cb + np.abs(arithmetic_grid[1]) + setup["reference_curvature_bound"]
            ) / setup["curvature_scale"],
        )
        universal.update(
            worst_single_endpoint_bound_nat=float(np.max(bound)), pairs_with_total_budget=up_pairs,
            grid_with_total_budget=up_grid, gates=up_gates, admitted=bool(all(up_gates.values())),
        )
    else:
        universal["admitted"] = False

    maxima = {key: float(np.max(keys[key])) for key in (*OPERATION_CHECKS, *TRUE_OPERATION_CHECKS)}
    algebra = all(maxima[key] <= limits["algebra_relative_max"] for key in OPERATION_CHECKS)
    solver_is_exact = prefix == "full" and not np.any(eta)
    strict_ops = algebra and all(maxima[key] <= limits["algebra_relative_max"] for key in TRUE_OPERATION_CHECKS)
    # For an exact representation, reconcile the direct and stable routes
    # before passing the scope to the next stage. Truncations are diagnostic.
    stable_direct = float(np.max(np.abs(selected_density - absolute)))
    dense_gap = float(np.max(np.abs(direct_error)))
    maximum_before_reference = float(np.max(np.abs(selected_density - reference)))
    empirical = all(gates.values())
    exact_target = bool(solver_is_exact and strict_ops and empirical and universal["admitted"]
                        and max(stable_direct, dense_gap, maximum_before_reference)
                        <= limits["full_direct_reference_absolute_nat_max"])
    admitted = bool(not solver_is_exact and algebra and empirical and universal["admitted"])

    q_error = keys["quadratic"] - keys["exact_quadratic"]
    det_error = keys["logdet"] - keys["exact_logdet"]
    component_difference = direct_error + .5 * (q_error + det_error[:, None])
    require(np.max(np.abs(component_difference)) <= 1e-9, f"{prefix} explicit Q/logdet comparison mismatch")
    gp = keys["development_gp_absolute"]
    require(np.isfinite(gp).all(), f"{prefix} has missing G/P controls")
    main.update(
        solve_and_whiten= maxima,
        algebra_passed=algebra,
        exact_covariance_algebra_passed=strict_ops,
        absolute_checks={
            "against_same_matrix_dense_nat_max":dense_gap,
            "selected_against_rebuilt_dense_nat_max":maximum_before_reference,
            "direct_vs_exact_centered_nat_max":stable_direct,
            "vs_historical_absolute_nat_max":float(np.max(np.abs(selected_density - setup["historical_density"]))),
            "quadratic_abs_max":float(np.max(np.abs(q_error))),
            "logdet_abs_max":float(np.max(np.abs(det_error))),
        },
        empirical_finite_design={
            "admitted":empirical, "gates":gates, "pair_model_error":measured_pair,
            "derivative_model_error":measured_grid, "pairs_with_total_budget":combined_pair,
            "derivatives_with_total_budget":combined_grid,
        },
        universal_structural=universal,
        exact_handoff_valid=exact_target,
        fixed_rank_target_admitted=admitted,
    )
    detail.update(
        selected_density_raw_xyz=selected_density,
        model_error=model,
        pair_model_error=pair_model,
        pair_structured_error=pair_structured,
        pair_arithmetic_bound=pair_arithmetic,
        pair_total_budget=pair_budget,
        score_model_error=signed_grid[0],
        curvature_model_error=signed_grid[1],
        score_total_budget=score_bound,
        scaled_curvature_total_budget=curvature_bound / setup["curvature_scale"],
        logdet_same_matrix_error=det_error,
        quadratic_same_matrix_error=q_error,
        theoretical_eta_endpoint_bound=bound,
        theoretical_eta_bounded=valid_eta,
        development_gp_absolute=gp,
    )
    return main, detail


def prepare_references(protocol):
    cfg = load_json(protocol)
    for name, expected in cfg["pinned_sha256"].items():
        require(digest(name) == expected, f"Frozen input changed: {name}")
    parent = load_json(cfg["parent_decision"])
    require(parent["passed"] and parent["eligible_for_06_0_5"]
            and parent["legacy_sampling"] == cfg["legacy_sampling"]
            and not cfg["independent_physical_confirmation_opened"], "Invalid handoff or blind-stream flag")
    fm = cfg["full_matrix"]
    size = len(fm["parameter_nodes"])
    nobs = fm["historical_G_observations"]
    dims = cfg["layout"]["full_real_dimension"]
    with (np.load(KNOWN, allow_pickle=False) as known,
          np.load(cfg["reference_archive"], allow_pickle=False) as raw,
          np.load(HISTORICAL, allow_pickle=False) as historical):
        observations = known["G_observations"]
        theta = known["theta"]
        near = known["near"]
        require(theta.shape == (size, 10) and observations.shape == (nobs, dims), "Wrong archived denominator")
        require(np.array_equal(theta, raw["theta"]) and near.shape == (3, 3, 2), "Direction or parameter mismatch")
        source_ids = np.unique(np.r_[0, near.ravel()])
        require(np.array_equal(source_ids, historical["near_rows"]), "Historical near strata mismatch")
        pairs = raw["pair_indices"]
        expected_pairs = np.array(np.triu_indices(size, 1)).T
        require(np.array_equal(pairs, expected_pairs) and len(pairs) == fm["pairs"],
                "Missing, duplicate or reordered parameter pairs")
        a, b = pairs.T
        close = np.isin(a, source_ids) & np.isin(b, source_ids)
        require(np.count_nonzero(close) == fm["near_pairs"] and np.count_nonzero(~close) == fm["far_pairs"],
                "Pair strata count mismatch")
        steps = np.asarray(fm["steps"])
        test_directions = (theta[near[:, :, 1]] - theta[near[:, :, 0]]) / (2 * steps[None, :, None])
        require(np.allclose(test_directions, known["directions"][:, None, :], atol=1e-12, rtol=0),
                "Changed physical direction spacing")
        reference = raw["full_stable_reference"]
        alt = raw["full_centered_lu"] + raw["full_center_density"]
        reference_frozen = historical["full_stable_reference"]
        require(all(v.shape == (size, nobs) and np.isfinite(v).all() for v in (reference, alt, reference_frozen)),
                "Incomplete reference results")
        require(np.array_equal(reference, raw["full_centered_cholesky"] + raw["full_center_density"]),
                "Main exact reference decomposition mismatch")
        dual_gap = raw["full_centered_cholesky"] - raw["full_centered_lu"]
        require(np.max(np.abs((reference-alt)-dual_gap)) <= 1e-9,
                "Independent density reference has inconsistent centering")
        historical_gap = reference - reference_frozen
        dual_pair = np.abs(dual_gap[b] - dual_gap[a])
        archived_pair = np.abs(historical_gap[b] - historical_gap[a])
        reference_bound = dual_pair + archived_pair
        limit = cfg["error_budget"]["strict_reference_pair_nat_max"]
        require(float(np.max(reference_bound)) <= limit, "Combined exact reference discrepancy exceeds frozen pair limit")
        dual_grid = on_grid(dual_gap, near, steps)
        historical_grid = on_grid(historical_gap, near, steps)
        score_bound = np.abs(dual_grid[0]) + np.abs(historical_grid[0])
        curvature_bound = np.abs(dual_grid[1]) + np.abs(historical_grid[1])
        matched_gap = known["full_matched"] - reference
        e0 = rms(matched_gap[b] - matched_gap[a])
        require(e0 > 0 and np.isfinite(e0), "Missing same-observation matched Gaussian baseline")
        scale = np.maximum(1, np.abs(on_grid(reference, near, steps)[1]))
        observation_fingerprint = input_fingerprint(observations)

    window = load_json(WINDOW_RECEIPT)["modes"]["window_only"]["full"]
    state = {
        "size":size, "nobs":nobs, "dimension":dims, "theta":theta, "near":near, "pairs":pairs,
        "close":close, "steps":steps, "observations_sha256":observation_fingerprint,
        "historical_density":reference_frozen, "raw_density":reference, "e0":e0,
        "reference_pair_bound":reference_bound, "reference_score_bound":score_bound,
        "reference_curvature_bound":curvature_bound, "curvature_scale":scale, "limits":cfg["error_budget"],
        "window_logabsdet":window["transform_logabsdet"], "xyz_logabsdet":window["raw_xyz_jacobian"],
        "window_sha256":window["transform_sha256"], "development_nodes":fm["development_G_P_control_nodes"],
        "coordinate_width":cfg["tree"]["coordinates_per_bin"], "leaf_width":cfg["tree"]["leaf_max_bins"],
    }
    report = {
        "same_matrix_cholesky_lu_pair_nat_max":float(dual_pair.max()),
        "historical_independent_pair_nat_max":float(archived_pair.max()),
        "combined_pair_nat_bound_max":float(reference_bound.max()),
        "same_observation_matched_baseline_E0_rmse_nat":e0,
        "pair_rmse_limit_nat":min(cfg["error_budget"]["pair_rmse_nat_cap"], cfg["error_budget"]["pair_relative_to_E0_cap"] * e0),
        "reference_score_budget_max_nat_per_u":float(score_bound.max()),
        "reference_scaled_curvature_budget_max":float(np.max(curvature_bound / scale)),
    }
    return cfg, state, report


def evaluate(protocol, phase_paths):
    """Read archived run outputs, independently replay gates and retain all signed errors."""
    cfg, check, ref_report = prepare_references(protocol)
    report = {
        "protocol_sha256":digest(protocol),
        "reference":ref_report,
        "shape":{
            "dimension":check["dimension"], "nodes":check["size"], "observations":check["nobs"],
            "parameter_pairs":len(check["pairs"]), "comparisons":len(check["pairs"]) * check["nobs"],
            "near":int(check["close"].sum()), "far":int((~check["close"]).sum()),
            "direction_labels":cfg["full_matrix"]["direction_labels"], "steps":check["steps"].tolist(),
        },
        "same_observation_values_sha256":check["observations_sha256"],
        "fixed_window_sha256":check["window_sha256"],
        "legacy_sampling":cfg["legacy_sampling"],
        "independent_physical_confirmation_opened":False,
        "phases":{},
    }
    evidence = {
        "theta":check["theta"], "near":check["near"], "pairs":check["pairs"], "pair_is_near":check["close"],
        "reference_pair_bound":check["reference_pair_bound"],
        "reference_score_bound":check["reference_score_bound"],
        "reference_scaled_curvature_bound":check["reference_curvature_bound"] / check["curvature_scale"],
    }
    gp = []
    fixed_dense = None
    for rank in (None, *cfg["tree"]["rank_grid"]):
        mode = "full" if rank is None else f"rank{rank}"
        result_path = Path(phase_paths[mode])
        ledger,ledger_hash = load_run_receipt(result_path)
        require(digest(result_path) == ledger["arrays_sha256"] and ledger["protocol_sha256"] == digest(protocol),
                f"{mode} changed run output or registration")
        require(ledger["rank"] == rank and ledger["window_fingerprint"] == check["window_sha256"]
                and ledger["no_jitter"] and ledger["legacy_sampling"] == cfg["legacy_sampling"]
                and not ledger["independent_physical_confirmation_opened"],
                f"{mode} run identity does not match the registered window or rank")
        with np.load(result_path, allow_pickle=False) as arrays:
            for key in ("theta", "near", "pair_indices"):
                require(np.array_equal(arrays[key], check[{"pair_indices": "pairs"}.get(key, key)]),
                        f"{mode} physics grid changed")
            require(str(arrays["observations_sha256"]) == check["observations_sha256"]
                    and np.array_equal(arrays["development_nodes"], check["development_nodes"]),
                    f"{mode} historical or development observation mismatch")
            for jacobian in ("window_logabsdet", "xyz_logabsdet"):
                require(np.allclose(arrays[jacobian], check[jacobian], atol=1e-10, rtol=0),
                        f"{mode} coordinate determinant changed")
            for direction in ("permutation", "inverse_permutation"):
                require(arrays[direction].shape == (check["dimension"],), f"{mode} wrong permutation width")
            layout = cfg["layout"]
            expected_perm = np.arange(check["dimension"]).reshape(layout["days"], -1, 6).transpose(1, 0, 2).ravel()
            require(np.array_equal(arrays["permutation"],expected_perm)
                    and np.array_equal(arrays["inverse_permutation"],np.argsort(expected_perm)),
                    f"{mode} frequency-first permutation mismatch")
            live = np.asarray([row["completed"] for row in ledger["runs"]], dtype=bool)
            dense = {key: arrays[f"{mode}_exact_{key}"] for key in ("absolute","quadratic","logdet")}
            if fixed_dense is None:
                fixed_dense = dense
            else:
                for key, values in dense.items():
                    require(np.allclose(values[live], fixed_dense[key][live], atol=1e-8, rtol=0),
                            f"{mode} changed the same-point same-covariance dense reference: {key}")
            item, detail = analyze_mode(mode, arrays, ledger, check)
            if rank is None:
                require(item["exact_handoff_valid"] == ledger["exact_solver_algebra_passed"] or not item["exact_handoff_valid"],
                        "Missing exact solver algebra receipt")
            report["phases"][mode] = {"arrays_sha256":digest(result_path), "run_receipt_sha256":ledger_hash, **item}
            evidence.update({f"{mode}_{key}":value for key, value in detail.items()})
            if item["denominator_complete"]:
                gp.append((mode, detail["development_gp_absolute"]))

    # This is a same-detached-observation stress probe, not a replacement G/P coverage test.
    gp_ref = next((value for mode, value in gp if mode == "full"), None)
    require(gp_ref is not None, "Missing full reference for the detached G/P stress points")
    report["development_G_P"] = {
        "nodes":check["development_nodes"], "pair_id_order":["G", "P"],
        "mode_densities":{mode:value.tolist() for mode, value in gp},
        "max_abs_error_nat_vs_full":{mode:float(np.max(np.abs(value - gp_ref))) for mode, value in gp},
        "scope":"disclosed 06.0.4 pair, evaluated at three registered candidates",
    }
    report["exact_handoff_valid"] = report["phases"]["full"]["exact_handoff_valid"]
    report["fixed_rank_targets_admitted"] = [
        int(mode[4:]) for mode, item in report["phases"].items() if item["fixed_rank_target_admitted"]
    ]
    return report, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--full", type=Path, required=True, help="Path to the full-rank tree-results.npz")
    for rank in (24, 48, 96):
        parser.add_argument(f"--rank{rank}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    flags = parser.parse_args()
    report, arrays = evaluate(flags.protocol, {key: getattr(flags, key) for key in ("full", "rank24", "rank48", "rank96")})
    with flags.details.open("xb") as f:
        np.savez_compressed(f, **arrays)
    report["details_sha256"] = digest(flags.details)
    with flags.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if not report["exact_handoff_valid"]:
        raise SystemExit("Full-rank engineering handoff failed the frozen numerical controls")
    print("PASS exact 06.0.5 budget; fixed-rank targets admitted:", report["fixed_rank_targets_admitted"])


if __name__ == "__main__":
    main()
