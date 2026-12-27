#!/usr/bin/env python3
"""Recompute v1.9.3 06.2 Gaussian reference and approximation gates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


RELEASE = Path("results/research/route-b/v193-step062")
PROTOCOL = Path("configs/research/route-b/v193-step062/protocol.json")
DENSE_PARENT = Path("configs/research/route-b/v193-step0605/protocol.json")
CLOSURE_PARENT = Path("configs/research/route-b/v193-step061/protocol.json")
LC54 = Path("results/research/route-b/p66-tdcii-lc54")
PHYSICAL_PARENT = Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")
SHARED_PARENT = Path("configs/research/route-b/v193-step0606/protocol.json")
BOUND_PARENT = Path("scripts/research/route-b/verify-tdcii-v193-step0605-budget.py")
METHODS = ("dense", "dense_lu", "radius128", "hann_exact", "matched")
ALGEBRA = ("solve_residual", "white_roundtrip", "white_true_congruence",
           "white_represented_congruence", "white_adjoint", "solve_represented_residual")
NATIVE_REPRESENTED = ("native_white_roundtrip", "native_white_adjoint",
                      "native_white_represented_congruence", "native_solve_represented_residual")
NATIVE_TRUE = ("native_white_true_congruence", "native_solve_residual")
GROUPS = {
    "historical_G64": slice(0, 64),
    "current_GP2": slice(64, 66),
    "current_G": slice(64, 65),
    "current_P": slice(65, 66),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest_array(array, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def finite(arr, shape, label):
    require(arr.shape == shape and np.isfinite(arr).all(), f"Invalid or incomplete {label}")
    return arr


def rms(arr, axis=None):
    return np.sqrt(np.mean(np.square(arr), axis=axis))


def stencils(values, near, steps):
    lo, hi = near.transpose(2, 0, 1)
    offset = steps[None, :, None]
    minus, plus, center = values[lo], values[hi], values[0]
    return (plus - minus) / (2*offset), ((plus - center) + (minus - center)) / offset**2


def pair_error(values, pair_indices):
    a, b = pair_indices.T
    return values[b] - values[a]


def maximum(arr):
    return float(np.max(np.abs(arr)))


def pair_summary(error, is_near):
    return {"rmse_nat": float(rms(error)), "near_max_nat": maximum(error[is_near]),
            "far_max_nat": maximum(error[~is_near])}


def stencil_summary(score, scaled_curve):
    return {
        "score_max_nat_per_u": maximum(score),
        "scaled_curvature_max": maximum(scaled_curve),
        "score_max_by_direction_and_step": np.abs(score).max(axis=-1).tolist(),
        "scaled_curvature_max_by_direction_and_step": np.abs(scaled_curve).max(axis=-1).tolist(),
        "score_rmse_by_direction_and_step": rms(score, axis=-1).tolist(),
        "scaled_curvature_rmse_by_direction_and_step": rms(scaled_curve, axis=-1).tolist(),
        "lc54_finest_score_rmse_by_direction": rms(score[:, -1], axis=-1).tolist(),
        "lc54_finest_scaled_curvature_rmse_by_direction": rms(scaled_curve[:, -1], axis=-1).tolist(),
    }


def comparison(candidate, dense, relative, lu_relative, matched, historical,
               near, steps, pairs, is_near, limits, legacy_limits):
    """Budget signed model and measured oracle disagreements using the same contrasts."""
    err = (candidate[:26] - candidate[0]) - relative
    local_pair = pair_error(err, pairs)
    reference_ed = lu_relative - relative
    reference_reference = historical - historical[0] - relative if historical is not None else np.zeros_like(err)
    pair_oracle = np.abs(pair_error(reference_ed, pairs)) + np.abs(pair_error(reference_reference, pairs))
    combined_pairs = np.abs(local_pair) + pair_oracle
    e0 = float(rms(pair_error(matched - matched[0] - relative, pairs)))
    require(e0 > 0, "Missing positive same-selector matched contrast")
    score, curve = stencils(err, near, steps)
    s_lu, c_lu = stencils(reference_ed, near, steps)
    s_old, c_old = stencils(reference_reference, near, steps)
    d_score, d_curve = stencils(relative, near, steps)
    curve_scale = np.maximum(1., np.abs(d_curve))
    s_oracle, c_oracle = np.abs(s_lu) + np.abs(s_old), np.abs(c_lu) + np.abs(c_old)
    score_budget = np.abs(score) + s_oracle
    curve_budget = (np.abs(curve) + c_oracle) / curve_scale
    pair_budget = pair_summary(combined_pairs, is_near)
    grid_budget = stencil_summary(score_budget, curve_budget)
    measured_grid = stencil_summary(score, curve / curve_scale)
    allowed = min(limits["pair_rmse_nat_cap"], limits["pair_relative_to_E0_cap"]*e0)
    gates = {
        "pair_rmse": pair_budget["rmse_nat"] <= allowed,
        "near_pair_max": pair_budget["near_max_nat"] <= limits["near_max_nat"],
        "far_pair_max": pair_budget["far_max_nat"] <= limits["far_max_nat"],
        "directional_score": grid_budget["score_max_nat_per_u"] <= limits["direction_max_nat_per_u"],
        "scaled_curvature": grid_budget["scaled_curvature_max"] <= limits["scaled_curvature_max"],
    }
    far_ids = pairs[~is_near]
    mask = ~is_near
    pair, observation = np.unravel_index(np.abs(local_pair[mask]).argmax(), local_pair[mask].shape)
    theta_a, theta_b = far_ids[pair]
    return {
        "observation_count": int(dense.shape[1]), "registered_pair_count": len(pairs),
        "registered_pairs_times_observations": int(len(pairs)*dense.shape[1]),
        "same_selector_matched_e0_nat": e0, "pair_rmse_limit_nat": allowed,
        "raw_candidate_error": pair_summary(local_pair, is_near),
        "raw_reference_uncertainty": pair_summary(pair_oracle, is_near),
        "combined_pair_budget": pair_budget,
        "raw_candidate_stencil_error": measured_grid,
        "combined_stencil_budget": grid_budget,
        "lc54_finest_direction_and_curvature_rmse_pass": (
            max(measured_grid["lc54_finest_score_rmse_by_direction"]) <= legacy_limits["approx_direction_rmse_nat_per_u"]
            and max(measured_grid["lc54_finest_scaled_curvature_rmse_by_direction"]) <= legacy_limits["approx_curvature_scaled_rmse"]),
        "worst_far_pair": {
            "nodes": [int(theta_a), int(theta_b)], "observation_within_group": int(observation),
            "signed_error_nat": float(local_pair[mask][pair, observation]),
            "combined_error_nat": float(combined_pairs[mask][pair, observation]),
        },
        "additional_probe_absolute_delta_max_nat": maximum(candidate[26:] - dense[26:])
        if len(candidate) > 26 and np.isfinite(candidate[26:]).all() else None,
        "additional_probe_signed_difference_from_center_max_nat": maximum(
            (candidate[26:] - candidate[0]) - (dense[26:] - dense[0]))
        if len(candidate) > 26 and np.isfinite(candidate[26:]).all() else None,
        "dense_score_max_nat_per_u": maximum(d_score),
        "dense_scaled_curvature_max": maximum(d_curve/curve_scale),
        "gates": gates, "empirical_passed": all(gates.values()),
    }


def archive_registry(raw, known, closure):
    """Authenticate the inherited comparison denominator against LC5.4."""
    near = raw["near"]
    far = raw["far"]
    theta = raw["theta"]
    directions = raw["directions"]
    steps = raw["steps"]
    require(theta.ndim == 2 and len(theta) >= 26, "Historical 26-node panel is incomplete")
    finite(theta, (len(theta), 10), "ten-dimensional parameter panel")
    finite(near, (3, 3, 2), "signed stencil schedule")
    finite(far, (3, 2), "far stencil schedule")
    finite(directions, (3, 10), "directions")
    finite(steps, (3,), "finite difference steps")
    np.testing.assert_array_equal(steps, (1/128, 1/256, 1/512))
    for name in ("near", "far", "directions"):
        np.testing.assert_array_equal(raw[name], known[name])
    np.testing.assert_array_equal(theta[:26], known["theta"])
    np.testing.assert_allclose((theta[near[:,:,1]]-theta[near[:,:,0]])/(2*steps[None,:,None]),
                               np.broadcast_to(directions[:,None,:], (3,3,10)), atol=1e-12, rtol=0)
    require(len({x.tobytes() for x in theta}) == len(theta), "Duplicate registered parameter point")
    require(len(closure["ladders"]) == 6, "06.1 ladder changed")
    pairs = np.array([(a,b) for a in range(26) for b in range(a+1,26)])
    is_near = ~np.isin(pairs, np.r_[far.ravel(), 25]).any(axis=1)
    np.testing.assert_array_equal(raw["pair_indices"], pairs)
    np.testing.assert_array_equal(raw["pair_is_near"], is_near)
    require(int(is_near.sum()) == 171 and len(pairs) == 325, "Near/far pair denominator differs")
    expected = {win["id"]: win["fft_bins"] for group in closure["ladders"] for win in group["windows"]}
    require(len(expected) == 14 and len(expected["f395-0"]) == 395, "Missing 06.1 frequency windows")
    return expected, theta, near, far, directions, steps, pairs, is_near


def decomposition(raw, window, method, dimension, complete):
    """Reform the normalized raw-XYZ density from separately retained terms."""
    prefix = f"{window}__{method}__"
    def array(key, shape):
        value = raw[prefix+key]
        require(value.dtype == np.float64 and value.shape == (len(complete), *shape),
                f"Wrong dtype or shape for {prefix}{key}")
        require(np.isfinite(value[complete]).all() and np.isnan(value[~complete]).all(),
                f"Incomplete or unregistered values for {prefix}{key}")
        return value[complete]

    q = array("quad", (66,))
    require(np.all(q >= 0), f"Negative {window}/{method} quadratic")
    logdet = array("logdet", ())
    logpdf = array("logpdf", (66,))
    jacobian = (dimension/3)*np.log(6.)
    answer = jacobian - .5*(dimension*np.log(2*np.pi) + q + logdet[:, None])
    normalized = maximum(answer - logpdf) if complete.any() else None
    require(normalized is None or normalized <= 1e-8,
            f"{window}/{method} omitted normalization, quadratic, or Jacobian")
    output = {"density_decomposition_abs_max_nat": normalized,
              "raw_XYZ_jacobian_logabsdet": float(jacobian),
              "completed_nodes": int(complete.sum()), "registered_nodes": len(complete)}
    fields = ("factor_and_action_seconds",) if method in {"dense_lu","matched"} else (
        *ALGEBRA, *NATIVE_REPRESENTED, *NATIVE_TRUE, "factor_seconds","action_seconds")
    for label in fields if complete.any() else ():
        values = array(label, ())
        require(np.all(values >= 0), f"Invalid sign in {prefix}{label}")
        output[label+"_max"] = float(values.max())
        if label.endswith("seconds"):
            output[label+"_median"] = float(np.median(values))
    return raw[prefix+"logpdf"], output


def method_parts(raw, name, method, dense, candidate, complete):
    if not complete.any():
        return {}
    quadratic = raw[f"{name}__{method}__quad"][complete]
    dense_quadratic = raw[f"{name}__dense__quad"][:len(candidate)][complete]
    q_difference = quadratic-dense_quadratic
    logdet_difference = (raw[f"{name}__{method}__logdet"]-raw[f"{name}__dense__logdet"][:len(candidate)])[complete]
    ll_difference = (candidate-dense[:len(candidate)])[complete]
    closure = maximum(ll_difference + .5*(q_difference+logdet_difference[:,None]))
    require(closure <= 1e-8, f"Density error does not close from Q and logdet on {name}/{method}")
    return {
        "max_abs_quadratic_difference": maximum(q_difference),
        "max_relative_quadratic_difference": maximum(q_difference/np.maximum(1.,np.abs(dense_quadratic))),
        "max_abs_logdet_difference": maximum(logdet_difference),
        "max_abs_raw_logpdf_difference": maximum(ll_difference),
        "signed_Q_and_logdet_error_closure_max_nat":closure,
    }


def historical_radius_check(known, curvature, observed, relative, near, steps, pairs, is_near, freeze):
    """Reproduce the notorious full-band remote pair before comparing fresh results."""
    original = known["full_radius_128"]
    exact = curvature["full_stable_reference"]
    errors = pair_error(original - exact, pairs)
    hist = np.abs(errors[~is_near])
    a, b = np.unravel_index(hist.argmax(), hist.shape)
    old_nodes = pairs[~is_near][a]
    np.testing.assert_array_equal(old_nodes, freeze["worst_far_pair"])
    require(int(b) == freeze["worst_far_observation_index_zero_based"], "Archived worst observation changed")
    stats = pair_summary(errors, is_near)
    for label, expected in (("rmse_nat", "pair_rmse_nat"), ("near_max_nat", "near_max_nat"),
                            ("far_max_nat", "far_max_nat")):
        np.testing.assert_allclose(stats[label], freeze[expected], atol=2e-10, rtol=0)
    e0 = float(rms(pair_error(known["full_matched"]-exact, pairs)))
    np.testing.assert_allclose(e0, freeze["matched_E0_pair_rmse_nat"], atol=2e-10, rtol=0)
    s, c = stencils(original-exact, near, steps)
    reference_curvature = curvature["full_stable_curvature"]
    scale = np.maximum(1.,np.abs(reference_curvature[:,-1]))
    finest_score, finest_curve = rms(s[:,-1],axis=-1), rms(c[:,-1]/scale,axis=-1)
    np.testing.assert_allclose(finest_score, freeze["score_rmse"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(finest_curve, freeze["curvature_rmse"], atol=1e-6, rtol=0)
    output = {
        "legacy_pair_stats_nat": stats, "legacy_same_selector_matched_E0_nat":e0,
        "legacy_finest_score_rmse_nat_per_u":finest_score.tolist(),
        "legacy_finest_scaled_curvature_rmse":finest_curve.tolist(),
        "legacy_far_max_nat": float(hist[a,b]), "legacy_far_nodes": old_nodes.tolist(),
        "legacy_G_zero_based_index": int(b), "legacy_recomputed_pair_gate_passed": bool(hist[a,b] <= .1),
    }
    if not np.isfinite(observed[:26]).all():
        output.update(rebuilt_pair_gate_passed=False, rebuilt_registered_pairs_complete=False)
        return output
    now = pair_error(observed[:26,:64] - observed[0,:64] - relative[:,:64], pairs)
    new_case = np.abs(now[~is_near])
    i, j = np.unravel_index(new_case.argmax(), new_case.shape)
    output.update({
        "rebuilt_at_legacy_worst_pair_nat": float(new_case[a,b]),
        "rebuilt_far_max_nat": float(new_case[i,j]), "rebuilt_far_nodes": pairs[~is_near][i].tolist(),
        "rebuilt_worst_G_zero_based_index": int(j), "all_legacy_far_pair_differences_nat": maximum(now[~is_near] - errors[~is_near]),
        "rebuilt_pair_gate_passed": bool(new_case[i,j] <= .1), "rebuilt_registered_pairs_complete": True,
    })
    return output


def verify_manifest(root):
    seen = set()
    for row in (root/"SHA256SUMS").read_text().splitlines():
        sha, name = row.split("  ",1)
        path = root/name
        require(path.is_file() and path.resolve().is_relative_to(root.resolve()) and name not in seen,
                f"Unexpected or repeated release path {name}")
        require(digest(path) == sha, f"Released artifact {name} changed")
        seen.add(name)
    names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    require(seen == names, "Incomplete release checksum manifest")


def fingerprints(config, execution, root, protocol, implementation, local=False):
    require(execution["protocol_sha256"] == digest(protocol), "Execution bound to a different freeze")
    hash_keys = ("solver_witness_sha256", "solver_witness_npz_sha256", "archive_sha256")
    fingerprints = {execution[label] for label in hash_keys if label in execution}
    require(fingerprints == {digest(root/"solver-witness.npz")}, "Raw solver witness changed")
    for item in config["inputs"].values():
        if isinstance(item, dict) and "archive" in item:
            require(digest(Path(item["archive"])) == item["sha256"],
                    f"Frozen input identity changed: {item['archive']}")
    fields = ["pinned_repository_sha256", "pinned_sha256"]
    if local:
        fields.append("pinned_local_sha256")
    for field in fields:
        for path, signature in config.get(field, {}).items():
            require(digest(Path(path)) == signature, f"Pinned artifact changed: {path}")
    for label, name in (("runner_sha256","run-tdcii-v193-step062.py"),
                        ("gaussian_helper_sha256","tdcii_v193_step062_gaussian.py")):
        candidate = implementation/name
        require(digest(candidate) == execution[label], f"Solver implementation changed: {candidate}")
    expected_legacy = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
    require(config["legacy_sampling"] == expected_legacy == execution["legacy_sampling"],
            "Frozen pause markers changed")
    for field in ("full_band_production_admitted", "held_out_physical_confirmation_opened"):
        require(config.get(field, False) is False and execution.get(field, False) is False,
                f"Unexpected scope: {field}")
    require(execution["observation_count"] == 66 and execution["registered_pair_node_count"] == 26
            and execution["additional_node_count"] == len(config["panel"]["additional_diagnostics"])
            and execution["methods"] == list(METHODS) and execution["numeric_dtype"] == "float64"
            and execution["normalized_raw_xyz_density"] and execution["operators_built_from_whole_window_covariance"],
            "Execution evidence does not describe the frozen denominator and coordinate chart")
    timings = execution["per_node_timings"]
    n = 26 + execution["additional_node_count"]
    require([row["index"] for row in timings] == list(range(n))
            and all(np.isfinite(row["total_seconds"]) and row["total_seconds"] > 0 for row in timings)
            and np.isfinite(execution["wall_seconds"]) and execution["wall_seconds"] > 0
            and execution["peak_rss_bytes"] > 0, "Missing or reordered execution resource records")
    require(execution["input_freeze_sha256"] == digest(root/"input-freeze.json"),
            "Execution used a different input freeze")
    observed = []
    for name in ("historical_g", "disclosed_gp"):
        entry = config["inputs"][name]
        with np.load(entry["archive"],allow_pickle=False) as source:
            observed.append(source[entry["key"]])
    require(execution["original_observations_sha256"] == digest_array(np.vstack(observed)),
            "Historical and disclosed observations or ordering changed")
    probe_plan = config["action_and_whitening_probes"]
    for metadata, frozen in (("seed","root"), ("role","role"), ("count","count")):
        require(execution["algebra_probe_"+metadata] == probe_plan[frozen], "Algebra probes changed")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([probe_plan["root"],probe_plan["role"]])))
    frequency_major = rng.standard_normal((4740,probe_plan["count"]))
    day_major = frequency_major.reshape(395,2,2,3,-1).transpose(1,0,2,3,4).reshape(4740,-1)
    require(execution["algebra_probes_packed_sha256"] == digest_array(day_major),
            "Registered algebra probe packing differs")


def verify_covariance_bank(config, closure, execution, root, matrices=None):
    bank_path = root/"covariance-bank.json"
    bank = read(bank_path)
    freeze = read(root/"input-freeze.json")
    foreground = config["foreground"]
    require(freeze["passed"] and digest(bank_path) == execution["covariance_bank_sha256"]
            and bank["protocol_sha256"] == execution["protocol_sha256"]
            and bank["input_freeze_sha256"] == execution["input_freeze_sha256"]
            and bank["parent_physical_builder_sha256"] == digest(PHYSICAL_PARENT)
            and bank["legacy_sampling"] == config["legacy_sampling"]
            and bank["held_out_physical_confirmation_opened"] is False,
            "Physical covariance bank is not bound to the frozen physical build")
    require(bank["matrix_dimension"] == 4740
            and bank["source_count"] == freeze["source_count"] == foreground["source_ids_count"]
            and bank["source_ids_sha256"] == freeze["source_ids_sha256"] == foreground["source_ids_sha256"],
            "Covariance builder did not use the frozen source roster")
    parent = read(Path("results/research/route-b/v193-step0604/physical-reference.json"))
    metrics = bank["moment_witness"]
    limit = closure["acceptance"]["covariance_relative_frobenius_max"]
    require(metrics.keys() == parent["source_checks"].keys()
            and all(np.isfinite(v) and 0 <= v <= limit for v in metrics.values()),
            "Missing or failed direct coherent-moment controls")
    panel = config["panel"]
    points = panel["theta"] + [node["theta"] for node in panel["additional_diagnostics"]]
    require(len(bank["nodes"]) == len(points), "Incomplete covariance bank membership")
    for index, (point, node) in enumerate(zip(points,bank["nodes"],strict=True)):
        require(node["index"] == index and node["file"] == f"cov-{index:02d}.npy"
                and node["theta"] == point and len(node["sha256"]) == 64
                and np.isfinite(node["wall_seconds"]) and node["wall_seconds"] >= 0,
                f"Covariance bank node {index} is not the registered parameter point")
        if matrices is not None:
            require(digest(matrices/node["file"]) == node["sha256"], f"Changed matrix at node {index}")
    return {
        "sources":bank["source_count"],"source_ids_sha256":bank["source_ids_sha256"],
        "all_frozen_parameter_nodes":len(points),"archived_moment_checks":metrics,
        "coherent_moment_relative_limit":limit,"local_matrices_verified":matrices is not None,
        "covariance_bank_sha256":digest(bank_path),
    }


def bind_supplement(report, execution):
    for key in ("protocol_sha256","input_freeze_sha256","covariance_bank_sha256"):
        require(report[key] == execution[key], f"Supplement changed frozen {key}")


def fixed_hann_supplement(path, execution, implementation, limit, registered_nodes):
    report = read(path)
    bind_supplement(report,execution)
    require(report["legacy_sampling"] == execution["legacy_sampling"]
            and report["held_out_physical_confirmation_opened"] is False
            and report["relative_algebra_max"] == limit
            and report["original_packed_probe_sha256"] == execution["algebra_probes_packed_sha256"]
            and report["gaussian_helper_sha256"] == execution["gaussian_helper_sha256"]
            and report["verifier_sha256"] == digest(implementation/"verify-tdcii-v193-step062-hann-dense.py"),
            "Supplemental dense Hann algebra provenance differs")
    names = {"five-scattered","f128-267","f395-0"}
    require(set(report["windows"]) == names, "Incomplete supplemental dense Hann selectors")
    groups = ("original_chart_algebra","fixed_hann_native_algebra","fixed_hann_bridge_to_original")
    fields = {"whitening_roundtrip_relative","whitening_adjoint_relative",
              "represented_white_congruence_relative","true_white_congruence_relative",
              "represented_solve_residual_relative","true_solve_residual_relative"}
    output = {}
    for key, window in report["windows"].items():
        exec_window = execution["fft_windows"][key]
        rows = window["per_node"]
        require(window["fft_bins"] == exec_window["fft_bins"]
                and window["dimension"] == exec_window["dimension"]
                and window["hann_fingerprint"] == exec_window["hann_window_fingerprint"]
                and window["node_count"] == registered_nodes == len(rows)
                and [row["node"] for row in rows] == list(range(registered_nodes)), "Incomplete supplemental algebra panel")
        maxima = {}
        for group in groups:
            require(all(set(row[group]) == fields for row in rows), "Missing supplemental algebra actions")
            values = np.asarray([[row[group][field] for field in sorted(fields)] for row in rows])
            finite(values,(registered_nodes,len(fields)),key+" "+group)
            require(np.min(values)>=0, "Negative supplemental residual")
            maxima[group] = dict(zip(sorted(fields),values.max(axis=0).tolist(),strict=True))
        require(window["maximum_algebra_residuals"] == maxima, "Supplemental algebra summary changed")
        passed = max(maxima["fixed_hann_native_algebra"].values()) <= limit
        require(window["fixed_hann_native_passed"] == passed, "Supplemental Hann algebra verdict differs")
        output[key] = {"fixed_hann_true_and_represented_algebra_passed":passed,
                       "max_algebra_by_chart":maxima,
                       "raw_logdet_absolute_max_nat":max(row["raw_logdet_difference_nat"] for row in rows)}
    passed = all(v["fixed_hann_true_and_represented_algebra_passed"] for v in output.values())
    require(report["passed"] == passed, "Supplemental Hann algebra top-level verdict differs")
    return {"passed":passed,"sha256":digest(path),"windows":output}


def structural_supplement(path, execution, implementation, nodes, pairs, near, steps, is_near, scope,
                          raw, limits):
    report = read(path)
    bind_supplement(report,execution)
    witness = path.with_name("radius128-structural-bound.npz")
    require(report["observations_sha256"] == execution["original_observations_sha256"]
            and report["observation_count"] == 66 and report["witness_sha256"] == digest(witness)
            and report["bounds_0605_implementation_sha256"] == digest(BOUND_PARENT)
            and report["script_sha256"] == digest(implementation/"certify-tdcii-v193-step062-radius128.py"),
            "Radius structural supplement provenance differs")
    identity = {key for key, item in scope.items() if item["radius128_selector_mask_is_exact_identity"]}
    require(identity == set(report["exact_mask_identity_windows"])
            and set(scope)-identity == set(report["windows"]), "Radius mask complement differs")
    for key in identity:
        window, registered = report["exact_mask_identity_windows"][key], scope[key]
        require(window["fft_bins"] == registered["fft_bins"] and window["dimension"] == registered["real_dimension"]
                and window["eta_exact_arithmetic"] == 0., "Radius mask does not preserve its claimed support")
    results = {}
    with np.load(witness,allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["theta"],nodes)
        for key, window in report["windows"].items():
            dimension = scope[key]["real_dimension"]
            require(window["fft_bins"] == scope[key]["fft_bins"] and window["dimension"] == dimension
                    and window["masked_scalar_entries"] == scope[key]["radius128_off_radius_unordered_fft_bin_pairs"]*288
                    and window["node_count"] == len(nodes), "Radius structural active chart differs")
            eta = finite(arrays[key+"__eta_frobenius"],(len(nodes),),key+" eta")
            require(np.all(eta>=0) and window["eta_frobenius_float64_max"] == eta.max(), "Invalid structural eta")
            valid = eta < 1
            q = finite(arrays[key+"__candidate_quad_independent"],(len(nodes),66),key+" independent Q")
            require(np.min(q)>=0 and window["bounded_nodes"] == int(valid.sum()), "Invalid structural point budget")
            points = np.full_like(q,np.nan)
            rho = eta[valid,None]
            points[valid] = .5 * (-dimension*np.log1p(-rho) + rho*q[valid]/(1-rho))
            np.testing.assert_allclose(arrays[key+"__point_structural_bound_nat"],points,rtol=1e-13,atol=1e-12)
            field = raw[key+"__radius128__quad"]
            retained = np.isfinite(field)
            item = {"eta_frobenius_max":float(eta.max()),"bounded_nodes":int(valid.sum()),
                    "max_abs_independent_Q_gap":maximum(q[retained]-field[retained]) if retained.any() else None,
                    "max_relative_independent_Q_gap":maximum(
                        (q[retained]-field[retained])/np.maximum(1.,q[retained])) if retained.any() else None}
            if valid.all():
                lows,highs = near.transpose(2,0,1)
                step = steps[None,:,None]
                pair = points[pairs].sum(axis=1)
                score = (points[lows]+points[highs])/(2*step)
                curve = (points[lows]+points[highs]+2*points[0])/step**2
                for label, sample in (("pair_structural_bound_nat",pair),("score_structural_bound",score),
                                      ("curvature_structural_bound",curve)):
                    np.testing.assert_allclose(arrays[key+"__"+label],sample,rtol=1e-13,atol=1e-12)
                dense_relative = raw[key+"__dense__relative_cholesky"]
                _, dense_curve = stencils(dense_relative, near, steps)
                scaled_curve = curve/np.maximum(1.,np.abs(dense_curve))
                by_cohort = {}
                for cohort, lower in GROUPS.items():
                    observed = scope[key]["candidate_error_budgets"]["radius128"][cohort]
                    rows = pair_summary(pair[:,lower],is_near)
                    score_max = maximum(score[:,:,lower])
                    curve_max = maximum(scaled_curve[:,:,lower])
                    allowed = observed.get("pair_rmse_limit_nat")
                    by_cohort[cohort] = {
                        "pair_bounds":rows, "score_bound_nat_per_u":score_max,"scaled_curvature_bound":curve_max,
                        "structural_alone_meets_limits":allowed is not None and rows["rmse_nat"] <= allowed
                        and rows["near_max_nat"]<=limits["near_max_nat"] and rows["far_max_nat"]<=limits["far_max_nat"]
                        and score_max<=limits["direction_max_nat_per_u"] and curve_max<=limits["scaled_curvature_max"],
                    }
                item.update(pair_bounds=pair_summary(pair,is_near),score_bound_nat_per_u=maximum(score),
                            unscaled_curvature_bound_nat_per_u2=maximum(curve),endpoint_bound_max_nat=maximum(points),
                            scaled_curvature_bound=maximum(scaled_curve),by_cohort=by_cohort)
            results[key] = item
    return {"report_sha256":digest(path),"witness_sha256":digest(witness),
            "identity_selector_count":len(identity),"windows":results,"guarantee":"Float64 structural estimates."}


def reference_check(dense, lu, relative, lu_relative, extra_legacy, near, steps, pairs, is_near,
                    limits, legacy_limits):
    lu_delta = lu_relative-relative
    prior_delta = np.zeros_like(lu_delta) if extra_legacy is None else extra_legacy-extra_legacy[0]-relative
    differences = np.abs(pair_error(lu_delta, pairs)) + np.abs(pair_error(prior_delta, pairs))
    score_lu, curve_lu = stencils(lu_delta, near, steps)
    score_old, curve_old = stencils(prior_delta, near, steps)
    _, scale = stencils(relative, near, steps)
    budget = stencil_summary(np.abs(score_lu)+np.abs(score_old),
                             (np.abs(curve_lu)+np.abs(curve_old))/np.maximum(1.,np.abs(scale)))
    pair_max = maximum(differences)
    absolute_max = maximum(lu-dense)
    raw_centered_delta = (dense[:26]-dense[0])-relative
    historical_max = 0. if extra_legacy is None else maximum((dense[0]+relative)-extra_legacy)
    gates = {
        "reference_pair_uncertainty": pair_max <= limits["strict_reference_pair_nat_max"],
        "absolute_input_and_reference_reconstruction": max(absolute_max,maximum(raw_centered_delta))
        <= limits["full_direct_reference_absolute_nat_max"],
        "archived_reference_absolute": historical_max <= limits["full_direct_reference_absolute_nat_max"],
        "centered_lu_absolute": maximum(lu_delta) <= legacy_limits["reference_factorization_nat"],
        "directional_reference_uncertainty": budget["score_max_nat_per_u"] <= limits["direction_max_nat_per_u"],
        "scaled_curvature_reference_uncertainty": budget["scaled_curvature_max"] <= limits["scaled_curvature_max"],
    }
    return {
        "combined_reference_pair_error_nat": pair_summary(differences, is_near),
        "same_matrix_lu_abs_max_nat": absolute_max, "historical_reference_abs_max_nat": historical_max,
        "same_matrix_lu_centered_abs_max_nat": maximum(lu_delta),
        "centered_vs_absolute_direct_max_nat": maximum(raw_centered_delta),
        "raw_same_matrix_lu_lc54_diagnostic_limit_nat": legacy_limits["reference_factorization_nat"],
        "combined_reference_stencil_error": budget, "gates": gates, "passed": all(gates.values()),
    }


def anchor_derivatives(raw, window, relative, near, steps, thresholds):
    prefix = f"{window}__dense__analytic_"
    available = [prefix+name in raw for name in ("score", "curvature")]
    require(all(available) or not any(available), "Incomplete derivative control")
    if not all(available):
        return None
    score = finite(raw[prefix+"score"], (3, 66), "analytic directional derivative")
    curve = finite(raw[prefix+"curvature"], (3, 66), "analytic curvature")
    ds, dc = stencils(relative, near, steps)
    dx = (4*ds[:, -1]-ds[:, -2])/3
    cy = (4*dc[:, -1]-dc[:, -2])/3
    curve_scale = np.maximum(1., np.abs(cy))
    score_deviation = maximum(score-dx)
    curvature_excess = float(np.max(np.abs(curve-cy)-thresholds["curvature_identity_relative"]*np.abs(curve)))
    scaled_convergence = np.abs(dc[:,:-1]-dc[:,-1:])/np.maximum(1.,np.abs(dc[:,-1:]))
    gates = {
        "richardson_score":score_deviation <= thresholds["step_score_nat_per_u"],
        "richardson_curvature":curvature_excess <= thresholds["curvature_identity_absolute_nat_per_u2"],
        "fine_curvature_step":maximum(scaled_convergence[:,1]) <= thresholds["curvature_step_scaled_max"],
    }
    return {
        "analytic_vs_richardson_score_max_nat_per_u": score_deviation,
        "analytic_vs_richardson_curvature_max_nat_per_u2": maximum(curve-cy),
        "analytic_vs_richardson_scaled_curvature_max": maximum((curve-cy)/curve_scale),
        "analytic_vs_richardson_curve_excess_max_nat_per_u2": curvature_excess,
        "finite_difference_score_convergence_nat_per_u": maximum(ds[:,:-1]-ds[:,-1:]),
        "finite_difference_curvature_scaled_convergence": maximum(scaled_convergence),
        "finite_difference_curvature_scaled_convergence_by_direction_and_coarse_step": (
            scaled_convergence.max(axis=-1).tolist()),
        "lc54_refined_formula_checks":gates,"lc54_refined_formulas_passed":all(gates.values()),
    }


def probes_report(groups, methods, dense, probes):
    probe_report = {}
    for node, probe in enumerate(probes, start=26):
        probe_report[probe["id"]] = {
            "theta_node": node, "classification": probe["classification"],
            "method_errors_against_dense": {
                method: {
                    "absolute_density_max_nat": {cohort: maximum(
                        values[node, selection]-dense[node, selection]) for cohort, selection in groups.items()},
                    "center_pair_error_max_nat": {cohort: maximum((values[node, selection]-values[0, selection])
                        -(dense[node, selection]-dense[0, selection])) for cohort, selection in groups.items()},
                }
                for method, values in methods.items() if len(values)>node and np.isfinite(values[[0,node]]).all()
            },
        }
    return probe_report


def verify(protocol, root, local=False, matrices=None, implementation=Path(__file__).parent,
           require_supplements=False):
    config = read(protocol)
    execution = read(root/"execution.json")
    fingerprints(config, execution, root, protocol,implementation,local)
    limits = config["acceptance"]
    dense_parent = read(DENSE_PARENT)
    closure = read(CLOSURE_PARENT)
    for name in ("direction_max_nat_per_u", "scaled_curvature_max", "near_max_nat", "far_max_nat",
                 "strict_reference_pair_nat_max", "pair_rmse_nat_cap", "pair_relative_to_E0_cap",
                 "algebra_relative_max", "full_direct_reference_absolute_nat_max"):
        require(limits[name] == dense_parent["error_budget"][name], f"{name} numerical gate was altered")
    require(config["ladders"] == closure["ladders"] and config["layout"] == closure["layout"],
            "The 06.1 coordinate contract changed")
    bank_checks = verify_covariance_bank(config,closure,execution,root,matrices)
    with (np.load(LC54/"known-answer.npz", allow_pickle=False) as known,
          np.load(LC54/"curvature.npz", allow_pickle=False) as prior,
          np.load(config["inputs"]["dense_reference_0604"]["archive"],allow_pickle=False) as frozen_dense,
          np.load(root/"solver-witness.npz", allow_pickle=False) as raw):
        windows, theta, near, far, directions, steps, pairs, is_near = archive_registry(raw, known, closure)
        panel = config["panel"]
        for key, value in (("theta",theta[:26]),("near",near),("far",far),("steps",steps),
                           ("directions",directions),("pairs",pairs),("pair_is_near",is_near)):
            np.testing.assert_array_equal(panel[key], value)
        probes = panel["additional_diagnostics"]
        require(len(probes) == len(theta)-26 and len(probes) > 0, "Missing supplemental physics probes")
        np.testing.assert_array_equal(theta[26:], [entry["theta"] for entry in probes])
        order = config["observation_order"]
        require(order["historical_g"] == [0,64] and [order["disclosed_g"],order["disclosed_p"]] == [64,65],
                "Observation cohort packing changed")
        threshold = read(Path("configs/research/route-b/tdcii-p66-lc54.json"))["thresholds"]
        require(threshold["zero_absolute_nat"] == read(SHARED_PARENT)["gates"]["zero_correction_max_abs_nat"],
                "Frozen zero-correction limits disagree")
        all_results, recorded_failures = {}, {}
        require(set(execution["fft_windows"]) == set(windows), "Runner selector denominator changed")
        for failure in execution["radius128_failures"]:
            require(failure["method"] == "radius128" and failure["reason"] and failure["window"] in windows
                    and 0 <= failure["node"] < len(theta)
                    and (failure["window"],failure["node"]) not in recorded_failures,
                    "Repeated or unregistered non-SPD node")
            recorded_failures[failure["window"],failure["node"]] = failure["reason"]
        for name, selected in windows.items():
            dimension = len(selected)*12
            executed = execution["fft_windows"][name]
            expected_idx = np.arange(4740).reshape(2,395,6)[:,np.asarray(selected)-87,:].ravel()
            require(executed["fft_bins"] == selected and executed["dimension"] == dimension
                    and executed["packed_indices_sha256"] == digest_array(expected_idx,"<i8")
                    and len(executed["hann_window_fingerprint"]) == 64, "FFT selector mismatch")
            complete_radius = raw[f"{name}__radius128__completed"]
            require(complete_radius.dtype == np.bool_ and complete_radius.shape == (len(theta),),
                    f"Missing {name} rank-radius result mask")
            require({i for i in np.flatnonzero(~complete_radius)} ==
                    {i for window,i in recorded_failures if window == name},
                    f"Radius factorization failures do not match raw mask for {name}")
            density, parts = {}, {}
            for method in METHODS:
                rows = 26 if method=="matched" else len(theta)
                complete = complete_radius if method == "radius128" else np.ones(rows,dtype=bool)
                d, terms = decomposition(raw, name, method, dimension, complete)
                density[method], parts[method] = d, terms
                parts[method].update(method_parts(raw,name,method,density["dense"],d,complete))
            dense, lu = density["dense"], density["dense_lu"]
            relative = finite(raw[f"{name}__dense__relative_cholesky"], (26,66), name+" centered dense")
            lu_relative = finite(raw[f"{name}__dense__relative_lu"], (26,66), name+" centered LU")
            require(not np.any(relative[0]) and not np.any(lu_relative[0]), f"{name} nonzero center contrast")
            zeros = finite(raw[f"{name}__hann_exact__zero_correction_abs_nat"], (len(theta),),
                           name+" zero-correction measurements")
            require(np.min(zeros) >= 0, f"{name} invalid zero-correction residual")
            zero_check = {"recorded_node_count":len(zeros),"observations_per_node":66,
                          "max_abs_nat":maximum(zeros),"limit_nat":threshold["zero_absolute_nat"],
                          "passed":maximum(zeros) <= threshold["zero_absolute_nat"]}
            old_label = {"f395-0": "full", "five-scattered": "marginal"}.get(name)
            stable = prior[old_label+"_stable_reference"] if old_label else None
            references = {}
            candidates = {"radius128": {}, "hann_exact": {}}
            for cohort, select in GROUPS.items():
                historical = stable if cohort == "historical_G64" else None
                references[cohort] = reference_check(dense[:,select], lu[:,select], relative[:,select],
                    lu_relative[:,select], historical, near, steps, pairs, is_near, limits, threshold)
                for method in candidates:
                    if method == "radius128" and not complete_radius[:26].all():
                        missing = (~complete_radius[:26])[pairs].any(axis=1)
                        candidates[method][cohort] = {
                            "empirical_passed": False, "registered_pair_count":len(pairs),
                            "incomplete_registered_pair_count":int(missing.sum()),
                            "reason":"A non-positive-definite represented matrix left registered nodes incomplete.",
                        }
                        continue
                    candidates[method][cohort] = comparison(density[method][:, select], dense[:, select],
                        relative[:,select], lu_relative[:,select],density["matched"][:,select],
                        historical,near,steps,pairs,is_near,limits,threshold)
            algebra_limit = limits["algebra_relative_max"]
            native = {method:{field:parts[method][field+"_max"] <= algebra_limit
                for field in (*NATIVE_REPRESENTED,*NATIVE_TRUE) if field+"_max" in parts[method]}
                for method in ("dense","hann_exact","radius128")}
            dense_reference_pass = (zero_check["passed"]
                                    and all(native["dense"][label] for label in NATIVE_REPRESENTED)
                                    and all(v["passed"] for v in references.values()))
            exact_fit = (all(native["hann_exact"].values())
                         and zero_check["passed"]
                         and parts["hann_exact"]["max_abs_raw_logpdf_difference"]
                         <= limits["full_direct_reference_absolute_nat_max"]
                         and all(v["empirical_passed"] for v in candidates["hann_exact"].values()))
            radius_fit = (complete_radius.all() and all(native["radius128"][label] for label in NATIVE_REPRESENTED)
                          and all(v["empirical_passed"] for v in candidates["radius128"].values()))
            archived_replay = None
            if old_label:
                archived_key = "full" if old_label == "full" else "small"
                accepted = frozen_dense[archived_key+"_stable_reference"]
                rebuilt = dense[0,:64] + relative[:,:64]
                absolute = maximum(rebuilt-accepted)
                pair = maximum(pair_error(rebuilt-accepted,pairs))
                archived_replay = {"max_absolute_nat":absolute,"max_pair_nat":pair,"passed":bool(
                    absolute <= limits["full_direct_reference_absolute_nat_max"]
                    and pair <= limits["strict_reference_pair_nat_max"])}
                dense_reference_pass = dense_reference_pass and archived_replay["passed"]
            formulas = anchor_derivatives(raw,name,relative,near,steps,threshold)
            require(formulas is not None, f"{name} missing analytic covariance derivatives")
            dense_reference_pass = dense_reference_pass and formulas["lc54_refined_formulas_passed"]
            frequency_distance = np.abs(np.subtract.outer(selected,selected))
            removed_pairs = int(np.triu(frequency_distance>128,k=1).sum())
            all_results[name] = {
                "fft_bins": selected, "real_dimension": dimension, "expected_density_rows": len(theta)*66,
                "algebra_diagnostics": parts, "native_decomposition_checks": native,
                "native_algebra_relative_limit": algebra_limit,
                "raw_dense_true_covariance_checks_are_diagnostic": True,
                "dense_lu_and_independent_archived_reference": references,
                "fixed_window_0604_archived_reference_replay":archived_replay,
                "zero_correction_shared_interface":zero_check,
                "candidate_error_budgets": candidates,
                "dense_analytic_score_and_curvature": formulas,
                "boundary_posterior_and_degeneracy_diagnostics": probes_report(GROUPS,density,dense,probes),
                "radius128_factorization_failures":{str(i):reason for (window,i),reason in recorded_failures.items()
                                                    if window == name},
                "radius128_off_radius_unordered_fft_bin_pairs":removed_pairs,
                "radius128_selector_mask_is_exact_identity":removed_pairs == 0,
                "radius128_eligible_as_exact_on_self_contained_selector":removed_pairs == 0 and bool(radius_fit),
                "dense_engineering_reference_passed": bool(dense_reference_pass),
                "hann_exact_finite_panel_passed": bool(exact_fit),
                "radius128_finite_panel_passed": bool(radius_fit),
                "radius128_standalone_admitted": removed_pairs == 0 and bool(radius_fit),
                "radius128_standalone_rejection": (
                    None if removed_pairs == 0 and radius_fit else
                    "Covariance mask changes this selector and requires a separate global certificate."
                    if removed_pairs else "A numerical gate failed on a selector whose covariance mask is exact."),
            }
            if name == "f395-0":
                history = historical_radius_check(known,prior,density["radius128"],relative,near,steps,pairs,is_near,
                                                  config["historical_radius_128"])
                if history["rebuilt_registered_pairs_complete"]:
                    history["rebuilt_matches_legacy_within_strict_reference_pair_budget"] = (
                        history["all_legacy_far_pair_differences_nat"] <= limits["strict_reference_pair_nat_max"])
                    a,b = history["legacy_far_nodes"]
                    observation = history["legacy_G_zero_based_index"]
                    q_gap = raw[f"{name}__radius128__quad"] - raw[f"{name}__dense__quad"]
                    det_gap = raw[f"{name}__radius128__logdet"] - raw[f"{name}__dense__logdet"]
                    delta_q = float(-.5*(q_gap[b,observation]-q_gap[a,observation]))
                    delta_det = float(-.5*(det_gap[b]-det_gap[a]))
                    raw_signed = float((density["radius128"][b,observation]-density["radius128"][a,observation])
                                       -(dense[b,observation]-dense[a,observation]))
                    contrast = float((density["radius128"][b,observation]-density["radius128"][a,observation])
                                     -(relative[b,observation]-relative[a,observation]))
                    require(abs(delta_q+delta_det-raw_signed) <= 1e-8,
                            "Full-band worst-pair quadratic + determinant does not close")
                    history["rebuilt_historical_worst_pair_decomposition"] = {
                        "quadratic_signed_nat":delta_q,"logdet_signed_nat":delta_det,
                        "signed_raw_direct_nat":raw_signed,"signed_centered_reference_nat":contrast,
                        "raw_vs_centered_difference_nat":raw_signed-contrast,
                    }
        hann_path = root/"hann-dense.json"
        radius_path = root/"radius128-structural-bound.json"
        require(not require_supplements or (hann_path.is_file() and radius_path.is_file()),
                "Release misses a structural or fixed-Hann algebra supplement")
        hann_supplement = fixed_hann_supplement(hann_path, execution, implementation,
            limits["algebra_relative_max"],len(theta)) if hann_path.is_file() else None
        radius_supplement = structural_supplement(radius_path,execution,implementation,theta,pairs,near,steps,is_near,
            all_results,raw,limits) if radius_path.is_file() else None
    exact_ref = (all(v["dense_engineering_reference_passed"] for v in all_results.values())
                 and (hann_supplement is None or hann_supplement["passed"]))
    return {
        "stage":"v1.9.3 06.2 independent Gaussian solver review",
        "frozen_protocol_sha256":digest(protocol), "independent_script_sha256":digest(Path(__file__)),
        "solver_witness_sha256":digest(root/"solver-witness.npz"), "execution_sha256":digest(root/"execution.json"),
        "reference_nodes":26, "near_pairs":int(is_near.sum()), "far_pairs":int((~is_near).sum()),
        "all_parameter_pairs":len(pairs), "additional_fixed_probe_nodes":len(probes),
        "frozen_direction_labels":panel["direction_labels"],"frozen_direction_steps":steps.tolist(),
        "all_scoped_densities_per_complete_method":len(theta)*66*len(windows),
        "wall_seconds":execution["wall_seconds"],"peak_rss_bytes":execution["peak_rss_bytes"],
        "observations_historical_G":64, "observations_current_G_P":2,
        "physical_covariance_bank_verification":bank_checks,
        "fixed_hann_dense_algebra_supplement":hann_supplement,
        "radius128_structural_bound_supplement":radius_supplement,
        "source_radius128_historical_and_rebuilt": history, "windows":all_results,
        "eligible_for_06_3_engineering":exact_ref, "passed":exact_ref,
        "all_exact_hann_panels_passed":all(v["hann_exact_finite_panel_passed"] for v in all_results.values()),
        "full_band_radius128_standalone_admitted":False,
        "full_band_production_admitted":False, "legacy_sampling":config["legacy_sampling"],
        "held_out_physical_confirmation_opened":False,
        "scope":"Dense numerical comparison for the frozen two-day equal-arm development observations. Extra boundary/posterior/degeneracy probes are separately classified; no posterior or resource qualification from these checks.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--root", type=Path, default=RELEASE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--require-supplements", action="store_true")
    parser.add_argument("--local-inputs", action="store_true")
    parser.add_argument("--local-matrices", type=Path)
    parser.add_argument("--implementation-dir", type=Path,default=Path(__file__).parent)
    opts = parser.parse_args()
    if opts.manifest:
        verify_manifest(opts.root)
    result = verify(opts.protocol, opts.root, opts.local_inputs, opts.local_matrices, opts.implementation_dir,
                    opts.require_supplements or opts.manifest)
    archived = opts.root/"independent-verification.json"
    if opts.manifest and archived.is_file():
        previous = read(archived)
        old_bank = previous["physical_covariance_bank_verification"]
        new_bank = result["physical_covariance_bank_verification"]
        old_bank["local_matrices_verified"] = new_bank["local_matrices_verified"]
        require(previous == result, "Archived acceptance receipt disagrees with independent recomputation")
    if opts.out is None:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        with opts.out.open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
