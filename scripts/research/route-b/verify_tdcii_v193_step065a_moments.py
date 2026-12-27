"""Replay stratified v1.9.3 item 06.5a tensor evidence from the raw receipts."""

import argparse
from itertools import product
from scipy.special import expit
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from replay_065_witnesses import replay_observation
from tdcii_065_moment_audit import audit, require
from tdcii_065_power_design import propose, quantile_tail_precision


PROTOCOL = Path("configs/research/route-b/v193-step065a/protocol.json")
OLD = Path("configs/research/route-b/v193-step064/protocol.json")
FRAMES = Path("results/research/route-b/v193-step064/frames.npz")


def close(actual, expected, label, tolerance=2e-10):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), f"Invalid {label}")
    absolute = float(np.max(np.abs(a - b)))
    reference = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    require(absolute <= tolerance * reference, f"{label} mismatch: {absolute:g} / {reference:g}")


def probes_for_frozen_windows(config):
    layout = config["layout"]
    low, high = layout["full_fft_bin_inclusive"]
    d = layout["full_real_dimension"]
    opts = config["physical_runner"]
    generate = np.random.Generator(np.random.PCG64(np.random.SeedSequence([opts["tail_projection_root"], opts["root_roles"]["diagnostic_projection"]])))
    independent = generate.standard_normal((opts["tail_projection_count"], d))
    projections = {}
    for window in config["windows"]:
        active = np.arange(d).reshape(2, high - low + 1, 6)[:, np.asarray(window["fft_bins"])-low].ravel()
        p = independent[:, active]
        projections[window["id"]] = p / np.linalg.norm(p, axis=1)[:, None]
    return projections


def verify_registered_centers(config, registry, old_config):
    """Bind every physical layer, distance, and identifier to the pre-open registry."""
    frozen = config["design"]["development_a"]
    n = frozen["centers_per_layer"]
    layers = config["center_layers"]
    fitted = np.asarray([row["theta"] for row in old_config["centers"] if row["role"] == "fit"])
    width = np.diff(np.asarray(config["prior_bounds"]), axis=1).ravel()
    accepted = registry["centers"]
    require(registry["registered_centers"] == len(accepted) == n * len(layers)
            and registry["draws_per_center"] == frozen["draws_per_center"],
            "Development registry denominator changed")
    seen = set()
    for ix, row in enumerate(accepted):
        name = layers[ix // n]["id"]
        theta = np.asarray(row["theta"])
        box_match = [
            np.all(theta >= np.asarray(layer["bounds"])[:, 0]) and
            np.all(theta <= np.asarray(layer["bounds"])[:, 1])
            for layer in layers
        ]
        require(row["ordinal"] == ix and row["id"] == f"a-{ix:03d}" and row["layer"] == name
                and any(box_match) and box_match.index(True) == ix // n, "Unexpected ID or nondisjoint layer")
        signature = sha256(np.asarray(theta, dtype="<f8").tobytes()).hexdigest()
        require(signature == row["theta_sha256"] and signature not in seen, "Duplicate or changed parameter center")
        seen.add(signature)
        nearest = np.min(np.linalg.norm((fitted - theta) / width, axis=1))
        close(nearest, row["nearest_fit_distance"], "nearest training distance")
    return {row["id"]: row for row in accepted}


def rank_frame(axes, probes):
    directions = np.asarray(axes, dtype=float).reshape(-1, axes.shape[-1])
    close(np.linalg.norm(directions, axis=1), np.ones(len(directions)), "axis normalization")
    gram = directions @ directions.T
    feature_gram = (directions**2) @ (directions**2).T
    return {
        "gram4": gram**4,
        "cross_pairs": feature_gram**2,
        "native_sq_slices": directions**4,
        "projection4": (np.asarray(probes) @ directions.T)**4,
    }


def checked_checkpoints(config, windows, weights, directory):
    manifests = {}
    for window in windows:
        wid = window["id"]
        states = {}
        for seed in config["seeds"]:
            for arm in config["method_arms"]:
                model = weights["windows"][wid]["runs"][str(seed)]["arms"][arm]
                path = directory / model["model_file"]
                claimed = model["model_sha256"]
                require(config["pinned_sha256"][str(path)] == claimed == sha256(path.read_bytes()).hexdigest(),
                        "Checkpoint does not match frozen weight")
                with np.load(path, allow_pickle=False) as checkpoint:
                    states[f"{arm}-{seed}"] = {f: checkpoint[f] for f in (
                        "bounds", "hidden_in", "hidden_bias", "hidden_out", "output_bias", "delta_cap", "lam"
                    )}
        manifests[wid] = states
    return manifests


def expected_model_mass(state, theta, count):
    bounds = state["bounds"]
    u = 2.*(theta-bounds[:,0])/(bounds[:,1]-bounds[:,0])-1.
    hidden = np.tanh(u @ state["hidden_in"]+state["hidden_bias"])
    logits = hidden @ state["hidden_out"]+state["output_bias"]
    p = np.exp(logits[:2]-logits[:2].max())
    p /= p.sum()
    delta = np.nextafter(float(state["delta_cap"]),0.) * expit(logits[2:])**.25
    require(len(delta)==count,"Checkpoint rank or dimension differs")
    mass = 2.*float(state["lam"])*np.repeat(p,count//2)*delta**4
    return mass, delta


def tensor_actual(tensor, theta, window, cases, frame, frozen, roster_size, checkpoints):
    p = tensor["physical"]
    d = window["dimension"]
    count = tensor["projection_count"]
    require(tensor["dimension"] == d and count >= 24 and count == len(frame["projection4"]),
            "Wrong tensor dimensions or projection count")
    require(p["source_count"] == roster_size, "Full-source physical roster mismatch")
    require(0 <= p["active_source_count"] <= p["source_count"], "Impossible active source count")
    require(0 <= p["retained_atom_count"] <= p["phase_atom_count"] <= 4*p["active_source_count"],
            "Impossible source phase atom counts")
    require(0 <= p["omitted_atom_mass_upper"] and p["retained_atom_mass"] <=
            p["total_atom_mass"] + p["rounding_slack"], "Invalid omitted atom envelope")
    numerical = frozen["tensor_truncation_relative_float64_guard"]
    diagnostics = ("mass_phase_closure_relative_error", "direction_phase_closure_relative_error")
    precision_gap = p["retained_precision_vs_white_relative_error"]
    require(np.isfinite(precision_gap) and precision_gap >= 0., "Invalid retained precision verification")
    require(all(0 <= p[label] <= numerical for label in diagnostics), "Numerical tensor closure outside budget")
    if p["coordinate_phase_closure_relative_error"] is not None:
        require(0 <= p["coordinate_phase_closure_relative_error"] <= numerical, "Coordinate-phase closure failed")
    exact = p["exact_coordinate_slices"]
    references = np.asarray(p["projection_k4"])
    axis_truth = np.asarray(p["axis_k4"])
    require(axis_truth.shape == (len(frame["gram4"]),) and np.all(axis_truth <= 0)
            and np.all(references <= 0), "Physical source roster does not reproduce signed fourth cumulants")
    physical_norms = np.asarray([p["diagonal_norm"], p["mixed_norm"], [np.linalg.norm(references)]*2, p["full_norm"]])
    require(physical_norms.shape == (4,2) and np.isfinite(physical_norms).all()
            and np.all(physical_norms[:, 0]>=0) and np.all(physical_norms[:, 0] <= physical_norms[:, 1]),
            "Physical target norm brackets invalid")
    candidates = {}
    arm_detail = {}
    for name in cases:
        model = tensor["candidates"][name]
        w = np.asarray(model["axis_k4_magnitudes"])
        require(w.shape == axis_truth.shape and np.all(w >= 0) and np.isfinite(w).all(), "Invalid candidate masses")
        expected, delta = expected_model_mass(checkpoints[name], np.asarray(theta), len(w))
        close(w, expected, f"{name} independent frozen conditional amplitude and weight")
        project = -(frame["projection4"] @ w)
        close(model["projection_k4"], project, f"{name} independently derived projections")
        close(float(w.sum()), model["model_atom_mass"], f"{name} atom mass")
        exact_full_inner = float(-w @ axis_truth)
        exact_direction_inner = float(project @ references)
        diag_coordinate = w @ frame["native_sq_slices"]
        norm_diag = float(diag_coordinate @ diag_coordinate)
        norm_pair = float(w @ frame["cross_pairs"] @ w)
        norm_mix = max(0., .5*(norm_pair-norm_diag))
        q = {
            "diagonal": norm_diag,
            "mixed": norm_mix,
            "direction": float(project @ project),
            "full": float(w @ frame["gram4"] @ w),
        }
        slices = []
        rounding = []
        for family, value in q.items():
            child = model[family]
            cross = np.asarray(child["physical_contraction"])
            require(cross.shape == (2,) and np.isfinite(cross).all() and 0 <= cross[0] <= cross[1],
                    f"Invalid {name} {family} physical inner product")
            cancel = numerical * norm_pair if family == "mixed" else 0.
            if family == "mixed" and norm_mix < 1e-9 * max(norm_diag, norm_pair):
                require(abs(value-child["model_norm_squared"]) <= cancel,
                        f"{name} exact diagonal/mixed decomposition failed")
            else:
                close(value, child["model_norm_squared"], f"{name} {family} independently derived norm")
            if family == "full":
                close([exact_full_inner]*2, cross, f"{name} whole roster inner product")
            elif family == "direction":
                close([exact_direction_inner]*2, cross, f"{name} projection inner product")
            expected = value - 2.0 * cross[::-1]
            error = max(cancel, numerical * max(value, 2.*cross[1]))
            require(np.max(np.abs(np.asarray(child["raw_squared_error_delta"]) - expected)) <= error,
                    f"{name} {family} squared-error subtraction inconsistent")
            if family in ("diagonal", "mixed"):
                require(not exact or cross[0] == cross[1], f"Exact {family} contains unknown contraction")
                slices.append(expected)
            rounding.append(error)
        native = np.asarray(slices)
        candidates[name] = {
            "coordinate_delta_lower": native[:, 0].tolist(),
            "coordinate_delta_upper": native[:, 1].tolist(),
            "coordinate_delta_estimate": native.mean(axis=1).tolist(),
            "directional_k4": project.tolist(),
            "full_model_squared_norm": q["full"],
            "full_model_physical_inner": exact_full_inner,
            "full_raw_squared_error_delta": q["full"]-2.*exact_full_inner,
            "numerical_absolute_allowance": rounding,
        }
        own = -(frame["gram4"] @ w)
        strongest = int(np.argmin(axis_truth))
        norm = q["full"]
        mass_ratio = p["total_atom_mass"] / max(w.sum(),1e-300)
        optimal = exact_full_inner/norm if norm > 0 else None
        arm_detail[name] = {
            "strongest_physical_own_axis_index": strongest,
            "strongest_physical_own_axis_k4": float(axis_truth[strongest]),
            "candidate_k4_at_strongest_physical_own_axis": float(own[strongest]),
            "own_axis_k4_rmse_D": float(np.sqrt(np.mean(axis_truth**2))),
            "own_axis_k4_rmse_candidate": float(np.sqrt(np.mean((own-axis_truth)**2))),
            "strongest_physical_own_axis_candidate_k6": float(8.*((frame["gram4"][strongest]**1.5) @ (w*delta**2))),
            "physical_own_axis_k6_is_available": "axis_k6" in p,
            "exact_full_tensor_raw_delta": norm-2.*exact_full_inner,
            "scale_only_optimal_diagnostic_multiplier": optimal,
            "scale_only_best_case_exact_raw_delta": (-exact_full_inner*optimal if optimal is not None else 0.),
            "H_matching_diagnostic_multiplier": mass_ratio,
            "H_matching_exact_raw_delta": mass_ratio*(mass_ratio*norm-2.*exact_full_inner),
            "scalar_counterfactual_diagnostic_only_not_trained_model": True,
            "certified_raw_diagonal_and_mixed_delta_lower": native[:,0].tolist(),
            "certified_raw_diagonal_and_mixed_delta_upper": native[:,1].tolist(),
            "physical_H": p["total_atom_mass"],
            "model_H": float(w.sum()),
            "H_relative_deficit": float(1. - w.sum() / max(p["total_atom_mass"], 1e-300)),
            "projection_mse_D": float(np.mean(references**2)),
            "projection_mse_candidate": float(np.mean((project - references)**2)),
        }
    return {
        "dimension": d, "theta": theta,
        "physical": {
            "source_count": p["source_count"], "full_source_contraction_count": p["source_count"],
            "coordinate_counts": [d, d * (d - 1)//2],
            "coordinate_contraction_exact": exact, "directional_k4": references.tolist(),
            "fourth_norm_brackets": physical_norms.tolist(),
            "precision_vs_white_relative_gap": precision_gap,
            "precision_gap_exceeds_frozen_moment_tolerance": precision_gap > numerical,
        },
        "candidates": candidates,
    }, arm_detail


def scale_development(windows, points, scale_floor):
    report = {}
    for window in windows:
        wid, d = window["id"], window["dimension"]
        denominators = np.asarray([d, d * (d-1) // 2, window["projection_count"], 1])
        intervals = np.asarray([
            p["windows"][wid]["physical"]["fourth_norm_brackets"]
            for p in points if wid in p["windows"]
        ])
        result = {
            "effective_physical_centers": len(intervals),
            "withheld": not len(intervals),
        }
        if len(intervals):
            scale = np.sqrt(np.mean(intervals**2, axis=0)/denominators[:, None])
            window["positive_scales"] = np.maximum(scale_floor, scale[:, 1]).tolist()
            result["physical_target_rms_bracket"] = scale.tolist()
            result["positive_upper_scale_used"] = window["positive_scales"]
        else:
            window["positive_scales"] = [scale_floor]*4
        report[wid] = result
    return report


def development_tail_intervals(values, probabilities, alpha):
    """Enumerate whole-center repeats exactly for the small development panel."""
    if any("replayed_abs_projected_data" not in row for row in values):
        return None
    y = np.asarray([row["replayed_abs_projected_data"] for row in values])
    n, laws, draws, projections = y.shape
    observed = np.quantile(y.transpose(1,0,2,3).reshape(laws,n*draws,projections),
                           probabilities, axis=1, method="linear")
    if n < 2:
        return {"empirical_quantiles_prob_law_projection": observed.tolist(),
                "quantile_cluster_interval": None, "whole_center_bootstrap_cases": None}
    require(n <= 4, "Do not enumerate a larger confirmation queue here")
    indices = np.asarray(list(product(range(n), repeat=n)))
    combined = y[indices].transpose(0,2,1,3,4).reshape(len(indices),laws,n*draws,projections)
    samples = np.quantile(combined, probabilities, axis=2, method="linear")
    bracket = np.quantile(samples,[alpha/2,1-alpha/2],axis=1,method="linear")
    return {
        "empirical_quantiles_prob_law_projection": observed.tolist(),
        "quantile_cluster_interval": bracket.tolist(),
        "whole_center_bootstrap_cases": len(indices),
        "two_sided_alpha_each": alpha,
        "unvalidated_low_n_percentile_interval": True,
    }


def diagnose_windows(windows, layer_names, all_cases, probabilities, precision):
    """Archive signed sixth-order, density and tail diagnostics separately from the gate."""
    result = {}
    for layer, rows in layer_names.items():
        result[layer] = {}
        for window in windows:
            wid = window["id"]
            values = [record["windows"][wid] for record in rows]
            if not values:
                continue
            counts = np.asarray([x["tail_counts_by_law_prob_projection"] for x in values])
            joint = np.asarray([x["joint_tail_count_by_law"] for x in values])
            n = np.asarray([x["tail_denominator_per_law"] for x in values])
            require(counts.shape == (len(values), 2, len(probabilities), window["projection_count"])
                    and joint.shape == (len(values), 2) and np.all(counts >= 0) and np.all(joint >= 0)
                    and np.all(counts <= n[:, None, None, None]) and np.all(joint <= n[:, None]),
                    "Invalid empirical tail denominator or exceedances")
            rates = counts / n[:, None, None, None]
            absolute_events = counts.sum(axis=0)
            centers_with_events = (counts > 0).sum(axis=0)
            joint_rates = joint / n[:, None]
            estimate = rates.mean(axis=0)
            absolute_joint_events = joint.sum(axis=0)
            joint_centers_with_events = (joint > 0).sum(axis=0)
            physical6 = np.asarray([x["physical_k6_on_fixed_projections"] for x in values])
            physical4 = np.asarray([x["physical_k4_on_fixed_projections"] for x in values])
            arms = {}
            for name in all_cases:
                candidate = np.asarray([x["candidate_k4_and_k6_on_fixed_projections"][name] for x in values])
                close(candidate[:, 0], [x["tensor"]["candidates"][name]["projection_k4"] for x in values],
                      "Independent fixed projection fourth agreement")
                likelihood = np.asarray([x["mean_G_P_NLL_diff_per_dimension"][name] for x in values])
                risk = [row["replayed_P_acc_ast_score_squared_risk"][name]
                        for row in values if "replayed_P_acc_ast_score_squared_risk" in row]
                arms[name] = {
                    "projection_k4_rmse_to_physical": float(np.sqrt(np.mean((candidate[:,0]-physical4)**2))),
                    "projection_k6_rmse_to_physical": float(np.sqrt(np.mean((candidate[:,1]-physical6)**2))),
                    "paired_mean_per_coordinate_NLL_risk_G_P": likelihood.mean(axis=0).tolist(),
                    "paired_sd_center_NLL_risk_G_P": likelihood.std(axis=0, ddof=1).tolist() if len(values)>1 else None,
                    "paired_centers": len(values),
                    "paired_P_acc_ast_score_squared_risk_if_witnessed": (
                        float(np.mean(risk)) if risk else None
                    ),
                    "paired_score_risk_witnessed_centers": len(risk),
                }
            details = {
                "paired_centers": len(n), "realized_pairs": int(n.sum()),
                "physical_abs_tail_rate_by_law_threshold_projection": estimate.tolist(),
                "absolute_raw_exceedances": absolute_events.tolist(),
                "absolute_centers_with_exceedance": centers_with_events.tolist(),
                "joint_rate_G_P": joint_rates.mean(axis=0).tolist(),
                "joint_raw_exceedances_G_P": absolute_joint_events.tolist(),
                "joint_centers_with_exceedance_G_P": joint_centers_with_events.tolist(),
                "min_event_count": precision["minimum_events_for_certification"],
                "min_independent_centers_with_event": precision["minimum_centers_with_event"],
                "G_P_law_labels": ["G","P"],
                "tail_interval_policy": "Withhold if missing enough independent contributing centers. Projection observations within a center are dependent.",
                "D_projection_k4_rmse_to_physical": float(np.sqrt(np.mean(physical4**2))),
                "D_projection_k6_rmse_to_physical": float(np.sqrt(np.mean(physical6**2))),
                "arms": arms,
            }
            # The development design has only four centers per stratum while
            # its frozen event criterion requires at least twelve. Retain
            # every observed event without claiming narrow pseudo-replicate bounds.
            require(len(n) < precision["minimum_centers_with_event"],
                    "Use the independent formal tail reducer for larger cohorts")
            details["tail_precision_pass"] = False
            alpha = .05 / (len(layer_names)*len(windows)*2*(window["projection_count"]*len(probabilities)+1))
            details["empirical_absolute_quantiles"] = development_tail_intervals(values, probabilities, alpha)
            result[layer][wid] = details
    return result


def verified_code_pairs(physical_dirs):
    if physical_dirs is None:
        return None
    runner = "run-tdcii-v193-step065a-physical.py"
    module = "tdcii_v193_step065_physical.py"
    implementations = {}
    for key in (runner,module):
        implementations[key] = {
            sha256(path.read_bytes()).hexdigest()
            for directory in physical_dirs for path in directory.rglob(key)
        }
    require(all(implementations.values()), "No archived physical runner or module available")
    return implementations[runner],implementations[module]


def verify(config, registry, paths, weights, frames_path, registration_sha, replay_npz=False, code_pairs=None):
    prior = json.loads(OLD.read_bytes())
    registered = verify_registered_centers(config, registry, prior)
    config_raw = PROTOCOL.read_bytes()
    origin = sha256(config_raw).hexdigest()
    require(registry["protocol_sha256"] == origin and registry["stream"] == "development_a"
            and registry["stream_root"] == config["physical_runner"]["stream_roots"]["development_a"],
            "Unapproved or wrong physical stream input")
    require(config["schema"] == "tdcii-v193-step065a-v1" and
            weights["protocol_sha256"] == config["pinned_sha256"][str(OLD)], "Wrong weights")
    frames_hash = sha256(frames_path.read_bytes()).hexdigest()
    require(weights["frame_file_sha256"] == config["pinned_sha256"][str(FRAMES)] == frames_hash,
            "Independent verifier has changed frames")
    probes = probes_for_frozen_windows(config)
    windows = [{**window, "projection_count": len(probes[window["id"]])} for window in config["windows"]]
    with np.load(frames_path, allow_pickle=False) as stored:
        contract = {window["id"]: rank_frame(stored[window["id"]+"__axis"], probes[window["id"]])
                    for window in windows}
    by_window = {window["id"]: window for window in windows}
    checkpoints = checked_checkpoints(config, windows, weights, frames_path.parent)
    all_cases = [f"{arm}-{seed}" for arm in config["method_arms"] for seed in config["seeds"]]
    primary = [f'{config["statistics"]["primary_arm"]}-{seed}' for seed in config["seeds"]]
    n = config["design"]["development_a"]["centers_per_layer"]
    repeats = config["design"]["development_a"]["draws_per_center"]
    count = config["foreground"]["source_ids_count"]
    # Sources outside a projected window have exactly zero coefficients in
    # that window. The source walker authenticates all IDs before that cut.
    overlapping_batch_rows = {"five-scattered":126308, "f16-0":142332, "f395-0":count}
    fixed_limit = config["statistics"]["acceptance"]["fixed_y_two_step_max_nat_per_u"]
    layer_count = len(config["center_layers"])
    strata = [{"id": layer["id"], "weight": 1/layer_count, "centers": n} for layer in config["center_layers"]]
    stage_weights = [
        sha256("".join(weights["windows"][window["id"]]["runs"][str(seed)]["arms"]["B"]["model_sha256"]
                       for window in windows).encode()).hexdigest()
        for seed in config["seeds"]
    ]
    plan = {
        "plan_id": origin,
        "phase": "development_A",
        "candidate_names": primary,
        "weights": stage_weights,
        "windows": windows,
        "strata": strata,
        "bootstrap_draws": config["statistics"]["bootstrap_draws"],
        "bootstrap_seed": config["physical_runner"]["stream_roots"]["development_a"] + (
            0x100000000 * config["physical_runner"]["root_roles"]["bootstrap"]
        ),
        "minimum_expected_tail_draws": 32,
    }
    centers, arm_summary = [], {}
    rows_for_diagnostics = {x["id"]: [] for x in strata}
    seen, rng_fingerprints = set(), set()
    custody_code_counts = {}
    seconds = []
    time_by_mode = {}
    fd_truth = {
        key: {"audited_rows": 0, "failed_or_missing_cases": [], "maximum_observed_difference_nat_per_u": None}
        for key,row in registered.items() if row["fixed_y_probe"]
    }
    for path in paths:
        data = json.loads(path.read_bytes())
        if "center" not in data:
            raise ValueError(f"No center receipt in {path}")
        row = data["center"]
        custody = data["custody"]
        input_hashes = (
            custody["runner_sha256"], custody["physical_module_sha256"],
            custody["source_and_model_custody"]["source_bank_sha256"],
        )
        require(all(isinstance(code,str) and len(code)==64 for code in input_hashes),
                "Missing code or source custody digest")
        if code_pairs is not None:
            require(input_hashes[0] in code_pairs[0] and input_hashes[1] in code_pairs[1],
                    "Unrecognized physical runner or module")
        frozen_source_name = "results/research/route-b/v193-step063/source-bank.json"
        require(input_hashes[2] == config["pinned_sha256"][frozen_source_name], "Frozen source bank disagrees")
        custody_code_counts[input_hashes] = custody_code_counts.get(input_hashes,0) + 1
        cid = row["id"]
        require(cid in registered and cid not in seen and row == registered[cid], "Extra or changed physical center")
        seen.add(cid)
        require(data["independent_source_count"] == count, "Source-count mismatch")
        used = [b["draw_index_first"] for b in data["draw_blocks"]]
        used.append(data["draw_blocks"][-1]["draw_index_stop"])
        should = list(range(0,repeats,config["physical_runner"]["draw_block_size"])) + [repeats]
        require(used == should, "Missing or misordered physical draw block")
        for block in data["draw_blocks"]:
            for field in ("phase_sha256", "stationary_innovations_sha256", "matched_gaussian_coefficient_sha256"):
                signature = block[field]
                require(signature not in rng_fingerprints, "Duplicate realization or RNG namespace")
                rng_fingerprints.add(signature)
        if replay_npz:
            replay_observation(path, data, windows, all_cases, repeats, origin, registration_sha, config)
        seconds.append(data["wall_seconds"])
        mode = "fixed_y_and_scores" if row["fixed_y_probe"] else ("scores" if custody["scores"] else "endpoints")
        time_by_mode.setdefault(mode,[]).append(data["wall_seconds"])
        grouped = {"id": cid, "layer": row["layer"], "theta": row["theta"],
                   "nearest_training_distance": row["nearest_fit_distance"], "windows": {}}
        require(set(data["windows"]) == set(by_window), "A physical panel lost a window")
        arm_summary[cid] = {}
        for wid, receipt in data["windows"].items():
            adapted, detail = tensor_actual(receipt["tensor"], row["theta"], by_window[wid], all_cases,
                                            contract[wid], config["statistics"], overlapping_batch_rows[wid],
                                            checkpoints[wid])
            close(receipt["physical_k4_on_fixed_projections"], adapted["physical"]["directional_k4"],
                  "Independent physical generator vs source loop")
            grouped["windows"][wid] = adapted
            arm_summary[cid][wid] = detail
        centers.append(grouped)
        rows_for_diagnostics[row["layer"]].append(data)
        if cid in fd_truth:
            before = fd_truth[cid]
            probes_required = set(config["physical_runner"]["fd_labels"])
            optional = {"ast_slope_inward"} if row["theta"][7] == config["prior_bounds"][7][0] else set()
            require(data["fixed_y"].keys() <= probes_required | optional, "Extra finite-difference direction")
            probes_required |= optional & data["fixed_y"].keys()
            before["executed"] = bool(data["fixed_y"])
            before["runner_passed"] = bool(data["fixed_y_passed"])
            before["expected_case_count"] = len(probes_required)*len(by_window)*(1+len(all_cases))
            methods_expected = {"D_score",*(x+"_score" for x in all_cases)}
            for direction in sorted(probes_required):
                fd_group = data["fixed_y"].get(direction)
                if fd_group is None:
                    before["failed_or_missing_cases"].append([direction,"all","missing_direction"])
                    continue
                require(fd_group["windows"].keys() <= by_window.keys(), "Extra finite-difference window")
                if fd_group["scheme"] not in ("centered_second_order","inward_second_order"):
                    before["failed_or_missing_cases"].append([direction,"all",fd_group["scheme"]])
                for wid in by_window:
                    by_candidate = fd_group["windows"].get(wid)
                    if by_candidate is None:
                        before["failed_or_missing_cases"].append([direction,wid,"missing_window"])
                        continue
                    require(by_candidate.keys() <= methods_expected, "Extra finite-difference method")
                    for name in sorted(methods_expected):
                        sample = by_candidate.get(name)
                        if sample is None:
                            before["failed_or_missing_cases"].append([direction,wid,name])
                            continue
                        before["audited_rows"] += 1
                        maximum = max(sample["analytic_fine_max"], sample["coarse_fine_max"])
                        require(np.isfinite(maximum) and maximum >= 0, "Invalid finite-difference diagnostic")
                        previous = before["maximum_observed_difference_nat_per_u"]
                        before["maximum_observed_difference_nat_per_u"] = max(maximum, previous or 0.)
                        require(sample["passed"] == (maximum <= fixed_limit), "Changed fixed-y gate")
                        if not sample["passed"]:
                            before["failed_or_missing_cases"].append([direction,wid,name])
    scales = scale_development(windows, centers, config["statistics"]["acceptance"]["minimum_positive_scale"])
    panel = {"plan_id": origin, "phase": "development_A", "centers": centers, "weights": stage_weights}
    moment = audit(plan, panel)
    for key, row in registered.items():
        if row["fixed_y_probe"]:
            moment["status_by_stratum"][row["layer"]]["first_center_id"] = key
    cfg_design = config["design"]
    options = {
        "decision_policy": "independent_B_required",
        "minimum_centers_by_layer": min(cfg_design["design_candidates_centers_per_layer"]),
        "candidate_centers_per_layer": cfg_design["design_candidates_centers_per_layer"],
        "maximum_centers_by_layer": max(cfg_design["design_candidates_centers_per_layer"]),
        "joint_power_lower": config["statistics"]["acceptance"]["joint_power_min"],
        "scientific_improvement": {wid: [cfg_design["planning_mean_improvement"]]*4 for wid in by_window},
        "minimum_scientific_improvement": {wid: [cfg_design["min_meaningful_delta"]]*4 for wid in by_window},
        "estimated_seconds_per_center_window": (
            {wid: float(np.median(seconds))/len(windows) for wid in by_window} if seconds else None
        ),
        "resource_budget_core_seconds": cfg_design["maximum_projected_full_band_cpu_hours"] * 3600,
    }
    design = propose(plan, panel, options)
    opts = config["physical_runner"]
    tails = diagnose_windows(windows, rows_for_diagnostics, all_cases, opts["tail_probs"], opts["tail_precision"])
    from scipy.stats import binom

    max_n = max(cfg_design["design_candidates_centers_per_layer"])
    max_r = max(cfg_design["design_candidates_pairs_per_center"])
    min_events = opts["tail_precision"]["minimum_events_for_certification"]
    present_minimum = min(cfg_design["design_candidates_centers_per_layer"])
    median_per_point = float(np.median(seconds)) if seconds else None
    pipeline = {
        mode: {"rows": len(values), "observed_minimum_wall_seconds": min(values),
               "median_wall_seconds": float(np.median(values)), "maximum_wall_seconds": max(values)}
        for mode,values in time_by_mode.items()
    }
    minimum_endpoint = pipeline.get("endpoints",{}).get("observed_minimum_wall_seconds")
    minimum_fixed_y = pipeline.get("fixed_y_and_scores",{}).get("observed_minimum_wall_seconds")
    def optimistic_point_cost(centers_per_layer):
        if minimum_endpoint is None or minimum_fixed_y is None:
            return None
        return len(strata)*((centers_per_layer-1)*minimum_endpoint+minimum_fixed_y)/3600
    design["in_domain_observed_cost"] = {
        "center_count": len(seconds),
        "development_a_wall_seconds_per_worker_budget": cfg_design["development_a_wall_seconds_per_worker_max"],
        "median_wall_seconds_per_center_all_windows": median_per_point,
        "minimum_candidate_total_centers": len(strata)*present_minimum,
        "median_wall_proxy_at_minimum_candidate_core_hours": (
            median_per_point*len(strata)*present_minimum/3600. if seconds else None
        ),
        "wall_seconds_by_mode": pipeline,
        "optimistic_observed_wall_core_hour_proxy_from_endpoint_and_fixed_y_mins": {
            str(n): optimistic_point_cost(n) for n in cfg_design["design_candidates_centers_per_layer"]
        },
        "minimum_mode_cost_is_a_proxy_not_a_measured_cpu_time": True,
        "48_hour_ceiling_applies_to_cpu_core_hours_not_parallel_elapsed": True,
    }
    design["tail_iid_optimistic_precision_planning"] = {}
    for probability in opts["tail_probs"]:
        event = 1.0-probability
        n_tail = max_n * max_r
        planning = quantile_tail_precision(event, .95, min_events,
                                        opts["tail_precision"]["max_probability_halfwidth"][str(probability)])
        event_power = float(binom.sf(min_events-1,n_tail,event))
        power_target = config["statistics"]["acceptance"]["joint_power_min"]
        low, high = min_events, max(n_tail,2*math.ceil(min_events/event))
        while high-low > 1:
            mid = (low+high)//2
            if binom.sf(min_events-1,mid,event) < power_target:
                low = mid
            else:
                high = mid
        planning.update(minimum_independent_observations_for_event_count_power=high,
                        preceding_count_power=float(binom.sf(min_events-1,high-1,event)),
                        minimum_count_power=float(binom.sf(min_events-1,high,event)),
                        independent_count_power_target=power_target, maximum_registered_n_times_r=n_tail, expected_events_at_max_design=n_tail*event,
                        probability_at_max_design_of_minimum_events=event_power,
                        entire_candidate_grid_could_meet_event_probability_power=(
                            event_power >= config["statistics"]["acceptance"]["joint_power_min"]
                        ))
        design["tail_iid_optimistic_precision_planning"][str(probability)] = planning
    tail_design_possible = all(row["entire_candidate_grid_could_meet_event_probability_power"]
                               for row in design["tail_iid_optimistic_precision_planning"].values())
    nominal_tail_centers = math.ceil(
        design["tail_iid_optimistic_precision_planning"]["0.999"]["minimum_independent_observations_for_event_count_power"]
        / max_r
    )
    design["in_domain_observed_cost"]["outside_grid_iid_999_event_count_at_max_pairs"] = {
        "centers_per_layer": nominal_tail_centers,
        "pairs_per_center": max_r,
        "optimistic_wall_core_hour_proxy": optimistic_point_cost(nominal_tail_centers),
        "additional_CI_and_cluster_requirements_not_counted": True,
    }

    precision_failures = {
        w["id"]: sum(point["windows"][w["id"]]["physical"]["precision_gap_exceeds_frozen_moment_tolerance"]
                     for point in centers)
        for w in windows
    }
    by_layer_arm = {}
    for layer in rows_for_diagnostics:
        points = [x for x in centers if x["layer"] == layer]
        by_layer_arm[layer] = {}
        if not points:
            continue
        for wid in by_window:
            arms = {}
            for arm in all_cases:
                detail = [arm_summary[x["id"]][wid][arm] for x in points]
                full = np.asarray([x["exact_full_tensor_raw_delta"] for x in detail])
                ds = np.asarray([x["H_relative_deficit"] for x in detail])
                arms[arm] = {
                    "actual_centers": len(detail),"complete_registered_layer": len(detail) == n,
                    "exact_full_raw_delta_mean": float(full.mean()),
                    "exact_full_raw_delta_maximum": float(full.max()),
                    "exact_full_raw_delta_positive_centers": int((full>0).sum()),
                    "certified_positive_coordinate_lower_counts": (
                        np.asarray([x["certified_raw_diagonal_and_mixed_delta_lower"] for x in detail])>0
                    ).sum(axis=0).tolist(),
                    "positive_coordinate_upper_counts": (
                        np.asarray([x["certified_raw_diagonal_and_mixed_delta_upper"] for x in detail])>0
                    ).sum(axis=0).tolist(),
                    "H_relative_deficit_mean": float(ds.mean()),
                    "H_relative_deficit_maximum": float(ds.max()),
                }
            by_layer_arm[layer][wid] = arms
    expected_fd_count = len(config["physical_runner"]["fd_labels"])*len(by_window)*(1+len(all_cases))
    readiness = {
        "all_moment_families_pass": moment["moment_statistical_gates_pass"],
        "all_precision_vs_whitening_diagnostics_meet_numeric_moment_tolerance": not any(precision_failures.values()),
        "independent_design_B_complete": False,
        "fixed_y_probes_complete_and_pass": all(
            x["audited_rows"] == x.get("expected_case_count", expected_fd_count) and x.get("runner_passed", False)
            and not x["failed_or_missing_cases"]
            for x in fd_truth.values()
        ),
        "tail_precision_met_per_registered_layer": False,
        "frozen_sample_size_grid_has_desirable_rare_event_power": tail_design_possible,
        "authorizes_development_B_nomination": bool(
            design["eligible_to_nominate_development_b"] and moment["moment_statistical_gates_pass"]
            and tail_design_possible and not any(precision_failures.values())
        ),
        "authorizes_formal_065a_or_065b": False,
    }
    return {
        "stage": "v1.9.3 06.5a development A",
        "protocol_sha256": origin, "registry_sha256": registration_sha, "frozen_frames_sha256": frames_hash,
        "input_center_count": len(centers), "frozen_center_count": len(registered),
        "frozen_pair_count": repeats*len(registered), "realized_pair_count": repeats*len(centers),
        "unique_rng_block_fingerprints": len(rng_fingerprints),
        "code_and_source_hash_pairs": [
            {"runner_sha256": key[0], "physical_module_sha256":key[1], "source_bank_sha256":key[2],
             "center_count": value} for key,value in custody_code_counts.items()
        ],
        "missing_center_ids": sorted(set(registered)-seen),
        "raw_fourth_source_roster_size": count,
        "raw_npz_replay_enabled": replay_npz,
        "runner_sources_independently_bound": code_pairs is not None,
        "source_quadrature_batch_rows_overlapping_window": overlapping_batch_rows,
        "retained_covariance_precision_vs_whitening": {
            w["id"]: {"above_moment_tolerance": precision_failures[w["id"]],
                      "maximum": max(
                        (point["windows"][w["id"]]["physical"]["precision_vs_white_relative_gap"]
                         for point in centers), default=None)
                     }
            for w in windows
        },
        "inference_scales_development_only": scales,
        "statistical_moment_result": moment,
        "sample_size_development_only": design,
        "fixed_y_diagnostics": fd_truth,
        "diagnostics": tails,
        "pointwise_model_diagnostics": arm_summary,
        "pointwise_family_comparisons_by_layer": by_layer_arm,
        "pointwise_layers": {row["id"]:row["layer"] for row in centers},
        "admission": readiness,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": config["legacy_sampling"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--receipt-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay-npz", action="store_true")
    parser.add_argument("--physical-code-dir", type=Path, action="append",
                        help="Directory containing archived physical launcher or module sources")
    parser.add_argument("--weights", default=Path("results/research/route-b/v193-step064/training-receipt.json"), type=Path)
    args = parser.parse_args()
    initial = args.registry.read_bytes()
    paths = sorted(args.receipt_dir.glob("center-[0-9][0-9][0-9].json"))
    data = verify(json.loads(PROTOCOL.read_bytes()), json.loads(initial), paths,
                  json.loads(args.weights.read_bytes()), FRAMES, sha256(initial).hexdigest(),
                  args.replay_npz, verified_code_pairs(args.physical_code_dir))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
