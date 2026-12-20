#!/usr/bin/env python3
"""Verify the frozen 02.4 development probe using only the archived aggregates.

The source-level contractions are checked against independent phase quadrature
residuals stored in the archive. Rebuilding from the catalogue requires the
original runner and the pinned trajectory and cache inputs.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from statistics import NormalDist

import numpy as np


CONFIG = Path("configs/research/route-b/tdcii-v191-step024.json")
STEP02 = Path("configs/research/route-b/tdcii-v19-step02.json")
RESULTS = Path("results/research/route-b")
RUNNER = Path("scripts/research/route-b/run-tdcii-v191-step024.py")
AUDIT = Path("docs/research-plan/route-ab/v1.9.1-audit/verify.py")
KERNEL = RESULTS / "p66-tdcii-lc57/kernel/kernel.npz"
DIRECTION_PLAN = RESULTS / "p66-tdcii-lc58-prep/confirmation-plan.json"
REFERENCE = RESULTS / "v19-step02/cumulants.npz"
PAUSED = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
PROJECTION_DIM = 60
EXTRA_DIRECTIONS = ("AST_amp", "AST_slope", "SW_amp", "SW_peak")
STREAMS = {"cutpoints": 2612692401, "pilot": 2612692402,
           "intervals": 2612692403, "power": 2612692404}
CUTPOINT_COUNT = 36
PILOT_COUNT = 120
ROW_COUNT = CUTPOINT_COUNT + PILOT_COUNT
INTERVAL_UNITS = {"variance": 0, "percent_point": 1}


def check(condition, name):
    if not np.all(condition):
        raise ValueError(name)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(hashes):
    for name, expected in hashes.items():
        check(sha256(Path(name)) == expected, f"input hash: {name}")


def close(actual, expected, name, rtol=1e-8, atol=1e-12):
    check(np.shape(actual) == np.shape(expected), f"{name}: shape")
    check(np.isfinite(actual).all() and np.isfinite(expected).all(), f"{name}: finite")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol,
                               equal_nan=False, err_msg=name)


def git_file(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"])


def runner_path():
    # Use the sibling while the pre-release replay lives outside the repo.
    return RUNNER if RUNNER.is_file() else Path(__file__).resolve().with_name(RUNNER.name)


def validate_hashes(cfg, report, root):
    check(cfg["schema"] == "tdcii-route-ab-v191-step024-v1", "frozen protocol schema")
    check(sha256(CONFIG) == report["protocol_sha256"], "protocol hash")
    check(git_file(report["protocol_commit"], CONFIG) == CONFIG.read_bytes(),
          "committed protocol")
    check(sha256(root / "pilot.npz") == report["data_sha256"], "pilot archive hash")
    check_inputs(cfg["pinned_sha256"])
    for path in (AUDIT, STEP02, REFERENCE):
        check(git_file(cfg["base_revision"], path) == path.read_bytes(),
              f"changed historical reference {path}")
    check(sha256(runner_path()) == report["runner_sha256"], "runner hash")
    check(cfg["sampling"] == report["sampling"] == PAUSED, "paused protocol")


def expected_theta(bounds):
    rows = []
    for label, count in (("cutpoints", CUTPOINT_COUNT), ("pilot", PILOT_COUNT)):
        rng = np.random.Generator(np.random.PCG64(STREAMS[label]))
        rows.append(rng.uniform(0.15, 0.85, (count, 10)))
    return bounds[:, 0] + np.vstack(rows) * np.ptp(bounds, axis=1)


def old_centers(config):
    rows = []
    for name in config["design"]["historical_theta_archives"]:
        with np.load(name, allow_pickle=False) as data:
            theta = data["theta"]
            check(theta.shape[-1] == 10 and np.isfinite(theta).all(), f"history shape: {name}")
            rows.extend(theta.reshape(-1, 10))
    with np.load(REFERENCE, allow_pickle=False) as data:
        for key in config["design"]["extra_history_from_step02"]:
            rows.extend(data[key])
    return np.unique(rows, axis=0)


def validate_geometry(data, protocol, old_config):
    # Recover both streams rather than trusting the split labels in the output.
    bounds = np.asarray(old_config["design"]["bounds_code"])
    check(bounds.shape == (10, 2), "parameter bounds")
    theta = data["theta"]
    close(theta, expected_theta(bounds), "regenerated development stream", rtol=0)
    check(protocol["design"]["streams"] == STREAMS, "unexpected development streams")
    check(protocol["design"]["sealed"] == [2612691904, 2612691905], "confirmation stream")
    check(protocol["design"]["cutpoint_centers"] == CUTPOINT_COUNT and
          protocol["design"]["pilot_centers"] == PILOT_COUNT and
          protocol["design"]["quantile_support"] == [.15, .85], "frozen domain and sample counts")
    close(protocol["design"]["bounds"], bounds, "original parameter bounds", rtol=0, atol=0)
    old = old_centers(protocol)
    new = np.unique(theta, axis=0)
    check(new.shape == theta.shape, "duplicate new centers")
    check(len(np.unique(np.vstack((new, old)), axis=0)) == len(new) + len(old),
          "new centers overlap previously used centers")
    width = np.ptp(bounds, axis=1)
    normalized = np.vstack((old, theta))/width
    old_normalized = normalized[:len(old)]
    new_normalized = normalized[len(old):]
    distances = np.abs(new_normalized[:, None] - old_normalized).max(axis=-1)
    history_gap = float(distances.min())
    distances = np.abs(new_normalized[:, None] - new_normalized).max(axis=-1)
    np.fill_diagonal(distances, np.inf)
    internal_gap = float(distances.min())
    min_gap = min(history_gap, internal_gap)
    check(min_gap > 1e-10, "width-normalized center separation")
    plan = read(DIRECTION_PLAN)
    names = [*plan["direction_names"], *EXTRA_DIRECTIONS,
             *[f"nuisance_projected_{label}" for label in EXTRA_DIRECTIONS]]
    check(data["directions_names"].tolist() == names, "ordered score directions")
    return old, bounds, plan, (min_gap, history_gap, internal_gap)


def validate_shapes(data):
    direction_shape = (ROW_COUNT, 11)
    expected = {
        "theta": (ROW_COUNT, 10), "directions_names": (11,),
        "power_metrics": (ROW_COUNT, 3), "power_sum_sq": (ROW_COUNT,),
        "H": (ROW_COUNT,), "white_error": (ROW_COUNT,),
        "vd": direction_shape, "loss": direction_shape,
        "step_vd": direction_shape, "step_loss": direction_shape,
        "tangent_rel": direction_shape, "tier_count": (3,),
        "tier_power": (ROW_COUNT, 3), "tier_loss": (ROW_COUNT, 11, 3),
        "timing": (ROW_COUNT, 2), "quad_index": (3,), "quad_error": (3, 11),
        "phase_reference": (3, 11),
    }
    check(set(data) == expected.keys(), "pilot array names")
    for name, shape in expected.items():
        check(data[name].shape == shape, f"{name}: dimension")
        if name != "directions_names":
            check(np.isfinite(data[name]).all(), f"{name}: finite")


def validate_physics(data, source_count, limits):
    max_trace, effective_count, foreground_fraction = data["power_metrics"].T
    total_trace = PROJECTION_DIM * foreground_fraction
    trace_sq_sum = data["power_sum_sq"]
    H = data["H"]
    check((max_trace > 0) & (max_trace <= 2+1e-7), "per-source rank-2 bound")
    check((foreground_fraction > 0) & (foreground_fraction <= 1+1e-7),
          "foreground covariance trace fraction")
    check((effective_count >= 1) & (effective_count <= source_count), "effective number")
    check((trace_sq_sum > 0) & (trace_sq_sum >= max_trace**2) &
          (trace_sq_sum <= max_trace*total_trace), "source trace concentration")
    close(effective_count, total_trace**2/trace_sq_sum, "effective number identity")
    # For S_s >= 0 of rank <= 2, tr(S_s^2) lies between
    # 1/2 and 1 times tr(S_s)^2. H = 1/2 sum tr(S_s)^2 + sum tr(S_s^2).
    check((H >= trace_sq_sum-1e-12) & (H <= 1.5*trace_sq_sum+1e-12), "H bounds")
    check((data["white_error"] >= 0) & (data["white_error"] <= limits["white_covariance_abs"]),
          "covariance closure")
    check(np.array_equal(data["quad_index"], [36, 95, 155]), "phase replay centers")
    for vd_key, loss_key in (("vd", "loss"), ("step_vd", "step_loss")):
        vd, loss = data[vd_key], data[loss_key]
        check((vd > 0) & (loss >= 0) & (loss <= vd+1e-12), "score variance")
        check(loss <= vd * (H[:, None]/2 + 1e-12), "score contraction bound")
    counts = data["tier_count"]
    check(np.issubdtype(counts.dtype, np.integer) and (counts > 0).all()
          and counts.sum() == source_count, "source tier counts")
    check(data["tier_power"] >= 0, "nonnegative tier power")
    check(data["tier_loss"] >= 0, "nonnegative tier contraction")
    close(data["tier_power"].sum(axis=1), total_trace, "tier power closure")
    close(data["tier_loss"].sum(axis=2), data["loss"], "tier contraction closure",
          atol=1e-15)
    check((data["timing"] > 0).all(), "positive runtime for both tasks")


def validate_score_variance(data, bounds, plan):
    # The historic audit helper computes exact spectral derivatives. The new
    # runner uses centered finite differences with a step reduction.
    tangent = runpy.run_path(str(AUDIT))["score_tangents"]
    with np.load(KERNEL, allow_pickle=False) as saved:
        kernel = dict(saved)
    directions = np.asarray(plan["directions"])
    width = np.ptp(bounds, axis=1)
    errors = []
    for index, theta in enumerate(data["theta"]):
        matrices = tangent(kernel, theta, width, directions)
        reference = 0.5*np.einsum("...ij,...ij->...", matrices, matrices)
        # Weak SW directions can be near the roundoff floor. Check relative
        # agreement away from that floor and the corresponding absolute error.
        for key in ("vd", "step_vd"):
            observed = data[key][index]
            close(observed, reference, f"{key} analytic check at center {index}",
                  rtol=1e-3, atol=1e-11)
        errors.append(np.abs(data["vd"][index] - reference))
    return float(np.max(errors))



def validate_coverage(data, cfg, report):
    split = cfg["design"]["cutpoint_centers"]
    strata = cfg["strata"]
    metrics = data["power_metrics"]
    cutpoints = np.quantile(metrics[:split], strata["cutoff_quantiles"], axis=0,
                            method=strata["quantile_method"])
    close(report["coverage"]["cutpoints"], cutpoints, "independent calibration cutpoints")
    pilot = metrics[split:]
    groups = [np.arange(len(pilot))]
    counts = []
    for index, thresholds in enumerate(cutpoints.T):
        band = np.searchsorted(thresholds, pilot[:, index], side=strata["side"])
        counts.append([])
        for tier in range(3):
            indices = np.flatnonzero(band == tier)
            counts[-1].append(int(len(indices)))
            groups.append(indices)
    check(np.asarray(counts) >= strata["min_per_stratum"], "strata underfilled")
    close(report["coverage"]["counts"], counts, "pilot strata sizes", rtol=0, atol=0)
    return groups


def validate_steps(data, cfg):
    derivative = data["tangent_rel"]
    limits = cfg["engineering"]
    norm = np.sqrt(2*data["vd"])
    check(derivative >= 0, "half-step tangent relative error sign")
    check(derivative * norm <= limits["derivative_abs"] + limits["derivative_rel"]*norm,
          "half-step tangent discrepancy")
    diff = np.abs(data["step_loss"] - data["loss"])
    numerical_limit = limits["half_loss_abs"] + limits["half_loss_rel"] * data["loss"]
    check(diff <= numerical_limit, "half-step contraction discrepancy")
    quad_error = data["quad_error"]
    quad_delta = np.abs(data["phase_reference"] - data["loss"][data["quad_index"]])
    close(quad_error, quad_delta, "archived eight-phase contraction errors", rtol=0, atol=1e-17)
    quad_limit = limits["eight_phase_abs"] + limits["eight_phase_rel"]*np.abs(data["phase_reference"])
    check(quad_delta <= quad_limit, "eight-phase discrepancy")
    check(data["phase_reference"] > 0, "positive eight-phase contractions")
    return {
        "max_white_error": data["white_error"].max(),
        "max_tangent_relative": derivative.max(),
        "max_half_step_loss_abs": diff.max(),
        "max_quadrature_abs": quad_delta.max(),
        "max_quadrature_relative": (quad_delta/data["phase_reference"]).max(),
    }


def validate_analysis_files(root, report):
    for key, filename in (("inference", "intervals.csv"), ("power", "power.json")):
        evidence = report[key]
        check(evidence["file"] == filename, f"{key} artifact type")
        check(sha256(root / filename) == evidence["sha256"], f"{key} artifact hash")


def observed_effects(data, cfg):
    split = cfg["design"]["cutpoint_centers"]
    loss = data["loss"][split:]
    vd = data["vd"][split:]
    step = data["step_vd"][split:]
    floor = np.maximum(cfg["estimands"]["absolute_floor_vd"], 10*np.abs(vd-step))
    mask = vd > floor
    ratios = np.divide(100*loss, vd, out=np.full_like(loss, np.nan), where=mask)
    return loss, ratios


def validate_intervals(root, groups, data, cfg):
    analysis = cfg["analysis"]
    names = data["directions_names"].tolist()
    primary = cfg["estimands"]["primary_indices"]
    loss, ratios = observed_effects(data, cfg)
    order = analysis["group_order"]
    alpha = analysis["alpha"]
    tails = [alpha/2, 1-alpha/2]
    sim_tail = alpha / (2*len(primary))
    expected = {}
    for group_id, (name, group) in enumerate(zip(order, groups, strict=True)):
        rng = np.random.default_rng(np.random.SeedSequence([STREAMS["intervals"], group_id]))
        indices = rng.integers(len(group), size=(analysis["intervals_draws"], len(group)))
        for j, direction in enumerate(names):
            for is_relative, estimates in enumerate((loss, ratios)):
                rows = estimates[group, j]
                values = rows[np.isfinite(rows)]
                if len(values) == 0:
                    expected[name, direction, is_relative] = None
                    continue
                samples = rows[indices]
                informative = np.any(np.isfinite(samples), axis=1)
                check(informative.any(), f"all bootstrap rows masked for {name} {direction}")
                boot_mean = np.nanmean(samples[informative], axis=1)
                boot_median = np.nanmedian(samples[informative], axis=1)
                summary = [len(values), values.mean(), np.median(values),
                           *np.quantile(boot_mean, tails), *np.quantile(boot_median, tails)]
                if name == "overall" and is_relative and j in primary and len(values) == len(rows):
                    summary += list(np.quantile(boot_mean, [sim_tail, 1-sim_tail]))
                expected[name, direction, is_relative] = summary
    with (root / "intervals.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = ["group", "direction", "unit", "n", "mean", "median",
                   "mean_lo95", "mean_hi95", "median_lo95", "median_hi95",
                   "mean_lo_sim95", "mean_hi_sim95"]
        check(reader.fieldnames == columns, "interval columns")
        for row in reader:
            unit = row["unit"]
            check(unit in INTERVAL_UNITS, "interval unit")
            key = row["group"], row["direction"], INTERVAL_UNITS[unit]
            check(key in expected, f"unknown or duplicated interval {key}")
            value = expected.pop(key)
            if value is None:
                check(int(row["n"]) == 0 and all(not row[k] for k in columns[4:]),
                      f"interval resolution {key}")
                continue
            fields = columns[3:3+len(value)]
            close([float(row[k]) for k in fields], value, f"bootstrap {key}",
                  rtol=1e-8, atol=1e-15)
            check(all(not row[k] for k in columns[3+len(value):]),
                  f"non-registered confidence interval {key}")
        check(not expected, "missing interval rows")


def validate_power(root, data, cfg):
    analysis = cfg["analysis"]
    names = data["directions_names"]
    primary = cfg["estimands"]["primary_indices"]
    _, ratios = observed_effects(data, cfg)
    values = ratios[:, primary]
    check(np.isfinite(values), "unresolved primary denominator")
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    report = read(root / "power.json")
    check(report["status"] == "ok", "power status")
    check(report["primary_directions"] == names[primary].tolist(), "power endpoints")
    reference = analysis["practical_reference_pp"]
    check(report["reference_pp"] == reference, "power null value")
    close(report["pilot_sd_pp"], scale, "power pilot SD")
    critical = NormalDist().inv_cdf(1-analysis["alpha"]/len(primary))
    power_quantile = NormalDist().inv_cdf(analysis["target_power"])
    centered = values - center
    num_draws = analysis["power_draws"]
    for n, plan in zip(analysis["n_candidates"], report["plans"], strict=True):
        check(plan["n"] == n, "power center budgets")
        error = scale / np.sqrt(n)
        effects = (critical + power_quantile) * error
        close(plan["mde_above_reference_pp"], effects, "Gaussian MDE")
        close(plan["approximate_required_true_pp"], reference + effects, "true-mean MDE")
        rng = np.random.default_rng(np.random.SeedSequence([STREAMS["power"], n]))
        threshold = reference + critical * error
        residual_means = np.concatenate([
            centered[rng.integers(len(centered), size=(min(512, num_draws-k), n))].mean(axis=1)
            for k in range(0, num_draws, 512)
        ])
        required = np.max(critical * error - residual_means, axis=1)
        close(plan["bootstrap_joint80_true_pp"],
              reference + np.quantile(required, analysis["target_power"]), "joint bootstrap MDE")
        for mean, scenario in zip(analysis["alternative_pp"], plan["scenarios"], strict=True):
            check(scenario["true_mean_pp"] == mean, "hypothetical true mean")
            successes = (mean + residual_means) > threshold
            individual = successes.mean(axis=0)
            joint = successes.all(axis=1).mean()
            close(scenario["individual_power"], individual, "individual power")
            close(scenario["joint_power"], joint, "joint power")
            close(scenario["joint_mcse"], np.sqrt(joint * (1-joint) / num_draws),
                  "joint Monte Carlo SE")

def validate_receipt_extras(data, cfg, report):
    split = cfg["design"]["cutpoint_centers"]
    _, ratios = observed_effects(data, cfg)
    check(report["coverage"]["n_cutpoints"] == split, "cutpoint count")
    check(report["coverage"]["n_pilot"] == len(ratios), "pilot count")
    check(report["coverage"]["relative_ratio_masked"] == np.isnan(ratios).sum(), "masked ratios")
    h = data["H"][split:]
    control = report["explicit_control"]
    engineering = cfg["engineering"]
    lam = engineering["density_lambda_for_feasibility"]
    check(control["lambda_value"] == lam, "02.5 pilot lambda")
    delta = (h/(2*lam))**.25
    close(control["pilot_H_min_max"], [h.min(), h.max()], "02.5 H range")
    close(control["pilot_delta_min_max"], [delta.min(), delta.max()], "02.5 delta range")
    infeasible = int(np.count_nonzero(delta >= engineering["delta_max"]))
    check(control["above_cap"] == infeasible, "out-of-cap centers")
    resources = report["resources"]
    check(resources["timed_columns"] == ["dense_factor_and_two_tangents", "paired_source_increment"],
          "timing columns")
    close(resources["seconds_p50_p95"], np.quantile(data["timing"][split:], [.5, .95], axis=0),
          "paired timings")
    check(0 < resources["source_rebuild_seconds"] < resources["wall_seconds"] <=
          engineering["wall_seconds"], "wall time budget")
    check(0 < resources["peak_rss_bytes"] <= engineering["rss_gib"] * 1024**3, "memory budget")
    return infeasible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, required=True)
    args = parser.parse_args()
    report = read(args.verify_dir / "verification.json")
    cfg, old_cfg = read(CONFIG), read(STEP02)
    validate_hashes(cfg, report, args.verify_dir)
    with np.load(args.verify_dir / "pilot.npz", allow_pickle=False) as arrays:
        data = dict(arrays)
    validate_shapes(data)
    old, bounds, plan, gaps = validate_geometry(data, cfg, old_cfg)
    source_count = read(RESULTS / "v19-step01/verification.json")[
        "source_and_phase"]["projected_unique_source_count"]
    validate_physics(data, source_count, cfg["engineering"])
    input_checks = report["input_checks"]
    check(input_checks["historical_unique_parameters"] == len(old), "historical center count")
    check(input_checks["source_count"] == source_count, "projected source count")
    engineering = cfg["engineering"]
    check(0 <= input_checks["source_sum"] <= engineering["source_sum_peak_relative"], "source closure")
    check(0 <= input_checks["gram"] <= engineering["band_covariance_peak_relative"], "Gram closure")
    for key, gap in zip(("minimum_width_normalized_linf", "min_to_history", "min_between_new"),
                        gaps, strict=True):
        close(input_checks[key], gap, f"distance: {key}")
    validate_analysis_files(args.verify_dir, report)
    counts = data["tier_count"]
    top = int(np.ceil(.01*source_count))
    upper = int(np.ceil(.10*source_count))
    check(np.array_equal(counts, [source_count-upper, upper-top, top]), "frozen source tier fractions")
    for key, value in validate_steps(data, cfg).items():
        close(report["numerical"][key], value, f"numerical receipt: {key}", atol=1e-17)
    groups = validate_coverage(data, cfg, report)
    infeasible = validate_receipt_extras(data, cfg, report)
    validate_intervals(args.verify_dir, groups, data, cfg)
    validate_power(args.verify_dir, data, cfg)
    check(report["admission"] == {"step024_complete": True, "step025_prototype": True,
                                  "formal_step03": False}, "development handoff")
    print(f"PASS intervals and power calculations, {infeasible} conditional mixtures over the cap")
    error = validate_score_variance(data, bounds, plan)
    print(f"PASS source ranks, phase checks and analytic covariance derivatives "
          f"(max absolute variance error {error:.3g})")
    print(f"PASS two 02.4 development streams, no overlap with {len(old)} old centers")
    print("PASS archive invariants")


if __name__ == "__main__":
    main()
