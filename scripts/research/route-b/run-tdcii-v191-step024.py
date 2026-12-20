#!/usr/bin/env python3
"""Run the registered v1.9.1 item 02.4 development pilot from the repo root."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.spatial import cKDTree

CONFIG = Path("configs/research/route-b/tdcii-v191-step024.json")
SCRIPTS = Path("scripts/research/route-b")
ROOT = Path("results/research/route-b")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def registration():
    cfg = read(CONFIG)
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(CONFIG)], text=True
    ).strip()
    check(subprocess.check_output(["git", "show", f"{commit}:{CONFIG}"]) == CONFIG.read_bytes(),
          "Run only the already committed registration")
    for name, digest in cfg["pinned_sha256"].items():
        check(sha(Path(name)) == digest, f"Changed frozen input: {name}")
    check(all(cfg["sampling"].values()), "Both sampling jobs must remain paused")
    check(all(os.environ.get(key) == str(cfg["engineering"]["threads"])
              for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")),
          "Set the three numerical thread limits")
    return cfg, commit


def design(cfg):
    design = cfg["design"]
    bounds = np.asarray(design["bounds"])
    width = np.ptp(bounds, axis=1)
    cohorts = []
    for key, count in (("cutpoints", "cutpoint_centers"), ("pilot", "pilot_centers")):
        u = np.random.default_rng(design["streams"][key]).uniform(
            *design["quantile_support"], (design[count], len(bounds))
        )
        cohorts.append(bounds[:, 0] + u * width)
    theta = np.concatenate(cohorts)
    history = []
    for path in design["historical_theta_archives"]:
        with np.load(path, allow_pickle=False) as data:
            history.append(data["theta"].reshape(-1, len(bounds)))
    with np.load(ROOT / "v19-step02/cumulants.npz", allow_pickle=False) as data:
        history.extend(data[name] for name in design["extra_history_from_step02"])
    historical = np.unique(np.concatenate(history), axis=0)
    distances = cKDTree(historical / width).query(theta / width, p=np.inf)[0]
    internal = cKDTree(theta / width).query(theta / width, k=2, p=np.inf)[0][:, 1]
    smallest = min(distances.min(), internal.min())
    check(smallest > 1e-10, "New or historical parameters overlap")
    return theta, width, {
        "historical_unique_parameters": len(historical),
        "minimum_width_normalized_linf": float(smallest),
        "min_to_history": float(distances.min()),
        "min_between_new": float(internal.min()),
    }


def tangents(reference, theta, transform, directions, width, step, rcond):
    shifts = np.vstack((directions, np.diag(width)[:6]))
    matrices = []
    for direction in shifts:
        derivative = (reference(theta + step * direction) - reference(theta - step * direction)) / (2 * step)
        white = transform.T @ derivative @ transform
        matrices.append((white + white.T) / 2)
    raw, nuisance = np.array(matrices[:7]), np.array(matrices[7:])
    design = nuisance.reshape(6, -1).T
    sgwb = raw[3:].reshape(4, -1).T
    projected = (sgwb - design @ np.linalg.lstsq(design, sgwb, rcond=rcond)[0]).T
    return np.concatenate((raw, projected.reshape(raw[3:].shape)))


def rows_for_batch(transform, matrices, cols, co, si, weight, quadrature):
    pullback = weight * transform[cols]
    co_white, si_white = co @ pullback, si @ pullback
    norm_a = np.einsum("ij,ij->i", co_white, co_white)
    norm_b = np.einsum("ij,ij->i", si_white, si_white)
    ab = np.einsum("ij,ij->i", co_white, si_white)
    power = (norm_a + norm_b) / 2
    trace_square = (norm_a**2 + norm_b**2 + 2 * ab**2) / 4
    active = pullback @ matrices @ pullback.T
    co_a, si_a = co @ active, si @ active
    aa = np.einsum("dij,ij->di", co_a, co)
    bb = np.einsum("dij,ij->di", si_a, si)
    cross = np.einsum("dij,ij->di", co_a, si)
    loss = ((aa + bb)**2 + 2 * (aa**2 + bb**2 + 2 * cross**2)) / 32
    reference = None
    if quadrature:
        # The contraction is -kappa(T,T)/4. In the fixed-phase model,
        # the fourth cumulant tensor is the negative fourth raw-moment tensor.
        # Pair each phase with its negative to integrate eight phases exactly.
        reference = np.zeros(11)
        for sample in (co_white, (co_white + si_white) / np.sqrt(2),
                       si_white, (si_white - co_white) / np.sqrt(2)):
            quad = np.einsum("dij,ij->di", sample @ matrices[:11], sample)
            reference += np.sum(quad**2, axis=1) / 16
    return power, trace_square, loss, reference


def calculate_one(theta, reference, basis, kernel, batches, gram, old, cfg,
                  registered, width, needs_quadrature):
    start = perf_counter()
    covariance = reference(theta)
    transform = old["whiten_rows"](np.eye(len(basis)), old["covariance_factor"](covariance)) @ basis
    step, fine_step = cfg["estimands"]["eps"]
    rcond = cfg["estimands"]["rcond"]
    matrix = tangents(reference, theta, transform, registered, width, step, rcond)
    fine = tangents(reference, theta, transform, registered, width, fine_step, rcond)
    variation = np.linalg.norm(matrix - fine, axis=(1, 2))
    norm = np.linalg.norm(matrix, axis=(1, 2))
    vd = norm**2 / 2
    step_vd = np.sum(fine**2, axis=(1, 2)) / 2
    check(variation <= cfg["engineering"]["derivative_abs"] + cfg["engineering"]["derivative_rel"] * norm,
          "Nonconvergent covariance tangent")
    start_physical = perf_counter()
    weights = old["weights"](kernel, theta)
    foreground = np.einsum("b,bij->ij", weights**2, gram)
    with_rebuilt_fg = covariance + np.einsum("b,bij->ij", weights**2, gram - kernel["band_covariance"])
    white_error = np.max(np.abs(transform.T @ with_rebuilt_fg @ transform - np.eye(len(basis))))
    matrices = np.concatenate((matrix, fine))
    power, trace_square, loss = [], [], []
    phase = np.zeros(11)
    for band, cols, co, si in batches:
        p, t, effect, quadrature = rows_for_batch(
            transform, matrices, cols, co, si, weights[band], needs_quadrature
        )
        power.append(p)
        trace_square.append(t)
        loss.append(effect)
        if needs_quadrature:
            phase += quadrature
    power = np.concatenate(power)
    trace_square = np.concatenate(trace_square)
    loss = np.concatenate(loss, axis=1)
    full_loss, fine_loss = loss.sum(axis=1).reshape(2, 11)
    trace = power.sum()
    power_sq = np.dot(power, power)
    H = power_sq / 2 + trace_square.sum()
    check(abs(trace - np.trace(transform.T @ foreground @ transform)) <= 1e-7,
          "Source white power disagrees with foreground covariance")
    check(power_sq <= H + 1e-12 and H <= 1.5 * power_sq + 1e-12, "Rank-two fourth-moment bounds")
    check(full_loss <= H * vd / 2 + 1e-13, "Gaussian score variance bound")
    check(full_loss <= vd, "Negative physical score variance")
    check(np.abs(full_loss - fine_loss) <= cfg["engineering"]["half_loss_abs"] +
          cfg["engineering"]["half_loss_rel"] * full_loss, "Nonconvergent variance drop")
    check(len(power) == cfg["observation"]["source_count"], "Wrong source support")
    order = np.argsort(power, kind="stable")
    n, n10, n01 = len(power), math.ceil(.10 * len(power)), math.ceil(.01 * len(power))
    bins = np.split(order, [n - n10, n - n01])
    row = dict(
        power_metrics=np.array([power.max(), trace**2 / power_sq, trace / len(basis)]),
        power_sum_sq=power_sq, H=H, white_error=white_error, vd=vd, loss=full_loss,
        step_vd=step_vd, step_loss=fine_loss, tangent_rel=variation / norm,
        tier_count=np.array([len(tier) for tier in bins]),
        tier_power=np.array([power[tier].sum() for tier in bins]),
        tier_loss=np.stack([loss[:11, tier].sum(axis=1) for tier in bins], axis=-1),
        timing=np.array([start_physical - start, perf_counter() - start_physical]),
    )
    if needs_quadrature:
        row["phase_reference"] = phase
    return row


def grouping(cfg, metrics):
    n = cfg["design"]["cutpoint_centers"]
    cutpoints = np.quantile(metrics[:n], cfg["strata"]["cutoff_quantiles"], axis=0,
                            method=cfg["strata"]["quantile_method"])
    groups = [np.arange(n, len(metrics))]
    counts = []
    for j in range(metrics.shape[1]):
        strata = np.searchsorted(cutpoints[:, j], metrics[n:, j], side=cfg["strata"]["side"])
        groups.extend(np.flatnonzero(strata == label) + n for label in range(3))
        counts.append(np.bincount(strata, minlength=3).tolist())
    return cutpoints, groups, counts


def percent(data, cfg):
    floor = np.maximum(cfg["estimands"]["absolute_floor_vd"], 10 * np.abs(data["vd"] - data["step_vd"]))
    return np.divide(100 * data["loss"], data["vd"], out=np.full_like(data["vd"], np.nan),
                     where=data["vd"] > floor)


def intervals(table, cfg, groups, data, fractional):
    ci = cfg["analysis"]
    primary = cfg["estimands"]["primary_indices"]
    columns = ("group", "direction", "unit", "n", "mean", "median", "mean_lo95", "mean_hi95",
               "median_lo95", "median_hi95", "mean_lo_sim95", "mean_hi_sim95")
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for g, (label, centers) in enumerate(zip(ci["group_order"], groups, strict=True)):
            rng = np.random.default_rng([cfg["design"]["streams"]["intervals"], g])
            draws = rng.integers(0, len(centers), (ci["intervals_draws"], len(centers)))
            for col, name in enumerate(cfg["estimands"]["names"]):
                for unit, table_data in (("variance", data["loss"]), ("percent_point", fractional)):
                    x = table_data[centers, col]
                    valid = np.isfinite(x)
                    boot = x[draws]
                    boot = boot[np.isfinite(boot).any(axis=1)]
                    if not valid.any():
                        writer.writerow([label, name, unit, 0] + [""] * 8)
                        continue
                    bm = np.nanmean(boot, axis=1)
                    bmed = np.nanmedian(boot, axis=1)
                    tail = ci["alpha"] / 2
                    conf = [*np.quantile(bm, [tail, 1-tail]), *np.quantile(bmed, [tail, 1-tail])]
                    simultaneous = (
                        np.quantile(bm, [tail / len(primary), 1 - tail / len(primary)]).tolist()
                        if g == 0 and col in primary and unit == "percent_point" and valid.all()
                        else ["", ""]
                    )
                    writer.writerow([label, name, unit, valid.sum(), np.nanmean(x), np.nanmedian(x),
                                     *conf, *simultaneous])


def power_plan(cfg, fractional, main_group):
    primary = cfg["estimands"]["primary_indices"]
    y = fractional[main_group][:, primary]
    stats = cfg["analysis"]
    practical = stats["practical_reference_pp"]
    proposed = dict(primary_directions=[cfg["estimands"]["names"][i] for i in primary],
                    reference_pp=practical, plans=[])
    if not np.isfinite(y).all():
        return dict(proposed, status="unresolved relative denominator")
    sd = y.std(axis=0, ddof=1)
    check(np.all(sd > 0), "Unexpected zero variance across pilot centers")
    residual = y - y.mean(axis=0)
    critical = ndtri(1 - stats["alpha"] / len(primary))
    proposed.update(status="ok", pilot_sd_pp=sd.tolist())
    for n in stats["n_candidates"]:
        rng = np.random.default_rng([cfg["design"]["streams"]["power"], n])
        draws = rng.integers(0, len(residual), (stats["power_draws"], n))
        boot = np.vstack([residual[chunk].mean(axis=1) for chunk in np.array_split(draws, 16)])
        se = sd / np.sqrt(n)
        mde = (critical + ndtri(stats["target_power"])) * se
        # At each draw the worst of seven correlated endpoints controls joint power.
        joint_required_excess = np.max(critical * se - boot, axis=1)
        result = dict(n=n, mde_above_reference_pp=mde.tolist(),
                      approximate_required_true_pp=(practical + mde).tolist(),
                      bootstrap_joint80_true_pp=float(practical + np.quantile(joint_required_excess, .8)),
                      scenarios=[])
        for truth in stats["alternative_pp"]:
            passed = truth + boot > practical + critical * se
            joint = float(passed.all(axis=1).mean())
            result["scenarios"].append(dict(
                true_mean_pp=truth, individual_power=passed.mean(axis=0).tolist(), joint_power=joint,
                joint_mcse=float(np.sqrt(joint * (1 - joint) / len(boot))),
            ))
        proposed["plans"].append(result)
    return proposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    options = parser.parse_args()
    cfg, commit = registration()
    start = perf_counter()
    theta, width, input_checks = design(cfg)
    options.out.mkdir(parents=True, exist_ok=False)
    src = runpy.run_path(str(SCRIPTS / "verify-tdcii-v19-step02.py"))
    old_cfg = read(src["CONFIG"])
    step1, _ = src["input_checks"](old_cfg)
    reference_code = runpy.run_path(str(SCRIPTS / "run-tdcii-p66-lc57.py"))
    with np.load(src["KERNEL"], allow_pickle=False) as data:
        kernel = dict(data)
    basis = reference_code["bases"]()
    reference = reference_code["covariance_kernel"](kernel)
    np.testing.assert_allclose(basis.T @ basis, np.eye(len(basis)), rtol=0, atol=1e-12)
    reg = read(ROOT / "p66-tdcii-lc58-prep/confirmation-plan.json")
    check(reg["direction_names"] == cfg["estimands"]["names"][:3], "Changed directions")
    registered = np.vstack((reg["directions"], np.diag(width)[6:]))
    start_source = perf_counter()
    context = runpy.run_path(str(SCRIPTS / "run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    positions = np.array(read(src["STAGE01"]["PROTOCOL"])["observation"]["positions"])
    check(np.array_equal(positions, cfg["observation"]["positions"]), "Changed frequency positions")
    batches, gram, sum_error, gram_error = src["library"](context, kernel, positions, step1, old_cfg["engineering"])
    source_seconds = perf_counter() - start_source
    release = cfg["engineering"]
    check(sum_error <= release["source_sum_peak_relative"] and
          gram_error <= release["band_covariance_peak_relative"], "Source identity")
    input_checks.update(source_sum=sum_error, gram=gram_error,
                        source_count=sum(len(batch[-1]) for batch in batches))
    rows = []
    quad_index = np.asarray(cfg["design"]["quadrant_reference_indices"])
    for i, center in enumerate(theta):
        rows.append(calculate_one(center, reference, basis, kernel, batches, gram, src, cfg,
                                  registered, width, i in quad_index))
        if (i + 1) % 12 == 0:
            print(f"{i + 1}/{len(theta)} fixed development centers", flush=True)
    phase_reference = np.stack([rows[i]["phase_reference"] for i in quad_index])
    data = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    check(np.all(data["tier_count"] == data["tier_count"][0]), "Tier cardinalities changed")
    data["tier_count"] = data["tier_count"][0]
    data.update(theta=theta, directions_names=np.array(cfg["estimands"]["names"]), quad_index=quad_index,
                phase_reference=phase_reference, quad_error=np.abs(phase_reference - data["loss"][quad_index]))
    check(all(np.isfinite(x).all() for name, x in data.items() if name != "directions_names"),
          "Nonfinite physical pilot arrays")
    check(data["white_error"] <= release["white_covariance_abs"], "Whitening closure")
    check(data["quad_error"] <= release["eight_phase_abs"] + release["eight_phase_rel"] *
          np.abs(phase_reference), "Independent phase quadrature")
    np.savez_compressed(options.out / "pilot.npz", **data)
    cuts, groups, counts = grouping(cfg, data["power_metrics"])
    frac = percent(data, cfg)
    intervals_path = options.out / "intervals.csv"
    intervals(intervals_path, cfg, groups, data, frac)
    power = power_plan(cfg, frac, groups[0])
    power_path = options.out / "power.json"
    write_json(power_path, power)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    elapsed = perf_counter() - start
    sufficient = min(map(min, counts)) >= cfg["strata"]["min_per_stratum"] and power["status"] == "ok"
    sufficient &= elapsed <= release["wall_seconds"] and peak <= release["rss_gib"] * (1024**3)
    shifts = np.quantile(data["timing"][groups[0]], [.5, .95], axis=0)
    ratio = np.divide(data["quad_error"], np.abs(phase_reference), out=np.zeros_like(phase_reference),
                      where=phase_reference != 0)
    required_delta = (data["H"] / (2 * release["density_lambda_for_feasibility"]))**.25
    receipt = dict(
        protocol_commit=commit, protocol_sha256=sha(CONFIG), runner_sha256=sha(Path(__file__)),
        data_sha256=sha(options.out / "pilot.npz"), input_checks=input_checks,
        coverage=dict(cutpoints=cuts.tolist(), counts=counts, n_cutpoints=len(theta)-len(groups[0]),
                      n_pilot=len(groups[0]), relative_ratio_masked=int(np.isnan(frac[groups[0]]).sum())),
        numerical=dict(max_white_error=float(data["white_error"].max()),
                       max_tangent_relative=float(data["tangent_rel"].max()),
                       max_half_step_loss_abs=float(np.max(np.abs(data["loss"]-data["step_loss"]))),
                       max_quadrature_abs=float(data["quad_error"].max()),
                       max_quadrature_relative=float(ratio.max())),
        resources=dict(wall_seconds=elapsed, source_rebuild_seconds=source_seconds, peak_rss_bytes=peak,
                       timed_columns=["dense_factor_and_two_tangents", "paired_source_increment"],
                       seconds_p50_p95=shifts.tolist(), numpy=np.__version__, python=sys.version.split()[0]),
        explicit_control=dict(lambda_value=release["density_lambda_for_feasibility"],
                              pilot_H_min_max=[float(data["H"][groups[0]].min()), float(data["H"][groups[0]].max())],
                              pilot_delta_min_max=[float(required_delta[groups[0]].min()), float(required_delta[groups[0]].max())],
                              above_cap=int(np.sum(required_delta[groups[0]] >= release["delta_max"]))),
        inference=dict(file=intervals_path.name, sha256=sha(intervals_path)),
        power=dict(file=power_path.name, sha256=sha(power_path)),
        admission=dict(step024_complete=bool(sufficient), step025_prototype=bool(sufficient), formal_step03=False),
        sampling=cfg["sampling"],
    )
    write_json(options.out / "verification.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
