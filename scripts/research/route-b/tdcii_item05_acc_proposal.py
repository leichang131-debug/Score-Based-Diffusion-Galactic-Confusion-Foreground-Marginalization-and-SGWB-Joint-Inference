"""Profile the low-ACC/AST ridge of the frozen Item 05 posterior."""
from itertools import product

import numpy as np
from scipy.special import logit, logsumexp, softmax

from tdcii_item05_proposal import draw_parts, weighted_geometry
from tdcii_item05_retry_proposal import cdf, coverage, profile, widths

ACC, ALPHA2, AST, AST_SLOPE, FP = 0, 5, 6, 7, 9
ACC_ANCHORS = (.005, .02, .07, .2, .5, .9)
FP_ANCHORS = (-2.97, -2.87, -2.69, -2.39, -1.72, -.74)
SLOPE_ANCHORS = (-.60, 1.35)
GLOBAL_ACC_MASS = .17
BLOCK_ACC_MASS = .35
PHYSICAL_ACC_CUTS = (.03, .10, .30, 1.)
VALIDATION_DRAWS = 2048


def _coordinate(target, axis, values):
    return logit((np.asarray(values) - target.lower[axis]) / target.width[axis])


def _split_mass(old, low, fraction):
    weight = np.r_[(1. - fraction) * old, fraction * low]
    return weight / weight.sum()


def _new_starts(target, old, candidates, target_values):
    physical = target.theta(candidates)
    allow = (physical[:, ACC] < .03) & (physical[:, AST] >= -11.5) & (physical[:, FP] < -2.95)
    if not allow.any():
        raise ValueError("No fixed low-ACC/high-AST/low-fp starting point")
    eligible = np.flatnonzero(allow)
    pick = eligible[np.argmax(target_values[eligible])]
    # Keep the qualified weak-AST, ordinary, and upper-alpha2 starts. The
    # low-ACC start displaces only the former ordinary point on the low-fp side.
    starts = np.vstack((candidates[pick], old["start_logits"][0], old["start_logits"][2],
                        old["start_logits"][3]))
    y = target.theta(starts)
    if not (target.valid(starts).all() and (y[:2, FP] < -2.95).all()
            and (y[2:, FP] > -2.5).all() and y[1, AST] < -13.9 and y[3, ALPHA2] > -5.725):
        raise ValueError("Starts omit an inherited stress region")
    labels = ("low_acc_high_ast", "weak_ast", "interior", "upper_alpha2")
    return starts.tolist(), [
        dict(role=label, acc=float(row[ACC]), log_Omega_ast=float(row[AST]),
             alpha_ast=float(row[AST_SLOPE]), log_fp=float(row[FP]), alpha2=float(row[ALPHA2]))
        for label, row in zip(labels, y, strict=True)
    ]


def fit(target, old, seed):
    """Add normalized ACC components and independently weight the three-axis block."""
    if (target.bounds.shape != (10, 2) or tuple(target.bounds[ACC]) != (0., 20.)
            or tuple(target.bounds[AST]) != (-14., -9.) or tuple(target.bounds[AST_SLOPE]) != (-1., 3.)
            or tuple(target.bounds[FP]) != (-3., -.5)):
        raise ValueError("Expected the original Item 05 physical prior")

    inherited = old["tail_mixture"]
    old_rows = list(inherited["components"])
    old_mass = np.asarray(inherited["weights"], dtype=float)
    if (inherited["version"] != 1 or len(old_rows) != 81 or old_mass.shape != (len(old_rows),)
            or not np.isfinite(old_mass).all() or not (old_mass > 0).all()
            or abs(old_mass.sum() - 1.) > 1e-12):
        raise ValueError("Expected the approved 81-component proposal")
    old_centers = np.asarray([row["center"] for row in old_rows])
    truth = target.logits(target.truth)
    acc_nodes = _coordinate(target, ACC, ACC_ANCHORS)
    fp_nodes = _coordinate(target, FP, FP_ANCHORS)
    acc_widths, fp_widths = widths(acc_nodes), widths(fp_nodes)

    base = [old_centers[np.argmin(abs(old_centers[:, FP] - z))] for z in fp_nodes]
    rows, masses, profiles = [], [], []
    nearby = {}

    def add(axes, anchors, scale, starts, group):
        row, mass, record = profile(target, starts, axes, anchors, np.asarray(scale))
        rows.append(row)
        masses.append(mass)
        profiles.append({**record, "group": group})
        return np.asarray(row["center"])

    for i, k in product(range(len(acc_nodes)), range(len(fp_nodes))):
        near = nearby.get((i - 1, k), base[k])
        nearby[i, k] = add((ACC, FP), (acc_nodes[i], fp_nodes[k]), (acc_widths[i], fp_widths[k]),
                           [near, base[k], truth], "acc_peak")

    for i, k, slope in product((1, 3), (0, 2, 4), _coordinate(target, AST_SLOPE, SLOPE_ANCHORS)):
        add((ACC, FP, AST_SLOPE), (acc_nodes[i], fp_nodes[k], slope),
            (acc_widths[i], fp_widths[k], 1.8), [nearby[i, k], base[k], truth], "acc_peak_slope")

    # A deterministic high-amplitude profile also gives an eligible finite
    # stress start if the low-fp profiles choose an intermediate AST maximum.
    add((ACC, FP, AST), (acc_nodes[1], fp_nodes[0], _coordinate(target, AST, -10.75)),
        (acc_widths[1], fp_widths[0], 1.5), [nearby[1, 0], truth], "joint_boundary")

    # Equal-mass floors keep the smallest ACC strata represented next to
    # the Laplace-weighted profiles. Neither weight changes the target prior.
    tail_mass = .50 * softmax(masses) + .50 / len(rows)
    all_rows = old_rows + rows
    global_weights = _split_mass(old_mass, tail_mass, GLOBAL_ACC_MASS)
    block_weights = _split_mass(old_mass, tail_mass, BLOCK_ACC_MASS)
    centers = np.asarray([row["center"] for row in rows])
    starts, starts_record = _new_starts(target, old, centers, np.asarray([p["log_density"] for p in profiles]))

    rng = np.random.default_rng(seed)
    draws, logs = draw_parts(all_rows, global_weights, VALIDATION_DRAWS, rng)
    usable = target.valid(draws)
    draws, logs = draws[usable], logs[:, usable]
    logw = target.values(draws) - logsumexp(logs, axis=0)
    if len(draws) < .99 * VALIDATION_DRAWS or not np.isfinite(logw).all():
        raise ValueError("Too many invalid fitted proposal draws")
    physical = target.theta(draws)
    diagnostics = {}
    for cut in PHYSICAL_ACC_CUTS:
        select = physical[:, ACC] < cut
        local = softmax(logw[select]) if select.any() else np.empty(0)
        diagnostics[str(cut)] = {
            "global_mass_before": cdf(old_rows, old_mass, target, ACC, cut),
            "global_mass_after": cdf(all_rows, global_weights, target, ACC, cut),
            "block_mixture_marginal_mass": cdf(all_rows, block_weights, target, ACC, cut),
            "global_validation_draws": int(select.sum()),
            "validation_importance_ess": float(1. / (local @ local)) if local.size else 0.,
            "log_target_minus_global_log_q_p95": float(np.quantile(logw[select], .95)) if select.any() else None,
        }
    norm = softmax(logw)
    mean, covariance = weighted_geometry(all_rows, global_weights)
    return dict(
        method="Frozen bulk proposal plus low-ACC frequency and AST ridge profiles",
        tail_mixture=dict(version=1, weights=global_weights.tolist(), components=all_rows),
        conditional_weights={"1": block_weights.tolist()},
        start_logits=starts, start_evidence=starts_record, profiles=profiles,
        rng=dict(purpose="acc-proposal-fit-diagnostics-only", seed=int(seed)),
        center=mean.tolist(), covariance=covariance.tolist(),
        acc_design=dict(
            physical_acc_anchors=list(ACC_ANCHORS), physical_peak_anchors=list(FP_ANCHORS),
            physical_ast_slope_anchors=list(SLOPE_ANCHORS), old_components=len(old_rows),
            new_components=len(rows), global_acc_profile_mass=GLOBAL_ACC_MASS, block_acc_profile_mass=BLOCK_ACC_MASS,
        ),
        development_validation=dict(
            rows=len(draws), effective_sample_size=float(1. / (norm @ norm)),
            max_normalized_weight=float(norm.max()), acc_coverage=diagnostics,
            inherited_tail_coverage=coverage(all_rows, global_weights, target, physical, logw),
            joint_acc_below_0_1_high_ast_draws=int(np.sum((physical[:, ACC] < .1) & (physical[:, AST] >= -11.5))),
            region_mass_below=[cdf(all_rows, global_weights, target, FP, cut) for cut in (-2.95, -2.8, -2.5)],
        ),
    )
