"""Fit tail-aware, normalized Item 05 proposals in the prior-logit chart."""
from itertools import product
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp, softmax
from scipy.stats import t

from tdcii_item05_proposal import (
    component, draw_parts, evaluate, importance_fit, symmetric, weighted_geometry,
)

AST, FP, ALPHA2 = 6, 9, 5
AST_NODES = np.array([-5.35, -3.9, -2.8, -1.9, -1.05, -.35, .4, 1.05])
FP_NODES = logit([.012, .05, .128, .23, .50, .80, .965])
ALPHA2_NODES = (4.1, 6.4)


def widths(nodes):
    centers = (nodes[:-1] + nodes[1:]) / 2
    return np.diff(np.r_[nodes[0] - .8, centers, nodes[-1] + .8])


def profile(target, starts, axes, anchors, width):
    free = np.setdiff1d(np.arange(10), axes)
    starts = np.asarray(starts).copy()
    starts[:, axes] = anchors
    values, _ = evaluate(target.value_grad, starts)
    initial = starts[int(np.argmax(values))]
    origin = float(values.max())

    def objective(z):
        point = initial.copy()
        point[free] = z
        value, gradient = evaluate(target.value_grad, point)
        return origin - value[0], -gradient[0, free]

    result = minimize(objective, initial[free], jac=True, method="L-BFGS-B",
                      bounds=[(-10., 10.)] * len(free),
                      options={"maxiter": 45, "gtol": 7e-5, "ftol": 1e-10})
    if not np.isfinite(result.fun) or result.fun > 1e-8:
        raise ValueError("Coordinate profile worsened its initial target")
    center = initial.copy()
    center[free] = result.x
    h = .0125
    delta = h * np.eye(10)[free]
    value, gradient = evaluate(target.value_grad, np.vstack((center, center + delta, center - delta)))
    derivative = -(gradient[1:1 + len(free)] - gradient[1 + len(free):]) / (2 * h)
    eig, vec = np.linalg.eigh(symmetric(derivative[:, free]))
    covariance = (vec / np.maximum(eig, .10)) @ vec.T
    tilt = np.zeros((10, len(axes)))
    tilt[list(axes), :] = np.eye(len(axes))
    tilt[free, :] = -covariance @ derivative[:, axes]
    shape = np.zeros((10, 10))
    shape[np.ix_(free, free)] = 1.16 * covariance
    shape += (tilt * (.70 * width) ** 2) @ tilt.T
    mass = value[0] + .5 * np.linalg.slogdet(covariance)[1] + np.log(width).sum()
    return component(center, shape, 12), float(mass), {
        "fixed_axes": list(axes), "anchor_logits": list(anchors), "center": center.tolist(),
        "log_density": float(value[0]), "laplace_log_weight": float(mass),
        "converged": bool(result.success), "iterations": int(result.nit),
        "max_free_gradient": float(np.max(np.abs(result.jac))),
    }


def cdf(rows, weight, target, axis, value):
    z = logit((value - target.lower[axis]) / target.width[axis])
    return float(sum(w * t.cdf((z - p["center"][axis]) / np.sqrt(p["shape"][axis][axis]), p["df"])
                     for w, p in zip(weight, rows, strict=True)))


def coverage(rows, weight, target, physical, log_weights):
    groups = {}
    for name, axis, cut, upper in (
        ("ast_below_13_95", AST, -13.95, False),
        ("ast_below_13_9", AST, -13.90, False),
        ("ast_below_13_5", AST, -13.50, False),
        ("alpha2_above_5_725", ALPHA2, -5.725, True),
    ):
        select = physical[:, axis] > cut if upper else physical[:, axis] < cut
        p = cdf(rows, weight, target, axis, cut)
        local = softmax(log_weights[select]) if select.any() else np.array([])
        groups[name] = {
            "proposal_mass": 1. - p if upper else p, "draws": int(select.sum()),
            "importance_ess": float(1. / (local @ local)) if local.size else 0.,
            "log_target_minus_log_q_p95": float(np.quantile(log_weights[select], .95))
            if select.any() else None,
        }
    return groups


def choose_starts(target, points, values, mean, shape):
    physical = target.theta(points)
    groups = (
        (physical[:, FP] < -2.95) & (physical[:, AST] < -13.95),
        (physical[:, FP] < -2.95) & (physical[:, AST] >= -13.5),
        (physical[:, FP] > -2.5) & (physical[:, AST] >= -12.5),
        (physical[:, FP] > -2.5) & (physical[:, ALPHA2] > -5.725),
    )
    chosen = []
    for group in groups:
        ids = np.setdiff1d(np.flatnonzero(group), chosen)
        if not len(ids):
            raise ValueError("A prespecified demanding initial state is unrepresented")
        reference = points[chosen] if chosen else mean[None]
        distance = np.linalg.norm((points[ids, None] - reference) / np.sqrt(np.diag(shape)), axis=2)
        best = np.argmax(.35 * distance.min(axis=1) + values[ids] - values[ids].max())
        chosen.append(int(ids[best]))
    return points[chosen].tolist(), [
        {"index": idx, "logit_density": float(values[idx]), "log_fp": float(physical[idx, FP]),
         "log_Omega_ast": float(physical[idx, AST]), "alpha2": float(physical[idx, ALPHA2])}
        for idx in chosen
    ]


def fit(target, seed, *, importance_rows=3072):
    """Return a normalized mixture in the existing sampler and verifier schema."""
    begin = perf_counter()
    if (target.bounds.shape != (10, 2) or tuple(target.bounds[AST]) != (-14., -9.)
            or tuple(target.bounds[FP]) != (-3., -.5) or tuple(target.bounds[ALPHA2]) != (-6.2, -5.7)
            or importance_rows < 512):
        raise ValueError("This fit requires the frozen Item 05 prior and fit budget")

    injection = target.logits(target.truth)
    rows, masses, profiles = [], [], []
    grid = {}
    previous = injection
    ast_nodes = list(zip(AST_NODES, widths(AST_NODES), strict=True))
    fp_nodes = list(zip(FP_NODES, widths(FP_NODES), strict=True))
    for (i, (a, dw)), (j, (f, df)) in product(enumerate(ast_nodes), enumerate(fp_nodes)):
        adjacent = grid.get((i - 1, j), injection)
        row, mass, record = profile(target, [previous, adjacent, injection], (AST, FP),
                                    (a, f), np.array([dw, df]))
        previous = grid[i, j] = np.array(row["center"])
        rows.append(row)
        masses.append(mass)
        profiles.append(record)

    n_grid = len(rows)
    for i, j, gal in product((0, 2, 4, 6), (0, 3, 5), ALPHA2_NODES):
        a, dw = ast_nodes[i]
        f, df = fp_nodes[j]
        row, mass, record = profile(target, [grid[i, j], injection], (AST, FP, ALPHA2),
                                    (a, f, gal), np.array([dw, df, 1.8]))
        rows.append(row)
        masses.append(mass)
        profiles.append(record)

    masses = np.array(masses)
    grid_weight = softmax(masses[:n_grid])
    mean, shape = weighted_geometry(rows[:n_grid], grid_weight)
    defense = 1.8 * shape
    defense[FP, FP] += 2.
    defense[AST, AST] += 2.
    defense[ALPHA2, ALPHA2] += 1.
    rows.append(component(mean, defense, 5))
    # Positive floors protect every crossing and the Galactic upper tail.
    weight = np.r_[.79 * grid_weight + .11 / n_grid,
                   .06 * softmax(masses[n_grid:]) + .01 / (len(masses) - n_grid), .03]
    rng = np.random.default_rng(seed)
    fitted, update, receipt = importance_fit(rows, weight, importance_rows, rng, target.values)
    final = .65 * weight + .35 * update
    fitted[n_grid:] = rows[n_grid:]
    candidate, lq = draw_parts(fitted, final, max(1024, importance_rows // 2), rng)
    good = target.valid(candidate)
    candidate, lq = candidate[good], lq[:, good]
    logp = target.values(candidate)
    log_weights = logp - logsumexp(lq, axis=0)
    if len(candidate) < 512 or not np.isfinite(log_weights).all():
        raise ValueError("Invalid post-fit development candidates")
    iw = softmax(log_weights)
    centers = np.asarray([x["center"] for x in profiles])
    density = np.asarray([x["log_density"] for x in profiles])
    mean, covariance = weighted_geometry(fitted, final)
    starts, evidence = choose_starts(target, np.vstack((candidate, centers)), np.r_[logp, density],
                                     mean, covariance)
    return dict(
        method="AST/frequency and Galactic upper-tail profiles with regularized importance refinement",
        tail_mixture=dict(version=1, weights=final.tolist(), components=fitted),
        start_logits=starts, start_evidence=evidence, profiles=profiles,
        rng=dict(purpose="proposal-development-only", seed=int(seed)),
        center=mean.tolist(), covariance=covariance.tolist(), fit=receipt,
        development_validation=dict(
            rows=len(candidate), effective_sample_size=float(1. / (iw @ iw)),
            max_normalized_weight=float(iw.max()), ast_logit_nodes=AST_NODES.tolist(),
            peak_logit_nodes=FP_NODES.tolist(), alpha2_logit_nodes=list(ALPHA2_NODES),
            crossed_profile_components=n_grid, galactic_tail_components=len(masses) - n_grid,
            region_mass_below=[cdf(fitted, final, target, FP, x) for x in (-2.95, -2.8, -2.5)],
            tail_coverage=coverage(fitted, final, target, target.theta(candidate), log_weights),
        ),
        elapsed_seconds=perf_counter() - begin,
    )
