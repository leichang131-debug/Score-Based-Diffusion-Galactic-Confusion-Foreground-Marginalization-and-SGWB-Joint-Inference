"""Independent item 04 paired risk and absolute direction-equivalence statistics."""

from hashlib import sha256

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2, t


RISK_NAMES = ("P_ACC_AST", "P_NLL_per_dim", "G_NLL_per_dim")
LAW_NAMES = ("G", "P")
DIRECTION_NAMES = ("galactic", "acc_ast", "sound_wave")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _checked_array(data, key, shape):
    array = np.asarray(data[key])
    require(array.shape == shape and np.isfinite(array).all(), f"Incomplete or invalid {key}")
    return array


def _upper(values, tail):
    """Evaluate the ordinary linear percentile by order-statistic interpolation."""
    position = (1.0 - tail) * (len(values) - 1)
    left = int(position)
    ordered = np.sort(values, axis=0)
    return ordered[left] + (position - left) * (ordered[left + 1] - ordered[left])


def risk(cfg, data):
    """Recompute paired losses directly from raw model output, then bootstrap by center."""
    layers = cfg["risk_strata"]
    options = cfg["risk"]
    pairs = int(options["pairs"])
    sample_sizes = [int(row["centers"]) for row in layers]
    total = sum(sample_sizes)
    draws = int(options["bootstrap_draws"])
    alpha = float(options["alpha"])
    margins = np.asarray(options["margins"], dtype=float)
    allowance = np.asarray(options["allowance"], dtype=float)
    require(sample_sizes == [512, 256, 256, 256] and pairs == 32 and draws == 16000
            and alpha == .05 / 24 and np.array_equal(margins, [.25, .01, .01])
            and np.array_equal(allowance, [1e-5, 1e-8, 1e-8]), "Unregistered risk design")
    strata = _checked_array(data, "stratum_index", (total,))
    require(np.array_equal(strata, np.repeat(np.arange(4), sample_sizes)), "Incomplete or misordered risk strata")

    score_dimension = np.asarray(data["direction_teacher"]).shape[-1]
    require(score_dimension >= 3, "Required physical score directions are absent")
    directions = (total, pairs, 2, score_dimension)
    teacher = _checked_array(data, "direction_teacher", directions)
    dense = _checked_array(data, "direction_base_score", directions)
    learned = _checked_array(data, "direction_candidate_score", (*directions[:-1], 2, score_dimension))
    dense_log = _checked_array(data, "base_loglike", directions[:-1])
    learned_log = _checked_array(data, "candidate_loglike", (*directions[:-1], 2))
    stored = _checked_array(data, "physical", (total, pairs, 2, len(RISK_NAMES)))
    p_teacher = teacher[:, :, 1, 1]
    p_dense = dense[:, :, 1, 1]
    p_learned = learned[:, :, 1, :, 1]
    p_score = (p_learned - p_teacher[..., None]) ** 2 - (p_dense - p_teacher)[..., None] ** 2
    nll = (dense_log[..., None] - learned_log) / 60
    losses = np.stack((p_score, nll[:, :, 1], nll[:, :, 0]), axis=-1)
    check_error = float(np.max(np.abs(losses - stored)))
    require(check_error <= 1e-9, "Archived risk differs from jointly paired squared losses and normalized NLL")
    seed_center = losses.mean(axis=1)
    pooled_center = seed_center.mean(axis=1)

    offsets = np.r_[0, np.cumsum(sample_sizes)]
    detail = {"risk_center_by_seed": seed_center, "risk_center_pooled": pooled_center}
    result = []
    for i, row in enumerate(layers):
        size = sample_sizes[i]
        sl = slice(offsets[i], offsets[i + 1])
        center = pooled_center[sl]
        center_seed = seed_center[sl]
        bootstrap = np.random.Generator(np.random.PCG64(row["bootstrap_namespace"]))
        bank = bootstrap.integers(size, size=(draws, size), dtype=np.uint16)
        frame = np.column_stack((center, center_seed.reshape(size, -1)))
        samples = np.stack([frame[batch].mean(axis=1) for batch in np.array_split(bank, 125)]).reshape(draws, -1)
        upper = _upper(samples, alpha).reshape(3, 3) + allowance
        predicate = upper[0] <= margins
        mean = center.mean(axis=0)
        loss_influence = (center[:, 0] - mean[0]) ** 2
        leverage = int(np.argmax(loss_influence))
        denom = loss_influence.sum()
        loo = (size * mean[0] - center[:, 0]) / (size - 1)
        fingerprint = sha256(bank.astype("<u2", copy=False).tobytes()).hexdigest()
        result.append(dict(
            name=row["name"], centers=size, pairs=size * pairs, passed=bool(predicate.all()),
            mean=mean.tolist(), upper=upper[0].tolist(), gate=predicate.tolist(),
            mean_by_seed=center_seed.mean(axis=0).tolist(), upper_by_seed=upper[1:].tolist(),
            bootstrap_sha256=fingerprint, max_acc_ast_center_index=leverage,
            max_acc_ast_leverage=float(loss_influence[leverage] / denom) if denom else 0.,
            acc_ast_leave_one_center_mean_range=[float(loo.min()), float(loo.max())],
        ))
        detail[f"bootstrap_indices_{i}"] = bank

    return dict(
        passed=all(row["passed"] for row in result), risk_names=list(RISK_NAMES),
        centers=total, pairs=total * pairs, risk_family_size=4 * len(RISK_NAMES),
        alpha_one_sided=alpha, resamples_per_layer=draws, replayed_indices=draws * total,
        risk_margins=margins.tolist(), numerical_allowance=allowance.tolist(), strata=result,
        risk_raw_max_abs_replay_gap=check_error,
    ), detail


def _power(n, sd, critical, signal):
    """Integrate the conditional shifted-normal rejection probability."""
    if sd == 0.:
        return 1.
    noncentrality = signal * np.sqrt(n) / sd
    df = n - 1

    def two_tail_probability(quantile):
        x = critical * np.sqrt(chi2.ppf(quantile, df) / df)
        return ndtr(noncentrality - x) + ndtr(-noncentrality - x)

    value, quadrature_error = quad(two_tail_probability, 0., 1., epsabs=1e-9, limit=100)
    require(-1e-12 <= value <= 1 + 1e-12 and quadrature_error < 1e-7, "Noncentral t power quadrature failed")
    return float(np.clip(value, 0., 1.))


def lc3(cfg, data, ode_buffer=None):
    """Recalculate all absolute raw-score endpoints using the fine finite difference."""
    options = cfg["lc3"]
    n = int(options["pairs"])
    settings = (float(options[name]) for name in
                ("alpha", "equivalence", "halfwidth", "power_min", "numerical_budget"))
    alpha, equivalence, halfwidth, minimum_power, numerical_budget = settings
    require(n >= 4096 and (alpha, equivalence, halfwidth, minimum_power, numerical_budget)
            == (.05, .5, .25, .8, .05), "Unregistered LC3 design")
    cells = (4, n, 2, 3, 3)
    finite = _checked_array(data, "finite", (2, *cells))
    analytic = _checked_array(data, "analytic", cells)
    primary = finite[1, :, :, :, 1:]
    base = finite[1, :, :, :, 0]
    family = 4 * 2 * 2 * 3
    critical = float(t.isf(alpha / (2 * family), n - 1))
    estimate = primary.mean(axis=1)
    sd = primary.std(axis=1, ddof=1)
    standard_error = sd / np.sqrt(n)
    statistical_width = critical * standard_error
    fd_step = np.max(np.abs(finite[0, :, :, :, 1:] - primary), axis=1)
    fd_analytic = np.max(np.abs(analytic[:, :, :, 1:] - primary), axis=1)
    fd_budget = np.maximum(fd_step, fd_analytic)
    present = ode_buffer is not None
    pf_eps = np.broadcast_to(np.asarray(ode_buffer if present else 0., dtype=float), estimate.shape).copy()
    require(np.isfinite(pf_eps).all() and (pf_eps >= 0).all(), "Invalid LC3 probability-flow uncertainty")
    width = statistical_width + fd_budget + pf_eps
    lower, upper = estimate - width, estimate + width
    power = np.array([_power(n, v, critical, equivalence) for v in sd.flat]).reshape(sd.shape)
    numeric = (fd_budget <= numerical_budget) & (pf_eps <= numerical_budget) & present
    passed = numeric & (lower >= -equivalence) & (upper <= equivalence) & (width <= halfwidth) & (power >= minimum_power)
    dense_mean = base.mean(axis=1)
    correction = primary - base[..., None, :]

    details = dict(
        mean=estimate, sd=sd, standard_error=standard_error, statistical_halfwidth=statistical_width,
        halfstep_vs_fullstep_max=fd_step, analytic_vs_halfstep_max=fd_analytic, finite_difference_buffer=fd_budget,
        pf_buffer=pf_eps, buffered_halfwidth=width, lower=lower, upper=upper, observed_power=power,
        dense_mean=dense_mean,
        B_minus_D_mean=correction.mean(axis=1), B_minus_D_sd=correction.std(axis=1, ddof=1),
        numerical_pass=numeric, gates=passed,
    )
    rows = []
    for c, law, seed, direction in np.ndindex(passed.shape):
        at = (c, law, seed, direction)
        row = dict(center=c, law=LAW_NAMES[law], seed_index=seed,
                   direction=DIRECTION_NAMES[direction], n=n)
        for key, values in details.items():
            if key != "dense_mean":
                row[key] = values[at].item()
        row["dense_mean"] = float(dense_mean[c, law, direction])
        row["passed"] = bool(passed[at])
        if not numeric[at]:
            row["status"] = "numerical_budget_failed"
        elif lower[at] > equivalence or upper[at] < -equivalence:
            row["status"] = "failed_material_shift"
        elif passed[at]:
            row["status"] = "passed_equivalent"
        else:
            row["status"] = "insufficient_evidence"
        rows.append(row)
    return dict(
        passed=bool(passed.all()), required_tests=rows, family_size=family, n_per_center_law=n,
        pairs=4 * n, observations=8 * n, witnessed_probability_flow=present,
        one_tail_alpha=alpha / (2 * family), bonferroni_t=critical,
        worst_buffered_halfwidth=float(width.max()), largest_absolute_score_mean=float(np.abs(estimate).max()),
        weakest_power=float(power.min()), finite_difference_budget_max=float(fd_budget.max()),
        probability_flow_budget_max=float(pf_eps.max()), passed_tests=int(passed.sum()),
    ), details
