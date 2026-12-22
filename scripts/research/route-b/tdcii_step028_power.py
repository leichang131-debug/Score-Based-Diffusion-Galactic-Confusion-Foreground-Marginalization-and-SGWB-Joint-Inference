"""Development-only sample-size lock for the v1.9.1 item 02.9 paired screen."""

import hashlib

import numpy as np
from scipy.stats import norm, t

PHYSICAL = ("P_ACC_AST_risk", "P_excess_nll_per_dim", "G_excess_nll_per_dim")
FOURTH = ("diagonal", "mixed", "projection_24", "complete_tensor")
RISK_LIMITS = np.array([.25, .01, .01])
MIXTURE_ABS_SQ = .1**2
MIXTURE_RATIO_SQ = .7**2
MOMENT_ALPHA = .05 / 8
ORIGINAL_ALPHA = .05 / 4
RISK_ALPHA = .05 / 24
RESERVED_TAGS = (2612691904, 2612691905)


def _array(value, trailing, leading, label):
    values = np.asarray(value, dtype=np.float64)
    if (values.ndim != leading + len(trailing) or values.shape[leading:] != trailing
            or not values.size or not np.isfinite(values).all()):
        raise ValueError(f"Unexpected statistic axes or nonfinite input for {label}: {values.shape}")
    return values


def _check_policy(policy):
    sizes = list(policy["physical_sizes"])
    if (not sizes or sizes != sorted(set(sizes)) or sizes[0] < 2 or sizes[-1] > 1024
            or any(type(n) is not int for n in sizes)):
        raise ValueError("Expected an increasing integer size grid up to 1024 centers")
    for name in ("physical_repeats", "mixture_repeats", "mixture_min_centers", "mixture_divisor"):
        if type(policy[name]) is not int or policy[name] < 1:
            raise ValueError(f"Invalid integer policy field: {name}")
    if policy["simulation_draws"] not in (1024, 2048) or policy["moment_bootstrap_draws"] < 16000:
        raise ValueError("Invalid development simulation or formal rebootstrap budget")
    if policy["development_seed"] in RESERVED_TAGS or type(policy["development_seed"]) is not int:
        raise ValueError("Expected a separate preregistered development seed")
    if policy["required_joint_power"] != .80:
        raise ValueError("The joint planning criterion is 80%")
    fourth = _array(policy["fourth_bias_allowance"], (4,), 0, "fourth numerical allowance")
    physical = _array(policy["physical_bias_allowance"], (3,), 0, "risk numerical allowance")
    if np.any(fourth < 0) or np.any(physical < 0):
        raise ValueError("Numerical allowances must be nonnegative")
    return np.tile(fourth, 2), physical


def _variance(rows):
    """Use both center averages and realization variance under matched indices."""
    repetitions = rows.shape[1]
    within = rows.var(axis=1, ddof=1).mean(axis=0)
    center = rows.mean(axis=1).var(axis=0, ddof=1)
    between = np.maximum(0., center - within / repetitions)
    return dict(between=between.tolist(), within=within.tolist(), observed_center_mean=center.tolist())


def _gaps(values, names, ceiling, allowance, confidence):
    means = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    upper = means + t.ppf(confidence, len(values)-1)*sd/np.sqrt(len(values)) + allowance
    centered = (values-means)**2
    idx = np.argsort(-centered, axis=0, kind="stable")[:5]
    top5 = np.take_along_axis(centered, idx, axis=0).sum(axis=0)
    total_sq = centered.sum(axis=0)
    concentration = np.divide(top5, total_sq, out=np.zeros_like(top5), where=total_sq > 0)
    leave_one = (values.sum(axis=0)[None]-values) / (len(values)-1)
    pass_loo = (leave_one+allowance < ceiling) != (means+allowance < ceiling)
    return [
        dict(endpoint=name, estimate=float(means[i]), ceiling=float(ceiling[i]),
             numerical_allowance=float(allowance[i]), development_upper=float(upper[i]),
             credible_gap=float(ceiling[i]-upper[i]), center_sd=float(sd[i]),
             top5_center_variance_fraction=float(concentration[i]),
             top5_center_rows=idx[:, i].tolist(),
             leave_one_min=float(leave_one[:, i].min()), leave_one_max=float(leave_one[:, i].max()),
             leave_one_changes_point_decision=bool(np.any(pass_loo[:, i])))
        for i, name in enumerate(names)
    ]


def _normal_n(means, ceiling, sd, quantile, bound):
    gap = ceiling-means-bound
    required = np.full(np.shape(gap), np.inf)
    np.divide((quantile + norm.ppf(.80))*sd, gap, out=required, where=gap > 0)
    return [int(np.ceil(x*x)) if np.isfinite(x) else None for x in required]


def _resample_centers(rng, values, ids, repetitions):
    """Reuse trial center and realization indices within the paired vector."""
    sums = np.zeros((*ids.shape, values.shape[-1]), dtype=np.float64)
    for _ in range(repetitions):
        draw = rng.integers(values.shape[1], size=ids.shape)
        sums += values[ids, draw]
    return sums / repetitions


def _trial_upper(values, quantile, bound):
    return values.mean(axis=1) + quantile * values.std(axis=1, ddof=1)/np.sqrt(values.shape[1]) + bound


def _wilson_lower(successes, total):
    fraction = successes/total
    z = norm.ppf(.95)
    zd = z*z/total
    return float((fraction+.5*zd-z*np.sqrt(fraction*(1-fraction)/total+zd/(4*total))) / (1+zd))


def _simulations(n, nm, fourth, physical, mix, policy, fourth_bound, phys_bound, tie):
    draws = policy["simulation_draws"]
    pr, mr = policy["physical_repeats"], policy["mixture_repeats"]
    rng = np.random.default_rng([policy["development_seed"], n, nm, 1])
    rng_m = np.random.default_rng([policy["development_seed"], n, nm, 2])
    mask = [0, 1, 4, 5]
    m4_q = t.ppf(1-ORIGINAL_ALPHA, n-1)
    m8_q = t.ppf(1-MOMENT_ALPHA, n-1)
    risk_q = t.ppf(1-RISK_ALPHA, n-1)
    passes = np.zeros(4+8+3+2, dtype=np.int64)
    joint, physical_joint, mixture_joint = 0, 0, 0
    moment_null = np.zeros(8, dtype=np.int64)
    risk_null = np.zeros(3, dtype=np.int64)
    risk_family_null, moment_family_null = 0, 0
    moment_mean = fourth.mean(axis=0)
    risk_mean = physical.mean(axis=(0, 1))
    trace = hashlib.sha256()
    for start in range(0, draws, 32):
        count = min(32, draws-start)
        ix = rng.integers(len(fourth), size=(count, n))
        im = rng_m.integers(len(mix), size=(count, nm))
        trace.update(np.ascontiguousarray(ix, dtype="<i8"))
        trace.update(np.ascontiguousarray(im, dtype="<i8"))
        m = fourth[ix]
        physical_means = _resample_centers(rng, physical, ix, pr)
        mix_means = _resample_centers(rng_m, mix, im, mr).mean(axis=1)
        upper4 = _trial_upper(m[:, :, mask], m4_q, fourth_bound[mask])
        upper8 = _trial_upper(m, m8_q, fourth_bound)
        upper_risk = _trial_upper(physical_means, risk_q, phys_bound)
        original = (upper4 <= 0) | tie[mask]
        revised = (upper8 <= 0) | tie
        revised[:, [3, 7]] = upper8[:, [3, 7]] < 0
        risk = upper_risk <= RISK_LIMITS
        synthetic = mix_means[:, :2] <= np.minimum(MIXTURE_ABS_SQ, MIXTURE_RATIO_SQ*mix_means[:, 2, None])
        joint_p = original.all(axis=1) & revised.all(axis=1) & risk.all(axis=1)
        joint_m = synthetic.all(axis=1)
        passes += np.column_stack((original, revised, risk, synthetic)).sum(axis=0)
        joint += np.count_nonzero(joint_p & joint_m)
        physical_joint += np.count_nonzero(joint_p)
        mixture_joint += np.count_nonzero(joint_m)

        # Centered at each null boundary to check the planning approximation only.
        null_m8 = (upper8-moment_mean) < 0
        null_m8[:, tie] = False
        null_risk = (upper_risk-risk_mean) < 0
        moment_null += null_m8.sum(axis=0)
        risk_null += null_risk.sum(axis=0)
        moment_family_null += np.count_nonzero(null_m8.any(axis=1))
        risk_family_null += np.count_nonzero(null_risk.any(axis=1))
    marginal = (passes/draws).tolist()
    return {
        "physical_centers": n, "physical_repeats_per_law": pr, "mixture_centers": nm, "mixture_repeats": mr,
        "simulated_trials": draws, "paired_center_index_sha256": trace.hexdigest(),
        "original_fourth_marginal_power": marginal[:4], "expanded_fourth_marginal_power": marginal[4:12],
        "risk_marginal_power": marginal[12:15], "mixture_marginal_power": marginal[15:17],
        "physical_joint_passes": physical_joint, "mixture_joint_passes": mixture_joint,
        "all_joint_passes": joint, "joint_power_point": joint/draws,
        "joint_power_wilson_lower_one_sided95": _wilson_lower(joint, draws),
        "development_null_calibration": {
            "expanded_fourth_endpoint_false_pass": (moment_null/draws).tolist(),
            "expanded_fourth_any_false_pass": moment_family_null/draws,
            "risk_endpoint_false_pass": (risk_null/draws).tolist(),
            "risk_any_false_pass": risk_family_null/draws,
        },
    }


def screening_plan(fourth, physical, mixture, zero, policy):
    """Lock 02.9's independent sample size with preregistered development data only.

    Shapes are (center, seed, 4) for fourth order, (center, paired realization,
    seed, 3) for the physical panel, (mixture center, P realization, seed) for
    mixture squared pair errors, and (mixture center, P realization) for zero
    residual baseline squared pair errors. Equally average squared near/far
    pair errors per realization before passing in the latter two.
    """
    fourth_bound, phys_bound = _check_policy(policy)
    fourth = _array(fourth, (2, 4), 1, "fourth excess").reshape(-1, 8)
    physical = _array(physical, (2, 3), 2, "paired physical risks")
    mixture = _array(mixture, (2,), 2, "mixture squared errors")
    zero = _array(zero, (), 2, "zero-residual mixture squared errors")
    if len(fourth) != len(physical) or mixture.shape[:2] != zero.shape or np.min(mixture) < 0 or np.min(zero) < 0:
        raise ValueError("Mismatched or invalid paired pilot inputs")
    if min(physical.shape[:2]+mixture.shape[:2]) < 2:
        raise ValueError("At least two pilot centers and realizations are needed per cohort")
    pooled = physical.mean(axis=2)
    raw_mix = np.concatenate((mixture, zero[..., None]), axis=-1)
    mix_diff = np.concatenate((mixture-MIXTURE_ABS_SQ, mixture-MIXTURE_RATIO_SQ*zero[..., None]), axis=-1)
    conf = float(policy.get("planning_gap_confidence", .90))
    if not (.50 < conf < 1):
        raise ValueError("Planning gap confidence must be fixed above one half")
    tie = np.asarray(policy.get("fourth_exact_tie", np.zeros((2, 4), dtype=bool)))
    if tie.shape != (2, 4) or tie.dtype != bool or np.any(tie[:, 3]):
        raise ValueError("The complete tensor must have strict improvement for both seeds")
    tie = tie.ravel()
    if np.any(fourth[:, tie] != 0) or np.any(fourth_bound[tie] != 0):
        raise ValueError("An analytical tie requires exact zero loss and numerical allowance")
    mt_names = [f"seed_{j}_{k}" for j in (1, 2) for k in FOURTH]
    mx_names = ("mixture_abs_seed_1", "mixture_abs_seed_2", "mixture_ratio_seed_1", "mixture_ratio_seed_2")
    leverage = (_gaps(fourth, mt_names, np.zeros(8), fourth_bound, conf)
                + _gaps(pooled.mean(axis=1), PHYSICAL, RISK_LIMITS, phys_bound, conf)
                + _gaps(mix_diff.mean(axis=1), mx_names, np.zeros(4), np.zeros(4), conf))
    live = [row for i, row in enumerate(leverage) if i >= 8 or not tie[i]]
    credible = all(row["credible_gap"] > 0 for row in live)
    few = (len(fourth) < policy.get("minimum_development_physical_centers", 64)
           or physical.shape[1] < policy.get("minimum_development_physical_repeats", 16)
           or len(mixture) < policy.get("minimum_development_mixture_centers", 32)
           or mixture.shape[1] < policy.get("minimum_development_mixture_repeats", 16))
    pv = _variance(pooled)
    mv = _variance(mix_diff)
    plans = []
    sample = None
    for size in policy["physical_sizes"]:
        nm = max(policy["mixture_min_centers"], (size+policy["mixture_divisor"]-1)//policy["mixture_divisor"])
        plan = _simulations(size, nm, fourth, pooled, raw_mix, policy, fourth_bound, phys_bound, tie)
        if (sample is None and not few and credible
                and plan["joint_power_wilson_lower_one_sided95"] >= policy["required_joint_power"]):
            sample = {k: plan[k] for k in ("physical_centers", "physical_repeats_per_law",
                                           "mixture_centers", "mixture_repeats",
                                           "joint_power_wilson_lower_one_sided95")}
            sample["bootstrap_resamples"] = policy["moment_bootstrap_draws"]
        plans.append(plan)
    nmax = plans[-1]["physical_centers"]
    nmmax = plans[-1]["mixture_centers"]
    sd4 = fourth.std(axis=0, ddof=1)
    sdp = np.sqrt(np.add(pv["between"], np.asarray(pv["within"])/policy["physical_repeats"]))
    sdm = np.sqrt(np.add(mv["between"], np.asarray(mv["within"])/policy["mixture_repeats"]))
    z80 = norm.ppf(.8)
    qm, qp = norm.ppf(1-MOMENT_ALPHA), norm.ppf(1-RISK_ALPHA)
    return {
        "schema": "tdcii-v191-02.8-development-resampling-power-v1", "pass": sample is not None,
        "sample_lock": sample,
        "plausibility": {
            "development_center_and_replicate_minima_pass": not few,
            "positive_development_gap_for_every_nontie_endpoint": bool(credible),
            "blocking_endpoints": [x["endpoint"] for x in live if x["credible_gap"] <= 0],
            "planning_gap_confidence_pointwise": conf,
        },
        "development_shape": {
            "physical_centers": len(fourth), "physical_repeats": physical.shape[1],
            "mixture_centers": len(mixture), "mixture_repeats": mixture.shape[1],
        },
        "formal_rules": {
            "original_fourth_4_one_sided_tail": ORIGINAL_ALPHA, "expanded_fourth_8_one_sided_tail": MOMENT_ALPHA,
            "both_complete_tensor_uppers_strictly_negative": True, "risk_24_one_sided_tail": RISK_ALPHA,
            "risk_upper_limits": dict(zip(PHYSICAL, RISK_LIMITS.tolist(), strict=True)),
            "mixture_max_abs_rmse_nat": .1, "mixture_max_rmse_ratio_to_D": .7,
            "exact_tie_mask": tie.reshape(2, 4).tolist(), "bootstrap_resamples": policy["moment_bootstrap_draws"],
            "paired_center_index_shared_across_seed_and_family": True,
        },
        "physical_seed_means": {
            f"seed_{i+1}": dict(zip(PHYSICAL, physical[:, :, i].mean(axis=(0, 1)).tolist(), strict=True))
            for i in range(2)
        },
        "development_mixture": {
            "seed_rmse_nat": np.sqrt(mixture.mean(axis=(0, 1))).tolist(),
            "zero_residual_rmse_nat": float(np.sqrt(zero.mean())),
            "applicable_rmse_ceiling_nat": float(min(.1, .7*np.sqrt(zero.mean()))),
        },
        "high_leverage": leverage,
        "variance_decomposition": {
            "physical_risk": {"names": list(PHYSICAL), **pv},
            "mixture_margin_squared_error": {"names": list(mx_names), **mv},
        },
        "marginal_size_normal_approx": {
            "expanded_fourth": _normal_n(fourth.mean(axis=0), np.zeros(8), sd4, qm, fourth_bound),
            "physical_risk": _normal_n(pooled.mean(axis=(0,1)), RISK_LIMITS, sdp, qp, phys_bound),
        },
        "marginal_detectable_gap_at_maximum": {
            "n_physical": nmax, "n_mixture": nmmax,
            "expanded_moment": ((qm+z80)*sd4/np.sqrt(nmax)+fourth_bound).tolist(),
            "physical_risk": ((qp+z80)*sdp/np.sqrt(nmax)+phys_bound).tolist(),
            "mixture_squared_error_margin": (z80*sdm/np.sqrt(nmmax)).tolist(),
        },
        "plans": plans,
        "assumptions": [
            "Compute conditional on the unchanged catalogue and independent development centers.",
            "Empirical two-level draws use the observed means. No favorable effect shift enters power.",
            "Shared outer draws retain moment, risk and seed dependence. Shared inner draws retain realization pairing.",
            "Use an independent two-level mixture draw and the exact RMSE gate.",
            "The noisy pilot center means conservatively double-count some within-center variance in empirical power.",
            "Student planning bounds approximate formal center bootstrap bounds. Shifted-null trials diagnose planning coverage.",
            "Sample-size admission opens only a future independently generated 02.9 cohort.",
        ],
    }


def verify_power_contract(policy):
    """Exercise directional signs, paired variance and the first-eligible rule."""
    # All fixtures are deterministic and use no physical inputs or reserve.
    contrast = np.linspace(-.3, -.1, 64)[:, None, None] * np.ones((64, 2, 4))
    common = np.linspace(-.001, .001, 64)[:, None, None, None]
    replicate = np.linspace(-.004, .004, 16)[None, :, None, None]
    risk = (common + replicate) * np.ones((64, 16, 2, 3))
    mse = np.linspace(.001, .002, 32)[:, None, None] * np.ones((32, 16, 2))
    zero = np.full((32, 16), .009)
    fixture_policy = {**policy, "physical_sizes": policy["physical_sizes"][:1]}
    eligible = screening_plan(contrast, risk, mse, zero, fixture_policy)
    if not eligible["pass"] or eligible["sample_lock"]["physical_centers"] != policy["physical_sizes"][0]:
        raise AssertionError("A strict, well-powered paired toy panel failed admission")
    if eligible["plans"][0]["all_joint_passes"] != fixture_policy["simulation_draws"]:
        raise AssertionError("Exact toy pass count")
    moments = eligible["variance_decomposition"]["physical_risk"]
    within = np.full(3, np.var(replicate, ddof=1))
    observed = np.full(3, np.var(common, ddof=1))
    np.testing.assert_allclose(moments["within"], within, atol=1e-18, rtol=0)
    np.testing.assert_allclose(moments["observed_center_mean"], observed, atol=1e-18, rtol=0)
    np.testing.assert_allclose(moments["between"], np.maximum(0., observed-within/16), atol=1e-18, rtol=0)

    anti = np.concatenate((risk[:, :, :1], -risk[:, :, :1]), axis=2)
    paired_zero = _variance(anti.mean(axis=2))
    np.testing.assert_array_equal(paired_zero["within"], 0.)
    np.testing.assert_array_equal(paired_zero["between"], 0.)

    contrast[:, 1, 3] = 0.
    mse[:, :, 0] = .02
    ineligible = screening_plan(contrast, risk, mse, zero, fixture_policy)
    expected = {"seed_2_complete_tensor", "mixture_abs_seed_1", "mixture_ratio_seed_1"}
    if (ineligible["pass"] or ineligible["sample_lock"] is not None
            or set(ineligible["plausibility"]["blocking_endpoints"]) != expected
            or ineligible["plans"][0]["all_joint_passes"] != 0):
        raise AssertionError("A failed strict tensor or mixture gate incorrectly granted admission")
    return {
        "passed": True,
        "deterministic_successful_fixture_joint_count": eligible["plans"][0]["all_joint_passes"],
        "paired_equal_and_opposite_seed_within_and_between_variance": paired_zero,
        "failed_fixture_blocking_endpoints": sorted(expected),
    }
