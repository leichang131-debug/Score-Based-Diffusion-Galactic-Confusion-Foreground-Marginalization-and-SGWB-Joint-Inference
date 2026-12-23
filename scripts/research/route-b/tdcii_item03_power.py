"""Pre-outcome directional precision and equivalence power for item 03.

Only archived development panels enter planning. The densely covariance-matched Gaussian
score has exactly zero expectation on either observation law. Subtract it with
coefficient one before estimation, keeping the estimand E[g_B] unchanged.
"""
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, t


REDO = Path("results/research/route-b/v191-step028-redo")
REDO_PHYSICAL = REDO / "physical.npz"
REDO_PREDICTIONS = REDO / "predictions.npz"
PRESSURE = Path("results/research/route-b/v191-step0210-pressure-development")
PRESSURE_PHYSICAL = PRESSURE / "physical.npz"
PRESSURE_LOCK = PRESSURE / "sample-size-lock.json"
PRESSURE_NAMES = ("low_acc_only", "high_shallow_ast_only", "acc_ast_overlap")
PRESSURE_HOLDOUT = dict(zip(PRESSURE_NAMES, (1, 2, 3), strict=True))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def variance_parts(rows, target_r):
    """Estimate two components and retain sample-mean variance as an upper envelope.

    Rows have shape center, paired realization, law, seed, direction.
    A *descriptive* moment estimate removes historical finite-repeat noise from
    the variance of center means. The planning SD instead retains all that noise
    and adds target-repeat variance, with no cancellation.
    """
    require(rows.ndim == 5 and rows.shape[0] >= 2 and rows.shape[1] >= 2
            and np.isfinite(rows).all(), "Source variance estimate has insufficient rows")
    r = rows.shape[1]
    mean = rows.mean(axis=1)
    between = mean.var(axis=0, ddof=1)
    within = rows.var(axis=1, ddof=1).mean(axis=0)
    latent_center = np.maximum(0., between - within/r)
    return dict(
        centers=rows.shape[0], paired_repeats=r, mean=mean.mean(axis=0),
        between_center_sd=np.sqrt(between), within_realization_sd=np.sqrt(within),
        deconvolved_center_sd=np.sqrt(latent_center),
        predicted_center_sd=np.sqrt(latent_center + within/target_r),
        conservative_center_sd=np.sqrt(between + within/target_r))


def select_development(theta, layer, name):
    if name in PRESSURE_HOLDOUT:
        index = PRESSURE_HOLDOUT[name]
    elif "face" in name:
        index = 14
    elif "peak" in name or "sound" in name or "sw_" in name:
        # The low-tail and neighbor screen can borrow the two archived paired
        # strata bracketing the registered -2.95 transition for its SD envelope.
        return np.isin(layer, (5, 6))
    elif "interior" in name or "control" in name:
        index = 0
    else:
        # All 48 holdouts include prior faces and spectral pressure. They are
        # used only for variance planning, never as a scored formal center.
        return np.ones(len(theta), dtype=bool)
    return layer == index


def sufficient_power(sd, n, critical, buffer, equivalence, half_width, bias):
    """Union-bound lower power for a sufficient event under a normal center law.

    The Student-t interval lies within the equivalence band if its buffered
    halfwidth is <= half_width and |mean| <= equivalence-half_width. The two
    probabilities follow from the normal/chi-square center model. Their failure
    probabilities are added, requiring no endpoint independence assumption.
    """
    sigma = np.asarray(sd, dtype=float)
    require(np.all(sigma > 0.), "Nonpositive forecast SD")
    width = critical*sigma/np.sqrt(n) + buffer
    precision_limit = ((half_width-buffer)*np.sqrt(n)/(critical*sigma))**2 * (n-1)
    fail_width = chi2.sf(precision_limit, n-1)
    radius = equivalence-half_width
    z_high = (radius-bias)*np.sqrt(n)/sigma
    z_low = (-radius-bias)*np.sqrt(n)/sigma
    fail_mean = norm.sf(z_high) + norm.cdf(z_low)
    fail = fail_width + fail_mean
    return width, fail


def plan(cfg):
    """Return deterministic sample-size evidence without drawing any RNG."""
    rule = cfg["statistics"]["direction"]
    halfwidth = rule["halfwidth"]
    equivalence = rule["equivalence"]
    alpha = rule["alpha"]
    power_min = rule["power_min"]
    buffer = rule["numeric_buffer"]
    repeats = cfg["design"]["repeats"]
    require((halfwidth, equivalence, alpha, power_min, buffer, repeats)
            == (.25, .5, .05, .8, .002, 32), "Directional precision or equivalence rules differ")
    with np.load(REDO_PHYSICAL, allow_pickle=False) as data:
        keep = data["partition"] == 2
        layer = data["layer"][keep]
        theta = data["theta"][keep]
        directions = data["directions"]
        valid = data["valid"][keep]
    with np.load(REDO_PREDICTIONS, allow_pickle=False) as data:
        names = list(data["model_names"])
        two = data["score"][names.index("B"), :, keep]
        dense = data["score"][names.index("D"), 0, keep]
        # NumPy advanced indexing puts the selected center axis ahead of seeds.
        contrast = two - dense[:, None]
    require(contrast.shape == (48,2,32,13) and valid.all() and directions.shape == (13,10),
            "Frozen redo development holdout must contain 48×16 valid pairs in 13 directions")
    contrast = contrast.reshape(48,2,16,2,13).transpose(0,2,3,1,4)
    reference = variance_parts(contrast, repeats)
    reference_faces = variance_parts(contrast[layer == 14], repeats)
    with np.load(PRESSURE_PHYSICAL, allow_pickle=False) as data:
        bins = data["stratum_index"]
        old_pressure = data["candidate_score"] - data["base_score"][...,None]
    require(old_pressure.shape == (192,32,2,2) and np.bincount(bins).tolist() == [64]*3,
            "Pressure development denominator mismatch")
    pressure = {
        name: variance_parts(old_pressure[bins==i][...,None], repeats)
        for i, name in enumerate(PRESSURE_NAMES)
    }

    strata = cfg["strata"]
    names = [row["name"] for row in strata]
    require(len(set(names)) == len(strata) and set(PRESSURE_NAMES).issubset(names),
            "Pressure coverage or duplicate stratum")
    family = 4 * sum(len(row["active_direction_indices"]) for row in strata)
    extrema = np.maximum(reference["conservative_center_sd"], reference_faces["conservative_center_sd"])
    hypotheses = (0.0, .125)
    planned_failures = np.zeros(len(hypotheses))
    results = []
    for row in strata:
        name, n = row["name"], row["centers"]
        active = np.asarray(row["active_direction_indices"], dtype=int)
        require(len(set(active)) == len(active) and active.min() >= 0 and active.max() < len(directions)
                and set(range(3)).issubset(active), f"Missing registered directions {name}")
        require(n == (256 if name in PRESSURE_NAMES else 64), f"Unexpected center allocation {name}")
        matching = select_development(theta, layer, name)
        require(np.count_nonzero(matching) >= 2, f"Insufficient descriptive development proxy {name}")
        local = variance_parts(contrast[matching], repeats)
        local_envelope = np.maximum(extrema, local["conservative_center_sd"])
        if name in pressure:
            local_envelope[..., 1] = np.maximum(local_envelope[..., 1],
                                                pressure[name]["conservative_center_sd"][..., 0])
        # An a priori factor-two envelope protects the translation from sparse
        # development strata and different finite-repeat denominators. This
        # cannot by itself certify the unknown new pressure-law variance.
        forecast = np.maximum(1e-8, 2*local_envelope[..., active])
        critical = float(t.isf(alpha/(2*family), n-1))
        results.append(dict(
            name=name, centers=n, pairs_per_center=repeats, active_direction_indices=active.tolist(),
            simultaneous_critical_t=critical, development_proxy_centers=int(matching.sum()),
            development_proxy_mean_by_law_seed_direction=local["mean"][...,active].tolist(),
            development_proxy_between_center_sd=local["between_center_sd"][...,active].tolist(),
            development_proxy_within_realization_sd=local["within_realization_sd"][...,active].tolist(),
            development_proxy_deconvolved_center_sd=local["deconvolved_center_sd"][...,active].tolist(),
            development_pressure_acc_ast_center_sd=(
                pressure[name]["conservative_center_sd"][...,0].tolist() if name in pressure else None),
            model_center_sd_bound_by_law_seed_direction=forecast.tolist(),
        ))
        for index, bias in enumerate(hypotheses):
            width, failure = sufficient_power(forecast, n, critical, buffer, equivalence, halfwidth, bias)
            planned_failures[index] += failure.sum()
        results[-1].update(
            maximum_projected_buffered_halfwidth=float(width.max()),
            projected_buffered_halfwidth_by_law_seed_direction=width.tolist())

    joint = np.maximum(0., 1. - planned_failures)
    max_width = max(row["maximum_projected_buffered_halfwidth"] for row in results)
    return dict(
        estimated_joint_equivalence_power_lower=joint.tolist(), scenario_bias_magnitude_nat_per_u=list(hypotheses),
        projected_buffered_halfwidth_max=max_width,
        design_power_passed=bool(np.all(joint >= power_min) and max_width <= halfwidth),
        family_size=family, family_alpha=alpha, tails_alpha_each=alpha/(2*family),
        estimator="E(g_B-g_D)=E(g_B) for E[y]=0 and Cov(y)=C(theta), coefficient exactly 1",
        uncertainty_model=("Conditional forecast under a normal center-mean model with SD bounded by twice "
                           "the maximum archived two-level envelope from same-stratum proxy, pooled 48 "
                           "development holdouts, pooled 20 prior faces, and archived 02.10 ACC–AST projections "
                           "where available. Conservatively retains observed finite-repeat noise in "
                           "center means and adds variance from target repeats. Union bound across all "
                           "scheduled stratum/law/seed/direction endpoints. No cross-endpoint independence "
                           "assumption. Fresh sample intervals still determine admission."),
        finite_population_variance_proxy_only=True, new_rng_opened=False, strata=results,
        total_centers=sum(row["centers"] for row in strata),
        total_G_P_pairs=repeats*sum(row["centers"] for row in strata),
        input_sha256={str(p):sha(p) for p in (REDO_PHYSICAL,REDO_PREDICTIONS,PRESSURE_PHYSICAL,PRESSURE_LOCK)},
    )
