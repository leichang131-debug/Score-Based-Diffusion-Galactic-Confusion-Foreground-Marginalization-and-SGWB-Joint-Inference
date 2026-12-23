"""Plan pressure-cohort precision from paired development observations."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import beta, norm


NULLS = ("translated_boundary", "rare_center", "rare_realization", "combined")
ALTERNATIVES = ("empirical", "half_gap_to_margin")
STRATA = ("low_acc_only", "high_shallow_ast_only", "acc_ast_overlap")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_risks(path, n, repetitions):
    with np.load(path, allow_pickle=False) as panel:
        physical = panel["physical"]
        if physical.ndim == 4:
            field = next(name for name in ("stratum", "layer", "layer_index", "stratum_index")
                         if name in panel.files)
            labels = panel[field]
            require(labels.shape == (len(physical),), "Development layer assignment dimensions")
            physical = np.stack([physical[labels == layer] for layer in range(len(STRATA))])
    require(physical.shape == (len(STRATA), n, repetitions, 2, 3) and np.isfinite(physical).all(),
            "All fresh development centers, paired repeats, seeds and endpoints are required")
    return physical.mean(axis=3)


def percentile_slots(n, alpha):
    position = (n-1)*(1-alpha)
    first = int(position)
    return first, position-first


def registered_bank(rng, centers, repetitions):
    """A conditional Monte Carlo bank of ordinary whole-center bootstrap counts."""
    indices = rng.integers(centers, size=(repetitions, centers), dtype=np.uint16)
    counts = np.empty(indices.shape, dtype=np.float64)
    for start in range(0, repetitions, 256):
        draw = indices[start:start+256]
        labels = np.arange(len(draw), dtype=np.int64)[:, None]*centers
        counts[start:start+len(draw)] = np.bincount(
            (draw + labels).ravel(), minlength=len(draw)*centers).reshape(len(draw), centers)
    digest = sha256(indices.astype("<u2", copy=False).tobytes()).hexdigest()
    return counts, digest


def shock_columns(rng, shape, repetitions, policy):
    """Four null laws with exactly zero mean perturbation on the ACC–AST endpoint."""
    p = policy["center_probability"]
    q = policy["realization_probability"]
    q_cond = policy["combined_conditional_probability"]
    rare = rng.random(shape) < p
    cases = rng.random((*shape, repetitions))
    center = policy["center_size"] * (rare - p)
    single = policy["realization_size"] * ((cases < q).mean(axis=-1) - q)
    joint = policy["realization_size"] * (rare * (cases < q_cond).mean(axis=-1) - p*q_cond)
    return np.stack((np.zeros(shape), center, single, center + joint), axis=-1)


def precision(rows, risk_alpha, margins, allowance, repetitions):
    center_means = rows.mean(axis=1)
    observed_mean = center_means.mean(axis=0)
    center_var = center_means.var(axis=0, ddof=1)
    within_var = rows.var(axis=1, ddof=1).mean(axis=0)
    conservative_sd = np.sqrt(center_var + within_var/repetitions)
    inferred_sd = np.sqrt(np.maximum(center_var - within_var/rows.shape[1], 0)
                          + within_var/repetitions)
    gap = margins - observed_mean - allowance
    z = norm.ppf(1-risk_alpha)+norm.ppf(1-.2/(len(STRATA)*len(margins)))
    required = [int(np.ceil((z*s/d)**2)) if d > 0 else None for s,d in zip(conservative_sd,gap)]
    influence = (center_means - observed_mean)**2
    share = np.divide(influence.max(axis=0), influence.sum(axis=0), out=np.zeros_like(gap),
                      where=influence.sum(axis=0) > 0)
    return dict(development_mean=observed_mean.tolist(), between_observed_center_sd=np.sqrt(center_var).tolist(),
                within_pair_sd=np.sqrt(within_var).tolist(), planning_center_sd=conservative_sd.tolist(),
                within_noise_corrected_center_sd=inferred_sd.tolist(), gaussian_initial_center_count=required,
                highest_center_variance_share=share.tolist(), most_influential_center=influence.argmax(axis=0).tolist(),
                observed_center_min=center_means.min(axis=0).tolist(), observed_center_max=center_means.max(axis=0).tolist())


def trial_bounds(rows, centers, repeats, start, end, counts, rule, policy, seed, layer):
    """One hierarchical experiment. All endpoints share center and realization indices."""
    center_mean = rows.mean(axis=1)
    shape = (end-start,centers)
    start_rng = lambda tag: np.random.default_rng([seed,centers,layer,start,tag])
    index = start_rng(1).integers(len(rows), size=shape)
    pairs = start_rng(2).integers(rows.shape[1], size=(*shape,repeats))
    within = rows[index[...,None], pairs].mean(axis=2)-center_mean[index]
    # The empirical center means carry the original development noise. Retaining
    # it here makes the scenario deliberately more dispersed than the adjusted estimate.
    outer = center_mean[index]+within
    shocks = shock_columns(start_rng(3), shape, repeats, policy)
    expanded = np.concatenate((outer[...,:1]+shocks, outer[...,1:]), axis=-1)
    samples = (counts @ expanded.transpose(1,0,2).reshape(centers,-1))/centers
    q, frac = percentile_slots(len(samples), rule["risk_alpha"])
    low, high = np.partition(samples, (q,q+1), axis=0)[[q,q+1]]
    upper = (low+(high-low)*frac).reshape(end-start,6)
    upper = np.concatenate((upper[:,:4,None], np.broadcast_to(upper[:,None,4:], (end-start,4,2))), axis=2)
    return upper+np.asarray(rule["risk_allowance"])


def design(root, cfg):
    """Pick the smallest predeclared sample size passing every planning gate."""
    started = perf_counter()
    root = Path(root)
    power, rule = cfg["design_power"], cfg["statistics"]
    cohorts = power["candidate_counts"]
    width = power["batch_size"]
    outer, inner = power["outer_trials"], power["inner_resamples"]
    repeats = power["pairs_per_center"]
    require(cohorts == sorted(set(cohorts)) and cohorts and max(cohorts) < 65536 and inner >= 16000
            and 0 < width <= outer and outer >= 1024 and repeats > 0, "Registered planning denominators")
    n, r = power["development_centers_per_stratum"], power["development_pairs_per_center"]
    require(n > 1 and r > 1 and tuple(layer["name"] for layer in cfg["strata"]) == STRATA
            and all(layer["centers"] == n for layer in cfg["strata"]) and cfg["design"]["repeats"] == r,
            "Planning requires the signed strata, empirical centers and repeats")
    require(tuple(power["alternatives"]) == ALTERNATIVES and tuple(power["null_scenarios"]) == NULLS
            and power["weak_gap_fraction"] == .5 and power["family_false_pass_max"] == .05
            and power["joint_power_min"] == .80 and power["mc_alpha"] == .05, "Registered planning rules")
    require(rule["risk_alpha"] == .05/24 and rule["risk_margins"] == [.25,.01,.01]
            and rule["risk_allowance"] == [1e-5,1e-8,1e-8], "Frozen panel risk settings")
    seed = power["stream"]
    protected = {2612691904,2612691905,*range(2612693301,2612693308),
                 *range(2612693401,2612693408),*range(2612693501,2612693508)}
    protected.update(layer[key] for layer in cfg["strata"] for key in ("center_seed", "pair_seed"))
    protected.update(entry[key] for entry in cfg["formal_namespace_book"]
                     for key in ("center_seed", "pair_seed", "inference_seed"))
    require(seed not in protected and cfg["phase_policy"]["stage"] == "development"
            and not cfg["phase_policy"]["item_03_opened"], "Planning stream belongs to another phase")
    source = root/"physical.npz"
    rows = read_risks(source, n, r)
    m = np.asarray(rule["risk_margins"])
    allow = np.asarray(rule["risk_allowance"])
    shape = rows.mean(axis=(1,2))
    diagnostics = [precision(row, rule["risk_alpha"], m, allow, repeats) for row in rows]

    claims = len(cohorts)*(len(NULLS)+len(ALTERNATIVES))
    require(claims == power["mc_claims"], "Frozen Monte Carlo claim count")
    alpha = power["mc_alpha"]/claims
    events_null = np.zeros((len(cohorts),outer,len(NULLS)),dtype=bool)
    events_power = np.zeros((len(cohorts),outer,len(ALTERNATIVES)),dtype=bool)
    bounds = np.empty((len(cohorts),outer,len(STRATA),len(NULLS),3))
    reports = []
    for ci, centers in enumerate(cohorts):
        tick = perf_counter()
        report = dict(centers_per_stratum=centers, pairs_per_center=repeats)
        seeds = [np.random.default_rng([seed,centers,k,0]) for k in range(len(STRATA))]
        bank, hashes = zip(*(registered_bank(rng,centers,inner) for rng in seeds))
        draws_digest = sha256()
        for first in range(0, outer, width):
            last = min(first+width,outer)
            trial = np.stack([trial_bounds(rows[k],centers,repeats,first,last,counts,rule,
                                           power["stress_parameters"],seed,k) for k,counts in enumerate(bank)],axis=1)
            bounds[ci,first:last] = trial
            draws_digest.update(trial.astype("<f8",copy=False).tobytes())
            events_null[ci,first:last] = (trial <= shape[None,:,None,:]).any(axis=(1,3))
            base = trial[:,:,0]
            events_power[ci,first:last,0] = (base <= m).all(axis=(1,2))
            events_power[ci,first:last,1] = (base+.5*(m-shape) <= m).all(axis=(1,2))
        null = events_null[ci].sum(axis=0)
        success = events_power[ci].sum(axis=0)
        null_bar = np.where(null < outer, beta.ppf(1-alpha,null+1,outer-null),1.)
        power_bar = np.where(success > 0,beta.ppf(alpha,success,outer-success+1),0.)
        passed = bool((null_bar <= .05).all() and (power_bar >= .80).all())
        report.update(null_counts=null.tolist(), null_upper=null_bar.tolist(), joint_pass_counts=success.tolist(),
                      joint_power_lower=power_bar.tolist(), passed=passed, bootstrap_index_sha256=list(hashes),
                      outer_bounds_sha256=draws_digest.hexdigest(), seconds=perf_counter()-tick)
        reports.append(report)
        print(f"Pressure design N={centers}, R={repeats}, pass={passed}; "
              f"null upper max={max(null_bar):.4f}, minimum joint power={min(power_bar):.4f}",flush=True)
    selected = next((d["centers_per_stratum"] for d in reports if d["passed"]),None)
    events = root/"planning-events.npz"
    with events.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,null_events=events_null,joint_power=events_power,trial_bounds=bounds,
                            development_mean=shape,candidate_counts=np.asarray(cohorts),
                            trial_ids=np.arange(outer))
    events.with_suffix(".tmp").replace(events)
    result = dict(development_sha256=file_sha(source), design_implementation_sha256=file_sha(Path(__file__)),
                  development_centers_per_stratum=n, development_pairs_per_center=r, stratum_order=list(STRATA),
                  null_scenarios=list(NULLS), alternatives=list(ALTERNATIVES), exact_mc_alpha_each=alpha,
                  outer_trials=outer, inner_resamples=inner, seed=seed, selected_centers_per_stratum=selected,
                  power_planning_only=True, formal_stream_opened=False, reserved_stream_opened=False,
                  planning_events_sha256=file_sha(events), diagnostics=diagnostics, candidates=reports,
                  model=("Hierarchical paired empirical planning conditional on the observed development support "
                         "and one independent whole-center inner bootstrap bank per design/stratum. Outer centers "
                         "and within-center pairs independently resampled. Estimates retain center-mean noise "
                         "and add within-centered variation conservatively. The shifted nulls and power are "
                         "model-conditional, and every endpoint stays paired within a sampled observation."),
                  wall_seconds=perf_counter()-started)
    report = root/"planning.json"
    report.with_suffix(".tmp").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report.with_suffix(".tmp").replace(report)
    return result
