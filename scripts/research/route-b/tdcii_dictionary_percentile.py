"""Validate an eligible 02.9 size on an independent paired percentile pilot.

This development calculation uses only retained pilot arrays. It creates
neither formal 02.9 data nor any item 03 draws.
"""

import hashlib
from time import perf_counter

import numpy as np
from scipy.stats import beta, norm

FOURTH_ORIGINAL = np.array([0,1,4,5])
FOURTH_EXPANDED = np.arange(8)
RISK = np.arange(8,11)
PROBABILITIES = (1-.05/4, 1-.05/8, 1-.05/24)
THRESHOLDS = np.array([0.]*8+[.25,.01,.01])
NAMES = tuple(f"seed_{seed}_{name}" for seed in (1,2)
              for name in ("diagonal","mixed","projection_24","complete_tensor"))+(
                  "P_ACC_AST_risk","P_excess_nll_per_dim","G_excess_nll_per_dim")


def paired_bootstrap(rows, replicates, rng, digest):
    """Exact percentile means, sharing complete center indices across endpoints."""
    n = len(rows)
    samples = np.empty((replicates,rows.shape[1]))
    for start in range(0,replicates,256):
        k = min(256,replicates-start)
        index = rng.integers(n,size=(k,n),dtype=np.uint16)
        digest.update(index.astype("<u2",copy=False).tobytes())
        counts = np.bincount(
            (index+np.arange(k,dtype=np.int32)[:,None]*n).ravel(), minlength=k*n
        ).reshape(k,n)
        samples[start:start+k] = (counts @ rows)/n
    return (
        np.quantile(samples[:,FOURTH_ORIGINAL],PROBABILITIES[0],axis=0),
        np.quantile(samples[:,FOURTH_EXPANDED],PROBABILITIES[1],axis=0),
        np.quantile(samples[:,RISK],PROBABILITIES[2],axis=0),
    )


def _resample(rng, source, index, repetitions):
    replicates = rng.integers(source.shape[1], size=(len(index),repetitions))
    return source[index[:,None],replicates].mean(axis=1)


def _probe_leverage(fourth, physical, mixture, zero, numerical):
    values = np.column_stack((fourth,physical.mean(axis=1)))
    mix = mixture.mean(axis=1)
    baseline = zero.mean(axis=1)[:,None]
    margins = np.column_stack((mix-.1**2,mix-.7**2*baseline))
    ss_total = np.sum((values-values.mean(axis=0))**2,axis=0)
    worst_one = np.max((values.sum(axis=0)-values)/(len(values)-1),axis=0)+numerical
    worst_mix = np.max((margins.sum(axis=0)-margins)/(len(margins)-1),axis=0)
    fraction = np.divide(np.max((values-values.mean(axis=0))**2,axis=0),ss_total,
                         out=np.zeros_like(ss_total),where=ss_total>0.)
    return dict(max_loo=worst_one.tolist(), max_loo_mixture=worst_mix.tolist(),
                max_center_variance_fraction=fraction.tolist(),
                failed_endpoints=[name for name,upper,limit in zip(NAMES,worst_one,THRESHOLDS,strict=True)
                                  if upper>=limit],
                failed_mixture=np.flatnonzero(worst_mix>=0.).tolist())


def validate_percentile(inputs, suggested_size, policy, *, seconds_budget=None):
    """Use observed alternatives and centered nulls to test the exact final rule.

    Three endpoint-family rejection rates use an upper 95% simultaneous
    Clopper-Pearson bound. The joint alternative pass rate uses a lower Wilson
    bound at the same 0.05/4 Monte Carlo allocation. The alternative remains
    exactly as observed. Null translations keep paired residuals and leverage.
    """
    start = perf_counter()
    n = int(suggested_size["physical_centers"] if isinstance(suggested_size,dict) else suggested_size)
    if n not in policy["physical_sizes"]:
        raise ValueError("Did not nominate a frozen physical size")
    n_m = max(policy["mixture_min_centers"],(n+policy["mixture_divisor"]-1)//policy["mixture_divisor"])
    law4 = np.asarray(inputs["fourth"],dtype=float)
    physical = np.asarray(inputs["physical"],dtype=float)
    mixture = np.asarray(inputs["mixture"],dtype=float)
    zero = np.asarray(inputs["zero"],dtype=float)
    if (law4.shape != (len(physical),2,4) or physical.shape[2:]!=(2,3)
            or mixture.shape[2:]!=(2,) or zero.shape!=mixture.shape[:2]):
        raise ValueError("Malformed paired percentile pilot dimensions")
    if not all(np.isfinite(x).all() for x in (law4, physical,mixture,zero)) or np.min(mixture)<0 or np.min(zero)<0:
        raise ValueError("Invalid paired percentile pilot values")
    minima = (policy["minimum_development_physical_centers"],policy["minimum_development_physical_repeats"],
              policy["minimum_development_mixture_centers"],policy["minimum_development_mixture_repeats"])
    if np.any(np.asarray(physical.shape[:2]+mixture.shape[:2])<minima):
        raise ValueError("Exact percentile validation requires full pilot sizes")
    if policy["moment_bootstrap_draws"]<16000:
        raise ValueError("Formal resample budget must be at least 16000")
    law4 = law4.reshape(-1,8)
    physical = physical.mean(axis=2)
    mixtures = np.concatenate((mixture,zero[:,:,None]),axis=-1)
    numerical = np.r_[np.tile(policy["fourth_bias_allowance"],2),policy["physical_bias_allowance"]]
    influence = _probe_leverage(law4,physical,mixture,zero,numerical)
    source_mean = np.r_[law4.mean(axis=0),physical.mean(axis=(0,1))]
    shifts = THRESHOLDS-source_mean
    seed = policy["development_seed"]
    counts = policy["simulation_draws"]
    b = policy["moment_bootstrap_draws"]
    paired_rngs = [np.random.default_rng([seed,n,n_m,tag]) for tag in (3,4,5)]
    main_rng,mix_rng,bootstrap_rng = paired_rngs
    if influence["failed_endpoints"] or influence["failed_mixture"]:
        return dict(passed=False,phase="failed_leverage",physical_centers=n,mixture_centers=n_m,
                    required_joint_power=policy["required_joint_power"],leverage=influence,
                    seconds=perf_counter()-start)
    phys_digest = hashlib.sha256()
    mix_digest = hashlib.sha256()
    boot_digest = hashlib.sha256()
    original_null = np.zeros(4,dtype=int)
    expanded_null = np.zeros(8,dtype=int)
    risk_null = np.zeros(3,dtype=int)
    null_totals = np.zeros(3,dtype=int)
    success = np.zeros(4,dtype=int)
    joint = 0
    for completed in range(counts):
        if seconds_budget is not None and perf_counter()-start >= seconds_budget:
            return dict(passed=False,phase="budget_exhausted",physical_centers=n,mixture_centers=n_m,
                        planned_outer_draws=counts,completed_outer_draws=completed,
                        required_joint_power=policy["required_joint_power"],leverage=influence,
                        paired_center_index_sha256=phys_digest.hexdigest(),
                        mixture_center_index_sha256=mix_digest.hexdigest(),
                        bootstrap_index_sha256=boot_digest.hexdigest(),seconds=perf_counter()-start)
        index = main_rng.integers(len(law4),size=n)
        m_index = mix_rng.integers(len(mixtures),size=n_m)
        phys_digest.update(index.astype("<i8").tobytes())
        mix_digest.update(m_index.astype("<i8").tobytes())
        values = np.column_stack((law4[index],_resample(main_rng,physical,index,policy["physical_repeats"])))
        upper4,upper8,upperrisk = paired_bootstrap(values,b,bootstrap_rng,boot_digest)
        upper4 += numerical[FOURTH_ORIGINAL]
        upper8 += numerical[FOURTH_EXPANDED]
        upperrisk += numerical[RISK]
        error = _resample(mix_rng,mixtures,m_index,policy["mixture_repeats"]).mean(axis=0)
        passes = [np.all(upper4<=0.),np.all(upper8<=0.) and np.all(upper8[[3,7]]<0.),
                  np.all(upperrisk<=THRESHOLDS[RISK]),
                  np.all(error[:2]<=min(.1**2,.7**2*error[2]))]
        nulls = (upper4+shifts[FOURTH_ORIGINAL]<=0., upper8+shifts[FOURTH_EXPANDED]<=0.,
                 upperrisk+shifts[RISK]<=THRESHOLDS[RISK])
        nulls[1][[3,7]] = (upper8+shifts[FOURTH_EXPANDED])[[3,7]]<0.
        original_null += nulls[0]
        expanded_null += nulls[1]
        risk_null += nulls[2]
        null_totals += [np.any(row) for row in nulls]
        success += passes
        joint += int(all(passes))
    mc_alpha = .05/4
    null_upper = np.ones(len(null_totals))
    ext = null_totals<counts
    null_upper[ext] = beta.ppf(1-mc_alpha,null_totals[ext]+1,counts-null_totals[ext])
    point = joint/counts
    z = norm.ppf(1-mc_alpha)
    a = z*z/counts
    lower = (point+.5*a-z*np.sqrt((point*(1-point)+.25*a)/counts))/(1+a)
    passed = np.max(null_upper)<=.05 and lower>=policy["required_joint_power"]
    return dict(passed=bool(passed),phase="exact_paired_percentile",
                physical_centers=n,mixture_centers=n_m,bootstrap_draws_per_trial=b,
                outer_draws=counts,proposed_coverage=.95,mc_family_alpha=.05,
                success_count=success.tolist(),joint_success_count=joint,joint_pass_point=point,
                joint_pass_mc_lower=float(lower), required_joint_power=policy["required_joint_power"],
                null_family_rejections=null_totals.tolist(),null_family_mc_upper=null_upper.tolist(),
                endpoint_null_counts=dict(original=original_null.tolist(),expanded=expanded_null.tolist(),
                                          risk=risk_null.tolist()),
                development_stream_suffixes=[3,4,5],
                paired_center_index_sha256=phys_digest.hexdigest(),
                mixture_center_index_sha256=mix_digest.hexdigest(),
                bootstrap_index_sha256=boot_digest.hexdigest(),
                leverage=influence,seconds=perf_counter()-start)
