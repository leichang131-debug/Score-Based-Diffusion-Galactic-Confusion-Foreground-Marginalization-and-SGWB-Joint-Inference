"""Compare registered 02.8 calibration designs on the development A pool only."""

from pathlib import Path
import hashlib
import json
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.stats import beta


ORIGINAL_MOMENTS = np.array([0, 1, 4, 5])
FULL_TENSORS = np.array([3, 7])
NULL_SCENARIOS = ("translated_boundary", "rare_center", "rare_realization", "combined")
ENDPOINT_GROUPS = ("fourth_original", "fourth_expanded", "physical_risk")
ALTERNATIVES = ("observed_gap", "half_gap")


def _read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as source:
        return {key:source[key] for key in (source.files if keys is None else keys)}


def _sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _digest(rows, index):
    rows.update(index.astype("<u2", copy=False).tobytes())


def _mix_contrasts(mixture, zero, rule):
    return np.concatenate((mixture - rule["abs_rmse"]**2,
                           mixture - rule["ratio"]**2 * zero[..., None]), axis=-1)


def _stress_shifts(n, r, stress, rare_center, rare_real):
    """Give each structured shock law known zero unconditional mean.

    Shared center event and uniform lower-level source produce nested R cases.
    """
    p, q, q_at_center = (stress[k] for k in
                         ("center_probability", "realization_probability", "combined_conditional_probability"))
    a, b = stress["center_size"], stress["realization_size"]
    center = a * (rare_center.astype(float) - p)
    realization = b * ((rare_real[:, :r] < q).mean(axis=1) - q)
    combined = b * (np.where(rare_center, (rare_real[:, :r] < q_at_center).mean(axis=1), 0.) - p*q_at_center)
    return np.column_stack((np.zeros(n), center, realization, center + combined))


def _inner_draws(rng, digest, values, iterations):
    """Bootstrap over independent outer centers, sharing indices across all columns."""
    blocks = 256
    n = len(values)
    samples = np.empty((iterations, values.shape[1]))
    labels = np.arange(blocks, dtype=np.int32)[:, None] * n
    for start in range(0, iterations, blocks):
        batch = min(blocks, iterations-start)
        ids = rng.integers(n, size=(batch,n), dtype=np.uint16)
        _digest(digest, ids)
        count = np.bincount((ids + labels[:batch]).ravel(), minlength=batch*n).reshape(batch,n)
        samples[start:start+batch] = (count @ values) / n
    return samples


def _studentized_upper(value, first, second, alpha):
    """Fail closed for a zero or numerically degenerate non-exact standard error."""
    n = len(value)
    mean = value.mean(axis=0)
    observed_se = value.std(axis=0,ddof=1)/np.sqrt(n)
    var = second - first**2
    floor = 64*np.finfo(float).eps * np.maximum(abs(second),first**2)
    bad = (var <= floor).any(axis=0) | (observed_se <= 0)
    se_star = np.sqrt(np.maximum(var,floor)/(n-1))
    with np.errstate(divide="ignore",invalid="ignore"):
        statistic = (first-mean)/se_star
        if bad.any():
            statistic[:,bad] = 0.
    upper = mean - np.quantile(statistic,alpha,axis=0)*observed_se
    return np.where(bad,np.inf,upper), bad


def _upper_count(count, denominator, alpha):
    return np.where(count >= denominator,1.,beta.ppf(1-alpha,count+1,denominator-count))


def _lower_count(count, denominator, alpha):
    return np.where(count <= 0,0.,beta.ppf(alpha,count,denominator-count+1))


def _parts(cfg):
    raw = cfg["statistics"]
    required = {"centers", "repeats", "methods", "outer_draws", "bootstrap_draws",
                "family_false_pass_max", "joint_power_min", "risk_alpha", "fourth_original_alpha",
                "fourth_expanded_alpha", "risk_margins", "risk_allowance", "fourth_allowance",
                "weak_alt_gap_fraction", "mixture_rule", "stress_parameters", "null_scenarios", "mc_alpha"}
    if not required <= raw.keys():
        raise ValueError(f"Unregistered comparison fields {sorted(required-raw.keys())}")
    if tuple(raw["null_scenarios"]) != NULL_SCENARIOS:
        raise ValueError("Unregistered centered-null laws")
    if tuple(raw["repeats"]) != (32,64):
        raise ValueError("Independent fixed blocks each contain 32 paired realizations")
    if tuple(raw["methods"]) != ("percentile","bootstrap_t"):
        raise ValueError("Unregistered physical-risk methods")
    return raw


def _trial_rows(physical, empirical_id, repeats, draw_block, shock):
    # Each row of a risk matrix carries all three risks and their seed average.
    # Only ACC–AST receives the design-registered artificial stress shocks.
    cols, shape = [], {}
    for ir,r in enumerate(repeats):
        observed = (physical[empirical_id,draw_block,:] if r==32 else physical[empirical_id].mean(axis=1))
        start = len(cols)
        for j in range(4):
            cols.append(observed[:,0]+shock[ir][:,j])
        cols += [observed[:,1],observed[:,2]]
        shape[r] = (slice(start,start+4), slice(start+4,start+6))
    return np.stack(cols, axis=1), shape


def _probe_leverage(fourth, pooled, mix_rows, design):
    risk = pooled.mean(axis=1)
    allow = np.r_[np.tile(design["fourth_allowance"],2), design["risk_allowance"]]
    values = np.column_stack((fourth,risk))
    bound = np.r_[np.zeros(8), design["risk_margins"]]
    # Candidate-planning screen only; no leverage deletion enters a bootstrap.
    n = len(values)
    mix = mix_rows.mean(axis=1)
    max_loo = ((n*values.mean(axis=0)-values)/(n-1)).max(axis=0)+allow
    max_loo_mix = ((len(mix)*mix.mean(axis=0)-mix)/(len(mix)-1)).max(axis=0)
    variation = (values-values.mean(axis=0))**2
    frac = np.divide(variation.max(axis=0),variation.sum(axis=0),
                     out=np.zeros(values.shape[1]),where=variation.sum(axis=0)>0)
    return dict(leave_one_upper=max_loo.tolist(), mixture_leave_one_upper=max_loo_mix.tolist(),
                maximum_center_variance_share=frac.tolist(),
                all_leave_one_means_below_margins=bool(np.all(max_loo<bound) and np.all(max_loo_mix<0.)),
                scope="Descriptive influence check; never used to drop a center or change candidate selection.")


def study_n(fourth, physical, mixture, raw, namespace, n):
    """Evaluate both repeat sizes and both risk intervals with shared center weights."""
    start = perf_counter()
    repeats, methods = raw["repeats"], raw["methods"]
    M, I = raw["outer_draws"], raw["bootstrap_draws"]
    mean4 = fourth.mean(0)
    mean_risk = physical.mean((0,1))
    margin = np.asarray(raw["risk_margins"],dtype=float)
    mix_mean = mixture.mean((0,1))
    weak = 1-raw["weak_alt_gap_fraction"]
    tol4 = np.tile(raw["fourth_allowance"],2)
    tolr = np.asarray(raw["risk_allowance"],dtype=float)
    q4,q8 = 1-raw["fourth_original_alpha"],1-raw["fourth_expanded_alpha"]
    risk_alpha = raw["risk_alpha"]
    rm = raw["mixture_rule"]
    num_mix = max(rm["min_centers"],(n+rm["divisor"]-1)//rm["divisor"])
    collections = (np.random.default_rng([namespace,n,tag]) for tag in range(1,6))
    centers, inner, noise_block, stress_rng, mix_rng = collections
    hashes = [hashlib.sha256() for _ in range(5)]
    false = np.empty((len(repeats),len(methods),M,4,3),dtype=bool)
    endpoint_false = np.empty((len(repeats),len(methods),M,4,3),dtype=bool)
    power = np.empty((len(repeats),len(methods),M,2),dtype=bool)
    invalid = np.zeros((len(repeats),4,3),dtype=np.int64)
    first_support = len(fourth)
    for trial in range(M):
        index = centers.integers(first_support,size=n,dtype=np.uint16)
        _digest(hashes[0], index)
        blocks = noise_block.integers(2,size=n,dtype=np.uint16)
        _digest(hashes[1], blocks)
        idx = mix_rng.integers(len(mixture),size=num_mix,dtype=np.uint16)
        rr = mix_rng.integers(mixture.shape[1],size=(num_mix,rm["repeats"]),dtype=np.uint16)
        _digest(hashes[3],idx)
        _digest(hashes[3],rr)
        mix = mixture[idx[:,None],rr].mean(axis=(0,1))
        mix_power = np.stack((mix,mix-weak*mix_mean),axis=0)
        rare_center = stress_rng.random(n)<raw["stress_parameters"]["center_probability"]
        rare_real = stress_rng.random((n,max(repeats)))
        hashes[4].update(rare_center.tobytes())
        hashes[4].update(rare_real.astype("<f8", copy=False).tobytes())
        shocks = [_stress_shifts(n,r,raw["stress_parameters"],rare_center,rare_real) for r in repeats]
        risks, columns = _trial_rows(physical,index,repeats,blocks,shocks)
        observed4 = fourth[index]
        samples = _inner_draws(inner,hashes[2],np.column_stack((observed4,risks,risks**2)),I)
        un4 = np.quantile(samples[:,ORIGINAL_MOMENTS],q4,axis=0) + tol4[ORIGINAL_MOMENTS]
        un8 = np.quantile(samples[:,:8],q8,axis=0) + tol4
        null4 = np.any(un4<=mean4[ORIGINAL_MOMENTS])
        expanded = un8<=mean4
        expanded[FULL_TENSORS] = un8[FULL_TENSORS]<mean4[FULL_TENSORS]
        null8 = expanded.any()
        for ir,r in enumerate(repeats):
            acc, nll = columns[r]
            select = np.r_[np.arange(acc.start,acc.stop),np.arange(nll.start,nll.stop)]
            risk_draws = samples[:,8+select]
            risk_draws2 = samples[:,8+risks.shape[1]+select]
            plain = np.quantile(risk_draws,1-risk_alpha,axis=0)
            student,bad = _studentized_upper(risks[:,select],risk_draws,risk_draws2,risk_alpha)
            invalid[ir,:,0] += bad[:4]
            invalid[ir,:,1:] += bad[None,4:]
            for im,up in enumerate((plain,student)):
                all_bound = np.column_stack((up[:4],np.broadcast_to(up[4:],(4,2))))+tolr
                endpoint = all_bound<=mean_risk
                endpoint_false[ir,im,trial]=endpoint
                false[ir,im,trial]=np.column_stack((np.full(4,null4),np.full(4,null8),endpoint.any(axis=1)))
                all_power = []
                for ia,w in enumerate((0.,weak)):
                    test4 = un4-w*mean4[ORIGINAL_MOMENTS]
                    test8 = un8-w*mean4
                    risk = all_bound[0]+w*(margin-mean_risk)
                    p = np.all(test4<=0.) and np.all(test8<=0.) and np.all(test8[FULL_TENSORS]<0.)
                    p &= np.all(risk<=margin) and np.all(mix_power[ia]<=0.)
                    all_power.append(p)
                power[ir,im,trial] = all_power
    return false,endpoint_false,power,invalid,dict(
        center_index_sha256=hashes[0].hexdigest(),block_indices_sha256=hashes[1].hexdigest(),
        common_bootstrap_indices_sha256=hashes[2].hexdigest(),mixed_center_repeats_sha256=hashes[3].hexdigest(),
        stress_draw_sha256=hashes[4].hexdigest(),seconds=perf_counter()-start,peak_rss_gib=_rss())


def _rss():
    unit = 2**30 if sys.platform=="darwin" else 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def _write_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def analyze(path, cfg, out):
    """Freeze a nomination for B only; never invoke B, 02.9 or item 03 streams."""
    start = perf_counter()
    out = Path(out)
    raw = _parts(cfg)
    roots = Path(cfg["previous_redo"])
    pool = _read_npz(path, ("fourth","physical"))
    fourth = np.asarray(pool["fourth"],dtype=float)
    physical = np.asarray(pool["physical"],dtype=float)
    old = _read_npz(roots/"power-inputs.npz", ("mixture","zero"))
    mix, zero = old["mixture"],old["zero"]
    if fourth.shape != (256,2,4) or physical.shape != (256,64,2,3):
        raise ValueError("The full development A denominators are mandatory")
    if mix.shape != (32,16,2) or zero.shape != (32,16):
        raise ValueError("Incorrect frozen mixture rows")
    if not all(np.isfinite(value).all() for value in (fourth,physical,mix,zero)):
        raise ValueError("Nonfinite physical or mixture statistic")
    fourth = fourth.reshape(256,8)
    pooled = physical.mean(axis=2).reshape(256,2,32,3).mean(axis=2)
    mixture = _mix_contrasts(mix,zero,raw["mixture_rule"])
    claims_each = len(NULL_SCENARIOS)*len(ENDPOINT_GROUPS)+len(ALTERNATIVES)
    trials = raw["outer_draws"]
    repeats, methods = raw["repeats"],raw["methods"]
    total_comparisons = len(raw["centers"])*len(repeats)*len(methods)*claims_each
    mc_alpha = raw["mc_alpha"]/total_comparisons
    stream = cfg["streams"]["A"]["comparison"]
    source_hash = _sha(path)
    old_hash = _sha(roots/"power-inputs.npz")
    script_hash = _sha(Path(__file__))
    leverage = _probe_leverage(fourth,pooled,mixture,raw)
    rows, run = [], {}
    for n in raw["centers"]:
        chunk = out/f"comparison-n{n}.npz"
        receipt = out/f"comparison-n{n}.json"
        if chunk.exists() and receipt.exists():
            meta = json.loads(receipt.read_text())
            expected = dict(n=n, stream=stream, pilot_sha256=source_hash, mixture_sha256=old_hash,
                            code_sha256=script_hash, statistics=raw)
            if not all(meta.get(k)==v for k,v in expected.items()) or meta["chunk_sha256"]!=_sha(chunk):
                raise ValueError(f"Existing comparison block n={n} does not match its preconditions")
            decoded = _read_npz(chunk)
            events, endpoints, power, invalid = [decoded[name] for name in ("null_events","risk_endpoint_events","joint_power","invalid_studentization")]
        else:
            events,endpoints,power,invalid,meta = study_n(fourth,pooled,mixture,raw,stream,int(n))
            temp = chunk.with_name(f".{chunk.stem}.npz")
            np.savez_compressed(temp,null_events=events,risk_endpoint_events=endpoints,
                                joint_power=power,invalid_studentization=invalid)
            temp.replace(chunk)
            meta.update(n=n, stream=stream, pilot_sha256=source_hash, mixture_sha256=old_hash,
                        code_sha256=script_hash, statistics=raw, chunk_sha256=_sha(chunk))
            _write_json(receipt,meta)
        run[str(n)] = meta
        for ir,r in enumerate(repeats):
            for im,method in enumerate(methods):
                null_counts = events[ir,im].sum(0)
                risk_counts = endpoints[ir,im].sum(0)
                joint_counts = power[ir,im].sum(0)
                upper = _upper_count(null_counts,trials,mc_alpha)
                lower = _lower_count(joint_counts,trials,mc_alpha)
                invalid_case = bool(method=="bootstrap_t" and np.any(invalid[ir]>0))
                admissible = bool(np.all(upper<=raw["family_false_pass_max"])
                                  and np.all(lower>=raw["joint_power_min"]) and not invalid_case
                                  and n*r<=cfg["cost"]["physical_pairs_max"])
                rows.append(dict(n=n,r=r,method=method,cost_pairs=n*r,eligible=admissible,
                                 empirical_extrapolation_past_pool=n>len(fourth),
                                 null_counts=null_counts.tolist(),null_upper=upper.tolist(),
                                 risk_endpoint_null_counts=risk_counts.tolist(),
                                 joint_counts=joint_counts.tolist(),joint_lower=lower.tolist(),
                                 invalid_studentization=invalid[ir].tolist() if method=="bootstrap_t" else None))
        print(f"02.8 development A completed N={n} in {meta['seconds']:.1f} s",flush=True)
    order = sorted(rows,key=lambda v:(v["cost_pairs"],methods.index(v["method"]),-v["n"]))
    nominated = next((dict(n=row["n"],r=row["r"],method=row["method"],cost_pairs=row["cost_pairs"],
                           mixture_centers=max(raw["mixture_rule"]["min_centers"],
                                               (row["n"]+raw["mixture_rule"]["divisor"]-1)
                                               //raw["mixture_rule"]["divisor"]))
                      for row in order if row["eligible"]),None)
    report = dict(rows=rows,selection=nominated,mc_alpha_each=mc_alpha,mc_claims=total_comparisons,
                  null_scenarios=list(NULL_SCENARIOS),endpoint_groups=list(ENDPOINT_GROUPS),
                  alternatives=list(ALTERNATIVES),leverage=leverage,
                  pilot_sha256=source_hash,reused_mixture_pilot_sha256=old_hash,
                  input_centers=len(fourth),input_repeats=physical.shape[1],
                  runs=run,seconds=perf_counter()-start,
                  peak_rss_gib=max(_rss(),*(x["peak_rss_gib"] for x in run.values())),
                  scope="Development A only. Independently validate the nominated design in development B. Known mixture power conditional on old development archive.",
                  step029_admitted=False,all_reserved_streams_sealed=True,
                  sampling=cfg["phase_policy"]["sampling"],
                  quantile_method="numpy linear percentile (method default); bootstrap-t uses lower pivot quantile")
    _write_json(out/"design.json",report)
    return report
