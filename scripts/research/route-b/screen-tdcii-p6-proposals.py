#!/usr/bin/env python3
"""Compare frozen independence proposals before committing to physical long chains."""

import argparse
from importlib.metadata import version
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import logit, logsumexp

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
ROOT = M["ROOT"]
PROTOCOL = M["CONFIG"].with_name("tdcii-p6-proposal-screen.json")
METHODS = ("direct_mh", "delayed_acceptance_mh")


def evaluate(p, z, chunk_size, screen=False):
    return np.concatenate([p.evaluate(z[i:i+chunk_size], screen=screen)
                           for i in range(0, len(z), chunk_size)])


def evaluate_proposal(p, proposal, plan, key):
    rng = np.random.default_rng(key)
    z = proposal.draw(rng, plan["draws_per_proposal"])
    fp = p.transform(z)[:,9]
    log_q = proposal.logpdf(z)
    started = perf_counter()
    before = p.calls.copy()
    proxy = evaluate(p, z, plan["chunk_size"], screen=True)
    print("screen evaluated", key, flush=True)
    # Evaluate every proposal draw under the full target. Filtering by the
    # screen would bias the importance weights and MH acceptance estimates.
    full = evaluate(p, z, plan["chunk_size"])
    calls = {k: p.calls[k]-v for k,v in before.items()}
    if (not np.isfinite(log_q).all() or np.any(np.isnan(full) | np.isposinf(full))
            or not np.array_equal(np.isfinite(full), np.isfinite(proxy))
            or calls["full"]+np.count_nonzero(~np.isfinite(full)) != len(z)):
        raise ValueError("Inconsistent full-target, proposal or screen evaluations")
    print("full target evaluated", key, "seconds", round(perf_counter()-started, 2), flush=True)
    return {"log_fp": fp, "log_q": log_q, "full": full, "screen": proxy}, calls


def acceptance(log_w, log_s, held_w, held_s):
    d = log_w-held_w
    direct = np.exp(np.minimum(0., d))
    delayed = np.zeros_like(direct)
    finite = np.isfinite(d)
    stage_one = log_s[finite]-held_s
    delayed[finite] = np.exp(np.minimum(0., stage_one)+np.minimum(0., d[finite]-stage_one))
    if np.any(delayed > direct+1e-14):
        raise ValueError("Delayed acceptance exceeded direct acceptance")
    return dict(zip(METHODS, (direct,delayed), strict=True))


def interval(samples, z):
    mean = float(samples.mean())
    se = float(samples.std(ddof=1)/np.sqrt(len(samples)))
    return {"mean":mean, "mcse":se, "lower":mean-z*se, "upper":mean+z*se}


def summarize(draw, hold, plan):
    z = plan["gates"]["confidence_z"]
    lw = draw["full"]-draw["log_q"]
    lw_finite = lw[np.isfinite(lw)]
    normalized = np.exp(lw-logsumexp(lw))
    log_mean_weight = float(logsumexp(lw)-np.log(len(lw)))
    out = draw["log_fp"] >= plan["region_upper_exclusive"]
    diagnostics = {}
    stats = {}
    for name, theta in hold.items():
        metrics = acceptance(lw, draw["screen"]-draw["log_q"], theta["full"]-theta["log_q"],
                             theta["screen"]-theta["log_q"])
        stats[name] = {method: {"acceptance": a, "exit": a*out} for method,a in metrics.items()}
        diagnostics[name] = {
            "held_log_target_over_q": theta["full"]-theta["log_q"],
            "held_minus_proposal_median_nat": float(theta["full"]-theta["log_q"]-np.median(lw_finite)),
            "methods": {method: {key: interval(v,z) for key,v in outcomes.items()}
                        for method,outcomes in stats[name].items()},
        }
    # For an independence sampler, two fresh q draws give this ratio-of-means
    # estimate of stationary mean acceptance. The pair denominator carries
    # one importance weight, giving the first draw the target distribution.
    w0, w1 = normalized[::2], normalized[1::2]
    sw = (draw["screen"]-draw["log_q"]).reshape(-1,2)
    finite = (w0>0)&(w1>0)
    log_delta = np.log(w1[finite])-np.log(w0[finite])
    screen_delta = sw[finite,1]-sw[finite,0]
    direct = np.minimum(w0,w1)
    delayed = np.zeros_like(w0)
    delayed[finite] = w0[finite]*np.exp(np.minimum(0.,screen_delta)
                                        +np.minimum(0.,log_delta-screen_delta))
    uncertainty = {}
    for method, weights in zip(METHODS,(direct,delayed),strict=True):
        den = w0+w1
        num = 2*weights
        ratio = num.sum()/den.sum()
        influence = (num-ratio*den)/den.mean()
        uncertainty[method] = interval(influence+ratio,z)
    return {
        "importance_ess": float(1/(normalized@normalized)),
        "importance_ess_fraction": float(1/(normalized@normalized)/len(lw)),
        "max_normalized_importance_weight": float(normalized.max()),
        "log_mean_importance_weight": log_mean_weight,
        "log_target_over_q_quantiles_nat": np.quantile(lw_finite,plan["quantile_probabilities"]).tolist(),
        "centered_log_target_over_q_quantiles_nat": (
            np.quantile(lw_finite,plan["quantile_probabilities"])-log_mean_weight).tolist(),
        "prior_boundary_draws": int(len(lw)-len(lw_finite)),
        "regions": {str(c): {"proposal_draws":int(np.count_nonzero(draw["log_fp"]<c)),
                              "importance_mass": float(normalized[draw["log_fp"]<c].sum())}
                    for c in (plan["region_upper_exclusive"],*plan["other_region_cuts"])},
        "holds": diagnostics, "stationary_mean_acceptance":uncertainty,
    }, stats


def compare(rows, stats, plan):
    g = plan["gates"]
    name_old, name_new = "original", "r2"
    out = {}
    ok = {}
    ok["importance_ess_fraction"] = rows[name_new]["importance_ess_fraction"] >= g["min_importance_ess_fraction"]
    for method in METHODS:
        old, new = (rows[k]["stationary_mean_acceptance"][method] for k in (name_old,name_new))
        ratio = g["min_mean_acceptance_ratio"]
        estimate = new["mean"]-ratio*old["mean"]
        se = np.hypot(new["mcse"],ratio*old["mcse"])
        ok[f"{method}_stationary_acceptance"] = bool(estimate-g["confidence_z"]*se >= 0)
    for name in stats[name_old]:
        out[name] = {}
        for method in METHODS:
            old, new = (stats[k][name][method]["exit"] for k in (name_old,name_new))
            delta = interval(new-old,g["confidence_z"])
            out[name][method] = delta
            ok[f"{name}_{method}_exit_improvement"] = delta["lower"] > 0
            ok[f"{name}_{method}_exit_floor"] = (
                rows[name_new]["holds"][name]["methods"][method]["exit"]["lower"]
                >= g["min_exit_probability"])
    return {"long_chain_eligible": all(ok.values()),"gates": ok,"exit_differences_r2_minus_original":out}


def run(output):
    plan = M["read"](PROTOCOL)
    cfg = M["read"](M["CONFIG"])
    target, identity = M["load_target"](plan["law"])
    for name in ("target_sha256","screen_sha256"):
        if identity[name]!=plan[name]:
            raise ValueError("Screening protocol no longer matches the frozen target")
    paths = {name: M["S"]["verify_file"](ROOT, ref) for name,ref in plan["inputs"].items()}
    p = M["Posterior"](target,cfg)
    holds = M["read"](paths["holds"])
    theta = np.array([hold["theta"] for hold in holds.values()])
    z = logit((theta-p.lower)/p.width)
    if not np.all(theta[:,9]<plan["region_upper_exclusive"]):
        raise ValueError("Historical holds must be inside the prespecified exit region")
    full, screen = p.evaluate(z), p.evaluate(z,screen=True)
    output.mkdir(parents=True,exist_ok=False)
    rows, stats = {}, {}
    for index,k in enumerate(("original","r2")):
        fit = M["read"](paths[k])
        if k=="r2" and fit["tail_mixture"]["target_sha256"]!=identity["target_sha256"]:
            raise ValueError("R2 proposal registered under a different target")
        q = M["Proposal"](fit,cfg)
        draw, calls = evaluate_proposal(p,q,plan,[plan["namespace"],index])
        archive = output/f"{k}.npz"
        M["atomic_npz"](archive,**draw)
        held = {name: {"full":f,"screen":s,"log_q":l} for name,f,s,l in
                zip(holds,full,screen,q.logpdf(z),strict=True)}
        rows[k], stats[k] = summarize(draw,held,plan)
        rows[k] |= {"archive_sha256":M["S"]["digest"](archive), "calls":calls,
                    "seed_key":[plan["namespace"],index]}
    M["S"]["write"](output/"screening.json", {
        "status":"screening_complete", "protocol_sha256":M["S"]["digest"](PROTOCOL),
        "target_sha256":identity["target_sha256"],"screen_sha256":identity["screen_sha256"],
        "inputs":plan["inputs"], "draws_per_proposal":plan["draws_per_proposal"],
        "holds": {name:{"log_fp":row["theta"][9],"archived_rejections":row["rejections"]}
                  for name,row in holds.items()},
        "proposals":rows,"decision":compare(rows,stats,plan),
        "runtime":{"backend":M["jax"].default_backend(),
                   "versions":{name:version(name) for name in ("jax","jaxlib","numpy","scipy")}},
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
