#!/usr/bin/env python3
"""Execute preregistered P confirmations and verify the independent-seed decision."""

import argparse
from importlib.metadata import version
import json
import platform
from pathlib import Path
import runpy

import numpy as np
from scipy.special import logit

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
ROOT = M["ROOT"]
PROTOCOL = M["CONFIG"].with_name("tdcii-p6-independent-confirmation.json")
DIGEST, WRITE = (M["S"][key] for key in ("digest", "write"))


def settings():
    plan = M["read"](PROTOCOL)
    files = {k:M["S"]["verify_file"](ROOT,v) for k,v in plan["inputs"].items()}
    target, identity = M["load_target"](plan["law"])
    qualified = M["read"](files["qualification"])
    if not (qualified["r5_eligible"] and plan["target_sha256"]==identity["target_sha256"]
            ==qualified["target_sha256"] and qualified["proposal_sha256"]==DIGEST(files["proposal"])):
        raise ValueError("R5 requires the qualified R4 proposal and R1 target")
    prior = M["read"](M["S"]["PLAN"])["acceptance"]["mcmc"]
    for key in ("rhat_max","bulk_ess_min","tail_ess_min"):
        if plan["gates"][key] != prior[key]:
            raise ValueError("R5 must retain the physical convergence gates")
    return plan, files, target, identity


def initialize(plan, seed, files, p, fit):
    spec = plan["initial"]
    rng = np.random.default_rng([plan["namespaces"][seed],spec["key_tag"]])
    centers = np.asarray(M["read"](files["starts"])["starts"])
    old_logit = logit((centers-p.lower)/p.width)
    archived = old_logit.copy()
    # Fresh seed-specific jitter, with one additional upper-side frequency
    # center from the registered R2 tail components for overdispersion.
    r4 = fit["tail_mixture"]["components"]
    archived[-1] = r4[-2]["center"]
    for _ in range(1000):
        points = p.transform(archived + spec["jitter_std_logit"]*rng.standard_normal(archived.shape))
        n = spec["tail_count"]
        if (np.all(points[:n,9]<spec["tail_boundary"]) and
                np.all(points[n:,9]>spec["upper_start_boundary"])):
            return points
    raise ValueError("Failed to generate registered dispersed starts")


def folder_path(root, budget, seed, method):
    return root/f"stage-{budget}"/seed/method


def run(root, seed, method, extend, *, timing_hook=None):
    import shutil

    plan, files, target, identity = settings()
    if seed not in plan["namespaces"] or method not in plan["methods"]:
        raise ValueError("Unknown R5 seed or method")
    cfg = M["read"](M["CONFIG"])
    first = plan["first_budget"]
    budget = plan["maximum_budget"] if extend else first
    cfg.update(namespace=plan["namespaces"][seed],chains=plan["chains"],warmup=plan["warmup"],
               maximum=first,first_stop=first,extension=first)
    p = M["Posterior"](target,cfg)
    fit = M["read"](files["proposal"])
    starts = initialize(plan,seed,files,p,fit)
    identity |= {"r5_protocol_sha256":DIGEST(PROTOCOL),"r5_seed":seed}
    folder = folder_path(root,budget,seed,method)
    folder.mkdir(parents=True,exist_ok=True)
    stem = f"P-{method}"
    checkpoint = folder/f"{stem}.npz"
    if extend and not checkpoint.exists():
        decision = M["read"](root/f"stage-{first}/audit.json")
        if decision["decision"]!="extend_all_four":
            raise ValueError("R5 extension is ineligible")
        source = folder_path(root,first,seed,method)
        for suffix in (".npz","-run.json",".json"):
            shutil.copy2(source/f"{stem}{suffix}",folder)
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as a:
            complete = a["draws"].shape[1]==budget
        if complete and (folder/f"{stem}.json").is_file():
            print(seed,method,"already complete",flush=True)
            return
    print(seed,method,"budget",budget,"resume",checkpoint.exists(),flush=True)
    M["sample"]("P",method,p,fit,cfg,identity,folder,checkpoint.exists(),None,
                budget if extend else None,files["proposal"],fixed_budget=budget,initial=starts,timing_hook=timing_hook)


def measure_regions(draws, plan):
    import arviz as az

    result = {}
    for cut in plan["regions"]:
        event = draws[:,:,9]<cut
        with np.errstate(invalid="ignore"):
            ess = float(az.ess(event.astype(float),method="mean"))
            mcse = float(az.mcse(event.astype(float),method="mean"))
        result[str(cut)] = {"mass":float(event.mean()),"ess":ess if np.isfinite(ess) else None,
                            "mcse":mcse if np.isfinite(mcse) else None,
                            "crossings":np.count_nonzero(np.diff(event,axis=1),axis=1).tolist(),
                            "per_chain_mass":event.mean(axis=1).tolist()}
    return result


def extrema(rows, kind):
    if any(x is None for x in rows):
        return None
    return kind(rows)


def at_least(x, limit):
    return x is not None and x>=limit


def at_most(x, limit):
    return x is not None and x<=limit


def audit_cell(root, budget, seed, method, plan, p, files):
    folder = folder_path(root,budget,seed,method)
    stem = f"P-{method}"
    archive = folder/f"{stem}.npz"
    source = files["proposal"]
    report = M["read"](folder/f"{stem}.json")
    manifest = M["read"](folder/f"{stem}-run.json")
    if (report["sha256"]!=DIGEST(archive) or manifest["target_sha256"]!=plan["target_sha256"]
            or manifest["r5_seed"]!=seed or manifest["r5_protocol_sha256"]!=DIGEST(PROTOCOL)
            or manifest["proposal_sha256"]!=DIGEST(source)
            or manifest["solver"]!=M["solver_record"](p)):
        raise ValueError(f"R5 source identity mismatch in {seed}/{method}")
    fit = M["read"](source)
    expected_keys = [[plan["namespaces"][seed]+fit.get("random_namespace_offset",0),1,
                      int(method=="delayed_acceptance_mh"),2,i] for i in range(plan["chains"])]
    if manifest["seed_keys"]!=expected_keys:
        raise ValueError("Sampling RNG keys differ from the preregistered streams")
    expected_starts = initialize(plan,seed,files,p,fit)
    np.testing.assert_array_equal(manifest["starts"],p.transform(logit((expected_starts-p.lower)/p.width)))
    with np.load(archive,allow_pickle=False) as a:
        draws,actions,local = (a[k] for k in ("draws","actions","local"))
        ident = json.loads(a["identity"].item())
        counts = json.loads(a["calls"].item())
        expected = {k:v for k,v in manifest.items() if k not in ("starts","seed_keys","solver")}
        if (ident!=expected or draws.shape!=(plan["chains"],budget,10)
                or actions.shape!=draws.shape[:2] or local.shape!=actions.shape
                or local.dtype!=np.bool_ or not np.isin(actions,[0,1,2,3]).all()):
            raise ValueError("Malformed or mismatched checkpoint")
        np.testing.assert_array_equal(p.transform(a["z"]),draws[:,-1])
        np.testing.assert_allclose(p.evaluate(a["z"]),a["value"],rtol=0,atol=1e-8)
        if method=="delayed_acceptance_mh":
            np.testing.assert_allclose(p.evaluate(a["z"],screen=True),a["proxy"],rtol=0,atol=1e-8)
        np.testing.assert_allclose(M["Proposal"](fit,M["read"](M["CONFIG"])).logpdf(a["z"]),
                                   a["q_logpdf"],rtol=0,atol=1e-10)
        elapsed = float(a["wall_seconds"])
    if budget>plan["first_budget"]:
        first = folder_path(root,plan["first_budget"],seed,method)/archive.name
        with np.load(first,allow_pickle=False) as a:
            for name, values in (("draws",draws),("actions",actions),("local",local)):
                np.testing.assert_array_equal(a[name],values[:,:plan["first_budget"]])
    repeated = np.all(draws[:,1:]==draws[:,:-1],axis=-1)
    np.testing.assert_array_equal(repeated,actions[:,1:]!=2)
    active = (actions[:,1:]==2)&local[:,1:]
    np.testing.assert_array_equal(draws[:,1:,:8][active],draws[:,:-1,:8][active])
    n = plan["chains"]
    if (counts!=report["cost"] or counts["full"]!=n+np.count_nonzero((actions==1)|(actions==2))
            or counts["prior_boundary"]!=np.count_nonzero(actions==3)
            or counts["screen"]!=(n+np.count_nonzero(actions!=3) if method=="delayed_acceptance_mh" else 0)):
        raise ValueError("Full, screen or boundary counts disagree")
    stats = M["diagnose"](draws,plan["warmup"],M["REGION"])
    for name in ("rhat_rank","ess_bulk","ess_tail","mean_mcse","mean"):
        np.testing.assert_allclose(np.asarray(stats[name],dtype=float),
                                   np.asarray(report["diagnostics"][name],dtype=float),rtol=1e-10,atol=1e-12)
    keep = draws[:,plan["warmup"]:]
    regions = measure_regions(keep,plan)
    summary = {"rhat":extrema(stats["rhat_rank"],max),"bulk":extrema(stats["ess_bulk"],min),
               "tail":extrema(stats["ess_tail"],min),"region_ess":extrema([x["ess"] for x in regions.values()],min)}
    gate = plan["gates"]
    gates = {"rhat":at_most(summary["rhat"],gate["rhat_max"]),
             "bulk":at_least(summary["bulk"],gate["bulk_ess_min"]),
             "tail":at_least(summary["tail"],gate["tail_ess_min"]),
             "region_ess":at_least(summary["region_ess"],gate["region_ess_min"]),
             "region_mcse":all(at_most(x["mcse"],gate["region_mcse_max"]) for x in regions.values()),
             "crossings":all(min(x["crossings"])>=gate["crossings_per_chain_min"] for x in regions.values()),
             "numerics":counts["nonfinite_mesh"]==counts["fallback_failure"]==0}
    retained_actions = actions[:,plan["warmup"]:]
    longest = [int(np.diff(np.r_[-1,np.flatnonzero(row==2),len(row)]).max()-1) for row in retained_actions]
    flags = local[:,plan["warmup"]:]
    return {"gates":gates,"summary":summary,"diagnostics":stats,"regions":regions,
            "log_fp_quantiles":np.quantile(keep[:,:,9],plan["log_fp_quantiles"]).tolist(),
            "per_chain_log_fp_quantiles":np.quantile(keep[:,:,9],plan["log_fp_quantiles"],axis=1).T.tolist(),
            "max_hold_by_chain":longest,"calls":counts,"wall_seconds":elapsed,"sha256":DIGEST(archive),
            "retained_branch_acceptance":{"local":float((retained_actions[flags]==2).mean()),
                                          "global":float((retained_actions[~flags]==2).mean())}}


def audit(root, budget):
    from itertools import combinations

    plan,files,target,identity = settings()
    if budget not in (plan["first_budget"],plan["maximum_budget"]):
        raise ValueError("Unregistered R5 audit budget")
    p = M["Posterior"](target,M["read"](M["CONFIG"]))
    rows = {f"{seed}/{method}":audit_cell(root,budget,seed,method,plan,p,files)
            for seed in plan["namespaces"] for method in plan["methods"]}
    agreement, mean_diagnostics = {}, {}
    limit = plan["gates"]["agreement_combined_mcse_max"]
    for a,b in combinations(rows,2):
        pairs = {}
        for cut,x in rows[a]["regions"].items():
            y = rows[b]["regions"][cut]
            se = None if None in (x["mcse"],y["mcse"]) else float(np.hypot(x["mcse"],y["mcse"]))
            diff = abs(x["mass"]-y["mass"])
            score = diff/se if se else None
            pairs[cut] = {"mass_difference":diff,"combined_mcse":se,"difference_in_mcse":score,
                          "passed":at_most(score,limit)}
        pair = f"{a} vs {b}"
        agreement[pair] = pairs
        x, y = (rows[k]["diagnostics"] for k in (a,b))
        mean_diagnostics[pair] = [
            abs(mu-nu)/float(np.hypot(s,t)) if s and t else None
            for mu,nu,s,t in zip(x["mean"],y["mean"],x["mean_mcse"],y["mean_mcse"],strict=True)
        ]
    passed = (all(all(row["gates"].values()) for row in rows.values())
              and all(x["passed"] for pair in agreement.values() for x in pair.values()))
    ext = plan["extension_rule"]
    near = all(row["gates"]["numerics"] and row["gates"]["crossings"]
               and at_most(row["summary"]["rhat"],ext["max_rhat"])
               and at_least(row["summary"]["bulk"],ext["min_bulk_ess"])
               and at_least(row["summary"]["tail"],ext["min_tail_ess"])
               and at_least(row["summary"]["region_ess"],ext["min_region_ess"]) for row in rows.values())
    decision = ("qualified" if passed else "extend_all_four" if near and budget<plan["maximum_budget"]
                else "unqualified")
    WRITE(root/f"stage-{budget}/audit.json",{"decision":decision,"budget_per_chain":budget,
          "protocol_sha256":DIGEST(PROTOCOL),"target_sha256":identity["target_sha256"],
          "proposal_sha256":DIGEST(files["proposal"]),"cells":rows,"agreement":agreement,
          "parameter_mean_comparison_combined_mcse":mean_diagnostics,
          "audit_environment":{"platform":platform.platform(),"backend":M["jax"].default_backend(),
                               "versions":{k:version(k) for k in ("jax","jaxlib","numpy","scipy","arviz")}}})
    print(decision,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("run","audit"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed")
    cli.add_argument("--method")
    cli.add_argument("--extend",action="store_true")
    cli.add_argument("--budget",type=int)
    a = cli.parse_args()
    if a.mode=="run":
        run(a.output,a.seed,a.method,a.extend)
    else:
        audit(a.output,a.budget)
