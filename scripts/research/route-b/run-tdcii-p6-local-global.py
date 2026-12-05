#!/usr/bin/env python3
"""Freeze and qualify the R4 local/global kernel against the R1 target."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import logit

O = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-p6-final-kernel.py")))
M, ROOT = O["M"], O["M"]["ROOT"]
PROTOCOL = M["CONFIG"].with_name("tdcii-p6-local-global.json")
METHODS = O["S"]["METHODS"]
DIGEST, WRITE = (M["S"][name] for name in ("digest", "write"))


def inputs():
    plan = M["read"](PROTOCOL)
    paths = {key: M["S"]["verify_file"](ROOT,value) for key,value in plan["inputs"].items()}
    r3 = M["read"](paths["r3"])
    if r3["decision"]["long_chain_eligible"] or r3["target_sha256"] != plan["target_sha256"]:
        raise ValueError("The registered R3 result does not activate this R4 protocol")
    return plan, paths


def freeze(plan, paths, path):
    cfg = M["read"](M["CONFIG"])
    original, r2 = [M["read"](paths[key]) for key in ("original","r2")]
    old = M["Proposal"](original, cfg)
    old_components = [{"center": model.loc.tolist(), "shape": model.shape.tolist(), "df": model.df}
                      for model in old.models]
    tail = r2["tail_mixture"]
    settings = plan["kernel"]
    axes = settings["local_axes"]
    tail_components = tail["components"][len(old_components)-1:-1]
    middle = len(tail_components)//2
    if tail["target_sha256"] != plan["target_sha256"] or len(tail_components) != 8:
        raise ValueError("Unexpected R2 tail component layout or target")
    pair = np.array([x["shape"] for x in tail_components[middle-1:middle+1]])
    covariance = settings["local_scale"]**2*pair.mean(axis=0)[np.ix_(axes,axes)]
    fraction = settings["original_global_weight"]
    fit = {"center":original["center"], "covariance":original["covariance"],
           "tail_mixture":{"version":1, "target_sha256":plan["target_sha256"],
                           "weights":np.r_[fraction*old.weights,(1-fraction)*np.asarray(tail["weights"])].tolist(),
                           "components":old_components+tail["components"]},
           "local_kernel":{"version":1,"probability":settings["local_probability"],
                           "axes":axes,"covariance":covariance.tolist()},
           "r4_protocol_sha256":DIGEST(PROTOCOL)}
    M["local_update"](fit,10)
    M["Proposal"](fit,cfg)
    WRITE(path,fit)
    return fit


def replay(a,b,omit=()):
    if set(a.files) != set(b.files):
        raise ValueError("Checkpoint fields differ")
    for key in a.files:
        if key not in omit:
            np.testing.assert_array_equal(a[key],b[key])
    return [key for key in a.files if key not in omit]


def oracle_worker(plan, case, method, path, steps, resume=False):
    from scipy.stats import multivariate_t

    posterior = O["Known"](case)
    streams = [np.random.default_rng([plan["namespace"],0,int(case=="mixture"),i])
               for i in range(4)]
    global_law = multivariate_t([.3,-.15],[[1.7,.21],[.21,1.4]],df=6)

    class Proposal:
        logpdf = global_law.logpdf

        @staticmethod
        def draw(rng, count):
            return global_law.rvs(size=count,random_state=rng).reshape(count,2)

    q = logit(np.array([[.2,.75],[.35,.2],[.65,.8],[.8,.35]]))
    delayed = method==METHODS[1]
    proposal = Proposal()
    value, logq = posterior.evaluate(q), proposal.logpdf(q)
    proxy = posterior.evaluate(q,screen=True) if delayed else None
    draws, actions, choices = [], [], []
    if resume:
        with np.load(path,allow_pickle=False) as a:
            q,value,logq = (a[k] for k in ("q","value","logq"))
            proxy = a["proxy"] if delayed else None
            draws,actions,choices = (list(a[k]) for k in ("draws","actions","local"))
            for rng,state in zip(streams,json.loads(a["rng"].item()),strict=True):
                rng.bit_generator.state = state
            posterior.calls = json.loads(a["calls"].item())
    for _ in range(len(draws),steps):
        candidate, local = M["draw_transition_candidates"](
            q, proposal, streams, plan["kernel"]["local_probability"], np.array([0]), np.array([[.9]]))
        np.testing.assert_array_equal(candidate[local,1],q[local,1])
        actions.append(M["batch_transition"](posterior,proposal,streams,q,value,proxy,logq,candidate,local))
        draws.append(posterior.transform(q))
        choices.append(local)
    M["atomic_npz"](path,draws=np.array(draws),actions=np.array(actions),local=np.array(choices),
        q=q,value=value,logq=logq,proxy=[] if not delayed else proxy,
        calls=json.dumps(posterior.calls),rng=json.dumps([rng.bit_generator.state for rng in streams]))


def oracle(plan, output):
    output.mkdir(parents=True,exist_ok=False)
    cfg = plan["oracle"]
    rows = {}
    for case in O["MEANS"]:
        mean,mass = O["Known"](case).moments()
        for method in METHODS:
            stem = f"{case}-{method}"
            whole, split = [output/f"{stem}-{kind}.npz" for kind in ("continuous","resumed")]
            oracle_worker(plan,case,method,whole,cfg["steps"])
            oracle_worker(plan,case,method,split,cfg["split"])
            oracle_worker(plan,case,method,split,cfg["steps"],True)
            with np.load(whole,allow_pickle=False) as a,np.load(split,allow_pickle=False) as b:
                fields = replay(a,b)
                draws = b["draws"].swapaxes(0,1)
                for mask in (b["local"],~b["local"]):
                    assert np.any(mask & (b["actions"]==2))
            stats = M["diagnose"](draws,cfg["warmup"],{"axis":0,"upper_exclusive":.5})
            err = np.abs(np.asarray(stats["mean"])-mean)/stats["mean_mcse"]
            region = stats["region"]
            gates = {
                "mean": bool(err.max()<=cfg["max_mean_error_mcse"]),
                "region": abs(region["mass"]-mass)<=min(cfg["max_region_absolute_error"],
                                                      cfg["max_region_error_mcse"]*region["mean_mcse"]),
                "rhat":max(stats["rhat_rank"])<=cfg["max_rhat"],
                "bulk":min(stats["ess_bulk"])>=cfg["bulk_min"],
                "tail":min(stats["ess_tail"])>=cfg["tail_min"],
            }
            rows[stem] = {"gates":gates,"mean_error_mcse":err.tolist(),"analytic_mean":mean.tolist(),
                          "analytic_region_mass":mass,"stats":stats,"exact_checkpoint_fields":fields,
                          "archives":{a.name:DIGEST(a) for a in (whole,split)}}
            print(stem,gates,flush=True)
    WRITE(output/"oracle.json",{"passed":all(all(row["gates"].values()) for row in rows.values()),"cases":rows,
                                "split_at":cfg["split"]})


def physical(plan,paths,output):
    output.mkdir(parents=True,exist_ok=False)
    path = output/"proposal.json"
    fit = freeze(plan,paths,path)
    target, identity = M["load_target"](plan["law"])
    if any(identity[k]!=plan[k] for k in ("target_sha256","screen_sha256")):
        raise ValueError("R4 physical target differs from R1")
    settings = plan["pilot"]
    cfg = M["read"](M["CONFIG"])
    cfg.update(namespace=plan["namespace"],warmup=settings["warmup"],peak_boundary=settings["peak_boundary"])
    holds = [r["theta"] for r in M["read"](paths["holds"]).values()]
    starts = holds+M["read"](paths["original_starts"])["starts"][2:]
    rows = {}
    for method in METHODS:
        whole,split = [output/method/k for k in ("continuous","resumed")]
        stem = f"P-{method}"
        for folder in (whole,split):
            folder.mkdir(parents=True)
        def launch(folder, resume, stop):
            p = M["Posterior"](target,cfg)
            M["sample"]("P",method,p,fit,cfg,identity,folder,resume,stop,None,path,
                        fixed_budget=settings["steps"],initial=starts)
        # Check exact replay separately so the physical pilot has a fixed budget.
        budget = settings["pair_budget"]
        launch(whole,False,budget+1)
        launch(split,False,budget//2)
        launch(split,True,budget)
        # Compare the prefix from the uninterrupted checkpoint at the same step.
        full_file = whole/f"{stem}.npz"
        part_file = split/f"{stem}.npz"
        with np.load(full_file,allow_pickle=False) as a,np.load(part_file,allow_pickle=False) as b:
            for name in ("draws","actions","local"):
                np.testing.assert_array_equal(a[name][:,:budget],b[name])
        launch(split,True,budget+1)
        with np.load(full_file,allow_pickle=False) as a,np.load(part_file,allow_pickle=False) as b:
            fields = replay(a,b,("wall_seconds",))
        pilot = output/method/"pilot"
        pilot.mkdir()
        launch(pilot,False,settings["split"])
        launch(pilot,True,None)
        report = M["read"](pilot/f"{stem}.json")
        archive = pilot/f"{stem}.npz"
        with np.load(archive,allow_pickle=False) as a:
            draws, actions, choices = (a[k] for k in ("draws","actions","local"))
        assert draws.shape==(4,settings["steps"],10)
        np.testing.assert_array_equal(np.all(draws[:,1:]==draws[:,:-1],axis=-1),actions[:,1:]!=2)
        adjacent_local = choices[:,1:] & (actions[:,1:]==2)
        np.testing.assert_array_equal(draws[:,1:,:8][adjacent_local],draws[:,:-1,:8][adjacent_local])
        tail = draws[:,:,9]<settings["tail_boundary"]
        exit_steps = [int(np.flatnonzero(~trace)[0]+1) if not trace.all() else None for trace in tail[:2]]
        retained = tail[:,settings["warmup"]:]
        crossings = np.count_nonzero(retained[:,1:]!=retained[:,:-1],axis=1)
        post, local = actions[:,settings["warmup"]:],choices[:,settings["warmup"]:]
        rates = {key:float(np.mean(post[mask]==2)) for key,mask in (("local",local),("global",~local))}
        gates = {
            "historical_hold_exit": all(x is not None and x<=settings["max_hold_exit_step"] for x in exit_steps),
            "both_update_types_active": rates["local"]>=settings["min_local_acceptance"]
                                       and rates["global"]>=settings["min_global_acceptance"],
            "tail_crossings": bool(crossings.sum()>=settings["min_tail_crossings_total"]
                                   and crossings.min()>=settings["min_tail_crossings_per_chain"]),
            "no_numerical_failures": report["cost"]["fallback_failure"]==0 and report["cost"]["nonfinite_mesh"]==0,
        }
        rows[method] = {"gates":gates,"hold_exit_steps":exit_steps,"tail_crossings":crossings.tolist(),
                        "retained_acceptance":rates,"pilot_chain_sha256":DIGEST(archive),
                        "exact_checkpoint_fields":fields,"diagnostics":report}
        print(method,gates,exit_steps,crossings.tolist(),rates,flush=True)
    WRITE(output/"physical.json",{"passed":all(all(row["gates"].values()) for row in rows.values()),
          "methods":rows,"proposal_sha256":DIGEST(path),"protocol_sha256":DIGEST(PROTOCOL),
          "target_sha256":identity["target_sha256"],"screen_sha256":identity["screen_sha256"]})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("oracle","physical"))
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    plan,paths = inputs()
    if args.mode=="oracle":
        oracle(plan,args.output)
    else:
        physical(plan,paths,args.output)
