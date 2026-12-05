#!/usr/bin/env python3
"""Audit fixed-budget physical chains separately from their convergence verdict."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-closure.py")))
M = S["M"]
STATS = M["diagnose"]


def check(config, mode, law, folder):
    expected = config["fair_steps"] if mode=="fair" else config["repeat_steps"][law]
    observed = {}
    manifests = []
    for method in S["METHODS"]:
        stem = f"{law}-{method}"
        manifest = M["read"](folder/f"{stem}-run.json")
        receipt = M["read"](folder/f"{stem}.json")
        archive = folder/f"{stem}.npz"
        if (M["S"]["digest"](archive)!=receipt["sha256"] or manifest["fixed_budget"]!=expected
                or manifest["closure_protocol_sha256"]!=M["S"]["digest"](S["PROTOCOL"])):
            raise ValueError(f"Identity mismatch for {stem}")
        manifests.append(manifest)
        with np.load(archive,allow_pickle=False) as a:
            trace, actions = a["draws"],a["actions"]
            saved = json.loads(a["calls"].item())
            identity = json.loads(a["identity"].item())
        if saved!=receipt["cost"] or any(manifest[k]!=v for k,v in identity.items()):
            raise ValueError(f"Archive metadata disagrees for {stem}")
        if trace.shape!=(4,expected,10) or not np.isin(actions,[0,1,2,3]).all():
            raise ValueError(f"Incomplete or malformed trace for {stem}")
        np.testing.assert_array_equal(np.all(trace[:,1:]==trace[:,:-1],axis=-1),actions[:,1:]!=2)
        count = np.bincount(actions.ravel(),minlength=4)
        expected_full = int(count[1]+count[2]+4)
        delayed = method=="delayed_acceptance_mh"
        calls = receipt["cost"]
        if calls["full"]!=expected_full or calls["screen"]!=(actions.size-count[3]+4 if delayed else 0):
            raise ValueError(f"Invalid likelihood accounting for {stem}")
        if calls.get("fallback_failure",0) or calls.get("prior_boundary",0)!=count[3]:
            raise ValueError(f"Numerical failure or boundary accounting mismatch for {stem}")
        stats=STATS(trace,config["warmup"],M["REGION"])
        region=stats["region"]
        gates={
            "rhat":max(stats["rhat_rank"])<=config["rhat_max"],
            "bulk":min(stats["ess_bulk"])>=config["bulk_min"],
            "tail":min(stats["ess_tail"])>=config["tail_min"],
            "crossings":min(region["transitions_per_chain"])>=config["crossings_min_per_chain"],
            "region_mcse":region["mean_mcse"] is not None and region["mean_mcse"]<=config["region_mcse_max"],
        }
        if gates!=receipt["gates"]:
            raise ValueError(f"Diagnostic mismatch for {stem}")
        for field in ("rhat_rank","ess_bulk","ess_tail","mean_mcse","mean"):
            np.testing.assert_allclose(np.asarray(stats[field],dtype=float),
                                       np.asarray(receipt["diagnostics"][field],dtype=float),
                                       rtol=1e-10,atol=1e-12)
        elapsed=receipt["wall_seconds"]
        observed[method]={"converged":all(gates.values()),"gates":gates,
            "rhat_max":max(stats["rhat_rank"]),"bulk_min":min(stats["ess_bulk"]),
            "tail_min":min(stats["ess_tail"]),"region":region,"steps_per_chain":expected,
            "calls":calls,"wall_seconds":elapsed,"acceptance":float(count[2]/actions.size),
            "per_parameter":{"rhat_rank":stats["rhat_rank"], "ess_bulk":stats["ess_bulk"],
                             "ess_tail":stats["ess_tail"]},
            "stage_one_pass_fraction":float((count[1]+count[2])/(actions.size-count[3])) if delayed else None,
            "stage_two_conditional":float(count[2]/(count[1]+count[2])) if delayed else None,
            "bulk_ess_per_hour":3600*min(stats["ess_bulk"])/elapsed,
            "tail_ess_per_hour":3600*min(stats["ess_tail"])/elapsed}
    a,b=manifests
    keys=("starts","proposal_sha256","bundle_sha256","whitening_sha256","weights_sha256","solver")
    matched={key:a[key]==b[key] for key in keys}
    if mode=="fair" and not all(matched.values()):
        raise ValueError("Fair control inputs or starts differ")
    if set(map(tuple,a["seed_keys"])) & set(map(tuple,b["seed_keys"])):
        raise ValueError("Methods reused RNG streams")
    old={method:M["read"](S["SOURCE"]/law/f"{law}-{method}.json") for method in S["METHODS"]}
    for method,row in observed.items():
        prior_run = M["read"](S["SOURCE"]/law/f"{law}-{method}-run.json")
        new_run = manifests[S["METHODS"].index(method)]
        if set(map(tuple,prior_run["seed_keys"])) & set(map(tuple,new_run["seed_keys"])):
            raise ValueError("Repeat reused original RNG streams")
        previous=old[method]["diagnostics"]["region"]
        region=row["region"]
        discrepancy=abs(region["mass"]-previous["mass"])/np.hypot(region["mean_mcse"],previous["mean_mcse"])
        row["region_vs_original_combined_mcse"]=float(discrepancy)
        row["repeat_region_agreement"]=bool(discrepancy<=config["agreement_mcse_max"])
    qualified=all(r["converged"] and (mode=="fair" or r["repeat_region_agreement"]) for r in observed.values())
    regions=[row["region"] for row in observed.values()]
    region_gap=abs(regions[0]["mass"]-regions[1]["mass"])
    return {"protocol_complete":True,"convergence_and_agreement_passed":qualified,
            "between_method_region_mass_gap":region_gap,
            "timing_eligible_as_posterior_efficiency":all(r["converged"] for r in observed.values()),
            "matched":matched,"methods":observed}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fair","repeat"))
    p.add_argument("law",choices=("G","P"))
    p.add_argument("--input",type=Path,required=True)
    a=p.parse_args()
    cfg=M["read"](S["PROTOCOL"])
    M["S"]["write"](a.input/"audit.json",check(cfg,a.mode,a.law,a.input))


if __name__=="__main__":
    main()
