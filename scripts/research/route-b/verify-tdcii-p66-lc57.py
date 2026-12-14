#!/usr/bin/env python3
"""Verify the LC5.7 archive, decisions, and likelihood timing output."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import runpy

import numpy as np

ROOT = Path.cwd()
R = runpy.run_path(str(ROOT/"scripts/research/route-b/run-tdcii-p66-lc57.py"))
read, digest, check, archive = (R[k] for k in ("read","digest","check","numpy_archive"))
HERE = ROOT/"results/research/route-b/p66-tdcii-lc57"


def identity(receipt, expected):
    for key,value in expected.items():
        check(receipt[key]==value,f"Receipt identity {key}")


def verify(folder):
    cfg,phys,*_ = R["settings"]()
    physical = folder/"physical"
    mixture = folder/"synthetic"
    expected = dict(config_sha256=digest(R["CONFIG"]),protocol_sha256=digest(R["PROTOCOL"]),
                    runner_sha256=digest(ROOT/"scripts/research/route-b/run-tdcii-p66-lc57.py"))
    gen = read(physical/"generation.json")
    cohort = read(physical/"cohort/physical.json")
    mix = read(mixture/"mixture.json")
    pair = read(physical/"pairs/pairs.json")
    ev = read(folder/"evaluation/evaluation.json")
    timing = read(folder/"timing/timing.json")
    kernel = read(folder/"kernel/kernel.json")
    decision = read(folder/"decision/decision.json")
    # Before publishing, the mixture loader was narrowed to open only one
    # split. Its earlier exact source is reconstructed for the frozen receipts.
    runner = ROOT/"scripts/research/route-b/run-tdcii-p66-lc57.py"
    current = runner.read_text()
    narrow = ('        with np.load(source / "mixture.npz", allow_pickle=False) as arrays:\n'
              '            a = {k.split("/")[1]: arrays[k] for k in arrays.files if k.startswith(name + "/")}\n')
    original = ('        arrays = numpy_archive(source / "mixture.npz")\n'
                '        a = {k.split("/")[1]: v for k,v in arrays.items() if k.startswith(name + "/")}\n')
    check(current.count(narrow)==1,"Mixture loader source marker")
    prior_identity = {**expected,"runner_sha256":sha256(current.replace(narrow,original).encode()).hexdigest()}
    for receipt in (gen,mix,read(physical/"matched.json")):
        identity(receipt,prior_identity)
    for receipt in (ev,timing,kernel,decision):
        identity(receipt,expected)
    previous = read(R["PREVIOUS_CONFIG"])
    for r in (cohort,pair):
        identity(r,dict(config_sha256=digest(R["PREVIOUS_CONFIG"]),
                        protocol_sha256=digest(R["ARCHIVE"]/"p66-tdcii-lc56/protocol.md"),
                        runner_sha256=cfg["source_sha256"]["scripts/research/route-b/run-tdcii-p66-lc56.py"]))
    check(gen["passed"] and cohort["passed"] and gen["observations"]==2080,"Physical gate")
    identity(gen,dict(matched=digest(physical/"matched.npz"),
                      physical=digest(physical/"cohort/physical.json"),pair=digest(physical/"pairs/pairs.json")))
    check(digest(physical/"cohort/reference.npz")==cohort["reference_sha256"],"Reference identity")
    check(digest(physical/"pairs/pairs.npz")==pair["pairs_archive_sha256"],"Pair identity")
    check(digest(mixture/"mixture.npz")==mix["archive_sha256"],"Mixture identity")
    check(digest(folder/"kernel/kernel.npz")==kernel["archive_sha256"],"Covariance kernel identity")
    check(digest(folder/"evaluation/predictions.npz")==ev["predictions_sha256"],"Predictions identity")
    check(timing["kernel_sha256"]==kernel["archive_sha256"]
          and timing["physical_sha256"]==digest(physical/"generation.json"),"Timing lineage")
    check(not any(gen["intersection_with_lc56"].values()),"LC5.6 realization reuse")
    check(not set(cfg["physical_namespaces"].values()) & set(previous["namespaces"].values()),"Stream overlap")
    hashes = set()
    for split,x in cohort["splits"].items():
        p = physical/"cohort"
        check(x["observation_sha256"]==digest(p/f"{split}.npz") and
              x["label_sha256"]==digest(p/f"{split}-labels.npz"),"Observation and label hashes")
        a,b = archive(p/f"{split}.npz"),archive(p/f"{split}-labels.npz")
        ids = a["observation_sha256"].tolist()
        check(ids==b["observation_sha256"].tolist() and ids==[R["J"].row_hash(y) for y in a["observation"]],
              "Join identity")
        check(len(set(ids))==len(ids) and not set(ids)&hashes,"Observation reuse")
        hashes.update(ids)
        check(b["role"].item()==("training" if split=="train" else "diagnostic"),"Cohort label role")
    check(len(hashes)==2080,"Cohort accounting")
    check(mix["analytic_oracle_score_fd"]<1e-6 and kernel["max_whitened_error"]<1e-7,"Oracle replay")
    fit_hashes = {}
    total_fit = 0
    complete_jobs = {}
    expected_jobs = {(a,s) for a in cfg["arms"] for s in cfg["seeds"]}
    for kind in ("physical","mixture"):
        p = folder/f"fits-{kind}"
        f = read(p/"fits.json")
        identity(f,expected)
        check(f["domain"]==kind and f["rows"]==1024 and not f["locked_data_access"],"Fit scope")
        inputs = ({k:digest(physical/"cohort"/f"{k}.npz") for k in ("train","train-labels","reference")}
                  if kind=="physical" else {"mixture_sha256":digest(mixture/"mixture.npz")})
        check(f["input_hashes"]==inputs,"Fit input custody")
        check({(x["arm"],x["seed"]) for x in f["jobs"]}==expected_jobs
              and len(f["jobs"])==len(expected_jobs),"Fit grid")
        completed = set()
        for j in f["jobs"]:
            if j["status"]!="ok":
                check(bool(j.get("error")),"Fit failure without explanation")
                continue
            check(set(j["files"])=={"1000","5000","20000","wall"},"Checkpoint grid")
            for name,token in j["files"].items():
                w = p/token["path"]
                check(digest(w)==token["sha256"],"Frozen weight digest")
                a = archive(w)
                check(a["count"].item()==token["updates"],"Archived step")
                if name=="wall":
                    check(token["stable_seconds"]<=cfg["cost"]["equal_wall_seconds"],"Wall-clock budget")
                else:
                    check(token["updates"]==int(name),"Update budget")
            completed.add((j["arm"],j["seed"]))
        complete_jobs[kind] = completed
        fit_hashes[kind] = digest(p/"fits.json")
        total_fit += len(completed)
    identity(ev,dict(physical_fit_sha256=fit_hashes["physical"],mixture_fit_sha256=fit_hashes["mixture"]))
    identity(decision["provenance"],dict(physical_generation=digest(physical/"generation.json"),
              mixture_generation=digest(mixture/"mixture.json"),evaluation=digest(folder/"evaluation/evaluation.json"),
              timing=digest(folder/"timing/timing.json")))
    check(decision["fit_count"]==total_fit and decision["long_chains_paused"],"Decision scope")
    data = {k:R["dataset"]("physical",physical,k,phys) for k in ("ten_test","G_control")}
    mdata = {k:R["dataset"]("mixture",mixture,k,phys) for k in ("direction_test","ten_test")}
    g, p = data["G_control"],data["ten_test"]
    mask = np.isin(g["center"],p["center"])
    check(set(g["center"][mask])==set(p["center"]) and
          np.unique(g["center"][mask],return_counts=True)[1].tolist()==[16]*16,
          "Paired broad G/P conditions")
    check(len(p["center"])==256,"Prespecified unseen P size")
    pairs = {k:R["pair_data"]("mixture",mixture,k,v,phys,cfg) for k,v in mdata.items()}
    stats = R["stats"]
    gates = cfg["primary"]
    numerical = cfg["numerical"]
    failures = 0
    with np.load(folder/"evaluation/predictions.npz",allow_pickle=False) as a:
        scope = "physical"
        for item in decision["arms"]:
            arm, screen = item["arm"],item["screen"]
            if screen["status"]!="complete":
                failures += 1
                continue
            acc, pnll, gnll = [],[],[]
            for seed, ms in zip(cfg["seeds"],screen["mixture"],strict=True):
                model = f"{arm}-{seed}-20000"
                tag = f"{scope}/{model}"
                pg = a[f"{tag}/ten_test/pred"][:,1]
                t,j = p["joint"][:,1],p["gaussian"][:,1]
                acc.append((pg-t)**2-(j-t)**2)
                pnll.append(a[f"{tag}/ten_test/nll"]+R["normal_density"](p)/60)
                gnll.append((a[f"{tag}/G_control/nll"]+R["normal_density"](g)/60)[mask])
                mixed, base = [],[]
                for name,(pair_data, r) in pairs.items():
                    mixed.append(a[f"mixture/{model}/{name}/ratios"]-r)
                    base.append(pair_data["g_ratio"]-r)
                rmse = np.sqrt(np.mean(np.concatenate(mixed)**2))
                zero = np.sqrt(np.mean(np.concatenate(base)**2))
                np.testing.assert_allclose([rmse,zero],[ms["rmse_nat"],ms["zero_rmse_nat"]],atol=1e-13)
                check(ms["passed"]==bool(rmse<=min(gates["mixture_pair_abs"],gates["mixture_pair_ratio"]*zero)),
                      "Mixture decision")
            for src,center,key in ((acc,p["center"],"P_ACC_AST"),(pnll,p["center"],"P_NLL"),
                                   (gnll,g["center"][mask],"G_NLL")):
                result = stats(np.asarray(src).mean(axis=0),center,cfg,True)
                np.testing.assert_allclose(result["upper95"],screen[key]["upper95"],atol=1e-12)
                np.testing.assert_allclose(result["mean"],screen[key]["mean"],atol=1e-12)
            criteria = item["gates"]
            for key,title,limit in (("primary_risk","P_ACC_AST","excess_risk_limit"),
                                    ("P_nll","P_NLL","excess_nll_limit"),("G_nll","G_NLL","excess_nll_limit")):
                check(criteria[key]==(screen[title]["upper95"]<=gates[limit]),"Physical decision")
            flow_pass = True
            for domain in ("physical","mixture"):
                for seed in cfg["seeds"]:
                    f = ev["flow"][f"{domain}/{arm}-{seed}"]
                    probes = f["probe"]
                    check(len(probes)==(7 if domain=="physical" else 13),"Probability-flow matrix")
                    stencil = f["score_stencil"]
                    if all(row["status"]=="ok" for row in probes):
                        passed = (np.ptp([r["tighter_error_nat"] for r in probes])<=numerical["lc1_range_nat"]
                                  and max(abs(r["strict_minus_tighter_nat"]) for r in probes)<numerical["strict_or_terminal_nat"]
                                  and max(abs(r["normal_terminal_minus_exact_nat"]) for r in probes)<numerical["strict_or_terminal_nat"]
                                  and max(max(r["score_ad_max"],r["trace_ad_abs"]) for r in probes)<1e-9
                                  and max(stencil["max_half_step_error"],stencil["max_step_difference"])<=numerical["score_fd_max"])
                    else:
                        passed = False
                    check(f["passed"]==bool(passed),"Numerical decision")
                    flow_pass = flow_pass and passed
            check(criteria["numerical"]==bool(flow_pass),"Model numerical decision")
            check(criteria["mixture"]==all(x["passed"] for x in screen["mixture"]),"Mixture model decision")
            check(criteria["complete"],"Decision requires complete matrix")
            check(item["eligible"]==all(criteria.values()),"Overall decision")
        margins = []
        cost_keys = set()
        probe_ids = timing["indices"]
        for entry in timing["arms"]:
            name = entry["arm"]
            if entry["failures"]:
                check(not entry["passed"], "Missing timing case accepted")
                continue
            check(len(entry["steady_seconds"])==cfg["cost"]["timing_cases"],"Timing denominator")
            p95 = float(np.quantile(entry["steady_seconds"],.95))*1000
            np.testing.assert_allclose(p95,entry["p95_ms"],atol=1e-12)
            check(entry["passed"]==bool(p95<=cfg["cost"]["p95_full_ms"]),"Timing gate")
            if entry["passed"]:
                cost_keys.add((name,entry["seed"]))
            key = name if entry["seed"] is None else f'{name}-{entry["seed"]}-20000'
            expected_log = -60*a[f"physical/{key}/ten_test/nll"][probe_ids]
            margins.append(float(np.max(np.abs(entry["values"]-expected_log))))
        check(max(margins)<1e-7,"Timed likelihood differs from archive")
    eligible = [r["arm"] for r in decision["arms"] if r["eligible"]]
    for item in decision["arms"]:
        arm = item["arm"]
        jobs = [r for domain in ("physical","mixture") for r in read(folder/f"fits-{domain}"/"fits.json")["jobs"]
                if r["arm"]==arm]
        budget = all(r["cost_passed"] for r in jobs) and all((arm,s) in cost_keys for s in cfg["seeds"])
        check(item["gates"]["cost"]==budget,"Cost decision")
    check(eligible==decision["eligible"] and (decision["selected"] in eligible if eligible else decision["selected"] is None),
          "Promotion receipt")
    return dict(verified=True,fits=total_fit,finite_fit_grid_failures=failures,decision=decision["status"],
                observations=len(hashes),max_timed_likelihood_error_nat=max(margins),eligible_arms=eligible,
                p66_long_chains_paused=True,lc58_material_opened=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    print(json.dumps(verify(p.parse_args().root),indent=2))
