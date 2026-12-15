#!/usr/bin/env python3
"""Run the one-shot, independent LC3 precision replication."""
import argparse
import fcntl
from pathlib import Path
import runpy
from time import monotonic

import numpy as np
from scipy.stats import t


SOURCE = Path("scripts/research/route-b")
FROZEN = Path("results/research/route-b/p66-tdcii-lc58-lc3-precision/plan.json")
LIVE = Path("runs/research/route-b/tdcii-lc58-lc3-precision")
ORIGINAL = Path("runs/research/route-b/tdcii-lc58-confirmation")
PLAN_SHA = "9782ca2aac2a6b74c7dde0b467b66c842ce00ab3cc259630557c7531bb146e45"
API = runpy.run_path(str(SOURCE / "run-tdcii-p66-lc58-confirm.py"))
check, read, digest, write, arrays = (API[k] for k in ("check", "read", "digest", "write", "load_npz"))


def setup():
    check(digest(FROZEN) == PLAN_SHA, "Frozen supplemental plan")
    plan = read(FROZEN)
    for path, sha in plan["hashes"].items():
        check(digest(Path(path)) == sha, f"Frozen supplemental input {path}")
    for path, sha in API["PINNED"].items():
        check(digest(path) == sha, f"Frozen original input {path}")
    original_plan = read(API["PREP"] / "confirmation-plan.json")
    original = read(ORIGINAL / "run.json")
    check(original == API["expected_run"]("formal", original_plan), "Original target and full source identity")
    run_hash = digest(ORIGINAL / "run.json")
    bindings,*_ = API["stage_bindings"](ORIGINAL, "generate", original, run_hash)
    original_lc3 = read(ORIGINAL / "lc3/receipt.json")
    frozen_receipt = Path("results/research/route-b/p66-tdcii-lc58-lc3/lc3/receipt.json")
    check(digest(ORIGINAL / "lc3/receipt.json") == digest(frozen_receipt)
          and original_lc3["result"]["passed"] is False
          and bindings["lc1"] == original_lc3["bindings"]["lc1"]
          and bindings["lc2"] == original_lc3["bindings"]["lc2"], "Preserved original LC3 and LC1/LC2 lineage")
    check(not (ORIGINAL / "lc4").exists(), "Original LC4 has not started")
    P = runpy.run_path(str(SOURCE / "run-tdcii-p66-lc58-prep.py"))
    s = P["setup"]()
    check(plan["weight_sha256"] == {seed:digest(Path(path)) for seed,path in s["weights"]["physical"].items()},
          "Frozen physical EMA hashes")
    np.testing.assert_array_equal(s["centers"][plan["center"]], plan["theta"])
    np.testing.assert_array_equal(s["dirs"][plan["direction_index"]], plan["direction_vector"])
    check(s["cfg"]["seeds"] == plan["seeds"] and s["cfg"]["lambda"] == plan["lambda_value"]
          and s["cfg"]["positions"] == plan["coordinate_positions"]
          and s["phys"]["phase_and_component_tags"] == plan["stream_tags"]
          and original_plan["thresholds"] == plan["thresholds"]
          and original_plan["formal_family_size"] == plan["reference_family_size"]
          and original_plan["alpha_family"] == plan["alpha_family"], "Unchanged scientific gates")
    history = set(original["namespaces"].values()) | set(API["DEVELOPMENT"].values())
    history |= set(s["cfg"]["dev_namespaces"].values()) | {s["cfg"]["historical_sealed_namespace"]}
    history |= {v for key in ("physical","mixture") for v in s["shrink"][key].values() if type(v) is int}
    current = {plan["namespace"], plan["unused_p_namespace"]}
    check(len(current) == 2 and not history & current, "Independent follow-up streams")
    manifest = dict(plan_sha256=PLAN_SHA, executor_sha256=digest(Path(__file__)),
                    original_run_sha256=run_hash, original_lc3_receipt_sha256=digest(frozen_receipt),
                    lc1=bindings["lc1"], lc2=bindings["lc2"], namespaces={"G":plan["namespace"]},
                    chunk_size=plan["chunk_rows"],
                    counts=[dict(center=plan["center"], law=plan["law"], count=plan["n"])],
                    p66_long_chains_paused=True, original_cohort_appended=False)
    return plan,P,s,manifest,original


def disjoint(observations, original):
    original_rows, prior = API["inventory"](ORIGINAL / "chunks", original, digest(ORIGINAL / "run.json"))
    check(prior == read(ORIGINAL / "lc3/receipt.json")["bindings"]["chunk_receipts"],
          "Exact original generation inventory")
    dev = arrays(API["PREP"].parent / "p66-tdcii-lc58-executor/development-observations.npz")
    report = {}
    for key in ("observation_hash", "noise_hash", "foreground_hash"):
        historical = {v for _,row in original_rows for v in row[key]}
        rehearsal = {v for k,a in dev.items() if k.endswith(f"/{key}") for v in a}
        new = {v for _,row in observations for v in row[key]}
        report[key] = {"original":len(new & historical), "rehearsal":len(new & rehearsal)}
        check(not any(report[key].values()), "Physical stream overlap")
    return report


def generate(plan,P,s,manifest,original,run_hash):
    root = LIVE / "chunks"
    existing, _ = API["inventory"](root,manifest,run_hash,partial=True)
    all_specs = list(API["specs"](manifest))
    if len(existing) == len(all_specs):
        disjoint(existing, original)
        return
    start=monotonic()
    previous=API["committed_seconds"](root)
    gen=runpy.run_path(str(SOURCE/"lc58_confirmation_generate.py"))["make_generator"](
        P,s,{"G":plan["namespace"],"P":plan["unused_p_namespace"]})
    for index,spec in enumerate(all_specs[len(existing):]):
        tick=start if index==0 else monotonic()
        values=gen(spec["center"],spec["law"],spec["start"],spec["stop"])
        API["budget"](P,plan,start,previous)
        API["save_chunk"](root,spec,run_hash,values,monotonic()-tick)
    observations,_=API["inventory"](root,manifest,run_hash)
    disjoint(observations,original)


def targeted_scores(P,s,op,weights,online,plan,data):
    theta=np.asarray(plan["theta"])
    v=np.asarray(plan["direction_vector"])
    y,cov=data["y"],data["C"]
    z,q,det=P["state"](cov,y,theta,s)
    gauge=P["H"]["gauge"](cov,data["C_score"][plan["direction_index"]])
    dz=-(z @ gauge.T)
    dq=np.broadcast_to(2*v/np.diff(s["bounds"],axis=1).ravel(),(len(y),1,10))
    ddet=-np.trace(gauge)
    analytic=np.column_stack((-np.sum(z*dz,axis=1)+ddet,*[
        np.asarray(op["parameter"](w,z,q,dz[:,None,:],dq))[:,0]+ddet for w in weights]))
    def log_at(p):
        return P["density"](op,weights,*P["state"](online(p),y,p,s))
    h=plan["thresholds"]["h"]
    finite=np.stack([(log_at(theta+delta*v)-log_at(theta-delta*v))/(2*delta) for delta in (h,h/2)])
    check(np.isfinite(analytic).all() and np.isfinite(finite).all(), "Nonfinite required score")
    return dict(analytic=analytic,finite=finite,replicate=data["replicate"],observation_hash=data["observation_hash"])


def score_blocks(plan,P,s,op,weights,online,observations,inputs,run_hash):
    root=LIVE/"scores"
    values,receipts=[],{}
    expected={API["chunk_path"](root,spec).name for spec,_ in observations}
    if root.is_dir():
        check({p.name for p in root.iterdir() if not p.name.startswith(".pending-")} <= expected,
              "Unexpected score block")
    start=monotonic()
    previous=API["committed_seconds"](LIVE/"chunks")+API["committed_seconds"](root)
    for index,(spec,data) in enumerate(observations):
        location=API["chunk_path"](root,spec)
        source=inputs[location.name]
        if not location.exists():
            tick=start if index==0 else monotonic()
            scored=targeted_scores(P,s,op,weights,online,plan,data)
            API["budget"](P,plan,start,previous)
            with API["transaction"](location) as temp:
                np.savez_compressed(temp/"data.npz",**scored)
                write(temp/"receipt.json",dict(spec=spec,run_sha256=run_hash,source_sha256=source,
                      data_sha256=digest(temp/"data.npz"),wall_seconds=monotonic()-tick))
        path=location/"receipt.json"
        receipt=read(path)
        check(receipt["spec"]==spec and receipt["run_sha256"]==run_hash and receipt["source_sha256"]==source
              and receipt["data_sha256"]==digest(location/"data.npz"), "Mismatch in saved score block")
        scored=arrays(location/"data.npz")
        count=len(data["y"])
        check(scored["analytic"].shape==(count,3) and scored["finite"].shape==(2,count,3)
              and all(scored[k].dtype==np.float64 and np.isfinite(scored[k]).all() for k in ("analytic","finite")),
              "Invalid score block shape or dtype")
        for field in ("replicate","observation_hash"):
            np.testing.assert_array_equal(scored[field],data[field])
        marker=LIVE/"scores-committed"/location.name/"receipt.json"
        if not marker.exists():
            API["commit_marker"](root,location)
        receipts[location.name]=digest(path)
        check(read(marker)=={"chunk_receipt_sha256":receipts[location.name]}, "Score block marker")
        values.append(scored)
    check({p.name for p in (LIVE/"scores-committed").iterdir() if not p.name.startswith(".pending-")}==expected,
          "Exact committed score inventory")
    return ({k:np.concatenate([a[k] for a in values],axis=1 if k=="finite" else 0) for k in values[0]},receipts)


def finish(plan,P,s,manifest,original,run_hash):
    observations,inputs=API["inventory"](LIVE/"chunks",manifest,run_hash)
    overlap=disjoint(observations,original)
    op,weights=P["models"](s)
    online=P["kernel"]()
    data,score_receipts=score_blocks(plan,P,s,op,weights,online,observations,inputs,run_hash)
    theta=np.asarray(plan["theta"])
    first=observations[0][1]["y"][0]
    probes=[]
    for _,row in observations:
        z,_,_=P["state"](row["C"],row["y"],theta,s)
        norms=np.sum(z*z,axis=1)
        j=int(np.argmax(norms))
        probes.append((float(norms[j]),int(row["replicate"][j]),row["y"][j]))
    norm,tail_idx,tail=max(probes,key=lambda x:x[0])
    witnesses={0:first,tail_idx:tail}
    start=monotonic()
    limits=plan["thresholds"]
    n=plan["n"]
    np.testing.assert_array_equal(data["replicate"], np.arange(n))
    audit,rows=[],[]
    alpha=plan["alpha_family"]/(2*plan["reference_family_size"])
    critic=float(t.isf(alpha,n-1))
    scoped_s={**s,"dirs":np.asarray([plan["direction_vector"]])}
    for col,(seed,w) in enumerate(zip(plan["seeds"],weights,strict=True),1):
        terminal,ode=0.,0.
        for idx,y in witnesses.items():
            exact,refine,term=P["ode_stencil"](scoped_s,op,w,y[None,:],theta,online)
            check(np.isfinite(exact).all() and np.isfinite(refine).all() and np.isfinite(term),"Finite ODE witness")
            audit.append(dict(seed=seed,replicate=idx,observation_hash=str(data["observation_hash"][idx]),
                         role="first" if idx==0 else "max_white_norm",tighter_vs_analytic_nat_per_u=exact,
                         strict_vs_tighter_nat_per_u=refine,normal_terminal_sensitivity_nat=term))
            terminal=max(terminal,float(term))
            ode=max(ode,float(exact[0]),float(refine[0]))
        sample=data["finite"][1,:,col]
        step=float(np.max(np.abs(sample-data["finite"][0,:,col])))
        ad=float(np.max(np.abs(data["analytic"][:,col]-sample)))
        mean,sd=float(sample.mean()),float(sample.std(ddof=1))
        mcse=sd/np.sqrt(n)
        statistical=critic*mcse
        width=statistical+step+ode
        interval=[mean-width,mean+width]
        bound=limits["equivalence_abs_nat_per_u"]
        power=P["detection_power"](n,sd,alpha,bound) if sd else 1.
        numeric=max(step,ad,ode)<=limits["derivative_numerical_budget_each"] and terminal<limits["lc1_refinement_and_terminal_sensitivity_nat"]
        if not numeric:
            status="numerical_budget_failed"
        elif interval[0]>bound or interval[1]<-bound:
            status="failed_material_shift"
        elif interval[0]>=-bound and interval[1]<=bound and width<=limits["buffered_halfwidth"] and power>=limits["target_power"]:
            status="passed_equivalent"
        else:
            status="insufficient_evidence"
        gaussian=data["finite"][1,:,0]
        rows.append(dict(seed=seed,center=plan["center"],law=plan["law"],direction=plan["direction"],
                         condition=plan["condition"],intended_n=n,received_n=n,valid_n=n,
                         mean_nat_per_u=mean,sd_nat_per_u=sd,mcse_nat_per_u=mcse,bonferroni_t=critic,
                         statistical_halfwidth=statistical,interval_with_numeric_buffer=interval,
                         buffered_halfwidth=width,halfstep_vs_fullstep_max=step,analytic_vs_halfstep_max=ad,
                         ode_buffer=ode,terminal_probe_max=terminal,two_sided_power_at_0_5_shift=power,
                         gaussian_mean_nat_per_u=float(gaussian.mean()),
                         paired_B_minus_G_mean_nat_per_u=float((sample-gaussian).mean()),
                         paired_B_minus_G_sd_nat_per_u=float((sample-gaussian).std(ddof=1)),
                         status=status,numeric_passed=numeric,passed=status=="passed_equivalent"))
    seconds,rss=API["budget"](P,plan,start,API["committed_seconds"](LIVE/"chunks")+API["committed_seconds"](LIVE/"scores"))
    passed=all(x["passed"] for x in rows)
    status={k:sum(x["status"]==k for x in rows) for k in
            ("passed_equivalent","numerical_budget_failed","failed_material_shift","insufficient_evidence")}
    with API["transaction"](LIVE/"retest") as tmp:
        path=tmp/"retest-scores.npz"
        np.savez_compressed(path,**data)
        write(tmp/"receipt.json",dict(error=None,wall_seconds=seconds,peak_rss_bytes=rss,
            artifacts={path.name:digest(path)},bindings=dict(plan_sha256=PLAN_SHA,run_sha256=run_hash,
                chunk_receipts=inputs,score_receipts=score_receipts,original_lc3=manifest["original_lc3_receipt_sha256"]),
            result=dict(passed=passed,n=n,required_tests=rows,ode_audits=audit,status_counts=status,
                namespace=plan["namespace"],fingerprint_overlap=overlap,max_whitened_norm_sq=norm,
                lc4_supplemental_grid_eligible=passed,lc4_executed=False,p66_long_chains_paused=True)))
    with API["transaction"](LIVE/"stage-committed"/"retest") as tmp:
        write(tmp/"receipt.json",{"stage_receipt_sha256":digest(LIVE/"retest/receipt.json")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","score"))
    stage=parser.parse_args().stage
    plan,P,s,manifest,original=setup()
    API["resource_preflight"](LIVE.resolve(),plan)
    if not LIVE.exists():
        check(stage=="generate","Missing frozen run")
        with API["transaction"](LIVE) as temp:
            write(temp/"run.json",manifest)
    path=LIVE/"run.json"
    check(read(path)==manifest,"Supplemental checkpoint target changed")
    run_hash=digest(path)
    with (LIVE/".lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=="generate":
            generate(plan,P,s,manifest,original,run_hash)
        else:
            check(not (LIVE/"retest").exists(),"One-shot scientific decision already recorded")
            finish(plan,P,s,manifest,original,run_hash)


if __name__=="__main__":
    main()
