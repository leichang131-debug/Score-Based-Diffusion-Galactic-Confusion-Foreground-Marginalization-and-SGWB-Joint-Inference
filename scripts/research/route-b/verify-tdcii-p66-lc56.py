#!/usr/bin/env python3
"""Verify LC5.6 splits, numerical checks and archived learning curves."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

ROOT=Path.cwd()
OUT=ROOT/"results/research/route-b/p66-tdcii-lc56"
CONFIG=ROOT/"configs/research/route-b/tdcii-p66-lc56.json"
RUNNER=ROOT/"scripts/research/route-b/run-tdcii-p66-lc56.py"
EVAL=("dev","seen_test","direction_test","ten_test","G_control")


def load(path):
    return json.loads(path.read_text())


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def row_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(actual, stated):
    np.testing.assert_allclose(actual,stated,atol=1e-10,rtol=1e-11)


def verify(folder):
    cfg=load(CONFIG)
    physical=load(folder/"physical.json")
    fit=load(folder/"training.json")
    eval_doc=load(folder/"evaluation.json")
    pair=load(folder/"pairs.json")
    for file,fingerprint in cfg["sha256"].items():
        check(hash_file(ROOT/file)==fingerprint,f"Input {file}")
    runner = RUNNER.read_bytes()
    full_sha = hashlib.sha256(runner).hexdigest()
    # Generation ran with the physical-stage source before the other stages
    # were appended. Verify the exact historical prefix and its end.
    boundary = runner.index(b"\n\ndef pair_references")
    source_shas = {full_sha, hashlib.sha256(runner[:boundary]).hexdigest()}
    for receipt in (physical,fit,eval_doc,pair):
        check(receipt["config_sha256"]==hash_file(CONFIG) and receipt["protocol_sha256"]==hash_file(OUT/"protocol.md"),
              "Frozen design")
        allowed = source_shas if receipt is physical else {full_sha}
        check(receipt["runner_sha256"] in allowed, "Runner identity")
        check(receipt["peak_rss_bytes"]<=cfg["budgets"]["rss_gib"]*2**30 and
              receipt["elapsed_seconds"]<=cfg["budgets"]["max_seconds_compute"],"Resources")
    check(hash_file(folder/"reference.npz")==physical["reference_sha256"],"Reference array")
    check(pair["pairs_archive_sha256"]==hash_file(folder/"pairs.npz") and
          pair["physical_hash"]==hash_file(folder/"physical.json"),"Pair covariance lineage")
    check(eval_doc["pair_reference_sha256"]==hash_file(folder/"pairs.json") and
          eval_doc["training_sha256"]==hash_file(folder/"training.json") and
          eval_doc["prediction_sha256"]==hash_file(folder/"predictions.npz"),"Evaluation lineage")
    check(not eval_doc["test_used_for_selection"] and not fit["test_data_access"] and
          cfg["pd_no_sampling"] and not cfg["locked_test_access"],"Scope")
    gates=cfg["gates"]
    check(physical["passed"] and physical["G_anchor_density_error_nat"]<=gates["exact_G_center_abs_nat"] and
          physical["DWD_overlap_relative"]<=gates["component_cov_rel"] and
          max(x["abs_error"] for x in physical["label_checks"])<=gates["label_replay_max"] and
          physical["conditional_noise_chi2_deviation_sigma"]<=gates["max_residual_noise_deviation"],"Numerical physical gates")
    with np.load(folder/"reference.npz",allow_pickle=False) as f:
        theta,bounds,vectors=f["theta"],f["bounds"],f["vectors"]
    np.testing.assert_array_equal(theta,[r["theta"] for r in physical["centers"]])
    check(theta.shape==(68,10) and vectors.shape==(13,10) and
          np.all((theta>bounds[:,0])&(theta<bounds[:,1])),"Ten-coordinate interior design")
    width=np.diff(bounds,axis=1).ravel()
    distance=float(pdist(theta/width).min())
    close(distance,physical["minimum_normalized_center_distance"])
    check(distance>=gates["minimum_parameter_dist"],"Center separation")
    groups=physical["groups"]
    rank={}
    for k in ("directional_train","train","ten_test"):
        t=theta[groups[k]]
        rank[k]=int(np.linalg.matrix_rank((t-t[0])/width,tol=1e-9))
    check(rank==dict(directional_train=6,train=10,ten_test=10),"Rank requirements")
    check(not set(groups["train"]) & set(groups["direction_test"]+groups["ten_test"]) and
          not set(groups["direction_test"]) & set(groups["ten_test"]),"Held-out parameter isolation")
    registry={}
    component_hashes={"noise":set(),"foreground":set(),"observation":set()}
    stream_tokens=set()
    tags=set(cfg["phase_and_component_tags"].values())
    for name,meta in physical["splits"].items():
        path=folder/f"{name}.npz"
        label=folder/f"{name}-labels.npz"
        check(hash_file(path)==meta["observation_sha256"] and hash_file(label)==meta["label_sha256"],name)
        with np.load(path,allow_pickle=False) as a,np.load(label,allow_pickle=False) as b:
            check(set(a.files)=={"observation","center","replicate","observation_sha256"} and
                  set(b.files)=={"joint","gaussian","fisher_sd","observation_sha256","role"},"Phase-free I/O")
            obs=a["observation"]
            center=a["center"]
            rep=a["replicate"]
            n=len(obs)
            check(n==meta["rows"] and len(set(center.tolist()))==meta["parameter_centers"] and
                  obs.shape==(n,60) and b["joint"].shape==(n,13),"Split metadata")
            fingerprints=[row_hash(o) for o in obs]
            check(fingerprints==a["observation_sha256"].tolist()==b["observation_sha256"].tolist(),"Label alignment")
            check(b["role"].item()==("training" if name=="train" else "diagnostic"),"Label firewall")
            namespace=cfg["namespaces"][name]
            active=tags-{cfg["phase_and_component_tags"]["phase" if name=="G_control" else "G_DWD"]}
            keys={(namespace,int(m),int(r),int(tag)) for m,r in zip(center,rep,strict=True) for tag in active}
            check(len(keys)==n*len(active) and not keys&stream_tokens,"Disjoint random keys")
            stream_tokens.update(keys)
            for k,values in (("noise",meta["noise_hashes"]),("foreground",meta["foreground_hashes"]),
                             ("observation",fingerprints)):
                check(len(set(values))==n and not set(values)&component_hashes[k],f"Realization overlap {k}")
                component_hashes[k].update(values)
            registry[name]=(center,b["gaussian"] if name=="G_control" else b["joint"],b["gaussian"])
    check(len(component_hashes["observation"])==physical["independent_draws"]==1400,"Cohort size")
    check(fit["train_rows_sha256"]==hash_file(folder/"train.npz") and
          fit["training_labels_sha256"]==hash_file(folder/"train-labels.npz"),"Training custody")
    c=cfg["architectural_pilot"]
    expected={(track,n,seed) for track,sizes in (("expanded",cfg["cohort_sizes"]),("directional",c["axis_extra_train_rungs"]))
              for n in sizes for seed in c["seed_model"]}
    check({(r["scope"],r["rows"],r["seed"]) for r in fit["jobs"]}==expected and len(fit["jobs"])==len(expected),"Training matrix")
    dir_rows=np.flatnonzero(np.isin(registry["train"][0],groups["directional_train"]))
    evaluation={r["file"]:r for r in eval_doc["rows"]}
    check(len(evaluation)==len(expected),"Evaluation matrix")
    results=[]
    with np.load(folder/"predictions.npz",allow_pickle=False) as predictions:
        for job in fit["jobs"]:
            model=folder/job["file"]
            key=model.stem
            check(hash_file(model)==job["params_sha256"],key)
            with np.load(model,allow_pickle=False) as f:
                ids=f["train_rows"]
                scoped=registry["train"][0][ids]
                np.testing.assert_array_equal(ids,np.arange(job["rows"]) if job["scope"]=="expanded" else dir_rows[:job["rows"]])
                check(f["updates"].item()==job["updates"]==c["updates"] and len(ids)==job["rows"] and
                      len(set(scoped.tolist()))==job["parameter_centers"],"Size and coverage")
            item=evaluation[job["file"]]
            check(set(item["splits"])==set(EVAL),"Held-out matrix")
            for split in EVAL:
                center,teacher,gaussian=registry[split]
                a={k:predictions[f"{key}/{split}/{k}"] for k in ("pred","nll","nll_G","dsm","dsm_G","ratios","g_ratio")}
                check(all(np.isfinite(x).all() for x in a.values()),f"Predictions {key}/{split}")
                metric=item["splits"][split]
                err=a["pred"]-teacher
                risk=err**2-(gaussian-teacher)**2
                group=np.unique(center)
                check(metric["rows"]==len(teacher) and metric["centers"]==len(group),"Held-out size")
                for k in ("nll","nll_G","dsm","dsm_G"):
                    close(a[k].mean(),metric[k+("_pc" if k.startswith("nll") else "")])
                close(np.sqrt(np.mean(err[:,:3]**2,axis=0)),metric["direction_rmse"])
                close(np.sqrt(np.mean(err[:,3:]**2,axis=0)),metric["ten_scaled_axis_rmse"])
                close(risk[:,:3].mean(axis=0),metric["direction_risk_delta"])
                cluster=np.stack([risk[center==i,:3].mean(axis=0) for i in group])
                rng=np.random.default_rng(261266579+job["seed"])
                take=rng.integers(0,len(group),(c["bootstrap"],len(group)))
                close(np.quantile(cluster[take].mean(axis=1),[.025,.975],axis=0),metric["center_bootstrap_interval"])
                close(np.sqrt(np.mean((a["ratios"]-a["g_ratio"])**2,axis=0)),metric["paired_delta_vs_G_rmse"])
                results.append(dict(model=key,split=split,observations=len(teacher),centers=len(group)))
    check(len(results)==50 and eval_doc["passed"],"Acceptance matrix")
    return dict(verified=True,passed=True,physical_variates=len(component_hashes["observation"]),
                training_runs=len(expected),evaluated_model_split_pairs=len(results),physical_rank=rank,
                registered_parameter_centers=len(theta),RNG_tokens_checked=len(stream_tokens),
                sampling_paused=True,full_grid_claim=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=OUT)
    a=parser.parse_args()
    print(json.dumps(verify(a.folder),indent=2))


if __name__=="__main__":
    main()
