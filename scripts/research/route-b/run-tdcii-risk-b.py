#!/usr/bin/env python3
"""Run the frozen development B risk calibration, leaving downstream streams sealed."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

CONFIG = Path("configs/research/route-b/tdcii-v191-step028-risk-development-b.json")
FROZEN = {2612691904,2612691905}
INPUTS = ("physical.npz","physical-receipt.json","mixture.npz","mixture-receipt.json")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def save(path,value):
    temp=path.with_name("."+path.name+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    temp.replace(path)


def require(flag,message):
    if not flag:
        raise ValueError(message)


def locked_protocol():
    cfg=read(CONFIG)
    commit=subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    require(subprocess.check_output(["git","show",f"{commit}:{CONFIG}"])==CONFIG.read_bytes(),"Commit the protocol before using its streams")
    remote=subprocess.check_output(["git","rev-parse","refs/remotes/origin/main"],text=True).strip()
    require(subprocess.run(["git","merge-base","--is-ancestor",commit,remote],check=False).returncode==0,
            "Configured protocol needs origin/main ancestry")
    require(cfg["phase_policy"]["allow_generation"]==["B"], "This command supports only development B")
    require(set(cfg["sealed_streams"]["item_03_and_later"])==FROZEN and
            all(cfg["phase_policy"]["sampling"].values()), "Reserve and pause policy integrity")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(name)=="1",f"Set {name}=1 before running")
    for name,digest in cfg["pinned_sha256"].items():
        require(sha(name)==digest,f"Frozen input differs {name}")
    a=Path(cfg["development_a"])
    nomination=read(a/"development-b-nomination.json")
    require(sha(a/"development-b-nomination.json")==cfg["nomination_sha256"], "Archived nomination hash")
    require(cfg["design"]==nomination["design"] and cfg["streams"]==nomination["reserved_B_namespaces"],
            "Locked design and random streams differ from nomination")
    streams=list(cfg["streams"].values())
    forbidden=set(cfg["sealed_streams"]["formal_02_9"].values())|FROZEN
    require(len(set(streams))==len(streams) and not set(streams)&forbidden,"B must be disjoint from sealed stream IDs")
    s=cfg["statistics"]
    require(s["centers"]==[512] and s["repeats"]==[32] and s["methods"]==["percentile"]
            and s["outer_draws"]==8192 and s["bootstrap_draws"]==16000 and s["mc_claims"]==14,
            "This command accepts the one nominated design only")
    return cfg,dict(protocol_commit=commit,protocol_sha256=sha(CONFIG),remote_registration_ancestor=remote,
                    active_stream="B",formal_02_9_stream_opened=False,reserved_item_03_opened=False,
                    sampling=cfg["phase_policy"]["sampling"])


def initialize(root,receipt):
    root.mkdir(exist_ok=True,parents=True)
    path=root/"registration.json"
    if path.exists():
        old=read(path)
        require({k:v for k,v in old.items() if k!="remote_registration_ancestor"}
                =={k:v for k,v in receipt.items() if k!="remote_registration_ancestor"},
                "Existing output belongs to a different protocol")
    else:
        save(path,receipt)


def generate_mixture(root,cfg,protocol):
    from scipy.spatial import cKDTree
    from tdcii_budget_data import archive, mixture_data
    from tdcii_dictionary_fit import evaluate
    from tdcii_dictionary_training import training_config

    path=root/"mixture.npz"
    output=root/"mixture-receipt.json"
    if output.exists():
        receipt=read(output)
        require(sha(path)==receipt["panel_sha256"] and receipt["protocol_sha256"]==protocol,
                "Fresh mixture archive and protocol integrity")
        return receipt
    old_root=Path(cfg["previous_redo"])
    old_cfg=read(cfg["previous_config"])
    mapping=dict(bounds=old_cfg["design"]["bounds"],experiments={"mixture":cfg["mixture"]},
                 streams={key:[cfg["streams"][key]] for key in ("mixture_centers","mixture_realizations")})
    stage=root/".mixture-checkpoint"
    stage.mkdir(exist_ok=True)
    start=perf_counter()
    mixture_data(stage,mapping)
    m=archive(stage/"mixture.npz")
    source_receipt=read(stage/"mixture-receipt.json")
    parents=(old_root/"mixture.npz",Path("results/research/route-b/v191-step028/mixture.npz"))
    forbidden_hashes=set()
    center_distances=[]
    for previous in parents:
        previous_data=archive(previous)
        distance=cKDTree(previous_data["q"]).query(m["q"],p=np.inf)[0].min()
        require(distance>cfg["physical"]["near_duplicate_prior_fraction"],f"Known-mixture center overlaps {previous}")
        center_distances.append(float(distance))
        forbidden_hashes.update(previous_data["observation_hashes"])
    require(not set(m["observation_hashes"])&forbidden_hashes,"Known-mixture observation overlaps historical pools")
    z,q,ends=m["z"],m["q"],m["pair_q"]
    n,r,dimension=z.shape
    require((n,r,dimension)==(64,16,60), "Locked independent known-mixture denominator")
    seed_order=cfg["physical"]["seed_order"]
    axes=np.eye(dimension)[cfg["mixture"]["axes_indices"]]
    options=training_config(old_cfg,"mixture")
    anchor=archive(old_root/"weights/mixture-anchor.npz")
    frozen_files=[old_root/"weights"/f"mixture-B-{seed}.npz" for seed in seed_order]
    predicted=[]
    for frozen in frozen_files:
        learned=archive(frozen)
        def logratio(features):
            return evaluate(learned,anchor,options,z.reshape(n*r,dimension),axes,
                            np.repeat(features,r,axis=0))[0].reshape(n,r)
        center=logratio(q)
        predicted.append(np.stack([np.stack([
            logratio(ends[:,j,k])-center for k in range(ends.shape[2])
            ],axis=-1) for j in range(ends.shape[1])],axis=-2))
    pair=np.stack(predicted)
    err=(pair-m["exact_pair"][None])**2
    reference=m["exact_pair"]**2
    mixture=err.mean(axis=(-2,-1)).transpose(1,2,0)
    zero=reference.mean(axis=(-2,-1))
    e0=float(np.sqrt(zero.mean()))
    rmse=np.sqrt(mixture.mean(axis=(0,1)))
    l=cfg["statistics"]["mixture_rule"]
    limit=min(l["abs_rmse"],l["ratio"]*e0)
    offsets=np.asarray(cfg["mixture"]["offsets"])
    np.savez_compressed(stage/"evaluated.npz",**m,candidate_pair=pair,mixture=mixture,zero=zero,seeds=seed_order)
    (stage/"evaluated.npz").replace(path)
    receipt=dict(protocol_sha256=protocol,panel_sha256=sha(path),centers=n,repeats=r,seeds=seed_order,
                 ordinary_latent_mixture_same_covariance=True,center_min_distance_against_028_pools=center_distances,
                 parent_observation_duplicates=0,legacy_generator=source_receipt,
                 rmse_nat=rmse.tolist(),zero_rmse_nat=e0,limit_nat=limit,
                 near_rmse_nat=np.sqrt(err[...,abs(offsets)<.1].mean(axis=(1,2,3,4))).tolist(),
                 far_rmse_nat=np.sqrt(err[...,abs(offsets)>.1].mean(axis=(1,2,3,4))).tolist(),
                 passed=bool(np.all(rmse<=limit)),seconds=perf_counter()-start,
                 active_stream="B",reserves_opened=False,
                 code_sha256=sha(Path(__file__)),
                 frozen_weights_sha256={str(p):sha(p) for p in [old_root/"weights/mixture-anchor.npz",*frozen_files]})
    save(output,receipt)
    print(f"Development B fresh mixture {n}×{r}; RMSE {rmse}; limit {limit:.6f}",flush=True)
    return receipt


def check_inputs(root,protocol):
    for name in INPUTS[1::2]:
        p=read(root/name)
        panel=name.replace("-receipt.json",".npz")
        require(p["protocol_sha256"]==protocol and p["panel_sha256"]==sha(root/panel),
                f"Independent B input receipt mismatched {name}")


def decide(root,cfg,registration):
    check_inputs(root,registration["protocol_sha256"])
    stats=read(root/"calibration.json")
    independent=read(root/"independent-verification.json")
    # Verify the independently computed acceptance before issuing a downstream lock.
    require(independent["passed"] and independent["protocol_sha256"]==registration["protocol_sha256"],
            "Independent B verification missing or failed")
    code=Path(__file__).parent
    verifier=code/"verify-tdcii-risk-b.py"
    require(independent["verifier_sha256"]==sha(verifier), "Verifier receipt refers to different source")
    files=independent["verified_file_sha256"]
    require({"registration.json",*INPUTS,"calibration.json"}<=files.keys(),"Independent file coverage incomplete")
    for f,h in files.items():
        require(sha(root/f)==h,f"File changed since independent B verification {f}")
    own=stats["gates"]
    require(all(own.values())==stats["passed_statistical_validation"]
            and stats["passed_statistical_validation"]==independent["independent_admission"],
            "Independent B gate disagrees")
    phys=read(root/"physical-receipt.json")
    mix=read(root/"mixture-receipt.json")
    times=dict(physical=max(phys["run_seconds"],phys["library_seconds"]+sum(phys["center_compute_seconds"].values())),
               mixture=mix["seconds"],coverage=max(stats["elapsed_seconds"],stats["block_compute_seconds"]),
               independent=independent["elapsed_seconds"])
    total=sum(times.values())
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)
    peak=max(rss,phys["peak_rss_gib"],stats.get("peak_rss_gib",0.),independent.get("peak_rss_gib",0.))
    resources=bool(total<=cfg["cost"]["development_wall_seconds"] and peak<=cfg["cost"]["peak_rss_gib"])
    allow=bool(stats["passed_statistical_validation"] and resources and mix["passed"])
    design=cfg["design"]
    lock=None
    if allow:
        lock=dict(physical_centers=design["n"],physical_pairs_per_center=design["r"],
                  mixture_centers=design["mixture_centers"],mixture_repeats=cfg["mixture"]["repeats"],
                  risk_interval=design["method"],bootstrap_resamples=cfg["statistics"]["bootstrap_draws"],
                  physical_dimension=cfg["physical"]["dimension"],formal_streams=cfg["sealed_streams"]["formal_02_9"],
                  sampling=registration["sampling"],executed=False,protocol_sha256=registration["protocol_sha256"],
                  prior_fraction_interval=cfg["physical"]["prior_fraction_interval"],
                  physical_risk_margins=cfg["statistics"]["risk_margins"],
                  physical_risk_numerical_allowance=cfg["statistics"]["risk_allowance"],
                  physical_risk_endpoint_alpha=cfg["statistics"]["risk_alpha"],
                  original_fourth_endpoint_alpha=cfg["statistics"]["fourth_original_alpha"],
                  expanded_fourth_endpoint_alpha=cfg["statistics"]["fourth_expanded_alpha"],
                  fourth_numerical_allowance=cfg["statistics"]["fourth_allowance"],
                  require_strict_complete_tensor_upper_both_seeds=True,
                  mixture_rmse_max=cfg["statistics"]["mixture_rule"]["abs_rmse"],
                  mixture_rmse_relative_max=cfg["statistics"]["mixture_rule"]["ratio"],
                  quantile_method=cfg["statistics"]["quantile"],
                  pinned_inputs_sha256={key:h for key,h in cfg["pinned_sha256"].items()
                                        if "/weights/" in key or key.endswith("fit-scales.json")},
                  prerequisite_file_sha256={key:sha(root/key) for key in
                                             ("calibration.json","independent-verification.json","registration.json")},
                  note="Generate the formal 02.9 physical and known mixture observations on their own sealed streams.")
        save(root/"formal-029-sample-lock.json",lock)
    elif (root/"formal-029-sample-lock.json").exists():
        raise ValueError("A failed replay cannot retain a sample lock")
    evidence_files=sorted(p for p in root.rglob("*") if p.is_file()
                          and not any(part.startswith(".") for part in p.relative_to(root).parts)
                          and p.name not in {"decision.json","README.md","SHA256SUMS"})
    result=dict(protocol_commit=registration["protocol_commit"],protocol_sha256=registration["protocol_sha256"],
                development_B_complete=True,development_B_passed=allow,eligible_for_formal_02_9=allow,
                formal_sample_size_lock=lock,formal_02_9_executed=False,
                formal_02_9_stream_opened=False,reserved_item_03_opened=False,sampling=registration["sampling"],
                coverage_and_direct_gates=own,known_mixture_gate=mix["passed"],resource_gate=resources,
                aggregate_wall_seconds=total,wall_components_seconds=times,peak_rss_gib=peak,
                host=platform.platform(),code_sha256={name:sha(code/name) for name in (
                    "run-tdcii-risk-b.py","tdcii_risk_b_physical.py","tdcii_risk_b_statistics.py",
                    "verify-tdcii-risk-b.py")},
                evidence_sha256={str(f.relative_to(root)):sha(f) for f in evidence_files})
    save(root/"decision.json",result)
    print("Development B completed. Formal 02.9 sample-size lock issued:",allow,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","physical","mixture","calibrate","decide"))
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    cfg,rec=locked_protocol()
    initialize(args.out,rec)
    if args.stage=="register":
        print(json.dumps(rec,indent=2))
    elif args.stage=="physical":
        from tdcii_risk_b_physical import generate_physical
        generate_physical(args.out,cfg,rec["protocol_sha256"])
    elif args.stage=="mixture":
        generate_mixture(args.out,cfg,rec["protocol_sha256"])
    elif args.stage=="calibrate":
        from tdcii_risk_b_statistics import calibrate
        check_inputs(args.out,rec["protocol_sha256"])
        calibrate(args.out,cfg,rec["protocol_sha256"])
    else:
        decide(args.out,cfg,rec)


if __name__=="__main__":
    main()
