#!/usr/bin/env python3
"""Run only development A of the preregistered finite-window risk calibration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys

import numpy as np
from scipy.stats import skew

CONFIG = Path("configs/research/route-b/tdcii-v191-step028-risk-calibration.json")
PHYSICAL = ("physical.npz","special-target.npz","special-neighbors.npz")

FROZEN = {2612691904,2612691905}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def save(path, value):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+"\n")
    tmp.replace(path)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def setting():
    cfg=read(CONFIG)
    revision=subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    require(subprocess.check_output(["git","show",f"{revision}:{CONFIG}"])==CONFIG.read_bytes(),
            "Commit the registered protocol before starting")
    remote=subprocess.check_output(["git","rev-parse","refs/remotes/origin/main"],text=True).strip()
    result=subprocess.run(["git","merge-base","--is-ancestor",revision,remote],check=False)
    require(result.returncode==0, "Registration lacks recorded origin/main ancestry")
    require(cfg["phase_policy"]["allow_generation"]==["A"],"This runner is restricted to development A")
    require(set(cfg["phase_policy"]["reserved_item_03_and_later"])==FROZEN and
            all(cfg["phase_policy"]["sampling"].values()),"Reserved follow-ups and sampler pauses")
    streams=[seed for group in cfg["streams"].values() for seed in group.values()]
    require(len(streams)==len(set(streams)) and not set(streams)&FROZEN,"Invalid RNG namespaces")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key)=="1",f"Set {key}=1 for frozen CPU execution")
    for name,digest in cfg["pinned_sha256"].items():
        require(sha(name)==digest,f"Changed registered input {name}")
    old=read(Path(cfg["previous_redo"])/"decision.json")
    require(not old["eligible_for_step029"] and not old["formal_step029_executed"] and
            not old["formal_step03"] and old["dictionary_selected"]==64,
            "Unexpected predecessor decision")
    document=dict(schema=cfg["schema"],protocol_sha256=sha(CONFIG),protocol_commit=revision,
                  remote_registration_ancestor=remote,active_stream="A",
                  downstream_streams_opened=False,
                  reserved_item_03_and_later=list(cfg["phase_policy"]["reserved_item_03_and_later"]),
                  sampling=cfg["phase_policy"]["sampling"])
    return cfg,document


def init(root,registration):
    root.mkdir(parents=True,exist_ok=True)
    path=root/"registration.json"
    if path.exists():
        old=read(path)
        oldest={k:v for k,v in old.items() if k!="remote_registration_ancestor"}
        current={k:v for k,v in registration.items() if k!="remote_registration_ancestor"}
        require(oldest==current,"Existing evidence belongs to another protocol")
    else:
        save(path,registration)


def values(path):
    with np.load(path,allow_pickle=False) as f:
        a=np.asarray(f["physical"],dtype=float)
    require(a.ndim==4 and a.shape[2:]==(2,3) and np.isfinite(a).all(), "Malformed physical panel")
    return a


def summarize(x, splits):
    a = x.mean(axis=2)[:,:,0]
    center = a.mean(axis=1)
    k = a.shape[1]
    effect = np.partition(a.ravel(),-8)[-8:]
    signed_sum = center.sum()
    var = (center-center.mean())**2
    within = a.var(axis=1,ddof=1)
    groups = np.split(a,np.cumsum(splits)[:-1],axis=1)
    means = np.stack([one.mean(axis=1) for one in groups],axis=1)
    shape = float(skew(center,bias=False)) if len(center)>2 and center.std()>0 else None
    i,j=np.unravel_index(a.argmax(),a.shape)
    cross=float(np.cov(means.T,ddof=1)[0,1]) if len(center)>1 and len(groups)==2 else None
    variance=float(center.var(ddof=1)) if len(center)>1 else None
    approx_between=variance-float(within.mean())/k if variance is not None else None
    loo=(signed_sum-center)/(len(center)-1) if len(center)>1 else None
    return dict(centers=len(center),pairs_per_center=k,mean=float(center.mean()),median=float(np.median(center)),
                center_mean_min=float(center.min()),center_mean_max=float(center.max()),
                adjusted_skew=shape,maximum_center_variance_share=float(var.max()/var.sum()) if var.sum()>0 else None,
                within_center_variance_mean=float(within.mean()),center_mean_variance=variance,
                between_center_moment_estimate_untruncated=approx_between,
                independent_half_mean_covariance=cross,
                block_mean_per_center=means.tolist(),center_mean=center.tolist(),
                mean_without_top_center_diagnostic=float(np.min(loo)) if loo is not None else None,
                largest_observation=dict(center_index=int(i),realization_index=int(j),risk=float(a[i,j])),
                top_eight_observations=sorted(effect.tolist(),reverse=True),
                risk_draws_ge_1=float(np.sum(a>=1)),
                risk_draws_ge_old_high=float(np.sum(a>=1.7343440043948446)),
                nominal_mean_mc_se=float(np.sqrt(within[0]/k)) if len(center)==1 else float(np.sqrt(variance/len(center))),
                caveat="Tail counts and leave-one sensitivity are descriptive; no observations removed or reweighted.")


def diagnosis(root,cfg):
    broad,special,neighbors=[values(root/name) for name in PHYSICAL]
    protocol=cfg["physical"]
    require(broad.shape[:2]==(protocol["broad_centers"],protocol["broad_pairs"])
            and special.shape[:2]==(1,protocol["target_pairs"])
            and neighbors.shape[:2]==(protocol["neighbor_centers"],protocol["neighbor_pairs"]),
            "Recorded broad and diagnostic denominators")
    historical=values(Path(cfg["previous_redo"])/"power-inputs.npz")
    at=protocol["target_broad_index"]
    result=dict(broad=summarize(broad,protocol["global_repeats_broad_blocks"]),
                exact_theta_new=summarize(special,protocol["target_blocks"]),
                neighborhood_new=summarize(neighbors,protocol["neighbor_blocks"]),
                archived_reference=summarize(historical[at:at+1],[8,8]),
                separate_target_and_neighborhood=True,
                panel_sha256={name:sha(root/name) for name in PHYSICAL})
    save(root/"acc-ast-diagnostic.json",result)
    return result


def curate(root,cfg):
    design=read(root/"design.json")
    verified=read(root/"independent-verification.json")
    require(verified["passed"] and verified["protocol_sha256"]==sha(CONFIG),
            "Independent validation of calibration and physical ancestry failed")
    required_hashes={"registration.json","design.json","physical-receipt.json","special-receipt.json",*PHYSICAL}
    require(required_hashes <= verified["verified_file_sha256"].keys(), "Incomplete independent verification manifest")
    require(verified["verifier_sha256"]==sha(Path(__file__).with_name("verify-tdcii-risk-development.py")),
            "Independent verifier implementation changed")
    for name,digest in verified["verified_file_sha256"].items():
        require(sha(root/name)==digest,f"Evidence differs from independent replay {name}")
    rows=design["rows"]
    grid=cfg["statistics"]
    cap=cfg["cost"]["physical_pairs_max"]
    keys={(row["n"],row["r"],row["method"]) for row in rows}
    require(len(rows)==len(keys)==len(grid["centers"])*len(grid["repeats"])*len(grid["methods"]),
            "Full candidate comparison required")
    eligible=sorted((r for r in rows if r["eligible"] and r["cost_pairs"]<=cap),
                    key=lambda r:(r["cost_pairs"],grid["methods"].index(r["method"]),-r["n"]))
    proposal=design["selection"]
    require(bool(eligible)==bool(proposal), "Design selection does not follow registration")
    if proposal:
        require(all(proposal[key]==eligible[0][key] for key in ("n","r","method","cost_pairs")),
                "Design priority differs from registration")
    config=cfg["phase_policy"]
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)
    totals=dict(comparison=sum(v["seconds"] for v in design["runs"].values()))
    physical = read(root/"physical-receipt.json")
    # Use persisted center time as well as the completing invocation's clock on a resumed run.
    totals["physical_all_panels"] = max(physical["run_seconds"],
                                        physical["library_seconds"]+sum(physical["center_compute_seconds"].values()))
    totals["independent_verification"] = verified["elapsed_seconds"]
    peak = max(peak,physical["peak_rss_gib"],design.get("peak_rss_gib",0.),verified.get("peak_rss_gib",0.))
    require(verified["eligible_for_development_B"]==bool(proposal),
            "Independent selection disagrees with design candidate")
    cap_ok=bool(sum(totals.values())<=cfg["cost"]["development_wall_seconds"] and
                peak<=cfg["cost"]["peak_rss_gib"])
    nomination=proposal if cap_ok else None
    selected_row = eligible[0] if nomination else None
    if nomination:
        old = read(cfg["previous_config"])
        parents = Path(cfg["previous_redo"])/"weights"
        b = dict(stage="development_B_nomination",status="design_nominated_no_data_opened",
                 design=nomination,prior_fraction_interval=cfg["physical"]["prior_fraction_interval"],
                 selector=grid["candidate_precedence"],fixed_risk_margins=grid["risk_margins"],
                 risk_one_sided_endpoint_alpha=grid["risk_alpha"],risk_numeric_allowances=grid["risk_allowance"],
                 fourth_alphas=[grid["fourth_original_alpha"],grid["fourth_expanded_alpha"]],
                 fourth_numeric_allowances=grid["fourth_allowance"],scope=cfg["scope"],
                 null_scenarios=grid["null_scenarios"],stress_parameters=grid["stress_parameters"],
                 outer_draws=8192,inner_draws=grid["bootstrap_draws"],
                 monte_carlo_alpha_each=grid["mc_alpha"]/14,monte_carlo_interval="exact Clopper–Pearson",
                 quantile_method=design["quantile_method"],
                 min_joint_power=grid["joint_power_min"],max_family_false_pass=grid["family_false_pass_max"],
                 mixture_rule=grid["mixture_rule"],weak_alt_gap_fraction=grid["weak_alt_gap_fraction"],
                 reserved_B_namespaces=cfg["streams"]["B"],formal_02_9_executed=False,
                 reserved_item_03_opened=False,sampling=config["sampling"],
                 frozen_inputs_sha256={str(path):sha(path) for path in (
                     parents/"physical-anchor.npz",
                     *(parents/f"physical-B-{i}.npz" for i in old["streams"]["initialization"]),
                     CONFIG)},
                 evidence_sha256={path:sha(root/path) for path in (
                     "registration.json","design.json","independent-verification.json")})
        save(root/"development-b-nomination.json",b)
    code = Path(__file__).parent
    code_sha256 = {name:sha(code/name) for name in (
        "run-tdcii-risk-development.py","tdcii_risk_design.py","tdcii_risk_physical.py",
        "verify-tdcii-risk-development.py")}
    files=sorted(x for x in root.rglob("*") if x.is_file() and not any(
        part.startswith(".") for part in x.relative_to(root).parts)
        and x.name not in {"README.md","SHA256SUMS","decision.json"})
    result=dict(schema=cfg["schema"],development_A_complete=True,independent_verification_passed=True,
                eligible_for_development_B=bool(nomination),development_B_design_nomination=nomination,
                exploratory_design_selection=proposal,selected_design_development_bounds=selected_row,
                formal_sample_size_lock=None,
                development_B_executed=False,formal_02_9_admitted=False,formal_02_9_executed=False,
                reserved_item_03_opened=False,sampling=config["sampling"],
                prospective_B_requirements=dict(fresh_physical_realizations_and_mixture=True,
                    outer_draws=8192,bootstrap_draws=grid["bootstrap_draws"],
                    mc_alpha_each=grid["mc_alpha"]/14,family_false_pass_max=grid["family_false_pass_max"],
                    joint_power_min=grid["joint_power_min"],risk_margins=grid["risk_margins"],
                    risk_alpha=grid["risk_alpha"],mixture_repeats=grid["mixture_rule"]["repeats"],
                    method_and_N_R_from_nomination=True,locked_design_requires_separate_registration=True,
                    mixture_rmse_limit=[grid["mixture_rule"]["abs_rmse"],grid["mixture_rule"]["ratio"]],
                    registered_B_streams=cfg["streams"]["B"],protocol_sha256=sha(CONFIG)),
                code_sha256=code_sha256,resource_gate=cap_ok,elapsed_components_seconds=totals,
                total_recorded_elapsed_seconds=sum(totals.values()),peak_rss_gib=peak,platform=platform.platform(),
                evidence_sha256={str(path.relative_to(root)):sha(path) for path in files},
                disposition=("Nomination proposed for separate untouched development B, formal lock requires B."
                             if nomination else
                             "No design nominated for B. Preserve the registered failure and all denominators."))
    save(root/"decision.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","generate","compare","decide"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg,rec=setting()
    root=args.out
    init(root,rec)
    if args.stage=="generate":
        from tdcii_risk_physical import generate_physical
        generate_physical(root,cfg,rec["protocol_sha256"])
    elif args.stage=="compare":
        from tdcii_risk_design import analyze
        physical_receipt = read(root/"physical-receipt.json")
        require(physical_receipt["protocol_sha256"]==rec["protocol_sha256"] and
                not physical_receipt["reserved_streams_opened"],"Verify physical cohort provenance")
        for name,digest in physical_receipt["artifacts_sha256"].items():
            require(sha(root/name)==digest,f"Physical input changed {name}")
        diagnosis(root,cfg)
        analyze(root/"physical.npz",cfg,root)
    elif args.stage=="decide":
        c=curate(root,cfg)
        print(json.dumps({k:c[k] for k in ("eligible_for_development_B","development_B_design_nomination",
                                         "total_recorded_elapsed_seconds","peak_rss_gib","disposition")},indent=2))
    else:
        print(json.dumps(rec,indent=2))


if __name__=="__main__":
    main()
