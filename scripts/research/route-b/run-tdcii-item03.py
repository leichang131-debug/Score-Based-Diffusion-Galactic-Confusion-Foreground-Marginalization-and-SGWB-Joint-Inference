#!/usr/bin/env python3
"""Register and evaluate the v1.9.1 item 03 extrapolation cohort."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.stats import t as student

CONFIG = Path("configs/research/route-b/tdcii-v191-step03.json")
SCRIPTS = Path("scripts/research/route-b")
ACTIVE = "step_03_extrapolation"
ROOT = 2612691904
RESERVE = 2612691905


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git",*args])


def write(path, data):
    pending = path.with_name("." + path.name + ".tmp")
    pending.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    pending.replace(path)


def archive(path, values):
    pending = path.with_name("." + path.name + ".tmp")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **values)
    pending.replace(path)


def registration(out, pressure_payload=None):
    cfg = read(CONFIG)
    policy = cfg["phase_policy"]
    commit = git("log","-1","--format=%H","--",str(CONFIG)).decode().strip()
    remote = git("rev-parse","refs/remotes/origin/main").decode().strip()
    require(git("show",f"{commit}:{CONFIG}")==CONFIG.read_bytes() and
            subprocess.run(["git","merge-base","--is-ancestor",commit,remote],check=False).returncode==0,
            "The complete item 03 protocol must be published before opening its stream")
    require(policy["allow_generation"]==[ACTIVE] and policy["active_stream"]==ACTIVE
            and not policy["item_04_opened"] and all(policy["sampling"].values()),"Item 03 scope")
    for name,wanted in cfg["pinned_sha256"].items():
        require(sha(name)==wanted,f"Changed preregistered input {name}")
    for name,wanted in cfg["item03_code_sha256"].items():
        require(sha(Path(__file__).with_name(name))==wanted,f"Changed item 03 implementation {name}")
    parent_root = Path(cfg["pressure_reference"])
    parent = read(parent_root/"decision.json")
    parent_verifier = read(parent_root/"independent-verification.json")
    require(parent["step_02_10_handoff_passed"] and parent["eligible_for_item_03_execution"]
            and not parent["item_03_opened"] and parent_verifier["passed"] and parent_verifier["independent_admission"]
            and parent["verified_file_sha256"]["physical.npz"]==cfg["pressure_payload_sha256"]
            and parent["sampling"]==policy["sampling"],"02.10 pressure handoff not authorized")
    if pressure_payload:
        require(sha(pressure_payload)==cfg["pressure_payload_sha256"],"Wrong restored 02.10 data")
    # The namespace labels are public. Only item 03 enrolled roles can be initialized.
    require(cfg["streams"]=={"item_03":ROOT,"audit_projection":[ROOT,8,4]}
            and cfg["sealed_streams"]["item_04_and_later"]==[RESERVE],"Item 03/04 reserved roots")
    preconfig = CONFIG.with_name("tdcii-v19-step01.json")
    allowed = read(preconfig)["randomness"]["namespaces"]
    require(allowed["step_03_domain_checks_reserved"]==ROOT and allowed["later_confirmation_reserved"]==RESERVE,
            "Original reservation is missing")
    for i,stratum in enumerate(cfg["strata"]):
        registered = int(np.random.SeedSequence([ROOT,i,2]).generate_state(1,dtype=np.uint64)[0])
        require(stratum["center_namespace"]==[ROOT,i,1] and stratum["pair_namespace"]==registered
                and stratum["inference_namespace"]==[ROOT,i,3],"Item 03 internal stream isolation")
    old_pressure = read(CONFIG.with_name("tdcii-v191-step0210-pressure.json"))
    old_plan = read(CONFIG.with_name("tdcii-v191-step028-risk-calibration.json"))
    history = {x for group in old_plan["streams"].values() for x in group.values()}
    history.update(x for row in old_pressure["strata"] for key,x in row.items() if key.endswith("_seed"))
    pair = {row["pair_namespace"] for row in cfg["strata"]}
    require(len(pair)==len(cfg["strata"]) and not pair & (history | {ROOT,RESERVE}),"Pair stream collision")
    c = cfg["statistics"]
    require(c["direction"]["family_size"]==4*sum(len(row["active_direction_indices"]) for row in cfg["strata"])
            and len(cfg["strata"])==8 and cfg["design"]["total_centers"]==1088 and cfg["design"]["repeats"]==32
            and sum(row["centers"] for row in cfg["strata"])==1088,"Frozen design or multiplicity")
    power_path = cfg["design_power_path"]
    power = read(Path(power_path))
    require(sha(power_path)==cfg["design_power_sha256"] and not power["new_rng_opened"]
            and power["design_power_passed"] and power["family_size"]==c["direction"]["family_size"]
            and power["total_centers"]==1088 and power["total_G_P_pairs"]==1088*32
            and min(power["estimated_joint_equivalence_power_lower"])>=c["direction"]["power_min"],
            "Insufficient pre-run directional design power")
    from tdcii_item03_power import plan
    require(plan(cfg)==power,"Frozen planning evidence failed exact replay")
    out.mkdir(parents=True,exist_ok=True)
    current = dict(protocol_commit=commit,protocol_sha256=sha(CONFIG),remote_registration_ancestor=remote,
                   active_stream=ACTIVE,stage="formal",item_03_opened=True,item_04_opened=False,
                   sampling=policy["sampling"],prior_0210_stress_reopened=False)
    rid = out/"registration.json"
    if rid.exists():
        previous=read(rid)
        require(all(current[k]==value for k,value in previous.items() if k!="remote_registration_ancestor"),
                "Different registration found in the output directory")
        return cfg,previous
    write(rid,current)
    return cfg,current


def screen(out,cfg,reg):
    start=perf_counter()
    path=out/"physical.npz"
    physical=read(out/"physical-receipt.json")
    require(physical["protocol_sha256"]==reg["protocol_sha256"] and physical["panel_sha256"]==sha(path),
            "Physical receipt protocol and payload")
    with np.load(path,allow_pickle=False) as handle:
        fields=("stratum_index","fourth","physical","direction_teacher","direction_base_score",
                "direction_candidate_score","G_loglike_contrasts","contrast_valid","fd_max_abs",
                "nearest_training_distance","outside_training_box")
        a={key:handle[key] for key in fields}
    rows=cfg["strata"]
    rule=cfg["statistics"]
    dims=rule["direction"]
    num=rule["numeric"]
    n,r=cfg["design"]["total_centers"],cfg["design"]["repeats"]
    counts=[row["centers"] for row in rows]
    require(a["fourth"].shape==(n,2,4) and a["physical"].shape==(n,r,2,3)
            and a["direction_teacher"].shape==(n,r,2,13) and a["direction_base_score"].shape==(n,r,2,13)
            and a["direction_candidate_score"].shape==(n,r,2,2,13)
            and np.array_equal(a["stratum_index"],np.repeat(np.arange(len(rows)),counts))
            and all(np.isfinite(a[k]).all() for k in fields[:6]),"Missing or nonfinite registered data")
    contrast=a["G_loglike_contrasts"]
    difference=contrast[:,:,:,1:,:]-contrast[:,:,:,:1,:]
    probes=cfg["design"]["fixed_y_probes_per_stratum"]
    require(contrast.shape==(len(rows)*probes,4,r,3,13),"Physical G validation grid")
    groups=[]
    for i,row in enumerate(rows):
        sl=slice(i*probes,(i+1)*probes)
        active=np.isin(np.arange(13),row["active_direction_indices"])
        eligible=a["contrast_valid"][sl] & active
        keep=np.broadcast_to(eligible[:,:,None,None,:],difference[sl].shape)
        require(np.isfinite(difference[sl][keep]).all() and np.any(keep),"Physical G probe coverage")
        count=keep.sum(axis=(0,1,2,4))
        rmse=np.sqrt(np.where(keep,difference[sl]**2,0).sum(axis=(0,1,2,4))/count)
        groups.append((rmse,count))
    g_rmse=np.stack([rmse for rmse,_ in groups])
    g_counts=np.stack([count for _,count in groups])
    raw=a["direction_candidate_score"]
    dense=a["direction_base_score"]
    teacher=a["direction_teacher"]
    control=(raw-dense[:,:,:,None,:]).mean(axis=1)
    teacher_center=(raw-teacher[:,:,:,None,:]).mean(axis=1)
    byseed=a["physical"].mean(axis=1)
    output=dict(fourth_center=a["fourth"],risk_center_by_seed=byseed,score_center=control,
                raw_candidate_score_center=raw.mean(axis=1),
                dense_score_center=dense.mean(axis=1), teacher_residual_center=teacher_center,
                teacher_score_center=teacher.mean(axis=1))
    summaries, banks, four_old, four, rs, rms, means, lowers, uppers, masks, passed = (
        [],[],[],[],[],[],[],[],[],[],[])
    offsets=np.r_[0,np.cumsum(counts)]
    for i,(row,left,right) in enumerate(zip(rows,offsets[:-1],offsets[1:],strict=True)):
        segment=slice(left,right)
        n_layer=right-left
        center=control[segment]
        mean=center.mean(axis=0)
        standard_error=center.std(axis=0,ddof=1)/np.sqrt(n_layer)
        critical=student.ppf(1-dims["alpha"]/(2*dims["family_size"]),n_layer-1)
        half=critical*standard_error+dims["numeric_buffer"]
        active=np.isin(np.arange(13),row["active_direction_indices"])
        lower,upper=mean-half,mean+half
        score_ok=(lower>=-dims["equivalence"]) & (upper<=dims["equivalence"]) & (half<=dims["halfwidth"])
        score_ok[...,~active]=True
        frame=np.column_stack((a["fourth"][segment].reshape(n_layer,8),
                               byseed[segment].mean(axis=1),byseed[segment].reshape(n_layer,6)))
        rng=np.random.Generator(np.random.PCG64(row["inference_namespace"]))
        count=rule["bootstrap_draws"]
        block=rule["bootstrap_chunk_size"]
        samples=np.vstack([rng.integers(n_layer,size=(min(block,count-j),n_layer),dtype=np.uint16)
                           for j in range(0,count,block)])
        draw=np.vstack([frame[part].mean(axis=1) for part in np.array_split(samples,count//128)])
        q4=np.quantile(draw[:,:8],1-rule["fourth_alpha"],axis=0).reshape(2,4)+rule["fourth_allowance"]
        q0=np.quantile(draw[:,[0,1,4,5]],1-rule["original_fourth_alpha"],axis=0).reshape(2,2)+rule["fourth_allowance"][:2]
        risk=np.quantile(draw[:,8:],1-rule["risk_alpha"],axis=0).reshape(3,3)+rule["risk_allowance"]
        distances=a["nearest_training_distance"][segment]
        bins=np.digitize(distances,cfg["design"]["distance_cutpoints"])
        outside=a["outside_training_box"][segment]
        summary=dict(name=row["name"], centers=int(n_layer), active_direction_indices=row["active_direction_indices"],
                     nearest_training_distance_quantiles=np.quantile(distances,[0,.25,.5,.75,1]).tolist(),
                     distance_development_bin_counts=np.bincount(bins,minlength=5).tolist(),
                     outside_training_box_each_axis=outside.sum(axis=0).tolist(),
                     outside_training_box_any_axis=int(outside.any(axis=1).sum()),
                     fourth_mean=a["fourth"][segment].mean(axis=0).tolist(),
                     fourth_positive_counts=(a["fourth"][segment]>0).sum(axis=0).tolist(),
                     risk_mean=byseed[segment].mean(axis=(0,1)).tolist(),
                     highest_abs_primary_score=float(abs(mean[...,active]).max()),
                     maximum_score_halfwidth=float(half[...,active].max()),
                     primary_failures=np.argwhere(~score_ok).tolist(),
                     paired_P_teacher_mean=teacher_center[segment,1].mean(axis=0).tolist(),
                     bootstrap_index_sha256=sha256(samples.astype("<u2",copy=False).tobytes()).hexdigest())
        summaries.append(summary)
        output[f"bootstrap_indices_{i}"]=samples
        banks.append(summary["bootstrap_index_sha256"])
        four_old.append(q0)
        four.append(q4)
        rs.append(risk[0])
        rms.append(risk[1:])
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
        masks.append(active)
        passed.append(score_ok)
    output.update(fourth_original_upper=np.array(four_old),fourth_upper=np.array(four),risk_upper=np.array(rs),
                  risk_upper_by_seed=np.array(rms),scores_mean=np.array(means),scores_lower=np.array(lowers),
                  scores_upper=np.array(uppers),score_active=np.array(masks),score_gates=np.array(passed))
    gates=dict(
        fourth_original=bool(np.all(output["fourth_original_upper"]<=0)),
        fourth_expanded=bool(np.all(output["fourth_upper"]<=0) and np.all(output["fourth_upper"][:,:,-1]<0)),
        physical_risk=bool(np.all(output["risk_upper"]<=rule["risk_margins"])),
        direction=bool(output["score_gates"].all()),
        directional_design_power=True,
        fixed_y=bool(np.max(a["fd_max_abs"])<=num["derivative_abs"]),
        physical_g_contrasts=bool(np.all(g_rmse<=num["physical_G_candidate_rmse_max"])),
    )
    dest=out/"screening-statistics.npz"
    archive(dest,output)
    result=dict(stage="item_03",protocol_sha256=reg["protocol_sha256"],seeds=cfg["target"]["seeds"],
                strata=[row["name"] for row in rows],centers_per_stratum=counts,pairs_per_center=r,
                gates=gates,passed_statistical_screen=all(gates.values()),bootstrap_sha256=banks,
                score_family_size=dims["family_size"],per_stratum=summaries,
                score_gates=output["score_gates"].tolist(),
                score_active=output["score_active"].tolist(),
                scores_mean=output["scores_mean"].tolist(),scores_lower=output["scores_lower"].tolist(),
                scores_upper=output["scores_upper"].tolist(),
                fourth_upper=output["fourth_upper"].tolist(),fourth_original_upper=output["fourth_original_upper"].tolist(),
                risk_upper=output["risk_upper"].tolist(),risk_upper_by_seed=output["risk_upper_by_seed"].tolist(),
                G_contrast_candidate_rmse=g_rmse.tolist(),G_contrast_valid_comparisons=g_counts.tolist(),
                fd_max_abs=float(np.max(a["fd_max_abs"])),physical_sha256=sha(path),
                statistics_sha256=sha(dest),script_sha256=sha(Path(__file__)),wall_seconds=perf_counter()-start,
                item_04_opened=False,sampling=reg["sampling"])
    write(out/"screening.json",result)
    print("Item 03 registered gates "+str(gates), flush=True)


def decide(out,cfg,reg):
    s=read(out/"screening.json")
    v=read(out/"independent-verification.json")
    p=read(out/"physical-receipt.json")
    require(v["passed"] and v["protocol_sha256"]==reg["protocol_sha256"]==s["protocol_sha256"]==p["protocol_sha256"]
            and not v["item_04_opened"] and v["sampling"]==reg["sampling"]
            and v["verifier_sha256"]==cfg["item03_code_sha256"]["verify-tdcii-item03.py"],
            "Independent replay is missing or mismatched")
    require(v["gates"]==s["gates"],"Independent and primary gate decisions differ")
    require(v["independent_admission"]==s["passed_statistical_screen"]==all(s["gates"].values()),
            "Independent gate summary differs")
    files=dict(v["verified_file_sha256"])
    required={"registration.json","physical.npz","physical-receipt.json","physical-chunk-receipt.json",
              "moment-diagnostics.npz","screening.json","screening-statistics.npz"}
    require(required<=files.keys(),"Incomplete verifier artifacts")
    for key,checksum in files.items():
        require(sha(out/key)==checksum,f"Accepted evidence changed {key}")
    limit=cfg["cost"]
    elapsed=p["run_seconds"]+s["wall_seconds"]+v["elapsed_seconds"]
    peak=max(p["peak_rss_gib"],v["peak_rss_gib"])
    pairs=sum(s["centers_per_stratum"])*s["pairs_per_center"]
    resource=(pairs<=limit["physical_pairs_max"] and elapsed<=limit["development_wall_seconds"]
              and peak<=limit["peak_rss_gib"])
    passed=resource and v["independent_admission"]
    files["independent-verification.json"]=sha(out/"independent-verification.json")
    result=dict(stage="v1.9.1 item 03", protocol_commit=reg["protocol_commit"],protocol_sha256=reg["protocol_sha256"],
                denominators=dict(centers_per_stratum=s["centers_per_stratum"],pairs_per_center=s["pairs_per_center"],
                                  total_G_P_pairs=pairs,total_observations=2*pairs,score_family_size=s["score_family_size"]),
                statistical_gates=s["gates"],resource_gate=resource,passed=passed,evidence_review_completed=True,
                item_03_opened=True,eligible_for_item_04=passed,item_04_opened=False,sampling=reg["sampling"],
                aggregate_wall_seconds=elapsed,peak_rss_gib=peak,verified_file_sha256=files,
                code_sha256=cfg["item03_code_sha256"])
    write(out/"decision.json",result)
    print(f"Item 03 passed: {passed}. Eligibility for item 04: {passed}. Item 04 remains sealed.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","physical","screen","decide"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pressure-payload",type=Path)
    args=parser.parse_args()
    cfg,reg=registration(args.out,args.pressure_payload)
    if args.action=="physical":
        require(args.pressure_payload is not None,"Provide restored 02.10 pressure payload")
        from tdcii_item03_physical import generate_physical
        generate_physical(args.out,cfg,reg["protocol_sha256"],args.pressure_payload)
    elif args.action=="screen":
        screen(args.out,cfg,reg)
    elif args.action=="decide":
        decide(args.out,cfg,reg)


if __name__=="__main__":
    main()
