#!/usr/bin/env python3
"""Register or analyze the 02.10 supplementary pressure cohorts."""

import argparse
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.stats import beta

CONFIG = Path("configs/research/route-b/tdcii-v191-step0210-pressure.json")
DEVELOPMENT = CONFIG.with_name("tdcii-v191-step0210-pressure-development.json")
OLD_CONFIG = CONFIG.with_name("tdcii-v191-step029-formal.json")
CALIBRATION = CONFIG.with_name("tdcii-v191-step028-risk-calibration.json")
RESERVED = {2612691904,2612691905,2612693507}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git",*args])


def save(path, body):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def archive(path, **arrays):
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def keys(rows):
    return {v for row in rows for k,v in row.items() if k.endswith("_seed")}


def check_development(root, cfg):
    policy = cfg["design_power"]
    plans = read(root/"planning.json")
    source = root/"physical.npz"
    events = root/"planning-events.npz"
    require(plans["development_sha256"]==digest(source) and
            plans["planning_events_sha256"]==digest(events) and
            plans["design_implementation_sha256"] == digest(Path(__file__).with_name(
                "tdcii_pressure_0210_design.py")) and plans["seed"]==policy["stream"] and
            plans["power_planning_only"] and not plans["formal_stream_opened"] and
            not plans["reserved_stream_opened"], "Development receipt identity")
    candidates, reps = policy["candidate_counts"], policy["outer_trials"]
    with np.load(events,allow_pickle=False) as handle:
        data = dict(handle)
    np.testing.assert_array_equal(data["candidate_counts"],candidates)
    np.testing.assert_array_equal(data["trial_ids"],np.arange(reps))
    null, power = data["null_events"], data["joint_power"]
    require(null.shape==(len(candidates),reps,4) and power.shape==(len(candidates),reps,2),
            "Missing pressure Monte Carlo trial")
    bounds, baseline = data["trial_bounds"], data["development_mean"]
    require(bounds.shape==(len(candidates),reps,3,4,3) and baseline.shape==(3,3)
            and np.isfinite(bounds).all() and np.isfinite(baseline).all(),"Incomplete pressure planning bounds")
    margins = np.asarray(cfg["statistics"]["risk_margins"])
    np.testing.assert_array_equal(null,(bounds <= baseline[None,None,:,None,:]).any(axis=(2,4)))
    alternative = np.stack(((bounds[:,:,:,0] <= margins).all(axis=(2,3)),
                            (bounds[:,:,:,0]+.5*(margins-baseline) <= margins).all(axis=(2,3))),axis=-1)
    np.testing.assert_array_equal(power,alternative)
    n, p = null.sum(axis=1), power.sum(axis=1)
    alpha = policy["mc_alpha"]/policy["mc_claims"]
    upper = np.where(n==reps,1.,beta.ppf(1-alpha,n+1,reps-n))
    lower = np.where(p==0,0.,beta.ppf(alpha,p,reps-p+1))
    for i,row in enumerate(plans["candidates"]):
        np.testing.assert_array_equal(row["null_counts"],n[i])
        np.testing.assert_array_equal(row["joint_pass_counts"],p[i])
        np.testing.assert_allclose(row["null_upper"],upper[i],atol=1e-13,rtol=0.)
        np.testing.assert_allclose(row["joint_power_lower"],lower[i],atol=1e-13,rtol=0.)
    passed = (upper <= policy["family_false_pass_max"]).all(axis=1) & (lower >= policy["joint_power_min"]).all(axis=1)
    np.testing.assert_array_equal(passed,[row["passed"] for row in plans["candidates"]])
    chosen = next((candidate for candidate,ok in zip(candidates,passed,strict=True) if ok),None)
    require(chosen==plans["selected_centers_per_stratum"], "Design choice violates frozen order")
    return dict(passed=chosen is not None,selected_centers_per_stratum=chosen,
                pairs_per_center=cfg["design"]["repeats"],outer_trials=reps,
                empirical_and_half_gap_power_lower=lower.tolist(),boundary_family_false_pass_upper=upper.tolist(),
                pressure_development_protocol_sha256=digest(DEVELOPMENT),
                development_panel_sha256=digest(source),planning_sha256=digest(root/"planning.json"),
                planning_events_sha256=digest(events),item_03_opened=False,prepared_formal_cohort=False)


def registration(path, root):
    cfg = read(path)
    phase = cfg["phase_policy"]
    stage = phase["stage"]
    require(path == (DEVELOPMENT if stage=="development" else CONFIG) and stage in {"development","formal"},
            "Pressure phase and configuration")
    code = Path(__file__).parent
    commit = git("log","-1","--format=%H","--",str(path)).decode().strip()
    origin = git("rev-parse","refs/remotes/origin/main").decode().strip()
    require(git("show",f"{commit}:{path}")==path.read_bytes() and
            subprocess.run(["git","merge-base","--is-ancestor",commit,origin],check=False).returncode==0,
            "Pressure protocol must be pushed before opening its streams")
    for relative, want in cfg["pinned_sha256"].items():
        require(digest(Path(relative))==want,f"Pinned input changed: {relative}")
    for name, want in cfg["pressure_code_sha256"].items():
        require(digest(code/name)==want,f"Pressure implementation changed: {name}")
    old = read(OLD_CONFIG)
    initial = read(Path(cfg["prior_handoff"])/"handoff.json")["decision"]
    require(initial["audit_completed"] and initial["all_formal_029_gates_passed"]
            and not initial["item_03_opened"],"Expected 02.10 handoff")
    require(phase["allow_generation"]==["step_02_10_pressure"] and not phase["item_03_opened"]
            and phase["sampling"]==old["phase_policy"]["sampling"] and all(phase["sampling"].values())
            and set(cfg["sealed_streams"]["item_03_and_later"])|{cfg["sealed_streams"]["unused_formal_029_stress"]}==RESERVED,
            "Protected stage authorization")
    require(cfg["design"]["stage"]==stage and cfg["design"]["dimension"]==60 and cfg["design"]["repeats"]==32,
            "Pressure data layout")
    require(cfg["physical"]==old["physical"] and cfg["sample_lock_sha256"]==old["sample_lock_sha256"],
            "Frozen physical model and covariances")
    current = keys(cfg["strata"])
    formal = keys(cfg["formal_namespace_book"])
    require(len(formal)==9 and len(current)==(6 if stage=="development" else 9), "Pressure stream multiplicity")
    old_groups = [set(x.values()) for x in read(CALIBRATION)["streams"].values()]
    require(all(group.isdisjoint(current|formal) for group in [*old_groups,RESERVED]),
            "Pressure namespace collides with an existing stage")
    require([row["name"] for row in cfg["strata"]]==["low_acc_only","high_shallow_ast_only","acc_ast_overlap"],
            "Pressure strata are not in the fixed order")
    boxes = [np.asarray(row["physical_bounds"]) for row in cfg["strata"]]
    for one,other in combinations(boxes,2):
        require(np.any((one[:,1]<=other[:,0])|(other[:,1]<=one[:,0])),"Pressure boxes overlap")
    preset = old["statistics"]
    for name in ("risk_alpha","risk_margins","risk_allowance","risk_order","bootstrap_draws","bootstrap_chunk_size"):
        require(cfg["statistics"][name]==preset[name],f"Pressure missed frozen {name}")
    if stage=="development":
        plan = cfg["design_power"]
        require(current.isdisjoint(formal) and plan["stream"] not in current|formal|RESERVED|set.union(*old_groups)
                and all(row["centers"]==plan["development_centers_per_stratum"] for row in cfg["strata"]),
                "Pressure design flow separation")
    else:
        dev_cfg = read(DEVELOPMENT)
        dev = Path(cfg["pressure_development"])
        lock = check_development(dev, dev_cfg)
        require(current==formal and current.isdisjoint(keys(dev_cfg["strata"])|{dev_cfg["design_power"]["stream"]})
                and lock["passed"] and lock==read(dev/"sample-size-lock.json")==cfg["pressure_sample_lock"]
                and all(row["centers"]==lock["selected_centers_per_stratum"] for row in cfg["strata"]),
                "Formal pressure cohort failed design admission")
        for row, previous in zip(cfg["strata"],dev_cfg["strata"],strict=True):
            require(row["physical_bounds"]==previous["physical_bounds"] and row["name"]==previous["name"],
                    "Pressure population changed since design")
    opened = dict(protocol_sha256=digest(path),protocol_commit=commit,remote_registration_ancestor=origin,
                  active_stream="step_02_10_pressure",stage=stage,item_03_opened=False,
                  sampling=phase["sampling"],new_pressure_only=True)
    root.mkdir(exist_ok=True,parents=True)
    receipt = root/"registration.json"
    if receipt.exists():
        observed = read(receipt)
        same = lambda record: {k:v for k,v in record.items() if k!="remote_registration_ancestor"}
        require(same(observed)==same(opened),"Output belongs to a different pressure protocol")
        return cfg,observed
    save(receipt,opened)
    return cfg,opened


def screen(root, cfg, registration_info):
    start = perf_counter()
    path = root/"physical.npz"
    physical = read(root/"physical-receipt.json")
    protocol_sha256 = registration_info["protocol_sha256"]
    require(physical["protocol_sha256"]==protocol_sha256 and physical["panel_sha256"]==digest(path),
            "Physical pressure receipt protocol and payload")
    with np.load(path,allow_pickle=False) as handle:
        raw, layer = handle["physical"],handle["stratum_index"]
    n = cfg["strata"][0]["centers"]
    r = cfg["design"]["repeats"]
    require(raw.shape==(3*n,r,2,3) and np.isfinite(raw).all() and
            np.array_equal(layer,np.repeat(np.arange(3),n)), "Missing, repeated or nonfinite registered pressure rows")
    by_seed = raw.reshape(3,n,r,2,3).mean(axis=2)
    pooled = by_seed.mean(axis=2)
    endpoints = np.concatenate((pooled,by_seed.reshape(3,n,6)),axis=-1)
    opts = cfg["statistics"]
    count = opts["bootstrap_draws"]
    banks, means, uppers, risks, passed = [],[],[],[],[]
    for i,row in enumerate(cfg["strata"]):
        rng = np.random.Generator(np.random.PCG64(row["inference_seed"]))
        indices = np.concatenate([
            rng.integers(n,size=(min(opts["bootstrap_chunk_size"],count-j),n),dtype=np.uint16)
            for j in range(0,count,opts["bootstrap_chunk_size"])])
        sample = np.vstack([endpoints[i][part].mean(axis=1) for part in np.array_split(indices,count//128)])
        upper = np.quantile(sample,1-opts["risk_alpha"],axis=0,method="linear").reshape(3,3)
        upper += opts["risk_allowance"]
        gap = (pooled[i]-pooled[i].mean(axis=0))**2
        influence = np.divide(gap.max(axis=0),gap.sum(axis=0),out=np.zeros(3),where=gap.sum(axis=0)>0)
        risks.append(dict(mean=pooled[i].mean(axis=0).tolist(),
                          upper=upper[0].tolist(), upper_by_seed=upper[1:].tolist(),
                          largest_variance_fraction=influence.tolist(),
                          index_of_largest_variance=gap.argmax(axis=0).tolist()))
        banks.append(indices)
        means.append(sample)
        uppers.append(upper)
        passed.append(bool((upper[0]<=opts["risk_margins"]).all()))
    upper = np.stack(uppers)
    archive(root/"screening-statistics.npz",bootstrap_indices=np.stack(banks),bootstrap_means=np.stack(means),
            center_risk_pooled=pooled, center_risk_by_seed=by_seed, risk_upper_pooled=upper[:,0],
            risk_upper_by_seed=upper[:,1:])
    result = dict(protocol_sha256=protocol_sha256, stage="formal", strata=[row["name"] for row in cfg["strata"]],
                  centers_per_stratum=n, pairs_per_center=r, bootstrap_draws=count, risk=risks,
                  risk_upper_pooled=upper[:,0].tolist(),risk_upper_by_seed=upper[:,1:].tolist(),
                  passed_by_stratum=passed,passed_statistical_screen=all(passed),
                  pooling_scope="Pooled means use the same frozen seeds and all pair realizations. Seed-wise intervals are descriptive.",
                  bootstrap_sha256=[sha256(bank.astype("<u2",copy=False).tobytes()).hexdigest() for bank in banks],
                  physical_sha256=digest(path),statistics_sha256=digest(root/"screening-statistics.npz"),
                  script_sha256=digest(Path(__file__)),wall_seconds=perf_counter()-start)
    save(root/"screening.json",result)
    print(f"Formal pressure gates passed by stratum: {passed}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","physical","design","screen"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cfg, reg = registration(args.config,args.out)
    stage=cfg["phase_policy"]["stage"]
    if args.action=="physical":
        from tdcii_pressure_0210_physical import generate_physical
        generate_physical(args.out,cfg,reg["protocol_sha256"])
    elif args.action=="design":
        require(stage=="development","Only pressure development can evaluate power")
        from tdcii_pressure_0210_design import design
        if not (args.out/"planning.json").exists():
            design(args.out,cfg)
        lock=check_development(args.out,cfg)
        save(args.out/"sample-size-lock.json",lock)
        print(f"Pressure planning decision: {lock['selected_centers_per_stratum']} centers per stratum",flush=True)
    elif args.action=="screen":
        require(stage=="formal","Formal screen requires signed pressure cohort")
        screen(args.out,cfg,reg)


if __name__=="__main__":
    main()
