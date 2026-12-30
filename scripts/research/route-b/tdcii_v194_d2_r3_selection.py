"""Paired fixed-cell selection and pre-confirmation power screen for D2 round 3."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

from tdcii_v194_d2_r3_common import (
    PROTOCOL_SHA256, SCRIPTS, SELECTION_SCHEMA, digest, engineering_record, load_protocol,
    read_json, require, stream_key, validate_advance, write_json,
)


CANDIDATES = ("stratified_symmetric", "stratified_one_sided")
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
PRIMARY = ("sparse_weak", "mixed_weak")
METRICS = ("excess", "undershoot", "tensor", "probe", "weak_probe",
           "zero_tensor", "zero_trace", "zero_probe", "strong_null_probe")


def denominators(training):
    na = len(training["overlap_angles"])
    nw = len(training["weak_H"])
    ns = len(training["strong_H"])
    return dict(zip(FAMILIES,(na,na*nw,na*nw*ns,na*ns),strict=True))


def validate_runner(protocol, advance, path, phase, arms, n):
    data=read_json(path)
    common = (data["protocol_sha256"] == PROTOCOL_SHA256
              and data["implementation_sha256"] == digest(Path(__file__).parent/SCRIPTS["runner"])
              and data["advance_sha256"] == digest(advance)
              and data["phase"] == phase and data["stream_key"] == stream_key(protocol, phase)
              and data["held"] == protocol["held"])
    require(common, f"Runner {phase} binding changed")
    families=data["families"]
    require(families.keys() == set(FAMILIES), "Incomplete family roster")
    all_seeds=set()
    for name, count in denominators(protocol["training"]).items():
        rows=families[name]
        counts=Counter(row["cell"] for row in rows)
        require(len(counts)==count and set(counts.values())=={n}, f"Changed fixed cells or replication in {name}")
        require(len({row["episode_id"] for row in rows})==len(rows), f"Repeated episode ID in {name}")
        for row in rows:
            require(row["episode_seed"] not in all_seeds, "Reused episode seed")
            all_seeds.add(row["episode_seed"])
            require(set(row["arms"])==set(arms), f"Missing arm in {name}")
            for values in row["arms"].values():
                require(isinstance(values["guards_passed"],bool), f"Invalid guard in {name}")
                require(all(math.isfinite(values[k]) and values[k]>=0 for k in METRICS), f"Invalid {name} metrics")
    return data


def by_cell(rows, arm, reference, metric, reference_multiplier=1., reverse=False):
    values={}
    for row in rows:
        x=row["arms"][reference][metric]
        y=row["arms"][arm][metric]
        difference=reference_multiplier*x-y if not reverse else y-reference_multiplier*x
        values.setdefault(row["cell"],[]).append(difference)
    return [np.asarray(v) for v in values.values()]


def family_cells(groups, weights):
    # The family and crossed design cells have fixed weights. Estimate uncertainty
    # from independent episodes within each cell, not from axes/readout rows.
    parts=[]
    for family, weight in zip(groups,weights,strict=True):
        for cell in family:
            parts.append((cell,weight/len(family)))
    return parts


def mean_and_bound(groups, weights, alpha, upper=False):
    parts=family_cells(groups,weights)
    mean=math.fsum(float(np.mean(x))*w for x,w in parts)
    coeff=[(w*w*float(np.var(x,ddof=1)),len(x)) for x,w in parts]
    var=math.fsum(v/n for v,n in coeff)
    if not var:
        return mean,mean,0.,None,0.
    df=var**2/math.fsum((v/n)**2/(n-1) for v,n in coeff)
    radius=float(t.ppf(1-alpha,df))*math.sqrt(var)
    return mean,mean+radius if upper else mean-radius,var,df,math.fsum(v for v,_ in coeff)


def mean_metric(rows,arm,metric):
    return float(np.mean([row["arms"][arm][metric] for row in rows]))


def comparison(families, spec, arm):
    points={}
    primary_fraction = spec["weak_improvement_min"]
    adjusted=[by_cell(families[f],arm,"baseline","excess",1-primary_fraction) for f in PRIMARY]
    mean, lcb, var, df, variance_constant=mean_and_bound(adjusted,[.5,.5],spec["alpha"])
    controls=("baseline","uniform",arm)
    optimizer=all(row["arms"][a]["guards_passed"] for rows in families.values() for row in rows for a in controls)
    passed_other=[]
    for family,rows in families.items():
        details = {}
        tests = []
        if family == "exact_zero":
            for m,cap in spec["zero_absolute_caps"].items():
                vals=[(row["arms"]["baseline"][f"zero_{m}"],row["arms"][arm][f"zero_{m}"]) for row in rows]
                worst=max(b-a-max(spec["zero_absolute_margins"][m],spec["zero_relative_margin"]*a) for a,b in vals)
                value=max(max(a,b) for a,b in vals)
                tests.append({"metric":f"zero_{m}","worst_paired_excess":worst,"max":value,"cap":cap,
                              "passed":worst<=0 and value<=cap})
        else:
            for m in (("tensor","probe","undershoot") if family in PRIMARY else ("tensor","probe")):
                a,b=(mean_metric(rows,k,m) for k in ("baseline",arm))
                margin=max(spec["relative_noninferiority_margin"]*a,spec["absolute_normalized_noninferiority_margin"])
                tests.append({"metric":m,"base":a,"candidate":b,"margin":margin,"passed":b<=a+margin})
        if family in PRIMARY:
            a,b,u=(mean_metric(rows,k,"excess") for k in ("baseline",arm,"uniform"))
            details.update({"base_excess":a,"candidate_excess":b,"uniform_excess":u,
                            "point_improvement":(a-b)/a if a>0 else None})
            base=mean_metric(rows,"baseline","weak_probe")
            margin=max(spec["relative_noninferiority_margin"]*base,spec["absolute_normalized_noninferiority_margin"])
            m,upper,_,_,_=mean_and_bound([by_cell(rows,arm,"baseline","weak_probe",reverse=True)],
                                        [1.],spec["alpha"],upper=True)
            tests.append({"metric":"weak_probe","paired_difference":m,"upper":upper,"margin":margin,"passed":upper<=margin})
        if family=="strong":
            a=spec["strong_null_probe_absolute_margin"]
            r=spec["strong_null_probe_relative_margin"]
            worst=max(row["arms"][arm]["strong_null_probe"]-row["arms"]["baseline"]["strong_null_probe"]
                      -max(a,r*row["arms"]["baseline"]["strong_null_probe"]) for row in rows)
            tests.append({"metric":"strong_null_probe","worst_paired_excess":worst,"passed":worst<=0})
        passed_other.extend(entry["passed"] for entry in tests)
        details["gates"]=tests
        points[family]=details
    two_weak=all(points[f]["point_improvement"] is not None and points[f]["point_improvement"]>=primary_fraction for f in PRIMARY)
    return {"arm":arm,"family":points,"optimizer_guards_passed":optimizer,"noninferiority_and_null_passed":all(passed_other),
            "adjusted_primary":mean,"one_sided_lower":lcb,"variance":var,"degrees_of_freedom":df,
            "variance_times_replicates":variance_constant,"both_weak_point_gates_passed":two_weak,
            "avg_weak_risk_baseline":float(np.mean([points[f]["base_excess"] for f in PRIMARY])),
            "pooled_advantage_vs_uniform":float(np.mean([points[f]["uniform_excess"]-points[f]["candidate_excess"] for f in PRIMARY])),
            "passed":bool(two_weak and lcb>=0 and optimizer and all(passed_other))}


def planning_n(spec, measure):
    delta=(spec["planned_effect_fraction"]-spec["weak_improvement_min"])*measure["avg_weak_risk_baseline"]
    if delta<=0:
        return None
    v=measure["variance_times_replicates"]
    for rep in spec["confirmation_replicate_grid"]:
        if v==0 or norm.cdf(delta/math.sqrt(v/rep)-t.ppf(1-spec["alpha"],rep-1)) >= spec["power_target"]:
            return rep
    return None


def selection_record(protocol, advance):
    advance=Path(advance)
    validate_advance(advance,protocol)
    train, spec=protocol["training"],protocol["acceptance"]
    data_path=advance.parent/"weak-development.json"
    data=validate_runner(protocol,advance,data_path,"development",train["arms"],train["development_replicates_per_cell"])
    require(data.get("selection_sha256") is None, "Unexpected selection on D2 development")
    restore=data.get("recovery",{})
    require(restore.get("exact_fresh_process") is True and restore.get("checked_arms")==train["arms"]
            and restore.get("step")==protocol["adam"]["interrupt_after"],
            "Synthetic checkpoint replay required for all five arms")
    rows=[comparison(data["families"],spec,arm) for arm in CANDIDATES]
    eligible=[]
    for row in rows:
        n=planning_n(spec,row) if row["passed"] else None
        row["confirmation_replicates_if_eligible"]=n
        if n is not None:
            eligible.append((row["arm"], n))
    arm, n=eligible[0] if eligible else ("baseline",None)
    return {"schema":SELECTION_SCHEMA,"protocol_sha256":PROTOCOL_SHA256,"advance_sha256":digest(advance),
            "development_sha256":digest(data_path),"status":"candidate_locked" if eligible else "baseline_only",
            "candidate":{"arm":arm},"confirmation_replicates_per_cell":n,"confirmation_allowed":bool(eligible),
            "developer_candidate_screen":rows,"held":protocol["held"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--advance",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=load_protocol(args.protocol)
    result=selection_record(protocol,args.advance) if args.advance else engineering_record(protocol,args.out.parent)
    write_json(args.out,result)


if __name__=="__main__":
    main()
