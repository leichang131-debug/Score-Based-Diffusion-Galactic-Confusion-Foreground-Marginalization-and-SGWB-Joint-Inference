#!/usr/bin/env python3
"""Audit sealed independent missing-batch rebuilds without admitting the old SHA gate."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


ROOT=Path("results/research/route-b")
FREEZE=Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
SOURCE=ROOT/"v193-step063/source-bank.json"
INVENTORY=ROOT/"v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def compare(a,b):
    for field in ("columns","source_ids","source_rows"):
        if not np.array_equal(a[field],b[field]):
            raise ValueError(f"Changed {field}")
    ac,as_ = a["cosine"],a["sine"]
    bc,bs = b["cosine"],b["sine"]
    if ac.shape!=bc.shape or ac.shape!=as_.shape or bc.shape!=bs.shape:
        raise ValueError("Coefficient shapes differ")
    if any(x.dtype!=np.float64 or not np.isfinite(x).all() for x in (ac,as_,bc,bs)):
        raise ValueError("Invalid phase quadratures")
    diff_sq=np.sum((ac-bc)**2+(as_-bs)**2,axis=1)
    ref_sq=np.sum(bc**2+bs**2,axis=1)
    if np.any((ref_sq==0)&(diff_sq!=0)):
        raise ValueError("Structural zero reference differs")
    by_source=np.sqrt(np.divide(diff_sq,ref_sq,out=np.zeros_like(ref_sq),where=ref_sq>0))
    max_row=int(np.argmax(by_source))
    return {"max_joint_per_source":float(by_source[max_row]),
            "worst_source_id":int(b["source_ids"][max_row]),
            "sources":len(by_source),
            "relative_batch_frobenius":float(np.sqrt(diff_sq.sum()/ref_sq.sum())) if ref_sq.sum()>0 else 0.}


def audit(left,right,producer,output,*,diagnostic_only=False):
    plan=read(FREEZE)
    archive=read(SOURCE)
    degraded=set(read(INVENTORY)["missing_files"])
    source_key="coefficient_files"
    inventory={r["file"]:r for r in archive[source_key] if r["file"] in degraded}
    lp=left/"coefficient-manifest.json"
    a=read(lp)
    ls={x["file"]:x for x in a[source_key]}
    if a["equivalence_protocol_sha256"]!=digest(FREEZE) or len(ls)!=720:
        raise ValueError("Invalid staged path A")
    meta=read(producer)
    entries=meta[source_key] if diagnostic_only else meta["coefficient_files"]
    rs={x["file"]:x["sha256"] for x in entries if x["file"] in inventory}
    if set(rs)!=set(inventory) or len(rs)!=114:
        raise ValueError("Missing planned coefficients")
    accepted=[]
    cap=plan["acceptance"]["coefficients_raw_max_joint_relative"]
    for name,original in inventory.items():
        f_a,f_b=left/name,right/name
        if digest(f_a)!=ls[name]["sha256"] or digest(f_b)!=rs[name]:
            raise ValueError(f"Unbound payload {name}")
        with np.load(f_a,allow_pickle=False) as x,np.load(f_b,allow_pickle=False) as y:
            entry=compare(x,y)
        accepted.append({"file":name,"band_index":original["band_index"],**entry,
                         "raw_gate_passed":entry["max_joint_per_source"]<=cap and
                                           entry["relative_batch_frobenius"]<=cap,
                         "left_sha256":ls[name]["sha256"],"right_sha256":rs[name],
                         "original_sha256":original["sha256"]})
    numeric=all(row["raw_gate_passed"] for row in accepted)
    report={"schema":"tdcii-v193-step065a-rebuilt-coefficient-comparison-v1",
            "frozen_plan_sha256":digest(FREEZE),"left_manifest_sha256":digest(lp),
            "right_producer_manifest_sha256":digest(producer),"diagnostic_only":diagnostic_only,
            "comparison_count":len(accepted),"reconstructed_source_count":sum(x["sources"] for x in accepted),
            "raw_gate":cap,"raw_gate_passed":numeric,"upstream_passed":numeric and not diagnostic_only,
            "endpoint_forward_budget_certified":False,"original_sha256_gate_passed":False,
            "max_joint_per_source":max(x["max_joint_per_source"] for x in accepted),
            "max_relative_batch_frobenius":max(x["relative_batch_frobenius"] for x in accepted),
            "failed_batch_count":sum(not x["raw_gate_passed"] for x in accepted),
            "rows":accepted,"new_observation_draws":0}
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(f"{report['comparison_count']} batches, {report['failed_batch_count']} failed, max {report['max_joint_per_source']:.6g}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left",type=Path,required=True)
    p.add_argument("--right",type=Path,required=True)
    p.add_argument("--producer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--diagnostic-only",action="store_true")
    a=p.parse_args()
    audit(a.left,a.right,a.producer,a.out,diagnostic_only=a.diagnostic_only)
