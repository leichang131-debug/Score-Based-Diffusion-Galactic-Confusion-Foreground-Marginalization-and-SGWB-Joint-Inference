#!/usr/bin/env python3
"""Summarize physical mass, frozen grouped capacity and an algebraic shrink oracle."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


DEFAULT = Path("configs/research/route-b/v193-step065a/protocol.json")
PARENT = Path("configs/research/route-b/v193-step064/protocol.json")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def summarize_row(point,caps,arms,numerical):
    summaries={}
    for window,record in point["windows"].items():
        tensor = record["tensor"]
        h = tensor["physical"]["total_atom_mass"]
        cap = caps[window]
        summaries[window] = {"physical_H":h,"grouped_theoretical_H_strict_cap":cap,
                             "structurally_exceeds_H_cap":h>=cap,
                             "minimum_H_deficit_fraction_due_to_cap":max(0.,1.-cap/h),"arms":{}}
        for arm in arms:
            law = tensor["candidates"][arm]
            full = law["full"]
            norm_squared = full["model_norm_squared"]
            left,right = full["physical_contraction"]
            if left != right:
                raise ValueError("Requires exact physical inner product from all source rows")
            delta = norm_squared-2*left
            tolerance = numerical*max(1.,abs(norm_squared),2*abs(left))
            if abs(delta-full["raw_squared_error_delta"][1]) > tolerance:
                raise ValueError("Reported complete tensor error difference cannot be reconstructed")
            # t scales the negative rank-one atom masses without moving their axes.
            # An implementation could set delta_axis *= t**(1/4). We only report
            # per-row oracle arithmetic that uses the available physical answer.
            shrink = min(1.,max(0.,left/norm_squared)) if norm_squared>0 else 0.
            oracle = shrink**2*norm_squared-2*shrink*left
            scale = full["physical_norm"][1]**2
            summaries[window]["arms"][arm] = {
                "reported_exact_tensor_delta":delta,"worsens_exact_tensor_vs_D":delta>tolerance,
                "frozen_model_H":law["model_atom_mass"],
                "signed_H_underfit_fraction":1.-law["model_atom_mass"]/h,
                "oracle_mass_shrink_factor":shrink,"oracle_exact_tensor_delta":oracle,
                "oracle_gain_divided_by_physical_norm_squared_upper":-oracle/scale,
            }
    return summaries


def summarize(protocol,registry,receipt_dir):
    cfg,parent,plan = map(read,(protocol,PARENT,registry))
    if (digest(PARENT)!=cfg["pinned_sha256"][str(PARENT)] or plan["protocol_sha256"]!=digest(protocol)
            or plan["stream"]!="development_a" or cfg["legacy_sampling"]!=plan["legacy_sampling"]):
        raise ValueError("Changed design, control model or continuation scope")
    rank_caps = {key:2*parent["models"]["lambda"]*rank*parent["models"]["delta_cap"]**4
                 for key,rank in parent["models"]["ranks"].items()}
    arms = [arm+"-"+str(seed) for arm in cfg["method_arms"] for seed in cfg["seeds"]]
    numerical = cfg["statistics"]["tensor_truncation_relative_float64_guard"]
    registry_rows = {x["id"]:x for x in plan["centers"]}
    points = {}
    weight_signatures = {}
    for window in rank_caps:
        def names(frozen_arm):
            return f"results/research/route-b/v193-step064/model-{window}-{frozen_arm}.npz"

        weight_signatures[window] = {arm:cfg["pinned_sha256"][names(arm)] for arm in arms}
    for path in sorted(receipt_dir.glob("center-*.json")):
        point=read(path)
        row=point["center"]
        signature = point["custody"]
        if (registry_rows.get(row["id"])!=row or row["id"] in points or
                signature["registry_sha256"]!=digest(registry) or signature["protocol_sha256"]!=digest(protocol)
                or signature["source_and_model_custody"]["model_sha256"]!=weight_signatures):
            raise ValueError(f"Changed center record or frozen 06.4 weights in {path}")
        points[row["id"]] = {"layer":row["layer"],"source_receipt_sha256":digest(path),
                             "windows":summarize_row(point,rank_caps,arms,numerical)}
    summary = {}
    for window,cap in rank_caps.items():
        table = [item["windows"][window] for item in points.values()]
        if not table:
            continue
        per_arm={}
        for arm in arms:
            values = [row["arms"][arm] for row in table]
            worsened = sum(m["worsens_exact_tensor_vs_D"] for m in values)
            fractional_deficit = [m["signed_H_underfit_fraction"] for m in values]
            per_arm[arm] = {
                "worsened_centers":worsened,"fraction_worsened":worsened/len(values),
                "signed_H_underfit_fraction_min_max":[min(fractional_deficit),max(fractional_deficit)],
                "worsened_center_ids":[code for code,row in points.items()
                    if row["windows"][window]["arms"][arm]["worsens_exact_tensor_vs_D"]],
            }
        summary[window] = {"centers":len(table),"max_physical_H":max(x["physical_H"] for x in table),
                           "centers_exceeding_strict_H_cap":sum(x["structurally_exceeds_H_cap"] for x in table),
                           "H_cap_center_ids":[code for code,row in points.items()
                                if row["windows"][window]["structurally_exceeds_H_cap"]],
                           "grouped_theoretical_H_strict_cap":cap,"arms":per_arm}
    return {"advisory_only":True,"scientific_admission_granted":False,"new_observations_generated":False,
            "trained_or_retuned_weights":False,"frozen_064_weights_sha256":weight_signatures,
            "method":"Report strict support/mass cap independent of exact tensor alignment. Diagnostic oracle t optimizes a scalar reduction along existing atoms, not a fitted or validated candidate.",
            "full_tensor_sign_guard_relative":numerical,"complete_development_a":len(points)==len(plan["centers"]),
            "planned_centers":len(plan["centers"]),"measured_centers":len(points),
            "per_window":summary,"centers":points,"registry_sha256":digest(registry),
            "protocol_sha256":digest(protocol),"implementation_sha256":digest(Path(__file__))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=DEFAULT)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--receipt-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=summarize(args.protocol,args.registry,args.receipt_dir)
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
