#!/usr/bin/env python3
"""Authenticate a complete high-precision diagnostic panel, retaining failure gates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


CONFIG=Path("configs/research/route-b/v193-step065a/high-precision-recheck.json")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def summarize(directory,out):
    plan=read(CONFIG)
    protocol_sha=digest(CONFIG)
    for path,pin in plan["pinned_files"].items():
        require(digest(Path(path))==pin,"Frozen artifact changed: "+path)
    mp=read(directory/"highprec-batched-response.json")
    weak=read(directory/"weak-coordinate-exact.json")
    old=read(directory/"frozen-endpoint-necessary.json")
    for receipt in (mp,weak,old):
        require(receipt["protocol_sha256"]==protocol_sha and receipt["new_observation_draws"]==0
                and not receipt["original_sha256_gate_passed"],"Frozen result state changed")
    require(len(mp["rows"])==mp["fixed_source_rows"]==19
            and all(len(x["days"])==2 for x in mp["rows"]) and old["endpoint_total"]==96,
            "Incomplete frozen denominator")
    require({(x["file"],x["source_id"]) for x in mp["rows"]}==
            {(x["file"],x["source_id"]) for x in plan["failing_band00_batches"]},
            "Changed selected source panel")
    require({str(x["band"]):x["evaluated_frozen_failures"] for x in weak["bands"]}
            ==plan["band_variance_counts_from_prior_receipt"],"Changed weak-coordinate denominator")
    states={}
    largest={"source_leg":0.,"white_chart_leg":0.}
    for name in plan["centers"]:
        x=read(directory/f"white-{name}.json")
        require(x["protocol_sha256"]==protocol_sha and x["sources"]==218547 and x["batches"]==720
                and x["four_phase_atoms_per_source"]==4 and not x["end_to_end_upper_bound_certified"]
                and not x["new_observation_draws"],"Unrecognized all-source replay result")
        require(x["center"]==name and len(x["conditional_propagated_endpoints"])==6,
                "Wrong center or missing candidate")
        details=x["selected_coordinates"]
        legs=[v for family in x["conditional_propagated_endpoints"].values() for v in family.values()]
        require(len(legs)==24,"Incomplete endpoint denominator")
        source_max=max(v["source_leg_over_positive_scale"] for v in legs)
        chart_max=max(v["white_chart_leg_over_positive_scale"] for v in legs)
        largest["source_leg"]=max(largest["source_leg"],source_max)
        largest["white_chart_leg"]=max(largest["white_chart_leg"],chart_max)
        states[name]={"necessary_separation_by_coordinate":{
            k:{"entry":s["entry"],
               "conditional_min_common_relative":s["conditional_certified_min_common_relative_enclosure"],
               "exceeds_gate":s["conditional_difference_disproves_common_1e10"]} for k,s in details.items()},
            "max_conditional_source_endpoint_relative_upper":source_max,
            "max_conditional_white_endpoint_relative_upper":chart_max,
            "source_endpoint_allocations_proved":sum(v["source_budget_met_conditionally"] for v in legs),
            "white_endpoint_allocations_proved":sum(v["white_chart_budget_met_conditionally"] for v in legs)}
    day=[val for x in mp["rows"] for val in x["days"]]
    entries=day[0]["telescoping_component_relative_to_shared_output_scale"]
    record={"schema":"tdcii-v193-step065a-high-precision-admission-v1",
            "protocol_sha256":protocol_sha,"original_sha256_gate_passed":False,
            "frozen_source_cases":len(day),"frozen_weak_coordinates":sum(
                x["evaluated_frozen_failures"] for x in weak["bands"]),
            "weak_coordinates_still_over_threshold":{str(x["band"]):x["exact_B_failures_remaining"] for x in weak["bands"]},
            "source_attribution_max_by_component":{name:max(
                v["telescoping_component_relative_to_shared_output_scale"][name] for v in day) for name in entries},
            "existing_six_weight_endpoint_replay_count":old["endpoint_total"],
            "targeted_white_replays":states,
            "largest_conditional_relative_endpoint_upper_bounds":largest,
            "original_relative_gate":plan["propagation"]["total_relative_gate"],
            "absolute_total_forward_bound_certified":False,
            "formal_centers_completed":0,"formal_centers_expected":52,
            "eligible_to_launch_formal_52":False,
            "axis_weight_or_rank_repair_admitted":False,
            "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
            "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"]}
    with out.open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    summarize(a.directory,a.out)
