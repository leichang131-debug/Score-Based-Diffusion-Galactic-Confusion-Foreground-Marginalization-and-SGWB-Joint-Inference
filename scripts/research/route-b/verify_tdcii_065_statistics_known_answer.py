"""Small deterministic regression witness for grouping and sealed inference."""
import copy
import json
from pathlib import Path
import numpy as np

from tdcii_065_moment_audit import audit, require
from tdcii_065_power_design import evaluate_design_trials, percentile_order_statistics


def row(theta, value, pad=0.):
    d, h, p = 6, 15, 24
    z = [-1.]*p
    # D=0, P fourth projection = -1, B fourth projection=-1 -> Δ=-1.
    return {
        "dimension":d,"theta":theta,
        "physical":{
            "source_count":7,"full_source_contraction_count":7,"coordinate_counts":[d,h],
            "coordinate_contraction_exact":True,"directional_k4":z,
        },
        "candidates":{
            name:{
                "directional_k4":z, "full_model_squared_norm":1.,"full_model_physical_inner":1.,
                "full_raw_squared_error_delta":-1.,
                "coordinate_delta_lower":[value*d, value*h], "coordinate_delta_upper":[value*d,value*h],
                "coordinate_delta_estimate":[value*d,value*h],"numerical_absolute_allowance":[pad*d,0,0,0],
            } for name in ("B-a","B-b")
        },
    }


def exercise():
    plan = {
        "plan_id":"known-answer","phase":"known_answer","candidate_names":["B-a","B-b"],
        "weights":["a","b"],"bootstrap_draws":32768,"bootstrap_seed":7,"minimum_expected_tail_draws":32,
        "windows":[{"id":name,"dimension":6,"projection_count":24,"positive_scales":[1.]*4} for name in ("w0","w1")],
        "strata":[{"id":name,"weight":.5,"centers":4} for name in ("s0","s1")],
    }
    ids = list("abcd")
    result = {"plan_id":"known-answer","phase":"known_answer","weights":["a","b"],"centers":[]}
    for i,label in enumerate(("s0","s1")):
        for j,key in enumerate(ids):
            theta = [i,j]+[0]*8
            result["centers"].append({
                "window":"unused","id":label+key,"layer":label,"theta":theta,
                "nearest_training_distance":.1,
                "windows":{"w0":row(theta,0.,0.),"w1":row(theta,-1.,0.)},
            })
    baseline = audit(plan,result)
    require(baseline["moment_statistical_gates_pass"] and not baseline["formal_065a_eligible"], "Known answer")
    require(baseline["status_by_stratum"]["s0"]["windows"]["w0"]["original"]["upper"]==[[0.,0.],[0.,0.]],
            "Identity moments")
    changed = copy.deepcopy(result)
    changed["centers"][0]["windows"]["w0"]["candidates"]["B-b"]["numerical_absolute_allowance"][0] = 1e-3
    failure = audit(plan,changed)
    require(not failure["moment_statistical_gates_pass"], "Padded upper rules must fail")
    missing = copy.deepcopy(result)
    missing["centers"].pop()
    withheld = audit(plan,missing)
    require(not withheld["moment_statistical_gates_pass"] and len(withheld["missing_denominator"])==2,
            "Removed center must withhold affected windows")
    forged = copy.deepcopy(result)
    forged["centers"][0]["windows"]["w0"]["candidates"]["B-b"]["full_raw_squared_error_delta"] = -1.1
    try:
        audit(plan,forged)
    except ValueError:
        forged_refused = True
    else:
        forged_refused = False
    require(forged_refused, "An altered tensor contraction must be refused")
    formal_plan = {**plan,"phase":"formal"}
    formal_panel = {**result,"phase":"formal"}
    try:
        audit(formal_plan,formal_panel)
    except ValueError:
        formal_refused = True
    else:
        formal_refused = False
    require(formal_refused, "Sealed formal stats must reject")
    cp = evaluate_design_trials([{"id":"skew","trial_count":1024,"pass_count":0}],
                                [{"id":"joint","trial_count":1024,"pass_count":1024}])
    require(cp["design_statistical_pass"], "Exact binomial design bounds failed")
    precision = percentile_order_statistics(262144, .05/(8*13*3))
    return {
        "shared_lower_upper_one_center_bootstrap_verified": True,
        "numerical_padding_failure_detected": True,
        "missing_window_or_center_detected": True,
        "forged_signed_contraction_refused": True,
        "formal_stream_refused": True,
        "deterministic_no_physical_stream_input": True,
        "tail_resolution":precision,
        "binomial_cell_known_answer":cp,
    }


if __name__=="__main__":
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, required=True)
    path = args.parse_args().output
    path.write_text(json.dumps(exercise(), indent=2, allow_nan=False)+"\n")
