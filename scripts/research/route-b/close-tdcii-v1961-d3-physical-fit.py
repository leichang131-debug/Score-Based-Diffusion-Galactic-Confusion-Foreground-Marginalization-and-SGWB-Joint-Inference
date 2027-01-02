#!/usr/bin/env python3
"""Bind D3 fit, frozen selection, independent retest and numerical evidence."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

WORK = Path("results/research/route-b/v1961-d3-physical-fit")
PLAN = Path("configs/research/route-b/v1961-d3-physical-fit/protocol.json")
SCRIPTS = Path("scripts/research/route-b")


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def excess_influence(rows, seeds):
    """Describe highest paired leverage without changing the decision denominator."""
    result = {}
    for seed in seeds:
        values = []
        for row in rows:
            baseline = row["models"][f"baseline_{seed}"]["metrics"]["weak"]["excess"]["point"]
            candidate = row["models"][f"candidate_{seed}"]["metrics"]["weak"]["excess"]["point"]
            values.append((row["id"], row["layer"], baseline, candidate))
        top = max(values, key=lambda item: abs(item[2]-item[3]))
        retained = [item for item in values if item[0] != top[0]]
        result[str(seed)] = {"highest_absolute_paired_change": top[0],
                             "layer": top[1], "baseline": top[2], "candidate": top[3],
                             "leave_one_out_baseline_mean": math.fsum(r[2] for r in retained)/len(retained),
                             "leave_one_out_candidate_mean": math.fsum(r[3] for r in retained)/len(retained),
                             "registered_n": len(values), "diagnostic_n": len(retained)}
    return result


def close(work):
    paths = {role:work/name for role,name in {"fit":"fit.json","selection":"selection.json",
        "lock":"selection-lock.json","retest":"independent-retest.json","audit":"independent-audit.json",
        "density":"density-regression.json","replay":"fit-replay.json"}.items()}
    record = {name:read(path) for name,path in paths.items()}
    audit,fit = record["audit"],record["fit"]
    protocol=read(PLAN)
    require(audit["protocol_sha256"]==sha(PLAN) and fit["protocol_sha256"]==sha(PLAN)
            and audit["implementation_sha256"]==sha(SCRIPTS/"audit-tdcii-v1961-d3-physical-fit.py")
            and audit["held_status"]=={"physical_reserved_streams_opened":False,
                "LC5.9_formal_paused":True,"P6.6.6_original_paused":True},"Independent audit identity changed")
    for name,expected in audit["input_receipts_sha256"].items():
        require(sha(Path(name))==expected,f"Independent audit input changed: {name}")
    require(record["density"]["passed"] and not record["density"]["covariance_derivative_certified"]
            and record["density"]["fit_sha256"]==sha(paths["fit"])
            and record["density"]["independent_retest_sha256"]==sha(paths["retest"])
            and record["density"]["implementation_sha256"]==sha(SCRIPTS/"verify-tdcii-v1961-d3-density.py"),
            "Conditional density/export regression missing")
    replay=record["replay"]
    require(replay["fit_sha256"]==sha(paths["fit"]) and not replay["selection_or_retest_read"]
            and set(replay["identical_model_and_update_evidence"])==set(fit["model_states"])
            and all(r["bitwise_equal"] for r in replay["identical_model_and_update_evidence"].values()),
            "Paired reproducibility evidence incomplete")
    checks=audit["decision"]
    science = checks["selection_passed"] and checks["independent_retest_passed"]
    require(checks["selection_passed"]==record["lock"]["candidate_selection_passed"]
            and checks["independent_retest_passed"]==record["retest"]["passed"],
            "Independent role outcomes disagree")
    role_summary={}
    elapsed={}
    for role,key in (("selection","selection"),("independent_retest","retest")):
        candidate={}
        for seed,x in audit[role]["seeds"].items():
            arm=f"candidate_{seed}"
            candidate[seed]={"gates_passed":x["passes_development_checks"],
                "complete_tensor_mean_vs_D":x["full_tensor"][arm],
                "weak_noninferiority":x["weak_noninferiority"],
                "axis_capacity_and_head_gap":x["axis_capacity_and_head_gap"],
                "probes":x["diagnostics"][arm]}
        role_summary[role]=candidate
        elapsed[role]=record[key]["wall_seconds"]
    preparation={}
    for role in protocol["role_centers"]:
        path=work/"panel"/f"{role}-preparation.json"
        receipt=read(path)
        require(receipt["role"]==role and receipt["n_centers"]==13 and receipt["n_G_P_pairs"]==208,
                "Physical panel denominator changed")
        preparation[role]={"wall_seconds":receipt["wall_seconds"],"receipt_sha256":sha(path)}
    # D4 requires directional attribution once the fixed-axis head is adequate.
    # A significant certified gap with this fixed structure is unresolved
    # amplitude fit even when the candidate improves on D.
    gaps={r:{seed:v["axis_capacity_and_head_gap"]["mean_head_gap"]
             for seed,v in data.items()} for r,data in role_summary.items()}
    gap_remaining=any(gap[0]>0 for data in gaps.values() for gap in data.values())
    d4_status=("hold_for_development_gate" if not science else
               "hold_for_material_fixed_axis_gap_and_directional_attribution" if gap_remaining else
               "hold_for_directional_attribution")
    return {
        "schema":"tdcii-v1961-d3-physical-fit-closeout-v1",
        "protocol_sha256":sha(PLAN),"implementation_sha256":sha(__file__),
        "audit_inputs":{str(path):sha(path) for path in paths.values()},
        "fit_completed":True,"training_updates":fit["paired_updates"],"center_counts":audit["denominators"],
        "fitted_model_promoted":science,"selection_passed":checks["selection_passed"],
        "independent_retest_passed":checks["independent_retest_passed"],
        "fixed_basis_tensor_gap_means":gaps,"new_physical_observations":0,
        "may_start_D4":False,"D4_disposition":d4_status,"D4_started":False,
        "scope":"Fixed 2×128 grouped density on the two-day equal-arm 4,740 real-coordinate development chart.",
        "role_summary":role_summary,
        "posthoc_weak_excess_influence": {
            role:excess_influence(record[key]["centers"],protocol["model"]["seeds"])
            for role,key in (("selection","selection"),("independent_retest","retest"))
        },
        "wall_seconds_by_panel_and_role":{"preparation":preparation,"role_evaluation":elapsed,
            "training_arms_sum":math.fsum(a["wall_seconds"] for a in fit["records"].values())},
        "archive_regression_passed":audit["historical_fixed_y_regression"]["passed"],
        "formal_score_acceptance_opened":False,"historical_source_sha256_claimed":False,"held":protocol["held"],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    output=parser.parse_args().out
    result=close(WORK)
    with output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("Selection:",result["selection_passed"],"Independent retest:",result["independent_retest_passed"],
          "D4:",result["D4_disposition"])


if __name__=="__main__":
    main()
