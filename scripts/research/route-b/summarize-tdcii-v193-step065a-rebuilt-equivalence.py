#!/usr/bin/env python3
"""Summarize frozen rebuilt-source checks without issuing a production receipt."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path


FREEZE=Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def summarize(root,out):
    plan=read(FREEZE)
    coefficient=read(root/"independent-coefficients.json")
    band=read(root/"covariance-bands-pair-diagnostics.json")
    dense=read(root/"dense-anchors.json")
    require(dense["fixed_observations"]==66 and dense["total_window_checks"]==168,
            "Dense anchors are incomplete")
    require(coefficient["comparison_count"]==plan["freeze_inputs"]["reconstructed_batches"]
            and len(coefficient["rows"])==114 and len(band["bands"])==7,
            "Incomplete source audit")
    paths={}
    for key in ("a","b"):
        side=read(root/f"covariance-bands-{key}.json")
        require(side["verified_source_count"]==218547 and side["verified_coefficient_count"]==720,
                "Source walk incomplete")
        paths[key]=[row["band_index"] for row in side["bands"] if row["passed"]]
    tests={}
    for name in plan["canaries"]:
        item=read(root/f"canary-{name}.json")
        require(item["center"]==name and item["source_count"]==218547
                and not item["same_A_and_B_input_diagnostic_only"], "Nonregistered comparison")
        c=item["observed_all_coordinate_discrepancy"]
        require(c["diagonal"]["entries"]==4740 and c["strict_mixed"]["entries"]==11231430,
                "Coordinate denominator changed")
        tests[name]={
            "independent_all_coordinate_replay_complete":True,
            "diagnostic_point_gate_passed":item["point_gate_passed"],
            "formal_canary_passed":item["formal_canary_passed"],
            "certified_forward_budget_status":item["certified_forward_budget_status"],
            "maximum_diagonal_pointwise_relative":c["diagonal"]["maximum_relative_with_nonzero_reference"],
            "maximum_strict_mixed_pointwise_relative":c["strict_mixed"]["maximum_relative_with_nonzero_reference"],
        }
    report={
        "schema":"tdcii-v193-step065a-rebuilt-equivalence-decision-v1",
        "protocol_sha256":digest(FREEZE),
        "original_sha256_gate_passed":False,
        "original_formal_receipts_completed":0,
        "rebuilt_raw_coefficients_passed":coefficient["raw_gate_passed"],
        "reconstructed_batches_compared":coefficient["comparison_count"],
        "reconstructed_sources_compared":coefficient["reconstructed_source_count"],
        "failed_coefficient_batches":coefficient["failed_batch_count"],
        "failed_coefficient_batches_by_band":dict(Counter(str(x["band_index"]) for x in coefficient["rows"]
                                                         if not x["raw_gate_passed"])),
        "max_raw_joint_per_source_relative":coefficient["max_joint_per_source"],
        "band_passes":paths,
        "interbank_covariance_gate_passed":band["all_seven_rebuilt_band_pairs_pass"],
        "historical_dense_anchor_checks":{k:dense[k] for k in ("passed_count","total_window_checks",
                                                             "maximum_density_error_nat",
                                                             "maximum_quadratic_relative_error")},
        "diagnostic_canaries":tests,
        "bound_certified":False,
        "eligible_to_start_formal_52":False,
        "formal_52_started":False,
        "eligible_axis_weight_or_rank_repair":False,
        "eligible_for_06_5b":False,
        "new_observation_draws":0,
        "sealed_streams":plan["sealed_streams"],
        "legacy_sampling":plan["legacy_sampling"],
    }
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    summarize(args.root,args.out)
