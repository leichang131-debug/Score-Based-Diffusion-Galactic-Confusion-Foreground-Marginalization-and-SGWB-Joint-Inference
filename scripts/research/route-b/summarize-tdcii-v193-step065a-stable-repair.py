#!/usr/bin/env python3
"""Summarize all frozen source, plane and development-control receipts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


FROZEN=Path("configs/research/route-b/v193-step065a/stable-response-repair.json")
SCRIPTS=Path("scripts/research/route-b")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partition",type=Path,required=True,nargs="+")
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    plan=read(FROZEN)
    plan_hash=digest(FROZEN)
    for file,pin in plan["pinned_files"].items():
        require(digest(Path(file))==pin,"Frozen input changed: "+file)
    reports=[read(path) for path in args.partition]
    require(all(r["protocol_sha256"]==plan_hash and not r["original_sha256_gate_passed"]
                and not r["new_observation_draws"] for r in reports), "Invalid source receipt")
    renderer_hash=digest(SCRIPTS/"rebuild-tdcii-v193-step065a-stable-response.py")
    require(all(r["runner_sha256"]==renderer_hash for r in reports),"Different partition producer")
    for path,report in zip(args.partition,reports,strict=True):
        registration=path.with_name(path.name.replace("partition-result.json", "partition-registration.json"))
        require(report["registration_sha256"]==digest(registration),"Different partition registration")
    all_batches=[row for r in reports for row in r["rows"]]
    names=[x["file"] for x in all_batches]
    require(len(names)==len(set(names))==114 and set(names)==set(plan["frozen_replacement_files"]),
            "Incomplete 114-batch denominator")
    require(sum(r["source_count"] for r in all_batches)==57251,"Incomplete replacement source denominator")
    controls=[x for row in all_batches for x in row["scalar_reference_controls"]]
    require(len(controls)==988,"Independent scalar control denominator changed")
    by_band={}
    for band in sorted({x["band_index"] for x in all_batches}):
        rows=[x for x in all_batches if x["band_index"]==band]
        failures=[x for x in rows if x["geometry_source_failures"]]
        by_band[str(band)]={"batches":len(rows),
                            "failed_batches":len(failures),
                            "failed_sources":sum(x["geometry_source_failures"] for x in failures),
                            "max_source_relative":max(x["max_geometry_difference_joint_relative"] for x in rows)}
    files=args.evidence
    covariance_sides={}
    for label in "ab":
        r=read(files/f"covariance-{label}.json")
        require(r["verified_source_count"]==218547 and r["verified_coefficient_count"]==720
                and r["stable_response_protocol_sha256"]==plan_hash
                and {x["band_index"] for x in r["bands"]}==set(range(7)),
                "Incomplete seven-band replay")
        covariance_sides[label]=[x["band_index"] for x in r["bands"] if x["passed"]]
    dense=read(files/"dense-anchors.json")
    require(dense["fixed_observations"]==66 and dense["total_window_checks"]==168,
            "Historical dense anchor denominator changed")
    weak=read(files/"weak-and-band-pair.json")
    require(weak["stable_response_protocol_sha256"]==plan_hash
            and weak["replayed_weak_positive_coordinates"]==222,"Weak coordinate denominator changed")
    bank_digests=(weak["stable_a_bank_sha256"],weak["stable_b_bank_sha256"])
    require(weak["left_covariance_receipt_sha256"]==digest(files/"covariance-a.json")
            and weak["right_covariance_receipt_sha256"]==digest(files/"covariance-b.json"),
            "Weak-coordinate replay used different bands")
    canary_runner=digest(SCRIPTS/"run-tdcii-v193-step065a-stable-canary.py")
    bound_runner=digest(SCRIPTS/"replay-tdcii-v193-step065a-stable-endpoint-bounds.py")
    canaries={}
    conditional={}

    for name in plan["centers"]:
        r=read(files/f"canary-{name}.json")
        require(r["center"]==name and r["source_count"]==218547 and not r["same_A_and_B_input_diagnostic_only"]
                and not r["new_observation_draws"] and not r["original_sha256_gate_passed"]
                and not r["held_out_physical_confirmation_opened"]
                and r["stable_response_protocol_sha256"]==plan_hash
                and r["stable_wrapper_sha256"]==canary_runner
                and (r["A_manifest_sha256"],r["B_manifest_sha256"])==bank_digests,
                "Nonconforming all-source control")
        coords=r["observed_all_coordinate_discrepancy"]
        require(coords["diagonal"]["entries"]==4740 and coords["strict_mixed"]["entries"]==11231430,
                "Original coordinate count changed")
        scopes=[v for row in r["candidate_endpoints"].values() for v in row.values()]
        require(len(scopes)==24,"Model denominator changed")
        q_c=[metric["relative"] for x in scopes for label,metric in x["point_metrics"].items()
             if label in ("A_vs_B_q","A_vs_B_c") and metric["relative"] is not None]
        canaries[name]={
            "point_gate_passed":r["point_gate_passed"],
            "maximum_diagonal_relative":coords["diagonal"]["maximum_relative_with_nonzero_reference"],
            "maximum_mixed_relative":coords["strict_mixed"]["maximum_relative_with_nonzero_reference"],
            "maximum_endpoint_q_or_c_relative_discrepancy":max(q_c),
            "maximum_endpoint_absolute_component_difference_over_positive_scale":max(
                (abs(x["q"]-x["independent_q"])+2*abs(x["c"]-x["independent_c"]))
                / (x["q"]+2*abs(x["c"])) for x in scopes),
            "fixed_likelihood_gate_passed":r["gaussian_history"]["fixed_likelihood_gate_passed"],
            "H_relative_to_previous":[r["historical_fourth_anchors"][side+"_vs_original_total_atom_mass"]["relative"]
                                      for side in ("A","B")],
            "historical_interval_compatible":sum(x["old_interval_compatible"] for x in scopes),
            "historical_interval_total":len(scopes),
            "end_to_end_bound_certified":False}
        envelope=read(files/f"stable-endpoint-{name}.json")
        require(envelope["protocol_sha256"]==plan_hash and envelope["center"]==name
                and envelope["sources"]==218547 and envelope["batches"]==720
                and envelope["four_phase_atoms_per_source"]==4
                and envelope["runner_sha256"]==bound_runner
                and (envelope["A_manifest_sha256"],envelope["B_manifest_sha256"])==bank_digests
                and not envelope["end_to_end_upper_bound_certified"]
                and not envelope["held_out_physical_confirmation_opened"],
                "Incomplete stable conditional propagation")
        bounds=[x for endpoints in envelope["conditional_propagated_endpoints"].values() for x in endpoints.values()]
        require(len(bounds)==24,"Wrong conditional propagation denominator")
        conditional[name]={
            "max_relative_source_upper":max(x["source_leg_over_positive_scale"] for x in bounds),
            "max_relative_white_upper":max(x["white_chart_leg_over_positive_scale"] for x in bounds),
            "source_allocations_proved":sum(x["source_budget_met_conditionally"] for x in bounds),
            "white_allocations_proved":sum(x["white_chart_budget_met_conditionally"] for x in bounds),
            "selected_coordinates":{k:{"entry":x["entry"],
                            "conditional_min_common_relative":x["conditional_certified_min_common_relative_enclosure"],
                            "disproves_common_1e10":x["conditional_difference_disproves_common_1e10"]}
            for k,x in envelope["selected_coordinates"].items()}
        }
    result={
        "schema":"tdcii-v193-step065a-stable-response-repair-decision-v1",
        "protocol_sha256":plan_hash,
        "original_sha256_gate_passed":False,
        "reconstructed_batches":len(all_batches),"reconstructed_sources":57251,
        "fixed_scalar_reference_controls":len(controls),
        "max_stable_vs_scalar_mp_relative":max(x["compiled_vs_scalar_mp100_relative"] for x in controls),
        "stable_A_vs_B_max_source_relative":max(x["max_geometry_difference_joint_relative"] for x in all_batches),
        "stable_A_vs_B_failures_by_band":by_band,
        "covariance_band_passes":covariance_sides,
        "previous_weak_coordinates_exactly_replayed":222,
        "weak_remaining_failures":{str(x["band_index"]):[
                x["stable_A_history_failure_count"],x["stable_B_history_failure_count"]]
                for x in weak["weak_coordinates"]},
        "dense_historical_anchor_passed":dense["passed_count"],
        "dense_historical_anchor_total":dense["total_window_checks"],
        "dense_historical_anchor_max_abs_nat":dense["maximum_density_error_nat"],
        "canaries":canaries,"conditional_endpoint_bounds":conditional,
        "formal_52_started":False,"formal_52_completed":0,
        "end_to_end_forward_bound_certified":False,"eligible_to_start_52":False,
        "axis_weight_or_rank_repair_admitted":False,
        "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
        "legacy_sampling":plan["legacy_sampling"],"sealed_streams":plan["sealed_streams"]}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
