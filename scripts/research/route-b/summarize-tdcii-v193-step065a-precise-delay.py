#!/usr/bin/env python3
"""Summarize all frozen source, plane and development-control receipts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


FROZEN=Path("configs/research/route-b/v193-step065a/high-precision-delay-repair.json")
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
    renderer_hash=digest(SCRIPTS/"rebuild-tdcii-v193-step065a-precise-delay.py")
    require(all(r["runner_sha256"]==renderer_hash for r in reports),"Different partition producer")
    node_receipt=read(args.evidence/"delay-nodes.json")
    declared_nodes=node_receipt["delay_node_verification"]
    policy=plan["implementation"]["delay_nodes"]
    require(node_receipt["runner_sha256"]==renderer_hash and node_receipt["protocol_sha256"]==plan_hash
            and declared_nodes["nodes"]==policy["term_epoch_path_nodes"]
            and declared_nodes["scalar_delay_values"]==policy["scalar_delay_values"]
            and len(declared_nodes["days"])==2
            and sum(x["scalar_values_checked"] for x in declared_nodes["days"])==policy["scalar_delay_values"],
            "Nonconforming independent delay denominator")
    for path,report in zip(args.partition,reports,strict=True):
        registration=path.with_name(path.name.replace("partition-result.json", "partition-registration.json"))
        require(report["registration_sha256"]==digest(registration),"Different partition registration")
        receipt=read(registration)
        require(receipt["delay_node_verification"]==declared_nodes and
                receipt["delay_node_sha256"]==report["delay_node_sha256"]==declared_nodes["packed_delay_sha256"],
                "Different preflight or production node geometry")
    for day in declared_nodes["days"]:
        require(day["split_error_outward_s"]<=policy["node_packing_limit_s"]
                and max(day["produced_vs_independent_100_s"],day["independent_70_vs_100_s"])
                <=policy["basis_crosscheck_limit_s"], "Delay packing or basis check exceeded its original limit")
    all_batches=[row for r in reports for row in r["rows"]]
    names=[x["file"] for x in all_batches]
    require(len(names)==len(set(names))==114 and set(names)==set(plan["frozen_replacement_files"]),
            "Incomplete 114-batch denominator")
    require(sum(r["source_count"] for r in all_batches)==57251,"Incomplete replacement source denominator")
    controls=[x for row in all_batches for x in row["scalar_reference_controls"]]
    require(len(controls)==plan["validation"]["all_source_control_count"],"Independent scalar control denominator changed")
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
    require(dense["delay_protocol_sha256"]==plan_hash
            and (dense["A_manifest_sha256"],dense["B_manifest_sha256"])==bank_digests,
            "Dense replay used different source banks")
    for side,bank_hash in zip("ab",bank_digests,strict=True):
        receipt=read(files/f"custody-{side}.json")
        require(receipt["protocol_sha256"]==plan_hash and receipt["bank_manifest_sha256"]==bank_hash
                and receipt["verified_files"]==728 and receipt["verified_exact_original_batches"]==606
                and receipt["verified_exact_original_planes"]==[3,4,6]
                and not receipt["original_sha256_gate_passed"] and not receipt["new_observation_draws"],
                "Independent original asset check is incomplete")
    canary_runner=digest(SCRIPTS/"run-tdcii-v193-step065a-precise-delay-canary.py")
    bound_runner=digest(SCRIPTS/"replay-tdcii-v193-step065a-precise-delay-endpoint-bounds.py")
    local_runner=digest(SCRIPTS/"replay-tdcii-v193-step065a-precise-delay-local-bounds.py")
    local_registration=read(files/"local-bound-registration.json")
    require(local_registration["preregistered_local_checks_hashes"]=={
        "runner_sha256":local_runner, "protocol_sha256":plan_hash,
        "A_source_manifest_sha256":bank_digests[0], "B_source_manifest_sha256":bank_digests[1]},
        "Changed independent local bound implementation or inputs")
    require(local_registration["known_answer_sha256"]==digest(files/"local-bound-known-answer.json"),
            "Changed pre-run exact rational checks")
    known=read(files/"local-bound-known-answer.json")
    require(known["passed"] and known["independent_action_checks"]==4 and known["endpoint_bound_checks"]==16,
            "Exact rational known answers incomplete")
    canaries={}
    conditional={}
    local={}

    for name in plan["centers"]:
        r=read(files/f"canary-{name}.json")
        require(r["center"]==name and r["source_count"]==218547 and not r["same_A_and_B_input_diagnostic_only"]
                and not r["new_observation_draws"] and not r["original_sha256_gate_passed"]
                and not r["held_out_physical_confirmation_opened"]
                and r["delay_protocol_sha256"]==plan_hash
                and r["delay_wrapper_sha256"]==canary_runner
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
        envelope=read(files/f"delay-endpoint-{name}.json")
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
        sharper=read(files/f"local-bounds-{name}.json")
        require(sharper["center"]==name and sharper["batches"]==720 and sharper["sources"]==218547
                and sharper["four_phase_atoms_per_source"]==4 and sharper["protocol_sha256"]==plan_hash
                and sharper["runner_sha256"]==local_runner
                and (sharper["A_manifest_sha256"],sharper["B_manifest_sha256"])==bank_digests
                and not sharper["held_out_physical_confirmation_opened"]
                and not sharper["end_to_end_upper_bound_certified"]
                and sharper["known_answer"]==known,"Wrong or incomplete local bound")
        slices=[x for row in sharper["conditional_propagated_endpoints"].values() for x in row.values()]
        require(len(slices)==24 and all(x["q_lower_positive_scale"]>0 for x in slices),
                "Local endpoint denominator changed")
        local[name]={
            "max_relative_source_upper":max(x["source_leg_over_positive_scale"] for x in slices),
            "max_relative_white_upper":max(x["white_chart_leg_over_positive_scale"] for x in slices),
            "source_allocations_proved":sum(x["source_budget_met_conditionally"] for x in slices),
            "white_allocations_proved":sum(x["white_chart_budget_met_conditionally"] for x in slices),
            "max_chart_increment_componentwise_absolute_upper":sharper["whitening_diagnostic"]["max_chart_increment_componentwise_absolute_upper"],
        }
    source_pass=not any(r["failed_batches"] for r in by_band.values())
    band_pass=all(set(v)==set(range(7)) for v in covariance_sides.values())
    point_pass=all(r["point_gate_passed"] for r in canaries.values())
    former=read(Path("results/research/route-b/v193-step065a-stable-response/decision.json"))
    result={
        "schema":"tdcii-v193-step065a-precise-delay-repair-decision-v1",
        "protocol_sha256":plan_hash,
        "original_sha256_gate_passed":False,
        "reconstructed_batches":len(all_batches),"reconstructed_sources":57251,
        "delay_node_scalar_values_checked":declared_nodes["scalar_delay_values"],
        "packed_delay_absolute_upper_s":max(day["split_error_outward_s"] for day in declared_nodes["days"]),
        "maximum_A_vs_B_delay_s":max(day["A_vs_B_s"] for day in declared_nodes["days"]),
        "fixed_scalar_reference_controls":len(controls),
        "max_stable_vs_scalar_mp_relative":max(x["compiled_vs_scalar_mp100_relative"] for x in controls),
        "precise_delay_A_vs_B_max_source_relative":max(x["max_geometry_difference_joint_relative"] for x in all_batches),
        "precise_delay_A_vs_B_failures_by_band":by_band,
        "covariance_band_passes":covariance_sides,
        "between_path_covariance_bands_passed":sum(x["comparison_passed"] for x in weak["all_7_path_covariance_comparison"]["bands"]),
        "between_path_weak_necessary_passed":sum(x["frozen_coordinates"]-x["stable_pair_necessary_failures"] for x in weak["weak_coordinates"]),
        "previous_weak_coordinates_exactly_replayed":222,
        "weak_remaining_failures":{str(x["band_index"]):[
                x["stable_A_history_failure_count"],x["stable_B_history_failure_count"]]
                for x in weak["weak_coordinates"]},
        "dense_historical_anchor_passed":dense["passed_count"],
        "dense_historical_anchor_total":dense["total_window_checks"],
        "dense_historical_anchor_max_abs_nat":dense["maximum_density_error_nat"],
        "canaries":canaries,"conditional_endpoint_bounds":conditional,
        "local_conditional_endpoint_bounds":local,
        "formal_52_started":False,"formal_52_completed":0,
        "admission_subgates":{"all_114_source_batches":source_pass,"all_seven_covariance_bands":band_pass,
                              "all_four_control_point_tests":point_pass,
                              "absolute_end_to_end_error_bound":False},
        "prior_stable_replay":{"source_batches_failed":sum(b["failed_batches"] for b in former["stable_A_vs_B_failures_by_band"].values()),
                               "worst_A_B_source_relative":former["stable_A_vs_B_max_source_relative"]},
        "end_to_end_forward_bound_certified":False,"eligible_to_start_52":False,
        "axis_weight_or_rank_repair_admitted":False,
        "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
        "legacy_sampling":plan["legacy_sampling"],"sealed_streams":plan["sealed_streams"]}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
