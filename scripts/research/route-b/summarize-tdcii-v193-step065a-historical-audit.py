#!/usr/bin/env python3
"""Combine the four replay and compensated-coordinate audit receipts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

PROTOCOL = Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
SCRIPTS = Path("scripts/research/route-b")
PRIOR = Path("results/research/route-b/v193-step065a-precise-delay")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(evidence):
    plan = read(PROTOCOL)
    freeze = sha(PROTOCOL)
    require(all(sha(Path(path)) == pin for path, pin in plan["pinned_files"].items()),
            "Frozen historical assets changed")
    paths = {side.upper(): pin for side, pin in plan["frozen_bank_manifests"].items()}
    wrapper = sha(SCRIPTS/"run-tdcii-v193-step065a-historical-canary.py")
    compensated = sha(SCRIPTS/"replay-tdcii-v193-step065a-historical-coordinates.py")
    registered = read(evidence/"compensated-coordinate-registration.json")["inputs_and_implementation_sha256"]
    require(compensated == registered["replay-tdcii-v193-step065a-historical-coordinates.py"]
            and sha(SCRIPTS/"tdcii_step065a_compensated_dot.c")
                == registered["tdcii_step065a_compensated_dot.c"],
            "Compensated implementation changed")
    canaries = {}
    for name in plan["centers"]:
        replay = read(evidence/f"canary-{name}.json")
        selected = read(evidence/f"compensated-{name}.json")
        require(replay["center"] == selected["center"] == name
                and replay["history_protocol_sha256"] == selected["protocol_sha256"] == freeze
                and replay["history_wrapper_sha256"] == wrapper
                and selected["implementation_sha256"] == compensated
                and selected["dot_library_sha256"] == registered["tdcii_step065a_compensated_dot.dylib"]
                and selected["stable_source_banks"] == paths
                and all(replay[f"{side}_manifest_sha256"] == pin for side, pin in paths.items())
                and replay["source_count"] == 218547 and selected["new_observation_draws"] == 0
                and replay["new_observation_draws"] == 0
                and not replay["held_out_physical_confirmation_opened"]
                and not replay["original_sha256_gate_passed"] and not selected["original_sha256_gate_passed"],
                "Incorrect center, scope or implementation")
        prior = PRIOR/f"canary-{name}.json"
        require(replay["prior_precise_delay_receipt_sha256"] == sha(prior)
                == selected["prior_maximum_coordinate_registration_sha256"], "Changed witness")
        coordinates = replay["observed_all_coordinate_discrepancy"]
        historical_receipt = read(prior)
        expected = historical_receipt["observed_all_coordinate_discrepancy"]
        require(coordinates["diagonal"]["entries"] == 4740
                and coordinates["strict_mixed"]["entries"] == 11231430, "Coordinate matrix scope changed")
        require(all(selected["coordinates"][side]["source_count"] == 218547
                    and selected["coordinates"][side]["batch_count"] == 720
                    and all(item["entry"] == expected[k]["worst_coordinate"]
                            for k, item in selected["coordinates"][side]["coordinates"].items())
                    for side in paths), "Compensated source or weak coordinate scope changed")
        endpoints=[n for families in replay["candidate_endpoints"].values() for n in families.values()]
        require(len(endpoints) == 24, "Endpoint denominator changed")
        canaries[name] = {
            "point_gate_passed": replay["point_gate_passed"],
            "fixed_D_likelihood_passed": replay["gaussian_history"]["fixed_likelihood_gate_passed"],
            "max_diagonal_point_relative": coordinates["diagonal"]["maximum_relative_with_nonzero_reference"],
            "max_mixed_point_relative": coordinates["strict_mixed"]["maximum_relative_with_nonzero_reference"],
            "historical_endpoint_intervals_compatible": sum(x["old_interval_compatible"] for x in endpoints),
            "matches_prior_serialized_numeric_receipt": {
                key: replay[key] == historical_receipt[key]
                for key in replay["agrees_with_prior_control_replay"]
            },
            "conditional_coordinate_bounds": selected["conditional_pair_results"],
        }
    provenance_configs=("gram-registration.json", "chol-registration.json")
    gram_reg, chol_reg=(read(evidence/name) for name in provenance_configs)
    require(all(x["protocol_sha256"]==freeze and x["allocation"]==2e-11 and x["total_gate"]==1e-10
                for x in (gram_reg,chol_reg)), "Changed Cholesky construction registration")
    for file,expected in (("audit-tdcii-v193-step065a-covariance-rounding.py", gram_reg["runner_sha256"]),
                          ("audit-tdcii-v193-step065a-cholesky-rounding.py", chol_reg["runner_sha256"]),
                          ("tdcii_cov_eft.c", gram_reg["native_sha256"])):
        require(sha(SCRIPTS/file)==expected, "Construction implementation changed")
    require(chol_reg["gram_registration_sha256"]==sha(evidence/"gram-registration.json")
            and chol_reg["known_answer_sha256"]==sha(evidence/"chol-known-answer-verified.json")
            and gram_reg["known_answer_sha256"]==sha(evidence/"gram-known-answer.json"),
            "Construction known-answer changed")
    covariances={}
    for side,pin in paths.items():
        file=evidence/f"covariance-rounding-{side.lower()}.json"
        a=read(file)
        require(a["bank_manifest_sha256"]==pin and a["protocol_sha256"]==freeze
                and a["runner_sha256"]==gram_reg["runner_sha256"] and a["registration_sha256"]==sha(evidence/"gram-registration.json")
                and chol_reg["gram_receipt_sha256"][side]==sha(file)
                and a["sources"]==218547 and a["batches"]==720
                and {x["band"] for x in a["bands"]}==set(range(7)), "Incomplete conditional Gram checks")
        covariances[side]={"max_relative_diagonal_error":max(
            b["compensated_vs_stored_maximum_positive_diagonal_relative"] for b in a["bands"])}
    construction={}
    for name in plan["centers"]:
        a=read(evidence/f"chol-{name}.json")
        require(a["center"]==name and a["registration_sha256"]==sha(evidence/"chol-registration.json")
                and a["protocol_sha256"]==freeze and a["runner_sha256"]==chol_reg["runner_sha256"]
                and a["matrix_dimension"]==4740 and a["original_whitening_relative_allocation"]==2e-11
                and a["original_total_relative_gate"]==1e-10 and not a["complete_forward_budget_certified"]
                and not a["held_out_physical_confirmation_opened"],"Incorrect conditional Cholesky audit")
        construction[name]={}
        for side,pin in paths.items():
            bank=a["banks"][side]
            require(bank["bank_manifest_sha256"]==pin
                    and bank["compensated_Gram_evidence_sha256"]==chol_reg["gram_receipt_sha256"][side]
                    and bank["independent_all_source_H"]["four_phase_rays_per_source"]==4
                    and bank["independent_all_source_H"]["source_actions"]==218547,
                    "Incorrect construction or source action provenance")
            identifier="full_compensated_foreground_plus_represented_stationary"
            residual=bank["covariance_and_factor_rounding"][identifier]
            endpoints=[x for row in bank["all_source_endpoint_whitening_upper"][identifier].values()
                       for x in row.values()]
            require(len(endpoints)==24 and all(
                x["within_original_whitening_allocation"]==(x["whitening_relative_upper_over_positive_q"]<=2e-11)
                for x in endpoints),"Invalid endpoint denominator or allocation")
            construction[name][side]={
                "residual_before_inverse_frob_upper":residual["scaled_residual_frobenius_upper"],
                "inverse_scaled_residual_frob_upper":residual["inverse_scaled_frobenius_upper"],
                "observed_inverse_scaled_residual_frob":residual["signed_inverse_scaled_observed_frobenius"],
                "inverse_scaled_residual_multiplication_frob_upper":residual["inverse_scaled_multiply_enclosure_frobenius"],
                "conditional_endpoint_whitening_passed":sum(x["within_original_whitening_allocation"] for x in endpoints),
                "conditional_endpoint_whitening_total":len(endpoints),
                "max_conditional_endpoint_whitening_upper":max(x["whitening_relative_upper_over_positive_q"] for x in endpoints),
                "min_conditional_endpoint_whitening_upper":min(x["whitening_relative_upper_over_positive_q"] for x in endpoints),
            }
    weak=read(evidence/"historical-weak-summary.json")
    space=read(evidence/"historical-spatial-attribution.json")
    legacy=read(evidence/"historical-canonical-replay.json")
    require(all(x["protocol_sha256"]==freeze and not x["original_sha256_gate_passed"]
                for x in (weak,space,legacy)), "Historical witness provenance changed")
    require([b["coordinate_count"] for b in weak["bands"]]==[112,108,2] and space["panel_size"]==8,
            "Historical diagnostic denominator changed")
    rejected=read(evidence/"legacy-payload-persistence-rejection.json")
    require(rejected["prior_legacy_replay_sha256"]==sha(evidence/"historical-canonical-replay.json")
            and rejected["independent_persisted_sha_matches"]==0, "Wrong payload persistence result")
    return {
        "schema": "tdcii-v193-step065a-historical-controls-decision-v1",
        "protocol_sha256": freeze,
        "formal_52_started": False,
        "formal_52_completed": 0,
        "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False,
        "original_sha256_gate_passed": False,
        "sealed_streams": plan["sealed_streams"],
        "legacy_sampling": plan["legacy_sampling"],
        "control_centers": canaries,
        "historical_weak_coordinate_failures":{
            str(x["band_index"]):[x["failure_counts"][method]["archive_forward"] for method in ("precise_A","precise_B")]
            for x in weak["bands"]},
        "canonical_legacy_weak_coordinate_checks":sum(b["coordinate_count"] for b in legacy["bands"]),
        "canonical_legacy_weak_coordinate_passes":sum(b["coordinate_count"]-b["legacy_replay_weak_failures"] for b in legacy["bands"]),
        "historical_replay_sha_match_candidates":sum(b["replayed_missing_hash_matches"] for b in legacy["bands"]),
        "independently_persisted_original_payloads":rejected["independent_persisted_sha_matches"],
        "construction_conditionally_enclosed":construction,
        "covariance_rounding":covariances,
        "complete_forward_budget_certified":False,
        "all_four_control_centers_passed": all(x["point_gate_passed"] for x in canaries.values()),
        "four_control_centers_whitened_coordinate_arithmetic_scope": "Second conditional check treats numerical factor and sources as exact inputs.",
        "eligible_to_start_52": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with args.out.open("x") as out:
        json.dump(summarize(args.evidence), out, indent=2, allow_nan=False)
        out.write("\n")
