"""Recompute and verify the v1.9.3 item 06.0 engineering handoff."""
import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import median


CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
PLAN = Path("docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.tex")
MANIFEST = RESULTS / "v193-step060-handoff/manifest.json"
A800 = RESULTS / "v193-step0608/a800"
PAUSED = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
BASE_COMMIT = "d7ef4c5896fb62bc9f914f8701c14102a7ece52c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_archive(directory):
    seen = set()
    for row in (directory / "SHA256SUMS").read_text().splitlines():
        expected, relative = row.split("  ", 1)
        reference = Path(relative)
        require(not reference.is_absolute() and ".." not in reference.parts and relative not in seen,
                f"Unsafe or duplicate file in {directory}/SHA256SUMS: {relative}")
        require(digest(directory / reference) == expected, f"Checksum mismatch: {directory / reference}")
        seen.add(relative)
    require(bool(seen), f"Archive is empty: {directory}")
    return len(seen)


def registered_steps():
    entries, receipts = [], []
    for index in range(1, 9):
        name = f"v193-step060{index}"
        directory = RESULTS / name
        protocol = CONFIG / name / "protocol.json"
        decision = directory / ("decision.json" if index < 8 else "a800/merged-decision.json")
        data = load(decision)
        settings = load(protocol)
        gate = f"eligible_for_06_0_{index + 1}" if index < 8 else "eligible_for_06_1_short_window_engineering_only"
        pause_key = "preexisting_sampler_pause_flags" if index == 2 else "legacy_sampling"
        require(data[gate] is True and data[pause_key] == PAUSED,
                f"{name} did not authorize the handoff or changed the pause flags")
        require(data["protocol_sha256"] == digest(protocol), f"{name} protocol receipt mismatch")
        if 3 <= index <= 8:
            require(settings["parent_decision"] == entries[-1]["decision"]["path"],
                    f"{name} no longer references the previous decision")
        entries.append({
            "step": f"06.0.{index}",
            "protocol": {"path": str(protocol), "sha256": data["protocol_sha256"]},
            "decision": {"path": str(decision), "sha256": digest(decision)},
            "archive": {"path": str(directory / "SHA256SUMS"),
                        "sha256": digest(directory / "SHA256SUMS"),
                        "checked_entries": verify_archive(directory)},
            "verified_handoff_gate": gate,
            "parent_commit": settings.get("parent_commit"),
        })
        receipts.append(data)
    return entries, receipts


def verify_engineering_targets(receipts):
    direct, sources, operator, window, solver, sharing, sampler, timing = receipts
    require(direct["observation_dimension"] == 60 and all(direct["gates"].values()),
            "The same-observation direct baseline did not pass")
    require(sources["passed"] and sources["canonical_sources"] == 218547
            and sources["phase_epoch_tcb_s"] == 0 and sources["projection_dimension"] == 60
            and sources["observation_dimension"] == 4740, "Two-day coherent source scope changed")
    require(operator["passed"] and operator["equal_arm_dense"]["dimension"] == 4740
            and not operator["ninety_day_or_full_unequal_arm_qualified"], "Covariance operator scope changed")
    require(window["passed"] and window["fixed_window_design_accepted"] and window["no_truncation"]
            and not window["compression_production_solver_accepted"], "Fixed window scope changed")
    require(solver["passed"] and solver["exact_solver_handoff"]
            and not solver["fixed_rank_targets_admitted"] and not solver["fast_frozen_projection_qualified"],
            "Only the tested untruncated factor is eligible")
    require(sharing["independent_archive_replay_passed"]
            and not sharing["full_4740D_learned_model_accepted"] and not sharing["fast_approximate_target_accepted"],
            "Full-band B or an approximate target is unqualified")
    require(sampler["fixed_target_kernel_independently_verified"] and sampler["proxy_support_passed"]
            and sampler["sampler_selected"] == "delayed_acceptance"
            and sum(row["passed_endpoints"] for row in sampler["physical_equivalence_and_efficiency"].values()) == 76,
            "The qualifying 60D B1 delayed-acceptance result changed")
    require(timing["on_host_canonical_decision_reproduced"] and timing["a800_auth_and_resource_receipt"]
            and timing["cpu_stationary_operator_tiers_passed"] == timing["cpu_stationary_operator_tiers_expected"] == 7
            and not timing["full_band_b_accepted"] and not timing["production_90_day_accepted"]
            and not timing["held_out_physical_confirmation_opened"], "A800 timing custody or scope changed")
    counts = timing["independent_counts"]
    require(counts["projected_calls_passed"] == counts["chains_cases_passed"] == counts["chains_cases_measured"] == 6
            and counts["concurrency_lanes_raw_verified"] == 12
            and counts["exact_continuous_restart_comparisons"] == timing["exact_restarts_expected"] == 30,
            "The six projected targets and their resource or recovery evidence are incomplete")


def full_band_reference(timing, sources):
    directory = A800 / "physical/D4740-frozen-window"
    report = load(directory / "physical-calls.json")
    frozen = timing["D4740_frozen_window_separate_result"]
    require(report["complete_timing_panel"] and report["server_qualified"] and report["real_dimension"] == 4740
            and report["binding"]["source_count"] == sources["canonical_sources"]
            and report["binding"]["source_ids_sha256"] == sources["support"]["source_subset_hash"],
            "Full-band report does not cover the frozen two-day source population")
    require(report["numerical_witness"]["passed"] and frozen["numeric_witness_passed"]
            and report["resource_caps_passed"] and not report["call_budget_passed"]
            and not frozen["remote_budget_passed"], "Preserve the independent numerical pass and time-budget failure")
    protocol = load(CONFIG / "v193-step0608/protocol.json")
    budget = protocol["budgets"]["D_median_seconds_max"]
    strata = protocol["physical"]["strata"]
    with (directory / "physical-calls.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fresh = [row for row in rows if row["phase"] == "unique_full_evaluation"]
    expected = protocol["physical"]["unique_calls_per_stratum"]
    require(len(rows) == frozen["full_d4740_raw_panel"]["rows_verified"] == 376
            and len(fresh) == len({row["theta_sha256"] for row in fresh}) == frozen["verified_unique_points"] == 300
            and digest(directory / "physical-calls.csv") == report["raw_csv_sha256"], "Incomplete or changed D4740 panel")
    medians = {}
    for stratum in strata:
        values = [float(row["seconds"]) for row in fresh if row["stratum"] == stratum]
        require(len(values) == expected and all(math.isfinite(value) and value > budget for value in values),
                f"The frozen D4740 time-budget result changed for {stratum}")
        medians[stratum] = median(values)
    require(medians == frozen["unique_median_seconds_by_stratum"], "D4740 medians do not match the independent receipt")
    return {"numerical_reference_passed": True, "call_budget_passed": False,
            "median_call_limit_seconds": budget, "median_call_seconds": medians,
            "distinct_calls_per_stratum": expected, "wall_seconds": report["wall_seconds"],
            "peak_process_rss_bytes": report["peak_rss_bytes"], "binding": report["binding"],
            "allowed_use": "Full-band numerical reference and resource benchmark"}


def recompute():
    entries, receipts = registered_steps()
    verify_engineering_targets(receipts)
    timing = receipts[-1]
    return {
        "schema": "TDCII-v1.9.3-06.0-handoff-v1",
        "evidence_base_commit": BASE_COMMIT,
        "plan": {"path": str(PLAN), "sha256": digest(PLAN)},
        "steps": entries,
        "a800_subarchive": {"path": str(A800 / "SHA256SUMS"), "sha256": digest(A800 / "SHA256SUMS"),
                           "checked_entries": verify_archive(A800)},
        "scope": {"geometry": "equal_arm_td", "observation_span_days": 2,
                  "scope_decision": "06.1 development frequency-coordinate closure only",
                  "eligible_for_06_1_short_window_engineering_only": True,
                  "coordinate_and_source_contract_frozen_by": "06.1 input registration",
                  "sixty_real_coordinate_models": ["D", "B1", "B2"],
                  "stationary_operator_tiers_only": timing["cpu_stationary_operator_tiers_passed"],
                  "full_band_B_accepted": False, "full_band_sampling_or_restart_accepted": False,
                  "long_window_complete_likelihood_accepted": False,
                  "reselected_sources_and_unequal_arm_targets_accepted": False,
                  "production_90_day_accepted": False},
        "registered_60d_resources": timing["independent_counts"],
        "full_band_D4740": full_band_reference(timing, receipts[1]),
        "legacy_sampling": PAUSED,
        "held_out_physical_confirmation_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--write", action="store_true", help="Create a new receipt instead of checking it.")
    arguments = parser.parse_args()

    verified = recompute()
    if arguments.write:
        with arguments.manifest.open("x") as stream:
            json.dump(verified, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        require(load(arguments.manifest) == verified, "The current inputs disagree with the frozen 06.0 handoff")
    print(f"Verified {len(verified['steps'])} preregistered receipts. 06.1 admitted for two-day equal-arm engineering.")


if __name__ == "__main__":
    main()
