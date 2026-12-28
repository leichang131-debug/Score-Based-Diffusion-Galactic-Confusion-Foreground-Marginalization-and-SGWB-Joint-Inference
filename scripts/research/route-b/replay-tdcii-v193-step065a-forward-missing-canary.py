#!/usr/bin/env python3
"""Rerun the four historical TDC II controls on independently reconstructed forward banks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
import subprocess

ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
ORIGINAL_PLAN = PLAN.with_name("rebuilt-equivalence.json")
ARCHIVED_BANK = ROOT / "v193-step063/source-bank.json"
OLD = ROOT / "v193-step065a-spatial-whitening-recheck"
ORIGINAL_CANARY = SCRIPTS / "verify-tdcii-v193-step065a-rebuild-canary.py"
IMPLEMENTATION = (
    ORIGINAL_CANARY,
    SCRIPTS / "tdcii_v193_step065_direct.py",
    SCRIPTS / "tdcii_v193_step065_reference.py",
    SCRIPTS / "tdcii_v193_step062_gaussian.py",
    SCRIPTS / "tdcii_v193_step065_physical.py",
    Path(__file__),
)
CONTROLS = ("a-010", "a-012", "a-013", "a-040")
FLAGS = {
    "original_sha256_gate_passed": False, "formal_52_started": False,
    "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_plan():
    plan = read(PLAN)
    frozen_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(PLAN)], text=True).strip()
    require(plan["schema"] == "tdcii-v193-step065a-triangle-forward-missing-only-v1"
            and subprocess.check_output(["git", "show", f"{frozen_commit}:{PLAN}"]) == PLAN.read_bytes()
            and tuple(plan["controls"]["centers"]) == CONTROLS
            and plan["gates"] == {"total_relative": 1e-10, "source_at_endpoint": 4e-11,
                                  "covariance_whitening_at_endpoint": 2e-11, "arithmetic_at_endpoint": 4e-11,
                                  "dense_logpdf_use_original_nat_budget": True}
            and all(plan[k] == val for k, val in FLAGS.items())
            and all(digest(p) == sha for p, sha in plan["pinned_files"].items()),
            "Committed scope, thresholds or pinned inputs changed")
    return plan


def check_bank(root, plan, archive):
    bank = read(root/"source-bank.json")
    for name in ("matrix_dimension", "frequency_bins", "source_count", "source_ids_sha256",
                 "phase_epoch_tcb_s", "source_ids_file"):
        require(bank[name] == archive[name], f"Original identity changed: {name}")
    require(len(bank["moments"]) == 7 and len(bank["coefficient_files"]) == 720,
            "Rebuilt bank is incomplete")
    retained = {}
    for band in plan["bands"].values():
        retained.update((row["file"], row["sha256"]) for lane in
                        ("original_retained", "original_recovered_and_retained") for row in band[lane])
    records = {x["file"]: x["sha256"] for x in bank["coefficient_files"]}
    require(all(records.get(name) == value for name, value in retained.items()),
            "A retained original batch was replaced")
    all_files = {x["file"]: x["sha256"] for lane in ("moments","coefficient_files") for x in bank[lane]}
    require(len(all_files) == 727, "A coefficient or covariance file repeated")
    return {
        "manifest_sha256": digest(root/"source-bank.json"),
        "retained_original_in_scope": len(retained),
        "original_sha_matched_coefficients": sum(records[row["file"]] == row["sha256"]
                                                for row in archive["coefficient_files"]),
        "all_archived_rows_checked_by_replay": len(all_files),
    }


def registration(args):
    plan = frozen_plan()
    require(args.center in CONTROLS and args.first.resolve() != args.second.resolve()
            and args.first_waves.resolve() != args.second_waves.resolve()
            and args.first_bank_custody.resolve() != args.second_bank_custody.resolve(),
            "Center or independent input roster changed")
    archive = read(ARCHIVED_BANK)
    histories = ROOT / "v193-step065a" / "development-a"
    before = OLD / f"canary-{args.center}.json"
    sources = (
        (args.first, args.first_waves, args.first_bank_custody),
        (args.second, args.second_waves, args.second_bank_custody),
    )
    bank_evidence = {}
    for i, (bank, waves, custody) in enumerate(sources, 1):
        bank_evidence[str(i)] = {
            **check_bank(bank, plan, archive),
            "independent_wave_receipt_sha256": digest(waves), "hybrid_bank_receipt_sha256": digest(custody),
        }
    return {
        "schema": "tdcii-v193-step065a-forward-missing-canary-freeze-v1",
        "protocol_sha256": digest(PLAN),
        "original_equivalence_protocol_sha256": digest(ORIGINAL_PLAN),
        "center": args.center,
        "inputs": {
            "banks": bank_evidence,
            "raw_observation_sha256": digest(histories/f"center-{args.center[-3:]}.npz"),
            "historical_receipt_sha256": digest(histories/f"center-{args.center[-3:]}.json"),
            "previous_spatial_canary_sha256": digest(before),
        },
        "implementation_sha256": {path.name: digest(path) for path in IMPLEMENTATION},
        "gates": plan["gates"], **FLAGS,
    }


def replay(args, frozen):
    methods = runpy.run_path(str(ORIGINAL_CANARY))
    record = methods["run"](read(ORIGINAL_PLAN), ORIGINAL_PLAN, args.first, args.second,
                            int(args.center[-3:]))
    require(record["center"] == args.center and record["source_count"] == 218547
            and record["A_manifest_sha256"] == frozen["inputs"]["banks"]["1"]["manifest_sha256"]
            and record["B_manifest_sha256"] == frozen["inputs"]["banks"]["2"]["manifest_sha256"]
            and record["observed_all_coordinate_discrepancy"]["diagonal"]["entries"] == 4740
            and record["observed_all_coordinate_discrepancy"]["strict_mixed"]["entries"] == 11231430
            and len(record["candidate_endpoints"]) == 6
            and sum(len(x) for x in record["candidate_endpoints"].values()) == 24
            and all(record[k] == val for k, val in FLAGS.items()),
            "Replay changed an original denominator or hold")
    prior = read(OLD / f"canary-{args.center}.json")
    record["forward_missing_only_protocol_sha256"] = frozen["protocol_sha256"]
    record["forward_missing_only_registration_sha256"] = digest(args.out/"registration.json")
    record["prior_spatial_point_gate_passed"] = prior["point_gate_passed"]
    record["prior_spatial_coordinate_maxima"] = {
        name: prior["observed_all_coordinate_discrepancy"][name]["maximum_relative_with_nonzero_reference"]
        for name in ("diagonal", "strict_mixed")
    }
    record["failed_historical_fourth_metrics"] = [
        name for name, value in record["historical_fourth_anchors"].items() if not value["passed"]
    ]
    record["model_endpoint_point_passes"] = sum(
        row["point_gate_passed"] for families in record["candidate_endpoints"].values() for row in families.values()
    )
    record["historical_interval_compatible_count"] = sum(
        row["old_interval_compatible"] for families in record["candidate_endpoints"].values()
        for row in families.values()
    )
    record["actual_replay_scope"] = "Original canary algorithms and gates on two reconstructed banks; independent arithmetic certification is a separate allocation."
    record["may_start_formal_52"] = False
    write(args.out/"receipt.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("freeze", "run"), required=True)
    parser.add_argument("--center", choices=CONTROLS, required=True)
    for name in ("first", "second", "first-waves", "second-waves", "first-bank-custody",
                 "second-bank-custody", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    frozen = registration(args)
    if args.mode == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/"registration.json", frozen)
    else:
        require(frozen == read(args.out/"registration.json")
                and not (args.out/"receipt.json").exists(),
                "Missing frozen registration or existing result")
        replay(args, frozen)


if __name__ == "__main__":
    main()
