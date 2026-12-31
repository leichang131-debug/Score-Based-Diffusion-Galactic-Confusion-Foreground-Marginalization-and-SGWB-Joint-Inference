#!/usr/bin/env python3
"""Exercise the fail-closed actual handoff using existing archive and synthetic fixtures."""

import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROUTE = Path("scripts/research/route-b")
ENTRY = ROUTE / "verify-tdcii-v195-step065a-actual-handoff.py"
CENTERS = tuple(f"a-{i:03}" for i in range(52))
ARCHIVE_PIN = "655437f9ce00d580964da5276a01678aad4ee002a0a5bbc9946943c54a40464b"


def fs_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_byte_inventory(root, original, joint):
    capture = {"text_sha256": {}, "binary_sha256_from_checkpoint_catalogs": {}}
    report = {"schema": "tdcii-v194-step065a-origin-stage-rehash-v1", "snapshot_capture_sha256": "a"*64,
              "centers": {}}
    for center in joint["frozen_centers"]:
        lane = int(center[2:]) % 2
        stage_rows = {}
        for stage in original["STAGES"]:
            parent = Path("production") / f"worker-{lane}" / center / stage
            (root / parent).mkdir(parents=True)
            evidence = f"{center}-{stage}".encode()
            binary_pin = sha256(evidence).hexdigest()
            example = "binary.npy"
            (root / parent / example).write_bytes(evidence)
            catalog = {"artifacts_sha256": {example: binary_pin}}
            check = (parent / "checkpoint.json").as_posix()
            (root / check).write_text(json.dumps(catalog))
            checkpoint_pin = fs_sha(root / check)
            capture["text_sha256"][check] = checkpoint_pin
            capture["binary_sha256_from_checkpoint_catalogs"][(parent / example).as_posix()] = binary_pin
            stage_rows[stage] = {"checkpoint_sha256": checkpoint_pin, "files_sha256": catalog["artifacts_sha256"]}
        report["centers"][center] = stage_rows
    return (capture, report["snapshot_capture_sha256"], root), report


def synthetic_endpoints(joint):
    pending = dict.fromkeys(("missing_stages", "missing_direction_endpoints", "missing_model_endpoints"), [])
    preflight = {"centers": {center: {**pending, "original_failure_record": None} for center in CENTERS}}
    original = {"old_sign": "negative", "old_passed": True, "old_interval": [-2., -1.]}
    proof = dict(source_pass=True, arithmetic_pass=True, whitening_pass=True, total_pass=True, passed=True,
                 whitening_upper_over_q=1e-11, total_upper_over_q=2e-11)
    directions = {"joint": proof, "independent_decimal": {"white": 1e-11, "total": 2e-11},
                  "effective_signed_interval": [-1.9, -1.1], "sign_after_joint_envelope": "negative",
                  "needs_exact_interval_fallback": False}
    panel = {"independent_coordinate_and_other_families_passed": True, "all_compact_components_pass": True,
             "directions": {method: deepcopy(directions) for method in joint["models"]},
             "original_model_witness_rows": {
                 method: {family: deepcopy(original) for family in joint["model_families"]}
                 for method in joint["models"]
             },
             "terminal_sha256": "2"*64, "original_pass": True}
    supplemental = {"centers": {center: deepcopy(panel) for center in CENTERS}}
    return preflight, supplemental


def verify(compact):
    entry = runpy.run_path(str(ENTRY))
    contract, _, _, joint, original = entry["bind_contract"]()
    reject = {}

    def refusal(name, operation, expected):
        try:
            operation()
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as error:
            if expected not in str(error):
                raise AssertionError(f"{name}: unexpected refusal {error}") from error
            reject[name] = expected
        else:
            raise AssertionError(f"{name}: unqualified evidence accepted")

    with TemporaryDirectory(prefix="tdcii-v195-handoff-selftest-") as tmp:
        path = Path(tmp)
        capture, report = make_byte_inventory(path, original, joint)

        def inspect(value):
            return entry["verify_origin_inventory"](capture, value, joint, original)

        bytes_known = inspect(report)
        assert bytes_known == {"stages": 156, "artifacts": 156, "binary_artifacts": 156}
        bad = deepcopy(report)
        del bad["centers"]["a-051"]
        refusal("missing_origin_center", lambda: inspect(bad), "52-center roster")
        bad = deepcopy(report)
        del bad["centers"]["a-012"]["contraction"]
        refusal("missing_origin_stage", lambda: inspect(bad), "Incomplete origin stages")
        bad = deepcopy(report)
        bad["centers"]["a-004"]["chart"]["files_sha256"]["binary.npy"] = "0"*64
        refusal("changed_origin_artifact", lambda: inspect(bad), "incorrect files_sha256")
        bad = deepcopy(report)
        bad["snapshot_capture_sha256"] = "1"*64
        refusal("foreign_origin_snapshot", lambda: inspect(bad), "incorrect snapshot_capture_sha256")

        archive = entry["run"](SimpleNamespace(action="preflight", evidence=compact,
                                               snapshot_sha256=ARCHIVE_PIN))
        assert archive["missing"] == {"terminals": 24, "directions": 138, "model_endpoints": 576}
        assert archive["compact_binary_pins"] == 684
        assert archive["numerical_handoff_issued"] is archive["may_start_model_physical_retest"] is False
        compact_status = original["read"](compact / "latest-joint.json")
        statuses = {center: {"original_pass": row["original_pass"]} for center, row in compact_status["centers"].items()}
        controls = entry["check_b4"]({"centers": statuses}, compact_status, original, joint, contract)
        assert sum(controls.values()) == 42
        output = path/"materialized-handoff.json"
        command = [sys.executable, "-B", str(ENTRY), "complete", "--evidence", str(compact),
                   "--snapshot-sha256", ARCHIVE_PIN, "--production", str(path/"production"),
                   "--origin-rehash", str(path/"not-present.json"), "--origin-rehash-sha256", "0"*64,
                   "--out", str(output)]
        refused = subprocess.run(command, check=False, capture_output=True, text=True)
        assert refused.returncode != 0 and "Incomplete actual panel" in refused.stderr and not output.exists()
        reject["compact_archive_as_full_panel"] = "Incomplete actual panel"

    preflight, supplemental = synthetic_endpoints(joint)

    def summarize():
        return entry["summarize_endpoints"](preflight, supplemental, joint, contract)

    dispositions = summarize()
    assert sum(len(m) for c in dispositions.values() for m in c["model_intervals"].values()) == 1248
    direction = supplemental["centers"]["a-051"]["directions"][joint["models"][0]]
    direction["effective_signed_interval"] = [-1., 0.]
    refusal("zero_cross_requires_fallback", summarize, "Full-source exact contraction still needed")
    direction["effective_signed_interval"] = [-1.9, -1.1]
    direction["joint"]["whitening_upper_over_q"] = 2.1e-11
    refusal("unchanged_success_flag_cannot_hide_overrun", summarize, "whitening bound exceeds")
    direction["joint"]["whitening_upper_over_q"] = 1e-11
    direction["independent_decimal"]["total"] = 3e-11
    refusal("independent_direction_disagrees", summarize, "fails to enclose independent arithmetic")

    return {"schema": "tdcii-v195-step065a-actual-entry-engineering-verification-v1",
            "implementation_sha256": fs_sha(ENTRY), "protocol_sha256": entry["PIN"],
            "actual_archived_preflight": archive, "archived_raw_control_counts": controls,
            "known_answers": {"synthetic_stage_inventory": bytes_known, "synthetic_centers": len(dispositions),
                              "synthetic_model_intervals": 1248, "synthetic_directions": 312},
            "expected_refusals": reject, "production_fixture_or_full_actual_panel_run": False,
            "numerical_handoff_issued": False, "formal_streams_opened": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.compact)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
