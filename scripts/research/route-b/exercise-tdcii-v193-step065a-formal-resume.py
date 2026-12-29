#!/usr/bin/env python3
"""Interrupt the enrolled real control, then compare resumed and straight run receipts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep

SCRIPT = Path("scripts/research/route-b/run-tdcii-v193-step065a-development-executor.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def launch(spec, args, out, log):
    command = [sys.executable, str(SCRIPT), "--mode", "pilot", "--plan", str(args.plan),
               "--bank", str(args.bank), "--out", str(out), "--center", spec["pilot_center"]]
    if args.control_runtime:
        command.extend(["--control-runtime", str(args.control_runtime),
                        "--reference-sheets", str(args.reference_sheets)])
    with log.open("ab") as handle:
        return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)


def wait_for_real_worker(proc, root, spec):
    center = root/spec["pilot_center"]
    condition = spec["interruption_stage"]
    stage_pos = spec["stages"].index(condition)
    prefix = spec["stages"][:stage_pos]
    start = monotonic()
    while proc.poll() is None:
        for unit in center.glob(f".{condition}-attempt-*"):
            marker = unit/spec["interruption_worker_artifact"]
            if marker.is_file() and marker.stat().st_size and all(
                    (center/name/"checkpoint.json").is_file() for name in prefix):
                try:
                    read(marker)
                except ValueError:
                    continue
                return unit, prefix, marker, monotonic()-start
        sleep(.35)
    raise ValueError(f"Worker exited {proc.returncode} before the registered interruption point")


def audit_runs(args, spec, interruption):
    base = args.out
    center = spec["pilot_center"]
    stage_paths = {}
    stage_receipts = {}
    numerical = {}
    for name in ("continuous", "resumed"):
        root = base/name
        record = read(root/center/"receipt.json")
        require(record["center"] == center and isinstance(record["passed"], bool), "Missing pilot numerical gate")
        paths = {stage: root/center/stage/"checkpoint.json" for stage in spec["stages"]}
        require(all(digest(paths[k]) == v for k, v in record["stage_checkpoint_sha256"].items()),
                "Incomplete stage fingerprint chain")
        stage_paths[name] = paths
        numerical[name] = record["passed"]
        stage_receipts[name] = {"receipt_sha256": digest(root/center/"receipt.json"),
                                "run_registration_sha256": digest(root/"run-registration.json"),
                                "timings_sha256": digest(root/"timings.jsonl"),
                                "invocations_sha256": digest(root/"invocations.jsonl"),
                                "worker_log_sha256": digest(root/"worker.log"),
                                "final_scientific_payload_sha256": record["scientific_payload_sha256"],
                                "stage_checkpoint_sha256": record["stage_checkpoint_sha256"]}
    a, b = (stage_receipts[name]["final_scientific_payload_sha256"] for name in ("continuous","resumed"))
    equal = a == b and all(
        (stage_paths["continuous"][k].parent/"science.json").read_bytes()
        == (stage_paths["resumed"][k].parent/"science.json").read_bytes()
        for k in spec["stages"])
    require(equal, "Complete scientific payload does not replay exactly")
    prefix = interruption["prefix_checkpoint_sha256"]
    reused = all(digest(stage_paths["resumed"][k]) == v for k, v in prefix.items())
    restored = [r for r in map(json.loads, (base/"resumed"/"timings.jsonl").read_text().splitlines())
                if r["action"] == "reused"]
    require(reused and [r["stage"] for r in restored] == interruption["completed_before_signal"]
            and all(r["checkpoint_sha256"] == prefix[r["stage"]] for r in restored),
            "A completed prefix was not faithfully resumed")
    return {"schema":"tdcii-v193-step065a-formal-resume-test-v1",
            "executor_plan_sha256":digest(args.plan), "center":center, "runs":stage_receipts,
            "interruption":interruption, "termination_log_sha256":digest(base/"interruption.json"),
            "final_scientific_payload_sha256":a, "completed_prefix_reused":reused,
            "continuous_resumed_science_equal":equal, "passed":all(numerical.values()),
            **{k:spec[k] for k in ("original_sha256_gate_passed","historical_source_forward_error_certified",
                                  "held_out_physical_confirmation_opened","new_observation_draws",
                                  "sealed_streams","legacy_sampling")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "bank", "out", "control-runtime", "reference-sheets"):
        parser.add_argument("--"+name, type=Path, required=name in ("plan","bank","out"))
    args = parser.parse_args()
    spec = read(args.plan)
    base = args.out
    base.mkdir(parents=True, exist_ok=False)
    for label in ("continuous","resumed"):
        (base/label).mkdir()
    plain = launch(spec,args,base/"continuous",base/"continuous"/"worker.log")
    resumed_output = base/"resumed"
    partial = launch(spec,args,resumed_output,resumed_output/"worker.log")
    restarted = None
    try:
        unit, prefix, marker, elapsed = wait_for_real_worker(partial,resumed_output,spec)
        center = resumed_output/spec["pilot_center"]
        snap = {stage:digest(center/stage/"checkpoint.json") for stage in prefix}
        relative = marker.relative_to(unit).as_posix()
        marker_sha = digest(marker)
        partial.send_signal(signal.SIGTERM)
        code = partial.wait(timeout=45)
        require(code == -int(signal.SIGTERM), "Signal did not interrupt real executor")
        require(not (center/spec["interruption_stage"]/"checkpoint.json").exists(),
                "Interrupt happened after the tested stage was already committed")
        interruption = {"pid":partial.pid,"signal":int(signal.SIGTERM),"returncode":code,
                        "stage":spec["interruption_stage"],"completed_before_signal":prefix,
                        "prefix_checkpoint_sha256":snap,"partial_attempt_name":unit.name,
                        "marker":relative,"marker_sha256":marker_sha,"seconds_to_interrupt":elapsed}
        write(base/"interruption.json",interruption)
        restarted = launch(spec,args,resumed_output,resumed_output/"worker.log")
        codes = plain.wait(), restarted.wait()
        require(all(code in (0, 2) for code in codes), f"Pilot process did not finish all numerical checks: {codes}")
        result = audit_runs(args,spec,interruption)
        if result["passed"]:
            write(base/"resume-test.json", result)
        else:
            write(base/"resume-test-failure.json", result)
            raise ValueError("Recovery replay matched, but the frozen numerical checks failed")
    finally:
        for proc in (plain,partial,restarted):
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)


if __name__ == "__main__":
    main()
