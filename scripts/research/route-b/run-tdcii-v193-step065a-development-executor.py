#!/usr/bin/env python3
"""Atomic, authenticated deterministic development-A replay of the rebuilt target."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter

BASE = Path("results/research/route-b/v193-step065a-development-reference")
KERNEL = Path("scripts/research/route-b/run-tdcii-v193-step065a-formal-center.py")
HOLD = {"original_sha256_gate_passed": False, "historical_source_forward_error_certified": False,
        "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
LIMITS = {"total_relative": 1e-10, "source_relative_allocation": 4e-11,
          "whitening_relative": 2e-11, "arithmetic_relative_allocation": 4e-11}
STAGES = ("chart", "contraction", "coordinates")
CENTERS = tuple(f"a-{i:03d}" for i in range(52))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def flush_file(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def commit_json(path, obj):
    """Create a JSON receipt as a single operation and prohibit replacement."""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(obj, indent=2, allow_nan=False).encode()+b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
            sync_dir(path.parent)
        finally:
            temporary.unlink()


def append_log(path, obj):
    with path.open("ab") as handle:
        handle.write(canonical({"utc": stamp(), **obj}) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def registered(plan, bank, *, full_custody):
    spec = read(plan)
    require(spec["schema"] == "tdcii-v193-step065a-formal-executor-plan-v1"
            and tuple(spec["centers"]) == CENTERS and tuple(spec["stages"]) == STAGES
            and spec["pilot_center"] == "a-012" and spec["thresholds"] == LIMITS
            and spec["production_lanes"] == [list(CENTERS[::2]), list(CENTERS[1::2])]
            and all(spec[k] == v for k, v in HOLD.items()), "New execution scope or threshold changed")
    pins = {"baseline_protocol_sha256": Path("configs/research/route-b/v193-step065a/development-reference.json"),
            "baseline_adjudication_sha256": BASE/"adjudication.json", "inventory_sha256": BASE/"inventory-52-preflight.json",
            "custody_sha256": BASE/"bank-custody.json", "executor_sha256": Path(__file__), "kernel_sha256": KERNEL}
    require(all(digest(path) == spec[name] for name, path in pins.items()), "Frozen data, executor, or kernel changed")
    require(all(digest(Path(path)) == pin for path, pin in spec["pinned_dependencies"].items()),
            "Changed scientific implementation dependency")
    decision = read(pins["baseline_adjudication_sha256"])
    require(decision["new_control_count"] == {"passed": 4, "failed": 0, "missing": 0}
            and decision["new_dev_a_52_numerical_prerequisites_passed"]
            and not decision["may_start_original_52"], "Missing four-center admission evidence")
    inventory = read(pins["inventory_sha256"])
    custody = read(pins["custody_sha256"])
    require(spec["bank_manifest_sha256"] == custody["bank_manifest_sha256"] == digest(bank/"source-bank.json")
            == inventory["bank_manifest_sha256"] and custody["primary_and_backup_verified"]
            and tuple(row["id"] for row in inventory["jobs"]) == CENTERS,
            "Unqualified rebuilt bank or inventory")
    if full_custody:
        for row in custody["artifacts"]:
            p = bank / row["file"]
            require(p.is_file() and not p.is_symlink() and digest(p) == row["sha256"],
                    f"Changed canonical source or Gram file {row['file']}")
    return spec, {row["id"]: row for row in inventory["jobs"]}


def content_paths(root):
    paths = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Checkpoint contains a symbolic link")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if name != "checkpoint.json":
                paths[name] = path
    return paths


def timing(root, center, stage, action, age, **extra):
    append_log(root/"timings.jsonl", {"center": center, "stage": stage, "action": action,
                                    "wall_seconds": age, **extra})


def checkpoint_header(plan_sha, center, stage, prior, plan, reg):
    return {"schema": "tdcii-v193-step065a-formal-stage-v1", "executor_plan_sha256": plan_sha,
            "center": center, "stage": stage, "prior_checkpoint_sha256": prior,
            "theta_sha256": reg["theta_sha256"], "raw_pair_sha256": reg["raw_pair_sha256"],
            "bank_manifest_sha256": plan["bank_manifest_sha256"], **HOLD}


def verify_checkpoint(path, expected):
    found = read(path/"checkpoint.json")
    require(all(found[k] == v for k, v in expected.items()), f"Checkpoint enrollment failed at {path}")
    catalog = content_paths(path)
    require(catalog.keys() == found["artifacts_sha256"].keys()
            and all(digest(p) == found["artifacts_sha256"][name] for name, p in catalog.items()),
            f"Checkpoint contents changed at {path}")
    require("science.json" in catalog and isinstance(read(catalog["science.json"])["passed"], bool),
            "Stage has no adjudicable numerical payload")
    return digest(path/"checkpoint.json"), read(catalog["science.json"])


def interrupted(signum, frame):
    raise InterruptedError(f"Executor stopped by signal {signum}")


def run_worker(args, center_dir, unit, center, stage):
    command = [sys.executable, str(KERNEL), "--plan", str(args.plan), "--bank", str(args.bank),
               "--center", center, "--stage", stage, "--previous", str(center_dir), "--out", str(unit)]
    if center in args.control_centers:
        command.extend(["--control-runtime", str(args.control_runtime),
                        "--reference-sheets", str(args.reference_sheets)])
    child = subprocess.Popen(command, start_new_session=True)
    try:
        result = child.wait()
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        raise
    require(result == 0, f"Stage {center}/{stage} returned {result}")


def execute_center(args, p_sha, plan, center, reg):
    root = args.out
    center_dir = root/center
    center_dir.mkdir(exist_ok=True)
    require(not center_dir.is_symlink(), "Invalid center output directory")
    hashes, stages = {}, {}
    prior = None
    for stage in STAGES:
        start = perf_counter()
        final = center_dir/stage
        expected = checkpoint_header(p_sha, center, stage, prior, plan, reg)
        if final.exists():
            require(not final.is_symlink(), "Invalid stage directory")
            prior, stages[stage] = verify_checkpoint(final, expected)
            timing(root, center, stage, "reused", perf_counter()-start, checkpoint_sha256=prior)
        else:
            pending = sorted(center_dir.glob(f".{stage}-attempt-*"))
            for leftover in pending:
                require(leftover.is_dir() and not leftover.is_symlink(), "Invalid uncommitted stage")
                marker = read(leftover/"intent.json")
                require(marker == expected, "Uncommitted stage is from a different enrollment")
                abandoned = center_dir/f".abandoned-{leftover.name[1:]}"
                require(not abandoned.exists(), "Refusing to replace a preserved partial attempt")
                leftover.rename(abandoned)
                timing(root, center, stage, "recovered_partial", 0., artifact=abandoned.name)
            preparing = Path(mkdtemp(prefix=f".preparing-{stage}-", dir=center_dir))
            commit_json(preparing/"intent.json", expected)
            unit = preparing.with_name(preparing.name.replace(f".preparing-{stage}-", f".{stage}-attempt-", 1))
            preparing.rename(unit)
            sync_dir(center_dir)
            try:
                run_worker(args, center_dir, unit, center, stage)
            except InterruptedError:
                timing(root, center, stage, "interrupted", perf_counter()-start, artifact=unit.name)
                raise
            artifacts = content_paths(unit)
            require("science.json" in artifacts, f"Missing numerical payload for {center}/{stage}")
            stages[stage] = read(artifacts["science.json"])
            require(isinstance(stages[stage]["passed"], bool), "Missing gate result")
            for path in artifacts.values():
                flush_file(path)
            for path in sorted((q for q in unit.rglob("*") if q.is_dir()), reverse=True):
                sync_dir(path)
            payloads = {name: digest(file) for name, file in artifacts.items()}
            commit_json(unit/"checkpoint.json", {**expected, "artifacts_sha256": payloads})
            require(not final.exists(), "Refusing to overwrite a durable checkpoint")
            unit.rename(final)
            sync_dir(center_dir)
            prior = digest(final/"checkpoint.json")
            timing(root, center, stage, "computed", perf_counter()-start, checkpoint_sha256=prior)
        hashes[stage] = prior
    result = {"schema": "tdcii-v193-step065a-formal-center-v1", "executor_plan_sha256": p_sha,
              "center": center, "theta_sha256": reg["theta_sha256"], "raw_pair_sha256": reg["raw_pair_sha256"],
              "bank_manifest_sha256": plan["bank_manifest_sha256"], "thresholds": LIMITS,
              "stage_checkpoint_sha256": hashes, "scientific_payload_sha256": sha256(canonical(stages)).hexdigest(),
              "passed": all(record["passed"] for record in stages.values()), **HOLD}
    output = center_dir/"receipt.json"
    if output.exists():
        require(read(output) == result, f"Center receipt was changed for {center}")
    else:
        commit_json(output, result)
    print(center, "PASS" if result["passed"] else "FAIL", result["scientific_payload_sha256"], flush=True)
    return result["passed"]


@contextmanager
def lock(root):
    """Kernel-backed exclusive lock is released even on a power loss."""
    from fcntl import LOCK_EX, LOCK_NB, flock

    root.mkdir(parents=True, exist_ok=True)
    require(not root.is_symlink(), "Output root cannot be a symbolic link")
    with (root/".executor.lock").open("a") as stream:
        flock(stream, LOCK_EX | LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "production"), required=True)
    for name in ("plan", "bank", "out", "resume-evidence"):
        parser.add_argument("--"+name, type=Path, required=name != "resume-evidence")
    parser.add_argument("--center", nargs="+", choices=CENTERS)
    for name in ("control-runtime", "reference-sheets"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    plan, roster = registered(args.plan, args.bank, full_custody=True)
    p_sha = digest(args.plan)
    if args.mode == "pilot":
        require(args.center == [plan["pilot_center"]] and args.resume_evidence is None,
                "The pilot only permits its enrolled control center")
    else:
        require(args.resume_evidence is not None, "Production requires an authenticated recovery receipt")
        proof = read(args.resume_evidence)
        require(proof["schema"] == "tdcii-v193-step065a-formal-resume-test-v1" and proof["passed"]
                and proof["executor_plan_sha256"] == p_sha and proof["center"] == plan["pilot_center"]
                and proof["completed_prefix_reused"] and proof["continuous_resumed_science_equal"]
                and proof["interruption"]["signal"] == signal.SIGTERM
                and proof["interruption"]["returncode"] == -int(signal.SIGTERM)
                and all(proof[k] == v for k, v in HOLD.items()), "Unqualified recovery test or a changed plan")
        require(args.resume_evidence.resolve() == Path(plan["admission_receipt"]).resolve(),
                "Use the enrolled independent production admission receipt")
    require((args.control_runtime is None) == (args.reference_sheets is None),
            "Supply both frozen control reference locations")
    args.control_centers = set(plan["archived_controls"]) if args.control_runtime is not None else set()
    roster_keys = args.center or plan["centers"]
    require(len(roster_keys) == len(set(roster_keys)), "Duplicate center registration")
    if args.mode == "production":
        require(roster_keys == plan["centers"] or roster_keys in plan["production_lanes"],
                "Production invocation does not match the whole roster or a frozen execution lane")
    mode_path = args.out/"run-registration.json"
    signal.signal(signal.SIGTERM, interrupted)
    invocation_start = perf_counter()
    with lock(args.out):
        run_reg = {"executor_plan_sha256":p_sha, "mode":args.mode, "centers":roster_keys,
                   "resume_evidence_sha256":digest(args.resume_evidence) if args.resume_evidence else None,
                   "bank_manifest_sha256":plan["bank_manifest_sha256"],
                   "uses_verified_control_cache": args.control_runtime is not None, **HOLD}
        if mode_path.exists():
            require(read(mode_path) == run_reg, "Run folder enrolled for a different replay")
        else:
            commit_json(mode_path, run_reg)
        append_log(args.out/"invocations.jsonl", {"event": "start", "mode": args.mode, "pid": os.getpid()})
        try:
            accepted = [execute_center(args, p_sha, plan, c, roster[c]) for c in roster_keys]
        finally:
            append_log(args.out/"invocations.jsonl", {"event": "exit", "mode": args.mode, "pid": os.getpid(),
                                                   "wall_seconds": perf_counter()-invocation_start})
    return 0 if all(accepted) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InterruptedError:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
