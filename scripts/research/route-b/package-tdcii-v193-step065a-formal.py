#!/usr/bin/env python3
"""Package authenticated text receipts without publishing the run's binary arrays."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

RUNTIME = Path("/Users/leichang/Documents/Codex/tdcii-065a-formal-execution")
STAGES = ("chart", "contraction", "coordinates")
CENTERS = tuple(f"a-{index:03d}" for index in range(52))
RUN_FILES = ("run-registration.json", "invocations.jsonl", "timings.jsonl", "worker.log")
TEXT = {".json", ".jsonl"}
BINARY = {".npy", ".npz", ".dylib", ".so"}
HOLD = {"original_sha256_gate_passed": False, "historical_source_forward_error_certified": False,
        "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_path(root, relative):
    path = root
    for part in Path(relative).parts:
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."},
                f"Invalid evidence path {relative!r}")
        path /= part
        require(not path.is_symlink(), f"Symlink in evidence path {path}")
    return path


def parse(data, path):
    def no_constant(value):
        raise ValueError(f"Nonfinite JSON value {value} in {path}")

    def unique(keys):
        result = {}
        for key, value in keys:
            require(key not in result, f"Duplicate JSON key {key} in {path}")
            result[key] = value
        return result

    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=no_constant)
    require(isinstance(obj, dict), f"Expected a JSON object at {path}")
    return obj


def fields(obj, expected, where):
    require(all(key in obj and type(obj[key]) is type(value) and obj[key] == value
                for key, value in expected.items()), f"Unexpected identity at {where}")


class Snapshot:
    def __init__(self, source, staging):
        self.source = source
        self.staging = staging
        self.text = {}
        self.binaries = {}
        self.children = {}

    def inventory(self, path):
        entries = tuple(sorted(p.name for p in path.iterdir() if not p.name.startswith(".")))
        self.children[path] = entries
        return entries

    def copy(self, relative, *, required=True, expected=None):
        path = frozen_path(self.source, relative)
        if not path.exists() and not required:
            return None, None
        require(path.is_file(), f"Missing evidence {path}")
        require(path.suffix in TEXT or path.name == "worker.log", f"Not registered text evidence {path}")
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Non-text bytes in {path}") from error
        obj = None
        if path.suffix == ".json":
            obj = parse(data, path)
        elif path.suffix == ".jsonl":
            require(not data or data.endswith(b"\n"), f"Incomplete final record in {path}")
            for line in data.splitlines():
                parse(line, path)
        digest = sha256(data).hexdigest()
        require(expected is None or digest == expected, f"Changed bytes at {path}")
        destination = self.staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
        self.text[str(relative)] = digest
        return obj, digest

    def stage(self, relative, identity):
        directory = frozen_path(self.source, relative)
        checkpoint, checkpoint_sha = self.copy(relative / "checkpoint.json")
        fields(checkpoint, identity, directory)
        catalog = checkpoint["artifacts_sha256"]
        require(isinstance(catalog, dict) and {"science.json", "intent.json"} <= set(catalog),
                f"Incomplete checkpoint catalog at {directory}")
        all_files = set()
        for item in directory.rglob("*"):
            safe = frozen_path(directory, item.relative_to(directory))
            require(safe.is_file() or safe.is_dir(), f"Unexpected filesystem entry {safe}")
            if safe.is_file():
                all_files.add(safe.relative_to(directory).as_posix())
        require(all_files == set(catalog) | {"checkpoint.json"}, f"Unpinned checkpoint files at {directory}")
        science = None
        for name, pin in sorted(catalog.items()):
            require(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin),
                    f"Invalid artifact SHA-256 at {directory}/{name}")
            item = frozen_path(directory, name)
            if item.suffix in BINARY:
                require(file_sha(item) == pin, f"Changed local binary bytes at {item}")
                self.binaries[str(relative / name)] = pin
            else:
                payload, _ = self.copy(relative / name, expected=pin)
                if name == "science.json":
                    science = payload
                elif name == "intent.json":
                    fields(payload, identity, item)
        require(isinstance(science.get("passed"), bool), f"Missing stage verdict at {directory}")
        return checkpoint_sha, science

    def center(self, relative, plan_sha, bank):
        directory = frozen_path(self.source, relative)
        entries = set(self.inventory(directory))
        require(entries <= {*STAGES, "receipt.json"}, f"Unexpected center entries at {directory}")
        completed = [stage for stage in STAGES if stage in entries]
        require(completed == list(STAGES[:len(completed)]), f"Noncontiguous checkpoint stages at {directory}")
        identity = {"executor_plan_sha256": plan_sha, "center": directory.name,
                    "bank_manifest_sha256": bank, **HOLD}
        checkpoints, science = {}, {}
        prior = None
        for stage in completed:
            prior, science[stage] = self.stage(relative / stage, {
                **identity, "schema": "tdcii-v193-step065a-formal-stage-v1", "stage": stage,
                "prior_checkpoint_sha256": prior})
            checkpoints[stage] = prior
        verdict = None
        if "receipt.json" in entries:
            require(tuple(completed) == STAGES, f"Premature center receipt at {directory}")
            receipt, _ = self.copy(relative / "receipt.json")
            science_bytes = json.dumps(science, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            verdict = all(row["passed"] for row in science.values())
            fields(receipt, {**identity, "schema": "tdcii-v193-step065a-formal-center-v1",
                             "stage_checkpoint_sha256": checkpoints, "passed": verdict,
                             "scientific_payload_sha256": sha256(science_bytes).hexdigest()}, directory)
        return {"stages": completed, "passed_in_worker_receipt": verdict}

    def lane(self, relative, centers, mode, plan_sha, bank, pilot_sha):
        path = frozen_path(self.source, relative)
        if not path.exists():
            return {}, False
        entries = set(self.inventory(path))
        require(entries <= set(centers) | set(RUN_FILES), f"Unregistered lane entries at {path}")
        registered = "run-registration.json" in entries
        records = {}
        if registered:
            obj, _ = self.copy(relative / "run-registration.json")
            fields(obj, {"executor_plan_sha256": plan_sha, "bank_manifest_sha256": bank,
                         "mode": mode, "centers": list(centers), "resume_evidence_sha256": pilot_sha,
                         **HOLD}, path)
            records = {name: self.center(relative / name, plan_sha, bank)
                       for name in centers if name in entries}
        else:
            require(not entries.intersection(centers), f"Center directory lacks run enrollment at {path}")
        for name in RUN_FILES[1:]:
            if name in entries:
                self.copy(relative / name)
        complete = registered and set(RUN_FILES) <= entries and len(records) == len(centers) and all(
            obj["passed_in_worker_receipt"] is not None for obj in records.values())
        return records, complete

    def stable(self):
        for relative, digest in self.text.items():
            require(file_sha(frozen_path(self.source, relative)) == digest,
                    f"Evidence changed during snapshot at {relative}. Retry after the next checkpoint.")
        for path, before in self.children.items():
            require(before == tuple(sorted(child.name for child in path.iterdir() if not child.name.startswith("."))),
                    f"Evidence files changed during snapshot at {path}. Retry after the next checkpoint.")


def package(source, out, plan_path, allow_incomplete, *, pilot_only=False):
    require(not pilot_only or allow_incomplete, "A pilot-only snapshot requires --allow-incomplete")
    plan = parse(plan_path.read_bytes(), plan_path)
    fields(plan, {"schema": "tdcii-v193-step065a-formal-executor-plan-v1", "centers": list(CENTERS),
                  "stages": list(STAGES), "pilot_center": "a-012",
                  "production_lanes": [list(CENTERS[::2]), list(CENTERS[1::2])], **HOLD}, plan_path)
    bank = plan["bank_manifest_sha256"]
    require(isinstance(bank, str) and re.fullmatch(r"[0-9a-f]{64}", bank), "Invalid source bank SHA-256")
    plan_sha = file_sha(plan_path)
    require(source.is_dir() and not source.is_symlink(), f"Missing authenticated run root {source}")
    require(not out.exists() and not out.is_symlink() and source.resolve() not in out.resolve().parents,
            "Choose a new package directory outside the source run")
    with TemporaryDirectory(prefix=".065a-package-", dir=out.parent) as temporary:
        bundle = Path(temporary) / "evidence"
        bundle.mkdir()
        snapshot = Snapshot(source, bundle)
        pilot = Path("pilot")
        pilot_root = frozen_path(source, pilot)
        production = Path("production")
        if pilot_root.exists():
            require(set(snapshot.inventory(pilot_root)) <=
                    {"continuous", "resumed", "resume-test.json", "interruption.json"},
                    f"Unregistered pilot root entries at {pilot_root}")
        if not pilot_only:
            production_root = frozen_path(source, production)
            if production_root.exists():
                require(set(snapshot.inventory(production_root)) <= {"worker-0", "worker-1"},
                        f"Unregistered production root entries at {production_root}")
        resume, resume_sha = snapshot.copy(pilot / "resume-test.json", required=False)
        interruption, interruption_sha = snapshot.copy(pilot / "interruption.json", required=False)
        if resume is not None:
            fields(resume, {"schema": "tdcii-v193-step065a-formal-resume-test-v1", "center": plan["pilot_center"],
                            "executor_plan_sha256": plan_sha, "termination_log_sha256": interruption_sha,
                            "interruption": interruption, "passed": True, **HOLD}, pilot)
        if interruption is not None:
            fields(interruption, {"stage": plan["interruption_stage"], "marker": plan["interruption_worker_artifact"],
                                  "signal": 15, "returncode": -15}, pilot)
            attempt = interruption["partial_attempt_name"]
            require(re.fullmatch(rf"\.{plan['interruption_stage']}-attempt-[A-Za-z0-9_-]+", attempt),
                    f"Invalid interruption attempt {attempt}")
            unit = pilot / "resumed" / plan["pilot_center"]
            abandoned = unit / f".abandoned-{attempt[1:]}"
            location = abandoned if frozen_path(source, abandoned).exists() else unit / attempt
            snapshot.copy(location / "intent.json")
            snapshot.copy(location / interruption["marker"], expected=interruption["marker_sha256"])
        pilot_rows = {}
        for label in ("continuous", "resumed"):
            rows, complete = snapshot.lane(pilot / label, [plan["pilot_center"]], "pilot", plan_sha, bank, None)
            pilot_rows[label] = {"registered_run_complete": complete, "center_receipts": rows}
        if resume is not None:
            for label in ("continuous", "resumed"):
                directory = pilot / label
                receipt = resume["runs"][label]
                fields(receipt, {"run_registration_sha256": snapshot.text[str(directory / "run-registration.json")],
                                 "timings_sha256": snapshot.text[str(directory / "timings.jsonl")],
                                 "invocations_sha256": snapshot.text[str(directory / "invocations.jsonl")],
                                 "worker_log_sha256": snapshot.text[str(directory / "worker.log")],
                                 "receipt_sha256":
                                     snapshot.text[str(directory / plan["pilot_center"] / "receipt.json")]}, directory)
        production_rows = {}
        all_lanes_closed = not pilot_only
        lanes = [] if pilot_only else plan["production_lanes"]
        for index, centers in enumerate(lanes):
            lane = production / f"worker-{index}"
            rows, complete = snapshot.lane(lane, centers, "production", plan_sha, bank, resume_sha)
            require(str(lane / "run-registration.json") not in snapshot.text or resume_sha is not None,
                    "Production enrollment lacks the authenticated pilot receipt")
            all_lanes_closed &= complete
            production_rows.update(rows)
        require(snapshot.text, "No run evidence exists to package")
        production_counts = {name: sum(row["passed_in_worker_receipt"] is verdict for row in production_rows.values())
                             for name, verdict in (("reported_pass", True), ("reported_fail", False), ("unfinished", None))}
        if pilot_only:
            production_counts = None
        else:
            production_counts["not_started"] = len(CENTERS) - len(production_rows)
        pilot_complete = resume_sha is not None and all(row["registered_run_complete"] for row in pilot_rows.values())
        all_centers_report_passed = not pilot_only and production_counts["reported_pass"] == len(CENTERS)
        reported_complete = all_lanes_closed and all_centers_report_passed
        require(allow_incomplete or pilot_complete and reported_complete,
                "Run evidence is incomplete or negative. Use --allow-incomplete to archive this state explicitly.")
        snapshot.stable()
        report = {"schema": "tdcii-v193-step065a-formal-compact-package-v1",
                  "executor_plan_sha256": plan_sha, "bank_manifest_sha256": bank,
                  "pilot_test_receipt_present": resume_sha is not None, "pilot_run_directories_complete": pilot_complete,
                  "pilot_runs": pilot_rows, "expected_production_centers": len(CENTERS),
                  "production_counts": production_counts, "production_centers": production_rows,
                  "pilot_only": pilot_only, "production_examined": not pilot_only,
                  "all_production_worker_receipts_report_passed": None if pilot_only else all_centers_report_passed,
                  "all_production_run_evidence_present": None if pilot_only else all_lanes_closed,
                  "independent_audit_required_for_acceptance": True,
                  "filename_sha256": dict(sorted(snapshot.text.items())),
                  "local_binary_sha256_checked_but_files_not_packaged": dict(sorted(snapshot.binaries.items())),
                  "allow_incomplete": allow_incomplete, **HOLD}
        (bundle / "package-manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        require(not out.exists() and not out.is_symlink(), f"Destination appeared during snapshot: {out}")
        bundle.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RUNTIME,
                        help="Runtime root or a verified local replay within the registered runtime root.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Archive partial or failed runs with an explicit verdict and missing denominator.")
    parser.add_argument("--pilot-only", action="store_true",
                        help="Archive only the authenticated recovery run. Requires --allow-incomplete.")
    args = parser.parse_args()
    if args.pilot_only and not args.allow_incomplete:
        parser.error("--pilot-only requires --allow-incomplete")
    require(args.root.resolve().is_relative_to(RUNTIME.resolve()), "Run root is outside approved runtime custody")
    package(args.root, args.out, args.plan, args.allow_incomplete, pilot_only=args.pilot_only)


if __name__ == "__main__":
    main()
