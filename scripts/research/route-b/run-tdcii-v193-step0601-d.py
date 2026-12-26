#!/usr/bin/env python3
"""Run same-observation dense Gaussian controls with checkpoint custody."""

import argparse
import fcntl
from importlib import import_module
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from tdcii_budget_data import archive, read, require, sha
from tdcii_risk_physical import atomic_json
from tdcii_v193_step0601 import (
    CONFIG, STREAMS, OUT, METHODS, LAWS, CONFIRMATIONS, OPTIONS, sample, target_for,
)


def register():
    validate = import_module("validate-v193-step0601").validate
    validate(CONFIG.parent)
    rev = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(CONFIG)], text=True).strip()
    require(rev and subprocess.check_output(["git", "show", f"{rev}:{CONFIG}"]) == CONFIG.read_bytes()
            and subprocess.run(["git", "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main"],
                               check=False).returncode == 0,
            "Publish the frozen protocol before opening a run stream")
    cfg = read(CONFIG)
    preflight = read(Path(cfg["production_preflight"]["file"]))
    require(preflight["passed"] and preflight["protocol_sha256"] == sha(CONFIG),
            "A passing numerical preflight receipt bound to the frozen protocol is required")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key) == "1", "Use the registered one-thread runtime")
    return cfg, read(STREAMS), rev


def identity(cfg, rev, streams, method, phase, law):
    """Recompute the run's immutable identifiers."""
    seed = cfg["B2"]["seed"] if method == "B2" else None
    return {
        "law": law, "method": method, "phase": phase,
        "protocol_commit": rev, "protocol_sha256": sha(CONFIG), "streams_sha256": sha(STREAMS),
        "preflight_sha256": sha(cfg["production_preflight"]["file"]),
        "proposal_sha256": cfg["proposals"][law]["sha256"],
        "observation_sha256": cfg["observation_sha256"][law], "seed": seed,
        "keys": streams[method][phase][law],
        "restart_keys": streams[method]["restart"][law] if phase == "short" else None,
        "sampling": cfg["sampling"],
    }


def stamp(path, expected):
    """Write a registration once and reject changed target or runtime on restart."""
    if path.is_file():
        require(read(path) == expected, "Run registration changed")
    else:
        require(not any(path.parent.glob("*.npz")), "Unregistered chain files exist")
        atomic_json(path, expected)


def verify_receipt(directory, method, phase, law, final=False):
    name = "independent-verification.json" if final else "first-budget-verification.json"
    record = read(directory / name)
    require(record["protocol_sha256"] == sha(CONFIG) and record["streams_sha256"] == sha(STREAMS)
            and record["method"] == method and record["law"] == law and record["phase"] == phase
            and record["registration_sha256"] == sha(directory / "registration.json")
            and record["independent_replay_passed"],
            "Missing independent audit of this exact run registration")
    require(all(sha(directory / path) == digest for path, digest in record["checkpoint_sha256"].items()),
            "A verified checkpoint has changed")
    return record


def authorize(root, method, phase, law, args_extend):
    if phase == "short":
        require(not args_extend, "The short recovery script runs the original fixed split")
        return
    for candidate in LAWS:
        short_record = verify_receipt(root / "short" / candidate, method, "short", candidate, final=True)
        require(short_record["passed"] and short_record["exact_checkpoint_recovery"],
                "Both short chains must pass before opening a formal stream")
        if phase in CONFIRMATIONS:
            formal = verify_receipt(root / "formal" / candidate, method, "formal", candidate, final=True)
            require(formal["passed"], "Both original formal chains must pass before confirmation")
    if args_extend:
        first = verify_receipt(root / phase / law, method, phase, law)
        require(not first["passed"] and first["extend_eligible"],
                "The original extension rule is not satisfied")


def run_short(cfg, body, keys, restart_keys, target, directory, law):
    short = cfg["short"]
    for name, n, rngs, previous in (
        ("continuous", short["steps"], keys, None),
        ("restart-continuous", short["steps"], restart_keys, None),
        ("prefix", short["split"], restart_keys, None),
        ("resumed", short["steps"], restart_keys, directory / "prefix.npz"),
    ):
        path = directory / (name + ".npz")
        if not path.is_file():
            sample(target, body, cfg["proposal"], rngs, n, path, previous)
        print(f"{law} {name} {n} steps per chain", flush=True)


def checkpoint_identity(method, phase, law, step, protocol, previous):
    return dict(step=step, law=law, method=method, phase=phase,
                protocol_sha256=protocol, prefix_sha256=previous)


def run_full(cfg, body, keys, target, directory, law, method, phase, extend):
    gates = cfg["formal_gates"]
    n = gates["limit_steps" if extend else "first_steps"]
    steps = range(1536, n + 1, 1536)
    require(steps[-1] == n, "Checkpoint cadence does not match registered budget")
    previous_path = previous_digest = None
    previous_time = 0.
    for step in steps:
        path = directory / f"checkpoint-{step:05d}.npz"
        receipt = path.with_suffix(".json")
        expected = checkpoint_identity(method, phase, law, step, sha(CONFIG), previous_digest)
        if receipt.is_file():
            record = read(receipt)
            require(sha(path) == record["sha256"] and all(record[k] == v for k, v in expected.items()),
                    "Checkpoint identity or previous digest has changed")
        else:
            started = perf_counter()
            if not path.is_file():
                sample(target, body, cfg["proposal"], keys, step, path, previous_path)
            saved = archive(path)
            require(int(saved["next_step"]) == step and saved["theta"].shape == (4, step, 10),
                    "Incomplete checkpoint")
            sampling = float(saved["wall_seconds"])
            resource_unit = 2**30 if sys.platform == "darwin" else 2**20
            record = dict(expected, sha256=sha(path), likelihood_calls=int(saved["likelihood_calls"]),
                          wall_seconds=sampling, segment_wall_seconds=sampling - previous_time,
                          receipt_overhead_seconds=perf_counter() - started,
                          peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / resource_unit)
            atomic_json(receipt, record)
        previous_path, previous_digest = path, record["sha256"]
        previous_time = record["wall_seconds"]
        print(f"{phase} {law} {step}/{n} steps per chain; "
              f"{record['likelihood_calls']} likelihood calls, {previous_time:.2f} s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--law", choices=LAWS, required=True)
    cli.add_argument("--method", choices=METHODS, default="D")
    cli.add_argument("--phase", choices=OPTIONS, required=True)
    cli.add_argument("--extend", action="store_true")
    args = cli.parse_args()
    cfg, streams, rev = register()
    root = args.out / args.method
    authorize(root, args.method, args.phase, args.law, args.extend)
    directory = root / args.phase / args.law
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registered = identity(cfg, rev, streams, args.method, args.phase, args.law)
        registered.update(host=platform.platform(), python=platform.python_version(), numpy=np.__version__)
        stamp(directory / "registration.json", registered)
        target = target_for(cfg, args.method, args.law)
        spec = cfg["proposals"][args.law]
        body = read(Path(spec["path"]))
        require(sha(spec["path"]) == registered["proposal_sha256"]
                and body["observation_sha256"] == target.observation_sha256,
                "Unregistered proposal or fixed observation")
        keys = registered["keys"]
        if args.phase == "short":
            run_short(cfg, body, keys, registered["restart_keys"], target, directory, args.law)
        else:
            run_full(cfg, body, keys, target, directory, args.law, args.method, args.phase, args.extend)


if __name__ == "__main__":
    main()
