#!/usr/bin/env python3
"""Run the frozen independent D3 follow-up cohorts and physical endpoint proofs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from tdcii_v193_step065_physical import array_sha, digest, read, require, rng

SCRIPTS = Path("scripts/research/route-b")
RESULT = Path("results/research/route-b")
ROOT = RESULT / "v1961-d3-followup"
COHORT = ROOT / "cohort"
PANEL = ROOT / "panel"
OLD = RESULT / "v1961-d3-admission"
PLAN = Path("configs/research/route-b/v1961-d3-followup/protocol.json")
OLD_PLAN = Path("configs/research/route-b/v1961-d3-admission/protocol.json")
DRIVER = Path(__file__)
RUNNER = SCRIPTS / "run-tdcii-v1961-d3-cohort.py"
AUDITOR = SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py"
HYBRID = SCRIPTS / "audit-tdcii-v1961-d3-hybrid-axes.py"
DENSE = SCRIPTS / "audit-tdcii-v1961-d3-formal-axes.py"
PROJECTED = SCRIPTS / "audit-tdcii-v1961-d3-projected-axes.py"
ENDPOINTS = SCRIPTS / "summarize-tdcii-v1961-d3-axis-execution.py"
PREPARER = SCRIPTS / "prepare-tdcii-v1961-d3-physical.py"
ROLES = ("fit", "selection", "independent_retest")
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def read_plan():
    plan, old = read(PLAN), read(OLD_PLAN)
    design = plan["cohort"]
    require(tuple(design["role_order"]) == ROLES and design["centers_per_role"] == design["draws_per_center"] == 16
            and design["draw_block_size"] == 8 and design["total_centers"] == 48 and design["total_gp_pairs"] == 768
            and design["focal_split_fields"] == {"acc_prior_face": 6, "acc_ast_overlap": 0,
                                                "high_acc_extreme_low_ast": 0}
            and design["root_roles"] == old["root_roles"] and all(plan["held"].values()),
            "Changed registered follow-up cohort")
    require(all(old["numerical"][key] == limit for key, limit in LIMITS.items())
            and old["numerical"]["source_error"] == 0, "Original axis gates changed")
    for cache in (old["input_sha256"], plan["input_sha256"]):
        for name, expected in cache.items():
            require(digest(name) == expected, f"Frozen input changed: {name}")
    aud = runpy.run_path(str(AUDITOR))
    historical = read(aud["OLD_RUNNER"])
    roots = design["role_roots"]
    aud["check_plan_roots"](roots, old["root_roles"], historical)
    require(set(roots) == set(ROLES) and set(roots.values()).isdisjoint(old["role_roots"].values())
            and design["diagnostic_probe_seed"] not in set(roots.values()) | set(old["role_roots"].values())
            | {19616131, historical["physical_runner"]["tail_projection_root"]}
            | set(historical["physical_runner"]["stream_roots"].values()), "Reused or reserved stream root")
    physical = dict(old, role_roots=roots, centers_per_role=16, total_centers=48, total_gp_pairs=768)
    return plan, physical


def register(plan, physical, write, create=False):
    design = plan["cohort"]
    layers = physical["center_layers"]
    boxes = [np.asarray(rule["bounds"], dtype=float) for rule in layers]
    aud = runpy.run_path(str(AUDITOR))
    comparison = [OLD/"registry.json", aud["OLD_MODEL"], RESULT/"v193-step065a/development-a-registry.json"]
    seen = {aud["value_sha"](r["theta"]) for path in comparison for r in read(path)["centers"]}
    rows = []
    for role in ROLES:
        for index, layer in enumerate(layers):
            name = layer["id"]
            field = design["focal_split_fields"].get(name)
            for half in (("lower", "upper") if field is not None else ("whole",)):
                box = boxes[index].copy()
                if field is not None:
                    box[field, 1 if half == "lower" else 0] = box[field].mean()
                key = [design["role_roots"][role], design["root_roles"]["center"], len(rows)]
                generator = rng(*key)
                for attempt in range(1, 1001):
                    theta = generator.uniform(*box.T)
                    if not any(np.all((theta >= b[:, 0]) & (theta <= b[:, 1])) for b in boxes[:index]):
                        break
                else:
                    raise ValueError(f"Empty focal selection after 1000 draws: {role}, {name}, {half}")
                identity = aud["value_sha"](theta)
                require(identity not in seen, "Reused parameter identity")
                seen.add(identity)
                rows.append(dict(id=f"{design['identifier_prefix']}{len(rows):03d}", ordinal=len(rows), role=role,
                                 layer=name, focal_half=half, theta=theta.tolist(), theta_sha256=array_sha(theta),
                                 box_draw_attempts=attempt, center_key=key))
    require(Counter(row["role"] for row in rows) == dict.fromkeys(ROLES, 16), "Incomplete registered design")
    pins = {str(path): digest(path) for path in [PLAN, OLD_PLAN, RUNNER, AUDITOR, HYBRID, PROJECTED, DENSE,
                                                PREPARER, ENDPOINTS, *comparison]}
    expected = dict(schema="tdcii-v1961-d3-followup-registry-v1", protocol_sha256=digest(PLAN),
                    frozen_inputs=pins, centers=rows, role_roots=design["role_roots"], draws_per_center=16,
                    draw_block_size=8, sealed_streams=physical["sealed_streams"], held=physical["held"])
    path = COHORT / "registry.json"
    if create:
        COHORT.mkdir(parents=True, exist_ok=True)
        write(path, dict(expected, registration_utc=datetime.now(timezone.utc).isoformat()))
    saved = read(path)
    require({k: v for k, v in saved.items() if k != "registration_utc"} == expected, "Frozen roster or draw changed")
    return saved


def launch(args, stage):
    command = [sys.executable, "-B", str(DRIVER), stage, "--bank", str(args.bank),
               "--workers", str(args.workers), "--scratch", str(args.scratch)]
    if args.role:
        command += ["--role", args.role]
    jobs = [subprocess.Popen([*command, "--worker", str(i)]) for i in range(args.workers)]
    statuses = [job.wait() for job in jobs]
    require(not any(statuses), f"Follow-up {stage} lane failure: {statuses}")


def draw(args, physical, roster, original):
    path = COHORT / "bank-recheck.json"
    write = original["write"]
    if args.worker is not None:
        receipt = read(path)
        require(receipt["verified_artifacts"] == 738 and receipt["protocol_sha256"] == digest(PLAN)
                and receipt["bank_manifest_sha256"] == digest(args.bank/"source-bank.json"),
                "Rebuilt bank lacks a current custody receipt")
        original["execute"].__globals__.update(PIN=digest(PLAN), __file__=str(DRIVER))
        return original["execute"](SimpleNamespace(bank=args.bank, out=COHORT, workers=args.workers,
                                                   worker=args.worker), physical, roster)
    if not path.exists():
        original["bank_check"].__globals__["PIN"] = digest(PLAN)
        write(path, original["bank_check"](args.bank, physical))
    start = perf_counter()
    launch(args, "draw")
    records = {row["id"]: COHORT/"centers"/row["id"]/"receipt.json" for row in roster["centers"]}
    hashes = {name: digest(path) for name, path in records.items()}
    ledger = COHORT/"generation.json"
    if ledger.exists():
        require(read(ledger)["center_receipts_sha256"] == hashes, "Finished observation ledger changed")
    else:
        write(ledger, dict(schema="tdcii-v1961-d3-followup-observations-v1", protocol_sha256=digest(PLAN),
                           registry_sha256=digest(COHORT/"registry.json"), centers=len(records), pairs=768,
                           center_receipts_sha256=hashes, wall_seconds=perf_counter()-start,
                           cpu_seconds=sum(read(r)["cpu_seconds"] for r in records.values()), held=physical["held"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "draw", "isolate", "axes", "axes-audit", "panel"))
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    for setting in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(setting) == "1", f"Must set {setting}=1")
    require(args.worker is None or 0 <= args.worker < args.workers, "Worker outside frozen lanes")
    require(args.bank is not None or args.stage not in ("draw", "axes", "panel"), "Supply rebuilt bank")
    require(args.stage != "panel" or args.role is not None, "Specify authorized panel role")
    plan, physical = read_plan()
    original = runpy.run_path(str(RUNNER))
    write = original["write"]
    roster = register(plan, physical, write, create=args.stage == "register")
    if args.stage == "draw":
        draw(args, physical, roster, original)
    elif args.stage != "register":
        followup = runpy.run_path(str(SCRIPTS/"verify-tdcii-v1961-d3-followup-cohort.py"))
        followup["dispatch"](args, plan, physical, roster, write, launch)
    else:
        print("Registered 48 development centers before observations.", flush=True)


if __name__ == "__main__":
    main()
