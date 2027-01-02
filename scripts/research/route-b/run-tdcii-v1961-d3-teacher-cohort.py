#!/usr/bin/env python3
"""Open and certify only the currently authorized D3 teacher development role."""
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
ROOT = RESULT / "v1961-d3-teacher"
COHORT = ROOT / "cohort"
OLD = RESULT / "v1961-d3-admission"
PREVIOUS = RESULT / "v1961-d3-followup/cohort"
PLAN = Path("configs/research/route-b/v1961-d3-teacher/protocol.json")
PREVIOUS_PLAN = Path("configs/research/route-b/v1961-d3-followup/protocol.json")
OLD_PLAN = Path("configs/research/route-b/v1961-d3-admission/protocol.json")
PLAN_SHA = "48c2af725609fb916e9df947f7f4e23dda65cc73fd405190ce8cfede45da77c2"
DRIVER = SCRIPTS / "run-tdcii-v1961-d3-teacher-cohort.py"
RUNNER = SCRIPTS / "run-tdcii-v1961-d3-cohort.py"
AUDITOR = SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py"
NUMERIC = SCRIPTS / "verify-tdcii-v1961-d3-teacher-cohort.py"
ROLES = ("fit", "selection", "independent_retest")
ROOTS = dict(zip(ROLES, (1961637101, 1961637103, 1961637107), strict=True))
FOCAL = {"acc_prior_face": 6, "acc_ast_overlap": 0, "high_acc_extreme_low_ast": 0}
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def utc():
    return datetime.now(timezone.utc).isoformat()


def plan_inputs():
    require(digest(PLAN) == PLAN_SHA, "Frozen teacher protocol changed")
    plan, old, prior = read(PLAN), read(OLD_PLAN), read(PREVIOUS_PLAN)
    cfg = plan["cohort"]
    require(cfg["role_roots"] == ROOTS and tuple(cfg["role_order"]) == ROLES
            and cfg["focal_split_fields"] == FOCAL and cfg["diagnostic_probe_seed"] == 1961637131
            and cfg["identifier_prefix"] == "d3t-" and cfg["centers_per_role"] == cfg["draws_per_center"] == 16
            and cfg["draw_block_size"] == 8 and cfg["total_centers"] == 48 and cfg["total_gp_pairs"] == 768
            and cfg["root_roles"] == old["root_roles"] and all(plan["held"].values()), "Changed physical cohort")
    require(cfg["focal_oms_balance"] == {"parameter_index": 1, "bounds": [3.,17.], "midpoint": 10.,
                                         "fit": "same", "selection": "opposite", "independent_retest": "same"},
            "Changed focal OMS allocation")
    for protocol in (old, prior, plan):
        require(all(protocol["numerical"][k] == v for k, v in LIMITS.items())
                and protocol["numerical"]["source_error"] == 0, "Original numerical gates differ")
        for file, checksum in protocol["input_sha256"].items():
            require(digest(file) == checksum, f"Frozen predecessor input changed: {file}")
    previous = set(old["role_roots"].values()) | set(prior["cohort"]["role_roots"].values())
    require(previous.isdisjoint(ROOTS.values()) and cfg["diagnostic_probe_seed"] not in previous | set(ROOTS.values()),
            "Old D3 random namespace repeated")
    isolation = runpy.run_path(str(AUDITOR))
    isolation["check_plan_roots"](ROOTS, cfg["root_roles"], read(isolation["OLD_RUNNER"]))
    return plan, dict(old, role_roots=ROOTS, centers_per_role=16, total_centers=16, total_gp_pairs=256)


def authority(role, model_facing=False):
    if role == "fit" or (role == "selection" and not model_facing):
        return PLAN
    fit = ROOT / "fit.json"
    require(fit.is_file(), "A completed immutable fit is required to open this role")
    entry = read(fit)
    require(entry["schema"] == "tdcii-v1961-d3-teacher-fit-v1" and entry["role"] == "fit"
            and entry["protocol_sha256"] == PLAN_SHA, "Fit changed")
    if role == "selection":
        return fit
    lock = ROOT / "selection-lock.json"
    require(lock.is_file(), "Independent retest is sealed pending a qualified selection lock")
    selected = read(lock)
    require(selected["schema"] == "tdcii-v1961-d3-teacher-selection-lock-v1"
            and bool(selected["locked_candidate"]) and selected["candidate_passed_both_seeds"] is True
            and selected["fit_sha256"] == digest(fit) and selected["selection_sha256"] == digest(ROOT/"selection.json"),
            "Independent retest is sealed without qualified locked candidate")
    selection = read(ROOT/"selection.json")
    require(selection["role"] == "selection" and selection["protocol_sha256"] == PLAN_SHA
            and selection["locked_candidate"] == selected["locked_candidate"] and selection["passed"] is True
            and selected["model_states"] == entry["model_states"], "Qualified selection or model identities changed")
    return lock


def registry(role, plan, physical, opening, write, create=False):
    cfg = plan["cohort"]
    boxes = [np.asarray(item["bounds"], dtype=float) for item in physical["center_layers"]]
    audit = runpy.run_path(str(AUDITOR))
    sources = [OLD/"registry.json", PREVIOUS/"registry.json", audit["OLD_MODEL"],
               RESULT/"v193-step065a/development-a-registry.json"]
    sources += [COHORT/r/"registry.json" for r in ROLES[:ROLES.index(role)]]
    seen = {audit["value_sha"](row["theta"]) for src in sources for row in read(src)["centers"]}
    references = {str(src): digest(src) for src in sources}
    role_index = ROLES.index(role)
    rows = []
    for layer_number, item in enumerate(physical["center_layers"]):
        layer = item["id"]
        for local in range(2 if layer in FOCAL else 1):
            box = boxes[layer_number].copy()
            half, oms_half = "whole", "whole"
            if layer in FOCAL:
                axis = FOCAL[layer]
                oms = (local + role_index) % 2
                box[axis, 1-local] = box[axis].mean()
                box[1, 1-oms] = cfg["focal_oms_balance"]["midpoint"]
                half, oms_half = ("lower", "upper")[local], ("lower", "upper")[oms]
            ordinal = 16 * role_index + len(rows)
            key = [cfg["role_roots"][role], cfg["root_roles"]["center"], ordinal]
            gen = rng(*key)
            for attempt in range(1, 1001):
                theta = gen.uniform(*box.T)
                if not any(np.all((theta >= prior[:, 0]) & (theta <= prior[:, 1])) for prior in boxes[:layer_number]):
                    break
            else:
                raise ValueError(f"No eligible parameter draw for {role}/{layer}/{half}")
            pin = audit["value_sha"](theta)
            require(pin not in seen, "Repeated complete parameter vector")
            seen.add(pin)
            rows.append(dict(id=f"d3t-{ordinal:03d}", role=role, ordinal=ordinal, layer=layer, focal_half=half,
                             oms_half=oms_half, theta=theta.tolist(), theta_sha256=array_sha(theta),
                             box_draw_attempts=attempt, center_key=key))
    den = Counter(r["layer"] for r in rows)
    require(len(rows) == 16 and len(den) == 13 and all(n == (2 if k in FOCAL else 1) for k, n in den.items()),
            "Changed within-role strata")
    expected = dict(schema="tdcii-v1961-d3-teacher-registry-v1", protocol_sha256=PLAN_SHA,
                    role=role, authorization_path=str(opening), authorization_sha256=digest(opening),
                    predecessor_parameter_sha256=references, driver_sha256=digest(DRIVER),
                    centers=rows, role_roots=ROOTS, draws_per_center=16, draw_block_size=8,
                    sealed_streams=physical["sealed_streams"], held=physical["held"])
    path = COHORT / role / "registry.json"
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, dict(expected, registration_utc=utc()))
    received = read(path)
    require({k: v for k, v in received.items() if k != "registration_utc"} == expected,
            "Changed role registry or first eligible parameter draw")
    return received


def launch(args, stage):
    call = [sys.executable, "-B", str(DRIVER), stage, "--role", args.role, "--bank", str(args.bank),
            "--workers", str(args.workers), "--scratch", str(args.scratch)]
    codes = [child.wait() for child in [subprocess.Popen([*call, "--worker", str(i)]) for i in range(args.workers)]]
    require(not any(codes), f"{stage} lanes failed: {codes}")


def draw(args, physical, roster, original):
    directory = COHORT / args.role
    pin = directory/"bank-recheck.json"
    if args.worker is not None:
        ledger = read(pin)
        require(ledger["verified_artifacts"] == 738 and ledger["protocol_sha256"] == PLAN_SHA
                and ledger["bank_manifest_sha256"] == digest(args.bank/"source-bank.json"),
                "Verified rebuilt source bank required")
        original["execute"].__globals__.update(PIN=PLAN_SHA, __file__=str(DRIVER))
        return original["execute"](SimpleNamespace(bank=args.bank, out=directory, workers=args.workers,
                                                   worker=args.worker), physical, roster)
    write = original["write"]
    if not pin.exists():
        original["bank_check"].__globals__["PIN"] = PLAN_SHA
        write(pin, original["bank_check"](args.bank, physical))
    start = perf_counter()
    launch(args, "draw")
    receipts = {row["id"]: directory/"centers"/row["id"]/"receipt.json" for row in roster["centers"]}
    fingerprints = {name: digest(path) for name, path in receipts.items()}
    ledger = directory/"generation.json"
    if ledger.exists():
        require(read(ledger)["center_receipts_sha256"] == fingerprints, "Observation receipts changed on resume")
    else:
        write(ledger, dict(schema="tdcii-v1961-d3-teacher-generation-v1", protocol_sha256=PLAN_SHA,
                           registry_sha256=digest(directory/"registry.json"), role=args.role,
                           authorization_sha256=roster["authorization_sha256"], centers=len(receipts), pairs=256,
                           center_receipts_sha256=fingerprints, wall_seconds=perf_counter()-start,
                           cpu_seconds=sum(read(p)["cpu_seconds"] for p in receipts.values()), held=physical["held"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("register", "draw", "isolate", "axes", "axes-audit", "panel"))
    cli.add_argument("--role", choices=ROLES, required=True)
    cli.add_argument("--bank", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--worker", type=int)
    cli.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    args = cli.parse_args()
    require(all(os.environ.get(name) == "1" for name in
                ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
            "Use frozen single-thread BLAS")
    require(args.worker is None or 0 <= args.worker < args.workers, "Worker outside role lanes")
    require(args.bank is not None or args.stage not in ("draw", "axes", "panel"), "Rebuilt source bank required")
    plan, physical = plan_inputs()
    opening = authority(args.role)
    model_authority = authority(args.role, model_facing=True) if args.stage == "panel" else opening
    if args.role == "fit" and args.stage in ("register", "draw", "axes", "panel"):
        require(not (ROOT/"fit.json").exists(), "Fit is already immutable")
    original = runpy.run_path(str(RUNNER))
    write = original["write"]
    roster = registry(args.role, plan, physical, opening, write, create=args.stage == "register")
    if args.stage == "register":
        print(f"Registered 16 {args.role} centers before observations.", flush=True)
    elif args.stage == "draw":
        draw(args, physical, roster, original)
    else:
        runpy.run_path(str(NUMERIC))["dispatch"](args, plan, physical, roster, model_authority, write, launch)


if __name__ == "__main__":
    main()
