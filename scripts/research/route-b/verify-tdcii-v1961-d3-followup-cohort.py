#!/usr/bin/env python3
"""Verify D3 follow-up isolation, axes and staged model-facing physical data."""

from fractions import Fraction
from pathlib import Path
import runpy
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
DRIVER = SCRIPTS / "run-tdcii-v1961-d3-followup-cohort.py"
AUDITOR = SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py"
HYBRID = SCRIPTS / "audit-tdcii-v1961-d3-hybrid-axes.py"
DENSE = SCRIPTS / "audit-tdcii-v1961-d3-formal-axes.py"
ENDPOINTS = SCRIPTS / "summarize-tdcii-v1961-d3-axis-execution.py"
PREPARER = SCRIPTS / "prepare-tdcii-v1961-d3-physical.py"
ROLES = ("fit", "selection", "independent_retest")
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def isolate(physical, roster, write):
    audit = runpy.run_path(str(AUDITOR))
    old_plan, old_roster = read(OLD_PLAN), read(OLD / "registry.json")
    old_rows, old_products = audit["verify_new"](old_plan, old_roster["centers"], OLD/"registry.json", OLD)
    audit["verify_new"].__globals__.update(PLAN_SHA256=digest(PLAN), GENERATOR=DRIVER)
    new_rows, products = audit["verify_new"](physical, roster["centers"], COHORT/"registry.json", COHORT)
    development, opened = audit["check_archive"](read(audit["OLD_RUNNER"]))
    counts = audit["disjoint_keyset"](new_rows)
    combined = audit["disjoint_keyset"](development + old_rows + new_rows)
    instruments = [pin for report in (old_products, products) for row in report.values()
                   for pin in row["shared_transformed_stationary_sha256_by_draw"]]
    center_keys = [tuple(row["center_key"]) for row in old_roster["centers"] + roster["centers"]]
    require(len(set(center_keys)) == len(center_keys) == 87 and len(set(instruments)) == len(instruments) == 1392
            and counts["theta"] == 48 and counts["paired"] == 768 and counts["observation"] == 1536,
            "Whole center, source phase, instrument or fine draw identity check failed")
    write(COHORT / "isolation.json", dict(schema="tdcii-v1961-d3-followup-isolation-v1",
                                         protocol_sha256=digest(PLAN), registry_sha256=digest(COHORT/"registry.json"),
                                         generation_sha256=digest(COHORT/"generation.json"),
                                         implementation_sha256=digest(__file__), centers=products,
                                         roles={role: dict(centers=16, pairs=256) for role in ROLES},
                                         new_fingerprints_checked=counts, combined=combined,
                                         previous_d3_centers=39, previous_open_development_a_centers=52,
                                         previous_open_a_counts=opened["counts"],
                                         prior_064_parameters_and_roots_checked=True,
                                         transformed_stationary_realizations_checked=len(instruments),
                                         transformed_scope="New and original D3; archived A checked using innovations and observations",
                                         duplicate_count=0, passed=True, held=physical["held"]))


def axis_policy(roster, write):
    path = COHORT / "axis-policy.json"
    expected = dict(schema="tdcii-v1961-d3-followup-axis-policy-v1", protocol_sha256=digest(PLAN),
                    registry_sha256=digest(COHORT/"registry.json"), implementation_sha256=digest(__file__),
                    fast_anchor_inverse=True, one_limb_anchor=False, dense_pilots=[], prior_projected_roster=[],
                    projected_roster=[r["id"] for r in roster["centers"]], limits=LIMITS,
                    dense_implementation_sha256=digest(DENSE), projected_implementation_sha256=digest(HYBRID),
                    prior_projected_protocol_sha256=digest(OLD_PLAN.with_name("projected-axes-protocol.json")),
                    source_relative_error=0,
                    fallbacks=["fully compensated factor anchor", "original dense two-limb factor and inverse"])
    if not path.exists():
        write(path, expected)
    require(read(path) == expected, "Changed projected numerical policy")
    return path, expected


def axis_interface(roster, write):
    path, policy = axis_policy(roster, write)
    hybrid = runpy.run_path(str(HYBRID))
    hybrid["bind_runner"](policy)
    engine, base = hybrid["FROZEN"], hybrid["BASE"]
    base["build_center"].__globals__["PIN"] = digest(PLAN)
    base["PIN"] = digest(PLAN)
    inherited_axes = base["load_axes"]()
    return path, policy, engine, inherited_axes


def axis_lanes(args, physical, roster, write, launch):
    policy_path, policy, engine, inherited_axes = axis_interface(roster, write)
    if args.worker is None:
        return launch(args, "axes")
    inputs = SimpleNamespace(bank=args.bank, scratch=args.scratch, out=COHORT/"axes", cohort_work=COHORT,
                             cohort=COHORT/"registry.json", proof=policy_path)
    rows = [row for row in roster["centers"] if args.role is None or row["role"] == args.role]
    for row in rows[args.worker::args.workers]:
        name = row["id"]
        path = inputs.out / f"{name}-axes.json"
        packet = path.with_suffix(".npz")
        if path.exists():
            prior = read(path)
            require(prior["registry_sha256"] == policy["registry_sha256"]
                    and prior["payload_sha256"] == digest(packet) and prior["center"] == row,
                    "Existing axis receipt differs from frozen center")
            continue
        require(not packet.exists(), f"Unreceipted axes: {name}")
        engine["run_center"](inputs, inherited_axes, row, physical, policy)


def axes_audit(roster, write):
    out = COHORT/"axes"
    proof, policy, engine, inherited_axes = axis_interface(roster, write)
    args = SimpleNamespace(out=out, cohort_work=COHORT, cohort=COHORT/"registry.json", proof=proof)
    engine["aggregate"](args, inherited_axes, {r["id"]: r for r in roster["centers"]}, policy)
    path = out/"formal-axis-audit.json"
    report = read(path)
    require(report["formal_axis_condition_passed"] and report["terminal_centers"] == 48 and report["axes_passed"] == 12288,
            "Incomplete full-denominator numerical certification")
    check = runpy.run_path(str(ENDPOINTS))
    maxima = {key: 0. for key in LIMITS}
    for name in report["centers"]:
        with np.load(out/f"{name}-axes.npz", allow_pickle=False) as pack:
            local, failed, smallest = check["endpoints"](dict(pack), {k: Fraction(str(v)) for k, v in LIMITS.items()})
        require(not failed and smallest[0] > 0, f"Independent rational reread failed: {name}")
        for key, (value, _, _) in local.items():
            maxima[key] = max(maxima[key], float(value))
    write(out/"independent-bounds.json", dict(schema="tdcii-v1961-d3-followup-axis-reread-v1",
                                             protocol_sha256=digest(PLAN), formal_axis_audit_sha256=digest(path),
                                             numeric_reread_sha256=digest(ENDPOINTS), n_centers=48,
                                             n_axes=12288, observed_max_relative_bounds=maxima, limits=LIMITS,
                                             exact_rational_replay_passed=True))
    feasible = [dict(id=row["id"], role=row["role"], layer=row["layer"], axis_path=str(out/f"{row['id']}-axes.npz"),
                     axis_sha256=report["centers"][row["id"]]["axis_file_sha256"]) for row in roster["centers"]]
    write(COHORT/"feasible-input.json", dict(schema="tdcii-v1961-d3-followup-feasible-input-v1",
                                            protocol_path=str(PLAN), protocol_sha256=digest(PLAN),
                                            registry_path=str(args.cohort), registry_sha256=digest(args.cohort),
                                            formal_axis_audit_path=str(path), formal_axis_audit_sha256=digest(path),
                                            weak_count=64, risk_limit=.0001, centers=feasible))


def authorization(role):
    if role == "fit":
        require(not (ROOT/"fit.json").exists(), "Fit is already immutable")
        return digest(PLAN)
    fit = ROOT/"fit.json"
    require(read(fit)["schema"] == "tdcii-v1961-d3-followup-fit-v1" and read(fit)["role"] == "fit",
            "Immutable fit required to open selection")
    if role == "selection":
        return digest(fit)
    path = ROOT/"selection-lock.json"
    lock = read(path)
    require(lock["schema"] == "tdcii-v1961-d3-followup-selection-lock-v1" and lock["fit_sha256"] == digest(fit)
            and lock["selection_sha256"] == digest(ROOT/"selection.json"), "Retest requires immutable fit and selection")
    return digest(path)


def panel(args, plan, roster, write, launch):
    role = args.role
    access = authorization(role)
    rows = [r for r in roster["centers"] if r["role"] == role]
    require(len(rows) == 16 and read(COHORT/"isolation.json")["passed"], "Physical roles are not isolated")
    audit = read(COHORT/"axes/formal-axis-audit.json")
    require(audit["formal_axis_condition_passed"] and audit["axes_passed"] == 12288,
            "Physical roles are not numerically certified")
    PANEL.mkdir(parents=True, exist_ok=True)
    seed = plan["cohort"]["diagnostic_probe_seed"]
    probe = rng(seed).standard_normal((24, 4740))
    probe /= np.linalg.norm(probe, axis=1, keepdims=True)
    fixed = PANEL/"preparation-lock.json"
    record = dict(schema="tdcii-v1961-d3-followup-panel-lock-v1", protocol_sha256=digest(PLAN),
                  registry_sha256=digest(COHORT/"registry.json"), axis_audit_sha256=digest(COHORT/"axes/formal-axis-audit.json"),
                  isolation_sha256=digest(COHORT/"isolation.json"), probe_seed=seed,
                  probe_array_sha256=array_sha(probe), preparer_sha256=digest(PREPARER),
                  verifier_sha256=digest(__file__), held=plan["held"])
    if not fixed.exists():
        write(fixed, record)
    require(read(fixed) == record, "Frozen physical panel inputs changed")
    start = perf_counter()
    if args.worker is None:
        launch(args, "panel")
        path = PANEL/f"{role}-preparation.json"
        hashes = {r["id"]: digest(PANEL/f"{r['id']}.json") for r in rows}
        if path.exists():
            require(read(path)["centers_sha256"] == hashes, "Immutable panel receipts changed")
        else:
            write(path, dict(schema="tdcii-v1961-d3-followup-panel-role-v1", role=role, panel_lock_sha256=digest(fixed),
                             authorization_sha256=access, centers_sha256=hashes, n_centers=16, n_G_P_pairs=256,
                             wall_seconds=perf_counter()-start, held=plan["held"]))
        return
    creator = runpy.run_path(str(PREPARER))["prepare_one"]
    creator.__globals__.update(ADMISSION=COHORT, PLAN=PLAN)
    for row in rows[args.worker::args.workers]:
        center, wall = creator((row, args.bank, PANEL, probe, digest(fixed), access))
        print(f"{role} {center}: {wall:.2f}s", flush=True)


def dispatch(args, plan, physical, roster, write, launch):
    if args.stage == "isolate":
        isolate(physical, roster, write)
    elif args.stage == "axes":
        axis_lanes(args, physical, roster, write, launch)
    elif args.stage == "axes-audit":
        axes_audit(roster, write)
    elif args.stage == "panel":
        panel(args, plan, roster, write, launch)
    else:
        raise ValueError(f"Unrecognized verification stage: {args.stage}")
