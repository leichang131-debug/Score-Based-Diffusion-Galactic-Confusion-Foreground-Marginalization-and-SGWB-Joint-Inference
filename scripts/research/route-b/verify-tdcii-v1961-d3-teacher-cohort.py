#!/usr/bin/env python3
"""Independently verify one teacher cohort and its role-specific panel."""
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from tdcii_v193_step065_physical import array_sha, digest, read, require, rng

SCRIPTS = Path("scripts/research/route-b")
RESULT = Path("results/research/route-b")
ROOT = RESULT / "v1961-d3-teacher"
COHORT = ROOT / "cohort"
PANEL = ROOT / "panel"
OLD = RESULT / "v1961-d3-admission"
PREVIOUS = RESULT / "v1961-d3-followup/cohort"
PLAN = Path("configs/research/route-b/v1961-d3-teacher/protocol.json")
DRIVER = SCRIPTS / "run-tdcii-v1961-d3-teacher-cohort.py"
AUDITOR = SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py"
HYBRID = SCRIPTS / "audit-tdcii-v1961-d3-hybrid-axes.py"
DENSE = SCRIPTS / "audit-tdcii-v1961-d3-formal-axes.py"
ENDPOINTS = SCRIPTS / "summarize-tdcii-v1961-d3-axis-execution.py"
PREPARER = SCRIPTS / "prepare-tdcii-v1961-d3-physical.py"
ROLES = ("fit", "selection", "independent_retest")
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def archived_keys(root, isolation, audit):
    registry_path = root/"registry.json"
    registry = read(registry_path)
    seal = read(isolation)
    require(seal["registry_sha256"] == digest(registry_path)
            and seal["protocol_sha256"] == registry["protocol_sha256"]
            and (seal.get("identity_duplicates") == 0 or seal.get("duplicate_count") == 0),
            "Historical independent isolation lineage changed")
    require(set(seal["centers"]) == {row["id"] for row in registry["centers"]},
            "Historical center set changed")
    rows, instruments = [], []
    for center in registry["centers"]:
        name = center["id"]
        receipt = root/"centers"/name/"receipt.json"
        pin = seal["centers"][name]
        raw_path = receipt.with_name("observations.npz")
        require(digest(receipt) == pin["receipt_sha256"] and digest(raw_path) == pin["witness_sha256"],
                "Historical source phase, instrument or observation receipt changed")
        packet = read(receipt)
        require(packet["center"] == center and packet["raw_GP_sha256"] == pin["raw_GP_sha256"]
                and len(packet["pairs"]) == 16, "Historical signed receipt does not match the center")
        with np.load(raw_path, allow_pickle=False) as signed:
            raw = signed["raw_GP"]
        require(raw.shape == (2, 16, 4740) and array_sha(raw.transpose(0,2,1)) == pin["raw_GP_sha256"],
                "Historical raw witness does not match signed bytes")
        draws = [dict(keys=p["seed_keys"], latent={"random_phase": p["source_phase"],
                                                  "stationary": p["stationary_innovation"],
                                                  "matched_foreground": p["matched_gaussian"]},
                      observations=dict(G=audit["value_sha"](raw[0,i]), P=audit["value_sha"](raw[1,i]),
                                        paired=audit["value_sha"](raw[:,i])))
                 for i,p in enumerate(packet["pairs"])]
        rows.append(dict(id=name, theta_sha256=audit["value_sha"](center["theta"]), draws=draws))
        instruments.extend(pin["shared_transformed_stationary_sha256_by_draw"])
    require(len(instruments) == 16*len(rows), "Historical transformed stationary denominator changed")
    return rows, instruments


def isolate(role, physical, roster, write):
    audit = runpy.run_path(str(AUDITOR))
    out = COHORT/role
    registry = out/"registry.json"
    audit["verify_new"].__globals__.update(PLAN_SHA256=digest(PLAN), GENERATOR=DRIVER)
    new, products = audit["verify_new"](physical, roster["centers"], registry, out)
    development, opened = audit["check_archive"](read(audit["OLD_RUNNER"]))
    original, original_instrument = archived_keys(OLD, OLD/"isolation.json", audit)
    prior, prior_instrument = archived_keys(PREVIOUS, PREVIOUS/"isolation.json", audit)
    histories = {str(OLD/"isolation.json"): digest(OLD/"isolation.json"),
                 str(PREVIOUS/"isolation.json"): digest(PREVIOUS/"isolation.json"),
                 str(audit["OLD_ROLE_INVENTORY"]): digest(audit["OLD_ROLE_INVENTORY"])}
    previous, realized = [], original_instrument + prior_instrument
    for earlier in ROLES[:ROLES.index(role)]:
        earlier_root = COHORT/earlier
        isolate_path = earlier_root/"isolation.json"
        rows, components = archived_keys(earlier_root, isolate_path, audit)
        previous.extend(rows)
        realized.extend(components)
        histories[str(isolate_path)] = digest(isolate_path)
    realized.extend(pin for data in products.values() for pin in data["shared_transformed_stationary_sha256_by_draw"])
    counts = audit["disjoint_keyset"](new)
    all_counts = audit["disjoint_keyset"](development + original + prior + previous + new)
    require(counts == {"center_id": 16, "theta": 16, "random_key": 768, "stationary": 256,
                       "random_phase": 256, "matched_foreground": 256, "observation": 512, "paired": 256},
            "Incomplete role isolation denominator")
    require(len(realized) == len(set(realized)) and len(previous) == 16*ROLES.index(role),
            "Cross-role duplicate or changed role denominator")
    write(out/"isolation.json", dict(schema="tdcii-v1961-d3-teacher-isolation-v1", role=role,
                                     protocol_sha256=digest(PLAN), registry_sha256=digest(registry),
                                     generation_sha256=digest(out/"generation.json"), histories_sha256=histories,
                                     implementation_sha256=digest(__file__), centers=products, new_fingerprints_checked=counts,
                                     combined=all_counts, previous_d3_centers=len(original)+len(prior),
                                     previous_this_study_centers=len(previous),
                                     previous_open_development_a_centers=len(development), previous_open_a_counts=opened["counts"],
                                     transformed_stationary_realizations_checked=len(realized),
                                     transformed_scope="New role replays and signed D3 transformed stationary archives",
                                     duplicate_count=0, passed=True, held=physical["held"]))
    print(f"{role}: 16 centers and 256 pairs independently isolated", flush=True)


def axis_interface(role, roster, write):
    root = COHORT/role
    path = root/"axis-policy.json"
    engine = runpy.run_path(str(HYBRID))
    proof = dict(schema="tdcii-v1961-d3-teacher-axis-policy-v1", role=role,
                 protocol_sha256=digest(PLAN), registry_sha256=digest(root/"registry.json"),
                 verifier_sha256=digest(__file__), dense_implementation_sha256=digest(DENSE),
                 projected_implementation_sha256=digest(HYBRID),
                 prior_projected_protocol_sha256=digest(engine["FROZEN"]["PROJECTED_PROTOCOL"]),
                 fast_anchor_inverse=True, one_limb_anchor=False, dense_pilots=[], prior_projected_roster=[],
                 projected_roster=[r["id"] for r in roster["centers"]], limits=LIMITS, source_relative_error=0)
    if not path.exists():
        write(path, proof)
    require(read(path) == proof, "Axis runner identity, method or centers changed")
    engine["bind_runner"](proof)
    projected, base = engine["FROZEN"], engine["BASE"]
    base["build_center"].__globals__["PIN"] = base["PIN"] = digest(PLAN)
    return path, proof, projected, base["load_axes"]()


def axes(args, physical, roster, write, launch):
    policy_path, policy, engine, directions = axis_interface(args.role, roster, write)
    if args.worker is None:
        return launch(args, "axes")
    root = COHORT/args.role
    options = SimpleNamespace(bank=args.bank, scratch=args.scratch, out=root/"axes",
                              cohort_work=root, cohort=root/"registry.json", proof=policy_path)
    for row in roster["centers"][args.worker::args.workers]:
        name = row["id"]
        witness = options.out/f"{name}-axes.npz"
        receipt = witness.with_suffix(".json")
        if receipt.exists():
            old = read(receipt)
            require(old["registry_sha256"] == policy["registry_sha256"] and old["center"] == row
                    and old["payload_sha256"] == digest(witness), "Axis receipt changed on resume")
            continue
        require(not witness.exists(), f"Unreceipted axis payload for {name}")
        engine["run_center"](options, directions, row, physical, policy)


def axes_audit(role, roster, opening, write):
    root = COHORT/role
    isolated = root/"isolation.json"
    pin = read(isolated)
    require(pin["passed"] and pin["role"] == role and pin["registry_sha256"] == digest(root/"registry.json"),
            "Independent isolation gate is not signed")
    proof, policy, engine, directions = axis_interface(role, roster, write)
    out = root/"axes"
    options = SimpleNamespace(out=out, cohort_work=root, cohort=root/"registry.json", proof=proof)
    require(len(list(out.glob("*-axes.json"))) == 16, "Axis role still pending")
    # The inherited console message hardcodes its former 39-center denominator.
    with redirect_stdout(StringIO()):
        engine["aggregate"](options, directions, {row["id"]: row for row in roster["centers"]}, policy)
    axis_audit = out/"formal-axis-audit.json"
    summary = read(axis_audit)
    require(summary["formal_axis_condition_passed"] and summary["terminal_centers"] == 16
            and summary["axes_passed"] == 4096, "Incomplete numerical axis certification")
    auditor = runpy.run_path(str(ENDPOINTS))
    gates = {k: Fraction(str(v)) for k, v in LIMITS.items()}
    maxima = {k: 0. for k in LIMITS}
    for name in summary["centers"]:
        with np.load(out/f"{name}-axes.npz", allow_pickle=False) as p:
            local, failures, minimum = auditor["endpoints"](dict(p), gates)
        require(not failures and minimum[0] > 0, f"Rational endpoint reread rejected {name}")
        for k, (value, _, _) in local.items():
            maxima[k] = max(maxima[k], float(value))
    reread = out/"independent-bounds.json"
    write(reread, dict(schema="tdcii-v1961-d3-teacher-axis-reread-v1", role=role,
                       protocol_sha256=digest(PLAN), formal_axis_audit_sha256=digest(axis_audit),
                       numerical_reread_sha256=digest(ENDPOINTS), n_centers=16, n_axes=4096,
                       observed_max_relative_bounds=maxima, limits=LIMITS, exact_rational_replay_passed=True))
    roles = [dict(id=r["id"], role=r["role"], layer=r["layer"],
                  axis_path=str(out/f"{r['id']}-axes.npz"), axis_sha256=summary["centers"][r["id"]]["axis_file_sha256"])
             for r in roster["centers"]]
    write(root/"feasible-input.json", dict(schema="tdcii-v1961-d3-teacher-feasible-input-v1", role=role,
                                           protocol_path=str(PLAN), protocol_sha256=digest(PLAN),
                                           registry_path=str(options.cohort), registry_sha256=digest(options.cohort),
                                           formal_axis_audit_path=str(axis_audit), formal_axis_audit_sha256=digest(axis_audit),
                                           isolation_path=str(isolated), isolation_sha256=digest(isolated),
                                           authorization_path=str(opening), authorization_sha256=digest(opening),
                                           independent_axis_audit_sha256=digest(reread),
                                           weak_count=64, risk_limit=.0001, centers=roles))
    print(f"{role}: 4096/4096 axes passed at 16/16 centers. Maxima {maxima}", flush=True)


def panel(args, plan, roster, authority, write, launch):
    role, role_root = args.role, COHORT/args.role
    pins = read(role_root/"feasible-input.json")
    require(pins["role"] == role and pins["registry_sha256"] == digest(role_root/"registry.json")
            and pins["isolation_sha256"] == digest(role_root/"isolation.json")
            and pins["formal_axis_audit_sha256"] == digest(role_root/"axes/formal-axis-audit.json"),
            "Panel requires admitted role axes and isolation")
    PANEL.mkdir(parents=True, exist_ok=True)
    seed = plan["cohort"]["diagnostic_probe_seed"]
    probes = rng(seed).standard_normal((24, 4740))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    lock = PANEL/"preparation-lock.json"
    record = dict(schema="tdcii-v1961-d3-teacher-panel-lock-v1", protocol_sha256=digest(PLAN),
                  probe_seed=seed, probe_array_sha256=array_sha(probes), verifier_sha256=digest(__file__),
                  preparer_sha256=digest(PREPARER), held=plan["held"])
    if not lock.exists():
        write(lock, record)
    require(read(lock) == record, "Panel probe or dependency changed")
    access = digest(authority)
    start = perf_counter()
    if args.worker is None:
        launch(args, "panel")
        receipts = {r["id"]: digest(PANEL/f"{r['id']}.json") for r in roster["centers"]}
        path = PANEL/f"{role}-preparation.json"
        if path.exists():
            require(read(path)["centers_sha256"] == receipts, "Finished panel changed")
        else:
            write(path, dict(schema="tdcii-v1961-d3-teacher-panel-role-v1", role=role,
                             panel_lock_sha256=digest(lock), authorization_sha256=access,
                             centers_sha256=receipts, n_centers=16, n_G_P_pairs=256,
                             wall_seconds=perf_counter()-start, held=plan["held"]))
        return
    prepare = runpy.run_path(str(PREPARER))["prepare_one"]
    prepare.__globals__.update(ADMISSION=role_root, PLAN=PLAN)
    for row in roster["centers"][args.worker::args.workers]:
        name, wall = prepare((row, args.bank, PANEL, probes, digest(lock), access))
        print(f"{role} {name}: {wall:.2f}s", flush=True)


def dispatch(args, plan, physical, roster, authority, write, launch):
    if args.stage == "isolate":
        isolate(args.role, physical, roster, write)
    elif args.stage == "axes":
        axes(args, physical, roster, write, launch)
    elif args.stage == "axes-audit":
        axes_audit(args.role, roster, authority, write)
    elif args.stage == "panel":
        panel(args, plan, roster, authority, write, launch)
    else:
        raise ValueError(f"Unknown certification stage {args.stage}")
