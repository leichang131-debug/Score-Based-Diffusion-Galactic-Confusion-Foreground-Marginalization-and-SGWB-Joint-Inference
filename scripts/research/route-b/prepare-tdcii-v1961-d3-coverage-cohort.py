#!/usr/bin/env python3
"""Stage independent fixed-axis D3 coverage cohorts and certify their physical data."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
from fractions import Fraction
from io import StringIO
from pathlib import Path
import os
import runpy
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from tdcii_v193_step065_physical import array_sha, digest, read, require, rng


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b")
ROOT = RESULTS / "v1961-d3-coverage"
COHORT = ROOT / "cohort"
PANEL = ROOT / "panel"
PLAN = CONFIG / "v1961-d3-coverage/protocol.json"
PLAN_SHA = "2067ad852fab14de41f64aa526b9383e144d91c12f2f3053a82d5074314fef46"
DRIVER = SCRIPTS / "prepare-tdcii-v1961-d3-coverage-cohort.py"
SELECTION_EVALUATOR = SCRIPTS / "audit-tdcii-v1961-d3-coverage.py"
COLLECTION = SCRIPTS / "run-tdcii-v1961-d3-cohort.py"
ISOLATION = SCRIPTS / "audit-tdcii-v1961-d3-formal-isolation.py"
ARCHIVE_READER = SCRIPTS / "verify-tdcii-v1961-d3-teacher-cohort.py"
HYBRID = SCRIPTS / "audit-tdcii-v1961-d3-hybrid-axes.py"
PROJECTED = SCRIPTS / "audit-tdcii-v1961-d3-projected-axes.py"
DENSE = SCRIPTS / "audit-tdcii-v1961-d3-formal-axes.py"
ENDPOINTS = SCRIPTS / "summarize-tdcii-v1961-d3-axis-execution.py"
PREPARER = SCRIPTS / "prepare-tdcii-v1961-d3-physical.py"
OLD_PLAN = CONFIG / "v1961-d3-admission/protocol.json"
TEACHER = RESULTS / "v1961-d3-teacher/cohort"
OLD_MASK = TEACHER / "fit/joint-feasible-token.json"
EXECUTION = ROOT / "execution-lock.json"
ARCHIVES = (
    RESULTS / "v1961-d3-admission",
    RESULTS / "v1961-d3-followup/cohort",
    TEACHER / "fit",
    TEACHER / "selection",
)
ROLES = ("fit", "fit_targeted", "selection", "independent_retest")
FIT_ROLES = ROLES[:2]
ROLE_ROOTS = dict(zip(ROLES, (1961643101, 1961643103, 1961643105, 1961643107), strict=True))
CENTERS = 22
DRAWS = 16
AXES = 256
REFERENCE_CELLS = ((0,0),(0,0),(1,1),(1,1))
CROSSED_CELLS = ((0,0),(0,1),(1,0),(1,1))
FOCAL_SPLITS = {"acc_prior_face": 6, "acc_ast_overlap": 0, "high_acc_extreme_low_ast": 0}
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def schemas(name):
    return f"tdcii-v1961-d3-coverage-{name}-v1"


def read_plan():
    require(digest(PLAN) == PLAN_SHA, "Frozen D3 coverage protocol changed")
    plan, old = read(PLAN), read(OLD_PLAN)
    cohort = plan["cohort"]
    require(plan["schema"] == "tdcii-v1961-d3-coverage-v1" and tuple(cohort["role_order"]) == ROLES
            and cohort["role_roots"] == ROLE_ROOTS and cohort["root_roles"] == old["root_roles"]
            and cohort["centers_per_role"] == CENTERS and cohort["draws_per_center"] == DRAWS
            and cohort["draw_block_size"] == 8 and cohort["total_centers"] == CENTERS*len(ROLES)
            and cohort["total_gp_pairs"] == CENTERS*DRAWS*len(ROLES)
            and cohort["identifier_prefix"] == "d3c-" and cohort["focal_split_fields"] == FOCAL_SPLITS
            and cohort["diagnostic_probe_seed"] == 1961643131 and all(plan["held"].values()),
            "The frozen coverage design changed")
    for name, p in ((str(OLD_PLAN), old), (str(PLAN), plan)):
        require(p["numerical"]["source_error"] == 0 and all(p["numerical"][k] == v for k, v in LIMITS.items()),
                f"Original endpoint allowances changed in {name}")
        for file, pin in p["input_sha256"].items():
            require(digest(file) == pin, f"Frozen dependency changed: {file}")
    mask = read(OLD_MASK)
    require(plan["input_sha256"][str(OLD_MASK)] == digest(OLD_MASK) and mask["role"] == "fit"
            and mask["fully_passed"] and len(set(mask["weak_axes"])) == 64
            and all(0 <= i < AXES for i in mask["weak_axes"]), "Original certified weak-axis mask cannot be verified")
    historical = runpy.run_path(str(ISOLATION))
    historical["check_plan_roots"]({r: ROLE_ROOTS[r] for r in ("fit","selection","independent_retest")},
                                   cohort["root_roles"], read(historical["OLD_RUNNER"]))
    earlier_roots = {v for p in ARCHIVES for v in read(p/"registry.json")["role_roots"].values()}
    other = read(historical["OLD_RUNNER"])["physical_runner"]
    closed = earlier_roots | set(other["stream_roots"].values()) | {other["tail_projection_root"]}
    train = read(historical["OLD_MODEL"])["training"]
    closed |= {train["center_root"], train["data_root"], *train["seeds"]}
    new = list(ROLE_ROOTS.values()) + [cohort["diagnostic_probe_seed"]]
    require(len(new) == len(set(new)) and all(historical["uint32"](i) for i in new)
            and not set(new)&closed, "Previously used or sealed physical stream root")
    physical = dict(old, role_roots=ROLE_ROOTS, centers_per_role=CENTERS,
                    total_centers=CENTERS, total_gp_pairs=CENTERS*DRAWS)
    return plan, physical


def execution_pin(plan):
    require(EXECUTION.is_file(), "Freeze scientific implementation before opening any physical role")
    lock = read(EXECUTION)
    require(lock["schema"] == schemas("execution") and lock["protocol_sha256"] == PLAN_SHA
            and lock["held"] == plan["held"], "Frozen physical execution scope changed")
    files = lock["input_sha256"]
    for filename, pin in files.items():
        require(digest(filename) == pin, f"Frozen execution dependency changed: {filename}")
    require(str(DRIVER) in files and str(SELECTION_EVALUATOR) in files,
            "Incomplete frozen executor identities")
    return digest(EXECUTION)


def authority(role):
    if role in FIT_ROLES:
        return PLAN
    fit = ROOT/"fit.json"
    require(fit.is_file(), "A completed immutable fit is required")
    fitted = read(fit)
    require(fitted["schema"] == schemas("fit") and fitted["role"] == "fit"
            and fitted["protocol_sha256"] == PLAN_SHA and fitted["execution_lock_sha256"] == digest(EXECUTION)
            and fitted["held"] == read(PLAN)["held"], "Fit receipt differs from the frozen run")
    if role == "selection":
        return fit
    lock = ROOT/"selection-lock.json"
    require(lock.is_file(), "Independent retest is sealed until a qualified selection lock")
    locked = read(lock)
    candidate = locked["locked_candidate"]
    selection_path = ROOT/"selection.json"
    require(locked["schema"] == schemas("selection-lock") and locked["protocol_sha256"] == PLAN_SHA
            and locked["held"] == fitted["held"] and bool(candidate)
            and locked["candidate_passed_both_seeds"] is True and locked["independent_retest_authorized"] is True
            and locked["fit_sha256"] == digest(fit)
            and locked["selection_sha256"] == digest(selection_path)
            and locked["model_states"] == fitted["model_states"], "Independent retest has no verified qualified lock")
    require(read(EXECUTION)["input_sha256"][str(SELECTION_EVALUATOR)] == digest(SELECTION_EVALUATOR),
            "Independent selection evaluator changed")
    chosen = read(selection_path)
    require(chosen["schema"] == schemas("role") and chosen["role"] == "selection"
            and chosen["protocol_sha256"] == PLAN_SHA and chosen["authorization_sha256"] == digest(fit)
            and chosen["fit_sha256"] == digest(fit)
            and chosen["locked_candidate"] == candidate and chosen["passed"] is True
            and chosen["held"] == fitted["held"] and chosen["summary"][candidate]["passed"] is True, "Qualified selection or lock identity changed")
    return lock


def split_box(parent, layer, idx, role, coverage):
    box = parent.copy()
    if layer not in FOCAL_SPLITS:
        return box, dict(focal_half="whole", oms_half="whole", ast_slope_band="whole", sound_log_amplitude_band="whole")
    layout = REFERENCE_CELLS if role == "fit" else CROSSED_CELLS
    primary, oms = layout[idx]
    axis = FOCAL_SPLITS[layer]
    box[axis, 1-primary] = box[axis].mean()
    box[1, 1-oms] = box[1].mean()
    tags = dict(focal_half=("lower","upper")[primary], oms_half=("lower","upper")[oms],
                ast_slope_band="whole", sound_log_amplitude_band="whole")
    if layer == "high_acc_extreme_low_ast" and role != "fit":
        sb, wb = coverage["high_acc_cells"][role][idx]
        for coordinate, band, name, collection in ((7, sb, "ast_slope_band", "ast_slope"),
                                                    (8, wb, "sound_log_amplitude_band", "sound_log_amplitude")):
            limits = coverage["high_acc_bands"][collection][band]
            require(box[coordinate,0] <= limits[0] < limits[1] <= box[coordinate,1],
                    f"Targeted {name} is outside its inherited box")
            box[coordinate] = limits
            tags[name] = ("low","mid")[band]
    return box, tags


def validate_coverage(coverage):
    require(coverage["layouts"] == {"reference":"fit","targeted":"fit_targeted"}
            and coverage["common_weak_mask"] == str(OLD_MASK), "Wrong recorded coverage layouts or common weak mask")
    require(coverage["high_acc_bands"] == {"ast_slope": [[-.4,.25],[.25,1.0]],
                                             "sound_log_amplitude": [[-12.55,-12.15],[-12.15,-11.5]]},
            "Coverage support was changed")
    require(coverage["high_acc_cells"] == {"fit_targeted": [[0,0],[1,1],[1,0],[0,1]],
                                             "selection": [[1,0],[0,1],[0,0],[1,1]],
                                             "independent_retest": [[0,1],[1,0],[1,1],[0,0]]},
            "Targeted support must cover each AST slope and sound amplitude combination")


def role_registry(role, plan, physical, origin, write, create=False):
    coverage = plan["coverage"]
    validate_coverage(coverage)
    boxes = [np.asarray(r["bounds"], dtype=float) for r in physical["center_layers"]]
    audit = runpy.run_path(str(ISOLATION))
    prior = [directory/"registry.json" for directory in ARCHIVES]
    prior += [audit["OLD_MODEL"], RESULTS/"v193-step065a/development-a-registry.json"]
    prior += [COHORT/r/"registry.json" for r in ROLES[:ROLES.index(role)]]
    canonical = audit["value_sha"]
    seen = {canonical(row["theta"]) for path in prior for row in read(path)["centers"]}
    rows = []
    for i, layer in enumerate(physical["center_layers"]):
        name = layer["id"]
        for cell in range(4 if name in FOCAL_SPLITS else 1):
            box, tags = split_box(boxes[i], name, cell, role, coverage)
            ordinal = CENTERS * ROLES.index(role) + len(rows)
            key = [ROLE_ROOTS[role], physical["root_roles"]["center"], ordinal]
            generator = rng(*key)
            for tries in range(1, 1001):
                theta = generator.uniform(*box.T)
                if not any(np.all((theta >= prior_box[:,0]) & (theta <= prior_box[:,1]))
                           for prior_box in boxes[:i]):
                    break
            else:
                raise ValueError(f"No first matching draw in {role}/{name}/{cell}")
            identity = canonical(theta)
            require(identity not in seen, "Parameter center is duplicated")
            seen.add(identity)
            rows.append(dict(id=f"d3c-{ordinal:03d}", role=role, ordinal=ordinal, layer=name, cell_index=cell,
                             **tags, theta=theta.tolist(), theta_sha256=array_sha(theta),
                             box_draw_attempts=tries, center_key=key))
    counts = Counter(row["layer"] for row in rows)
    require(len(rows) == CENTERS and len(counts) == 13
            and all(count == (4 if key in FOCAL_SPLITS else 1) for key,count in counts.items()),
            "Incorrect whole-center role denominator")
    protocol_sha = digest(PLAN)
    expected = dict(schema=schemas("registry"), protocol_sha256=protocol_sha, role=role,
                    execution_lock_sha256=execution_pin(plan),
                    authorization_path=str(origin), authorization_sha256=digest(origin),
                    predecessor_parameter_sha256={str(path): digest(path) for path in prior},
                    driver_sha256=digest(DRIVER), centers=rows, role_roots=ROLE_ROOTS,
                    draws_per_center=DRAWS, draw_block_size=8, sealed_streams=physical["sealed_streams"],
                    held=physical["held"])
    path = COHORT/role/"registry.json"
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, dict(expected, registration_utc=datetime.now(timezone.utc).isoformat()))
    actual = read(path)
    require({k:v for k,v in actual.items() if k != "registration_utc"} == expected,
            "Registry is inconsistent with its frozen first-match rule")
    return actual


def launch(args, stage):
    call = [sys.executable, "-B", str(DRIVER), stage, "--role", args.role, "--bank", str(args.bank),
            "--workers", str(args.workers), "--scratch", str(args.scratch)]
    jobs = [subprocess.Popen([*call, "--worker", str(i)]) for i in range(args.workers)]
    status = [child.wait() for child in jobs]
    require(not any(status), f"{stage} worker failures: {status}")


def observations(args, physical, registry, original):
    directory = COHORT/args.role
    pin = directory/"bank-recheck.json"
    protocol_sha = digest(PLAN)
    if args.worker is not None:
        bank = read(pin)
        require(bank["verified_artifacts"] == 738 and bank["protocol_sha256"] == protocol_sha
                and bank["bank_manifest_sha256"] == digest(args.bank/"source-bank.json"),
                "Run the rebuilt bank integrity check before drawing")
        original["execute"].__globals__.update(PIN=protocol_sha, __file__=str(DRIVER))
        return original["execute"](SimpleNamespace(bank=args.bank, out=directory, workers=args.workers,
                                                   worker=args.worker), physical, registry)
    write = original["write"]
    if not pin.exists():
        original["bank_check"].__globals__["PIN"] = protocol_sha
        write(pin, original["bank_check"](args.bank, physical))
    started = perf_counter()
    launch(args, "draw")
    receipt_paths = {row["id"]: directory/"centers"/row["id"]/"receipt.json" for row in registry["centers"]}
    fingerprints = {key: digest(path) for key,path in receipt_paths.items()}
    ledger = directory/"generation.json"
    if ledger.is_file():
        require(read(ledger)["center_receipts_sha256"] == fingerprints, "Draw results changed on resume")
    else:
        write(ledger, dict(schema=schemas("generation"), role=args.role, protocol_sha256=protocol_sha,
                           registry_sha256=digest(directory/"registry.json"), centers=CENTERS, pairs=CENTERS*DRAWS,
                           authorization_sha256=registry["authorization_sha256"],
                           center_receipts_sha256=fingerprints, held=physical["held"],
                           wall_seconds=perf_counter()-started,
                           cpu_seconds=sum(read(path)["cpu_seconds"] for path in receipt_paths.values())))


def isolate(role, physical, registry, write):
    audit = runpy.run_path(str(ISOLATION))
    archive = runpy.run_path(str(ARCHIVE_READER))["archived_keys"]
    root, protocol_sha = COHORT/role, digest(PLAN)
    audit["verify_new"].__globals__.update(PLAN_SHA256=protocol_sha, GENERATOR=DRIVER)
    new, products = audit["verify_new"](physical, registry["centers"], root/"registry.json", root)
    holdouts, old_summary = audit["check_archive"](read(audit["OLD_RUNNER"]))
    matched, transforms = [], []
    histories = {str(audit["OLD_ROLE_INVENTORY"]): digest(audit["OLD_ROLE_INVENTORY"])}
    earlier = [COHORT/r for r in ROLES[:ROLES.index(role)]]
    initial_close = read(ARCHIVES[0]/"closeout.json")["input_receipts_sha256"]
    follow_close = read(ARCHIVES[1].parent/"closeout.json")["evidence_sha256"]
    teacher_close = read(TEACHER.parent/"closeout.json")["evidence_sha256"]
    prior_isolation = (initial_close[str(ARCHIVES[0]/"isolation.json")], follow_close["isolation"],
                       teacher_close["fit_isolation"], teacher_close["selection_isolation"])
    for base, pin in zip(ARCHIVES, prior_isolation, strict=True):
        require(digest(base/"isolation.json") == pin, f"Previously independently certified isolation changed: {base}")
    for base in (*ARCHIVES, *earlier):
        path = base/"isolation.json"
        rows, stationary = archive(base, path, audit)
        matched.extend(rows)
        transforms.extend(stationary)
        histories[str(path)] = digest(path)
    transforms.extend(h for data in products.values() for h in data["shared_transformed_stationary_sha256_by_draw"])
    own = audit["disjoint_keyset"](new)
    combined = audit["disjoint_keyset"](holdouts + matched + new)
    n_pairs = CENTERS*DRAWS
    require(own == dict(center_id=CENTERS, theta=CENTERS, random_key=n_pairs*3, stationary=n_pairs,
                        random_phase=n_pairs, matched_foreground=n_pairs, observation=n_pairs*2,paired=n_pairs)
            and len(holdouts) == 52 and len(matched) == 119+CENTERS*len(earlier)
            and len(transforms) == len(set(transforms)),
            "Cross-role or historical disjointness check failed")
    write(root/"isolation.json", dict(schema=schemas("isolation"), role=role, protocol_sha256=protocol_sha,
                                      registry_sha256=digest(root/"registry.json"),
                                      generation_sha256=digest(root/"generation.json"), histories_sha256=histories,
                                      implementation_sha256=digest(DRIVER), centers=products,
                                      new_fingerprints_checked=own, combined=combined,
                                      previous_d3_centers=119, previous_this_study_centers=CENTERS*len(earlier),
                                      previous_open_development_a_centers=len(holdouts),
                                      previous_open_a_counts=old_summary["counts"],
                                      transformed_stationary_realizations_checked=len(transforms),
                                      transformed_scope="Current role replay and previously signed open D3 archives",
                                      duplicate_count=0, passed=True, held=physical["held"]))
    print(f"{role}: {CENTERS} registered centers and {n_pairs} observation pairs passed isolation", flush=True)


def axis_interface(role, registry, write):
    root = COHORT/role
    policy_path = root/"axis-policy.json"
    inherited = runpy.run_path(str(HYBRID))
    engine, base = inherited["FROZEN"], inherited["BASE"]
    protocol_sha = digest(PLAN)
    policy = dict(schema=schemas("axis-policy"), role=role, protocol_sha256=protocol_sha,
                  registry_sha256=digest(root/"registry.json"), verifier_sha256=digest(DRIVER),
                  dense_implementation_sha256=digest(DENSE), projected_implementation_sha256=digest(HYBRID),
                  prior_projected_protocol_sha256=digest(engine["PROJECTED_PROTOCOL"]),
                  fast_anchor_inverse=True, one_limb_anchor=False, dense_pilots=[], prior_projected_roster=[],
                  projected_roster=[r["id"] for r in registry["centers"]], limits=LIMITS, source_relative_error=0)
    if not policy_path.exists():
        write(policy_path, policy)
    require(read(policy_path) == policy, "Changed role, implementation, chart or proof limits")
    inherited["bind_runner"](policy)
    base["build_center"].__globals__["PIN"] = base["PIN"] = protocol_sha
    return policy_path, policy, engine, base["load_axes"]()


def axes(args, physical, registry, write):
    path, policy, numerical, directions = axis_interface(args.role, registry, write)
    if args.worker is None:
        return launch(args, "axes")
    root = COHORT/args.role
    options = SimpleNamespace(bank=args.bank, scratch=args.scratch, out=root/"axes", cohort_work=root,
                              cohort=root/"registry.json", proof=path)
    for row in registry["centers"][args.worker::args.workers]:
        center = row["id"]
        payload = options.out/f"{center}-axes.npz"
        sidecar = payload.with_suffix(".json")
        if sidecar.exists():
            rec = read(sidecar)
            require(rec["registry_sha256"] == policy["registry_sha256"] and rec["center"] == row
                    and rec["payload_sha256"] == digest(payload), "Axis receipt differs on resume")
        else:
            require(not payload.exists(), f"Unreceipted axis payload for {center}")
            numerical["run_center"](options, directions, row, physical, policy)


def axes_audit(role, registry, opening, write):
    root = COHORT/role
    isolation = root/"isolation.json"
    certificate = read(isolation)
    registry_path = root/"registry.json"
    require(certificate["passed"] and certificate["role"] == role
            and certificate["registry_sha256"] == digest(registry_path), "Independent isolation is not signed")
    path, policy, numerical, directions = axis_interface(role, registry, write)
    folder = root/"axes"
    require(len(list(folder.glob("*-axes.json"))) == CENTERS, "Role axis denominator is still open")
    options = SimpleNamespace(out=folder, cohort_work=root, cohort=registry_path, proof=path)
    with redirect_stdout(StringIO()):
        numerical["aggregate"](options, directions, {r["id"]:r for r in registry["centers"]}, policy)
    audit_path = folder/"formal-axis-audit.json"
    closed = read(audit_path)
    n_axes = CENTERS*AXES
    require(closed["terminal_centers"] == CENTERS and closed["axes_passed"] == n_axes
            and closed["formal_axis_condition_passed"], "Role axis bounds did not all pass")
    verifier = runpy.run_path(str(ENDPOINTS))
    thresholds = {key: Fraction(str(v)) for key,v in LIMITS.items()}
    maxima = dict.fromkeys(LIMITS,0.)
    for center in closed["centers"]:
        with np.load(folder/f"{center}-axes.npz",allow_pickle=False) as packet:
            comparison, errors, smallest = verifier["endpoints"](dict(packet), thresholds)
        require(not errors and smallest[0] > 0, f"Independent rational endpoint bounds failed: {center}")
        for name,(value,_,_) in comparison.items():
            maxima[name] = max(maxima[name],float(value))
    rerun = folder/"independent-bounds.json"
    write(rerun, dict(schema=schemas("axis-reread"), role=role, protocol_sha256=digest(PLAN),
                      formal_axis_audit_sha256=digest(audit_path), numerical_reread_sha256=digest(ENDPOINTS),
                      n_centers=CENTERS, n_axes=n_axes, observed_max_relative_bounds=maxima, limits=LIMITS,
                      exact_rational_replay_passed=True))
    declared = [dict(id=r["id"], role=r["role"], layer=r["layer"], axis_path=str(folder/f"{r['id']}-axes.npz"),
                     axis_sha256=closed["centers"][r["id"]]["axis_file_sha256"]) for r in registry["centers"]]
    write(root/"feasible-input.json", dict(schema=schemas("feasible-input"), role=role,
                                           protocol_path=str(PLAN), protocol_sha256=digest(PLAN),
                                           registry_path=str(registry_path), registry_sha256=digest(registry_path),
                                           formal_axis_audit_path=str(audit_path), formal_axis_audit_sha256=digest(audit_path),
                                           isolation_path=str(isolation), isolation_sha256=digest(isolation),
                                           authorization_path=str(opening), authorization_sha256=digest(opening),
                                           independent_axis_audit_sha256=digest(rerun), weak_count=64, risk_limit=.0001,
                                           weak_axis_source_path=str(OLD_MASK), weak_axis_source_sha256=digest(OLD_MASK),
                                           centers=declared))
    print(f"{role}: {n_axes}/{n_axes} certified axes at {CENTERS} centers. Maxima {maxima}", flush=True)


def panel(args, plan, registry, access, write):
    role = args.role
    source = COHORT/role
    manifest = read(source/"feasible-input.json")
    require(manifest["role"] == role and manifest["protocol_sha256"] == digest(PLAN)
            and manifest["registry_sha256"] == digest(source/"registry.json")
            and manifest["isolation_sha256"] == digest(source/"isolation.json")
            and manifest["formal_axis_audit_sha256"] == digest(source/"axes/formal-axis-audit.json"),
            "Role needs complete certified physical inputs")
    PANEL.mkdir(parents=True, exist_ok=True)
    seed = plan["cohort"]["diagnostic_probe_seed"]
    probes = rng(seed).standard_normal((24,4740))
    probes /= np.linalg.norm(probes,axis=1,keepdims=True)
    lock_path = PANEL/"preparation-lock.json"
    lock = dict(schema=schemas("panel-lock"), protocol_sha256=digest(PLAN), probe_seed=seed,
                probe_array_sha256=array_sha(probes), verifier_sha256=digest(DRIVER),
                preparer_sha256=digest(PREPARER), held=plan["held"])
    if not lock_path.exists():
        write(lock_path,lock)
    require(read(lock_path) == lock, "Model-facing probe frame changed")
    authorized, lock_sha = digest(access), digest(lock_path)
    started = perf_counter()
    if args.worker is None:
        launch(args, "panel")
        center_pins = {r["id"]: digest(PANEL/f"{r['id']}.json") for r in registry["centers"]}
        output = PANEL/f"{role}-preparation.json"
        if output.exists():
            require(read(output)["centers_sha256"] == center_pins, "Finished role panel changed")
        else:
            write(output, dict(schema=schemas("panel-role"), role=role, panel_lock_sha256=lock_sha,
                               authorization_sha256=authorized, centers_sha256=center_pins, n_centers=CENTERS,
                               n_G_P_pairs=CENTERS*DRAWS, wall_seconds=perf_counter()-started, held=plan["held"]))
        return
    prepare = runpy.run_path(str(PREPARER))["prepare_one"]
    prepare.__globals__.update(ADMISSION=source, PLAN=PLAN)
    for row in registry["centers"][args.worker::args.workers]:
        name, wall = prepare((row,args.bank,PANEL,probes,lock_sha,authorized))
        print(f"{role} {name}: {wall:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "draw", "isolate", "axes", "axes-audit", "panel"))
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1,5), default=4)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    args = parser.parse_args()
    require(all(os.environ.get(key) == "1" for key in
                ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")),
            "Use frozen single-thread BLAS")
    require(args.worker is None or 0 <= args.worker < args.workers, "Unexpected worker lane")
    require(args.bank is not None or args.stage not in ("draw","axes","panel"), "Supply verified rebuilt bank")
    plan, physical = read_plan()
    execution_pin(plan)
    opening = authority(args.role)
    if args.role in FIT_ROLES and args.stage in ("register","draw","axes","panel"):
        require(not (ROOT/"fit.json").exists(), "Fit outputs are already locked")
    original = runpy.run_path(str(COLLECTION))
    write = original["write"]
    registry = role_registry(args.role, plan, physical, opening, write, create=args.stage == "register")
    if args.stage == "register":
        print(f"{args.role}: {CENTERS} centers registered", flush=True)
    elif args.stage == "draw":
        observations(args, physical, registry, original)
    elif args.stage == "isolate":
        isolate(args.role, physical, registry, write)
    elif args.stage == "axes":
        axes(args, physical, registry, write)
    elif args.stage == "axes-audit":
        axes_audit(args.role,registry,opening,write)
    else:
        panel(args,plan,registry,opening,write)


if __name__ == "__main__":
    main()
