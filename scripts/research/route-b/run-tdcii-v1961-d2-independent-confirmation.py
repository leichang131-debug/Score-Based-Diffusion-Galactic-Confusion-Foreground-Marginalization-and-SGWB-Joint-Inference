"""Execute the single frozen D2 synthetic confirmation on registered inputs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v1961-d2-independent-confirmation/protocol.json")
OUT = Path("results/research/route-b/v1961-d2-independent-confirmation")
INITIALIZER = SCRIPTS / "run-tdcii-v1961-d2-initializer-recheck.py"
PIN = "810b448286b26d9454f2a2a5e9dc7851434840e13686ee068217763be67b9ab4"
PHASE = "independent_synthetic_confirmation"
ARMS = ("baseline", "uniform", "reinit")
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")


def require_plan(path):
    require(digest(path) == PIN, "Unregistered confirmation protocol")
    plan = read_json(path)
    require(plan["schema"] == "tdcii-v1961-d2-independent-confirmation-v1" and plan["phase"] == PHASE,
            "Invalid confirmation protocol scope")
    for name, expected in plan["input_sha256"].items():
        require(digest(name) == expected, f"Frozen confirmation input changed: {name}")
    previous = read_json(plan["parent_protocol"])
    signed = read_json(plan["parent_closeout"])
    require(signed["confirmation_size_signed"] and signed["eligible_to_register_separate_confirmation"] and
            signed["all_development_gates_passed"] and signed["full_null_passed"] and
            not signed["synthetic_confirmation_opened"], "No signed independent sizing")
    require(digest(plan["parent_protocol"]) == signed["protocol_sha256"] and
            signed["signed_design"] == plan["signed_design"], "Different signed sizing")
    for name in ("arms", "candidate", "acceptance", "shared_null", "specific_initializer"):
        require(previous[name] == plan[name], f"Frozen candidate, controls, or gate changed: {name}")
    require(plan["restrictions"] == dict(previous["restrictions"], synthetic_confirmation_opened=True),
            "Physical or legacy hold changed")
    design = signed["signed_design"]["design"]
    roster = plan["roster"]
    for key in ("families", "cell_counts", "steps_per_arm", "fit_rows", "held_rows"):
        require(roster[key] == previous["roster"][key], f"Frozen family/optimizer budget changed: {key}")
    require(tuple(plan["arms"]) == ARMS and plan["candidate"] == "reinit" and
            tuple(roster["families"]) == FAMILIES and
            roster["episodes"] == design["episodes"] == 2336 and
            roster["total_updates"] == design["updates"] == 168192 and
            roster["overrides"] == design["counts"] and roster["default_repeats"] == 0 and
            design["minimum_power"] >= plan["acceptance"]["power_target"], "Changed cell counts or admission")
    require(plan["rng"]["root"] != previous["rng"]["root"] and
            plan["rng"]["confirmation"] not in previous["rng"].values() and
            plan["rng"]["workers"] == 3, "Wrong confirmation random role")
    return plan


def exclusions(plan, pilot, load):
    keys, fingerprints = pilot["previous_units"](plan, load)
    for name in plan["disjoint"]["restart_archives"]:
        for panel in read_json(name)["restart"].values():
            keys.add(panel["key"])
            fingerprints.add(panel["fingerprint"])
    return keys, fingerprints


def registered_cells(settings):
    for family in FAMILIES:
        weak = settings["weak_H"] if family in ("sparse_weak", "mixed_weak") else (0.,)
        strong = settings["strong_H"] if family in ("mixed_weak", "strong") else (0.,)
        for index, cell in enumerate(product(settings["overlap_angles"], weak, strong)):
            yield family, index, "|".join(f"{v:.12g}" for v in cell), cell


def registry(plan, settings, keys, fingerprints):
    stream = [plan["rng"]["root"], plan["rng"]["confirmation"]]
    gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream)))
    primary = plan["roster"]["overrides"]
    cells = list(registered_cells(settings))
    require({(f, c) for f in primary for c in primary[f]} == {(f, c) for f, _, c, _ in cells},
            "Signed roster and original grid differ")
    units = []
    all_keys = set(keys)
    for family, index, cell, _ in cells:
        count = primary[family][cell]
        require(type(count) is int and count >= 2, "Invalid allocation")
        for replica in range(count):
            key = int(gen.integers(0, 2**63, dtype=np.int64))
            require(key not in all_keys, "Confirmation key collision")
            all_keys.add(key)
            units.append(dict(ordinal=len(units), family=family, cell=cell,
                              episode_id=f"c1-{family}-{index:03d}-{replica:03d}",
                              replica=replica, episode_seed=key))
    require(len(units) == plan["roster"]["episodes"] and
            Counter(row["family"] for row in units) == plan["roster"]["expected_family_counts"],
            "Confirmation denominator changed")
    return dict(schema="tdcii-v1961-d2-independent-confirmation-registry-v1", protocol_sha256=PIN,
                stream_key=stream, units=units, design=plan["signed_design"]["design"]["design"],
                excluded_prior_keys=len(keys), excluded_prior_fingerprints=len(fingerprints))


def typed_lock(plan, registry_path):
    return dict(protocol=PIN, runner=digest(__file__), phase=PHASE, registry_sha256=digest(registry_path),
                stream_key=[plan["rng"]["root"], plan["rng"]["confirmation"]],
                workers=plan["rng"]["workers"], versions=dict(numpy=np.__version__, torch=torch.__version__),
                restrictions=plan["restrictions"])


def stable_file(path, expected):
    if path.exists():
        require(read_json(path) == expected, f"Restart identity changed: {path.name}")
    else:
        write_json(path, expected)


def packet_identity(lock_sha, unit, fingerprint):
    return dict(lock_sha256=lock_sha, phase=PHASE, ordinal=unit["ordinal"],
                key=unit["episode_seed"], panel=fingerprint)


def worker(args, plan, r8, ops, pilot, expected, denied_panels):
    target = args.out
    lock_path = target / "execution-lock.json"
    lock_sha = digest(lock_path)
    require(read_json(lock_path) == typed_lock(plan, target / "registry.json"), "Invalid worker checkpoint lock")
    require(read_json(target / "registry.json") == expected, "Invalid worker registry")
    cells = {(family, label): cell for family, _, label, cell in registered_cells(ops.cfg["training"])}
    units = expected["units"]
    nworkers = plan["rng"]["workers"]
    require(0 <= args.worker < nworkers, "Unregistered worker")
    start = len(units) * args.worker // nworkers
    stop = len(units) * (args.worker + 1) // nworkers
    used = set(denied_panels)
    for index, unit in enumerate(units[start:stop], start=1):
        file = target / "units" / (unit["episode_id"] + ".json")
        s = process_time()
        panel, cal = ops.prepare(r8["R5"]["make_panel"](
            ops.src, ops.cfg, cells[unit["family"], unit["cell"]], unit["episode_seed"]))
        require(panel.fingerprint not in used, "Within-worker or historic confirmation input collision")
        used.add(panel.fingerprint)
        identity = packet_identity(lock_sha, unit, panel.fingerprint)
        if file.exists():
            packet = read_json(file)
            require(packet["binding"] == identity and
                    all(packet["row"][name] == value for name, value in unit.items()) and
                    packet["row"]["paired_input_sha256"] == panel.fingerprint and
                    tuple(packet["row"]["arms"]) == ARMS, "Changed completed episode")
        else:
            setup = process_time() - s
            arms, costs = {}, {}
            for arm in ARMS:
                s = process_time()
                result = r8["train"](ops, panel, arm, cal, dict(identity, arm=arm))
                require(result["updates"] == plan["roster"]["steps_per_arm"], "Incomplete committed optimizer budget")
                arms[arm] = result
                costs[arm] = process_time() - s
            row = dict(unit, paired_input_sha256=panel.fingerprint, arms=arms,
                       calibration={arm: {k: v for k, v in ops.coefficients(arm, cal).items() if k != "scale"}
                                    for arm in ARMS},
                       cpu_seconds_by_arm=costs, calibration_cpu_seconds=setup,
                       label_probes=pilot["label_probes"](panel))
            partial = file.with_suffix(f".{os.getpid()}.pending")
            with partial.open("w", encoding="utf-8") as stream:
                json.dump(dict(binding=identity, row=row), stream, separators=(",", ":"), allow_nan=False)
            partial.replace(file)
        if index % 100 == 0 or index == stop - start:
            print(f"Confirmation worker {args.worker + 1}/{nworkers} · {index}/{stop - start}", flush=True)


def assemble(args, plan, r8, expected, denied_panels, elapsed):
    target = args.out
    manifest = target / "registry.json"
    lock_file = target / "execution-lock.json"
    lock_sha = digest(lock_file)
    units = expected["units"]
    names = {row["episode_id"] for row in units}
    require({p.stem for p in (target / "units").glob("*.json")} == names, "Incomplete or extraneous run")
    families = {f: [] for f in FAMILIES}
    fingerprints = set(denied_panels)
    costs = []
    updates = 0
    for unit in units:
        result = read_json(target / "units" / (unit["episode_id"] + ".json"))
        row = result["row"]
        fingerprint = row["paired_input_sha256"]
        require(fingerprint not in fingerprints and result["binding"] ==
                packet_identity(lock_sha, unit, fingerprint) and
                all(row[k] == v for k, v in unit.items()) and tuple(row["arms"]) == ARMS,
                "Cross-worker input reuse or corrupted receipt")
        fingerprints.add(fingerprint)
        families[unit["family"]].append(row)
        costs.append(row["calibration_cpu_seconds"] + sum(row["cpu_seconds_by_arm"].values()))
        updates += sum(x["updates"] for x in row["arms"].values())
    require(updates == plan["roster"]["total_updates"], "Wrong full optimizer denominator")
    report = dict(
        phase=PHASE, protocol_sha256=PIN, runner_sha256=digest(__file__),
        registry_sha256=digest(manifest), lock_sha256=lock_sha, stream_key=expected["stream_key"],
        arms=list(ARMS), families=families, episode_counts={f: len(rows) for f, rows in families.items()},
        updates=updates, cpu_seconds=sum(costs), wall_seconds=elapsed,
        restrictions=plan["restrictions"], finish_utc=datetime.now(timezone.utc).isoformat())
    result = target / "confirmation.json.gz"
    pending = target / "confirmation.pending.json.gz"
    r8["SAVE"](pending, report)
    pending.replace(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    plan = require_plan(args.protocol)
    original = runpy.run_path(str(INITIALIZER))
    prior = original["lock_plan"](Path(plan["parent_protocol"]))
    r8, ops, _, _ = original["load_operations"](prior)
    pilot = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-variance-pilot.py"))
    hkeys, hpanels = exclusions(plan, pilot, r8["LOAD"])
    expected = registry(plan, ops.cfg["training"], hkeys, hpanels)
    require(not (args.out / "confirmation.json.gz").exists(), "Confirmation already complete")
    if args.worker is not None:
        worker(args, plan, r8, ops, pilot, expected, hpanels)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "units").mkdir(exist_ok=True)
    registry_path = args.out / "registry.json"
    stable_file(registry_path, expected)
    stable_file(args.out / "execution-lock.json", typed_lock(plan, registry_path))
    print(f"Registered {len(expected['units'])} confirmation inputs with fixed strata and {len(hkeys)} excluded keys",
          flush=True)
    start = perf_counter()
    cmd = [sys.executable, "-B", str(Path(__file__)), "--protocol", str(args.protocol), "--out", str(args.out)]
    jobs = [subprocess.Popen([*cmd, "--worker", str(i)]) for i in range(plan["rng"]["workers"])]
    statuses = [job.wait() for job in jobs]
    require(not any(statuses), f"Confirmation worker failed: {statuses}. Resume only identical registry.")
    assemble(args, plan, r8, expected, hpanels, perf_counter() - start)
    print("Confirmation ledger sealed. Independent acceptance may now start.", flush=True)


if __name__ == "__main__":
    main()
