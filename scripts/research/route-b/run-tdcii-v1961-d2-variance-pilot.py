"""Run only the frozen stratified synthetic development pilot with per-unit restart."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import runpy
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json

SCRIPTS = Path("scripts/research/route-b")
PIN = "4f45e18b6c0ba59d55435c15af4e44811befe338ba661a9790af5f6c9327e7de"
PHASE = "variance_development"


def previous_units(plan, load):
    keys, panels = set(), set()
    for path in plan["disjoint"]["development_archives"]:
        rows = (load(path) if path.endswith(".gz") else read_json(path))["families"]
        for family in rows.values():
            for row in family:
                keys.add(row["episode_seed"])
                panels.add(row["paired_input_sha256"])
    for kind, path in plan["disjoint"]["engineering_archives"]:
        if kind == "panels":
            records = read_json(path)["panels"].values()
            keys.update(r["key"] for r in records)
        else:
            require(kind == "rows", "Unknown archive")
            records = load(path)
            keys.update(row["seed"] for row in records)
        panels.update(row["panel"] for row in records)
    return keys, panels


def roster(plan, settings):
    rules = plan["roster"]
    stream = [plan["rng"]["root"], plan["rng"]["development"]]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream)))
    for family in rules["families"]:
        weak = settings["weak_H"] if family in {"sparse_weak", "mixed_weak"} else (0.,)
        strong = settings["strong_H"] if family in {"mixed_weak", "strong"} else (0.,)
        cells = list(product(settings["overlap_angles"], weak, strong))
        require(len(cells) == rules["cell_counts"][family], f"Original {family} cell count changed")
        overrides = rules["overrides"].get(family, {})
        cell_names = ["|".join(f"{x:.12g}" for x in cell) for cell in cells]
        require(set(overrides) <= set(cell_names), f"Unknown {family} oversight cell")
        for index, (cell, cell_name) in enumerate(zip(cells, cell_names, strict=True)):
            for replica in range(overrides.get(cell_name, rules["default_repeats"])):
                entry = dict(episode_id=f"{family}-{index:03d}-{replica:02d}",
                             cell=cell_name, replica=replica,
                             episode_seed=int(rng.integers(0, 2**63, dtype=np.int64)))
                yield family, cell, entry


def label_probes(panel):
    mask = panel.masks["weak"]
    labels = panel.truth.flatten(1).numpy()[:, mask]
    fit, held = labels[:panel.readout.start], labels[panel.readout]
    held_features = panel.features[panel.readout].numpy()
    features = panel.features[:panel.readout.start].numpy()
    den = np.square(held).sum(1)
    deviation = np.linalg.norm(held - fit.mean(0), axis=1)
    return dict(weak_held_label_norm_squared=den.tolist(),
                weak_fit_label_norm_squared=np.square(fit).sum(1).tolist(),
                weak_label_floor=1e-12,
                weak_held_fit_distance=(deviation / np.sqrt(np.maximum(den, 1e-12))).tolist(),
                held_features_outside_fit_box=np.sum(
                    (held_features < features.min(0)) | (held_features > features.max(0)), axis=1
                ).tolist())


def stage(args, plan, r8, cfg, ops):
    rules = plan["roster"]
    out, arms = args.out, plan["arms"]
    start_cpu, start_wall = process_time(), perf_counter()
    seed_pair = [plan["rng"]["root"], plan["rng"]["development"]]
    lock_data = dict(protocol=PIN, runner=digest(__file__), stream_key=seed_pair,
                     versions=dict(numpy=np.__version__, torch=torch.__version__),
                     restrictions=plan["restrictions"])
    lock = out / "execution-lock.json"
    if lock.exists():
        require(read_json(lock) == lock_data, "Restart lock differs")
    else:
        write_json(lock, lock_data)
    lock_sha = digest(lock)
    units = list(roster(plan, cfg["training"]))
    require(len(units) == rules["episodes"] and
            dict(Counter(family for family, _, _ in units)) == rules["expected_family_counts"],
            "Wrong pilot denominator")
    archives_keys, used_panels = previous_units(plan, r8["LOAD"])
    keys = {r["episode_seed"] for _, _, r in units}
    # Generate all keys before training to reject an accidental collision regardless of resume.
    require(len(keys) == len(units) and not keys & archives_keys, "Reused synthetic episode key")
    parts = out / "units"
    parts.mkdir(exist_ok=True)
    roster_ids = {r["episode_id"] for _, _, r in units}
    require(all(p.stem in roster_ids for p in parts.glob("*.json")), "Unregistered pilot checkpoint")
    families = {name: [] for name in rules["families"]}
    obs = 0
    for family, cell, entry in units:
        seed = entry["episode_seed"]
        part = parts / f"{entry['episode_id']}.json"
        stamp = process_time()
        panel, cal = ops.prepare(r8["R5"]["make_panel"](ops.src, cfg, cell, seed))
        require(panel.fingerprint not in used_panels, "Reused observation fingerprint")
        used_panels.add(panel.fingerprint)
        binding = dict(lock=lock_sha, phase=PHASE, key=seed, panel=panel.fingerprint)
        if part.exists():
            packet = read_json(part)
            row = packet["row"]
            require(packet["binding"] == binding and all(row[k] == v for k, v in entry.items())
                    and row["paired_input_sha256"] == panel.fingerprint
                    and list(row["arms"]) == arms, "Invalid resume unit")
        else:
            setup_cpu = process_time() - stamp
            checkpoints = {}
            costs = {}
            for arm in arms:
                stamp = process_time()
                value = r8["train"](ops, panel, arm, cal, dict(binding, arm=arm))
                require(value["updates"] == rules["steps_per_arm"], "Wrong update count")
                checkpoints[arm] = value
                costs[arm] = process_time() - stamp
            row = dict(entry, paired_input_sha256=panel.fingerprint,
                       calibration={a: {k: v for k, v in ops.coefficients(a, cal).items() if k != "scale"}
                                    for a in arms},
                       arms=checkpoints, cpu_seconds_by_arm=costs, calibration_cpu_seconds=setup_cpu,
                       label_probes=label_probes(panel))
            partial = part.with_suffix(".pending")
            with partial.open("w", encoding="utf-8") as stream:
                json.dump(dict(binding=binding, row=row), stream, separators=(",", ":"), allow_nan=False)
            partial.replace(part)
        families[family].append(row)
        obs += 1
        if obs % 50 == 0:
            print(f"D2 variance pilot {obs}/{len(units)}", flush=True)
    updates = sum(value["updates"] for rows in families.values() for row in rows
                  for value in row["arms"].values())
    require(updates == rules["total_updates"], "Update denominator")
    measured = sum(row["calibration_cpu_seconds"]+sum(row["cpu_seconds_by_arm"].values())
                   for rows in families.values() for row in rows)
    report = dict(phase=PHASE, protocol_sha256=PIN, runner_sha256=lock_data["runner"],
                  lock_sha256=lock_sha, stream_key=seed_pair, arms=arms, families=families,
                  episode_counts={f: len(rows) for f, rows in families.items()},
                  updates=updates, cpu_seconds=measured, assembly_cpu_seconds=process_time()-start_cpu,
                  wall_seconds=perf_counter()-start_wall, restrictions=plan["restrictions"],
                  finish_utc=datetime.now(timezone.utc).isoformat())
    r8["SAVE"](out / "development.json.gz", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(digest(args.protocol) == PIN, "Wrong variance protocol")
    plan = read_json(args.protocol)
    for path, expected in plan["inputs_sha256"].items():
        require(digest(path) == expected, f"Frozen attachment changed: {path}")
    require(not plan["sizing"]["independent_confirmation_authorized"] and
            not plan["restrictions"]["synthetic_confirmation_opened"], "Wrong execution phase")
    require(plan["arms"] == ["baseline", "uniform", "reinit"], "Unregistered training arm")
    r8 = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-round8.py"))
    sub = read_json(plan["original_d2_protocol"])
    old_gate = read_json(plan["original_parent_protocol"])["acceptance"]
    for k in ("weak_improvement_min", "alpha", "planned_effect_fraction", "power_target"):
        require(old_gate[k] == plan["acceptance"][k], "Modified original acceptance")
    prior = read_json(r8["PRIOR"])
    cfg = deepcopy(r8["R6"]["bindings"]["inputs"]())
    require(cfg["training"]["fit_centers_per_episode"] == plan["roster"]["fit_rows"] and
            cfg["training"]["test_centers_per_episode"] == plan["roster"]["held_rows"] and
            cfg["adam"]["updates"] == plan["roster"]["steps_per_arm"], "R8 model budget changed")
    evidence = read_json("results/research/route-b/v1961-d2-round8/d2/decision.json")
    require("reinit" in evidence["shadow_eligible"] and evidence["engineering_passed"],
            "Inherited R8 engineering release missing")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ops = r8["Operations"](r8["R5"]["sources"](), cfg, prior["loss"], sub)
    args.out.mkdir(parents=True, exist_ok=True)
    require(not (args.out / "development.json.gz").exists(), "Development already completed")
    stage(args, plan, r8, cfg, ops)


if __name__ == "__main__":
    main()
