"""Replay the two R8 engineering panels on distinct pre-existing random-role draws."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json

RULES_SHA = "865fe161810403e2b988273f8f9553d0fe2df3ab5d7892504e01a13a6cccf1a9"
R8_PATH = Path(__file__).with_name("run-tdcii-v1961-d2-round8.py")
R8 = runpy.run_path(str(R8_PATH))
R5, R6 = R8["R5"], R8["R6"]
ARMS = R8["ARMS"]


def fingerprint(run):
    data = json.dumps(run["guard_and_axis_block_trace"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(state=run["terminal_sha256"], trace=sha256(data.encode()).hexdigest())


def realized_static(ops, panel, match, arm):
    n = ops.cfg["training"]["fit_centers_per_episode"]
    label = panel.truth[:n].flatten(1).numpy()
    z = np.maximum(np.sum(label**2, axis=1), 1e-12)
    method = arm if arm == "uniform" else "stratified_symmetric"
    weights = panel.fit_q[method].numpy()
    scale = np.asarray(match["scale"])
    coefficient = z[:, None] * weights * scale
    if arm != "uniform":
        weak = panel.masks["weak"]
        local = np.maximum(np.sum(label[:, weak]**2, axis=1), 1e-12)
        max_hinge = ops.rules["weak_negative_factor"]
        # The R6/R7 certificate uses the local weak block; strong and other
        # weights stay in the full chart. Preserve the larger signed coefficient
        # even when the masked exact-null loss uses just its positive side.
        coefficient[:, weak] = local[:, None] * weights[:, weak] * scale[weak] * max_hinge
    return float(coefficient.max())


def panels(args, ops, lock, rules):
    rng = R5["rng"](ops.cfg, "engineering")
    draws = [int(rng.integers(0, 2**63, dtype=np.int64)) for _ in range(2)]
    results, rejected = {}, []
    for name, cell in (("mixed", (.49, 3e-7, .16)), ("strong", (.2, 0., .04))):
        seed = draws[rules["engine_draw_indices"][name]]
        panel, cal = ops.prepare(R5["make_panel"](ops.src, ops.cfg, cell, seed))
        entries, cost = {}, {}
        for arm in ARMS:
            t = process_time()
            weights = ops.coefficients(arm, cal)
            checkpoint = args.scratch / f"{name}-{arm}.pt"
            binding = dict(engineering_supplement=RULES_SHA, lock=lock, arm=arm, key=seed,
                           panel=panel.fingerprint, calibration=weights)
            run = R8["train"](ops, panel, arm, cal, binding, checkpoint, args.resume)
            entries[arm] = dict(run=run, fingerprints=fingerprint(run),
                                maximum_static_coefficient=0. if arm == "baseline" else realized_static(ops, panel, weights, arm))
            cost[arm] = process_time() - t
            if args.resume:
                for field, wrong in (("arm", f"wrong-{arm}"), ("key", seed + 1)):
                    try:
                        R8["train"](ops, panel, arm, cal, dict(binding, **{field:wrong}), checkpoint, True)
                    except ValueError as exc:
                        require(str(exc) == "Wrong R8 checkpoint binding", "Unexpected negative-test failure")
                        rejected.append([name, arm, field])
                    else:
                        raise AssertionError("Wrong checkpoint identity accepted")
        results[name] = dict(key=seed, panel=panel.fingerprint, arms=entries, cpu_seconds_by_arm=cost)
    return results, rejected


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("appendix", "protocol", "parent", "primary", "out", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=name != "scratch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    start, wall = process_time(), perf_counter()
    require(digest(args.appendix) == RULES_SHA, "Engineering supplement protocol changed")
    rules = read_json(args.appendix)
    require(digest(args.protocol) == rules["d2_protocol_sha256"] == R8["PIN"], "R8 protocol changed")
    spec = read_json(args.protocol)
    primary_lock = read_json(args.primary / "execution-lock.json")
    require(primary_lock["parent"] == spec["parent_protocol_sha256"] == digest(args.parent)
            and primary_lock["runner"] == digest(R8_PATH) and primary_lock["streams"] == spec["streams"],
            "Supplement differs from primary bound implementation")
    require(digest(R8["PRIOR"]) == spec["round7_protocol_sha256"], "R7 protocol changed")
    require(rules["engine_draw_indices"] == {"mixed":0,"strong":1}, "Not the first two admitted engineering draws")
    cfg = deepcopy(R6["bindings"]["inputs"]())
    cfg["streams"] = spec["streams"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ops = R8["Operations"](R5["sources"](), cfg, read_json(R8["PRIOR"])["loss"], spec)
    lock = digest(args.primary / "execution-lock.json")
    if args.resume:
        direct, negative = panels(args, ops, lock, rules)
        write_json(args.scratch / "resumed.json", dict(panels=direct, negative_tests=negative))
        return
    original = read_json(args.primary / "engineering.json")
    require(original["passed"], "Primary recovery failed")
    with TemporaryDirectory(prefix="tdcii-r8-key-supplement-") as folder:
        args.scratch = Path(folder)
        direct, _ = panels(args, ops, lock, rules)
        command = [sys.executable, "-B", str(Path(__file__).resolve())]
        for name in ("appendix", "protocol", "parent", "primary", "out", "scratch"):
            command.extend([f"--{name}", str(getattr(args, name))])
        subprocess.run([*command, "--resume"], check=True)
        replay = read_json(args.scratch / "resumed.json")
    results = {}
    failed, statics = [], []
    for name, panel in direct.items():
        source = replay["panels"][name]
        require((panel["key"], panel["panel"]) == (source["key"], source["panel"]),
                "Checkpoint panel changed in fresh process")
        values = {}
        for arm, row in panel["arms"].items():
            matching = source["arms"][arm] == row
            old = original["panels"][name]["arms"][arm]
            matching_old_mixed = name != "mixed" or (row["run"] == old)
            coefficient = row["maximum_static_coefficient"]
            statics.append(coefficient)
            ok = (matching and matching_old_mixed and 0. <= coefficient <= .25
                  and row["run"]["guards_passed"] and row["run"]["updates"] == 24)
            if not ok:
                failed.append([name, arm])
            values[arm] = dict(row, fresh_process_fingerprints=source["arms"][arm]["fingerprints"],
                               fresh_process_exact=matching, original_mixed_exact=matching_old_mixed if name == "mixed" else None)
        results[name] = dict(panel, arms=values, replay_cpu_seconds_by_arm=source["cpu_seconds_by_arm"])
    mixed, strong = (results[name] for name in ("mixed", "strong"))
    negative = replay["negative_tests"]
    require(len(negative) == len({tuple(x) for x in negative}) == 24, "Missing altered key or arm rejection")
    require(mixed["key"] == original["panels"]["mixed"]["key"] and mixed["panel"] == original["panels"]["mixed"]["panel"]
            and strong["key"] != mixed["key"] and strong["key"] != original["panels"]["strong"]["key"]
            and strong["panel"] != mixed["panel"], "Supplement did not repair the engineering-key provenance")
    data = dict(appendix_sha256=RULES_SHA, program_sha256=digest(__file__), primary_runner_sha256=digest(R8_PATH),
                primary_execution_lock_sha256=lock, primary_engineering_sha256=digest(args.primary / "engineering.json"),
                checkpoint_step=rules["checkpoint_step"], stream=[cfg["streams"]["root"],cfg["streams"]["engineering"]],
                draw_indices=rules["engine_draw_indices"], panels=results, negative_tests=negative, passed=not failed,
                failures=failed, maximum_static_coefficient=max(statics), new_development_opened=False,
                new_confirmation_opened=False, new_physical_observations=0, runner_cpu_seconds=process_time()-start,
                wall_seconds=perf_counter()-wall)
    write_json(args.out, data)
    print({"passed": not failed, "failures":failed, "maximum_static_coefficient": max(statics),
           "negative_tests":len(negative), "wall_seconds":data["wall_seconds"]}, flush=True)


if __name__ == "__main__":
    main()
