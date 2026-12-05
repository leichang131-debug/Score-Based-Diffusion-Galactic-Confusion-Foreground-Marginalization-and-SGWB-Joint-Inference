#!/usr/bin/env python3
"""Calculate R6 efficiency from the independently audited chains and serial timing."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

R5 = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-independent-confirmation.py")))
PLAN = R5["ROOT"] / "configs/research/route-b/tdcii-p6-efficiency.json"


def read_lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def prefix_metrics(draws, plan):
    stats = R5["M"]["diagnose"](draws, plan["warmup"], R5["M"]["REGION"])
    regions = R5["measure_regions"](draws[:, plan["warmup"]:], plan)
    maximum = R5["extrema"](stats["rhat_rank"], max)
    bulk = R5["extrema"](stats["ess_bulk"], min)
    tail = R5["extrema"](stats["ess_tail"], min)
    gate = plan["gates"]
    passed = (
        R5["at_most"](maximum, gate["rhat_max"])
        and R5["at_least"](bulk, gate["bulk_ess_min"])
        and R5["at_least"](tail, gate["tail_ess_min"])
        and all(R5["at_least"](r["ess"], gate["region_ess_min"])
                and R5["at_most"](r["mcse"], gate["region_mcse_max"])
                and min(r["crossings"]) >= gate["crossings_per_chain_min"]
                for r in regions.values())
    )
    return dict(rhat=maximum, bulk=bulk, tail=tail, regions=regions, statistical_gates_passed=passed)


def summarize(root, budget):
    plan = json.loads(PLAN.read_text())
    confirmation = json.loads(R5["PROTOCOL"].read_text())
    audit = json.loads((root / f"stage-{budget}/audit.json").read_text())
    env, *serial = read_lines(root / f"serial-{budget}.jsonl")
    if [[r["seed"], r["method"]] for r in serial] != plan["order"] or any(r["returncode"] for r in serial):
        raise ValueError("Serial execution does not match the registered order")
    initial_budget = confirmation["first_budget"]
    if budget != initial_budget:
        initial_env, *initial_serial = read_lines(root / f"serial-{initial_budget}.jsonl")
        if {k: v for k, v in initial_env.items() if k != "budget"} != {
            k: v for k, v in env.items() if k != "budget"
        }:
            raise ValueError("Extension environment changed")
    else:
        initial_serial = []

    rows = {}
    archived_root = R5["ROOT"] / "results/research/route-b/p6-tdcii-sampler-r5"
    for index, timed in enumerate(serial):
        seed, method = timed["seed"], timed["method"]
        key = f"{seed}/{method}"
        cell = audit["cells"][key]
        folder = R5["folder_path"](root, budget, seed, method)
        timing = read_lines(folder / "timing.jsonl")
        seconds = timed["process_seconds"]
        if initial_serial:
            first = R5["folder_path"](root, initial_budget, seed, method)
            timing = read_lines(first / "timing.jsonl") + timing
            seconds += initial_serial[index]["process_seconds"]
        if not (timing[-1]["kind"] == "worker_total" and timing[-1]["step"] == budget):
            raise ValueError(f"Incomplete timing for {key}")
        checkpoints = {r["step"]: r for r in timing if r["kind"] == "checkpoint"}
        steps = list(plan["checkpoints"])
        if budget > initial_budget:
            steps += list(range(initial_budget + steps[0], budget + 1, steps[0]))
        prefix = []
        archive = folder / f"P-{method}.npz"
        if cell["sha256"] != R5["DIGEST"](archive):
            raise ValueError(f"Chain checksum differs from convergence audit for {key}")
        archived = R5["folder_path"](archived_root, initial_budget, seed, method) / archive.name
        with np.load(archive, allow_pickle=False) as stored, np.load(archived, allow_pickle=False) as previous:
            same_r5_draws = all(np.array_equal(stored[name][:, :initial_budget], previous[name])
                                for name in ("draws", "actions", "local"))
            for step in steps:
                metrics = prefix_metrics(stored["draws"][:, :step], confirmation)
                elapsed = checkpoints[step]["worker_elapsed"]
                if step > initial_budget:
                    elapsed += initial_serial[index]["process_seconds"]
                prefix.append(dict(step=step, worker_seconds=elapsed, **metrics))
        eligible = audit["decision"] == "qualified"
        rates = {k: cell["summary"][k] * 3600 / seconds for k in ("bulk", "tail", "region_ess")} if eligible else None
        rows[key] = dict(process_seconds=seconds, calls=cell["calls"], ess_per_hour=rates,
                         same_r5_draws=same_r5_draws,
                         checkpoint_seconds=sum(t["seconds"] for t in timing if t["kind"] == "checkpoint"),
                         sampler_setup_seconds=sum(t["seconds"] for t in timing if t["kind"] == "sampler_setup"),
                         diagnostics_seconds=sum(t["seconds"] for t in timing if t["kind"] == "diagnostics"),
                         first_passing_prefix=next((p for p in prefix if p["statistical_gates_passed"]), None)
                         if eligible else None,
                         prefixes=prefix)
    comparisons = {}
    if audit["decision"] == "qualified":
        for seed in confirmation["namespaces"]:
            direct, delayed = (rows[f"{seed}/{method}"] for method in confirmation["methods"])
            comparisons[seed] = dict(
                delayed_to_direct_wall_time=delayed["process_seconds"] / direct["process_seconds"],
                delayed_full_call_reduction=1 - delayed["calls"]["full"] / direct["calls"]["full"],
                delayed_to_direct_ess_per_hour={k: delayed["ess_per_hour"][k] / direct["ess_per_hour"][k]
                                                for k in direct["ess_per_hour"]},
            )
    R5["WRITE"](root / f"efficiency-{budget}.json", dict(
        decision=audit["decision"], environment=env, protocol_sha256=R5["DIGEST"](PLAN),
        convergence_audit_sha256=R5["DIGEST"](root / f"stage-{budget}/audit.json"),
        rows=rows, comparisons=comparisons,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--budget", type=int, default=12288)
    args = parser.parse_args()
    summarize(args.root, args.budget)
