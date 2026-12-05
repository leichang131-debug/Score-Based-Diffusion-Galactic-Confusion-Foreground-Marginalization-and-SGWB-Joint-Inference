#!/usr/bin/env python3
"""Run the preregistered R6 comparisons in fresh, serial CPU processes."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "configs/research/route-b/tdcii-p6-efficiency.json"
CONFIRMATION = Path(__file__).with_name("run-tdcii-p6-independent-confirmation.py")


def worker(output, seed, method, extend):
    r5 = runpy.run_path(str(CONFIRMATION))
    plan = json.loads(PLAN.read_text())
    if r5["DIGEST"](r5["PROTOCOL"]) != plan["confirmation_protocol_sha256"]:
        raise ValueError("R5 protocol differs from the frozen R6 inputs")
    protocol = json.loads(r5["PROTOCOL"].read_text())
    budget = protocol["maximum_budget" if extend else "first_budget"]
    folder = r5["folder_path"](output, budget, seed, method)
    folder.mkdir(parents=True, exist_ok=True)
    events = folder / "timing.jsonl"
    started = perf_counter()
    with events.open("x", buffering=1) as log:
        def record(kind, step, seconds, elapsed=None):
            log.write(json.dumps(dict(kind=kind, step=step, seconds=seconds,
                                      sampling_elapsed=elapsed, worker_elapsed=perf_counter()-started)) + "\n")

        r5["run"](output, seed, method, extend, timing_hook=record)
        record("worker_total", budget, perf_counter() - started)


def run(output, extend):
    plan = json.loads(PLAN.read_text())
    env = os.environ | {key: str(plan["threads"]) for key in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    paths = [str(ROOT / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env |= {"JAX_PLATFORMS": plan["backend"], "PYTHONPATH": os.pathsep.join(paths)}
    subprocess.run([sys.executable, "-c", "import arviz, jax, numpy, scipy"], env=env, check=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".serial-lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = 24576 if extend else 12288
        serial = output / f"serial-{budget}.jsonl"
        with serial.open("x", buffering=1) as schedule:
            schedule.write(json.dumps(dict(platform=platform.platform(), cpu=platform.processor(),
                                          logical_cpus=os.cpu_count(), threads=plan["threads"],
                                          backend=plan["backend"], budget=budget)) + "\n")
            for seed, method in plan["order"]:
                print(seed, method, flush=True)
                with (output / f"{budget}-{seed}-{method}.log").open("x") as log:
                    start = perf_counter()
                    argv = [sys.executable, __file__, "worker", str(output), seed, method]
                    if extend:
                        argv.append("--extend")
                    result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
                    schedule.write(json.dumps(dict(seed=seed, method=method, returncode=result.returncode,
                                                   process_seconds=perf_counter()-start)) + "\n")
                    result.check_returncode()
            subprocess.run([sys.executable, str(CONFIRMATION), "audit", "--output", str(output),
                            "--budget", str(budget)], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serial", "worker"])
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", nargs="?")
    parser.add_argument("method", nargs="?")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    if args.mode == "serial":
        run(args.output.resolve(), args.extend)
    else:
        worker(args.output.resolve(), args.seed, args.method, args.extend)
