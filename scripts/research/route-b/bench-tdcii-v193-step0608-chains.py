#!/usr/bin/env python3
"""Time authorized full-likelihood sampling, concurrent workers and exact restart."""

import argparse
from hashlib import file_digest
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np
from scipy.special import expit


CONFIG = Path("configs/research/route-b/v193-step0608/protocol.json")
BASE = Path("configs/research/route-b/v193-step0601/protocol.json")
PROXY_CONFIG = Path("configs/research/route-b/v193-step0607/protocol.json")
SOURCE = Path(__file__).resolve()
TARGETS = ("D60", "B1-60", "B2-60")
LAWS = ("G", "P")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
ROLES = ("proposal", "stage1", "stage2")
PHASES = ("continuous", "checkpoint-00137", "resumed")
GIB = 2**30


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def protocol(path):
    spec = read(path)
    section = spec["chains"]
    check(section["steps"] == 1024 and section["burn"] == 128 and section["restart"] == 137
          and section["worker_modes"] == [1, 4] and section["target_ids"] == list(TARGETS)
          and section["laws"] == list(LAWS) and section["root"] == 2612930637
          and section["method"] == dict(zip(TARGETS, ("direct", "delayed", "direct"), strict=True))
          and section["max_step_witness_error_nat"] == 1e-7,
          "The registered chain grid or original short-chain thresholds changed")
    for p, fingerprint in spec["pinned_sha256"].items():
        check(digest(p) == fingerprint, f"Frozen input differs: {p}")
    return spec


def seed_keys(settings, target, law, mode, worker, local):
    labels = [settings["root"], 3, int(local), TARGETS.index(target), LAWS.index(law), mode, worker]
    return {name: [int(np.random.SeedSequence([*labels, i]).generate_state(1, np.uint64)[0])]
            for i, name in enumerate(ROLES)}


def rss_peak():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform == "darwin" else n * 1024


def live_rss(pid):
    statm = Path(f"/proc/{pid}/statm")
    try:
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGESIZE")
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def nvidia(query, limited=False):
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        if limited:
            return None
        raise
    return result.stdout.strip()


def gpu_inventory():
    raw = nvidia("--query-gpu=index,name,memory.total,memory.used,memory.free")
    if raw is None:
        return None
    devices = []
    for row in raw.splitlines():
        number, name, total, used, free = map(str.strip, row.split(",", maxsplit=4))
        devices.append({"index": int(number), "name": name, "total_mib": int(total),
                        "used_mib": int(used), "free_mib": int(free)})
    return devices


def gpu_worker_memory(pids):
    raw = nvidia("--query-compute-apps=pid,used_gpu_memory", limited=True)
    if raw is None:
        return None
    us = {pid: 0 for pid in pids}
    for row in raw.splitlines():
        fields = row.split(",", maxsplit=1)
        if len(fields) == 2:
            try:
                pid = int(fields[0])
            except ValueError:
                continue
            if pid in us:
                value = fields[1].strip()
                if not value.isdecimal():
                    return None
                us[pid] += int(value)
    return us


def work(args, settings, protocol_hash):
    # Parent scopes math libraries before importing any likelihood code.
    check(all(os.environ.get(name) == "1" for name in THREADS)
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "Apply the registered one-thread CPU environment before the worker starts")
    from sgwb_diffusion.inference import fixed_delayed_acceptance as engine
    from tdcii_item05_acc_sampler import Moves
    from tdcii_item05_target import Target
    from tdcii_v193_step0601 import target_for
    from tdcii_v193_step0607_proxy import CovarianceProxy

    begin = perf_counter()
    cfg = read(BASE)
    law = args.law
    family = {"D60": "D", "B1-60": "B1", "B2-60": "B2"}[args.target]
    model = Target(cfg, law) if family == "B1" else target_for(cfg, family, law)
    moves_info = cfg["proposals"][law]
    check(digest(moves_info["path"]) == moves_info["sha256"], "Frozen proposal bytes changed")
    proposal = read(moves_info["path"])
    check(proposal["observation_sha256"] == model.observation_sha256 and model.y.shape == (1, 60),
          "Physical observation or proposal identity changed")
    moves = Moves(proposal, cfg["proposal"])
    starts = np.asarray(proposal["start_logits"], dtype=np.float64)[args.worker:args.worker + 1]
    proxy = None
    if args.target == "B1-60":
        proxy = CovarianceProxy(model, read(PROXY_CONFIG)["physical"]["proxy"])
    precalc = perf_counter() - begin
    settings_hash = {"full_source_sha256": digest(inspect_source(model)),
                     "proposal_source_sha256": digest(inspect_source(moves)),
                     "engine_sha256": digest(engine.__file__),
                     "proposal_sha256": moves_info["sha256"],
                     "target_config_sha256": digest(BASE), "protocol_sha256": protocol_hash}
    identity = {"phase_binding": "v1.9.3-06.0.8-benchmark", "local_smoke": args.local_smoke,
                "mode": args.mode, "worker": args.worker, "target": args.target, "law": law,
                "observation_sha256": model.observation_sha256, "sha256": settings_hash,
                "proxy": None if proxy is None else proxy.metadata,
                "proxy_source_sha256": None if proxy is None else digest(inspect_source(proxy)),
                "software": {"python": platform.python_version(), "numpy": np.__version__,
                             "architecture": platform.machine(), "system": platform.system()},
                "bound_environment": {name: os.environ[name] for name in (*THREADS, "CUDA_VISIBLE_DEVICES")}}
    steps = (144 if args.local_smoke else settings["steps"]) if args.phase != PHASES[1] else settings["restart"]
    file = args.out / f"{args.phase}.npz"
    checkpoint = args.out / f"{PHASES[1]}.npz" if args.phase == PHASES[2] else None
    keys = seed_keys(settings, args.target, law, args.mode, args.worker, args.local_smoke)
    record = engine.sample_fixed(model.values, None if proxy is None else proxy.values, model.valid,
                                 moves.draw, starts, keys, steps, identity, file, restart=checkpoint)
    calls = json.loads(record["counts_json"].item())
    timing = json.loads(record["timing_json"].item())
    prior_timing = dict.fromkeys(timing, 0.)
    prior_calls = dict.fromkeys(calls, 0)
    if checkpoint is not None:
        with np.load(checkpoint, allow_pickle=False) as prefix:
            prior_timing = json.loads(prefix["timing_json"].item())
            prior_calls = json.loads(prefix["counts_json"].item())
    save(args.out / f"{args.phase}.json", {
        "process_id": os.getpid(), "physical_steps_per_chain": steps, "seed_keys": keys,
        "identity": identity, "checkpoint_sha256": digest(file),
        "restore_input_sha256": None if checkpoint is None else digest(checkpoint),
        "precomputation_seconds": precalc,
        "proxy_precompute_seconds": 0. if proxy is None else proxy.build_seconds,
        "segment_seconds": {k: timing[k] - prior_timing[k] for k in timing},
        "write_checkpoint_seconds": float(record["checkpoint_write_seconds"]),
        "process_seconds_after_import": perf_counter() - begin,
        "process_peak_rss_bytes": rss_peak(), "checkpoint_disk_bytes": file.stat().st_size,
        "cumulative_counts": calls, "segment_counts": {k: calls[k] - prior_calls[k] for k in calls},
    })


def inspect_source(obj):
    return sys.modules[type(obj).__module__].__file__


def start_workers(args, root, mode, phase, budgets):
    workers = []
    env = {**os.environ, **dict.fromkeys(THREADS, "1"), "CUDA_VISIBLE_DEVICES": ""}
    parent_rss = rss_peak()
    inventory_before = None if args.local_smoke else gpu_inventory()
    begin = perf_counter()
    last_gpu = -1.
    highest_gpu = None
    peak = 0
    overlap = 0
    records = []
    try:
        for worker in range(mode):
            directory = root / f"worker-{worker}"
            directory.mkdir(exist_ok=True)
            command = [sys.executable, str(SOURCE), "--protocol", str(args.protocol), "--out", str(directory),
                       "--target", args.target, "--law", args.law, "--mode", str(mode), "--phase", phase,
                       "--worker", str(worker)]
            if args.local_smoke:
                command.append("--local-smoke")
            with (directory / f"{phase}.log").open("x") as log:
                workers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        pids = [worker.pid for worker in workers]
        while True:
            status = [worker.poll() for worker in workers]
            memory = [live_rss(pid) for pid in pids]
            available = [x for x in memory if x is not None]
            active_rss = sum(available) + (live_rss(os.getpid()) or parent_rss)
            peak = max(peak, active_rss)
            active = sum(code is None for code in status)
            overlap = max(overlap, active)
            elapsed = perf_counter() - begin
            if elapsed - last_gpu >= 1.:
                last_gpu = elapsed
                gpu = None if args.local_smoke else gpu_worker_memory(pids)
                if gpu is not None:
                    highest_gpu = max(sum(gpu.values()), highest_gpu or 0)
            else:
                gpu = None
            records.append({"seconds_from_start": perf_counter() - begin, "worker_rss_bytes": memory,
                            "aggregate_job_rss_bytes": active_rss, "gpu_used_mib_by_worker": gpu,
                            "exit_codes": status, "active_workers": active})
            if any(code is not None and code != 0 for code in status):
                raise RuntimeError(f"Physical chain worker exited with {status}; inspect {root}")
            if active_rss > budgets["job_cpu_rss_gib_max"] * GIB:
                raise RuntimeError("Active CPU RSS exceeds the frozen job budget")
            if highest_gpu is not None and highest_gpu * 2**20 > budgets["four_chain_gpu_gib_max"] * GIB:
                raise RuntimeError("Active GPU memory exceeds the frozen aggregate budget")
            if all(code is not None for code in status):
                break
            sleep(.1)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        elapsed = perf_counter() - begin
        with (root / f"{phase}-resources.jsonl").open("x") as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    results = [read(root / f"worker-{k}" / f"{phase}.json") for k in range(mode)]
    # Sum of individually measured high-water marks bounds any missed sample.
    strict_rss_bound = sum(x["process_peak_rss_bytes"] for x in results) + rss_peak()
    inventory_after = None if args.local_smoke else gpu_inventory()
    check(overlap == mode, f"Did not observe all {mode} chain workers running concurrently")
    return {"all_workers_exit_zero": True, "peak_overlapping_workers": overlap, "elapsed_seconds": elapsed,
            "rss_observed_concurrent_peak_bytes": peak if sys.platform.startswith("linux") else None,
            "rss_conservative_upper_bound_bytes": strict_rss_bound,
            "gpu_observed_worker_sum_peak_mib": highest_gpu, "gpu_before": inventory_before,
            "gpu_after": inventory_after, "retained_raw_telemetry": f"{phase}-resources.jsonl",
            "worker_record_sha256": [digest(root/f"worker-{k}"/f"{phase}.json") for k in range(mode)],
            "workers": results}


def verify_workers(root, settings, target, law, mode, local):
    from sgwb_diffusion.inference import fixed_delayed_acceptance as engine
    from tdcii_item04_grid import independent_density
    from tdcii_item05_acc_replay import IndependentACCProposal
    from tdcii_item05_target import Target

    v = import_module("verify-tdcii-v193-step0607-chain")
    cfg = read(BASE)
    obs_path = cfg["observation_path"]
    with np.load(obs_path, allow_pickle=False) as data:
        observed = data["obs"][cfg["observation_center"], 0, LAWS.index(law)][None]
    bounds = np.asarray(cfg["prior_bounds"])
    independent = independent_density()
    proposal = read(cfg["proposals"][law]["path"])
    reference = IndependentACCProposal(proposal, cfg["proposal"], bounds)
    draws, branches, accepted, verdicts = [], [], [], []
    for k in range(mode):
        loc = root / f"worker-{k}"
        continuous, split, resumed = (loc / f"{name}.npz" for name in PHASES)
        engine.assert_exact_restart(continuous, resumed)
        report = v.verify_trace(continuous, [split])
        restart = read(loc / f"{PHASES[2]}.json")
        check(restart["restore_input_sha256"] == digest(split), "Interrupted run used a different prefix")
        for name in PHASES:
            receipt = read(loc / f"{name}.json")
            check(receipt["checkpoint_sha256"] == digest(loc / f"{name}.npz"),
                  "Checkpoint bytes changed after the worker finished")
        with np.load(continuous, allow_pickle=False) as trace, np.load(split, allow_pickle=False) as prefix:
            keys = seed_keys(settings, target, law, mode, k, local)
            check(json.loads(trace["identity_json"].item())["seed_keys"] == keys,
                  "Saved likelihood run used unregistered streams")
            np.testing.assert_array_equal(trace["starts"][0], proposal["start_logits"][k])
            proposal_rows = trace["proposal_eta"][0]
            previous = np.vstack((trace["starts"], trace["eta"][0, :-1]))
            kinds = trace["branch"][0]
            rebuilt = reference.ratios(previous, proposal_rows, kinds)
            recorded = trace["log_q_ratio"][0]
            np.testing.assert_array_equal(np.isfinite(rebuilt), np.isfinite(recorded))
            mask = np.isfinite(recorded)
            max_q_error = float(np.max(np.abs(rebuilt[mask] - recorded[mask])))
            rng = np.random.Generator(np.random.PCG64(keys["proposal"][0]))
            proposal_gap = 0.
            for i, old in enumerate(previous):
                branch, candidate = reference.draw(old, rng)
                check(branch == kinds[i], "Proposal branch failed independent replay")
                proposal_gap = max(proposal_gap, float(np.max(np.abs(proposal_rows[i] - candidate))))
                if i + 1 == settings["restart"]:
                    check(rng.bit_generator.state == json.loads(prefix["proposal_rng_json"].item())[0],
                          "Proposal PRNG sequence differs at step 137")
            check(rng.bit_generator.state == json.loads(trace["proposal_rng_json"].item())[0]
                  and max(proposal_gap, max_q_error) <= 1e-8,
                  "Proposal sequence or Hastings values fail independent replay")
            stage_pass = np.flatnonzero(trace["stage_one"][0])
            check(len(stage_pass) > 0 and int(trace["next_step"]) == (144 if local else settings["steps"]),
                  "Complete physical proposal witness or terminal checkpoint missing")
            sample_indices = np.unique([stage_pass[0], stage_pass[len(stage_pass)//2], stage_pass[-1]])
            points = np.vstack([trace["starts"][0], trace["eta"][0, -1], proposal_rows[sample_indices]])
            actual = np.r_[trace["start_target"][0], trace["target"][0, -1],
                           trace["proposal_target"][0, sample_indices]]
            model_index = TARGETS.index(target)
            physical = bounds[:, 0] + expit(points)*np.ptp(bounds, axis=1)
            expected = np.asarray([independent.at(x, observed)[0, model_index] for x in physical])
            expected += Target.log_prior_eta(points)
            gap = float(np.max(np.abs(actual - expected)))
            check(gap <= settings["max_step_witness_error_nat"], "Complete-likelihood replay exceeded frozen budget")
            draws.append(bounds[:, 0] + expit(trace["eta"][0])*np.ptp(bounds, axis=1))
            branches.append(kinds)
            accepted.append(trace["accepted"][0])
        verdicts.append({"independent_trace": report, "exact_restart_at": settings["restart"],
                         "independent_target_witnesses": len(actual), "max_log_target_error_nat": gap,
                         "max_log_hastings_error": max_q_error, "max_proposal_replay_gap": proposal_gap,
                         "checkpoints": {name: digest(loc / f"{name}.npz") for name in PHASES}})
    return verdicts, np.asarray(draws), np.asarray(branches), np.asarray(accepted)


def diagnose(draws, branches, accepted, elapsed, local):
    if len(draws) != 4 or local:
        return {"minimum_tail_ess_per_wall_hour": None, "scope": "No four-chain pilot ESS at this mode"}
    from matplotlib.style import core  # Initializes namespace before ArviZ 0.21.
    import arviz
    from tdcii_item05_acc_replay import mixing

    check(arviz.__version__ == "0.21.0", "Use the frozen pilot diagnostics version")
    pilot = read(BASE)["short"]
    review = mixing(draws, branches, accepted, pilot)
    metrics = review["diagnostics"]
    all_values = metrics["ess_tail"]
    finite = all(v is not None and v > 0 for v in all_values)
    minimum = min(all_values) if finite else None
    reportable = review["passed"] and finite and all(v is not None for v in metrics["rhat_rank"])
    return {"per_parameter_tail_ess": all_values, "rhat_rank": metrics["rhat_rank"],
            "pilot_mixing_checks": review["gates"], "pilot_mixing_passed": review["passed"],
            "minimum_tail_ess": minimum, "minimum_tail_ess_per_wall_hour": (
                minimum / (elapsed / 3600.) if reportable else None),
            "scope": "Descriptive four-chain engineering pilot"}


def measure(args, spec, protocol_hash):
    settings = spec["chains"]
    budgets = spec["budgets"]
    start_disk = shutil.disk_usage(args.out).free
    check(start_disk > 0, "Benchmark output volume is unavailable")
    grid = [1] if args.local_smoke else settings["worker_modes"]
    lanes = {}
    for mode in grid:
        root = args.out / f"workers-{mode}"
        root.mkdir()
        phases = {phase: start_workers(args, root, mode, phase, budgets) for phase in PHASES}
        started = perf_counter()
        audits, draws, branches, accepted = verify_workers(root, settings, args.target, args.law, mode, args.local_smoke)
        sample = phases["continuous"]
        steps = int(draws.shape[1])
        elapsed = sample["elapsed_seconds"]
        calls = {k: sum(row["cumulative_counts"][k] for row in sample["workers"])
                 for k in sample["workers"][0]["cumulative_counts"]}
        expected = budgets["four_chain_initial_proposals"]
        wall_per_proposal = elapsed / (mode * steps)
        projected = expected * wall_per_proposal / 3600.
        disk_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        gpu_values = [row["gpu_observed_worker_sum_peak_mib"] for row in phases.values()]
        worst_gpu = max(gpu_values) if all(v is not None for v in gpu_values) else None
        peak_cpu = max(row["rss_conservative_upper_bound_bytes"] for row in phases.values())
        limits = {
            "four_chain_gpu_peak": worst_gpu is not None and worst_gpu * 2**20 <= budgets["four_chain_gpu_gib_max"] * GIB,
            "cpu_rss": peak_cpu <= budgets["job_cpu_rss_gib_max"] * GIB,
            "case_evidence_disk": disk_bytes <= budgets["disk_gib_max"] * GIB,
            "mean_seconds_per_proposal": wall_per_proposal <= budgets["mean_seconds_per_proposal_max"],
            "one_budget_projected_wall_hours": projected <= budgets["first_budget_wall_hours_max"],
        }
        metrics = diagnose(draws, branches, accepted, elapsed, args.local_smoke)
        lanes[str(mode)] = {
            "budget_observations_met": all(limits.values()) and not args.local_smoke,
            "limits": limits, "scope": "Three 06.0.8 engineering windows with unchanged frozen likelihood",
            "continuous": sample, "split": phases[PHASES[1]], "resume_segment": phases[PHASES[2]],
            "exact_restart": audits,
            "risk_and_efficiency": metrics, "independent_audit_seconds": perf_counter() - started,
            "proposals": mode*steps, "retained_draws": mode*(steps-settings["burn"]),
            "full_evaluations_including_initialization": calls["full_initial_calls"] + calls["full_proposal_calls"],
            "proxy_evaluations_including_initialization": calls["proxy_initial_calls"] + calls["proxy_proposal_calls"],
            "continuous_counts": calls, "measured_wall_per_proposal_seconds": wall_per_proposal,
            "nominal_target_point25_seconds_met": wall_per_proposal <= budgets["mean_seconds_per_proposal_target"],
            "one_49152_proposal_budget_wall_hour_projection": projected,
            "extended_98304_proposal_budget_wall_hour_projection":
                budgets["four_chain_extension_proposals_max"] * wall_per_proposal / 3600.,
            "two_independent_budgets_wall_hour_projection": budgets["separate_confirmation_batches"] * projected,
            "projections_scope": "Linear sampling-only estimate from this occupancy. Preprocessing for other windows, retraining, independent validation and I/O outside this job require actual measurements.",
            "evidence_disk_bytes": disk_bytes, "aggregate_cpu_rss_upper_bound_bytes": peak_cpu,
            "max_sampled_worker_vram_mib": worst_gpu,
        }
    save(args.out / "chains.json", {
        "scope": "local_smoke_no_a800_qualification" if args.local_smoke else "a800_host_cpu_fp64",
        "model": args.target, "law": args.law, "complete_likelihood_observation_dimension": 60,
        "full_4740_chain_candidate": "not admitted by 06.0.7",
        "production_admitted": False, "protocol_sha256": protocol_hash,
        "device_inventory": None if args.local_smoke else gpu_inventory(),
        "benchmark_source_sha256": digest(SOURCE), "local_smoke": args.local_smoke,
        "server_resource_budget_measurements_passed": not args.local_smoke
        and all(lane["budget_observations_met"] for lane in lanes.values()),
        "benchmark_working_volume_free_bytes_before": start_disk,
        "benchmark_working_volume_free_bytes_after": shutil.disk_usage(args.out).free,
        "lanes": lanes, "legacy_sampling": spec["legacy_sampling"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--law", choices=LAWS, required=True)
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--mode", type=int, choices=(1, 4), help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=PHASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    spec = protocol(args.protocol)
    protocol_hash = digest(args.protocol)
    if args.worker is not None:
        check(args.mode is not None and args.phase is not None and 0 <= args.worker < args.mode,
              "Worker placement differs from the frozen schedule")
        work(args, spec["chains"], protocol_hash)
    else:
        check(args.phase is None and args.mode is None, "Internal worker arguments are incomplete")
        check(not args.local_smoke or (args.target, args.law) == ("D60", "G"),
              "The smoke run covers only one independent D60/G chain")
        if not args.local_smoke:
            inventory = gpu_inventory()
            check(sys.platform.startswith("linux") and inventory is not None
                  and any("A800" in row["name"] for row in inventory),
                  "Actual timings require a Linux host with detected NVIDIA A800 inventory")
        args.out.mkdir(parents=True, exist_ok=False)
        measure(args, spec, protocol_hash)


if __name__ == "__main__":
    main()
