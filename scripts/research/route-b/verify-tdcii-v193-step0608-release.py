#!/usr/bin/env python3
"""Derive a per-domain 06.0.8 decision from timed receipts, never from local substitutes."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
from importlib import import_module
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0608/protocol.json")
RESULTS = Path("results/research/route-b/v193-step0608")
SCRIPTS = Path("scripts/research/route-b")
OPERATOR = import_module("verify-tdcii-v193-step0608-stationary")
CHAIN = import_module("verify-tdcii-v193-step0607-chain")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def maybe(path):
    return read(path) if path.is_file() else None


def identity(receipt, cfg_sha):
    require(receipt["protocol_sha256"] == cfg_sha, "Receipt does not bind the frozen protocol")


def audit_chains(directory, model, law, protocol, fingerprint):
    path = directory / "chains.json"
    row = maybe(path)
    if row is None:
        return {"status": "unmeasured", "passed": False}
    identity(row, fingerprint)
    budgets = protocol["budgets"]
    settings = protocol["chains"]
    threshold = settings["max_step_witness_error_nat"]
    required_lanes = set(map(str, settings["worker_modes"]))
    require(row["model"] == model and row["law"] == law
            and row["complete_likelihood_observation_dimension"] == 60
            and row["benchmark_source_sha256"] == sha(SCRIPTS / "bench-tdcii-v193-step0608-chains.py"),
            "Chain target/runner identity changed")
    eligible_scope = row["scope"] == "a800_host_cpu_fp64" and not row["local_smoke"]
    if eligible_scope:
        require(set(row["lanes"]) == required_lanes, "A800 single/four run is incomplete")
        require(any("A800" in gpu["name"] for gpu in row["device_inventory"]), "Missing actual A800 inventory")
    lanes = {}
    for workers, lane in row["lanes"].items():
        count = int(workers)
        steps = settings["steps"] if eligible_scope else lane["proposals"] // count
        if eligible_scope:
            require(all(lane[key]["peak_overlapping_workers"] == count
                        for key in ("continuous", "split", "resume_segment")),
                    "The advertised physical workers did not actually run concurrently")
        require(lane["proposals"] == count * steps
                and lane["retained_draws"] == count * (steps - settings["burn"])
                and len(lane["exact_restart"]) == count,
                "Chain sampler denominator or restart count changed")
        for index, receipt in enumerate(lane["exact_restart"]):
            trace = receipt["independent_trace"]
            require(receipt["exact_restart_at"] == settings["restart"] and trace["passed"]
                    and trace["steps"] == steps and trace["prefixes"] == [settings["restart"]]
                    and trace["method"] == settings["method"][model]
                    and receipt["max_log_target_error_nat"] <= threshold,
                    "Incorrect target, numerical bridge or exact-restart receipt")
            groups = {name: list(directory.glob(
                f"workers-{workers}/**/{name}.npz"))
                for name in receipt["checkpoints"]}
            def locate(name):
                expected = receipt["checkpoints"][name]
                matching = [path for path in groups[name] if sha(path) == expected]
                require(len(matching) == 1, f"Missing or ambiguous raw chain {model}/{law}/{workers}/{index}/{name}")
                return matching[0]
            continuous = CHAIN.read_trace(locate("continuous"))
            resumed = CHAIN.read_trace(locate("resumed"))
            prefix = locate("checkpoint-00137")
            for key in CHAIN.CHECKPOINT - {"timing_json"}:
                CHAIN.assert_equal(continuous[key], resumed[key], key)
            require(CHAIN.verify_trace(resumed, [prefix]) == trace,
                    "Independent chain replay failed")
        expected_full = sum(x["independent_trace"]["counts"]["full_initial_calls"]
                            + x["independent_trace"]["counts"]["full_proposal_calls"]
                            for x in lane["exact_restart"])
        require(lane["full_evaluations_including_initialization"] == expected_full,
                "Candidate density call ledger changed")
        rate = lane["measured_wall_per_proposal_seconds"]
        hours = lane["one_49152_proposal_budget_wall_hour_projection"]
        require(isfinite(rate) and rate > 0
                and isclose(hours, rate * budgets["four_chain_initial_proposals"] / 3600, rel_tol=1e-10),
                "Per-proposal timing and budget projection changed")
        gpu = lane["max_sampled_worker_vram_mib"]
        limits = (rate <= budgets["mean_seconds_per_proposal_max"]
                  and hours <= budgets["first_budget_wall_hours_max"]
                  and lane["aggregate_cpu_rss_upper_bound_bytes"] <= budgets["job_cpu_rss_gib_max"] * 2**30
                  and lane["evidence_disk_bytes"] <= budgets["disk_gib_max"] * 2**30
                  and gpu is not None and gpu <= budgets["four_chain_gpu_gib_max"] * 1024)
        lanes[workers] = {"proposals": lane["proposals"], "full_evaluations": expected_full,
                          "seconds_per_proposal": rate, "first_budget_projection_hours": hours,
                          "original_budget_passed": bool(limits and lane["budget_observations_met"])}
    return {"status": "measured_on_a800_host" if eligible_scope else "local_smoke",
            "passed": bool(eligible_scope and row["server_resource_budget_measurements_passed"]
                           and all(lane["original_budget_passed"] for lane in lanes.values())),
            "lanes": lanes}


def audit_physical(directory, model, laws, protocol, fingerprint):
    row = maybe(directory / "physical-calls.json")
    if row is None:
        return {"status": "unmeasured", "passed": False}
    identity(row, fingerprint)
    require(row["benchmark_code_sha256"] == sha(SCRIPTS / "benchmark-tdcii-v193-step0608-physical.py"),
            "Physical implementation differs from the recorded benchmark")
    require(row["target"] == model and set(row["laws"]) == set(laws), "Physical benchmark target changed")
    path_csv = directory / "physical-calls.csv"
    if not path_csv.is_file():
        require(not row["passed"] and not row["complete_timing_panel"],
                "A purported completed panel has no raw timing artifact")
    else:
        require(row["raw_csv_sha256"] == sha(path_csv), "Raw physical timings changed")
        values = defaultdict(list)
        distinct = defaultdict(set)
        with path_csv.open(newline="") as source:
            for call in csv.DictReader(source):
                elapsed = float(call["seconds"])
                require(isfinite(elapsed) and elapsed > 0, "Invalid physical-call elapsed time")
                key = (call["stratum"], call["phase"])
                values[key].append(elapsed)
                distinct[key].add(call["theta_sha256"])
        for (region, phase), times in values.items():
            stored = row["summary_by_stratum"][region][phase]
            require(len(times) == stored["count"], "Physical-call denominator differs")
            np.testing.assert_allclose([np.mean(times), np.median(times), np.percentile(times, 95)],
                                       [stored["mean_seconds"], stored["median_seconds"], stored["p95_seconds"]],
                                       atol=0, rtol=1e-12)
            if phase == "unique_full_evaluation":
                require(len(distinct[region, phase]) == len(times), "Duplicate parameters in unique timings")
        if row["complete_timing_panel"]:
            cfg = protocol["physical"]
            cap = protocol["budgets"][("D" if model.startswith("D") else "B") + "_median_seconds_max"]
            for region in cfg["strata"]:
                counts = [("unique_full_evaluation", cfg["unique_calls_per_stratum"]),
                          ("warmup", cfg["warmup_per_stratum"]),
                          ("repeated_same_parameter_without_memoization", cfg["repeated_calls_per_stratum"])]
                require(all(len(values[region, phase]) == count for phase, count in counts),
                        "Incomplete unique, warm-up or repeated command sequence")
            within = all(np.median(values[region, "unique_full_evaluation"]) <= cap for region in cfg["strata"])
            require(row["call_budget_passed"] == within, "Failed physical-call timing was misclassified")
    used_server = bool(row["server_qualified"])
    numerics = row["numerical_witness"]["passed"]
    passed = bool(used_server and row["complete_timing_panel"] and numerics
                  and row["call_budget_passed"] and row["passed"])
    return {"status": row["result_status"], "passed": passed,
            "server_qualified": used_server, "complete_timing_panel": row["complete_timing_panel"],
            "numerical_witness_passed": numerics, "call_budget_passed": row["call_budget_passed"]}


def resource_decision(root, protocol_path):
    p = read(protocol_path)
    fingerprint = sha(protocol_path)
    require(all(sha(name) == expected for name, expected in p["pinned_sha256"].items()),
            "A pinned 06.0.8 input changed")
    check = read(p["parent_decision"])
    require(check["eligible_for_06_0_8"] and check["sampler_selected"] == "delayed_acceptance",
            "Missing admitted parent")
    host = maybe(root / "host.json")
    if host is not None:
        identity(host, fingerprint)
    server = bool(host and host["ready"] and host["server_qualified"] and host["hardware_custody_complete"])
    synthetic = {}
    for tier in p["tiers"]:
        cases = {}
        for tag, filename in (
            ("a800_host_cpu", root / "synthetic" / f'{tier["id"]}-cpu.json'),
            ("a800_cuda", root / "synthetic" / f'{tier["id"]}-cuda.json'),
            ("local_cpu", root / "synthetic-local" / f'{tier["id"]}.json'),
        ):
            record = maybe(filename)
            if record:
                identity(record, fingerprint)
                require(record["tier"] == tier and record["complete_D_calls"] == record["complete_B_calls"]
                        == record["sampling_transitions"] == 0, "Synthetic scope or denominator changed")
                on_host = tag.startswith("a800")
                require(not on_host or server,
                        "Operator receipt cannot be attributed to an unverified host")
                verified = OPERATOR.verify_operator_receipt(
                    record, protocol_path, scope="a800" if on_host else "local",
                    expected_backend="cuda" if tag == "a800_cuda" else "cpu",
                    host_receipt=root / "host.json" if on_host else None)
                cases[tag] = {"status": "operator_only",
                              "passed": bool(verified["module_resource_gates_passed"]),
                              "median_matvec_seconds": verified["timing_seconds"]["same_spectrum"]["median"],
                              "peak_host_rss_bytes": verified["host_process_hwm_bytes"]}
        synthetic[tier["id"]] = cases
    physical = {}
    chains = {}
    for model in p["chains"]["target_ids"]:
        for law in p["chains"]["laws"]:
            key = f"{model}-{law}"
            physical[key] = audit_physical(root / "physical" / key, model, [law], p, fingerprint)
            chains[key] = audit_chains(root / "chains" / key, model, law, p, fingerprint)
    full = audit_physical(root / "physical/D4740", "D4740", ["G", "P"], p, fingerprint)
    smoke = {
        "projected_calls": {
            f"{model}-{law}": audit_physical(
                root / "local-smoke" / "projected" / f"{model}-{law}", model, [law], p, fingerprint)
            for model in p["chains"]["target_ids"] for law in p["chains"]["laws"]
        },
        "D4740_engineering": audit_physical(root / "local-smoke" / "D4740", "D4740", ["G", "P"], p, fingerprint),
        "D60-G_restart": audit_chains(root / "local-smoke" / "D60-G-chains", "D60", "G", p, fingerprint),
    }
    complete_short = all(row["passed"] for row in physical.values()) and all(row["passed"] for row in chains.values())
    ordered_operators = all(row.get("a800_host_cpu", {}).get("passed") for row in synthetic.values())
    admit_engineering = bool(server and ordered_operators and complete_short)
    tiers = {}
    for row in p["tiers"]:
        k = row["id"]
        tiers[k] = {"real_dimension": row["real_dimension"],
                    "stationary_matvec": synthetic[k],
                    "matched_exact_D": full if k == "d02-f395" else {"status": "no_qualified_full_target", "passed": False},
                    "matched_full_band_B": {"status": "no_qualified_full_band_weights", "passed": False},
                    "full_band_chain_and_restart": {"status": "unqualified", "passed": False},
                    "formal_window_admitted": False}
    return {
        "stage": p["stage"], "protocol_sha256": fingerprint, "a800_auth_and_resource_receipt": server,
        "registered_synthetic_tiers_measured_on_a800": bool(server and ordered_operators),
        "scope": "Scientific targets measured on the A800 host CPUs use the existing FP64 NumPy/SciPy implementation. CUDA synthetic timings, if present, are operator-only.",
        "tier_decisions": tiers, "projected_full_calls": physical, "projected_chain_resource_checks": chains,
        "local_smoke": smoke,
        "short_domain_resource_decision_passed": bool(server and complete_short),
        "eligible_for_06_1_engineering": admit_engineering,
        "admission_scope": "When admitted, 06.1 may use only verified short-window references to begin data-coordinate migration.",
        "full_band_b_accepted": False, "production_90_day_accepted": False,
        "held_out_physical_confirmation_opened": False, "legacy_sampling": p["legacy_sampling"],
    }


def verify_checksums(root):
    entries = (root / "SHA256SUMS").read_text().splitlines()
    targets = {x.relative_to(root).as_posix() for x in root.rglob("*")
               if x.is_file() and x.name != "SHA256SUMS"}
    seen = set()
    for entry in entries:
        expected, relative = entry.split("  ", maxsplit=1)
        require(relative in targets and relative not in seen and sha(root / relative) == expected,
                f"Invalid or modified archived evidence {relative}")
        seen.add(relative)
    require(seen == targets, "Release checksum manifest is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        verify_checksums(args.root)
    decision = resource_decision(args.root, args.protocol)
    if args.manifest:
        require(read(args.root / "decision.json") == decision, "Published 06.0.8 decision changed")
    encoded = json.dumps(decision, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as output:
            output.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
