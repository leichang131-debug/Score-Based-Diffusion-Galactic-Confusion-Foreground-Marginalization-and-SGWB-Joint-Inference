#!/usr/bin/env python3
"""Reconcile independently the 06.0.8 raw resources and parameter timing panels."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from math import isclose, isfinite

import numpy as np


CONFIG = Path("configs/research/route-b/v193-step0608/protocol.json")
SCRIPTS = Path("scripts/research/route-b")
GIB = 2 ** 30
PHASES = (("continuous", "continuous"), ("split", "checkpoint-00137"), ("resume_segment", "resumed"))
VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def close(x, y):
    return isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def finite_number(x):
    return type(x) in (int, float) and isfinite(x)


def peak_samples(samples):
    return max(samples) if samples else None


def nonnegative(value):
    return finite_number(value) and value >= 0


def normalized_file_name(path, name):
    check(Path(name).name == name, "Receipt contains an outside telemetry path")
    return path / name


def audit_host(root, protocol_sha):
    path = root / "host.json"
    if not path.is_file():
        return {"status": "not_measured", "authenticated_machine_verified": False}
    host = read(path)
    inventory = host["gpu_inventory"]["gpu_inventory"]
    parsed_devices = []
    for number, name, driver, total, free in csv.reader(inventory["stdout"].splitlines(), skipinitialspace=True):
        parsed_devices.append({"index": int(number), "name": name, "driver_version": driver,
                               "total_mib": int(total), "free_mib": int(free)})
    threads = host["thread_limits"]
    verified = bool(host["protocol_sha256"] == protocol_sha
                    and host["ready"] and host["server_qualified"] and host["hardware_custody_complete"]
                    and inventory["exit_code"] == 0 and host["gpu_inventory"]["gpu_compute_processes"]["exit_code"] == 0
                    and any("A800" in row["name"] for row in parsed_devices)
                    and all(threads[k] == "1" for k in VARIABLES)
                    and all(0 <= row["free_mib"] <= row["total_mib"] for row in parsed_devices)
                    and host["scratch_available_bytes"] > 0 and len(host["host_fingerprint"]) == 64)
    check(verified, "Host claims a remote release but hardware/registration custody is incomplete")
    after_path = root / "host-after.json"
    if after_path.is_file():
        after = read(after_path)
        check(after["protocol_sha256"] == protocol_sha and after["host_fingerprint"] == host["host_fingerprint"]
              and after["observed_utc_epoch_seconds"] >= host["observed_utc_epoch_seconds"],
              "Host before/after receipts do not describe the same boot/session")
    affinity = host["cpu_affinity"]
    return {"status": "verified", "authenticated_machine_verified": True,
            "devices": parsed_devices, "available_cpu_affinity_count": len(affinity) if affinity is not None else None,
            "scratch_available_bytes": host["scratch_available_bytes"], "cgroup": host["cgroup"],
            "host_receipt_sha256": sha(path), "after_available": after_path.is_file()}


def audit_phase(directory, mode, phase, phase_record, local, target_identity, registered):
    records = []
    for number in range(mode):
        worker = directory / f"worker-{number}"
        receipt = worker / f"{phase}.json"
        archive = worker / f"{phase}.npz"
        check(sha(receipt) == phase_record["worker_record_sha256"][number],
              f"Worker receipt hash changed at {receipt}")
        actual = read(receipt)
        check(actual == phase_record["workers"][number] and sha(archive) == actual["checkpoint_sha256"]
              and archive.stat().st_size == actual["checkpoint_disk_bytes"], "Worker or checkpoint record differs")
        identity = actual["identity"]
        check(all(identity[key] == value for key, value in target_identity.items())
              and identity["worker"] == number and identity["mode"] == mode
              and identity["local_smoke"] is local and identity["sha256"]["protocol_sha256"] == registered["protocol_sha256"]
              and identity["sha256"]["target_config_sha256"] == registered["target_config_sha256"],
              "Worker custody does not match the registered case")
        check(local or identity["software"]["system"] == "Linux", "Remote worker did not run on Linux")
        settings = registered["settings"]
        labels = [settings["root"], 3, int(local), settings["target_ids"].index(identity["target"]),
                  settings["laws"].index(identity["law"]), mode, number]
        roles = ("proposal", "stage1", "stage2")
        seed_keys = {role: [int(np.random.SeedSequence([*labels, i]).generate_state(1, np.uint64)[0])]
                     for i, role in enumerate(roles)}
        check(actual["seed_keys"] == seed_keys, "Worker random stream is outside registration")
        expected_steps = settings["restart"] if phase == "checkpoint-00137" else registered["steps"]
        segment_steps = expected_steps - (settings["restart"] if phase == "resumed" else 0)
        check(actual["physical_steps_per_chain"] == actual["cumulative_counts"]["proposed"] == expected_steps
              and actual["segment_counts"]["proposed"] == segment_steps,
              "Worker's checkpoint or proposal segment has the wrong denominator")
        environment = identity["bound_environment"]
        check(environment["CUDA_VISIBLE_DEVICES"] == ""
              and all(environment[v] == "1" for v in VARIABLES),
              "Worker did not use the registered single-thread CPU backend")
        if phase == "resumed":
            check(actual["restore_input_sha256"] == sha(worker / "checkpoint-00137.npz"),
                  "Different step-137 restore file")
        records.append(actual)

    path = normalized_file_name(directory, phase_record["retained_raw_telemetry"])
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    check(bool(rows), "Missing raw resource time series")
    elapsed = phase_record["elapsed_seconds"]
    times = [row["seconds_from_start"] for row in rows]
    check(nonnegative(elapsed) and elapsed > 0 and all(nonnegative(t) for t in times)
          and times == sorted(times) and times[-1] <= elapsed, "Invalid monotonic resource timing")
    check(all(len(row["exit_codes"]) == len(row["worker_rss_bytes"]) == mode
              and sum(code is None for code in row["exit_codes"]) == row["active_workers"]
              and all(code in (None, 0) for code in row["exit_codes"]) for row in rows)
          and rows[-1]["exit_codes"] == [0] * mode and phase_record["all_workers_exit_zero"],
          "Raw telemetry does not establish successful subprocess completion")
    overlap = max(row["active_workers"] for row in rows)
    check(overlap == phase_record["peak_overlapping_workers"] == mode, "Concurrent-worker count is inconsistent")
    rss = [row["aggregate_job_rss_bytes"] for row in rows]
    for row in rows:
        mem = row["worker_rss_bytes"]
        check(all(x is None or (type(x) is int and x >= 0) for x in mem)
              and type(row["aggregate_job_rss_bytes"]) is int
              and row["aggregate_job_rss_bytes"] >= sum(x for x in mem if x is not None),
              "RSS row cannot be attributed to its worker set")
    check(phase_record["rss_observed_concurrent_peak_bytes"] == (None if local else max(rss)),
          "Observed aggregate RAM peak does not match the time series")
    bound = phase_record["rss_conservative_upper_bound_bytes"]
    monitor_high_water = bound - sum(worker["process_peak_rss_bytes"] for worker in records)
    check(type(bound) is int and monitor_high_water > 0, "Missing resource-monitor RSS accounting")
    # Linux statm and getrusage use different accounting. Keep both original
    # values and the stricter per-process high-water or externally sampled peak.
    external_worker_high_water = [max(row["worker_rss_bytes"][index] or 0 for row in rows)
                                  for index in range(mode)]
    reconciled_bound = max(max(rss), monitor_high_water + sum(
        max(process["process_peak_rss_bytes"], sampled)
        for process, sampled in zip(records, external_worker_high_water, strict=True)))

    pids = {str(worker["process_id"]) for worker in records}
    vram = []
    for row in rows:
        values = row["gpu_used_mib_by_worker"]
        if values is not None:
            check(set(values) == pids and all(type(value) is int and value >= 0 for value in values.values()),
                  "GPU memory sample contains an unknown worker or missing count")
            vram.append(sum(values.values()))
    gpu_peak = peak_samples(vram)
    check(gpu_peak == phase_record["gpu_observed_worker_sum_peak_mib"],
          "GPU attribution peak differs from raw PID samples")
    check(gpu_peak is None if local else gpu_peak is not None,
          "Expected genuine A800 resource sampling and no simulated local GPU result")
    if not local:
        check(all(any("A800" in card["name"] for card in phase_record[k])
                  for k in ("gpu_before", "gpu_after")), "A800 inventory missing or mismatched")
    return {
        "worker_count": mode, "observed_peak_overlap": overlap, "samples": len(rows),
        "sampled_accelerator_memory_rows": len(vram), "gpu_process_peak_mib": gpu_peak,
        "worker_cpu_rss_lower_bound_bytes": max(rss),
        "reported_cpu_rss_upper_bound_bytes": bound,
        "reconciled_cpu_rss_upper_bound_bytes": reconciled_bound,
        "external_sample_exceeded_reported_cpu_bound": max(rss) > bound,
        "wall_seconds": elapsed,
        "max_segment_setup_seconds": max(worker["precomputation_seconds"] for worker in records),
        "max_worker_checkpoint_write_seconds": max(worker["write_checkpoint_seconds"] for worker in records),
        "phase_raw_sha256": sha(path),
    }


def audit_chains(case, cfg, protocol_sha, host, target, law, local=False):
    path = case / "chains.json"
    if not path.is_file():
        return {"status": "not_measured"}
    data = read(path)
    mode_map = data["lanes"]
    settings = cfg["chains"]
    budgets = cfg["budgets"]
    target_config = Path(cfg["physical"]["target_config"])
    target_identity = {"target": target, "law": law, "phase_binding": "v1.9.3-06.0.8-benchmark",
                       "observation_sha256": read(target_config)["observation_sha256"][law]}
    # Source bytes are pinned by the engine receipt. The smoke archive may
    # contain fewer steps but cannot count towards an authentic allocation.
    check(data["protocol_sha256"] == protocol_sha and data["local_smoke"] is local
          and data["benchmark_source_sha256"] == sha(SCRIPTS / "bench-tdcii-v193-step0608-chains.py")
          and data["legacy_sampling"] == cfg["legacy_sampling"]
          and data["model"] == target and data["law"] == law
          and data["complete_likelihood_observation_dimension"] == cfg["physical"]["reference_small_dim"],
          "Chain execution is outside the registered evaluator or run scope")
    check(host or local, "Authenticated host receipt is required for chain resource acceptance")
    check(sorted(map(int, mode_map)) == ([1] if local else settings["worker_modes"]),
          "One/four concurrency panel changed")
    outputs = {}
    for mode_text, row in mode_map.items():
        mode = int(mode_text)
        directory = case / f"workers-{mode}"
        steps = row["proposals"] // mode if local else settings["steps"]
        registered = {"settings": settings, "steps": steps, "protocol_sha256": protocol_sha,
                      "target_config_sha256": sha(target_config)}
        observed = {key: audit_phase(directory, mode, phase, row[key], local, target_identity, registered)
                    for key, phase in PHASES}
        check(len(row["exact_restart"]) == mode
              and all(item["exact_restart_at"] == settings["restart"] for item in row["exact_restart"]),
              "Resource case has no exact step-137 receipt for each worker")
        check(row["proposals"] == mode * steps and row["retained_draws"] == mode * (steps - settings["burn"]),
              "Original sampling denominator changed")
        elapsed = observed["continuous"]["wall_seconds"]
        avg = elapsed / row["proposals"]
        hours = budgets["four_chain_initial_proposals"] * avg / 3600.
        check(close(avg, row["measured_wall_per_proposal_seconds"])
              and close(hours, row["one_49152_proposal_budget_wall_hour_projection"])
              and close(avg * budgets["four_chain_extension_proposals_max"] / 3600.,
                        row["extended_98304_proposal_budget_wall_hour_projection"])
              and close(hours * budgets["separate_confirmation_batches"], row["two_independent_budgets_wall_hour_projection"]),
              "Budget projections do not agree with raw workload and concurrent elapsed time")
        raw_accum = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
        check(raw_accum == row["evidence_disk_bytes"], "Raw case disk use changed")
        rss_bound = max(p["reported_cpu_rss_upper_bound_bytes"] for p in observed.values())
        reconciled_rss_bound = max(p["reconciled_cpu_rss_upper_bound_bytes"] for p in observed.values())
        gpu_peak = None if local else max(p["gpu_process_peak_mib"] for p in observed.values())
        check(rss_bound == row["aggregate_cpu_rss_upper_bound_bytes"] and gpu_peak == row["max_sampled_worker_vram_mib"],
              "Reported CPU/GPU aggregate does not match per-phase raw evidence")
        expected_limits = {"four_chain_gpu_peak": gpu_peak is not None and gpu_peak * 2 ** 20 <= budgets["four_chain_gpu_gib_max"] * GIB,
                           "cpu_rss": rss_bound <= budgets["job_cpu_rss_gib_max"] * GIB,
                           "case_evidence_disk": raw_accum <= budgets["disk_gib_max"] * GIB,
                           "mean_seconds_per_proposal": avg <= budgets["mean_seconds_per_proposal_max"],
                           "one_budget_projected_wall_hours": hours <= budgets["first_budget_wall_hours_max"]}
        reported_pass = all(expected_limits.values()) and not local
        check(expected_limits == row["limits"] and reported_pass == row["budget_observations_met"],
              "Raw resource calculations disagree with the registered budget result")
        passed = reported_pass and reconciled_rss_bound <= budgets["job_cpu_rss_gib_max"] * GIB
        ess = row["risk_and_efficiency"]["minimum_tail_ess_per_wall_hour"]
        if ess is not None:
            check(finite_number(ess) and row["risk_and_efficiency"]["pilot_mixing_passed"]
                  and close(ess, min(row["risk_and_efficiency"]["per_parameter_tail_ess"]) / (elapsed / 3600.)),
                  "ESS per hour or original pilot interpretation does not reconcile")
        outputs[mode_text] = {"raw_resource_verified": True, "remote_budget_passed": passed,
                              "wall_seconds": elapsed, "measured_seconds_per_proposal": avg,
                              "projected_initial_budget_hours": hours,
                              "min_tail_ess_per_hour": ess,
                              "reconciled_cpu_rss_upper_bound_bytes": reconciled_rss_bound,
                              "reported_remote_budget_passed": reported_pass, "phases": observed}
    final = all(row["remote_budget_passed"] for row in outputs.values())
    original = all(row["reported_remote_budget_passed"] for row in outputs.values())
    check(original == data["server_resource_budget_measurements_passed"], "Recorded remote case classification changed")
    return {"status": "local_smoke" if local else "measured", "raw_resource_verified": True,
            "reported_remote_budget_passed": original, "remote_budget_passed": final, "lanes": outputs}


def audit_window_custody(receipt):
    name = "benchmark-tdcii-v193-step0608-d4740-frozen-window.py"
    source = SCRIPTS / name
    if not source.is_file():
        source = Path(__file__).with_name(name)
    custody = read(receipt)
    plan = read("configs/research/route-b/v193-step0605/protocol.json")
    density_key = "results/research/route-b/v193-step0604/density-conservation.json"
    archive = plan["window_archive"]
    check(custody["portable_runner_source_sha256"] == sha(source) and custody["archive"] == archive
          and custody["archive_sha256"] == sha(archive) == plan["pinned_sha256"][archive]
          and sha(density_key) == plan["pinned_sha256"][density_key],
          "Portable D4740 fixed Hann custody does not match the independent release")
    reference = read(density_key)["modes"]["window_only"]["full"]
    with np.load(archive, allow_pickle=False) as data:
        bounds = plan["layout"]["full_fft_bin_inclusive"]
        check(np.array_equal(data["bins"], np.arange(bounds[0], bounds[-1] + 1))
              and int(data["fft_samples"]) == plan["layout"]["fft_samples"],
              "Archived fixed Hann chart changed")
        check(custody["transform_fingerprint"] == data["fingerprint"].item() == reference["transform_sha256"],
              "Portable D4740 fixed Hann fingerprint changed")
        separate_logdet = -3 * plan["layout"]["days"] * sum(
            np.log(np.diag(data[k])).sum() for k in ("cosine_lower", "sine_lower"))
    check(abs(custody["window_logabsdet"] - separate_logdet) <= 1e-10
          and abs(custody["window_logabsdet"] - reference["transform_logabsdet"]) <= 1e-10
          and custody["archived_jacobian_abs_error_nat"] <= 1e-10
          and set(custody["replayed_gram_relative_error"]) == {"cosine", "sine"}
          and all(nonnegative(v) and v <= 1e-10 for v in custody["replayed_gram_relative_error"].values())
          and nonnegative(custody["packed_roundtrip_relative_error"])
          and custody["packed_roundtrip_relative_error"] <= 1e-10,
          "Independently protected fixed Hann replay failed")
    return custody


def audit_full_prefixes(case, rows_verified, limit):
    """Confirm the final file retains every byte and record of interim snapshots."""
    final = (case / "physical-calls.csv").read_bytes()
    checks = {}
    for name, fixed_count in (("first-cold.csv", 1), ("center-snapshot.csv", None)):
        path = case / name
        if not path.is_file():
            continue
        prefix = path.read_bytes()
        check(prefix.endswith(b"\n") and final.startswith(prefix),
              f"D4740 final CSV does not extend the retained {name} byte-for-byte")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        count = len(rows)
        check(1 <= count <= rows_verified and (fixed_count is None or count == fixed_count),
              f"D4740 {name} snapshot row count changed")
        record = {"sha256": sha(path), "bytes": len(prefix), "rows": count}
        if fixed_count is None:
            unique = [float(row["seconds"]) for row in rows
                      if row["stratum"] == "center" and row["phase"] == "unique_full_evaluation"]
            check(len(unique) == 100 and {row["stratum"] for row in rows} == {"cold", "center"},
                  "D4740 center snapshot omitted an original fresh θ or extends past center")
            record.update(center_unique_calls=len(unique), center_median_seconds=float(np.median(unique)),
                          center_calls_over_budget=sum(value > limit for value in unique))
        checks[name] = record
    return checks


def audit_full_panel(case, report, settings, budgets, rows, complete, local):
    phases = ("warmup", "unique_full_evaluation", "repeated_same_parameter_without_memoization",
              "same_parameter_reused_factor_density")
    check(settings["unique_calls_per_stratum"] == 100 and budgets["D_median_seconds_max"] == 1.,
          "D4740 source protocol changes the original 100 calls per stratum or 1-second gate")
    size = {"warmup": settings["warmup_per_stratum"], "unique_full_evaluation": settings["unique_calls_per_stratum"],
            **dict.fromkeys(phases[2:], settings["repeated_calls_per_stratum"])}
    if local and report["result_status"] == "engineering_smoke":
        size = dict.fromkeys(phases, 1)
    grid = [("cold", "density_uncached", 0)]
    grid.extend((region, phase, index)
                for region in settings["strata"] for phase in phases for index in range(size[phase]))
    observed = [(row["stratum"], row["phase"], int(row["index"])) for row in rows]
    check(observed == grid[:len(observed)], "D4740 physical observations are not in append order")
    check(complete is False or len(observed) == len(grid), "D4740 physical panel is missing timing phases")
    if not rows:
        return {"rows_verified": 0, "expected_complete_rows": len(grid)}
    settings_0605 = read("configs/research/route-b/v193-step0605/protocol.json")
    reference_path = settings_0605["physical_cache_manifest"]
    check(sha(reference_path) == settings_0605["pinned_sha256"][reference_path],
          "Frozen D4740 reference manifest changed")
    reference = read(reference_path)
    truth = np.asarray(reference["matrices"][0]["theta"], dtype="<f8")
    check(report["target"] == "D4740" and report["laws"] == ["G", "P"]
          and rows[0]["theta_sha256"] == sha256(truth.tobytes()).hexdigest()
          and report["binding"]["source_count"] == reference["source_count"]
          and report["binding"]["source_ids_sha256"] == reference["source_ids_sha256"]
          and report["binding"]["design"] == "rebuild" and not report["binding"]["rank_truncation"]
          and report["binding"]["frequency_bins"] == settings_0605["layout"]["full_fft_bin_inclusive"]
          and report["binding"]["leaf_max_bins"] == settings_0605["tree"]["leaf_max_bins"],
          "D4740 source roster, cold point or physical model changed")
    density_archive = Path("results/research/route-b/v193-step0604/density-conservation.npz")
    check(sha(density_archive) == settings_0605["pinned_sha256"][density_archive.as_posix()],
          "Frozen D4740 G/P pair changed")
    with np.load(density_archive, allow_pickle=False) as data:
        expected_obs = {law: sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest()
                        for law, y in zip(("G", "P"), data["new_gp_paired_observations"], strict=True)}
    check(expected_obs == report["binding"]["observation_sha256"], "D4740 physical G/P pair differs")
    seen, first_points = set(), {}
    gaps = []
    for row in rows:
        stratum, phase = row["stratum"], row["phase"]
        datum = row["theta_sha256"]
        parts = [row[f"{what}_seconds"] for what in ("covariance", "factor", "density_action")]
        reused = phase == phases[3]
        check(all(bool(value) != reused for value in parts), "D4740 fresh/reused timing fields do not separate scopes")
        if phase in ("density_uncached", *phases[:2]):
            check(datum not in seen, "D4740 cold or fresh theta was duplicated")
            seen.add(datum)
            if phase == phases[1] and int(row["index"]) == 0:
                first_points[stratum] = row
        else:
            first = first_points[stratum]
            check(datum == first["theta_sha256"], "D4740 repeated timing used a different parameter")
            gaps.extend(abs(float(row[f"log_likelihood_{law}"]) - float(first[f"log_likelihood_{law}"]))
                        for law in ("G", "P"))
    # Test same call/time reuse with the already registered same-matrix density tolerance.
    maximum = max(gaps, default=0.)
    check(maximum <= 1e-7, "D4740 reused and recomputed density differ at fixed parameters")
    for region, seconds in report.get("repeat_cache_construction_seconds", {}).items():
        check(region in first_points and nonnegative(seconds) and seconds > 0,
              "D4740 reused factor construction is missing or invalid")
    if complete:
        check(set(report["repeat_cache_construction_seconds"]) == set(settings["strata"]),
              "D4740 factor construction timings are incomplete")
    matched_panel = case.parent / "D60-G" / "physical-calls.csv"
    matched_rows = 0
    if matched_panel.is_file() and not local:
        with matched_panel.open(newline="") as stream:
            by_coord = {(row["stratum"], row["phase"], int(row["index"])): row["theta_sha256"]
                        for row in csv.DictReader(stream)}
        for key, row in zip(observed, rows, strict=True):
            if key[1] != phases[3]:
                check(by_coord[key] == row["theta_sha256"],
                      "D4740 parameter differs from independently retained 60D registered panel")
                matched_rows += 1
    prefixes = audit_full_prefixes(case, len(rows), budgets["D_median_seconds_max"])
    rss = [int(row["peak_rss_bytes"]) for row in rows]
    check(rss == sorted(rss) and rss[-1] <= report["peak_rss_bytes"],
          "D4740 process high-water RSS is inconsistent across append-only timings")
    known_seconds = sum(float(row["seconds"]) for row in rows)
    known_seconds += sum(report.get("repeat_cache_construction_seconds", {}).values())
    known_seconds += sum(report.get(key, 0.) for key in ("construction_seconds", "numerical_witness_seconds"))
    check(known_seconds <= report["wall_seconds"], "D4740 total phase timings exceed measured wall time")
    sizes = {path.name: path.stat().st_size for path in case.iterdir() if path.is_file()}
    return {"rows_verified": len(rows), "expected_complete_rows": len(grid), "cold_theta_sha256": rows[0]["theta_sha256"],
            "all_timing_and_likelihood_rows_reconciled": True, "registered_theta_matched_reference_rows": matched_rows,
            "cold_prefix_sha256": prefixes.get("first-cold.csv", {}).get("sha256"),
            "retained_csv_prefixes": prefixes,
            "observed_same_theta_likelihood_gap_nat": maximum, "same_theta_density_pairs": len(gaps),
            "known_seconds_accounted": known_seconds, "max_observed_row_process_rss_bytes": rss[-1],
            "process_rss_after_last_timed_row_extra_bytes": report["peak_rss_bytes"] - rss[-1],
            "evidence_file_bytes": sizes,
            "evidence_total_bytes": sum(sizes.values())}


def audit_physical(case, cfg, protocol_sha, host, local=False):
    path = case / "physical-calls.json"
    frozen = case / "frozen-window.json"
    custody = audit_window_custody(frozen) if frozen.is_file() else None
    if not path.is_file():
        return {"status": "window_verified_no_complete_calls" if custody else "not_measured",
                "remote_budget_passed": False, "frozen_window": custody}
    report = read(path)
    if custody:
        check(report["target"] == "D4740" and sha(frozen) == report["frozen_window_custody_sha256"]
              and custody["portable_runner_source_sha256"] == report["frozen_window_runner_source_sha256"],
              "Portable D4740 complete-call receipt is not bound to the inspected fixed Hann")
        if "binding" in report:
            check(report["binding"]["window_fingerprint"] == custody["transform_fingerprint"],
                  "Reported D4740 complete call used a different transform")
    raw = case / "physical-calls.csv"
    inventory = case / "gpu-device.log"
    check(report["protocol_sha256"] == protocol_sha
          and sha(inventory) == report["machine"]["gpu_inventory_sha256"]
          and report["benchmark_code_sha256"] == sha(SCRIPTS / "benchmark-tdcii-v193-step0608-physical.py"),
          "Physical call evidence no longer matches its evaluator or hardware inventory")
    remote = not local and report["server_qualified"]
    check(not remote or (host and report["machine"]["linux"] and "A800" in inventory.read_text()
                         and report["machine"]["server_qualified"]
                         and all(report["machine"]["threads"][key] == "1" for key in VARIABLES if key != "MKL_NUM_THREADS")),
          "Physical-call rows do not match the checked A800 host and CPU execution mode")
    check(not local or not report["server_qualified"], "Local diagnostic marked A800 qualified")
    times = defaultdict(list)
    keys = defaultdict(list)
    peak_rows = []
    full_rows = []
    target = Path(cfg["physical"]["target_config"])
    bounds = np.asarray(read(target)["prior_bounds"])
    if raw.is_file():
        check(sha(raw) == report["raw_csv_sha256"] and raw.stat().st_size == report["csv_bytes"],
              "Physical-call CSV differs after transfer")
        with raw.open(newline="") as stream:
            for row in csv.DictReader(stream):
                stamp = row["stratum"], row["phase"]
                theta = np.asarray(json.loads(row["theta_json"]), dtype="<f8")
                duration = float(row["seconds"])
                peak = int(row["peak_rss_bytes"])
                check(theta.shape == (10,) and np.isfinite(theta).all()
                      and np.all(bounds[:, 0] < theta) and np.all(theta < bounds[:, 1])
                      and sha256(theta.tobytes()).hexdigest() == row["theta_sha256"],
                      "Physical call point hash or parameter domain changed")
                check(finite_number(duration) and duration > 0 and peak > 0
                      and all(isfinite(float(row[f"log_likelihood_{law}"])) for law in report["laws"]),
                      "Physical-call row is incomplete or non-finite")
                parts = [row[key] for key in ("covariance_seconds", "factor_seconds", "density_action_seconds")]
                if any(parts):
                    check(all(parts) and all(nonnegative(float(part)) for part in parts)
                          and sum(map(float, parts)) <= duration + 1e-12, "Component timing exceeds complete call")
                if custody:
                    full_rows.append(row)
                times[stamp].append(duration)
                keys[stamp].append(row["theta_sha256"])
                peak_rows.append(peak)
    else:
        check(not report["passed"] and not report["complete_timing_panel"] and report["raw_csv_sha256"] is None,
              "Completed physical panel is missing original timings")
    pooled = []
    medians = {}
    for stratum in ("cold", *cfg["physical"]["strata"]):
        for phase in ("warmup", "unique_full_evaluation", "repeated_same_parameter_without_memoization",
                      "same_parameter_reused_factor_density", "density_uncached"):
            stamp = stratum, phase
            if stamp not in times:
                continue
            arr = np.asarray(times[stamp])
            subtotal = report["summary_by_stratum"][stratum][phase]
            stats = [len(arr), np.median(arr), np.mean(arr), np.percentile(arr, 95)]
            check(all(close(left, right) for left, right in zip(stats, [subtotal[key] for key in
                      ("count", "median_seconds", "mean_seconds", "p95_seconds")], strict=True)),
                  "Physical-call raw timing statistic changed")
            if phase == "unique_full_evaluation":
                pooled.extend(keys[stamp])
                medians[stratum] = float(stats[1])
            if phase == "repeated_same_parameter_without_memoization":
                check(len(set(keys[stamp])) == 1
                      and keys[stamp][0] == keys[stratum, "unique_full_evaluation"][0],
                      "The same-point timing series mixed parameters")
    check(len(pooled) == len(set(pooled)), "Duplicate physical theta across original strata")
    settings, budgets = cfg["physical"], cfg["budgets"]
    full_expected = settings["unique_calls_per_stratum"]
    complete = all(len(times[k, "unique_full_evaluation"]) == full_expected for k in settings["strata"])
    check(complete == report["complete_timing_panel"], "Complete-physical sample count changed")
    if complete:
        check(all(len(times[k, "warmup"]) == settings["warmup_per_stratum"]
                  and len(times[k, "repeated_same_parameter_without_memoization"]) == settings["repeated_calls_per_stratum"]
                  for k in settings["strata"]), "Missing registered warm-up or reuse timing rows")
    details = audit_full_panel(case, report, settings, budgets, full_rows, complete, local) if custody else None
    checked = report["numerical_witness"]
    if complete:
        check(checked["passed"], "Timed completed physical panel did not pass its prior numerical witness")
    if checked["passed"]:
        if report["target"] == "D4740":
            exact = read("configs/research/route-b/v193-step0605/protocol.json")
            exact_nodes = len(exact["full_matrix"]["parameter_nodes"])
            exact_budget = exact["error_budget"]
            check(checked["inherited_archived_abs_gate_nat"] == exact_budget["full_direct_reference_absolute_nat_max"]
                  and checked["same_matrix_gate_nat"] == 1e-7
                  and max(checked["hist_abs_max_nat"], checked["paired_abs_max_nat"]) <= checked["inherited_archived_abs_gate_nat"]
                  and (checked["same_matrix_abs_max_nat"] is None
                       or checked["same_matrix_abs_max_nat"] <= checked["same_matrix_gate_nat"]),
                  "D4740 numerical witness not supported by reported errors")
            if complete:
                check(checked["archived_parameter_nodes"] == exact_nodes and checked["new_same_matrix_nodes"] == 9
                      and checked["same_matrix_abs_max_nat"] is not None
                      and report["binding"]["rank_truncation"] is False
                      and report["binding"]["frozen_source_ids"] is True
                      and report["real_dimension"] == settings["reference_full_dim"],
                      "Complete D4740 omitted the archived or same-matrix witness denominator")
        else:
            check(checked["abs_max_nat"] <= settings["gates"]["projected_abs_max_nat"],
                  "Projected numerical witness exceeds the original gate")
    label = "D" if report["target"].startswith("D") else "B"
    measured_caps = (report["peak_rss_bytes"] <= budgets["job_cpu_rss_gib_max"] * GIB
                     and report["wall_seconds"] <= budgets["first_budget_wall_hours_max"] * 3600.
                     and report["csv_bytes"] <= budgets["disk_gib_max"] * GIB)
    if peak_rows:
        check(max(peak_rows) <= report["peak_rss_bytes"], "Physical process high-water RSS omits a measured sample")
    if details and "evidence_total_bytes" in details:
        check(details["evidence_total_bytes"] <= budgets["disk_gib_max"] * GIB,
              "Full D4740 evidence exceeds the originally registered disk limit")
    gate = complete and all(v <= budgets[f"{label}_median_seconds_max"] for v in medians.values())
    check(gate == report["call_budget_passed"] and measured_caps == report["resource_caps_passed"]
          and (remote and gate and checked["passed"] and measured_caps) == report["passed"],
          "Raw statistics do not agree with physical acceptance decision")
    return {"status": report["result_status"], "numeric_witness_passed": checked["passed"], "scope": report["scope"],
            "verified_unique_points": len(pooled), "unique_median_seconds_by_stratum": medians,
            "available_raw_receipts_verified": True, "remote_budget_passed": report["passed"],
            "total_elapsed_seconds": report["wall_seconds"], "peak_ram_bytes": report["peak_rss_bytes"],
            "frozen_window": custody, **({"full_d4740_raw_panel": details,
                                          "recorded_full_d4740_numerical_witness": checked,
                                          "full_d4740_call_median_gate_seconds": budgets["D_median_seconds_max"]}
                                         if details else {})}


def audit(root, protocol_path):
    cfg = read(protocol_path)
    protocol_sha = sha(protocol_path)
    host = audit_host(root, protocol_sha)
    authentic = host["authenticated_machine_verified"]
    cases = [f"{target}-{law}" for target in cfg["chains"]["target_ids"] for law in cfg["chains"]["laws"]]
    calls = {case: audit_physical(root / "physical" / case, cfg, protocol_sha, authentic)
             for case in [*cases, "D4740"]}
    extra_d = root / "physical" / "D4740-frozen-window"
    if extra_d.exists():
        calls["D4740-frozen-window"] = audit_physical(extra_d, cfg, protocol_sha, authentic)
    elif (root / "d4740-preflight-window.json").is_file():
        calls["D4740-frozen-window"] = {"status": "window_verified_no_complete_calls",
                                        "remote_budget_passed": False,
                                        "frozen_window": audit_window_custody(root / "d4740-preflight-window.json")}
    chains = {f"{target}-{law}": audit_chains(root / "chains" / f"{target}-{law}", cfg, protocol_sha,
                                             authentic, target, law)
              for target in cfg["chains"]["target_ids"] for law in cfg["chains"]["laws"]}
    local = root / "local-smoke"
    return {"protocol_sha256": protocol_sha, "host": host, "physical": calls, "chains": chains,
            "local_smoke": {"D60-G-chains": audit_chains(local / "D60-G-chains", cfg, protocol_sha, False, "D60", "G", True),
                            "projected": {case: audit_physical(local / "projected" / case, cfg, protocol_sha, False, True)
                                          for case in cases}},
            "all_available_raw_receipts_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.protocol)
    with args.out.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
