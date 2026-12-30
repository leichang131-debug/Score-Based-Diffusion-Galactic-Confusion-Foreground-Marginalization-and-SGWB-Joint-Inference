#!/usr/bin/env python3
"""Recheck registered Development A tail artifacts without restoring any RNG stream."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import numpy as np


PROTOCOL = "cb53bc59bfaa49fa53a13756bc59c9ead34317b617658cee1504341120b138a0"
DESIGN = Path("configs/research/route-b/v194-step065a-tail-design/protocol.json")
REGISTRATION = Path("configs/research/route-b/v193-step065a/protocol.json")
ARCHIVE = Path("results/research/route-b/v193-step065a")
HEX = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def unique_fingerprint(code, seen, message):
    require(HEX.fullmatch(code) and code not in seen, message)
    seen.add(code)


def pair_block_integrity(ordered, blocks):
    for block in blocks:
        begin, end = block["draw_index_first"], block["draw_index_stop"]
        require(array_digest(ordered[:, :, begin:end]) == block["raw_pair_sha256"],
                "Raw G/P pair block lost its frozen order or contents")


def array_digest(value):
    return digest(np.ascontiguousarray(value, dtype="<f8").tobytes())


@contextmanager
def timed(metrics, field):
    cpu, wall = time.process_time(), time.perf_counter()
    yield
    row = metrics.setdefault(field, {"cpu_seconds": 0.0, "wall_seconds": 0.0})
    row["cpu_seconds"] += time.process_time() - cpu
    row["wall_seconds"] += time.perf_counter() - wall


def manifest(repo, commit, relative):
    named = subprocess.check_output(
        ["git", "show", f"{commit}:{relative.as_posix()}"], cwd=repo,
    )
    require(named == (repo / relative).read_bytes(), f"Archive index changed: {relative}")
    return named


def arrays_and_bindings(repo, protocol, old, parent):
    frozen = manifest(repo, protocol["parent_commit"], ARCHIVE / "SHA256SUMS")
    files = {}
    for line in frozen.decode().splitlines():
        fingerprint, filename = line.split(maxsplit=1)
        require(HEX.fullmatch(fingerprint) and filename not in files, "Malformed archive SHA index")
        files[filename] = fingerprint
    names = [name for name in files if name.startswith("development-a/center-") and name.endswith(".npz")]
    require(len(names) == 52, "Changed Development A archive denominator")
    registry = (repo / ARCHIVE / "development-a-registry.json").read_bytes()
    require(digest(registry) == files["development-a-registry.json"], "Changed Development A registry")
    stored = json.loads(registry)
    require(stored["stream"] == "development_a" and set(stored["sealed"]) == {"development_b", "confirmation_a", "confirmation_b"}, "Unregistered archive stream")
    data = {row["id"]: row for row in stored["centers"]}
    n, d = stored["draws_per_center"], protocol["projection"]["dimension"]
    require(stored["registered_centers"] == len(data) == 52 and n == 16, "Changed archive registration")
    history = old["physical_runner"]
    paths = old["layout"]["full_fft_bin_inclusive"]
    lower, upper = paths
    masks = {}
    # Only the public fixed probe key is reopened. It creates directions, never observations.
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([
        history["tail_projection_root"], history["root_roles"]["diagnostic_projection"],
    ])))
    full = generator.standard_normal((history["tail_projection_count"], d))
    for window in old["windows"]:
        name = window["id"]
        select = np.arange(d).reshape(2, upper - lower + 1, 6)
        mask = select[:, np.asarray(window["fft_bins"]) - lower, :].ravel()
        directions = full[:, mask]
        require(len(mask) == parent["windows"][name], f"Window dimensions changed: {name}")
        masks[name] = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    require(list(masks) == list(parent["windows"]), "Archived windows do not match design")
    return files, stored, data, masks, n, digest(frozen), digest(registry)


def replay_control(raw_payload, receipt, probes, parent, repeat_count, dimension):
    stats = {}
    p = [Fraction(str(prob)) for prob in parent["probabilities"]]
    thresholds = [parent["thresholds_gaussian_absolute"][str(float(prob))] for prob in p]
    source = np.load(BytesIO(raw_payload), allow_pickle=False)
    with source as archive:
        raw = archive["raw_GP"]
        require(raw.shape == (2, repeat_count, dimension), "Incorrect raw G/P shape")
        require(np.isfinite(raw).all(), "Nonfinite raw G/P")
        ordered = raw.transpose(0, 2, 1)
        require(array_digest(ordered) == receipt["raw_GP_sha256"], "Raw G/P origin fingerprint mismatch")
        pair_block_integrity(ordered, receipt["draw_blocks"])
        for name, directions in probes.items():
            z = archive[name + "__fixed_projections"]
            old = receipt["windows"][name]
            require(old["dimension"] == probes[name].shape[1] and old["tail_denominator_per_law"] == repeat_count,
                    f"Archive denominator mismatch: {name}")
            require(array_digest(directions) == receipt["custody"]["source_and_model_custody"][
                "independent_probe_sha256"][name], f"Archived probes disagree: {name}")
            require(z.shape == (2, repeat_count, len(directions)) and np.isfinite(z).all(),
                    f"Unusable archived projection input: {name}")
            require(name + "__white_GP" not in archive, "Frozen archive unexpectedly includes white charts")
            amplitude = np.abs(z)
            events = amplitude[:, :, None, :] > np.asarray(thresholds)[None, None, :, None]
            joint_indices = parent["comparison"]["joint_projections"]
            joint = events[:, :, 0, joint_indices[0]] & events[:, :, 0, joint_indices[1]]
            require(np.array_equal(events, archive[name + "__tail_events"]) and np.array_equal(
                joint, archive[name + "__joint_tail_events"]), f"Archived tail event indicators changed: {name}")
            require(events.sum(axis=1).tolist() == old["tail_counts_by_law_prob_projection"] and
                    joint.sum(axis=1).tolist() == old["joint_tail_count_by_law"],
                    f"Archived tail receipt disagrees: {name}")
            ranks = [int((prob.numerator * repeat_count + prob.denominator - 1) // prob.denominator) - 1
                     for prob in p]
            by_sort = np.take(np.sort(amplitude, axis=1, kind="stable"), ranks, axis=1)
            by_partition = np.take(np.partition(amplitude, sorted(set(ranks)), axis=1), ranks, axis=1)
            require(np.array_equal(by_sort, by_partition), f"Inverse empirical quantile failed: {name}")
            margin = np.min(np.abs(amplitude[:, :, None, :] - np.asarray(thresholds)[None, None, :, None]),
                            axis=(0, 1, 3))
            stats[name] = {
                "dimension": old["dimension"], "represented_projection_sha256": array_digest(z),
                "marginal_indicators": int(events.size), "joint_indicators": int(joint.size),
                "marginal_event_count_gp_by_level": events.sum(axis=(1, 3)).tolist(),
                "joint_event_count_gp": joint.sum(axis=1).tolist(),
                "minimum_observed_distance_to_each_threshold": margin.tolist(),
                "absolute_amplitude_quantiles_gp_by_level_and_probe": by_sort.tolist(),
                "absolute_amplitude_quantile_values": int(by_sort.size),
                "inverse_empirical_ranks_1_based": [rank + 1 for rank in ranks],
                "same_chart_raw_vs_projected_recomputed": False,
            }
    return stats


def run_trial(repo, protocol, old, parent):
    metrics = {}
    with timed(metrics, "manifest_registry_and_fixed_probes"):
        files, registry, registered, probes, repeats, index_sha, registry_sha = arrays_and_bindings(
            repo, protocol, old, parent)
    ids = protocol["projection"]["archive_control_ids"]
    dimension = protocol["projection"]["dimension"]
    if ids != ["a-000", "a-012", "a-024", "a-048"]:
        raise ValueError("Archive controls changed")
    raw_witnesses, roles, identity = set(), set(), set()
    census = []
    for cid in ids:
        center = registered[cid]
        ordinal = center["ordinal"]
        sub = f"development-a/center-{ordinal:03d}"
        npz_name, json_name = sub + ".npz", sub + ".json"
        with timed(metrics, "file_read"):
            payload = (repo / ARCHIVE / npz_name).read_bytes()
            receipt_raw = (repo / ARCHIVE / json_name).read_bytes()
        with timed(metrics, "fingerprint_and_binding"):
            receipt = json.loads(receipt_raw)
            custody = receipt["custody"]
            require(digest(payload) == files[npz_name] == receipt["witness_sha256"] and
                    digest(receipt_raw) == files[json_name] and
                    Path(npz_name).name == receipt["witness_file"], "Archive witness SHA or ID mismatch")
            require(center == receipt["center"] and center["theta_sha256"] == array_digest(center["theta"]),
                    "Unregistered parameter center")
            require(custody["stream"] == registry["stream"] and custody["stream_root"] == registry["stream_root"] and
                    custody["protocol_sha256"] == registry["protocol_sha256"] and
                    custody["registry_sha256"] == registry_sha and custody["draw_order"] == ["G", "P"] and
                    custody["held_out_physical_confirmation_opened"] is False and custody["keep_white"] is False,
                    "Archive custody mismatch")
            require(custody["source_and_model_custody"]["source_bank_sha256"] ==
                    old["pinned_sha256"]["results/research/route-b/v193-step063/source-bank.json"],
                    "Historical source identity changed")
            fail_if_duplicate = (receipt["raw_GP_sha256"], center["theta_sha256"])
            require(len(identity.intersection(fail_if_duplicate)) == 0, "Repeated control observation or center")
            identity.update(fail_if_duplicate)
            expected_sources = protocol["projection"]["source_count"]
            require(receipt["independent_source_count"] == expected_sources, "Archive source count mismatch")
            block_size = old["physical_runner"]["draw_block_size"]
            starts = list(range(0, repeats, block_size))
            blocks = receipt["draw_blocks"]
            require(len(blocks) == len(starts), "Incomplete archive pair blocks")
            for first, row in zip(starts, blocks, strict=True):
                require(row["ordinal"] == ordinal and row["source_count"] == expected_sources and
                        row["draw_index_first"] == first and row["draw_index_stop"] == min(first + block_size, repeats),
                        "Archive pair block registry mismatch")
                for field in ("stationary_innovations_sha256", "matched_gaussian_coefficient_sha256", "phase_sha256"):
                    code = row[field]
                    unique_fingerprint(code, roles, "Archive random realization is duplicated")
                unique_fingerprint(row["raw_pair_sha256"], raw_witnesses, "Archive raw pair block is duplicated")
        with timed(metrics, "archive_decompress_array_audit_and_statistic"):
            stats = replay_control(payload, receipt, probes, parent, repeats, dimension)
        census.append({
            "id": cid, "layer": center["layer"], "pair_draw_count": repeats, "pair_block_count": len(blocks),
            "archive_observations_sha256": receipt["raw_GP_sha256"], "archive_witness_sha256": receipt["witness_sha256"],
            "archive_receipt_sha256": files[json_name], "bytes_read": len(payload) + len(receipt_raw),
            "windows": stats, "independent_white_charts_present": False,
        })
    return census, metrics, index_sha, registry_sha, len(raw_witnesses), len(roles)


def rejection_tests(repo):
    """Swap two archived P replicates in memory and verify the block validator rejects."""
    prefix = repo / ARCHIVE / "development-a" / "center-000"
    receipt = json.loads(prefix.with_suffix(".json").read_bytes())
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        raw = archive["raw_GP"]
    raw[1, :2] = raw[1, [1, 0]]
    try:
        pair_block_integrity(raw.transpose(0, 2, 1), receipt["draw_blocks"])
    except ValueError as failure:
        require("lost its frozen order" in str(failure), "Unexpected pair rejection")
    else:
        raise ValueError("The audit accepted reordered archived P replicates")
    code = receipt["draw_blocks"][0]["phase_sha256"]
    try:
        unique_fingerprint(code, {code}, "Archive random realization is duplicated")
    except ValueError as failure:
        require("duplicated" in str(failure), "Unexpected duplicate realization rejection")
    else:
        raise ValueError("The audit accepted a duplicate random realization")
    return {"P_only_pair_permutation_detected": True, "duplicate_role_fingerprint_rejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = args.protocol.read_bytes()
    require(digest(frozen) == PROTOCOL, "Frozen Workline E engineering protocol SHA mismatch")
    protocol = json.loads(frozen)
    require(protocol["scope"] == "full_shape_synthetic_and_read_only_archive" and
            protocol["held"]["new_physical_draws"] == 0, "Unexpected observation authorization")
    p = (args.repo / DESIGN).read_bytes()
    require(digest(p) == protocol["pinned_inputs_sha256"][DESIGN.as_posix()], "Parent design changed")
    parent = json.loads(p)
    frozen_old = (args.repo / REGISTRATION).read_bytes()
    require(digest(frozen_old) == parent["inputs_sha256"][REGISTRATION.as_posix()], "Archived model changed")
    old = json.loads(frozen_old)
    trials = []
    for trial in range(protocol["projection"]["minimum_timing_trials"]):
        census, timing, index_sha, registry_sha, blocks, roles = run_trial(args.repo, protocol, old, parent)
        if trial == 0:
            reference = census
        require(census == reference, "Deterministic archive replay changed")
        trials.append(timing)
    windows = [values for item in reference for values in item["windows"].values()]
    median = {
        key: {metric: statistics.median(replay[key][metric] for replay in trials)
              for metric in ("cpu_seconds", "wall_seconds")}
        for key in trials[0]
    }
    result = {
        "scope": "read_only_development_a_archive",
        "protocol_sha256": digest(frozen),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "archive_manifest_sha256": index_sha,
        "archive_registry_sha256": registry_sha,
        "centers_checked": len(reference),
        "paired_g_p_observations_checked": sum(x["pair_draw_count"] for x in reference),
        "raw_pair_blocks_checked": blocks,
        "recorded_random_role_fingerprints_checked_without_draws": roles,
        "marginal_indicators_checked": sum(x["marginal_indicators"] for x in windows),
        "joint_indicators_checked": sum(x["joint_indicators"] for x in windows),
        "empirical_quantile_values_independently_cross_checked": sum(x["absolute_amplitude_quantile_values"] for x in windows),
        "same_chart_raw_vs_projected_recomputed": False,
        "negative_controls": rejection_tests(args.repo),
        "restriction": "The original Development A receipts explicitly set keep_white=false. The archive binds the raw "
                       "G/P array and fixed projection arrays to the same witness and draw order. It supplies neither "
                       "a same-chart whitened G/P array nor the original factor bytes bound for this replay. Rebuilt "
                       "chart artifacts cannot establish equivalence of the unavailable historical original factors.",
        "cold_os_cache_controlled": False,
        "cpu_scope": "Calling Python process; Git manifest subprocess wall included but child CPU excluded.",
        "observed_staged_timings": trials,
        "median_staged_timings": median,
        "archive_witness_bytes_read_per_trial": sum(item["bytes_read"] for item in reference),
        "held": protocol["held"],
        "controls": reference,
        "passed": True,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
