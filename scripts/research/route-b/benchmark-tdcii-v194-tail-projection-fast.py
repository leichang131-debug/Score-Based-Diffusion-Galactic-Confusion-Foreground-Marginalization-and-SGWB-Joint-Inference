#!/usr/bin/env python3
"""Benchmark same-key direct tails on a full-shape local synthetic fixture."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cholesky, solve_triangular

PIN = "cb53bc59bfaa49fa53a13756bc59c9ead34317b617658cee1504341120b138a0"
PARENT = Path("configs/research/route-b/v194-step065a-tail-design/protocol.json")
ORIGINAL = Path("results/research/route-b/v193-step063/source-bank.json")
CUSTODY = Path("results/research/route-b/v193-step065a-development-reference/bank-custody.json")
HELPER = Path("scripts/research/route-b/verify-tdcii-v194-step065a-tail-projections.py")
DRAW_BLOCK = 8
EPS = np.finfo(np.float64).eps


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest_arrays(*arrays):
    state = hashlib.sha256()
    for array in arrays:
        dense = np.ascontiguousarray(array)
        state.update(encoded([dense.shape, dense.dtype.str]))
        state.update(memoryview(dense).cast("B"))
    return state.hexdigest()


def read_inputs(protocol_path):
    raw = protocol_path.read_bytes()
    check(digest(raw) == PIN, "Changed frozen engineering protocol")
    protocol = json.loads(raw)
    check(protocol["scope"] == "full_shape_synthetic_and_read_only_archive", "Changed execution scope")
    for path, expected in protocol["pinned_inputs_sha256"].items():
        check(digest(Path(path).read_bytes()) == expected, f"Changed pinned input: {path}")
    records = []
    for path in (ORIGINAL, CUSTODY):
        tracked = subprocess.check_output(["git", "show", f"{protocol['parent_commit']}:{path}"])
        check(path.read_bytes() == tracked, f"Changed archived shape record: {path}")
        records.append(json.loads(tracked))

    py_spec = spec_from_file_location("tail_projection_parent", HELPER)
    parent = module_from_spec(py_spec)
    py_spec.loader.exec_module(parent)
    return protocol, json.loads(PARENT.read_bytes()), parent, records


@contextmanager
def measure(samples):
    cpu_start, wall_start = process_time(), perf_counter()
    yield
    samples.append({"cpu_seconds": process_time() - cpu_start,
                    "wall_seconds": perf_counter() - wall_start})


def spread(values):
    return {"minimum": min(values), "median": statistics.median(values),
            "maximum": max(values)}


def timing(samples, pairs=None):
    result = {field: spread([row[field] for row in samples])
              for field in ("cpu_seconds", "wall_seconds")}
    result["trials"] = samples
    if pairs is not None:
        result["cpu_seconds_per_pair"] = spread([row["cpu_seconds"] / pairs for row in samples])
    return result


def gamma(count):
    return count * EPS / (1 - count * EPS)


def rng(root, *roles):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, *roles])))


@dataclass(frozen=True)
class SourceBlock:
    band: int
    columns: np.ndarray
    rows: slice
    offsets: slice


def synthetic_batch_shapes(spec, banks):
    """Borrow archive shape only, never archived physical coefficients or phases."""
    original, custody = banks
    dimension = spec["dimension"]
    band_count = spec["covariance_bands"]
    source_count = spec["source_count"]
    sizes = {x["file"]: x["bytes"] for x in custody["artifacts"] if x["kind"] == "coefficient"}
    check(len(sizes) == len(original["coefficient_files"]) == spec["source_batches"],
          "Archived source-batch denominator changed")

    # The archived bank uses five stored NPY members. Determine the container
    # overhead from the same file layout and subtract byte sizes analytically.
    from io import BytesIO
    serialization = BytesIO()
    column = np.zeros(1, dtype=np.int64)
    coefficient = np.zeros((1, 1), dtype=np.float64)
    np.savez(serialization, columns=column, source_rows=column, source_ids=column,
             cosine=coefficient, sine=coefficient)
    storage_overhead = serialization.tell() - (24 + 16)

    blocks = []
    sizes_by_band = np.bincount([x["band_index"] for x in original["coefficient_files"]], minlength=band_count)
    check(len(sizes_by_band) == band_count and np.all(sizes_by_band > 0), "Incomplete archived bands")
    source_at = offset = 0
    band_ordinals = np.zeros(band_count, dtype=np.int64)
    bins = dimension // 12
    master = np.arange(dimension, dtype=np.int64).reshape(2, bins, 6)
    for item in original["coefficient_files"]:
        count, band = item["count"], item["band_index"]
        width, remainder = divmod(sizes[item["file"]] - storage_overhead - 16 * count, 16 * count + 8)
        check(remainder == 0 and width % 12 == 0 and 12 <= width <= dimension,
              "Archive byte count cannot resolve a coherent window footprint")
        width_bins = width // 12
        phase_in_band = (band_ordinals[band] + 0.5) / sizes_by_band[band]
        midpoint = int((band + phase_in_band) * bins / band_count)
        start = min(max(0, midpoint - width_bins // 2), bins - width_bins)
        columns = master[:, start : start + width_bins, :].ravel()
        blocks.append(SourceBlock(band, columns, slice(source_at, source_at + count),
                                  slice(offset, offset + count * width)))
        source_at += count
        offset += count * width
        band_ordinals[band] += 1
    check(source_at == source_count, "Incomplete synthetic source roster")
    return blocks, offset


def build_fixture(spec, blocks, elements, directory):
    """Create on-disk synthetic coefficient tiles and seven coherent half-Grams."""
    count, dimension = spec["source_count"], spec["dimension"]
    band_count, root = spec["covariance_bands"], spec["synthetic_root"]
    bank_path = directory / "synthetic-quadratures.bin"
    store = np.memmap(bank_path, dtype=np.float64, mode="w+", shape=(2, elements))
    foreground = [np.zeros((dimension, dimension)) for _ in range(band_count)]
    column_totals = np.zeros(dimension, dtype=np.int64)
    for block in blocks:
        column_totals[block.columns] += block.rows.stop - block.rows.start
    check(column_totals.max() <= count and np.all(column_totals > 0), "Synthetic coordinates have incomplete coverage")
    for ix, block in enumerate(blocks):
        width = len(block.columns)
        rows = block.rows.stop - block.rows.start
        scale = .1 / np.sqrt(column_totals[block.columns])
        a, b = rng(root, 1, ix).standard_normal((2, rows, width)) * scale
        store[0, block.offsets] = a.ravel()
        store[1, block.offsets] = b.ravel()
        foreground[block.band][np.ix_(block.columns, block.columns)] += (a.T @ a + b.T @ b) / 2
    store.flush()
    del store
    return bank_path, foreground, column_totals


def factor_and_adjoint(spec, shapes, bands, stationary_root, band_weights, probe_table):
    """Assemble seven dense bands, equilibrate, factor and solve all 72 RHS."""
    dimension = spec["dimension"]
    covariance = (stationary_root @ stationary_root.T).toarray()
    for weight, term in zip(band_weights, bands, strict=True):
        np.add(covariance, term * weight, out=covariance)
    windows = []
    for name, columns in shapes.items():
        sub = covariance[np.ix_(columns, columns)]
        scale = np.sqrt(np.diag(sub))
        corr = sub / scale[:, None] / scale[None, :]
        lower = cholesky(corr, lower=True, check_finite=False, overwrite_a=True)
        probes = probe_table[name]
        pull = solve_triangular(lower, probes.T, lower=True, trans="T", check_finite=False).T / scale
        windows.append((name, columns, probes, scale, lower, pull))
    rows = spec["probes_per_window"]
    padded = np.zeros((rows * len(windows), dimension))
    for i, (_, columns, _, _, _, pull) in enumerate(windows):
        padded[i * rows : (i + 1) * rows, columns] = pull
    return windows, padded, padded @ stationary_root


def read_bank(bank, block):
    rows = block.rows.stop - block.rows.start
    width = len(block.columns)
    return bank[:, block.offsets].reshape(2, rows, width)


def project_cache(spec, blocks, store, band_weights, padded):
    projections, source_count = padded.shape[0], spec["source_count"]
    tables = np.empty((2, projections, source_count))
    turn_by_band = np.sqrt(band_weights)
    magnitude = np.zeros(spec["dimension"])
    pads = {block.columns.tobytes(): np.ascontiguousarray(padded[:, block.columns])
            for block in blocks}
    for block in blocks:
        a, b = read_bank(store, block) * turn_by_band[block.band]
        local = pads[block.columns.tobytes()]
        tables[0, :, block.rows] = local @ a.T
        tables[1, :, block.rows] = local @ b.T
        magnitude[block.columns] += np.sum(np.abs(a) + np.abs(b), axis=0)
    return tables, magnitude


def error_geometry(windows, padded, stationary_root, source_magnitude):
    """Conservative synthetic precompute for shared threshold guards.

    With represented chart L and scale D, exact pullback solves U D L = H.
    Row diagonal dominance bounds ||L^-1||_inf. Bounds use absolute
    coefficient sums and measured maximum innovations, without full y.
    """
    noise_magnitude = np.asarray(abs(stationary_root).sum(axis=1)).ravel()
    coefficient = []
    for _, columns, probes, scale, lower, pull in windows:
        scaled_pull = pull * scale[None, :]
        absolute_lower = np.abs(lower)
        diagonal = np.diag(absolute_lower)
        half_margin = .5 * np.min(2 * diagonal - absolute_lower.sum(axis=1))
        check(half_margin > 0, "Near threshold cannot be certified by the synthetic chart bound")
        abs_action = np.abs(scaled_pull) @ absolute_lower
        residual = (np.abs(probes - scaled_pull @ lower)
                    + gamma(len(scale) + 8) * (np.abs(probes) + abs_action))
        # Multiply residual after the inverse infinity-norm bound. Use twice the
        # absolute sum margin and include a separate reduction term.
        coefficient.append(residual.sum(axis=1) / half_margin)
    return (np.abs(padded) @ source_magnitude, np.abs(padded) @ noise_magnitude,
            source_magnitude, noise_magnitude, coefficient)


def draw_inputs(spec, start, stop):
    root, count, dimension = spec["synthetic_root"], spec["source_count"], spec["dimension"]
    noise = np.empty((dimension, stop - start))
    gaussian = np.empty((2, count, stop - start))
    angles = np.empty((count, stop - start))
    for i, ordinal in enumerate(range(start, stop)):
        noise[:, i] = rng(root, 2, ordinal).standard_normal(dimension)
        gaussian[:, :, i] = rng(root, 3, ordinal).standard_normal((2, count)) / np.sqrt(2.)
        angles[:, i] = rng(root, 4, ordinal).uniform(0., 2 * np.pi, count)
    physical = np.stack((np.cos(angles), np.sin(angles)))
    return noise, gaussian, physical


def direct_block(spec, start, stop, tables, noise_table, geometry, windows, max_width):
    noise, gaussian, physical = draw_inputs(spec, start, stop)
    noise_term = noise_table @ noise
    direct = np.stack([noise_term + tables[0] @ law[0] + tables[1] @ law[1]
                       for law in (gaussian, physical)])
    common_max = np.max(np.abs(noise), axis=0)
    source_max = np.stack((np.max(np.abs(gaussian), axis=(0, 1)), np.ones(stop - start)))
    source_row, noise_row, source_abs, noise_abs, coefficients = geometry
    magnitude = (source_row[None, :, None] * source_max[:, None, :]
                 + noise_row[None, :, None] * common_max[None, None, :])
    radius = 4 * gamma(spec["source_count"] + spec["dimension"] + max_width) * magnitude
    width = spec["probes_per_window"]
    for i, (_, columns, _, scale, _, _) in enumerate(windows):
        scale_abs_max = (
            np.max(source_abs[columns] / scale) * source_max
            + np.max(noise_abs[columns] / scale) * common_max[None, :]
        )
        chart_bound = coefficients[i][None, :, None] * scale_abs_max[:, None, :]
        radius[:, i * width : (i + 1) * width, :] += chart_bound
    return direct, np.nextafter(radius, np.inf)


def full_block(spec, start, stop, blocks, store, band_weights, stationary, windows):
    """Independent synthesis acts on all 4,740 real coordinates first."""
    noise, gaussian, physical = draw_inputs(spec, start, stop)
    reference = np.stack([stationary @ noise] * 2)
    raw_abs = np.stack([abs(stationary) @ np.abs(noise)] * 2)
    turn_by_band = np.sqrt(band_weights)
    for block in blocks:
        a, b = read_bank(store, block) * turn_by_band[block.band]
        for index, law in enumerate((gaussian, physical)):
            values = law[:, block.rows]
            reference[index, block.columns] += a.T @ values[0] + b.T @ values[1]
            raw_abs[index, block.columns] += np.abs(a.T) @ np.abs(values[0]) + np.abs(b.T) @ np.abs(values[1])

    projected, radii = [], []
    for _, columns, probes, scale, lower, pull in windows:
        values = reference[:, columns] / scale[:, None]
        white = np.stack([solve_triangular(lower, each, lower=True, check_finite=False) for each in values])
        projected.append(np.stack([probes @ one for one in white]))
        projection_error = np.stack([
            gamma(len(columns) + 6) * (np.abs(probes) @ np.abs(one)) for one in white])
        algebra_error = []
        # Independently bound complete-observation synthesis, triangular solve
        # and test projection in the represented equilibrated chart.
        abs_lower = np.abs(lower)
        inverse_bound = 2 / np.min(2 * np.diag(abs_lower) - abs_lower.sum(axis=1))
        exact_pull_error = (np.abs(probes - (pull * scale) @ lower)
                            + gamma(len(scale)+8) * (np.abs(probes) + np.abs(pull * scale) @ abs_lower))
        pull_norms = np.sum(np.abs(pull * scale), axis=1) + inverse_bound * exact_pull_error.sum(axis=1)
        for law in range(2):
            residual = np.abs(values[law] - lower @ white[law])
            residual += gamma(len(columns) + 8) * (np.abs(values[law]) + abs_lower @ np.abs(white[law]))
            synthesis = 2 * gamma(spec["source_count"] + len(blocks) + len(columns)) * (raw_abs[law, columns] / scale[:, None])
            max_residual = np.max(synthesis + residual, axis=0)
            algebra_error.append(pull_norms[:, None] * max_residual[None, :])
        radii.append(np.nextafter(projection_error + np.stack(algebra_error), np.inf))
    return np.concatenate(projected, axis=1), np.concatenate(radii, axis=1)


def guarded_events(parent, values, radii, thresholds, fallback):
    results, fallbacks = [], 0
    for law, (data, radius) in enumerate(zip(values, radii, strict=True)):
        values_by_threshold, used = parent.guarded_exceed(
            data, radius, thresholds, lambda p, i, t: fallback(law, p, i, t))
        results.append(values_by_threshold)
        fallbacks += used
    marginals = np.stack(results)
    shaped = marginals.reshape(2, len(thresholds), 3, 24, values.shape[-1])
    joint = shaped[:, 0, :, 0] & shaped[:, 0, :, 1]
    return marginals, joint, fallbacks



def checked_amplitude_quantiles(control, control_radius, oracle, oracle_radius, levels, tolerance):
    """Apply the same empirical rank to point values and monotone envelopes."""
    point, reference = np.abs(control), np.abs(oracle)
    point_low = np.maximum(np.nextafter(point - control_radius, -np.inf), 0)
    point_high = np.nextafter(point + control_radius, np.inf)
    reference_low = np.maximum(np.nextafter(reference - oracle_radius, -np.inf), 0)
    reference_high = np.nextafter(reference + oracle_radius, np.inf)
    output = []
    for level in levels:
        rank = math.ceil(level * point.shape[-1]) - 1

        def at_rank(value):
            return np.partition(value, rank, axis=-1)[..., rank]

        low, high = at_rank(point_low), at_rank(point_high)
        full_low, full_high = at_rank(reference_low), at_rank(reference_high)
        estimate, expected = at_rank(point), at_rank(reference)
        error = float(np.max(np.abs(estimate - expected)))
        check(np.all(low <= high) and np.all(full_low <= full_high)
              and np.all(low <= full_high) and np.all(full_low <= high) and error <= tolerance,
              "Synthetic empirical amplitude quantile or enclosure disagrees")
        output.append({"probability": level, "one_based_rank": rank + 1, "cells": int(estimate.size),
                       "max_empirical_amplitude_quantile_abs_error": error,
                       "max_direct_enclosure_width": float(np.max(high - low)),
                       "all_reference_enclosures_intersect": True})
    return output


def finite_fallback(oracle, radius, law, probe, pair, threshold):
    """Resolve a certified strict event or have the caller refuse the run."""
    amplitude, error = abs(oracle[law, probe, pair]), radius[law, probe, pair]
    if np.nextafter(amplitude - error, -np.inf) > threshold:
        return True
    if np.nextafter(amplitude + error, np.inf) <= threshold:
        return False
    return None


def check_scope_threads():
    names = ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"]
    check(all(os.environ.get(name) == "1" for name in names),
          "Freeze OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1 before launch")
    return {name: os.environ[name] for name in names}


def save_checkpoint(path, state, values, radii):
    """Write an atomic checkpoint. The digest binds arrays and all run inputs."""
    metadata = encoded({"state": state, "arrays_sha256": digest_arrays(values, radii)})
    temp = path.with_name(path.name + ".tmp")
    with temp.open("xb") as output:
        np.savez(output, metadata=np.frombuffer(metadata, dtype=np.uint8), values=values, radii=radii,
                 metadata_sha256=np.frombuffer(digest(metadata).encode(), dtype=np.uint8))
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def read_checkpoint(path, expected, projections):
    with np.load(path, allow_pickle=False) as material:
        check(set(material.files) == {"metadata", "metadata_sha256", "values", "radii"},
              "Checkpoint fields changed")
        meta_bytes = material["metadata"].tobytes()
        check(digest(meta_bytes).encode() == material["metadata_sha256"].tobytes(),
              "Checkpoint metadata digest changed")
        metadata = json.loads(meta_bytes)
        state = metadata["state"]
        end = state["completed_draws"]
        values, radii = material["values"], material["radii"]
    check(state == dict(expected, completed_draws=end), "Checkpoint inputs changed")
    check(type(end) is int and 0 < end < expected["target_draws"] and end % DRAW_BLOCK == 0,
          "Checkpoint completed range changed")
    check(values.shape == radii.shape == (2, projections, end)
          and values.dtype == radii.dtype == np.float64
          and np.isfinite(values).all() and np.isfinite(radii).all() and np.all(radii >= 0)
          and digest_arrays(values, radii) == metadata["arrays_sha256"],
          "Checkpoint arrays damaged, incomplete or reordered")
    return values, radii


def checkpoint_audit(spec, target, direct, expected, root_directory, tables, noise_table):
    completed = 3 * DRAW_BLOCK
    start_values, start_radii = direct(0, completed)
    identity_samples = []
    with measure(identity_samples):
        table_sha = digest_arrays(tables, noise_table)
    state = {"protocol_sha256": PIN, "run_root": spec["synthetic_root"],
             "target_draws": target, "draw_block_size": DRAW_BLOCK,
             "table_sha256": table_sha, "scope": "synthetic_projection_benchmark"}
    verifications = {}
    samples = []
    path = root_directory / "checkpoint.npz"
    with measure(samples):
        save_checkpoint(path, dict(state, completed_draws=completed), start_values, start_radii)
        loaded = read_checkpoint(path, state, start_values.shape[1])
    end = direct(completed, target)
    resumed = [np.concatenate([a, b], axis=-1) for a, b in zip(loaded, end, strict=True)]
    check(digest_arrays(*resumed) == digest_arrays(*expected), "Resume differs bitwise from clean run")

    def fails(label, path, binding):
        try:
            read_checkpoint(path, binding, start_values.shape[1])
        except (ValueError, OSError):
            verifications[label] = True
        else:
            raise ValueError(f"Checkpoint accepted {label}")

    fails("changed_input", path, dict(state, table_sha256="bad"))
    fails("missing_checkpoint", root_directory / "absent.npz", state)
    damaged = root_directory / "damaged.npz"
    with np.load(path, allow_pickle=False) as material:
        content = {key: material[key].copy() for key in material.files}
    content["values"][0, 0, 0] += 1
    np.savez(damaged, **content)
    fails("damaged_arrays", damaged, state)
    return {"completed_draws_before_checkpoint": completed,
            "target_draws": target, "bitwise_resumed_sha256": digest_arrays(*resumed),
            "rejected": verifications, "io": timing(samples),
            "cache_fingerprint_cpu_and_wall": timing(identity_samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    thread_env = check_scope_threads()
    protocol, baseline, parent, banks = read_inputs(args.protocol)
    spec = protocol["projection"]
    root = spec["synthetic_root"]
    dimensions = parent.frozen_window_coordinates(baseline)
    actual_window_dims = list(map(len, dimensions.values()))
    check(actual_window_dims == spec["window_dimensions"], "Synthetic window dimensions changed")
    threshold = [baseline["thresholds_gaussian_absolute"][str(p)] for p in baseline["probabilities"]]
    old_root = json.loads(parent.HISTORICAL_PROTOCOL.read_bytes())["physical_runner"]
    rr = rng(old_root["tail_projection_root"], old_root["root_roles"]["diagnostic_projection"])
    probe_master = rr.standard_normal((spec["probes_per_window"], spec["dimension"]))
    probes = {key: probe_master[:, ix] / np.linalg.norm(probe_master[:, ix], axis=1)[:, None]
              for key, ix in dimensions.items()}
    blocks, elements = synthetic_batch_shapes(spec, banks)
    max_width = max(len(block.columns) for block in blocks)
    band_weights = np.linspace(.8, 1.2, spec["covariance_bands"])
    stationary = parent.synthetic_stationary_root(spec["dimension"], spec["dimension"] // 2)

    fixture_samples, chart_samples, cache_samples = [], [], []
    draws = {}
    with TemporaryDirectory(prefix="tdcii-v194-projection-") as temp:
        scratch = Path(temp)
        with measure(fixture_samples):
            fixture_path, bands, totals = build_fixture(spec, blocks, elements, scratch)
        store = np.memmap(fixture_path, dtype=np.float64, mode="r", shape=(2, elements))
        for _ in range(spec["minimum_timing_trials"]):
            with measure(chart_samples):
                windows, padded, noise_table = factor_and_adjoint(spec, dimensions, bands, stationary,
                                                                  band_weights, probes)
            with measure(cache_samples):
                tables, source_magnitude = project_cache(spec, blocks, store, band_weights, padded)
                geometry = error_geometry(windows, padded, stationary, source_magnitude)

        def direct(lo, hi):
            collected = [
                direct_block(spec, start, min(hi, start + DRAW_BLOCK), tables, noise_table,
                             geometry, windows, max_width) for start in range(lo, hi, DRAW_BLOCK)
            ]
            return tuple(np.concatenate(by_part, axis=-1) for by_part in zip(*collected, strict=True))

        def full(lo, hi):
            return full_block(spec, lo, hi, blocks, store, band_weights, stationary, windows)

        oracle_pairs = spec["max_full_oracle_repeats"]
        oracle_timing = []
        with measure(oracle_timing):
            oracle, oracle_radius = full(0, oracle_pairs)

        def classify(values, radii):
            reference_cache = {}

            def fallback(law, probe, pair, limit):
                pair = int(pair)
                if pair not in reference_cache:
                    reference_cache[pair] = full(pair, pair + 1)
                return finite_fallback(*reference_cache[pair], law, probe, 0, limit)

            return guarded_events(parent, values, radii, threshold, fallback), list(reference_cache)

        # Full oracle itself must robustly classify every actual control.
        reference_events = guarded_events(parent, oracle, oracle_radius, threshold, lambda *args: None)
        for repetitions in spec["benchmark_repeats"]:
            draw_times, event_times, combined, result = [], [], [], None
            for _ in range(spec["minimum_timing_trials"]):
                with measure(combined):
                    with measure(draw_times):
                        values, radii = direct(0, repetitions)
                    with measure(event_times):
                        result, late_pairs = classify(values, radii)
            draws[str(repetitions)] = {
                "keyed_draws_and_projection": timing(draw_times, repetitions),
                "threshold_classification": timing(event_times, repetitions),
                "combined_fast_path": timing(combined, repetitions),
                "last_trial_fallback_count": result[2],
                "last_trial_fallback_draws": late_pairs,
                "last_trial_output_sha256": digest_arrays(values, radii, result[0], result[1]),
            }
        control, control_radii = values[..., :oracle_pairs], radii[..., :oracle_pairs]
        direct_events, _ = classify(control, control_radii)
        error = np.abs(control - oracle)
        amp_error = np.abs(np.abs(control) - np.abs(oracle))
        cross = np.cov(control.reshape(-1, oracle_pairs))
        oracle_cross = np.cov(oracle.reshape(-1, oracle_pairs))
        covariance_error = np.max(np.abs(cross - oracle_cross))
        check(error.max() <= spec["synthetic_absolute_oracle_limit"]
              and np.all(amp_error <= np.nextafter(control_radii + oracle_radius, np.inf))
              and covariance_error <= spec["synthetic_absolute_oracle_limit"]
              and np.array_equal(direct_events[0], reference_events[0])
              and np.array_equal(direct_events[1], reference_events[1]),
              "Synthetic full observation disagrees with direct projection")

        amplitude_quantiles = checked_amplitude_quantiles(
            control, control_radii, oracle, oracle_radius, baseline["probabilities"],
            spec["synthetic_absolute_oracle_limit"])
        forced_radii = control_radii.copy()
        forced_radii[0, 0, 0] = 1 + max(threshold) + abs(control[0, 0, 0])
        fallback_timing = []
        with measure(fallback_timing):
            forced_events, forced_pairs = classify(control, forced_radii)
        check(forced_pairs == [0] and forced_events[2] >= len(threshold)
              and np.array_equal(forced_events[0], reference_events[0])
              and np.array_equal(forced_events[1], reference_events[1]),
              "A real complete-observation fallback failed")

        saved = checkpoint_audit(spec, spec["benchmark_repeats"][-1], direct, (values, radii), scratch,
                                 tables, noise_table)
        del store

    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "schema": protocol["schema"], "protocol_sha256": PIN,
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "machine": {"platform": platform.platform(), "machine": platform.machine(),
                    "numpy_version": np.__version__, "threads": thread_env,
                    "peak_rss_bytes": ru_maxrss if platform.system() == "Darwin" else ru_maxrss * 1024},
        "scope": protocol["scope"], "held": protocol["held"],
        "fixture": {
            "source_count": spec["source_count"], "source_batches": len(blocks),
            "covariance_bands": spec["covariance_bands"], "window_dimensions": actual_window_dims,
            "source_position_support_width": [min(len(row.columns) for row in blocks), max_width],
            "synthetic_coordinate_roster_min_max": [int(totals.min()), int(totals.max())],
            "source_coordinate_pairs_per_quadrature": elements,
            "source_coefficient_bytes": 2 * 8 * elements,
            "projected_coefficient_cache_bytes": int(tables.nbytes),
            "synthetic_bank_geometry": "Same real dimensions and archive-inferred batch widths, row counts and band grouping. Synthetic locally contiguous supports and Gaussian quadratures, a sparse colored shared-noise root, seven prebaked half-Grams, and dense equilibrated Cholesky. Simple synthetic charts and memory-mapped uncompressed coefficients are not a physical TDC II timing claim.",
            "probe_sha256": {name: digest_arrays(value) for name, value in probes.items()},
        },
        "same_key_oracle": {
            "pairs": oracle_pairs, "maximum_absolute_difference": float(error.max()),
            "maximum_direct_radius": float(control_radii.max()),
            "maximum_reference_radius": float(oracle_radius.max()),
            "cross_window_paired_GP_empirical_covariance_max_error": float(covariance_error),
            "marginal_indicators": int(direct_events[0].size), "marginal_mismatches": 0,
            "joint_indicators": int(direct_events[1].size), "joint_mismatches": 0,
            "marginal_events_observed": int(np.count_nonzero(reference_events[0])),
            "joint_events_observed": int(np.count_nonzero(reference_events[1])),
            "empirical_amplitude_quantiles": amplitude_quantiles,
            "amplitude_quantile_scope": "Synthetic first 16 draws per law. Both rare-tail ranks are the maximum in this finite same-key check, and provide no physical tail precision certificate.",
            "same_key_represented_fixture": True, "physical_equivalence_certified": False,
        },
        "threshold_controls": parent.threshold_known_answers(threshold),
        "joint_threshold_control": parent.joint_boundary_known_answer(threshold[0]),
        "forced_complete_observation_fallback": {"unique_draw_indices": forced_pairs,
                                                   "fallback_cells": int(forced_events[2]), "mismatches": 0},
        "checkpoint": saved,
        "timings": {"one_time_fixture_generation_including_seven_half_grams": timing(fixture_samples),
                    "factor_or_chart_setup": timing(chart_samples),
                    "source_projection_cache": timing(cache_samples),
                    "draws": draws, "checkpoint_io_or_archive_read": saved["io"],
                    "full_reference_or_fallback": {"complete_reference": timing(oracle_timing, oracle_pairs),
                                                   "forced_single_draw": timing(fallback_timing, 1)}},
        "charged_in_deployment": "Factor/setup, projection-cache and guarded hot timings are process CPU on this local synthetic host. Excludes physical source bank custody/decompression, physical factor uncertainty and production full tensor, fixed-y scores, reduction and independent audit. Seven fixed band Gram arrays are reused across center settings.",
        "physical_sample_size_certified": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as receipt:
        receipt.write(contents)
    print(f"{oracle_pairs} full G/P pairs, {direct_events[0].size} marginal and {direct_events[1].size} joint checks matched")
    print(f"Maximum full/direct error {error.max():.6g}. Bitwise resume, forced fallback and rejection controls pass.")


if __name__ == "__main__":
    main()
