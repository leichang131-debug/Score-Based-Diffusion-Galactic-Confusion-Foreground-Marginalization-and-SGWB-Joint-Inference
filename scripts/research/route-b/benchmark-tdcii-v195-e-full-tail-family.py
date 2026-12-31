#!/usr/bin/env python3
"""Budgeted, synthetic-only whole-center tail reduction over all registered endpoints."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from tdcii_v194_clustered_tail import ClusterPercentiles


PROTOCOL_SHA256 = "16d27f693b2c5e50e9f09c6831b1ad72f9c0c7cbde7c96da0e3733e8f9417730"
DESIGN_PATH = "configs/research/route-b/v194-step065a-tail-design/protocol.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_protocol(repo, name):
    require(file_digest(name) == PROTOCOL_SHA256, "Changed engineering registration")
    registration = json.loads(name.read_bytes())
    for path, digest in registration["pinned_inputs_sha256"].items():
        require(file_digest(repo / path) == digest, f"Altered pinned input: {path}")
    parent = json.loads((repo / DESIGN_PATH).read_bytes())
    return registration, parent


def array_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def encode_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def interval_ranks(draws, alpha, family):
    tail = Fraction(str(alpha)) / (2 * family)
    return math.ceil(draws * tail), math.ceil(draws * (1 - tail))


def values_for_layer(config, layer):
    fixture = config["fixture"]
    dimensions = config["physical_gates"]
    n = fixture["centers_per_layer"]
    r = fixture["pairs_per_center"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([fixture["root"], layer, 1])))
    shape = (len(dimensions["windows"]), n, r, dimensions["directions"])
    shared = rng.standard_normal(shape)
    other = rng.standard_normal(shape)
    scale = np.exp(rng.uniform(-0.08, 0.08, size=(1, n, 1, 1))) * (1 + 0.015 * layer)
    return np.abs(np.stack([shared * scale, (0.8 * shared + 0.6 * other) * scale], axis=1))


class TailExperiment:
    """Exact weighted order statistics with an explicit bound on fixture allocation."""

    def __init__(self, config, parent, layer, values):
        gates, fixture = config["physical_gates"], config["fixture"]
        self.n = fixture["centers_per_layer"]
        self.r = fixture["pairs_per_center"]
        self.draws = fixture["bootstrap_draws_per_layer"]
        self.total = self.n * self.r
        self.values = values
        self.levels = parent["probabilities"]
        self.windows = list(parent["windows"])
        self.laws = parent["laws"]
        self.level_ranks = [math.ceil(self.total * Fraction(str(p))) for p in self.levels]
        self.thresholds = parent["thresholds_gaussian_absolute"]
        self.interval_ranks = {
            family: interval_ranks(self.draws, gates["family_alpha"], gates[f"{family}_endpoints"])
            for family in ("probability", "amplitude")
        }
        self.rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([fixture["root"], layer, 0]))
        )
        self.layer = layer
        self.completed = 0
        self.directions = gates["directions"]
        self.axes = parent["comparison"]["joint_projections"]
        self.joint_threshold = self.thresholds[str(parent["comparison"]["joint_threshold_probability"])]
        expected = (len(self.windows), len(self.laws), self.n, self.r, self.directions)
        require(values.shape == expected and np.isfinite(values).all() and np.all(values >= 0),
                "Invalid fixture array")
        require(self.total < 2**53 and self.draws <= 4096 and self.n <= 16 and self.r <= 64,
                "Fixture exceeds engineering allocation")
        self.inputs_sha256 = array_digest(values)
        self.identity = hashlib.sha256(encode_json([PROTOCOL_SHA256, np.__version__, layer, self.inputs_sha256])).hexdigest()

        self.tables, self.sorted_values, self.sorted_centers = [], [], []
        for window in values:
            for table in window:
                self.tables.append(table)
                flat = table.reshape(self.total, self.directions).T
                order = np.argsort(flat, axis=1, kind="stable")[:, ::-1]
                self.sorted_values.append(np.take_along_axis(flat, order, axis=1))
                self.sorted_centers.append(order // self.r)
        self.per_cell_marginals = self.directions * len(self.levels)
        self.per_cell_probability = self.per_cell_marginals + 1
        self.counts = np.stack([self._count_profiles(table) for table in self.tables])
        self.probability_hist = np.zeros((len(self.tables), self.per_cell_probability, self.total + 1), dtype=np.int64)
        self.amplitude_hist = np.zeros((len(self.tables), self.directions, len(self.levels), self.total), dtype=np.int64)
        self.timings = dict(weight_generation_cpu_seconds=0., probability_cpu_seconds=0.,
                            amplitude_cpu_seconds=0., checkpoint_cpu_seconds=0.,
                            max_weight_block_bytes=0)

    def _count_profiles(self, table):
        profiles = []
        for k in range(self.directions):
            for probability in self.levels:
                profiles.append(np.count_nonzero(table[:, :, k] > self.thresholds[str(probability)], axis=1))
        joint = (table[:, :, self.axes[0]] > self.joint_threshold) & (table[:, :, self.axes[1]] > self.joint_threshold)
        profiles.append(np.count_nonzero(joint, axis=1))
        return np.column_stack(profiles)

    def _weighted_descending_indices(self, weights, ordered_centers, rank):
        # The ascending order statistic at rank k is the first descending
        # cumulative weight strictly larger than N-k. Ties return the same
        # amplitude regardless of the tie permutation.
        remaining = np.arange(len(weights))
        result = np.empty(len(weights), dtype=np.int64)
        threshold = self.total - rank
        for start in range(0, self.total, 32):
            through = min(start + 32, self.total)
            increment = weights[np.ix_(remaining, ordered_centers[start:through])]
            prefix = np.cumsum(increment, axis=1)
            if start == 0:
                carried = np.zeros(len(weights), dtype=np.int64)
            prefix += carried[:, None]
            crossed = prefix[:, -1] > threshold
            result[remaining[crossed]] = start + np.argmax(prefix[crossed] > threshold, axis=1)
            carried = prefix[~crossed, -1]
            remaining = remaining[~crossed]
            if not len(remaining):
                return result
        raise ValueError("A weight row failed to contain all registered draws")

    def run(self, chunk_rows, stop_at=None):
        stop = self.draws if stop_at is None else stop_at
        require(0 < chunk_rows <= 256 and self.completed <= stop <= self.draws,
                "Invalid chunk or stopping boundary")
        uniform = np.full(self.n, 1 / self.n)
        while self.completed < stop:
            block = min(chunk_rows, stop - self.completed)
            start = process_time()
            weights = self.rng.multinomial(self.n, uniform, size=block)
            self.timings["weight_generation_cpu_seconds"] += process_time() - start
            self.timings["max_weight_block_bytes"] = max(self.timings["max_weight_block_bytes"], weights.nbytes)
            start = process_time()
            for i, counts in enumerate(self.counts):
                totals = weights @ counts
                for profile_i, column in enumerate(totals.T):
                    self.probability_hist[i, profile_i] += np.bincount(column, minlength=self.total + 1)
            self.timings["probability_cpu_seconds"] += process_time() - start
            start = process_time()
            for i, directions in enumerate(self.sorted_centers):
                for j, ordered in enumerate(directions):
                    for level, rank in enumerate(self.level_ranks):
                        indices = self._weighted_descending_indices(weights, ordered, rank)
                        self.amplitude_hist[i, j, level] += np.bincount(indices, minlength=self.total)
            self.timings["amplitude_cpu_seconds"] += process_time() - start
            self.completed += block

    def checkpoint(self, path):
        cpu = process_time()
        content = dict(identity=self.identity, completed=self.completed, rng=self.rng.bit_generator.state,
                       probability_sha256=array_digest(self.probability_hist),
                       amplitude_sha256=array_digest(self.amplitude_hist))
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as target:
            np.savez_compressed(target, meta=np.frombuffer(encode_json(content), dtype=np.uint8),
                                probability=self.probability_hist, amplitude=self.amplitude_hist)
            target.flush()
            os.fsync(target.fileno())
        temporary.replace(path)
        self.timings["checkpoint_cpu_seconds"] += process_time() - cpu

    def restore(self, path):
        cpu = process_time()
        with np.load(path, allow_pickle=False) as data:
            payload = json.loads(data["meta"].tobytes())
            require(payload["identity"] == self.identity, "Checkpoint bound to different inputs")
            completed = payload["completed"]
            require(type(completed) is int and 0 <= completed <= self.draws, "Invalid checkpoint draw count")
            validated = []
            for key, stored in (("probability", self.probability_hist), ("amplitude", self.amplitude_hist)):
                actual = data[key]
                require(actual.dtype == np.dtype(np.int64) and actual.shape == stored.shape
                        and np.all((0 <= actual) & (actual <= completed))
                        and np.all(actual.sum(axis=-1) == completed)
                        and array_digest(actual) == payload[f"{key}_sha256"], f"Invalid checkpoint {key} histogram")
                validated.append((stored, actual))
            self.rng.bit_generator.state = payload["rng"]
            for stored, actual in validated:
                stored[:] = actual
        self.completed = completed
        self.timings["checkpoint_cpu_seconds"] += process_time() - cpu

    def state_digest(self):
        return hashlib.sha256(encode_json([self.completed, self.rng.bit_generator.state,
                                            array_digest(self.probability_hist), array_digest(self.amplitude_hist)])).hexdigest()

    def endpoints(self):
        require(self.completed == self.draws, "Incomplete resampling")
        require(np.all(self.probability_hist.sum(axis=-1) == self.draws)
                and np.all(self.amplitude_hist.sum(axis=-1) == self.draws), "Incomplete endpoint denominators")
        p_ranks = self.interval_ranks["probability"]
        q_ranks = self.interval_ranks["amplitude"]
        result = {}
        for i, profile_counts in enumerate(self.counts):
            w, li = divmod(i, len(self.laws))
            for j, counts in enumerate(profile_counts.T):
                quantile_interval = None
                axis = level = None
                if j < self.per_cell_marginals:
                    axis, level = divmod(j, len(self.levels))
                    hist = self.amplitude_hist[i, axis, level][::-1]
                    ranks = np.searchsorted(np.cumsum(hist), q_ranks)
                    quantile_interval = self.sorted_values[i][axis, ::-1][ranks].tolist()
                result[(self.windows[w], self.laws[li], axis, level)] = (
                    np.searchsorted(np.cumsum(self.probability_hist[i, j]), p_ranks).tolist(), quantile_interval,
                    int(counts.sum()), int(np.count_nonzero(counts)),
                )
        return result

    def compare_parent(self, config):
        reference = ClusterPercentiles(self.n, self.draws, config["fixture"]["root"], self.layer)
        p_ranks = self.interval_ranks["probability"]
        q_ranks = self.interval_ranks["amplitude"]
        actual = self.endpoints()
        for i, table in enumerate(self.tables):
            w, li = divmod(i, len(self.laws))
            for axis in range(self.directions):
                measured_values = table[:, :, axis]
                for level, probability in enumerate(self.levels):
                    events = np.count_nonzero(measured_values > self.thresholds[str(probability)], axis=1)
                    expected = (list(reference.count_interval(events, *p_ranks)),
                                reference.quantile_interval(measured_values, self.level_ranks[level], *q_ranks),
                                int(events.sum()), int(np.count_nonzero(events)))
                    require(actual[(self.windows[w], self.laws[li], axis, level)] == expected,
                            "Independent marginal interval differs")
            joint = (table[:, :, self.axes[0]] > self.joint_threshold) & (table[:, :, self.axes[1]] > self.joint_threshold)
            counts = np.count_nonzero(joint, axis=1)
            expected = (list(reference.count_interval(counts, *p_ranks)), None,
                        int(counts.sum()), int(np.count_nonzero(counts)))
            require(actual[(self.windows[w], self.laws[li], None, None)] == expected,
                    "Independent joint interval differs")
        return len(actual), sum(row[1] is not None for row in actual.values())


def run(config, parent, directory):
    fixture, gates = config["fixture"], config["physical_gates"]
    rows, rejection = [], {}
    start_wall, start_cpu = perf_counter(), process_time()
    for layer, layer_name in enumerate(parent["layers"]):
        start = process_time()
        values = values_for_layer(config, layer)
        continuous = TailExperiment(config, parent, layer, values)
        setup = process_time() - start
        continuous.run(fixture["chunk_rows"])
        start = process_time()
        p, q = continuous.compare_parent(config)
        audit = process_time() - start
        resume_cpu = 0.
        checkpoint_io = 0.
        if layer == 0:
            start = process_time()
            interrupted = TailExperiment(config, parent, layer, values)
            interrupted.run(fixture["chunk_rows"], fixture["checkpoint_after_draws"])
            checkpoint = directory / "interrupted.npz"
            interrupted.checkpoint(checkpoint)
            resumed = TailExperiment(config, parent, layer, values)
            resumed.restore(checkpoint)
            resumed.run(fixture["resume_chunk_rows"])
            require(resumed.state_digest() == continuous.state_digest()
                    and resumed.endpoints() == continuous.endpoints(), "Resumed endpoints or RNG differ")
            require(resumed.timings["max_weight_block_bytes"] <= 8 * continuous.n * fixture["chunk_rows"],
                    "Unbounded weight allocation")
            for case, operation, text in [
                ("incomplete_denominator", interrupted.endpoints, "Incomplete resampling"),
                ("changed_input", lambda: TailExperiment(config, parent, layer + 1, values).restore(checkpoint),
                 "different inputs"),
                ("oversized_chunk", lambda: resumed.run(257), "Invalid chunk"),
                ("missing_checkpoint", lambda: resumed.restore(directory / "missing.npz"), "No such file"),
            ]:
                try:
                    operation()
                except (OSError, ValueError) as exc:
                    require(text in str(exc), f"Unexpected {case} rejection: {exc}")
                    rejection[case] = True
                else:
                    raise ValueError(f"Failed to reject {case}")
            with np.load(checkpoint, allow_pickle=False) as stored:
                changed = {key: stored[key] for key in stored}
            changed["amplitude"][0, 0, 0, 0] += 1
            np.savez_compressed(directory / "corrupt.npz", **changed)
            try:
                resumed.restore(directory / "corrupt.npz")
            except ValueError as exc:
                require("Invalid checkpoint amplitude histogram" in str(exc), "Unexpected corruption rejection")
                rejection["corrupted_checkpoint"] = True
            else:
                raise ValueError("Failed to reject corrupted checkpoint")
            checkpoint_io = (interrupted.timings["checkpoint_cpu_seconds"]
                             + resumed.timings["checkpoint_cpu_seconds"])
            resume_cpu = process_time() - start
        rows.append(dict(layer=layer_name, probability_endpoints=p, amplitude_endpoints=q,
                         probability_mismatches=0, amplitude_mismatches=0,
                         setup_cpu_seconds=setup, independent_compare_cpu_seconds=audit,
                         fixture_checkpoint_io_cpu_seconds=checkpoint_io,
                         fixture_resume_and_negatives_cpu_seconds=resume_cpu, **continuous.timings,
                         input_sha256=continuous.inputs_sha256, complete_state_sha256=continuous.state_digest()))
    require(sum(row["probability_endpoints"] for row in rows) == gates["probability_endpoints"]
            and sum(row["amplitude_endpoints"] for row in rows) == gates["amplitude_endpoints"],
            "Incomplete family denominator")
    expected_tail = fixture["bootstrap_draws_per_layer"] * gates["family_alpha"] / (2 * gates["probability_endpoints"])
    require(expected_tail < gates["minimum_expected_draws_per_adjusted_tail"], "Fixture exceeds authorized scope")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(schema="tdcii-v195-e-full-family-synthetic-receipt-v1", protocol_sha256=PROTOCOL_SHA256,
                implementation_sha256=file_digest(Path(__file__)), scope=config["authorization"],
                fixture=fixture, environment=dict(python=platform.python_version(), numpy=np.__version__,
                                                   platform=platform.platform(), blas_threads=1),
                layer_receipts=rows, rejections=rejection, resume_bitwise_match=True,
                expected_draws_per_adjusted_probability_tail=expected_tail,
                physical_certification=False, formal_sample_size_issued=False,
                all_family_endpoints_checked=True, phase_cpu_seconds=process_time() - start_cpu,
                phase_wall_seconds=perf_counter() - start_wall,
                peak_rss_bytes=int(rss if platform.system() == "Darwin" else rss * 1024), held=config["held"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(name) == "1", f"Set {name}=1 for registered single-thread experiment")
    configuration, parent = load_protocol(args.repo, args.protocol)
    with TemporaryDirectory(prefix="v195-e-tail-", dir=args.out.parent) as workspace:
        result = run(configuration, parent, Path(workspace))
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
