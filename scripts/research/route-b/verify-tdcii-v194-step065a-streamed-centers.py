#!/usr/bin/env python3
"""Compare streamed whole-center tails with the frozen in-memory implementation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import importlib.util
from io import BytesIO
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np


EXPECTED_PROTOCOL = "cb53bc59bfaa49fa53a13756bc59c9ead34317b617658cee1504341120b138a0"
ORACLE = Path("scripts/research/route-b/tdcii_v194_clustered_tail.py")
FIXTURES = ORACLE.with_name("verify-tdcii-v194-clustered-tail.py")
AMPLITUDE_NODES_PER_ENDPOINT_LIMIT = 4096
DOT_PROFILES_LIMIT = 4096
PARENT_PROTOCOL = Path("configs/research/route-b/v194-step065a-tail-design/protocol.json")


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_module(name, path):
    module_spec = importlib.util.spec_from_file_location(name, path)
    ensure(module_spec is not None, f"Invalid existing reference module: {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_protocol(protocol_path, repo):
    raw = protocol_path.read_bytes()
    ensure(sha256(raw) == EXPECTED_PROTOCOL, "frozen engineering protocol SHA-256 mismatch")
    protocol = json.loads(raw)
    for file, digest in protocol["pinned_inputs_sha256"].items():
        ensure(sha256((repo / file).read_bytes()) == digest, f"parent input changed: {file}")
    return protocol, json.loads((repo / PARENT_PROTOCOL).read_bytes())


@dataclass(frozen=True)
class Endpoint:
    key: tuple
    hits: np.ndarray
    interval_limit: float
    amplitudes: np.ndarray | None
    amplitude_probability: float | None


def endpoints_for_layer(cells, protocol):
    values = []
    levels = protocol["probabilities"]
    axes = protocol["comparison"]["joint_projections"]
    joint_level = protocol["comparison"]["joint_threshold_probability"]
    thresholds = protocol["thresholds_gaussian_absolute"]
    limits = protocol["thresholds"]["max_probability_halfwidth"]
    for (window, law), table in cells.items():
        for direction in range(protocol["projections"]):
            amplitudes = table[:, :, direction]
            for level in levels:
                hits = np.count_nonzero(amplitudes > thresholds[str(level)], axis=1)
                values.append(Endpoint((window, law, direction, level), hits, limits[str(level)], amplitudes, level))
        hits = np.count_nonzero(
            (table[:, :, axes[0]] > thresholds[str(joint_level)])
            & (table[:, :, axes[1]] > thresholds[str(joint_level)]), axis=1,
        )
        values.append(Endpoint((window, law, None, None), hits, protocol["comparison"]["joint_probability_halfwidth"], None, None))
    return values


def percentile_ranks(draws, alpha, family_size):
    probability = Fraction(str(alpha)) / (2 * family_size)
    return tuple(math.ceil(draws * p) for p in (probability, 1 - probability))


def histogram_limits(histogram, ranks):
    cdf = np.cumsum(histogram)
    return [int(np.searchsorted(cdf, rank, side="left")) for rank in ranks]


class StreamedIntervals:
    """Build exact percentile intervals with fixed-size resampling blocks.

    Probability histograms hold counts, and amplitude CDF tables count how many
    bootstrap quantiles lie at or below each observed support node. The amplitude
    statistic is the parent inverse empirical CDF with no interpolation.
    """

    def __init__(self, endpoints, centers, repeats, draws, root, layer_index, interval_ranks, identity):
        ensure(len(endpoints) == len({e.key for e in endpoints}), "duplicate endpoints")
        ensure(0 < centers * repeats < 2**53, "center count arithmetic exceeds exact binary64 integers")
        self.centers = centers
        self.repeats = repeats
        self.draws = draws
        self.root = root
        self.layer_index = layer_index
        self.ranks = interval_ranks
        self.endpoints = endpoints
        self.identity = identity
        self.profiles = []
        self.profile_lookup = {}
        self.event_profiles = set()
        self.cdf_requirements = set()
        self.endpoint_recipe = []
        state_material = hashlib.sha256(canonical({
            "identity": identity, "centers": centers, "repeats": repeats, "draws": draws,
            "root": root, "layer_index": layer_index, "ranks": interval_ranks, "numpy": np.__version__,
            "endpoints": [(e.key, e.interval_limit, e.amplitude_probability) for e in endpoints],
        }))
        for endpoint in endpoints:
            ensure(endpoint.hits.shape == (centers,), "invalid center denominator")
            ensure(np.all((endpoint.hits >= 0) & (endpoint.hits <= repeats)), "invalid event count")
            event_profile = self.profile(endpoint.hits)
            self.event_profiles.add(event_profile)
            amplitudes = endpoint.amplitudes
            raw_quantile = None
            support, candidates = None, None
            if amplitudes is not None:
                ensure(amplitudes.shape == (centers, repeats) and np.isfinite(amplitudes).all()
                       and np.all(amplitudes >= 0), "invalid amplitude table")
                rank = math.ceil(centers * repeats * Fraction(str(endpoint.amplitude_probability)))
                support = np.unique(amplitudes)
                ensure(len(support) <= AMPLITUDE_NODES_PER_ENDPOINT_LIMIT, "amplitude support exceeds exact streamed prototype memory limit")
                raw_quantile = float(np.partition(amplitudes.ravel(), rank - 1)[rank - 1])
                candidates = []
                for node in support:
                    counts = np.count_nonzero(amplitudes <= node, axis=1)
                    if np.all(counts == counts[0]):
                        candidates.append(bool(counts[0] * centers >= rank))
                        continue
                    probe = (self.profile(counts), rank)
                    self.cdf_requirements.add(probe)
                    candidates.append(probe)
                state_material.update(np.ascontiguousarray(amplitudes, dtype="<f8").tobytes())
            self.endpoint_recipe.append((event_profile, raw_quantile, support, candidates))
            state_material.update(np.ascontiguousarray(endpoint.hits, dtype="<i8").tobytes())

        self.fingerprint = state_material.hexdigest()
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, layer_index, 0])))
        self.profile_matrix = np.column_stack(self.profiles).astype(np.float64)
        self.histograms = {
            key: np.zeros(centers * int(np.max(self.profiles[key])) + 1, dtype=np.int64)
            for key in sorted(self.event_profiles)
        }
        self.cdf_total = {key: 0 for key in sorted(self.cdf_requirements)}
        self.completed = 0
        self.timings = {"generation_cpu_seconds": 0.0, "accumulation_cpu_seconds": 0.0, "checkpoint_cpu_seconds": 0.0,
                        "checkpoint_wall_seconds": 0.0, "max_integer_weight_bytes": 0, "max_block_working_bytes": 0}

    def profile(self, counts):
        vector = np.asarray(counts, dtype=np.int64)
        key = vector.tobytes()
        if key not in self.profile_lookup:
            ensure(len(self.profiles) < DOT_PROFILES_LIMIT, "dot profiles exceed exact streamed prototype memory limit")
            self.profile_lookup[key] = len(self.profiles)
            self.profiles.append(vector)
        return self.profile_lookup[key]

    def run(self, chunk_rows, max_chunks=None):
        ensure(0 < chunk_rows <= 4096, "invalid resampling memory limit")
        probabilities = np.full(self.centers, 1 / self.centers)
        remaining = self.draws - self.completed
        blocks = math.ceil(remaining / chunk_rows)
        if max_chunks is not None:
            blocks = min(blocks, max_chunks)
        for _ in range(blocks):
            rows = min(chunk_rows, self.draws - self.completed)
            tick = process_time()
            weights = self.rng.multinomial(self.centers, probabilities, size=rows)
            self.timings["generation_cpu_seconds"] += process_time() - tick
            tick = process_time()
            operands = weights.astype(np.float64)
            # Integer weights and counts are exact. Every product and every
            # intermediate sum is nonnegative and bounded by centers*repeats.
            totals = (operands @ self.profile_matrix).astype(np.int64)
            for key, histogram in self.histograms.items():
                histogram += np.bincount(totals[:, key], minlength=len(histogram))
            for key in self.cdf_total:
                self.cdf_total[key] += int(np.count_nonzero(totals[:, key[0]] >= key[1]))
            self.timings["accumulation_cpu_seconds"] += process_time() - tick
            self.timings["max_integer_weight_bytes"] = max(
                self.timings["max_integer_weight_bytes"], weights.nbytes
            )
            float_totals = totals.size * np.dtype(np.float64).itemsize
            temp_bytes = max(histogram.nbytes for histogram in self.histograms.values())
            self.timings["max_block_working_bytes"] = max(
                self.timings["max_block_working_bytes"],
                weights.nbytes + operands.nbytes + totals.nbytes + max(float_totals, temp_bytes),
            )
            self.completed += rows

    def payload(self):
        return {
            "fingerprint": self.fingerprint,
            "completed": self.completed,
            "rng_state": self.rng.bit_generator.state,
            "histograms": [histogram.tolist() for histogram in self.histograms.values()],
            "amplitude_cdf_totals": list(self.cdf_total.values()),
        }

    def checkpoint(self, path):
        cpu, wall = process_time(), perf_counter()
        payload = self.payload()
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as output:
            output.write(canonical({"body": payload, "sha256": sha256(canonical(payload))}))
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        self.timings["checkpoint_cpu_seconds"] += process_time() - cpu
        self.timings["checkpoint_wall_seconds"] += perf_counter() - wall

    def restore(self, path):
        cpu, wall = process_time(), perf_counter()
        raw = path.read_bytes()
        content = json.loads(raw)
        ensure(isinstance(content, dict) and set(content) == {"body", "sha256"}, "invalid checkpoint structure")
        payload = content["body"]
        ensure(canonical(content) == raw, "checkpoint JSON is not canonical")
        ensure(sha256(canonical(payload)) == content["sha256"], "checkpoint checksum mismatch")
        ensure(payload["fingerprint"] == self.fingerprint, "checkpoint input changed")
        complete = payload["completed"]
        ensure(type(complete) is int and 0 <= complete <= self.draws, "invalid completed denominator")
        ensure(len(payload["histograms"]) == len(self.histograms), "checkpoint histograms missing")
        ensure(len(payload["amplitude_cdf_totals"]) == len(self.cdf_total), "checkpoint amplitude CDF missing")
        for recorded, hist in zip(payload["histograms"], self.histograms.values(), strict=True):
            ensure(len(recorded) == len(hist)
                   and all(type(v) is int and 0 <= v <= complete for v in recorded)
                   and sum(recorded) == complete, "invalid checkpoint histogram")
            hist[:] = recorded
        for key, recorded in zip(self.cdf_total, payload["amplitude_cdf_totals"], strict=True):
            ensure(type(recorded) is int and 0 <= recorded <= complete, "invalid checkpoint CDF count")
            self.cdf_total[key] = recorded
        self.rng.bit_generator.state = payload["rng_state"]
        self.completed = complete
        self.timings["checkpoint_cpu_seconds"] += process_time() - cpu
        self.timings["checkpoint_wall_seconds"] += perf_counter() - wall

    def report(self):
        ensure(self.completed == self.draws, "cannot close incomplete resampling run")
        size = self.centers * self.repeats
        result = {}
        for endpoint, (profile, quantile, support, candidates) in zip(self.endpoints, self.endpoint_recipe, strict=True):
            rate_ranks, amplitude_ranks = self.ranks
            lower, upper = histogram_limits(self.histograms[profile], rate_ranks)
            halfwidth = Fraction(upper - lower, 2 * size)
            interval = None
            if candidates is not None:
                cdf = [self.draws * arg if isinstance(arg, bool) else self.cdf_total[arg] for arg in candidates]
                ensure(all(left <= right for left, right in zip(cdf, cdf[1:])) and cdf[-1] == self.draws,
                       "invalid complete amplitude CDF")
                interval = [float(support[np.searchsorted(cdf, target)]) for target in amplitude_ranks]
            events = int(endpoint.hits.sum())
            occupied = int(np.count_nonzero(endpoint.hits))
            result[endpoint.key] = {
                "events": events, "contributing_centers": occupied, "denominator": size,
                "probability_estimate": events / size, "probability_interval": [lower / size, upper / size],
                "probability_halfwidth": float(halfwidth), "probability_halfwidth_limit": endpoint.interval_limit,
                "quantile": quantile, "quantile_interval": interval,
                "passed": events >= 40 and occupied >= 12 and halfwidth <= Fraction(str(endpoint.interval_limit)),
            }
        return result


def mixed_known_fixture(fixtures, protocol):
    registration, panel = fixtures.fixture(protocol)
    first_layer = protocol["synthetic"]["layers"][0]
    window = protocol["synthetic"]["windows"][0]
    for center, row in enumerate(row for row in panel["rows"] if row["layer"] == first_layer):
        projected = row["windows"][window]["P"]
        for amplitude in projected:
            amplitude[5] = 0.25
            if center >= 10:
                amplitude[4] = 0.25
        if center >= 8:
            quiet_rows = [amplitude for amplitude in projected if abs(amplitude[6]) == 0.25]
            for index, amplitude in enumerate(quiet_rows[:8]):
                amplitude[6] = 12.0 if index < 4 else 8.0
    return registration, panel


def make_reducer(endpoints, n, repeats, draws, root, layer, alpha, families, identity):
    ranks = tuple(percentile_ranks(draws, alpha, family) for family in families)
    return StreamedIntervals(endpoints, n, repeats, draws, root, layer, ranks, identity)


def key_for_parent(row):
    return (row["window"], row["law"], row["projection"], row["probability"])


def parent_agreement(protocol, args, repo, directory):
    oracle = load_module("tdcii_v194_clustered_tail", repo / ORACLE)
    fixtures = load_module("frozen_fixtures", repo / FIXTURES)
    registration, panel = mixed_known_fixture(fixtures, protocol)
    data = oracle._panel_arrays(protocol, registration, panel)
    expected = oracle.evaluate(protocol, registration, panel)
    settings = protocol["synthetic"]
    scope = args["resampling"]
    n, repeats, draws = settings["centers_per_layer"], settings["draws_per_center"], settings["bootstrap_draws"]
    ensure(
        (n, draws, settings["root"]) == (scope["comparison_fixture_centers"],
                                         scope["comparison_fixture_bootstrap_draws"],
                                         scope["original_fixture_root"]),
        "comparison fixture registration changed",
    )
    families = expected["probability_family_size"], expected["amplitude_family_size"]
    alpha = protocol["comparison"]["alpha"]
    chunk = scope["chunk_rows"]
    first_chunk = scope["restart_after_completed_chunks"]
    differences = []
    checkpoint_checks = {}
    end_reports = {}

    for index, (layer, cells) in enumerate(data.items()):
        endpoints = endpoints_for_layer(cells, protocol)
        identity = {
            "authorization": "synthetic_known_answer",
            "protocol_sha256": EXPECTED_PROTOCOL,
            "registration_sha256": oracle.canonical_digest(registration),
            "layer": layer,
        }

        def build(identity=identity):
            return make_reducer(endpoints, n, repeats, draws, settings["root"], index, alpha, families, identity)

        reference_weights = oracle.ClusterPercentiles(n, draws, settings["root"], index).weights
        comparison_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([settings["root"], index, 0])))
        probabilities = np.full(n, 1 / n)
        for offset in range(0, draws, chunk):
            stop = min(draws, offset + chunk)
            block = comparison_rng.multinomial(n, probabilities, size=stop - offset)
            ensure(np.array_equal(block, reference_weights[offset:stop]), "streamed center indices differ from original")

        continuous = build()
        continuous.run(chunk)
        before_interruption = build()
        before_interruption.run(chunk, first_chunk)
        path = directory / f"layer-{index}.json"
        before_interruption.checkpoint(path)
        resumed = build()
        resumed.restore(path)
        ensure(resumed.completed == first_chunk * chunk, "incorrect resume position")
        # Checkpoint partition need not equal subsequent processing partition.
        resumed.run(chunk - 107)
        ensure(resumed.payload() == continuous.payload(), "resumed center statistics or random state differs")
        ensure(resumed.report() == continuous.report(), "resumed endpoints differ")
        end_reports[layer] = {
            "end_state_sha256": sha256(canonical(resumed.payload())),
            "initial_chunk_rows": chunk,
            "resumed_chunk_rows": chunk - 107,
            "interrupted_after_draws": first_chunk * chunk,
            "endpoints_compared": len(endpoints),
            "raw_index_rows_compared": draws,
        }
        resumed_report = resumed.report()
        for row in expected["endpoints"]:
            if row["layer"] != layer:
                continue
            key = key_for_parent(row)
            parent_fields = {name: row[name] for name in resumed_report[key]}
            if parent_fields != resumed_report[key]:
                differences.append((layer, key))

        if index == 0:
            raw = path.read_bytes()
            corrupted = json.loads(raw)
            corrupted["body"]["completed"] -= 1
            path.write_bytes(canonical(corrupted))
            checkpoint_checks["modified_checkpoint_body"] = denied(lambda: build().restore(path), "checksum")
            corrupted["sha256"] = sha256(canonical(corrupted["body"]))
            path.write_bytes(canonical(corrupted))
            checkpoint_checks["self_hashed_inconsistent_histogram"] = denied(lambda: build().restore(path), "histogram")
            path.write_bytes(raw)
            wrong_input_identity = {**identity, "registration_sha256": "0" * 64}
            checkpoint_checks["changed_registration"] = denied(lambda: build(wrong_input_identity).restore(path), "input changed")
            checkpoint_checks["missing_checkpoint"] = denied(lambda: build().restore(path.with_suffix(".missing")), "No such file")
            checkpoint_checks["missing_denominator_at_close"] = denied(before_interruption.report, "incomplete")
            checkpoint_checks["allocation_above_memory_limit"] = denied(lambda: build().run(chunk + 1), "memory limit")

            def excessive_support():
                too_many_nodes = AMPLITUDE_NODES_PER_ENDPOINT_LIMIT + 1
                probe = Endpoint(("synthetic", "G", 0, .99), np.array([0]), .005,
                                 np.arange(too_many_nodes, dtype=np.float64)[None, :], .99)
                return make_reducer([probe], 1, too_many_nodes, draws, settings["root"],
                                    index, alpha, families, identity)

            checkpoint_checks["continuous_support_over_prototype_limit"] = denied(excessive_support, "support exceeds")

    ensure(not differences, f"parent interval mismatches: {differences}")
    prior_receipt = Path("results/research/route-b/v194-step065a-tail-design/fixture-verification.json")
    expected_membership = json.loads((repo / prior_receipt).read_bytes())["structural_rejections"]
    membership = fixtures.membership_failures(protocol, registration, panel)
    ensure(membership == expected_membership, "parent registered center, pair or stream rejects differ")
    return {
        "scope": "synthetic registered center panels",
        "memory_envelope": {"max_rows_per_chunk": chunk, "max_amplitude_nodes_per_endpoint": AMPLITUDE_NODES_PER_ENDPOINT_LIMIT,
                            "max_joint_dot_profiles": DOT_PROFILES_LIMIT},
        "comparison": end_reports, "interval_mismatches": len(differences),
        "matched_endpoint_count": len(expected["endpoints"]),
        "parent_membership_rejections": membership,
        "checkpoint_negative_checks": checkpoint_checks,
    }


def denied(callback, expected_error):
    try:
        callback()
    except (OSError, ValueError) as exc:
        ensure(expected_error in str(exc), f"Unexpected rejection: {exc}")
        return True
    raise ValueError(f"Expected failure accepted: {expected_error}")


def select_example_endpoints(cells, protocol):
    windows = list(protocol["windows"])
    requested = {
        (windows[0], "G", 0, 0.99),
        (windows[1], "P", 1, 0.999),
        (windows[2], "G", 1, 0.999),
        (windows[2], "P", 1, 0.999),
        (windows[2], "G", None, None),
        (windows[2], "P", None, None),
    }
    return [endpoint for endpoint in endpoints_for_layer(cells, protocol) if endpoint.key in requested]


def archive_agreement(parent, protocol, repo):
    directory = Path("results/research/route-b/v193-step065a")
    listing = directory / "SHA256SUMS"
    frozen_manifest = subprocess.check_output(["git", "show", f"{protocol['parent_commit']}:{listing}"], cwd=repo)
    ensure((repo / listing).read_bytes() == frozen_manifest, "archive custody manifest changed")
    rows = dict((name, digest) for digest, name in
                (line.split(maxsplit=1) for line in frozen_manifest.decode().splitlines()))
    registry_path = "development-a-registry.json"
    registry_raw = (repo / directory / registry_path).read_bytes()
    ensure(sha256(registry_raw) == rows[registry_path], "archive registry digest changed")
    registry = json.loads(registry_raw)
    ensure(registry["stream"] == "development_a" and registry["registered_centers"] == 52
           and registry["draws_per_center"] == 16, "wrong archival stream or denominator")
    centers = {layer: [] for layer in parent["layers"]}
    ids = set()
    for record in registry["centers"]:
        verify_one_archive(parent, repo, directory, rows, centers, ids, record)

    start_cpu = process_time()
    oracle = sys.modules["tdcii_v194_clustered_tail"]
    stats = parent["comparison"]
    alpha = stats["alpha"]
    draws = protocol["resampling"]["comparison_fixture_bootstrap_draws"]
    # Four historic centers per layer cannot satisfy a twelve-center gate.
    # The original complete family sizes are retained when comparing exact algorithms.
    families = stats["tail_family_endpoints"], len(centers) * len(parent["windows"]) * len(parent["laws"]) * parent["projections"] * len(parent["probabilities"])
    matched = 0
    for index, (layer, records) in enumerate(centers.items()):
        ensure(len(records) == 4, "wrong historical layer denominator")
        cells = {key: np.stack([record[key] for record in records]) for key in records[0]}
        endpoints = select_example_endpoints(cells, parent)
        root = protocol["resampling"]["synthetic_root"]
        reducer = make_reducer(endpoints, 4, 16, draws, root, index, alpha, families,
                               {"scope": "archived_development_a_read_only", "layer": layer})
        reducer.run(protocol["resampling"]["chunk_rows"])
        old = oracle.ClusterPercentiles(4, draws, root, index)
        values = reducer.report()
        for endpoint in endpoints:
            actual = values[endpoint.key]
            target = old.count_interval(endpoint.hits, *reducer.ranks[0])
            ensure(actual["probability_interval"] == [bound / 64 for bound in target],
                   f"archive per-center probability difference for {layer}, {endpoint.key}")
            if endpoint.amplitudes is not None:
                rank = math.ceil(64 * Fraction(str(endpoint.amplitude_probability)))
                expected = old.quantile_interval(endpoint.amplitudes, rank, *reducer.ranks[1])
                ensure(actual["quantile_interval"] == expected,
                       f"archive amplitude interval mismatch for {layer}, {endpoint.key}")
            ensure(not actual["passed"], "archive needs more independent contributing centers")
            matched += 1

    return {
        "scope": "archived development-A standardized-amplitude tables, no physical simulation",
        "archive_sha256sums": sha256(frozen_manifest), "centers": len(ids), "centers_per_layer": 4,
        "pairs_per_center": 16, "layers": len(centers), "endpoints_matched": matched,
        "representative_endpoints_per_layer": 6, "interval_mismatches": 0,
        "archive_certification_passed": False, "read_only_interval_comparison_cpu_seconds": process_time() - start_cpu,
    }


def verify_one_archive(protocol, repo, directory, hints, centers, ids, record):
    index = record["ordinal"]
    identifier = record["id"]
    ensure(identifier == f"a-{index:03d}" and identifier not in ids and record["layer"] in centers,
           "duplicate or inconsistent archive center registration")
    ids.add(identifier)
    stem = f"development-a/center-{index:03d}"
    witness_name, audit_name = f"{stem}.npz", f"{stem}.json"
    witness = (repo / directory / witness_name).read_bytes()
    audit = (repo / directory / audit_name).read_bytes()
    ensure(sha256(witness) == hints[witness_name] and sha256(audit) == hints[audit_name],
           f"archive input digest changed: {stem}")
    receipt = json.loads(audit)
    ensure(receipt["witness_sha256"] == hints[witness_name]
           and receipt["custody"]["stream"] == "development_a"
           and not receipt["custody"]["held_out_physical_confirmation_opened"],
           f"archive receipt stream changed: {stem}")
    values = {}
    with np.load(BytesIO(witness), allow_pickle=False) as stored:
        for window in protocol["windows"]:
            projection = np.abs(stored[f"{window}__fixed_projections"])
            ensure(projection.shape == (2, 16, 24) and np.isfinite(projection).all(),
                   f"invalid stored projection: {stem}, {window}")
            for law_index, law in enumerate(protocol["laws"]):
                values[(window, law)] = projection[law_index]
    centers[record["layer"]].append(values)


def scale_fixture(parent, n, repeats, seed):
    """Use eight discrete magnitudes with nonconstant shared G/P center profiles."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, n, 1])))
    magnitudes = np.array([0.18, 0.41, 0.96, 1.49, 2.48, 2.90, 3.55, 4.01])
    bands = rng.choice(magnitudes, (n, repeats), p=(.1200, .2600, .3200, .2200, .0640, .0120, .0035, .0005))
    perturbation = rng.choice(magnitudes, (n, repeats), p=(.1300, .2500, .3200, .2200, .0640, .0120, .0035, .0005))
    rare_slots = rng.random((n, repeats)) < 0.008
    common = np.where(rare_slots, np.minimum(bands + 0.1, magnitudes[-1]), bands)
    mixed = np.where(rare_slots, bands, perturbation)
    windows = list(parent["windows"])
    thresholds = parent["thresholds_gaussian_absolute"]
    limits = parent["thresholds"]["max_probability_halfwidth"]
    endpoints = []
    for window, law, direction, level, data in (
        (windows[0], "G", 0, 0.99, bands),
        (windows[1], "P", 1, 0.999, mixed),
        (windows[2], "G", 1, 0.999, perturbation),
        (windows[2], "P", 1, 0.999, common),
    ):
        hits = np.count_nonzero(data > thresholds[str(level)], axis=1)
        endpoints.append(Endpoint((window, law, direction, level), hits, limits[str(level)], data, level))
    t = thresholds["0.99"]
    for law, right in (("G", perturbation), ("P", mixed)):
        hits = np.count_nonzero((bands > t) & (right > t), axis=1)
        endpoints.append(Endpoint((windows[2], law, None, None), hits,
                                  parent["comparison"]["joint_probability_halfwidth"], None, None))
    return endpoints


def run_scale_case(parent, protocol, n):
    start_cpu, start_wall = process_time(), perf_counter()
    scope = protocol["resampling"]
    draws = scope["scale_bootstrap_draws"]
    repeats = 64 if n == 512 else 512
    endpoints = scale_fixture(parent, n, repeats, scope["synthetic_root"])
    comparisons = parent["comparison"]
    probability_family = comparisons["tail_family_endpoints"]
    amplitude_family = probability_family - len(parent["layers"]) * len(parent["windows"]) * len(parent["laws"])
    reducer = make_reducer(
        endpoints, n, repeats, draws, scope["synthetic_root"], n, comparisons["alpha"],
        (probability_family, amplitude_family),
        {"scope": "synthetic_scaled", "protocol_sha256": EXPECTED_PROTOCOL},
    )
    pre_resampling_cpu = process_time() - start_cpu
    reducer.run(scope["chunk_rows"])
    result = reducer.report()
    ensure(reducer.timings["max_integer_weight_bytes"] <= 8 * n * scope["chunk_rows"],
           "full resample matrix violates memory limit")
    ensure(all(int(histogram.sum()) == draws for histogram in reducer.histograms.values()),
           "scale draw denominator is incomplete")
    return {
        "centers": n, "pairs_per_center": repeats, "bootstrap_draws": draws,
        "chunk_rows": scope["chunk_rows"], "endpoints": [list(key) for key in result],
        "endpoint_count": len(result), "matched_distinct_dot_product_profiles": len(reducer.profiles),
        "amplitude_cdf_requirements": len(reducer.cdf_requirements),
        "rate_family_assumed": probability_family, "amplitude_family_assumed": amplitude_family,
        "cpu_seconds": process_time() - start_cpu, "wall_seconds": perf_counter() - start_wall,
        "setup_cpu_seconds": pre_resampling_cpu,
        **reducer.timings,
        "peak_weight_block_bytes": reducer.timings["max_integer_weight_bytes"],
        "full_weight_matrix_bytes_avoided": 8 * n * draws,
        "result_sha256": sha256(canonical([(list(key), value) for key, value in result.items()])),
        "scope": "full independent-center multinomial weights, six representative synthetic endpoints with at most 15 distinct amplitudes per endpoint",
    }


def measure_platform():
    import platform

    hint = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = hint if sys.platform == "darwin" else hint * 1024
    return {
        "platform": platform.platform(), "architecture": platform.machine(),
        "numpy": np.__version__, "python": platform.python_version(),
        "blas_environment": {key: os.environ.get(key) for key in
                             ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "peak_process_RSS_bytes": peak_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--phase", choices=("all", "validation", "scale"), default="all")
    options = parser.parse_args()
    protocol, parent = load_protocol(options.protocol, options.repo)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        ensure(os.environ.get(key) == str(protocol["resampling"]["max_threads"]), f"set {key}=1 before execution")
    start_cpu = process_time()
    with TemporaryDirectory(prefix="whole-center-") as path:
        results = {
            "schema": protocol["schema"], "protocol_sha256": EXPECTED_PROTOCOL,
            "implementation_sha256": sha256(Path(__file__).read_bytes()),
            "reproduction": "From repository root, set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 1, "
                            "then run script --protocol <frozen-engineering-protocol> --out <new-json> "
                            "(optionally --phase validation or --phase scale).",
            "phase": options.phase,
            "held": protocol["held"], "physical_coverage_or_budget_certified": False,
            "scope": protocol["scope"], "method": "Shared PCG64 multinomial center weights and exact empirical percentile ranks",
            "timing_limit": "The scaled probes time two full weight streams with six endpoint profiles each. Continuous physical amplitudes, all endpoints, all 13 layers and independent audit still require separate cost bounds.",
        }
        if options.phase in ("all", "validation"):
            results["parent_agreement"] = parent_agreement(parent, protocol, options.repo, Path(path))
            results["archive_agreement"] = archive_agreement(parent, protocol, options.repo)
        if options.phase in ("all", "scale"):
            results["scale_runs"] = []
            for n in protocol["resampling"]["scale_centers"]:
                report = run_scale_case(parent, protocol, n)
                results["scale_runs"].append(report)
                print(f"{n} centers, {report['bootstrap_draws']} draws, {report['cpu_seconds']:.2f} CPU s", flush=True)
        results["environment"] = measure_platform()
        results["process_cpu_seconds"] = process_time() - start_cpu
    with options.out.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
