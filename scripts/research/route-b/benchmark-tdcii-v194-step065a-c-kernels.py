#!/usr/bin/env python3
"""Exercise portable batch quartic Gram kernels outside the production executor."""

import argparse
from contextlib import contextmanager
import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import platform
import resource
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, sleep
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
import scipy

from tdcii_v194_c_rank_update import BACKENDS, RankUpdateWorkspace


PROTOCOL_SHA256 = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
PARENT = Path("scripts/research/route-b")
PRODUCTION = PARENT / "run-tdcii-v193-step065a-formal-center.py"
SHEET = PARENT / "verify-tdcii-v193-step065a-canonical-cells-tight.py"
CSV = Path("docs/research-plan/route-ab/v1.9.4-audit/evidence/batch_profile.csv")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
UNIT = 2.**-53
TINY = np.nextafter(0., 1.)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def load_protocol(path):
    require(digest(path) == PROTOCOL_SHA256, "Frozen engineering protocol differs")
    protocol = json.loads(path.read_bytes())
    require(protocol["scope"] == "isolated_engineering_and_read_only_committed_controls"
            and protocol["c"]["backends"] == list(BACKENDS), "Unknown development scope")
    for filename, recorded in protocol["input_sha256"].items():
        require(digest(filename) == recorded, f"Changed frozen input {filename}")
    require(all(os.environ.get(name) == str(protocol["c"]["max_threads"]) for name in THREADS),
            "Launch with all four BLAS/OMP thread limits set to one")
    return protocol


def array_sha(arrays):
    h = sha256()
    for array in arrays:
        h.update(canonical(list(array.shape)))
        h.update(np.ascontiguousarray(array, dtype="<f8").view(np.uint8))
    return h.hexdigest()


def untouched(target, cut, sentinel):
    return (np.all(target[:cut] == sentinel) and np.all(target[:, :cut] == sentinel)
            and all(np.all(target[row, cut:row] == sentinel) for row in range(cut, len(target))))


def microincrement(proof, original, spec):
    original_receipt = original["batch_rank_update_known_answer"](proof)
    width, prefix, depth = 128, 13, spec["microincrement_depth"]
    i, j = (x + prefix for x in np.triu_indices(width))
    expected = 1. + depth * 2.**-54
    vector = np.asfortranarray(np.full((width, depth), 2.**-27))
    zero = np.zeros((depth, width))
    result = {}
    for backend in BACKENDS:
        workspace = RankUpdateWorkspace(width + prefix, backend, spec["tile_width"])
        upper = np.ones((width + prefix, width + prefix), order="F")
        workspace.add(upper, vector, prefix)
        require(len(i) == spec["microincrement_count"]
                and np.all(upper[i, j] == expected) and untouched(upper, prefix, 1.),
                f"Positive increment or triangle failed for {backend}")
        intervals = workspace.attach(proof["QuarticIntervals"](width + prefix))
        for group in intervals.arrays:
            group.upper.fill(1.)
        intervals.add(((vector.T, zero, zero),), prefix)
        mid, ar, total, white = intervals.products(i, j)
        require(intervals.rows == depth and intervals.groups == 1 and np.all(mid == expected)
                and all(untouched(g.upper, prefix, 1.)
                        and np.all(np.abs(g.upper[i, j] - expected) <= 4*np.spacing(expected))
                        for g in intervals.arrays)
                and np.all(ar[0] <= expected) and np.all(ar[1] >= expected)
                and np.all(total[0] <= expected) and np.all(total[1] >= expected)
                and np.all(white > 0), f"Four finite precision enclosures failed for {backend}")
        result[backend] = {"exact_upper_cells": len(i), "envelope_accumulators": 4,
                           "groups": intervals.groups, "rows": intervals.rows,
                           "structural_prefix_and_lower_triangle_unchanged": True}
    return {"known_increment": expected - 1., "production": original_receipt, "paths": result}


def rational_quartic(batches, shifts, i, j):
    total = Fraction(0)
    for cut, c, s, ar, wh, weight in batches:
        if i < cut:
            continue
        low_i, low_j = i - cut, j - cut
        d_ar, d_wh = shifts
        for row in range(len(c)):
            def quadratures(column):
                # Opposite perturbations expose cancellation in the c+s and c−s rays.
                dc = d_ar * Fraction(float(ar[row, column])) + d_wh * Fraction(float(wh[row, column]))
                return Fraction(float(c[row, column])) + dc, Fraction(float(s[row, column])) - dc

            ci, si = quadratures(low_i)
            cj, sj = quadratures(low_j)
            # This expression comes from integrating the squared products of
            # the constant and two second-harmonic coefficients separately.
            ai, aj = ci*ci + si*si, cj*cj + sj*sj
            bi, bj = ci*ci - si*si, cj*cj - sj*sj
            di, dj = 2*ci*si, 2*cj*sj
            total += Fraction(weight)**2 * (2*ai*aj + bi*bj + di*dj) / 8
    return total


def account_enclosure(span, truth):
    lo, hi = (Fraction(float(value)) for value in span)
    return lo <= truth <= hi


def rational_fixtures(proof, original, protocol):
    dimension = 9
    rng = np.random.default_rng(np.random.SeedSequence([protocol["c"]["synthetic_root"], 2]))
    fixtures = []
    for cut, shift in ((3, 0), (0, 1)):
        c = np.ldexp(rng.integers(-32, 33, (7, dimension - cut)).astype(float), -5)
        s = np.ldexp(rng.integers(-32, 33, c.shape).astype(float), -6)
        c[:, -3:] = np.ldexp(c[:, -3:], [-12, -25, -128])
        s[:, -3:] = np.ldexp(s[:, -3:], [-12, -25, -128])
        # Create near cancellation on a weak, meaningful ray without making
        # almost-zero reference cells the denominator of an unrelated error.
        s[1, -2] = -c[1, -2] + 2.**-56
        ar = np.ldexp(np.maximum(np.abs(c), np.abs(s)), -49)
        wh = np.ldexp(np.maximum(np.abs(c), np.abs(s)), -47)
        fixtures.append((cut, c, s, ar, wh, .625 if shift else .875))
    i, j = np.triu_indices(dimension)
    rational = {shifts: [rational_quartic(fixtures, shifts, a, b) for a, b in zip(i, j, strict=True)]
                for shifts in ((0, 0), (1, 0), (-1, 0), (1, 1), (-1, -1))}
    require(all(item > 0 for item in rational[(0, 0)]), "Degenerate relative-error fixture")
    independent = original["IndependentCells"](proof["SHEET"], dimension)
    harmonic_known = original["IndependentCells"](proof["SHEET"], 2).known_answer()
    for cut, c, s, _, _, weight in fixtures:
        independent.add(c, s, cut, weight)
    harmonic = independent.mat.upper[i, j]
    gates = {key: Fraction(Decimal(value)) for key, value in protocol["thresholds"].items()}
    results = {}
    for backend in BACKENDS:
        ws = RankUpdateWorkspace(dimension, backend, 4)
        gram = ws.attach(proof["QuarticIntervals"](dimension))
        for cut, c, s, ar, wh, weight in fixtures:
            gram.add(proof["rays"](c, s, ar, ar, wh, wh, weight), cut)
        mid, arithmetic, total, white = gram.products(i, j)
        maxima = {"source_relative": Fraction(0), "whitening_relative": Fraction(0),
                  "arithmetic_relative": Fraction(0), "total_relative": Fraction(0)}
        harmonic_gap = Fraction(0)
        for idx, truth in enumerate(rational[(0, 0)]):
            ar_span = tuple(x[idx] for x in arithmetic)
            total_span = tuple(x[idx] for x in total)
            require(all(account_enclosure(ar_span, rational[shift][idx]) for shift in ((0, 0), (1, 0), (-1, 0)))
                    and all(account_enclosure(total_span, rational[shift][idx])
                            for shift in ((0, 0), (1, 1), (-1, -1))),
                    f"High precision weak coordinate escaped the {backend} enclosure")
            require(all(abs(rational[(a, 0)][idx] - rational[(a, b)][idx]) <= Fraction(float(white[idx]))
                        for a, b in ((1, 1), (-1, -1))), f"White perturbation escaped {backend} bound")
            estimate = Fraction(float(mid[idx]))
            additions = {
                "source_relative": Fraction(0),  # Synthetic represented source amplitudes are the reference.
                "arithmetic_relative": max(abs(Fraction(float(x)) - estimate) for x in ar_span)/truth,
                "whitening_relative": Fraction(float(white[idx])) / truth,
                "total_relative": max(abs(Fraction(float(x)) - estimate) for x in total_span)/truth,
            }
            require(all(value <= gates[key] for key, value in additions.items()),
                    f"An original budget was exceeded for {backend}")
            maxima = {key: max(maxima[key], value) for key, value in additions.items()}
            harmonic_gap = max(harmonic_gap, abs(Fraction(float(harmonic[idx])) - truth)/truth)
        require(harmonic_gap <= gates["arithmetic_relative"], "Independent harmonic point exceeded allocation")
        results[backend] = {"diagonal": dimension, "strict_mixed": dimension*(dimension-1)//2,
                            "rational_bracket_checks_per_coordinate": 6,
                            "max_relative_envelopes": {key: float(v) for key, v in maxima.items()},
                            "independent_harmonic_max_relative": float(harmonic_gap),
                            "candidate_tile_fixture_width": ws.tile_width}
    return {"exact_binary64_input_amplitudes": True, "production_independent_harmonic": harmonic_known,
            "coordinate_amplitude_span_binary_exponents": [0, -12, -25, -128],
            "results": results}


@contextmanager
def measure(samples):
    cpu, wall = process_time(), perf_counter()
    yield
    samples.append({"cpu_seconds": process_time()-cpu, "wall_seconds": perf_counter()-wall})


def summary(samples):
    return {kind: {"minimum": min(row[kind] for row in samples),
                   "median": float(np.median([row[kind] for row in samples])),
                   "p95": float(np.percentile([row[kind] for row in samples], 95)),
                   "maximum": max(row[kind] for row in samples)}
            for kind in ("cpu_seconds", "wall_seconds")} | {"trials": samples}


def peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if platform.system() == "Darwin" else 1024*value


def timed_shape(original, c_spec, n, depth):
    dimension = c_spec["dimension"]
    cut = dimension - n
    input_rng = np.random.default_rng(np.random.SeedSequence([c_spec["synthetic_root"], 3, n, depth]))
    matrix = np.asfortranarray(input_rng.random((n, depth)))
    original_target = np.zeros((dimension, dimension), dtype=np.float64, order="F")
    workspace = RankUpdateWorkspace(dimension, "production_platform", c_spec["tile_width"])
    group = SimpleNamespace(upper=original_target, syrk=workspace.native)
    product = np.empty_like(original_target)
    original["batch_rank_update"](group, matrix, cut, product)
    del product
    data = {}
    for backend in BACKENDS:
        instance = RankUpdateWorkspace(dimension, backend, c_spec["tile_width"])
        target = np.zeros_like(original_target)
        instance.add(target, matrix, cut)  # Warm the specific backend and pages.
        maximum = 0.
        n_cells = 0
        for row in range(cut, dimension):
            comparison = original_target[row, row:]
            require(np.all(comparison > 0), "Positive timing reference failed")
            error = np.abs(target[row, row:] - comparison)/comparison
            maximum = max(maximum, float(error.max()))
            n_cells += error.size
        require(n_cells == n*(n+1)//2 and untouched(target, cut, 0.),
                "Shape test changed the upper-triangle denominator")
        if backend == "production_platform" and workspace.native is not None:
            require(maximum == 0., "Platform wrapper differs from native original executor")
        # Positive operands and one isolated addition permit the original dot
        # gamma; a two-implementation difference can be nearly twice it.
        gamma = (2*depth + 26)*UNIT
        pair_bound = 2*gamma/(1-gamma)
        require(maximum <= pair_bound, f"Real-shape all-cell numerical check failed for {backend}")
        samples = []
        for _ in range(c_spec["minimum_timed_trials"]):
            target.fill(0.)
            with measure(samples):
                instance.add(target, matrix, cut)
        data[backend] = {"implementation": instance.implementation,
                         "upper_cells_compared": n_cells, "max_relative_difference": maximum,
                         "two_implementation_gamma_screen": pair_bound,
                         "timing": summary(samples), "process_peak_rss_bytes_so_far": peak_bytes()}
    return {"width": n, "depth": depth, "synthetic_values": True, "backends": data}


def shape_profile(timings, spec):
    with CSV.open(newline="") as handle:
        rows = [
            (int(row["order"]), row["batch"], int(row["n"]), int(row["k"]), int(row["n2k"]))
            for row in csv.DictReader(handle)
        ]
    require(len(rows) == spec["source_batches"]
            and [r[0] for r in rows] == list(range(1, len(rows) + 1))
            and len({r[1] for r in rows}) == len(rows)
            and all(w == n*n*k and n <= spec["dimension"] and k % 4 == 0 for _, _, n, k, w in rows),
            "Original workload profile does not reproduce")
    by_shape = {(x["width"], x["depth"]): x for x in timings}
    weather = {key: {} for key in BACKENDS}
    work = sum(w for _, _, _, _, w in rows)
    for backend, result in weather.items():
        for kind in ("cpu_seconds", "wall_seconds"):
            groups = {key: {"batches": 0, "n2k": 0, "median_scaled_seconds": 0.}
                      for key in by_shape}
            for _, _, n, k, w in rows:
                nearest = min(by_shape, key=lambda key: abs(math.log(n/key[0]))+abs(math.log(k/key[1])))
                summary_at_shape = by_shape[nearest]["backends"][backend]["timing"][kind]
                part = groups[nearest]
                part["batches"] += 1
                part["n2k"] += w
                part["median_scaled_seconds"] += summary_at_shape["median"] * w/(nearest[0]**2*nearest[1])
            # The production coordinate stage uses four certified matrices.
            result[kind] = {"single_matrix_scaled_seconds": sum(g["median_scaled_seconds"] for g in groups.values()),
                            "groups": {f"{n}x{k}": v for (n, k), v in groups.items()}}
    return {"batch_denominator": len(rows), "total_n2k": work,
            "share_k_2048": sum(w for _, _, _, k, w in rows if k == 2048)/work,
            "share_first_360": sum(r[-1] for r in rows[:360])/work,
            "share_last_90": sum(r[-1] for r in rows[-90:])/work,
            "rank_update_estimates": weather,
            "scope": ("One upper-matrix kernel only. Per batch, rescale the nearest measured synthetic "
                      "shape median by n^2*k; excludes the other envelopes, independent harmonic and all "
                      "physical setup, source projection, I/O, scheduling and audit. This is not end-to-end timing.")}


def checkpoint_config(backend, protocol):
    return {"backend": backend, "protocol_sha256": PROTOCOL_SHA256, "width": 69, "batches": 6,
            "root": protocol["c"]["synthetic_root"], "implementation_sha256":
            digest(Path(__file__).with_name("tdcii_v194_c_rank_update.py")),
            "numpy": np.__version__, "scipy": scipy.__version__, "machine": platform.machine(),
            "thread_limits": {key: os.environ[key] for key in THREADS}}


def state_fields(gram):
    return {"groups": gram.groups, "rows": gram.rows, "width": gram.width,
            "trace_lower": float(gram.trace_lower), "trace_upper": float(gram.trace_upper)}


def write_atomic(path, gram, config):
    temporary = path.with_name(path.name + ".tmp")
    arrays = [group.upper for group in gram.arrays]
    state = {"identity": config, "fields": state_fields(gram), "arrays_sha256": array_sha(arrays)}
    serialized = canonical(state)
    with temporary.open("xb") as handle:
        np.savez(handle, metadata=np.frombuffer(serialized, np.uint8),
                 timestamp_sha256=np.frombuffer(sha256(serialized).hexdigest().encode(), np.uint8),
                 **{f"matrix_{i}": value for i, value in enumerate(arrays)})
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_checkpoint(path, gram, config):
    require(not path.with_name(path.name + ".tmp").exists(), "Dirty uncommitted checkpoint")
    with np.load(path, allow_pickle=False) as bundle:
        require(set(bundle.files) == {"metadata", "timestamp_sha256", *(f"matrix_{i}" for i in range(4))},
                "Unexpected candidate checkpoint fields")
        encoded = bundle["metadata"].tobytes()
        require(sha256(encoded).hexdigest().encode() == bundle["timestamp_sha256"].tobytes(),
                "Corrupt candidate checkpoint metadata")
        state = json.loads(encoded)
        require(state["identity"] == config, "Changed candidate checkpoint identity")
        fields = state["fields"]
        groups = fields["groups"]
        widths = [4*(3 + idx % 3) for idx in range(groups)]
        require(0 < groups <= config["batches"] and fields["rows"] == sum(widths)
                and fields["width"] == max(widths) and 0 <= fields["trace_lower"] <= fields["trace_upper"],
                "Inconsistent checkpoint denominator")
        values = [bundle[f"matrix_{i}"] for i in range(4)]
        require(array_sha(values) == state["arrays_sha256"]
                and all(value.dtype == np.float64
                        and value.shape == (config["width"], config["width"])
                        and np.isfinite(value).all() and np.all(value >= 0.)
                        and untouched(value, 0, 0.) for value in values), "Corrupt candidate checkpoint arrays")
        for value, group in zip(values, gram.arrays, strict=True):
            group.upper[:] = value
        for field, value in fields.items():
            setattr(gram, field, value)


def worker(args, protocol, proof):
    config = checkpoint_config(args.backend, protocol)
    gram = RankUpdateWorkspace(config["width"], args.backend, 17).attach(proof["QuarticIntervals"](config["width"]))
    if args.fixture_action == "resume":
        load_checkpoint(args.checkpoint, gram, config)
    for idx in range(gram.groups, config["batches"]):
        cut = [13, 5, 0][idx % 3]
        width = config["width"] - cut
        random = np.random.default_rng(np.random.SeedSequence([config["root"], 7, idx]))
        c, s = random.standard_normal((2, 3 + idx % 3, width)) * 0.125
        ar = np.maximum(np.abs(c), np.abs(s)) * 2.**-49
        gram.add(proof["rays"](c, s, ar, ar, 4*ar, 4*ar, .625), cut)
        if idx == 1 and args.fixture_action == "interrupt":
            write_atomic(args.checkpoint, gram, config)
        if idx == 2 and args.fixture_action == "interrupt":
            print("Committed 2 of 6. Third rank update computed but not committed.", flush=True)
            sleep(70)
            raise RuntimeError("Parent should have terminated the interrupted test process")
    print(json.dumps({"fields": state_fields(gram), "array_sha256": array_sha([x.upper for x in gram.arrays])}),
          flush=True)


def reject_resume(command, checkpoint, mode):
    run = subprocess.run([*command, "--fixture-action", "resume", "--checkpoint", str(checkpoint)],
                         text=True, capture_output=True, timeout=15)
    require(run.returncode != 0 and mode in run.stderr, f"Resume did not reject {mode}")
    return True


def restart_checks(args):
    out = {}
    for backend in ("portable_dsyrk", "tiled_dsyrk_dgemm"):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--protocol", str(args.protocol.resolve()),
                   "--backend", backend]
        with TemporaryDirectory(prefix="tdcii-v194-c-restart-") as scratch:
            path = Path(scratch)/"snapshot.npz"
            baseline = subprocess.run([*command, "--fixture-action", "continuous"], text=True,
                                      capture_output=True, timeout=15, check=True)
            with subprocess.Popen([*command, "--fixture-action", "interrupt", "--checkpoint", str(path)],
                                  stdout=subprocess.PIPE, text=True) as child:
                try:
                    # The child prints after writing an atomic snapshot, then stages
                    # a newer state in memory. Parent confirms the process is live.
                    signal = child.stdout.readline().strip()
                    require(signal.startswith("Committed 2 of 6.") and child.poll() is None and path.is_file(),
                            "Fresh child did not publish the restart marker")
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=15)
            resumed = subprocess.run([*command, "--fixture-action", "resume", "--checkpoint", str(path)],
                                     text=True, capture_output=True, timeout=15, check=True)
            require(baseline.stdout == resumed.stdout, f"{backend}: exact fresh-process replay failed")
            changed_path = Path(scratch)/"mismatched.npz"
            with np.load(path, allow_pickle=False) as payload:
                records = {name: payload[name] for name in payload.files}
            metadata = json.loads(records["metadata"].tobytes())
            metadata["identity"]["root"] = -1
            encoded = canonical(metadata)
            changed_records = {**records, "metadata": np.frombuffer(encoded, np.uint8),
                               "timestamp_sha256": np.frombuffer(sha256(encoded).hexdigest().encode(), np.uint8)}
            np.savez(changed_path, **changed_records)
            rejects = {"changed_identity": reject_resume(command, changed_path, "Changed candidate checkpoint")}
            dirty = path.with_name(path.name + ".tmp")
            dirty.write_bytes(b"uncommitted")
            rejects["dirty_checkpoint"] = reject_resume(command, path, "Dirty uncommitted checkpoint")
            broken_path = Path(scratch)/"corrupt.npz"
            records["matrix_1"] = records["matrix_1"].copy()
            records["matrix_1"][0, 0] = 1.
            np.savez(broken_path, **records)
            rejects["corrupt_arrays"] = reject_resume(command, broken_path, "Corrupt candidate checkpoint arrays")
            rejects["missing"] = reject_resume(command, Path(scratch)/"absent.npz", "No such file")
            out[backend] = {"fresh_process": True, "interrupted_process_returncode": child.returncode,
                            "phase": signal, "checkpoint_committed_batches": 2,
                            "resumed": json.loads(resumed.stdout), "exact": True, "negative": rejects}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fixture-action", choices=("continuous", "interrupt", "resume"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backend", choices=BACKENDS)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    cadence = protocol["c"]
    sys.path.insert(0, str(PARENT))
    proof = runpy.run_path(str(SHEET))
    if args.fixture_action:
        require(args.backend and (args.fixture_action == "continuous" or args.checkpoint is not None),
                "Missing candidate backend or checkpoint")
        worker(args, protocol, proof)
        return
    require(args.out is not None, "Missing evidence path")
    original = runpy.run_path(str(PRODUCTION))
    data = {"protocol_sha256": PROTOCOL_SHA256,
            "implementation_sha256": {str(p.name): digest(p) for p in (
                Path(__file__), Path(__file__).with_name("tdcii_v194_c_rank_update.py"), PRODUCTION, SHEET)},
            "scope": protocol["scope"], "held": protocol["held"],
            "environment": {"platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
                            "thread_limits": {name: os.environ[name] for name in THREADS}, "gpu_executed": False},
            "microincrement": microincrement(proof, original, cadence),
            "high_precision_small_weak": rational_fixtures(proof, original, protocol)}
    data["timings"] = [timed_shape(original, cadence, *shape) for shape in cadence["timing_shapes"]]
    data["profile"] = shape_profile(data["timings"], cadence)
    data["restart"] = restart_checks(args)
    data["isolated_process_peak_rss_bytes"] = peak_bytes()
    data["all_source_physical_certified"] = False
    data["deployment_authorized"] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("All scoped synthetic numeric, performance, and fresh restart checks passed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, BadZipFile) as failure:
        print(f"C engineering rejected: {failure}", file=sys.stderr)
        sys.exit(2)
