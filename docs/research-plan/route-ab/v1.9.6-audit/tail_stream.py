#!/usr/bin/env python3
"""Exact extreme ranks for the v1.9.5 synthetic whole-center fixtures only."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ranks(draws, family, alpha="0.05"):
    t = Fraction(str(alpha)) * draws / (2 * family)
    # Store the k smallest and h largest. The upper rank is B - floor(t).
    k, h = math.ceil(t), math.floor(t) + 1
    check(1 <= k <= h <= draws, "Invalid order ranks")
    return k, h


class ExtremeRanks:
    """Integer scores in ascending order. Duplicate scores count separately."""
    def __init__(self, draws, family, columns):
        self.draws, self.family, self.cols = draws, family, columns
        self.k, self.h = ranks(draws, family)
        self.lo = np.empty((columns, 0), dtype=np.int64)
        self.hi = self.lo.copy()
        self.used = 0

    def update(self, x):
        check(x.dtype == np.int64 and x.ndim == 2 and x.shape[1] == self.cols
              and 0 < len(x) <= self.draws - self.used, "Invalid count block")
        self.used += len(x)
        # Retain multiplicity, even when intermediate left and right tails overlap.
        for low, capacity in ((True, self.k), (False, self.h)):
            y = np.concatenate((self.lo if low else self.hi, x.T), axis=1)
            if y.shape[1] > capacity:
                pivot = capacity - 1 if low else y.shape[1] - capacity
                y.partition(pivot, axis=1)
                y = (y[:, :capacity] if low else y[:, -capacity:]).copy()
            if low:
                self.lo = y
            else:
                self.hi = y

    def result(self):
        check(self.used == self.draws, "Incomplete draws")
        return np.stack((self.lo.max(axis=1), self.hi.min(axis=1)), axis=1)

    def ordered(self):
        return [np.sort(v, axis=1) for v in (self.lo, self.hi)]


def descending_score(weights, centers, cutoff):
    """Encode amplitudes as negative indices in the fixed descending array."""
    result = np.empty(len(weights), dtype=np.int64)
    remaining = np.arange(len(weights))
    carry = np.zeros(len(weights), dtype=np.int64)
    for start in range(0, len(centers), 32):
        block = weights[np.ix_(remaining, centers[start:start+32])]
        scan = np.cumsum(block, axis=1) + carry[:, None]
        done = scan[:, -1] > cutoff
        result[remaining[done]] = -start - np.argmax(scan[done] > cutoff, axis=1)
        remaining, carry = remaining[~done], scan[~done, -1]
        if not len(remaining):
            return result
    raise ValueError("Weight does not cover rank")


class Stream:
    def __init__(self, reg, parent, layer, values):
        fix = reg["fixture"]
        self.draws, self.n, self.r = (fix[f] for f in (
            "bootstrap_draws_per_layer", "centers_per_layer", "pairs_per_center"))
        self.size = self.n * self.r
        check(self.size <= np.iinfo(np.int64).max and self.draws == 4096 and
              values.shape == (3, 2, self.n, self.r, 24) and
              np.isfinite(values).all() and (values >= 0).all(), "Invalid engineering fixture")
        self.rng = np.random.default_rng(np.random.SeedSequence([fix["root"], layer, 0]))
        self.identity = digest([reg, parent, layer, np.__version__,
                                hashlib.sha256(values.tobytes()).hexdigest()])
        self.p = ExtremeRanks(self.draws, reg["physical_gates"]["probability_endpoints"], 294)
        self.q = ExtremeRanks(self.draws, reg["physical_gates"]["amplitude_endpoints"], 288)
        self.profiles, self.names, self.orders = [], [], []
        self.q_index = {}
        self.cuts = [self.size - math.ceil(self.size * Fraction(str(p)))
                     for p in parent["probabilities"]]
        levels = [parent["thresholds_gaussian_absolute"][str(p)] for p in parent["probabilities"]]
        for iw, window in enumerate(parent["windows"]):
            for il, law in enumerate(parent["laws"]):
                table = values[iw, il]
                for axis in range(table.shape[-1]):
                    v = table[..., axis]
                    order = np.argsort(-v.ravel(), kind="stable")
                    self.orders.append((v.ravel()[order], order // self.r))
                    for j, threshold in enumerate(levels):
                        self.q_index[len(self.names)] = 2 * (len(self.orders) - 1) + j
                        self.names.append((window, law, axis, j))
                        self.profiles.append((v > threshold).sum(axis=1))
                self.names.append((window, law, None, None))
                self.profiles.append(((table[..., 0] > levels[0]) &
                                      (table[..., 1] > levels[0])).sum(axis=1))
        self.profiles = np.stack(self.profiles, axis=1)

    def advance(self, chunk, stop=None):
        stop = self.draws if stop is None else stop
        check(0 < chunk <= 256 and self.p.used <= stop <= self.draws, "Invalid chunk")
        while self.p.used < stop:
            w = self.rng.multinomial(self.n, np.full(self.n, 1 / self.n),
                                     size=min(chunk, stop - self.p.used))
            self.p.update(w @ self.profiles)
            self.q.update(np.column_stack([descending_score(w, centers, cut)
                                           for _, centers in self.orders for cut in self.cuts]))

    def endpoints(self):
        p, q = self.p.result(), self.q.result()
        out = {}
        for i, name in enumerate(self.names):
            amp = None
            if i in self.q_index:
                idx = self.q_index[i]
                amp = self.orders[idx // 2][0][-q[idx]].tolist()
            counts = self.profiles[:, i]
            out[name] = (p[i].tolist(), amp, int(counts.sum()), int(np.count_nonzero(counts)))
        return out

    def content(self):
        check(self.p.used == self.q.used, "Mismatched draws")
        arrays = self.p.ordered() + self.q.ordered()
        return dict(identity=self.identity, completed=self.p.used,
                    rng=self.rng.bit_generator.state,
                    tails=[a.tolist() for a in arrays])

    def save(self, path):
        state = self.content()
        temporary = path.with_suffix(".part")
        with temporary.open("x") as stream:
            json.dump(dict(state=state, sha256=digest(state)), stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    def restore(self, path):
        payload = json.loads(path.read_text())
        state = payload["state"]
        check(digest(state) == payload["sha256"] and state["identity"] == self.identity,
              "Checkpoint identity or checksum")
        n = state["completed"]
        check(type(n) is int and 0 < n <= self.draws and len(state["tails"]) == 4,
              "Invalid cursor")
        for pair, start in ((self.p, 0), (self.q, 2)):
            pair.lo, pair.hi = [np.asarray(a) for a in state["tails"][start:start+2]]
            for arr, width in ((pair.lo, pair.k), (pair.hi, pair.h)):
                check(arr.shape == (pair.cols, min(n, width)) and arr.dtype == np.int64 and
                      np.all(np.diff(arr, axis=1) >= 0), "Invalid tails")
            pair.used = n
        self.rng.bit_generator.state = state["rng"]


def reject(call):
    try:
        call()
    except ValueError:
        return True
    raise ValueError("Expected rejection")


def compare(reg, parent, layer, values, old, archived, folder, ties=False):
    fixture = reg["fixture"]
    start = process_time()
    previous = old.TailExperiment(reg, parent, layer, values)
    previous.run(fixture["chunk_rows"])
    reference = previous.endpoints()
    if not ties:
        check(previous.state_digest() == archived["complete_state_sha256"] and
              previous.inputs_sha256 == archived["input_sha256"], "Historical replay mismatch")
    cpu_reference = process_time() - start
    start = process_time()
    run = Stream(reg, parent, layer, values)
    run.advance(256)
    result = run.endpoints()
    cpu_stream = process_time() - start
    check(result == reference and run.rng.bit_generator.state == previous.rng.bit_generator.state,
          "Reference disagrees")
    partial = Stream(reg, parent, layer, values)
    partial.advance(256, 1024)
    path = folder / "partial.json"
    partial.save(path)
    reject(partial.endpoints)
    resumed = Stream(reg, parent, layer, values)
    resumed.restore(path)
    resumed.advance(149)
    check(resumed.content() == run.content() and result == resumed.endpoints(),
          "Restart or chunk invariance failed")
    if ties:
        reject(lambda: Stream(reg, parent, layer + 1, values).restore(path))
        payload = json.loads(path.read_text())
        payload["state"]["tails"][0][0][0] += 1
        path.write_text(json.dumps(payload))
        reject(lambda: resumed.restore(path))
    return dict(layer=parent["layers"][layer], ties=ties, probability=len(result),
                amplitude=sum(row[1] is not None for row in result.values()),
                endpoint_sha256=digest(list(result.items())), resume_state_sha256=digest(run.content()),
                reference_input_sha256=previous.inputs_sha256, exact_match=True,
                cpu_s_reference=cpu_reference, cpu_s_stream=cpu_stream)


def full_column(reg, parent, old):
    """One synthetic axis, 16 centers. Independent checks by histogram and CDF."""
    gates, fix = reg["physical_gates"], reg["fixture"]
    draws = gates["registered_full_resample_draws_per_layer"]
    n = fix["centers_per_layer"]
    values = old.values_for_layer(reg, 0)[0, 0, :, :, 0]
    profile = np.count_nonzero(values > parent["thresholds_gaussian_absolute"]["0.99"], axis=1)
    p, q = [ExtremeRanks(draws, gates[name + "_endpoints"], 1)
            for name in ("probability", "amplitude")]
    rng = np.random.default_rng(np.random.SeedSequence([fix["root"], 0, 0]))
    h = np.zeros(values.size+1, dtype=np.int64)
    ha = np.zeros(values.size, dtype=np.int64)
    order = np.argsort(values.ravel(), kind="stable")[::-1]
    rank = math.ceil(Fraction(99, 100) * values.size)
    start = process_time()
    while p.used < draws:
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(8192, draws-p.used))
        counts = w @ profile
        amp = descending_score(w, order // values.shape[1], values.size-rank)
        p.update(counts[:, None])
        q.update(amp[:, None])
        h += np.bincount(counts, minlength=h.size)
        ha += np.bincount(-amp, minlength=ha.size)
    interval = p.result()[0]
    position = q.result()[0]
    amp_interval = values.ravel()[order[-position]]
    checks = {}
    for name, hist, actual in (("probability", h, interval),
                               ("amplitude", ha[::-1], position + values.size - 1)):
        lr = old.interval_ranks(draws, 0.05, gates[name + "_endpoints"])
        check(hist.sum() == draws and np.array_equal(np.searchsorted(hist.cumsum(), lr), actual),
              "Full-depth histogram mismatch")
        checks[name] = dict(ranks=list(lr), tail_sizes=list(ranks(draws, gates[name+"_endpoints"])))
    # Audit the returned amplitude order values independently via the center empirical CDF.
    rng = np.random.default_rng(np.random.SeedSequence([fix["root"], 0, 0]))
    c = np.stack([np.count_nonzero(op(values, x), axis=1) for x in amp_interval
                  for op in (np.less, np.less_equal)], axis=1)
    cumulative = np.zeros(4, dtype=np.int64)
    for start_row in range(0, draws, 8192):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(8192, draws-start_row))
        cumulative += np.count_nonzero(w @ c >= rank, axis=0)
    for j, x in enumerate(checks["amplitude"]["ranks"]):
        check(cumulative[2*j] < x <= cumulative[2*j+1], "Full-depth inverse CDF mismatch")
    return dict(draws=draws, centers=n, repeats=values.shape[1], window=60, law="G", axis=0,
                level=0.99, layer=parent["layers"][0], ranks=checks, probability_counts=interval.tolist(),
                amplitude=amp_interval.tolist(), inverse_cdf_counts=cumulative.tolist(),
                histogram_and_inverse_cdf_match=True, cpu_s_with_audit=process_time()-start)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    opt = args.parse_args()
    root = opt.root.resolve()
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        check(os.environ.get(variable) == "1", f"Set {variable} to 1")
    script = root / "scripts/research/route-b/benchmark-tdcii-v195-e-full-tail-family.py"
    receipt = root / "results/research/route-b/v195-step065a-e-cost/full-family-synthetic.json"
    check(sha(receipt) == "68077fc3f115a0964f9158130b1416377a57e77baa1bdcc845b52fe79a2cd738",
          "Changed historical receipt")
    archived = json.loads(receipt.read_bytes())
    check(sha(script) == archived["implementation_sha256"], "Changed reference")
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("v195_fixture", script)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    reg, parent = old.load_protocol(root, root / "configs/research/route-b/v195-step065a-e-cost/protocol.json")
    check(reg["physical_gates"]["family_alpha"] == 0.05, "Changed alpha")
    with TemporaryDirectory(dir=opt.out.parent) as workspace:
        rows = [compare(reg, parent, i, old.values_for_layer(reg, i), old, r, Path(workspace))
                for i, r in enumerate(archived["layer_receipts"])]
        tied = np.round(old.values_for_layer(reg, 0), 1)
        tied[..., 0, :2] = parent["thresholds_gaussian_absolute"]["0.99"]
        tied[..., 1, :2] = parent["thresholds_gaussian_absolute"]["0.999"]
        extra = compare(reg, parent, 0, tied, old, None, Path(workspace), ties=True)
    check(len(rows) == 13 and sum(r["probability"] for r in rows) == 3822 and
          sum(r["amplitude"] for r in rows) == 3744, "Family missing")
    # B alpha / (2 M) = 1 exactly. Keeping one maximum would give 40 rather than 39.
    edge = ExtremeRanks(40, 1, 1)
    edge.update(np.arange(1, 41, dtype=np.int64)[:, None])
    check(edge.result().tolist() == [[1, 39]] and (edge.k, edge.h) == (1, 2),
          "Upper order statistic off by one")
    reject(lambda: edge.update(np.ones((1, 1), dtype=np.int64)))
    depth = full_column(reg, parent, old)
    n, r = 1058, 512
    hist = 8 * (294 * (n * r + 1) + 288 * n * r)
    kept = 8 * sum(columns * sum(ranks(depth["draws"], family))
                   for columns, family in ((294, 3822), (288, 3744)))
    result = dict(schema="route-ab-v196-tail-extremes-1", scope="synthetic_only",
                  numpy=np.__version__, reference_sha256=sha(script), implementation_sha256=sha(Path(__file__)),
                  parent_receipt_sha256=sha(receipt), per_layer_draws=4096, layers=rows,
                  exact_match=dict(probability=3822, amplitude=3744, restart_all_layers=True,
                                   checkpoint_after=1024, chunks=[256, 149]),
                  extra_tied_fixture=extra,
                  rejected=["incomplete draws", "changed layer", "damaged checkpoint", "excess draws"],
                  integral_tail_boundary=dict(draws=40, alpha=0.05, family=1, expected=[1, 39],
                                              incorrect_symmetric_maximum=40),
                  cpu_seconds_one_pass={name: sum(row["cpu_s_"+name] for row in rows)
                                        for name in ("reference", "stream")},
                  full_depth_single_column=depth,
                  memory_estimate_per_layer=dict(centers=n, repeats=r, int64_histogram_bytes=hist,
                                                 retained_int64_bytes=kept, ratio=hist / kept,
                                                 excludes="weights, sort order, inputs, scratch and checkpoints"),
                  physical_certification=False, formal_sample_size_issued=False,
                  opens_held_streams=False, sampling_started=False)
    with opt.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
