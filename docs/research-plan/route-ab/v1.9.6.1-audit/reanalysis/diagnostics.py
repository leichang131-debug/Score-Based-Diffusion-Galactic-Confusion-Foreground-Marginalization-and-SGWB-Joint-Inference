"""Read-only R5 and ICC diagnostics. Counts describe independent layers at a fixed reference rate."""
import csv
import gzip
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom

P = Path("results/research/route-b/v196-first-parallel")
OUT = Path(__file__).resolve().parent
BASE = "407a54d23e4e0d06a72089d62174437271fd7a73"
PINS = "57bb8542da14f7ebda856b18fa522a041ebe6efd4f2c8a2cba352560c62d5011"
DOCS = {Path("README.md"), P / "README.md", P / "tail/README.md"}


def read(path):
    return json.loads((P / path).read_bytes())


def store(name, result):
    (OUT / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_inputs():
    """Check the original publication. Only the three corrected reports come from history."""
    assert digest(P / "publication-sha256.json") == PINS
    pins = read("publication-sha256.json")["files_sha256"]
    assert len(pins) == 65 and DOCS.issubset(map(Path, pins))
    for name, expected in pins.items():
        if Path(name) in DOCS:
            data = subprocess.check_output(["git", "show", f"{BASE}:{name}"])
            actual = hashlib.sha256(data).hexdigest()
        else:
            actual = digest(Path(name))
        if actual != expected:
            raise ValueError(f"Original input hash mismatch for {name}")
    return len(pins)


def arm_stats(rows, name):
    scales = [r["scale_and_budget"][name]["blocks"]["weak"] for r in rows]
    steps = [u for r in rows for u in r["arms"][name]["guard_and_axis_block_trace"]]
    assert len(steps) == len(rows) * 24

    def gain(parts):
        base = sum(r["arms"]["baseline"]["excess"] for r in parts)
        return 1 - sum(r["arms"][name]["excess"] for r in parts) / base

    bins = defaultdict(list)
    for row in rows:
        bins[row["cell"].split("|")[1]].append(row)
    return dict(
        hits=sum(row["cap_limited"] for row in scales), n=len(rows),
        ratio_median=float(np.median([v["scale"] / v["requested_scale"] for v in scales])),
        gradients_median=np.median([u["axis_gradient_norm_by_block"] for u in steps], axis=0).tolist(),
        dynamic_clips=sum(u["clip"] < 1 for u in steps), gain=gain(rows),
        improved=sum(r["arms"][name]["excess"] < r["arms"]["baseline"]["excess"] for r in rows),
        gain_by_weak_H={h: gain(bins[h]) for h in sorted(bins)},
    )


def variance_parts(families, metric, strata):
    """Use equal weights over strata, then cells in each stratum, then paired episodes."""
    parts = {}
    for family in strata:
        cells = defaultdict(list)
        for row in families[family]:
            b, a = [row["arms"][name][metric] for name in ("baseline", "guarded_symmetric")]
            cells[row["cell"]].append(.99 * b - a if metric == "excess" else a - b)
        for key, values in cells.items():
            assert len(values) == 2 and key not in parts
            variance = np.var(values, ddof=1) / (len(strata) * len(cells))**2 / len(values)
            parts[key] = dict(values=values, variance=float(variance))
    total = sum(m["variance"] for m in parts.values())
    df = total**2 / sum(m["variance"]**2 for m in parts.values())
    for item in parts.values():
        item["fraction"] = item["variance"] / total
    return dict(welch_df=df, top_cell=max(parts, key=lambda c: parts[c]["fraction"]), cells=parts)


def training_summary(nfiles):
    raw = gzip.decompress((P / "d2-round5/development.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == read("d2-round5/selection.json")["development_sha256"]
    families = json.loads(raw)["families"]
    updates = sum(len(x["guard_and_axis_block_trace"]) for rows in families.values()
                  for row in rows for x in row["arms"].values())
    episodes = sum(map(len, families.values()))
    assert episodes == 90 and updates == 10800
    d2 = dict(sha256_files=nfiles, episodes=episodes, updates=updates)
    arms = ["round4_fixed_cap", "guarded_symmetric", "guarded_feasible_init"]
    weak = ["sparse_weak", "mixed_weak"]
    for family in weak:
        d2[family] = {k: arm_stats(families[family], k) for k in arms}
    d2["excess"] = variance_parts(families, "excess", weak)
    d2["weak_probe"] = variance_parts(families, "weak_probe", ["mixed_weak"])
    store("d2.json", d2)


def probability(n, r, rho, p, log=False):
    """K is the number of occupied centres. Convolve the positive counts given K."""
    j = np.arange(r, dtype=float)
    if rho == 0:
        ratios = (r - j) / (j + 1) * p / (1 - p)
    else:
        s = 1 / rho - 1
        ratios = (r - j) / (j + 1) * (s * p + j) / (s * (1 - p) + r - 1 - j)
    mass = np.r_[1., np.cumprod(ratios)]
    mass /= mass.sum()
    pos = mass[1:].sum()
    # The last bin groups all counts >= 40. Every K >= 40 qualifies.
    cond = np.r_[0., mass[1:40] / pos, mass[40:].sum() / pos]
    counts = np.array([1.])
    tail = binom.sf(39, n, pos)
    for i in range(1, 40):
        counts = np.convolve(counts, cond)
        counts = np.r_[counts[:40], counts[40:].sum()]
        if i >= 12:
            tail += binom.pmf(i, n, pos) * counts[40]
    return 13 * math.log10(tail) if log else float(tail**13)


def icc_tables():
    cost = read("tail/cost-review.json")
    p = cost["gaussian_joint_rate_used_in_sensitivity"]
    levels = [0., .001, .01, .05]
    with (OUT / "icc.csv").open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["centres_per_layer", "repeats"] + [f"ICC={i}" for i in levels]
                   + ["cpu_hours_partial_at_fallback_1pct"])
        for row in cost["conditional_13_layer_grid"]:
            n, r = row["centers_per_layer"], row["repeats"]
            got = {t["icc"]: t["joint_if_independent_layers"] for t in row["count_conditions"]}
            assert len(got) == len(row["count_conditions"]) and set(got) == set(levels)
            vals = [probability(n, r, t, p) for t in levels]
            assert all(math.isclose(got[t], v, rel_tol=1e-8, abs_tol=1e-300) for t, v in zip(levels, vals))
            for k, rho in enumerate(levels):
                if vals[k] < 1e-305:
                    v = probability(n, r, rho, p, log=True)
                    vals[k] = f"{10**(v - math.floor(v)):.10f}e{math.floor(v)}"
            remaining, = [k["remaining_cpu_hours"] for k in row["fallback_and_cost"]
                          if k["fallback_assumption"] == .01]
            w.writerow([n, r, *vals, 48 - remaining])

    tim = read("tail/projection-repeat.json")["timings"]
    minima = []
    for r in [64, 128, 256, 512, 1024]:
        a, b = 1, 20000
        while b - a > 1:
            mid = (a + b) // 2
            if probability(mid, r, .01, p) < .8:
                a = mid
            else:
                b = mid
        prev, first = probability(a, r, .01, p), probability(b, r, .01, p)
        assert prev < .8 <= first
        draws = min(128, r)
        hot = tim["draws"][str(draws)]["combined_fast_path"]["cpu_seconds"]["median"] / draws
        cpu = 13 * b * (cost["observed_cpu"]["setup_and_projection_cache"]
                        + r * (hot + .01 * cost["observed_cpu"]["forced_fallback"]))
        minima.append(dict(repeats=r, min_centres=b, layers=13, rate=p, icc=.01,
                           joint_n_minus_one=prev, joint_n=first, hours_median_synthetic_no_reduction=cpu / 3600,
                           seconds_left_per_center=(48 * 3600 - cpu) / (13 * b)))
    store("sensitivity.json", minima)


def symmetric_limits():
    # For a symmetric, variance-one active component, m6 >= m4², so k >= b²/lambda + 9b - 6lambda.
    with (OUT / "moments.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    effect = {}
    for c in sorted(set(r["center"] for r in rows)):
        vals = [r for r in rows if r["center"] == c and r["candidate"] == "QP" and r["set"] == "axes"]
        assert len(vals) == 256
        b = np.array([float(r["physical_minus_k4"]) for r in vals])
        k = np.array([float(r["physical_k6"]) for r in vals])
        upper = 10 * (b / 1.5)**1.5

        def necessary(K):
            return (9 * b - K + np.sqrt((9 * b - K)**2 + 24 * b * b)) / 12

        effect[c] = dict(
            critical_b_dual_peak=float((5 * .97**2 / (4 * 1.5**1.5))**2),
            count_bimodal_given_physical_k6=int(sum(8 * b * b / .97**2 > k)),
            count_symmetric_active_via_physical_upper=int(sum(necessary(upper) > .5)),
            count_symmetric_active_via_actual_k6=int(sum(necessary(k) > .5)),
            lambda_necessary_not_sufficient_if_matching_both=float(max(necessary(k))),
        )
    assert len(effect) == 4
    store("symmetric_limits.json", effect)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to retain input and coverage checks")
    training_summary(verify_inputs())
    icc_tables()
    symmetric_limits()
