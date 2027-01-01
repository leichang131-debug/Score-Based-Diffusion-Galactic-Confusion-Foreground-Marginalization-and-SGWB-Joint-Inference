"""Read-only v1.9.6.1 C6 and schedule replay. Run with Python 3.11 + NumPy.

Default output is JSON on stdout. --check compares to the bundled budget.json.
No draws, fitting or timing jobs. All non-local paths are repository-relative.
"""

import argparse
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CFG = Path("configs/research/route-b")
RES = Path("results/research/route-b")
CACHE = RES / "v196-first-parallel/cache"
DAY = 86400
GIB = 1 << 30
INPUTS = {}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def pinned(path, sha):
    file = ROOT / path
    with file.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    require(actual == sha, str(path))
    INPUTS[str(path)] = actual
    return file


def read(path, sha):
    return json.loads(pinned(path, sha).read_bytes())


def curvature(rows, panel):
    """Reconstruct the worst scaled bound across 3 directions, 3 steps and 64 G."""
    with np.load(pinned(RES / "v193-step062/solver-witness.npz",
                        "2346544de69eab2f051dbfe1973765e24cbbc27b6a23dee57c8ded47fbb07a1a"),
                 allow_pickle=False) as w:
        base = w["f395-0__dense__relative_cholesky"][:, :64]
        lu = w["f395-0__dense__relative_lu"][:, :64]
    with np.load(pinned(RES / "p66-tdcii-lc54/curvature.npz",
                        "f5afa801ab81e7ee318c09b69d2560e206acfd8a7985bbc5ed41b6dece39f85d"),
                 allow_pickle=False) as a:
        old = a["full_stable_reference"]
    g = np.array([row["value"]["D"] for row in rows[:26]])[:, :64]
    errors = (g - g[0] - base, lu - base, old - old[0] - base)
    worst = {}
    for i, direction in enumerate(panel["near"]):
        for j, ((left, right), h) in enumerate(zip(direction, panel["steps"], strict=True)):
            def curve(v):
                return (v[left] - 2 * v[0] + v[right]) / h**2

            scale = np.maximum(1.0, np.abs(curve(base)))
            diff = [np.abs(curve(x)) / scale for x in errors]
            total = sum(diff)
            k = int(np.argmax(total))
            if total[k] > worst.get("budget", -1):
                worst = dict(direction_index=i, step_index=j, step=h,
                             historical_G_observation_index=k, stencil_nodes=[left, 0, right],
                             budget=float(total[k]), cache_vs_historical=float(diff[0][k]),
                             archived_lu=float(diff[1][k]), archived_lc54=float(diff[2][k]))
    return worst


def cache_check():
    gate = read(CFG / "v196-first-parallel/cache-protocol.json",
                "b0b100123233a852439cb4892d5316491a2ff17c73164dda3a116a176f8b3ee4")["limits"]
    panel = read(CFG / "v193-step062/protocol.json",
                 "0c37a7feeddb228f8fdb28a921c2bfb2531860ff574b5104844d9c8572e2999a")["panel"]
    pins = pinned(CACHE / "SHA256SUMS",
                  "bd32ed67c8239632b41bf1b057e64769e971abc144e51ddecffd583c99ba48c3")
    sha = {name: value for value, name in (s.split() for s in pins.read_text().splitlines())}
    report = read(CACHE / "verification.json", sha["verification.json"])
    refine = read(CACHE / "algebra-refine.json", sha["algebra-refine.json"])["nodes"]
    raw = pinned(CACHE / "raw/nodes.jsonl", sha["raw/nodes.jsonl"])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    require([r["index"] for r in rows] == list(range(30)), "C6 panel")
    for r in rows:
        require(r["cold_equals_hit"] and r["covariance_same_bytes"] and
                r["value"]["white_sha256"] == r["reference"]["white_sha256"] and
                all(r["value"][k] == r["reference"][k] for k in ("D", "B")), "coordinate drift")
    require(list(combinations(range(26), 2)) == list(map(tuple, panel["pairs"])), "pairs")
    d, lu = [np.array([r[m]["D"] for r in rows[:26]]) for m in ("value", "independent_lu")]
    require(d.shape == lu.shape == (26, 66), "missing RHS")
    pair_max = float(np.ptp((d - d[0]) - (lu - lu[0]), axis=0).max())
    require(pair_max == report["strict_direct_LU_max_pair_disagreement_nat"] and
            pair_max <= gate["strict_reference_pair_nat_max"], "D pair error")
    cuts = {}
    for name in ("first_pass", "primed_hit"):
        active = [r["timing"][name] for r in rows if name == "primed_hit" or not r["cold_hit"]]
        med = median(sum(t.values()) for t in active)
        require(isclose(med, report["timing"][name]["combined_median_seconds"]), "cache timing")
        cuts[name] = dict(count=len(active), median_seconds=med,
                          projection_median_seconds=median(t["projection_seconds"] for t in active),
                          factor_median_seconds=median(t["factor_seconds"] for t in active))
    failures = {str(r["index"]): max(r["original_chart_algebra"].values()) for r in rows
                if max(r["original_chart_algebra"].values()) > gate["algebra_relative_max"]}
    require(failures.keys() == refine.keys() == {"19", "25"}, "algebra failures changed")
    memo = {}
    for node, r in refine.items():
        require(r["old_algebra"] == rows[int(node)]["original_chart_algebra"], "node mismatch")
        new = max(r["refined_algebra"].values())
        white = r["white_relative_to_original_max"]
        ok = new <= gate["algebra_relative_max"] and white <= gate["white_relative_per_rhs"]
        require(not ok and not r["passed_pressure_probe"], "refinement decision changed")
        memo[node] = dict(native=failures[node], refined=new, relative_white=white,
                          factor_seconds=r["refined_factor_seconds"], both_pass=ok)
    worst = curvature(rows, panel)
    for key, val in report["historical_D_curvature_worst"].items():
        require(worst[key] == val or (isinstance(val, float) and isclose(worst[key], val, rel_tol=1e-13)),
                "curvature mismatch " + key)
    remaining = gate["scaled_curvature_max"] - worst["archived_lc54"] - worst["archived_lu"]
    require(worst["cache_vs_historical"] > remaining and not report["c6_2a_admitted"],
            "historical curvature changed")
    require(report["numerical_cache_coordinate_repair_pass"] and not report["new_A800_timing"],
            "cache scope changed")
    return dict(local_4740_cpu_components_only=cuts, D_comparisons=66 * len(panel["pairs"]),
                D_pair_max_nat=pair_max, thresholds=gate, pressure_nodes=memo,
                worst_historical_curvature=worst, cross_bank_allowance_if_others_unchanged=remaining,
                C6_1_same_coordinates=True, C6_2a_admitted=False)


def memory(cfg):
    """Count dense FP64 and all retained square blocks in the upper band."""
    sizes = {}
    for t in cfg["tiers"]:
        f, b = t["frequency_bins_per_day"], 6 * t["days"]
        d = f * b
        require(d == t["real_dimension"] == 2 * t["complex_dimension"] and
                d*d*8 == t["one_dense_fp64_matrix_bytes"], "tier dimensions")
        sizes[t["id"]] = dict(real=d, complex=d//2, dense_GiB=d*d*8 / GIB)
    last = sizes["d90-f946"]
    require(last["real"] == 946 * 540, "candidate dimensions")
    limit = cfg["budgets"]["four_chain_gpu_gib_max"]
    near = {}
    for r in (1, 4, 8, 16):
        blocks = sum(946 - k for k in range(r+1))
        size = blocks * 540**2 * 8 / GIB
        near[str(r)] = dict(blocks=blocks, one_GiB=size, four_GiB=4*size,
                            four_copies_exceed_gpu_limit_before_workspace=4*size > limit)
    return dict(tiers=sizes, near_90d_946_candidate_only=near, GPU_limit_GiB=limit,
                axes256_GiB=last["real"]*256*8 / GIB,
                exclusions=["workspace", "fill-in", "far blocks", "templates", "transfer buffers"])


def windows(cfg):
    """Exact proposal arithmetic. No overlap assumed between serial and parallel phases."""
    batch = cfg["budgets"]["four_chain_initial_proposals"]
    first = 4 * cfg["chains"]["steps"] + (1 + cfg["budgets"]["separate_confirmation_batches"]) * batch
    require((first, batch) == (151552, 49152), "chain budget")
    old = read(Path("docs/research-plan/route-ab/v1.9.6-audit/planning.json"),
               "671ab3cf26fd9c423bc3a8b3e032125a79089c64dfda3357891048b538afdf25")["cases"]
    t, rate = Fraction(1, 20), 240
    rows = {}
    for label, n, r, k, h, w in [
        ("review87", 87, 450, 8, 5, 23),
        ("more_controls", 87, 450, 13, 5, 23),
        ("two_seed_controls", 96, 450, 16, 5, 23),
        ("balanced_laws", 114, 450, 22, 5, 23),
        ("review_intermediate", 30, 150, 8, 2, 8),
        ("expanded_intermediate", 30, 150, 16, 2, 8),
        ("review_90", 57, 300, 8, 3, 14),
        ("two_seed_90", 66, 300, 16, 3, 14),
        ("two_seed_90_1day_late", 66, 300, 16, 3, 13),
    ]:
        s, p, available = n * first, r * k * batch, (w - h) * DAY
        at_zero = Fraction(p, available)
        margin = available - s*t
        needed = p/margin if margin > 0 else None
        max_t = (available - Fraction(p, rate)) / s
        elapsed = h + (s*t + Fraction(p, rate)) / DAY
        if label != "expanded_intermediate":
            v = old[label]
            require(isclose(float(elapsed), v["days"]) and
                    isclose(float(needed), v["required_aggregate_if_time_left"]), label)
        rows[label] = dict(N=n, R=r, k=k, h=h, W=w, serial_proposals=s, parallel_proposals=p,
                           wall_days=float(elapsed), slack_days=float(w-elapsed),
                           Q_min_at_t=float(needed) if needed is not None else None,
                           integer_Q_quota=ceil(needed) if needed is not None else None,
                           Q_lower_bound_even_at_zero_serial_cost=float(at_zero),
                           max_t_at_Q_if_positive=float(max_t) if max_t > 0 else None,
                           impossible_at_Q_even_with_free_serial=max_t < 0,
                           t_strict_upper_limit_for_finite_Q=available/s)
    return dict(assumed_seconds_per_serial_proposal=float(t), assumed_total_proposals_per_s=rate,
                per_representative=first, per_batch=batch, envelopes=rows,
                step066_max_t_22_targets_4d_no_overhead=4*DAY/(22*first),
                step07_max_pairs_16_fits_2d_no_overhead=2*DAY*rate//(16*batch),
                physical_sample_size=None, measured_90d_rate=None, production_date=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = read(CFG / "v193-step0608/protocol.json",
               "6abd7f1b10f786ffa74dd95763de9b9f354cc76344089ee974f8e552410b6bcd")
    result = dict(scope="Public C6 archive and conditional scenarios only. No new benchmarks.",
                  cache=cache_check(), memory=memory(cfg), schedule=windows(cfg), sha256=INPUTS)
    output = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(output == (HERE / "budget.json").read_text(), "budget.json mismatch")
        print("Verified C6 archive, seven tiers and nine scheduling scenarios.")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
