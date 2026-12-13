#!/usr/bin/env python3
"""Recompute v1.8 calibration tables from immutable, archived LC1--LC4 evidence.

Requires Python >=3.9 and git with the pinned commit available. Uses the
standard library only. No fits, simulations, network calls or locked samples.
The LC3 t critical values, noncentral-t powers and numerical buffers (which
also include analytic controls) come from the archived independent verifier.
Mean scores and their SDs are recomputed from the two sets of NPZ log densities.
"""

import argparse
import ast
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from math import comb, fsum, isclose, prod, sqrt
from pathlib import Path
import re
import struct
import subprocess
import zipfile


REVISION = "341803b3bc3fc70d6376d86588440780db092213"
BASE = "results/research/route-b/p66-tdcii-"
SEEDS = (2605683, 2605681)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b):
    check(isclose(a, b, abs_tol=1e-10, rel_tol=1e-11), (a, b))


class Archive:
    def __init__(self, root):
        self.root = root
        self.inputs = {}

    def get(self, path):
        data = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=self.root)
        self.inputs[path] = {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
        return data

    def read(self, suffix):
        return json.loads(self.get(BASE + suffix + ".json"))


def lc1(a):
    obj = a.read("lc1-lc4/lc1")
    check(obj["passed"] and obj["threshold_nat"] == 0.1, "LC1")
    result = {}
    for law in "GP":
        data = obj["targets"][law]
        check(data["passed"] and not data["failed_probe_ids"], law)
        values = {}
        for name, mode in (("production_vs_tight", "production"), ("strict_vs_tight", "strict"),
                           ("terminal_095_vs_1", "earlier")):
            errors = [r[mode]["log_r"] - r["strict_comparison"]["log_r"] for r in data["rows"].values()]
            delta = max(errors) - min(errors)
            close(delta, data["comparisons"][name]["pair_error_nat"])
            check(delta <= 0.1 if mode == "production" else delta < 0.01, name)
            values[name] = delta
        result[law] = dict(pair_errors_nat=values, unique_points=data["unique_points"],
                           registered=len(data["rows"]))
    return result


def lc2(a, truth):
    obj = a.read("lc2/physical")
    gate = obj["physical_gaussian_screen"]
    check(gate["candidate_pair_rmse_nat_max"] == gate["candidate_pair_rmse_fraction_of_zero_max"] == 0.5,
          "LC2 Gaussian gate")
    result = {}
    for seed, key in zip(SEEDS, ("G-B-linear", "G-B-linear-seed2")):
        target = obj["targets"][key]
        rows, s = target["rows"], target["summary"]
        check(len(rows) == 25 and rows["truth"]["theta"] == truth, key)
        check(str(seed) in target["weights"]["path"], key)
        rmse = {}
        for model in "AB":
            errors = [r[model]["loglike"] - r["G_star"]["loglike"] for r in rows.values()]
            rmse[model] = sqrt(fsum((x-y)**2 for x, y in combinations(errors, 2)) / comb(len(errors), 2))
            close(rmse[model], s[f"pair_rmse_{model}_vs_G_star_nat"])
        limit = min(0.5, 0.5 * rmse["A"])
        close(limit, s["gaussian_screen_limit_nat"])
        check(rmse["B"] > limit and s["gaussian_screen_passed"] is False, key)
        errors = [r["B_production_loglike"] - r["B"]["loglike"] for r in rows.values()]
        fast_strict = max(errors) - min(errors)
        close(fast_strict, s["projection_fast_strict_pair_nat"])
        result[str(seed)] = dict(pair_rmse_nat=rmse, limit_nat=limit, passed=rmse["B"] <= limit,
                                 fast_strict_pair_nat=fast_strict, weight_sha256=target["weights"]["sha256"])
    directions = {}
    for name in ("galactic_A2_alpha2", "acc_ast", "sound_wave"):
        theta = rows[name + "/1"]["theta"]
        directions[name] = [round(x-y, 12) for x, y in zip(theta, truth)]
    return dict(observations=1, law="G", points=len(rows), pairs=comb(len(rows), 2),
                by_seed=result, direction_vectors=directions)


def truth_slice(a, truth, lc2_results):
    peak, curves = {}, []
    for index, seed in enumerate(SEEDS):
        raw = a.get(BASE + f"truth-grid/rows/P-seed{index}.jsonl")
        points = {}
        for line in raw.splitlines():
            row = json.loads(line)
            theta = row["theta"]
            if theta[:4] + theta[5:] != truth[:4] + truth[5:]:
                continue
            check(row["cell"] == "P" and row["weight_index"] == index, "P grid coordinates")
            check(row["weight_sha256"] == lc2_results["by_seed"][str(seed)]["weight_sha256"], "EMA")
            points[theta[4]] = row["evaluations"]["strict"]
        check(len(points) == 68, "P log_A2 coordinates")
        for key in (("log_a", "log_b") if index == 0 else ("log_b",)):
            curves.append([((v+6.32)*100, points[v][key]-points[truth[4]][key]) for v in sorted(points)])
        edge = min(points)
        check(edge == -6.32 and max(points, key=lambda v: points[v]["log_b"]) == edge, "P log_A2 peak")
        diff = {k: points[edge][k] - points[truth[4]][k] for k in ("log_a", "log_r", "log_b")}
        close(diff["log_b"], diff["log_a"] + diff["log_r"])
        peak[str(seed)] = diff
    return curves, dict(log_A2_truth=truth[4], log_A2_grid_peak=edge, delta_nat=peak)


def lc4(data):
    check(data["observation_id"] == "tdcii-p6-gp-development-000001", "observation")
    check(data["quantile_levels"] == [0.025, 0.16, 0.5, 0.84, 0.975], "quantiles")
    results = {}
    start, end = [data["scan_rows"][f"between-method-centers/{k}"] for k in ("0.0", "1.0")]
    for method, center in (("A-matched", start), ("B-linear", end)):
        fit = data["parameter_results"][method]
        values = {}
        for i, name in enumerate(data["parameter_order"]):
            lo, _, med, _, hi = (line[i] for line in fit["quantiles"])
            true = data["truth"][i]
            close(med, center["theta"][i])
            close(abs(med - true), fit["absolute_error"][i])
            close(hi - lo, fit["width_95"][i])
            check((lo <= true <= hi) == fit["within_95"][i], name)
            if i >= 6:
                values[name] = dict(absolute_error=abs(med - true), width_95=hi-lo, inside_95=lo <= true <= hi)
        results[method] = values
    diff = {k: end[k] - start[k] for k in ("log_a", "log_r", "log_b")}
    for k, v in diff.items():
        close(v, data["center_path_delta_nat"]["delta_" + k])
    close(diff["log_b"], diff["log_a"] + diff["log_r"])
    return dict(primary_parameters=results, center_path_delta_nat=diff)


def read_scores(archive, index, n, h):
    """Read the registered little-endian, C-order float64 NPY arrays without NumPy."""
    raw = archive.read(f"loglike_{index}.npy")
    check(raw[:8] == b"\x93NUMPY\x01\x00", "NPY 1.0")
    offset = 10 + struct.unpack_from("<H", raw, 8)[0]
    header = ast.literal_eval(raw[10:offset].decode("ascii"))
    shape = (3, 2, 2, 6, 2, n)  # direction, step, sign, model, law, draw
    check(header == {"descr": "<f8", "fortran_order": False, "shape": shape}, header)
    flat = struct.unpack(f"<{prod(shape)}d", raw[offset:])
    scores = {}
    for direction in range(3):
        for law in range(2):
            for level in range(2):
                block = []
                for model in range(6):
                    j = (((direction*2 + level)*2*6 + model)*2 + law)*n
                    block.append([(flat[j+12*n+k] - flat[j+k]) / (2*h/(2**level)) for k in range(n)])
                for method in range(7):
                    if method < 4:
                        sample = block[method]
                    else:
                        sample = [a-b for a, b in zip(block[method-3], block[0])]
                    scores[direction, method, law, level] = sample
                for model in (2, 3):
                    scores[direction, model+5, law, level] = block[model+2]
    return scores


def linf(x, y):
    return max(abs(a-b) for a, b in zip(x, y))


def lc3(a):
    cfg = json.loads(a.get("configs/research/route-b/tdcii-p66-lc3.json"))
    doc = a.read("lc3/verification")
    plan = a.read("lc3/confirmation-plan")
    simulator = a.read("lc3/simulator")
    check(simulator["total_catalogue_count"] == 218547, "LC3 catalogue")
    check(cfg["positions"] == [0, 1, 197, 198, 394], "LC3 projection")
    check(cfg["model_names"] == ["G_star", "A_matched", "B_linear_2605683", "B_linear_2605681"],
          "LC3 model order")
    check(cfg["h"] == 1/128 and cfg["finite_difference_levels"] == [1, 0.5], "LC3 steps")
    check(cfg["max_step_error"] == cfg["max_ode_error"] == 0.05, "LC3 numerical budget")
    check(cfg["equivalence_abs"] == 0.5 and cfg["preferred_halfwidth"] == 0.25
          and cfg["planning_power"] == 0.8 and cfg["alpha_family"] == 0.05, "LC3 gates")
    check(doc["family_size"] == len(doc["rows"]) == 168, "LC3 family")
    check(plan["counts"] == doc["confirmation_counts"] == [1024]*4, "confirmation counts")
    check(doc["pilot_counts"] == [32]*4, "pilot counts")
    arrays = {}
    for cohort in ("pilot", "confirmation"):
        raw = a.get(BASE + f"lc3/{cohort}.npz")
        meta = a.read(f"lc3/{cohort}-cohort")
        check(meta["archive_sha256"] == sha256(raw).hexdigest() == doc["evidence_sha256"][cohort+".npz"],
              cohort)
        check(meta["counts"] == doc[cohort+"_counts"] and meta["namespace"] == cfg[cohort+"_namespace"],
              cohort)
        with zipfile.ZipFile(BytesIO(raw)) as z:
            arrays[cohort] = [read_scores(z, ci, n, cfg["h"]) for ci, n in enumerate(meta["counts"])]
    check(cfg["pilot_namespace"] != cfg["confirmation_namespace"], "split")
    centers = [row[0] for row in cfg["centers"]]
    counts = {name: Counter() for name in cfg["statistics"]}
    seen, table, raw_b = set(), [], Counter()
    max_fd = max_ode = 0.0
    for r in doc["rows"]:
        ci = centers.index(r["condition"])
        di = cfg["direction_names"].index(r["direction"])
        mi = cfg["statistics"].index(r["method"])
        law = ["G", "P"].index(r["law"])
        key = (ci, di, mi, law)
        check(key not in seen, key)
        seen.add(key)
        pilot, confirm = arrays["pilot"][ci], arrays["confirmation"][ci]
        sample = confirm[di, mi, law, 1]
        n = len(sample)
        check(n == r["n"], key)
        mean = fsum(sample)/n
        sd = sqrt(fsum((v - mean)**2 for v in sample)/(n-1))
        initial = fsum(pilot[di, mi, law, 1])/doc["pilot_counts"][ci]
        close(initial, r["pilot_mean"])
        close(mean, r["mean"])
        close(sd, r["sd"])
        fd, ode = r["max_h_vs_half"], r["max_strict_vs_tighter"]
        for s in (pilot, confirm):
            check(linf(s[di, mi, law, 1], s[di, mi, law, 0]) <= fd + 1e-10, key)
            if mi in (2, 3, 5, 6):
                m = mi if mi < 4 else mi-3
                for level in (0, 1):
                    check(linf(s[di, m, law, level], s[di, m+5, law, level]) <= ode + 1e-10, key)
        check(0 <= fd <= cfg["max_step_error"] and 0 <= ode <= cfg["max_ode_error"], key)
        max_fd, max_ode = max(max_fd, fd), max(max_ode, ode)
        width = r["critical"] * sd / sqrt(n) + fd + ode
        lo, hi = mean-width, mean+width
        low, high = r["simultaneous_ci_with_numerical_buffer"]
        close(lo, low)
        close(hi, high)
        check((width <= 0.25) == r["precision_ok"], key)
        if lo > 0.5 or hi < -0.5:
            status = "failed_material_shift"
        elif lo >= -0.5 and hi <= 0.5 and width <= 0.25 and r["two_sided_power_at_minimum_effect"] >= 0.8:
            status = "passed_equivalent"
        else:
            status = "insufficient_evidence"
        check(status == r["status"], key)
        counts[r["method"]][status] += 1
        if mi in (2, 3):
            raw_b[status] += 1
            if status == "failed_material_shift":
                check(initial*mean > 0, key)
        if (ci == 0 and mi < 4) or (ci == 2 and di == 1 and mi == 2 and law == 0):
            table.append(dict(condition=r["condition"], direction=r["direction"], law=r["law"],
                              method=r["method"], mean=mean, buffered_ci=[lo, hi], status=status))
    check(counts == doc["status_counts"], "LC3 status counts")
    check(raw_b == {"failed_material_shift": 46, "insufficient_evidence": 2}, "LC3 raw B")
    close(max_fd, doc["max_step_difference"])
    close(max_ode, doc["max_solver_difference"])
    return dict(raw_B_counts=raw_b, by_method=counts, family_size=len(seen), scores_nat_per_u=table,
                max_step_difference=max_fd, max_solver_difference=max_ode,
                catalogue_size=simulator["total_catalogue_count"],
                sources_touching_bins=simulator["sources_touching_selected_bins"],
                pilot_pairs=sum(doc["pilot_counts"]), confirmation_pairs=sum(plan["counts"]),
                uncapped_per_center=[c["requested_n"] for c in plan["conditions"]],
                confirmation_per_center=plan["counts"], positions=cfg["positions"])


def check_plots(curves, rows):
    """Compare the rounded TikZ coordinates with the archived grid and confidence intervals."""
    tex = Path(__file__).with_name("route-ab-implementation-plan-v1.8.tex").read_text(encoding="utf-8")
    plots = re.findall(r"plot coordinates \{(.*?)\}", tex)
    check(len(plots) == len(curves) == 3, "slice plots")
    for expected, plot in zip(curves, plots):
        points = re.findall(r"\(([-.\d]+),([-.\d]+)\)", plot)
        check(len(points) == len(expected), "slice count")
        for (x, y), (px, py) in zip(expected, points):
            check(abs(x-float(px)) <= 5.01e-6 and abs(y-float(py)) <= 5.01e-6, "slice coordinates")
    n = 0
    for i, direction in enumerate(("galactic_A2_alpha2", "acc_ast", "sound_wave")):
        for j, law in enumerate("GP"):
            for k, (method, color) in enumerate(zip(
                    ("A_matched", "B_linear_2605683", "B_linear_2605681"), ("deep", "rust", "aqua"))):
                row, = [r for r in rows if r["condition"] == "truth" and r["direction"] == direction
                        and r["law"] == law and r["method"] == method]
                y = 5.88 - 2*i - j - 0.28*k
                lo, hi = row["buffered_ci"]
                point = row["mean"]
                line = rf"\draw[{color},line width=.85pt] ({lo:.5f},{y:.2f})--({hi:.5f},{y:.2f});"
                dot = rf"\fill[{color}] ({point:.5f},{y:.2f}) circle (1.7pt);"
                check(line in tex and dot in tex, (method, direction, law, "score figure"))
                n += 1
    return dict(grid_curves=len(curves), points_per_curve=len(curves[0]), intervals_with_means=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Git checkout (default: repository containing docs/)")
    parser.add_argument("--output", type=Path, help="Write JSON to a separate file instead of stdout")
    args = parser.parse_args()
    archive = Archive(args.root or Path(__file__).resolve().parents[3])
    data = archive.read("lc1-lc4/lc4")
    reference = lc2(archive, data["truth"])
    curves, edge = truth_slice(archive, data["truth"], reference)
    scores = lc3(archive)
    result = {
        "source_revision": REVISION,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Arithmetic replay only. No inference or simulation. LC3 uses archived critical values, "
                 "noncentral-t powers and analytic-inclusive error buffers. Local exploratory ablations excluded.",
        "observation_id_LC1_LC2_LC4_grid": data["observation_id"],
        "parameter_order": data["parameter_order"],
        "injection": data["truth"],
        "LC1": lc1(archive),
        "LC2": reference,
        "LC3": scores,
        "LC4_P": lc4(data),
        "P_grid": edge,
        "checked_tex_figures": check_plots(curves, scores["scores_nat_per_u"]),
        "inputs": archive.inputs,
    }
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(payload+"\n", encoding="utf-8")
        print("Recomputed pinned statistics:", args.output)
    else:
        print(payload)


if __name__ == "__main__":
    main()
