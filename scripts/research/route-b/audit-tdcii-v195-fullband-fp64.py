#!/usr/bin/env python3
"""Verify the timed two-day FP64 panel using the published 06.2 formulas."""
import argparse
import csv
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np

BAND = "f395-0"
OLD = Path("scripts/research/route-b/verify-tdcii-v193-step062.py")
LEGACY = Path("configs/research/route-b/tdcii-p66-lc54.json")
A800 = Path("results/research/route-b/v193-step0608/a800/physical/D4740-frozen-window/physical-calls.csv")


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def maxabs(array):
    return float(np.max(np.abs(array)))


def load_node(rows, ids, method):
    quad = np.asarray([rows[str(i)][method]["quad"] for i in ids])
    logdet = np.asarray([rows[str(i)][method]["logdet"] for i in ids])
    data = np.asarray([rows[str(i)][method]["raw_xyz_logpdf"] for i in ids])
    require(data.shape == quad.shape == (len(ids), 66) and logdet.shape == (len(ids),),
            "Wrong density denominator")
    ref = 1580*np.log(6.) - 2370*np.log(2*np.pi) - .5*(quad + logdet[:, None])
    require(np.isfinite(data).all() and maxabs(ref-data) <= 1e-9, "XYZ density closure failed")
    return data, quad, logdet


def baseline():
    with A800.open(newline="") as stream:
        a = list(csv.DictReader(stream))
    result = {}
    for stratum in ("center", "tail", "stress"):
        rows = [r for r in a if r["stratum"] == stratum and r["phase"] == "unique_full_evaluation"]
        require(len({row["theta_sha256"] for row in rows}) == len(rows) == 100, "A800 denominator changed")
        keys = ("seconds", "covariance_seconds", "factor_seconds", "density_action_seconds")
        result[stratum] = {"count": 100, **{key: median(float(r[key]) for r in rows) for key in keys}}
    return {"csv_sha256": sha(A800), "by_stratum": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.protocol)
    require(all(sha(p) == h for p, h in plan["sha256"].items()), "Reference changed")
    receipt = read(args.run/"run.json")
    rows = read(args.run/"nodes.json")
    require(receipt["protocol_sha256"] == sha(args.protocol)
            and receipt["nodes_sha256"] == sha(args.run/"nodes.json")
            and receipt["timings_sha256"] == sha(args.run/"timings.csv"), "Frozen evidence changed")
    require(receipt["local_cpu_only"] and not receipt["held_streams_opened"]
            and not receipt["new_observations"] and not receipt["chain_started"], "Unexpected execution scope")
    c = read(plan["reference_protocol"])
    limits = c["acceptance"]
    pairs = np.asarray(c["panel"]["pairs"])
    close = np.asarray(c["panel"]["pair_is_near"], dtype=bool)
    near = np.asarray(c["panel"]["near"])
    steps = np.asarray(c["panel"]["steps"])
    n = plan["registered_windows"][BAND]["nodes"]
    require(limits == plan["limits"] and np.array_equal(pairs, list(combinations(range(26), 2)))
            and close.sum() == 171 and set(rows) == {str(i) for i in range(n)}, "Panel changed")
    with (args.run/"timings.csv").open(newline="") as stream:
        times = list(csv.DictReader(stream))
    methods = {method: list(range(n)) for method in plan["candidate_methods"]}
    methods["exact_hann_tree"] = plan["tree_control_nodes"]
    expected = {(i, method) for method, ids in methods.items() for i in ids}
    require(len(times) == receipt["timing_rows"] == len(expected) == 66 and
            {(int(r["node"]), r["method"]) for r in times} == expected, "Bad timing denominator")
    with np.load(plan["solver_witness"], allow_pickle=False) as saved:
        published = saved[BAND+"__dense__logpdf"]
        rel = saved[BAND+"__dense__relative_cholesky"]
        pub_lu = saved[BAND+"__dense__relative_lu"]
        matched = saved[BAND+"__matched__logpdf"]
    with np.load(c["inputs"]["stable_lc54"]["archive"], allow_pickle=False) as prior:
        historic = prior["full_stable_reference"]
    old = runpy.run_path(str(OLD))
    legacy = read(LEGACY)["thresholds"]
    dense, _, _ = load_node(rows, range(n), "original_dense")
    lu, lu_quad, lu_det = load_node(rows, range(n), "same_matrix_pivoted_lu")
    def contrast(data):
        return data[:26] - data[0]

    summary = {}
    for method, ids in methods.items():
        data, quad, det = load_node(rows, ids, method)
        timings = [r for r in times if r["method"] == method]
        metrics = ("assembly_seconds", "chart_seconds", "factor_seconds", "action_seconds", "component_seconds")
        require(all(np.isfinite(float(r[k])) and float(r[k]) >= 0 for r in timings for k in metrics),
                "Invalid timing")
        added = [float(r["assembly_seconds"])+float(r["component_seconds"]) for r in timings]
        algebra = max(v for i in ids for v in rows[str(i)][method]["native_algebra"].values())
        item = dict(timed_nodes=len(ids), native_algebra_max=algebra,
                    native_algebra_within_original_limit=algebra <= limits["algebra_relative_max"],
                    same_matrix_lu_quad_max=maxabs(quad-lu_quad[ids]),
                    same_matrix_lu_logdet_max=maxabs(det-lu_det[ids]),
                    same_matrix_lu_abs_max_nat=maxabs(data-lu[ids]),
                    historical_D_abs_max_nat=maxabs(data-published[ids]),
                    component_medians_seconds={key: median(float(r[key]) for r in timings) for key in metrics},
                    assembly_plus_component_median_seconds=median(added),
                    assembly_plus_component_p95_seconds=float(np.quantile(added, .95)))
        if len(ids) == n:
            item["panels"] = {}
            for label in ("historical_G64", "current_GP2"):
                selection = old["GROUPS"][label]
                first = old["comparison"](data[:, selection], dense[:, selection],
                            contrast(dense)[:, selection], contrast(lu)[:, selection],
                            matched[:, selection], None,
                            near, steps, pairs, close, limits, legacy)
                second = old["comparison"](data[:, selection], published[:, selection],
                            rel[:, selection], pub_lu[:, selection], matched[:, selection],
                            historic if label == "historical_G64" else None,
                            near, steps, pairs, close, limits, legacy)
                item["panels"][label] = {
                    "same_rebuilt_matrix": first, "original_reference_with_uncertainty": second}
        summary[method] = item
    output = {"schema": "tdcii-v195-fp64-engineering-audit-v1", "protocol_sha256": sha(args.protocol),
              "run_sha256": sha(args.run/"run.json"), "paired_checks_per_dense_path": 21450,
              "timings_and_likelihoods": summary, "historical_A800_full_calls": baseline(),
              "new_A800_or_GPU_benchmark": False, "production_or_model_admitted": False}
    with args.out.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
