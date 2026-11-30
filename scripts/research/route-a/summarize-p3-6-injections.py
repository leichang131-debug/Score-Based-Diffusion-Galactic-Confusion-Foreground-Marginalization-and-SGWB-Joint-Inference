#!/usr/bin/env python3
"""Verify independent injection evidence and summarize coverage by cohort."""

import argparse
from collections import defaultdict
import csv
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from pilot_inputs import digest, read_json, require


RUN = importlib.import_module("run-p3-6-injections")
FIT = RUN.FIT
ARCHIVES = importlib.import_module("verify-p3-5-archives")
PROBABILITIES = np.array([0.025, 0.16, 0.5, 0.84, 0.975])


def quantiles(x, w):
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    keep = w > 0
    x, w = x[keep], w[keep]
    return np.interp(PROBABILITIES, (np.cumsum(w)-w/2)/w.sum(), x)


def verify_draw(folder, manifest, config, group, index, check, hashes):
    archive = folder / "coefficients.npz"
    require(digest(archive) == manifest["coefficient_archive_sha256"], "Observation archive changed")
    with np.load(archive, allow_pickle=False) as data:
        shared = sum(data[name] for name in RUN.COMPONENTS[:4])
        for key, fg in (("P", "population_phase"), ("G_matched", "matched_gaussian_latent")):
            np.testing.assert_array_equal(data[key], shared + data[fg])
        csd_hashes = {key: RUN.array_hash(RUN.left_csd(data[key])) for key in ("P", "G_matched")}
        for key in (*RUN.COMPONENTS, "P", "G_matched"):
            sha = RUN.array_hash(data[key])
            require(sha == manifest["coefficient_hashes"][key] and sha not in hashes[key],
                    f"Repeated or modified draw: {key}")
            hashes[key].add(sha)
        for stream, key in enumerate(RUN.COMPONENTS, 1):
            np.testing.assert_array_equal(manifest["streams"][key], [config["root_seed"], group, index, stream])
    path = folder / "injection.json"
    require(digest(path) == manifest["truth_sha256"], "Injection changed")
    true_values = read_json(path)
    names = check["parameter_order"]
    truth = np.asarray([true_values[p] for p in names])
    bounds = np.asarray(check["prior_bounds_code"])
    expected = (np.asarray(check["injection_code"]) if group == 0 else
                RUN.rng_for(config["root_seed"], group, index, 0).uniform(*bounds.T))
    expected_seed = None if group == 0 else [config["root_seed"], group, index, 0]
    require(expected_seed == manifest["truth_stream"], "Unexpected truth stream")
    np.testing.assert_array_equal(truth, expected)
    return names, truth, csd_hashes


def collect(injections, config):
    check = read_json(FIT.ROUTE / "p3.1-experiment-matrix/verification.json")
    hashes = defaultdict(set)
    entries, audits, run_index, parameter_rows, fits = [], [], [], [], {}
    gate = read_json(FIT.CONFIG)["repeat_seed_gate"]
    for tag, group, index in RUN.runs_for(config):
        folder = injections / tag
        manifest = read_json(folder / "manifest.json")
        require(manifest["id"] == tag and manifest["group"] == group and manifest["index"] == index,
                "Unexpected observation identity")
        names, truth, csd_hashes = verify_draw(folder, manifest, config, group, index, check, hashes)
        entries.append(manifest)
        cohort = manifest["cohort"]
        expected_methods = RUN.METHODS if index % config["control_stride"] == 0 else RUN.METHODS[:2]
        require(tuple(manifest["fits"]) == expected_methods, "Registered fit missing")
        for method, trials in manifest["fits"].items():
            double = tag in config["repeat_stability_injection_ids"]
            require(len(trials) == 1 + double, "Unexpected number of seed runs")
            rows = []
            for trial, state in enumerate(trials):
                entry = {"injection": tag, "cohort": cohort, "method": method, "trial": trial, **state}
                if state["status"] == "fit_completed":
                    path = folder / state["label"]
                    require(digest(path / "summary.json") == state["summary_sha256"], "Fit summary changed")
                    summary = read_json(path / "summary.json")
                    method_idx = RUN.METHODS.index(method)
                    seed = int(RUN.rng_for(config["root_seed"], group, index, 10 + method_idx*2 + trial)
                               .integers(0, 2**32, dtype=np.uint32))
                    observation = "G_matched" if method == RUN.METHODS[2] else "P"
                    require(summary["seed"] == seed and summary["observation_csd_sha256_complex128_le"] ==
                            csd_hashes[observation], "Sampler seed or observation mismatch")
                    archive = path / "samples.npz"
                    ARCHIVES.check_sample_archive(archive, summary)
                    entry.update({key: summary[key] for key in
                                  ("seed", "weighted_posterior_ess", "pre_live_delta_logz", "sampler_likelihood_calls",
                                   "fit_wall_seconds", "log_evidence_error", "observation_csd_sha256_complex128_le", "artifacts")})
                    rows.append(summary)
                run_index.append(entry)
            primary = trials[0]["status"] == "fit_completed"
            usable = primary and rows[0]["weighted_posterior_ess"] >= config["minimum_weighted_ess"]
            repeat_pass = None
            if double:
                audit = FIT.compare_seeds(*rows, gate) if len(rows) == 2 else {"pass": False}
                audits.append({"injection": tag, "method": method, **audit})
                repeat_pass = audit["pass"]
            fits[tag, method] = {"injection": tag, "cohort": cohort, "method": method, "returned": primary,
                                 "usable": usable, "repeat_pass": repeat_pass}
            if not primary:
                continue
            with np.load(folder / trials[0]["label"] / "samples.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["parameter_names"], names)
                for j, name in enumerate(names):
                    x, w = data["samples"][:, j], data["weights"]
                    q025, q16, median, q84, q975 = quantiles(x, w)
                    parameter_rows.append({
                        "injection": tag, "cohort": cohort, "method": method, "parameter": name,
                        "primary_ess_pass": usable, "repeat_audit_pass": repeat_pass,
                        "truth": truth[j], "q025": q025, "q16": q16, "median": median, "q84": q84, "q975": q975,
                        "bias": median - truth[j], "width68": q84-q16, "width95": q975-q025,
                        "covered68": bool(q16 <= truth[j] <= q84), "covered95": bool(q025 <= truth[j] <= q975),
                        "weighted_cdf_at_truth": float(w[x <= truth[j]].sum()/w.sum()),
                    })
    return entries, audits, run_index, parameter_rows, list(fits.values())


def proportion(success, n, level):
    if n == 0:
        return {"count": 0, "n": 0, "fraction": None, "exact_interval": None}
    interval = binomtest(success, n).proportion_ci(level, method="exact")
    return {"count": success, "n": n, "fraction": success/n, "exact_interval": [interval.low, interval.high]}


def summarize(rows, fits, config):
    level = config["binomial_interval_level"]
    result = []
    for cohort in ("fixed_truth", "prior_predictive"):
        for method in RUN.METHODS:
            design = [r for r in fits if r["cohort"] == cohort and r["method"] == method]
            subset = [r for r in rows if r["cohort"] == cohort and r["method"] == method]
            covered = {}
            for parameter in dict.fromkeys(r["parameter"] for r in subset):
                same = [r for r in subset if r["parameter"] == parameter and r["primary_ess_pass"]]
                clean = [r for r in same if r["repeat_audit_pass"] is not False]
                covered[parameter] = {}
                for label, data in (("minimum_ess", same), ("exclude_flagged_seed_checks", clean)):
                    outcomes = {f"central{p}": proportion(sum(r[f"covered{p}"] for r in data), len(data), level)
                                for p in (68,95)}
                    outcomes.update({key: float(np.mean([r[key] for r in data])) if data else None
                                     for key in ("bias", "width68", "width95")})
                    covered[parameter][label] = outcomes
            result.append({"cohort": cohort, "method": method, "scheduled": len(design),
                           "returned": sum(r["returned"] for r in design),
                           "minimum_ess_pass": sum(r["usable"] for r in design),
                           "primary_failed": sum(not r["returned"] for r in design),
                           "low_ess": sum(r["returned"] and not r["usable"] for r in design),
                           "flagged_repeat_audits": sum(r["repeat_pass"] is False for r in design),
                           "parameters": covered})
    return result


def paired_comparisons(rows):
    paired = defaultdict(dict)
    for row in rows:
        if row["primary_ess_pass"] and row["method"] in RUN.METHODS[:2]:
            key = row["cohort"], row["parameter"], row["injection"]
            paired[key][row["method"]] = row
    groups = defaultdict(list)
    for (cohort, parameter, _), pair in paired.items():
        if set(pair) == set(RUN.METHODS[:2]):
            groups[cohort, parameter].append((pair["P_original"], pair["P_matched"]))
    return [
        {"cohort": cohort, "parameter": parameter, "n_paired": len(pairs),
         "mean_change_matched_minus_original_absolute_error": float(np.mean([
             abs(matched["bias"]) - abs(original["bias"]) for original, matched in pairs
         ])),
         "central68_covered_original": sum(a["covered68"] for a, b in pairs),
         "central68_covered_matched": sum(b["covered68"] for a, b in pairs),
         "central95_covered_original": sum(a["covered95"] for a, b in pairs),
         "central95_covered_matched": sum(b["covered95"] for a, b in pairs)}
        for (cohort, parameter), pairs in groups.items()
    ]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--injections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(RUN.CONFIG)
    entries, audits, run_index, rows, outcomes = collect(args.injections, config)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "posterior-diagnostics.csv"
    require(rows, "No posterior fit to summarize")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    index_path = out / "run-index.json"
    write_json(index_path, {"observations": entries, "sampling": run_index, "primary_fit_status": outcomes})
    report = {"status": "independent_injection_pilot_measured", "config_sha256": digest(RUN.CONFIG),
              "injection_runner_sha256": digest(Path(RUN.__file__)), "summary_runner_sha256": digest(Path(__file__)),
              "p3_5_closure_sha256": digest(FIT.ROUTE / "p3.5-e3-stratified/verification.json"),
              "unique_complete_pairs": len(entries), "scheduled_primary_fits": len(outcomes),
              "completed_sampling_runs": sum(r["status"] == "fit_completed" for r in run_index),
              "scheduled_sampling_runs": len(run_index), "seed_audits": audits,
              "coverage": summarize(rows, outcomes, config), "paired_population_comparisons": paired_comparisons(rows),
              "artifacts_sha256": {path.name: digest(path) for path in (csv_path, index_path)}}
    write_json(out / "verification.json", report)
    print(f"Verified and summarized {len(entries)} independent paired observations; {len(run_index)} fit attempts")


if __name__ == "__main__":
    main()
