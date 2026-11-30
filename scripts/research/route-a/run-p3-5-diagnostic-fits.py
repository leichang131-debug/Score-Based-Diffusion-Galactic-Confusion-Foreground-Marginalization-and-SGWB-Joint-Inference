#!/usr/bin/env python3
"""Run the registered Route A ten-parameter diagnostic fits and seed checks."""

import argparse
import csv
from datetime import datetime
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import bilby
from bilby.core.sampler.dynesty import Dynesty
import jax
import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian


ROUTE = ROOT / "results/research/route-a"
SHARED = ROOT / "configs/research/shared"
CONFIG = SHARED.parent / "route-a/p3.5-diagnostic-fits.json"
MATRIX = CONFIG.with_name("p3.1-experiment-matrix.json")
SMOKE = importlib.import_module("run-p3-2-smoke")


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def preflight(config, matrix):
    checked = subprocess.check_output([sys.executable, str(Path(__file__).with_name("verify-p3-1-matrix.py"))])
    require(json.loads(checked) == read_json(ROUTE / "p3.1-experiment-matrix/verification.json"),
            "P3.1 matrix verification changed")
    for path, sha in config["sha256"].items():
        require(digest(ROOT / path) == sha, f"Changed diagnostic dependency: {path}")
    require(read_json(ROUTE / "p3.2-sampling-smoke/verification.json")["status"]
            == "pass_p3_2_short_sampling_and_restart", "P3.2 is not accepted")

    p33 = ROUTE / "p3.3-matched-control"
    r33 = read_json(p33 / "verification.json")
    r34 = read_json(ROUTE / "p3.4-matched-likelihood/verification.json")
    require(r33["status"] == "pass_p3_3_matched_control" and r34["status"] == "pass_p3_4_matched_likelihood",
            "Expected accepted matched observation and likelihood")
    require(r33["matrix_sha256"] == r34["p3_1_matrix_sha256"] == digest(MATRIX), "Matrix hash mismatch")
    implementation = ROOT / "src/sgwb_diffusion/likelihoods/matched_gaussian.py"
    require(digest(implementation) == r34["implementation_sha256"], "A-matched implementation changed")
    for name in ("matched-observation.npz", "band-covariance.npz"):
        require(digest(p33 / name) == r33["artifacts"][name]["sha256"] == r34["p3_3_artifact_sha256_verified"][name],
                f"Changed P3.3 archive: {name}")
    matched = read_npz(p33 / "matched-observation.npz")
    cache = read_npz(p33 / "band-covariance.npz")
    inputs = {key: ROOT / entry["path"] for key, entry in matrix["inputs"].items()}
    handoff = read_npz(inputs["handoff_archive"])
    for key in ("days_one_based", "frequency_hz"):
        np.testing.assert_array_equal(matched[key], handoff[key])
        np.testing.assert_array_equal(cache[key], handoff[key])
    np.testing.assert_array_equal(matched["original_retained_bin_indices"], handoff["original_retained_bin_indices"])

    cal = read_json(SHARED / "foreground-reweighting.json")
    band_table = read_json(ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")["calibrated_bands"]
    bands, edges = cache["populated_band_index"], cache["band_edges_hz"]
    factor, h0 = float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    np.testing.assert_equal(h0, cal["target_hubble_s_inv"])
    np.testing.assert_array_equal(edges, cal["calibration_band_edges_hz"])
    opts = {"band_csd_fft": cache["unweighted_left_csd_by_band"],
            "band_intervals_hz": np.column_stack((edges[bands], edges[bands + 1])),
            "catalogue_power": np.asarray([x["source_power"] for x in band_table])[bands],
            "reference_frequency": cal["target_reference_frequency_hz"],
            "quadrature_order": cal["target_quadrature_order"]}
    truth_original = read_json(inputs["handoff_verification"])["points"]
    truth_matched = r34["comparison_points"]["figure_8_injection"]["loglike"]
    likelihoods = {}
    for fit in matrix["experiments"]:
        case, data, model = fit["id"], fit["observation"], fit["likelihood"]
        contract = matrix["observations"][data]
        csd = (matched if data == "G_matched" else handoff)[contract["archive_key"]]
        packed = {"frequency": handoff["frequency_hz"], "data/obs_csd_star": csd,
                  **{f"tables/{name}": handoff[name] for name in ("response", "acc_transfer", "oms_transfer")}}
        if model == "A-original":
            evaluator = make_gaussian_loglike(packed, factor, h0)
            expected = (r33["likelihood_check"]["injection_loglike"] if data == "G_matched"
                        else truth_original[data]["paper_injection"]["shared_loglike"])
        else:
            evaluator = make_matched_gaussian(packed, factor, h0, **opts).loglike
            expected = truth_matched[case]["jax"]
        likelihoods[case] = (fit, contract["id"], evaluator, float(expected), csd)
    require(list(likelihoods) == config["primary_cases"], "Registered matrix changed")
    require(jax.default_backend() == "cpu" and jax.config.jax_enable_x64, "Expected JAX CPU float64")
    return handoff, likelihoods


def weighted_quantiles(values, weights):
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    positive = weights > 0
    values, weights = values[positive], weights[positive]
    centers = (np.cumsum(weights) - weights / 2) / weights.sum()
    return np.interp([0.16, 0.5, 0.84], centers, values)


def run_fit(out, label, seed, handoff, inputs, config):
    started = perf_counter()
    fit, obs_id, evaluator, expected, csd = inputs
    names = handoff["parameter_names"].tolist()
    injection, bounds = handoff["injection_code"], handoff["prior_bounds_code"]
    start = perf_counter()
    actual = float(evaluator(injection))
    warmup = perf_counter() - start
    np.testing.assert_allclose(actual, expected, atol=config["absolute_loglike_tolerance"], rtol=0)

    job = out / label
    job.mkdir()
    priors = bilby.prior.PriorDict({key: bilby.prior.Uniform(*edge, name=key)
                                   for key, edge in zip(names, bounds, strict=True)})
    bilby.core.utils.random.seed(seed)
    np.random.seed(seed)
    likelihood = SMOKE.PackedLikelihood(evaluator, names, injection)
    sampler_settings = config["sampler"]
    sampler = Dynesty(likelihood, priors, outdir=str(job), label=label, rstate=np.random.default_rng(seed),
                      resume=False, check_point_plot=False, print_progress=False, **sampler_settings)
    bilby.run_sampler(likelihood=likelihood, priors=priors, sampler=sampler, outdir=str(job), label=label)
    stats, arrays = SMOKE.products(job, label, names, bounds, sampler_settings["dlogz"])
    stats["termination"] = "diagnostic dlogz threshold reached"
    raw = SMOKE.state(job, f"{label}_dynesty.pickle")
    archive = job / "samples.npz"
    np.savez_compressed(archive, parameter_names=np.array(names), **arrays, log_weights=raw.logwt,
                        calls_per_sample=raw.ncall, log_prior_volume=raw.logvol, n_live=sampler_settings["nlive"])
    with np.load(archive, allow_pickle=False) as check:
        for name, value in arrays.items():
            np.testing.assert_array_equal(check[name], value)
    quantiles = {name: weighted_quantiles(values, arrays["weights"]).tolist()
                 for name, values in zip(names, arrays["samples"].T, strict=True)}
    files = [archive, *(job / f"{label}_{suffix}" for suffix in ("dynesty.pickle", "resume.pickle", "result.json"))]
    import hashlib
    row = {"fit": fit["id"], "observation_id": obs_id, "likelihood": fit["likelihood"], "seed": seed,
           "observation_csd_sha256_complex128_le": hashlib.sha256(csd.astype("<c16").tobytes()).hexdigest(),
           "injection_loglike": actual, "first_synchronized_call_seconds": warmup,
           **stats, "fit_wall_seconds": perf_counter() - started, "quantiles_q16_q50_q84": quantiles,
           "artifacts": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in files}}
    (job / "summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(f"Done {label}: calls={stats['sampler_likelihood_calls']}, ESS={stats['weighted_posterior_ess']:.1f}, "
          f"wall={row['fit_wall_seconds']:.1f}s", flush=True)
    return row


def compare_seeds(primary, repeat, gate):
    comparisons = {}
    for name, left in primary["quantiles_q16_q50_q84"].items():
        right = repeat["quantiles_q16_q50_q84"][name]
        width = ((left[2] - left[0]) + (right[2] - right[0])) / 2
        require(width > 0, f"Degenerate diagnostic interval for {name}")
        delta = np.abs(np.asarray(left) - right) / width
        comparisons[name] = {"median_shift_over_mean_68_width": float(delta[1]),
                             "max_endpoint_shift_over_mean_68_width": float(max(delta[0], delta[2]))}
    max_median = max(r["median_shift_over_mean_68_width"] for r in comparisons.values())
    max_endpoint = max(r["max_endpoint_shift_over_mean_68_width"] for r in comparisons.values())
    passed = (min(primary["weighted_posterior_ess"], repeat["weighted_posterior_ess"]) >= gate["minimum_weighted_ess"]
              and max_median <= gate["maximum_median_shift_over_mean_68_width"]
              and max_endpoint <= gate["maximum_68_endpoint_shift_over_mean_68_width"])
    return {"pass": passed, "maximum_median_shift": max_median, "maximum_endpoint_shift": max_endpoint,
            "absolute_log_evidence_difference_same_target": abs(primary["log_evidence"] - repeat["log_evidence"]),
            "parameters": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    config, matrix = read_json(CONFIG), read_json(MATRIX)
    handoff, likelihoods = preflight(config, matrix)
    print("P3.5 preflight passed for E1–E5", flush=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for group in ("primary", "repeat"):
        seed = matrix["sampling"]["diagnostic_seed" if group == "primary" else "repeat_seed"]
        for case in config[f"{group}_cases"]:
            label = f"{case}-{seed}"
            print(f"Running {label} at {datetime.now().isoformat(timespec='seconds')}", flush=True)
            rows[label] = run_fit(out, label, seed, handoff, likelihoods[case], config)

    first, second = (matrix["sampling"][key] for key in ("diagnostic_seed", "repeat_seed"))
    gate = config["repeat_seed_gate"]
    acceptance = {case: compare_seeds(rows[f"{case}-{first}"], rows[f"{case}-{second}"], gate)
                  for case in config["repeat_cases"]}
    min_ess_pass = all(r["weighted_posterior_ess"] >= gate["minimum_weighted_ess"] for r in rows.values())
    passed = min_ess_pass and all(r["pass"] for r in acceptance.values())
    with (out / "posterior-quantiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fit", "seed", "parameter", "q16", "q50", "q84"])
        for row in rows.values():
            for name, values in row["quantiles_q16_q50_q84"].items():
                writer.writerow([row["fit"], row["seed"], name, *values])
    report = {"status": "pass_p3_5_diagnostic_fits" if passed else "diagnostic_seed_gate_not_met",
              "reference_revision": config["reference_revision"], "config_sha256": digest(CONFIG),
              "runner_sha256": digest(Path(__file__)), "matrix_sha256": digest(MATRIX),
              "input_sha256_verified": config["sha256"], "sampler_settings": config["sampler"],
              "minimum_ess_gate_pass": min_ess_pass, "repeat_seed_gate": gate, "repeat_seed_comparisons": acceptance,
              "wall_seconds": perf_counter()-started,
              "environment": {"platform": platform.platform(), "python": platform.python_version(),
                              "versions": {name: importlib.metadata.version(name)
                                           for name in ("jax", "jaxlib", "bilby", "dynesty", "numpy", "dill")}},
              "runs": rows}
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: {out / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
