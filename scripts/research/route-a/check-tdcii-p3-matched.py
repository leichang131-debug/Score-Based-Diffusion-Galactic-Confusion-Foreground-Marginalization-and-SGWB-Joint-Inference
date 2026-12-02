#!/usr/bin/env python3
"""Verify TDC II E3/E4 covariance, normalized likelihood and runtime."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import numpy as np
from scipy.integrate import quad

from verify_tdcii_p2_pilot import ROOT, file_digest, read
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment
from sgwb_diffusion.likelihoods.tdcii_matched import load_tdcii_matched


CONFIG = ROOT / "configs/research/route-a/tdcii-p3-matched.json"
MATRIX = ROOT / "configs/research/route-a/tdcii-p3-experiment-matrix.json"
P2_DENSITIES = ROOT / "results/research/route-a/p2-tdcii-handoff/likelihood-smoke.json"


def reference_covariance(theta, case, cache):
    """Independent adaptive quadrature and explicit component assembly in raw FFT units."""
    a1, alpha1, a2, alpha2 = theta[2:6]
    h0, f0 = cache["hubble_si"].item(), cache["reference_frequency_hz"].item()
    conversion = 3 * h0**2 / (4 * np.pi**2)
    edges = cache["band_edges_hz"]

    def integrand(log_frequency):
        f = np.exp(log_frequency)
        x = f / f0
        return (10**a1 * x**alpha1 / (1 + 10**a2 * x**alpha2)) / f**2

    pieces = []
    for b, power, block in zip(cache["populated_band_indices"], cache["uncut_catalogue_power"],
                               cache["band_csd_fft"], strict=True):
        integral, _ = quad(integrand, np.log(edges[b]), np.log(edges[b + 1]), epsabs=0, epsrel=5e-13)
        pieces.append(conversion * integral / power * block)
    gal = sum(pieces)
    f = case["frequency"]
    x = f / 10**theta[9]
    omega = 10**theta[6] * (f / 0.001)**theta[7]
    omega += 10**theta[8] * x**3 * (7 / (4 + 3*x*x))**3.5
    shared = (conversion * omega / f**3)[:, None, None] * case["tables/response"]
    shared += (1e-15*theta[0])**2 * case["tables/acc_transfer"]
    shared += (1e-12*theta[1])**2 * case["tables/oms_transfer"]
    return gal + case["fft_psd_factor"] * shared, gal


def direct_log_likelihood(raw_covariance, fft):
    scale = np.max(np.abs(raw_covariance), axis=(-2, -1))
    chol = np.linalg.cholesky(raw_covariance / scale[..., None, None])
    normalized = fft.conj()[..., None] / np.sqrt(scale)[..., None, None]
    whitened = np.linalg.solve(chol, normalized)
    logdet = 3*np.log(scale) + 2*np.log(chol.diagonal(axis1=-2, axis2=-1).real).sum(axis=-1)
    return float(-np.square(np.abs(whitened)).sum() - logdet.sum() - fft.size*np.log(np.pi))


def verify_points(name, registered, model, points, cache, config):
    case = registered["case"]
    q = case["fft_psd_factor"]
    records = []
    for label, theta in points:
        raw = q * np.asarray(model.covariance(theta))
        direct, _ = reference_covariance(theta, case, cache)
        scale = np.max(np.abs(direct), axis=(-2, -1))
        error = float(np.max(np.max(np.abs(raw - direct), axis=(-2, -1)) / scale))
        eig_ratio = float(np.min(np.linalg.eigvalsh(raw / scale[..., None, None])[..., 0]))
        ll = float(model.loglike(theta))
        exact = direct_log_likelihood(direct, case["data/fft_xyz"])
        rtol = config["zero_oms_relative_tolerance"] if label == "zero_oms" else 0
        if (error > config["covariance_relative_tolerance"] or eig_ratio <= 0
                or not np.isclose(ll, exact, rtol=rtol, atol=config["log_likelihood_absolute_tolerance"])):
            raise ValueError(f"{name} {label}: covariance error={error}, eig={eig_ratio}, logL error={abs(ll-exact)}")
        records.append({"point": label, "theta": theta.tolist(), "covariance_max_block_relative_error": error,
                        "min_eigenvalue_over_block_scale": eig_ratio, "jax": ll, "numpy": exact,
                        "log_likelihood_absolute_error": abs(ll-exact)})
    return records


def run(args):
    config, report = read(CONFIG), read(args.build_report)
    if (report["status"] != "pass_tdcii_p3_band_cache"
            or file_digest(CONFIG) != report["config_sha256"]
            or file_digest(args.cache) != report["archive"]["sha256"]
            or file_digest(args.fixture) != report["fixture_sha256"]
            or file_digest(MATRIX) != report["pinned_inputs"]["matrix"]):
        raise ValueError("Cache does not match the accepted build manifest")
    with np.load(args.cache, allow_pickle=False) as data:
        cache = dict(data)
    p2_density = read(P2_DENSITIES)
    if p2_density["archive_sha256"] != report["fixture_sha256"]:
        raise ValueError("P2.8 density results identify another fixture")
    p2_values = {(r["point"], r["realization_id"], r["law"]): r["matched_covariance_numpy_at_truth"]
                 for r in p2_density["cases"]}
    registered = {}
    models = {}
    for selection in ("primary_interior_pair", "secondary_interior_pair"):
        for experiment in ("E3", "E4"):
            name = f"{selection}/{experiment}"
            registered[name], models[name] = load_tdcii_matched(MATRIX, args.fixture, args.cache, experiment, selection)
            original = load_experiment(MATRIX, args.fixture, {"E3": "E1", "E4": "E2"}[experiment], selection)
            np.testing.assert_array_equal(registered[name]["case"]["data/fft_xyz"], original["case"]["data/fft_xyz"])
            np.testing.assert_array_equal(registered[name]["prior_bounds_code"], original["prior_bounds_code"])
    with TemporaryDirectory(prefix="tdcii-cache-negative-") as work:
        broken = Path(work) / "wrong-fft-factor.npz"
        np.savez(broken, **{**cache, "fft_psd_factor": cache["fft_psd_factor"] * 2})
        try:
            load_tdcii_matched(MATRIX, args.fixture, broken, "E3")
        except ValueError as error:
            if "Cache is incompatible" not in str(error):
                raise
        else:
            raise ValueError("Incompatible FFT factor was accepted")
    primary = registered["primary_interior_pair/E3"]
    truth = primary["case"]["parameters_true"]
    bounds = primary["prior_bounds_code"]
    rng = np.random.default_rng(config["stress_seed"])
    varied = rng.uniform(bounds[:, 0], bounds[:, 1], (config["interior_stress_points"], len(bounds)))
    corners = np.tile(truth, (16, 1))
    corners[:, 2:6] = [bounds[np.arange(2, 6), ix] for ix in product((0, 1), repeat=4)]
    zero_oms = truth.copy()
    zero_oms[1] = 0
    points = [("truth", truth), ("zero_oms", zero_oms)]
    points.extend((f"galactic_corner_{i:02d}", x) for i, x in enumerate(corners))
    points.extend((f"interior_{i:02d}", x) for i, x in enumerate(varied))
    outside = truth.copy()
    outside[2] = np.nextafter(bounds[2, 0], -np.inf)

    details, timing, anchor_diffs = {}, {}, {}
    for name, model in models.items():
        start = perf_counter()
        first = float(model.loglike(truth))
        warm_seconds = perf_counter() - start
        entry = registered[name]
        obs = entry["observation"]
        anchor_key = obs["point"], obs["realization_id"], entry["experiment"]["law"]
        anchor_diffs[name] = abs(first - p2_values[anchor_key])
        if anchor_diffs[name] > config["log_likelihood_absolute_tolerance"]:
            raise ValueError("A-matched does not reproduce the P2.8 truth-only density")
        if not np.isfinite(first) or model.loglike(outside) != -np.inf:
            raise ValueError("Invalid first call or missing prior rejection")
        try:
            model.covariance(outside)
        except ValueError:
            pass
        else:
            raise ValueError("Out-of-domain covariance accepted")
        use_points = points if name.startswith("primary_") else points[:2]
        details[name] = verify_points(name, registered[name], model, use_points, cache, config)
        n = config["calls_per_timing_batch"]
        speeds = []
        for _ in range(config["timing_batches"]):
            start = perf_counter()
            values = [float(model.loglike(varied[k % len(varied)])) for k in range(n)]
            speeds.append(n / (perf_counter() - start))
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite timing likelihood")
        timing[name] = {"first_call_seconds": warm_seconds, "stable_calls_per_second": speeds,
                        "median_stable_calls_per_second": float(np.median(speeds))}

    # Vary each Galactic coordinate while holding the observed FFT and the six other parameters fixed.
    primary_name = "primary_interior_pair/E3"
    case, q = primary["case"], primary["case"]["fft_psd_factor"]
    cached_truth = q * np.asarray(models[primary_name].covariance(truth))
    _, gal_truth = reference_covariance(truth, case, cache)
    changes = {}
    for i in range(2, 6):
        candidate = truth.copy()
        candidate[i] += 0.2 * (bounds[i, 1] - bounds[i, 0])
        raw = q * np.asarray(models[primary_name].covariance(candidate))
        _, gal = reference_covariance(candidate, case, cache)
        scale = np.max(np.abs(gal - gal_truth))
        residual = float(np.max(np.abs((raw - cached_truth) - (gal - gal_truth))) / scale)
        if residual > config["covariance_relative_tolerance"]:
            raise ValueError("Unexpected Galactic parameter response")
        changes[str(case["parameter_names"][i])] = {"max_covariance_change_fft": float(scale), "relative_error": residual}
    day_gap = float(np.max(np.abs(gal_truth[0] - gal_truth[1])) / np.max(np.abs(gal_truth)))
    if day_gap <= config["covariance_relative_tolerance"]:
        raise ValueError("Expected distinct daily foreground covariance")
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise ValueError("Expected CPU float64")
    records = [r for group in details.values() for r in group]
    evidence = {
        "status": "pass_tdcii_parameter_dependent_a_matched",
        "fixture_sha256": report["fixture_sha256"], "cache_sha256": report["archive"]["sha256"],
        "cache_build_report_sha256": file_digest(args.build_report),
        "matrix_sha256": file_digest(MATRIX),
        "standalone_log_likelihood_reference": "adaptive SciPy quadrature and normalized proper-complex NumPy solve",
        "code_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in (
            Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/likelihoods/tdcii_matched.py",
            ROOT / "src/sgwb_diffusion/likelihoods/matched_gaussian.py")},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "jax": jax.__version__, "numpy": np.__version__, "backend": "cpu", "x64": True},
        "case_comparisons": len(records), "incompatible_fft_normalization_rejected": True,
        "p2_truth_density_sha256": file_digest(P2_DENSITIES),
        "p2_truth_density_absolute_errors": anchor_diffs,
        "same_fft_and_prior_as_e1_e2": True, "outside_prior_rejected_in_all_cases": True,
        "max_covariance_relative_error": max(r["covariance_max_block_relative_error"] for r in records),
        "minimum_scaled_covariance_eigenvalue": min(r["min_eigenvalue_over_block_scale"] for r in records),
        "max_regular_log_likelihood_absolute_error": max(r["log_likelihood_absolute_error"] for r in records
                                                         if r["point"] != "zero_oms"),
        "max_zero_oms_log_likelihood_absolute_error": max(r["log_likelihood_absolute_error"] for r in records
                                                          if r["point"] == "zero_oms"),
        "day_to_day_foreground_relative_difference": day_gap,
        "galactic_parameter_perturbations": changes, "timing": timing, "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"PASS: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "cache", "build-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
