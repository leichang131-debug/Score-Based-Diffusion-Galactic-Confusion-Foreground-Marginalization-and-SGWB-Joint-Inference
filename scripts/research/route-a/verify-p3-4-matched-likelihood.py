#!/usr/bin/env python3
"""Validate the P3.4 matched covariance and the E4/E5 likelihood inputs."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import jax
import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian
from sgwb_diffusion.physics.foreground import target_band_power


RESULTS = ROOT / "results/research"
ROUTE = RESULTS / "route-a"
CONFIG = ROOT / "configs/research/route-a/p3.4-matched-likelihood.json"
MATRIX = ROOT / "configs/research/route-a/p3.1-experiment-matrix.json"
MATRIX_EVIDENCE = ROUTE / "p3.1-experiment-matrix/verification.json"


def relative_peak(actual, expected):
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def reference_covariance(theta, source, packed, cal, factor, h0):
    f = packed["frequency"]
    ratios = target_band_power(source["band_edges_hz"], theta[2:6], h0,
                               cal["target_reference_frequency_hz"], cal["target_quadrature_order"])
    ratios /= cal["catalogue_power"]
    basis = source["basis_cosine_sine"]
    galactic_fft = 0.5 * np.einsum("sqdfi,s,sqdfj->dfij", basis.conj(),
                                  ratios[source["source_band_index"]], basis, optimize=True)
    log_ast, epsilon, log_sw, log_peak = theta[6:]
    x = f / 10**log_peak
    omega = 10**log_ast * (1000 * f)**epsilon + 10**log_sw * x**3 * (7 / (4 + 3*x*x))**3.5
    shared = ((3 * h0**2 * omega / (4 * np.pi**2 * f**3))[:, None, None] * packed["tables/response"]
              + (1e-15 * theta[0])**2 * packed["tables/acc_transfer"]
              + (1e-12 * theta[1])**2 * packed["tables/oms_transfer"])
    return shared + galactic_fft / factor, galactic_fft


def reference_loglike(cov, coeff, factor):
    """Evaluate the same density from complex vectors via independent LAPACK solves."""
    scale = np.max(np.abs(cov), axis=(-1, -2))
    matrix = cov / scale[..., None, None]
    eigenvalues = np.linalg.eigvalsh(matrix)
    require(np.all(eigenvalues > 0), "Nonpositive reference covariance")
    logdet = np.log(eigenvalues).sum(axis=-1) + 3 * np.log(scale)
    # Left-conjugated CSD is u u^H with u = conjugate of the stored vector.
    u = coeff.conj() / np.sqrt(factor * scale)[..., None]
    solved = np.linalg.solve(matrix, u[..., None])[..., 0]
    quadratic = np.sum(u.conj() * solved, axis=-1).real
    return float(-np.sum(3 * np.log(np.pi * factor) + logdet + quadratic))


def compare_models(cases, models, points, source, packed, cal, factor, h0, ensemble, config):
    cov_tol, ll_tol = config["covariance_relative_tolerance"], config["loglike_absolute_tolerance"]
    records = {}
    for label, theta in points.items():
        reference, gal_fft = reference_covariance(theta, source, packed["E4"], cal, factor, h0)
        array = np.asarray(models["E4"].covariance(theta))
        error = relative_peak(array, reference)
        require(error <= cov_tol, f"Direct covariance mismatch at {label}: {error}")
        if label in ensemble:
            gal_error = relative_peak(gal_fft, ensemble[label])
            require(gal_error <= cov_tol, f"P2.6 foreground mismatch at {label}: {gal_error}")
        else:
            gal_error = None
        results = {}
        for case, coeff in cases.items():
            expected = reference_loglike(reference, coeff, factor)
            actual = float(models[case].loglike(theta))
            np.testing.assert_allclose(actual, expected, atol=ll_tol, rtol=0)
            results[case] = {"jax": actual, "numpy": expected, "absolute_error": abs(actual - expected)}
        records[label] = {"theta_code": theta.tolist(), "covariance_relative_peak_error": error,
                          "p2_6_foreground_relative_peak_error": gal_error, "loglike": results}
    truth = records["figure_8_injection"]["loglike"]
    for row in records.values():
        for case, values in row["loglike"].items():
            jax_delta = values["jax"] - truth[case]["jax"]
            numpy_delta = values["numpy"] - truth[case]["numpy"]
            np.testing.assert_allclose(jax_delta, numpy_delta, atol=ll_tol, rtol=0)
            values["relative_to_injection_error"] = abs(jax_delta - numpy_delta)
    return records


def check_controls(build, packed, opts, theta, points, factor, h0, config):
    shared_opts = opts.copy()
    ll_tol = config["loglike_absolute_tolerance"]
    # For a fixed Galactic spectrum, construct a mock cohort whose covariance
    # equals the original isotropic Galactic covariance in every segment.
    no_gal = theta.copy()
    no_gal[2] = -np.inf
    tables = [packed[f"tables/{name}"] for name in ("response", "acc_transfer", "oms_transfer")]
    sky = covariance_xyz(packed["frequency"], theta, *tables, h0)
    sky -= covariance_xyz(packed["frequency"], no_gal, *tables, h0)
    mock = np.zeros_like(opts["band_csd_fft"])
    index = 0
    ratio = target_band_power(opts["band_intervals_hz"][index], theta[2:6], h0,
                              opts["reference_frequency"], opts["quadrature_order"])[0]
    ratio /= opts["catalogue_power"][index]
    mock[index] = sky * (factor / ratio)
    shared_opts["band_csd_fft"] = mock
    original = make_gaussian_loglike(packed, factor, h0)
    shared_matched = make_matched_gaussian(packed, factor, h0, **shared_opts).loglike
    errors = []
    for point in points.values():
        test = point.copy()
        test[2:6] = theta[2:6]
        errors.append(abs(float(shared_matched(test)) - float(original(test))))
    require(max(errors) <= ll_tol, "Day-shared reduction does not reproduce A-original")

    # Standard AET linear combinations with a nonunit determinant.
    transform = np.array([[2., -1., -1.], [0., -1., 1.], [1., 1., 1.]])
    transform /= np.array([3., np.sqrt(3), 3.])[:, None]
    def rotate(x):
        return transform @ x @ transform.T

    rotated = {key: rotate(value) if key != "frequency" else value for key, value in packed.items()}
    rotated_opts = {**opts, "band_csd_fft": rotate(opts["band_csd_fft"])}
    in_aet = make_matched_gaussian(rotated, factor, h0, **rotated_opts).loglike
    n_blocks = np.prod(packed["data/obs_csd_star"].shape[:2])
    expected_shift = -2 * n_blocks * np.linalg.slogdet(transform)[1]
    actual_shift = float(in_aet(theta)) - float(build.loglike(theta))
    np.testing.assert_allclose(actual_shift, expected_shift, atol=ll_tol, rtol=0)

    bad = {key: np.zeros_like(value) if key.startswith("tables/") else value for key, value in packed.items()}
    bad["tables/acc_transfer"][:] = np.diag([1, -1, -1])
    bad_options = {**opts, "band_csd_fft": np.zeros_like(mock)}
    indefinite = make_matched_gaussian(bad, factor, h0, **bad_options)
    require(np.isneginf(indefinite.loglike(theta)), "Indefinite covariance was accepted")
    bad["tables/acc_transfer"][:] = np.diag([1, 0, 0])
    singular = make_matched_gaussian(bad, factor, h0, **bad_options)
    require(np.isneginf(singular.loglike(theta)), "Singular covariance was accepted")
    return {"day_shared_cases": len(errors), "day_shared_max_error": max(errors),
            "aet_expected_jacobian_shift": float(expected_shift), "aet_absolute_error": abs(actual_shift - expected_shift),
            "indefinite_and_singular_rejected": True}


def stress_and_time(models, points, theta, bounds, config):
    galaxy_corners = np.broadcast_to(theta, (16, 10)).copy()
    galaxy_corners[:, 2:6] = list(product(*bounds[2:6]))
    rng = np.random.default_rng(config["stress_seed"])
    interior = rng.uniform(bounds[:, 0], bounds[:, 1], size=(config["interior_stress_points"], 10))
    stress = np.concatenate((list(points.values()), galaxy_corners, interior))
    min_scaled_eigen = 1.0
    max_hermitian_error = 0.0
    for point in stress:
        cov = np.asarray(models["E4"].covariance(point))
        scale = np.max(np.abs(cov), axis=(-1, -2), keepdims=True)
        scaled = cov / scale
        eig = float(np.linalg.eigvalsh(scaled).min())
        require(eig > 0 and all(np.isfinite(model.loglike(point)) for model in models.values()),
                "Nonpositive covariance or nonfinite stress point")
        min_scaled_eigen = min(min_scaled_eigen, eig)
        max_hermitian_error = max(max_hermitian_error, relative_peak(cov, cov.conj().swapaxes(-1, -2)))
    require(max_hermitian_error <= config["covariance_relative_tolerance"], "Non-Hermitian covariance")
    batches = {}
    timing_points = list(points.values())
    count = config["calls_per_timing_batch"]
    for case, model in models.items():
        elapsed = []
        for _ in range(config["timing_batches"]):
            start = perf_counter()
            for i in range(count):
                float(model.loglike(timing_points[i % len(timing_points)]))
            elapsed.append(perf_counter() - start)
        batches[case] = {"calls_per_batch": count, "batch_seconds": elapsed,
                         "median_calls_per_second": count / float(np.median(elapsed))}
    return {"points": len(stress), "galactic_corners": len(galaxy_corners), "interior_seed": config["stress_seed"],
            "interior_points": len(interior), "minimum_scaled_eigenvalue": min_scaled_eigen,
            "maximum_hermitian_relative_error": max_hermitian_error, "steady_timing": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadratures", type=Path, help="Verified P3.3 source-quadrature archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    config, matrix = read_json(CONFIG), read_json(MATRIX)
    checked = subprocess.check_output([sys.executable, str(Path(__file__).with_name("verify-p3-1-matrix.py"))])
    require(json.loads(checked) == read_json(MATRIX_EVIDENCE), "P3.1 input contract changed")
    for path, sha in config["sha256"].items():
        require(digest(ROOT / path) == sha, f"Changed input: {path}")
    p33 = ROUTE / "p3.3-matched-control"
    handoff = read_json(p33 / "verification.json")
    require(handoff["status"] == "pass_p3_3_matched_control" and handoff["matrix_sha256"] == digest(MATRIX),
            "P3.3 handoff does not match the P3.1 matrix")
    quad_path = args.quadratures or ROOT / config["local_source_quadratures"]
    archive_paths = {"source-quadratures.npz": quad_path, "band-covariance.npz": p33 / "band-covariance.npz",
                     "matched-observation.npz": p33 / "matched-observation.npz"}
    hashes = {key: digest(path) for key, path in archive_paths.items()}
    for name, sha in hashes.items():
        require(sha == handoff["artifacts"][name]["sha256"], f"Unexpected P3.3 artifact: {name}")
    cache = read_npz(archive_paths["band-covariance.npz"])
    matched = read_npz(archive_paths["matched-observation.npz"])
    source = read_npz(quad_path)
    inputs = {key: ROOT / x["path"] for key, x in matrix["inputs"].items()}
    original = read_npz(inputs["handoff_archive"])
    pair = read_npz(inputs["paired_coefficients"])
    for key in ("frequency_hz", "days_one_based"):
        for data in (cache, matched, source, pair):
            np.testing.assert_array_equal(data[key], original[key])
    for key in ("rows_zero_based", "source_band_index", "band_edges_hz"):
        np.testing.assert_array_equal(cache[key], source[key])
        np.testing.assert_array_equal(cache[key], matched[key])

    cal = read_json(ROOT / "configs/research/shared/foreground-reweighting.json")
    p15 = read_json(RESULTS / "shared/p1.5-foreground-reweighting/verification.json")
    np.testing.assert_array_equal(source["band_edges_hz"], cal["calibration_band_edges_hz"])
    np.testing.assert_array_equal(np.array([[x["lower_hz"], x["upper_hz"]] for x in p15["calibrated_bands"]]),
                                  np.column_stack((source["band_edges_hz"][:-1], source["band_edges_hz"][1:])))
    cal["catalogue_power"] = np.asarray([x["source_power"] for x in p15["calibrated_bands"]])
    factor, h0 = float(original["likelihood_factor"]), float(original["hubble_s_inv"])
    require(h0 == cal["target_hubble_s_inv"], "Unexpected source/likelihood Hubble normalization")
    bands = cache["populated_band_index"]
    edges = cache["band_edges_hz"]
    opts = {"band_csd_fft": cache["unweighted_left_csd_by_band"],
            "band_intervals_hz": np.column_stack((edges[bands], edges[bands + 1])),
            "catalogue_power": cal["catalogue_power"][bands], "reference_frequency": cal["target_reference_frequency_hz"],
            "quadrature_order": cal["target_quadrature_order"]}
    cases = {"E4": matched["G_matched_coefficients"], "E5": pair["P"]}
    shared = {"frequency": original["frequency_hz"],
              **{f"tables/{key}": original[key] for key in ("response", "acc_transfer", "oms_transfer")}}
    packed = {"E4": {**shared, "data/obs_csd_star": matched["G_matched_csd"]},
              "E5": {**shared, "data/obs_csd_star": original["P_csd"]}}
    for case, coeff in cases.items():
        np.testing.assert_array_equal(coeff.conj()[..., :, None] * coeff[..., None, :],
                                      packed[case]["data/obs_csd_star"])
    models = {key: make_matched_gaussian(data, factor, h0, **opts) for key, data in packed.items()}
    require(jax.default_backend() == "cpu" and jax.config.jax_enable_x64, "Expected CPU float64")
    theta = original["injection_code"]
    prior = original["prior_bounds_code"]
    first_call = {}
    for case, model in models.items():
        t = perf_counter()
        require(np.isfinite(float(model.loglike(theta))), f"Invalid injection loglike for {case}")
        first_call[case] = perf_counter() - t
    handoff_points = read_json(inputs["handoff_verification"])["points"]["P"]
    points = {"figure_8_injection" if name == "paper_injection" else name: np.asarray(row["theta_code"])
              for name, row in handoff_points.items()}
    ensemble = {}
    moments = ROUTE / "p2.6-ensemble-validation/ensemble-moments.npz"
    with np.load(moments, allow_pickle=False) as stats:
        for name in ("figure_8_injection", "numerator_amplitude", "turnover_slope"):
            point = theta.copy()
            point[2:6] = p15["scaling_checks"][name]["theta_code"]
            ensemble[name] = stats[f"{name}__analytic"]
            if name in points:
                np.testing.assert_array_equal(points[name], point)
            points[name] = point
    records = compare_models(cases, models, points, source, packed, cal, factor, h0, ensemble, config)
    stress = stress_and_time(models, points, theta, prior, config)
    cov = np.asarray(models["E5"].covariance(theta))
    day_average = cov.mean(axis=0)
    day_average_change = reference_loglike(day_average, cases["E5"], factor) - float(models["E5"].loglike(theta))
    require(abs(day_average_change) > config["loglike_absolute_tolerance"], "Expected detectable day dependence")
    controls = check_controls(models["E4"], packed["E4"], opts, theta, points, factor, h0, config)
    controls["averaging_day_covariance_loglike_change_on_E5"] = day_average_change
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "pass_p3_4_matched_likelihood", "ready_for_diagnostics": list(models),
              "reference_revision": config["reference_revision"], "config_sha256": digest(CONFIG),
              "implementation_sha256": digest(ROOT / "src/sgwb_diffusion/likelihoods/matched_gaussian.py"),
              "verifier_sha256": digest(Path(__file__)), "p3_3_artifact_sha256_verified": hashes,
              "p3_1_matrix_sha256": digest(MATRIX), "covariance_shape": list(cov.shape),
              "likelihood_factor": factor, "comparison_points": records, "controls": controls, "stress": stress,
              "environment": {"platform": platform.platform(), "jax": jax.__version__, "numpy": np.__version__},
              "first_call_seconds": first_call, "wall_seconds": perf_counter() - start}
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out / 'verification.json'}")


if __name__ == "__main__":
    main()
