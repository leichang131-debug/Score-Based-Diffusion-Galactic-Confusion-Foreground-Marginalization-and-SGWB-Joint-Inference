#!/usr/bin/env python3
"""Compare the shared Gaussian implementation with the pinned Taiji baseline."""

import argparse
from contextlib import chdir, redirect_stdout
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
CONFIGS = ROOT / "configs/research/shared"
P11 = ROOT / "results/research/shared/p1.1-figure-8-provenance"
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian import (
    covariance_xyz, make_gaussian_loglike, spectrum_components,
)
from sgwb_diffusion.physics.parameters import ParameterContract


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_within(error, tolerance, label):
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{label}: {error} exceeds tolerance {tolerance}")


def load_reference(upstream):
    sys.path[:0] = [str(upstream), str(upstream / "vendor/Triangle-Simulator")]
    with chdir(ROOT), redirect_stdout(io.StringIO()):
        driver = importlib.import_module("scripts.astro.ch33_sw10_fullxyz_20260531")
        infer = importlib.import_module("infer")
    return driver, infer


def synthetic_observations(upstream, record, provenance, driver, theta):
    source = upstream / record["posterior"]
    if digest(source) != provenance["author_posterior"]["sha256"]:
        raise ValueError("Unexpected author posterior file")
    names = ("frequency", "tables/response", "tables/acc_transfer", "tables/oms_transfer")
    with h5py.File(source) as data:
        arrays = {name: data[name][:] for name in names}
        attrs = dict(data.attrs)
    f, response, acc, oms = (arrays[n] for n in names)
    cov = driver.model_covariance_xyz_np(f, response, acc, oms, theta)
    scale = np.max(np.abs(cov), axis=(-2, -1))
    factor = np.linalg.cholesky(cov / scale[:, None, None])
    rng = np.random.default_rng(81006)
    nseg = record["observations_shape"][0]
    shape = (nseg, len(f), 3)
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    # z.conj()[:,i] * z[:,j] has covariance C, so use conjugated Cholesky.
    d = np.einsum("fij,sfj->sfi", factor.conj(), z, optimize=True)
    d *= np.sqrt(scale * attrs["likelihood_factor"])[None, :, None]
    arrays["data/obs_csd_star"] = d.conj()[..., :, None] * d[..., None, :]
    arrays["parameters_true"] = theta
    return arrays, attrs, None, {
        "kind": "synthetic_complex_gaussian_with_fit_081_author_tables",
        "author_archive_sha256": provenance["author_posterior"]["sha256"],
        "observation_seed": 81006,
    }


def reference_spectra(driver, f, theta):
    rows = []
    indexes = (2, 6, 8)
    for index in indexes:
        isolated = theta.copy()
        isolated[list(indexes)] = -np.inf
        isolated[index] = theta[index]
        rows.append(driver.omega_dwd_ast_sw_np(f, isolated))
    return np.stack(rows)


def run_comparison(driver, infer, arrays, attrs, point_rows, tolerance):
    f = arrays["frequency"]
    tables = tuple(arrays[f"tables/{name}"] for name in ("response", "acc_transfer", "oms_transfer"))
    upstream_loglike = infer.make_loglike(arrays, attrs, backend="jax")
    gaussian_loglike = make_gaussian_loglike(arrays, attrs["likelihood_factor"], infer.H0)
    rows = {}
    reference_at_truth = None
    candidate_at_truth = None
    for name, theta in point_rows.items():
        reference = reference_spectra(driver, f, theta)
        candidate = spectrum_components(f, theta)
        errors = np.max(np.abs(candidate / reference - 1), axis=-1)
        assert_within(float(max(errors)), tolerance["spectrum_relative"], f"{name}: spectra")

        reference_cov = driver.model_covariance_xyz_np(f, *tables, theta)
        candidate_cov = covariance_xyz(f, theta, *tables, infer.H0)
        scale = np.max(np.abs(reference_cov), axis=(-2, -1), keepdims=True)
        covariance_error = float(np.max(np.abs(candidate_cov - reference_cov) / scale))
        assert_within(covariance_error, tolerance["covariance_relative_to_bin_peak"],
                      f"{name}: covariance")

        lref, lnew = float(upstream_loglike(theta)), float(gaussian_loglike(theta))
        absolute_error = abs(lref - lnew)
        assert_within(absolute_error, tolerance["absolute_loglike"], f"{name}: loglike")
        if name == "paper_injection":
            reference_at_truth, candidate_at_truth = lref, lnew
        dref, dnew = lref - reference_at_truth, lnew - candidate_at_truth
        delta_error = abs(dref - dnew)
        assert_within(delta_error, tolerance["absolute_delta_loglike"], f"{name}: delta loglike")
        rows[name] = {"theta_code": theta.tolist(),
                      "max_relative_omega_error": dict(zip(("DWD", "AST", "SW"), errors.tolist())),
                      "covariance_error_relative_to_bin_peak": covariance_error,
                      "upstream_loglike": lref, "shared_loglike": lnew,
                      "absolute_loglike_error": absolute_error,
                      "upstream_delta_from_injection": dref, "shared_delta_from_injection": dnew,
                      "absolute_delta_loglike_error": delta_error}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--bundle", type=Path, help="Exact fit_081 bundle checked in P1.1")
    args = parser.parse_args()
    upstream = args.upstream_root.resolve()
    driver, infer = load_reference(upstream)
    config_path = CONFIGS / "gaussian-baseline-check.json"
    config = read_json(config_path)
    contract = ParameterContract.load(CONFIGS / "parameters.json")
    fit = config["fit"]
    record = infer.record_for(fit)
    provenance = read_json(P11 / "audit.json")["cases"][fit]
    np.testing.assert_array_equal(record["fit_names"], contract.names)

    truth = np.asarray(contract.injection)
    point_rows = {}
    limits = np.asarray(contract.prior_bounds)
    for name, updates in config["points"].items():
        theta = truth.copy()
        for parameter, value in updates.items():
            theta[contract.names.index(parameter)] = value
        if not np.all((theta > limits[:, 0]) & (theta < limits[:, 1])):
            raise ValueError(f"Point {name} is outside the open prior box")
        point_rows[name] = theta

    if args.bundle:
        sha256 = digest(args.bundle)
        expected = provenance["production_input"]["recorded_sha256"]
        if sha256 != expected:
            raise ValueError("fit_081 input SHA-256 differs from the production record")
        arrays, attrs, historical = infer.load_input(record, args.bundle)
        source = {"kind": "exact_fit_081_production_bundle", "sha256": sha256}
    else:
        arrays, attrs, historical, source = synthetic_observations(
            upstream, record, provenance, driver, truth)

    np.testing.assert_array_equal(arrays["parameters_true"], truth)
    np.testing.assert_array_equal(arrays["data/obs_csd_star"].shape, record["observations_shape"])
    rows = run_comparison(driver, infer, arrays, attrs, point_rows, config["tolerances"])
    if historical is not None:
        reference = rows["paper_injection"]
        for key in ("upstream_loglike", "shared_loglike"):
            assert_within(abs(reference[key] - historical), infer.likelihood_tolerance(record), key)
        source["historical_reference_loglike"] = historical
        source["upstream_absolute_error_to_historical"] = abs(reference["upstream_loglike"] - historical)
        source["shared_absolute_error_to_historical"] = abs(reference["shared_loglike"] - historical)
    import jax

    report = {"status": "pass", "fit": fit, "input": source,
              "upstream_file_sha256": {
                  path: digest(upstream / path) for path in
                  ("infer.py", "py_code/parameters.py", "scripts/astro/ch33_sw10_fullxyz_20260531.py")
              },
              "configuration_sha256": digest(config_path),
              "backend": f"jax_{jax.default_backend()}_float64",
              "observations_shape": record["observations_shape"],
              "tolerances": config["tolerances"], "points": rows}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
