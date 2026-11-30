#!/usr/bin/env python3
"""Build the P3.1 matched Gaussian observation and cache the P2.6 source response."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np

from pilot_inputs import ROOT, UPSTREAM, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.physics.dwd import SangriaBinary
from sgwb_diffusion.physics.foreground import frequency_band_indices


ROUTE = ROOT / "configs/research/route-a"
CONFIG = ROUTE / "p3.3-matched-control.json"
MATRIX = ROUTE / "p3.1-experiment-matrix.json"
RESULTS = ROOT / "results/research"


def relative_peak(actual, expected, tolerance):
    error = float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
    require(np.isfinite(error) and error <= tolerance, f"Relative peak error {error} exceeds {tolerance}")
    return error


def save_checked(path, compressed, **arrays):
    save = np.savez_compressed if compressed else np.savez
    save(path, **arrays)
    with np.load(path, allow_pickle=False) as readback:
        for key, expected in arrays.items():
            np.testing.assert_array_equal(readback[key], expected)
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def check_moment_probe(weighted, indices, tolerance):
    # Probe all channels and days at several separated and neighboring bins.
    b = weighted[:, :, :, indices, :].reshape(-1, weighted.shape[2] * len(indices) * 3)
    # The independent uniform-phase cos/sin pair has E[aa^T]=I/2, as does the
    # independent Gaussian pair. Mapping either law through b gives these moments.
    r = np.concatenate((b.real, b.imag), axis=1)
    real_cov = 0.5 * (r.T @ r)
    xx, xy = np.hsplit(np.vsplit(real_cov, 2)[0], 2)
    yx, yy = np.hsplit(np.vsplit(real_cov, 2)[1], 2)
    csd = 0.5 * (b.conj().T @ b)
    pseudo = 0.5 * (b.T @ b)
    # The pseudo-covariance is small on this probe. Subtracting real moment
    # blocks loses relative precision, so use the ordinary covariance scale.
    pseudo_residual = xx - yy + 1j * (xy + yx) - pseudo
    pseudo_error = float(np.max(np.abs(pseudo_residual)) / np.max(np.abs(csd)))
    require(np.isfinite(pseudo_error) and pseudo_error <= tolerance, "Pseudo-covariance convention mismatch")
    return {
        "complex_coordinates": b.shape[1],
        "left_conjugate_relative_peak_error": relative_peak(xx + yy + 1j * (xy - yx), csd, tolerance),
        "pseudo_covariance_error_on_covariance_scale": pseudo_error,
        "pseudo_covariance_to_covariance_frobenius_ratio": float(np.linalg.norm(pseudo) / np.linalg.norm(csd)),
    }


def check_likelihood(archive, csd, point_rows, tolerance):
    import jax

    frequency = archive["frequency_hz"]
    packed = {"frequency": frequency, "data/obs_csd_star": csd}
    for key in ("response", "acc_transfer", "oms_transfer"):
        packed[f"tables/{key}"] = archive[key]
    factor = float(archive["likelihood_factor"])
    evaluate = make_gaussian_loglike(packed, factor, float(archive["hubble_s_inv"]))
    sys.path.insert(0, str(UPSTREAM))
    import infer

    reference = infer.make_loglike(packed, {"likelihood_factor": factor, "segment_days": 1}, backend="jax")
    require(jax.default_backend() == "cpu" and jax.config.jax_enable_x64, "Expected CPU float64")
    actual, expected = np.array([(float(evaluate(row["theta_code"])), float(reference(row["theta_code"])))
                                 for row in point_rows.values()]).T
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
    np.testing.assert_allclose(actual - actual[0], expected - expected[0], atol=tolerance, rtol=0)
    return {"finite_points": len(actual), "injection_loglike": float(evaluate(archive["injection_code"])),
            "max_absolute_loglike_error": float(np.max(np.abs(actual - expected))),
            "max_delta_loglike_error": float(np.max(np.abs((actual - actual[0]) - (expected - expected[0]))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    config, matrix = read_json(CONFIG), read_json(MATRIX)
    p31 = RESULTS / "route-a/p3.1-experiment-matrix/verification.json"
    checked = subprocess.check_output([sys.executable, str(Path(__file__).with_name("verify-p3-1-matrix.py"))])
    require(json.loads(checked) == read_json(p31), "P3.1 input contract changed")
    pins = config["additional_sha256"]
    for relative, sha in pins.items():
        require(digest(ROOT / relative) == sha, f"Changed input: {relative}")
    inputs = {key: ROOT / entry["path"] for key, entry in matrix["inputs"].items()}
    control = matrix["observations"]["G_matched"]
    require(control["bit_generator"] == "PCG64", "Unexpected latent generator")
    ensemble = importlib.import_module("run-p2-6-ensemble")
    recipe, obs = read_json(inputs["ensemble_recipe"]), read_json(inputs["observation_contract"])
    ensemble_report = read_json(inputs["ensemble_verification"])
    p15 = read_json(RESULTS / "shared/p1.5-foreground-reweighting/verification.json")
    foreground_config = read_json(ROUTE.parent / "shared/foreground-reweighting.json")
    catalogue = read_json(ROUTE.parent / "shared/catalogue.json")
    cat = args.catalogue or ROOT / catalogue["local_path"]
    require(cat.stat().st_size == catalogue["file_size_bytes"], "Unexpected catalogue size")
    cat_hash = digest(cat)
    require(cat_hash == catalogue["sha256"] == ensemble_report["catalogue_sha256"] == p15["catalogue_sha256"],
            "Catalogue hash changed")

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = np.asarray(ensemble_report["base_rows"], dtype=np.int64)
    require(np.all(np.diff(rows) > 0) and len(rows) == matrix["scope"]["catalogue_rows"], "Invalid source order")
    with h5py.File(cat, "r") as f:
        records = f[catalogue["dataset"]][rows, 0]
    binaries = list(map(SangriaBinary.from_record, records))
    edges = np.asarray(foreground_config["calibration_band_edges_hz"])
    band = frequency_band_indices(records["Frequency"], edges)
    bands, counts = np.unique(band, return_counts=True)
    with np.load(inputs["guard_archive"], allow_pickle=False) as guard:
        grid, mask = guard["frequency_hz"], guard["recommended_mask"]
    basis, per_day, phase_error = ensemble.build_basis(recipe, obs, grid, mask, binaries)
    frequency = grid[mask]
    days = np.asarray(recipe["days_one_based"])
    tolerance = config["relative_response_tolerance"]
    quad_meta = {"frequency_hz": frequency, "days_one_based": days, "rows_zero_based": rows,
                 "source_band_index": band, "band_edges_hz": edges}
    artifacts = {
        "source-quadratures.npz": save_checked(out / "source-quadratures.npz", False, **quad_meta,
                                               basis_cosine_sine=basis),
    }
    q = np.stack([ensemble.analytic_csd(basis[band == k]) for k in bands])
    hermitian_error = relative_peak(q, q.conj().swapaxes(-1, -2), tolerance)
    min_eigenvalue = float(np.linalg.eigvalsh(q).min() / np.max(np.abs(q)))
    require(min_eigenvalue >= -tolerance, "Negative band covariance eigenvalue")
    covariance_error = {}
    weights_by_case = p15["scaling_checks"]
    stats_path = RESULTS / "route-a/p2.6-ensemble-validation/ensemble-moments.npz"
    with np.load(stats_path, allow_pickle=False) as stats:
        np.testing.assert_array_equal(frequency, stats["frequency_hz"])
        for label in recipe["theta_labels"]:
            weights = np.asarray(weights_by_case[label]["amplitude_weights"])
            cached = np.einsum("b,bdfij->dfij", weights[bands]**2, q, optimize=True)
            direct = ensemble.analytic_csd(basis * weights[band, None, None, None, None])
            covariance_error[label] = {
                "direct_vs_grouped": relative_peak(cached, direct, tolerance),
                "grouped_vs_p2_6": relative_peak(cached, stats[f"{label}__analytic"], tolerance),
            }

    with np.load(inputs["paired_coefficients"], allow_pickle=False) as pair:
        shared, p_foreground = pair[control["shared_component_key"]], pair["galactic_population"]
        np.testing.assert_array_equal(frequency, pair["frequency_hz"])
        np.testing.assert_array_equal(days, pair["days_one_based"])
    injection_weights = np.asarray(weights_by_case["figure_8_injection"]["amplitude_weights"])
    weighted = basis * injection_weights[band, None, None, None, None]
    replay = np.sum(weighted[:, 0], axis=0)
    replay_error = relative_peak(replay, p_foreground, tolerance)
    shared_sha = hashlib.sha256(shared.astype("<c16").tobytes()).hexdigest()
    require(shared_sha == read_json(p31)["shared_coefficients_sha256_complex128_le"], "Shared component changed")
    rng = np.random.Generator(np.random.PCG64(control["seed"]))
    latent = rng.normal(control["latent_mean"], np.sqrt(control["latent_variance"]), (len(rows), 2))
    foreground = np.einsum("sq,sqdfc->dfc", latent, weighted, optimize=True)
    coefficients = shared + foreground
    csd = ensemble.outer(coefficients)
    require(np.isfinite(csd).all(), "Nonfinite matched observation")
    np.testing.assert_allclose(csd, csd.conj().swapaxes(-1, -2), rtol=1e-13, atol=0)
    assembly_error = relative_peak(coefficients - foreground, shared, tolerance)
    moment_probe = check_moment_probe(weighted, config["moment_probe_frequency_indices"], tolerance)

    handoff = read_json(inputs["handoff_verification"])
    with np.load(inputs["handoff_archive"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(frequency, archive["frequency_hz"])
        np.testing.assert_array_equal(days, archive["days_one_based"])
        np.testing.assert_array_equal(archive["injection_code"][2:6], weights_by_case["figure_8_injection"]["theta_code"])
        indices = archive["original_retained_bin_indices"]
        likelihood = check_likelihood(archive, csd, handoff["points"]["G"], config["absolute_loglike_tolerance"])
    artifacts["matched-observation.npz"] = save_checked(
        out / "matched-observation.npz", True, **quad_meta, original_retained_bin_indices=indices,
        latents=latent, foreground_coefficients=foreground, G_matched_coefficients=coefficients,
        G_matched_csd=csd,
    )
    artifacts["band-covariance.npz"] = save_checked(
        out / "band-covariance.npz", True, **quad_meta, populated_band_index=bands,
        source_count_by_band=counts, unweighted_left_csd_by_band=q,
    )
    draw_power = float(np.vdot(foreground, foreground).real)
    mean_power = float(0.5 * np.vdot(weighted, weighted).real)
    report = {
        "status": "pass_p3_3_matched_control", "reference_revision": config["reference_revision"],
        "observation_id": control["id"], "archive_key": control["archive_key"],
        "ready_for_a_original": "E3", "requires_a_matched": "E4",
        "implementation_sha256": digest(Path(__file__)), "config_sha256": digest(CONFIG),
        "matrix_sha256": digest(MATRIX), "p3_1_verification_sha256": digest(p31),
        "additional_input_sha256_verified": pins, "catalogue_sha256": cat_hash,
        "shared_coefficients_sha256_complex128_le": shared_sha,
        "matched_observation_csd_sha256_complex128_le": hashlib.sha256(csd.astype("<c16").tobytes()).hexdigest(),
        "latent": {"generator": control["bit_generator"], "seed": control["seed"], "shape": list(latent.shape),
                   "mean": control["latent_mean"], "variance": control["latent_variance"]},
        "observation_shape": list(csd.shape), "quadrature_shape": list(basis.shape),
        "covariance_cache_shape": list(q.shape), "bands": bands.tolist(), "source_count_by_band": counts.tolist(),
        "catalogue_phase_replay_relative_peak_error": replay_error, "direct_phase_probe_relative_peak_error": phase_error,
        "shared_assembly_relative_peak_error": assembly_error, "covariance_checks": covariance_error,
        "band_covariance_hermitian_relative_peak_error": hermitian_error,
        "band_covariance_minimum_eigenvalue_over_peak": min_eigenvalue,
        "moment_probe": moment_probe, "draw_to_expected_foreground_power_ratio": draw_power / mean_power,
        "likelihood_check": likelihood, "artifacts": artifacts,
        "execution": {"platform": platform.platform(), "numpy": np.__version__, "basis_seconds_by_day": per_day,
                      "total_wall_seconds": perf_counter() - start,
                      "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                      / (2**20 if sys.platform == "darwin" else 2**10)},
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out / 'verification.json'}")


if __name__ == "__main__":
    main()
