#!/usr/bin/env python3
"""Freeze the P4-TDCII Gaussian oracles, observations and parameter pairs."""

import argparse
from hashlib import file_digest, sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.constants import c
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_features import fft_real_covariance, pack_xyz, unpack_xyz
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.likelihoods.gaussian_reference import ReferenceError
from sgwb_diffusion.likelihoods.tdcii_correlated import load_tdcii_correlated, packed_probes
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import (
    correlated_probe_coordinates, load_tdcii_route_b_reference,
)
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = Path("configs/research/route-b/tdcii-p4-analytic-controls.json")
HANDOFF_CFG = Path("configs/research/route-b/tdcii-p3-handoff.json")
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
NULL = HANDOFF.with_name("reference-fixtures.npz")
PREFLIGHT = Path("results/research/route-b/p4-tdcii-interface/verification.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
WINDOW = Path("configs/research/shared/tdcii-observation-windows.json")
WINDOW_EVIDENCE = Path("results/research/shared/p1-tdcii-observation-windows/verification.json")
DETECTOR = Path("configs/research/shared/tdcii-detector-contract.json")
PARAMETERS = Path("configs/research/shared/parameters.json")
MATCHED = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")
CORRELATED = Path("results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(path, revision):
    stored = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"])
    if stored != (ROOT / path).read_bytes():
        raise ValueError(f"Frozen upstream contract changed: {path}")
    return json.loads(stored)


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def gaussian(x, mean, covariance):
    """Independent normalized real Gaussian using scaled Cholesky solves."""
    delta = x - mean
    scale = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    chol = np.linalg.cholesky(covariance / (scale[..., :, None] * scale[..., None, :]))
    whitened = np.linalg.solve(chol, (delta / scale)[..., None])
    logdet = 2 * np.log(scale).sum() + 2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum()
    return -0.5 * float(x.size * np.log(2 * np.pi) + logdet + np.sum(whitened**2))


def toy_gaussian(x, mean, covariance):
    chol = np.linalg.cholesky(covariance)
    white = solve_triangular(chol, x - mean, lower=True)
    score = -solve_triangular(chol.T, white, lower=False)
    trace = -float(np.sum(solve_triangular(chol, np.eye(x.size), lower=True)**2))
    logpdf = -0.5 * float(x.size * np.log(2 * np.pi) + 2 * np.log(np.diag(chol)).sum() + white @ white)
    return score, trace, logpdf


def same_measure_ratio(left, right):
    """Compare densities evaluated at the same numbers in the same ordered coordinates."""
    left_coordinates, left_value, left_density = left
    right_coordinates, right_value, right_density = right
    if (len(left_coordinates) != np.size(left_value) or len(right_coordinates) != np.size(right_value)
            or left_coordinates != right_coordinates or not np.array_equal(left_value, right_value)):
        raise ValueError("Density ratio requires the same ordered observation coordinates and values")
    return float(left_density - right_density)


def must_reject(action, message):
    try:
        action()
    except ValueError as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection: {message}")


def register_candidates(rule, names, bounds, old_rows, low_noise_rows, ridge_rtol):
    if tuple(rule["face_coordinates"]) != names:
        raise ValueError("The face registry must cover the ten coordinates in code order")
    lower, upper = bounds.T
    points = {row["candidate"]: np.array(row["theta"]) for row in old_rows}
    anchor = points[rule["anchor"]]
    width = upper - lower
    inset = width * rule["face_inset_fraction"]
    for i, name in enumerate(names):
        for face, val in (("lower", lower[i] + inset[i]), ("upper", upper[i] - inset[i])):
            point = anchor.copy()
            point[i] = val
            points[f"face_{name}_{face}"] = point

    gb = [names.index(name) for name in rule["galactic_coordinates"]]
    for number, flags in enumerate(rule["galactic_corner_upper_flags"]):
        point = anchor.copy()
        point[gb] = np.where(flags, upper[gb], lower[gb])
        points[f"galactic_corner_{number}"] = point

    pivot = np.array([rule["sw_pivot_hz"]])
    pivot_power = spectrum_components(pivot, anchor)[2, 0]
    ia, ip = names.index("log_Omega_0"), names.index("log_fp")
    for direction, offset in zip(("minus", "plus"), rule["ridge_log_fp_offsets"], strict=True):
        point = anchor.copy()
        point[ip] += offset
        shifted = spectrum_components(pivot, point)[2, 0]
        point[ia] += np.log10(pivot_power / shifted)
        if not np.isclose(spectrum_components(pivot, point)[2, 0], pivot_power, atol=0, rtol=ridge_rtol):
            raise ValueError("The sound-wave ridge failed the pivot-power check")
        points[f"sw_constant_pivot_{direction}"] = point

    for end, log_fp in zip(("lower", "upper"), rule["sw_peak_tails_log_hz"], strict=True):
        point = anchor.copy()
        point[ip] = log_fp
        points[f"sw_peak_tail_{end}"] = point

    noise_cases = {}
    for i, row in enumerate(low_noise_rows):
        point = anchor.copy()
        point[:2] *= row["both_amplitudes_fraction_of_midpoint"]
        label = f"joint_low_noise_{i}"
        noise_cases[label] = row["both_amplitudes_fraction_of_midpoint"]
        points[label] = point
    for point in points.values():
        if not np.isfinite(point).all() or np.any(point < lower) or np.any(point > upper):
            raise ValueError("A positive-control candidate is outside the frozen domain")
    for (left, a), (right, b) in combinations(points.items(), 2):
        if np.array_equal(a, b):
            raise ValueError(f"Duplicate candidate coordinates: {left}, {right}")

    negative = {}
    for i, name in enumerate(names):
        for side, bound, direction in (("lower", lower[i], -np.inf), ("upper", upper[i], np.inf)):
            point = anchor.copy()
            point[i] = np.nextafter(bound, direction)
            negative[f"outside_{name}_{side}"] = point
    return points, negative, noise_cases


def build_toy(cfg, schedule):
    toy = cfg["toy"]
    dimension = toy["dimension"]
    variances = np.array(toy["reference_variances"])
    reference = np.diag(variances)
    target = reference.copy()
    for i, j, correlation in toy["cross_block_pairs"]:
        target[i, j] = target[j, i] = correlation * np.sqrt(variances[i] * variances[j])
    zero = np.zeros(dimension)
    target_mean = np.array(toy["target_mean"])
    outputs = []
    for i, point in enumerate(np.array(toy["evaluation_points"])):
        for time in cfg["vp_times"]:
            coeff = schedule.coefficients(time)
            sigma = coeff.noise_variance * np.eye(dimension)
            estimates = []
            for mean, covariance in ((zero, reference), (target_mean, target)):
                mu = coeff.alpha * mean
                cov = coeff.signal_variance * covariance + sigma
                score, div, density = toy_gaussian(point, mu, cov)
                if abs(density - gaussian(point, mu, cov)) > cfg["gates"]["toy_log_density_absolute"]:
                    raise ValueError("Two analytic Gaussian density calculations disagree")
                estimates.append((score, div, density))
            a, b = estimates
            outputs.append({
                "point_index": i, "time": time,
                "reference_logpdf": a[2], "target_logpdf": b[2], "log_r": b[2] - a[2],
                "reference_score": a[0].tolist(), "target_score": b[0].tolist(),
                "residual_score": (b[0] - a[0]).tolist(), "reference_divergence": a[1],
                "target_divergence": b[1], "residual_divergence": b[1] - a[1],
            })
    gap = abs(outputs[0]["log_r"])
    if gap <= cfg["gates"]["minimum_negative_control_log_density_gap"]:
        raise ValueError("The dense Gaussian control is insensitive to a dropped residual")
    return {"reference_mean": zero.tolist(), "reference_covariance": reference.tolist(),
            "target_mean": target_mean.tolist(), "target_covariance": target.tolist(),
            "evaluation_points": toy["evaluation_points"], "known_answers": outputs}


def project_to_native_probe(blocks):
    """Lift conjugated per-bin blocks to [all native Re, all native +Im]."""
    blocks = blocks.reshape(-1, 6, 6)
    catalog = np.arange(blocks.shape[0] * 3).reshape(-1, 3)
    indices = np.concatenate((catalog, catalog + catalog.size), axis=-1)
    signs = np.r_[np.ones(3), -np.ones(3)]
    dense = np.zeros((2 * catalog.size, 2 * catalog.size))
    dense[indices[:, :, None], indices[:, None, :]] = signs[:, None] * blocks * signs
    return dense


def coordinate_ids(case, bins):
    returns = []
    days = case["time_tcb_s"][:, 0]
    for part, day, bin_index, channel in product(("real", "imag"), days, bins, "XYZ"):
        returns.append((part, int(day), int(bin_index), channel))
    return tuple(returns)


def check_negative_controls(case, projected, probe_observation, ids,
                            target_covariance, probe_logpdf, gate):
    expected = gaussian(probe_observation, 0, projected)
    half_missing = abs(gaussian(probe_observation, 0, 2 * projected) - expected)
    flipped = np.r_[probe_observation[:probe_observation.size // 2],
                    -probe_observation[probe_observation.size // 2:]]
    wrong_sign = abs(gaussian(flipped, 0, target_covariance) - probe_logpdf)
    if half_missing <= gate:
        raise ValueError(f"The missing-half control failed to separate from the known density: {half_missing}")
    raw = case["data/fft_xyz"]
    native = np.concatenate((raw.real.ravel(), raw.imag.ravel()))
    full_tuple = (coordinate_ids(case, np.arange(raw.shape[1])), native, 0.0)
    probe_tuple = (ids, probe_observation, probe_logpdf)
    must_reject(lambda: same_measure_ratio(full_tuple, probe_tuple), "same ordered observation")
    reversed_axes = (ids[::-1], probe_observation[::-1], probe_logpdf)
    must_reject(lambda: same_measure_ratio(reversed_axes, probe_tuple), "same ordered observation")
    must_reject(lambda: same_measure_ratio((ids, flipped, probe_logpdf), probe_tuple),
                "same ordered observation")
    return {"missing_one_half_logpdf_gap": half_missing, "physical_flipped_imag_logpdf_gap_descriptive": wrong_sign,
            "cross_dimension_rejected": True, "reordered_probe_rejected": True,
            "different_values_same_coordinates_rejected": True}


def check_complex_fft(gates):
    """Test the imaginary sign on a proper-complex model with a nonzero imaginary cross term."""
    c = np.array([[2., 0.9j, 0.2], [-0.9j, 1.5, 0.1j], [0.2, -0.1j, 1.3]])
    raw = np.array([[[1.5+0.2j, 0.1+1.7j, -0.3+0.8j]]])
    q = 2.3
    actual_cov = fft_real_covariance(c[None, None], q)
    x = np.moveaxis(pack_xyz(raw), 0, -1)
    z = raw.conj().ravel()
    scaled_complex = q * c
    logdet = 2 * np.log(np.diag(np.linalg.cholesky(scaled_complex)).real).sum()
    expected = -3 * np.log(np.pi) - logdet - np.vdot(z, np.linalg.solve(scaled_complex, z)).real
    real_density = gaussian(x, 0, actual_cov)
    wrong = x.copy()
    wrong[..., 3:] *= -1
    flipped = gaussian(wrong, 0, actual_cov)
    no_half = gaussian(x, 0, 2 * actual_cov)
    gap = min(abs(flipped - expected), abs(no_half - expected))
    if (abs(real_density - expected) > gates["toy_log_density_absolute"]
            or gap <= gates["minimum_negative_control_log_density_gap"]):
        raise ValueError("Complex FFT sign and factor controls failed")
    return {"fft_psd_factor": q, "psd_real": c.real.tolist(), "psd_imag": c.imag.tolist(),
            "fft_real": raw.real.tolist(), "fft_imag": raw.imag.tolist(),
            "proper_complex_logpdf": expected, "packed_real_logpdf": real_density,
            "flipped_imag_logpdf_gap": abs(flipped - expected),
            "missing_one_half_logpdf_gap": abs(no_half - expected)}


def verify_axes(case, layout, p1_record, cfg):
    bins = layout["rfft_bin_indices"]
    cadence = layout["cadence_s"]
    count, nfft = layout["raw_samples_per_segment"], layout["fft_samples"]
    times = (layout["raw_start_indices"][:, None] + np.arange(count)) * cadence
    cropped = (layout["retained_start_indices"][:, None] + np.arange(nfft)) * cadence
    crop = (count - nfft) // 2
    np.testing.assert_array_equal(case["time_tcb_s"][:, crop:crop + nfft], cropped)
    frequency = layout["frequency_grid_hz"][bins]
    np.testing.assert_array_equal(case["time_tcb_s"], times)
    np.testing.assert_array_equal(case["frequency"], frequency)
    for actual, dtype, key in (
        (bins, "<i8", "retained_rfft_bin_indices_sha256"),
        (layout["frequency_mask"], "u1", "mask_sha256"),
        (frequency, "<f8", "retained_frequency_sha256"),
        (layout["raw_start_indices"], "<i8", "raw_starts_sha256"),
        (layout["retained_start_indices"], "<i8", "fft_starts_sha256"),
    ):
        if sha256(actual.astype(dtype).tobytes()).hexdigest() != p1_record[key]:
            raise ValueError(f"Reconstructed grid differs from P1: {key}")
    q = 3 * (layout["fft_samples"] - 1) / (16 * cadence)
    if abs(case["fft_psd_factor"] - q) > cfg["gates"]["raw_hann_factor_absolute"]:
        raise ValueError("Unexpected symmetric-Hann FFT scale")


def check_observation(entry, ref, cfg, handoff, key, schedule, points, negative, noise_cases,
                      low_noise_rows, anchor_label, probe, positions, archive):
    case = entry["case"]
    raw = case["data/fft_xyz"]
    packed = case["data/packed_xyz"]
    y = np.moveaxis(packed, 0, -1)
    if list(y.shape) != cfg["scope"]["block_shape"]:
        raise ValueError("Unexpected full-grid score coordinates")
    np.testing.assert_array_equal(pack_xyz(raw), packed)
    np.testing.assert_array_equal(unpack_xyz(packed), raw)
    real, imag = packed[:3], packed[3:]
    np.testing.assert_array_equal(real, np.moveaxis(raw.real, -1, 0))
    np.testing.assert_array_equal(imag, -np.moveaxis(raw.imag, -1, 0))
    suffix = key.split("/")[0] + "_" + entry["experiment"]["law"]
    np.testing.assert_array_equal(packed, archive[f"{suffix}_packed"])
    x_probe = correlated_probe_coordinates(packed, positions)
    np.testing.assert_array_equal(x_probe, packed_probes(raw, positions))
    np.testing.assert_array_equal(x_probe, archive[f"{suffix}_probe_vector"])

    old = {row["candidate"]: row["route_a_logpdf"] for row in handoff["observed_density_checks"][key]}
    low = {row["both_amplitudes_fraction_of_midpoint"]: row["reference_logpdf"] for row in low_noise_rows}
    full_answers, errors, stress_errors = {}, [], []
    diagnostic_gate = cfg["gates"]["physical_density_absolute"]
    for label, point in points.items():
        value = ref.prepare(point, schedule).raw_logpdf(packed)
        if label in noise_cases:
            expected = low[noise_cases[label]]
            gate = cfg["gates"]["low_noise_density_absolute"]
        else:
            expected = old[label] if label in old else float(ref.route_a_observed_loglike(point))
            gate = diagnostic_gate
        absolute_error = abs(value - expected)
        if not np.isfinite(value) or absolute_error > gate:
            raise ValueError(f"Frozen full-grid density failed: {key}/{label} {absolute_error}")
        full_answers[label] = value
        errors.append(absolute_error)
        if label in noise_cases:
            stress_errors.append(absolute_error)
    for label, point in negative.items():
        try:
            ref.prepare(point, schedule)
        except ReferenceError as error:
            if error.status != "outside_prior":
                raise
        else:
            raise AssertionError(f"{key}/{label} was accepted outside the prior")

    ids = coordinate_ids(case, positions)
    point = points[anchor_label]
    blocks = ref.raw_covariance(point)
    block_logpdf = gaussian(y, 0, blocks)
    if abs(block_logpdf - full_answers[anchor_label]) > diagnostic_gate:
        raise ValueError("Independent real Gaussian disagrees at the anchor")
    projected = project_to_native_probe(blocks[:, positions])
    # Check the projection's sign/permutation and determinant against a block solve.
    lp_g = gaussian(x_probe, 0, projected)
    target = np.asarray(probe.covariance(point))
    lp_b = gaussian(x_probe, 0, target)
    error_projected = abs(lp_g - gaussian(y[:, positions], 0, blocks[:, positions]))
    error_correlated = abs(lp_b - float(probe.loglike(point)))
    if max(error_projected, error_correlated) > cfg["gates"]["same_measure_density_absolute"]:
        raise ValueError("Probe log-density convention failed")
    log_r = same_measure_ratio((ids, x_probe, lp_b), (ids, x_probe, lp_g))
    negatives = check_negative_controls(case, projected, x_probe, ids, target, lp_b,
                                        cfg["gates"]["minimum_negative_control_log_density_gap"])
    result = {
        "observation_id": entry["observation"]["realization_id"], "law": entry["experiment"]["law"],
        "candidate_comparison_max_absolute_error": max(errors),
        "joint_low_noise_max_absolute_error": max(stress_errors),
        "out_of_prior_rejections": list(negative), "full_log_g": full_answers,
        "probe_at_anchor": {"matched_logpdf": lp_g, "correlated_logpdf": lp_b, "log_r": log_r,
                            "projection_absolute_error": error_projected,
                            "correlated_absolute_error": error_correlated},
        "negative_controls": negatives,
    }
    return result, (ids, x_probe, projected, target)


def run(args):
    cfg = json.loads((ROOT / CONFIG).read_text())
    revision = cfg["source_revision"]
    inputs = (HANDOFF_CFG, HANDOFF, PREFLIGHT, MATRIX, WINDOW, WINDOW_EVIDENCE, DETECTOR, PARAMETERS)
    source = {path: pinned(path, revision) for path in inputs}
    handoff = source[HANDOFF]
    preflight = source[PREFLIGHT]
    handoff_config = source[HANDOFF_CFG]
    if (handoff["status"] != "pass_tdcii_p3_8_route_b_gaussian_reference"
            or preflight["status"] != "pass_tdcii_p4_preflight_shared_reference"
            or not (handoff["scope"] == preflight["scope"] == handoff_config["scope"] == cfg["scope"])):
        raise ValueError("P3.8 and the P4 interface preflight must match the requested acceptance scope")
    held_out = handoff_config["held_out_namespaces"]
    if (len(set(held_out.values())) != 3
            or set(held_out.values()) & set(handoff_config["control_seeds"].values())):
        raise ValueError("Overlapping engineering and future P5 seeds")
    if cfg["gates"]["low_noise_density_absolute"] != handoff_config["low_noise_absolute_log_density_tolerance"]:
        raise ValueError("Joint low-noise gate differs from the frozen handoff")
    if sha(ROOT / NULL) != handoff["archive"]["sha256"]:
        raise ValueError("Changed P3.8 synthetic regression archive")
    hashes = handoff["fixture_and_cache_hashes"]
    fingerprints = {k: hashes[k] for k in ("expected_matrix_sha256", "expected_fixture_sha256",
                                             "expected_cache_sha256")}
    paths = (ROOT / MATRIX, args.fixture, ROOT / MATCHED)
    if sha(args.fixture) != hashes["expected_fixture_sha256"]:
        raise ValueError("Changed TDC II controlled archive")
    # Perturb the asserted cache fingerprint while holding the case and actual bytes fixed.
    wrong = {**fingerprints, "expected_cache_sha256": "0" * 64}
    must_reject(lambda: load_tdcii_route_b_reference(*paths, "E3", **wrong), "SHA-256 mismatch")

    schedule = VPSchedule(handoff_config["vp_control"]["beta_start"], handoff_config["vp_control"]["beta_end"])
    toy = build_toy(cfg, schedule)
    complex_fft = check_complex_fft(cfg["gates"])
    layout = tdcii_window(source[WINDOW], cfg["scope"]["preset"],
                          source[DETECTOR]["static_fd"]["nominal_arm_length_m"], c)
    p1_record = source[WINDOW_EVIDENCE]["td_presets"][cfg["scope"]["preset"]]
    results, arrays = {}, {}
    names = tuple(field["name"] for field in source[PARAMETERS]["parameters"])
    anchor_label = cfg["candidates"]["anchor"]
    canonical = None
    with np.load(ROOT / NULL, allow_pickle=False) as archive:
        positions = archive["probe_positions"]
        for selection, experiments in product(cfg["observations"]["selections"],
                                              cfg["observations"]["comparisons"]):
            experiment = experiments["full"]
            key = f"{selection}/{experiment}"
            entry, ref = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
            case = entry["case"]
            verify_axes(case, layout, p1_record, cfg)
            if tuple(case["parameter_names"]) != names:
                raise ValueError("Different ten-parameter order")
            bounds = entry["prior_bounds_code"]
            np.testing.assert_array_equal(archive["prior_bounds_code"], bounds)
            low_noise_rows = handoff["low_noise_checks"][key]
            points, negative, noise_cases = register_candidates(
                cfg["candidates"], names, bounds, handoff["observed_density_checks"][key],
                low_noise_rows, cfg["gates"]["constant_pivot_sw_relative"])
            np.testing.assert_array_equal(points[anchor_label], case["parameters_true"])
            serial = {name: point.tolist() for name, point in points.items()}
            if canonical is None:
                canonical = serial
            if serial != canonical:
                raise ValueError("Different registered candidate values across observations")
            other, modes = load_tdcii_correlated(
                ROOT / MATRIX, args.fixture, ROOT / CORRELATED, experiments["probe"], selection,
                expected_cache_sha256=hashes["expected_correlated_cache_sha256"])
            np.testing.assert_array_equal(case["data/fft_xyz"], other["case"]["data/fft_xyz"])
            results[key], (ids, x, projected, target) = check_observation(
                entry, ref, cfg, handoff, key, schedule, points, negative, noise_cases,
                low_noise_rows, anchor_label, modes["finite_window_correlated"], positions, archive)
            suffix = key.replace("/", "_")
            arrays[f"{suffix}_probe_observation"] = x
            arrays[f"{suffix}_matched_probe_covariance"] = projected
            arrays[f"{suffix}_correlated_probe_covariance"] = target

        synthetic_raw = archive["known_block_gaussian_packed"]
        synthetic_model = np.moveaxis(synthetic_raw, 0, -1)
        synthetic_cov = archive["known_block_covariance"]
        null_lp = gaussian(synthetic_model, 0, synthetic_cov)
        null_error = abs(null_lp - handoff["known_block_null_logpdf"])
        if null_error > cfg["gates"]["same_measure_density_absolute"]:
            raise ValueError("Full-grid synthetic null no longer reproduces its known density")
        block_null = {"archive": str(NULL), "packed_key": "known_block_gaussian_packed",
                      "covariance_key": "known_block_covariance", "theta": archive["fixture_theta"].tolist(),
                      "log_g": null_lp, "log_b": null_lp, "log_r": 0.0, "absolute_error": null_error}
        arrays["probe_positions"] = positions
    arrays.update(
        frequency_hz=layout["frequency_grid_hz"][layout["rfft_bin_indices"]],
        rfft_bin_indices=layout["rfft_bin_indices"], full_rfft_mask=layout["frequency_mask"],
        raw_start_indices=layout["raw_start_indices"], retained_start_indices=layout["retained_start_indices"],
        fft_samples=np.asarray(layout["fft_samples"]), cadence_s=np.asarray(layout["cadence_s"]),
    )
    candidate_ids = list(canonical)
    pairs = list(combinations(candidate_ids, 2))
    if len(pairs) != len(candidate_ids) * (len(candidate_ids) - 1) // 2:
        raise ValueError("The pair registry is incomplete")
    registry = {"parameter_names": names, "prior_bounds_code": bounds.tolist(), "anchor": anchor_label,
                "candidate_order": candidate_ids, "candidates": canonical,
                "outside_prior": {name: value.tolist() for name, value in negative.items()},
                "comparison_direction": "left minus right", "pairs": pairs}
    answers = {"scope": cfg["scope"], "block_null": block_null, "dense_gaussian_toy": toy,
               "complex_fft_control": complex_fft,
               "probe_coordinate_order": ids, "observation_controls": results}
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "candidate-registry.json", registry)
    write(args.output / "known-answers.json", answers)
    np.savez_compressed(args.output / "probe-and-grid-fixtures.npz", **arrays)
    with np.load(args.output / "probe-and-grid-fixtures.npz", allow_pickle=False) as reloaded:
        for key, value in arrays.items():
            np.testing.assert_array_equal(reloaded[key], value)
    report = {
        "status": "pass_tdcii_p4_1_frozen_validation_matrix_and_oracles",
        "source_revision": revision, "scope": cfg["scope"], "data_role": cfg["observations"]["role"],
        "input_sha256": {str(path): sha(ROOT / path) for path in (*inputs, NULL, MATCHED, CORRELATED, CONFIG)},
        "code_sha256": {str(path): sha(ROOT / path) for path in (
            Path(__file__).resolve().relative_to(ROOT),
            Path("src/sgwb_diffusion/data/route_b_features.py"),
            Path("src/sgwb_diffusion/data/tdcii_windows.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_correlated.py"),
            Path("src/sgwb_diffusion/likelihoods/gaussian.py"),
            Path("src/sgwb_diffusion/models/vp.py"),
        )},
        "fixture_sha256": sha(args.fixture), "held_out_namespaces": held_out,
        "observations": len(results), "candidate_count": len(candidate_ids),
        "pairs_per_observation": len(pairs), "full_density_checks": len(results) * len(candidate_ids),
        "outside_prior_checks": len(results) * len(negative),
        "joint_low_noise_checks": len(results) * len(noise_cases),
        "joint_low_noise_max_absolute_error": max(x["joint_low_noise_max_absolute_error"] for x in results.values()),
        "full_density_max_absolute_error": max(x["candidate_comparison_max_absolute_error"] for x in results.values()),
        "probe_correlated_density_max_absolute_error": max(
            x["probe_at_anchor"]["correlated_absolute_error"] for x in results.values()),
        "probe_projection_density_max_absolute_error": max(
            x["probe_at_anchor"]["projection_absolute_error"] for x in results.values()),
        "noise_joint_stress_max_threshold": cfg["gates"]["low_noise_density_absolute"],
        "fft_negative_control": complex_fft,
        "dense_toy_vp_controls": len(toy["known_answers"]), "cache_fingerprint_rejected": True,
        "outputs": {p.name: sha(p) for p in sorted(args.output.iterdir())},
    }
    write(args.output / "verification.json", report)
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
