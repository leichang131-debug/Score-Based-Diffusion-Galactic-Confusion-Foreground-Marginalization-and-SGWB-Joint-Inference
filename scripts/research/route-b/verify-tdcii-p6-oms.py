#!/usr/bin/env python3
"""Validate the six-link OMS injection and finite-window covariance for P6.2."""

import argparse
import json
import platform
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import comb

from sgwb_diffusion.data.tdcii_p6_contract import build_registry, read_contract, verify_file
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
from sgwb_diffusion.physics.tdcii_oms import LINKS, OMSLinkTDI, draw_oms_links, fixed_oms_envelope
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "configs/research/route-b/tdcii-p6-matrix.json"
CHECK = ROOT / "configs/research/route-b/tdcii-p6-oms-verification.json"
SIM = ROOT / "external/triangle-simulator"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def relative(actual, expected):
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def gate(error, tolerance, name):
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{name}: {error:.4g} exceeds {tolerance:.4g}")
    return error


def delay_matrix(driver, native, path):
    """Independent barycentric stencil on the native nested light-time grid."""
    delay = native.CalculateNestedDelayTime(path)
    shifts = delay / driver.cadence_s
    integer = np.floor(shifts).astype(int)
    frac = shifts - integer
    nodes = np.arange(driver.order + 1) - driver.order // 2
    t = frac[:, None] - nodes
    exact = t == 0
    weights = (-1.) ** np.arange(len(nodes)) * comb(driver.order, np.arange(len(nodes)))
    taps = weights / np.where(exact, 1., t)
    taps /= taps.sum(axis=1, keepdims=True)
    taps[exact.any(axis=1)] = exact[exact.any(axis=1)]
    taps *= (1 + np.gradient(delay, driver.cadence_s))[:, None]
    row = np.arange(len(delay))
    column = row[:, None] + integer[:, None] + nodes
    good = (column >= 0) & (column < len(delay))
    rows = np.broadcast_to(row[:, None], column.shape)
    return csr_matrix((taps[good], (rows[good], column[good])), shape=(len(delay), len(delay)))


def projection_rows(driver, windows):
    """Pull time/FFT probes back through the delay algebra to each OMS link."""
    native = driver.triangle_tdi({link: np.zeros(len(driver.time_tcb_s)) for link in LINKS})
    channels = []
    for i, j, k in (("1", "2", "3"), ("2", "3", "1"), ("3", "1", "2")):
        plus = i + j + i + k + i
        minus = i + k + i + j + i
        p = windows @ delay_matrix(driver, native, plus) - windows
        m = windows - windows @ delay_matrix(driver, native, minus)
        forward = p @ delay_matrix(driver, native, i + k + i) + m
        reverse = m @ delay_matrix(driver, native, i + j + i) + p
        weights = {link: np.zeros_like(windows) for link in LINKS}
        weights[i+j] = forward
        weights[j+i] = forward @ delay_matrix(driver, native, i+j)
        weights[i+k] = reverse
        weights[k+i] = reverse @ delay_matrix(driver, native, i+k)
        channels.append(np.stack([weights[link] for link in LINKS], axis=1))
    return np.stack(channels, axis=1)


def window_rows(layout, positions):
    n = layout["fft_samples"]
    count = layout["raw_samples_per_segment"]
    crop = (count - n) // 2
    taper = np.hanning(n)
    bins = layout["rfft_bin_indices"][positions]
    rows = []
    for day in range(len(layout["raw_start_indices"])):
        for k in bins:
            row = np.zeros(count * len(layout["raw_start_indices"]), dtype=complex)
            inner = taper * np.exp(-2j * np.pi * k * np.arange(n) / n)
            start = day * count + crop
            row[start:start+n] = inner - np.mean(inner)
            rows.append(row)
    return np.stack(rows)


def exact_covariance(weights, psd):
    """Finite circular colored-link covariance, including taper and detrending."""
    n = weights.shape[-1]
    positive = np.fft.fft(weights, axis=-1)
    symmetric = psd[np.minimum(np.arange(n), n - np.arange(n))]
    return np.einsum("aln,bln,n->ab", positive.conj(), positive, symmetric, optimize=True) / n


def exact_real_covariance(weights, psd, dt):
    z = weights.reshape((-1, len(LINKS), weights.shape[-1]))
    real = np.concatenate([z.real, z.imag])
    cov = exact_covariance(real, psd / (2 * dt)).real
    np.testing.assert_allclose(cov, cov.T, rtol=0, atol=1e-12 * np.max(np.abs(cov)))
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("Finite-window probe covariance is not positive definite")
    return cov


def standardized_errors(draws, cov):
    z = np.concatenate([draws.real, draws.imag], axis=-1)
    estimates = z.T @ z / len(z)
    diagonal = np.diag(cov)
    error = np.abs(estimates - cov) / np.sqrt((np.outer(diagonal, diagonal) + cov**2) / len(z))
    return {"max_standard_errors": float(error.max()), "standard_errors_rms": float(np.sqrt(np.mean(error**2)))}


def check_short(orbit, cfg, scenario, keys, amplitude_m, start, n):
    time = start + np.arange(n) * 5.
    driver = OMSLinkTDI.from_orbit(orbit, time, 5.)
    links, psd = draw_oms_links(time, 5., amplitude_m, keys)
    env = fixed_oms_envelope(time, scenario)
    points = cfg["short_probe_indices"]
    selectors = np.eye(n)[points]
    weights = projection_rows(driver, selectors)
    raw = np.stack([links[link] for link in LINKS])
    true = driver.project(links, env)[points]
    projected = np.einsum("pcln,ln->pc", weights, raw * env)
    expected_lags = np.fft.irfft(psd)[np.abs(np.subtract.outer(points, points))] / 10.
    fourier = np.fft.fft(selectors * env, axis=-1)
    symmetric = psd[np.minimum(np.arange(n), n - np.arange(n))]
    lag_from_weights = ((fourier * symmetric) @ fourier.conj().T).real / (10 * n)
    record = {"start_tcb_s": start, "samples": n,
              "projection_relative_error": gate(relative(true, projected), cfg["operator_relative_max"], "short operator"),
              "link_covariance_relative_error": gate(
                  relative(lag_from_weights, expected_lags * np.outer(env[points], env[points])),
                  cfg["operator_relative_max"], "link covariance")}
    if start == cfg["short_start_tcb_s"]:
        isolated = {}
        for index, link in enumerate(LINKS):
            single = {name: links[name] if name == link else np.zeros(n) for name in LINKS}
            observed = driver.project(single, env)[points]
            expected = weights[:, :, index] @ (raw[index] * env)
            isolated[link] = gate(relative(observed, expected), cfg["operator_relative_max"], link)
        record["six_single_link_relative_errors"] = isolated
    return record


def check_full(driver, cfg, plan, registry, layout, fixture):
    shape = (plan["observation"]["days"], layout["raw_samples_per_segment"], 3)
    time = driver.time_tcb_s
    dt = driver.cadence_s
    scenario = plan["modulation"]["scenarios"]["fixed"]
    envelope = fixed_oms_envelope(time, scenario)
    probe = cfg["frequency_positions"]
    rows = window_rows(layout, probe)
    weights = projection_rows(driver, rows)
    amplitude_m = plan["fixed_registered_points"][0][1] * 1e-12
    sensitivity = midpoint_sensitivity(cfg["orbit"], time[0], len(time) * dt)
    pos = np.fft.rfftfreq(len(time), dt)[1:-1]
    baseline_psd = snapshot_xyz_tables(sensitivity, pos, [])["oms_transfer"] * amplitude_m**2
    draws = {"identity": [], "fixed": [], "legacy_xyz": []}
    broad = {name: [] for name in draws}
    for row in registry[:cfg["ensemble_groups"]]:
        links, psd = draw_oms_links(time, dt, amplitude_m, row["stream_keys"]["OMS"])
        base = driver.project(links)
        fixed = driver.project(links, envelope)
        legacy_key = [cfg["legacy_namespace"], row["index"]]
        legacy = draw_stationary_xyz(np.random.default_rng(np.random.SeedSequence(legacy_key)),
                                     baseline_psd, len(time), dt)
        for name, series in (("identity", base), ("fixed", fixed), ("legacy_xyz", legacy)):
            spec = tdcii_spectra(series.reshape(shape), layout)
            draws[name].append(spec.fft_xyz[:, probe, :].ravel())
            band = np.array_split(spec.obs_csd_star, 5, axis=1)
            broad[name].append(np.stack([item.mean(axis=(0, 1)) for item in band]))
        if row is registry[0]:
            np.testing.assert_array_equal(base, driver.project(links, np.ones(len(time))))
            spectrum = tdcii_spectra(fixed.reshape(shape), layout)
            direct = spectrum.fft_xyz[:, probe, :].reshape((-1, 3))
            raw = np.stack([links[link] for link in LINKS])
            projected = np.einsum("pcln,ln->pc", weights, raw * envelope)
            operator_error = gate(relative(direct, projected), cfg["operator_relative_max"], "full FFT operator")
            mismatch = relative(fixed[33:-33], (base * envelope[:, None])[33:-33])
            if mismatch < cfg["post_tdi_negative_min"]:
                raise ValueError("Post-TDI substitution negative control is insensitive")
            first_base = tdcii_spectra(base.reshape(shape), layout).fft_xyz
            first_fixed = spectrum.fft_xyz
            first_links = raw
    base_cov = exact_real_covariance(weights, psd, dt)
    fixed_cov = exact_real_covariance(weights * envelope, psd, dt)
    mc = {name: standardized_errors(np.array(draws[name]), cov)
          for name, cov in (("identity", base_cov), ("fixed", fixed_cov))}
    for name, result in mc.items():
        gate(result["max_standard_errors"], cfg["probe_max_standard_errors"], name)
    averages = {name: np.mean(value, axis=0) for name, value in broad.items()}
    p5_bridge = gate(relative(averages["identity"], averages["legacy_xyz"]),
                     cfg["legacy_banded_csd_relative_max"], "stationary XYZ ensemble bridge")

    # Add the same previously validated ACC/AST/SW and foreground to each OMS view.
    # Recover the original validation parameter for this replacement demonstration.
    # Rescale the OMS draws to that archived noise amplitude, retaining the same stream.
    with np.load(fixture, allow_pickle=False) as archived:
        ratio = archived["theta"][1] * 1e-12 / amplitude_m
        components = archived["shared_component_fft_xyz"]
        if list(archived["shared_component_names"]) != ["ACC", "OMS", "AST", "SW"]:
            raise ValueError("Unexpected validation fixture component order")
        np.testing.assert_array_equal(archived["frequency"], spectrum.frequency)
        np.testing.assert_array_equal(archived["time_tcb_s"].ravel(), time)
        foreground = archived["foreground_P_fft_xyz"]
        unchanged = foreground + components[[0, 2, 3]].sum(axis=0)
        gate(relative(archived["P_fft_xyz"], unchanged + components[1]),
             cfg["closure_relative_max"], "original fixture closure")
        composed_base = unchanged + ratio * first_base
        composed_fixed = unchanged + ratio * first_fixed
        closure = gate(relative(composed_fixed - composed_base, ratio * (first_fixed - first_base)),
                       cfg["closure_relative_max"], "replacement contrast closure")
    return {
        "time_tcb_s": time, "frequency_hz": spectrum.frequency, "amplitude": envelope,
        "oms_links_first_group": first_links, "oms_identity_fft": first_base, "oms_fixed_fft": first_fixed,
        "identity_real_probe_covariance": base_cov, "fixed_real_probe_covariance": fixed_cov,
        "statistical_probe_draws_identity": np.asarray(draws["identity"]),
        "statistical_probe_draws_fixed": np.asarray(draws["fixed"]),
        "stationary_link_banded_csd": averages["identity"], "legacy_xyz_banded_csd": averages["legacy_xyz"],
        "fixture_oms_identity_xyz_fft": composed_base, "fixture_oms_fixed_xyz_fft": composed_fixed,
    }, {
        "shape": list(first_base.shape), "fft_psd_factor": spectrum.fft_psd_factor,
        "actual_two_day_sample_count": len(time), "ensemble_groups": cfg["ensemble_groups"],
        "full_fft_projection_relative_error": operator_error,
        "false_post_tdi_modulation_relative_error": mismatch,
        "finite_window_moment_checks": mc,
        "stationary_link_to_legacy_xyz_banded_csd_relative_error": p5_bridge,
        "fixed_vs_identity_exact_probe_covariance_relative_change": relative(fixed_cov, base_cov),
        "fixture_replacement_relative_error": closure,
        "p5_fixture_oms_replacement_amplitude_scale": float(ratio),
    }


def main():
    from Triangle.Orbit import Orbit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    cfg = json.loads(CHECK.read_bytes())
    plan, frequency, _ = read_contract(ROOT, PLAN)
    if digest(PLAN) != cfg["p6_1_sha256"]:
        raise ValueError("P6.1 protocol changed")
    where = SIM / "OrbitData/TaijiEqualArmOrbit"
    for p, checksum in cfg["orbit_sha256"].items():
        if digest(where / p) != checksum:
            raise ValueError(f"Changed equal-arm orbit input: {p}")
    for p, checksum in cfg["triangle_sha256"].items():
        if digest(SIM / p) != checksum:
            raise ValueError(f"Changed Triangle implementation: {p}")
    orbit = Orbit(OrbitDir=str(where), tstart=0, pn_order=0)
    cfg["orbit"] = orbit
    window = json.loads(verify_file(ROOT, plan["sources"]["windows"]).read_bytes())
    layout = tdcii_window(window, plan["observation"]["preset"], 3e9, 299792458.)
    np.testing.assert_array_equal(layout["frequency_grid_hz"][layout["rfft_bin_indices"]], frequency)
    plane = (layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"]
    noise = [row for row in build_registry(plan)["observations"] if row["role"] == "noise_diagnostics"]
    # Independent engineering streams reserve the P6.1 noise diagnostic groups for P6.3.
    for row in noise:
        row["stream_keys"]["OMS"] = {
            link: [cfg["engineering_namespace"], *key[1:]] for link, key in row["stream_keys"]["OMS"].items()
        }
    scenario = plan["modulation"]["scenarios"]["fixed"]
    keys = noise[0]["stream_keys"]["OMS"]
    amplitude = plan["fixed_registered_points"][0][1] * 1e-12
    shorts = [check_short(orbit, cfg, scenario, keys, amplitude, t, cfg["short_samples"])
              for t in (cfg["short_start_tcb_s"], cfg["cross_day_start_tcb_s"])]
    fixture = args.cohort / cfg["fixture"]["path"]
    if digest(fixture) != cfg["fixture"]["sha256"]:
        raise ValueError("P5 validation input fingerprint mismatch")
    driver = OMSLinkTDI.from_orbit(orbit, plane.ravel(), layout["cadence_s"])
    arrays, summary = check_full(driver, cfg, plan, noise, layout, fixture)
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "probes.npz"
    np.savez_compressed(archive, **arrays)
    report = {"status": "p6_2_oms_link_injection_passed", "config_sha256": digest(CHECK),
              "module_sha256": digest(ROOT / "src/sgwb_diffusion/physics/tdcii_oms.py"),
              "driver_sha256": digest(Path(__file__)),
              "probe_archive_sha256": digest(archive), "short_checks": shorts,
              "full_checks": summary, "unit_envelope_bitwise_equal": True,
              "p5_locked_archive_read": False, "python": platform.python_version(),
              "numpy": np.__version__, "platform": platform.platform(),
              "wall_seconds": perf_counter() - start}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
