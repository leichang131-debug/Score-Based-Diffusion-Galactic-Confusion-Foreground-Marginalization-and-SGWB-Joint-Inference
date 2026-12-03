#!/usr/bin/env python3
"""Generate a fresh off-anchor TDC II G/P engineering pair and verify its adapters."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import runpy
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ROUTE_A = Path(__file__).resolve().parent.parent / "route-a"
sys.path[:0] = [str(ROOT / "src"), str(ROUTE_A)]

CONFIG = ROOT / "configs/research/route-b/tdcii-p5-fresh-pair.json"
HANDOFF = ROOT / "results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"
CALIBRATION = ROOT / "results/research/route-a/p2-tdcii-calibration/controlled.json"
PAIR_CONFIG = ROOT / "configs/research/route-a/tdcii-p2-paired.json"
ENGINE_CONFIG = ROOT / "configs/research/route-a/tdcii-p2-convergence.json"
COMPONENTS = ("ACC", "OMS", "AST", "SW")


def fingerprint(path):
    content = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            content.update(block)
    return content.hexdigest()


def read(path, expected=None):
    if expected is not None and fingerprint(path) != expected:
        raise ValueError(f"Input SHA-256 mismatch: {path.name}")
    return json.loads(path.read_text())


def record(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def relative(actual, expected, limit, label):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all() or not np.any(expected):
        raise ValueError(f"Invalid arrays: {label}")
    err = float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
    if err > limit:
        raise ValueError(f"{label}: relative error {err} exceeds {limit}")
    return err


def frozen_context(cfg, handoff):
    obs = handoff["observation"]
    paths = tuple(ROOT / obs["paths"][name] for name in ("matrix", "engineering_fixture", "band_cache"))
    hashes = obs["fingerprints"]
    for path, key in zip(paths, ("matrix", "fixture", "cache")):
        if fingerprint(path) != hashes[f"expected_{key}_sha256"]:
            raise ValueError(f"Wrong response context: {path}")
    if any(cfg[key] != obs["scope"][key] for key in ("geometry", "preset")):
        raise ValueError("Generator scope disagrees with the handoff")
    return paths, hashes


def generate(cfg, handoff, out):
    from verify_tdcii_p2_pilot import SIMULATOR, frozen_inputs
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.data.checkpoint import atomic_npz
    from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
    from sgwb_diffusion.data.tdcii_windows import tdcii_window
    from sgwb_diffusion.physics.foreground import source_amplitude_weights
    from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
    from sgwb_diffusion.physics.tdcii_pair import complex_unit_draws, sample_foreground_pair
    from sgwb_diffusion.physics.tdcii_population import source_phases
    from sgwb_diffusion.physics.tdcii_sgwb import POLARIZATION_AVERAGE_TO_SUM

    start = perf_counter()
    paths, hashes = frozen_context(cfg, handoff)
    convergence = ROOT / cfg["convergence_archive_path"]
    if fingerprint(convergence) != cfg["convergence_archive_sha256"]:
        raise ValueError("Wrong source convergence archive")
    calibrated = read(CALIBRATION, cfg["calibration_sha256"])
    engine = read(ENGINE_CONFIG, cfg["foreground_engine_config_sha256"])["spectral_engine"]
    pair = read(PAIR_CONFIG, cfg["paired_component_config_sha256"])
    if len(set(pair["streams"].values())) != 6:
        raise ValueError("Expected six separate component streams")
    old_ensemble_root = read(PAIR_CONFIG.with_name("tdcii-p2-ensemble.json"))["root_seed"]
    if cfg["root_seed"] in (pair["root_seed"], old_ensemble_root, *handoff["cohorts"]["namespaces"].values()):
        raise ValueError("P5 engineering seed overlaps an earlier draw or a future cohort")
    pair.update(root_seed=cfg["root_seed"], realization=cfg["realization"])
    helpers = runpy.run_path(str(ROUTE_A / "run-tdcii-p2-paired.py"))
    pilot, p2, inputs, catalogue, _ = frozen_inputs(ROOT / cfg["bright_map_path"])
    detector = read(ROOT / p2["detector_contract"])
    windows = read(ROOT / p2["window_contract"])
    if read(ROOT / p2["likelihood_smoke_contract"])["sgwb_response_multiplier"] != POLARIZATION_AVERAGE_TO_SUM:
        raise ValueError("Wrong SGWB polarization convention")
    layout = tdcii_window(windows, cfg["preset"], detector["static_fd"]["nominal_arm_length_m"], C)
    plane = (layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"]
    times = plane.ravel()
    bins = layout["rfft_bin_indices"]
    f = layout["frequency_grid_hz"][bins]
    if len(plane) != 2 or np.any(np.diff(bins) != 1) or np.any(np.diff(times) != layout["cadence_s"]):
        raise ValueError("Expected the registered two-day contiguous TCB/FFT grid")
    geo = cfg["geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geo]["orbit_subdirectory"]
    for root, manifest in ((orbit_dir, calibrated["orbit_sha256"]), (SIMULATOR, calibrated["triangle_source_sha256"])):
        for relative_path, digest in manifest.items():
            if fingerprint(root / relative_path) != digest:
                raise ValueError(f"Changed Triangle input: {relative_path}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geo]["pn_order"])
    links = xyz2_p_strings()

    def response(grid, sparse):
        return TDIFlyGB(orbit, links, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    contract = handoff["parameter_contract"]
    theta = np.asarray(cfg["theta_code"])
    bounds = np.asarray(contract["bounds_code"])
    if theta.shape != (10,) or not np.all((bounds[:, 0] < theta) & (theta < bounds[:, 1])):
        raise ValueError("Fresh injection must be inside the registered local domain")
    with np.load(convergence, allow_pickle=False) as bank, np.load(paths[2], allow_pickle=False) as cache:
        row_ids = bank["recommended_guarded_row_ids"]
        source_hash = array_sha(row_ids.astype("<i8"))
        if source_hash != cache["source_rows_sha256"].item():
            raise ValueError("Frozen response cache is for a different source pool")
        edges = cache["band_edges_hz"]
        band_ids = cache["populated_band_indices"]
        power = bank["recommended_uncut_band_power"]
        np.testing.assert_array_equal(power[band_ids], cache["uncut_catalogue_power"])
        np.testing.assert_array_equal(f, cache["frequency_hz"])
        np.testing.assert_array_equal(f, bank["frequency_hz"])
        np.testing.assert_array_equal(plane[:, 0], cache["day_start_tcb_s"])
        factor = cache["fft_psd_factor"].item()
        h0, f0 = cache["hubble_si"].item(), cache["reference_frequency_hz"].item()
        weights = controlled_band_weights(theta[2:6], edges, power, calibrated["parameter_box_code"], h0, f0)
        expected_cov = np.einsum("b,bdfij->dfij", weights[band_ids]**2, cache["band_csd_fft"])
    with np.load(paths[1], allow_pickle=False) as frozen:
        np.testing.assert_array_equal(plane, frozen["time_tcb_s"])
        np.testing.assert_array_equal(contract["names"], frozen["parameter_names"])
        if np.any(np.all(theta == frozen["theta"], axis=1)):
            raise ValueError("P5.3 truth coincides with a frozen P2/P3 truth")

    rows = catalogue[row_ids].copy()
    rows[:, 0] *= source_amplitude_weights(rows[:, 1], edges, weights)
    rows[:, 5] = 0
    phase = np.exp(1j * source_phases(row_ids, *helpers["seed_for"](pair, "foreground_P")))
    amplitude = complex_unit_draws(helpers["generator"](pair, "foreground_G"), len(rows))
    probes = np.asarray(cfg["probe_bin_positions"])
    begin = perf_counter()
    g, p, cov, probe_cov, probe_pseudo, g_probe_cov, g_probe_pseudo = sample_foreground_pair(
        response, layout, times, rows, phase, amplitude, engine, probes,
    )
    foreground_seconds = perf_counter() - begin
    limit = cfg["relative_reference_covariance_max"]
    cov_error = relative(cov, expected_cov, limit, "off-anchor FFT covariance vs A-matched band cache")
    probe_error = relative(g_probe_cov, probe_cov, limit, "paired probe covariance")
    pseudo_error = float(np.max(np.abs(g_probe_pseudo-probe_pseudo)) / np.max(np.abs(probe_cov)))
    if not np.isfinite(pseudo_error) or pseudo_error > limit:
        raise ValueError("Pair probe pseudo-covariance mismatch")
    print("Fused Triangle source response and cache check passed", flush=True)

    shared_raw, shared_fft, _, _, physical_psd = helpers["common_draws"](pair, orbit, times, theta, layout, h0)
    summed = tdcii_spectra(sum(shared_raw.values()), layout)
    np.testing.assert_array_equal(summed.frequency, f)
    np.testing.assert_equal(summed.fft_psd_factor, factor)
    shared = np.stack([shared_fft[label].fft_xyz for label in COMPONENTS])
    total_g, total_p = summed.fft_xyz + g, summed.fft_xyz + p
    closure_max = cfg["relative_fft_closure_max"]
    closure = {
        "common_time_to_FFT": relative(shared.sum(axis=0), summed.fft_xyz, closure_max, "shared FFT"),
        "G": relative(g + shared.sum(axis=0), total_g, closure_max, "G FFT closure"),
        "P": relative(p + shared.sum(axis=0), total_p, closure_max, "P FFT closure"),
        "G_minus_P": relative(total_g-total_p, g-p, closure_max, "G/P foreground difference"),
    }
    arrays = {
        "schema_version": 1, "realization_id": cfg["realization_id"], "seed_namespace": cfg["root_seed"],
        "role": cfg["role"], "geometry": geo, "preset": cfg["preset"], "theta": theta,
        "parameter_names": np.array(contract["names"]), "frequency": f, "time_tcb_s": plane,
        "fft_psd_factor": factor, "matrix_sha256": hashes["expected_matrix_sha256"],
        "cache_sha256": hashes["expected_cache_sha256"], "reference_fixture_sha256": hashes["expected_fixture_sha256"],
        "source_rows_sha256": source_hash, "G_fft_xyz": total_g, "P_fft_xyz": total_p,
        "foreground_G_fft_xyz": g, "foreground_P_fft_xyz": p, "shared_component_names": np.array(COMPONENTS),
        "shared_component_fft_xyz": shared, "shared_component_time_xyz": np.stack([shared_raw[k] for k in COMPONENTS]),
        "foreground_csd_star_at_truth": cov, "probe_covariance": probe_cov, "probe_pseudocovariance": probe_pseudo,
    }
    out.mkdir(parents=True, exist_ok=False)
    artifact = out / "observation.npz"
    atomic_npz(artifact, **arrays)
    with np.load(artifact, allow_pickle=False) as saved:
        for k, value in arrays.items():
            np.testing.assert_array_equal(saved[k], value)
    report = {
        "phase": cfg["phase"], "result": "pass_fresh_generation", "role": cfg["role"],
        "realization_id": cfg["realization_id"], "configuration_sha256": fingerprint(CONFIG),
        "observation_sha256": fingerprint(artifact), "theta_code": theta.tolist(),
        "parent_context_sha256": hashes, "source_count": len(rows), "source_rows_sha256": source_hash,
        "official_catalogue_sha256": calibrated["catalogue_sha256"]["full"], "orbit_sha256": calibrated["orbit_sha256"],
        "triangle_source_sha256": calibrated["triangle_source_sha256"],
        "array_sha256": {k: array_sha(v) for k, v in arrays.items()},
        "seed_sequences": {k: helpers["seed_for"](pair, k) for k in pair["streams"]},
        "source_phase_seed_suffix": "original catalogue row ID",
        "source_guard_each_edge_hz": read(paths[0])["scope"]["source_guard_each_edge_hz"],
        "frequency_hz": [float(f[0]), float(f[-1])], "cadence_s": layout["cadence_s"],
        "day_starts_tcb_s": plane[:, 0].tolist(), "fft_psd_factor": factor, "fft_shape_per_law": list(total_g.shape),
        "sgwb_polarization_average_to_sum": POLARIZATION_AVERAGE_TO_SUM,
        "separate_polarization_oracle": physical_psd, "closure_relative_peak": closure,
        "off_anchor_covariance_relative_peak": cov_error, "probe_covariance_relative_peak": probe_error,
        "probe_pseudo_relative_in_covariance_units": pseudo_error,
        "timing_seconds": {"foreground": foreground_seconds, "whole_run": perf_counter()-start},
        "host": {"system": platform.system(), "architecture": platform.machine(), "numpy": np.__version__},
    }
    record(out / "generation.json", report)
    print(report["result"], flush=True)


def require_failure(action, match):
    try:
        action()
    except ValueError as error:
        if match not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection: {match}")


def verify(cfg, handoff, out):
    import tempfile

    import jax
    from sgwb_diffusion.data.checkpoint import atomic_npz
    from sgwb_diffusion.data.route_b_features import unpack_xyz
    from sgwb_diffusion.data.route_b_whitening import FixedWhitening
    from sgwb_diffusion.data.tdcii_paired_observation import load_tdcii_paired_observation
    from sgwb_diffusion.inference.route_b_target import RouteBTarget
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_fresh_tdcii_route_b_reference
    from sgwb_diffusion.models.residual_score import zero_residual
    from sgwb_diffusion.models.residual_training import prepare_target_dsm_example
    from sgwb_diffusion.models.vp import VPSchedule
    from sgwb_diffusion.physics.parameters import ParameterContract

    jax.config.update("jax_enable_x64", True)
    paths, hashes = frozen_context(cfg, handoff)
    artifact = out / "observation.npz"
    generation = read(out / "generation.json")
    observation_sha = generation["observation_sha256"]
    if (generation["configuration_sha256"] != fingerprint(CONFIG)
            or generation["result"] != "pass_fresh_generation"
            or generation["realization_id"] != cfg["realization_id"]
            or generation["parent_context_sha256"] != hashes):
        raise ValueError("Observation generation receipt does not match the registration")
    provenance = dict(expected_role=cfg["role"], expected_seed_namespace=cfg["root_seed"])
    identifiers = dict(**hashes, expected_observation_sha256=observation_sha, **provenance)
    identity = cfg["realization_id"]

    gc, reference = load_fresh_tdcii_route_b_reference(*paths, artifact, identity, "G", **identifiers)
    pc, reference_p = load_fresh_tdcii_route_b_reference(*paths, artifact, identity, "P", **identifiers)
    if (gc["role"] != cfg["role"] or gc["seed_namespace"] != cfg["root_seed"]
            or reference.data_shape != tuple(handoff["observation"]["scope"]["block_shape"])):
        raise ValueError("Wrong realization role, namespace or shape")
    theta = np.asarray(cfg["theta_code"])
    np.testing.assert_array_equal(gc["parameters_true"], theta)
    np.testing.assert_array_equal(pc["parameters_true"], theta)

    fft_checks = {}
    with np.load(artifact, allow_pickle=False) as data, np.load(paths[1], allow_pickle=False) as previous:
        if {key: array_sha(data[key]) for key in data.files} != generation["array_sha256"]:
            raise ValueError("One or more generated arrays do not match their hashes")
        for law, case in (("G", gc), ("P", pc)):
            expected = data[f"{law}_fft_xyz"]
            np.testing.assert_array_equal(unpack_xyz(case["data/packed_xyz"]), expected)
            np.testing.assert_array_equal(case["data/obs_csd_star"],
                                          expected.conj()[..., :, None] * expected[..., None, :])
            if np.any(np.all(previous["controlled_fft_xyz"] == expected, axis=(-3, -2, -1))):
                raise ValueError("New observation reuses a frozen observation")
        raw = data["shared_component_time_xyz"]
        shared = data["shared_component_fft_xyz"]
        # Independent Hann construction and direct FFT on the common time streams.
        n = handoff["observation"]["fft_samples"]
        dt = handoff["observation"]["cadence_seconds"]
        indices = np.rint(data["frequency"] * (n * dt)).astype(int)
        crop = (raw.shape[2] - n) // 2
        window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
        cut = raw[:, :, crop:crop+n]
        fft = np.fft.rfft((cut - cut.mean(axis=2, keepdims=True)) * window[None, None, :, None], axis=2)
        fft_checks["independent_common_fft_relative_peak"] = relative(
            fft[:, :, indices], shared, cfg["relative_fft_closure_max"], "Independent Hann FFT")
        factor_err = abs(float(window @ window / (2 * dt)) - gc["fft_psd_factor"])
        if factor_err > 1e-11:
            raise ValueError("Independent Hann normalization disagrees with the archive")
        fft_checks["independent_fft_factor_absolute_error"] = factor_err
        for label, fft in zip(COMPONENTS, shared):
            if np.any(np.all(previous["controlled_shared_component_fft_xyz"] == fft, axis=(-3, -2, -1))):
                raise ValueError(f"New {label} reuses a frozen common draw")
        # These controls have valid new fingerprints. They exercise the
        # archive and context checks independently of its byte hash.
        with tempfile.TemporaryDirectory() as directory:
            spoof = Path(directory) / "altered.npz"
            member = {key: data[key] for key in (
                "schema_version", "realization_id", "theta", "parameter_names", "frequency", "time_tcb_s",
                "G_fft_xyz", "P_fft_xyz", "foreground_G_fft_xyz", "foreground_P_fft_xyz",
                "shared_component_names", "shared_component_fft_xyz", "fft_psd_factor", "geometry", "preset",
                "source_rows_sha256", "cache_sha256", "reference_fixture_sha256", "matrix_sha256",
                "seed_namespace", "role")}

            def reject_archive(payload, expected_error):
                atomic_npz(spoof, **payload)
                require_failure(lambda: load_fresh_tdcii_route_b_reference(
                    *paths, spoof, identity, "G", **hashes, **provenance,
                    expected_observation_sha256=fingerprint(spoof)), expected_error)

            reject_archive({**member, "fft_psd_factor": member["fft_psd_factor"] * 2}, "frozen response/cache")
            reject_archive({**member, "time_tcb_s": member["time_tcb_s"] + 5}, "frozen response/cache")
            reject_archive({**member, "source_rows_sha256": "0" * 64}, "frozen response/cache")
            reject_archive({key: value for key, value in member.items() if key != "P_fft_xyz"},
                           "Incomplete TDC II paired observation")
            wrong_p = member["P_fft_xyz"].copy()
            wrong_p[0, 0, 0] = np.nan
            reject_archive({**member, "P_fft_xyz": wrong_p}, "Invalid G/P or shared component FFT")
            reject_archive({**member, "P_fft_xyz": 2 * member["P_fft_xyz"]}, "component closure failed")
            reject_archive({**member, "shared_component_names": member["shared_component_names"][::-1]},
                           "Invalid G/P or shared component FFT")
            reject_archive({**member, "role": "train"}, "role or random namespace")
            reject_archive({**member, "seed_namespace": handoff["cohorts"]["namespaces"]["train"]},
                           "role or random namespace")
    for case_id, law, hash_value, error in (
        ("unregistered", "G", observation_sha, "Unregistered"),
        (identity, "Q", observation_sha, "foreground law"),
        (identity, "G", "0" * 64, "SHA-256 mismatch"),
    ):
        require_failure(lambda: load_tdcii_paired_observation(
            artifact, case_id, law, expected_sha256=hash_value, **provenance), error)
    for role in handoff["cohorts"]["namespaces"]:
        require_failure(lambda: load_tdcii_paired_observation(
            artifact, identity, "P", expected_sha256=observation_sha, expected_role=role,
            expected_seed_namespace=handoff["cohorts"]["namespaces"][role]), "role or random namespace")

    schedule = VPSchedule(**handoff["vp_schedule"])
    parameters = ParameterContract.load(ROOT / "configs/research/shared/parameters.json")
    # Engineering geometry-dependent map. Physical P5.4 will fit its own map
    # using independent training realizations only.
    white = FixedWhitening(np.linalg.solve(np.linalg.cholesky(reference.conditioned_covariance(theta)),
                                           CHANNEL_BASIS), np.zeros(reference.data_shape), reference.data_shape)
    settings = FlowSettings(terminal_time=0.1, rtol=1e-10, state_atol=1e-12, integral_atol=1e-12)
    rows = {}
    for law, case, ref in (("G", gc, reference), ("P", pc, reference_p)):
        terminal = None

        def exact_endpoint(point, x, t):
            return terminal.evaluate(x, t).logpdf

        target = RouteBTarget.from_tdcii_paired(
            *paths, artifact, identity, law, whitening=white, parameters=parameters, schedule=schedule,
            settings=settings, bind_residual=lambda q: zero_residual, terminal_logpdf=exact_endpoint,
            **identifiers,
        )
        np.testing.assert_array_equal(target.parameters.injection, theta)
        np.testing.assert_array_equal(target.parameters.prior_bounds, ref.prior_bounds)
        np.testing.assert_array_equal(target.initial_state, white.apply(case["data/packed_xyz"]))
        noise = np.random.Generator(np.random.PCG64(2605302)).normal(size=target.initial_state.shape)
        report_rows = {}
        for tag, candidate in (("fresh_injection", theta), ("interior_sentinel", ref.prior_bounds.mean(axis=1))):
            terminal = ref.prepare(candidate, schedule, whitening=white).gaussian
            prepared = target.prepare_reference(candidate)
            for t in cfg["vp_times"]:
                xt, time, condition, score, sigma, eps = prepare_target_dsm_example(target, candidate, noise, t)
                np.testing.assert_equal(time, t)
                np.testing.assert_array_equal(condition, target.parameters.code_to_network(candidate))
                np.testing.assert_array_equal(xt, schedule.perturb(target.initial_state, noise, t))
                np.testing.assert_array_equal(eps, noise)
                np.testing.assert_equal(sigma, np.sqrt(schedule.coefficients(t).noise_variance))
                np.testing.assert_array_equal(score, prepared.evaluate(xt, t).score)
                if not np.isfinite(score).all():
                    raise ValueError("Nonfinite DSM score")
            result = target.evaluate(candidate)
            native = float(ref.route_a_observed_loglike(candidate))
            errors = {"zero_residual_abs_log_r": abs(result.log_r),
                      "raw_density_vs_complex_A_matched": abs(result.log_g-native)}
            if max(errors.values()) > cfg["gaussian_logpdf_absolute_max"]:
                raise ValueError("Fresh TDC II normalized likelihood identity failed")
            report_rows[tag] = {"theta_code": candidate.tolist(), "log_g": result.log_g,
                                "log_b": result.log_b, "log_r": result.log_r,
                                "raw_A_matched_logpdf": native, "nfe": result.flow.nfe, **errors}
        rows[law] = report_rows

    if any(rows["G"][key]["log_g"] == rows["P"][key]["log_g"] for key in rows["G"]):
        raise ValueError("Paired likelihood calls unexpectedly used the same observation")
    # G and P must use the same stable covariance at identical parameters.
    np.testing.assert_array_equal(reference.conditioned_covariance(theta),
                                  reference_p.conditioned_covariance(theta))
    record(out / "verification.json", {
        "phase": cfg["phase"], "result": "pass_new_observation_and_adapters",
        "configuration_sha256": fingerprint(CONFIG), "observation_sha256": observation_sha,
        "code_sha256": {
            str(path.relative_to(ROOT)): fingerprint(path) for path in (
                Path(__file__).resolve(), ROUTE_A / "run-tdcii-p2-paired.py",
                ROOT / "src/sgwb_diffusion/data/tdcii_paired_observation.py",
                ROOT / "src/sgwb_diffusion/physics/tdcii_pair.py",
                ROOT / "src/sgwb_diffusion/physics/tdcii_population.py",
                ROOT / "src/sgwb_diffusion/data/tdcii_preprocessing.py",
                ROOT / "src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py",
                ROOT / "src/sgwb_diffusion/inference/route_b_target.py",
            )
        },
        "realization_id": identity, "response_context_hashes": hashes, "raw_fft_and_packed_identity": True,
        "verified_fresh_vs_frozen": ["G", "P", *COMPONENTS], "fft_checks": fft_checks,
        "model_shape": list(reference.data_shape), "whitening_sha256": white.fingerprint,
        "whitening_role": "engineering fixed map from modeled A-matched covariance at the injection",
        "dsm_example_count": len(rows) * len(cfg["vp_times"]) * 2,
        "checked_archive_provenance": provenance,
        "passed_negative_controls": [
            "wrong realization ID", "wrong G/P law", "wrong archive hash",
            "incompatible FFT factor with valid archive hash", "shifted observation timestamps",
            "wrong source pool fingerprint", "missing opposite-law observation",
            "nonfinite opposite-law observation", "failed G/P component closure",
            "swapped component names", "wrong archive role", "wrong archive seed namespace",
            "engineering archive excluded from each of train, validation and locked test",
        ],
        "likelihood": rows,
    })
    print("P5-TDCII.3 PASS: fresh pair loaded by ID, DSM and normalized likelihood verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(CONFIG)
    handoff = read(HANDOFF, cfg["handoff_sha256"])
    action = generate if args.command == "generate" else verify
    action(cfg, handoff, args.run_dir)


if __name__ == "__main__":
    main()
