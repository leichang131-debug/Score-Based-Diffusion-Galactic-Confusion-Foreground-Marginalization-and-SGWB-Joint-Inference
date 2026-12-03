#!/usr/bin/env python3
"""Build and freeze the split-isolated two-day Route B physical pilot."""

import argparse
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRESH = runpy.run_path(str(HERE / "run-tdcii-p5-fresh-pair.py"))
read, record, fingerprint, array_sha = (FRESH[name] for name in ("read", "record", "fingerprint", "array_sha"))
CONFIG = ROOT / "configs/research/route-b/tdcii-p5-cohort.json"
SPLITS = ("train", "validation", "locked_test")
COMPONENTS = FRESH["COMPONENTS"]


def inputs():
    cfg = read(CONFIG)
    fresh = read(FRESH["CONFIG"], cfg["fresh_pair_config_sha256"])
    source = read(ROOT / "results/research/route-b/p5-tdcii-fresh-pair-followup/verification.json",
                  cfg["fresh_pair_acceptance_sha256"])
    handoff = read(FRESH["HANDOFF"], fresh["handoff_sha256"])
    if (source["result"] != "pass_new_observation_and_adapters"
            or source["configuration_sha256"] != cfg["fresh_pair_config_sha256"]
            or cfg["seed_namespaces"] != handoff["cohorts"]["namespaces"]
            or set(cfg["counts"]) != set(SPLITS)
            or [cfg["counts"][split] for split in SPLITS[:2]] != handoff["cohorts"]["pilot_train_validation_target_counts"]
            or cfg["counts"]["locked_test"] < 1
            or fresh["root_seed"] in cfg["seed_namespaces"].values()):
        raise ValueError("P5.4 registration disagrees with the P5.3 or P4 handoff")
    paths, hashes = FRESH["frozen_context"](fresh, handoff)
    return cfg, fresh, handoff, paths, hashes


def generate(split, destination):
    from verify_tdcii_p2_pilot import SIMULATOR, frozen_inputs
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.data.checkpoint import atomic_npz
    from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
    from sgwb_diffusion.data.tdcii_windows import tdcii_window
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.physics.foreground import source_amplitude_weights
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_ensemble import population_ensemble, rng_for
    from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
    from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
    from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

    start = perf_counter()
    cfg, fresh, handoff, paths, hashes = inputs()
    namespace = cfg["seed_namespaces"][split]
    count = cfg["counts"][split]
    convergence = ROOT / fresh["convergence_archive_path"]
    if fingerprint(convergence) != fresh["convergence_archive_sha256"]:
        raise ValueError("Wrong source convergence archive")
    calibration = read(FRESH["CALIBRATION"], fresh["calibration_sha256"])
    engine = read(FRESH["ENGINE_CONFIG"], fresh["foreground_engine_config_sha256"])["spectral_engine"]
    pair = read(FRESH["PAIR_CONFIG"], fresh["paired_component_config_sha256"])
    pilot, p2, source_inputs, catalogue, _ = frozen_inputs(ROOT / fresh["bright_map_path"])
    detector = read(ROOT / p2["detector_contract"])
    layout = tdcii_window(read(ROOT / p2["window_contract"]), fresh["preset"],
                          detector["static_fd"]["nominal_arm_length_m"], C)
    plane = (layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"]
    times = plane.ravel()
    f = layout["frequency_grid_hz"][layout["rfft_bin_indices"]]
    orbit_dir = SIMULATOR / "OrbitData" / source_inputs["configurations"][fresh["geometry"]]["orbit_subdirectory"]
    for directory, mapping in ((orbit_dir, calibration["orbit_sha256"]),
                               (SIMULATOR, calibration["triangle_source_sha256"])):
        for name, digest in mapping.items():
            if fingerprint(directory / name) != digest:
                raise ValueError(f"Changed Triangle input: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][fresh["geometry"]]["pn_order"])
    links = xyz2_p_strings()

    def make(grid, sparse):
        return TDIFlyGB(orbit, links, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    with np.load(convergence, allow_pickle=False) as source, np.load(paths[2], allow_pickle=False) as cache:
        row_ids = source["recommended_guarded_row_ids"]
        source_hash = array_sha(row_ids.astype("<i8"))
        if source_hash != cache["source_rows_sha256"].item():
            raise ValueError("Source pool differs from A-matched cache")
        edges, active = cache["band_edges_hz"], cache["populated_band_indices"]
        power, blocks = source["recommended_uncut_band_power"], cache["band_csd_fft"]
        np.testing.assert_array_equal(power[active], cache["uncut_catalogue_power"])
        np.testing.assert_array_equal(f, cache["frequency_hz"])
        np.testing.assert_array_equal(plane[:, 0], cache["day_start_tcb_s"])
        factor = cache["fft_psd_factor"].item()
        h0, f0 = cache["hubble_si"].item(), cache["reference_frequency_hz"].item()
    with np.load(paths[1], allow_pickle=False) as reference:
        np.testing.assert_array_equal(plane, reference["time_tcb_s"])
        np.testing.assert_array_equal(f, reference["frequency"])

    parameter_contract = handoff["parameter_contract"]
    lower, upper = np.asarray(parameter_contract["bounds_code"]).T
    streams = {**pair["streams"], "theta": cfg["theta_stream"]}
    if len(set(streams.values())) != 7:
        raise ValueError("The seven per-realization streams must be distinct")
    ids = range(cfg["first_index"], cfg["first_index"] + count)
    seeds = [{key: (namespace, stream, 0, i) for key, stream in streams.items()} for i in ids]
    truths = np.stack([rng_for(*row["theta"]).uniform(lower, upper) for row in seeds])
    rows = catalogue[row_ids].copy()
    rows[:, 5] = 0.
    bands = np.asarray([controlled_band_weights(t[2:6], edges, power, calibration["parameter_box_code"], h0, f0)
                        for t in truths])
    source_weights = np.stack([source_amplitude_weights(rows[:, 1], edges, weights) for weights in bands])
    expected_cov = np.einsum("ib,bdfjk->idfjk", bands[:, active]**2, blocks)
    foreground, cov, _ = population_ensemble(
        make, rows, source_weights, layout, times, engine,
        [[(row["foreground_P"], row["foreground_G"])] for row in seeds],
        np.empty(0, dtype=np.int64),
    )
    foreground = foreground[:, :, 0]
    errors = [FRESH["relative"](actual, expected, fresh["relative_reference_covariance_max"],
                               "fresh cohort covariance") for actual, expected in zip(cov, expected_cov)]
    print(f"{split}: {count} independent foreground pairs, cache agreement {max(errors):.3g}", flush=True)

    # Same fixed TCB midpoint and polarization convention as the P5.3 input.
    nf, dt = len(times), layout["cadence_s"]
    positive = np.fft.rfftfreq(nf, d=dt)[1:-1]
    quadrature = pair["sky_quadrature"]
    nodes, weights = np.polynomial.legendre.leggauss(quadrature["latitude_nodes"])
    nlong = quadrature["longitude_nodes"]
    sky = [(2*np.pi*i/nlong, np.arcsin(x), w/(2*nlong))
           for i in range(nlong) for x, w in zip(nodes, weights)]
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit, times[0], nf*dt), positive, sky)

    destination.mkdir(parents=True, exist_ok=False, mode=0o700 if split == "locked_test" else 0o755)
    records, signatures = [], set()
    for j, (i, theta, stream_keys) in enumerate(zip(ids, truths, seeds)):
        _, ast, sw = spectrum_components(positive, theta)
        psds = (tables["acc_transfer"]*(theta[0]*1e-15)**2, tables["oms_transfer"]*(theta[1]*1e-12)**2,
                sgwb_xyz_psd(positive, ast, tables["response"], h0),
                sgwb_xyz_psd(positive, sw, tables["response"], h0))
        frames = [tdcii_spectra(draw_stationary_xyz(rng_for(*stream_keys[label]), psd, nf, dt)
                                .reshape(*plane.shape, 3), layout) for label, psd in zip(COMPONENTS, psds)]
        if any(x.fft_psd_factor != factor or not np.array_equal(x.frequency, f) for x in frames):
            raise ValueError("Shared component FFT does not match cohort coordinates")
        shared = np.stack([x.fft_xyz for x in frames])
        g, p = foreground[:, j]
        common = shared.sum(axis=0)
        total_g, total_p = g + common, p + common
        closure = FRESH["relative"](total_g-total_p, g-p, fresh["relative_fft_closure_max"], "G/P closure")
        products = {"G": array_sha(total_g), "P": array_sha(total_p),
                    **{name: array_sha(x) for name, x in zip(COMPONENTS, shared)},
                    "foreground_G": array_sha(g), "foreground_P": array_sha(p)}
        if len(set(products.values())) != len(products) or signatures.intersection(products.values()):
            raise ValueError("Repeated FFT realization or component")
        signatures.update(products.values())
        identity = f"tdcii-{split}-{i:06d}"
        name = identity + ".npz"
        atomic_npz(destination / name, schema_version=1, realization_id=identity, seed_namespace=namespace,
                   role=split, geometry=fresh["geometry"], preset=fresh["preset"], theta=theta,
                   parameter_names=np.array(parameter_contract["names"]), time_tcb_s=plane, frequency=f,
                   fft_psd_factor=factor, matrix_sha256=hashes["expected_matrix_sha256"],
                   cache_sha256=hashes["expected_cache_sha256"],
                   reference_fixture_sha256=hashes["expected_fixture_sha256"], source_rows_sha256=source_hash,
                   G_fft_xyz=total_g, P_fft_xyz=total_p, foreground_G_fft_xyz=g, foreground_P_fft_xyz=p,
                   shared_component_names=np.array(COMPONENTS), shared_component_fft_xyz=shared)
        records.append({"id": identity, "split": split, "index": i, "archive": name,
                        "sha256": fingerprint(destination / name), "streams": stream_keys, "fft_sha256": products,
                        "cache_relative_peak": errors[j], "paired_closure_relative_peak": closure})
    receipt = {"schema_version": 1, "split": split, "count": len(records), "seed_namespace": namespace,
               "matrix_config_sha256": fingerprint(CONFIG), "program_sha256": fingerprint(Path(__file__)),
               "source_rows": len(row_ids), "source_rows_sha256": source_hash, "reference_context_sha256": hashes,
               "observations": records}
    manifest_file = destination / "manifest.json"
    record(manifest_file, receipt)
    if split == "locked_test":
        manifest_file.chmod(0o600)
    print(f"{split}: wrote {len(records)} paired observations in {perf_counter()-start:.1f} s", flush=True)


def registered_archives(root, cfg, hashes, fresh):
    """Check all registrations and hashes while exposing only fit rows to the fitter."""
    fit_rows, identities, random_keys, fft_hashes = [], set(), set(), set()
    max_cache, max_closure = 0., 0.
    commitments = {}
    pair_streams = read(FRESH["PAIR_CONFIG"], fresh["paired_component_config_sha256"])["streams"]
    streams = {**pair_streams, "theta": cfg["theta_stream"]}
    for split in SPLITS:
        directory = root / split
        manifest_path = directory / "manifest.json"
        receipt = read(manifest_path)
        rows = receipt["observations"]
        namespace = cfg["seed_namespaces"][split]
        if (receipt["split"] != split or len(rows) != cfg["counts"][split] or receipt["count"] != len(rows)
                or receipt["matrix_config_sha256"] != fingerprint(CONFIG)
                or receipt["reference_context_sha256"] != hashes or receipt["seed_namespace"] != namespace):
            raise ValueError(f"Cohort receipt mismatch: {split}")
        if split == "locked_test" and ((directory.stat().st_mode | manifest_path.stat().st_mode) & 0o077):
            raise ValueError("Locked-test directory and manifest must be owner-only")
        for row in rows:
            label, i = row["id"], row["index"]
            keys = {tuple(key) for key in row["streams"].values()}
            products = set(row["fft_sha256"].values())
            canonical = {label: (namespace, stream, 0, i) for label, stream in streams.items()}
            if ({label: tuple(key) for label, key in row["streams"].items()} != canonical
                    or row["split"] != split or label != f"tdcii-{split}-{i:06d}" or row["archive"] != f"{label}.npz"
                    or i not in range(cfg["first_index"], cfg["first_index"] + len(rows))
                    or label in identities or len(keys) != 7 or len(products) != 8
                    or any(len(key) != 4 or key[0] != namespace or key[2:] != (0, i) for key in keys)
                    or random_keys.intersection(keys) or fft_hashes.intersection(products)):
                raise ValueError(f"Overlapping realization or invalid stream: {label}")
            path = directory / row["archive"]
            if fingerprint(path) != row["sha256"] or (split == "locked_test" and path.stat().st_mode & 0o077):
                raise ValueError(f"Invalid archive commitment or access mode: {label}")
            identities.add(label)
            random_keys.update(keys)
            fft_hashes.update(products)
            if (not 0 <= row["cache_relative_peak"] <= fresh["relative_reference_covariance_max"]
                    or not 0 <= row["paired_closure_relative_peak"] <= fresh["relative_fft_closure_max"]):
                raise ValueError(f"Generation tolerance failed: {label}")
            max_cache = max(max_cache, row["cache_relative_peak"])
            max_closure = max(max_closure, row["paired_closure_relative_peak"])
            if split != "locked_test":
                fit_rows.append({**row, "archive": f"{split}/{row['archive']}"})
        commitments[split] = {"count": len(rows), "manifest_sha256": fingerprint(manifest_path),
                              "generation_program_sha256": receipt["program_sha256"]}
    return fit_rows, commitments, {
        "realization_ids": len(identities), "random_stream_keys": len(random_keys),
        "distinct_observation_and_component_fft_hashes": len(fft_hashes),
        "maximum_off_anchor_cache_relative_peak": max_cache, "maximum_pair_closure_relative_peak": max_closure,
    }


def freeze(root, evidence):
    from sgwb_diffusion.data.route_b_whitening import FixedWhitening, fit_whitening
    from sgwb_diffusion.data.tdcii_p5_cohort import load_tdcii_fit_member, read_tdcii_fit_manifest
    from sgwb_diffusion.inference.route_b_target import RouteBTarget
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_fresh_tdcii_route_b_reference
    from sgwb_diffusion.models.residual_score import zero_residual
    from sgwb_diffusion.models.residual_training import prepare_target_dsm_example
    from sgwb_diffusion.models.vp import VPSchedule
    from sgwb_diffusion.physics.parameters import ParameterContract

    cfg, fresh, handoff, paths, hashes = inputs()
    fit_rows, commitments, isolation = registered_archives(root, cfg, hashes, fresh)
    manifest = {"schema_version": 1, "scope": "tdcii_p5_fit_only", "seed_namespaces": cfg["seed_namespaces"],
                "config_sha256": fingerprint(CONFIG), "reference_context_sha256": hashes,
                "locked_test": commitments["locked_test"], "observations": fit_rows}
    manifest_path = root / "fit-manifest.json"
    record(manifest_path, manifest)
    manifest_sha = fingerprint(manifest_path)
    registered = read_tdcii_fit_manifest(manifest_path, expected_sha256=manifest_sha)
    training = [row for row in registered["observations"] if row["split"] == "train"]
    validation = [row for row in registered["observations"] if row["split"] == "validation"]

    def member(row, law):
        return load_tdcii_fit_member(manifest_path, row["id"], law, split=row["split"],
                                     expected_manifest_sha256=manifest_sha)

    def binding(row):
        return dict(**hashes, expected_observation_sha256=row["sha256"], expected_role=row["split"],
                    expected_seed_namespace=cfg["seed_namespaces"][row["split"]])

    # Exposed engineering archive fingerprints serve as deny-lists only.
    # Compare the locked checksum records without loading locked observations.
    seen = read(ROOT / "results/research/route-b/p5-tdcii-fresh-pair/generation.json")["array_sha256"]
    fields = ("G_fft_xyz", "P_fft_xyz", "foreground_G_fft_xyz", "foreground_P_fft_xyz")
    exposed_hashes = {seen[key] for key in fields}
    with np.load(paths[1], allow_pickle=False) as old:
        for name in ("controlled_fft_xyz", "controlled_foreground_fft_xyz"):
            array = old[name]
            exposed_hashes.update(array_sha(fft) for fft in array.reshape(-1, *array.shape[-3:]))
    for split in SPLITS:
        receipt = read(root / split / "manifest.json")
        if any(exposed_hashes.intersection(row["fft_sha256"].values()) for row in receipt["observations"]):
            raise ValueError("Cohort includes an exposed engineering FFT")
    isolation["exposed_engineering_fft_hash_overlap"] = 0

    # The numerical preconditioner depends on the model and frozen prior, not
    # on any realized data. The empirical frequency map consumes only train/P.
    first = training[0]
    _, reference = load_fresh_tdcii_route_b_reference(
        *paths, root / first["archive"], first["id"], "P", **binding(first))
    anchor = reference.prior_bounds.mean(axis=1)
    shape = reference.data_shape
    matrix = np.linalg.solve(np.linalg.cholesky(reference.conditioned_covariance(anchor)), CHANNEL_BASIS)
    pre = FixedWhitening(matrix, np.zeros(shape), shape)
    fit = cfg["whitening"]
    examples = []
    truths = set()
    for row in (*training, *validation):
        g, p = member(row, "G"), member(row, "P")
        np.testing.assert_array_equal(g["parameters_true"], p["parameters_true"])
        if (np.any(p["parameters_true"] <= reference.prior_bounds[:, 0])
                or np.any(p["parameters_true"] >= reference.prior_bounds[:, 1])):
            raise ValueError("Cohort truth is outside the registered open prior")
        truth = array_sha(p["parameters_true"])
        if truth in truths:
            raise ValueError("Repeated ten-parameter condition")
        truths.add(truth)
        for law, case in (("G", g), ("P", p)):
            if case["data/packed_xyz"].shape != (6, *shape[:2]):
                raise ValueError("Wrong packed member shape")
            if array_sha(case["data/fft_xyz"]) != row["fft_sha256"][law]:
                raise ValueError("Observation differs from its registered realization")
        if row["split"] == "train":
            examples.append(p["data/packed_xyz"])
    whitened = np.stack([pre.apply(p) for p in examples])
    empirical = fit_whitening((np.moveaxis(x, -1, 0) for x in whitened),
                              fit["mode"], shrinkage=fit["shrinkage"])
    center_blocks = np.broadcast_to(empirical.center[..., None], (*shape, 1))
    full = FixedWhitening(empirical.matrix @ pre.matrix,
                          np.linalg.solve(pre.matrix, center_blocks)[..., 0], shape)

    # Independent, direct moments in the empirically fitted coordinates.
    grouped = whitened.reshape(-1, *shape[1:])
    center = grouped.mean(axis=0)
    centered = grouped - center
    covariance = np.einsum("nfi,nfj->fij", centered, centered) / len(grouped)
    scale = np.trace(covariance, axis1=-2, axis2=-1) / 6
    shrinkage = fit["shrinkage"]
    regular = (1-shrinkage)*covariance + shrinkage*scale[:, None, None]*np.eye(6)
    w = empirical.matrix
    residual = float(np.max(np.abs(w @ regular @ w.swapaxes(-1, -2) - np.eye(6))))
    composition = float(np.max(np.abs(full.apply(examples[0])
                         - empirical.apply(np.moveaxis(whitened[0], -1, 0)))))
    gate = cfg["inverse_whitening_relative_max"]
    if max(residual, composition) > gate:
        raise ValueError("Training whitening failed the independent covariance or composition check")

    white_path = root / "whitening-frequency.npz"
    full.save(white_path)
    saved = FixedWhitening.load(white_path)
    if saved.fingerprint != full.fingerprint:
        raise ValueError("Whitening changed after readback")

    rejected = []
    for label, split, name in ((first["id"], "validation", "train ID through validation"),
                               (validation[0]["id"], "train", "validation ID through train"),
                               ("tdcii-locked_test-000000", "locked_test", "locked split through fit reader"),
                               ("tdcii-locked_test-000000", "train", "locked ID through train")):
        try:
            load_tdcii_fit_member(manifest_path, label, "P", split=split, expected_manifest_sha256=manifest_sha)
        except ValueError as error:
            if not any(s in str(error) for s in ("supports only", "absent from")):
                raise
            rejected.append(name)
        else:
            raise ValueError(f"Fit reader accepted an invalid cross-split request: {name}")

    # Fit and validation sentinels exercise the frozen whitening through DSM
    # and the normalized Route B interface. Locked contents are unopened here.
    schedule = VPSchedule(**handoff["vp_schedule"])
    params = ParameterContract.load(ROOT / "configs/research/shared/parameters.json")
    checks = {}
    for row in (training[0], validation[0]):
        case, stable = load_fresh_tdcii_route_b_reference(
            *paths, root / row["archive"], row["id"], "P", **binding(row))
        theta = case["parameters_true"]
        terminal = stable.prepare(theta, schedule, whitening=saved).gaussian
        target = RouteBTarget.from_tdcii_paired(
            *paths, root / row["archive"], row["id"], "P", whitening=saved, parameters=params,
            schedule=schedule, settings=FlowSettings(terminal_time=0.1, rtol=1e-10,
                                                      state_atol=1e-12, integral_atol=1e-12),
            bind_residual=lambda q: zero_residual, terminal_logpdf=lambda point, x, t: terminal.evaluate(x, t).logpdf,
            **binding(row))
        batch = prepare_target_dsm_example(target, theta, np.ones(shape), 0.01)
        result = target.evaluate(theta)
        if any(not np.isfinite(value).all() for value in batch) or abs(result.log_r) > fresh["gaussian_logpdf_absolute_max"]:
            raise ValueError("Frozen whitening failed the DSM or likelihood sentinel")
        checks[row["split"]] = {"input_shape": list(batch[0].shape), "zero_residual_log_r": result.log_r,
                                "gaussian_logpdf": result.log_g, "nfe": result.flow.nfe}

    receipt = {
        "phase": cfg["phase"], "status": "pass_frozen_tdcii_cohort_and_train_only_whitening",
        "counts": cfg["counts"], "seed_namespaces": cfg["seed_namespaces"], "fit_manifest_sha256": manifest_sha,
        "config_sha256": fingerprint(CONFIG), "reference_context_sha256": hashes, "split_commitments": commitments,
        "isolation": isolation, "fit_reader_negative_controls": rejected,
        "locked_test_usage": "byte hashes and manifest-level provenance checked; no locked NPZ decoded during freeze",
        "whitening": {**fit, "train_pairs": len(training), "training_truths_used_for_whitening": False,
                      "training_member_hashes": {row["id"]: row["sha256"] for row in training},
                      "file_sha256": fingerprint(white_path), "coordinate_fingerprint": saved.fingerprint,
                      "log_abs_det": saved.log_abs_det, "reference_midpoint_code": anchor.tolist(),
                      "independent_shrunk_covariance_max_absolute_error": residual,
                      "affine_composition_max_absolute_error": composition},
        "pipeline_checks": checks,
        "code_sha256": {str(p.relative_to(ROOT)): fingerprint(p) for p in (
            Path(__file__).resolve(), ROOT/"src/sgwb_diffusion/physics/tdcii_ensemble.py",
            ROOT/"src/sgwb_diffusion/data/tdcii_p5_cohort.py", ROOT/"src/sgwb_diffusion/data/route_b_whitening.py",
            ROOT/"src/sgwb_diffusion/data/tdcii_paired_observation.py")},
    }
    evidence.mkdir(parents=True, exist_ok=True)
    record(evidence / "verification.json", receipt)
    (evidence / "fit-manifest.json").write_bytes(manifest_path.read_bytes())
    print(receipt["status"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "freeze"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.command == "generate" and args.split and args.evidence is None:
        generate(args.split, args.run_dir / args.split)
    elif args.command == "freeze" and args.evidence and args.split is None:
        freeze(args.run_dir, args.evidence)
    else:
        parser.error("generate needs --split; freeze needs --evidence")


if __name__ == "__main__":
    main()
