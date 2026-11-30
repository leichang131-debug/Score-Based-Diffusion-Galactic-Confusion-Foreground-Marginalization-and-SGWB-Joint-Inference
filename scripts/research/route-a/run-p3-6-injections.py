#!/usr/bin/env python3
"""Generate independent paired pilot observations and run blind ten-parameter fits."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike, spectrum_components
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian
from sgwb_diffusion.physics.foreground import target_band_power

FIT = importlib.import_module("run-p3-5-diagnostic-fits")
CONFIG = FIT.CONFIG.with_name("p3.6-independent-injections.json")
COMPONENTS = ("acc", "oms", "astrophysical", "sound_wave", "population_phase", "matched_gaussian_latent")
METHODS = ("P_original", "P_matched", "G_matched_control")


def rng_for(root, group, index, stream):
    seed = np.random.SeedSequence([root, group, index, stream])
    return np.random.default_rng(seed)


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<c16").tobytes()).hexdigest()


def left_csd(x):
    return x.conj()[..., :, None] * x[..., None, :]


def spectral_roots(tables):
    roots = {}
    for name, table in tables.items():
        clean = (table + table.conj().swapaxes(-1, -2)) / 2
        scale = np.max(np.abs(clean), axis=(-1, -2), keepdims=True)
        require(np.all(scale > 0), f"Zero PSD scale in {name}")
        eig, vectors = np.linalg.eigh(clean / scale)
        require(eig.min() >= -1e-12, f"Indefinite generator covariance in {name}")
        roots[name] = vectors * np.sqrt(np.maximum(eig, 0) * scale[..., 0])[:, None, :]
        built = roots[name] @ roots[name].conj().swapaxes(-1, -2)
        error = np.max(np.abs(built-clean) / scale)
        require(error < 1e-11, f"Bad covariance factor in {name}")
    return roots


def prepare(quads):
    baseline, matrix = read_json(FIT.CONFIG), read_json(FIT.MATRIX)
    handoff, _ = FIT.preflight(baseline, matrix)
    p35 = read_json(FIT.ROUTE / "p3.5-e3-stratified/verification.json")
    require(p35["status"] == "pass_p3_5_diagnostic_fits" and p35["matrix_sha256"] == digest(FIT.MATRIX),
            "P3.5 not accepted")
    p33 = FIT.ROUTE / "p3.3-matched-control"
    quad_hash = digest(quads)
    require(quad_hash == read_json(p33 / "verification.json")["artifacts"]["source-quadratures.npz"]["sha256"],
            "Unverified source quadratures")
    source, cache = FIT.read_npz(quads), FIT.read_npz(p33 / "band-covariance.npz")
    for key in ("frequency_hz", "days_one_based"):
        np.testing.assert_array_equal(source[key], handoff[key])
        np.testing.assert_array_equal(cache[key], handoff[key])
    for key in ("rows_zero_based", "source_band_index", "band_edges_hz"):
        np.testing.assert_array_equal(source[key], cache[key])
    cal = read_json(FIT.SHARED / "foreground-reweighting.json")
    tab = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")["calibrated_bands"]
    cal["catalogue_power"] = np.asarray([row["source_power"] for row in tab])
    return handoff, source, cache, cal, quad_hash


def matched_options(cache, cal):
    bands, edges = cache["populated_band_index"], cache["band_edges_hz"]
    return dict(band_csd_fft=cache["unweighted_left_csd_by_band"],
                band_intervals_hz=np.column_stack((edges[bands], edges[bands+1])),
                catalogue_power=cal["catalogue_power"][bands],
                reference_frequency=cal["target_reference_frequency_hz"],
                quadrature_order=cal["target_quadrature_order"])


def draw_observation(theta, root_seed, group, index, handoff, source, roots, cal):
    f = handoff["frequency_hz"]
    factor, hubble = float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    days = len(handoff["days_one_based"])
    omega_ast, omega_sw = spectrum_components(f, theta)[1:]
    conversion = 3 * hubble**2 / (4 * np.pi**2 * f**3)
    scales = [(theta[0]*1e-15)**2, (theta[1]*1e-12)**2, conversion * omega_ast, conversion * omega_sw]
    response = ("acc_transfer", "oms_transfer", "response", "response")
    components = {}
    for stream, (name, power, key) in enumerate(zip(COMPONENTS[:4], scales, response, strict=True), 1):
        rng = rng_for(root_seed, group, index, stream)
        z = (rng.normal(size=(days, len(f), 3)) + 1j*rng.normal(size=(days, len(f), 3))) / np.sqrt(2)
        # The conjugate of a stored coefficient column has covariance F C.
        components[name] = np.einsum("fij,dfj->dfi", roots[key], z).conj() * np.sqrt(factor * power)[..., None]
    count = len(source["rows_zero_based"])
    phase = rng_for(root_seed, group, index, 5).uniform(0, 2*np.pi, count)
    circle = np.column_stack((np.cos(phase), np.sin(phase)))
    normal = rng_for(root_seed, group, index, 6).normal(0, 1/np.sqrt(2), size=(count, 2))
    target = target_band_power(source["band_edges_hz"], theta[2:6], hubble, cal["target_reference_frequency_hz"],
                               cal["target_quadrature_order"])
    weights = np.sqrt(target / cal["catalogue_power"])[source["source_band_index"]]
    basis = source["basis_cosine_sine"]
    for label, latent in (("population_phase", circle), ("matched_gaussian_latent", normal)):
        components[label] = np.einsum("sq,sqdfc->dfc", latent * weights[:, None], basis, optimize=True)
    require(all(np.isfinite(x).all() and np.any(x != 0) for x in components.values()), "Invalid simulated component")
    shared = sum(components[name] for name in COMPONENTS[:4])
    return {**components, "P": shared + components["population_phase"],
            "G_matched": shared + components["matched_gaussian_latent"]}


def runs_for(config):
    for group, cohort in enumerate(("fixed", "prior")):
        count = config["fixed_injections" if group == 0 else "prior_predictive_injections"]
        for index in range(count):
            yield f"{cohort}-{index:02d}", group, index


def run_injection(out, tag, group, index, inputs, config):
    start = perf_counter()
    handoff, source, cache, cal, _ = inputs
    root_seed = config["root_seed"]
    names = handoff["parameter_names"].tolist()
    bounds = handoff["prior_bounds_code"]
    anchor = handoff["injection_code"]
    theta = anchor.copy() if group == 0 else rng_for(root_seed, group, index, 0).uniform(*bounds.T)
    frequency = handoff["frequency_hz"]
    tables = {key: handoff[key] for key in ("response", "acc_transfer", "oms_transfer")}
    observations = draw_observation(theta, root_seed, group, index, handoff, source, spectral_roots(tables), cal)
    folder = out / tag
    folder.mkdir()
    archive = folder / "coefficients.npz"
    np.savez_compressed(archive, frequency_hz=frequency, days_one_based=handoff["days_one_based"], **observations)
    truth_path = folder / "injection.json"
    truth_path.write_text(json.dumps(dict(zip(names, theta.tolist(), strict=True)), indent=2) + "\n")
    record = {"id": tag, "cohort": "fixed_truth" if group == 0 else "prior_predictive", "group": group, "index": index,
              "streams": {key: [root_seed, group, index, stream] for stream, key in enumerate(COMPONENTS, 1)},
              "truth_stream": None if group == 0 else [root_seed, group, index, 0],
              "coefficient_hashes": {key: array_hash(x) for key, x in observations.items()},
              "coefficient_archive_sha256": digest(archive), "truth_sha256": digest(truth_path),
              "generation_seconds": perf_counter() - start, "fits": {}}
    factor, hubble = float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    opts = matched_options(cache, cal)
    for i, method in enumerate(METHODS):
        if i == 2 and index % config["control_stride"]:
            continue
        data = "G_matched" if i == 2 else "P"
        csd = left_csd(observations[data])
        packed = {"frequency": frequency, "data/obs_csd_star": csd,
                  **{f"tables/{key}": value for key, value in tables.items()}}
        model = "A-original" if i == 0 else "A-matched"
        build = (make_gaussian_loglike(packed, factor, hubble) if i == 0
                 else make_matched_gaussian(packed, factor, hubble, **opts).loglike)
        # The fit reads the data, original prior, and common compile anchor.
        # Neither the true parameters nor the separated components enter it.
        entry = ({"id": method, "likelihood": model}, tag + ":" + data, build, float(build(anchor)), csd)
        n_seeds = 2 if tag in config["repeat_stability_injection_ids"] else 1
        states = []
        for trial in range(n_seeds):
            label = f"{method}-seed{trial}"
            rng = rng_for(root_seed, group, index, 10 + i*2 + trial)
            seed = int(rng.integers(0, 2**32, dtype=np.uint32))
            try:
                FIT.run_fit(folder, label, seed, handoff, entry, config)
                states.append({"label": label, "status": "fit_completed",
                               "summary_sha256": digest(folder / label / "summary.json")})
            except (ValueError, RuntimeError, AssertionError) as err:
                print(f"{tag}/{label} failed: {str(err).splitlines()[0]}", file=sys.stderr, flush=True)
                states.append({"label": label, "status": "fit_failed", "error": type(err).__name__})
        record["fits"][method] = states
    (folder / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"Completed {tag} in {perf_counter() - start:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--quadratures", type=Path)
    args = parser.parse_args()
    require(0 <= args.shard < args.shards, "Invalid shard")
    cfg = read_json(CONFIG)
    cfg["absolute_loglike_tolerance"] = read_json(FIT.CONFIG)["absolute_loglike_tolerance"]
    require(tuple(cfg["methods"]) == METHODS, "Unexpected registered method list")
    quads = args.quadratures or ROOT / read_json(FIT.CONFIG.with_name("p3.4-matched-likelihood.json"))["local_source_quadratures"]
    inputs = prepare(quads)
    args.output.mkdir(parents=True, exist_ok=True)
    for sequence, (tag, group, index) in enumerate(runs_for(cfg)):
        if sequence % args.shards == args.shard:
            run_injection(args.output, tag, group, index, inputs, cfg)


if __name__ == "__main__":
    main()
