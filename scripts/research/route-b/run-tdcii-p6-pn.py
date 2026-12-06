#!/usr/bin/env python3
"""Generate P6.3 PN/GN cohorts and compare exact Gaussian reference moments."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.fft import rfft, irfft
from scipy.linalg import toeplitz
from scipy.stats import multivariate_normal

from sgwb_diffusion.data.tdcii_p6_contract import build_registry, read_contract, verify_file
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.foreground import source_amplitude_weights
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_ensemble import population_ensemble
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_oms import LINKS, OMSLinkTDI, draw_oms_links, fixed_oms_envelope
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
from sgwb_diffusion.physics.tdcii_pn import (gaussian_fft_blocks, gaussian_logpdf_blocks,
    oms_lag_covariance, projected_real_covariance, random_oms_envelopes, toeplitz_spectrum)
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = ROOT / "configs/research/route-b/tdcii-p6-pn-diagnostics.json"
PRECISION = CFG.with_name("tdcii-p6-pn-precision.json")
PLAN = ROOT / "configs/research/route-b/tdcii-p6-matrix.json"
P62 = runpy.run_path(str(HERE / "verify-tdcii-p6-oms.py"))
P5 = runpy.run_path(str(HERE / "run-tdcii-p5-cohort.py"))
digest, delay_matrix, window_rows = (P62[key] for key in ("digest", "delay_matrix", "window_rows"))


def load_context(*, point_index=0):
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from verify_tdcii_p2_pilot import SIMULATOR, frozen_inputs

    cfg = json.loads(CFG.read_bytes())
    plan, frequency, _ = read_contract(ROOT, PLAN)
    if digest(PLAN) != cfg["p6_1_sha256"] or digest(P62["CHECK"]) != cfg["p6_2_sha256"]:
        raise ValueError("Changed prerequisite protocol")
    oms_cfg = json.loads(P62["CHECK"].read_bytes())
    orbit_path = SIMULATOR / "OrbitData/TaijiEqualArmOrbit"
    for base, hashes in ((SIMULATOR, oms_cfg["triangle_sha256"]), (orbit_path, oms_cfg["orbit_sha256"])):
        for name, checksum in hashes.items():
            if digest(base / name) != checksum:
                raise ValueError(f"Changed Triangle input {name}")
    _, fresh, _, paths, hashes = P5["inputs"]()
    if hashes != plan["reference_context_sha256"]:
        raise ValueError("Changed P5/P6 reference identity")
    helpers = P5["FRESH"]
    calibration = helpers["read"](helpers["CALIBRATION"], fresh["calibration_sha256"])
    engine = helpers["read"](helpers["ENGINE_CONFIG"], fresh["foreground_engine_config_sha256"])["spectral_engine"]
    pair = helpers["read"](helpers["PAIR_CONFIG"], fresh["paired_component_config_sha256"])
    pilot, _, _, catalogue, _ = frozen_inputs(ROOT / fresh["bright_map_path"])
    layout = tdcii_window(json.loads(verify_file(ROOT, plan["sources"]["windows"]).read_bytes()),
                          plan["observation"]["preset"], 3e9, C)
    plane = (layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"]
    with np.load(paths[1], allow_pickle=False) as reference:
        np.testing.assert_array_equal(plane, reference["time_tcb_s"])
        np.testing.assert_array_equal(frequency, reference["frequency"])
    convergence = ROOT / fresh["convergence_archive_path"]
    if digest(convergence) != fresh["convergence_archive_sha256"]:
        raise ValueError("Changed source convergence archive")
    with np.load(convergence, allow_pickle=False) as source, np.load(paths[2], allow_pickle=False) as cache:
        row_ids = source["recommended_guarded_row_ids"]
        if P5["array_sha"](row_ids.astype("<i8")) != cache["source_rows_sha256"].item():
            raise ValueError("Changed source pool")
        edges = cache["band_edges_hz"]
        power = source["recommended_uncut_band_power"]
        hubble, ref = cache["hubble_si"].item(), cache["reference_frequency_hz"].item()
    orbit = Orbit(OrbitDir=str(orbit_path), tstart=0, pn_order=0)
    driver = OMSLinkTDI.from_orbit(orbit, plane.ravel(), layout["cadence_s"])
    theta = np.array(plan["fixed_registered_points"][point_index])
    rows = catalogue[row_ids].copy()
    rows[:, 5] = 0
    weights = controlled_band_weights(theta[2:6], edges, power, calibration["parameter_box_code"], hubble, ref)
    amplitudes = source_amplitude_weights(rows[:, 1], edges, weights)
    return (cfg, plan, layout, frequency, driver, orbit, theta, rows, amplitudes, engine,
            pilot, pair, hubble)


def context_psds(driver, orbit, theta, pair, hubble):
    count = len(driver.time_tcb_s)
    dt = driver.cadence_s
    f = np.fft.rfftfreq(count, dt)[1:-1]
    nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    nlon = pair["sky_quadrature"]["longitude_nodes"]
    sky = [(2*np.pi*i/nlon, np.arcsin(x), w/(2*nlon))
           for i in range(nlon) for x, w in zip(nodes, weights)]
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit, driver.time_tcb_s[0], count*dt), f, sky)
    _, ast, sw = spectrum_components(f, theta)
    return {"ACC": tables["acc_transfer"]*(theta[0]*1e-15)**2,
            "AST": sgwb_xyz_psd(f, ast, tables["response"], hubble),
            "SW": sgwb_xyz_psd(f, sw, tables["response"], hubble)}


def foreground(draws, ctx):
    from Triangle.TDIFly import TDIFlyGB

    cfg, _, layout, _, driver, orbit, _, rows, amplitudes, engine, pilot, _, _ = ctx
    links = xyz2_p_strings()
    def make(grid, sparse):
        return TDIFlyGB(orbit, links, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])
    stream_pairs = [(entry["stream_keys"]["foreground_phase"],
                     entry["stream_keys"]["foreground_gaussian"]) for entry in draws]
    fg, cov, moments = population_ensemble(make, rows, amplitudes[None], layout, driver.time_tcb_s,
                                           engine, [stream_pairs], cfg["probe_positions"], full_pseudo=True)
    return fg[:, 0], cov[0], moments[0]


def sample_oms(draw, driver, theta, scenarios, layout):
    keys = draw["stream_keys"]
    time, dt = driver.time_tcb_s, driver.cadence_s
    links, psd = draw_oms_links(time, dt, theta[1]*1e-12, keys["OMS"])
    fixed = fixed_oms_envelope(time, scenarios["fixed"])
    random = random_oms_envelopes(len(time), dt, scenarios["random"], keys["modulation"])
    hold = random_oms_envelopes(len(time), dt, scenarios["heldout"], keys["modulation"])
    n = layout["raw_samples_per_segment"]
    oms = {name: tdcii_spectra(driver.project(links, env).reshape((-1, n, 3)), layout).fft_xyz
           for name, env in (("zero", None), ("fixed", fixed), ("random", random), ("heldout", hold))}
    return oms, psd, random, hold


def generate(ctx, draws, output):
    cfg, plan, layout, frequency, driver, orbit, theta, *_, pair, hubble = ctx
    scenarios = plan["modulation"]["scenarios"]
    cells = cfg["comparisons"]
    fgs, fg_blocks, fg_probe = foreground(draws, ctx)
    psds = context_psds(driver, orbit, theta, pair, hubble)
    nt, dt = len(driver.time_tcb_s), driver.cadence_s
    count = layout["raw_samples_per_segment"]
    shape = (len(draws), len(cells), *plan["observation"]["shape"])
    observations = np.empty(shape, dtype=np.complex128)
    oms_scope = np.empty((len(draws), 4, *shape[2:]), dtype=np.complex128)
    modulator_summary = []
    closure = 0.
    limit = plan["acceptance"]["component_closure_relative_max"]
    for i, draw in enumerate(draws):
        ods, psd, random, hold = sample_oms(draw, driver, theta, scenarios, layout)
        if i == 0:
            repeat, _, random_again, _ = sample_oms(draw, driver, theta, scenarios, layout)
            for key in ods:
                np.testing.assert_array_equal(ods[key], repeat[key])
            for key in LINKS:
                np.testing.assert_array_equal(random[key], random_again[key])
            first_env = np.stack([random[key][::120] for key in LINKS])
        oms_scope[i] = np.stack(list(ods.values()))
        summary = []
        for env, sigma in ((random, scenarios["random"]["sigma"]), (hold, scenarios["heldout"]["sigma"])):
            x = np.stack([env[key] for key in LINKS])
            u = (np.log(x) + sigma**2) / sigma
            summary.append(np.stack([np.mean(x*x, axis=1), np.mean(u, axis=1), np.mean(u*u, axis=1),
                                     np.mean(u[:, 4320:] * u[:, :-4320], axis=1)]))
        modulator_summary.append(summary)
        shared = sum(tdcii_spectra(draw_stationary_xyz(np.random.default_rng(
            np.random.SeedSequence(draw["stream_keys"][key])), value, nt, dt)
            .reshape((-1, count, 3)), layout).fft_xyz for key, value in psds.items())
        for j, cell in enumerate(cells):
            rule = plan["cells"][cell]
            fg = fgs[int(rule["foreground"] == "discrete"), i]
            observations[i, j] = shared + fg + ods[rule["noise"]]
        for left, right, expected in ((1, 2, np.zeros_like(shared)),
                                       (3, 1, ods["fixed"]-ods["zero"]),
                                       (4, 1, ods["random"]-ods["zero"]),
                                       (5, 0, ods["random"]-ods["zero"]),
                                       (6, 4, ods["heldout"]-ods["random"])):
            error = np.max(np.abs(observations[i, left]-observations[i, right]-expected))
            scale = np.max(np.abs(observations[i, [left, right]]))
            closure = max(closure, float(error/scale))
    if closure > limit:
        raise ValueError(f"Paired component closure failed: {closure}")
    np.savez_compressed(output / "observations.npz", fft_xyz=observations, oms=oms_scope,
                        frequency_hz=frequency, cell_names=np.array(cells),
                        realization_ids=np.array([row["id"] for row in draws]))
    np.savez_compressed(output / "moments-input.npz", psd=psd, fg_blocks=fg_blocks,
                        fg_probe=fg_probe["covariance"], fg_pseudo=fg_probe["pseudo"],
                        fg_pseudo_blocks=fg_probe["pseudo_blocks"], shared_psd=sum(psds.values()),
                        modulator_summary=np.array(modulator_summary), first_envelope_10min=first_env)
    return closure


def real_from_complex(csd, pseudo):
    if csd.shape != pseudo.shape or csd.shape[-1] != csd.shape[-2]:
        raise ValueError("CSD and pseudo-covariance must use the same square coordinates")
    xx = (csd + pseudo).real / 2
    yy = (csd - pseudo).real / 2
    xy = -(csd + pseudo).imag / 2
    return np.concatenate((np.concatenate((xx, xy), axis=-1),
                           np.concatenate((xy.swapaxes(-1, -2), yy), axis=-1)), axis=-2)


def make_link_projector(driver):
    """Prepare the P6.2 delay operators once for batches of Fourier probe rows."""
    native = driver.triangle_tdi({link: np.zeros(len(driver.time_tcb_s)) for link in LINKS})
    ops = {}
    for i, j, k in (("1", "2", "3"), ("2", "3", "1"), ("3", "1", "2")):
        for path in (i+j, i+k, i+j+i, i+k+i, i+j+i+k+i, i+k+i+j+i):
            ops[path] = delay_matrix(driver, native, path)

    def project(windows):
        output = np.zeros((len(windows), 3, len(LINKS), windows.shape[-1]), dtype=complex)
        for ch, (i, j, k) in enumerate((("1", "2", "3"), ("2", "3", "1"), ("3", "1", "2"))):
            p = windows @ ops[i+j+i+k+i] - windows
            m = windows - windows @ ops[i+k+i+j+i]
            forward = p @ ops[i+k+i] + m
            reverse = m @ ops[i+j+i] + p
            for link, weight in ((i+j, forward), (j+i, forward @ ops[i+j]),
                                 (i+k, reverse), (k+i, reverse @ ops[i+k])):
                output[:, ch, LINKS.index(link)] = weight
        return output
    return project


def packed_projection(rows):
    return np.concatenate((rows.real, -rows.imag), axis=-3)


def same_bin_covariance(weights, embedded):
    spectrum, size = embedded
    n = weights.shape[-1]
    transformed = irfft(rfft(weights, n=size, axis=-1) * spectrum, n=size, axis=-1)[..., :n]
    return np.einsum("biln,bjln->bij", weights, transformed, optimize=True)


def broad_stationary_covariance(windows, psd, dt):
    """Exact finite-window per-bin real Gaussian covariance of the P5 generator."""
    n = windows.shape[-1]
    wr = rfft(windows.real, axis=-1)[..., 1:-1]
    wi = rfft(-windows.imag, axis=-1)[..., 1:-1]
    xx = np.einsum("bf,fij->bij", np.abs(wr)**2, psd).real / (n*dt)
    yy = np.einsum("bf,fij->bij", np.abs(wi)**2, psd).real / (n*dt)
    xy = np.einsum("bf,fij->bij", wr*wi.conj(), psd).real / (n*dt)
    return np.concatenate((np.concatenate((xx, xy), axis=-1),
                           np.concatenate((xy.swapaxes(-1, -2), yy), axis=-1)), axis=-2)


def probe_stationary_covariance(windows, psd, dt):
    n = windows.shape[-1]
    real = np.concatenate((windows.real, -windows.imag))
    w = rfft(real, axis=-1)[..., 1:-1]
    cov = np.einsum("af,fij,bf->aibj", w, psd, w.conj(), optimize=True).real / (n*dt)
    return cov.reshape((len(real)*3,)*2)


def reference(ctx, moments):
    cfg, plan, layout, frequency, driver = ctx[:5]
    dt, nt = driver.cadence_s, len(driver.time_tcb_s)
    scenarios = plan["modulation"]["scenarios"]
    envelope = fixed_oms_envelope(driver.time_tcb_s, scenarios["fixed"])
    anchors = moments["psd"]
    embedded = {case: toeplitz_spectrum(oms_lag_covariance(anchors, nt, dt, scenarios[case]))
                for case in ("random", "heldout")}
    embedded["zero"] = toeplitz_spectrum(oms_lag_covariance(anchors, nt, dt))
    project = make_link_projector(driver)
    probes = window_rows(layout, np.array(cfg["probe_positions"]))
    w = project(probes).reshape((-1, len(LINKS), nt))
    w = np.concatenate((w.real, -w.imag))
    probe_oms = {name: projected_real_covariance(w, embed) for name, embed in embedded.items()}
    probe_oms["fixed"] = projected_real_covariance(w * envelope, embedded["zero"])
    shared_probe = probe_stationary_covariance(probes, moments["shared_psd"], dt)
    common_probe = shared_probe + real_from_complex(moments["fg_probe"], moments["fg_pseudo"])
    probe_total = {name: block + common_probe for name, block in probe_oms.items()}
    block = {name: np.empty((2, len(frequency), 6, 6)) for name in probe_oms}
    shared = np.empty_like(block["zero"])
    # Exact block marginals in batches; full cross-bin blocks are restricted to the probes.
    for first in range(0, len(frequency), 8):
        inds = np.arange(first, min(first+8, len(frequency)))
        windows = window_rows(layout, inds)
        a = packed_projection(project(windows))
        for name, embed in embedded.items():
            block[name][:, inds] = same_bin_covariance(a, embed).reshape(2, len(inds), 6, 6)
        block["fixed"][:, inds] = same_bin_covariance(a * envelope, embedded["zero"]).reshape(2, len(inds), 6, 6)
        shared[:, inds] = broad_stationary_covariance(windows, moments["shared_psd"], dt).reshape(2, len(inds), 6, 6)
        if first % 80 == 0:
            print(f"analytic finite-window blocks: {first+len(inds)}/{len(frequency)} bins", flush=True)
    foreground = real_from_complex(moments["fg_blocks"], moments["fg_pseudo_blocks"])
    common = shared + foreground
    scale = (ctx[6][1] * 1e-12)**2
    total = {name: gaussian_fft_blocks(common, value/scale, np.sqrt(scale)) for name, value in block.items()}
    minimum = {}
    for name, matrix in total.items():
        np.linalg.cholesky(matrix)
        np.linalg.cholesky(probe_total[name])
        minimum[name] = float(np.linalg.eigvalsh(matrix).min() / np.max(np.diagonal(matrix, axis1=-2, axis2=-1)))
    stride = len(cfg["probe_positions"]) * 3
    pos = np.arange(2*stride).reshape(2, -1, 3)
    indices = np.concatenate((pos, pos+2*stride), axis=-1)
    consistency = 0.
    for name in block:
        actual = probe_total[name][indices[..., :, None], indices[..., None, :]]
        expected = total[name][:, cfg["probe_positions"]]
        consistency = max(consistency, float(np.max(np.abs(actual-expected))/np.max(np.abs(expected))))
    if consistency > 1e-10:
        raise ValueError(f"Probe and all-bin covariance references disagree: {consistency:.4g}")
    return total, probe_total, probe_oms, common, {name:value/scale for name,value in block.items()}, minimum, consistency


def feature_indices(cfg):
    positions = cfg["probe_positions"]
    shape = (2, len(positions), 3)
    index = np.arange(np.prod(shape)).reshape(shape)
    left, right, labels = [], [], []
    for day, f, channel in np.ndindex(shape):
        idx = index[day, f, channel]
        left.append(idx)
        right.append(idx)
        labels.append(f"power/day{day}/bin{positions[f]}/channel{channel}")
    for lo, hi in cfg["pair_positions"]:
        f1, f2 = positions.index(lo), positions.index(hi)
        for day, c1, c2 in np.ndindex(2, 3, 3):
            left.append(index[day, f1, c1])
            right.append(index[day, f2, c2])
            labels.append(f"adjacent/day{day}/bins{lo}-{hi}/channels{c1}-{c2}")
    for f, c1, c2 in np.ndindex(len(positions), 3, 3):
        left.append(index[0, f, c1])
        right.append(index[1, f, c2])
        labels.append(f"cross_day/bin{positions[f]}/channels{c1}-{c2}")
    mask = np.asarray(left) != np.asarray(right)
    return np.array(left), np.array(right), mask, labels


def moment_products(samples, features):
    left, right, mask, _ = features
    centered = samples - samples.mean(axis=-2, keepdims=True)
    values = centered[..., left].conj() * centered[..., right]
    return np.concatenate((values.real, values.imag[..., mask]), axis=-1)


def outer_expectation(cov, features):
    # Cov uses real then negative imaginary coordinates.
    left, right, mask, _ = features
    n = cov.shape[0] // 2
    re = cov[left, right] + cov[left+n, right+n]
    im = cov[left+n, right] - cov[left, right+n]
    return np.r_[re, im[mask]]


def fixed_normalizer(cov, features):
    diag = np.diag(cov)
    power = diag[:len(diag)//2] + diag[len(diag)//2:]
    left, right, mask, _ = features
    values = np.sqrt(power[left] * power[right])
    return np.r_[values, values[mask]]


def bootstrap_check(scopes, features, target, norm, indices, protocol):
    """Whole-ID, centered, paired bootstrap-t over a predeclared feature family."""
    n = len(scopes[1][0][1])
    width = len(features[0]) + np.count_nonzero(features[2])

    def combined(weights):
        shape = (n, width) if weights is None else (*weights.shape, width)
        return np.concatenate([
            sum((sign * moment_products(z if weights is None else z[weights], features)
                 for sign, z in scope), start=np.zeros(shape))
            for scope in scopes
        ], axis=-1)
    products = combined(None)
    estimate = products.mean(axis=0) * n/(n-1)
    # Preserve correlations between a law's FFT and OMS probes and across laws.
    active = np.any(products != 0., axis=0)
    active |= target != 0.
    se = products.std(axis=0, ddof=1) / np.sqrt(n) * n/(n-1)
    if np.any(se[active] <= 0) or np.any(norm <= 0):
        raise ValueError("Degenerate active bootstrap feature")
    maxima = []
    for first in range(0, len(indices), 24):
        batch = combined(indices[first:first+24])[..., active]
        means = batch.mean(axis=-2) * n/(n-1)
        bse = batch.std(axis=-2, ddof=1) / np.sqrt(n) * n/(n-1)
        maxima.extend(np.max(np.abs(means - estimate[active]) / bse, axis=-1))
    quantile = float(np.quantile(maxima, protocol["familywise_confidence"]))
    err = (estimate-target)/norm
    width = quantile*se/norm
    ratio = np.divide(np.abs(err), width, out=np.zeros_like(err), where=active)
    excludes = np.flatnonzero(ratio > 1)
    status = ("failed_zero_exclusion" if len(excludes)
              else "inconclusive_precision" if width.max() > protocol["precision_max_simultaneous_halfwidth_normalized"]
              else "passed")
    return {"status":status, "max_studentized_multiplier":quantile, "features":int(len(err)),
            "max_normalized_half_width":float(width.max()), "excluded_indices":excludes.tolist(),
            "worst_feature":int(ratio.argmax()), "max_ci_ratio":float(ratio.max())}, np.stack((err, width))


def dense_oms_reference_check(scenario):
    # Check the OU multiplier and noncircular Toeplitz embedding independently.
    n, dt = 96, 5.
    psd = np.zeros(n//2 + 1)
    psd[1:-1] = np.linspace(0.5, 2., n//2-1)
    lag = np.arange(n)
    base = (np.cos(2*np.pi*lag[:, None]*lag[None, 1:n//2]/n)
            @ psd[1:-1])/(n*dt)
    expected = toeplitz(base * np.exp(
        scenario["sigma"]**2 * (np.exp(-lag*dt/scenario["correlation_s"])-1)))
    rows = np.random.default_rng(2606301).normal(size=(8, 6, n))
    direct = np.einsum("iln,nm,jlm->ij", rows, expected, rows, optimize=True)
    fast = projected_real_covariance(rows, toeplitz_spectrum(oms_lag_covariance(psd,n,dt,scenario)))
    return float(np.max(np.abs(fast-direct))/np.max(np.abs(direct)))


def reference_and_acceptance(ctx, output, followup=None, primary=None):
    cfg, plan, _, frequency = ctx[:4]
    start = perf_counter()
    receipt = json.loads((output / "generation.json").read_bytes())
    proto = plan["acceptance"]["pn_ensemble"].copy()
    if followup:
        if (receipt.get("precision_config_sha256") != digest(PRECISION)
                or followup["familywise_confidence"] != proto["familywise_confidence"]
                or followup["precision_max_simultaneous_halfwidth_normalized"]
                != proto["precision_max_simultaneous_halfwidth_normalized"]):
            raise ValueError("Changed follow-up plan or primary acceptance thresholds")
        proto.update(draws=followup["count"], bootstrap_seed=followup["bootstrap_seed"])
    if receipt["count"] != proto["draws"] or receipt["config_sha256"] != digest(CFG):
        raise ValueError("Wrong frozen diagnostic cohort")
    for name, sha in receipt["outputs"].items():
        if digest(output / name) != sha:
            raise ValueError(f"Diagnostic artifact digest mismatch: {name}")
    with np.load(output / "moments-input.npz", allow_pickle=False) as data:
        moments = {name:data[name] for name in data.files}
    with np.load(output / "observations.npz", allow_pickle=False) as data:
        obs, oms, cells = data["fft_xyz"], data["oms"], list(data["cell_names"])
        ids = data["realization_ids"]
    if followup:
        anchor = primary / "reference.npz"
        if digest(anchor) != followup["reference_sha256"]:
            raise ValueError("Changed anchor reference")
        ref_report = json.loads((primary / "acceptance.json").read_bytes())
        with np.load(primary / "moments-input.npz", allow_pickle=False) as prior_moments:
            for name in ("psd", "fg_blocks", "fg_probe", "fg_pseudo", "fg_pseudo_blocks", "shared_psd"):
                old, new = prior_moments[name], moments[name]
                if np.max(np.abs(old-new)) > 1e-10*np.max(np.abs(old)):
                    raise ValueError(f"Follow-up anchor covariance changed: {name}")
        states = ("zero","fixed","random","heldout")
        with np.load(anchor, allow_pickle=False) as f:
            total, probes, oms_probes, unit_oms = [
                {name:f[f"{prefix}_{name}"] for name in states}
                for prefix in ("total","probe_total","probe_oms","unit_oms")]
            common = f["reference_without_oms"]
        minimum = ref_report["normalized_min_block_eigenvalues"]
        consistency = ref_report["block_vs_probe_max_relative"]
    else:
        total, probes, oms_probes, common, unit_oms, minimum, consistency = reference(ctx, moments)
    theta = ctx[6]
    features = feature_indices(cfg)
    left, right, mask, names = features
    count_features = len(left) + np.count_nonzero(mask)
    labels = np.array(names + [label+"/imag" for label, keep in zip(names, mask) if keep])
    # Pad neither inactive nor zero features. OMS-only differences which cancel
    # exactly are retained as deterministic zero checks in the result arrays.
    z_total = obs[:, :, :, cfg["probe_positions"], :].reshape(len(obs), len(cells), -1)
    z_oms = oms[:, :, :, cfg["probe_positions"], :].reshape(len(oms), 4, -1)
    state = {cell:plan["cells"][cell]["noise"] for cell in cells}
    names_oms = ("zero","fixed","random","heldout")
    values = {cell: (z_oms[:, names_oms.index(state[cell])], z_total[:, j]) for j, cell in enumerate(cells)}
    refs = {cell: (oms_probes[state[cell]], probes[state[cell]]) for cell in cells}
    metadata = [(cell, {cell:1.}) for cell in cells]
    metadata += [
        ("foreground", {"P-link":1., "G-link":-1.}),
        ("noise_G", {"GN-random":1., "G-link":-1.}),
        ("noise_P", {"PN-random":1., "P-link":-1.}),
        ("interaction", {"PN-random":1., "P-link":-1., "GN-random":-1., "G-link":1.}),
        ("heldout_strength", {"PN-heldout":1., "PN-random":-1.}),
    ]
    rng = np.random.Generator(np.random.PCG64(proto["bootstrap_seed"]))
    selection = rng.integers(len(obs), size=(proto["bootstrap_resamples"], len(obs)))
    results, intervals = {}, {}
    for name, coeff in metadata:
        if followup and name not in followup["repeat_only"]:
            continue
        oms_coeff = {mode: sum(sign for cell, sign in coeff.items() if state[cell] == mode)
                     for mode in names_oms}
        scopes = ([(sign, z_oms[:, names_oms.index(mode)]) for mode, sign in oms_coeff.items() if sign],
                  [(sign, values[cell][1]) for cell, sign in coeff.items()])
        oms_target = sum((sign*outer_expectation(oms_probes[mode],features)
                          for mode, sign in oms_coeff.items() if sign), start=np.zeros(count_features))
        total_target = sum(sign*outer_expectation(refs[cell][1],features) for cell, sign in coeff.items())
        norm = np.concatenate([np.maximum.reduce([fixed_normalizer(refs[cell][scope],features)
                                                 for cell in coeff]) for scope in range(2)])
        summary, interval = bootstrap_check(scopes, features, np.r_[oms_target,total_target],
                                           norm, selection, proto)
        summary["excluded_features"] = [
            ("OMS/" if i < count_features else "total/") + labels[i % count_features]
            for i in summary["excluded_indices"]]
        results[name] = summary
        intervals[name] = interval
        print(f"bootstrap {name}: {summary['status']} width {summary['max_normalized_half_width']:.3f}", flush=True)
    normalized = z_total / np.sqrt(np.mean(np.abs(z_total)**2, axis=0))
    power = np.abs(normalized)**2
    modulator = moments["modulator_summary"]
    means = modulator.mean(axis=(0, 3))
    se = modulator.mean(axis=3).std(axis=0, ddof=1)/np.sqrt(len(obs))
    ou_target = np.array([1, 0, 1, np.exp(-1.)])
    mod_errors = np.abs(means-ou_target)/se
    if mod_errors.max() > 4:
        raise ValueError("Stationary modulation moment control exceeded four standard errors")
    np.savez_compressed(output / "reference.npz", frequency_hz=frequency, theta_anchor=theta,
                        reference_without_oms=common, **{f"unit_oms_{key}":v for key,v in unit_oms.items()},
                        **{f"probe_oms_{key}":v for key,v in oms_probes.items()},
                        **{f"probe_total_{key}":v for key,v in probes.items()},
                        **{f"total_{key}":v for key,v in total.items()})
    np.savez_compressed(output / "diagnostics.npz", feature_labels=labels, realization_ids=ids,
                        probe_observations=z_total, probe_oms=z_oms,
                        modulator_summary=modulator, first_envelope_10min=moments["first_envelope_10min"],
                        **{f"interval_{key}":v for key,v in intervals.items()})
    ll = {}
    for j, cell in enumerate(cells):
        packed = np.concatenate((obs[0,j].real, -obs[0,j].imag), axis=-1)
        ll[cell] = gaussian_logpdf_blocks(packed, total[state[cell]])
    dense_error = dense_oms_reference_check(plan["modulation"]["scenarios"]["random"])
    block = total["random"][0,197]
    x = np.array([0.1,0.2,-0.1,-0.2,0.3,0.4])*np.sqrt(np.diag(block))
    logpdf_error = abs(gaussian_logpdf_blocks(x,block)-multivariate_normal.logpdf(x,cov=block))
    if dense_error > 1e-12 or logpdf_error > 1e-9:
        raise ValueError("Independent covariance or normalized Gaussian control failed")
    report = {"phase":"P6.3", "count":len(obs), "config_sha256":digest(CFG),
              "dense_oms_reference_relative_error":dense_error,
              "normalized_independent_logpdf_absolute_error":logpdf_error,
              "precision_config_sha256":digest(PRECISION) if followup else None,
              "reference_shape":list(total["random"].shape), "exact_probe_dimension":int(probes["random"].shape[0]),
              "normalized_min_block_eigenvalues":minimum, "block_vs_probe_max_relative":consistency,
              "modulator_moments":{"means":means.tolist(),"standard_errors":se.tolist(),
                                   "max_standardized_error":float(mod_errors.max())},
              "comparison_status":results,
              "descriptive_tail":{"max_normalized_power_by_cell":dict(zip(cells, power.max(axis=(0,2)).tolist())),
                                  "mean_power_squared_by_cell":dict(zip(cells, (power**2).mean(axis=(0,2)).tolist()))},
              "normalized_logpdf_first_draw":ll,
              "generation_receipt_sha256":digest(output/"generation.json"),
              "output_sha256":{name:digest(output/name) for name in ("reference.npz","diagnostics.npz")},
              "p5_locked_read":False,
              "status":"passed" if all(x["status"]=="passed" for x in results.values()) else "completed_with_statistical_limits",
              "wall_seconds":perf_counter()-start}
    (output / "acceptance.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"reference and diagnostics complete: {report['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "generate", "reference"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary", type=Path, help="Run the independently seeded precision follow-up")
    args = parser.parse_args()
    start = perf_counter()
    ctx = load_context()
    cfg, plan = ctx[:2]
    followup = None
    if args.primary:
        if args.mode == "smoke":
            raise ValueError("Primary generation already supplies the smoke check")
        followup = json.loads(PRECISION.read_bytes())
        if digest(args.primary / "acceptance.json") != followup["primary_acceptance_sha256"]:
            raise ValueError("Changed primary receipt")
        plan = json.loads(json.dumps(plan))
        entry = plan["cohorts"]["noise_diagnostics"]
        if followup["namespace"] in {item["namespace"] for item in plan["cohorts"].values()}:
            raise ValueError("Follow-up overlaps a frozen namespace")
        entry.update(namespace=followup["namespace"], count=followup["count"])
    draws = [row for row in build_registry(plan)["observations"] if row["role"] == "noise_diagnostics"]
    if followup:
        for row in draws:
            row["id"] = row["id"].replace("noise-diagnostics", "noise-precision")
    if args.mode == "reference":
        reference_and_acceptance(ctx, args.output, followup, args.primary)
        return
    if args.mode == "generate":
        root = args.primary.parent if followup else args.output.parent
        receipt = json.loads((root / "smoke" / "generation.json").read_bytes())
        if receipt["count"] != 2 or receipt["config_sha256"] != digest(CFG):
            raise ValueError("Expected passing two-group replay smoke before diagnostic generation")
    else:
        draws = draws[:2]
    args.output.mkdir(parents=True, exist_ok=False)
    closure = generate(ctx, draws, args.output)
    report = {"count": len(draws), "config_sha256": digest(CFG), "max_closure": closure,
              "input_reference": plan["reference_context_sha256"], "p5_locked_read": False,
              "outputs": {p.name:digest(p) for p in args.output.glob("*.npz")},
              "driver_sha256": digest(Path(__file__)), "wall_seconds": perf_counter()-start}
    if followup:
        report["precision_config_sha256"] = digest(PRECISION)
    (args.output / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
