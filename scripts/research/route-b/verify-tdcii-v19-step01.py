#!/usr/bin/env python3
"""Run or replay the frozen v1.9 item 01 TDC II observation identity check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_detector import (
    midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings,
)
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
from sgwb_diffusion.physics.tdcii_population import source_phases
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

PROTOCOL = Path("configs/research/route-b/tdcii-v19-step01.json")
RESULTS = Path("results/research/route-b")
ARCHIVE = RESULTS / "p66-tdcii-lc5"
SUPPORT = RESULTS / "p66-tdcii-lc57/physical/cohort"
FRESH = Path("configs/research/route-b/tdcii-p5-fresh-pair.json")
CACHE = RESULTS.parent / "route-a/p3-tdcii-correlated/finite-window-cache.npz"


def check(condition, name):
    if not condition:
        raise ValueError(name)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(x, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=dtype)).hexdigest()


def pack(x):
    z = x @ XYZ_BASIS.T
    return np.concatenate((z.real, -z.imag), axis=-1)


def projection(protocol):
    f = protocol["observation"]
    bins = np.arange(f["full_fft_bin_inclusive"][0], f["full_fft_bin_inclusive"][1] + 1)
    positions = np.asarray(f["positions"])
    index = np.arange(f["full_real_dimension"]).reshape(f["days"], len(bins), 6)[:, positions].ravel()
    np.testing.assert_array_equal(bins[positions], f["projection_fft_bins"])
    np.testing.assert_array_equal(XYZ_BASIS, f["basis"])
    # Independently enumerate every packed coordinate in contract order.
    np.testing.assert_array_equal(index, [
        (d * len(bins) + j) * 6 + k
        for d in range(f["days"]) for j in positions for k in range(6)
    ])
    check(len(set(index)) == f["projection_real_dimension"], "projection size")
    return bins, positions, index


def audit_inputs(protocol, index):
    for path, checksum in protocol["pinned_sha256"].items():
        check(digest(Path(path)) == checksum, f"changed registered input: {path}")
    generation = read(ARCHIVE / "generator.json")
    with np.load(ARCHIVE / "diagnostic.npz", allow_pickle=False) as old:
        states = old["states"]
    check(digest(ARCHIVE / "diagnostic.npz") == generation["states_sha256"], "historical file hash")
    check(states.shape == (2, 64, 4740) and np.isfinite(states).all(), "historical axes")
    check([array_hash(row) for row in states.reshape(-1, 4740)] == generation["realization_value_hashes"],
          "historical row hashes")
    with np.load(RESULTS / "p66-tdcii-lc55/model-inputs.npz", allow_pickle=False) as lc55:
        np.testing.assert_array_equal(index, lc55["positions"])
    with np.load(SUPPORT / "train.npz", allow_pickle=False) as train:
        center_ids = train["center"]
    with np.load(SUPPORT / "reference.npz", allow_pickle=False) as ref:
        centers = ref["theta"][np.unique(center_ids)]
    scope = protocol["parameter_support"]
    check(scope["prior"] == read(RESULTS / "p66-tdcii-lc59/plan.json")["prior"], "registered prior")
    limits = np.asarray(scope["prior"]["bounds_code"])
    check(center_ids.size == scope["existing_training_rows"] and
          centers.shape == (scope["existing_training_centers"], 10), "training inputs")
    check(np.all((centers >= limits[:, 0]) & (centers <= limits[:, 1])), "training support inside prior")
    five = states[..., index]
    return generation, {
        "archived_rows_checked": 128,
        "archived_projection": {law: array_hash(five[i]) for i, law in enumerate(("G", "P"))},
        "prior": scope["prior"],
        "training_center_sha256": array_hash(centers),
        "training_center_indices": np.unique(center_ids).tolist(),
        "training_min_code": centers.min(axis=0).tolist(),
        "training_max_code": centers.max(axis=0).tolist(),
    }


def coeff_g(ids, namespace, tag, pair):
    def one(source_id):
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([namespace, tag, pair, int(source_id)])))
        return rng.standard_normal(2)
    co = np.array([one(i) for i in ids]) / np.sqrt(2)
    return co[:, 0] + 1j * co[:, 1]


def batches(rows, carrier, bands, batch_size, reverse):
    order = np.lexsort((bands, carrier))
    ordered_group = np.column_stack((carrier[order], bands[order]))
    groups = np.split(order, np.flatnonzero(np.any(np.diff(ordered_group, axis=0), axis=1)) + 1)
    if reverse:
        groups = [group[::-1] for group in groups[::-1]]
    for group in groups:
        for offset in range(0, len(group), batch_size):
            sub = group[offset:offset + batch_size]
            yield carrier[sub[0]], sub, rows[sub]


def foreground(ctx, carrier, bands, coeff, bins, reverse=False):
    from Triangle.TDIFly import TDIFlyGB

    _, _, layout, _, driver, orbit, _, rows, amplitude, engine, pilot, _, _ = ctx
    nfft = layout["fft_samples"]
    count = layout["raw_samples_per_segment"]
    cadence = layout["cadence_s"]
    crop = (count - nfft) // 2
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    generators = [TDIFlyGB(orbit, xyz2_p_strings(),
                           driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                           Nsparse=engine["envelope_samples"],
                           drop_points=pilot["waveform_drop_points"]) for d in range(2)]
    out = np.zeros((2, len(coeff[0]), 2, len(bins), 6))
    for center, ix, subset in batches(rows, carrier, bands, engine["batch_size"], reverse):
        active = np.flatnonzero(np.abs(bins - center) <= engine["radius_bins"])
        if not len(active):
            continue
        weights = coeff[..., ix] * amplitude[ix]
        params = tdifly_parameters(subset)
        for day, gen in enumerate(generators):
            env = complex_envelope(gen(params, domain="frequency"), gen, subset[:, 1], harmonic)
            a, b = windowed_branches(env, subset[:, 1], bins[active][None], harmonic, nfft, cadence)
            if reverse:
                # Independently combine phase quadratures in packed coordinates.
                c, s = pack(a+b), pack(1j*(a-b))
                value = (weights.real @ c.reshape(len(ix), -1)
                         + weights.imag @ s.reshape(len(ix), -1)).reshape(2, -1, len(active), 6)
            else:
                value = pack((weights @ a.reshape(len(ix), -1)
                              + weights.conj() @ b.reshape(len(ix), -1)).reshape(2, -1, len(active), 3))
            out[:, :, day][:, :, active] += value
    return out



def phase_convention(ctx, ids, bins, phases):
    """Check Triangle's nonzero phase0 against explicitly rotated zero-phase branches."""
    from Triangle.TDIFly import TDIFlyGB

    _, _, layout, _, driver, orbit, _, rows, _, engine, pilot, _, _ = ctx
    nfft = layout["fft_samples"]
    dt = layout["cadence_s"]
    starts = layout["retained_start_indices"] - layout["raw_start_indices"][0]
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    probes = []
    # Fixed low, middle and high FFT bins. A tie uses the smallest official row ID.
    for fft_bin in bins[[0, 2, 4]]:
        select = np.lexsort((ids, np.abs(rows[:, 1]*nfft*dt - fft_bin)))[0]
        zero = rows[select:select+1]
        shifted = zero.copy()
        shifted[:, 5] = phases[select]
        z = np.exp(1j * shifted[0, 5])
        for day, start in enumerate(starts):
            gen = TDIFlyGB(orbit, xyz2_p_strings(), driver.time_tcb_s[start:start+nfft],
                          Nsparse=engine["envelope_samples"], drop_points=pilot["waveform_drop_points"])

            def branches(row):
                env = complex_envelope(gen(tdifly_parameters(row), domain="frequency"),
                                       gen, row[:, 1], harmonics)
                return windowed_branches(env, row[:, 1], np.array([[fft_bin]]), harmonics, nfft, dt)

            a, b = branches(zero)
            c, d = branches(shifted)
            expected = c + d
            denom = np.max(np.abs(expected))
            check(denom > 0, "phase probe must have positive response")
            err = float(np.max(np.abs(z*a + z.conjugate()*b - expected))/denom)
            wrong = float(np.max(np.abs(z.conjugate()*a + z*b - expected))/denom)
            probes.append(dict(official_row_id=int(ids[select]), fft_bin=int(fft_bin),
                               day=day, phase_rad=float(shifted[0, 5]),
                               peak_relative_error=err, reversed_phase_error=wrong))
    return probes


def stationary(ctx, narrow, protocol):
    _, _, layout, _, driver, orbit, theta, _, _, _, _, pair, hubble = ctx
    n, dt = len(driver.time_tcb_s), driver.cadence_s
    f = np.fft.rfftfreq(n, dt)[1:-1]
    nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    nlon = pair["sky_quadrature"]["longitude_nodes"]
    sky = [(2*np.pi*i/nlon, np.arcsin(x), w/(2*nlon))
           for i in range(nlon) for x, w in zip(nodes, weights)]
    t = snapshot_xyz_tables(midpoint_sensitivity(orbit, driver.time_tcb_s[0], n*dt), f, sky)
    _, ast, sw = spectrum_components(f, theta)
    psds = {"ACC": theta[0]**2 * (t["acc_transfer"] * 1e-30),
            "OMS": theta[1]**2 * (t["oms_transfer"] * 1e-24),
            "AST": sgwb_xyz_psd(f, ast, t["response"], hubble),
            "SW": sgwb_xyz_psd(f, sw, t["response"], hubble)}
    spec = protocol["randomness"]
    root = spec["namespaces"]["step_01_identity"]
    full_parts, narrow_parts, shared = [], [], []
    for component, psd in psds.items():
        full_rows, narrow_rows, hashes = [], [], []
        for index in spec["pair_indices"]:
            rng = np.random.Generator(np.random.PCG64(
                np.random.SeedSequence([root, 0, spec["component_tags"][component], index])))
            xyz = draw_stationary_xyz(rng, psd, n, dt).reshape(2, -1, 3)
            full_spectrum = tdcii_spectra(xyz, layout)
            narrow_spectrum = tdcii_spectra(xyz, narrow)
            check(full_spectrum.fft_psd_factor == narrow_spectrum.fft_psd_factor, "FFT PSD factor")
            hashes.append(array_hash(xyz))
            full_rows.append(pack(full_spectrum.fft_xyz))
            narrow_rows.append(pack(narrow_spectrum.fft_xyz))
        full_parts.append(full_rows)
        narrow_parts.append(narrow_rows)
        shared.append(hashes)
    return np.array(full_parts), np.array(narrow_parts), dict(zip(psds, shared, strict=True))


def peak_relative(x, y):
    # Evaluate each leading batch, day, and channel part separately across frequency.
    peak = np.max(np.abs(y), axis=-2)
    err = np.max(np.abs(x-y), axis=-2)
    check(np.all(err[peak == 0] == 0), "nonzero where reference is zero")
    return np.divide(err, peak, out=np.zeros_like(peak), where=peak != 0)


def run(protocol, generation, bins, positions):
    context = runpy.run_path("scripts/research/route-b/run-tdcii-p6-pn.py")
    ctx = context["load_context"](point_index=1)
    _, _, layout, freq, driver, _, theta, rows, _, engine, _, _, _ = ctx
    f, s, rng = (protocol[k] for k in ("observation", "source", "randomness"))
    np.testing.assert_array_equal(theta, protocol["parameter_support"]["identity_theta_code"])
    np.testing.assert_array_equal(layout["rfft_bin_indices"], bins)
    np.testing.assert_array_equal(layout["raw_start_indices"] * f["cadence_s"], f["raw_day_starts_tcb_s"])
    check(layout["cadence_s"] == f["cadence_s"] and layout["fft_samples"] == f["fft_samples"]
          and layout["raw_samples_per_segment"] == f["raw_samples_per_day"]
          and (layout["raw_samples_per_segment"] - layout["fft_samples"]) // 2 == f["crop_each_side"],
          "registered time window")
    config = read(FRESH)
    convergence = Path(config["convergence_archive_path"])
    check(digest(convergence) == config["convergence_archive_sha256"], "convergence archive")
    with np.load(convergence, allow_pickle=False) as input_file:
        ids = input_file["recommended_guarded_row_ids"].astype("<i8")
    check(len(ids) == s["canonical_count"] and len(np.unique(ids)) == len(ids) and ids.min() >= 0
          and array_hash(ids, "<i8") == generation["source_rows_sha256"], "catalogue ID identity and uniqueness")
    check(np.all(rows[:, 5] == 0) and engine["radius_bins"] == s["radius_fft_bins"], "phase zero and carrier radius")
    check(digest(CACHE) == generation["cache_sha256"], "frozen finite-window cache")
    check(driver.cadence_s == layout["cadence_s"], "driver cadence")
    with np.load(CACHE, allow_pickle=False) as cache:
        bands = frequency_band_indices(rows[:, 1], cache["band_edges_hz"])
    carrier = np.rint(rows[:, 1] * f["fft_samples"] * f["cadence_s"]).astype(int)
    mask = np.abs(carrier[:, None] - bins[positions]) <= s["radius_fft_bins"]
    support = np.flatnonzero(mask.any(axis=1))
    check(mask.sum(axis=0).tolist() == s["projection_counts"] and len(support) == s["projection_union_count"],
          "source contribution by bin")
    legacy_full = np.lexsort((bands, carrier))
    legacy_narrow = legacy_full[mask.any(axis=1)[legacy_full]]
    legacy_rank = np.empty(len(ids), dtype=int)
    legacy_rank[legacy_full] = np.arange(len(ids))
    changed = legacy_rank[legacy_narrow] != np.arange(len(legacy_narrow))

    root = rng["namespaces"]["step_01_identity"]
    tags = rng["component_tags"]
    pair_indices = rng["pair_indices"]
    phases = np.stack([source_phases(ids, root, tags["P_phase"], r) for r in pair_indices])
    cg = np.stack([coeff_g(ids, root, tags["G_DWD"], r) for r in pair_indices])
    reversed_support = support[::-1]
    for i, pair in enumerate(pair_indices):
        np.testing.assert_array_equal(phases[i, reversed_support],
                                      source_phases(ids[reversed_support], root, tags["P_phase"], pair))
        np.testing.assert_array_equal(cg[i, reversed_support],
                                      coeff_g(ids[reversed_support], root, tags["G_DWD"], pair))
    check(np.all((0 <= phases) & (phases < 2*np.pi)) and np.isfinite(cg).all(), "finite phases/coefficients")
    check(not np.array_equal(phases[0], phases[1]) and not np.array_equal(cg[0], cg[1]), "independent pairs")
    probes = phase_convention(ctx, ids, bins[positions], phases[0])
    check(all(p["peak_relative_error"] <= protocol["acceptance"]["direct_foreground_peak_relative"] for p in probes),
          "phase applied at the Triangle epoch")
    check(all(p["reversed_phase_error"] > protocol["acceptance"]["direct_foreground_peak_relative"] for p in probes),
          "wrong phase sign was not detected")
    coeff = np.stack([cg, np.exp(1j * phases)])
    print("Verified catalogue ID and keyed phase replay", flush=True)
    full_fg = foreground(ctx, carrier, bands, coeff, bins)
    print("Computed both laws on all 395 bins", flush=True)
    # Recompute coefficients on the masked catalogue itself. Untouched mask rows stay zero.
    direct_coeff = np.zeros_like(coeff)
    for j, i in enumerate(pair_indices):
        direct_coeff[0, j, reversed_support] = coeff_g(ids[reversed_support], root, tags["G_DWD"], i)
        direct_coeff[1, j, reversed_support] = np.exp(1j * source_phases(
            ids[reversed_support], root, tags["P_phase"], i))
    direct_fg = foreground(ctx, carrier, bands, direct_coeff, bins[positions], reverse=True)
    narrow_layout = {**layout, "rfft_bin_indices": bins[positions]}
    full_st, direct_st, component_raw_hashes = stationary(ctx, narrow_layout, protocol)
    np.testing.assert_array_equal(full_st[..., positions, :], direct_st)
    common = full_st.sum(axis=0)
    full = full_fg + common[None]
    direct = direct_fg + direct_st.sum(axis=0)[None]
    arrays = {
        "full": full.reshape(2, len(pair_indices), -1),
        "canonical_projection": full[..., positions, :].reshape(2, len(pair_indices), -1),
        "direct": direct.reshape(2, len(pair_indices), -1),
        "full_foreground": full_fg.reshape(2, len(pair_indices), -1),
        "direct_foreground": direct_fg.reshape(2, len(pair_indices), -1),
        "shared_stationary": full_st.reshape(4, len(pair_indices), -1),
        "direct_stationary": direct_st.reshape(4, len(pair_indices), -1),
        "frequencies_hz": freq.copy(),
    }
    order = np.flatnonzero(changed)
    earliest = int(order[0])
    return arrays, {
        "official_catalogue_file_sha256": generation["catalogue_sha256"],
        "guarded_ordered_source_ids_sha256": array_hash(ids, "<i8"),
        "projected_support_ordered_ids_sha256": array_hash(ids[support], "<i8"),
        "guarded_source_count": len(ids), "projected_unique_source_count": len(support),
        "counts_per_probe_bin": mask.sum(axis=0).tolist(),
        "phase_epoch_tcb_s": s["phase_epoch_tcb_s"],
        "raw_day_starts_tcb_s": driver.time_tcb_s.reshape(2, -1)[:, 0].tolist(),
        "retained_day_starts_tcb_s": (layout["retained_start_indices"] * driver.cadence_s).tolist(),
        "fft_psd_factor": float(np.dot(np.hanning(f["fft_samples"]), np.hanning(f["fft_samples"])) /
                                (2*f["cadence_s"])),
        "stationary_time_stream_sha256_shared_within_each_pair": component_raw_hashes,
        "P_phase_sha256_by_pair": [array_hash(row) for row in phases],
        "G_coefficient_sha256_by_pair": [array_hash(row, "<c16") for row in cg],
        "exact_id_reindex_checks_per_law_pair": len(support),
        "phase_convention_direct_Triangle_probes": probes,
        "legacy_same_seed_different_draw_rank": int(changed.sum()),
        "legacy_example": {"source_id": int(ids[legacy_narrow[earliest]]),
                           "full_one_based_rank": int(legacy_rank[legacy_narrow[earliest]]) + 1,
                           "narrow_one_based_rank": earliest + 1},
    }


def checks(a, protocol, index):
    limit = protocol["acceptance"]["direct_foreground_peak_relative"]
    y, sy = a["full"], a["canonical_projection"]
    k = len(protocol["randomness"]["pair_indices"])
    check(y.shape == (2, k, 4740) and sy.shape == a["direct"].shape == (2, k, 60), "observation shape")
    check(all(np.isfinite(v).all() for v in a.values()), "all arrays finite")
    np.testing.assert_array_equal(sy, y[..., index])
    np.testing.assert_array_equal(a["direct_stationary"], a["shared_stationary"][..., index])
    np.testing.assert_array_equal(y, a["full_foreground"] + a["shared_stationary"].sum(axis=0)[None])
    np.testing.assert_array_equal(a["direct"], a["direct_foreground"] + a["direct_stationary"].sum(axis=0)[None])
    check(np.unique(y.reshape(-1, 4740), axis=0).shape[0] == 2*k, "distinct observations")
    rows = {}
    for i, law in enumerate(("G", "P")):
        rows[law] = []
        for j in range(k):
            ref = sy[i, j].reshape(2, 5, 6)
            fg = a["full_foreground"][i, j, index].reshape(2, 5, 6)
            got = a["direct"][i, j].reshape(2, 5, 6)
            fg_got = a["direct_foreground"][i, j].reshape(2, 5, 6)
            e_fg, e_total = peak_relative(fg_got, fg), peak_relative(got, ref)
            check(max(e_fg.max(), e_total.max()) <= limit, f"{law} pair {j}: projection")
            wrong_sign = got * np.array([1, 1, 1, -1, -1, -1])
            check(peak_relative(wrong_sign, ref).max() > limit, "wrong imaginary sign was not detected")
            check(peak_relative(got[:, ::-1], ref).max() > limit, "wrong frequency order was not detected")
            rows[law].append(dict(pair=j, full_sha256=array_hash(y[i, j]),
                                  canonical_projection_sha256=array_hash(sy[i, j]),
                                  max_direct_foreground_peak_relative=float(e_fg.max()),
                                  max_direct_total_peak_relative=float(e_total.max())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_group = parser.add_mutually_exclusive_group(required=True)
    run_group.add_argument("--rebuild-to", type=Path, help="Fresh output directory; requires verified raw inputs")
    run_group.add_argument("--verify", type=Path, help="Existing evidence directory; uses only tracked inputs")
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    check(all(protocol["sampling"].values()), "sampling must remain paused")
    bins, positions, index = projection(protocol)
    generation, audit = audit_inputs(protocol, index)
    if args.verify:
        receipt = read(args.verify / "verification.json")
        evidence = args.verify / "observations.npz"
        check(digest(evidence) == receipt["observations_npz_sha256"]
              and digest(PROTOCOL) == receipt["protocol_sha256"] and audit == receipt["historical_and_prior"],
              "archive or frozen protocol hash")
        with np.load(evidence, allow_pickle=False) as z:
            observation = checks(dict(z), protocol, index)
        check(receipt["status"] == "passed" and receipt["sampling"] == protocol["sampling"],
              "archived disposition")
        check(digest(Path(__file__)) == receipt["verification_program_sha256"], "verification program hash")
        committed_protocol = subprocess.check_output(
            ["git", "show", f"{receipt['protocol_commit']}:{PROTOCOL}"])
        check(committed_protocol == PROTOCOL.read_bytes(), "protocol registration receipt")
        check(index.tolist() == receipt["real_projection_indices"] and
              array_hash(index, "<i8") == receipt["index_sha256"], "projection index receipt")
        check(observation == receipt["observations"], "archive replay changed")
        print("PASS v1.9 step 01 archived observations, projection, and frozen inputs")
        return

    start = perf_counter()
    check(os.environ.get("OPENBLAS_NUM_THREADS") == "1" and os.environ.get("OMP_NUM_THREADS") == "1",
          "Use the preregistered one-thread limits")
    out = args.rebuild_to
    out.mkdir(exist_ok=False)
    registration = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(PROTOCOL)],
                                           text=True).strip()
    check(subprocess.check_output(["git", "show", f"{registration}:{PROTOCOL}"]) == PROTOCOL.read_bytes(),
          "registration must be committed first")
    arrays, source = run(protocol, generation, bins, positions)
    f = protocol["observation"]
    np.testing.assert_array_equal(arrays["frequencies_hz"],
                                  np.fft.rfftfreq(f["fft_samples"], f["cadence_s"])[bins])
    observation = checks(arrays, protocol, index)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    budget = protocol["acceptance"]["resource_budget"]
    elapsed = perf_counter() - start
    check(rss <= budget["peak_rss_gib"] * 1024**3 and elapsed <= budget["wall_seconds"], "resource budget")
    evidence_file = out / "observations.npz"
    np.savez_compressed(evidence_file, **arrays)
    result = dict(status="passed", protocol_commit=registration, protocol_sha256=digest(PROTOCOL),
                  verification_program_sha256=digest(Path(__file__)),
                  observations_npz_sha256=digest(evidence_file), real_projection_indices=index.tolist(),
                  index_sha256=array_hash(index, "<i8"), historical_and_prior=audit, source_and_phase=source,
                  observations=observation, used_namespaces=[protocol["randomness"]["namespaces"]["step_01_identity"]],
                  sampling=protocol["sampling"],
                  resources=dict(wall_seconds=elapsed, peak_rss_bytes=rss, cpu_threads=1,
                                 python=sys.version.split()[0], numpy=np.__version__))
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS v1.9 step 01 reconstruction, source/phase identity, and projection")
    print(json.dumps(observation, indent=2))


if __name__ == "__main__":
    main()
