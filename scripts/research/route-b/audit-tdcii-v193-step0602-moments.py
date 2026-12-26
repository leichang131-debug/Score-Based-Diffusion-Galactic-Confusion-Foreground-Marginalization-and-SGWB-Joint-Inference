#!/usr/bin/env python3
"""Replay coherent source assembly, sparse band factors and historical ID assignment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
from sgwb_diffusion.physics.tdcii_coherent_foreground import (
    assemble_factors, pack_xyz, source_coefficients,
)


ROOT = Path("results/research/route-b")
ROUTE_A = ROOT.parent / "route-a"
PREVIOUS = Path("configs/research/route-b/v193-step0601/protocol.json")
STEP_01 = Path("configs/research/route-b/tdcii-v19-step01.json")
FRESH = Path("configs/research/route-b/tdcii-p5-fresh-pair.json")
CALIBRATION = ROUTE_A / "p2-tdcii-calibration/controlled.json"
REFERENCE = ROUTE_A / "p3-tdcii-correlated/finite-window-cache.npz"
DIAGNOSTIC = ROOT / "p66-tdcii-lc5/generator.json"
HISTORICAL_CONFIG = Path("configs/research/route-b/tdcii-p66-lc5.json")
HISTORICAL_RECEIPT = ROOT / "v19-step01/verification.json"
IDENTITY_CAP = 1e-10


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def write_json(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def rel_norm(test, reference):
    denominator = np.linalg.norm(reference)
    return float(np.linalg.norm(test - reference) / denominator) if denominator else (
        0.0 if np.all(test == reference) else float("inf"))


def historical_source_mapping():
    """Rebuild old group-sequential draws in official catalogue ID space."""
    catalogue_config = read(Path("configs/research/shared/tdcii-p1-input-contract.json"))
    catalogue_path = (Path(catalogue_config["data_roots"]["local_training"]) /
                      "ComponentParameters" / catalogue_config["catalogue_members"]["full"])
    fresh = read(FRESH)
    converged = Path(fresh["convergence_archive_path"])
    generator = read(DIAGNOSTIC)
    previous = read(HISTORICAL_RECEIPT)["source_and_phase"]
    historical_config = read(HISTORICAL_CONFIG)
    protocol = read(STEP_01)
    observation = protocol["observation"]
    with np.load(converged, allow_pickle=False) as archive:
        ids = archive["recommended_guarded_row_ids"]
    expected_source_hash = array_sha(ids, "<i8")
    require(expected_source_hash == generator["source_rows_sha256"]
            == previous["guarded_ordered_source_ids_sha256"]
            and len(ids) == protocol["source"]["canonical_count"]
            and len(ids) == len(np.unique(ids)), "Archived guarded source order changed")
    require(file_sha(converged) == fresh["convergence_archive_sha256"], "Historical guard archive digest")
    require(file_sha(REFERENCE) == generator["cache_sha256"], "Historical band cache digest")
    require(file_sha(catalogue_path) == generator["catalogue_sha256"]
            == previous["official_catalogue_file_sha256"], "Official source file digest")
    catalogue = np.load(catalogue_path, mmap_mode="r", allow_pickle=False)
    freq = catalogue[ids, 1]
    with np.load(REFERENCE, allow_pickle=False) as archive:
        edges = archive["band_edges_hz"]
    bands = frequency_band_indices(freq, edges)
    carriers = np.rint(freq * observation["fft_samples"] * observation["cadence_s"]).astype(int)
    full = np.arange(observation["full_fft_bin_inclusive"][0], observation["full_fft_bin_inclusive"][1] + 1)
    narrow = np.array(observation["projection_fft_bins"])
    radius = protocol["source"]["radius_fft_bins"]
    narrow_hit = np.abs(carriers[:, None] - narrow[None, :]) <= radius
    require(narrow_hit.sum(axis=0).tolist() == previous["counts_per_probe_bin"],
            "Archived probe support differs")
    require(array_sha(ids[narrow_hit.any(axis=1)], "<i8")
            == previous["projected_support_ordered_ids_sha256"], "Historical probe IDs")
    groups = np.unique(np.column_stack((carriers, bands)), axis=0)
    # This loop is the historical LC5 grouping and input-order scan.
    legacy_parts = [
        np.flatnonzero((carriers == bin_) & (bands == band))
        for bin_, band in groups if np.any(abs(full - bin_) <= radius)
    ]
    legacy = np.concatenate(legacy_parts)
    no_outside = (carriers >= full[0] - radius) & (carriers <= full[-1] + radius)
    comparator = np.lexsort((bands, carriers))
    np.testing.assert_array_equal(legacy, comparator[no_outside[comparator]])

    narrow_legacy = comparator[narrow_hit.any(axis=1)[comparator]]
    ranks = np.empty(len(ids), dtype=np.int64)
    ranks[comparator] = np.arange(len(ids))
    changed = np.flatnonzero(ranks[narrow_legacy] != np.arange(len(narrow_legacy)))
    require(len(changed) > 0, "No probe detects resequencing of a legacy stream")
    # v1.9 Item 01 used axis positions in this same pair of source orderings.
    first = int(changed[0])
    example = dict(source_id=int(ids[narrow_legacy[first]]),
                   full_one_based_rank=int(ranks[narrow_legacy[first]]) + 1,
                   narrow_one_based_rank=first + 1)
    require(len(changed) == previous["legacy_same_seed_different_draw_rank"]
            and example == previous["legacy_example"], "Expected historical resequencing check")

    namespace = historical_config["diagnostic"]["namespace"]
    tags = historical_config["components"]
    mapping = []
    for index in range(historical_config["diagnostic"]["count"]):
        def rng(tag):
            return np.random.Generator(np.random.PCG64(
                np.random.SeedSequence([namespace, 0, tag, index])))

        whole_p = rng(tags["DWD_phase"]).uniform(0, 2*np.pi, len(legacy))
        whole_g = rng(tags["DWD_gaussian"]).standard_normal((len(legacy), 2)) / np.sqrt(2)
        stream_p, stream_g = rng(tags["DWD_phase"]), rng(tags["DWD_gaussian"])
        # Old response traversal has at most batch_size sources per call.
        # Block sizes need not match for a serial RNG where no other draw occurs.
        cuts = [np.arange(0, len(part), 512) for part in legacy_parts]
        sizes = (np.diff(np.r_[chunks, len(part)])
                 for chunks, part in zip(cuts, legacy_parts, strict=True))
        pieces = np.concatenate(list(sizes))
        block_p = np.concatenate([stream_p.uniform(0, 2*np.pi, size) for size in pieces])
        block_g = np.concatenate(
            [stream_g.standard_normal((size, 2)) for size in pieces]) / np.sqrt(2)
        np.testing.assert_array_equal(whole_p, block_p)
        np.testing.assert_array_equal(whole_g, block_g)
        lookup = np.argsort(ids[legacy])
        mapping.append(dict(old_realization=index,
                            id_order_sha256=array_sha(ids[legacy][lookup], "<i8"),
                            phase_by_id_sha256=array_sha(whole_p[lookup], "<f8"),
                            gaussian_by_id_sha256=array_sha(whole_g[lookup], "<f8")))
    # Separately check the previously accepted v1.9 keyed experiment's whole
    # population fingerprints. Its stream is not reused for any new draw.
    from sgwb_diffusion.physics.tdcii_population import source_phases
    old = protocol["randomness"]
    old_namespace = old["namespaces"]["step_01_identity"]
    for j, index in enumerate(old["pair_indices"]):
        p = source_phases(ids, old_namespace, old["component_tags"]["P_phase"], index)
        # Historical PCG64 order is [namespace, tag, pair, id]. Retain that label order.
        normals = np.array([np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([old_namespace, old["component_tags"]["G_DWD"], index, int(i)])))
            .standard_normal(2) for i in ids]) / np.sqrt(2)
        g = normals[:, 0] + 1j * normals[:, 1]
        require(array_sha(p, "<f8") == previous["P_phase_sha256_by_pair"][j]
                and array_sha(g, "<c16") == previous["G_coefficient_sha256_by_pair"][j],
                "Archived v1.9 source coefficient digest")
    return {
        "passed": True,
        "scope": "Reconstructed LC5 source draw-to-ID mapping without replaying old detector waveforms. Replicated published v1.9 Item 01 whole-catalogue P/G coefficient digests.",
        "catalogue_sha256": generator["catalogue_sha256"],
        "guarded_count": len(ids),
        "guarded_id_sha256": expected_source_hash,
        "historical_drawn_sources": len(legacy),
        "historical_active_group_count": len(legacy_parts),
        "historical_probe_sources": len(narrow_legacy),
        "narrow_ranks_changed": len(changed),
        "archived_example": example,
        "old_namespace": namespace,
        "old_serial_mapping": mapping,
        "replicated_v19_p_phase_sha256": previous["P_phase_sha256_by_pair"],
        "replicated_v19_g_coefficients_sha256": previous["G_coefficient_sha256_by_pair"],
        "new_keyed_stream_excluded_from_historical_replay": True
    }


def calibration(theta, edges, catalogue, hubble, pivot, order):
    target = target_band_power(edges, theta, hubble, pivot, order)
    ratio = target / catalogue
    names = ("log_A1", "alpha1", "log_A2", "alpha2")
    independent_target = []
    for values in theta:
        p = dict(zip(names, values, strict=True))
        def integrand(f):
            x = f / pivot
            omega = 10**p["log_A1"] * x**p["alpha1"]
            omega /= 1 + 10**p["log_A2"] * x**p["alpha2"]
            return 3*hubble**2/(4*np.pi**2) * omega / f**3
        independent_target.append([quad(integrand, left, right, epsrel=1e-12, epsabs=0.)[0]
                                   for left, right in zip(edges[:-1], edges[1:], strict=True)])
    independent_target = np.asarray(independent_target)
    maxerr = float(np.max(np.abs(target - independent_target) / independent_target))
    require(maxerr <= IDENTITY_CAP, "Independent four-parameter quadrature")
    return ratio, maxerr


def response_arrays(path):
    with np.load(path, allow_pickle=False) as raw:
        ids = raw["source_ids"]
        freq = raw["source_frequency_hz"]
        spectrum_frequency = raw["frequencies_hz"]
        cosine, sine = raw["a"], raw["b"]
        rows = raw["source_rows"] if "source_rows" in raw else None
    expected = read(STEP_01)["observation"]
    bins = np.arange(expected["full_fft_bin_inclusive"][0], expected["full_fft_bin_inclusive"][1]+1)
    duration = expected["cadence_s"] * expected["fft_samples"]
    np.testing.assert_allclose(spectrum_frequency, bins / duration, atol=1e-17, rtol=0)
    require(cosine.shape == sine.shape == (len(ids), expected["days"], len(bins), 3)
            and np.shape(freq) == np.shape(ids) and not np.any(freq <= 0),
            "Unexpected physical quadrature axes")
    if rows is not None:
        np.testing.assert_array_equal(freq, rows[:, 1])
    return ids, freq, bins, np.rint(freq * duration).astype(int), cosine, sine


def moments(quadratures, output):
    ids, freq, bins, carrier, cosine, sine = response_arrays(quadratures)
    with np.load(REFERENCE, allow_pickle=False) as r, np.load(
            read(FRESH)["convergence_archive_path"], allow_pickle=False) as convergence:
        edges = r["band_edges_hz"]
        hubble, pivot, gauss_order = (r[k].item() for k in
                                      ("hubble_si", "reference_frequency_hz", "quadrature_order"))
        catalogue_power = convergence["recommended_uncut_band_power"]
        guarded_ids = convergence["recommended_guarded_row_ids"]
    require(np.isin(ids, guarded_ids).all(), "Quadratures must use official guarded row IDs")
    cfg = read(CALIBRATION)
    case_keys = ["figure_8_injection", "box_midpoint", "max_target_box_corner"]
    theta = np.asarray([cfg["physical_points"][case]["theta_gb"] for case in case_keys], dtype=float)
    ratio, power_error = calibration(theta, edges, catalogue_power, hubble, pivot, gauss_order)
    source_band = frequency_band_indices(freq, edges)
    radius = read(STEP_01)["source"]["radius_fft_bins"]
    # Keep 284/285 on different cores in the primary grouping.
    cut = int(np.searchsorted(bins, 285))
    layout = [0, cut, len(bins)]
    partitions = [
        (layout, 1, 1, False, np.arange(len(ids))),
        (layout, 3, 2, True, np.arange(len(ids))[::-1]),
        ([0, 46, 131, 253, 367, len(bins)], 2, 3, True, np.roll(np.arange(len(ids)), 3)),
        ([0, len(bins)], len(ids), 1, False, np.argsort(carrier, kind="stable")),
    ]
    keys = read(PREVIOUS)["physical_stream_roots_reserved_unopened"]
    master = keys["operator_development"]
    geometry = 1
    pair_indices = np.arange(4)
    populated = sorted(np.unique(source_band))
    coordinate_count = cosine.shape[1] * cosine.shape[2] * 6
    # Build deterministic independent probes, including vectors with support
    # only on day 1 or on the low side of the 284/285 interface.
    probe_key = [master, geometry, 602, 70]
    random_class = np.random.default_rng(np.random.SeedSequence(probe_key))
    probes = random_class.standard_normal((4, coordinate_count))
    view = probes.reshape(4, cosine.shape[1], len(bins), 6)
    view[1, 1] = 0.
    view[2, :, cut:] = 0.
    # Probe the individual coordinates with the largest signal power.
    support = np.abs(carrier[:, None] - bins) <= radius
    sorted_index = np.argsort(ids)
    raw_a = cosine * support[:, None, :, None]
    raw_b = sine * support[:, None, :, None]
    c_ref, s_ref = [pack_xyz(raw)[sorted_index].reshape(len(ids), -1) for raw in (raw_a, raw_b)]
    powers_diag = np.sum(c_ref**2+s_ref**2, axis=0)*.5
    ix = np.unique(np.r_[np.argsort(powers_diag)[-18:], np.linspace(
        0, coordinate_count - 1, 40, dtype=int)])
    reference_result = None
    reports = []
    for boundaries, batch, workers, reverse, order in partitions:
        factors = assemble_factors(ids[order], source_band[order], bins, carrier[order],
                                   cosine[order], sine[order], radius, boundaries,
                                   batch, workers, reverse)
        p_by_center = []
        g_by_center = []
        observations = []
        actions = []
        for center_id in range(len(theta)):
            p_initial, g_initial = zip(*(source_coefficients(
                ids[order], [master, geometry, 0, pair]
            ) for pair in pair_indices), strict=True)
            p_initial, g_initial = np.asarray(p_initial), np.asarray(g_initial)
            ordered = np.argsort(ids[order])
            p, g = p_initial[:, ordered], g_initial[:, ordered]
            p_by_center.append(p)
            g_by_center.append(g)
            coeff = np.stack((g, np.exp(1j * p)))
            observations.append(factors.observations(coeff, np.sqrt(ratio[center_id])))
            actions.append(factors.action(probes, ratio[center_id]))
        c_result = dict(ids=factors.ids, p=np.stack(p_by_center), g=np.stack(g_by_center),
                        observations=np.stack(observations), actions=np.stack(actions))
        if reference_result is None:
            reference_result = c_result
            prior_factors = factors
        errors = {name: rel_norm(c_result[name], reference_result[name])
                  for name in ("observations", "actions")}
        for code in ("ids", "p", "g"):
            np.testing.assert_array_equal(c_result[code], reference_result[code])
        np.testing.assert_array_equal(factors.coverage["writes"], np.ones(len(bins), int))
        reports.append(dict(boundaries=boundaries, source_batch_size=batch, worker_threads=workers,
                            reverse_order=reverse, core_candidates=factors.coverage["sources_by_core"],
                            freq_writes_min=1, freq_writes_max=1, **errors))
    a = raw_a[sorted_index]
    b = raw_b[sorted_index]
    labs = source_band[sorted_index]
    # Reconstruct using z A+z* B independently of real-factor assembly.
    positive_branch = (a - 1j*b)/2
    negative_branch = (a + 1j*b)/2
    branch_errors = {}
    for center_id, r in enumerate(ratio):
        coefficient = np.stack((reference_result["g"][center_id],
                                np.exp(1j * reference_result["p"][center_id])))
        coefficient *= np.sqrt(r[labs])
        z = coefficient.reshape(*coefficient.shape, 1, 1, 1)
        obs = pack_xyz((z*positive_branch + z.conj()*negative_branch).sum(axis=2))
        errors = {code: rel_norm(obs[i], reference_result["observations"][center_id, i])
                  for i, code in enumerate(("G", "P"))}
        require(max(errors.values()) <= IDENTITY_CAP, "Positive and negative frequency branches")
        branch_errors[case_keys[center_id]] = errors

    # A miniature dense reference uses independently evaluated quadrature
    # averages of the complex branches and includes covariance and pseudo-
    # covariance. Reference probes intentionally span day and frequency cores.
    phases = np.exp(2j * np.pi * np.arange(8)/8)
    def by_coefficients(coefficients):
        return np.stack([
            pack_xyz(z*positive_branch + z.conj()*negative_branch).reshape(len(ids), -1)
            for z in coefficients
        ])

    avg = by_coefficients(phases)
    # Two Gaussian quadrature nodes in each real coefficient give exact
    # second moments for a circular complex Gaussian source.
    gauss_nodes = np.array([-1-1j, 1-1j, -1+1j, 1+1j])/np.sqrt(2)
    gauss_avg = by_coefficients(gauss_nodes)
    band_actions = []
    semantic = dict()
    for band in populated:
        selected = labs == band
        w = avg[:, selected].reshape(-1, coordinate_count)
        reference = (probes @ w.T) @ w / len(phases)
        trial = prior_factors.action(probes, np.ones(len(edges)-1), band=band)
        err = rel_norm(trial, reference)
        compact_direct = w[:, ix].T @ w[:, ix] / len(phases)
        wg = gauss_avg[:, selected].reshape(-1, coordinate_count)[:, ix]
        dense_gaussian = wg.T @ wg / len(gauss_nodes)
        gp_err = rel_norm(dense_gaussian, compact_direct)
        compact_factors = (
            c_ref[selected][:, ix].T @ c_ref[selected][:, ix]
            + s_ref[selected][:, ix].T @ s_ref[selected][:, ix]
        ) * .5
        comp = rel_norm(compact_factors, compact_direct)
        require(max(err, comp, gp_err) <= IDENTITY_CAP, "Sparse factor vs dense independent moment")
        band_actions.append(trial)
        # Retain evidence of genuine cross-day blocks. Separate exact zeros
        # are expected for carriers outside the chosen frequency split.
        half = coordinate_count // 2
        cross_day = float(np.linalg.norm(trial[1, half:]))
        cross_core = float(np.linalg.norm(trial[2].reshape(cosine.shape[1], len(bins), 6)[:, cut:]))
        semantic[str(int(band))] = dict(
            source_ids=prior_factors.ids[selected].tolist(),
            factor_digest_cosine=array_sha(c_ref[selected], "<f8"),
            factor_digest_sine=array_sha(s_ref[selected], "<f8"),
            independent_matrix_action_relative_error=err,
            independent_dense_probe_relative_error=comp,
            equal_P_G_gauss_quadrature_relative_error=gp_err,
            cross_day_action_norm=cross_day,
            cross_frequency_core_action_norm=cross_core,
        )
    require(max(x["cross_day_action_norm"] for x in semantic.values()) > 0.0
            and max(x["cross_frequency_core_action_norm"] for x in semantic.values()) > 0.0,
            "Cross-day and cross-frequency action must be explicitly exercised")
    band_actions = np.stack(band_actions)
    weighted_errors = [rel_norm(trial, np.einsum("j,jkd->kd", r[populated], band_actions))
                       for trial, r in zip(reference_result["actions"], ratio, strict=True)]
    require(max(weighted_errors) <= IDENTITY_CAP, "Power-weighted covariance reconstruction")

    def triplet(csr):
        return {"data": csr.data, "indices": csr.indices, "indptr": csr.indptr,
                "shape": np.array(csr.shape)}

    storage = {f"{part}_{name}": val for part, factor in
               (("cosine", prior_factors.cosine), ("sine", prior_factors.sine))
               for name, val in triplet(factor).items()}
    raw_artifact = output / "coherent-moments.npz"
    with raw_artifact.open("xb") as handle:
        np.savez_compressed(handle, **reference_result, **storage, source_band=labs, fft_bins=bins,
                            probes=probes, powers=ratio, theta_gb=theta, band_actions=band_actions,
                            dense_probe_indices=ix, pair_indices=pair_indices)
    scores = {
        "passed": True,
        "scope": "Folded native XYZ2 responses on both days, all 395 coordinates before real packing. This qualification panel exercises source overlaps without claiming full catalogue response synthesis or long-window validation.",
        "quadratures_sha256": file_sha(quadratures),
        "response_radius_bins": radius,
        "source_ids": prior_factors.ids.tolist(),
        "independent_root": master,
        "phase_epoch_tcb_s": 0,
        "seed_expansion": "[operator_development,geometry=1,center=0,pair,component=5 or 6,official source id]",
        "realizations_per_model_center": len(pair_indices),
        "common_random_numbers_across_galactic_maps": True,
        "frozen_historical_roots_excluded": sorted(set(keys.values())-{master}),
        "core_overlap_reorder_checks": reports,
        "factor_cache": semantic,
        "real_dimension": coordinate_count,
        "case_keys": case_keys,
        "calibration_max_pointwise_relative_power_error": power_error,
        "independent_both_branches_relative_l2_error_by_case_and_law": branch_errors,
        "source_band_squared_amplitude_vs_covariance_errors": weighted_errors,
        "covariance_factor_same_support_gate": max(max(z[k] for k in ("observations", "actions"))
                                                  for z in reports) <= IDENTITY_CAP,
        "artifacts": {"coherent-moments.npz": file_sha(raw_artifact)},
    }
    require(scores["covariance_factor_same_support_gate"], "Reordered factor computation")
    return scores


def entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadratures", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.legacy_only:
        write_json(args.output/"legacy-order.json", historical_source_mapping())
        print("PASS original catalogue order and source RNG map", flush=True)
    else:
        if args.quadratures is None:
            parser.error("provide --quadratures")
        write_json(args.output/"coherent-moments.json", moments(args.quadratures, args.output))
        print("PASS coherent G/P sums and factorized cross-day/cross-band covariance", flush=True)


if __name__ == "__main__":
    entry()
