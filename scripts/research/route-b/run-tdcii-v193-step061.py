#!/usr/bin/env python3
"""Test direct and projected covariance closure on the registered two-day XYZ2 data."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.physics.foreground import target_band_power
from tdcii_v193_step061_direct import crossing_source_controls, direct_foreground
from tdcii_v193_step061_stationary import (
    direct_observation, direct_stationary_covariance, natural_log_density,
    stationary_multiplier, stationary_realization,
)


CONFIG = Path("configs/research/route-b/v193-step061/protocol.json")
RESULTS = Path("results/research/route-b/v193-step061")
PARENT = Path("configs/research/route-b/v193-step0602/protocol.json")
SCRIPTS = Path("scripts/research/route-b")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
HANDOFF = Path("results/research/route-b/v193-step060-handoff/manifest.json")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(array, dtype="<f8"):
    return sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as blob:
        return dict(blob.items())


def columns(full_bins, selected):
    indices = np.searchsorted(full_bins, selected)
    np.testing.assert_array_equal(full_bins[indices], selected)
    blocks = np.arange(12 * len(full_bins)).reshape(2, len(full_bins), 6)
    return blocks[:, indices].ravel()


def metric(actual, reference, global_norm):
    require(actual.shape == reference.shape, "Direct and projected dimensions differ")
    delta = float(np.linalg.norm(actual - reference))
    target = float(np.linalg.norm(reference))
    denom = target if target else global_norm
    require(np.isfinite(delta) and np.isfinite(target) and denom > 0, "Invalid closure norm")
    return [delta, target, denom, delta / denom]


def guard_row(acceptance, actual, reference, name, typ):
    scale = float(np.linalg.norm(reference))
    values = metric(actual, reference, scale)
    require(values[-1] <= acceptance[typ], f"{name} closure exceeds tolerance: {values[-1]:.4g}")
    return values


def block_metrics(got, want, bins, cfg):
    edges = cfg["comparisons"]["covariance_slab_edges_full_relative"]
    origin = cfg["layout"]["full_fft_bin_inclusive"][0]
    chart = np.arange(len(want)).reshape(2, len(bins), 2, 3)
    keys, indexes = [], []
    for day in range(len(chart)):
        for slab, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            keep = (bins >= origin + lo) & (bins < origin + hi)
            if not keep.any():
                continue
            for part in range(2):
                for channel in range(3):
                    keys.append((day, slab, part, channel))
                    indexes.append(chart[day, keep, part, channel])
    global_norm = float(np.linalg.norm(want))
    results, pairing = [], []
    for key_a, rows in zip(keys, indexes, strict=True):
        for key_b, cols in zip(keys, indexes, strict=True):
            take = np.ix_(rows, cols)
            results.append(metric(got[take], want[take], global_norm))
            pairing.append((*key_a, *key_b))
    return np.asarray(pairing, dtype=np.int16), np.asarray(results)


def combine_frequency_blocks(keys, fine, global_norm):
    """Aggregate differences and reference norms for day-by-frequency-slab pairs.

    The stored fine rows retain the part and channel components of each slab,
    including small cancellation terms. Sum disjoint squared norms before
    dividing by a reference block norm.
    """
    labels = keys[:, [0, 1, 4, 5]]
    unique, assignment = np.unique(labels, axis=0, return_inverse=True)
    pairs = np.empty((len(unique), 4))
    for index in range(len(unique)):
        difference, reference = np.hypot.reduce(fine[assignment == index, :2], axis=0)
        scale = reference if reference else global_norm
        pairs[index] = difference, reference, scale, difference / scale
    return unique, pairs


def overlaps(cfg, groups):
    registered = cfg["ladders"]
    five = groups[registered[0]["windows"][0]["id"]]
    pairs = [("five-scattered", name) for name, bins in groups.items()
             if name != "five-scattered" and np.intersect1d(five, bins).size]
    for before, after in zip(registered[1:-1], registered[2:], strict=True):
        for rank, first in enumerate(before["windows"]):
            second = after["windows"][rank if len(after["windows"]) > 1 else 0]
            pairs.append((first["id"], second["id"]))
    return [(left, right, np.intersect1d(groups[left], groups[right])) for left, right in pairs]


def rejected_inputs(cfg, raw, ids, groups, receipt):
    frozen = "five-scattered"
    bins, law = groups[frozen], cfg["observations"]["laws"][0]
    ref = direct_observation(raw, bins, cfg["layout"])
    c = ref.reshape(2, len(bins), 2, 3)
    mutants = {
        "swapped_frequency_bins": c[:, [1, 0, *range(2, len(bins))]].ravel(),
        "missing_day": c[:1].ravel(),
        "conjugation": (c * np.array([1, -1])[None, None, :, None]).ravel(),
        "wrong_window": direct_observation(raw, bins, cfg["layout"],
                                           window=np.ones(cfg["layout"]["fft_samples"])),
    }
    outcomes = {}
    for key, value in mutants.items():
        try:
            guard_row(cfg["acceptance"], value, ref, key, "observation_relative_l2_max")
        except ValueError as error:
            outcomes[key] = {"rejected": True, "law_used_for_stationary_diagnostic": law, "reason": str(error)}
        else:
            raise ValueError(f"Undetected altered input {key}")
    expected_inputs = {"missing_source": (array_sha(ids[:-1], "<i8"), cfg["foreground"]["source_ids_sha256"])}
    # Recompute the pair's phase ledger with one actual source phase changed.
    from sgwb_diffusion.physics.tdcii_coherent_foreground import source_rng
    phase_key = cfg["foreground"]["phase_key"]
    phase = np.fromiter((source_rng(phase_key, 5, source).uniform(0, 2*np.pi) for source in ids),
                        dtype=np.float64, count=len(ids))
    expected = receipt["selected_pair_coefficient_sha256"]["native_P_phase"]
    require(array_sha(phase) == expected, "Execution phase ledger differs from frozen pair")
    phase[0] += 0.1
    expected_inputs["altered_source_phase"] = (array_sha(phase), expected)
    for key, (actual, expected) in expected_inputs.items():
        try:
            require(actual == expected, f"Frozen chart rejects {key}")
        except ValueError as error:
            outcomes[key] = {"rejected": True, "reason": str(error),
                             "observed_sha256": actual, "expected_sha256": expected}
        else:
            raise ValueError(f"Undetected altered input {key}")
    require(set(outcomes) == set(cfg["acceptance"]["required_rejections"]), "Negative control denominator changed")
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--freeze-receipt", type=Path, default=RESULTS / "input-freeze.json")
    parser.add_argument("--coordinates", type=Path, default=RESULTS / "coordinates.csv")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    start = perf_counter()
    frozen = read(opts.protocol)
    receipt = read(opts.freeze_receipt)
    require(receipt["passed"] and receipt["protocol_sha256"] == file_sha(opts.protocol)
            and receipt["handoff_sha256"] == file_sha(HANDOFF)
            and receipt["coordinate_map_csv_sha256"] == file_sha(opts.coordinates),
            "Inputs must be frozen and verified before 06.1")
    for path, digest in {**frozen["pinned_repository_sha256"], **frozen["pinned_local_sha256"]}.items():
        require(file_sha(path) == digest, f"Frozen data changed: {path}")
    opts.out.mkdir(parents=True, exist_ok=False)
    windows = {window["id"]: np.asarray(window["fft_bins"], dtype=np.int64)
               for level in frozen["ladders"] for window in level["windows"]}
    full = windows["f395-0"]
    packed_idx = {name: columns(full, bins) for name, bins in windows.items()}
    require(all(array_sha(index,"<i8") == receipt["coordinate_groups"][name]["projection_indices_sha256"]
                for name, index in packed_idx.items()), "Packing differs from registered coordinate map")
    layout = frozen["layout"]
    acceptance = frozen["acceptance"]
    obs = frozen["observations"]
    spectra = load_npz(SPECTRA)
    raw = stationary_realization(layout, spectra, obs["injection_theta"], obs["stationary_stream_keys"])
    require(array_sha(raw) == receipt["stationary_replay"]["shared_raw_sha256"], "Shared raw XYZ changed")
    archived = load_npz(obs["pair_archive"])
    full_observation = archived["new_gp_paired_observations"]
    require(array_sha(full_observation) == obs["pair_sha256"], "Original G/P observation binding changed")
    prior = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step0604-physical.py"))
    context, old, kernel, dim, bins, positions, ids, chart, ref = prior["layout_setup"]()
    np.testing.assert_array_equal(bins, full)
    require(dim == layout["full_real_dimension"], "Full chart dimension changed")
    parent = read(PARENT)
    negative = rejected_inputs(frozen, raw, ids, windows, receipt)
    controls = crossing_source_controls(context, ids, parent, acceptance["crossing_controls"])
    require(controls["passed"], "Cross-frequency and cross-day source controls failed")

    fg, obs_sources = direct_foreground(context, old, kernel, ids, windows, parent,
                                        obs["injection_theta"][2:6], "observation")
    for law, key in (("P", "archived_P_coefficient_array_sha256"), ("G", "archived_G_coefficient_array_sha256")):
        require(obs_sources["phase_identity"][key] == frozen["foreground"]["archived_phase_coefficient_hashes"][law],
                f"Direct {law} coefficient stream mismatch")
    observed = {name: value + direct_observation(raw, windows[name], layout)[None, :]
                for name, value in fg.items()}
    observations = {name: [guard_row(acceptance, actual, expected, f"{name}/{law}", "observation_relative_l2_max")
                           for law, actual, expected in zip(obs["laws"], observed[name],
                                                           full_observation[:, indices], strict=True)]
                    for name, indices in packed_idx.items()}
    print("06.1 same-stream observation closure passed at all registered windows", flush=True)
    nodes = np.array(list(frozen["covariance_points"].values()))
    direct, cov_sources = direct_foreground(context, old, kernel, ids, windows, parent, nodes[:, 2:6], "covariance")
    for name in windows:
        require(obs_sources["selections"][name] == cov_sources["selections"][name], f"Changed response support in {name}")
    moments, _, reference_errors = prior["coherent_moments"](context, old, kernel, dim, positions, ids)
    ratios = target_band_power(kernel["band_edges_hz"], nodes[:, 2:6], kernel["hubble_si"].item(),
                               kernel["reference_frequency_hz"].item(), order=kernel["quadrature_order"].item())
    ratios = ratios[:, kernel["populated_band_indices"]] / kernel["uncut_catalogue_power"]
    pairs = overlaps(frozen, windows)
    stores = {f"observation_{name}": row for name, row in observed.items()}
    covariance, compare_overlaps, densities = {}, {}, {}
    for j, (point, theta) in enumerate(frozen["covariance_points"].items()):
        multiplier = stationary_multiplier(layout, spectra, theta)
        original = ref["dense_band_periodic"](
            multiplier, chart["raw_samples_per_day"], chart["fft_samples"], full)
        original += np.einsum("b,bij->ij", ratios[j], moments)
        original = (original + original.T) / 2.
        covariance[point] = {}
        actions = {}
        for name, bins_selected in windows.items():
            c = direct[name][j]
            c += direct_stationary_covariance(bins_selected, layout, multiplier)
            actions[name] = c
            idx = packed_idx[name]
            expected = original[np.ix_(idx, idx)]
            summary = guard_row(acceptance, c, expected, f"{point}/{name}", "covariance_relative_frobenius_max")
            keys, details = block_metrics(c, expected, bins_selected, frozen)
            physical_keys, physical = combine_frequency_blocks(keys, details, summary[1])
            zero = physical[:, 1] == 0.
            fine_global = float(details[:, 0].max() / summary[1])
            global_scaled = physical[:, 0] / summary[1]
            local_exceeds = physical[:, -1] > acceptance["covariance_relative_frobenius_max"]
            require(global_scaled.max() <= acceptance["zero_block_scaled_error_max"]
                    and fine_global <= acceptance["zero_block_scaled_error_max"],
                    f"{point}/{name}: a covariance block differs above the registered global scale")
            stores[f"blocks_{point}_{name}"] = details
            if j == 0:
                stores[f"block_coordinates_{name}"] = keys
            covariance[point][name] = {
                "global_norms": summary, "blocks_count": len(physical_keys),
                "fine_blocks_count": len(keys), "exact_zero_reference_blocks": int(zero.sum()),
                "max_block_error": float(global_scaled.max()),
                "max_unaggregated_block_relative_error": float(physical[:, -1].max()),
                "physical_blocks_exceeding_local_relative_tolerance": int(local_exceeds.sum()),
                "largest_relative_global_scale_among_physical_local_exceedances": float(
                    (physical[local_exceeds, 1] / summary[1]).max(initial=0.)
                ),
                "max_fine_global_scaled_error": fine_global,
                "max_fine_unaggregated_relative_error": float(details[:, -1].max()),
                "full_covariance_sha256": array_sha(c), "projected_reference_sha256": array_sha(expected),
                "cross_day_nonzero_blocks": int(np.count_nonzero((physical_keys[:, 0] != physical_keys[:, 2]) & ~zero)),
                "cross_slab_nonzero_blocks": int(np.count_nonzero((physical_keys[:, 1] != physical_keys[:, 3]) & ~zero)),
            }
        require(covariance[point]["f395-0"]["cross_day_nonzero_blocks"] > 0
                and covariance[point]["f395-0"]["cross_slab_nonzero_blocks"] > 0,
                "395-bin joint covariance lost cross-day or cross-frequency blocks")
        compare_overlaps[point] = []
        for left, right, shared in pairs:
            a, b = (columns(windows[key], shared) for key in (left, right))
            obs_gap = [guard_row(acceptance, va, vb, f"{left}/{right}", "observation_relative_l2_max")
                       for va, vb in zip(observed[left][:, a], observed[right][:, b], strict=True)]
            cov_gap = guard_row(acceptance, actions[left][np.ix_(a, a)], actions[right][np.ix_(b, b)],
                                f"{point}/{left}/{right}", "covariance_relative_frobenius_max")
            compare_overlaps[point].append({"left": left, "right": right, "fft_bins": shared.tolist(),
                                            "obs_norms_by_law": obs_gap, "covariance_norms": cov_gap})
        y = full_observation
        y_direct = observed["f395-0"]
        density_reference = natural_log_density(original, y)
        density_direct = natural_log_density(actions["f395-0"], y_direct)
        densities[point] = {"raw_dense": density_reference.tolist(), "direct": density_direct.tolist(),
                            "max_abs_delta_nat": float(np.abs(density_direct - density_reference).max())}
        if point.startswith("archive_"):
            prior_index = [0, 19, 25].index(int(point.removeprefix("archive_")))
            archived_density = archived["new_gp_raw_density"][prior_index]
            densities[point]["archived_reference"] = archived_density.tolist()
            error = float(np.abs(density_reference - archived_density).max())
            require(error <= 0.01, f"Raw-density coordinate binding changed at {point}")
            densities[point]["max_abs_archive_delta_nat"] = error
        print(f"06.1 {point}: all 14 windows and independent joint 395-bin covariance passed "
              f"({perf_counter()-start:.1f} seconds)", flush=True)

    artifact = opts.out / "closure-witness.npz"
    np.savez_compressed(artifact, **stores)
    report = {
        "passed": True, "stage": frozen["stage"], "frozen_protocol_sha256": file_sha(opts.protocol),
        "input_freeze_sha256": file_sha(opts.freeze_receipt), "coordinates_sha256": file_sha(opts.coordinates),
        "runner_sha256": file_sha(__file__),
        "implementation_sha256": {
            name: file_sha(Path(__file__).with_name(name)) for name in (
                "tdcii_v193_step061_direct.py", "tdcii_v193_step061_stationary.py")},
        "closure_witness_sha256": file_sha(artifact),
        "observation_norms": observations, "covariance_block_norms": covariance,
        "overlaps": compare_overlaps, "joint_395_passed": True, "density_coordinate_diagnostics": densities,
        "source_observations": obs_sources, "source_covariance": cov_sources,
        "archive_moment_crosscheck": reference_errors, "crossing_controls": controls,
        "negative_controls": negative, "window_count": len(windows), "parameter_point_count": len(nodes),
        "norm_columns": ["difference", "reference", "used_denominator", "ratio"],
        "full_band_production_admitted": False, "eligible_for_06_2_engineering": True,
        "legacy_sampling": frozen["legacy_sampling"], "held_out_physical_confirmation_opened": False,
        "wall_seconds": perf_counter() - start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
    }
    (opts.out / "decision.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
