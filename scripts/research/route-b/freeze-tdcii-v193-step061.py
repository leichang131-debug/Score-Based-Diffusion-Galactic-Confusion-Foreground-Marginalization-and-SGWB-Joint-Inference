#!/usr/bin/env python3
"""Freeze and independently replay the public two-day 06.1 input identities."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_stationary_operator import ObservationOperator
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import COMPONENTS, stationary_component_psds
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz


PROTOCOL = Path("configs/research/route-b/v193-step061/protocol.json")
RUN = Path("results/research/route-b")
STAGE02 = Path("configs/research/route-b/v193-step0602/protocol.json")
STAGE03 = Path("configs/research/route-b/v193-step0603/protocol.json")
STAGE04 = Path("configs/research/route-b/v193-step0604/protocol.json")
STAGE05 = Path("configs/research/route-b/v193-step0605/protocol.json")
STAGE08 = RUN / "v193-step0608/a800/merged-decision.json"
PLAN = Path("docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.tex")
HANDOFF = RUN / "v193-step060-handoff/manifest.json"
PAIR = RUN / "v193-step0604/density-conservation.npz"
PAIR_RECORD = PAIR.with_suffix(".json")
PHYSICAL_REFERENCE = RUN / "v193-step0604/physical-reference.json"
SPECTRA = RUN / "v193-step0603/spectral-tables.npz"
COVARIANCE_SOURCE = RUN / "v193-step0602/population-forward/streamed-actions.npz"
OBSERVATION_SOURCE = RUN / "v193-step0602/population-retarded/streamed-actions.npz"
SOURCE_INPUT_RECEIPT = RUN / "v193-step0602/input-verification.json"
FRESH_PAIR = Path("configs/research/route-b/tdcii-p5-fresh-pair.json")
LOCAL_FILES = {
    "convergence_archive": Path("runs/route-a/tdcii-p2-convergence/spectral-levels.npz"),
    "guarded_pool_archive": Path("runs/route-a/tdcii-p2-calibration/controlled-pool.npz"),
    "official_catalogue": Path("data/raw/tdcii-training/ComponentParameters/TDCII1.1/GB_Catalog_Alternative.npy"),
}
GEOMETRY = "equal_arm_td, XYZ2, PN0, fractional-frequency TDC II"
GATE = 1e-10
COVARIANCE_SEGMENT_EDGES = (0, 134, 267, 395)
WINDOWS = {16: (0, 190, 379), 32: (0, 182, 363), 64: (0, 166, 331),
           128: (0, 134, 267), 395: (0,)}
PINNED = (
    PLAN, STAGE02, STAGE03, STAGE04, STAGE05, STAGE08, HANDOFF, PAIR, PAIR_RECORD, PHYSICAL_REFERENCE,
    SPECTRA, COVARIANCE_SOURCE, COVARIANCE_SOURCE.with_suffix(".json"),
    OBSERVATION_SOURCE, OBSERVATION_SOURCE.with_suffix(".json"), SOURCE_INPUT_RECEIPT, FRESH_PAIR,
    Path("results/research/route-b/v193-step0604/window-factors.npz"),
    Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz"),
    Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz"),
    Path("scripts/research/route-b/audit-tdcii-v193-step0602-population.py"),
    Path("scripts/research/route-b/verify-tdcii-v19-step02.py"),
    Path("src/sgwb_diffusion/physics/tdcii_coherent_foreground.py"),
    Path("src/sgwb_diffusion/physics/tdcii_pair.py"),
    Path("src/sgwb_diffusion/likelihoods/tdcii_stationary_operator.py"),
    Path("src/sgwb_diffusion/likelihoods/tdcii_stationary_spectrum.py"),
    Path("src/sgwb_diffusion/physics/tdcii_convergence.py"),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def array_sha(value, dtype):
    return sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def relative(actual, reference):
    norm = np.linalg.norm(reference)
    require(norm > 0, "Disclosed observation control must be nonzero")
    return float(np.linalg.norm(actual - reference) / norm)


def blocks(layout):
    first, last = layout["full_fft_bin_inclusive"]
    nbin = last - first + 1

    def window(label, start, positions):
        pos = [int(p) for p in positions]
        return {"id": label, "start": start,
                "positions": pos, "fft_bins": [first + i for i in pos]}

    five = layout["positions"]
    out = [{"id": "five-scattered", "bins_per_day": len(five), "starts": [],
            "windows": [window("five-scattered", None, five)]}]
    for count, starts in WINDOWS.items():
        name = f"f{count}"
        require(all(0 <= start <= nbin - count for start in starts), "Frozen band window out of range")
        out.append({"id": name, "bins_per_day": count, "starts": list(starts),
                    "windows": [window(f"{name}-{start}", start, range(start, start + count)) for start in starts]})
    return out


def column_indices(layout, bins):
    """Index in the complete [day, FFT bin, Re(U XYZ), -Im(U XYZ)] chart."""
    first, last = layout["full_fft_bin_inclusive"]
    nbin = last - first + 1
    bins = np.asarray(bins)
    require(bins.ndim == 1 and bins.dtype.kind in "iu" and bins.size > 0 and
            first <= bins[0] and bins[-1] <= last and (np.diff(bins) > 0).all(),
            "Expected registered, strictly ordered interior bin indices")
    return ((np.arange(layout["days"])[:, None, None] * nbin +
              (bins[None, :, None] - first)) * 6 + np.arange(6)).ravel()


def freeze_content(handoff_path):
    source = read(STAGE02)
    layout = source["observational_layout"]
    response_receipt = read(OBSERVATION_SOURCE.with_suffix(".json"))
    covariance_receipt = read(COVARIANCE_SOURCE.with_suffix(".json"))
    pair = read(PAIR_RECORD)
    paired = pair["new_stationary_on_public_foreground_pair"]
    covariance = read(PHYSICAL_REFERENCE)
    acceptance08 = read(STAGE08)
    require(acceptance08["eligible_for_06_1_short_window_engineering_only"] and
            not acceptance08["D4740_frozen_window_separate_result"]["remote_budget_passed"],
            "Expected scoped 06.0 handoff with full-reference cost limitation")
    require(layout == read(STAGE03)["layout"] == read(STAGE04)["layout"] == read(STAGE05)["layout"]
            and covariance["full_dimension"] == layout["full_real_dimension"]
            and covariance["small_dimension"] == layout["projection_real_dimension"]
            and source["geometry"] == GEOMETRY, "Physical coordinate identities disagree")
    require(response_receipt["passed"] and covariance_receipt["passed"] and pair["passed"] and paired["passed"]
            and response_receipt["artifact_sha256"] == paired["source_archive_sha256"],
            "Disclosed observation receipt does not bind the retarded foreground")
    require(paired["stationary_stream_keys"] == [[2612930633, 2, i] for i in range(4)],
            "Changed shared stationary streams")
    require(response_receipt["coefficients_P_sha256"] == covariance_receipt["coefficients_P_sha256"]
            and response_receipt["coefficients_G_sha256"] == covariance_receipt["coefficients_G_sha256"],
            "Observation and covariance response charts disagree on source-stream custody")
    roster = source["canonical_guard_pool"]
    require(roster["row_count"] == response_receipt["source_count"] == covariance["source_count"]
            and roster["source_ids_sha256"] == response_receipt["source_ids_sha256"] == covariance["source_ids_sha256"],
            "Source roster disagrees across prior receipts")
    by_file = {row["file"]: row["theta"] for row in covariance["matrices"]}
    rng = source["randomness"]
    phase_key = [rng["development_root"], rng["geometry_key"], rng["parameter_center_key"], 0]
    source_probes = read(SOURCE_INPUT_RECEIPT)
    native_probe_ids = source_probes["probe_source_ids"]
    crossing_controls = {
        "single_source_id": native_probe_ids[2],
        "paired_source_ids": native_probe_ids[2:4],
        "split_fft_bin": source["direct_waveform_cases"]["internal_probe_bin_boundary"],
        "raw_probe_ids": native_probe_ids,
        "raw_probe_rows_sha256": source_probes["probe_native_rows_sha256"],
        "civil_midnight_tcb_s": source["direct_waveform_cases"]["seams_tcb_s"][0],
        "day_join_tcb_s": source["direct_waveform_cases"]["seams_tcb_s"][1],
    }
    handoff = read(handoff_path)
    require(handoff["scope"]["eligible_for_06_1_short_window_engineering_only"] and
            handoff["scope"]["geometry"] == "equal_arm_td" and handoff["scope"]["observation_span_days"] == 2
            and handoff["legacy_sampling"] == source["legacy_sampling"]
            and not handoff["held_out_physical_confirmation_opened"],
            "Cross-stage engineering handoff disposition changed")
    return {
        "stage": "v1.9.3 06.1 two-day equal-arm data closure",
        "parent_commit": "d7ef4c5896fb62bc9f914f8701c14102a7ece52c",
        "geometry": GEOMETRY,
        "layout": layout,
        "ladders": blocks(layout),
        "foreground": {
            "phase_epoch_tcb_s": source["phase_epoch_tcb_s"],
            "phase_key": phase_key,
            "archived_realization_keys": rng["realization_keys"],
            "algorithm": "NumPy PCG64 keyed by SeedSequence([root, geometry, center, realization, role, catalogue_row_id]); role 5 P, role 6 G; no day/bin/worker key",
            "source_ids_count": roster["row_count"],
            "source_ids_sha256": roster["source_ids_sha256"],
            "source_ids_archive": LOCAL_FILES["convergence_archive"].as_posix(),
            "observation_renderer": "sequential_retardation",
            "covariance_renderer": "archived_Triangle",
            "archived_phase_coefficient_hashes": {
                kind: response_receipt[f"coefficients_{kind}_sha256"] for kind in ("G", "P")},
        },
        "observations": {
            "laws": ["G", "P"],
            "stationary_components": list(COMPONENTS),
            "stationary_stream_keys": paired["stationary_stream_keys"],
            "injection_theta": paired["injection_code"],
            "pair_foreground_band_point": 1,
            "pair_foreground_realization": 0,
            "pair_archive": PAIR.as_posix(),
            "foreground_archive": OBSERVATION_SOURCE.as_posix(),
            "pair_sha256": paired["observation_sha256"],
        },
        "covariance_points": {"anchor": by_file["anchor.npy"], "paired_midpoint": paired["injection_code"],
                              "archive_19": by_file["cov-19.npy"], "archive_25": by_file["cov-25.npy"]},
        "comparisons": {
            "direct_vs_full_marginal": True,
            "full_covariance_projection": "S C(theta) S^T",
            "five_scattered_overlap": "Compare each window to the five scattered bins only on its shared indices",
            "adjacent_ladder_overlap": "Compare neighboring levels in the same low, middle or high rank on intersecting bins",
            "covariance_slab_edges_full_relative": list(COVARIANCE_SEGMENT_EDGES),
            "covariance_block_axes": ["day", "registered frequency slab", "real or negative imaginary", "channel"],
            "covariance_block_scope": "All ordered slab pairs via Frobenius norms; use each window's intersection with the full-slab boundaries",
        },
        "acceptance": {
            "observation_relative_l2_max": GATE,
            "covariance_relative_frobenius_max": GATE,
            "zero_block_scaled_error_max": GATE,
            "required_rejections": ["swapped_frequency_bins", "missing_day", "conjugation", "wrong_window", "missing_source", "altered_source_phase"],
            "crossing_controls": crossing_controls,
            "all_cross_frequency_and_cross_day_products_retained": True,
            "joint_395_required_separately": True,
        },
        "pinned_repository_sha256": {p.as_posix(): digest(handoff_path if p == HANDOFF else p) for p in PINNED},
        "pinned_local_sha256": source["local_input_sha256"],
        "legacy_sampling": source["legacy_sampling"],
        "held_out_physical_confirmation_opened": False,
        "full_band_production_admitted": False,
    }


def reproduce_coefficients(ids, key, realizations):
    """Reconstruct source streams independently from the original renderer."""
    hashes = {kind: [] for kind in ("G", "P")}
    raw, first_pair = [], None
    for realization in realizations:
        def keyed(role, n):
            return np.random.default_rng(np.random.SeedSequence([*key[:-1], realization, role, int(n)]))
        phase = np.fromiter((keyed(5, n).uniform(0, 2 * np.pi) for n in ids), dtype="<f8", count=len(ids))
        normals = np.asarray([keyed(6, n).normal(size=2) for n in ids])
        g = (normals[:, 0] + 1j * normals[:, 1]) / np.sqrt(2)
        p = np.exp(1j * phase)
        hashes["G"].append(g)
        hashes["P"].append(p)
        raw.append(array_sha(phase, "<f8"))
        if realization == key[-1]:
            first_pair = {"G": array_sha(g, "<c16"), "P": array_sha(p, "<c16"),
                          "native_P_phase": raw[-1]}
    return {kind: array_sha(pool, "<c16") for kind, pool in hashes.items()}, first_pair, raw


def verify_stationary(cfg):
    """Regenerate the common raw time stream underlying the published G/P pair."""
    geometry, obs = cfg["layout"], cfg["observations"]
    length = geometry["days"] * geometry["raw_samples_per_day"]
    dt = geometry["cadence_s"]
    nfft = geometry["fft_samples"]
    bins = np.arange(geometry["full_fft_bin_inclusive"][0], geometry["full_fft_bin_inclusive"][1] + 1)
    starts = geometry["crop_each_side"] + np.arange(geometry["days"]) * geometry["raw_samples_per_day"]
    with np.load(SPECTRA, allow_pickle=False) as spec:
        tables = {name: spec[name] for name in ("frequency_hz", "response", "acc_transfer", "oms_transfer")}
        powers = stationary_component_psds(tables, obs["injection_theta"], spec["hubble_si"].item())
    require(tuple(powers) == COMPONENTS, "Stationary component order changed")
    draws = [draw_stationary_xyz(np.random.default_rng(np.random.SeedSequence(key)), component[1:-1], length, dt)
             for key, component in zip(obs["stationary_stream_keys"], powers.values(), strict=True)]
    raw = np.sum(draws, axis=0)
    transform = ObservationOperator(length, nfft, starts, bins)
    stationary = transform.forward(raw)
    with np.load(PAIR, allow_pickle=False) as blob, np.load(OBSERVATION_SOURCE, allow_pickle=False) as archive:
        fixed = blob["new_gp_paired_observations"]
        foreground = archive["observations"][obs["pair_foreground_band_point"], :, obs["pair_foreground_realization"]]
        np.testing.assert_array_equal(archive["bins"], bins)
        require(array_sha(fixed, "<f8") == obs["pair_sha256"], "Paired archived observation changed")
    regenerated = foreground + stationary
    errors = [relative(value, target) for value, target in zip(regenerated, fixed, strict=True)]
    require(max(errors) <= GATE, "Regenerated stationary mother stream disagrees with disclosed pair")
    return {"raw_shape": list(raw.shape), "component_raw_sha256": {
                name: array_sha(draw, "<f8") for name, draw in zip(COMPONENTS, draws, strict=True)},
            "shared_raw_sha256": array_sha(raw, "<f8"), "shared_full_fft_sha256": array_sha(stationary, "<f8"),
            "published_relative_l2_by_law": dict(zip(obs["laws"], errors, strict=True)),
            "portable_full_observation_sha256": array_sha(regenerated, "<f8"),
            "symmetric_hann_sha256": array_sha(transform.window, "<f8"),
            "retained_time_index_first_last": [[int(start), int(start + nfft - 1)] for start in starts],
            "retained_tcb_seconds_first_last": [[float(geometry["raw_day_starts_tcb_s"][day] +
                                                      geometry["crop_each_side"] * dt),
                                                  float(geometry["raw_day_starts_tcb_s"][day] +
                                                        (geometry["crop_each_side"] + nfft - 1) * dt)]
                                                 for day in range(geometry["days"])],
            "fft_psd_factor": float(transform.window @ transform.window / (2 * dt))}


def validate_manifest(protocol_path, handoff_path=HANDOFF):
    """Bind every frozen coordinate and stream to its original evidence."""
    cfg = read(protocol_path)
    require(cfg == freeze_content(handoff_path), "Frozen 06.1 registration, parent or tracked inputs changed")
    require(all(cfg["legacy_sampling"].values()) and not cfg["held_out_physical_confirmation_opened"],
            "The isolated engineering scope changed")
    for name, expected in cfg["pinned_local_sha256"].items():
        require(digest(name) == expected, f"Frozen local file changed: {name}")
    layout = cfg["layout"]
    with np.load(LOCAL_FILES["convergence_archive"], allow_pickle=False) as bank:
        ids = bank["recommended_guarded_row_ids"]
        parent = bank["recommended_global_row_ids"]
    with np.load(LOCAL_FILES["guarded_pool_archive"], allow_pickle=False) as pool:
        require(np.isin(parent, pool["row_ids"]).all(), "Original power-selected source parent changed")
    foreground = cfg["foreground"]
    require(len(ids) == len(np.unique(ids)) == foreground["source_ids_count"] and np.isin(ids, parent).all()
            and array_sha(ids, "<i8") == foreground["source_ids_sha256"], "Guards, source identity or ordering changed")
    native = np.load(LOCAL_FILES["official_catalogue"], mmap_mode="r", allow_pickle=False)
    controls = cfg["acceptance"]["crossing_controls"]
    require(np.isin(controls["raw_probe_ids"], ids).all()
            and array_sha(native[controls["raw_probe_ids"]], "<f8") == controls["raw_probe_rows_sha256"],
            "Registered physical source controls changed")
    draws, pair, raw_phase = reproduce_coefficients(
        ids, foreground["phase_key"], foreground["archived_realization_keys"])
    require(draws == foreground["archived_phase_coefficient_hashes"], "Source-key replay differs from archived phases")
    coordinate_groups = {}
    for level in cfg["ladders"]:
        for window in level["windows"]:
            idx = column_indices(layout, window["fft_bins"])
            coordinate_groups[window["id"]] = {"packed_real_count": int(idx.size),
                                               "projection_indices_sha256": array_sha(idx, "<i8")}
    require(coordinate_groups["f395-0"]["projection_indices_sha256"] ==
            array_sha(np.arange(layout["full_real_dimension"]), "<i8"), "Full-band map is not identity")
    report = {
        "passed": True,
        "protocol_sha256": digest(protocol_path),
        "handoff_sha256": digest(handoff_path),
        "pinned_repository_hashes_verified": len(cfg["pinned_repository_sha256"]),
        "pinned_local_hashes_verified": len(cfg["pinned_local_sha256"]),
        "canonical_guarded_rows": len(ids),
        "canonical_order_and_unique_ids_sha256": array_sha(ids, "<i8"),
        "replayed_P_G_coefficients_sha256_by_law": draws,
        "raw_P_phase_sha256_by_archived_realization": raw_phase,
        "selected_pair_coefficient_sha256": pair,
        "stationary_replay": verify_stationary(cfg),
        "coordinate_groups": coordinate_groups,
        "legacy_sampling": cfg["legacy_sampling"],
        "held_out_physical_confirmation_opened": False,
    }
    return report


def write_coordinate_map(path, cfg):
    layout = cfg["layout"]
    first, stop = layout["full_fft_bin_inclusive"]
    for level in cfg["ladders"]:
        for window in level["windows"]:
            require(all(first <= i <= stop for i in window["fft_bins"]), "Unregistered projection")
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("window", "local_index", "full_index", "day", "fft_bin",
                         "frequency_hz", "complex_part", "stable_basis_row"))
        nf = layout["fft_samples"] * layout["cadence_s"]
        for level in cfg["ladders"]:
            for window in level["windows"]:
                indices = column_indices(layout, window["fft_bins"])
                for local, full in enumerate(indices):
                    cell, packed = divmod(int(full), 6)
                    day, offset = divmod(cell, stop - first + 1)
                    part, channel = divmod(packed, 3)
                    bin_index = first + offset
                    writer.writerow((window["id"], local, full, day, bin_index, format(bin_index/nf, ".17g"),
                                     ("Re", "-Im")[part], channel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    parser.add_argument("--freeze", action="store_true", help="Write the protocol once from verified prior releases")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--coordinates", type=Path)
    args = parser.parse_args()
    if args.freeze:
        content = freeze_content(args.handoff)
        with args.protocol.open("x") as f:
            json.dump(content, f, indent=2, allow_nan=False)
            f.write("\n")
    replay = validate_manifest(args.protocol, args.handoff)
    if args.coordinates:
        write_coordinate_map(args.coordinates, read(args.protocol))
        replay["coordinate_map_csv_sha256"] = digest(args.coordinates)
    output = json.dumps(replay, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
