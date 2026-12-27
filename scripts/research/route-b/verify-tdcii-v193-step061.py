#!/usr/bin/env python3
"""Independently audit the released 06.1 coordinates, observations and covariance norms."""

import argparse
import csv
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np


CONFIG = Path("configs/research/route-b/v193-step061/protocol.json")
RESULTS = Path("results/research/route-b/v193-step061")
SCRIPTS = Path("scripts/research/route-b")
HANDOFF = Path("results/research/route-b/v193-step060-handoff/manifest.json")
FRESH_PAIR = Path("configs/research/route-b/tdcii-p5-fresh-pair.json")
ENGINE_CONFIG = Path("configs/research/route-a/tdcii-p2-convergence.json")
CATALOGUE = Path("data/raw/tdcii-training/ComponentParameters/TDCII1.1/GB_Catalog_Alternative.npy")
WINDOWS = {16: (0, 190, 379), 32: (0, 182, 363), 64: (0, 166, 331),
           128: (0, 134, 267), 395: (0,)}
SOURCE_RENDERERS = {
    "sequential_retardation": "06.0.2 sequential retarded response, frozen sparse envelopes",
    "archived_Triangle": "06.0.4 historical Triangle harmonic covariance",
}
REJECTIONS = {"swapped_frequency_bins", "missing_day", "conjugation", "wrong_window",
              "missing_source", "altered_source_phase"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text())


def hash_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hash_array(values, dtype):
    return sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def checked_hash(path, signature):
    require(hash_file(path) == signature, f"Changed archived file {path}")


def registered_windows(cfg):
    """Derive memberships from the plan's starts, independent of frozen selectors."""
    first, last = cfg["layout"]["full_fft_bin_inclusive"]
    require((first, last) == (87,481), "Original FFT grid changed")
    windows = {"five-scattered": [87,88,284,285,481]}
    for count, starts in WINDOWS.items():
        for offset in starts:
            windows[f"f{count}-{offset}"] = list(range(first+offset, first+offset+count))
    require(windows == {w["id"]: w["fft_bins"] for stage in cfg["ladders"] for w in stage["windows"]},
            "Frozen selectors disagree with the original six-level schedule")
    return windows


def columns(native_bins, selected_bins):
    lookup = {k: i for i,k in enumerate(native_bins)}
    width = 6*len(native_bins)
    return np.asarray([day*width+6*lookup[k]+coordinate for day,k,coordinate in
                       product((0,1), selected_bins, range(6))], dtype="<i8")


def verify_coordinates(path, cfg, windows, receipt):
    full = windows["f395-0"]
    width = cfg["layout"]["fft_samples"]*cfg["layout"]["cadence_s"]
    row_count = 0
    with path.open(newline="") as source:
        seen = csv.DictReader(source)
        require(seen.fieldnames == ["window","local_index","full_index","day","fft_bin",
                                    "frequency_hz","complex_part","stable_basis_row"],
                "Coordinate map schema changed")
        for name, bins in windows.items():
            expected = columns(full,bins)
            registered = receipt["coordinate_groups"][name]
            require(registered["packed_real_count"] == len(expected) and
                    registered["projection_indices_sha256"] == hash_array(expected,"<i8"),
                    f"Coordinate receipt differs from the source schedule at {name}")
            for row_index, full_index in enumerate(expected):
                row = next(seen, None)
                require(row is not None, "Truncated coordinate map")
                day, day_coord = divmod(int(full_index), 6*len(full))
                fidx, axis = divmod(day_coord, 6)
                fft_bin = full[fidx]
                part, channel = divmod(axis,3)
                actual = (row["window"], int(row["local_index"]), int(row["full_index"]),
                          int(row["day"]), int(row["fft_bin"]), row["complex_part"], int(row["stable_basis_row"]))
                target = (name,row_index,full_index,day,fft_bin,("Re","-Im")[part],channel)
                require(actual == target and float(row["frequency_hz"]) == fft_bin/width,
                        f"Altered physical coordinate map at {name} row {row_index}")
                row_count += 1
        require(next(seen, None) is None, "Unregistered coordinate rows")
    require(row_count == 13440, "Unexpected total coordinate denominator")
    return row_count


def recompute_metric(got, want):
    require(got.shape == want.shape and np.isfinite(got).all() and np.isfinite(want).all(),
            "Unexpected or nonfinite witness observation")
    norm = np.sqrt(np.sum(want*want, axis=-1))
    gap = np.sqrt(np.sum((got-want)**2, axis=-1))
    require(np.all(norm>0), "Paired observations have zero norm")
    return np.stack((gap,norm,norm,gap/norm),axis=-1)


def same(actual, recorded, label, rtol=2e-12):
    np.testing.assert_allclose(actual,recorded,rtol=rtol,atol=0.,err_msg=label)


def block_coordinates(bins, full, cfg):
    edges = cfg["comparisons"]["covariance_slab_edges_full_relative"]
    require(edges == [0,134,267,395], "Covariance partition changed")
    slab_bins = [set(full[lo:hi]) for lo,hi in zip(edges[:-1],edges[1:],strict=True)]
    occupied = [index for index, candidates in enumerate(slab_bins) if candidates.intersection(bins)]
    keys = list(product(range(2),occupied,range(2),range(3)))
    return np.asarray([(*row,*col) for row,col in product(keys,repeat=2)], dtype=np.int16)


def verify_covariance(raw, keys, recorded, acceptance):
    require(raw.shape == (len(keys),4) and np.isfinite(raw).all() and (raw>=0).all(),
            "Incomplete or nonfinite covariance block norms")
    gap, reference, denominator, ratio = raw.T
    zero = reference == 0.
    f_gap, f_reference = np.hypot.reduce(gap), np.hypot.reduce(reference)
    require(f_reference > 0., "Joint covariance norm must be positive")
    global_ratio = f_gap/f_reference
    same(denominator,np.where(zero,f_reference,reference),"Wrong zero-block normalization",rtol=1e-11)
    same(ratio,gap/denominator,"Per-block relative error mismatch")
    same([f_gap,f_reference,f_reference,global_ratio],recorded["global_norms"],
         "Reconstruction of global Frobenius norm differs",rtol=1e-11)
    fine_global = gap / f_reference
    same(ratio.max(),recorded["max_fine_unaggregated_relative_error"],"Fine relative maximum changed")
    same(fine_global.max(),recorded["max_fine_global_scaled_error"],"Fine global-scaled maximum changed",rtol=1e-11)
    # Elementwise subblocks partition the six real components in each
    # frequency-slab pair. Recover physical block Frobenius norms from those
    # disjoint parts; an identically zero physical block uses the global scale.
    coarse = keys[:,[0,1,4,5]]
    distinct, index = np.unique(coarse,axis=0,return_inverse=True)
    coarse_gap, coarse_reference = np.zeros(len(distinct)), np.zeros(len(distinct))
    np.hypot.at(coarse_gap,index,gap)
    np.hypot.at(coarse_reference,index,reference)
    coarse_zero = coarse_reference == 0.
    coarse_ratio = coarse_gap / np.where(coarse_zero,f_reference,coarse_reference)
    coarse_global = coarse_gap / f_reference
    same(coarse_global.max(),recorded["max_block_error"],"Maximum physical block error changed",rtol=1e-11)
    same(coarse_ratio.max(),recorded["max_unaggregated_block_relative_error"],
         "Maximum local diagnostic ratio changed")
    local_exceedance = coarse_ratio > acceptance["covariance_relative_frobenius_max"]
    require(np.count_nonzero(local_exceedance) == recorded["physical_blocks_exceeding_local_relative_tolerance"],
            "Physical local-ratio diagnostic denominator changed")
    same(np.max(coarse_reference[local_exceedance]/f_reference,initial=0.),
         recorded["largest_relative_global_scale_among_physical_local_exceedances"],
         "Relative size of a local diagnostic exceedance changed",rtol=1e-11)
    require(len(keys) == recorded["fine_blocks_count"] and len(distinct) == recorded["blocks_count"]
            and coarse_zero.sum() == recorded["exact_zero_reference_blocks"],
            "Covariance block denominator report changed")
    cross_day = np.count_nonzero((distinct[:,0] != distinct[:,2]) & ~coarse_zero)
    cross_slab = np.count_nonzero((distinct[:,1] != distinct[:,3]) & ~coarse_zero)
    require(cross_day == recorded["cross_day_nonzero_blocks"] and
            cross_slab == recorded["cross_slab_nonzero_blocks"],"Cross-block denominators changed")
    require(re.fullmatch(r"[0-9a-f]{64}",recorded["full_covariance_sha256"]) and
            re.fullmatch(r"[0-9a-f]{64}",recorded["projected_reference_sha256"]),
            "Dense covariance fingerprints were not retained")
    require(global_ratio <= acceptance["covariance_relative_frobenius_max"] and
            np.all(coarse_global <= acceptance["zero_block_scaled_error_max"]) and
            np.all(fine_global <= acceptance["zero_block_scaled_error_max"]),
            "Covariance closure exceeds frozen error bound")
    return (float(global_ratio), float(coarse_global.max()), float(fine_global.max()), len(distinct),
            int(coarse_zero.sum()), int(cross_day), int(cross_slab), int(np.count_nonzero(local_exceedance)))


def verify_overlap_schedule(windows):
    keys = list(windows)
    scattered = set(windows[keys[0]])
    pairs = [(keys[0], window) for window in keys[1:] if not scattered.isdisjoint(windows[window])]
    level_keys = [[f"f{count}-{offset}" for offset in starts] for count,starts in WINDOWS.items()]
    for small,big in zip(level_keys[:-1],level_keys[1:],strict=True):
        pairs.extend(zip(small,big if len(big)>1 else big*len(small),strict=True))
    every_pair = {pair:sorted(set(windows[pair[0]]).intersection(windows[pair[1]])) for pair in pairs}
    require(all(every_pair.values()), "Registered overlap is empty")
    return every_pair


def verify_sources(report, cfg, receipt, windows, local_roster):
    fg = cfg["foreground"]
    for kind in ("observations","covariance"):
        section = report[f"source_{kind}"]
        renderer = "observation_renderer" if kind=="observations" else "covariance_renderer"
        require(section["renderer"] == SOURCE_RENDERERS[fg[renderer]] and section["source_visits_min"] ==
                section["source_visits_max"] == 1 and section["source_count"] == fg["source_ids_count"]
                and section["source_ids_sha256"] == fg["source_ids_sha256"]
                and set(section["selections"]) == set(windows), f"{kind} source identity changed")
    source_obs = report["source_observations"]
    require(source_obs["selections"] == report["source_covariance"]["selections"],
            "Actual response coverage differs between G/P data and covariance")
    if local_roster:
        verify_local_roster(source_obs["selections"],cfg,windows)
    phase = source_obs["phase_identity"]
    schedule = [[*fg["phase_key"][:-1], i] for i in fg["archived_realization_keys"]]
    require(phase["phase_epoch_tcb_s"] == fg["phase_epoch_tcb_s"] and
            phase["seed_keys_without_source_id"] == schedule and
            phase["fixed_uniform_phases_sha256"] == receipt["selected_pair_coefficient_sha256"]["native_P_phase"]
            and phase["fixed_gaussian_coefficients_sha256"] == receipt["selected_pair_coefficient_sha256"]["G"]
            and phase["fixed_unit_phase_coefficients_sha256"] == receipt["selected_pair_coefficient_sha256"]["P"],
            "The source phase realization differs")
    for law in ("G","P"):
        require(phase[f"archived_{law}_coefficient_array_sha256"] ==
                fg["archived_phase_coefficient_hashes"][law],"Phase-bank fingerprint differs")
    crossing = report["crossing_controls"]
    registered = cfg["acceptance"]["crossing_controls"]
    gates = ("single_source_l2","pair_additivity_l2","direct_split_vs_union_l2","literal_fft_vs_finite_sum_l2",
             "per_source_phase_quadrature_vs_gram_frobenius")
    seam = crossing["raw_time_seam_relative"]
    require(set(seam) == {"civil_midnight_tcb_s","day_join_tcb_s"} and
            crossing["passed"] and crossing["drop_source_control_rejected"] and
            crossing["drop_source_relative_mismatch"] > cfg["acceptance"]["observation_relative_l2_max"] and
            crossing["both_sources_reach_both_days_and_frequency_sides"] and
            crossing["phase_key_without_source_id_or_role"] == fg["phase_key"] and
            crossing["source_epoch_tcb_s"] == fg["phase_epoch_tcb_s"] and
            crossing["relative_gate"] == cfg["acceptance"]["observation_relative_l2_max"] and
            all(crossing[key] == registered[key] for key in ("single_source_id","paired_source_ids","split_fft_bin"))
            and all(0 <= v <= crossing["relative_gate"] for v in [*[crossing[k] for k in gates],*seam.values()])
            and all(crossing[k]>0 for k in ("nonzero_cross_frequency_covariance_frobenius",
                                          "nonzero_cross_day_covariance_frobenius")),
            "Physical crossing controls are incomplete or failed")
    negative = report["negative_controls"]
    require(set(negative) == set(cfg["acceptance"]["required_rejections"]) == REJECTIONS and
            all(row["rejected"] is True and row["reason"] for row in negative.values()),
            "Missing or failed altered-input control")
    for label, expected in (("missing_source",fg["source_ids_sha256"]),
                            ("altered_source_phase",receipt["selected_pair_coefficient_sha256"]["native_P_phase"])):
        require(negative[label]["observed_sha256"] != negative[label]["expected_sha256"] == expected,
                f"{label} negative control reported the frozen identity")


def verify_local_roster(coverage, cfg, windows):
    """Independently recount catalogue-source contributions on every requested bin."""
    each = cfg["foreground"]
    source_bank = Path(each["source_ids_archive"])
    for path in (source_bank,CATALOGUE):
        checked_hash(path,cfg["pinned_local_sha256"][path.as_posix()])
    fresh = read(FRESH_PAIR)
    checked_hash(ENGINE_CONFIG,fresh["foreground_engine_config_sha256"])
    engine = read(ENGINE_CONFIG)["spectral_engine"]
    with np.load(source_bank,allow_pickle=False) as archive:
        ids = archive["recommended_guarded_row_ids"]
    require(ids.shape == (each["source_ids_count"],) and hash_array(ids,"<i8") == each["source_ids_sha256"],
            "Physical source registry changed")
    model = np.load(CATALOGUE,mmap_mode="r",allow_pickle=False)
    layout = cfg["layout"]
    carrier = np.rint(model[ids,1]*(layout["fft_samples"]*layout["cadence_s"])).astype(np.int64)
    radius = engine["radius_bins"]
    for name, bins in windows.items():
        counts = np.zeros(len(ids),dtype=np.int64)
        for bin_index in bins:
            counts += np.abs(carrier-bin_index) <= radius
        nonempty = counts != 0
        expected = {
            "bins_per_day": len(bins),
            "nonempty_source_count": int(np.count_nonzero(nonempty)),
            "nonempty_source_ids_sha256": hash_array(ids[nonempty],"<i8"),
            "selected_bins_per_ordered_source_sha256": hash_array(counts,"<i8"),
            "source_bin_incidences_per_day": int(counts.sum()),
            "source_bin_incidences_across_days": int(layout["days"]*counts.sum()),
            "source_ids_counted_by_response_mask": True,
            "sources_in_multiple_selected_bins": int(np.count_nonzero(counts>1)),
        }
        require(coverage[name]==expected,f"Response-selected source coverage changed at {name}")


def verify(protocol, evidence, scripts, local_roster=False):
    cfg = read(protocol)
    report, receipt = read(evidence/"decision.json"), read(evidence/"input-freeze.json")
    acceptance = cfg["acceptance"]
    require(all(acceptance[k] == 1e-10 for k in ("observation_relative_l2_max",
                    "covariance_relative_frobenius_max","zero_block_scaled_error_max")), "Closure gates changed")
    require(report["passed"] is True and receipt["passed"] is True and report["joint_395_passed"] is True
            and report["eligible_for_06_2_engineering"] is True and report["stage"] == cfg["stage"]
            and report["full_band_production_admitted"] is False and cfg["full_band_production_admitted"] is False
            and report["held_out_physical_confirmation_opened"] is False
            and receipt["held_out_physical_confirmation_opened"] is False
            and cfg["held_out_physical_confirmation_opened"] is False
            and report["legacy_sampling"] == receipt["legacy_sampling"] == cfg["legacy_sampling"]
            == {"LC5.9_formal_paused": True,"P6.6.6_original_paused": True},"Changed engineering outcome or pauses")
    require(report["frozen_protocol_sha256"] == receipt["protocol_sha256"] and
            report["coordinates_sha256"] == receipt["coordinate_map_csv_sha256"] and
            np.isfinite(report["wall_seconds"]) and report["wall_seconds"] > 0
            and report["peak_rss_bytes"] > 0,
            "Custody receipt and decision differ")
    for path, signature in cfg["pinned_repository_sha256"].items():
        checked_hash(path,signature)
    archive = evidence/"closure-witness.npz"
    for path, signature in (
        (protocol,report["frozen_protocol_sha256"]), (HANDOFF,receipt["handoff_sha256"]),
        (evidence/"input-freeze.json",report["input_freeze_sha256"]),
        (evidence/"coordinates.csv",report["coordinates_sha256"]), (archive,report["closure_witness_sha256"]),
        (scripts/"run-tdcii-v193-step061.py",report["runner_sha256"]),
    ):
        checked_hash(path,signature)
    require(set(report["implementation_sha256"]) == {"tdcii_v193_step061_direct.py","tdcii_v193_step061_stationary.py"},
            "Independent physical implementations are not recorded")
    for f,sha in report["implementation_sha256"].items():
        checked_hash(scripts/f,sha)
    windows = registered_windows(cfg)
    full = windows["f395-0"]
    nodes = ("anchor","paired_midpoint","archive_19","archive_25")
    require(cfg["observations"]["laws"] == ["G","P"]
            and set(receipt["coordinate_groups"]) == set(windows)
            and set(cfg["covariance_points"]) == set(nodes) == set(report["covariance_block_norms"])
            and len(nodes) == report["parameter_point_count"] and len(windows) == report["window_count"]
            and set(report["observation_norms"]) == set(windows)
            and set(report["overlaps"]) == set(nodes)
            and report["norm_columns"] == ["difference","reference","used_denominator","ratio"],
            "Experimental denominator or norm convention changed")
    coordinate_rows = verify_coordinates(evidence/"coordinates.csv", cfg, windows, receipt)
    verify_sources(report, cfg, receipt, windows, local_roster)
    historical = report["archive_moment_crosscheck"]
    require(set(historical) == {"small_projected_moments_relative",
                   "full_dense_vs_canonical_direct_actions_relative","full_direct_vs_prior_operator_relative"}
            and all(0 <= v <= acceptance["covariance_relative_frobenius_max"] for v in historical.values()),
            "Full-band moment compatibility against 06.0.2 or 06.0.4 was not demonstrated")
    with np.load(cfg["observations"]["pair_archive"],allow_pickle=False) as prior:
        reference = prior["new_gp_paired_observations"]
        prior_densities = prior["new_gp_raw_density"]
    require(reference.shape == (2,4740) and hash_array(reference,"<f8") == cfg["observations"]["pair_sha256"],
            "Disclosed 4740D G/P pair changed")
    obs_max, cov_max, block_max, fine_max = 0.,0.,0.,0.
    total_blocks, fine_blocks, zero_blocks, local_diagnostics = 0,0,0,0
    full_metrics = {}
    overlaps = verify_overlap_schedule(windows)
    with np.load(archive,allow_pickle=False) as raw:
        expected_keys = {f"{kind}_{name}" for name in windows for kind in ("observation","block_coordinates")}
        expected_keys.update(f"blocks_{p}_{name}" for p,name in product(nodes,windows))
        require(set(raw.files) == expected_keys,"Unexpected or missing witness NPZ arrays")
        obs = {name:raw[f"observation_{name}"] for name in windows}
        for name, bins in windows.items():
            selected = reference[:,columns(full,bins)]
            result = recompute_metric(obs[name],selected)
            same(result,report["observation_norms"][name],f"{name} G/P observation norm changed")
            obs_max = max(obs_max,float(result[:,-1].max()))
            keys = block_coordinates(bins,full,cfg)
            np.testing.assert_array_equal(raw[f"block_coordinates_{name}"],keys)
            for point in nodes:
                require(set(report["covariance_block_norms"][point]) == set(windows),
                        f"Short or extra windows at {point}")
                verified = verify_covariance(raw[f"blocks_{point}_{name}"],keys,
                            report["covariance_block_norms"][point][name],acceptance)
                cov,block,fine,physical_blocks,zeros,cross_day,cross_slab,exceedances = verified
                total_blocks += physical_blocks
                fine_blocks += len(keys)
                zero_blocks += zeros
                local_diagnostics += exceedances
                cov_max,block_max,fine_max = max(cov_max,cov),max(block_max,block),max(fine_max,fine)
                if name=="f395-0":
                    require(cross_day>0 and cross_slab>0 and len(keys)==1296 and physical_blocks==36,
                            f"{point}: 395-bin cross-day/cross-slab support was lost")
                    full_metrics[point] = {"relative_frobenius":cov,"max_block_global_scaled_error":block,"max_fine_global_scaled_error":fine,
                                           "cross_day_nonzero_blocks":cross_day,"cross_slab_nonzero_blocks":cross_slab}
        require(obs_max <= acceptance["observation_relative_l2_max"],"Observation closure exceeds frozen tolerance")
        for point in nodes:
            rows = report["overlaps"][point]
            require(len(rows) == len(overlaps) and {(r["left"],r["right"]) for r in rows} == set(overlaps),
                    "Overlap comparisons omitted registered pairs")
            for row in rows:
                left,right = row["left"],row["right"]
                bins = overlaps[left,right]
                require(row["fft_bins"] == bins,"Overlap did not use the shared bins")
                result = recompute_metric(obs[left][:,columns(windows[left],bins)],obs[right][:,columns(windows[right],bins)])
                same(result,row["obs_norms_by_law"],"Overlap G/P observation changed")
                gap,target,denom,rel = row["covariance_norms"]
                require(0<=gap and target==denom>0.,"Invalid overlap covariance metric")
                same(gap/target,rel,"Overlap covariance ratio changed")
                require(rel <= acceptance["covariance_relative_frobenius_max"] and
                        result[:,-1].max() <= acceptance["observation_relative_l2_max"],"Overlap exceeds a frozen gate")
    densities = report["density_coordinate_diagnostics"]
    require(set(densities)==set(nodes),"Missing full covariance density diagnostics")
    for point,row in densities.items():
        direct,dense = np.asarray(row["direct"]),np.asarray(row["raw_dense"])
        require(direct.shape == dense.shape == (2,) and np.isfinite(direct).all() and np.isfinite(dense).all(),
                "Invalid paired full density diagnostic")
        same(np.abs(direct-dense).max(),row["max_abs_delta_nat"],"Reported density diagnostic arithmetic changed")
        if "archived_reference" in row:
            index = [0,19,25].index(int(point.removeprefix("archive_")))
            np.testing.assert_array_equal(row["archived_reference"],prior_densities[index])
            delta = np.abs(dense-prior_densities[index]).max()
            same(delta,row["max_abs_archive_delta_nat"],"Archive comparison changed")
            require(delta <= 0.01,"Retained dense covariance against archive failed")
    return {
        "passed": True, "protocol_sha256": receipt["protocol_sha256"], "decision_sha256": hash_file(evidence/"decision.json"),
        "witness_sha256": report["closure_witness_sha256"], "coordinate_rows_replayed": coordinate_rows,
        "observation_pairs_verified": 2*len(windows), "covariance_window_point_pairs_verified": len(nodes)*len(windows),
        "covariance_ordered_blocks_verified": total_blocks, "fine_covariance_blocks_verified": fine_blocks,
        "zero_covariance_blocks_verified": zero_blocks,
        "physical_blocks_exceeding_local_relative_tolerance_diagnostic": local_diagnostics,
        "overlap_pairs_per_point": len(overlaps), "unique_windows": len(windows),
        "max_observation_relative_l2":obs_max, "max_covariance_relative_frobenius":cov_max,
        "max_covariance_block_global_scaled_error":block_max, "max_fine_global_scaled_error":fine_max,
        "joint_395_by_point":full_metrics,
        "physical_rejection_cases_verified":sorted(REJECTIONS),
        "local_source_coverage_recounted_by_window": bool(local_roster),
        "numeric_recomputation_scope": ("Recompute observations from archived vectors versus frozen full reference. "
            "Recompute full and physical day-by-frequency-slab Frobenius norms from all raw fine subblocks. "
            "Individual dense covariance matrices and altered physical arrays are represented by custody receipts."),
        "eligible_for_06_2_engineering": True, "full_band_production_admitted": False,
        "held_out_physical_confirmation_opened": False, "legacy_sampling":cfg["legacy_sampling"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--evidence","--root",type=Path,default=RESULTS)
    parser.add_argument("--scripts",type=Path,default=SCRIPTS)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--local-roster",action="store_true",
                        help="Read the pinned local TDC II catalogue and recount support in each window")
    opts = parser.parse_args()
    result = json.dumps(verify(opts.protocol,opts.evidence,opts.scripts,opts.local_roster),indent=2,allow_nan=False)+"\n"
    if opts.output:
        with opts.output.open("x") as stream:
            stream.write(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
