#!/usr/bin/env python3
"""Independently replay the archived numerical evidence for 06.0.2."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

R = Path("results/research/route-b/v193-step0602")
C = Path("configs/research/route-b/v193-step0602/protocol.json")
S = Path("scripts/research/route-b")
A = Path("scripts/research/route-a")


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def array_sha(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def check_manifest(root):
    manifest = root/"SHA256SUMS"
    entries = {}
    for row in manifest.read_text().splitlines():
        checksum, name = row.split("  ", 1)
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts and name == path.as_posix()
                and name not in entries, f"Malformed published path {name}")
        require(checksum == sha(root/path), f"Changed published file {name}")
        entries[name] = checksum
    paths = {p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.is_file() and not p.name.startswith(".") and p != manifest}
    require(set(entries) == paths, "Manifest entries differ from release files")
    return len(entries)


def metrics(sig, ref):
    axis = tuple(range(1, sig.ndim))
    return float(np.max(np.linalg.norm((sig-ref).reshape(len(sig),-1),axis=1)
                        / np.linalg.norm(ref.reshape(len(ref),-1),axis=1)))


def waveforms(root,cfg,checked):
    report = read(root/"waveform-verification.json")
    file = root/"waveform-quadratures.npz"
    require(report["quadratures_sha256"] == sha(file) and report["protocol_sha256"] == sha(C),
            "Waveform receipt and fixture mismatch")
    layout = cfg["observational_layout"]
    gates = cfg["acceptance"]
    tol = gates["full_rate_round_trip_max_relative"]
    refines = gates["consecutive_expansion_limit"]
    with np.load(file,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["source_ids"],checked["probe_source_ids"])
        require(len(np.unique(f["source_ids"])) == 8 and
                array_sha(f["source_rows"],"<f8") == checked["probe_native_rows_sha256"],
                "Changed official source rows")
        np.testing.assert_array_equal(f["source_rows"][:,1], f["source_frequency_hz"])
        np.testing.assert_array_equal(f["fft_bins"],np.arange(87,482))
        np.testing.assert_allclose(f["frequencies_hz"], f["fft_bins"] / (
            layout["fft_samples"] * layout["cadence_s"]), rtol=4e-16, atol=0)
        shape = (8,2,395,3)
        for k in ("a","b","direct_a","direct_b","dense_a","dense_b","plus_branch","minus_branch"):
            require(f[k].shape == shape and np.iscomplexobj(f[k]) and np.all(np.isfinite(f[k])),
                    f"Invalid waveform {k}")
        direct = max(metrics(f["dense_a"],f["direct_a"]), metrics(f["dense_b"],f["direct_b"]))
        sparse = max(metrics(f["a"],f["direct_a"]), metrics(f["b"],f["direct_b"]))
        carrier = max(metrics(f["plus_branch"]+f["minus_branch"],f["a"]),
                      metrics(1j*(f["plus_branch"]-f["minus_branch"]),f["b"]))
        invalid = metrics(1j*(f["plus_branch"]+f["minus_branch"]),f["b"])
        require(invalid>tol and report["wrong_carrier_day_reset_relative_error"]>tol,
                "A broken phase convention escaped the negative control")
        for target, times in zip(cfg["direct_waveform_cases"]["seams_tcb_s"],f["seam_tcb"],strict=True):
            require(len(times) == 32 and times[16] == target and np.all(np.diff(times) == 5),
                    "Invalid seam window")
        np.testing.assert_equal(f["dense_seams"].shape,(8,2,32,3))
        seam = metrics(f["dense_seams"],f["direct_seams"])
    require(max(direct,seam,carrier,report["max_reconstruction_error"],
                report["carrier_round_trip_relative_error"]) <= tol and
            sparse <= refines and all(report["gates"].values()),"Direct or sparse waveform gate")
    for table,key in (("envelope","slow_envelope_intervals_per_day"),("time_halos","time_halo_samples")):
        levels = cfg["direct_waveform_cases"][key]
        require(set(report[table]) == set(map(str,levels)),"Missing registered refinement step")
        for level in levels:
            row = report[table][str(level)]
            require(row["core_write_count_min"] == row["core_write_count_max"] == 1,
                    "A day core was duplicated or missed")
            if level != levels[0]:
                require(row["max_source_change_relative_to_previous_level"] <= refines,
                        "Missing second converged expansion")
    bridge = read(root/"spectral-engine-bridge.json")
    require(bridge["protocol_sha256"] == sha(C) and bridge["waveform_fixture_sha256"] == sha(file)
            and bridge["all_levels_pass_historical_tolerance"],"Historical SFT bridge")
    require(report["source_epoch_tcb_s"] == cfg["phase_epoch_tcb_s"] == 0 and
            report["max_additive_nested_delay_s"] < 1e-10, "Orbit delay ordering or epoch mismatch")
    return dict(passed=True, independent_waveform_sft_error=direct, independent_native_seam_l2_error=seam,
                independent_sparse_sft_error=sparse, independent_branch_sft_error=carrier,
                wrong_branch_rejected=invalid>tol, fixture_sha256=sha(file))


def guards(root,cfg):
    nominal,selection,cross = (read(root/name) for name in ("guards.json","selection.json","guard-crosscheck.json"))
    guard = cfg["preregistered_guard_subprotocol"]
    require(all(row["protocol_sha256"] == guard["sha256"] and row["passed"]
                for row in (nominal,selection,cross)), "Guard registration or pass changed")
    require(nominal["runner_sha256"] == selection["runner_sha256"] == sha(A/"verify-tdcii-v193-step0602-guards.py"),
            "Guard engine code changed after replay")
    require(nominal["guard_spectra_sha256"] == sha(root/"guard-spectra.npz")
            and selection["duration_selection_changes_sha256"] == sha(root/"duration-selection-changes.npz")
            and cross["input_report_sha256"] == {k:sha(root/(k+".json")) for k in ("guards","selection")},
            "Guard data provenance changed")
    power = cross["recomputed_retained_source_frame_power_minimum"]
    gate = cfg["acceptance"]
    maxima = cross["recomputed_nested_expansion_relative_maxima"]
    require(len(maxima) == 6 and power >= gate["calibration_band_power_retention_min"] and
            all(len(v) >= gate["required_expansions"] and max(v[-2:]) <= gate["consecutive_expansion_limit"]
                for v in maxima.values()),"Missed calibration band retention or guard convergence")
    with np.load(root/"guard-spectra.npz",allow_pickle=False) as f:
        ids = f["selected_guard_source_rows"]
        require(array_sha(ids,"<i8") == cfg["canonical_guard_pool"]["source_ids_sha256"],
                "Changed ordered guarded sample")
        power_arrays = f["selected_uncut_band_power"]/f["base_band_power"]
        np.testing.assert_allclose(power_arrays.min(), power, rtol=5e-12,atol=0)
    with np.load(root/"duration-selection-changes.npz",allow_pickle=False) as f:
        require(len(f["added_ids"]) == selection["fixed_vs_reselected_added_ids"] and
                len(f["removed_ids"]) == selection["fixed_vs_reselected_removed_ids"] and
                len(f["added_in_50_microhertz"]) == selection["added_50_microhertz_guard_rows"] and
                np.all(np.isin(f["added_in_50_microhertz"],f["added_ids"])),
                "Duration-dependent source selection changed")
    return dict(passed=True, source_frame_power_fraction=power,
                two_expansion_worst=max(max(v[-2:]) for v in maxima.values()),
                source_subset_hash=array_sha(ids,"<i8"),
                reselected_one_day_added_ids=selection["fixed_vs_reselected_added_ids"])


def population(root, cfg):
    replay = runpy.run_path(str(S/"verify-tdcii-v193-step0602-population.py"))["verify"]
    checks = (
        ("population-forward", "population-reverse", "population-forward/population-replay.json"),
        ("population-forward", "population-retarded", "population-retarded/retarded-vs-archived-replay.json"),
        ("population-retarded", "population-retarded-reverse", "population-retarded/retarded-reorder-replay.json"),
    )
    results = {}
    for first, second, name in checks:
        calculated = replay(C, root/first, root/second)
        saved = read(root/name)
        values = calculated.pop("relative_l2_errors")
        archived = saved.pop("relative_l2_errors")
        require(calculated == saved and values.keys() == archived.keys(),
                f"Changed population replay metadata {name}")
        tolerance = cfg["acceptance"]["same_support_reorder_max_relative"]
        require(max(values.values()) <= tolerance and max(archived.values()) <= tolerance,
                f"Population replay residuals exceed tolerance {name}")
        results[name] = values
    for directory in {name for a, b, _ in checks for name in (a, b)}:
        row = read(root/directory/"streamed-actions.json")
        expected = "sequential_retardation" if "retarded" in directory else "archived_Triangle"
        renderer = row.get("renderer")
        if renderer is None and row["scope"].startswith(
                "Full 395-bin two-day population with the published 16-sample harmonic response."):
            renderer = "archived_Triangle"
        require(renderer == expected and row["added_full_covariance_dense_matrices"] == 0
                and row["populations_and_phase_epoch_tcb_s"] == cfg["phase_epoch_tcb_s"]
                and len(row["unweighted_band_factor_fingerprints"]) == 7,
                f"Unexpected renderer or population format {directory}")
    return results


def verify(root):
    cfg = read(C)
    checker = runpy.run_path(str(S/"verify-tdcii-v193-step0602-inputs.py"))
    current = checker["checks"](C,raw_inputs=False)
    registered = read(root/"input-verification.json")
    require(all(registered[k]==v for k,v in current.items()),"Modified input verification")
    waveform = waveforms(root,cfg,registered)
    support = guards(root,cfg)
    alignment = read(root/"alignment-diagnostic.json")
    require(alignment["protocol_sha256"] == sha(C) and
            alignment["source_ids_sha256"] == cfg["canonical_guard_pool"]["source_ids_sha256"] and
            alignment["source_count"] == cfg["canonical_guard_pool"]["row_count"] and
            alignment["waveform_receipt_sha256"] == sha(root/"waveform-verification.json") and
            alignment["minimum_absolute_denominator"] > alignment["method_hard_guard"] and
            alignment["supplementary_direct_full_grid_peak_relative"] <=
            cfg["acceptance"]["full_rate_round_trip_max_relative"] and
            alignment["passed"], "Near-alignment response check")
    factor = read(root/"coherent-moments.json")
    independent = read(root/"independent-coherent-verification.json")
    legacy = read(root/"legacy-order.json")
    require(factor["passed"] and factor["covariance_factor_same_support_gate"] and
            independent["passed"] and independent["protocol_sha256"] == sha(C) and legacy["passed"] and
            independent["moments_receipt_sha256"] == sha(root/"coherent-moments.json") and
            independent["history_receipt_sha256"] == sha(root/"legacy-order.json") and
            independent["archive_sha256"] == sha(root/"coherent-moments.npz") and
            independent["response_sha256"] == waveform["fixture_sha256"],"Phase-moment custody")
    require(all(each["freq_writes_min"] == each["freq_writes_max"] == 1
                for each in factor["core_overlap_reorder_checks"]),"Unique frequency core writes")
    return dict(passed=True, protocol_sha256=sha(C), waveform=waveform, support=support,
                factorization_replay=independent, legacy_history_receipt_sha256=sha(root/"legacy-order.json"),
                population_replays=population(root, cfg),
                alignment_peak_relative_error=alignment["supplementary_direct_full_grid_peak_relative"],
                jobs_scope="Two-day equal-arm engineering. No 90-day performance gate.",
                preexisting_sampler_pause_flags=cfg["legacy_sampling"],
                independent_physical_confirmation_opened=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=R)
    parser.add_argument("--manifest",action="store_true")
    args = parser.parse_args()
    result = verify(args.results)
    if args.manifest:
        result["manifest_files_verified"] = check_manifest(args.results)
    print(json.dumps(result,indent=2,allow_nan=False))
