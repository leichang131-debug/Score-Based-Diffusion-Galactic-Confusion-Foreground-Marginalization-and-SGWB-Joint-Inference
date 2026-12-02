#!/usr/bin/env python3
"""Rebuild the TDC II matched covariance cache from the frozen source roster."""

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
from sgwb_diffusion.physics.tdcii_band_cache import build_band_csd
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings


ROUTE = ROOT / "configs/research/route-a"
EVIDENCE = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p3-matched.json"


def pinned(path, revision):
    original = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    if path.read_bytes() != original:
        raise ValueError(f"Changed pinned input: {path}")
    return read(path)


def relative_peak(value, reference):
    return float(np.max(np.abs(value - reference)) / np.max(np.abs(reference)))


def build(args):
    started = perf_counter()
    cfg = read(CONFIG)
    revision = cfg["reference_revision"]
    paths = {
        "p2_5": EVIDENCE / "p2-tdcii-convergence/verification.json",
        "p2_7": EVIDENCE / "p2-tdcii-ensemble/verification.json",
        "p2_8": EVIDENCE / "p2-tdcii-handoff/verification.json",
        "p3_1": EVIDENCE / "p3-tdcii-experiment-matrix/verification.json",
        "calibration": EVIDENCE / "p2-tdcii-calibration/controlled.json",
        "engine": ROUTE / "tdcii-p2-convergence.json",
        "matrix": ROUTE / "tdcii-p3-experiment-matrix.json",
    }
    references = {name: pinned(path, revision) for name, path in paths.items()}
    conv, handoff = references["p2_5"], references["p2_8"]
    fixture_sha = file_digest(args.fixture)
    if (file_digest(args.convergence) != conv["artifact_sha256"]
            or fixture_sha != handoff["archive"]["sha256"]
            or fixture_sha != references["p3_1"]["fixture_sha256"]):
        raise ValueError("P2 archive digest differs from the frozen handoff")
    pilot, p1, inputs, catalogue, bright = frozen_inputs(args.bright_map)
    with np.load(args.convergence, allow_pickle=False) as input_data:
        row_ids, power, f = (input_data[key] for key in (
            "recommended_guarded_row_ids", "recommended_uncut_band_power", "frequency_hz"))
        with np.load(args.fixture, allow_pickle=False) as fixture:
            tags, theta, q, times, h0, anchors = (fixture[key] for key in (
                "points", "theta", "fft_psd_factor", "time_tcb_s", "hubble_si", "foreground_csd_star_at_truth"))
            np.testing.assert_array_equal(fixture["frequency"], f)
        if not len(tags) == len(anchors) == len(theta) == 3:
            raise ValueError("Expected all three frozen Galactic anchor points")
        convergence_anchors = np.array([input_data[tag + "_recommended_csd"] for tag in tags])
    row_hash = digest(row_ids, "<i8")
    scope = references["matrix"]["scope"]
    if (len(row_ids) != scope["source_count"] or np.any(np.diff(row_ids) <= 0)
            or row_hash != conv["recommendation"]["guarded_row_ids_sha256"]
            or row_hash != references["p2_7"]["source_row_ids_sha256"]
            or row_hash != handoff["controlled"]["source_rows_sha256"]
            or abs(q.item() - scope["fft_psd_factor"]) > 1e-12
            or q.item() != handoff["conditions"]["fft_psd_factor"] or cfg["preset"] != scope["preset"]
            or cfg["geometry"] != scope["geometry"]):
        raise ValueError("Wrong frozen source cohort or observation")
    cal = references["calibration"]
    physical_path = ROOT / pilot["calibration"]["reference_config"]
    if file_digest(physical_path) != cal["foreground_reference_sha256"]:
        raise ValueError("Physical calibration contract changed")
    physical = read(physical_path)
    if h0.item() != physical["target_hubble_s_inv"]:
        raise ValueError("Hubble normalization differs")
    policy = references["engine"]
    if cfg["preset"] != policy["preset"] or cfg["geometry"] != policy["geometry"]:
        raise ValueError("Response configuration differs from the P2 engine")
    for name, sha in conv["local_code_sha256"].items():
        if file_digest(ROOT / name) != sha:
            raise ValueError(f"P2 response implementation changed: {name}")

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB

    detector = read(ROOT / p1["detector_contract"])
    layout = tdcii_window(read(ROOT / p1["window_contract"]), cfg["preset"],
                          detector["static_fd"]["nominal_arm_length_m"], C)
    np.testing.assert_array_equal(f, layout["frequency_grid_hz"][layout["rfft_bin_indices"]])
    np.testing.assert_array_equal(times, (layout["raw_start_indices"][:, None]
        + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"])
    geometry = cfg["geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for root, records in ((orbit_dir, cal["orbit_sha256"]), (SIMULATOR, cal["triangle_source_sha256"])):
        for name, sha in records.items():
            if file_digest(root / name) != sha:
                raise ValueError(f"Changed response input: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    strings = xyz2_p_strings()

    def make(grid, sparse):
        return TDIFlyGB(orbit, strings, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    edges = np.asarray(cal["bands_hz"])
    rows = catalogue[row_ids].copy()
    rows[:, 5] = 0
    labels = frequency_band_indices(rows[:, 1], edges)
    guard = scope["source_guard_each_edge_hz"]
    lo, hi = scope["requested_band_hz"]
    if (not np.isfinite(rows).all() or np.any((rows[:, 1] < lo - guard) | (rows[:, 1] >= hi + guard))
            or not np.isfinite(power).all() or np.any(power <= 0)):
        raise ValueError("Invalid guarded cohort or uncut power normalization")
    print(f"Rebuilding covariance for {len(rows):,} frozen sources", flush=True)
    before = perf_counter()
    blocks, covered = build_band_csd(make, rows, labels, len(power), layout, times, policy["spectral_engine"])
    build_seconds = perf_counter() - before
    counts = np.bincount(labels, minlength=len(power))
    used = np.flatnonzero(counts)
    if not np.isfinite(blocks).all() or np.any(blocks[counts == 0] != 0):
        raise ValueError("Nonfinite cache or power in an empty source band")
    scale = np.max(np.abs(blocks), axis=(-1, -2))
    sym = np.max(np.abs(blocks - blocks.conj().swapaxes(-1, -2)), axis=(-1, -2))
    eigmin = np.linalg.eigvalsh(blocks)[..., 0]
    psd_tol = cfg["psd_relative_tolerance"]
    if np.any(sym > psd_tol * scale) or np.any(eigmin < -psd_tol * scale):
        raise ValueError("Band covariance failed Hermitian/PSD check")
    f0, order = physical["target_reference_frequency_hz"], physical["target_quadrature_order"]
    ratios = target_band_power(edges, theta[:, 2:6], h0.item(), f0, order) / power
    assembled = np.einsum("pb,bdfij->pdfij", ratios, blocks)
    error = {}
    for key, expected in (("p2_5", convergence_anchors), ("p2_8", anchors)):
        error[key] = {str(tag): {"peak": relative_peak(value, anchor),
                                 "day_peaks": [relative_peak(v, a) for v, a in zip(value, anchor)]}
                      for tag, value, anchor in zip(tags, assembled, expected)}
    if max(x for ref in error.values() for row in ref.values()
           for x in [row["peak"], *row["day_peaks"]]) > cfg["anchor_relative_tolerance"]:
        raise ValueError(f"Cache reconstruction differs from P2.5/P2.8: {error}")
    for path in (args.archive, args.output):
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fixture_sha256": np.asarray(fixture_sha), "source_rows_sha256": np.asarray(row_hash),
        "frequency_hz": f, "day_start_tcb_s": times[:, 0], "fft_psd_factor": q, "hubble_si": h0,
        "reference_frequency_hz": np.asarray(f0), "quadrature_order": np.asarray(order),
        "band_edges_hz": edges, "populated_band_indices": used, "source_counts": counts[used],
        "uncut_catalogue_power": power[used], "band_csd_fft": blocks[used],
    }
    with args.archive.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    with np.load(args.archive, allow_pickle=False) as stored:
        for name, value in payload.items():
            np.testing.assert_array_equal(stored[name], value)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "status": "pass_tdcii_p3_band_cache", "reference_revision": revision,
        "config_sha256": file_digest(CONFIG),
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in (
            Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/physics/tdcii_band_cache.py")},
        "pinned_inputs": {name: file_digest(path) for name, path in paths.items()},
        "fixture_sha256": fixture_sha, "convergence_sha256": file_digest(args.convergence),
        "source_rows_sha256": row_hash, "source_count": len(rows),
        "sources_with_window_support": int(covered.sum()), "catalogue_sha256": cal["catalogue_sha256"]["full"],
        "overlap_with_official_one_year_bright_list": int(np.intersect1d(row_ids, bright).size),
        "band_counts": counts.tolist(), "band_edges_hz": edges.tolist(), "populated_band_indices": used.tolist(),
        "hubble_si": h0.item(), "reference_frequency_hz": f0, "quadrature_order": order,
        "fft_psd_factor": q.item(), "frequency_sha256": digest(f, "<f8"), "time_sha256": digest(times, "<i8"),
        "engine": policy["spectral_engine"], "anchor_csd_relative_errors": error,
        "max_hermitian_residual_over_block_scale": float(np.max(sym[scale > 0] / scale[scale > 0])),
        "min_eigenvalue_over_block_scale": float(np.min(eigmin[scale > 0] / scale[scale > 0])),
        "archive": {"name": args.archive.name, "sha256": file_digest(args.archive),
                    "shape": list(payload["band_csd_fft"].shape), "bytes": args.archive.stat().st_size},
        "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                    "numpy": np.__version__, "aggregation_seconds": build_seconds,
                    "elapsed_seconds": perf_counter() - started,
                    "peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024},
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"PASS: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bright-map", "fixture", "convergence", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
