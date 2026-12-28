#!/usr/bin/env python3
"""Localize failed raw-coefficient differences in the frozen A/B rebuild.

The three counterfactual paths on a designated row retain one original
numerical module at a time. Their results are diagnostic, never admission
inputs, and do not replace any registered coefficient.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import runpy

import numpy as np

from Triangle.Constants import C
from Triangle.TDIFly import TDIFlyGB
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters


def load_producer(path):
    spec = importlib.util.spec_from_file_location("tdcii_rebuild_b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def quadratures(plus, minus):
    return plus + minus, 1j * (plus - minus)


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def packed(parts, pack):
    return np.stack([pack(np.stack(side, axis=1))[0] for side in zip(*parts, strict=True)])


def diagnose(args):
    b = load_producer(args.producer)
    comparison = read(args.comparison)
    require = b.require
    require(comparison["comparison_count"] == 114 and not comparison["raw_gate_passed"],
            "Need complete frozen A/B failures")
    comparison_rows = [x for x in comparison["rows"] if not x["raw_gate_passed"]]
    require(len(comparison_rows) == comparison["failed_batch_count"], "failure count")
    context, _, _, dim, all_bins, _, ids, _, _ = runpy.run_path(str(b.PARENT_CONTEXT))[
        "layout_setup"
    ]()
    _, _, layout, _, driver, orbit, _, roster, _, engine, pilot, _, _ = context
    count = layout["raw_samples_per_segment"]
    nfft = layout["fft_samples"]
    dt = layout["cadence_s"]
    crop = (count - nfft) // 2
    node_count = engine["envelope_samples"]
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    nodes = np.arange(node_count) / node_count
    starts = driver.time_tcb_s[np.arange(2) * count + crop]
    paths = xyz2_p_strings()
    original = [
        TDIFlyGB(orbit, paths, driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                 Nsparse=node_count, drop_points=pilot["waveform_drop_points"])
        for d in range(2)
    ]
    independent = [EqualArmCW(orbit, paths, start + dt * nfft * nodes, C) for start in starts]
    fit_matrix = b.harmonic_operator(node_count, harmonics)
    by_row = []
    for item in comparison_rows:
        f = item["file"]
        with np.load(args.left/f, allow_pickle=False) as left, np.load(args.right/f, allow_pickle=False) as right:
            row = np.flatnonzero(left["source_ids"] == item["worst_source_id"])
            require(len(row) == 1, "missing selected source row")
            k = int(row[0])
            require(left["source_rows"][k] == right["source_rows"][k] and
                    left["source_ids"][k] == right["source_ids"][k], "row mismatch")
            selection = left["source_rows"]
            group = roster[selection]
            require(left["source_ids"][k] == ids[selection[k]], "identity mismatch")
            bins = all_bins[(left["columns"][left["columns"] < dim//2] // 6)[::6]]
            old = np.stack((left["cosine"][k], left["sine"][k]))
            new = np.stack((right["cosine"][k], right["sine"][k]))

        shape_names = ("canonical_full_batch", "canonical_fit_alternative_projection",
                       "independent_fit_canonical_projection", "independent_single_row")
        out = {label: [] for label in shape_names}
        source = group[[k]]
        source_bin = source[:, 1] * dt * nfft
        native_parameters = tdifly_parameters(group)
        for start, prior, separate in zip(starts, original, independent, strict=True):
            previous_fit = complex_envelope(prior(native_parameters, domain="frequency"),
                                            prior, group[:, 1], harmonics)[:, [k], :]
            retarded = separate.envelope(source).transpose(2, 0, 1)
            retarded *= (0.5 * np.exp(2j * np.pi * source[:, 1] * start))[None, :, None]
            new_fit = retarded @ fit_matrix
            out["canonical_full_batch"].append(quadratures(*windowed_branches(
                previous_fit, source[:, 1], bins[None], harmonics, nfft, dt)))
            out["canonical_fit_alternative_projection"].append(b.project_fitted_quadratures(
                previous_fit, source_bin, bins, harmonics, nfft))
            out["independent_fit_canonical_projection"].append(quadratures(*windowed_branches(
                new_fit, source[:, 1], bins[None], harmonics, nfft, dt)))
            out["independent_single_row"].append(b.project_fitted_quadratures(
                new_fit, source_bin, bins, harmonics, nfft))
        renderings = {label: packed(out[label], b.pack) for label in shape_names}
        with_original = renderings["canonical_full_batch"]
        with_new_projector = renderings["canonical_fit_alternative_projection"]
        with_new_fit = renderings["independent_fit_canonical_projection"]
        freshly_new = renderings["independent_single_row"]
        by_row.append({
            "file": f, "source_id": item["worst_source_id"], "carrier_hz": float(source[0, 1]),
            "canonical_replay_joint_relative_to_A": relative(with_original, old),
            "new_projector_joint_relative_to_canonical_replay": relative(with_new_projector, with_original),
            "independent_fit_joint_relative_using_canonical_projector": relative(with_new_fit, with_original),
            "new_projector_joint_relative_using_independent_fit": relative(freshly_new, with_new_fit),
            "independent_single_source_joint_relative_to_B": relative(freshly_new, new),
            "frozen_A_vs_B_joint_relative_reported": item["max_joint_per_source"],
        })
    report = {
        "schema": "tdcii-v193-step065a-rebuilt-response-attribution-v1",
        "comparison_sha256": b.digest(args.comparison),
        "diagnostic_only": True,
        "source_coefficient_payloads_modified": False,
        "new_observation_draws": 0,
        "row_choice": "one worst source per failed batch from frozen comparison",
        "rows": by_row,
    }
    b.write_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("producer", "comparison", "left", "right", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()
