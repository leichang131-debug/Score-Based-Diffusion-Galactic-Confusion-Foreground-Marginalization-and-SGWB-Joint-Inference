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
from sgwb_diffusion.physics.tdcii_convergence import windowed_branches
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

        metrics = []
        source = group[[k]]
        native_parameters = tdifly_parameters(group)
        for start, prior, separate in zip(starts, original, independent, strict=True):
            tdifly_spectrum = prior(native_parameters, domain="frequency")[:, [k], :]
            old_frequency_index = prior.start_idx[k] + node_count // 2
            carrier = source[0, 1]
            modulation_phase = (
                old_frequency_index * start / prior.Tobs
                + (old_frequency_index - carrier * prior.Tobs) * nodes
            )
            physical_nodes_a = np.fft.ifft(
                np.fft.ifftshift(tdifly_spectrum, axes=-1), axis=-1,
            ) / prior.sparse_dt
            physical_nodes_a *= np.exp(2j * np.pi * modulation_phase)
            physical_nodes_b = separate.envelope(group).transpose(2, 0, 1)[:, [k], :]
            physical_nodes_b *= (0.5 * np.exp(2j * np.pi * carrier * start))
            pinv = np.linalg.pinv(np.exp(1j * np.pi * nodes[:, None] * harmonics)).T
            fit_a = physical_nodes_a @ pinv
            fit_b = physical_nodes_b @ fit_matrix
            fit_a_qr = physical_nodes_a @ fit_matrix
            exact_fixed_projection = lambda fit: quadratures(*windowed_branches(
                fit, source[:, 1], bins[None], harmonics, nfft, dt))
            projected_a = exact_fixed_projection(fit_a)
            projected_b_qr = exact_fixed_projection(fit_b)
            projected_b_pinv = exact_fixed_projection(physical_nodes_b @ pinv)
            projected_a_qr = exact_fixed_projection(fit_a_qr)
            nrm = np.linalg.norm(np.stack(projected_a))
            metrics.append({
                "epoch_tcb_s": float(start),
                "raw_envelope_node_joint_relative_error": relative(physical_nodes_b, physical_nodes_a),
                "harmonic_coefficients_joint_relative_error": relative(fit_b, fit_a),
                "same_A_envelope_qr_vs_svd_relative_error": relative(fit_a_qr, fit_a),
                "same_A_envelope_qr_vs_svd_fixed_projection_relative_error": float(
                    np.linalg.norm(np.stack(projected_a_qr) - np.stack(projected_a)) / nrm),
                "different_envelopes_same_svd_and_projector_relative_error": float(
                    np.linalg.norm(np.stack(projected_b_pinv) - np.stack(projected_a)) / nrm),
                "different_envelopes_different_fit_same_projector_relative_error": float(
                    np.linalg.norm(np.stack(projected_b_qr) - np.stack(projected_a)) / nrm),
            })
        by_row.append({
            "file": f, "source_id": item["worst_source_id"], "carrier_hz": float(source[0, 1]),
            "frozen_A_vs_B_joint_relative_reported": item["max_joint_per_source"],
            "per_day": metrics,
        })
    report = {
        "schema": "tdcii-v193-step065a-rebuilt-response-envelope-attribution-v1",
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
