#!/usr/bin/env python3
"""Independently verify archived PF curves and same-observation histograms.

Reads raw JSONL values and complete accepted checkpoints. Never imports renderer
numerical routines, evaluates a likelihood, trains a model, or runs a sampler.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    base = repo / "results/research/route-b/p66-tdcii-truth-grid"
    folder = base / "dual-axis"
    output = args.output or folder / "verification.json"
    data = read_json(folder / "plot-data.json")
    manifest = read_json(folder / "plots-manifest.json")
    registry = read_json(base / "registry.json")
    registry_hash = digest(base / "registry.json")
    require(data["inputs"]["registry.json"] == registry_hash, "Registry hash changed")
    require(digest(folder / "plot-data.json") == manifest["plot_data_sha256"], "Plot data changed")
    renderer = repo / "scripts/research/route-b/plot-tdcii-p66-dual-axis.py"
    helper = repo / "scripts/research/route-b/plot-tdcii-p66-truth-grid.py"
    require(digest(renderer) == manifest["script_sha256"], "Renderer changed")
    require(digest(helper) == manifest["helper_sha256"], "Renderer helper changed")
    for name, expected in manifest["artifacts"].items():
        require(digest(folder / name) == expected, f"Artifact hash changed: {name}")
    require(data["parameter_order"] == registry["parameter_order"], "Parameter order changed")
    np.testing.assert_array_equal(data["truth"], registry["truth"])
    require(len(data["panels"]) == 10, "Expected ten parameters")
    samples, rows, chains, weights = {}, {}, {}, {}
    for cell in ("G", "P"):
        info = data["chains"][cell]
        for path, expected in info["files"].items():
            require(digest(repo / path) == expected, f"Chain evidence changed: {path}")
        checkpoint_path, = [repo / p for p in info["files"] if p.endswith("checkpoint.npz")]
        audit = read_json(checkpoint_path.with_name("audit.json"))
        receipt = read_json(checkpoint_path.with_name("verification-receipt.json"))
        require(audit["passed"] and receipt["passed"], "Chain has not passed")
        require(digest(checkpoint_path) == audit["checkpoint_sha256"] == receipt["checkpoint_sha256"],
                "Chain/audit/receipt hash disagreement")
        require(digest(checkpoint_path.with_name("audit.json")) == receipt["audit_sha256"],
                "Audit receipt disagrees")
        binding = registry["bindings"][cell + "-A-matched"]
        require(audit["identity"]["receipt_sha256"] == binding["receipt_sha256"], "Target mismatch")
        require(audit["identity"]["id"] == registry["protocol"]["observation_id"], "Observation mismatch")
        require(audit["identity"]["cell"] == cell and audit["identity"]["method"] == "A-matched",
                "Wrong posterior method/cell")
        for key in ("fft_values_sha256", "generation_sha256", "prior", "reference_context"):
            require(receipt["target_contract"][key] == binding["contract"][key], f"Different {key}")
        require(info["warmup_per_chain"] == audit["warmup"], "Warmup mismatch")
        with np.load(checkpoint_path, allow_pickle=False) as z:
            require(json.loads(z["identity"].item()) == audit["identity"] == receipt["identity"],
                    "Checkpoint identity differs")
            require(z["draws"].shape == (4, audit["steps"], 10), "Incorrect full chain dimensions")
            samples[cell] = z["draws"][:, audit["warmup"]:, :].reshape(-1, 10).copy()
        require(np.isfinite(samples[cell]).all(), "Nonfinite retained sample")
        require(len(samples[cell]) == info["retained_states"], "Retained count differs")
        chains[cell] = {"warmup_per_chain": audit["warmup"], "retained_states": len(samples[cell]),
                        "checkpoint_sha256": digest(checkpoint_path)}
        for seed in (0, 1):
            path = base / "rows" / f"{cell}-seed{seed}.jsonl"
            require(digest(path) == data["inputs"]["rows"][path.name], "Raw grid changed")
            all_rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[cell, seed] = {r["point_id"]: r for r in all_rows}
            require(len(rows[cell, seed]) == len(all_rows), "Duplicate raw point ID")
            b = registry["bindings"][cell + "-B-linear" + ("-seed2" if seed else "")]
            w = b["actual_weights"]
            require(str(data["training_seeds"][seed]) in Path(w["path"]).parts, "Training seed label differs")
            require(digest(repo / w["path"]) == w["sha256"] == b["contract"]["weights"]["sha256"],
                    "Actual model weight hash differs")
            for key in ("fft_values_sha256", "generation_sha256", "prior", "reference_context"):
                require(b["contract"][key] == binding["contract"][key], f"A/B different {key}")
            for row in all_rows:
                require(row["registry_sha256"] == registry_hash, "Raw registry mismatch")
                require(row["cell"] == cell and row["weight_index"] == seed, "Raw cell/seed mismatch")
                require(row["weight_sha256"] == w["sha256"], "Raw weight mismatch")
                np.testing.assert_array_equal(row["theta"], registry["points"][row["point_id"]]["theta"])
            weights[f"{cell}/seed{seed}"] = {"training_seed": data["training_seeds"][seed], **w}

    panel_reports = []
    worst_integral_error = 0.0
    for i, p in enumerate(data["panels"]):
        require(p["axis"] == i and p["name"] == registry["parameter_order"][i], "Panel order differs")
        require(p["truth"] == registry["truth"][i], "Wrong injection")
        require(p["xlim"][0] <= p["truth"] <= p["xlim"][1], "Injection outside display")
        x, edges = np.asarray(p["x"]), np.asarray(p["histogram_edges"])
        require(np.all(np.diff(x) > 0) and np.all(np.diff(edges) > 0), "Unordered coordinates")
        expected_ids = {pid for pid in registry["one_d_ids"]
                        if all(registry["points"][pid]["theta"][j] == registry["truth"][j]
                               for j in range(10) if j != i)}
        require(set(p["grid_ids"]) == expected_ids and len(p["grid_ids"]) == len(expected_ids),
                "A saved one-dimensional node was lost or duplicated")
        report = {"name": p["name"], "histograms": {}, "saved_grid_maxima": {}}
        for cell in ("G", "P"):
            values = samples[cell][:, i]
            h = p["histograms"][cell]
            counts, _ = np.histogram(values, bins=edges)
            require(counts.sum() == len(values) == h["sample_count"], "Histogram lost/duplicated samples")
            np.testing.assert_array_equal(counts, h["counts"])
            density = counts / (len(values) * np.diff(edges))
            np.testing.assert_array_equal(density, h["density"])
            integral = float(np.sum(density * np.diff(edges)))
            require(abs(integral - 1.0) < 1e-12, "Full histogram does not integrate to one")
            worst_integral_error = max(worst_integral_error, abs(integral - 1.0))
            left, right = int(np.sum(values < p["xlim"][0])), int(np.sum(values > p["xlim"][1]))
            require(left / len(values) == h["omitted_left_fraction"], "Left tail record differs")
            require(right / len(values) == h["omitted_right_fraction"], "Right tail record differs")
            require((left + right) / len(values) <= .0011, "Posterior display mass too small")
            report["histograms"][cell] = {"integral": integral, "omitted_left_count": left,
                                          "omitted_right_count": right,
                                          "shown_sample_fraction": 1 - (left + right) / len(values)}
            for seed in (0, 1):
                key = f"{cell}/seed{seed}"
                rr = rows[cell, seed]
                anchor = rr[registry["anchor_id"]]["evaluations"]["strict"]["log_b"]
                y = np.asarray([rr[pid]["evaluations"]["strict"]["log_b"] - anchor for pid in p["grid_ids"]])
                np.testing.assert_array_equal(y, p["curves"][key])
                require(np.isfinite(y).all(), "Nonfinite PF curve")
                require(y[p["grid_ids"].index(registry["anchor_id"])] == 0., "Truth anchor is not zero")
                expected_x = []
                for pid in p["grid_ids"]:
                    theta = rr[pid]["theta"]
                    expected_x.append(theta[i])
                    require(all(theta[j] == registry["truth"][j] for j in range(10) if j != i),
                            "Other nine coordinates are not fixed at truth")
                np.testing.assert_array_equal(x, expected_x)
                maximum = int(np.argmax(y))
                m = p["maxima"][key]
                require(m["x"] == x[maximum] and m["delta_log_l_nat"] == y[maximum], "Wrong maximum")
                require(p["xlim"][0] <= m["x"] <= p["xlim"][1], "PF maximum cropped")
                require(p["ylim_left"][0] <= m["delta_log_l_nat"] <= p["ylim_left"][1], "PF peak clipped")
                report["saved_grid_maxima"][key] = m
        panel_reports.append(report)

    rendered = manifest["rendered_limits"]
    require(len(rendered) == 4, "Expected four rendered figures")
    for limits in rendered.values():
        require(len(limits) == 10, "Expected ten panels per figure")
        for p, actual in zip(data["panels"], limits):
            require(actual["name"] == p["name"], "Rendered parameter differs")
            for key in ("xlim", "ylim_left", "ylim_right"):
                require(actual[key] == p[key], f"Rendered {key} differs")
    receipt = {"schema": "p66-sameobs-dual-axis-independent-verification-v1", "passed": True,
               "verifier_sha256": digest(__file__), "plot_data_sha256": digest(folder / "plot-data.json"),
               "manifest_sha256": digest(folder / "plots-manifest.json"), "chains": chains,
               "actual_training_weights": weights, "max_histogram_integral_error": worst_integral_error,
               "checks": {"accepted_same_observation_chains_and_receipts": True,
                          "all_retained_states_equal_weight_before_display": True,
                          "all_twenty_histogram_counts_and_densities_recomputed": True,
                          "all_forty_PF_curves_recomputed_from_raw_strict_logs": True,
                          "other_nine_coordinates_fixed_at_truth": True,
                          "actual_training_seed_labels_and_weight_hashes": True,
                          "truth_and_all_saved_maxima_inside_display": True,
                          "all_four_figures_have_identical_per_parameter_axes": True,
                          "all_artifact_hashes": True}, "panels": panel_reports,
               "scope": "Numerical source/renderer audit only; visual review is recorded separately. No sampler or likelihood was run."}
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "receipt": str(output),
                      "max_histogram_integral_error": worst_integral_error}, indent=2))


if __name__ == "__main__":
    main()
