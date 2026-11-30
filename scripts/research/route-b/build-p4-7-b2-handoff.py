#!/usr/bin/env python3
"""Check P4 evidence and build the B2 figure and the P5 handoff."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/p4.7-b2-handoff.json"

BLUE, TEAL, RED, GRAY = "#245b91", "#147e79", "#b24640", "#677485"
SOLVERS = ("coarse", "base", "tight")


def load(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Pinned evidence changed: {path}")
    return path


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_evidence(config):
    directories = {}
    reports = {}
    for name, row in config["inputs"].items():
        path = checked(ROOT / row["path"], row["sha256"])
        report = load(path)
        if "expected_status" in row and report["status"] != row["expected_status"]:
            raise ValueError(f"Unaccepted source evidence: {name}")
        directories[name], reports[name] = path.parent, report
    checked_tables = 0
    for stage in ("p4_1", "p4_4", "p4_5", "p4_5_stress", "p4_6"):
        report = reports[stage]
        tables = {
            "p4_1": lambda: report["artifact_sha256"],
            "p4_4": lambda: {"posterior-grid.csv": report["posterior_grid"]["csv_sha256"]},
            "p4_5": lambda: report["table_sha256"],
            "p4_5_stress": lambda: {"original-stress-scan.csv": report["stress_csv_sha256"]},
            "p4_6": lambda: {"timings.csv": report["timings_csv_sha256"]},
        }[stage]()
        for name, sha in tables.items():
            checked(directories[stage] / name, sha)
            checked_tables += 1
    for stage in ("p4_2", "p4_3", "p4_4", "p4_5"):
        for name, sha in reports[stage]["implementation_sha256"].items():
            if stage != "p4_4" or name != "src/sgwb_diffusion/likelihoods/probability_flow.py":
                # P4.5 superseded the P4.4 flow hash with the positive-start interface.
                checked(ROOT / name, sha)
    return directories, reports, checked_tables


def maximum_series(groups):
    return [{"time": float(label.rsplit("=", 1)[1]),
             "maximum_anchored_error": max(row["maximum_anchored_delta_error"] for row in cases.values())}
            for label, cases in groups.items()]


def build_data(directories, reports, config):
    p3, p4, p5, stress, p6 = (reports[key] for key in
                              ("p4_3", "p4_4", "p4_5", "p4_5_stress", "p4_6"))
    density = [
        {k: row[k] for k in ("coordinates", "target", "probe", "terminal_time", "expected_log_r",
                              "flow_log_r", "log_r_abs")}
        for row in p4["density_checks"]
    ]
    divergence = [
        {"time": t, "gaussian_residual_abs": max(r["residual_divergence_abs"]
                                                for r in p3["gaussian_checks"] if r["time"] == t)}
        for t in sorted({r["time"] for r in p3["gaussian_checks"]})
    ]
    combined = read_csv(directories["p4_5"] / "combined-scan.csv")
    original_stress = read_csv(directories["p4_5_stress"] / "original-stress-scan.csv")
    tradeoff = []
    for label in SOLVERS:
        rows = [r for r in combined + original_stress if r["variant"] == label]
        if len(rows) != p5["case_counts"]["strict"] + sum(stress["stress_counts_by_sample"].values()):
            raise ValueError(f"Incomplete NFE sample for {label}")
        tradeoff.append({"solver": label, "median_nfe": float(np.median([int(r["nfe"]) for r in rows])),
                         "worst_pairwise_error": stress["pooled_maximum_pairwise_error"][label]})
    raw_timing = read_csv(directories["p4_6"] / "timings.csv")
    if len(raw_timing) != p6["rows"] or p6["failures"] or p6["fast_solver"] != stress["selected"]:
        raise ValueError("P4.6 timing has failures or uses a different selected solver")
    timings = []
    for group in p6["groups"]:
        tags = {k: group[k] for k in ("observation", "method", "control")}
        steady = [r for r in raw_timing if r["phase"] == "steady" and all(r[k] == v for k, v in tags.items())]
        if len(steady) != group["steady_successes"] or any(r["status"] != "ok" for r in steady):
            raise ValueError(f"Invalid steady timing group: {tags}")
        stats = np.quantile([float(r["wall_seconds"]) for r in steady], [0.1, 0.5, 0.9])
        np.testing.assert_array_equal(stats, list(group["steady_wall_seconds"].values()))
        timings.append({**tags, "shape": group["shape"], "p10_ms": 1000 * stats[0],
                        "median_ms": 1000 * stats[1], "p90_ms": 1000 * stats[2],
                        "n": len(steady), "peak_rss_bytes": group["peak_rss_bytes"]})
    return {
        "error_plot_floor": config["figure"]["error_plot_floor"],
        "divergence_gate": config["figure"]["divergence_gate"],
        "density_gate": stress["pairwise_gate"],
        "a_known_gaussian": density,
        "b_divergence": divergence,
        "b_structured_divergence_max_abs": max(r["divergence_abs"] for r in p3["structured_checks"]),
        "c_terminal": maximum_series(p5["terminal_only"]),
        "d_start_same_state": maximum_series(p5["same_state_smoothed_density"]),
        "d_start_transported": maximum_series(p5["transported_start_plus_early_jacobian"]),
        "e_cost_accuracy": tradeoff,
        "f_cpu_latency": timings,
        "selected_solver": stress["selected"]["label"],
    }


def style_panel(ax, label, title):
    ax.set_title(label + "  " + title, loc="left", fontweight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dde3ea", linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)


def figure(data, output, dpi):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 10,
                         "axes.labelsize": 8.5, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    axes_figure, panels = plt.subplots(2, 3, figsize=(12, 7.5))
    axes_figure.subplots_adjust(left=.078, right=.98, bottom=.14, top=.86, wspace=.36, hspace=.58)
    a, b, c, d, e, f = panels.ravel()
    for ax, letter, title in zip((a, b, c, d, e, f), "ABCDEF", (
        "Known Gaussian likelihood ratio", "Score divergence check", "Terminal approximation",
        "Positive integration start", "Solver accuracy and cost", "CPU likelihood latency",
    ), strict=True):
        style_panel(ax, letter, title)

    rows = data["a_known_gaussian"]
    errors = [row["log_r_abs"] for row in rows]
    a.axline((0, 0), slope=1, color=GRAY, linestyle="--", linewidth=1)
    for name, color, marker in (("null", TEAL, "o"), ("correlated", BLUE, "s")):
        subset = [r for r in rows if r["target"] == name]
        a.scatter([r["expected_log_r"] for r in subset], [r["flow_log_r"] for r in subset],
                  label=name.capitalize(), c=color, marker=marker, s=31, zorder=4)
    a.set(xlabel=r"Analytic $\log R$", ylabel=r"ODE $\log R$", xlim=(-2.5, 1.3), ylim=(-2.5, 1.3))
    a.text(.045, .93, f"Max error {max(errors):.2e}", transform=a.transAxes, va="top")
    a.legend(frameon=False, loc="lower right", fontsize=8)

    div = data["b_divergence"]
    floor = data["error_plot_floor"]
    b.semilogy(range(len(div)), [max(r["gaussian_residual_abs"], floor) for r in div], "o-",
               color=BLUE, markersize=4, label="Gaussian residual")
    b.axhline(max(floor, data["b_structured_divergence_max_abs"]), color=TEAL, linestyle="-.",
              linewidth=1.1, label="Structured max.")
    b.axhline(data["divergence_gate"], color=RED, linestyle=":", linewidth=1.15, label="Gate")
    b.set_xticks(range(len(div)), [f'{r["time"]:g}' for r in div])
    b.tick_params(axis="x", labelsize=7.5)
    b.set(xlabel="VP time (registered)", ylabel="Absolute divergence error", ylim=(6e-17, 5e-11))
    b.legend(frameon=False, loc="center right", fontsize=7.6)

    endpoint = data["c_terminal"]
    c.semilogy([r["time"] for r in endpoint], [r["maximum_anchored_error"] for r in endpoint],
               "o-", color=BLUE, linewidth=1.4)
    c.axhline(data["density_gate"], color=RED, linestyle=":", linewidth=1.15)
    c.set(xlabel=r"Terminal time $T$", ylabel=r"Max. anchored $\Delta\ell$ error",
          xticks=[.1, .5, 1], ylim=(4e-11, 3e4))
    c.text(.95, .94, "Standard Gaussian", transform=c.transAxes, ha="right", va="top", fontsize=8)

    for key, label, color in (("d_start_same_state", "Reuse observed state", BLUE),
                              ("d_start_transported", "Transport + early Jacobian", TEAL)):
        series = data[key]
        d.loglog([r["time"] for r in series], [r["maximum_anchored_error"] for r in series],
                 "o-", color=color, markersize=4, label=label)
    d.axhline(data["density_gate"], color=RED, linestyle=":", linewidth=1.15)
    d.set(xlabel=r"Positive start $t_{\mathrm{start}}$", ylabel=r"Max. anchored $\Delta\ell$ error")
    d.legend(frameon=False, loc="upper left", fontsize=7.6)

    for row in data["e_cost_accuracy"]:
        solver = row["solver"]
        color = {"coarse": RED, "base": TEAL, "tight": BLUE}[solver]
        e.semilogy(row["median_nfe"], row["worst_pairwise_error"], "o", color=color, markersize=6)
        e.annotate(solver.capitalize(), (row["median_nfe"], row["worst_pairwise_error"]),
                   xytext=(6, 1), textcoords="offset points", fontsize=8, color=color)
    e.axhline(data["density_gate"], color=RED, linestyle=":", linewidth=1.15)
    e.set(xlabel="Median ODE RHS evaluations", ylabel=r"Max. pairwise $\Delta\ell$ error", xlim=(130, 450))

    positions = {("direct", "matched_null"): 4, ("fast", "matched_null"): 3,
                 ("strict", "matched_null"): 2, ("fast", "original_marginal_axis_shift"): 1,
                 ("strict", "original_marginal_axis_shift"): 0}
    for observation, label, color, delta in (("P", "4 days", BLUE, .12),
                                             ("expanded-00", "8 days", TEAL, -.12)):
        subset = [r for r in data["f_cpu_latency"] if r["observation"] == observation]
        mid = np.array([r["median_ms"] for r in subset])
        interval = [mid - [r["p10_ms"] for r in subset], [r["p90_ms"] for r in subset] - mid]
        f.errorbar(mid, [positions[r["method"], r["control"]] + delta for r in subset],
                   xerr=interval, fmt="o", color=color, capsize=2.5, markersize=4, label=label)
    f.set_xscale("log")
    f.set(xlabel="Steady latency per call (ms)", xlim=(.35, 1100), ylim=(-.5, 5.2))
    f.set_yticks(list(range(5)), ["Strict stress", "Fast stress", "Strict null", "Fast null", "A-matched"])
    f.tick_params(axis="y", labelsize=7.6)
    f.legend(frameon=False, loc="upper right", fontsize=7.6, ncol=2)

    axes_figure.text(.078, .951, "B2   Probability-flow likelihood validation",
                     fontsize=17, fontweight="bold", color="#182b43")
    axes_figure.text(.078, .91, "Analytic Gaussian controls and equal-arm fit_081 pilots",
                     fontsize=10, color="#44546a")
    axes_figure.text(.078, .063,
                     "Dotted red lines mark acceptance gates. Panel B displays values below 10⁻¹⁶ at that floor. "
                     "Panel F shows M5 CPU medians and P10–P90 (25 calls per group).",
                     fontsize=8, color="#44546a")
    axes_figure.savefig(output / "B2_probability_flow_validation.pdf", metadata={
        "CreationDate": datetime(2026, 11, 30, tzinfo=timezone.utc),
        "Title": "B2 Probability-flow likelihood validation",
    })
    axes_figure.savefig(output / "B2_probability_flow_validation.png", dpi=dpi,
                        metadata={"Title": "B2 Probability-flow likelihood validation"})
    plt.close(axes_figure)


def accept(reports, data):
    counts = {
        "p4_1_in_prior_points": reports["p4_1"]["candidate_count_in_prior"],
        "p4_2_physical_time_checks": reports["p4_2"]["summary"]["physical_diffusion_time_checks"],
        "p4_3_exact_null_checks": reports["p4_3"]["exact_zero_controls"],
        "p4_4_density_checks": len(data["a_known_gaussian"]),
        "p4_4_grid_points": reports["p4_4"]["posterior_grid"]["points"],
        "p4_5_strict_references": reports["p4_5"]["case_counts"]["strict"],
        "p4_5_original_stress_cases": sum(reports["p4_5_stress"]["stress_counts_by_sample"].values()),
        "p4_6_timed_calls": reports["p4_6"]["rows"],
    }
    expected = (33, 924, 14, 16, 99, 198, 66, 310)
    if tuple(counts.values()) != expected:
        raise ValueError(f"Unexpected P4 control coverage: {counts}")
    metrics = {
        "known_gaussian_log_ratio_max_error": max(r["log_r_abs"] for r in data["a_known_gaussian"]),
        "gaussian_divergence_max_error": max(r["gaussian_residual_abs"] for r in data["b_divergence"]),
        "structured_divergence_max_error": data["b_structured_divergence_max_abs"],
        "grid_total_variation": reports["p4_4"]["posterior_grid"]["posterior_total_variation"],
        "selected_pairwise_error": reports["p4_5_stress"]["pooled_maximum_pairwise_error"][data["selected_solver"]],
        "recovered_original_cases_max_decimal_error": max(
            row["canonical_ode_absolute_error"] for row in reports["p4_5_stress"]["reference_diagnosis"]
        ),
    }
    limit = [1e-8, data["divergence_gate"], data["divergence_gate"], 1e-9,
             data["density_gate"], reports["p4_5"]["gates"]["strict_absolute"]]
    np.testing.assert_array_less(list(metrics.values()), limit)
    return counts, metrics


def p5_interface(reports, source_revision, parameter_names):
    handoff = reports["handoff"]
    return {
        "kind": "p5_interface_contract",
        "source_revision": source_revision,
        "scope": "P4 numerical approval for analytic controls and four/eight-day CPU timing",
        "parameter_names_code": parameter_names,
        "observations": {"input": "packed left-conjugated XYZ, [6, day, frequency]",
                         "model_state": "[day, frequency, 6], fixed affine coordinates",
                         "reference_measure": handoff["reference_measure"],
                         "fft_factor_source": "P3.8 portable convention fixture"},

        "physics_reference": "A-matched, with identical observation, frequency mask and ten-parameter prior",
        "residual_adapter": {"call": "prepared_residual(x, time)", "conditioning": "one fixed ten-parameter candidate",
                             "output": "ScoreEvaluation(score with x.shape, scalar summed divergence)"},
        "flow_entrypoint": "sgwb_diffusion.likelihoods.probability_flow.evaluate_corrected_likelihood",
        "flow_output": ["log_g", "log_r", "log_b", "status", "flow.nfe", "flow.accepted_steps", "elapsed_seconds"],
        "vp_schedule": {"beta_start": reports["p4_2"]["schedule"]["0.0"]["beta"],
                        "beta_end": reports["p4_2"]["schedule"]["1.0"]["beta"]},
        "p4_engineering_solver_candidate": reports["p4_5_stress"]["selected"],
        "train_validation_test_seed_namespaces": handoff["evaluation"]["fresh_realization_seed_namespaces"],
        "must_complete_before_physical_training": [
            "Register independent observation IDs and split by complete observation pair.",
            "Fit and freeze the affine whitening transform on training observations.",
            "Record data, preprocessing, scaling, seed and model configuration hashes.",
        ],
        "must_complete_before_formal_posterior": [
            "Validate the trained residual, divergence, start time, terminal approximation and likelihood differences.",
            "Measure synchronized trained-model latency and solver calls on the target backend.",
            "Freeze the numerical target and sampler/optional proxy after warmup.",
            "Verify checkpoint recovery and four-chain posterior diagnostics.",
        ],
        "posterior_engineering_targets": {"max_pairwise_delta_loglike_error": reports["p4_5_stress"]["pairwise_gate"],
                                          "max_rank_normalized_rhat": 1.01,
                                          "min_bulk_ess": 400, "min_tail_ess": 200},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load(args.config)
    directories, reports, checked_tables = read_evidence(config)
    data = build_data(directories, reports, config)
    counts, metrics = accept(reports, data)
    args.output.mkdir(parents=True, exist_ok=False)
    parameter_names = load(directories["p4_1"] / "candidate-points.json")["parameter_names"]
    write(args.output / "B2_source_data.json", data)
    write(args.output / "p5-interface.json", p5_interface(reports, config["source_revision"], parameter_names))
    figure(data, args.output, config["figure"]["dpi"])
    artifacts = {path.name: {"sha256": digest(path), "bytes": path.stat().st_size}
                 for path in sorted(args.output.iterdir())}
    report = {
        "status": "pass_p4_7_b2_and_p5_interface", "scope": config["scope"],
        "source_revision": config["source_revision"], "config_sha256": digest(args.config),
        "builder_sha256": digest(Path(__file__)), "matplotlib": matplotlib.__version__,
        "verified_inputs": config["inputs"], "verified_source_artifact_count": checked_tables,
        "counts": counts, "metrics": metrics,
        "p5_status": "engineering interface ready; fresh data, training-only whitening and learned-model validation pending",
        "artifacts": artifacts,
    }
    write(args.output / "verification.json", report)
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
