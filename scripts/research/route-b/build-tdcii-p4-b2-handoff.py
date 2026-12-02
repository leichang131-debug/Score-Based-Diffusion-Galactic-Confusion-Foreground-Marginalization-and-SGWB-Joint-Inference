#!/usr/bin/env python3
"""Render the TDC II B2 validation figure and freeze the P5 interface contract."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
B = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-p4-b2-handoff.json")
HANDOFF = Path("configs/research/route-b/tdcii-p3-handoff.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
PARAMETERS = Path("configs/research/shared/parameters.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, revision):
    expected = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"])
    require((ROOT / path).read_bytes() == expected, f"Changed upstream input: {path}")
    return read(ROOT / path)


def collect(cfg):
    revision = cfg["source_revision"]
    reports, evidence, filenames = {}, {}, {}
    for label, (filename, status) in cfg["evidence"].items():
        path = B / filename
        data = pinned(path, revision)
        require(data["status"] == status, f"{label}: invalid status")
        reports[label], filenames[label] = data, path
        evidence[str(path)] = digest(ROOT / path)
        for name, expected in (data.get("outputs_sha256") or data.get("outputs") or {}).items():
            output = path.with_name(name)
            # Some older products use a nested manifest entry.
            checksum = expected if isinstance(expected, str) else expected["sha256"]
            require(digest(ROOT / output) == checksum, f"Changed artifact: {output}")
            evidence[str(output)] = checksum
        for code, expected in data.get("code_sha256", {}).items():
            require(digest(ROOT / code) == expected, f"Changed accepted implementation: {code}")
            evidence[code] = expected
    def record(path, expected):
        actual = digest(ROOT / path)
        require(actual == expected, f"Changed acceptance artifact: {path}")
        evidence[str(path)] = actual

    def replay(label):
        path = filenames[label].with_name("replay.json")
        report = pinned(path, revision)
        evidence[str(path)] = digest(ROOT / path)
        return report

    for key, hash_field in (("preflight", "verification_sha256"), ("p4_3", "verification_sha256"),
                            ("p4_6", "accepted_verification_sha256")):
        record(filenames[key], replay(key)[hash_field])
    for key, field in (("p4_1", "outputs_sha256"), ("p4_2", "vp_output_sha256"),
                       ("p4_4", "outputs_sha256"), ("p4_5", "byte_identical_outputs_sha256")):
        for name, expected in replay(key)[field].items():
            record(filenames[key].with_name(name), expected)
    scale_replay = replay("p4_6")
    require(scale_replay["numerically_identical_calls"] == reports["p4_6"]["total_calls"],
            "Incomplete scale replay")
    p4_1 = reports["p4_1"]
    for key in ("p4_2", "p4_3", "p4_4", "p4_5", "p4_6"):
        require(reports[key]["fixture_sha256"] == p4_1["fixture_sha256"], "Fixture hashes disagree")
    for key in ("p3_handoff", "preflight", "p4_2", "p4_3", "p4_4", "p4_5"):
        require(reports[key]["scope"] == p4_1["scope"], "Accepted two-day scopes disagree")
    for label, obj in reports["p4_6_followup"]["numerical_results"].items():
        record(filenames["p4_6_followup"].with_name(f"{label}-verification.json"), obj["report_sha256"])
        record(filenames["p4_6_followup"].with_name(f"{label}-cases.csv"), obj["csv_sha256"])
    record(filenames["p4_6_followup"].with_name("published-fixture.json"),
           reports["p4_6_followup"]["independent_official_manifest_rebuild_sha256"])
    budget_replay = replay("p4_5")
    record(filenames["p4_5"].with_name("timing-summary.json"),
           budget_replay["wall_time_files_sha256"]["accepted"]["timing-summary.json"])
    return reports, evidence


def plot_data(reports, registry):
    budget = reports["p4_5"]
    selected = budget["selected"]["label"]
    path = ROOT / B / "p4-tdcii-error-budget/solver-scan.csv"
    groups = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["solver"] != selected:
                continue
            require(row["status"] == "ok", "Failed row in the selected solver")
            key = (row["observation"], row["control"])
            group = groups.setdefault(key, {})
            require(row["candidate"] not in group, "Duplicate candidate in selected solver")
            group[row["candidate"]] = [float(row[key]) for key in
                                      ("direct_logpdf", "strict_logpdf", "combined_logpdf")]
    counts = budget["case_counts"]
    require(len(groups) == counts["pair_groups"], "Incomplete pair groups")
    pairs = []
    for (obs, ctrl), group in groups.items():
        require(set(group) == set(registry["candidate_order"]), "Incomplete candidate group")
        for left, right in registry["pairs"]:
            direct, strict, fast = np.array(group[left]) - group[right]
            pairs.append({"observation": obs, "control": ctrl, "left": left, "right": right,
                          "direct_delta": direct, "strict_delta": strict, "selected_delta": fast,
                          "error_vs_direct": abs(fast - direct), "error_vs_strict": abs(fast - strict)})
    pair_gate = budget["gates"]["pair_absolute"]
    require(len(pairs) == counts["pairwise_comparisons_per_audit"], "Pair audit count differs")
    for ref in ("direct", "strict"):
        actual = max(r[f"error_vs_{ref}"] for r in pairs)
        recorded = budget["trial_solvers"][selected]["pairwise_worst"][f"combined_vs_{ref}_logpdf"]["maximum_absolute_error"]
        require(actual == recorded and actual < pair_gate, "B2 selected pair maximum disagrees with acceptance")
    d = reports["p4_3"]
    controls = {
        "12D Gaussian": [r["divergence_error_absolute"] for r in d["known_dense_gaussian"]],
        "60D probe": [row["divergence_error_absolute"] for r in d["same_coordinate_physical_probe"].values()
                    for row in r["rows"]],
        "24D nonlinear": [r["dense_autodiff_trace_error"] for r in d["small_structured"]["rows"]],
        "4740D nonlinear": [r["divergence_error_absolute"] for r in d["full_grid"]["nonlinear_rows"]],
    }
    trace_gate = d["gates"]["autodiff_absolute"]
    require(max(map(max, controls.values())) < trace_gate, "Residual trace gate failed")
    timing = read(ROOT / B / "p4-tdcii-error-budget/timing-summary.json")
    tolerance = [{"name": name, "rtol": row["settings"]["rtol"], "passing": row["passed"],
                  "maximum_pair_error": row["pairwise_worst"]["combined_vs_direct_logpdf"]["maximum_absolute_error"],
                  "median_nfe": row["median_nfe"], "median_flow_ms": 1e3 * timing[name]["median_flow_seconds"]}
                 for name, row in budget["trial_solvers"].items()]
    scale = reports["p4_6"]
    scale_rows = []
    for window, tier in scale["selected_by_window"].items():
        selected_groups = [g for g in scale["benchmark_groups"] if (g["window"], g["method"]) == (window, tier)]
        require(len(selected_groups) == 2 and all(g["passed_pair_gate"] for g in selected_groups),
                "Incomplete selected scale groups")
        scale_rows.append({"window": window, "solver": tier, "input": scale["window_sources"][window]["input"],
                           "dimensions": int(np.prod(scale["window_sources"][window]["shape"])),
                           "controls": {g["control"]: {"p10_median_p90_ms": [1e3 * x for x in
                               g["steady_wall_seconds"].values()], "median_nfe": g["steady_nfe"]["median"],
                               "peak_rss_bytes": g["peak_rss_after_calls_bytes"]} for g in selected_groups}})
    followup = reports["p4_6_followup"]["numerical_results"]
    require(all(max(r["max_pair_vs_qr"], r["max_pair_vs_strict_sentinels"]) < pair_gate
                for scenario in followup.values() for r in scenario["windows"].values()),
            "Long-window follow-up pair gate failed")
    return pairs, {"pair_gate": pair_gate, "trace_gate": trace_gate, "divergence_absolute_errors": controls,
                   "selected": selected, "terminal_scan": budget["terminal_only"],
                   "start_scan": budget["start_only_and_transported"], "tolerance_scan": tolerance,
                   "scale_timing": scale_rows, "scale_followup": followup}


def render(pairs, data, options, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2, "axes.titlesize": 9.4,
                         "axes.labelsize": 8.2, "axes.linewidth": .8, "pdf.fonttype": 42,
                         "mathtext.fontset": "stix", "legend.fontsize": 7.0, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    blue, teal, orange, gray = "#24589a", "#167b72", "#b05b21", "#626c79"
    fig = plt.figure(figsize=(10.5, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, wspace=.10, hspace=.12)

    a = fig.add_subplot(grid[0, 0])
    x = np.maximum([abs(r["direct_delta"]) for r in pairs], 1e-3)
    for label, color, ref in (("Strict ODE", orange, "strict"), ("Direct Gaussian", blue, "direct")):
        y = np.maximum([r[f"error_vs_{ref}"] for r in pairs], options["pair_error_floor"])
        a.scatter(x, y, s=5, color=color, label=label, alpha=.25, linewidths=0, rasterized=True)
    a.axhline(data["pair_gate"], linestyle="--", color=gray, linewidth=1, label="Acceptance limit")
    a.set(xscale="log", yscale="log", ylim=(5e-12, .35), xlabel=r"Absolute direct $\Delta\ell$",
          ylabel=r"Absolute error in $\Delta\ell$")
    a.set_title("(a) Two-day likelihood differences", loc="left", fontweight="bold")
    a.text(.02, .025, f"{len(pairs):,} pairs  |  rtol = 1e-9", transform=a.transAxes, color=gray, fontsize=7)
    a.legend(loc="lower right", frameon=False)

    b = fig.add_subplot(grid[0, 1])
    for i, (label, errors) in enumerate(data["divergence_absolute_errors"].items()):
        offset = np.linspace(-.13, .13, len(errors)) if len(errors) > 1 else [0.]
        b.scatter(i + offset, np.maximum(errors, 1e-16), color=teal, alpha=.37, s=12,
                  linewidths=0)
        b.plot(i, max(max(errors), 1e-16), "_", color=teal, markersize=13, markeredgewidth=1.5)
    b.axhline(data["trace_gate"], linestyle="--", color=gray, linewidth=1)
    b.set_xticks(range(4), ["12D\nGaussian", "60D\nprobe", "24D\nnonlinear", "4740D\nnonlinear"])
    b.set(yscale="log", ylabel="Absolute divergence error", ylim=(6e-17, 4e-11))
    b.set_title("(b) Residual score divergence", loc="left", fontweight="bold")
    b.text(.97, .95, "Dashed line: acceptance limit", ha="right", transform=b.transAxes, color=gray, fontsize=7)

    cg = grid[1, 0].subgridspec(1, 2, wspace=.06)
    c = fig.add_subplot(cg[0, 0])
    c2 = fig.add_subplot(cg[0, 1], sharey=c)
    end = sorted(data["terminal_scan"].items(), key=lambda item: float(item[0]))
    start = sorted(data["start_scan"].items(), key=lambda item: float(item[0]))
    c.plot(range(len(end)), [v["maximum_terminal_approximation_absolute_error"] for _, v in end],
           "o-", color=blue, markersize=4)
    c2.plot(range(len(start)), [v["maximum_same_state_absolute_error"] for _, v in start],
            "o-", color=orange, markersize=4, label="Untransported")
    c2.plot(range(len(start)), [v["maximum_transported_analytic_absolute_error"] for _, v in start],
            "s-", color=teal, markersize=4, label="Transport + Jacobian")
    c.set_xticks(range(len(end)), [f"{float(k):g}" for k, _ in end])
    c2.set_xticks(range(len(start)), [r"$10^{%d}$" % round(np.log10(float(k))) for k, _ in start])
    c.set(yscale="log", ylabel="Maximum absolute log-density error", xlabel="Terminal time $T$",
          ylim=(5e-8, 3e8))
    c2.set_xlabel("Positive start time")
    c2.tick_params(axis="y", labelleft=False)
    c.set_title("(c) Endpoint sensitivity", loc="left", fontweight="bold")
    c2.legend(loc="center left", bbox_to_anchor=(0., .36), frameon=False)

    dg = grid[1, 1].subgridspec(1, 2, wspace=.14)
    d = fig.add_subplot(dg[0, 0])
    d2 = fig.add_subplot(dg[0, 1])
    scan = data["tolerance_scan"]
    d.plot([v["rtol"] for v in scan], [v["maximum_pair_error"] for v in scan], color=blue)
    for v in scan:
        d.scatter(v["rtol"], v["maximum_pair_error"], marker="o" if v["passing"] else "x",
                  color=teal if v["passing"] else orange, s=25, zorder=4)
    d.axhline(data["pair_gate"], linestyle="--", color=gray, linewidth=1)
    d.set(xscale="log", yscale="log", xlabel="Solver rtol", ylabel=r"Max. error in $\Delta\ell$")
    d.invert_xaxis()
    d.set_title("(d) Solver and scale", loc="left", fontweight="bold")
    labels = ("2d TDC II", "4d", "8d narrow", "8d wide")
    for role, color, marker, text in (("zero_residual", blue, "o", "Zero"),
                                       ("known_mean_shift", orange, "s", "Mean shift")):
        points = np.array([row["controls"][role]["p10_median_p90_ms"] for row in data["scale_timing"]])
        d2.errorbar(range(4), points[:, 1], yerr=np.vstack((points[:, 1] - points[:, 0], points[:, 2] - points[:, 1])),
                    color=color, marker=marker, linewidth=1, markersize=3.5, capsize=2, label=text)
    d2.set(yscale="log", ylabel="CPU wall time (ms)", xlabel="4d / 8d synthetic controls")
    d2.set_xticks(range(4), labels, rotation=27, ha="right", fontsize=7)
    d2.legend(loc="upper left", frameon=False)
    for ax in (a, b, c, c2, d, d2):
        ax.grid(axis="y", color="#e0e5ea", linewidth=.68)
    fig.suptitle("B2  |  TDC II analytic likelihood validation", fontsize=15, fontweight="bold", x=.02, ha="left")
    fig.savefig(out / "B2_tdcii_validation.pdf", metadata={"CreationDate": None, "ModDate": None,
                                                            "Title": "B2 TDC II analytic likelihood validation"})
    fig.savefig(out / "B2_tdcii_validation.png", dpi=options["dpi"])
    plt.close(fig)


def contract(cfg, reports, registry, handoff_cfg, params):
    p45, p46 = reports["p4_5"], reports["p4_6"]
    p3 = reports["p3_handoff"]
    names = [p["name"] for p in params["parameters"]]
    require(names == registry["parameter_names"], "Shared parameter order disagrees with frozen candidate registry")
    fingerprints = p3["fixture_and_cache_hashes"]
    selected = p45["selected"]
    audit = read(ROOT / B / "p4-tdcii-scale-benchmark/input-audit.json")["windows"]["two_day"]
    for item in ["expected_matrix_sha256", "expected_cache_sha256"]:
        require(len(fingerprints[item]) == 64, "Missing P5 reference fingerprint")
    return {
        "schema_version": 1, "phase": "P4-TDCII.7_to_P5", "source_revision": cfg["source_revision"],
        "readiness": {"known_answer_and_adapter_smoke": "ready", "controlled_TDCII_training_cohort": "pending",
                      "learned_likelihood_benchmark_and_posterior": "pending"},
        "observation": {"scope": p3["scope"], "input_role": "exposed_engineering_regression_only",
                        "archive_axes": handoff_cfg["archive_axes"], "score_axes": handoff_cfg["score_axes"],
                        "feature_order": handoff_cfg["feature_order"], "fft_psd_factor": audit["fft_psd_factor"],
                        "frequency_hz_bounds": audit["frequency_hz_bounds"],
                        "cadence_seconds": audit["cadence_seconds"], "fft_samples": audit["fft_samples"],
                        "paths": {"matrix": str(MATRIX), "band_cache": str(CACHE),
                                  "engineering_fixture": "runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz"},
                        "fingerprints": {k: fingerprints[k] for k in
                            ("expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")},
                        "engineering_adapter_selection": {"experiments": ["E3", "E4"],
                            "selections": ["primary_interior_pair", "secondary_interior_pair"],
                            "ids": [1000, 1127]}},
        "parameter_contract": {"names": names, "bounds_code": registry["prior_bounds_code"],
                               "paper_value_per_code_unit": [p["paper_value_per_code_unit"] for p in params["parameters"]],
                               "network_mapping": "2 * (theta - lower) / (upper - lower) - 1",
                               "prior": "normalized independent uniform in code coordinates within local TDC II bounds"},
        "interfaces": {
            "engineering_load": "RouteBTarget.from_tdcii",
            "reference": "RouteBTarget.prepare_reference",
            "dsm_example": "prepare_target_dsm_example",
            "whitening": "FixedWhitening",
            "residual": "ScoreField returns state-shaped score and one scalar divergence",
            "compose": "CorrectedScore",
            "likelihood": "evaluate_corrected_likelihood",
            "posterior": "RouteBTarget.log_posterior",
            "density_values": {"log_g": "normalized reference in raw FFT coordinates",
                               "log_r": "log_b - log_g",
                               "log_b": "normalized corrected likelihood in raw FFT coordinates"},
            "jacobian": "sum block log absolute determinants in raw-coordinate densities, cancels in log_r",
            "outside_support": "return negative infinity for prior rejection; propagate numerical failure statuses",
            "new_window_and_training_adapter": "register dedicated loader, provenance, stable conditioning and equivalence tests",
        },
        "vp_schedule": {k: handoff_cfg["vp_control"][k] for k in ("beta_start", "beta_end")},
        "engineering_solver": {"method": "DOP853", **selected,
            "strict_exact_terminal_settings": p45["reference"]["strict_settings"],
            "tighter_standard_terminal_control": {"label": "very_precise", "start_time": selected["start_time"],
                "terminal_time": selected["terminal_time"], "terminal": selected["terminal"],
                **p45["trial_solvers"]["very_precise"]["settings"]},
            "analytic_scope_only": True},
        "long_window_controls": {"settings_by_window": p46["selected_by_window"],
             "synthetic_timing_windows": [k for k in p46["selected_by_window"] if k != "two_day"],
             "published_XYZ_control": "A-original numerical check on 4/8-day windows",
             "controlled_matched_qualification": "pending longer G/P generation and accepted A-matched response and cache"},
        "cohorts": {"namespaces": handoff_cfg["held_out_namespaces"],
                    "group_split_unit": "independent complete realization with all its windows and tiles",
                    "training_whitening_fit": "pending independent training cohort",
                    "engineering_whitening_fit": "deterministic midpoint map for analytic checks",
                    "accepted_modes": handoff_cfg["whitening"]["supported_shapes"],
                    "pilot_train_validation_target_counts": [64, 16],
                    "lock_test_before_training": True},
        "p5_acceptance": {
            "pairwise_loglikelihood_error_max": p45["gates"]["pair_absolute"],
            "recalibrate_learned_terminal_and_start": True,
            "smoke_recovery_preserves": ["weights", "EMA", "optimizer", "RNG", "step", "split", "whitening", "configuration"],
            "A800": ["memory and filesystem resource check", "synchronized cold and steady timings",
                     "NFE", "score and divergence time", "transfer overhead", "peak GPU memory"],
            "posterior": {"chains": 4, "rank_normalized_rhat_max": 1.01, "bulk_ess_min": 400, "tail_ess_min": 200,
                          "verify_recovery": True, "report_worst_parameter_ess_per_hour": True},
        },
    }


def acceptance(reports, data, pairs):
    p1, p2, p3, p4, p5, p6 = (reports[f"p4_{i}"] for i in range(1, 7))
    tol = p4["tolerances"]
    require(p1["candidate_count"] == 40 and p1["observations"] == 4 and p1["outside_prior_checks"] == 80,
            "Incomplete frozen candidate matrix")
    require(p2["physical_rows"] == 3360 and p2["dsm_examples"] == 2880
            and p2["maximum_density_error_fraction_of_gate"] <= 1, "VP acceptance gate failed")
    require(p3["full_grid"]["zero_residual_exact"] == p2["physical_rows"], "Zero-control coverage changed")
    require(abs(p4["one_dimensional_normalization"]["mass"] - 1) < tol["normalization_mass_absolute"]
            and p4["posterior_grid"]["posterior_total_variation"] < tol["posterior_total_variation"]
            and p4["physical_summary"]["maximum_absolute_entry_b_error"] < tol["physical_absolute"],
            "ODE density acceptance gate failed")
    require(p5["trial_solvers"][data["selected"]]["passed"], "Selected solver lacks acceptance")
    require(all(not group["failures"] for group in p6["benchmark_groups"]), "Benchmark solver failure recorded")
    more = reports["p4_6_followup"]["numerical_results"]
    for role, cases in (("synthetic", 1500), ("published", 240)):
        evidence = more[role]
        require(evidence["cases"] == cases and 2 * evidence["identical_numeric_pairs_after_csv_readback"] == cases,
                f"Incomplete {role} follow-up")
    return {
        "P4.1": {"observations": p1["observations"], "candidates": p1["candidate_count"],
                 "outside_prior_rejections": p1["outside_prior_checks"]},
        "P4.2": {"VP_cases": p2["physical_rows"], "DSM_cases": p2["dsm_examples"],
                 "maximum_score_relative_error": p2["score_relative_error"]},
        "P4.3": {"literal_zero_cases": p3["full_grid"]["zero_residual_exact"],
                 "maximum_full_grid_divergence_absolute_error": max(data["divergence_absolute_errors"]["4740D nonlinear"]),
                 "divergence_gate": data["trace_gate"]},
        "P4.4": {"one_dimensional_mass_error": abs(p4["one_dimensional_normalization"]["mass"] - 1),
                 "posterior_grid_TV": p4["posterior_grid"]["posterior_total_variation"],
                 "maximum_full_grid_loglikelihood_error": p4["physical_summary"]["maximum_absolute_entry_b_error"]},
        "P4.5": {"pair_checks": len(pairs), "selected": p5["selected"],
                 "max_pair_error_vs_direct": max(r["error_vs_direct"] for r in pairs),
                 "max_pair_error_vs_strict": max(r["error_vs_strict"] for r in pairs),
                 "pair_gate": data["pair_gate"]},
        "P4.6": {"replayed_benchmark_calls": p6["total_calls"], "selected_by_window": p6["selected_by_window"],
                 "independent_seed_evaluations": more["synthetic"]["cases"],
                 "published_XYZ_analytic_evaluations": more["published"]["cases"]},
    }


def main(args):
    cfg = read(ROOT / CONFIG)
    reports, evidence = collect(cfg)
    registry_path = B / "p4-tdcii-analytic-controls/candidate-registry.json"
    registry, handoff, parameters = [pinned(p, cfg["source_revision"]) for p in (registry_path, HANDOFF, PARAMETERS)]
    for p in (HANDOFF, PARAMETERS, MATRIX, CACHE):
        evidence[str(p)] = digest(ROOT / p)
    interface = contract(cfg, reports, registry, handoff, parameters)
    paths = interface["observation"]["paths"]
    hashes = interface["observation"]["fingerprints"]
    require(evidence[paths["matrix"]] == hashes["expected_matrix_sha256"]
            and evidence[paths["band_cache"]] == hashes["expected_cache_sha256"], "Contract cache identity failed")
    interface_path = B / "p4-tdcii-interface/verification.json"
    replay_sha = digest(args.interface_replay)
    require(replay_sha == evidence[str(interface_path)], "Live inference/DSM replay is not byte-identical")
    pairs, data = plot_data(reports, registry)
    checks = acceptance(reports, data, pairs)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with (out / "B2-pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    write(out / "B2-source-data.json", data)
    write(out / "p5-interface.json", interface)
    render(pairs, data, cfg["figure"], out)
    with (out / "B2-pairs.csv").open() as f:
        require(len(list(csv.DictReader(f))) == len(pairs), "Incomplete pair CSV readback")
    require(read(out / "p5-interface.json") == interface, "P5 interface JSON failed readback")
    verification = {
        "status": "pass_tdcii_p4_7_b2_and_p5_engineering_handoff",
        "source_revision": cfg["source_revision"], "accepted_checks": checks,
        "scope": {"physical": reports["p4_1"]["scope"], "extended_scale": "synthetic longer CPU controls",
                  "official_release": "A-original arithmetic comparison on 4/8-day XYZ"},
        "live_interface_replay_sha256": replay_sha,
        "input_sha256": evidence, "config_sha256": digest(ROOT / CONFIG),
        "driver_sha256": digest(Path(__file__)), "rendering": {"matplotlib": matplotlib.__version__,
                                                             "numpy": np.__version__, **cfg["figure"]},
        "outputs_sha256": {p.name: digest(p) for p in sorted(out.iterdir())},
    }
    write(out / "verification.json", verification)
    print(verification["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
