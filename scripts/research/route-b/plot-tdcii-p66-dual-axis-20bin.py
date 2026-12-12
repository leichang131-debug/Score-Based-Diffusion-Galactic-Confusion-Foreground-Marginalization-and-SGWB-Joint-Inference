#!/usr/bin/env python3
"""Additional 20-bin display; preserve original 80-bin figures and all axis limits."""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HELPER = Path(__file__).with_name("plot-tdcii-p66-dual-axis.py")
spec = importlib.util.spec_from_file_location("dualaxis80", HELPER)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
require, digest = original.require, original.digest
BLUE, ORANGE = original.BLUE, original.ORANGE


def draw(output, cell, seed, panels, parameters, dpi):
    fig, axes = plt.subplots(5, 2, figsize=(14.4, 16.8))
    fig.subplots_adjust(left=.075, right=.925, bottom=.065, top=.885, hspace=.65, wspace=.42)
    fig.suptitle(rf"{cell} observation: B-linear PF slices and A-matched posterior marginals",
                 fontsize=17, y=.986)
    fig.text(.5, .962,
             rf"20-bin display; same observation 000001/{cell}; two-day equal-arm time domain; training seed {original.SEEDS[seed]}",
             ha="center", fontsize=11)
    fig.text(.5, .942,
             r"PF: other nine coordinates fixed at injection. Posterior: other coordinates integrated out under the Gaussian likelihood.",
             ha="center", fontsize=10)
    handles = [Line2D([], [], color=BLUE, marker="o", markersize=3, label="B-linear PF slice"),
               Patch(facecolor=ORANGE, alpha=.45, edgecolor=ORANGE,
                     label="A-matched posterior marginal (Gaussian likelihood)"),
               Line2D([], [], color="black", ls="--", lw=1, label="Injected value"),
               Line2D([], [], color=BLUE, marker="D", ls="none", markersize=5, label="PF saved-grid maximum")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .927),
               ncol=2, frameon=False, fontsize=9.5, columnspacing=2.5, labelspacing=.45)
    rendered = []
    for panel, ax, parameter in zip(panels, axes.flat, parameters):
        right = ax.twinx()
        right.set_zorder(1); ax.set_zorder(2); ax.patch.set_visible(False)
        histogram = panel["histograms"][cell]
        right.stairs(histogram["density"], panel["histogram_edges"], color=ORANGE,
                     fill=True, alpha=.42, linewidth=.7)
        right.stairs(histogram["density"], panel["histogram_edges"], color=ORANGE, linewidth=.8)
        key = f"{cell}/seed{seed}"
        ax.plot(panel["x"], panel["curves"][key], color=BLUE, lw=1.25,
                marker="o", markersize=2.25, markeredgewidth=0)
        ax.axhline(0, color=".6", lw=.5, zorder=0)
        ax.axvline(panel["truth"], color="black", ls="--", lw=.9)
        maximum = panel["maxima"][key]
        ax.plot(maximum["x"], maximum["delta_log_l_nat"], marker="D", color=BLUE,
                markeredgecolor="white", markeredgewidth=.5, markersize=6,
                linestyle="none", zorder=10, clip_on=False)
        ax.set(xlim=panel["xlim"], ylim=panel["ylim_left"])
        right.set(ylim=panel["ylim_right"])
        original.ticks(ax); original.ticks(right, "y")
        ax.tick_params(axis="y", colors=BLUE); right.tick_params(axis="y", colors=ORANGE)
        ax.spines["left"].set_color(BLUE); right.spines["right"].set_color(ORANGE)
        ax.set_xlabel(original.base.parameter_label(parameter), fontsize=11, labelpad=4)
        ax.set_ylabel(r"$\Delta\log L\;[\mathrm{nat}]$", color=BLUE, fontsize=10)
        right.set_ylabel(r"$p_A(\theta_i\mid x_{\mathrm{obs}})$", color=ORANGE, fontsize=10)
        ax.set_title(rf"({chr(97+panel['axis'])}) Injection $\theta_{{\star,{panel['axis']+1}}}={original.base.number(panel['truth'])}$",
                     loc="left", fontsize=10.5, pad=9)
        tail = histogram["omitted_left_fraction"] + histogram["omitted_right_fraction"]
        note = rf"Outside x range: {100*tail:.3f}\%"
        if maximum["on_prior_boundary"]:
            note += r"; PF max at prior edge"
        ax.text(.01, .98, note, transform=ax.transAxes, va="top", fontsize=7.5,
                bbox={"facecolor": "white", "alpha": .87, "edgecolor": "none", "pad": 1.2})
        rendered.append({"name": panel["name"], "xlim": list(ax.get_xlim()),
                         "ylim_left": list(ax.get_ylim()), "ylim_right": list(right.get_ylim())})
    fig.text(.5, .033,
             r"$\Delta\log L=\log L_B(\theta_i,\theta_{\star,-i})-\log L_B(\theta_\star)$; "
             r"diamonds: saved-grid maxima; lines connect evaluated nodes.", ha="center", fontsize=9.5)
    fig.text(.5, .019,
             r"20 bins; all 97,280 retained states normalized before display. Same coordinates and both y scales as the 80-bin version.",
             ha="center", fontsize=9)
    fig.text(.5, .006,
             r"Density is in the labelled coordinate. Conditional likelihood and posterior marginal are different statistics; axis heights are not comparable.",
             ha="center", fontsize=9)
    name = f"p66_{cell}_PF_seed{original.SEEDS[seed]}_Amatched_marginals_20bin"
    artifacts = {}
    for suffix in ("pdf", "png"):
        path = output / f"{name}.{suffix}"
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {"dpi": dpi}
        fig.savefig(path, **kwargs)
        artifacts[path.name] = digest(path)
    plt.close(fig)
    return name, artifacts, rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    repo = args.repo.resolve()
    folder = repo / "results/research/route-b/p66-tdcii-truth-grid"
    source = folder / "dual-axis"
    output = args.output or folder / "dual-axis-20bin"
    require(output.resolve() != source.resolve(), "The 80-bin archive must not be overwritten")
    manifest80 = json.loads((source / "plots-manifest.json").read_text())
    data80 = json.loads((source / "plot-data.json").read_text())
    require(digest(source / "plot-data.json") == manifest80["plot_data_sha256"], "Source data changed")
    require(digest(HELPER) == manifest80["script_sha256"], "Original renderer changed")
    for name, expected in manifest80["artifacts"].items():
        require(digest(source / name) == expected, "Original artifact changed: " + name)
    registry = json.loads((folder / "registry.json").read_text())
    samples, chain_evidence = original.read_chains(repo, registry)
    require(chain_evidence == data80["chains"], "The accepted posterior samples changed")
    data = deepcopy(data80)
    data["schema"] = "p66-sameobs-dual-axis-20bin-data-v1"
    data["source_80bin"] = {"plot_data_sha256": digest(source / "plot-data.json"),
                            "manifest_sha256": digest(source / "plots-manifest.json")}
    data["policies"]["histogram"] = "20 bins by merging each four adjacent original bins; raw full-chain recount; count/(ALL retained states * bin width)"
    data["policies"]["axes"] = "All four pages share x and both linear y limits, exactly as in the original 80-bin archive"
    for panel in data["panels"]:
        i = panel["axis"]
        edges = np.asarray(panel["histogram_edges"])[::4]
        require(len(edges) == 21, "Expected original 80 bins")
        panel["histogram_edges"] = edges.tolist()
        for cell in ("G", "P"):
            h = panel["histograms"][cell]
            counts, _ = np.histogram(samples[cell][:, i], bins=edges)
            np.testing.assert_array_equal(counts, np.asarray(h["counts"]).reshape(20, 4).sum(axis=1))
            require(counts.sum() == h["sample_count"], "Histogram lost samples")
            density = counts / (h["sample_count"] * np.diff(edges))
            integral = float(np.sum(density * np.diff(edges)))
            require(abs(integral-1) < 1e-12, "Normalization failed")
            require(density.max() <= panel["ylim_right"][1], "Fixed right axis clips histogram")
            h.update(counts=counts.tolist(), density=density.tolist(), integral_all_bins=integral)
    parameters_file = repo / "configs/research/shared/parameters.json"
    require(digest(parameters_file) == data["inputs"]["parameter_metadata"]["sha256"], "Parameter labels changed")
    by_name = {p["name"]: p for p in json.loads(parameters_file.read_text())["parameters"]}
    parameters = [by_name[name] for name in data["parameter_order"]]
    original.base.style()
    output.mkdir(parents=True, exist_ok=True)
    (output / "plot-data.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    artifacts, names, rendered = {}, [], {}
    for seed in (0, 1):
        for cell in ("G", "P"):
            name, files, limits = draw(output, cell, seed, data["panels"], parameters, args.dpi)
            artifacts.update(files); names.append(name); rendered[name] = limits
    original_limits = next(iter(manifest80["rendered_limits"].values()))
    require(all(limits == original_limits for limits in rendered.values()), "Changed display axes")
    original.merge(output, names, artifacts)
    manifest = {"schema": "p66-sameobs-dual-axis-20bin-manifest-v1", "script_sha256": digest(__file__),
                "helper_sha256": digest(HELPER), "plot_data_sha256": digest(output / "plot-data.json"),
                "source_80bin": data["source_80bin"], "page_order": names,
                "artifacts": artifacts, "rendered_limits": rendered,
                "style": {"text.usetex": True, "font.family": "Computer Modern Roman", "dpi": args.dpi},
                "checks": {"twenty_bins_all_panels": True, "full_sample_normalization": True,
                           "axes_identical_to_80bin": True, "original_artifacts_unchanged": True,
                           "no_new_sampling_or_likelihood_evaluation": True}}
    (output / "plots-manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(output), "pages": 4, "checks": manifest["checks"]}, indent=2))


if __name__ == "__main__":
    main()
