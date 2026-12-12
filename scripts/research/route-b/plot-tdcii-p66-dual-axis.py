#!/usr/bin/env python3
"""Plot saved B-linear PF slices against accepted same-observation marginals.

Pure renderer: no sampling, model training, likelihood evaluation or peak fitting.
All four pages share each parameter's x range and both linear y ranges.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

HELPER = Path(__file__).with_name("plot-tdcii-p66-truth-grid.py")
spec = importlib.util.spec_from_file_location("truth_plot", HELPER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require, digest = base.require, base.digest
BLUE, ORANGE = "#24679A", "#CF813C"
SEEDS = [2605683, 2605681]
FITS = {
    "G": "G-A-matched-weighted-em-2345-conditional/formal",
    "P": "P-A-matched-slice-boost2.0/formal",
}


def read_chains(repo, registry):
    samples, evidence = {}, {}
    for cell, relative in FITS.items():
        folder = repo / "results/research/route-b/p66-tdcii-first-fit" / relative
        audit = json.loads((folder / "audit.json").read_text())
        receipt = json.loads((folder / "verification-receipt.json").read_text())
        checkpoint = folder / "checkpoint.npz"
        require(audit["passed"] and receipt["passed"], f"Unaccepted chain: {cell}")
        require(digest(checkpoint) == audit["checkpoint_sha256"] == receipt["checkpoint_sha256"],
                f"Checkpoint hash mismatch: {cell}")
        require(digest(folder / "audit.json") == receipt["audit_sha256"], "Audit hash changed")
        binding = registry["bindings"][cell + "-A-matched"]
        require(audit["identity"]["receipt_sha256"] == binding["receipt_sha256"], "Target changed")
        for key in ("fft_values_sha256", "generation_sha256", "prior", "reference_context"):
            require(receipt["target_contract"][key] == binding["contract"][key],
                    f"Chain/grid {key} mismatch: {cell}")
        require(audit["identity"]["id"] == registry["protocol"]["observation_id"], "Wrong observation")
        require(audit["identity"]["cell"] == cell and audit["identity"]["method"] == "A-matched",
                "Wrong method or cell")
        with np.load(checkpoint, allow_pickle=False) as z:
            require(json.loads(str(z["identity"])) == audit["identity"] == receipt["identity"],
                    "Checkpoint identity mismatch")
            draws = z["draws"]
            require(draws.shape == (4, audit["steps"], 10) and np.isfinite(draws).all(), "Bad chain")
            samples[cell] = draws[:, audit["warmup"]:, :].reshape(-1, 10).copy()
        bounds = np.asarray(registry["bounds"])
        require(np.all((samples[cell] >= bounds[:, 0]) & (samples[cell] <= bounds[:, 1])), "Outside prior")
        evidence[cell] = {
            "files": {str((folder / name).relative_to(repo)): digest(folder / name)
                      for name in ("checkpoint.npz", "audit.json", "verification-receipt.json")},
            "warmup_per_chain": audit["warmup"], "retained_states": len(samples[cell]),
            "chain_shape": list(draws.shape), "observation_id": audit["identity"]["id"],
            "target_receipt_sha256": binding["receipt_sha256"],
            "max_rhat": float(max(audit["diagnostics"]["rhat_rank"])),
            "min_bulk_ess": float(min(audit["diagnostics"]["ess_bulk"])),
            "min_tail_ess": float(min(audit["diagnostics"]["ess_tail"])),
        }
    return samples, evidence


def prepare(registry, rows, samples):
    truth = np.asarray(registry["truth"])
    anchor = registry["anchor_id"]
    panels = []
    for axis, name in enumerate(registry["parameter_order"]):
        ids = []
        for pid in registry["one_d_ids"]:
            theta = np.asarray(registry["points"][pid]["theta"])
            if np.array_equal(np.delete(theta, axis), np.delete(truth, axis)):
                ids.append(pid)
        ids = sorted(set(ids), key=lambda p: registry["points"][p]["theta"][axis])
        x = np.array([registry["points"][pid]["theta"][axis] for pid in ids])
        require(np.all(np.diff(x) > 0), "Duplicated coordinate")
        curves, maxima, quantiles = {}, {}, {}
        support = [truth[axis]]
        for cell in ("G", "P"):
            quantiles[cell] = np.quantile(samples[cell][:, axis], [.0005, .9995]).tolist()
            support.extend(quantiles[cell])
            for seed in (0, 1):
                key = f"{cell}/seed{seed}"
                y = np.array([rows[cell][seed][pid][1] - rows[cell][seed][anchor][1] for pid in ids])
                require(np.isfinite(y).all(), "Nonfinite PF curve")
                curves[key] = y.tolist()
                maximum = int(np.argmax(y))
                bound = registry["bounds"][axis]
                maxima[key] = {"x": float(x[maximum]), "delta_log_l_nat": float(y[maximum]),
                               "point_id": ids[maximum], "on_prior_boundary": bool(x[maximum] in bound)}
                # Preserve all sampled high-likelihood regions, including separated ones.
                support.extend(x[y >= y.max() - 10.0].tolist())
        lo, hi = min(support), max(support)
        pad = .04 * (hi - lo)
        prior = registry["bounds"][axis]
        xlim = [max(prior[0], lo - pad), min(prior[1], hi + pad)]
        # Construct the histogram using ALL states before choosing a viewport.
        all_samples = np.concatenate([samples[c][:, axis] for c in ("G", "P")])
        edges = np.linspace(float(all_samples.min()), float(all_samples.max()), 81)
        histograms = {}
        for cell in ("G", "P"):
            values = samples[cell][:, axis]
            counts, _ = np.histogram(values, bins=edges)
            require(counts.sum() == len(values), "Histogram lost samples")
            density = counts / (len(values) * np.diff(edges))
            integral = float(np.sum(density * np.diff(edges)))
            require(abs(integral - 1) < 1e-12, "Histogram normalization failed")
            outside_left = float(np.mean(values < xlim[0]))
            outside_right = float(np.mean(values > xlim[1]))
            require(outside_left + outside_right <= .0011, "Too much posterior cropped")
            histograms[cell] = {"counts": counts.tolist(), "density": density.tolist(),
                                "integral_all_bins": integral,
                                "omitted_left_fraction": outside_left,
                                "omitted_right_fraction": outside_right,
                                "sample_count": len(values)}
        ys = []
        for y in curves.values():
            y = np.asarray(y)
            ys.extend(y[(x >= xlim[0]) & (x <= xlim[1])].tolist())
            # Only for axis bounds; these are not evaluated grid nodes or maxima.
            ys.extend(np.interp(xlim, x, y).tolist())
        span = max(max(ys) - min(ys), 1.)
        ylim_left = [min(min(ys), 0) - .08 * span, max(max(ys), 0) + .14 * span]
        ylim_right = [0., 1.16 * max(max(h["density"]) for h in histograms.values())]
        posterior_zoom = [min(q[0] for q in quantiles.values()), max(q[1] for q in quantiles.values())]
        zoom_width = posterior_zoom[1] - posterior_zoom[0]
        zoom = zoom_width < .45 * (xlim[1] - xlim[0])
        panels.append({"axis": axis, "name": name, "truth": float(truth[axis]),
                       "grid_ids": ids, "x": x.tolist(), "curves": curves,
                       "maxima": maxima, "quantiles_0005_9995": quantiles,
                       "histogram_edges": edges.tolist(), "histograms": histograms,
                       "xlim": xlim, "ylim_left": ylim_left, "ylim_right": ylim_right,
                       "posterior_zoom": posterior_zoom if zoom else None})
    return panels


def ticks(ax, which="both", small=False):
    for axis in ([ax.xaxis, ax.yaxis] if which == "both" else [ax.yaxis]):
        axis.set_major_locator(MaxNLocator(nbins=4 if small else 5))
        fmt = ScalarFormatter(useOffset=False, useMathText=True)
        fmt.set_powerlimits((-3, 4))
        axis.set_major_formatter(fmt)
    ax.tick_params(direction="in", labelsize=7 if small else 9, length=3, width=.6)


def draw(output, cell, seed, panels, parameters, evidence, dpi):
    fig, axes = plt.subplots(5, 2, figsize=(14.4, 16.8))
    fig.subplots_adjust(left=.075, right=.925, bottom=.065, top=.90, hspace=.65, wspace=.42)
    fig.suptitle(rf"{cell} observation: B-linear PF slices and Gaussian-likelihood posteriors",
                 fontsize=17, y=.986)
    fig.text(.5, .962,
             rf"Same observation 000001/{cell}; two-day equal-arm time domain; PF training seed {SEEDS[seed]}",
             ha="center", fontsize=11)
    fig.text(.5, .943,
             r"PF: other nine coordinates fixed at the injection. A-matched marginals: other coordinates integrated out.",
             ha="center", fontsize=10)
    handles = [Line2D([], [], color=BLUE, marker="o", markersize=3, label="B-linear PF slice"),
               Patch(facecolor=ORANGE, alpha=.45, edgecolor=ORANGE, label="A-matched Gaussian marginal density"),
               Line2D([], [], color="black", ls="--", lw=1, label="Injected value"),
               Line2D([], [], color=BLUE, marker="D", ls="none", markersize=5, label="PF saved-grid maximum")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .927),
               ncol=4, frameon=False, fontsize=9.5, columnspacing=1.4)
    rendered = []
    for panel, ax, parameter in zip(panels, axes.flat, parameters):
        right = ax.twinx()
        right.set_zorder(1); ax.set_zorder(2); ax.patch.set_visible(False)
        histogram = panel["histograms"][cell]
        right.stairs(histogram["density"], panel["histogram_edges"], color=ORANGE,
                     fill=True, alpha=.42, linewidth=.7)
        right.stairs(histogram["density"], panel["histogram_edges"], color=ORANGE, linewidth=.65)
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
        ticks(ax); ticks(right, "y")
        ax.tick_params(axis="y", colors=BLUE); right.tick_params(axis="y", colors=ORANGE)
        ax.spines["left"].set_color(BLUE); right.spines["right"].set_color(ORANGE)
        ax.set_xlabel(base.parameter_label(parameter), fontsize=11, labelpad=4)
        ax.set_ylabel(r"$\Delta\log L\;[\mathrm{nat}]$", color=BLUE, fontsize=10)
        right.set_ylabel(r"$p_A(\theta_i\mid x_{\mathrm{obs}})$", color=ORANGE, fontsize=10)
        ax.set_title(rf"({chr(97+panel['axis'])}) Injection $\theta_{{\star,{panel['axis']+1}}}={base.number(panel['truth'])}$",
                     loc="left", fontsize=10.5, pad=9)
        tail = histogram["omitted_left_fraction"] + histogram["omitted_right_fraction"]
        note = rf"Outside x range: {100*tail:.3f}\%"
        if maximum["on_prior_boundary"]:
            note += r"; PF max at prior edge"
        ax.text(.01, .98, note, transform=ax.transAxes, va="top", fontsize=7.5,
                bbox={"facecolor": "white", "alpha": .87, "edgecolor": "none", "pad": 1.2})
        if panel["posterior_zoom"] is not None:
            inset = ax.inset_axes([.59, .50, .36, .35], zorder=20)
            inset.stairs(histogram["density"], panel["histogram_edges"], color=ORANGE,
                         fill=True, alpha=.42, linewidth=.7)
            inset.set(xlim=panel["posterior_zoom"], ylim=panel["ylim_right"])
            inset.set_title("Same posterior (zoom)", fontsize=7, pad=2)
            if panel["posterior_zoom"][0] <= panel["truth"] <= panel["posterior_zoom"][1]:
                inset.axvline(panel["truth"], color="black", ls="--", lw=.6)
            ticks(inset, small=True)
        rendered.append({"name": panel["name"], "xlim": list(ax.get_xlim()),
                         "ylim_left": list(ax.get_ylim()), "ylim_right": list(right.get_ylim())})
    fig.text(.5, .033,
             r"$\Delta\log L=\log L_B(\theta_i,\theta_{\star,-i})-\log L_B(\theta_\star)$; "
             r"diamonds mark evaluated nodes, not continuous optima. Lines connect saved nodes.",
             ha="center", fontsize=9.5)
    fig.text(.5, .019,
             rf"All {evidence[cell]['retained_states']:,} retained A-matched states normalized before display; "
             r"density is in the labelled coordinate. Axes are identical across G/P and both seeds.",
             ha="center", fontsize=9)
    fig.text(.5, .006,
             r"Conditional likelihood and marginal density are different statistics; compare locations, not heights or areas across axes.",
             ha="center", fontsize=9)
    name = f"p66_{cell}_PF_seed{SEEDS[seed]}_Amatched_marginals"
    files = {}
    for suffix in ("pdf", "png"):
        path = output / f"{name}.{suffix}"
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {"dpi": dpi}
        fig.savefig(path, **kwargs)
        files[path.name] = digest(path)
    plt.close(fig)
    return name, files, rendered


def merge(output, names, artifacts):
    lines = [r"\pdfoutput=1", r"\pdfminorversion=5", r"\pdfcompresslevel=9",
             r"\pdfobjcompresslevel=0", r"\pdfinfoomitdate=1", r"\pdftrailerid{}",
             r"\pdfhorigin=0pt", r"\pdfvorigin=0pt", r"\pdfinclusioncopyfonts=1",
             r"\pdfinfo{/Title (Same-observation B-linear PF slices and Gaussian marginals)}"]
    for name in names:
        lines.extend([f"% SHA-256 {artifacts[name+'.pdf']}",
                      r"\pdfximage page 1 mediabox {"+name+".pdf}",
                      r"\setbox0=\hbox{\pdfrefximage\pdflastximage}",
                      r"\pdfpagewidth=\wd0", r"\pdfpageheight=\ht0",
                      r"\advance\pdfpageheight by \dp0", r"\shipout\box0"])
    lines.append(r"\end")
    (output / "comparison.tex").write_text("\n".join(lines)+"\n")
    run = subprocess.run(["pdftex", "-interaction=nonstopmode", "-halt-on-error", "comparison.tex"],
                         cwd=output, capture_output=True, text=True)
    require(run.returncode == 0, run.stdout[-3000:] + run.stderr[-1000:])
    require(len(re.findall(rb"/Type\s*/Page\b", (output / "comparison.pdf").read_bytes())) == 4,
            "Combined PDF does not contain four pages")
    artifacts["comparison.pdf"] = digest(output / "comparison.pdf")
    artifacts["comparison.tex"] = digest(output / "comparison.tex")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    repo = args.repo.resolve()
    folder = repo / "results/research/route-b/p66-tdcii-truth-grid"
    output = args.output or folder / "dual-axis"
    registry, parameters, truth, rows, inputs = base.read_inputs(repo, folder, "1d", ["G", "P"])
    require(not inputs["masked_evaluations"], "Plot requires complete saved strict slices")
    samples, chain_evidence = read_chains(repo, registry)
    panels = prepare(registry, rows, samples)
    base.style()
    output.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "p66-sameobs-dual-axis-data-v1", "inputs": inputs,
               "chains": chain_evidence, "training_seeds": SEEDS,
               "parameter_order": registry["parameter_order"], "truth": truth.tolist(),
               "policies": {
                   "histogram": "80 common bins over pooled G/P sample extrema; count/(ALL retained states * bin width)",
                   "retention": "Recorded warmup removed per chain; all later states, including repeats, equal weight; no thinning",
                   "coordinate": "draws in the registered physical/code coordinate, including base-10 log parameters; never internal q",
                   "viewport": "Union of G/P central 99.9% quantiles, truth, and all saved PF nodes within 10 nat of each seed maximum, plus 4% span padding clipped to prior",
                   "axes": "Same x and both linear y ranges for each parameter across all four figures",
                   "peak": "Maximum of union of existing local/wide/derivative one-dimensional nodes; no new evaluations or optimization",
                   "conditional": "Nine nuisance coordinates fixed at injected truth; PF is B-linear only",
                   "posterior": "Accepted same-observation A-matched joint MCMC marginalized empirically; not an exponentiated slice",
               }, "panels": panels}
    (output / "plot-data.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    artifacts, rendered, names = {}, {}, []
    for seed in (0, 1):
        for cell in ("G", "P"):
            name, files, limits = draw(output, cell, seed, panels, parameters, chain_evidence, args.dpi)
            artifacts.update(files); names.append(name); rendered[name] = limits
    first = rendered[names[0]]
    require(all(value == first for value in rendered.values()), "Rendered axes vary between figures")
    merge(output, names, artifacts)
    manifest = {"schema": "p66-sameobs-dual-axis-manifest-v1", "script_sha256": digest(__file__),
                "helper_sha256": digest(HELPER), "plot_data_sha256": digest(output / "plot-data.json"),
                "artifacts": artifacts, "page_order": names, "rendered_limits": rendered,
                "style": {"text.usetex": True, "font.family": "Computer Modern Roman", "dpi": args.dpi},
                "checks": {"accepted_same_observation_chains": True, "all_samples_normalized": True,
                           "truth_and_both_pf_maxima_visible": all(p["xlim"][0] <= m["x"] <= p["xlim"][1]
                               and p["xlim"][0] <= p["truth"] <= p["xlim"][1] for p in panels for m in p["maxima"].values()),
                           "all_four_pages_same_axes": True, "no_new_sampling_or_likelihood_calls": True}}
    (output / "plots-manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(output), "pages": 4, "checks": manifest["checks"]}, indent=2))


if __name__ == "__main__":
    main()
