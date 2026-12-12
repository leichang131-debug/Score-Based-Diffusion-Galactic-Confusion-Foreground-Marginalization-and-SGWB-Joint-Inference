#!/usr/bin/env python3
"""Plot evaluated same-observation, truth-conditioned likelihood grids.

This renderer never samples, fits, interpolates maxima, or evaluates a likelihood.
All differences are formed from the separately evaluated truth anchor for the
same observation and method.  A marker denotes only a maximum on the saved grid.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import re

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


METHODS = ("A-matched", "B-linear seed 0", "B-linear seed 1")
COLORS = ("#24679A", "#BA5A37", "#428476")
TRUTH_COLOR = "#343942"
FIGURE_PREFIX = "p66_truth_conditioned"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def style():
    for executable in ("latex", "dvipng"):
        require(shutil.which(executable) is not None,
                f"{executable} is required: text.usetex=True has no fallback")
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 10,
        "axes.titleweight": "normal", "axes.linewidth": .7,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 9, "lines.linewidth": 1.3,
        "axes.unicode_minus": False, "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def number(value):
    """Compact numeric labels are still rendered by LaTeX."""
    if np.isclose(value, 2 / 3, rtol=0, atol=1e-14):
        return r"2/3"
    return f"{value:.6g}"


def parameter_label(parameter):
    symbol = parameter["paper_symbol"]
    if parameter["name"] == "N_acc_amp":
        return r"$" + symbol + r"/(10^{-15}\,\mathrm{m}\,\mathrm{s}^{-2}\,\mathrm{Hz}^{-1/2})$"
    if parameter["name"] == "delta_x_amp":
        return r"$" + symbol + r"/(10^{-12}\,\mathrm{m}\,\mathrm{Hz}^{-1/2})$"
    return "$" + symbol + "$"


def axes_style(ax, *, xbins=5, ybins=4):
    for axis, bins in ((ax.xaxis, xbins), (ax.yaxis, ybins)):
        axis.set_major_locator(MaxNLocator(nbins=bins, min_n_ticks=3))
        formatter = ScalarFormatter(useOffset=False, useMathText=True)
        formatter.set_powerlimits((-3, 4))
        axis.set_major_formatter(formatter)
    ax.tick_params(direction="in", top=True, right=True, length=3, width=.6)


def anchor_lines(ax, truth, *, horizontal=True):
    ax.axvline(truth, color=TRUTH_COLOR, lw=.8, ls=":", zorder=5)
    if horizontal:
        ax.axhline(0, color=".65", lw=.5, zorder=0)


def maximum_1d(ax, x, y, color):
    if not np.any(np.isfinite(y)):
        return {"unavailable": "All saved values failed"}
    maximum = int(np.nanargmax(y))
    ax.plot(x[maximum], y[maximum], marker="v", linestyle="none",
            ms=5, color=color, markeredgecolor="white", markeredgewidth=.5,
            clip_on=False, zorder=7)
    return dict(coordinate=float(x[maximum]), difference_nat=float(y[maximum]),
                on_boundary=bool(maximum in (0, len(x)-1)))


def maximum_2d(ax, x, y, z):
    if not np.any(np.isfinite(z)):
        return {"unavailable": "All saved values failed"}
    j, i = np.unravel_index(np.nanargmax(z), z.shape)
    ax.plot(x[i], y[j], marker="v", linestyle="none", ms=5.5,
            color="black", markeredgecolor="white", markeredgewidth=.7,
            clip_on=False, zorder=7)
    return dict(coordinates=[float(x[i]), float(y[j])], difference_nat=float(z[j, i]),
                on_boundary=bool(i in (0, len(x)-1) or j in (0, len(y)-1)))


def figure_heading(fig, law, view, dimension):
    fig.suptitle(
        rf"{law} observation: {dimension} conditional log-likelihood slices ({view} view)",
        fontsize=15, y=.989)
    fig.text(.5, .965,
             r"$\Delta\ell_m(\theta)=\ell_m(\theta)-\ell_m(\theta_\star)$; "
             r"all unscanned coordinates fixed at the injection $\theta_\star$",
             ha="center", va="top", fontsize=10)


def save(fig, output, name, dpi):
    paths = [output / f"{name}.{suffix}" for suffix in ("pdf", "png")]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None},
                bbox_inches="tight", pad_inches=.12)
    fig.savefig(paths[1], dpi=dpi, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    return {path.name: digest(path) for path in paths}


def plot_1d(output, law, view, grids, parameters, truth, dpi):
    """Ten cells; each has a likelihood panel and a smaller correction panel."""
    require(len(grids) == len(parameters) == 10, "Expected all ten 1D slices")
    fig = plt.figure(figsize=(12, 15.4))
    layout = fig.add_gridspec(5, 2, left=.075, right=.98, bottom=.055,
                             top=.91, hspace=.45, wspace=.23)
    figure_heading(fig, law, view, "1D")
    handles = [Line2D([], [], color=color, label=method,
                      ls="--" if seed == 2 else "-")
               for seed, (method, color) in enumerate(zip(METHODS, COLORS))]
    handles.extend([
        Line2D([], [], color=TRUTH_COLOR, ls=":", lw=.9, label="Injection"),
        Line2D([], [], color="black", marker="v", linestyle="none",
               ms=5, label="Saved-grid maximum"),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .945),
               ncol=5, frameon=False, handlelength=2.7, columnspacing=1.4)
    extrema = []
    for index, grid in enumerate(grids):
        subgrid = layout[index // 2, index % 2].subgridspec(2, 1,
                                                        height_ratios=(3, 1.15), hspace=.14)
        main = fig.add_subplot(subgrid[0])
        corr = fig.add_subplot(subgrid[1], sharex=main)
        x = grid["x"]
        maximum = {}
        for method_index, (method, color) in enumerate(zip(METHODS, COLORS)):
            z = grid["likelihood"][method_index]
            main.plot(x, z, color=color, ls="--" if method_index == 2 else "-")
            maximum[method] = maximum_1d(main, x, z, color)
        for seed in range(2):
            corr.plot(x, grid["correction"][seed], color=COLORS[seed+1],
                      ls="--" if seed else "-", lw=1.)
        for ax in (main, corr):
            axes_style(ax, ybins=3 if ax is main else 2)
            anchor_lines(ax, truth[index])
            ax.set_xlim(x[0], x[-1])
            ax.margins(y=.12)
        main.tick_params(labelbottom=False)
        corr.set_xlabel(parameter_label(parameters[index]), labelpad=2)
        main.set_ylabel(r"$\Delta\ell\;[\mathrm{nat}]$", labelpad=2)
        corr.set_ylabel(r"$\Delta r$", labelpad=2)
        main.set_title(rf"({chr(97+index)}) Injection $\theta_{{\star,{index+1}}}={number(truth[index])}$",
                       loc="left", pad=4, fontsize=9.5)
        failed = np.sum(~np.isfinite(grid["likelihood"]), axis=1)
        if failed.any():
            main.text(.98, .95, "Masked A/B0/B1: " + "/".join(map(str, failed)),
                      transform=main.transAxes, ha="right", va="top", fontsize=7,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})
        extrema.append(dict(parameter=parameters[index]["name"], maxima=maximum))
    fig.text(.5, .014,
             r"Lower panels: $\Delta r_s=\Delta\ell_{B,s}-\Delta\ell_A$ "
             r"(seed 0: solid; seed 1: dashed). Values are conditional likelihood differences in nats.",
             ha="center", fontsize=9)
    return save(fig, output, f"{FIGURE_PREFIX}_{law}_1d_{view}", dpi), extrema


def surface(ax, x, y, z, norm, cmap, truth, labels, *, small=False):
    colour_map = mpl.colormaps[cmap].copy()
    colour_map.set_bad("#DDDDDD")
    mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(z), shading="nearest", norm=norm, cmap=colour_map,
                         rasterized=True)
    ax.plot(*truth, marker="+", color="black", ms=9 if not small else 7,
            markeredgewidth=1.2, linestyle="none", zorder=6)
    # A white halo keeps the injection visible on both ends of the colour scale.
    ax.plot(*truth, marker="+", color="white", ms=10 if not small else 8,
            markeredgewidth=3, linestyle="none", zorder=5)
    maximum = maximum_2d(ax, x, y, z)
    axes_style(ax, xbins=4, ybins=3)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]),
           xlabel=labels[0], ylabel=labels[1])
    ax.xaxis.label.set_size(9 if not small else 8)
    ax.yaxis.label.set_size(9 if not small else 8)
    if small:
        ax.tick_params(labelsize=7)
    failed = int(np.sum(~np.isfinite(z)))
    if failed:
        ax.text(.97, .97, f"Masked: {failed}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    return mesh, maximum


def plot_2d(output, law, view, grids, parameters, truth, dpi, color_scale="linear"):
    """Four parameter-pair rows, with the two correction seeds kept explicit."""
    require(len(grids) == 4, "Expected the four registered parameter pairs")
    fig = plt.figure(figsize=(17.2, 13.8))
    layout = fig.add_gridspec(4, 4, width_ratios=(1, 1, 1, 1.18),
                             left=.055, right=.96, bottom=.055, top=.915,
                             hspace=.48, wspace=.42)
    figure_heading(fig, law, view + "; " + color_scale + " colour scale", "2D")
    fig.text(.5, .94,
             r"$+$: injection; downward triangle: saved-grid maximum. "
             r"Likelihood colour limits are shared across A and both B seeds in each row.",
             ha="center", fontsize=9)
    extrema = []
    for row_index, grid in enumerate(grids):
        first, second = grid["axes"]
        labels = [parameter_label(parameters[i]) for i in (first, second)]
        injected = (truth[first], truth[second])
        x, y = grid["x"], grid["y"]
        values = grid["likelihood"]
        valid = values[np.isfinite(values)]
        low, high = (float(valid.min()), float(valid.max())) if valid.size else (-1., 1.)
        if low == high:
            low, high = low-1, high+1
        likelihood_norm = (SymLogNorm(linthresh=2., linscale=1., vmin=low, vmax=high, base=10)
                           if color_scale == "symlog" else Normalize(vmin=low, vmax=high))
        axes, maximum = [], {}
        for method_index, method in enumerate(METHODS):
            ax = fig.add_subplot(layout[row_index, method_index])
            mesh, maximum[method] = surface(ax, x, y, values[method_index],
                                            likelihood_norm, "viridis", injected, labels)
            ax.set_title(method, fontsize=10)
            axes.append(ax)
        cbar = fig.colorbar(mesh, ax=axes, fraction=.017, pad=.015, aspect=24)
        cbar.set_label(r"$\Delta\ell\;[\mathrm{nat}]$", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        subgrid = layout[row_index, 3].subgridspec(2, 1, hspace=.46)
        corrections = grid["correction"]
        valid_corrections = corrections[np.isfinite(corrections)]
        limit = max(float(np.max(np.abs(valid_corrections))), 1e-10) if valid_corrections.size else 1.
        correction_norm = (SymLogNorm(linthresh=2., linscale=1., vmin=-limit, vmax=limit, base=10)
                           if color_scale == "symlog" else TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
        correction_axes = []
        correction_maxima = {}
        for seed in range(2):
            ax = fig.add_subplot(subgrid[seed])
            correction_mesh, correction_maxima[str(seed)] = surface(
                ax, x, y, corrections[seed], correction_norm, "RdBu_r",
                injected, labels, small=True)
            ax.set_title(rf"$\Delta r_{{{seed}}}$", fontsize=10)
            if seed == 0:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            correction_axes.append(ax)
        cbar = fig.colorbar(correction_mesh, ax=correction_axes,
                            fraction=.04, pad=.025, aspect=24)
        cbar.set_label(r"$\Delta r\;[\mathrm{nat}]$", fontsize=9)
        cbar.ax.tick_params(labelsize=7)
        extrema.append(dict(parameters=[parameters[i]["name"] for i in (first, second)],
                            likelihood_maxima=maximum, correction_maxima=correction_maxima,
                            colour_scale=color_scale,
                            symlog_linear_threshold_nat=2. if color_scale == "symlog" else None,
                            likelihood_colour_limits_nat=[low, high],
                            correction_colour_limits_nat=[-limit, limit]))
    fig.text(.5, .015,
             r"Correction panels: $\Delta r_s=[\ell_{B,s}-\ell_A](\theta)"
             r"-[\ell_{B,s}-\ell_A](\theta_\star)$. No posterior marginalisation or profiling.",
             ha="center", fontsize=9)
    if color_scale == "symlog":
        fig.text(.5, .001,
                 r"Colour mapping only: symmetric-log with base 10, linear for $|\Delta\ell|,|\Delta r|\leq2$ nat; "
                 r"all colourbar labels retain original nats. No clipping or extra likelihood evaluation.",
                 ha="center", fontsize=9)
    suffix = "_symlog" if color_scale == "symlog" else ""
    return save(fig, output, f"{FIGURE_PREFIX}_{law}_2d_{view}{suffix}", dpi), extrema



def merge_comparison(output, artifacts):
    """Import each original PDF page at its native size, retaining vector content."""
    order = [f"{FIGURE_PREFIX}_{cell}_{kind}.pdf" for kind in
             ("1d_local", "1d_wide", "2d_wide_symlog", "2d_wide") for cell in ("G", "P")]
    require(all(name in artifacts for name in order), "The comparison PDF requires all eight current figures")
    require(shutil.which("pdftex") is not None, "pdftex is required to merge the vector comparison pages")
    lines = [r"\pdfoutput=1", r"\pdfminorversion=5", r"\pdfcompresslevel=9",
             r"\pdfobjcompresslevel=0", r"\pdfinfoomitdate=1", r"\pdftrailerid{}",
             r"\pdfhorigin=0pt", r"\pdfvorigin=0pt", r"\pdfinclusioncopyfonts=1",
             r"\pdfinfo{/Title (P66 same-observation conditional likelihood comparison)}"]
    for index, name in enumerate(order, 1):
        lines.extend([f"% Page {index}: {name}; SHA-256 {artifacts[name]}",
                      r"\pdfximage page 1 mediabox {" + name + "}",
                      r"\setbox0=\hbox{\pdfrefximage\pdflastximage}",
                      r"\pdfpagewidth=\wd0", r"\pdfpageheight=\ht0",
                      r"\advance\pdfpageheight by \dp0", r"\shipout\box0"])
    lines.append(r"\end")
    tex = output / "comparison.tex"
    tex.write_text("\n".join(lines) + "\n")
    command = ["pdftex", "-interaction=nonstopmode", "-halt-on-error", "comparison.tex"]
    result = subprocess.run(command, cwd=output, text=True, capture_output=True)
    require(result.returncode == 0, "Vector PDF merge failed:\n" + result.stdout[-5000:] + result.stderr[-2000:])
    target = output / "comparison.pdf"
    page_count = len(re.findall(rb"/Type\s*/Page\b", target.read_bytes()))
    require(page_count == len(order), f"Merged page count {page_count} != {len(order)}")
    def boxes(path):
        return [list(map(float, match.split())) for match in
                re.findall(rb"/MediaBox\s*\[([^\]]+)\]", path.read_bytes())]
    merged_boxes = boxes(target)
    require(len(merged_boxes) == len(order), "Could not verify native page sizes")
    pages = []
    for index, (name, box) in enumerate(zip(order, merged_boxes), 1):
        original, = boxes(output / name)
        require(np.allclose(box, original, rtol=0, atol=.02),
                f"Page {index} size changed during PDF import: {original} -> {box}")
        pages.append(dict(page=index, source=name, source_sha256=artifacts[name],
                          original_media_box_pt=original, merged_media_box_pt=box))
    return dict(path=target.name, sha256=digest(target), pages=pages, page_count=page_count,
                source_tex=tex.name, source_tex_sha256=digest(tex), command=command,
                method="pdfTeX native-size PDF page import; vector content and fonts preserved")

def finite(value, name):
    result = float(value)
    require(np.isfinite(result), f"Nonfinite {name}")
    return result


def read_inputs(repo, folder, stage, cells):
    registry_path = folder / "registry.json"
    registry = json.loads(registry_path.read_text())
    require(registry["schema"] == "tdcii-truth-grid-v1", "Unexpected registry schema")
    for name, expected in registry["files"].items():
        require(digest(repo / name) == expected, f"Frozen input changed: {name}")
    metadata_path = repo / "configs/research/shared/parameters.json"
    metadata = json.loads(metadata_path.read_text())["parameters"]
    by_name = {p["name"]: p for p in metadata}
    parameters = [by_name[name] for name in registry["parameter_order"]]
    require(len(parameters) == 10, "Ten parameters are required")
    truth = np.asarray(registry["truth"], dtype=float)
    require(truth.shape == (10,) and np.isfinite(truth).all(), "Invalid injection")
    anchor_id = registry["anchor_id"]
    np.testing.assert_array_equal(registry["points"][anchor_id]["theta"], truth)
    registry_hash = digest(registry_path)
    records = {"registry.json": registry_hash,
               "parameter_metadata": {"path": str(metadata_path), "sha256": digest(metadata_path)},
               "rows": {}, "masked_evaluations": []}
    wanted = set(registry["one_d_ids"] if stage == "1d" else registry["points"])
    require(anchor_id in wanted, "Missing truth anchor in selected stage")
    rows = {}
    for cell in cells:
        rows[cell] = {}
        a_binding = registry["bindings"][f"{cell}-A-matched"]["contract"]
        for seed in (0, 1):
            path = folder / "rows" / f"{cell}-seed{seed}.jsonl"
            key = f"{cell}-B-linear" + ("-seed2" if seed else "")
            binding = registry["bindings"][key]
            for identity in ("fft_values_sha256", "prior", "reference_context", "generation_sha256"):
                require(binding["contract"][identity] == a_binding[identity],
                        f"A and B do not share the registered {identity}: {cell}/seed {seed}")
            expected_weight = binding["contract"]["weights"]["sha256"]
            selected, seen = {}, set()
            snapshot = path.read_bytes()
            for line_number, line in enumerate(snapshot.decode().splitlines(), 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Incomplete/invalid JSON row {path}:{line_number}") from error
                pid = row["point_id"]
                require(pid not in seen, f"Duplicate point {path}:{pid}")
                seen.add(pid)
                require(pid in registry["points"], f"Unregistered point {pid}")
                require(row["registry_sha256"] == registry_hash,
                        f"Registry fingerprint mismatch: {path}:{pid}")
                require(row["cell"] == cell and row["weight_index"] == seed,
                        f"Observation/weight identity mismatch: {path}:{pid}")
                require(row["weight_sha256"] == expected_weight,
                        f"Weight fingerprint mismatch: {path}:{pid}")
                np.testing.assert_array_equal(row["theta"], registry["points"][pid]["theta"])
                if pid not in wanted:
                    continue
                strict = row["evaluations"].get("strict", {})
                failures = {}
                try:
                    if "gaussian_failure" in row:
                        raise ValueError(row["gaussian_failure"])
                    a = finite(row["log_a"], f"A {cell}/{seed}/{pid}")
                except (KeyError, ValueError, TypeError) as error:
                    a = np.nan
                    failures["A-matched"] = str(error)
                try:
                    if not strict or "failure" in strict:
                        raise ValueError(strict.get("failure", "Missing strict evaluation"))
                    strict_a = finite(strict["log_a"], f"B Gaussian {cell}/{seed}/{pid}")
                    b = finite(strict["log_b"], f"B {cell}/{seed}/{pid}")
                    r = finite(strict["log_r"], f"correction {cell}/{seed}/{pid}")
                except (KeyError, ValueError, TypeError) as error:
                    strict_a = b = r = np.nan
                    failures["B-linear"] = str(error)
                if np.isfinite(a) and np.isfinite(b):
                    require(np.isclose(a, strict_a, rtol=0, atol=1e-6),
                            f"A and B Gaussian reference disagree: {path}:{pid}")
                    require(np.isclose(b-a, r, rtol=0, atol=1e-6),
                            f"B=A+correction identity failed: {path}:{pid}")
                if failures:
                    records["masked_evaluations"].append(dict(
                        cell=cell, weight_index=seed, point_id=pid, failures=failures))
                require(pid != anchor_id or not failures,
                        f"Truth anchor failed for {cell}/seed {seed}; differences are undefined")
                selected[pid] = (a, b, r)
            missing = wanted - selected.keys()
            require(not missing,
                    f"Incomplete {cell}/seed {seed}: {len(missing)} missing points; "
                    f"first: {sorted(missing)[:5]}")
            rows[cell][seed] = selected
            records["rows"][path.name] = sha256(snapshot).hexdigest()
        for pid in wanted:
            a0, a1 = rows[cell][0][pid][0], rows[cell][1][pid][0]
            if np.isfinite(a0) and np.isfinite(a1):
                require(np.isclose(a0, a1, rtol=0, atol=1e-9),
                        f"A target changes with B seed: {cell}/{pid}")
    return registry, parameters, truth, rows, records


def coordinates(registry, grid, *, dimensions):
    axes = [grid["axis"]] if dimensions == 1 else grid["axes"]
    vectors = [np.asarray(grid[key], dtype=float)
               for key in (("x",) if dimensions == 1 else ("x", "y"))]
    ids = np.asarray(grid["ids"], dtype=str)
    shape = (len(vectors[0]),) if dimensions == 1 else (len(vectors[1]), len(vectors[0]))
    require(ids.shape == shape, "Grid dimensions disagree with registered point IDs")
    truth = np.asarray(registry["truth"])
    for axis, values in zip(axes, vectors):
        require(np.isfinite(values).all() and np.all(np.diff(values) > 0),
                "Grid coordinates must be finite and strictly increasing")
        require(np.any(values == truth[axis]), "Registered grid excludes injection")
    for index in np.ndindex(ids.shape):
        expected = truth.copy()
        if dimensions == 1:
            expected[axes[0]] = vectors[0][index[0]]
        else:
            expected[axes[0]] = vectors[0][index[1]]
            expected[axes[1]] = vectors[1][index[0]]
        np.testing.assert_array_equal(registry["points"][ids[index]]["theta"], expected,
                                      err_msg="Slice is not conditional at injected nuisance coordinates")
    return axes, vectors, ids


def make_grid(registry, grid, rows, *, dimensions):
    axes, vectors, ids = coordinates(registry, grid, dimensions=dimensions)
    anchor = registry["anchor_id"]
    flat = ids.ravel()
    a = np.array([rows[0][pid][0] for pid in flat]) - rows[0][anchor][0]
    b = np.array([[rows[seed][pid][1] for pid in flat] for seed in (0, 1)])
    b -= np.array([rows[seed][anchor][1] for seed in (0, 1)])[:, None]
    likelihood = np.concatenate([a[None, :], b]).reshape((3,) + ids.shape)
    correction = (b - a[None, :]).reshape((2,) + ids.shape)
    result = dict(x=vectors[0], axes=axes, likelihood=likelihood, correction=correction)
    if dimensions == 2:
        result["y"] = vectors[1]
    at_truth = np.flatnonzero(flat == anchor)
    require(len(at_truth) == 1, "Expected exactly one truth anchor per grid")
    np.testing.assert_array_equal(likelihood.reshape(3, -1)[:, at_truth[0]], np.zeros(3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3],
                        help="Repository root (automatic when installed in scripts/research/route-b)")
    parser.add_argument("--input", "--results", dest="input", type=Path,
                        help="Folder containing registry.json and rows/*.jsonl")
    parser.add_argument("--output", type=Path, help="New figure directory; defaults to INPUT/figures")
    parser.add_argument("--stage", choices=("1d", "all"), default="all")
    parser.add_argument("--only-1d", action="store_true", help="Alias for --stage 1d")
    parser.add_argument("--cells", nargs="+", choices=("G", "P"), default=["G", "P"])
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--no-merged", action="store_true", help="Skip the eight-page vector comparison PDF")
    parser.add_argument("--2d-color-scale", choices=("linear", "symlog", "both"), default="both",
                        dest="color_scale", help="2D colour display only; symlog is linear within +/-2 nat")
    args = parser.parse_args()
    if args.only_1d:
        args.stage = "1d"
    repo = args.repo.resolve()
    folder = (args.input or repo / "results/research/route-b/p66-tdcii-truth-grid").resolve()
    output = (args.output or folder / "figures").resolve()
    require(args.dpi >= 100, "Use at least 100 dpi for figure readability")
    registry, parameters, truth, rows, inputs = read_inputs(repo, folder, args.stage, args.cells)
    style()
    output.mkdir(parents=True, exist_ok=True)
    artifacts, extrema = {}, {}
    for cell in args.cells:
        for view in ("local", "wide"):
            selected = sorted((grid for grid in registry["axes"] if grid["view"] == view),
                              key=lambda grid: grid["axis"])
            require([grid["axis"] for grid in selected] == list(range(10)),
                    f"Missing or duplicate 1D axes for {view}")
            grids = [make_grid(registry, grid, rows[cell], dimensions=1) for grid in selected]
            files, maxima = plot_1d(output, cell, view, grids, parameters, truth, args.dpi)
            artifacts.update(files)
            extrema[f"{cell}/1d/{view}"] = maxima
        if args.stage == "all":
            for view in sorted({grid["view"] for grid in registry["surfaces"]}):
                selected = [grid for grid in registry["surfaces"] if grid["view"] == view]
                grids = [make_grid(registry, grid, rows[cell], dimensions=2) for grid in selected]
                scales = ("linear", "symlog") if args.color_scale == "both" else (args.color_scale,)
                for scale in scales:
                    files, maxima = plot_2d(output, cell, view, grids, parameters, truth, args.dpi, scale)
                    artifacts.update(files)
                    extrema[f"{cell}/2d/{view}/{scale}"] = maxima
    merged = (merge_comparison(output, artifacts) if args.stage == "all" and not args.no_merged
              and set(args.cells) == {"G", "P"} and args.color_scale == "both" else None)
    manifest = dict(
        schema="tdcii-truth-grid-figures-v1", registry_sha256=inputs["registry.json"],
        inputs=inputs, script_sha256=digest(__file__), stage=args.stage, cells=args.cells,
        solver="strict", truth=truth.tolist(), anchor_id=registry["anchor_id"],
        two_dimensional_color_scale=args.color_scale,
        symlog_settings={"linear_threshold_nat": 2., "linear_scale": 1., "base": 10,
                         "applies_to": ["likelihood", "correction"],
                         "values": "Original truth-anchored differences in nats; no clipping"},
        parameter_order=registry["parameter_order"],
        normalization="Each method's log likelihood minus its own value at the injected truth; "
                      "correction is the resulting B difference minus A difference.",
        conditioning="All unscanned parameters fixed at injection; no marginalization or profiling.",
        marker="Maximum on the saved grid, not an optimized or interpolated maximum.",
        style={"text.usetex": bool(mpl.rcParams["text.usetex"]),
               "font.family": list(mpl.rcParams["font.family"]),
               "font.serif": list(mpl.rcParams["font.serif"]), "png_dpi": args.dpi},
        failure_policy="Missing IDs abort; failed values are masked and listed in inputs.masked_evaluations; "
                       "failed truth anchors abort because normalization is undefined.",
        masked_evaluation_count=len(inputs["masked_evaluations"]),
        versions={"matplotlib": mpl.__version__, "numpy": np.__version__},
        artifacts=artifacts, extrema=extrema, merged_pdf=merged)
    manifest_path = output / ("plots-manifest-1d.json" if args.stage == "1d" else "plots-manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    if args.stage == "all" and (output / "plots-manifest-1d.json").exists():
        (output / "plots-manifest-1d.json").unlink()
    print(json.dumps({"output": str(output), "figures": len(artifacts)//2,
                      "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
