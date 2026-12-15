#!/usr/bin/env python3
"""Render saved LC4 likelihood grids without reevaluating the likelihood."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


PREP = Path("results/research/route-b/p66-tdcii-lc58-prep")
PARAMETERS = Path("configs/research/shared/parameters.json")
CENTER_TITLES = ("Injection", "Galactic interior", "ACC–AST interior", "Sound-wave interior")
MODELS = ("A-matched", "A-correlated-dense", "B-261267571", "B-261267572")
COLORS = ("#626c7b", "#286b9b", "#a74322", "#197b6a")
STYLES = ("--", "-", "-", ":")
LABELS = ("A-matched", "A-correlated-dense", "B · 261267571", "B · 261267572")
LEVELS = np.array([-32., -16., -8., -4., -2., -.5, 0.])


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def parameter_labels():
    units = {
        "N_acc_amp": r"/(10^{-15}\,\mathrm{m\,s^{-2}\,Hz^{-1/2}})",
        "delta_x_amp": r"/(10^{-12}\,\mathrm{m\,Hz^{-1/2}})",
    }
    return {row["name"]: "$" + row["paper_symbol"] + units.get(row["name"], "") + "$"
            for row in read(PARAMETERS)["parameters"]}


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.formatter.use_mathtext": True,
        "axes.formatter.useoffset": False,
        "axes.linewidth": .65,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 10,
        "savefig.facecolor": "white",
    })


def format_axes(ax):
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(direction="in", length=3, width=.6, pad=3)


def save(fig, path):
    fig.savefig(path, dpi=132)
    plt.close(fig)
    return digest(path)


def figure_1d(path, title, cuts, delta, labels):
    fig, axes = plt.subplots(4, 5, figsize=(15.3, 10.2))
    fig.subplots_adjust(left=.078, right=.986, bottom=.055, top=.845, hspace=.73, wspace=.43)
    fig.suptitle(title + " · conditional one-dimensional likelihoods", y=.975, fontsize=17)
    fig.text(.5, .931, "Top two rows: local cuts    ·    Bottom two rows: full-prior cuts",
             ha="center", fontsize=11)
    handles = [Line2D([], [], color=color, linestyle=pattern, lw=1.8, label=label)
               for color, pattern, label in zip(COLORS, STYLES, LABELS, strict=True)]
    handles.append(Line2D([], [], color=".32", ls=":", lw=1, label="Fixed anchor"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .908), frameon=False,
               ncols=5, handlelength=2.8, columnspacing=1.7)
    fig.supylabel(r"$\ell_m(\theta)-\ell_m(\theta_{\mathrm{anchor}})$  [nat]", x=.019)

    for base, mode in ((0, "local"), (2, "wide")):
        selected = [cut for cut in cuts if cut["mode"] == mode]
        check(len(selected) == 10, f"Missing {mode} one-dimensional cuts")
        for j, cut in enumerate(selected):
            ax = axes[base + j // 5, j % 5]
            x = np.asarray(cut["coordinates"][0])
            ids = np.asarray(cut["ids"])
            check(x.shape == ids.shape and np.count_nonzero(ids == 0) == 1, "One-dimensional cut identity")
            ax.axhline(0, color=".83", lw=.65)
            ax.axvline(x[ids == 0].item(), color=".32", ls=":", lw=.8)
            for col, (color, ls) in enumerate(zip(COLORS, STYLES, strict=True)):
                values = delta[ids, col]
                peak = np.argmax(values)
                ax.plot(x, values, color=color, ls=ls, lw=1.45)
                ax.plot(x[peak], values[peak], marker="o", ms=2.8, color=color,
                        markeredgecolor="white", markeredgewidth=.35, clip_on=False)
            ax.set_xlim(x[0], x[-1])
            ax.set_xlabel(labels[cut["axes"][0]])
            format_axes(ax)
    return save(fig, path)


def figure_2d(path, title, cuts, delta, labels):
    check(len(cuts) == 4, "Missing joint parameter grids")
    fig, axes = plt.subplots(4, 4, figsize=(14.7, 12), sharex="row", sharey="row")
    fig.subplots_adjust(left=.106, right=.985, bottom=.145, top=.875, hspace=.47, wspace=.16)
    fig.suptitle(title + " · conditional joint likelihoods", y=.978, fontsize=17)
    fig.text(.5, .94, "Each panel is offset by its saved-grid maximum · dotted lines mark the fixed anchor",
             ha="center", fontsize=11)
    cmap = plt.get_cmap("cividis")
    contour = None
    for row, cut in enumerate(cuts):
        x, y = (np.asarray(value) for value in cut["coordinates"])
        ids = np.asarray(cut["ids"])
        check(ids.shape == (len(x), len(y)) and np.count_nonzero(ids == 0) == 1, "Joint grid identity")
        i0, j0 = np.argwhere(ids == 0)[0]
        for col, ax in enumerate(axes[row]):
            values = delta[ids, col]
            peak_relative = values - values.max()
            contour = ax.contourf(x, y, peak_relative.T, levels=LEVELS, cmap=cmap, extend="min")
            use = LEVELS[(LEVELS > peak_relative.min()) & (LEVELS < 0)]
            if len(use):
                ax.contour(x, y, peak_relative.T, levels=use, colors="white", linewidths=.45, alpha=.6)
            i, j = np.unravel_index(values.argmax(), values.shape)
            ax.axvline(x[i0], color="white", ls=":", lw=.85, alpha=.8)
            ax.axhline(y[j0], color="white", ls=":", lw=.85, alpha=.8)
            ax.plot(x[i], y[j], marker="v", color="#9e232e", markeredgecolor="white",
                    markeredgewidth=.7, ms=5.2, clip_on=False)
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(y[0], y[-1])
            format_axes(ax)
            if row == 0:
                ax.set_title(LABELS[col], fontsize=11, pad=9)
            ax.tick_params(labelbottom=True)
            ax.set_xlabel(labels[cut["axes"][0]])
            if col == 0:
                ax.set_ylabel(labels[cut["axes"][1]])
    strip = fig.add_axes([.275, .071, .45, .016])
    bar = fig.colorbar(contour, cax=strip, orientation="horizontal", ticks=LEVELS)
    bar.set_label(r"$\ell_m(\theta)-\max_{\mathrm{grid}} \ell_m$  [nat]", labelpad=5)
    return save(fig, path)


def plot(run_path, output):
    style()
    receipt_file = run_path / "lc4" / "receipt.json"
    payload = run_path / "lc4" / "lc4-grids.npz"
    receipt = read(receipt_file)
    check(receipt["result"]["passed"] and tuple(receipt["result"]["columns"]) == MODELS,
          "Expected a completed LC4 grid and its four registered model columns")
    payload_digest = digest(payload)
    check(receipt["artifacts"]["lc4-grids.npz"] == payload_digest, "Grid archive checksum")
    plan = read(PREP / "confirmation-probes.json")
    labels = parameter_labels()
    output.mkdir(parents=True, exist_ok=True)
    figures = {}
    with np.load(payload, allow_pickle=False) as data:
        for item in plan["observation_keys"]:
            center, law, replicate = (item[key] for key in ("center", "law", "replicate"))
            prefix = f"center-{center}/{law}"
            cuts = plan["layout"][f"center-{center}"]["geometry"]
            delta = data[f"{prefix}/delta"]
            check(delta.shape == (len(data[f"{prefix}/theta"]), len(MODELS)) and np.isfinite(delta).all(),
                  "Finite archived grid")
            title = f"{CENTER_TITLES[center]} · {law} · observation {replicate:03d}"
            name = f"center-{center}-{law}"
            one = output / f"{name}-1d.png"
            two = output / f"{name}-2d.png"
            figures[one.name] = figure_1d(one, title, cuts, delta, labels)
            joint = [cut for cut in cuts if cut["mode"] == "joint"]
            figures[two.name] = figure_2d(two, title, joint, delta, labels)
    report = {"figure_sha256": figures, "archive_sha256": payload_digest,
              "receipt_sha256": digest(receipt_file), "matplotlib_version": mpl.__version__,
              "one_dimensional_offset": "registered per-observation anchor",
              "two_dimensional_offset": "maximum on each saved model/plane grid, display only",
              "joint_levels_nat": LEVELS.tolist()}
    (output / "figures.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    plot(arguments.run_path, arguments.output_dir)
