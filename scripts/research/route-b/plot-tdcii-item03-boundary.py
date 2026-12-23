"""Plot archived item 03 fixed-observation G likelihood contrasts at prior faces."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


FACES = (
    ("acc_prior_face", 3, 0, 0.0, 3, r"$N_{\rm acc}/(10^{-15}\,{\rm m\,s^{-2}\,Hz^{-1/2}})$"),
    ("ast_slope_prior_face", 10, 7, -1.0, 5, r"AST slope $\varepsilon$"),
)
STYLES = (
    dict(color="#0072B2", linestyle="-", marker="o", markersize=5.5,
         markerfacecolor="white", markeredgewidth=1.1, linewidth=1.4),
    dict(color="#D55E00", linestyle="--", marker="+", markersize=5.5,
         markeredgewidth=1.1, linewidth=1.2),
)
FIELDS = ("theta", "stratum_index", "stratum_names", "center_index", "seeds", "directions",
          "fd_center_index", "contrast_offsets", "contrast_valid", "G_loglike_contrasts")


def face_slices(payload, name, direction, parameter, face):
    rows = payload["fd_center_index"]
    strata = payload["stratum_names"][payload["stratum_index"][rows]]
    locations = np.flatnonzero(strata == name)
    tangent = payload["directions"][direction]
    if len(locations) != 3 or np.count_nonzero(tangent) != 1 or tangent[parameter] <= 0:
        raise ValueError(f"Missing fixed-observation centers or prior-normal direction for {name}")
    slices = []
    for index in locations:
        row = rows[index]
        theta = payload["theta"][row]
        offsets = payload["contrast_offsets"][index, :, direction]
        valid = payload["contrast_valid"][index, :, direction]
        if theta[parameter] != face or not valid.all() or not (offsets > 0).all():
            raise ValueError(f"Unexpected prior-face contrasts for archived row {row}")
        contrasts = payload["G_loglike_contrasts"][index, :, :, :, direction]
        if not np.isfinite(contrasts).all():
            raise ValueError(f"Non-finite archived contrasts at row {row}")
        coordinates = [face]
        means = [np.zeros(2)]
        unique_offsets = np.unique(offsets)
        if unique_offsets.size != 2:
            raise ValueError(f"Expected two unique inward offsets at row {row}")
        for offset in unique_offsets:
            records = contrasts[offsets == offset]
            if records.shape[0] != 2 or not np.array_equal(records[0], records[1]):
                raise ValueError(f"Repeated inward records differ at row {row}")
            centered_correction = records[0, :, 1:] - records[0, :, :1]
            coordinates.append(face + tangent[parameter] * offset)
            means.append(centered_correction.mean(axis=0))
        slices.append((int(payload["center_index"][row]), contrasts.shape[1],
                       np.asarray(coordinates), np.asarray(means)))
    return slices


def plot(payload, output):
    if len(payload["seeds"]) != len(STYLES):
        raise ValueError("The archive must contain exactly two frozen seeds")
    settings = {"font.family": "DejaVu Serif", "font.size": 8, "mathtext.fontset": "stix",
                "axes.spines.top": False, "axes.spines.right": False,
                "pdf.fonttype": 42, "axes.linewidth": 0.65}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex="row", sharey="row")
        fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.14,
                            hspace=0.76, wspace=0.17)
        handles = []
        repeat_counts = set()
        for row, spec in enumerate(FACES):
            name, direction, parameter, face, exponent, x_label = spec
            for column, (center, repeats, x, correction) in enumerate(
                    face_slices(payload, name, direction, parameter, face)):
                repeat_counts.add(repeats)
                ax = axes[row, column]
                ax.axhline(0, color="0.6", linewidth=0.65, zorder=1)
                ax.axvline(face, color="0.77", linewidth=0.6, zorder=1)
                ax.grid(axis="y", color="0.9", linewidth=0.55, zorder=0)
                for seed, style in enumerate(STYLES):
                    line, = ax.plot(x, correction[:, seed] * 10**exponent, **style)
                    if (row, column) == (0, 0):
                        handles.append(line)
                ax.set_title(f"Center {center:02d}", fontsize=8, pad=6)
                ax.set_xticks(x, [f"{value:g}" for value in x])
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.tick_params(axis="x", labelbottom=True)
                ax.tick_params(axis="both", length=3, width=0.6)
                ax.margins(x=0.08, y=0.17)
            axes[row, 0].set_ylabel(rf"Mean $\Delta\ell_B-\Delta\ell_D$ ($10^{{-{exponent}}}$ nat)")
            axes[row, 1].set_xlabel(x_label)
        fig.suptitle("Fixed-observation likelihood contrasts at two prior faces", y=0.977, fontsize=11)
        fig.legend(handles, [f"B seed {int(seed)}" for seed in payload["seeds"]],
                   loc="upper center", bbox_to_anchor=(0.55, 0.927), ncol=2,
                   frameon=False, handlelength=2.4)
        if len(repeat_counts) != 1:
            raise ValueError("Fixed-observation counts differ among panels")
        repeats = repeat_counts.pop()
        note = (f"Each panel averages {repeats} fixed G observations. "
                "Lines connect recorded inward nodes.")
        fig.text(0.55, 0.033, note, ha="center", fontsize=8)
        fig.savefig(output, metadata={"Title": "Item 03 prior-face likelihood contrasts",
                                      "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Verified item 03 physical.npz archive")
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path")
    arguments = parser.parse_args()
    with np.load(arguments.input, allow_pickle=False) as source:
        payload = {field: source[field] for field in FIELDS}
    plot(payload, arguments.output)


if __name__ == "__main__":
    main()
