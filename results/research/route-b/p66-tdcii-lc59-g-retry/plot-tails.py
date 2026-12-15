#!/usr/bin/env python3
"""Plot the eight LC5.9 pilot peak-frequency traces and retained-segment crossings."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


LAWS = ("G", "P")
CUT_STYLES = ("--", ":", "-.")
CUT_COLORS = ("#9b2b31", "#58515a", "#815512")
TRACE_COLORS = {"G": "#234d8a", "P": "#176857"}
WARMUP = "#e9edf2"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_trace(path, plan, plan_hash, law):
    with np.load(path, allow_pickle=False) as data:
        draws = data["draws"]
        identity = json.loads(str(data["identity"]))
    steps = plan["short_chain"]["pilot_steps"]
    chains = plan["formal_gates"]["chains"]
    order = plan["prior"]["parameter_order"]
    index = order.index("log_fp")
    check(draws.shape == (chains, steps, len(order)) and np.isfinite(draws).all(),
          f"Expected the full finite pilot checkpoint for {law}")
    check(identity["law"] == law and identity["plan_sha256"] == plan_hash
          and identity["observation_hash"] == plan["laws"][law]["observation_hash"],
          f"Mismatched registered observation or plan for {law}")
    return draws[:, :, index], tuple(plan["prior"]["bounds_code"][index])


def crossing_counts(trace, cuts, discard):
    after = trace[:, discard:]
    return {str(cut): np.count_nonzero(np.diff(after < cut, axis=1), axis=1).tolist() for cut in cuts}


def make_figure(root, output):
    path = root / "plan.json"
    plan = json.loads(path.read_text())
    plan_hash = digest(path)
    settings = plan["short_chain"]
    cuts = settings["regions"]
    discard = settings["pilot_discard"]
    steps = settings["pilot_steps"]
    check(len(cuts) == 3 and plan["formal_gates"]["chains"] == 4 and 0 < discard < steps,
          "Expected three cuts, four chains and a retained segment")
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#738197",
        "axes.labelcolor": "#26364a",
        "xtick.color": "#26364a",
        "ytick.color": "#26364a",
        "text.color": "#1a2638",
        "axes.unicode_minus": False,
    })
    fig, axes = plt.subplots(4, 2, sharex=True, sharey=True, figsize=(11.2, 8.4))
    fig.subplots_adjust(left=.092, right=.972, bottom=.146, top=.877, hspace=.22, wspace=.11)
    fig.suptitle("LC5.9 · G retry and preserved P peak-frequency traces", y=.968, fontsize=17)
    fig.text(.5, .922, f"Seed {plan['training_seed']}  ·  {steps:,} transitions per chain  ·  first {discard} discarded",
             ha="center", color="#4a5666", fontsize=10)
    evidence = {}
    parent = Path("results/research/route-b/p66-tdcii-lc59")
    for column, law in enumerate(LAWS):
        if law == "P":
            parent_plan = parent / "plan.json"
            selected_plan = json.loads(parent_plan.read_text())
            selected_hash = digest(parent_plan)
            source = parent / law / "continuous" / "checkpoint.npz"
        else:
            selected_plan, selected_hash = plan, plan_hash
            source = root / law / "continuous" / "checkpoint.npz"
        trace, bounds = load_trace(source, selected_plan, selected_hash, law)
        counts = crossing_counts(trace, cuts, discard)
        evidence[law] = {"continuous_checkpoint_sha256": digest(source), "retained_crossings": counts}
        for row, ax in enumerate(axes[:, column]):
            if row == 0:
                ax.set_title("G · independent retry" if law == "G" else "P · preserved pilot", loc="left", pad=8, fontsize=12, color=TRACE_COLORS[law])
            ax.axvspan(.5, discard + .5, color=WARMUP, zorder=0)
            for cut, style, color in zip(cuts, CUT_STYLES, CUT_COLORS, strict=True):
                ax.axhline(cut, ls=style, lw=.8, color=color, alpha=.85, zorder=1)
            ax.step(np.arange(1, steps + 1), trace[row], where="post",
                    color=TRACE_COLORS[law], linewidth=.58, zorder=2)
            ax.axvline(discard + .5, color="#738197", lw=.7, zorder=3)
            ax.text(.02, .95, f"Chain {row + 1}", transform=ax.transAxes, va="top", fontsize=8.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2.2})
            label = f"{counts[str(cuts[0])][row]} / {counts[str(cuts[-1])][row]} crossings"
            ax.text(.985, .94, label, transform=ax.transAxes, va="top", ha="right", fontsize=8.25,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2.2})
            ax.set_ylim(bounds[0] - .045, bounds[1] + .035)
            ax.set_xlim(.5, steps + .5)
            ax.set_yticks([-3, -2, -1])
            ax.tick_params(length=3, pad=3)
            if row == len(axes) - 1:
                ax.set_xticks(sorted({1, discard, steps // 2, 3 * steps // 4, steps}))
    legend = [Patch(facecolor=WARMUP, edgecolor="none", label="Discarded warm-up")]
    legend += [Line2D([], [], color=color, ls=style, lw=1., label=f"{cut:.2f}")
               for cut, style, color in zip(cuts, CUT_STYLES, CUT_COLORS, strict=True)]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .041), ncol=4,
               frameon=False, handlelength=2.4, columnspacing=2.1)
    fig.text(.5, .022, "Panel counts show retained crossings at the low / high cut",
             ha="center", color="#4a5666", fontsize=9)
    fig.supxlabel("Transition", y=.085, fontsize=11)
    fig.supylabel(r"$\log_{10}(f_p/\mathrm{Hz})$", x=.022, fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white",
                metadata={"Title": "LC5.9 peak-frequency pilot traces", "Description": f"Frozen plan SHA-256 {plan_hash}"})
    plt.close(fig)
    report = {
        "plan_sha256": plan_hash,
        "image_sha256": digest(output),
        "training_seed": plan["training_seed"],
        "discarded_transitions": discard,
        "recorded_transitions_per_chain": steps,
        "peak_frequency_cuts": cuts,
        "crossing_rule": "A change in the below-cut indicator between consecutive retained draws",
        "laws": evidence,
    }
    output.with_suffix(".json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_figure(args.evidence, args.output)
