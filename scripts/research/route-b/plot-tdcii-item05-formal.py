"""Plot frozen first-budget chains and their recorded P mixing diagnostics."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.style import core  # Load style for ArviZ 0.21.
import matplotlib.pyplot as plt
import numpy as np


CUTS = (-2.95, -2.8, -2.5)
PARAMETERS = (
    r"$N_{\rm acc}$", r"$\delta x$", r"$\log_{10}A_1$", r"$\alpha_1$",
    r"$\log_{10}A_2$", r"$\alpha_2$", r"$\log_{10}\Omega_{\rm AST}$",
    r"$\varepsilon$", r"$\log_{10}\Omega_0$", r"$\log_{10}(f_p/{\rm Hz})$",
)
COLORS = ("#446795", "#b55f3c", "#26877e", "#80457a")


def sample_view(path, discard):
    with np.load(path, allow_pickle=False) as data:
        theta, branch, accepted = (data[key] for key in ("theta", "branch", "accepted"))
    if (theta.ndim != 3 or theta.shape[0] != 4 or theta.shape[2] != 10
            or theta.shape[1] < discard + 12 or not np.isfinite(theta).all()
            or branch.shape != theta.shape[:2] or accepted.shape != branch.shape
            or accepted.dtype != bool):
        raise ValueError(f"Invalid checkpoint for plotting {path}")
    return theta[:, discard:], branch[:, discard:], accepted[:, discard:]


def peak_panel(ax, view, steps, law):
    for i, trace in enumerate(view[:, :, 9]):
        ax.plot(steps, trace, color=COLORS[i], lw=.37, alpha=.63, label=f"Chain {i+1}")
    for cut in CUTS:
        ax.axhline(cut, lw=.65, ls=":", color="#292929")
        ax.text(.99, cut, f"{cut:g}", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7, color="#292929")
    ax.set(title=f"{law} peak-frequency traces", ylabel=PARAMETERS[9])
    ax.legend(ncol=4, fontsize=7, loc="upper right", frameon=True, framealpha=.9)


def global_panel(ax, steps, branch, accepted, split):
    attempt = branch == 0
    move = attempt & accepted
    ax.step(steps, np.cumsum(attempt), where="post", lw=1.0, color="#8e8d86", label="Attempts")
    ax.step(steps, np.cumsum(move), where="post", lw=1.2, color="#245984", label="Acceptances")
    for left, right, pos in ((0, split, .04), (split, len(steps), .54)):
        den, num = attempt[left:right].sum(), move[left:right].sum()
        rate = f"{num / den:.1%}" if den else "undefined"
        half = "First half" if left == 0 else "Second half"
        ax.text(pos, .93, f"{half}: {num}/{den} ({rate})", transform=ax.transAxes, fontsize=8)
    ax.set(title="P chain 1 full-vector updates", ylabel="Cumulative count")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0., .84))


def ess_panel(ax, trace, split):
    import arviz as az

    values = np.arange(len(PARAMETERS))
    panels = (("All retained", trace, "o"), ("First half", trace[:split], "^"),
              ("Second half", trace[split:], "v"))
    for i, (label, draws, marker) in enumerate(panels):
        ess = [float(az.ess(parameter, method="tail")) for parameter in draws.T]
        ax.scatter(ess, values + .20*(i-1), c=COLORS[i], s=20, marker=marker, label=label)
    ax.set_yticks(values, PARAMETERS, fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="Effective samples")
    ax.set_title("P chain 4 parameter tail ESS", pad=19)
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01))
    ax.set_ylim(len(PARAMETERS)-.4, -.6)
    ax.grid(axis="x", lw=.4, alpha=.35)


def tail_panel(ax, steps, trace, index, name):
    lower, upper = np.quantile(trace, (.05, .95))
    outside = (trace <= lower) | (trace >= upper)
    ax.plot(steps, trace, lw=.45, color="#805366")
    ax.scatter(steps[outside], trace[outside], s=2, color="#2e526e", label="Empirical 5% / 95% tails")
    for quantile in (lower, upper):
        ax.axhline(quantile, lw=.55, ls=":", color="#2e526e")
    ax.set(title=f"P chain 4 {name}", xlabel="Retained step number", ylabel=PARAMETERS[index])
    ax.legend(fontsize=7, frameon=True, framealpha=.9, loc="upper right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default="checkpoint-12288.npz")
    parser.add_argument("--discard", type=int, default=256)
    args = parser.parse_args()
    if args.discard < 0:
        raise ValueError("Discard must be nonnegative")
    g, p = [sample_view(args.evidence/law/args.checkpoint, args.discard) for law in ("G", "P")]
    if g[0].shape != p[0].shape:
        raise ValueError("Expected matching G and P checkpoint budgets")

    n = p[0].shape[1]
    steps = np.arange(args.discard+1, args.discard+n+1)
    middle = n//2
    plt.rcParams.update({"font.family":"serif", "mathtext.fontset":"stix", "font.size":9})
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.4), layout="constrained")
    peak_panel(axes[0,0], g[0], steps, "G")
    peak_panel(axes[0,1], p[0], steps, "P")
    global_panel(axes[1,0], steps, p[1][0], p[2][0], middle)
    ess_panel(axes[1,1], p[0][3], middle)
    tail_panel(axes[2,0], steps, p[0][3,:,0], 0, "acceleration noise")
    tail_panel(axes[2,1], steps, p[0][3,:,6], 6, "astrophysical amplitude")
    for i, ax in enumerate(axes.flat):
        if i != 3:
            ax.axvline(steps[middle]-.5, color="#565656", lw=.7, ls="--")
            ax.set_xlim(steps[0], steps[-1])
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"v1.9.1 Item 05 diagnostic traces · {n+args.discard:,} steps per chain"
                 f" · discard {args.discard:,}", fontsize=11)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
