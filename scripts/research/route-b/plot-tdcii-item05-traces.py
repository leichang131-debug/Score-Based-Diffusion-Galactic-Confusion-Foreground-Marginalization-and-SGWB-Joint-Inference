"""Render retained log peak-frequency traces and accepted P4 global moves."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.family":"serif","mathtext.fontset":"stix","font.size":9})
    fig, axes=plt.subplots(2,2,figsize=(11,5.8),sharex=True,layout="constrained")
    for law,ax in zip("GP",axes[0],strict=True):
        with np.load(args.evidence/law/"continuous.npz",allow_pickle=False) as a:
            fp=a["theta"][:,128:,9]
        for i,row in enumerate(fp):
            ax.plot(np.arange(129,1025),row,lw=.6,label=f"Chain {i+1}",alpha=.85)
        for cut in (-2.95,-2.8,-2.5):
            ax.axhline(cut,color=".25",lw=.45,ls=":")
        ax.set(title=f"{law} · four retained traces",ylabel=r"$\log_{10}(f_p/\mathrm{Hz})$")
        ax.legend(ncol=4,loc="upper right",frameon=False,fontsize=8)
    with np.load(args.evidence/"P"/"continuous.npz",allow_pickle=False) as a:
        trace=a["theta"][3,128:];accepted=(a["branch"][3,128:]==0)&a["accepted"][3,128:]
    x=np.arange(129,1025)
    ax=axes[1,0]
    ax.plot(x,trace[:,9],color="#ba5d31",lw=.8)
    ax.scatter(x[accepted],trace[accepted,9],s=6,color="#245984",label="Accepted full-vector update")
    for cut in (-2.95,-2.8,-2.5):
        ax.axhline(cut,color=".25",lw=.45,ls=":")
    ax.set(title="P chain 4 · peak-frequency updates",xlabel="Step",ylabel=r"$\log_{10}(f_p/\mathrm{Hz})$")
    ax.legend(loc="upper right",frameon=False,fontsize=8)
    ax=axes[1,1]
    ax.plot(x,trace[:,7],color="#ba5d31",lw=.8)
    ax.scatter(x[accepted],trace[accepted,7],s=6,color="#245984")
    ax.axhline(-.98,color=".35",ls=":",lw=.6)
    ax.set(title="P chain 4 · astrophysical spectral slope",xlabel="Step",ylabel=r"$\varepsilon$")
    for ax in axes.flat:
        ax.axvline(576.5,color=".3",lw=.65,ls="--")
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(args.out,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
