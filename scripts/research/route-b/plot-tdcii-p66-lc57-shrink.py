#!/usr/bin/env python3
"""Plot the registered normalized shrinkage screen."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    out = parser.parse_args().folder
    doc = json.loads((out/"screen-decision.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","font.size":11})
    fig, (left,right) = plt.subplots(1,2,figsize=(11.8,4.6),layout="constrained")
    fig.suptitle("LC5.7   Normalized likelihood shrinkage",fontsize=18,fontweight="bold")
    models = ["Primary · λ = 0.50","Comparison · λ = 0.75","Unshrunk · λ = 1"]
    results = doc["result"]
    risk = [r["metrics"]["risk"] for r in results.values()]+[doc["unshrunk_comparison"]["risk"]]
    colors = ["#205d95","#b85939","#7c8892"]
    for i,(r,color) in enumerate(zip(risk,colors,strict=True)):
        left.hlines(i,r["lower95"],r["upper95"],lw=3,color=color)
        left.hlines(i,r["upper95"],r["adjusted_upper"],lw=1,color=color)
        left.scatter(r["mean"],i,s=38,color=color,zorder=3)
        left.plot(r["adjusted_upper"],i,"|",ms=10,color=color)
    left.axvline(.25,color="#304051",linestyle=":",label="0.25 noninferiority margin")
    left.set_yticks(range(3),models)
    left.invert_yaxis()
    left.set_title("Fresh P · ACC–AST risk")
    left.set_xlabel(r"Excess squared score risk $[(\mathrm{nat}/u)^2]$")
    left.legend(loc="upper right",frameon=False,fontsize=9)
    right.axvline(doc["synthetic_pair_gate"],color="#304051",linestyle=":",label="Registered mixture limit")
    for i,(r,color) in enumerate(zip(results.values(),colors,strict=False)):
        errors = [s["rmse"] for s in r["mixture"].values()]
        right.scatter(errors,np.array([i-.08,i+.08]),s=35,color=color)
    right.set_yticks(range(2),models[:2])
    right.invert_yaxis()
    right.set_title("Fresh known mixture · two weight seeds")
    right.set_xlabel("Paired log-likelihood RMSE (nat)")
    right.legend(loc="lower right",frameon=False,fontsize=9)
    for a in (left,right):
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="x",alpha=.18)
    fig.savefig(out/"shrinkage-screen.png",dpi=190,facecolor="white")


if __name__=="__main__":
    main()
