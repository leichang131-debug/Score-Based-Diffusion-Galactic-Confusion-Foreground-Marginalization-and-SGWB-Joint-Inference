#!/usr/bin/env python3
"""Plot the physical ACC–AST risk gate and expected G score by stress probe."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    data = json.loads((folder/"screen-decision.json").read_text())
    models = list(data["arms"])
    colors = ("#718299","#bd583c","#205d95")
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","font.size":11})
    fig,axes = plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    fig.suptitle("LC5.7 conditional response repair",fontweight="bold",fontsize=17)
    left,right = axes
    left.axvline(.25,linestyle=":",color="#344553",label="Noninferiority margin")
    left.axvline(0,color="#cccccc",zorder=0)
    right.axhspan(-.5,.5,color="#dce9f4",alpha=.7,label="v1.8 LC3 scale")
    right.axhline(0,color="#788598",linewidth=.8)
    for i,(name,color) in enumerate(zip(models,colors,strict=True)):
        row = data["arms"][name]["summary"]
        stats = row["risk"]
        left.hlines(i,stats["lower95"],stats["upper95"],color=color,lw=3)
        left.hlines(i,stats["upper95"],stats["adjusted_upper"],color=color,lw=1)
        left.plot(stats["adjusted_upper"],i,marker="|",color=color,ms=11)
        left.scatter(stats["mean"],i,color=color,s=38,zorder=3)
        y = np.asarray(row["G_exact_stress"])
        xs = [np.arange(4)+5*j for j in range(3)]
        for j,x in enumerate(xs):
            a = slice(j*4,j*4+4)
            right.plot(x,y[:,a].mean(axis=0),"o-",color=color,label=name if j==0 else None,ms=4)
            right.fill_between(x,y[:,a].min(axis=0),y[:,a].max(axis=0),color=color,alpha=.13)
    left.set_yticks(range(len(models)),models)
    left.invert_yaxis()
    left.set_title("Physical P · 256 new broad parameter centers")
    left.set_xlabel(r"Excess ACC–AST squared score risk $(\mathrm{nat}/u)^2$")
    left.legend(loc="lower right",frameon=False,fontsize=9)
    left.text(.98,.68,"Thick line: pointwise 95% interval\nEnd cap: adjusted upper bound",
              transform=left.transAxes,ha="right",va="top",fontsize=9)
    right.set_title("Exact G · new centers near historical center 61")
    right.set_xticks([1.5,6.5,11.5],["Joint offsets","ACC-only offsets","AST-only offsets"])
    right.set_ylabel(r"Expected ACC–AST score $(\mathrm{nat}/u)$")
    right.legend(loc="lower right",frameon=False,fontsize=9)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"repair-screen.png",dpi=190,facecolor="white")


if __name__=="__main__":
    main()
