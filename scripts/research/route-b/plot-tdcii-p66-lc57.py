#!/usr/bin/env python3
"""Summarize the preregistered 20,000-update screen."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np


def plot(archive):
    decision = json.loads((archive/"decision/decision.json").read_text())
    names = [row["arm"] for row in decision["arms"]]
    rows = [r["screen"] for r in decision["arms"] if r["screen"]["status"]=="complete"]
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","font.size":10})
    fig,axes = plt.subplots(1,3,figsize=(13.5,5.7),sharey=True,
                            gridspec_kw={"width_ratios":[1.15,1.05,1]},layout="constrained")
    fig.suptitle("LC5.7   Equal-budget likelihood ablation",fontsize=18,fontweight="bold")
    fig.supxlabel("20,000 updates per fit · two seeds · projected TDC II and known-answer mixture",fontsize=10)
    ys = [names.index(r["arm"]) for r in rows]
    models = len(names)
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="x",alpha=.2)
        a.set_ylim(models-.5,-.5)
    axes[0].set_yticks(range(models),names)
    titles = ("Physical P · ACC–AST","Physical G/P · log score","Known mixture · likelihood ratios")
    for a,title in zip(axes,titles,strict=True):
        a.set_title(title,pad=13)
    risk = np.array([[r["P_ACC_AST"]["mean"],r["P_ACC_AST"]["upper95"]] for r in rows])
    axes[0].axvline(.25,color="#37485a",ls=":",label="0.25 noninferiority margin")
    for y,(mean,upper) in zip(ys,risk,strict=True):
        axes[0].plot([mean,upper],[y,y],color="#2c6895",lw=1.3)
        axes[0].scatter(mean,y,color="#2c6895",s=25,zorder=3)
        axes[0].plot(upper,y,marker="|",color="#2c6895")
    axes[0].set_xscale("symlog",linthresh=.25)
    axes[0].set_xlabel(r"Excess squared-score risk $\left[(\mathrm{nat}/u)^2\right]$")
    axes[0].legend(loc="lower right",fontsize=8,frameon=False)
    for label,marker,offset,color in (("P_NLL","o",-.13,"#2c6895"),("G_NLL","s",.13,"#ba563a")):
        y = np.array(ys)+offset
        means = [r[label]["mean"] for r in rows]
        limit = [r[label]["upper95"] for r in rows]
        axes[1].hlines(y,means,limit,color=color)
        axes[1].scatter(means,y,c=color,marker=marker,s=19,label=label[0],zorder=3)
        axes[1].scatter(limit,y,c=color,marker="|",s=30)
    axes[1].axvline(.01,color="#37485a",ls=":")
    axes[1].set_xscale("symlog",linthresh=.009)
    axes[1].set_xlabel("Excess NLL (nat per coordinate)")
    axes[1].legend(loc="lower right",fontsize=8,frameon=False)
    axes[2].axvline(rows[0]["mixture"][0]["threshold_nat"],color="#37485a",ls=":")
    for k,color in enumerate(("#2c6895","#ba563a")):
        values = [r["mixture"][k]["rmse_nat"] for r in rows]
        axes[2].scatter(values,np.array(ys)+(.22*k-.11),s=21,c=color,marker="os"[k],label=f"Seed {k+1}")
    axes[2].set_xscale("log")
    for a,ticks in zip(axes,([.25,1,10],[0,.01,.1],[.04,.06,.1,.2,.4]),strict=True):
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        a.xaxis.set_minor_formatter(NullFormatter())
    axes[2].set_xlabel("Paired log-likelihood RMSE (nat)")
    axes[2].legend(loc="lower right",fontsize=8,frameon=False)
    fig.savefig(archive/"ablation-screen.png",dpi=180,facecolor="white")
    plt.close(fig)

    with (archive/"ablation-screen.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","acc_ast_excess_risk_mean","acc_ast_adjusted_upper","P_nll_mean_nat_pc",
                         "P_nll_adjusted_upper","G_nll_mean_nat_pc","G_nll_adjusted_upper",
                         "mixture_rmse_seed1_nat","mixture_rmse_seed2_nat","eligible"])
        for row in decision["arms"]:
            r = row["screen"]
            if r["status"]=="complete":
                writer.writerow([row["arm"],*[r[key][stat] for key in ("P_ACC_AST","P_NLL","G_NLL")
                                               for stat in ("mean","upper95")],
                                 *[x["rmse_nat"] for x in r["mixture"]],row["eligible"]])
            else:
                writer.writerow([row["arm"],*[""]*8,False])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    plot(p.parse_args().archive)
