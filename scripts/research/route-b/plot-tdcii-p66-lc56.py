#!/usr/bin/env python3
"""Draw fixed-budget LC5.6 learning curves from the verification archives."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SPLITS=("seen_test","direction_test","ten_test","G_control")
TITLES=("Seen parameters, fresh P","Unseen degeneracy neighborhoods, fresh P","Unseen ten-dimensional centers, fresh P","Unseen centers, fresh G control")
LABELS=(r"Galactic $\log_{10}A_2$–$\alpha_2$", r"ACC–AST", r"Sound-wave amplitude–peak")
COLORS=("#255c8c","#c85136")
ISCOPE={"expanded":"10D parameter coverage","directional":"Six-axis neighborhoods"}


def generate(folder,out):
    doc=json.loads((folder/"evaluation.json").read_text())
    rows=doc["rows"]
    sizes=[64,256,1024]
    seeds=sorted({r["seed"] for r in rows})
    with (out/"learning-curves.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["coverage","physical_train_rows","updates","seed","split","n","centers",
                         "NLL_delta_nat_per_coordinate","DSM_delta","direction","direction_RMSE_nat_per_u",
                         "G_RMSE_nat_per_u","risk_delta","center_bootstrap_low","center_bootstrap_high",
                         "paired_near_rmse_nat","paired_far_rmse_nat"])
        for r in rows:
            for split,d in r["splits"].items():
                for i,name in enumerate(("galactic_A2_alpha2","acc_ast","sound_wave")):
                    writer.writerow([r["scope"],r["rows"],r["updates"],r["seed"],split,d["rows"],d["centers"],
                         d["nll_pc"]-d["nll_G_pc"],d["dsm"]-d["dsm_G"],name,d["direction_rmse"][i],
                         d["direction_G_baseline"][i],d["direction_risk_delta"][i],
                         d["center_bootstrap_interval"][0][i],d["center_bootstrap_interval"][1][i],
                         *d["paired_delta_vs_G_rmse"][i]])
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold"})
    fig,ax=plt.subplots(3,4,figsize=(16.2,9.8),sharex=True,constrained_layout=True)
    fig.suptitle("LC5.6   Generalization of the joint-score pilot",fontsize=19,fontweight="bold")
    for j,(split,title) in enumerate(zip(SPLITS,TITLES,strict=True)):
        ax[0,j].set_title(title,fontsize=11)
        for i,name in enumerate(LABELS):
            a=ax[i,j]
            a.axhline(0,color="#586575",lw=.95,alpha=.65)
            a.grid(axis="y",alpha=.19)
            a.set_yscale("symlog", linthresh=0.02 if i == 2 else 1.0)
            if j==0:
                a.set_ylabel(name+"\nSquared-score risk Δ")
            for track in ISCOPE:
                for k,seed in enumerate(seeds):
                    series=sorted([r for r in rows if r["scope"]==track and r["seed"]==seed],
                                  key=lambda r:r["rows"])
                    y=np.array([r["splits"][split]["direction_risk_delta"][i] for r in series])
                    ci=np.array([r["splits"][split]["center_bootstrap_interval"] for r in series])
                    xpos=np.array([np.log2(r["rows"]) for r in series]) + (.045 if k else -.045)
                    a.errorbar(xpos,y,yerr=np.maximum(0,np.stack((y-ci[:,0,i],ci[:,1,i]-y))),
                               marker=("o" if track=="expanded" else "s"),markersize=5,
                               markerfacecolor=COLORS[k] if track=="expanded" else "white",
                               ls="-" if track=="expanded" else "--",color=COLORS[k],lw=1.1,alpha=.9,capsize=2.5)
            a.set_xticks(np.log2(sizes),sizes)
            if i==2:
                a.set_xlabel("Independent physical training realizations")
    handles=[Line2D([],[],color=COLORS[i],label=f"Seed {k}",marker="o") for i,k in enumerate(seeds)]
    handles.extend([Line2D([],[],color="#425063",marker="o",label=ISCOPE["expanded"]),
                    Line2D([],[],color="#425063",marker="s",markerfacecolor="white",ls="--",label=ISCOPE["directional"])])
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,
               title=r"Joint-score risk relative to the exact G density   $[(\mathrm{nat}/u)^2]$   |   95% center bootstrap")
    fig.savefig(out/"learning-score-risk.png",dpi=200,facecolor="white")
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11.1,7.8),sharex=True,constrained_layout=True)
    fig.suptitle("LC5.6   Density and denoising checks at fixed compute",fontsize=16,fontweight="bold")
    columns=(("direction_test","Unseen directional neighborhoods"),("ten_test","Unseen ten-dimensional centers"))
    for j,(split,title) in enumerate(columns):
        ax[0,j].set_title(title)
        for i,(metric,control,label) in enumerate((("nll_pc","nll_G_pc","NLL Δ  (nat/coordinate)"),
                                                   ("dsm","dsm_G","Denoising loss Δ"))):
            a=ax[i,j]
            a.axhline(0,color="#586575",lw=.95,alpha=.65)
            a.grid(axis="y",alpha=.19)
            a.set_yscale("symlog", linthresh=0.001)
            if j==0:
                a.set_ylabel(label)
            for track in ISCOPE:
                for k,seed in enumerate(seeds):
                    series=sorted([r for r in rows if r["scope"]==track and r["seed"]==seed],key=lambda r:r["rows"])
                    y=[r["splits"][split][metric]-r["splits"][split][control] for r in series]
                    a.plot([np.log2(r["rows"]) for r in series],y,marker="o" if track=="expanded" else "s",
                           markerfacecolor=COLORS[k] if track=="expanded" else "white",
                           color=COLORS[k],ls="-" if track=="expanded" else "--",lw=1.3)
            a.set_xticks(np.log2(sizes),sizes)
            if i:
                a.set_xlabel("Independent physical training realizations")
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,
               title="Relative to the exact G density   |   20,000 updates per fit")
    fig.savefig(out/"learning-density-dsm.png",dpi=200,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    generate(a.folder,a.out)
