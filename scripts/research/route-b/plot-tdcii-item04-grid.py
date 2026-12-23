"""Render B2 numerical evidence and complete conditional LC4 cut pages."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


SYMBOLS = {
    "N_acc_amp": r"$N_{\rm acc}$ [$10^{-15}\,{\rm m\,s^{-2}\,Hz^{-1/2}}$]",
    "delta_x_amp": r"$\delta x$ [$10^{-12}\,{\rm m\,Hz^{-1/2}}$]",
    "log_A1": r"$\log_{10} A_1$",
    "alpha1": r"$\alpha_1$",
    "log_A2": r"$\log_{10} A_2$",
    "alpha2": r"$\alpha_2$",
    "log_Omega_ast": r"$\log_{10}\Omega_{\rm AST}$",
    "alpha_ast": r"$\varepsilon$",
    "log_Omega_0": r"$\log_{10}\Omega_0$",
    "log_fp": r"$\log_{10}(f_p/{\rm Hz})$",
}


def b2(numerical, output):
    rows = numerical["rows"]
    metrics = [
        ("pair_error_range_nat", "Analytic vs strict parameter-pair range", "#2c6894", .1),
        ("strict_refinement_max_nat", "Strict vs tightened solver", "#dc6030", .01),
        ("exact_terminal_sensitivity_max_nat", "Exact terminal-time sensitivity", "#5e5690", .01),
        ("gaussian_terminal_offset_max_nat", "Gaussian terminal offset", "#32997c", .01),
    ]
    axis_locations = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    for j, (key, name, color, _) in enumerate(metrics):
        vals = [max(row[key],1e-17) if row[key] is not None else np.nan for row in rows]
        ax.scatter(axis_locations+.16*(j-1.5), vals, s=12, color=color, label=name)
    ax.axhline(.01, linestyle="--", color=".50", linewidth=.7)
    ax.axhline(.1, linestyle=":", color=".50", linewidth=.7)
    ax.text(.02,.1, r"$0.10$ and $0.01$ nat gates", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", color=".35")
    ax.set_yscale("log")
    ax.set_xticks(axis_locations, [f"{row['center']} {row['law']} / {str(row['seed'])[-4:]}" for row in rows],
                  rotation=50, ha="right")
    ax.set(xlabel="Physical center, observation law, and seed suffix", ylabel="Numerical discrepancy [nat]",
           title="B2 | Normalized physical likelihood and VP transport")
    ax.legend(fontsize=8, ncol=2, loc="center left", frameon=False)
    fig.savefig(output)
    plt.close(fig)


def read(path):
    return json.loads(path.read_text())


def line_page(pdf, name, raw, geometry, theta, model_names, law, mode):
    fig, axes = plt.subplots(2,5, figsize=(11,5.2), layout="constrained")
    styles = [dict(color=".38",linestyle=":"),dict(color="black",linestyle="-"),
              dict(color="#2c6894",linestyle="-"),dict(color="#dc6030",linestyle="--")]
    handles = []
    for index,(ax, cut) in enumerate(zip(axes.ravel(), (g for g in geometry if g["mode"]==mode),strict=True)):
        x=cut["coordinates"][0]
        local = raw[cut["ids"]]
        ax.axvline(theta[index],color="#888888",linewidth=.7)
        for j, style in enumerate(styles):
            handle, = ax.plot(x,local[:,j],linewidth=1,**style)
            if index==0:
                handles.append(handle)
        ax.set(xlabel=SYMBOLS[cut["axes"][0]])
        if index%5==0:
            ax.set_ylabel(r"$\Delta\ell$ [nat]")
    fig.suptitle(f"LC4 | {name} {law}, {mode} likelihood cuts")
    axes[0,0].legend(handles,model_names, fontsize=6.2, loc="best")
    pdf.savefig(fig)
    plt.close(fig)


def plane_page(pdf, name, raw, geometry, model_names, law):
    levels=np.linspace(-8,0,17)
    fig, axes=plt.subplots(4,4,figsize=(9.3,9.6),layout="constrained",sharex="row",sharey="row")
    mesh=None
    for i,cut in enumerate(g for g in geometry if g["mode"]=="joint"):
        x,y=cut["coordinates"]
        ids=np.asarray(cut["ids"])
        local=raw[ids]
        anchor=np.argwhere(ids==0)[0]
        for j,ax in enumerate(axes[i]):
            z=local[...,j]
            mesh=ax.contourf(x,y,(z-z.max()).T,levels=levels,extend="min",cmap="Blues")
            peak=np.unravel_index(np.argmax(z),z.shape)
            ax.scatter(x[anchor[0]],y[anchor[1]],marker="+",color="#d55e00",linewidth=.9,s=33)
            ax.scatter(x[peak[0]],y[peak[1]],marker="o",facecolor="none",edgecolor="white",linewidth=1.8,s=23)
            ax.scatter(x[peak[0]],y[peak[1]],marker="o",facecolor="none",edgecolor="#292929",linewidth=.7,s=21)
            if j==0: ax.set_ylabel(SYMBOLS[cut["axes"][1]])
            ax.set_xlabel(SYMBOLS[cut["axes"][0]])
            if i==0: ax.set_title(model_names[j],fontsize=9)
    fig.colorbar(mesh,ax=axes,shrink=.55, label=r"$\ell-\max_{\rm grid}\ell$ [nat]")
    fig.suptitle(f"LC4 | {name} {law}, conditional planes. + injection, circle grid maximum")
    pdf.savefig(fig)
    plt.close(fig)


def lc4(report, directory, output):
    path=directory/report["archive"]["path"]
    with PdfPages(output,metadata={"Title":"Item 04 LC4 fixed-observation likelihood grids"}) as pdf, np.load(path,allow_pickle=False) as f:
        for name,geometry in report["geometry"].items():
            raw=f[f"{name}/delta"]
            theta=f[f"{name}/theta"][0]
            for i,law in enumerate(("G","P")):
                for mode in ("local","wide"):
                    line_page(pdf,name,raw[:,i],geometry,theta,report["columns"],law,mode)
                plane_page(pdf,name,raw[:,i],geometry,report["columns"],law)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    args=p.parse_args()
    root=args.evidence
    plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"stix","pdf.fonttype":42,
                         "font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    n_path, g_path = (root/f"{stage}-receipt.json" for stage in ("lc1","lc4"))
    if n_path.exists():
        n=read(n_path)
        b2(n,root/"B2-normalization.pdf")
    if g_path.exists():
        g=read(g_path)
        if g["passed"]:
            lc4(g,root,root/"LC4-conditional-grids.pdf")



if __name__ == "__main__":
    main()
