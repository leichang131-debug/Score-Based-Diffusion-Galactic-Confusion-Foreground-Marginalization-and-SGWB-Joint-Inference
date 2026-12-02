#!/usr/bin/env python3
"""Render the scoped TDC II P3 A1–A5 evidence from verified numerical inputs."""

import argparse
import csv
import json
from pathlib import Path
import runpy

import corner
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
from scipy.special import ndtri
from scipy.stats import norm

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import spectrum_components


HERE = Path(__file__).resolve()
RESULTS = ROOT/"results/research/route-a"
FIT = RESULTS/"p3-tdcii-diagnostic-fits"
CONFIG = ROOT/"configs/research/route-a/tdcii-p3-results.json"
COLORS = {"G":"#24679A", "P":"#BA5A37", "A-original":"#24679A",
          "A-matched":"#BA5A37", "A-correlated":"#428476", "reference":"#343942"}
NAMES = ("GB","ACC","OMS","AST","SW")
PARAMETERS = ROOT/"configs/research/shared/parameters.json"
LEVELS = [.025,.16,.5,.84,.975]
FIGURES = ("A1_component_spectra","A2_finite_window_diagnostics","A3_joint_posterior",
           "A4_injection_diagnostics","A5_spectrum_recovery")


def write_csv(path, rows):
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(out,name,figures):
    with PdfPages(out/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None}) as pdf:
        for i,fig in enumerate(figures,1):
            pdf.savefig(fig)
            suffix = f"_p{i}" if len(figures)>1 else ""
            fig.savefig(out/(name+suffix+".png"),dpi=155)
            plt.close(fig)


def load(path,expected,records):
    actual = digest(path)
    require(actual==expected,f"Content fingerprint mismatch: {path}")
    records[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = actual
    return path


def checked_inputs(args):
    records = {}
    manifest = read_json(FIT/"acceptance.json")
    verified = read_json(load(FIT/"verification.json",manifest["verification_sha256"],records))
    require(verified["status"]=="pass_six_diagnostic_fits_and_independent_injection_comparison"
            and all(v["pass"] for v in verified["repeat_seed_gate"].values()),
            "A3–A5 require accepted diagnostic fits")
    load(FIT/"same-coordinate.json",manifest["same_coordinate_sha256"],records)
    handoff = read_json(RESULTS/"p2-tdcii-handoff/verification.json")
    load(args.fixture,handoff["archive"]["sha256"],records)
    load(args.ensemble,handoff["parent_input_sha256"]["ensemble"],records)
    corr = RESULTS/"p3-tdcii-correlated"
    load(corr/"gaussian-reference.npz",read_json(corr/"verification-conditioned.json")["artifact_sha256"],records)
    p35 = RESULTS/"p3-tdcii-higher-order"
    acceptance = read_json(p35/"acceptance.json")
    require(acceptance["status"]=="pass_p3_tdcii_5_acceptance_and_cli_gates","P3.5 acceptance required")
    load(p35/"diagnostics.json",acceptance["diagnostics_report_sha256"],records)
    return records


def a1(out,cfg,data,fixture,index,calibration):
    """Show source-frame power and detector-frame spectral agreement separately."""
    f,q = fixture["frequency"],fixture["fft_psd_factor"].item()
    theta,h0 = fixture["theta"][index],fixture["hubble_si"].item()
    fg = data["foreground_P_fft_xyz"][index]
    common = data["common_component_fft_xyz"][index]
    powers = np.mean(np.abs(np.concatenate([fg[:,None],common],axis=1))**2,axis=(2,4))/q
    # The four stationary analytic references use the local PSD approximation.
    ref_gb = fixture["foreground_csd_star_at_truth"][index].diagonal(axis1=-2,axis2=-1).real.mean(axis=(0,2))/q
    _,ast,sw = spectrum_components(f,theta)
    trace = lambda name: fixture["table_"+name].diagonal(axis1=-2,axis2=-1).real.mean(axis=-1)
    omega_to_strain = 3*h0**2/(4*np.pi**2*f**3)*trace("response")
    ref = np.array([ref_gb,(theta[0]*1e-15)**2*trace("acc_transfer"),
                    (theta[1]*1e-12)**2*trace("oms_transfer"),omega_to_strain*ast,omega_to_strain*sw])
    require(np.all(ref>0),"Nonpositive A1 analytic PSD")
    avg = powers.mean(axis=0)
    lo,hi = np.quantile(powers,[.16,.84],axis=0)
    sem = powers.std(axis=0,ddof=1)/np.sqrt(len(powers))
    edges = np.asarray(calibration["bands_hz"])
    source = calibration["physical_points"][cfg["point"]]
    target,reconstructed = map(np.asarray,(source["target_power"],source["reconstructed_power"]))
    np.savez_compressed(out/"a1_spectral_inputs.npz",frequency=f,reference_psd=ref,mean_psd=avg,
                        realization_q16=lo,realization_q84=hi,mean_mcse=sem,component_names=NAMES,
                        source_edges_hz=edges,source_target_power=target,source_calibrated_power=reconstructed,
                        source_relative_residual=reconstructed/target-1)
    fig = plt.figure(figsize=(13.6,10.1),layout="constrained")
    gs = fig.add_gridspec(3,6)
    x = 1000*f
    source_ax = fig.add_subplot(gs[0,:3])
    centers = np.sqrt(edges[:-1]*edges[1:])*1000
    source_ax.loglog(centers,target,color=COLORS["reference"],lw=1.35,label="Integrated target")
    source_ax.scatter(centers,reconstructed,color=COLORS["P"],s=17,facecolors="none",label="Calibrated source pool")
    source_ax.set(title="Source-frame band power",xlabel="Carrier frequency [mHz]",ylabel=r"Integrated strain power $[\mathrm{strain}^2]$")
    source_ax.legend(loc="best",fontsize=8)
    combined = fig.add_subplot(gs[0,3:])
    palette = ("#B15A3D","#286E97","#4D8367","#8064A2","#80703C")
    for i,(name,color) in enumerate(zip(NAMES,palette,strict=True)):
        combined.semilogy(x,avg[i],color=color,lw=1,label=name)
        combined.semilogy(x,ref[i],color=color,lw=.7,ls="--")
    combined.set(title="Detector spectra, solid mean and dashed reference",xlabel="Frequency [mHz]",
                 ylabel=r"XYZ mean PSD $[\mathrm{Hz}^{-1}]$")
    combined.legend(loc="best",ncol=3,fontsize=8)
    for i,name in enumerate(NAMES):
        j = i%3
        panel = fig.add_subplot(gs[1+i//3,2*j:2*j+2])
        panel.fill_between(x,lo[i]/ref[i],hi[i]/ref[i],color=COLORS["G"],alpha=.16,label=r"Realizations, 16--84\%")
        panel.fill_between(x,(avg[i]-sem[i])/ref[i],(avg[i]+sem[i])/ref[i],color=COLORS["G"],alpha=.35,
                           label=r"Mean $\pm$ 1 MCSE")
        panel.plot(x,avg[i]/ref[i],color=COLORS["G"],lw=.85,label="Mean")
        panel.axhline(1,color=COLORS["reference"],lw=.9,ls="--")
        panel.set(title=f"{name}: XYZ PSD ratio",xlabel="Frequency [mHz]",ylabel="Measured / reference")
        if i==0:
            panel.legend(loc="upper right",fontsize=8)
    fig.suptitle("A1  Source calibration and detector spectra",fontsize=18)
    save(out,FIGURES[0],[fig])


def a2(out,data,fixture,index,gaussian):
    f = fixture["frequency"]*1000
    positions = fixture["probe_bin_positions"]
    covariance = gaussian["finite_window_correlated_covariance"]
    scale = np.sqrt(np.diag(covariance))
    corr = covariance/(scale[:,None]*scale)
    chol = np.linalg.cholesky(corr)
    truth = fixture["foreground_csd_star_at_truth"][index].diagonal(axis1=-2,axis2=-1).real.sum(axis=-1)
    maps,raw,white,quant,tail = {},{},{},{},{}
    thresholds = np.linspace(.2,4.1,70)
    for law in ("G","P"):
        # The maps show the pre-registered ID 1000, which is first in the frozen ensemble.
        require(data["realization_id"][0]==1000,"Changed A2 map realization")
        example = data["foreground_"+law+"_fft_xyz"][index,0]
        maps[law] = np.log10(np.maximum((np.abs(example)**2).sum(axis=-1)/truth,1e-12))
        freq = data[law+"_fft_xyz"][index][:,:,positions].reshape(len(data["realization_id"]),-1)
        packed = np.concatenate((freq.real,freq.imag),axis=1)
        normalized = packed/scale
        whitened = np.linalg.solve(chol,normalized.T).T
        raw[law],white[law] = np.corrcoef(normalized,rowvar=False),np.corrcoef(whitened,rowvar=False)
        quant[law] = np.sort(whitened.ravel())
        tail[law] = (np.abs(whitened.ravel())[:,None]>thresholds).mean(axis=0)
    z = ndtri((np.arange(len(quant["G"]))+.5)/len(quant["G"]))
    np.savez_compressed(out/"a2_diagnostic_inputs.npz",frequency_mhz=f,probe_positions=positions,
                        reference_correlation=corr,qq_theory=z,tail_threshold=thresholds,
                        **{f"{law}_{name}":arr[law] for law in ("G","P") for name,arr in (
                            ("map_log_power",maps),("raw_correlation",raw),("whitened_correlation",white),
                            ("qq_observed",quant),("tail_fraction",tail))})
    fig,ax = plt.subplots(3,3,figsize=(12.8,11.2),layout="constrained")
    for i,law in enumerate(("G","P")):
        panel = ax[0,i]
        image = panel.imshow(maps[law],origin="lower",aspect="auto",extent=[f[0],f[-1],.5,2.5],
                             vmin=-1.4,vmax=.65,cmap="viridis")
        panel.set(title=f"{law} foreground, realization 1000",ylabel="Day",xlabel="Frequency [mHz]",yticks=[1,2])
    fig.colorbar(image,ax=list(ax[0,:2]),shrink=.75,label=r"$\log_{10}$(power / expectation)")
    panel = ax[0,2]
    panel.plot([-4,4],[-4,4],color=COLORS["reference"],ls="--",lw=1,label="Standard normal")
    for law in ("G","P"):
        panel.plot(z,quant[law],color=COLORS[law],lw=1.1,label=law)
    panel.set(title="Jointly whitened QQ",xlabel="Normal quantile",ylabel="Observed quantile")
    panel.legend(loc="best",fontsize=8)
    for panel,title,arr in zip([*ax[1],*ax[2,:2]],
            ["Gaussian reference","G observed","P observed","G whitened","P whitened"],
            [corr,raw["G"],raw["P"],white["G"],white["P"]],strict=True):
        image = panel.imshow(arr,cmap="RdBu_r",vmin=-1,vmax=1,origin="lower",interpolation="nearest")
        panel.axvline(29.5,color=".3",ls=":",lw=.6)
        panel.axhline(29.5,color=".3",ls=":",lw=.6)
        panel.set(title=title,xlabel="Probe coordinate",ylabel="Probe coordinate")
    fig.colorbar(image,ax=[*ax[1],*ax[2,:2]],shrink=.56,label="Correlation")
    tail_ax = ax[2,2]
    tail_ax.semilogy(thresholds,2*norm.sf(thresholds),color=COLORS["reference"],ls="--",label="Standard normal")
    for law in ("G","P"):
        tail_ax.semilogy(thresholds,np.where(tail[law]>0,tail[law],np.nan),color=COLORS[law],label=law)
    tail_ax.set(title="Whitened absolute tails",xlabel=r"Threshold $u$",ylabel=r"Fraction with $|z|>u$")
    tail_ax.legend(loc="best",fontsize=8)
    fig.suptitle("A2  Day-frequency power and 60-coordinate Gaussian diagnostics",fontsize=18)
    save(out,FIGURES[1],[fig])


def accepted_row(run,eid):
    if run=="primary" and eid=="E1":
        return FIT/"e1-importance"/run/"summary.json"
    if run=="primary" and eid=="E3":
        return FIT/"refinements"/run/eid/"summary.json"
    return FIT/run/eid/"summary.json"


def chains(args,records):
    products = {}
    for eid in ("E1","E2","E3","E4","E5","E6"):
        row = read_json(accepted_row("primary",eid))
        parent = accepted_row("primary",eid).parent
        archive = args.e1 if eid=="E1" else parent/"samples.npz"
        checksum = row.get("samples_sha256") or row["artifacts"]["samples.npz"]["sha256"]
        with np.load(load(archive,checksum,records),allow_pickle=False) as file:
            products[eid] = (file["samples"],file["weights"])
        require(np.isfinite(products[eid][0]).all() and np.all(products[eid][1]>=0),"Invalid weighted chain")
        np.testing.assert_allclose(products[eid][1].sum(),1,rtol=0,atol=1e-8)
    return products


def a3(out,cfg,products,truth,bounds,names,labels,quantile):
    pairs = (("E1","E3"),("E2","E4"))
    # Freeze common display ranges across both observation laws and both models.
    limits = []
    for i in range(len(names)):
        intervals = [read_json(accepted_row("primary",eid))["posterior_diagnostics"][names[i]]
                     ["q025_q16_q50_q84_q975"] for eid in ("E1","E2","E3","E4")]
        lo = min(truth[i],*(x[0] for x in intervals))
        hi = max(truth[i],*(x[-1] for x in intervals))
        p = .12*(hi-lo)
        limits.append([max(lo-p,bounds[i,0]),min(hi+p,bounds[i,1])])
    rows,figures = [],[]
    for law,pair in zip(("G","P"),pairs,strict=True):
        fig = plt.figure(figsize=(15,15))
        for eid,method in zip(pair,("A-original","A-matched"),strict=True):
            x,w = products[eid]
            corner.corner(x,weights=w,fig=fig,range=limits,labels=labels,color=COLORS[method],
                          bins=cfg["corner_bins"],smooth=cfg["corner_smooth"],levels=(.68,.95),
                          plot_datapoints=False,plot_density=False,fill_contours=False,max_n_ticks=3,
                          hist_kwargs={"density":True,"linewidth":1.35},quiet=True)
            row = read_json(accepted_row("primary",eid))
            for i,name in enumerate(names):
                q = quantile(x[:,i],w)
                rows.append({"law":law,"experiment":eid,"method":method,"parameter":name,"truth":truth[i],
                             "q025":q[0],"q16":q[1],"q50":q[2],"q84":q[3],"q975":q[4],
                             "x_min":limits[i][0],"x_max":limits[i][1],"weighted_ess":row["weighted_posterior_ess"]})
        for i in range(len(names)):
            for j in range(i+1):
                panel = fig.axes[i*len(names)+j]
                panel.axvline(truth[j],color=COLORS["reference"],ls="--",lw=.65)
                if i!=j:
                    panel.axhline(truth[i],color=COLORS["reference"],ls="--",lw=.65)
                panel.tick_params(labelsize=8)
        fig.subplots_adjust(left=.09,bottom=.085,right=.985,top=.92,wspace=.085,hspace=.085)
        fig.text(.087,.966,f"A3  Joint ten-parameter posterior, {law} observation",fontsize=20)
        fig.text(.087,.942,"Two-day equal-arm pilot, midpoint realization 1000",fontsize=12)
        fig.text(.68,.776,r"Contours enclose 68\% and 95\% of smoothed mass.",fontsize=11)
        fig.text(.68,.753,r"Noise units: fm s$^{-2}/\sqrt{\mathrm{Hz}}$ and pm/$\sqrt{\mathrm{Hz}}$.",fontsize=11)
        for i,label in enumerate(("A-original","A-matched","reference")):
            fig.text(.68,.86-i*.022,"Injection" if label=="reference" else label,
                     fontsize=13,color=COLORS[label])
        figures.append(fig)
    # Probe-only posteriors have their own page and their own ranges.
    focus = (("log_A2","alpha2"),("log_Omega_ast","alpha_ast"),("log_fp","log_Omega_0"))
    fig,ax = plt.subplots(2,3,figsize=(12.5,7.8),layout="constrained")
    probe_ranges = []
    for i,name in enumerate(names):
        intervals = [quantile(products[eid][0][:,i],products[eid][1],[.005,.995]) for eid in ("E5","E6")]
        lo = min(truth[i],*(v[0] for v in intervals))
        hi = max(truth[i],*(v[1] for v in intervals))
        probe_ranges.append([max(bounds[i,0],lo),min(bounds[i,1],hi)])
    for rid,(eid,law) in enumerate((("E5","G"),("E6","P"))):
        x,w = products[eid]
        for col,(left,right) in enumerate(focus):
            i,j = names.index(left),names.index(right)
            panel = ax[rid,col]
            corner.hist2d(x[:,i],x[:,j],weights=w,ax=panel,range=[probe_ranges[i],probe_ranges[j]],
                          color=COLORS["A-correlated"],bins=cfg["corner_bins"],smooth=cfg["corner_smooth"],
                          levels=(.68,.95),plot_datapoints=False,plot_density=False,quiet=True)
            panel.axvline(truth[i],color=COLORS["reference"],ls="--",lw=.7)
            panel.axhline(truth[j],color=COLORS["reference"],ls="--",lw=.7)
            panel.set(title=f"{eid} / {law}",xlabel=labels[i],ylabel=labels[j])
        report = read_json(accepted_row("primary",eid))
        for i,name in enumerate(names):
            q = quantile(x[:,i],w)
            rows.append({"law":law,"experiment":eid,"method":"A-correlated","parameter":name,"truth":truth[i],
                         "q025":q[0],"q16":q[1],"q50":q[2],"q84":q[3],"q975":q[4],
                         "x_min":probe_ranges[i][0],"x_max":probe_ranges[i][1],
                         "weighted_ess":report["weighted_posterior_ess"]})
    fig.suptitle("A3  Key degeneracies on the 60 real probe coordinates",fontsize=18)
    figures.append(fig)
    write_csv(out/"a3_posterior_quantiles.csv",rows)
    save(out,FIGURES[2],figures)


def a4(out,names,labels):
    cases = (("primary","Midpoint 1000"),("independent-midpoint","Midpoint 1127"),
             ("independent-figure8","Figure 8 boundary 1127"))
    fig,ax = plt.subplots(3,2,figsize=(14.2,10.5),sharex=True,sharey=True,layout="constrained")
    rows = []
    methods = ("A-original","A-matched","A-correlated")
    xpos = np.arange(len(names))
    for i,(run,case) in enumerate(cases):
        for j,(law,eids) in enumerate((("G",("E1","E3","E5")),("P",("E2","E4","E6")))):
            panel = ax[i,j]
            panel.axhline(0,color=COLORS["reference"],ls="--",lw=.8)
            for k,(eid,method) in enumerate(zip(eids,methods,strict=True)):
                row = read_json(accepted_row(run,eid))
                truth = np.asarray(row["truth_code"])
                width = np.diff(np.asarray(row["prior_bounds_code"]),axis=1).ravel()
                qs = np.array([row["posterior_diagnostics"][n]["q025_q16_q50_q84_q975"] for n in names])
                relative = (qs-truth[:,None])/width[:,None]
                x = xpos+.20*(k-1)
                color = COLORS[method]
                panel.vlines(x,relative[:,0],relative[:,4],color=color,lw=.7,alpha=.72)
                panel.vlines(x,relative[:,1],relative[:,3],color=color,lw=2)
                panel.scatter(x,relative[:,2],color=color,s=10,label=method,zorder=4)
                for n,name in enumerate(names):
                    q = row["posterior_diagnostics"][name]
                    rows.append({"observation":run,"law":law,"experiment":eid,"method":method,
                                 "parameter":name,"true_value":truth[n],"prior_width":width[n],
                                 "q025":qs[n,0],"q16":qs[n,1],"q50":qs[n,2],"q84":qs[n,3],"q975":qs[n,4],
                                 "truth_in_68":q["truth_in_equal_tailed_68"],"truth_in_95":q["truth_in_equal_tailed_95"],
                                 "truth_on_prior_edge":q["truth_on_prior_edge"],
                                 "weighted_ess":row["weighted_posterior_ess"],"coordinate_count_complex":
                                 int(np.prod(row["coordinate_shape"]))})
            panel.set(title=f"{case} / {law}",xticks=xpos)
            if j==0:
                panel.set_ylabel("Offset / prior width")
            if i==2:
                panel.set_xticklabels(labels,rotation=30,ha="right")
    ax[0,1].legend(loc="upper right",fontsize=8,ncol=3)
    fig.suptitle(r"A4  Individual injection diagnostics (thick 68\%, thin 95\%)",fontsize=18)
    write_csv(out/"a4_injection_intervals.csv",rows)
    save(out,FIGURES[3],[fig])


def a5(out,cfg,products,truth,bounds,band,spectrum_bands):
    f = np.unique(np.r_[np.geomspace(*cfg["spectrum_grid_hz"],cfg["spectrum_grid_count"]),
                        band,10**truth[-1]])
    x = f*1000
    target = spectrum_components(f,truth)
    rng = np.random.default_rng(cfg["spectrum_prior_seed"])
    prior = rng.uniform(bounds[:,0],bounds[:,1],size=(cfg["spectrum_prior_count"],len(truth)))
    prior_spectra = spectrum_bands(f,prior,np.full(len(prior),1/len(prior)))
    post = {eid:spectrum_bands(f,*products[eid]) for eid in ("E1","E2","E3","E4")}
    fig,ax = plt.subplots(2,4,figsize=(15.3,7.3),sharex=False,layout="constrained")
    names = ("GB","AST","SW","SW peak region")
    for i,(law,eids) in enumerate((("G",("E1","E3")),("P",("E2","E4")))):
        for j,panel in enumerate(ax[i]):
            k = min(j,2)
            panel.set(xscale="log",yscale="log",title=f"{law} / {names[j]}",xlabel="Frequency [mHz]")
            panel.axvspan(x[0],band[0]*1000,color=".91",zorder=-1)
            panel.axvspan(band[1]*1000,x[-1],color=".91",zorder=-1)
            if k==2:
                panel.fill_between(x,prior_spectra[k,0],prior_spectra[k,4],color="#A4A9B5",alpha=.21,
                                   label=r"Prior, 95\%")
            panel.plot(x,target[k],color=COLORS["reference"],ls="--",lw=1.25,label="Injection")
            for eid,method in zip(eids,("A-original","A-matched"),strict=True):
                q = post[eid][k]
                color = COLORS[method]
                panel.fill_between(x,q[0],q[4],color=color,alpha=.13)
                panel.fill_between(x,q[1],q[3],color=color,alpha=.25)
                panel.plot(x,q[2],color=color,lw=1.15,label=method)
            if k==2:
                panel.axvline(10**truth[-1]*1000,color=COLORS["reference"],ls=":",lw=.8)
            if j==3:
                panel.set_xlim(3.8,7.6)
                panel.xaxis.set_major_locator(FixedLocator([4,5,6,7]))
                panel.xaxis.set_major_formatter(ScalarFormatter())
                panel.xaxis.set_minor_formatter(NullFormatter())
                panel.text(.04,.04, f"Band edge {band[-1]*1000:.3f}, peak {10**truth[-1]*1000:.3f} mHz",transform=panel.transAxes,
                           fontsize=7,bbox={"facecolor":"white","alpha":.76,"edgecolor":"none","pad":2})
                interior = (x>=3.8)&(x<=7.6)
                lo = min([np.min(post[eid][2,0,interior]) for eid in eids]+[target[2,interior].min()])
                hi = max([np.max(post[eid][2,4,interior]) for eid in eids]+[target[2,interior].max()])
                panel.set_ylim(lo*.7,hi*1.4)
            else:
                panel.set_xlim(x[0],x[-1])
            if j==0:
                panel.set_ylabel(r"$\Omega(f)$")
    ax[0,1].legend(loc="best",fontsize=8)
    ax[0,2].legend(loc="best",fontsize=8)
    fig.suptitle(r"A5  Component spectra from joint draws (pointwise 68\% and 95\%)",fontsize=18)
    np.savez_compressed(out/"a5_spectrum_bands.npz",frequency_hz=f,analysis_band_hz=band,
                        injected_spectra=target,prior_bands=prior_spectra,quantiles=LEVELS,
                        component_names=["GB","AST","SW"],**post)
    save(out,FIGURES[4],[fig])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","ensemble","e1","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    for name in ("fixture","ensemble","e1"):
        setattr(args,name,getattr(args,name).resolve())
    args.output.mkdir(parents=True,exist_ok=False)
    mpl.rcParams.update({"text.usetex":True,"font.family":"serif","font.serif":["Computer Modern Roman"],
                         "font.size":11,"axes.titleweight":"normal","axes.linewidth":.7})
    historical = runpy.run_path(str(HERE.with_name("plot-p3-7-results.py")))
    quantile,spectrum_bands = historical["weighted_quantile"],historical["spectrum_bands"]
    cfg = read_json(CONFIG)
    records = checked_inputs(args)
    products = chains(args,records)
    calibration_path = RESULTS/"p2-tdcii-calibration/controlled.json"
    calibration = read_json(calibration_path)
    records[str(calibration_path.relative_to(ROOT))] = digest(calibration_path)
    for path in (accepted_row(run,eid) for run in ("primary","independent-midpoint","independent-figure8")
                 for eid in ("E1","E2","E3","E4","E5","E6")):
        records[str(path.relative_to(ROOT))] = digest(path)
    with np.load(args.fixture,allow_pickle=False) as handle:
        fixture = dict(handle)
    idx = int(np.flatnonzero(fixture["points"]==cfg["point"]).item())
    truth = fixture["theta"][idx]
    names = fixture["parameter_names"].tolist()
    bounds = np.asarray(read_json(accepted_row("primary","E1"))["prior_bounds_code"])
    for eid in products:
        row = read_json(accepted_row("primary",eid))
        np.testing.assert_array_equal(row["truth_code"],truth)
        np.testing.assert_array_equal(row["prior_bounds_code"],bounds)
        require(row["observation"]=={"point":cfg["point"],"realization_id":cfg["realization_id"]},"Changed plot case")
    metadata = read_json(PARAMETERS)["parameters"]
    np.testing.assert_array_equal(names,[p["name"] for p in metadata])
    labels = ["$"+p["paper_symbol"]+"$" for p in metadata]
    with np.load(args.ensemble,allow_pickle=False) as handle:
        data = {k:handle[k] for k in ("theta","realization_id","G_fft_xyz","P_fft_xyz",
                "foreground_G_fft_xyz","foreground_P_fft_xyz","common_component_fft_xyz")}
    np.testing.assert_array_equal(data["theta"],fixture["theta"])
    with np.load(RESULTS/"p3-tdcii-correlated/gaussian-reference.npz",allow_pickle=False) as handle:
        gaussian = {"finite_window_correlated_covariance":handle["finite_window_correlated_covariance"]}
    out = args.output
    a1(out,cfg,data,fixture,idx,calibration)
    print("A1 rendered",flush=True)
    a2(out,data,fixture,idx,gaussian)
    print("A2 rendered",flush=True)
    a3(out,cfg,products,truth,bounds,names,labels,quantile)
    print("A3 rendered",flush=True)
    a4(out,names,labels)
    print("A4 rendered",flush=True)
    band = fixture["frequency"][[0,-1]]
    a5(out,cfg,products,truth,bounds,band,spectrum_bands)
    print("A5 rendered",flush=True)
    report = {
        "status":"pass_p3_tdcii_7_scoped_pilot_figures",
        "reference_revision":cfg["p3_6_revision"],"config_sha256":digest(CONFIG),
        "script_sha256":digest(HERE),"reused_plot_helper_sha256":digest(HERE.with_name("plot-p3-7-results.py")),
        "figure_scope":"two-day equal-arm time-domain pilot","inputs_sha256":records,
        "figures":list(FIGURES),"truth_code":truth.tolist(),"prior_bounds_code":bounds.tolist(),
        "diagnostic_injections":{"interior_realizations":[1000,1127],"boundary_figure8_realization":1127,
                                 "population_or_gaussian_laws":["G","P"]},
        "accepted_fit_weighted_ess":{eid:read_json(accepted_row("primary",eid))["weighted_posterior_ess"] for eid in products},
        "points_used_in_A1_A2_per_law":len(data["realization_id"]),
        "analysis_band_hz":band.tolist(),"injected_sound_wave_peak_hz":float(10**truth[-1]),
        "remaining_scientific_evidence":["PN controlled injection","formal independent-injection coverage",
                                        "higher-order attribution","longer observation and other controlled geometries"],
        "outputs":{p.name:{"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(out.iterdir())},
    }
    (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
