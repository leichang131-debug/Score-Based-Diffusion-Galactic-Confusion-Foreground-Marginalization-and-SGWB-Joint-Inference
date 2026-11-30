#!/usr/bin/env python3
"""Render Route A A3–A5 from checked posterior archives and coverage evidence."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform

import corner
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
from scipy.stats import binomtest

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import spectrum_components


ROUTE = ROOT / "results/research/route-a"
CONFIG = ROOT / "configs/research/route-a/p3.7-results.json"
PARAMETERS = ROOT / "configs/research/shared/parameters.json"
METHODS = ("P_original", "P_matched", "G_matched_control")
NAMES = {"P_original": "A-original", "P_matched": "A-matched", "G_matched_control": "Matched Gaussian control"}
COLORS = {"P_original": "#27588C", "P_matched": "#B34C27", "G_matched_control": "#4C686C"}
TRUTH = "#2B2D2E"
EXTRAP = "#E1E6EC"
LEVELS = [0.025, 0.16, 0.5, 0.84, 0.975]


def csv_write(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checked(path, sha):
    require(digest(path) == sha, f"Changed archive: {path}")
    return path


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<c16").tobytes()).hexdigest()


def left_csd(x):
    return x.conj()[..., :, None] * x[..., None, :]


def weighted_quantile(values, weights, probabilities=LEVELS):
    ii = np.argsort(values, kind="stable")
    values, weights = values[ii], weights[ii]
    valid = weights > 0
    values, weights = values[valid], weights[valid]
    return np.interp(probabilities, (np.cumsum(weights) - weights/2)/weights.sum(), values)


def load_pair(config, keys):
    p35 = ROUTE / "p3.5-diagnostic-fits/verification.json"
    closure = ROUTE / "p3.5-e3-stratified/verification.json"
    original = read_json(p35)
    final = read_json(closure)
    require(final["status"] == "pass_p3_5_diagnostic_fits" and all(x["pass"] for x in final["seed_comparisons"].values()),
            "P3.5 acceptance missing")
    checked(p35, final["previous_verification_sha256"])
    base_dir = ROUTE / "p2.7-p3-handoff"
    p2 = read_json(base_dir / "verification.json")
    archive = checked(base_dir / p2["artifact"]["file"], p2["artifact"]["sha256"])
    base = read_npz(archive)
    np.testing.assert_array_equal(base["parameter_names"], keys)
    main = {}
    for key, case in zip(METHODS[:2], config["primary_fit_pair"], strict=True):
        run = f'{case}-{config["primary_fit_seed"]}'
        row = original["runs"][run]
        require(row["likelihood"] == NAMES[key], f"Unexpected model in {run}")
        path = p35.parent / row["source"] / run / "samples.npz"
        main[key] = (row, path)
    follow = ROUTE / "p3.6-follow-up"
    target = config["expanded_example"]
    proof_path = follow / "expanded-injections/verification.json"
    proof = read_json(proof_path)
    [verified] = [x for x in proof["reports"] if x["injection"]["observation"] == target]
    exp_path = proof_path.parent / target
    exp_manifest_path = checked(exp_path / "verification.json", verified["manifest_sha256"])
    exp_manifest = read_json(exp_manifest_path)
    exp_archive = checked(exp_path / "coefficients.npz", exp_manifest["archive_sha256"])
    expanded = read_npz(exp_archive)
    exp = {}
    for key in METHODS[:2]:
        sub = exp_path / key
        row = read_json(checked(sub / "summary.json", exp_manifest["fits"][key]["summary_sha256"]))
        exp[key] = (row, sub / "samples.npz")
    identity = {"four_day": array_hash(base["P_csd"]), "eight_day": array_hash(left_csd(expanded["P"]))}
    bands = {}
    provenance = {}
    pairs = {}
    for name, entries, data in (("four_day", main, base), ("eight_day", exp, expanded)):
        bands[name] = [(float(data["frequency_hz"][0])),(float(data["frequency_hz"][-1]))]
        require(len({row["observation_id"] for row,_ in entries.values()}) == 1, "Mixed observations within a panel")
        provenance[name], pairs[name] = {}, {}
        for method, (row,path) in entries.items():
            require(row["observation_csd_sha256_complex128_le"] == identity[name]
                    and row["likelihood"] == NAMES[method], "Wrong observation or model")
            sample = read_npz(checked(path,row["artifacts"]["samples.npz"]["sha256"]))
            np.testing.assert_array_equal(sample["parameter_names"],keys)
            theta, weight = sample["samples"],sample["weights"]
            require(theta.shape == (len(weight),len(keys)) and np.isfinite(theta).all()
                    and np.isfinite(weight).all() and np.all(weight >= 0), "Invalid weighted posterior")
            np.testing.assert_allclose(weight.sum(),1,rtol=0,atol=1e-8)
            np.testing.assert_allclose(1/np.sum(weight**2),row["weighted_posterior_ess"],rtol=1e-12)
            require(np.all(theta>=base["prior_bounds_code"][:,0]) and np.all(theta<=base["prior_bounds_code"][:,1]),
                    "Archived samples outside the common prior")
            pairs[name][method] = (theta,weight/weight.sum())
            provenance[name][method] = {
                "observation_id":row["observation_id"],"observation_csd_sha256":identity[name],
                "weight_ess":row["weighted_posterior_ess"],"seed":row["seed"],
                "archive":str(path.relative_to(ROOT)),"sha256":digest(path),
            }
    refs = [p35, closure, base_dir / "verification.json", proof_path, exp_manifest_path, archive, exp_archive]
    return base, pairs, bands, provenance, refs


def legend_methods(methods=METHODS[:2]):
    return [Patch(facecolor=COLORS[k], alpha=0.75, label=NAMES[k]) for k in methods]


def write_figure(fig, out, key):
    fig.savefig(out/f"{key}.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(out/f"{key}.png",dpi=160)
    plt.close(fig)


def a3(out, config, pairs, keys, labels, truth, bounds):
    ranges, rows = [], []
    for i, key in enumerate(keys):
        tips = [weighted_quantile(x[:,i],w,config["corner_limits_quantiles"]) for x,w in pairs.values()]
        lo = min(truth[i],*(q[0] for q in tips))
        hi = max(truth[i],*(q[-1] for q in tips))
        pad = 0.08*(hi-lo)
        ranges.append([max(lo-pad,bounds[i,0]),min(hi+pad,bounds[i,1])])
        for method,(theta,weight) in pairs.items():
            q025,q16,q50,q84,q975 = weighted_quantile(theta[:,i],weight)
            rows.append(dict(method=method,parameter=key,truth=truth[i],q025=q025,q16=q16,median=q50,q84=q84,q975=q975,
                             plot_min=ranges[-1][0],plot_max=ranges[-1][1]))
    fig = plt.figure(figsize=(18.6,18.4))
    for method,(theta,weight) in pairs.items():
        corner.corner(theta,fig=fig,weights=weight,range=ranges,labels=labels,
                      color=COLORS[method],bins=config["corner_bins"],smooth=config["corner_smooth_bins"],
                      levels=[0.68,0.95],max_n_ticks=3,plot_datapoints=False,plot_density=False,
                      contour_kwargs={"linewidths":[0.95,1.25]},
                      hist_kwargs={"density": True, "linewidth":1.45},
                      label_kwargs={"fontsize":13},labelpad=0.09,quiet=True)
    for i in range(len(keys)):
        for j in range(i+1):
            ax = fig.axes[i*len(keys)+j]
            ax.axvline(truth[j],color=TRUTH,ls="--",lw=0.8,alpha=0.85,zorder=7)
            if i != j:
                ax.axhline(truth[i],color=TRUTH,ls="--",lw=0.8,alpha=0.85,zorder=7)
                ax.plot(truth[j],truth[i],"+",color=TRUTH,ms=5,zorder=8)
            ax.tick_params(labelsize=9)
    fig.subplots_adjust(left=0.075,bottom=0.08,right=0.982,top=0.93,hspace=0.06,wspace=0.06)
    fig.text(0.08,0.968,"A3  Joint ten-parameter posterior",fontsize=24,ha="left")
    fig.text(0.08,0.944,"Four-day equal-arm time-domain pilot",fontsize=13,ha="left",color="#4B5662")
    fig.legend(handles=[*legend_methods(),Line2D([],[],color=TRUTH,ls="--",label="Injection")],
               loc="upper right",bbox_to_anchor=(0.96,0.917),frameon=False,fontsize=16)
    fig.text(0.54,0.830,"E2 and E5 use identical population data and priors.",fontsize=14)
    fig.text(0.54,0.808,r"Contours enclose 68\% and 95\% of the smoothed",fontsize=13)
    fig.text(0.54,0.792,"weighted two-dimensional histograms.",fontsize=13)
    fig.text(0.54,0.764,r"Key panels include the Galactic turnover $(\alpha_2,\log_{10} A_2)$,",fontsize=12)
    fig.text(0.54,0.747,r"the astrophysical slope and amplitude, and $(f_p,\Omega_0)$.",fontsize=12)
    csv_write(out/"a3_posterior_quantiles.csv",rows)
    write_figure(fig,out,"A3_joint_posterior")
    return ranges


def coverage_rows(p36, audit, keys, widths):
    inputs = (("uniform",p36["coverage"]),("mixed_sensitivity",audit["mixed_budget_coverage"]))
    rows = []
    for policy, cohort_data in inputs:
        for item in cohort_data:
            for key,width in zip(keys,widths,strict=True):
                for gate, results in item["parameters"][key].items():
                    i68,i95 = (results[f"central{p}"] for p in (68,95))
                    require(i68["n"] == i95["n"] and i68["n"] > 0,"Unexpected coverage denominator")
                    for interval in (i68,i95):
                        ci = binomtest(interval["count"],interval["n"]).proportion_ci(0.95,method="exact")
                        np.testing.assert_allclose(interval["exact_interval"],[ci.low,ci.high],atol=1e-12,rtol=0)
                    rows.append({"budget":policy,"gate":gate,"cohort":item["cohort"],"method":item["method"],
                                 "parameter":key,"mean_bias":results["bias"],"prior_width":width,
                                 "mean_width68":results["width68"],"mean_width95":results["width95"],
                                 "scheduled":item["scheduled"],"returned":item["returned"],
                                 "primary_failed":item["primary_failed"],"low_ess":item["low_ess"],
                                 "flagged_repeat":item["flagged_repeat_audits"],"n":i68["n"],
                                 **{f"{kind}_{level}":value
                                    for level,x in ((68,i68),(95,i95)) for kind,value in
                                    (("count",x["count"]),("coverage",x["fraction"]),
                                     ("ci_lo",x["exact_interval"][0]),("ci_hi",x["exact_interval"][1]))}})
    return rows


def verify_coverage_inputs(rows, uniform_file, mixed_file):
    evidence = defaultdict(list)
    for policy, path in (("uniform", uniform_file), ("mixed_sensitivity", mixed_file)):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = policy, row["cohort"], row["method"], row["parameter"]
                if row["primary_ess_pass"] == "True":
                    evidence[key].append(row)
    for row in rows:
        key = row["budget"], row["cohort"], row["method"], row["parameter"]
        eligible = evidence[key]
        if row["gate"] == "exclude_flagged_seed_checks":
            eligible = [r for r in eligible if r["repeat_audit_pass"] != "False"]
        require(len(eligible) == row["n"], f"Coverage denominator changed: {key}")
        for prob in (68, 95):
            require(sum(r[f"covered{prob}"] == "True" for r in eligible) == row[f"count_{prob}"],
                    f"Coverage count changed: {key}")
        for raw, summary in (("bias","mean_bias"),("width68","mean_width68"),("width95","mean_width95")):
            np.testing.assert_allclose(np.mean([float(r[raw]) for r in eligible]), row[summary], rtol=1e-12, atol=1e-13)


def a4(out, rows, keys, labels):
    csv_write(out/"a4_cohort_statistics.csv", rows)
    fig,axes = plt.subplots(4,2,figsize=(13.4,17.8),sharey=True)
    y = np.arange(len(keys))
    loc = {key:i for i,key in enumerate(keys)}
    for col,(cohort,title) in enumerate((("fixed_truth","Fixed truth"),("prior_predictive","Prior predictive"))):
        uniform = [r for r in rows if r["cohort"]==cohort and r["budget"]=="uniform" and r["gate"]=="minimum_ess"]
        for i,method in enumerate(METHODS):
            z = sorted([r for r in uniform if r["method"]==method],key=lambda r:loc[r["parameter"]])
            sub = COLORS[method]
            yp = y + (i-1)*0.24
            for level,row in ((68,0),(95,1)):
                x = np.array([r[f"coverage_{level}"] for r in z])
                lo,hi = (np.array([r[f"ci_{end}_{level}"] for r in z]) for end in ("lo","hi"))
                axes[row,col].errorbar(x,yp,xerr=np.maximum(0,[x-lo,hi-x]),color=sub,
                                       fmt="o",ms=3.8,lw=1.25,capsize=1.6,zorder=5)
            norm = np.array([r["prior_width"] for r in z])
            axes[2,col].plot(np.array([r["mean_bias"] for r in z])/norm,yp,"o",color=sub,ms=4.1)
            for level,filled in ((68,True),(95,False)):
                axes[3,col].plot(np.array([r[f"mean_width{level}"] for r in z])/norm,yp,
                                  "o",markerfacecolor=sub if filled else "none",markeredgecolor=sub,ms=4.5)
        for level,row in ((68,0),(95,1)):
            ax = axes[row,col]
            ax.axvline(level/100,color="#65707B",ls="--",lw=0.9)
            ax.set_xlim(-0.025,1.025)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))
            ax.set_xlabel(fr"Empirical coverage of the {level}\% interval")
        axes[2,col].axvline(0,color="#65707B",ls="--",lw=0.9)
        axes[2,col].set_xlabel("Mean signed median error / prior width")
        axes[3,col].set_xlim(-0.025,1.025)
        axes[3,col].set_xlabel("Mean interval width / prior width")
        entries = {k:next(r for r in uniform if r["method"]==k) for k in METHODS}
        counts = " / ".join(str(entries[k]["n"]) for k in METHODS)
        failed = sum(entries[k]["primary_failed"] for k in METHODS)
        low = sum(entries[k]["low_ess"] for k in METHODS)
        axes[0,col].set_title(f"{title}\nN by method {counts}, {failed} failed, {low} low ESS",
                              loc="left",fontsize=15,pad=11)
    for ax in axes.flat:
        ax.set_ylim(len(keys)-0.45,-0.55)
        ax.set_yticks(y,labels=labels,fontsize=10)
        ax.grid(axis="x",color="#E5E9EE",lw=0.7)
        ax.tick_params(axis="x",labelsize=10)
    for row in (0,1,2,3):
        if row==2:
            span=max(abs(t) for c in range(2) for t in axes[row,c].get_xlim())
            for c in range(2):
                axes[row,c].set_xlim(-span,span)
    fig.text(0.09,0.973,"A4  Independent injection diagnostics",fontsize=23)
    fig.legend(handles=[*legend_methods(METHODS),
                        Line2D([],[],marker="o",color=TRUTH,ls="",label=r"68\% width"),
                        Line2D([],[],marker="o",color=TRUTH,markerfacecolor="none",ls="",label=r"95\% width")],
               loc="upper left",bbox_to_anchor=(0.082,0.962),ncol=5,frameon=False,fontsize=11.8)
    fig.text(0.09,0.025,r"Coverage bars: exact 95\% binomial intervals. Figures use the uniform-budget campaign.",fontsize=11)
    fig.subplots_adjust(left=0.17,right=0.97,top=0.895,bottom=0.057,hspace=0.31,wspace=0.14)
    write_figure(fig,out,"A4_bias_coverage")


def spectrum_bands(frequency, theta, weights):
    # Retain the original joint rows throughout evaluation.
    result = np.empty((3,5,len(frequency)))
    for start in range(0,len(frequency),32):
        block = frequency[start:start+32]
        spectra = spectrum_components(block[None,:],theta.T[:,:,None])
        require(np.isfinite(spectra).all() and np.all(spectra > 0), "Invalid component spectrum")
        for j, component in enumerate(spectra):
            for k, x in enumerate(component.T):
                result[j,:,start+k] = weighted_quantile(x,weights)
    require(np.all(np.diff(result,axis=1)>=0), "Reversed credible band")
    return result


def a5(out, config, pairs, bands, truth, bounds):
    f = np.unique(np.r_[np.geomspace(*config["spectrum_grid_hz"],config["spectrum_grid_points"]),
                         10**truth[-1],np.array(list(bands.values())).ravel()])
    x = f*1000
    swpeak = float(1000*10**truth[-1])
    injected = spectrum_components(f,truth)
    rng = np.random.default_rng(config["prior_spectrum_seed"])
    n = config["prior_spectrum_draws"]
    prior = spectrum_bands(f,rng.uniform(bounds[:,0],bounds[:,1],size=(n,len(bounds))),np.full(n,1/n))
    fig, axes = plt.subplots(4,2,figsize=(12.4,13.8),gridspec_kw={"height_ratios":[1,1,1,0.84]})
    component_keys = ("GB","AST","SW")
    pretty = ("Galactic envelope","Astrophysical background","Sound-wave background")
    rows = []
    for col, (label, methods) in enumerate(pairs.items()):
        estimates = {key:spectrum_bands(f,theta,weight) for key,(theta,weight) in methods.items()}
        for index,row in enumerate(axes[:,col]):
            component = min(index,2)
            reference = injected[component]
            detail = index == 3
            scale = reference if detail else 1
            span = bands[label]
            row.set_yscale("log")
            row.set_xlim(*(config["peak_zoom_millihz"] if index==3 else x[[0,-1]]))
            row.axvspan(x[0],span[0]*1000,color=EXTRAP,alpha=0.53,zorder=0)
            row.axvspan(span[1]*1000,x[-1],color=EXTRAP,alpha=0.53,zorder=0)
            for boundary in span:
                row.axvline(boundary*1000,color="#697482",lw=0.75,ls=":",zorder=1)
            if component == 2:
                if not detail:
                    row.fill_between(x,prior[2,0],prior[2,-1],color="#8D95A3",alpha=0.22,zorder=1)
                row.axvline(swpeak,color=TRUTH,lw=0.85,ls="--",zorder=5)
            for key, c in estimates.items():
                low95,low68,med,high68,high95 = c[component]
                row.fill_between(x,low95/scale,high95/scale,color=COLORS[key],alpha=0.12,lw=0)
                row.fill_between(x,low68/scale,high68/scale,color=COLORS[key],alpha=0.25,lw=0)
                row.plot(x,med/scale,color=COLORS[key],lw=1.55,zorder=4)
                if index!=3:
                    for i, hz in enumerate(f):
                        rows.append(dict(scenario=label,method=key,component=component_keys[component],frequency_hz=hz,
                                         observed_band=span[0]<=hz<=span[1],injection=reference[i],
                                         q025=low95[i],q16=low68[i],median=med[i],q84=high68[i],q975=high95[i],
                                         prior_q025=prior[component,0,i],prior_q975=prior[component,-1,i]))
            row.plot(x,reference/scale,color=TRUTH,ls="--",lw=1.3,zorder=6)
            row.grid(axis="y",color="#E5E9EE",lw=0.7)
            row.set_title(pretty[component] if index!=3 else "Sound-wave peak detail",loc="left",fontsize=12.5,pad=5)
            if col==0:
                row.set_ylabel(r"$\Omega_{\rm SW}/\Omega_{\rm SW}^{\rm inj}$" if detail
                               else fr"$\Omega_{{\rm {component_keys[component]}}}(f)$")
            if index==3:
                row.set_xlabel(r"Frequency (mHz)")
        for index,row in enumerate(axes[:,col]):
            component = min(index,2)
            use = (x >= row.get_xlim()[0]) & (x <= row.get_xlim()[1])
            values = [injected[component,use],*(a[component,[0,4]][:,use].ravel() for a in estimates.values())]
            if index == 2:
                values.append(prior[2,[0,4]][:,use].ravel())
            if index == 3:
                values = [np.ones(int(use.sum())), *[
                    (a[2,[0,4]][:,use] / injected[2,use]).ravel() for a in estimates.values()
                ]]
            lo,hi = min(np.min(v) for v in values),max(np.max(v) for v in values)
            row.set_ylim(lo/1.45,hi*1.45)
    for row in axes:
        lo = min(ax.get_ylim()[0] for ax in row)
        hi = max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set_ylim(lo,hi)
    fig.text(0.095,0.968,"A5  Component spectrum recovery",fontsize=23)
    fig.legend(handles=[*legend_methods(),Line2D([],[],color=TRUTH,ls="--",label="Injection"),
                        Patch(facecolor="#8D95A3",alpha=0.22,label=r"Sound-wave prior 95\%"),
                        Patch(facecolor=EXTRAP,alpha=0.53,label="Outside fitted band")],
               loc="upper left",bbox_to_anchor=(0.086,0.955),ncol=5,frameon=False,fontsize=11.5)
    fig.text(0.095,0.898,"Four days / P3.5 population observation",fontsize=15)
    fig.text(0.557,0.898,"Eight days / expanded-00 population observation",fontsize=15)
    fig.text(0.095,0.028,r"Dark and light bands show pointwise 68\% and 95\% posterior intervals. Vertical dashes mark the injected peak.",fontsize=10.7)
    fig.subplots_adjust(left=0.097,right=0.984,top=0.868,bottom=0.090,hspace=0.33,wspace=0.18)
    csv_write(out/"a5_component_spectra.csv",rows)
    write_figure(fig,out,"A5_component_spectrum_recovery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    mpl.rcParams.update({"text.usetex":True,"font.family":"serif","font.serif":["Computer Modern Roman"],
                         "font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":14,"axes.labelsize":13,"axes.linewidth":0.75})
    config = read_json(CONFIG)
    metadata = read_json(PARAMETERS)["parameters"]
    keys = [x["name"] for x in metadata]
    compact = [f"${p['paper_symbol']}$" for p in metadata]
    labels = [r"$N_{\rm acc}\ (\mathrm{fm\ s}^{-2}/\sqrt{\mathrm{Hz}})$",
              r"$\delta x\ (\mathrm{pm}/\sqrt{\mathrm{Hz}})$",*compact[2:]]
    base,pairs,bands,fit_inputs,refs = load_pair(config,keys)
    truth,bounds = base["injection_code"],base["prior_bounds_code"]
    np.testing.assert_array_equal(truth,[x["injection_code"] for x in metadata])
    np.testing.assert_array_equal(bounds,[x["prior_bounds_code"] for x in metadata])
    p36_path = ROUTE/"p3.6-independent-injections/verification.json"
    audit_path = ROUTE/"p3.6-follow-up/seed-audit/verification.json"
    p36,audit = map(read_json,(p36_path,audit_path))
    checked(p36_path,audit["old_summary_sha256"])
    require(p36["unique_complete_pairs"]==28 and audit["passed"]==audit["scheduled"]==6,"P3.6 acceptance missing")
    original_csv = checked(p36_path.parent/"posterior-diagnostics.csv",p36["artifacts_sha256"]["posterior-diagnostics.csv"])
    mixed_csv = checked(audit_path.parent/"mixed-budget-posterior-diagnostics.csv",audit["mixed_budget_csv_sha256"])
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    limits = a3(out,config,pairs["four_day"],keys,labels,truth,bounds)
    stats = coverage_rows(p36,audit,keys,np.diff(bounds,axis=1)[:,0])
    verify_coverage_inputs(stats,original_csv,mixed_csv)
    a4(out,stats,keys,compact)
    a5(out,config,pairs,bands,truth,bounds)
    refs.extend([p36_path,audit_path,original_csv,mixed_csv,PARAMETERS])
    report = {
        "status":"pass_p3_7_numerical_and_figure_build","reference_revision":config["reference_revision"],
        "config_sha256":digest(CONFIG),"implementation_sha256":digest(Path(__file__)),
        "matplotlib":mpl.__version__,"corner":corner.__version__,"numpy":np.__version__,
        "python":platform.python_version(),"text_renderer":"LaTeX Computer Modern",
        "parameter_order":keys,"injection_code":truth.tolist(),"prior_bounds_code":bounds.tolist(),
        "a3_common_plot_limits":limits,"fit_inputs":fit_inputs,"fitted_bands_hz":bands,
        "a4_independent_pairs":p36["unique_complete_pairs"],"a4_completed_sampler_runs":p36["completed_sampling_runs"],
        "a4_follow_up_seed_checks_passed":audit["passed"],
        "a5_band_kind":"central pointwise credible intervals from weighted joint samples",
        "inputs_sha256":{str(p.relative_to(ROOT)):digest(p) for p in refs},
        "artifacts":{p.name:{"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(out.iterdir())},
    }
    (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"PASS: {out}",flush=True)


if __name__=="__main__":
    main()
