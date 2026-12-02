#!/usr/bin/env python3
"""Estimate Monte Carlo resolution and diagnose the two official TDC II releases."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from verify_tdcii_p2_pilot import ROOT, file_digest, read
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window

ROUTE = ROOT/"configs/research/route-a"
RESULTS = ROOT/"results/research/route-a"
CONFIG = ROUTE/"tdcii-p3-higher-order.json"
COMPONENTS = ("XYZ","foreground","noise","sgwb")


def variance_deficit(gaussian, population, weights, analytic_gaussian_variance):
    def variance(x):
        n = weights.shape[1]
        return (n/(n-1)) * (weights @ (x*x) - (weights @ x)**2)
    return (variance(gaussian)-variance(population))/analytic_gaussian_variance


def precision(cfg, analytic, ensemble):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    positions, points = analytic["positions"], analytic["points"]
    theta, ids = ensemble["theta"], ensemble["realization_id"]
    np.testing.assert_array_equal(theta, analytic["theta"])
    tables = {k:[] for k in ("foreground_complex_power","total_complex_power","total_whitened_real_power")}
    for point,whiten in enumerate(analytic["whiten"]):
        pairs = {}
        for law in ("G","P"):
            fg,total = [ensemble[key][point][:,:,positions,:].reshape(len(ids),-1) for key in (
                "foreground_"+law+"_fft_xyz",law+"_fft_xyz")]
            y = np.concatenate((total.real,total.imag),axis=1)
            pairs[law] = np.abs(fg)**2,np.abs(total)**2,(y @ whiten.T)**2
        for i,key in enumerate(tables):
            tables[key].append((pairs["G"][i],pairs["P"][i]))
    point_weights = np.full((1,len(ids)),1/len(ids))
    bootstrap_weights = [rng.multinomial(len(ids),point_weights[0],size=cfg["bootstrap_replicates"])/len(ids)
                         for _ in points]
    metrics, arrays, max_t = {}, {}, np.zeros(cfg["bootstrap_replicates"])
    for key,pairs in tables.items():
        denominators = analytic[key+"_gaussian_power_variance"]
        if not np.isfinite(denominators).all() or np.any(denominators<=0):
            raise ValueError(f"Invalid fixed analytic variance: {key}")
        estimates = np.array([variance_deficit(g,p,point_weights,d)[0] for (g,p),d in zip(pairs,denominators)])
        bs = np.stack([variance_deficit(g,p,w,d) for (g,p),w,d in zip(pairs,bootstrap_weights,denominators)],axis=1)
        if not np.isfinite(bs).all():
            raise ValueError(f"Nonfinite paired bootstrap statistic: {key}")
        error = np.std(bs,axis=0,ddof=1)
        if not np.all(error>0):
            raise ValueError(f"Invalid bootstrap standard error: {key}")
        max_t = np.maximum(max_t,(np.abs(bs-estimates)/error).max(axis=(1,2)))
        arrays[key+"_estimate"] = estimates
        arrays[key+"_mcse"] = error
    mult = float(np.quantile(max_t,cfg["bootstrap_family_confidence"]))
    for key in tables:
        est,se = arrays[key+"_estimate"],arrays[key+"_mcse"]
        expected = analytic[key][0,0,0]
        half = mult*se
        arrays[key+"_expected"] = expected
        arrays[key+"_simultaneous_half_width"] = half
        metrics[key] = {"tests":est.size, "intervals_excluding_zero":int((np.abs(est)>half).sum()),
                        "reference_outside_intervals":int((np.abs(est-expected)>half).sum()),
                        "half_width_min":float(half.min()),"half_width_median":float(np.median(half)),
                        "half_width_max":float(half.max()),
                        "analytic_effect_larger_than_interval_half_width":int((expected>half).sum())}
    return {"realizations_per_point":len(ids),"points":points.tolist(),
            "family_confidence":cfg["bootstrap_family_confidence"],"max_t_multiplier":mult,
            "estimator":"paired difference of sample power variances divided by fixed analytic G power variance",
            "summary":metrics,"resolution_role":"report measured sensitivity with unresolved effects; no posterior claim"}, arrays


def band_matrices(fft,q,frequency,ranges):
    csd = fft.conj()[..., :, None]*fft[...,None,:]/q
    return np.stack([csd[..., (frequency>=a)&(frequency<b),:,:].mean(axis=-3) for a,b in ranges],axis=-3)


def describe(psd):
    auto = np.diagonal(psd,axis1=-2,axis2=-1).real
    norm = np.sqrt(auto[..., :,None]*auto[...,None,:])
    return {"auto_xyz":auto.tolist(),"cross_real_xyz":psd.real.tolist(),"cross_imag_xyz":psd.imag.tolist(),
            "band_averaged_coherence_magnitude":(np.abs(psd)/norm).tolist(),"trace":auto.sum(axis=-1).tolist()}


def official(cfg,fixture,ensemble,manifest):
    contract = read(ROOT/"configs/research/shared/tdcii-p1-input-contract.json")
    windows = read(ROOT/"configs/research/shared/tdcii-observation-windows.json")
    detector = read(ROOT/"configs/research/shared/tdcii-detector-contract.json")
    layout = tdcii_window(windows,cfg["preset"],detector["static_fd"]["nominal_arm_length_m"],299792458)
    frequency = fixture["frequency"]
    q = fixture["fft_psd_factor"].item()
    np.testing.assert_array_equal(frequency,layout["frequency_grid_hz"][layout["rfft_bin_indices"]])
    ranges = read(ROUTE/"tdcii-p2-ensemble.json")["bands_hz"]
    i = int(np.flatnonzero(fixture["points"]=="box_midpoint")[0])
    components = ensemble["common_component_fft_xyz"][i]
    reference = np.array([band_matrices(fft,q,frequency,ranges).mean(axis=0) for fft in (
        ensemble["P_fft_xyz"][i],ensemble["foreground_P_fft_xyz"][i],
        components[:,:2].sum(axis=1),components[:,2:].sum(axis=1))])
    traces = reference.trace(axis1=-2,axis2=-1).real
    dt,count = layout["cadence_s"],layout["raw_samples_per_segment"]
    geometries = fixture["official_geometries"].tolist()
    np.testing.assert_array_equal(fixture["official_components"],COMPONENTS)
    results = {}
    for j,key in enumerate(geometries):
        entry = contract["configurations"][key]
        path = ROOT/contract["data_roots"]["local_"+entry["product_root"]]/entry["tdcii_product"]
        sha = file_digest(path)
        if sha != manifest["official_diagnostics"]["releases"][key]["sha256"]:
            raise ValueError(f"Changed release SHA-256: {key}")
        with h5py.File(path,"r") as data:
            params = {}
            def capture(name,node):
                if isinstance(node,h5py.Dataset):
                    params[name] = np.asarray(node[()]).tolist()
            data["data/parameters"].visititems(capture)
            diagnostics = []
            for offset in cfg["official_window_offsets_days"]:
                starts = layout["raw_start_indices"]+offset*86400//dt
                for k in starts:
                    np.testing.assert_array_equal(data["data/time"][k:k+count],np.arange(k,k+count)*dt)
                spectra = [tdcii_spectra(np.stack([data["data/"+component][:,k:k+count].T for k in starts]), layout)
                           for component in COMPONENTS]
                fft = np.array([v.fft_xyz for v in spectra])
                closure = float(np.max(np.abs(fft[0]-fft[1:].sum(axis=0)))/np.max(np.abs(fft[0])))
                if closure>cfg["official_closure_tolerance"]:
                    raise ValueError(f"Component closure failed: {key} day {offset}")
                if offset==0:
                    np.testing.assert_array_equal(fft,fixture["official_fft_xyz"][j])
                psd = band_matrices(fft,q,frequency,ranges)
                trace = psd.trace(axis1=-2,axis2=-1).real
                diagnostics.append({"offset_days":offset,"day_start_tcb_s":(starts*dt).tolist(),
                                    "closure_relative_peak":closure,
                                    "band_psd":{name:describe(x) for name,x in zip(COMPONENTS,psd)},
                                    "trace_over_controlled_midpoint_mean":(trace/traces).tolist(),
                                    "total_trace_cross_component_fraction":((trace[0]-trace[1:].sum(axis=0))/trace[0]).tolist()})
        results[key] = {"product":path.name,"sha256":sha,"true_metadata_source":"data/parameters",
                       "release_parameters":params,"synthetic_ten_parameter_truth":None,"windows":diagnostics}
    return {"status":"pass_official_descriptive_diagnostics","releases":results,"bands_hz":ranges,
            "trace_ratio_component_order":COMPONENTS,
            "ratio_denominator":"two-day controlled P at box_midpoint, averaged over realizations per day; released inputs differ",
            "ratio_sgwb_control_scope":"controlled AST plus sound wave versus official AST only",
            "recurring_windows_are_independent_realizations":False,
            "controlled_midpoint_mean_trace":traces.tolist()}


def run(args):
    start = perf_counter()
    cfg, analytic_report = read(CONFIG),read(args.analytic_report)
    gates = analytic_report.get("convergence", {})
    families = {"foreground_complex_power","total_complex_power","total_whitened_real_power"}
    comparisons = {
        "registered_vs_expanded_joint", "source_final_step", "guard_final_step",
        "radius_only_at_registered_population", "source_expansion_at_registered_guard",
        "guard_expansion_at_registered_source_fraction", "radius_expansion_at_widest_guard_full_source_fraction",
    }
    if (analytic_report.get("status") != "pass_higher_order_convergence" or set(gates) != families
            or any(set(group) != comparisons or any(check.get("pass") is not True for check in group.values())
                   for group in gates.values())):
        raise SystemExit("P3-TDCII.5: analytic convergence did not pass all required checks")
    manifest = read(RESULTS/"p2-tdcii-handoff/verification.json")
    if (file_digest(CONFIG)!=analytic_report["configuration_sha256"]
            or file_digest(args.analytic)!=analytic_report["artifact_sha256"]
            or file_digest(args.fixture)!=manifest["archive"]["sha256"]
            or file_digest(args.ensemble)!=manifest["parent_input_sha256"]["ensemble"]):
        raise ValueError("Unregistered analytic or observation input")
    with np.load(args.fixture,allow_pickle=False) as f, np.load(args.ensemble,allow_pickle=False) as e,             np.load(args.analytic,allow_pickle=False) as a:
        needed = ("theta","realization_id","G_fft_xyz","P_fft_xyz","foreground_G_fft_xyz","foreground_P_fft_xyz",
                  "common_component_fft_xyz")
        ensemble = {k:e[k] for k in needed}
        higher_order, arrays = precision(cfg,a,ensemble)
        releases = official(cfg,f,ensemble,manifest)
        arrays.update(points=a["points"],positions=a["positions"])
    with args.precision_archive.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    report = {"status":"pass_diagnostics_with_reported_resolution",
              "analytic_convergence_status":analytic_report["status"],"configuration_sha256":file_digest(CONFIG),
              "analytic_report_sha256":file_digest(args.analytic_report),
              "code_sha256":file_digest(Path(__file__).resolve()),"analytic_artifact_sha256":file_digest(args.analytic),
              "precision_archive_sha256":file_digest(args.precision_archive),
              "precision":higher_order,"official":releases,"wall_seconds":perf_counter()-start}
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(report["status"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","ensemble","analytic","analytic-report","precision-archive","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
