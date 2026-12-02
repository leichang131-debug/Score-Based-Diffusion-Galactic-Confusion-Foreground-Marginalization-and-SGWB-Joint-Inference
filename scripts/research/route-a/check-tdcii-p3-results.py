#!/usr/bin/env python3
"""Check plot artifacts and source-table integrity before P3.7 acceptance."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from pilot_inputs import ROOT, digest, read_json, require


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run(root,output):
    report = read_json(root/"verification.json")
    require(report["status"]=="pass_p3_tdcii_7_scoped_pilot_figures","Unexpected P3.7 rendering status")
    require(digest(ROOT/"configs/research/route-a/tdcii-p3-results.json")==report["config_sha256"],
            "Figure configuration differs from manifest")
    require(digest(Path(__file__).with_name("plot-tdcii-p3-results.py"))==report["script_sha256"],
            "Figure generator differs from manifest")
    for filename,meta in report["outputs"].items():
        path = root/filename
        require(path.stat().st_size==meta["bytes"] and digest(path)==meta["sha256"],f"Changed product: {filename}")
    rendered = {}
    for stem in report["figures"]:
        pdf = subprocess.check_output(["pdfinfo",str(root/(stem+".pdf"))],text=True)
        pages = int(re.search(r"^Pages:\s+(\d+)",pdf,re.MULTILINE).group(1))
        paths = sorted(root.glob(stem+"*.png"))
        require(pages==len(paths)==(3 if stem.startswith("A3") else 1),f"Wrong page count for {stem}")
        sizes = []
        for path in paths:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                require(min(image.size)>900,f"Insufficient PNG resolution: {path}")
                sizes.append(list(image.size))
        rendered[stem] = {"pdf_pages":pages,"png_sizes":sizes}
    with np.load(root/"a1_spectral_inputs.npz",allow_pickle=False) as a:
        ref,mean,sem = (a[k] for k in ("reference_psd","mean_psd","mean_mcse"))
        require(ref.shape==mean.shape==sem.shape==(5,395) and np.isfinite(mean).all()
                and np.all(ref>0) and np.all(sem>0),"Invalid A1 spectral data")
        require(np.all(a["realization_q16"]<=a["realization_q84"]),"Reversed A1 bands")
        source_error = float(np.max(np.abs(a["source_relative_residual"])))
        require(source_error<1e-10,"Source calibration drifted in A1")
        psd_summary = {name:float(row) for name,row in zip(a["component_names"],
                        np.median(np.abs(mean/ref-1),axis=1),strict=True)}
    with np.load(root/"a2_diagnostic_inputs.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["probe_positions"],[0,1,197,198,394])
        require(a["reference_correlation"].shape==(60,60),"Wrong A2 covariance shape")
        for law in ("G","P"):
            require(a[law+"_map_log_power"].shape==(2,395) and len(a[law+"_qq_observed"])==128*60
                    and np.all(np.diff(a[law+"_qq_observed"])>=0)
                    and np.all(np.diff(a[law+"_tail_fraction"])<=0),"Invalid A2 diagnostics")
    a3,a4 = [read_csv(root/name) for name in ("a3_posterior_quantiles.csv","a4_injection_intervals.csv")]
    for rows,count in ((a3,60),(a4,180)):
        require(len(rows)==count,"Missing posterior table entries")
        for row in rows:
            q = [float(row[k]) for k in ("q025","q16","q50","q84","q975")]
            require(np.isfinite(q).all() and np.all(np.diff(q)>=0),"Invalid posterior interval")
    require(len({(row["observation"],row["experiment"],row["parameter"]) for row in a4})==180,
            "Duplicate A4 data binding")
    with np.load(root/"a5_spectrum_bands.npz",allow_pickle=False) as a:
        f,band = a["frequency_hz"],a["analysis_band_hz"]
        require(report["injected_sound_wave_peak_hz"]>band[-1],"Changed band-edge interpretation")
        median_error = {}
        inside = (f>=band[0])&(f<=band[-1])
        for eid in ("E1","E2","E3","E4","prior_bands"):
            curves = a[eid]
            require(curves.shape==(3,5,len(f)) and np.isfinite(curves).all()
                    and np.all(curves>0) and np.all(np.diff(curves,axis=1)>=0),"Invalid A5 band")
            if eid!="prior_bands":
                log_err = np.abs(np.log10(curves[:,2,inside]/a["injected_spectra"][:,inside]))
                median_error[eid] = np.median(log_err,axis=1).tolist()
    result = {"status":"pass_p3_tdcii_7_pilot_artifact_readback","manifest_sha256":digest(root/"verification.json"),
              "checker_sha256":digest(Path(__file__)),"formats":rendered,
              "a1_source_max_relative_power_residual":source_error,"a1_median_abs_psd_ratio_deviation":psd_summary,
              "a3_parameter_rows":len(a3),"a4_injection_interval_rows":len(a4),
              "a5_median_abs_log10_ratio_inside_retained_frequency_band":median_error,
              "a5_component_order":["GB","AST","SW"]}
    with output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(result["status"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.input,args.output)
