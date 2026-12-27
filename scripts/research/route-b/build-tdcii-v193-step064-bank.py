#!/usr/bin/env python3
"""Extend the accepted 06.3 dense bank with the five frozen development centers."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import shutil
import runpy
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power
from tdcii_v193_step062_gaussian import DenseGaussian


CFG = Path("configs/research/route-b/v193-step064/protocol.json")
FREEZE = Path("results/research/route-b/v193-step064/input-freeze.json")
PREVIOUS = Path("results/research/route-b/v193-step063")
KERNEL = Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
REFERENCE = Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as src:
        return file_digest(src,"sha256").hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def require_identity(cfg,freeze,protocol,source_bank,parent_bank):
    context = read(freeze)
    require(context["passed"] and context["protocol_sha256"]==digest(protocol),"Unregistered development inputs")
    for path,expected in cfg["pinned_repository_sha256"].items():
        require(digest(path)==expected,f"Frozen input changed: {path}")
    s,d = source_bank/"source-bank.json",parent_bank/"covariance-bank.json"
    require(digest(s)==digest(PREVIOUS/s.name) and digest(d)==digest(PREVIOUS/d.name),
            "Local source or D bank differs from accepted 06.3")
    src, matrices = read(s), read(d)
    require(src["source_ids_sha256"]==matrices["source_ids_sha256"]==cfg["foreground"]["source_ids_sha256"]
            and matrices["foreground_moments_receipt_sha256"]==digest(s)
            and src["source_count"]==cfg["foreground"]["source_ids_count"],
            "Invalid physical source provenance")
    return src,matrices


def prepare(protocol,freeze,source_bank,parent_bank,out):
    begin = perf_counter()
    cfg = read(protocol)
    source,parent = require_identity(cfg,freeze,protocol,source_bank,parent_bank)
    moments = []
    for row in source["moments"]:
        path = source_bank/row["file"]
        require(digest(path)==row["sha256"],"Frozen physical band matrix changed")
        moments.append(np.load(path,mmap_mode="r",allow_pickle=False))
    table, kernel = load(SPECTRA),load(KERNEL)
    bins_spec = cfg["layout"]["full_fft_bin_inclusive"]
    full = np.arange(bins_spec[0],bins_spec[1]+1)
    d = cfg["layout"]["full_real_dimension"]
    slots = np.arange(d).reshape(2,len(full),6)
    selectors = {x["id"]:slots[:,np.array(x["fft_bins"])-full[0]].ravel() for x in cfg["windows"]}
    nraw,nfft,dt = (cfg["layout"][k] for k in ("raw_samples_per_day","fft_samples","cadence_s"))
    hubble = float(table["hubble_si"])
    spectral = runpy.run_path(str(REFERENCE))["dense_band_periodic"]
    out.mkdir(exist_ok=False,parents=True)
    rows = []
    for i,point in enumerate(cfg["centers"]):
        mark = perf_counter()
        theta = np.asarray(point["theta"],dtype=float)
        location = out/f"cov-{i:02d}.npy"
        psd = stationary_component_psds(table,theta,hubble)
        weights = target_band_power(kernel["band_edges_hz"],theta[2:6],hubble,
                                    float(kernel["reference_frequency_hz"]),
                                    order=int(kernel["quadrature_order"]))[kernel["populated_band_indices"]]
        weights = weights/kernel["uncut_catalogue_power"]
        if point["role"]!="validation":
            original = parent["nodes"][point["parent_index"]]
            path = parent_bank/original["file"]
            require(digest(path)==original["sha256"] and original["theta"]==point["theta"]
                    and original["foreground_band_weights"]==weights.tolist(),
                    "Inherited center, band scaling or covariance changed")
            try:
                location.hardlink_to(path)
            except OSError:
                shutil.copyfile(path,location)
            covariance = np.load(location,mmap_mode="r",allow_pickle=False)
        else:
            assemble = sum(psd.values()).conj()/(2*dt)
            require(not np.any(assemble[[0,-1]]),"Nonzero DC or Nyquist component")
            covariance = spectral(assemble,nraw,nfft,full)
            for weight,moment in zip(weights,moments,strict=True):
                covariance += weight*moment
            covariance = (covariance+covariance.T)*.5
            np.save(location,covariance,allow_pickle=False)
        check = {}
        for key,idx in selectors.items():
            matrix = covariance if len(idx)==d else covariance[np.ix_(idx,idx)]
            factor = DenseGaussian.factor(matrix)
            check[key] = {"dimension":len(idx),"logdet":factor.logdet,"min_equilibrated_cholesky_diagonal":float(factor.lower.diagonal().min())}
        rows.append({"index":i,"id":point["id"],"role":point["role"],"theta":point["theta"],
                     "file":location.name,"sha256":digest(location),"foreground_band_weights":weights.tolist(),
                     "selectors":check,"wall_seconds":perf_counter()-mark})
        print(f"06.4 dense D {i+1}/{len(cfg['centers'])}: {point['id']}",flush=True)
    result = {"protocol_sha256":digest(protocol),"input_freeze_sha256":digest(freeze),
              "parent_covariance_bank_sha256":digest(parent_bank/"covariance-bank.json"),
              "foreground_moments_receipt_sha256":digest(source_bank/"source-bank.json"),
              "implementation_sha256":digest(Path(__file__)),"matrix_dimension":d,
              "fft_bins":full.tolist(),"foreground_band_indices":kernel["populated_band_indices"].tolist(),
              "nodes":rows,"source_count":source["source_count"],"source_ids_sha256":source["source_ids_sha256"],
              "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
              "passed":True,"wall_seconds":perf_counter()-begin}
    tmp = out/"covariance-bank.json.part"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.rename(out/"covariance-bank.json")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=CFG)
    cli.add_argument("--freeze",type=Path,default=FREEZE)
    cli.add_argument("--source-bank",type=Path,required=True)
    cli.add_argument("--parent-bank",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    prepare(args.protocol,args.freeze,args.source_bank,args.parent_bank,args.out)


if __name__=="__main__":
    main()
