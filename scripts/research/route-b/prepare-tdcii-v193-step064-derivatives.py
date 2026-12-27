#!/usr/bin/env python3
"""Precompute exact finite-window covariance perturbations for a fixed-y score audit."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power


CFG = Path("configs/research/route-b/v193-step064/protocol.json")
S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
KERNEL = R/"p66-tdcii-lc57/kernel/kernel.npz"
SPECTRA = R/"v193-step0603/spectral-tables.npz"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def load(path):
    with np.load(path,allow_pickle=False) as bank:
        return dict(bank)


def symmetric(matrix):
    return (matrix+matrix.T)*.5


def compute(protocol,bank_dir,source_dir,output,refined=None):
    begin=perf_counter()
    cfg=read(protocol)
    cov=read(bank_dir/"covariance-bank.json")
    src=read(source_dir/"source-bank.json")
    require(cov["protocol_sha256"]==digest(protocol) and
            cov["foreground_moments_receipt_sha256"]==digest(source_dir/"source-bank.json"),
            "D and foreground moments are not bound to the frozen bank")
    base = runpy.run_path(str(S/"measure-tdcii-v193-step063-information.py"))
    reference = runpy.run_path(str(S/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    table,kernel=load(SPECTRA),load(KERNEL)
    hubble=float(table["hubble_si"])
    layout=cfg["layout"]
    first,last=layout["full_fft_bin_inclusive"]
    bins=np.arange(first,last+1)
    d=len(bins)*12
    indices=np.arange(d).reshape(2,len(bins),6)
    selection={row["id"]:indices[:,np.asarray(row["fft_bins"])-first].ravel() for row in cfg["windows"]}
    nraw,nfft,dt=(layout[x] for x in ("raw_samples_per_day","fft_samples","cadence_s"))
    weights=kernel["populated_band_indices"]
    planes=[]
    for row in src["moments"]:
        path=source_dir/row["file"]
        require(digest(path)==row["sha256"],"Registered moment plane changed")
        planes.append(np.load(path,mmap_mode="r",allow_pickle=False))
    plan=cfg["derivatives"]
    directions=np.asarray(plan["directions"])
    steps=np.asarray(plan["relative_step_sizes"])
    if refined is not None:
        stencil=read(refined)
        require(stencil["protocol_sha256"]==digest(protocol) and stencil["original_two_prior_scaled_steps"]==steps.tolist(),
                "Derivative stencil refinement is not bound to the original steps")
        steps=np.asarray(stencil["refined_two_prior_scaled_steps"])
    multipliers=np.r_[0.,steps,-steps]
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    def deposit(psd):
        return reference(psd.conj()/(2*dt),nraw,nfft,bins)
    def weighted(coefficients):
        matrix=np.zeros((d,d))
        for coeff,plane in zip(coefficients,planes,strict=True):
            if coeff:
                matrix+=coeff*plane
        return matrix
    def band_ratios(theta):
        return target_band_power(kernel["band_edges_hz"],theta[2:6],hubble,
                                 float(kernel["reference_frequency_hz"]),order=int(kernel["quadrature_order"]))[weights]/kernel["uncut_catalogue_power"]
    for center in plan["physical_centers"]:
        node=next(row for row in cov["nodes"] if row["id"]==center)
        theta=np.asarray(node["theta"])
        stationary, derivative=base["stationary_derivatives"](table,theta,hubble)
        gal,gal_derivative,error=base["galaxy_ratios"](kernel,theta,hubble)
        require(error<=cfg["acceptance"]["moment_relative_max"],"Foreground derivative factors changed")
        for j,direction in enumerate(directions):
            name=plan["direction_labels"][j]
            gaussian_names=[k for k,cols in (("ACC",[0]),("OMS",[1]),("AST",[6,7]),("SW",[8,9]))
                            if np.any(direction[cols])]
            contributions=[direction[k]*derivative[k] for k in derivative if direction[k]]
            matrix = weighted(direction[2:6]@gal_derivative)
            if contributions:
                matrix += deposit(sum(contributions))
            stem=f"{center}__{name}"
            files={}
            for k,step in enumerate(multipliers):
                if step==0.:
                    value=matrix
                    label="derivative"
                else:
                    changed=theta+step*direction
                    priors=np.asarray(cfg["prior_bounds"])
                    require(np.all(changed>=priors[:,0]) and np.all(changed<=priors[:,1]),
                            "Physical derivative stencil leaves the frozen prior")
                    value=weighted(band_ratios(changed)-gal) if np.any(direction[2:6]) else np.zeros_like(matrix)
                    if gaussian_names:
                        altered=stationary_component_psds(table,changed,hubble)
                        value += deposit(sum(altered[key]-stationary[key] for key in gaussian_names))
                    label=f"step-{k}"
                path=output/f"{stem}__{label}.npy"
                np.save(path,symmetric(value),allow_pickle=False)
                files[label]={"file":path.name,"sha256":digest(path),"u":float(step)}
            rows.append({"center":center,"direction_label":name,"direction":direction.tolist(),
                         "base_node":node["index"],"files":files})
            print(f"06.4 physical covariance score stencil {center} {name}",flush=True)
    report={"protocol_sha256":digest(protocol),"covariance_bank_sha256":digest(bank_dir/"covariance-bank.json"),
            "source_bank_sha256":digest(source_dir/"source-bank.json"),"producer_sha256":digest(Path(__file__)),
            "refinement_sha256":digest(refined) if refined else None,"relative_step_sizes":steps.tolist(),
            "windows":{key:value.tolist() for key,value in selection.items()},"registered_stencils":rows,
            "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
            "wall_seconds":perf_counter()-begin}
    (output/"derivative-bank.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=CFG)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--sources",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--refinement",type=Path)
    args=p.parse_args()
    compute(args.protocol,args.bank,args.sources,args.out,args.refinement)


if __name__=="__main__":
    main()
