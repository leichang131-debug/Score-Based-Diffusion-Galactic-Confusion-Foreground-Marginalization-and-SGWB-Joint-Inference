#!/usr/bin/env python3
"""Build exact 06.3 D covariances and replay the accepted 06.2 D on the anchor."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power
from tdcii_v193_step062_gaussian import (
    DenseGaussian, FixedHannGaussian, fixed_hann_layout, independent_lu_parts,
    native_algebra_probes,
)


CFG = Path("configs/research/route-b/v193-step063/protocol.json")
FREEZE = Path("results/research/route-b/v193-step063/input-freeze.json")
PREVIOUS = Path("results/research/route-b/v193-step062")
PARENT = Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")
REFERENCE = Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def write(path,values):
    with path.open("x") as stream:
        json.dump(values,stream,indent=2,allow_nan=False)
        stream.write("\n")


def array_id(data,dtype="<f8"):
    return sha256(np.ascontiguousarray(data,dtype=dtype)).hexdigest()


def raw_logpdf(dimension,quad,logdet):
    return (dimension//3)*np.log(6.)-.5*(dimension*np.log(2*np.pi)+logdet+quad)


def common(cfg, freeze, protocol, source_bank):
    check(freeze["passed"] and freeze["protocol_sha256"] == digest(protocol),"Invalid 06.3 freeze")
    for path,key in cfg["pinned_repository_sha256"].items():
        check(digest(path)==key,f"Changed frozen input {path}")
    receipt = read(source_bank/"source-bank.json")
    fg = cfg["foreground"]
    check(receipt["protocol_sha256"] == digest(protocol)
          and receipt["source_count"] == fg["source_ids_count"]
          and receipt["source_ids_sha256"] == fg["source_ids_sha256"],
          "Source bank used a different population or freeze")
    # The 06.0.4 physical entry point authenticates the same filter and band index map.
    _,_,kernel,d,bins,positions,ids,layout,_ = runpy.run_path(str(PARENT))["layout_setup"]()
    check(d==4740 and len(bins)==395 and array_id(ids,"<i8")==fg["source_ids_sha256"],
          "Physical source selector changed")
    specs = receipt["moments"]
    band_indices = np.asarray(kernel["populated_band_indices"],dtype=int)
    check(len(specs)==len(band_indices)==7,"Incomplete foreground moment bank")
    moments = []
    for i, row in enumerate(specs):
        file = source_bank/row["file"]
        check(row["band_index"] in (i,int(band_indices[i])) and digest(file)==row["sha256"],
              "Physical band order or file content changed")
        matrix = np.load(file,mmap_mode="r",allow_pickle=False)
        check(matrix.shape==(d,d) and matrix.dtype==np.float64,"Invalid foreground covariance")
        moments.append(matrix)
    return kernel,bins,layout,band_indices,moments


def bridge(cfg, directory, local_old_anchor=None):
    begin = perf_counter()
    bank = read(directory/"covariance-bank.json")
    p = Path("configs/research/route-b/v193-step062/protocol.json")
    old_cfg = read(p)
    expected = read(PREVIOUS/"covariance-bank.json")["nodes"][26]
    old_numerics = read(PREVIOUS/"independent-verification.json")
    check(bank["nodes"][0]["theta"]==expected["theta"],"Historical 06.2 anchor changed")
    states = old_cfg["inputs"]
    with np.load(states["disclosed_gp"]["archive"],allow_pickle=False) as gp:
        data = gp[states["disclosed_gp"]["key"]]
    with np.load(states["historical_g"]["archive"],allow_pickle=False) as hist:
        values = np.vstack((hist[states["historical_g"]["key"]],data))
    check(values.shape==(66,4740),"Bridge observations do not match the accepted benchmark")
    plan = cfg["action_and_whitening_probes"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([plan["root"],plan["role"]])))
    probes = rng.standard_normal((4740,plan["count"])).reshape(395,2,6,-1).transpose(1,0,2,3).reshape(4740,-1)
    old_matrix = None
    if local_old_anchor:
        check(digest(local_old_anchor)==expected["sha256"],"Archived matrix SHA-256 differs")
        old_matrix = np.load(local_old_anchor,mmap_mode="r",allow_pickle=False)
    limit = cfg["acceptance"]
    indices = np.arange(4740).reshape(2,395,6)
    specs = {w["id"]:np.array(w["fft_bins"],dtype=int) for level in cfg["ladders"] for w in level["windows"]}
    charts = {key:fixed_hann_layout(cfg["layout"]["fft_samples"],bins) for key,bins in specs.items()}
    raw = {}
    outcomes = {}
    for k,node in enumerate(bank["nodes"]):
        row_results = {}
        full = np.load(directory/node["file"],mmap_mode="r",allow_pickle=False)
        for window,bins in specs.items():
            take = indices[:,bins-87,:].ravel()
            d = len(take)
            matrix = full if d==4740 else full[np.ix_(take,take)]
            natural = DenseGaussian.factor(matrix)
            conditioned = FixedHannGaussian.factor(charts[window],matrix)
            observations = values[:,take].T
            q = natural.quad(observations)
            qlu,ldlu = independent_lu_parts(matrix,observations)
            qhann = conditioned.quad(observations)
            density = raw_logpdf(d,q,natural.logdet)
            test = native_algebra_probes(conditioned,matrix,probes[take])
            row = {
                "dimension":d, "raw_hann_jacobian":float(charts[window].window.logabsdet),
                "lu_density_max_abs_nat":float(np.max(np.abs(raw_logpdf(d,qlu,ldlu)-density))),
                "hann_density_max_abs_nat":float(np.max(np.abs(raw_logpdf(d,qhann,conditioned.logdet)-density))),
                "independent_fixed_hann_algebra":test,"selector_hash":array_id(take,"<i8"),
            }
            if k==0:
                with np.load(PREVIOUS/"solver-witness.npz",allow_pickle=False) as archived:
                    expected_density = archived[window+"__dense__logpdf"][26]
                row["prior_06_2_max_abs_nat"] = float(np.max(np.abs(expected_density-density)))
                check(old_numerics["windows"][window]["dense_engineering_reference_passed"],"Missing parent selector")
            row["passed"] = (max(test.values())<=limit["covariance_relative_max"]
                             and max(row["lu_density_max_abs_nat"],row["hann_density_max_abs_nat"],
                                     row.get("prior_06_2_max_abs_nat",0.))<=limit["same_matrix_density_abs_nat_max"])
            tag = f"c{k:02d}__{window}"
            raw[tag+"__quadratic"] = np.stack((q,qlu,qhann))
            raw[tag+"__logdet"] = np.array([natural.logdet,ldlu,conditioned.logdet])
            raw[tag+"__covariance_diagonal"] = matrix.diagonal()
            row_results[window] = row
        outcomes[cfg["centers"][k]["id"]] = row_results
        print(f"06.3 D numerical bridge {k+1}/{len(bank['nodes'])}",flush=True)
    comparison = {"source_node":26,"accepted_matrix_sha256":expected["sha256"],
                  "rebuilt_matrix_sha256":bank["nodes"][0]["sha256"],"local_matrix_checked":old_matrix is not None}
    if old_matrix is not None:
        new = np.load(directory/bank["nodes"][0]["file"],mmap_mode="r",allow_pickle=False)
        diff = np.linalg.norm(new-old_matrix)/np.linalg.norm(old_matrix)
        comparison["relative_frobenius"] = float(diff)
        check(diff<=limit["covariance_relative_max"],"Old anchor covariance differs")
    out = directory/"dense-bridge-witness.npz"
    np.savez_compressed(out,**raw)
    write(directory/"dense-bridge.json",{
        "protocol_sha256":bank["protocol_sha256"],
        "covariance_bank_sha256":digest(directory/"covariance-bank.json"),
        "witness_sha256":digest(out),"observation_sha256":array_id(values),
        "probe_sha256":array_id(probes),"observations":len(values),
        "random_observations_generated":0,"prior_anchor_matrix_comparison":comparison,
        "independent_methods":["natural_equilibrated_cholesky","natural_pivot_lu","fixed_hann_dense_cholesky"],
        "windows":outcomes,"elapsed_seconds":perf_counter()-begin,
        "passed":all(w["passed"] for row in outcomes.values() for w in row.values()),
    })


def build(protocol, freeze_path, source_bank, directory, local_old_anchor):
    start = perf_counter()
    cfg,freeze = read(protocol),read(freeze_path)
    if "geometry" not in cfg or cfg["legacy_sampling"] != freeze["legacy_sampling"]:
        raise ValueError("Scope mismatch for the registered Gaussian reference")
    kernel,bins,layout,band_indices,matrices = common(cfg,freeze,protocol,source_bank)
    output = np.stack(matrices)
    spectra = load(SPECTRA)
    hubble = float(spectra["hubble_si"])
    reference = runpy.run_path(str(REFERENCE))["dense_band_periodic"]
    theta = np.asarray([row["theta"] for row in cfg["centers"]])
    ratio = target_band_power(kernel["band_edges_hz"],theta[:,2:6],hubble,
                              float(kernel["reference_frequency_hz"]),order=int(kernel["quadrature_order"]))
    ratio = ratio[:,band_indices]/kernel["uncut_catalogue_power"]
    nraw,nfft,dt = (layout[k] for k in ("raw_samples_per_day","fft_samples","cadence_s"))
    directory.mkdir(parents=True,exist_ok=False)
    nodes = []
    for index,(point,band_power) in enumerate(zip(theta,ratio,strict=True)):
        mark = perf_counter()
        components = stationary_component_psds(spectra,point,hubble)
        stationary = sum(components.values()).conj()/(2*dt)
        check(not np.any(stationary[[0,-1]]),"Stationary DC or Nyquist changed")
        covariance = reference(stationary,nraw,nfft,bins)
        covariance += np.einsum("b,bij->ij",band_power,output)
        covariance = (covariance+covariance.T)*.5
        check(np.isfinite(covariance).all() and np.all(covariance.diagonal()>0),"Invalid physical covariance")
        path = directory/f"cov-{index:02d}.npy"
        np.save(path,np.ascontiguousarray(covariance),allow_pickle=False)
        nodes.append({"index":index,"id":cfg["centers"][index]["id"],"theta":point.tolist(),
                      "file":path.name,"sha256":digest(path),"foreground_band_weights":band_power.tolist(),
                      "wall_seconds":perf_counter()-mark})
        print(f"06.3 D physical bank {index+1}/{len(theta)}",flush=True)
    del output
    old = read(PREVIOUS/"covariance-bank.json")["nodes"][26]
    result = {
        "protocol_sha256":digest(protocol),"input_freeze_sha256":digest(freeze_path),
        "implementation_sha256":digest(__file__),
        "foreground_moments_receipt_sha256":digest(source_bank/"source-bank.json"),
        "source_count":cfg["foreground"]["source_ids_count"],
        "source_ids_sha256":cfg["foreground"]["source_ids_sha256"],
        "fft_bins":bins.tolist(),"matrix_dimension":4740,"nodes":nodes,
        "foreground_band_indices":band_indices.tolist(),"old_anchor_matrix_match":old["sha256"]==nodes[0]["sha256"],
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
        "wall_seconds":perf_counter()-start,
        "rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
        "threads":{key:os.environ.get(key) for key in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")},
    }
    tmp = directory/"covariance-bank.json.part"
    write(tmp,result)
    tmp.rename(directory/"covariance-bank.json")
    print("06.3 D physical bank ready for independent contraction and information calculations",flush=True)
    bridge(cfg,directory,local_old_anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CFG)
    parser.add_argument("--freeze-receipt",type=Path,default=FREEZE)
    parser.add_argument("--source-bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior-local-anchor",type=Path)
    args = parser.parse_args()
    build(args.protocol,args.freeze_receipt,args.source_bank,args.out,args.prior_local_anchor)


if __name__ == "__main__":
    main()
