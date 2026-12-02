#!/usr/bin/env python3
"""Compare the normalized A likelihoods on the exact E5/E6 probe coordinates."""

import argparse
from hashlib import sha256
import json
import runpy
from pathlib import Path
from time import perf_counter

import bilby
from bilby.core.sampler.dynesty import Dynesty
import numpy as np
from scipy.special import logsumexp

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian


CONFIG = ROOT/"configs/research/route-a/tdcii-p3-diagnostic-fits.json"
EVIDENCE = ROOT/"results/research/route-a"
MATCHED = EVIDENCE/"p3-tdcii-matched/band-csd.npz"
MINIMUM_BRIDGE_ESS = 100
MAXIMUM_BRIDGE_WEIGHT = .05


def posterior_quantiles(samples,weights):
    result = []
    for column in samples.T:
        ordered = np.argsort(column,kind="stable")
        positive = weights[ordered]>0
        x,w = column[ordered][positive],weights[ordered][positive]
        result.append(np.interp([.16,.5,.84],(np.cumsum(w)-w/2)/w.sum(),x))
    return np.array(result)


def direct_fit(folder,evaluate,names,truth,bounds,settings,seed):
    smoke = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p3-sampling-smoke.py")))
    folder.mkdir(parents=True,exist_ok=False)
    label = "probe"
    likelihood = smoke["PhysicalLikelihood"](evaluate,names,truth,bounds)
    priors = bilby.prior.PriorDict({key:bilby.prior.Uniform(*edge,name=key)
                                  for key,edge in zip(names,bounds,strict=True)})
    bilby.core.utils.random.seed(seed)
    np.random.seed(seed)
    sampler = Dynesty(likelihood,priors,outdir=str(folder),label=label,check_point_plot=False,
                      print_progress=False,resume=False,rstate=np.random.default_rng(seed),**settings)
    bilby.run_sampler(likelihood=likelihood,priors=priors,sampler=sampler,outdir=str(folder),label=label)
    stats,arrays = smoke["check_products"](folder,label,names,bounds,settings["dlogz"])
    require(stats["weighted_posterior_ess"]>=MINIMUM_BRIDGE_ESS,"Probe direct-fit ESS is too low")
    archive = folder/"samples.npz"
    np.savez_compressed(archive,parameter_names=names,**arrays)
    stats["samples_sha256"] = digest(archive)
    stats["seed"] = seed
    return posterior_quantiles(arrays["samples"],arrays["weights"]),stats


def run(args):
    config = read_json(CONFIG)
    handoff = read_json(EVIDENCE/"p2-tdcii-handoff/verification.json")
    require(digest(args.fixture)==handoff["archive"]["sha256"] and
            digest(MATCHED)==read_json(MATCHED.with_name("cache-build.json"))["archive"]["sha256"],
            "Wrong inputs for exact-coordinate comparison")
    with np.load(args.fixture,allow_pickle=False) as fixture:
        probes,h0 = fixture["probe_bin_positions"],fixture["hubble_si"].item()
    with np.load(MATCHED,allow_pickle=False) as cache:
        bands,edges = cache["populated_band_indices"],cache["band_edges_hz"]
        options = {"band_csd_fft":cache["band_csd_fft"][:,:,probes],
                   "band_intervals_hz":np.column_stack((edges[bands],edges[bands+1])),
                   "catalogue_power":cache["uncut_catalogue_power"],
                   "reference_frequency":cache["reference_frequency_hz"].item(),
                   "quadrature_order":cache["quadrature_order"].item()}
    results = {}
    for run in config["runs"]:
        for eid in ("E5","E6"):
            start = perf_counter()
            job = args.input/run/eid
            report = read_json(job/"summary.json")
            entry = load_experiment(job/"fit-matrix.json",args.fixture,eid)
            case = entry["case"]
            fft = case["data/fft_xyz"][:,probes]
            require(sha256(fft.astype("<c16").tobytes()).hexdigest()==report["observation_sha256"],
                    "E5/E6 exact coordinate fingerprint changed")
            for key in ("frequency","tables/acc_transfer","tables/oms_transfer","tables/response"):
                case[key] = case[key][probes]
            case["data/obs_csd_star"] = case["data/obs_csd_star"][:,probes]
            q = case["fft_psd_factor"]
            models = {"A-original":make_gaussian_loglike(case,q,h0),
                      "A-matched":make_matched_gaussian(case,q,h0,**options).loglike}
            path = job/"samples.npz"
            require(digest(path)==report["artifacts"]["samples.npz"]["sha256"],"Wrong nested samples")
            with np.load(path,allow_pickle=False) as data:
                x,w,ll = (data[k] for k in ("samples","weights","log_likelihood"))
                names = data["parameter_names"].tolist()
            active = w>0
            x,w,ll = x[active],w[active],ll[active]
            original = posterior_quantiles(x,w)
            output = {}
            for i,(model,evaluate) in enumerate(models.items()):
                other = np.array([float(evaluate(t)) for t in x])
                require(np.isfinite(other).all(),"Nonfinite probe log density")
                delta = other-ll
                normalized = np.exp(np.log(w)+delta-logsumexp(np.log(w)+delta))
                ess = float(1/np.sum(normalized**2))
                peak = float(normalized.max())
                passes = ess>=MINIMUM_BRIDGE_ESS and peak<=MAXIMUM_BRIDGE_WEIGHT
                candidate = {"importance_ess":ess,"maximum_weight":peak,"support_gate_pass":passes,
                             "delta_loglike_q05_q50_q95":np.quantile(delta,[.05,.5,.95]).tolist()}
                if passes:
                    target = posterior_quantiles(x,normalized)
                    candidate["posterior_source"] = "validated_importance_bridge"
                else:
                    folder = args.output.with_suffix("")/run/eid/model
                    seed = int(np.random.SeedSequence([report["seed"],i,260325]).generate_state(1)[0])
                    target,stats = direct_fit(folder,evaluate,names,case["parameters_true"],
                                              entry["prior_bounds_code"],config["sampler"],seed)
                    candidate.update(posterior_source="direct_nested_fit",direct_fit=stats)
                candidate["q16_q50_q84"] = dict(zip(names,target.tolist(),strict=True))
                candidate["median_shift_over_correlated_68_width"] = dict(zip(
                    names,((target[:,1]-original[:,1])/(original[:,2]-original[:,0])).tolist(),strict=True))
                output[model] = candidate
            results[f"{run}/{eid}"] = {"observed_fft_sha256":report["observation_sha256"],
                                      "source_samples_sha256":digest(path),"probe_positions":probes.tolist(),
                                      "observation_shape":list(fft.shape),"comparisons":output,
                                      "wall_seconds":perf_counter()-start}
    result = {"status":"same_coordinate_importance_diagnostics_completed",
              "code_sha256":digest(Path(__file__).resolve()),"configuration_sha256":digest(CONFIG),
              "method":"importance bridge or independently sampled exact likelihood on identical probes and prior",
              "overlap_gate":{"minimum_weighted_ess":MINIMUM_BRIDGE_ESS,"maximum_weight":MAXIMUM_BRIDGE_WEIGHT},
              "comparisons":results}
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(result["status"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","input","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
