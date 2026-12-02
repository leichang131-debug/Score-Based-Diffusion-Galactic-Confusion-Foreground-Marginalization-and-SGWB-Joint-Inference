#!/usr/bin/env python3
"""Refit unstable primary chains with more live points and optional prior partitions."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import bilby
from bilby.core.sampler.dynesty import Dynesty
import numpy as np

from pilot_inputs import digest,read_json,require


HERE = Path(__file__).resolve()
FIT = runpy.run_path(str(HERE.with_name("run-tdcii-p3-diagnostic-fit.py")))
CONFIG = FIT["CONFIG"].with_name("tdcii-p3-diagnostic-refinement.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=("primary","repeat"),required=True)
    parser.add_argument("--experiment",required=True)
    parser.add_argument("--region",type=int,default=0)
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    started = perf_counter()
    config, refine = map(read_json,(FIT["CONFIG"],CONFIG))
    entry,evaluate,fft,_ = FIT["build_likelihood"](args,config)
    case = entry["case"]
    names = case["parameter_names"].tolist()
    bounds = entry["prior_bounds_code"].copy()
    point = case["parameters_true"].copy()
    selection = refine["partitions"].get(args.experiment)
    mass = 1.0
    if selection:
        j = names.index(selection["coordinate"])
        edges = np.asarray(selection["edges"])
        np.testing.assert_array_equal(bounds[j],edges[[0,-1]])
        require(np.all(np.diff(edges)>0) and 0<=args.region<len(edges)-1,"Invalid prior partition")
        bounds[j] = edges[args.region:args.region+2]
        mass = float(np.diff(bounds[j]).item()/(edges[-1]-edges[0]))
        point[j] = bounds[j].mean()
    else:
        require(args.region==0,"Unexpected prior partition")
    smoke = runpy.run_path(str(HERE.with_name("run-tdcii-p3-sampling-smoke.py")))
    seed = int(np.random.SeedSequence([config["runs"][args.run]["seed"],args.region,260322]).generate_state(1)[0])
    bilby.core.utils.random.seed(seed)
    np.random.seed(seed)
    likelihood = smoke["PhysicalLikelihood"](evaluate,names,point,bounds)
    priors = bilby.prior.PriorDict({key:bilby.prior.Uniform(*edge,name=key)
                                  for key,edge in zip(names,bounds,strict=True)})
    job = args.output.resolve()
    label = args.experiment.lower()
    sampler = Dynesty(likelihood,priors,outdir=str(job),label=label,resume=False,check_point_plot=False,
                      print_progress=True,rstate=np.random.default_rng(seed),**refine["sampler"])
    bilby.run_sampler(likelihood=likelihood,priors=priors,sampler=sampler,outdir=str(job),label=label)
    stats,arrays = smoke["check_products"](job,label,names,bounds,refine["sampler"]["dlogz"])
    archive = job/"samples.npz"
    np.savez_compressed(archive,parameter_names=names,prior_bounds_code=bounds,**arrays)
    import hashlib
    summary = {**entry["experiment"],"run":args.run,"observation":entry["observation"],
               "observation_sha256":hashlib.sha256(fft.astype("<c16").tobytes()).hexdigest(),
               "region":args.region,"original_prior_mass":mass,"seed":seed,
               "conditional_prior_bounds_code":bounds.tolist(),"samples_sha256":digest(archive),
               "runner_sha256":digest(HERE),"config_sha256":digest(CONFIG),"wall_seconds":perf_counter()-started,**stats}
    (job/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"PASS {args.run}/{args.experiment}/{args.region}",flush=True)


if __name__=="__main__":
    main()
