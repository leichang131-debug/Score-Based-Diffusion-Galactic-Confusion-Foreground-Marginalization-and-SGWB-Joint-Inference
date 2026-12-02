#!/usr/bin/env python3
"""Recover the original-prior posterior after targeted diagnostic refits."""

import json
from pathlib import Path
import shutil

import numpy as np
from scipy.special import logsumexp

from pilot_inputs import ROOT,digest,read_json,require


REFINE = ROOT/"configs/research/route-a/tdcii-p3-diagnostic-refinement.json"
HERE = Path(__file__).resolve()


def merge(path,target,run,experiment,original,diagnostic_config,posterior_rows):
    policy = read_json(REFINE)
    names = original["parameter_names"]
    bounds = np.array(original["prior_bounds_code"])
    section = policy["partitions"].get(experiment)
    intervals = [None]
    if section:
        j = names.index(section["coordinate"])
        edges = np.array(section["edges"])
        np.testing.assert_array_equal(bounds[j],edges[[0,-1]])
        intervals = np.column_stack((edges[:-1],edges[1:]))
    projects,nested,prior_masses = [],[],[]
    target.mkdir(parents=True)
    for i,interval in enumerate(intervals):
        source = path/f"{run}-{experiment}-{i}"
        row = read_json(source/"summary.json")
        archive = source/"samples.npz"
        correct_seed = int(np.random.SeedSequence([diagnostic_config["runs"][run]["seed"],i,260322]).generate_state(1)[0])
        require(row["id"]==experiment and row["run"]==run and row["region"]==i and row["seed"]==correct_seed
                and row["observation_sha256"]==original["observation_sha256"]
                and row["config_sha256"]==digest(REFINE) and row["samples_sha256"]==digest(archive)
                and row["runner_sha256"]==digest(HERE.with_name("refine-tdcii-p3-diagnostic-fit.py"))
                and row["pre_live_delta_logz"]<=policy["sampler"]["dlogz"] and row["added_live_points"],
                "Refined fit provenance or termination mismatch")
        expected = bounds.copy()
        mass = 1.0
        if interval is not None:
            expected[j] = interval
            mass = float(np.diff(interval).item()/np.diff(bounds[j]).item())
        np.testing.assert_array_equal(row["conditional_prior_bounds_code"],expected)
        np.testing.assert_equal(row["original_prior_mass"],mass)
        with np.load(archive,allow_pickle=False) as bundle:
            np.testing.assert_array_equal(bundle["parameter_names"],names)
            np.testing.assert_array_equal(bundle["prior_bounds_code"],expected)
            x,w,ll = [bundle[key] for key in ("samples","weights","log_likelihood")]
            require(np.isfinite(x).all() and np.isfinite(ll).all() and np.isfinite(w).all()
                    and np.all((x>=expected[:,0]) & (x<=expected[:,1])),"Invalid conditional archive")
            np.testing.assert_allclose(w.sum(),1,atol=1e-8,rtol=0)
            nested.append((x,w,ll))
        prior_masses.append(mass)
        projects.append(row)
        product = target/f"region-{i}"
        product.mkdir()
        for name in ("fit-matrix.json","samples.npz","summary.json"):
            shutil.copyfile(source/name,product/name)
    np.testing.assert_allclose(sum(prior_masses),1,rtol=0,atol=1e-14)
    parts = np.log(prior_masses)+[x["log_evidence"] for x in projects]
    logz = float(logsumexp(parts))
    probabilities = np.exp(parts-logz)
    probabilities /= probabilities.sum()
    samples = np.concatenate([z[0] for z in nested])
    likelihood = np.concatenate([z[2] for z in nested])
    weights = np.concatenate([p*(z[1]/z[1].sum()) for p,z in zip(probabilities,nested,strict=True)])
    region = np.repeat(np.arange(len(nested)),[len(z[1]) for z in nested])
    np.testing.assert_allclose(np.bincount(region,weights=weights),probabilities,atol=1e-14,rtol=0)
    archive = target/"samples.npz"
    truth = np.array(original["truth_code"])
    np.savez_compressed(archive,parameter_names=names,injection_code=truth,prior_bounds_code=bounds,
                        samples=samples,weights=weights,log_likelihood=likelihood,prior_region=region)
    details = posterior_rows(samples,weights,names,truth,bounds)
    result = {key:original[key] for key in ("id","law","likelihood","run","observation","seed",
              "coordinate_shape","observation_sha256","truth_code","prior_bounds_code","parameter_names")}
    result.update({"source":"targeted_refinement","log_evidence":logz,
                   "log_evidence_error":float(np.linalg.norm(probabilities*[z["log_evidence_error"] for z in projects])),
                   "weighted_posterior_ess":float(1/np.sum(weights**2)),
                   "quantiles_q16_q50_q84":{k:v["q025_q16_q50_q84_q975"][1:4] for k,v in details.items()},
                   "posterior_diagnostics":details,"prior_region_weights":prior_masses,
                   "posterior_region_weights":probabilities.tolist(),
                   "sampler_likelihood_calls":sum(z["sampler_likelihood_calls"] for z in projects),
                   "fit_wall_seconds_sum":sum(z["wall_seconds"] for z in projects),
                   "samples_sha256":digest(archive)})
    (target/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
