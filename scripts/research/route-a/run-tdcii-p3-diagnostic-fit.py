#!/usr/bin/env python3
"""Run one registered TDC II E1–E6 diagnostic with Bilby and Dynesty."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import runpy
import subprocess
from time import perf_counter

import bilby
from bilby.core.sampler.dynesty import Dynesty
import jax
import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment, log_uniform_prior
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.likelihoods.tdcii_correlated import load_tdcii_correlated
from sgwb_diffusion.likelihoods.tdcii_matched import load_tdcii_matched


HERE = Path(__file__).resolve()
CONFIG = ROOT / "configs/research/route-a/tdcii-p3-diagnostic-fits.json"
EVIDENCE = ROOT / "results/research/route-a"
MATCHED = EVIDENCE / "p3-tdcii-matched/band-csd.npz"
CORRELATED = EVIDENCE / "p3-tdcii-correlated/finite-window-cache.npz"


def pinned_json(path, revision):
    original = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    require(original == path.read_bytes(), f"Changed pinned input: {path}")
    return read_json(path)


def build_likelihood(args, config):
    revision = config["reference_revision"]
    fixture_report = pinned_json(EVIDENCE/"p2-tdcii-handoff/verification.json",revision)
    matched_report = pinned_json(MATCHED.with_name("cache-build.json"),revision)
    correlated_report = pinned_json(CORRELATED.with_name("boundary-audit.json"),revision)
    acceptance = pinned_json(EVIDENCE/"p3-tdcii-higher-order/acceptance.json",revision)
    require(acceptance["status"] == "pass_p3_tdcii_5_acceptance_and_cli_gates", "P3.5 acceptance failed")
    expected = {args.fixture:fixture_report["archive"]["sha256"],
                MATCHED:matched_report["archive"]["sha256"], CORRELATED:correlated_report["cache_sha256"]}
    for path, fingerprint in expected.items():
        require(digest(path) == fingerprint, f"Wrong pinned input: {path}")
    matrix_path = ROOT/config["matrix"]
    matrix = pinned_json(matrix_path,revision)
    for label,key in (("primary","primary_interior_pair"),("independent-midpoint","secondary_interior_pair")):
        require({k:config["runs"][label][k] for k in ("point","realization_id")}==matrix["observations"][key],
                "Diagnostic selection differs from P3.1")
    for name, key in (("primary","primary_seed"),("repeat","repeat_seed")):
        require(config["runs"][name]["seed"]==matrix["sampling"][key], "Changed frozen sampler seed")

    job = args.output.resolve()
    job.mkdir(parents=True, exist_ok=False)
    selection = config["runs"][args.run]
    observation = {k:selection[k] for k in ("point","realization_id")}
    # The immutable matrix supplies the parameter and experiment contracts. The
    # fit-local binding selects a frozen fixture point without changing the data.
    matrix["observations"]["primary_interior_pair"] = observation
    fit_matrix = job/"fit-matrix.json"
    fit_matrix.write_text(json.dumps(matrix,indent=2)+"\n")
    entry = load_experiment(fit_matrix,args.fixture,args.experiment)
    case = entry["case"]
    model = entry["experiment"]["likelihood"]
    if model == "A-original":
        with np.load(args.fixture,allow_pickle=False) as bundle:
            h0 = bundle["hubble_si"].item()
        evaluate = make_gaussian_loglike(case,case["fft_psd_factor"],h0)
    elif model == "A-matched":
        _, fitted = load_tdcii_matched(fit_matrix,args.fixture,MATCHED,args.experiment)
        evaluate = fitted.loglike
    else:
        _, fitted = load_tdcii_correlated(fit_matrix,args.fixture,CORRELATED,args.experiment,
                                         expected_cache_sha256=expected[CORRELATED])
        evaluate = fitted["finite_window_correlated"].loglike
    with np.load(args.fixture,allow_pickle=False) as bundle:
        fft = case["data/fft_xyz"]
        if model == "A-correlated":
            fft = fft[:,bundle["probe_bin_positions"],:]
    return entry,evaluate,fft,expected


def fit(args):
    start = perf_counter()
    config = read_json(CONFIG)
    job = args.output.resolve()
    entry,evaluate,fft,expected = build_likelihood(args,config)
    case,bounds = entry["case"],entry["prior_bounds_code"]
    names,truth = case["parameter_names"].tolist(),case["parameters_true"]
    require(np.isfinite(log_uniform_prior(truth,bounds)), "Truth outside the frozen prior")
    warmup = perf_counter()
    truth_ll = float(evaluate(truth))
    first_call = perf_counter()-warmup
    require(jax.default_backend()=="cpu" and jax.config.jax_enable_x64 and np.isfinite(truth_ll),
            "Likelihood preflight failed")

    smoke = runpy.run_path(str(HERE.with_name("run-tdcii-p3-sampling-smoke.py")))
    smoke_class, check_products = (smoke[k] for k in ("PhysicalLikelihood","check_products"))
    weighted_quantiles = runpy.run_path(str(HERE.with_name("run-p3-5-diagnostic-fits.py")))["weighted_quantiles"]
    seed = config["runs"][args.run]["seed"]
    bilby.core.utils.random.seed(seed)
    np.random.seed(seed)
    likelihood = smoke_class(evaluate,names,truth,bounds)
    priors = bilby.prior.PriorDict({key:bilby.prior.Uniform(*edge,name=key)
                                  for key,edge in zip(names,bounds,strict=True)})
    label = args.experiment.lower()
    sampler = Dynesty(likelihood,priors,outdir=str(job),label=label,resume=False,check_point_plot=False,
                      print_progress=True,rstate=np.random.default_rng(seed), **config["sampler"])
    bilby.run_sampler(likelihood=likelihood,priors=priors,sampler=sampler,outdir=str(job),label=label)
    stats,arrays = check_products(job,label,names,bounds,config["sampler"]["dlogz"])
    archive = job/"samples.npz"
    with archive.open("xb") as stream:
        np.savez_compressed(stream,parameter_names=names,injection_code=truth,prior_bounds_code=bounds,**arrays)
    with np.load(archive,allow_pickle=False) as stored:
        for name,value in arrays.items():
            np.testing.assert_array_equal(stored[name],value)
    quantiles = {name:weighted_quantiles(column,arrays["weights"]).tolist()
                 for name,column in zip(names,arrays["samples"].T,strict=True)}
    report = {**entry["experiment"],"run":args.run,"observation":entry["observation"],
              "seed":seed,"coordinate_shape":list(fft.shape),"observation_sha256":sha256(fft.astype("<c16").tobytes()).hexdigest(),
              "input_sha256":{p.name:sha for p,sha in expected.items()},"config_sha256":digest(CONFIG),
              "runner_sha256":digest(HERE),"fit_matrix_sha256":digest(job/"fit-matrix.json"),
              "truth_code":truth.tolist(),"parameter_names":names,"prior_bounds_code":bounds.tolist(),
              "truth_loglike":truth_ll,"first_synchronized_call_seconds":first_call,
              "fit_wall_seconds":perf_counter()-start,"environment":{k:importlib.metadata.version(k) for k in ("bilby","dynesty","jax","jaxlib","numpy")},
              "quantiles_q16_q50_q84":quantiles,**stats,
              "artifacts":{p.name:{"sha256":digest(p),"bytes":p.stat().st_size} for p in (
                  archive,job/f"{label}_dynesty.pickle",job/f"{label}_resume.pickle",job/f"{label}_result.json")}}
    (job/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"PASS {args.run}/{args.experiment}: {stats['sampler_likelihood_calls']} calls, ESS={stats['weighted_posterior_ess']:.1f}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=read_json(CONFIG)["runs"],required=True)
    parser.add_argument("--experiment",choices=[f"E{i}" for i in range(1,7)],required=True)
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    fit(parser.parse_args())
