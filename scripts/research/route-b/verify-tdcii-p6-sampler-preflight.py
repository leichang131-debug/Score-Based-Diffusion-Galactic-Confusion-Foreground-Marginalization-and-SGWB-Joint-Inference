#!/usr/bin/env python3
"""Audit the frozen P6.5 protocol without starting an MH or physical run."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from sgwb_diffusion.inference.p6_diagnostics import GaussianMixtureOracle, diagnose, retained_draws

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/tdcii-p6-sampler-preflight.json"


def verify_reference(entry):
    path = ROOT / entry["path"]
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Changed dependency or parent protocol: {path.name}")
    return path


def environment(cfg):
    base, extra = [verify_reference(x) for x in cfg["environment"]]
    checked = {"python": platform.python_version()}
    needed = {"numpy","scipy","pandas","matplotlib","h5py","jax","jaxlib"}
    for path in (base, extra):
        for line in path.read_text().splitlines():
            if "==" not in line:
                continue
            name, expected = line.split("==")
            if path == extra or name in needed:
                actual = version(name)
                if actual != expected:
                    raise ValueError(f"Expected {name} {expected}, found {actual}")
                checked[name] = actual
    return checked


def check_protocol(cfg, parent):
    gates = parent["acceptance"]
    sampler = cfg["sampler"]
    chains = gates["known_answer_sampler"]["chains"]
    if ([spec["id"] for spec in cfg["targets"]] != gates["known_answer_sampler"]["targets"]
            or sampler["warmup_draws_per_chain"]+sampler["retained_draws_per_chain"]
               != sampler["maximum_transitions_per_chain"]
            or not sampler["warmup_draws_per_chain"] < sampler["checkpoint_after_transition"] <
               sampler["maximum_transitions_per_chain"]):
        raise ValueError("Sampler protocol disagrees with the frozen parent")
    namespaces = [*sampler["seed_namespaces"].values(),cfg["diagnostic_fixture"]["seed_namespace"]]
    old = [row["namespace"] for row in parent["cohorts"].values()]
    if len(set(namespaces)) != len(namespaces) or set(namespaces)&set(old):
        raise ValueError("Reused random stream namespace")
    for target in cfg["targets"]:
        starts, scales = np.asarray(target["initial_states"]), np.asarray(target["proposal_scale"])
        if (starts.shape!=(chains,2) or scales.shape!=(2,) or min(scales)<=0
                or len({tuple(v) for v in starts})!=chains):
            raise ValueError("Missing dispersed chain starts or proposal scales")
        if "mode_region" in target:
            region=target["mode_region"]
            membership = starts[:,region["axis"]] < region["upper_exclusive"]
            if np.count_nonzero(membership)!=chains//2:
                raise ValueError("Expected initial chains in both mixture regions")
    return gates


def verify_density(spec, oracle, proxy):
    points = [*spec["initial_states"],[0.,0.],[-12.,12.],[12.,-12.]]
    errors = {}
    for key, density in (("target",oracle),("proxy",proxy)):
        dist = [multivariate_normal(mean=mean,cov=cov)
                for mean,cov in zip(density.means,density.covariances)]
        differences = []
        for x in points:
            expected = logsumexp(np.log(density.weights) + [d.logpdf(x) for d in dist])
            differences.append(abs(density.logpdf(x)-expected))
        errors[key] = max(differences)
        if errors[key] > 1e-10:
            raise ValueError("Normalized oracle density disagrees with SciPy")
    return errors


def check_fixture(spec, index, cfg, gates):
    oracle = GaussianMixtureOracle(spec)
    proxy = GaussianMixtureOracle(spec["proxy"])
    region = spec.get("mode_region")
    plan = cfg["diagnostic_fixture"]
    chains = gates["known_answer_sampler"]["chains"]
    warmup = plan["warmup_rows"]
    samples = np.stack([oracle.independent_draws(np.random.default_rng(
        np.random.SeedSequence([plan["seed_namespace"],index,chain])),
        plan["retained_iid_draws_per_chain"]) for chain in range(chains)])
    archive = np.concatenate([np.full((chains,warmup,2),1000.),samples],axis=1)
    np.testing.assert_array_equal(retained_draws(archive,warmup),samples)
    duplicates = np.repeat(archive,plan["duplicate_row_stride"],axis=1)
    np.testing.assert_array_equal(retained_draws(duplicates,warmup*plan["duplicate_row_stride"]),
                                  np.repeat(samples,plan["duplicate_row_stride"],axis=1))
    diagnostics = diagnose(archive,warmup,region)
    repeated = diagnose(duplicates,warmup*plan["duplicate_row_stride"])
    if (min(repeated["ess_bulk"])/repeated["draws_per_chain"] >=
            0.5*min(diagnostics["ess_bulk"])/diagnostics["draws_per_chain"]):
        raise ValueError("Duplicated-state autocorrelation was not detected")
    mean, covariance = oracle.moments()
    mean_error = np.abs(diagnostics["mean"]-mean)
    mc = mean_error/np.array(diagnostics["mean_mcse"])
    acceptance = gates["known_answer_sampler"]
    thresholds = gates["mcmc"]
    if (max(mc)>acceptance["moment_and_mode_mass_mcse_max_multiple"]
            or max(diagnostics["rhat_rank"])>thresholds["rhat_max"]
            or min(diagnostics["ess_bulk"])<thresholds["bulk_ess_min"]
            or min(diagnostics["ess_tail"])<thresholds["tail_ess_min"]):
        raise ValueError(f"IID diagnostic fixture is inconsistent: {diagnostics}")
    report = {"oracle_max_logpdf_difference":verify_density(spec,oracle,proxy),
              "analytic_mean":mean.tolist(),"analytic_covariance":covariance.tolist(),
              "iid_diagnostics":diagnostics,"mean_error_in_mcse":mc.tolist(),
              "duplicate_fixture_bulk_ess":repeated["ess_bulk"]}
    if region is not None:
        axis, limit = region["axis"],region["upper_exclusive"]
        expected = oracle.region_mass(region)
        integrated = sum(w*quad(norm(loc=m[axis],scale=np.sqrt(c[axis,axis])).pdf,
                                -np.inf,limit)[0] for w,m,c in
                         zip(oracle.weights,oracle.means,oracle.covariances))
        np.testing.assert_allclose(expected,integrated,atol=1e-12,rtol=0.)
        r = diagnostics["region"]
        error = abs(r["mass"]-expected)
        if (error>acceptance["mode_mass_absolute_error_max"] or r["mean_mcse"] is None
                or error/r["mean_mcse"]>acceptance["moment_and_mode_mass_mcse_max_multiple"]):
            raise ValueError("IID region-mass check failed")
        stuck = []
        for chain, rows in enumerate(samples):
            mask = (rows[:,axis]<limit) == (chain<chains//2)
            stuck.append(rows[mask][:plan["stuck_draws_per_chain"]])
        stuck_report = diagnose(np.stack(stuck),0,region)
        if (stuck_report["region"]["mean_mcse"] is not None
                or any(stuck_report["region"]["transitions_per_chain"])
                or max(stuck_report["rhat_rank"])<=thresholds["rhat_max"]):
            raise ValueError("Deliberately stuck chains passed mixing diagnostics")
        report |= {"analytic_region_mass":expected,"quadrature_region_mass":integrated,
                   "region_error_in_mcse":error/r["mean_mcse"],"stuck_fixture":stuck_report}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(CONFIG.read_bytes())
    parent=json.loads(verify_reference(cfg["p6_1"]).read_bytes())
    gates=check_protocol(cfg,parent)
    runtime=environment(cfg)
    results={spec["id"]:check_fixture(spec,i,cfg,gates) for i,spec in enumerate(cfg["targets"])}
    report={"status":"p6_5_preflight_verified","config_sha256":sha256(CONFIG.read_bytes()).hexdigest(),
            "environment":runtime,"diagnostic_fixtures":results,"warmup_pruning_verified":True,
            "duplicate_states_preserved":True,"mh_executed":False,"physical_data_opened":False}
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"])


if __name__=="__main__":
    main()
