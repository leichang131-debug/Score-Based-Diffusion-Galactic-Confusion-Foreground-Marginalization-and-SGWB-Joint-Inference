#!/usr/bin/env python3
"""Independently integrate E1 prior regions with a heavy-tailed importance proposal."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import multivariate_t

from pilot_inputs import digest,read_json,require

HERE = Path(__file__).resolve()
FIT = runpy.run_path(str(HERE.with_name("run-tdcii-p3-diagnostic-fit.py")))
CHECKER = runpy.run_path(str(HERE.with_name("check-tdcii-p3-diagnostic-fits.py")))
REGION_DRAWS = (786432,262144)
SEEDS = {"primary":260323,"repeat":260324}
MINIMUM_ESS = 1000
MAXIMUM_WEIGHT = .02


def proposal(path,bounds):
    with np.load(path,allow_pickle=False) as data:
        x,w = data["samples"],data["weights"]
    fraction = np.clip((x-bounds[:,0])/np.diff(bounds,axis=1).ravel(),1e-14,1-1e-14)
    z = np.log(fraction)-np.log1p(-fraction)
    # Partition the fitted proposal in peak frequency so that the low and
    # broad parts of a conditional posterior retain explicit support.
    components,masses = [],[]
    for lo,hi in zip(np.linspace(0,1,5)[:-1],np.linspace(0,1,5)[1:]):
        take = (fraction[:,-1]>=lo)&(fraction[:,-1]<hi)&(w>0)
        weight = w[take]
        mass = float(weight.sum())
        if len(weight)<20 or mass<1e-5:
            continue
        weights = weight/mass
        mean = weights@z[take]
        centered = z[take]-mean
        cov = (centered.T*weights)@centered
        components.append(multivariate_t(loc=mean,shape=.78*cov+.02*np.diag(np.maximum(np.diag(cov),1e-10)),df=7))
        masses.append(mass)
    # Broad prior-support proposal in the same transformed coordinates.
    components.append(multivariate_t(loc=np.zeros(z.shape[1]),shape=4*np.eye(z.shape[1]),df=5))
    masses.append(.05)
    return components,np.asarray(masses)/sum(masses)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--training",type=Path,required=True)
    parser.add_argument("--run",choices=SEEDS,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.experiment="E1"
    config=read_json(FIT["CONFIG"])
    entry,evaluate,fft,_=FIT["build_likelihood"](args,config)
    names=entry["case"]["parameter_names"].tolist()
    truth=entry["case"]["parameters_true"]
    bounds=entry["prior_bounds_code"]
    from hashlib import sha256
    obs_sha=sha256(fft.astype("<c16").tobytes()).hexdigest()
    policy=read_json(FIT["CONFIG"].with_name("tdcii-p3-diagnostic-refinement.json"))
    edges=policy["partitions"]["E1"]["edges"]
    np.testing.assert_array_equal(bounds[names.index("log_fp")],np.asarray(edges)[[0,-1]])
    index=names.index("log_fp")
    require(index==len(names)-1,"Unexpected peak frequency order")
    rows, weighted = [],[]
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:],strict=True)):
        source=args.training/f"{args.run}-E1-{i}"
        train=read_json(source/"summary.json")
        local=bounds.copy()
        local[index]=[lo,hi]
        np.testing.assert_array_equal(train["conditional_prior_bounds_code"],local)
        require(train["observation_sha256"]==obs_sha and train["samples_sha256"]==digest(source/"samples.npz"),
                "Proposal-training coordinate mismatch")
        components,masses=proposal(source/"samples.npz",local)
        rng=np.random.default_rng(np.random.SeedSequence([SEEDS[args.run],i]))
        n=REGION_DRAWS[i]
        choices=rng.choice(len(masses),size=n,p=masses)
        z=np.empty((n,len(names)))
        for k,dist in enumerate(components):
            use=choices==k
            z[use]=dist.rvs(size=int(use.sum()),random_state=rng)
        x=local[:,0]+expit(z)*np.diff(local,axis=1).ravel()
        logq=logsumexp([np.log(m)+dist.logpdf(z) for m,dist in zip(masses,components,strict=True)],axis=0)
        log_jac=-np.sum(np.logaddexp(0,-z)+np.logaddexp(0,z),axis=1)
        ll=np.array([float(evaluate(t)) for t in x])
        require(np.isfinite(ll).all(),"Nonfinite importance likelihood")
        logw=ll+log_jac-logq
        log_total=float(logsumexp(logw))
        conditional_logz=log_total-np.log(n)
        w=np.exp(logw-log_total)
        ess=float(1/np.sum(w**2))
        maxw=float(w.max())
        prior_mass=(hi-lo)/(edges[-1]-edges[0])
        rows.append({"region":i,"conditional_log_evidence":conditional_logz,"importance_ess":ess,
                     "importance_relative_mc_standard_error":float(np.sqrt((n/ess-1)/(n-1))),
                     "maximum_weight":maxw,"proposal_support_pass":ess>=MINIMUM_ESS and maxw<=MAXIMUM_WEIGHT,
                     "draws":n,"prior_mass":prior_mass,"training_archive_sha256":digest(source/"samples.npz")})
        weighted.append((x,w,ll))
        print(f"{args.run} region {i}: logZ={conditional_logz:.4f}, ESS={ess:.1f}",flush=True)
    parts=np.array([np.log(row["prior_mass"])+row["conditional_log_evidence"] for row in rows])
    evidence=float(logsumexp(parts))
    mass=np.exp(parts-evidence)
    mass/=mass.sum()
    samples=np.concatenate([row[0] for row in weighted])
    w=np.concatenate([p*row[1] for p,row in zip(mass,weighted,strict=True)])
    w/=w.sum()
    details=CHECKER["posterior_rows"](samples,w,names,truth,bounds)
    archive=args.output/"samples.npz"
    np.savez_compressed(archive,parameter_names=names,injection_code=truth,prior_bounds_code=bounds,
                        samples=samples,weights=w,log_likelihood=np.concatenate([row[2] for row in weighted]))
    report={"id":"E1","run":args.run,"observation_sha256":obs_sha,"observation":entry["observation"],
            "coordinate_shape":list(fft.shape),"parameter_names":names,"truth_code":truth.tolist(),
            "prior_bounds_code":bounds.tolist(),"source":"conditional importance integration",
            "seed":SEEDS[args.run],"posterior_region_weights":mass.tolist(),"regions":rows,
            "log_evidence":evidence,"log_evidence_error":float(np.linalg.norm(
                mass*[r["importance_relative_mc_standard_error"] for r in rows])),
            "weighted_posterior_ess":float(1/np.sum(w**2)),
            "quantiles_q16_q50_q84":{k:v["q025_q16_q50_q84_q975"][1:4] for k,v in details.items()},
            "posterior_diagnostics":details,"samples_sha256":digest(archive),"code_sha256":digest(HERE),
            "minimum_importance_ess":MINIMUM_ESS,"maximum_importance_weight":MAXIMUM_WEIGHT,
            "proposal_support_pass":all(r["proposal_support_pass"] for r in rows)}
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
