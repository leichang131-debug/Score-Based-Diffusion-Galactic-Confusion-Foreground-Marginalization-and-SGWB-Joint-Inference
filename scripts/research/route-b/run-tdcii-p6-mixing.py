#!/usr/bin/env python3
"""Freeze joint independence proposals and run same-target P6.5 chains."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import runpy
from time import perf_counter

import jax
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp
from scipy.stats import multivariate_t

from sgwb_diffusion.data.checkpoint import atomic_npz
from sgwb_diffusion.data.tdcii_p6_contract import content_id
from sgwb_diffusion.inference.p6_diagnostics import diagnose
from sgwb_diffusion.likelihoods.p6_batched_flow import FlowBatch
from sgwb_diffusion.likelihoods.p6_numerical_target import Posterior as NumericalPosterior
from sgwb_diffusion.likelihoods.gaussian_reference import ReferenceError

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-gp-sampler.py")))
ROOT = S["ROOT"]
CONFIG = ROOT/"configs/research/route-b/tdcii-p6-mixing.json"
TARGET_SPEC = CONFIG.with_name("tdcii-p6-numerical-target.json")
PREVIOUS = ROOT/"results/research/route-b/p6-tdcii-sampler"
REGION = {"axis": 9, "upper_exclusive": -2.5}
# Legacy checkpoints recorded only the step counts and switch threshold. Permit
# their replay only under the R1 contract that reproduces the archived solver.
LEGACY_TARGETS = {
    "G": "07204fde35ae9e1599bf345b6ac59a0a5cb863e0a6073f8946703d42c5351030",
    "P": "f8aa1fe6bf0e060c08df587b849f42ef43d35e80cea3852f6b7c61e70e2ece94",
}
LEGACY_SCREEN = "f8ec443802ef3a60ac4e94744442613f64f64e9070faf7636773679be3582583"


def read(path):
    return json.loads(path.read_bytes())


def load_target(law):
    jax.config.update("jax_enable_x64", True)
    plan, freq, _ = S["read_contract"](ROOT, S["PLAN"])
    gp = PREVIOUS/"gp"
    generation = read(gp/"generation.json")
    registry = S["build_registry"](plan)["posterior_runs"]
    run, = [r for r in registry if r["id"] == generation["realization_id"]
            and r["cell"] == law and r["method"] == "B-linear"]
    artifact, = [r for r in generation["bundles"] if r["run"] == run]
    obs = S["read_fft_bundle"](gp/artifact["archive"], artifact["sha256"], run,
                               freq, plan["observation"]["shape"])
    white = S["FixedWhitening"].load(S["verify_file"](ROOT, plan["sources"]["p5_whitening"]))
    weight_path = S["verify_file"](ROOT, plan["models"]["B-linear"][0])
    with np.load(weight_path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
    model, weights = S["load_inference"](weight_path, identity, whitening=white)
    params = replace(S["ParameterContract"].load(S["verify_file"](ROOT, plan["sources"]["parameters"])),
                     prior_bounds=tuple(map(tuple, plan["prior"]["bounds_code"])))
    ref, schedule = S["frozen_reference"](obs, freq, plan)
    spec = read(TARGET_SPEC)
    core, cell = spec["target"], spec["cells"][law]
    actual = {
        "law": law, "realization": run["id"], "registry_contract": run["contract_id"],
        "bundle_sha256": artifact["sha256"], "base_floor": cell["base_floor"],
    }
    if cell != actual or not np.isfinite(cell["base_floor"]):
        raise ValueError("Observation differs from the frozen numerical target")
    if (core["matrix_sha256"] != S["digest"](S["PLAN"]) or core["prior"] != plan["prior"]
            or core["observation"] != plan["observation"]
            or core["weights"] != plan["models"]["B-linear"][0]
            or core["whitening"] != plan["sources"]["p5_whitening"]
            or core["whitening_fingerprint"] != white.fingerprint
            or core["reference_context_sha256"] != plan["reference_context_sha256"]
            or core["vp_schedule"] != vars(schedule)
            or core["adaptive"]["settings"] != vars(S["FlowSettings"](**plan["solver"]["strict_comparison"]))
            or core["adaptive"]["method"] != plan["solver"]["method"]
            or core["terminal"] != plan["solver"]["physical_terminal"]):
        raise ValueError("Numerical target differs from the verified P6 inputs")
    for source in [core["reference_handoff"], *core["implementation"]]:
        S["verify_file"](ROOT, source)
    contract = core | cell
    screen = spec["screen"]
    posterior = S["Target"](obs, ref, schedule, white, params, model, weights, plan["solver"])
    posterior.r1_target = contract
    posterior.r1_screen = screen
    return posterior, run | {
        "bundle_sha256": artifact["sha256"], "whitening_sha256": white.fingerprint,
        "config_sha256": S["digest"](CONFIG), "matrix_sha256": S["digest"](S["PLAN"]),
        "target_sha256": content_id(contract), "screen_sha256": content_id(screen),
    }


def Posterior(target, cfg):
    """Bind the verified numerical target independently of the proposal."""
    if (target.r1_target["rk4"]["steps"] != cfg["rk4_full_steps"]
            or target.r1_screen["steps"] != cfg["rk4_screen_steps"]):
        raise ValueError("Sampler settings disagree with the frozen solver")
    return NumericalPosterior(target, target.r1_target, target.r1_screen)


def solver_record(p):
    return {"full_rk4": p.target.r1_target["rk4"]["steps"],
            "screen_rk4": p.target.r1_screen["steps"], "base_floor": p.base_floor}


def check_run_target(run, identity, p):
    """Validate the frozen target, including the exact solver for legacy runs."""
    if run["solver"] != solver_record(p):
        raise ValueError("Run solver differs from the frozen numerical target")
    keys = ("target_sha256", "screen_sha256")
    if not any(key in run for key in keys):
        if (identity["target_sha256"] != LEGACY_TARGETS.get(identity["cell"])
                or identity["screen_sha256"] != LEGACY_SCREEN):
            raise ValueError("Legacy run requires the original numerical target and screen")
        return {key: value for key, value in identity.items() if key not in keys}
    if any(run.get(key) != identity[key] for key in keys):
        raise ValueError("Run target or screen fingerprint differs from the frozen contract")
    return identity


class Proposal:
    """Full-support mixture of Student t independence proposals."""
    def __init__(self, fit, cfg):
        center = np.array(fit["center"])
        cov = np.array(fit["covariance"])
        self.df = cfg["student_df"]
        if "tail_mixture" in fit:
            mixture = fit["tail_mixture"]
            if mixture["version"] != 1 or not np.isfinite(mixture["weights"]).all():
                raise ValueError("Invalid tail proposal format")
            self.weights = np.asarray(mixture["weights"], dtype=float)
            if np.any(self.weights <= 0) or not np.isclose(self.weights.sum(), 1., rtol=0., atol=1e-12):
                raise ValueError("Expected positive normalized mixture weights")
            self.models = []
            for _, component in zip(self.weights, mixture["components"], strict=True):
                loc = np.asarray(component["center"], dtype=float)
                shape = np.asarray(component["shape"], dtype=float)
                df = component["df"]
                if (loc.shape != (10,) or shape.shape != (10,10)
                        or not np.isfinite(loc).all() or not np.isfinite(shape).all()
                        or not np.allclose(shape, shape.T, rtol=0., atol=1e-12)
                        or not np.isfinite(df) or df <= 2):
                    raise ValueError("Invalid ten-dimensional Student-t component")
                np.linalg.cholesky(shape)
                self.models.append(multivariate_t(loc, shape, df=df))
        elif "mixture" in fit:
            mixture = fit["mixture"]
            self.weights = np.r_[.96*np.array(mixture["weights"]), .04]
            self.models = [multivariate_t(m,1.08*c,df=18) for m,c in
                           zip(mixture["centers"],np.array(mixture["covariances"]),strict=True)]
            self.models.append(multivariate_t(center,2.5*cov,df=self.df))
        else:
            self.weights = np.array(cfg["proposal_weights"])
            self.models = [multivariate_t(center,s*cov,df=self.df) for s in cfg["proposal_scales"]]

    def draw(self, rng, n):
        index = rng.choice(len(self.models), n, p=self.weights)
        return np.stack([self.models[i].rvs(random_state=rng) for i in index])

    def logpdf(self, z):
        return logsumexp([np.log(w)+m.logpdf(z) for w,m in zip(self.weights,self.models)],axis=0)


def fit_proposal(law, p, cfg, output):
    source = read(PREVIOUS/"physical.json")["laws"][law]
    estimates = [r["diagnostics"]["mean"] for r in source["runs"].values()]
    flow = FlowBatch(p.target, 24).compile()
    logp = lambda z: p.smooth(z, flow)
    rows = []
    for point in estimates:
        q = np.clip((point-p.lower)/p.width,.025,.975)
        z = logit(q)
        center = logp(z[None])[0]

        def fg(x):
            step = 1e-4*np.eye(10)
            y = logp(np.r_[x[None],x+step,x-step])
            return center-y[0], (y[11:]-y[1:11])/2e-4

        result = minimize(fg,z,jac=True,method="L-BFGS-B",bounds=[(-11,11)]*10,
                          options={"maxiter":160,"gtol":.0003,"ftol":1e-12})
        rows.append((float(logp(result.x[None])[0]),result.x,bool(result.success),str(result.message)))
    best = max(rows,key=lambda r: r[0])
    z = best[1]
    axis = np.eye(10)
    i,j = np.triu_indices(10,1)
    e = .012
    a,b = e*axis[i], e*axis[j]
    block = (z[None],z+e*axis,z-e*axis,z+a+b,z+a-b,z-a+b,z-a-b)
    y = logp(np.concatenate(block))
    n = len(i)
    h = np.diag(-(y[1:11]+y[11:21]-2*y[0])/e**2)
    h[i,j] = h[j,i] = -(y[21:21+n]-y[21+n:21+2*n]-y[21+2*n:21+3*n]+y[21+3*n:])/(4*e**2)
    eig, u = np.linalg.eigh(h)
    cov = (u/np.maximum(eig,.06)) @ u.T
    reference_cov = cov.copy()
    rng = np.random.default_rng([cfg["namespace"],("G","P").index(law),1])
    records = []
    for _ in range(3):
        proposal = Proposal({"center":z,"covariance":cov},cfg)
        points = proposal.draw(rng,4096)
        logs = np.concatenate([logp(array) for array in np.array_split(points,128)])
        ratio = logs-proposal.logpdf(points)
        w = np.exp(ratio-logsumexp(ratio))
        records.append({"importance_ess":float(1/(w@w)),"log_p_range":float(np.ptp(logs)),
                        "region_mass":float(w@(p.transform(points)[:,-1]<cfg["peak_boundary"]))})
        z = w@points
        centered = points-z
        cov = (centered.T*w)@centered + .06*reference_cov
        print(law,"proposal fit",records[-1],flush=True)
    fit = {"center":z.tolist(),"covariance":cov.tolist(),"mode_code":p.transform(best[1]).tolist(),
           "hessian_eigenvalues":eig.tolist(),"fit_diagnostics":records,
           "optimizers":[{"log_density":r[0],"success":r[2],"message":r[3]} for r in rows]}
    S["write"](output/"proposal.json",fit)
    return fit


def refit_proposal(law, p, cfg, source, output):
    """Freeze a defensive mixture fitted on the earlier development traces."""
    fit = read(source/"proposal.json")
    arrays, training = [], {}
    for archive in sorted(source.glob("*.npz")):
        with np.load(archive,allow_pickle=False) as a:
            points = a["draws"][:,cfg["warmup"]:]
        arrays.append(points.reshape(-1,10))
        training[archive.name] = {"sha256":S["digest"](archive), "shape":list(points.shape)}
    points = np.concatenate(arrays)
    z = logit((points-p.lower)/p.width)
    rng = np.random.default_rng([cfg["namespace"],83,("G","P").index(law)])
    # Fit in whitened coordinates so the regularizer is meaningful across axes.
    mean = z.mean(0)
    root = np.linalg.cholesky(np.cov(z.T))
    x = np.linalg.solve(root,(z-mean).T).T
    count = 8
    centers = x[rng.choice(len(x),count,replace=False)]
    cov = np.broadcast_to(np.eye(10), (count,10,10)).copy()
    weights = np.full(count,1/count)
    objectives = []
    for _ in range(120):
        chol = np.linalg.cholesky(cov)
        standardized = np.linalg.solve(chol,(x[None]-centers[:,None]).swapaxes(1,2))
        joint = (np.log(weights)-np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1))[:,None]
        joint = joint-.5*np.sum(standardized**2,axis=1)
        ll = logsumexp(joint,axis=0)
        membership = np.exp(joint-ll)
        total = membership.sum(axis=1)
        centers = membership@x/total[:,None]
        delta = x[None]-centers[:,None]
        cov = np.einsum("kn,kni,knj->kij",membership,delta,delta,optimize=True)/total[:,None,None]
        cov += .025*np.eye(10)
        weights = total/len(x)
        objectives.append(float(ll.mean()))
    fit["mixture"] = {"weights":weights.tolist(),"centers":(mean+centers@root.T).tolist(),
                      "covariances":(root@cov@root.T).tolist(),"fit_mean_log_kernel":objectives}
    fit["training_archives"] = training
    fit["random_namespace_offset"] = 1
    S["write"](output/"proposal.json",fit)


def draw_transition_candidates(q, proposal, rngs, probability, axes, factor):
    """Choose a state-independent reversible kernel separately for each chain."""
    local = (np.array([rng.random() < probability for rng in rngs])
             if probability else np.zeros(len(rngs), dtype=bool))
    candidates = q.copy()
    for j, rng in enumerate(rngs):
        if local[j]:
            candidates[j, axes] += factor @ rng.standard_normal(len(axes))
        else:
            candidates[j] = proposal.draw(rng, 1)[0]
    return candidates, local


def local_update(fit, dimension):
    """Read the frozen random-walk block, preserving legacy full-vector proposals."""
    if "local_kernel" not in fit:
        return (fit.get("local_probability", 0.), np.arange(dimension),
                .48*np.linalg.cholesky(np.asarray(fit["covariance"])))
    block = fit["local_kernel"]
    probability, axes = block["probability"], np.asarray(block["axes"])
    covariance = np.asarray(block["covariance"], dtype=float)
    if (block["version"] != 1 or not 0 < probability < 1 or axes.ndim != 1
            or not axes.size or axes.dtype.kind not in "iu" or len(set(axes)) != len(axes)
            or np.any((axes < 0) | (axes >= dimension))
            or covariance.shape != (len(axes), len(axes)) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12)):
        raise ValueError("Invalid frozen local kernel")
    return probability, axes, np.linalg.cholesky(covariance)


def batch_transition(p, proposal, rngs, q, value, proxy, logq, candidate, local):
    """Advance the final direct or delayed Hastings transition in-place."""
    delayed = proxy is not None
    qnext = np.atleast_1d(proposal.logpdf(candidate))
    delta_q = np.where(local,0.,logq-qnext)
    theta = p.transform(candidate)
    valid = np.all((theta > p.lower) & (theta < p.upper), axis=1)
    p.calls["prior_boundary"] = p.calls.get("prior_boundary",0)+int((~valid).sum())
    if delayed:
        screen = np.full(len(q),-np.inf)
        screen[valid] = p.evaluate(candidate[valid], screen=True)
        d1 = screen-proxy+delta_q
        mask = np.log([rng.random() for rng in rngs]) < np.minimum(0.,d1)
    else:
        mask = valid.copy()
    proposed = p.evaluate(candidate[mask])
    correction = (screen[mask]-proxy[mask]) if delayed else -delta_q[mask]
    pass2 = np.log([rngs[j].random() for j in np.flatnonzero(mask)]) < np.minimum(0.,proposed-value[mask]-correction)
    ok = mask.copy()
    ok[mask] = pass2
    value[ok] = proposed[pass2]
    logq[ok] = qnext[ok]
    q[ok] = candidate[ok]
    if delayed:
        proxy[ok] = screen[ok]
    return np.where(valid,np.where(ok,2,mask.astype(np.uint8)),3)


def sample(law, method, p, fit, cfg, identity, output, resume, stop_after, extend_to, proposal_path, *, fixed_budget=None, initial=None, timing_hook=None):
    plan = read(S["PLAN"])["acceptance"]["mcmc"]
    if (law != p.target.r1_target["law"] or identity["cell"] != law
            or identity["target_sha256"] != content_id(p.target.r1_target)
            or identity["screen_sha256"] != content_id(p.target.r1_screen)):
        raise ValueError("Sampler identity differs from the bound numerical target")
    if ("tail_mixture" in fit and fit["tail_mixture"]["target_sha256"] != identity["target_sha256"]):
        raise ValueError("Tail proposal is registered for a different numerical target")
    setup_started = perf_counter()
    delayed = method == "delayed_acceptance_mh"
    hybrid, local_axes, local_factor = local_update(fit, len(p.lower))
    track_kernel = "local_kernel" in fit
    kernel_choices = []
    keys = [[cfg["namespace"]+fit.get("random_namespace_offset",0),("G","P").index(law),int(delayed),2,i] for i in range(cfg["chains"])]
    rngs = [np.random.default_rng(k) for k in keys]
    proposal = Proposal(fit,cfg)
    stem = f"{law}-{method}"
    path = output/f"{stem}.npz"
    q = np.stack([proposal.draw(rng,1)[0] for rng in rngs])
    # Start two chains in each region without selecting using injection truth.
    for i in range(cfg["chains"]):
        while (p.transform(q[i])[-1] < cfg["peak_boundary"]) != (i < 2):
            q[i] = proposal.draw(rngs[i],1)[0]
    if initial is not None:
        q = logit((np.asarray(initial)-p.lower)/p.width)
    identity = identity | {"proposal_sha256":S["digest"](proposal_path), "method":method}
    starts = p.transform(q)
    run_path = output/f"{stem}-run.json"
    report_path = output/f"{stem}.json"
    run_metadata = {"starts":starts.tolist(), "seed_keys":keys, "solver":solver_record(p)}
    previous_checks = []
    previous_time = 0.
    if resume:
        previous = read(run_path)
        identity = check_run_target(previous, identity, p)
        if previous != (identity | run_metadata):
            raise ValueError("Run manifest changed since checkpoint")
        with np.load(path,allow_pickle=False) as archive:
            if json.loads(archive["identity"].item()) != identity:
                raise ValueError("Checkpoint identity changed")
            q,value,logq = (archive[k] for k in ("z","value","q_logpdf"))
            proxy = archive["proxy"] if delayed else None
            for rng,state in zip(rngs,json.loads(archive["rng"].item()),strict=True):
                rng.bit_generator.state = state
            draws = list(archive["draws"].swapaxes(0,1))
            actions = list(archive["actions"].swapaxes(0,1))
            if track_kernel:
                choices = archive["local"]
                if choices.shape != archive["actions"].shape or choices.dtype != np.bool_:
                    raise ValueError("Invalid local-kernel checkpoint history")
                kernel_choices = list(choices.T)
            p.calls.update(json.loads(archive["calls"].item()))
            previous_time = float(archive["wall_seconds"])
            np.testing.assert_array_equal(draws[-1],p.transform(q))
        if report_path.exists():
            previous_checks = [r for r in read(report_path)["checks"] if r["n"] <= len(draws)]
    else:
        if run_path.exists():
            raise FileExistsError(run_path)
        S["write"](run_path,identity | run_metadata)
        value = p.evaluate(q)
        proxy = p.evaluate(q,screen=True) if delayed else None
        logq = proposal.logpdf(q)
        draws, actions = [], []

    toc = perf_counter()
    if timing_hook is not None:
        timing_hook("sampler_setup", len(draws), toc - setup_started)
    maximum = cfg["maximum"] if extend_to is None else extend_to
    if extend_to is not None:
        if not resume or extend_to <= cfg["maximum"]:
            raise ValueError("Use --extend-to above the original budget with --resume")
        extension_path = output/f"{stem}-extension.json"
        extension = {"prior_budget":cfg["maximum"],"new_budget":extend_to,
                     "checkpoint_transitions":len(draws)}
        if not extension_path.exists():
            S["write"](extension_path,extension)
        elif read(extension_path)["new_budget"] != extend_to:
            raise ValueError("Extension budget changed")
    if fixed_budget is not None:
        maximum = fixed_budget
    limit = maximum if stop_after is None else min(stop_after,maximum)
    for i in range(len(draws),limit):
        candidate, local = draw_transition_candidates(q, proposal, rngs, hybrid, local_axes, local_factor)
        try:
            actions_row = batch_transition(p, proposal, rngs, q, value, proxy, logq, candidate, local)
        except (ReferenceError, np.linalg.LinAlgError, FloatingPointError) as error:
            S["write"](output/f"{stem}-failure-{i+1}.json",{
                "iteration":i+1,"status":getattr(error,"status",type(error).__name__),
                "calls":p.calls,"last_checkpoint_sha256":S["digest"](path) if path.exists() else None})
            raise
        draws.append(p.transform(q))
        actions.append(actions_row)
        if track_kernel:
            kernel_choices.append(local)
        n = i+1
        if n % 256 == 0 or n == limit:
            write_started = perf_counter()
            atomic_npz(path, draws=np.swapaxes(draws,0,1), actions=np.swapaxes(actions,0,1),
                       z=q,value=value,proxy=[] if proxy is None else proxy,q_logpdf=logq,
                       rng=json.dumps([rng.bit_generator.state for rng in rngs]),identity=json.dumps(identity),
                       calls=json.dumps(p.calls),wall_seconds=previous_time+perf_counter()-toc,
                       **({"local": np.asarray(kernel_choices).T} if track_kernel else {}))
            if timing_hook is not None:
                now = perf_counter()
                timing_hook("checkpoint", n, now - write_started, now - toc)
        if n != maximum and (n < cfg["first_stop"] or (n-cfg["first_stop"]) % cfg["extension"]):
            continue
        diagnostic_started = perf_counter()
        stats = diagnose(np.swapaxes(draws,0,1),cfg["warmup"],REGION)
        rhat,bulk,tail = (np.array(stats[k],dtype=float) for k in ("rhat_rank","ess_bulk","ess_tail"))
        region = stats["region"]
        good = dict(rhat=bool(np.all(rhat<=plan["rhat_max"])),bulk=bool(np.all(bulk>=plan["bulk_ess_min"])),
                    tail=bool(np.all(tail>=plan["tail_ess_min"])),
                    crossings=min(region["transitions_per_chain"])>=cfg["min_crossings_per_chain"],
                    region_mcse=region["mean_mcse"] is not None and region["mean_mcse"]<=cfg["max_region_mcse"])
        timing = previous_time+perf_counter()-toc
        previous_checks.append({"n":n,"gates":good,"rhat_max":float(np.nanmax(rhat)),
            "bulk_min":float(np.nanmin(bulk)), "tail_min":float(np.nanmin(tail)),
            "crossings":region["transitions_per_chain"],"mass":region["mass"]})
        print(stem,previous_checks[-1],flush=True)
        report = {"status":"passed" if all(good.values()) else "unqualified","gates":good,
                  "warmup":cfg["warmup"],"diagnostics":stats,"checks":previous_checks,
                  "cost":p.calls,"wall_seconds":timing,"sha256":S["digest"](path),
                  "accepted":np.count_nonzero(np.array(actions)==2,axis=0).tolist()}
        S["write"](report_path,report)
        if timing_hook is not None:
            timing_hook("diagnostics", n, perf_counter() - diagnostic_started)
        if all(good.values()) and fixed_budget is None:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","refit","direct_mh","delayed_acceptance_mh"))
    parser.add_argument("law",choices=("G","P"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--extend-to",type=int)
    parser.add_argument("--training",type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    cfg = read(CONFIG)
    target,identity = load_target(a.law)
    p = Posterior(target,cfg)
    if a.mode == "fit":
        fit_proposal(a.law,p,cfg,a.output)
    elif a.mode == "refit":
        refit_proposal(a.law,p,cfg,a.training,a.output)
    else:
        method_path = a.output/f"{a.mode}-proposal.json"
        proposal_path = method_path if method_path.exists() else a.output/"proposal.json"
        sample(a.law,a.mode,p,read(proposal_path),cfg,identity,a.output,a.resume,a.stop_after,a.extend_to,
               proposal_path)


if __name__ == "__main__":
    main()
