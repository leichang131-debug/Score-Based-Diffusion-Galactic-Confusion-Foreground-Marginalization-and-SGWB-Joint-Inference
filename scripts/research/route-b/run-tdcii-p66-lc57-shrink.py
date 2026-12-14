#!/usr/bin/env python3
"""One-shot validation of two frozen Gaussian/learned mixture likelihoods."""
import argparse
from hashlib import sha256
import json
import platform
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

ROOT = Path.cwd()
SCRIPTS = ROOT/"scripts/research/route-b"
H = runpy.run_path(str(SCRIPTS/"run-tdcii-p66-lc57-repair.py"))
R = H["R"]
read, digest, check, arrays = (H[k] for k in ("read","digest","check","arrays"))
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc57-shrink.json"
EVIDENCE = R["ARCHIVE"]/"p66-tdcii-lc57-shrink"
REPAIR = R["ARCHIVE"]/"p66-tdcii-lc57-repair"
D = H["D"]


def settings():
    reg = read(CONFIG)
    for path, wanted in reg["hashes"].items():
        check(digest(ROOT/path)==wanted,f"Frozen input {path}")
    parent, cfg, phys, anchor, dirs, bounds = H["setup"]()
    before = [*parent["pilot"].values(),*parent["screen"].values(),
              *cfg["physical_namespaces"].values(),*cfg["synthetic_namespaces"].values(),
              *read(R["PREVIOUS_CONFIG"])["namespaces"].values(),
              phys["reserved_confirmation"],*H["L"]["M"]["LC5"]["setup"]()[-1]]
    after = [v for group in ("physical","mixture") for k,v in reg[group].items()
             if k.endswith(("_keys","_seed"))]
    check(len(after)==len(set(after)) and not set(after)&set(before),"Independent random namespaces")
    check(reg["family_size"]==cfg["primary"]["family_size"] and
          reg["bootstrap_draws"]==cfg["primary"]["bootstrap_samples"] and reg["alpha"]==0.05,
          "Original family and bootstrap")
    check(reg["lambdas"]==dict(primary=.50,comparison=.75) and reg["promotable"]=="primary"
          and reg["one_shot"] and not reg["lc58_confirmation_opened"] and reg["p66_long_chains_paused"],
          "Registered priority and scope")
    book = read(REPAIR/"fits/fits.json")
    for j in book["jobs"]:
        if j["arm"]=="moment-hybrid":
            original = reg["weights"][j["domain"]][str(j["seed"])]
            entry = j["saves"]["20000"]
            check(j["postjit_seconds"]<=cfg["cost"]["postjit_max_seconds"] and
                  j["compile_seconds"]<=cfg["cost"]["compile_max_seconds"] and
                  entry["updates"]==20000 and digest(ROOT/original)==entry["sha256"],"Original fit custody")
    return reg, parent, cfg, phys, anchor, dirs, bounds


def receipt(path,start,**payload):
    size = R["rss"]()
    check(size<=8*2**30,"8 GiB peak RSS budget")
    data = dict(config_sha256=digest(CONFIG),protocol_sha256=digest(EVIDENCE/"protocol.md"),
                runner_sha256=digest(Path(__file__)),wall_seconds=perf_counter()-start,peak_rss_bytes=size,
                platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,**payload)
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False,
                  default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
        stream.write("\n")


def fit_weight(reg,domain,seed):
    return R["ema"](ROOT/reg["weights"][domain][str(seed)])


def model(cfg, lam):
    import jax
    import jax.numpy as jnp

    base = H["make_model"](cfg,"moment-hybrid")
    gl = np.log1p(-lam) if lam<1 else -np.inf
    bl = np.log(lam) if lam else -np.inf

    def normal(z):
        return -.5*jnp.sum(z*z+np.log(2*np.pi))

    def density(w,z,q,t):
        return jnp.logaddexp(gl+normal(z),bl+base["single_log"](w,z,q,t))

    def field(w,z,q,t):
        s,h = base["single_field"](w,z,q,t)
        resid = s+z
        r = jax.nn.sigmoid(bl-gl+base["single_log"](w,z,q,t)-normal(z))
        return -z+r*resid, -z.size+r*(h+z.size)+r*(1-r)*jnp.dot(resid,resid)

    def direction(w,z,q,dz,dq):
        grad_z,grad_q = jax.grad(density,argnums=(1,2))(w,z,q,0.)
        return dz@grad_z+dq@grad_q

    return dict(log=jax.jit(jax.vmap(density,in_axes=(None,0,0,0))),
                single_log=jax.jit(density),single_field=jax.jit(field),
                parameter=jax.jit(jax.vmap(direction,in_axes=(None,0,0,0,0))),
                density_vec=jax.jit(jax.grad(density,argnums=1)),
                trace_vec=jax.jit(jax.hessian(density,argnums=1)))


def prior_sets():
    """Read previously used LC5.6/LC5.7 hashes only, never locked material."""
    collections = []
    for path in (R["ARCHIVE"]/"p66-tdcii-lc56",H["OLD"]/"physical/cohort"):
        hist = read(path/"physical.json")
        hashes = {}
        for k,column in (("noise_hash","noise_hashes"),("foreground_hash","foreground_hashes")):
            hashes[k] = {h for s in hist["splits"].values() for h in s[column]}
        hashes["observation_hash"] = set()
        for split in hist["splits"]:
            with np.load(path/f"{split}.npz",allow_pickle=False) as os:
                hashes["observation_hash"].update(os["observation_sha256"].tolist())
        hashes["theta"] = arrays(path/"reference.npz")["theta"]
        collections.append(hashes)
    for stage in ("pilot","screen"):
        with np.load(REPAIR/stage/"observations.npz",allow_pickle=False) as old:
            collections.append({k:old[k] for k in ("theta","noise_hash","foreground_hash","observation_hash")})
    return collections


def check_new(physical):
    seen = prior_sets()
    theta = {row.tobytes() for row in physical["theta"]}
    check(len(theta)==len(physical["theta"]),"Unique parameter nodes")
    check(not any(theta.intersection(x.tobytes() for x in rec["theta"]) for rec in seen),"Prior parameter overlap")
    for k in ("noise_hash","foreground_hash","observation_hash"):
        values = set(physical[k])
        check(len(values)==len(physical["y"]) and not any(values.intersection(rec[k]) for rec in seen),k)
    for i in range(len(physical["theta"])):
        use = physical["center"]==i
        gh,ph = physical["is_p"][use],physical["replicate"][use]
        n = 16 if physical["stress"][i] else 32
        check(np.array_equal(np.sort(ph[gh]),np.arange(n)) and np.array_equal(np.sort(ph[~gh]),np.arange(n)),
              "Unique balanced G/P observations and replicate indices")


def generate_physical(root,reg,parent,cfg,phys,anchor,dirs,bounds):
    start = perf_counter()
    preflight = root/"preflight.json"
    check(read(preflight)["passed"],"Numerical preflight before physical observations")
    scratch = root/"physical-simulation"
    scratch.mkdir()
    # The established generator enforces its original fit and pilot custody
    # before simulation. Bind this screen to the same existing source ledger,
    # and pass the newly registered physical streams through its normal API.
    (scratch/"fits").symlink_to(REPAIR/"fits",target_is_directory=True)
    (scratch/"pilot").symlink_to(REPAIR/"pilot",target_is_directory=True)
    (scratch/"pilot-analysis.json").symlink_to(REPAIR/"pilot-analysis.json")
    metadata = dict(policy=reg["physical"],fits_sha256=digest(REPAIR/"fits/fits.json"),
                    pilot_sha256=digest(REPAIR/"pilot-analysis.json"))
    (scratch/"screen-registration.json").write_text(json.dumps(metadata)+"\n")
    out = scratch/"screen"
    out.mkdir()
    H["simulate"](out,parent,cfg,phys,anchor,dirs,bounds,"screen")
    check_new(arrays(out/"observations.npz"))
    out.rename(root/"physical")
    receipt(root/"physical/independence.json",start,passed=True,
            physical_sha256=digest(root/"physical/observations.npz"),
            generator_sha256=digest(root/"physical/generation.json"),
            compared_historical_cohorts=["LC5.6","LC5.7","LC5.7 repair pilot","LC5.7 repair screen"],
            matched_centers_G_P=True,reused_noise_foreground_or_observation=0,old_theta_matches=0)


def synthetic(root,reg,parent,cfg,dirs,bounds):
    start = perf_counter()
    check(read(root/"preflight.json")["passed"],"Numerical preflight before mixture observations")
    policy = {**reg["mixture"],"broad_centers":reg["mixture"]["broad_centers"]}
    theta,stress = H["centers"](parent,policy,dirs,bounds,"screen")
    old_repair = arrays(REPAIR/"screen/mixture.npz")
    old_raw = arrays(H["OLD"]/"synthetic/mixture.npz")
    width = np.diff(bounds,axis=1).ravel()
    q = 2*(theta-bounds[:,0])/width-1
    seen = {row.tobytes() for row in old_repair["test_centers"]}
    check(not seen.intersection(row.tobytes() for row in theta),"Independent mixture condition design")
    seen_original = np.unique(np.vstack([old_raw[f"{s}/q"] for s in ("train","dev","direction_test","ten_test")]),axis=0)
    check(np.min(np.linalg.norm(q[:,None]-seen_original[None],axis=-1))>1e-12,"Old mixture conditions excluded")
    count = reg["mixture"]["repeats"]
    batch = np.repeat(q,count,axis=0)
    dq = 2*dirs/width
    axis = dq[1]/np.linalg.norm(dq[1])
    rng = np.random.default_rng(reg["mixture"]["draw_keys"])
    white = rng.standard_normal((len(batch),D))
    mu = R["mu_at"](batch,axis)
    white[:,0] = rng.choice([-1.,1.],len(batch))*mu+np.sqrt(1-mu**2)*white[:,0]
    y = white@R["bases"]().T
    old_y = np.vstack([old_raw[f"{s}/z"] for s in ("train","dev","direction_test","ten_test")]+[old_repair["observation"]])
    new_ids = {H["J"].row_hash(row) for row in y}
    check(len(new_ids)==len(y) and not new_ids.intersection(H["J"].row_hash(row) for row in old_y),
          "No synthetic observation overlap")
    offsets = np.asarray(cfg["synthetic_pair_u"])
    pairs = batch[:,None,None,:]+offsets[None,None,:,None]*dq[None,:,None,:]
    check(np.max(np.abs(pairs))<1.,"Registered mixture pair inside code bounds")
    dev = R["mix_log"](y,batch,axis)
    exact = R["mix_log"](y[:,None,None,:],pairs,axis)-dev[:,None,None]
    raw = -.5*np.sum(y*y+np.log(2*np.pi),axis=1)
    path = root/"synthetic.npz"
    np.savez_compressed(path,theta=theta,stress=stress,bounds=bounds,center=np.repeat(np.arange(len(q)),count),
                        y=y,q=batch,pair_q=pairs,exact_log=dev,exact_delta=exact,gaussian_log=raw)
    receipt(root/"synthetic.json",start,sha256=digest(path),centers=len(theta),observations=len(y),
            mixture_expected_mean=0.,mixture_expected_covariance="identity",previous_cohort_overlap=0,
            draws_namespace=reg["mixture"]["draw_keys"])


def probe_coordinates(source,domain,dirs):
    if domain=="physical":
        broad = np.flatnonzero(source["is_p"] & ~source["stress"][source["center"]])
        i = broad[len(broad)//2]
        return source["y"][i:i+1],source["theta"][source["center"][i]]
    q = source["q"]
    i = len(q)//2
    bounds = source["bounds"]
    return source["y"][i:i+1],bounds[:,0]+(q[i]+1)*.5*np.diff(bounds,axis=1).ravel()


def preflight(root,reg,cfg,dirs,bounds):
    import jax
    from scipy.integrate import quad

    start = perf_counter()
    jax.config.update("jax_enable_x64",True)
    hist = arrays(REPAIR/"screen/observations.npz")
    cov = R["covariance_kernel"](arrays(H["OLD"]/"kernel/kernel.npz"))
    old = arrays(REPAIR/"screen/mixture.npz")
    y,theta = probe_coordinates(hist,"physical",dirs)
    y_syn,q_syn = old["observation"][:1],old["condition"][0]
    theta_syn = bounds[:,0]+(q_syn+1)*.5*np.diff(bounds,axis=1).ravel()
    records = {}
    for label,lam in reg["lambdas"].items():
        m = model(cfg,lam)
        for seed in reg["seeds"]:
            w = fit_weight(reg,"physical",seed)
            err = H["fixed_observation_controls"](m,w,cov,y,theta,bounds,dirs,cfg)
            s = H["fixed_observation_controls"](m,fit_weight(reg,"mixture",seed),None,y_syn,theta_syn,bounds,
                                               dirs,cfg,domain="mixture")
            check(err["passed"] and s["passed"],f"Preflight {label}/{seed}")
            records[f"{label}/{seed}"] = dict(physical=err,mixture=s)
    z,q,_ = H["online_transform"](cov(theta),y,theta,bounds)
    seeded = fit_weight(reg,"physical",reg["seeds"][0])
    for lam in (0.,1.):
        m = model(cfg,lam)
        exact = -.5*np.sum(z*z+np.log(2*np.pi)) if lam==0 else float(
            H["make_model"](cfg,"moment-hybrid")["single_log"](seeded,z[0],q[0],0.))
        check(abs(float(m["single_log"](seeded,z[0],q[0],0.))-exact)<1e-12,"Endpoint limits")
    base = H["make_model"](cfg,"moment-hybrid")
    moment_error = 0.
    for domain in ("physical","mixture"):
        for seed in reg["seeds"]:
            w = fit_weight(reg,domain,seed)
            for cond in (q[0],q_syn):
                for time in (0.,.25,1.):
                    mu,vari,delta = (np.asarray(x) for x in base["distribution"](w,cond,time))
                    moment_error=max(moment_error,np.max(np.abs(mu)),np.max(np.abs(vari+delta**2-1)))
                    for j in range(cfg["optimizer"]["rank"]):
                        a,b,h = mu[j],vari[j],delta[j]
                        def density(x):
                            return (np.exp(-.5*(x-a-h)**2/b)+np.exp(-.5*(x-a+h)**2/b))/(2*np.sqrt(2*np.pi*b))
                        m0 = quad(density,-np.inf,np.inf,epsabs=1e-11)[0]
                        m2 = quad(lambda x:x*x*density(x),-np.inf,np.inf,epsabs=1e-11)[0]
                        moment_error=max(moment_error,abs(m0-1),abs(m2-1))
    check(moment_error<1e-9,"Normalized constituent and mixed VP moments")
    receipt(root/"preflight.json",start,passed=True,source="archived development probes only",checks=records,
            endpoint_limits_passed=True,max_quadrature_moment_error=moment_error,used_for_primary=False)



def compact(values,centers,cfg):
    p = cfg["primary"]
    return H["summarize"](values,centers,.05/p["family_size"],p["bootstrap_seed"],p["bootstrap_samples"])


def physical_metrics(x,reference,domain,cfg):
    center,p = domain["center"],domain["is_p"]
    wide = ~domain["stress"][center]
    teacher = domain["teacher"]
    m = len(x)
    delta = np.stack([a["score"]-reference for a in x])
    risk = delta**2+2*delta*(reference-teacher)
    nll = np.stack([a["nll"] for a in x])
    mean_s = delta.mean(0)
    p_sel = wide & p
    summarize = lambda z, sel: compact(z[sel],center[sel],cfg)
    return dict(risk=summarize(risk.mean(0),p_sel),
                risk_by_seed=[summarize(a,p_sel) for a in risk],
                P_nll=summarize(nll.mean(0),p_sel),
                G_nll=summarize(nll.mean(0),wide & ~p),
                P_nll_by_seed=[summarize(a,p_sel) for a in nll],
                G_nll_by_seed=[summarize(a,wide & ~p) for a in nll],
                P_relative_score=summarize(mean_s,p_sel),
                P_absolute_score=summarize(mean_s+reference,p_sel),
                G_relative_score=summarize(mean_s,wide & ~p),
                P_stress_relative_score=summarize(mean_s,~wide & p),
                G_stress_relative_score=summarize(mean_s,~wide & ~p),
                P_D2=summarize((delta**2).mean(0),p_sel),
                P_cross=summarize((2*delta*(reference-teacher)).mean(0),p_sel))


def physical_prediction(data, ops, w):
    log = np.asarray(ops["log"](w,data["z"],data["q"],np.zeros(len(data["z"]))))+data["det"]
    score = np.asarray(ops["parameter"](w,data["z"],data["q"],data["dz"],data["dq"]))[:,0]+data["ddet"]
    check(np.isfinite(log).all() and np.isfinite(score).all(),"Finite likelihood and parameter-score predictions")
    return dict(score=score,nll=(data["exact_log"]-log)/D)


def mixture_prediction(syn,ops,w):
    y,q,qpair = syn["y"],syn["q"],syn["pair_q"]
    ypair = np.broadcast_to(y[:,None,None,:],qpair.shape[:-1]+(D,))
    log = np.asarray(ops["log"](w,y,q,np.zeros(len(y))))
    pair = np.asarray(ops["log"](w,ypair.reshape(-1,D),qpair.reshape(-1,10),
                                 np.zeros(np.prod(qpair.shape[:-1])))).reshape(qpair.shape[:-1])
    check(np.isfinite(log).all() and np.isfinite(pair).all(),"Finite synthetic predictions")
    return dict(log=log,delta=pair-log[:,None,None])


def timing(ops,w,cov,observations,reference,expected,cfg):
    cost = cfg["cost"]
    choices = np.flatnonzero(observations["is_p"] & ~observations["stress"][observations["center"]])
    n = cost["timing_cases"]
    take = choices[np.linspace(0,len(choices)-1,n,dtype=int)]

    def transformed(i):
        theta = observations["theta"][observations["center"][i]]
        z,q,d = H["online_transform"](cov(theta),observations["y"][i:i+1],theta,observations["bounds"])
        return z[0],q[0],d

    z,q,det = transformed(take[0])
    step = perf_counter()
    compiled = ops["single_log"].lower(w,z,q,0.).compile()
    compile_s = perf_counter()-step

    def call(i):
        z,q,d = transformed(i)
        return float(compiled(w,z,q,0.))+d

    step = perf_counter()
    call(take[0])
    first = perf_counter()-step
    seconds, values = [],[]
    for i in take:
        now = perf_counter()
        values.append(call(i))
        seconds.append(perf_counter()-now)
    error = np.max(np.abs(np.array(values)-(reference[take]-D*expected[take])))
    p95 = float(np.quantile(seconds,.95)*1000)
    check(error<1e-7,"Full candidate likelihood agrees with vectorized API")
    return dict(passed=p95<=cost["p95_full_ms"] and compile_s<=cost["compile_max_seconds"],
                p95_ms=p95,median_ms=float(np.median(seconds)*1000),compile_seconds=compile_s,
                first_call_seconds=first,values=values,seconds=seconds,take=take,online_abs_error_nat=error,ode_nfe=0)


def analyze(root,reg,parent,cfg,phys,anchor,dirs,bounds):
    import jax

    start = perf_counter()
    jax.config.update("jax_enable_x64",True)
    verify_inputs(root)
    domain = arrays(root/"physical/observations.npz")
    syn = arrays(root/"synthetic.npz")
    data = H["score_data"](domain)
    cov = R["covariance_kernel"](arrays(H["OLD"]/"kernel/kernel.npz"))
    y,theta = probe_coordinates(domain,"physical",dirs)
    y2,theta2 = probe_coordinates(syn,"mixture",dirs)
    zero = np.sqrt(np.mean(syn["exact_delta"]**2))
    policy = cfg["primary"]
    limit = min(policy["mixture_pair_abs"],policy["mixture_pair_ratio"]*zero)
    results = {}
    output = dict(center=domain["center"],is_p=domain["is_p"],stress=domain["stress"],
                  reference=domain["reference"],teacher=domain["teacher"],exact_log=data["exact_log"],
                  mixture_exact=syn["exact_delta"])
    unshrunk = H["make_model"](cfg,"moment-hybrid")
    historic = [physical_prediction(data,unshrunk,fit_weight(reg,"physical",s)) for s in reg["seeds"]]
    for label,lam in reg["lambdas"].items():
        m = model(cfg,lam)
        preds, mixture, numeric, times = [], {}, {}, {}
        for i,seed in enumerate(reg["seeds"]):
            w = fit_weight(reg,"physical",seed)
            pred = physical_prediction(data,m,w)
            odds = logit(lam)-D*historic[i]["nll"]
            expected_r = expit(odds)*(historic[i]["score"]-domain["reference"])
            check(np.max(np.abs(pred["score"]-domain["reference"]-expected_r))<1e-8,
                  "Responsibility-weighted parameter score identity")
            preds.append(pred)
            wm = fit_weight(reg,"mixture",seed)
            pm = mixture_prediction(syn,m,wm)
            error = np.sqrt(np.mean((pm["delta"]-syn["exact_delta"])**2))
            mixture[str(seed)] = dict(rmse=error,threshold=limit,passed=bool(error<=limit),
                                      direction_rmse=np.sqrt(np.mean((pm["delta"]-syn["exact_delta"])**2,axis=(0,2))))
            try:
                times[str(seed)] = timing(m,w,cov,domain,data["exact_log"],pred["nll"],cfg)
                numeric[f"physical/{seed}"] = H["fixed_observation_controls"](
                    m,w,cov,y,theta,bounds,dirs,cfg)
                numeric[f"mixture/{seed}"] = H["fixed_observation_controls"](
                    m,wm,None,y2,theta2,bounds,dirs,cfg,domain="mixture")
            except (ValueError,RuntimeError,ArithmeticError) as error:
                numeric[f"error/{seed}"] = dict(passed=False,error=str(error))
            for k,v in pred.items():
                output[f"{label}/{seed}/{k}"] = v
            for k,v in pm.items():
                output[f"{label}/{seed}/mixture_{k}"] = v
            print(label,seed,"screen evaluated",flush=True)
        metrics = physical_metrics(preds,domain["reference"],domain,cfg)
        gates = assess(metrics,mixture,numeric,times,policy,reg["seeds"])
        results[label] = dict(lambda_value=lam,metrics=metrics,mixture=mixture,numerical=numeric,timing=times,
                              gates=gates,passed=all(gates.values()))
    primary = reg["promotable"]
    selected = primary if results[primary]["passed"] else None
    path = root/"screen-predictions.npz"
    np.savez_compressed(path,**output)
    receipt(root/"screen-decision.json",start,result=results,
            unshrunk_comparison=physical_metrics(historic,domain["reference"],domain,cfg),
            physical_sha256=digest(root/"physical/observations.npz"),mixture_sha256=digest(root/"synthetic.npz"),
            predictions_sha256=digest(path),weights=reg["weights"],primary=primary,selected=selected,
            comparison_eligible_for_promotion=False,
            status="eligible_to_freeze_lc58" if selected else "no_candidate",
            lc58_confirmation_opened=False,p66_long_chains_paused=True,
            synthetic_zero_pair_rmse=zero,synthetic_pair_gate=limit,
            backend=jax.default_backend(),jax_version=jax.__version__,
            n_broad_per_law=int(np.count_nonzero(~domain["stress"][domain["center"]])//2))


def assess(m,mixture,numeric,times,threshold,seeds):
    return dict(ACC_AST=bool(m["risk"]["adjusted_upper"]<=threshold["excess_risk_limit"]),
                P_nll=bool(m["P_nll"]["adjusted_upper"]<=threshold["excess_nll_limit"]),
                G_nll=bool(m["G_nll"]["adjusted_upper"]<=threshold["excess_nll_limit"]),
                known_mixture=all(e["passed"] for e in mixture.values()),
                numerical=len(numeric)==2*len(seeds) and all(e["passed"] for e in numeric.values()),
                cost=len(times)==len(seeds) and all(e["passed"] for e in times.values()))


def verify_inputs(root):
    check(read(root/"preflight.json")["passed"],"Passed preflight")
    receipt = read(root/"physical/independence.json")
    gen = read(root/"physical/generation.json")
    physical = root/"physical/observations.npz"
    synth = root/"synthetic.npz"
    check(receipt["passed"] and digest(physical)==receipt["physical_sha256"]==gen["archive_sha256"]
          and receipt["generator_sha256"]==digest(root/"physical/generation.json")
          and gen["reserved_opened"] is False and gen["n_observations"]==16768,"Physical receipt")
    check(read(root/"synthetic.json")["sha256"]==digest(synth),"Mixture receipt")
    check_new(arrays(physical))


def check_manifest(receipt, expected_decision_sha):
    check(receipt["config_sha256"]==digest(CONFIG)
          and receipt["protocol_sha256"]==digest(EVIDENCE/"protocol.md")
          and receipt["runner_sha256"]==expected_decision_sha, "Frozen decision source")


def verify(root,reg,cfg):
    start = perf_counter()
    verify_inputs(root)
    decision = read(root/"screen-decision.json")
    check_manifest(decision,digest(Path(__file__)))
    f = root/"screen-predictions.npz"
    syn = arrays(root/"synthetic.npz")
    data = arrays(f)
    p = cfg["primary"]
    check(digest(f)==decision["predictions_sha256"]
          and digest(root/"physical/observations.npz")==decision["physical_sha256"]
          and digest(root/"synthetic.npz")==decision["mixture_sha256"]
          and reg["weights"]==decision["weights"],"Frozen results")
    case_count = cfg["cost"]["timing_cases"]
    zero = np.sqrt(np.mean(syn["exact_delta"]**2))
    limit = min(p["mixture_pair_abs"],p["mixture_pair_ratio"]*zero)
    np.testing.assert_allclose([decision["synthetic_zero_pair_rmse"],decision["synthetic_pair_gate"]],
                               [zero,limit],atol=1e-12,rtol=0)
    for label,row in decision["result"].items():
        reconstructed = [dict(score=data[f"{label}/{seed}/score"],nll=data[f"{label}/{seed}/nll"])
                         for seed in reg["seeds"]]
        metrics = physical_metrics(reconstructed,data["reference"],data,cfg)
        for k in ("risk","P_nll","G_nll"):
            for opt in ("mean","adjusted_upper","cluster_values"):
                np.testing.assert_allclose(metrics[k][opt],row["metrics"][k][opt],rtol=1e-11,atol=1e-11)
        for seed in reg["seeds"]:
            mix = row["mixture"][str(seed)]
            error = np.sqrt(np.mean((data[f"{label}/{seed}/mixture_delta"]-syn["exact_delta"])**2))
            np.testing.assert_allclose(error,mix["rmse"],rtol=1e-11,atol=1e-11)
            check(mix["passed"]==bool(error<=limit),"Known-mixture pair limit")
            if str(seed) in row["timing"]:
                clock = row["timing"][str(seed)]
                check(len(clock["seconds"])==case_count,"Steady timing denominator")
                np.testing.assert_allclose(np.quantile(clock["seconds"],.95)*1000,clock["p95_ms"])
                want = data["exact_log"]-D*data[f"{label}/{seed}/nll"]
                np.testing.assert_allclose(np.array(want)[clock["take"]],clock["values"],rtol=0,atol=1e-7)
        check(row["gates"]==assess(metrics,row["mixture"],row["numerical"],row["timing"],p,reg["seeds"])
              and row["passed"]==all(row["gates"].values()),"All original gates")
    selected = reg["promotable"] if decision["result"][reg["promotable"]]["passed"] else None
    check(decision["selected"]==selected and not decision["lc58_confirmation_opened"] and
          decision["p66_long_chains_paused"],"Frozen priority and execution scope")
    receipt(root/"replay.json",start,verified=True,primary=decision["primary"],selected=selected,
            observations=len(data["center"]),synthetic_observations=len(syn["y"]),broad_per_law=decision["n_broad_per_law"],
            screen_decision_sha256=digest(root/"screen-decision.json"),
            lc58_confirmation_opened=False,p66_long_chains_paused=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("preflight","generate-physical","generate-mixture","screen","verify"))
    parser.add_argument("--root",type=Path,required=True)
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    reg,parent,cfg,phys,anchor,dirs,bounds = settings()
    fn,args = {
        "preflight":(preflight,(reg,cfg,dirs,bounds)),
        "generate-physical":(generate_physical,(reg,parent,cfg,phys,anchor,dirs,bounds)),
        "generate-mixture":(synthetic,(reg,parent,cfg,dirs,bounds)),
        "screen":(analyze,(reg,parent,cfg,phys,anchor,dirs,bounds)),
        "verify":(verify,(reg,cfg)),
    }[a.stage]
    target = {"preflight":"preflight.json","generate-physical":"physical","generate-mixture":"synthetic.npz",
              "screen":"screen-decision.json","verify":"replay.json"}[a.stage]
    check(not (a.root/target).exists(),f"Existing {target}")
    fn(a.root,*args)


if __name__=="__main__":
    main()
