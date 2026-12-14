#!/usr/bin/env python3
"""Ordered LC5.7 repair, independent variance pilot and one-shot screen."""
import argparse
from copy import deepcopy
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import expit
from scipy.stats import norm

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts/research/route-b"
R = runpy.run_path(str(SCRIPTS / "run-tdcii-p66-lc57.py"))
L = R["LC56"]
J = R["J"]
read, digest, check, arrays = (R[k] for k in ("read", "digest", "check", "numpy_archive"))
OLD = R["ARCHIVE"] / "p66-tdcii-lc57"
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc57-repair.json"
EVIDENCE = R["ARCHIVE"] / "p66-tdcii-lc57-repair"
D = 60
KIND = {"linear-full": "linear", "symmetric-full": "symmetric", "moment-hybrid": "moment"}


def receipt(path, start, **data):
    import json
    import platform
    import sys

    row = dict(config_sha256=digest(CONFIG), protocol_sha256=digest(EVIDENCE / "protocol.md"),
               runner_sha256=digest(Path(__file__)), wall_seconds=perf_counter()-start,
               peak_rss_bytes=R["rss"](), platform=platform.platform(),
               python=sys.version.split()[0], numpy=np.__version__, **data)
    check(row["peak_rss_bytes"] <= 8*2**30, "Registered RSS budget")
    with path.open("x") as out:
        json.dump(row, out, allow_nan=False, indent=2,
                  default=lambda a: a.tolist() if isinstance(a, np.ndarray) else a.item())
        out.write("\n")
    return row


def setup():
    reg = read(CONFIG)
    for name, sha in reg["hashes"].items():
        check(digest(ROOT/name) == sha, f"Input hash changed {name}")
    cfg, phys, anchor, dirs, bounds = R["settings"]()
    blocked = set(cfg["physical_namespaces"].values()) | set(cfg["synthetic_namespaces"].values())
    blocked |= set(L["M"]["LC5"]["setup"]()[-1]) | {phys["reserved_confirmation"]}
    blocked |= set(read(R["PREVIOUS_CONFIG"])["namespaces"].values())
    tokens = [v for name in ("pilot", "screen") for k, v in reg[name].items()
              if k.endswith("_key") or k.endswith("_keys") or k=="design_seed"]
    check(len(tokens)==len(set(tokens)) and not blocked.intersection(tokens), "RNG namespace collision")
    check(reg["long_chains_paused"] and not reg["reserved_opened"], "Execution scope")
    return reg, cfg, phys, anchor, dirs, bounds


def make_model(cfg, arm):
    """Reuse the projected controls, and specialize their same-basis Hybrid."""
    kind = KIND[arm]
    if kind != "moment":
        return R["model"](cfg,kind,1,1)
    import jax
    import jax.numpy as jnp

    # Keep the shared optimizer, stochastic draws, loss, VP flow and scalar
    # density implementation. Only the conditional moment parameterization changes.
    jax.config.update("jax_enable_x64", True)
    o = cfg["optimizer"]
    u = jnp.asarray(R["bases"]())
    rank, width = o["rank"], o["hidden"]

    def initialize(seed):
        key = jax.random.PRNGKey(seed)
        return dict(encoder=.1*jax.random.normal(key,(10,width),dtype=jnp.float64),
                    bias=jnp.zeros(width),head=jnp.zeros((width,rank)),offset=jnp.zeros(rank))

    def distribution(w,q,t):
        h = jnp.tanh(q@w["encoder"]+w["bias"])@w["head"]+w["offset"]
        signal = jnp.exp(-t*(o["beta_start"]+.5*(o["beta_end"]-o["beta_start"])*t))
        dx = jnp.pad(.97*jax.nn.sigmoid(h),(0,D-rank))
        return jnp.zeros(D), 1-signal*dx**2, jnp.sqrt(signal)*dx

    def log(w,z,q,t):
        mean,var,delta = distribution(w,q,t)
        x = z@u-mean
        a = x*delta/var
        return jnp.sum(-.5*((x*x+delta**2)/var+jnp.log(2*jnp.pi*var))+
                       jnp.logaddexp(a,-a)-np.log(2.))

    def field(w,z,q,t):
        mean,var,delta = distribution(w,q,t)
        x = z@u-mean
        k = delta/var
        h = jnp.tanh(k*x)
        return u @ (-x/var+k*h), jnp.sum(-1/var+k*k*(1-h*h))

    def parameter(w,z,q,dz,dq):
        a,b = jax.grad(log,argnums=(1,2))(w,z,q,0.)
        return dz@a+dq@b

    batch_log = jax.jit(jax.vmap(log, in_axes=(None,0,0,0)))
    batch_field = jax.jit(jax.vmap(field, in_axes=(None,0,0,0)))
    batch_parameter = jax.jit(jax.vmap(parameter,in_axes=(None,0,0,0,0)))
    return dict(init=initialize, log=batch_log, field=batch_field, parameter=batch_parameter,
                single_log=jax.jit(log), single_field=jax.jit(field), distribution=jax.jit(distribution),
                density_vec=jax.jit(jax.grad(log,argnums=1)),trace_vec=jax.jit(jax.hessian(log,argnums=1)),
                **moment_optimizer(o,batch_log,batch_field,batch_parameter))


def moment_optimizer(o, log, field, parameter):
    import jax
    import jax.numpy as jnp
    import optax

    optimizer = optax.adamw(o["learning_rate"],weight_decay=o["weight_decay"])

    def loss(w,a,t,e):
        s = jnp.exp(-t*(o["beta_start"]+.5*(o["beta_end"]-o["beta_start"])*t))
        sigma = jnp.sqrt(1-s)
        x = jnp.sqrt(s)[:,None]*a["z"]+sigma[:,None]*e
        score,_ = field(w,x,a["q"],t)
        dsm = jnp.mean((sigma[:,None]*score+e)**2)
        nll = -jnp.mean(log(w,a["z"],a["q"],jnp.zeros_like(t))+a["det"])/D
        prediction = parameter(w,a["z"],a["q"],a["dz"],a["dq"])+a["ddet"]
        weight = 1/jnp.maximum(o["score_floor"],a["fisher"])**2
        joint = J.supervision_loss(prediction,a["joint"],weight)/weight.shape[1]
        return dsm+o["lambda_nll"]*nll+o["lambda_joint"]*joint

    def block(carry,data):
        def step(state,_):
            p,ema,opt,rng = state
            rng,draw,time,noise = jax.random.split(rng,4)
            n = o["batch"]
            ids = jax.random.randint(draw,(n,),0,len(data["z"]))
            a = {k:v[ids] for k,v in data.items()}
            t = jax.random.uniform(time,(n,),minval=.001,maxval=.999,dtype=jnp.float64)
            e = jax.random.normal(noise,(n,D),dtype=jnp.float64)
            value,grads = jax.value_and_grad(loss)(p,a,t,e)
            change,opt = optimizer.update(grads,opt,p)
            p = optax.apply_updates(p,change)
            decay = o["ema"]
            ema = jax.tree.map(lambda old,new:decay*old+(1-decay)*new,ema,p)
            return (p,ema,opt,rng),value
        return jax.lax.scan(step,carry,None,length=o["block"])
    return dict(update=jax.jit(block),optimizer=optimizer)


def fit(root,reg,cfg,phys):
    import jax
    import jax.numpy as jnp

    start = perf_counter()
    jax.config.update("jax_enable_x64", True)
    rows = []
    for domain,subdir in (("physical","physical"),("mixture","synthetic")):
        observations = R["dataset"](domain,OLD/subdir,"train",phys)
        training = {k:jnp.asarray(observations[k]) for k in
                    ("z","q","dz","dq","joint","fisher","det","ddet")}
        check(len(training["z"])==1024, "Training contract")
        for arm in reg["arms"]:
            ops = make_model(cfg,arm)
            for seed in reg["model_seeds"]:
                tag = f"{domain}-{arm}-{seed}"
                target = root/tag
                target.mkdir()
                w = ops["init"](seed)
                state = (w,w,ops["optimizer"].init(w),jax.random.PRNGKey(seed+17))
                begin = perf_counter()
                update = ops["update"].lower(state,training).compile()
                compile_s = perf_counter()-begin
                check(compile_s<=cfg["cost"]["compile_max_seconds"], "Compile budget")
                saves = {}
                times = []
                hist = []
                wall = None
                o = cfg["optimizer"]
                for n in range(o["block"],max(o["updates"])+1,o["block"]):
                    ts = perf_counter()
                    state,value = update(state,training)
                    hist.append(float(np.asarray(value).mean()))
                    times.append(perf_counter()-ts)
                    seconds = sum(times)
                    check(np.isfinite(hist[-1]) and seconds<=cfg["cost"]["postjit_max_seconds"] and
                          R["rss"]()<=cfg["cost"]["peak_rss_gib"]*2**30,"Training budget or finite loss")
                    if n in o["updates"]:
                        path = target/f"ema-{n}.npz"
                        R["save_state"](path,state,hist,n)
                        saves[str(n)] = dict(file=f"{tag}/{path.name}",sha256=digest(path),seconds=seconds,updates=n)
                    if seconds<=cfg["cost"]["equal_wall_seconds"]:
                        wall = state,hist.copy(),n,seconds
                check(wall is not None,"Equal-clock checkpoint")
                w0,loss,n,s = wall
                path = target/"ema-wall.npz"
                R["save_state"](path,w0,loss,n)
                saves["wall"] = dict(file=f"{tag}/{path.name}",sha256=digest(path),seconds=s,updates=n)
                rows.append(dict(domain=domain,arm=arm,seed=seed,compile_seconds=compile_s,
                                 postjit_seconds=seconds,saves=saves,status="ok"))
                print(tag, f"{seconds:.2f}s post-compile",flush=True)
    receipt(root/"fits.json",start,jobs=rows,rows_per_fit=1024,test_data_opened=False,
            backend=jax.default_backend(),jax=jax.__version__)


def expected_g(ops,w,conditions,gauges,dq,basis):
    """Conditional Gaussian expectation at each center, integrated by coordinate."""
    import jax
    import jax.numpy as jnp

    def one(q):
        return jax.jvp(lambda q_:ops["distribution"](w,q_,0.),(q,),(jnp.asarray(dq),))
    values, slopes = jax.jit(jax.vmap(one))(conditions)
    v = np.stack(values,axis=1)
    slope = np.stack(slopes,axis=1)
    diagonals = np.diagonal(basis.T@gauges@basis,axis1=-2,axis2=-1)
    estimates = []
    errors = []
    for state,tangent,n in zip(v,slope,diagonals,strict=True):
        mean,var,displacement = state
        dm,dv,ds = tangent

        def integrand(z):
            x = z-mean
            plus,minus = x-displacement,x+displacement
            r = expit(2*x*displacement/var)
            resid = r*plus + (1-r)*minus
            white = (resid/var-z)*z*n
            condition = (resid/var*dm+
                         .5*((r*plus**2+(1-r)*minus**2)/var-1)*dv/var+
                         (r*plus-(1-r)*minus)*ds/var)
            return np.array([white.sum(),condition.sum()])*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        lo,_ = quad_vec(integrand,-11,11,epsabs=1e-7,epsrel=1e-7)
        hi,err = quad_vec(integrand,-11,11,epsabs=1e-10,epsrel=1e-10)
        estimates.append(hi)
        errors.append(max(err,np.max(np.abs(hi-lo))))
    check(max(errors)<1e-6,"Gaussian expectation quadrature agreement")
    return np.asarray(estimates),max(errors)


def gauge(params,d_cov):
    lower,scale = J.covariance_factor(params)
    normalized = J.whiten_covariance(d_cov,lower,scale)
    result = np.tril(.5*(normalized+normalized.T))
    result[np.diag_indices_from(result)] *= .5
    return result


def online_transform(cov,y,theta,bounds):
    low,scale = J.covariance_factor(cov)
    z = J.whiten_rows(y,(low,scale))
    q = 2*(theta-bounds[:,0])/np.diff(bounds,axis=1).ravel()-1
    det = 20*np.log(6)-np.log(low.diagonal()*scale).sum()
    return z, np.broadcast_to(q,(len(z),len(q))), det


def historical(root,reg,cfg,phys):
    start = perf_counter()
    meta = arrays(OLD/"physical/cohort/reference.npz")
    control = arrays(OLD/"physical/cohort/G_control.npz")
    broad = np.unique(arrays(OLD/"physical/cohort/ten_test.npz")["center"])
    ix = reg["historical_neighborhood_center"]
    y = control["observation"][control["center"]==ix][:4]
    p = meta["theta"]
    v = meta["vectors"][1]
    bounds = meta["bounds"]
    width = np.diff(bounds,axis=1).ravel()
    q = 2*(p-bounds[:,0])/width-1
    cov = R["covariance_kernel"](arrays(OLD/"kernel/kernel.npz"))
    matrices = np.stack([gauge(meta["C"][j],meta["C_derivatives"][j,1]) for j in broad])
    rows = []
    for arm in ("linear-full","symmetric-full"):
        ops = make_model(cfg,arm)
        for seed in cfg["seeds"]:
            w = R["ema"](OLD/"fits-physical"/f"{arm}-{seed}"/"ema-20000.npz")
            means,integ = expected_g(ops,w,q[broad],matrices,2*v/width,R["bases"]())
            splits = {}
            for k in (0,6):
                d = np.zeros(10)
                d[k] = v[k]
                a = 2**-12
                dc = (cov(p[ix]+a*d)-cov(p[ix]-a*d))/(2*a)
                g = gauge(meta["C"][ix],dc)[None]
                ex,_ = expected_g(ops,w,q[ix:ix+1],g,2*d/width,R["bases"]())
                splits[str(k)] = ex[0]
            check(np.max(np.abs(splits["0"]+splits["6"]-means[list(broad).index(ix)]))<1e-5,
                  "ACC+AST additive derivative")
            diagnostic = []
            for direction in (v*np.eye(10)[0],v*np.eye(10)[6],v):
                values = []
                for h in (-1/128,-1/256,0.,1/256,1/128):
                    theta = p[ix]+h*direction
                    z,c,det = online_transform(cov(theta),y,theta,bounds)
                    l = np.asarray(ops["log"](w,z,c,np.zeros(len(z))))+det
                    l0 = -.5*np.sum(z*z+np.log(2*np.pi),axis=1)+det
                    values.append(l-l0)
                a,b,c,d,e = values
                diagnostic.append(dict(coarse_score=(e-a)*64,fine_score=(d-b)*128,
                                       coarse_curvature=(e+a-2*c)*128**2,
                                       fine_curvature=(d+b-2*c)*256**2))
            rows.append(dict(arm=arm,seed=seed,broad_mean=means.sum(axis=1).mean(),
                             quadrature_err=integ,center_components=splits,stencil=diagnostic,
                             broad_expectations=means.sum(axis=1)))
    receipt(root/"diagnosis.json",start,broad_centers=broad,stress_anchor=ix,theta=p[ix],
            direction=v,models=rows,confirmations_opened=False)



def centers(reg,policy,dirs,bounds,stage):
    from scipy.stats import qmc

    n = policy["broad_centers"]
    width = np.diff(bounds,axis=1).ravel()
    broad = .15+.70*qmc.LatinHypercube(10,seed=policy["design_seed"]).random(n)
    historical_theta = arrays(OLD/"physical/cohort/reference.npz")["theta"]
    anchor = historical_theta[reg["historical_neighborhood_center"]]
    v = dirs[1]
    acc = v*np.eye(10)[0]
    ast = v*np.eye(10)[6]
    rng = np.random.default_rng(policy["design_seed"]+800)
    offsets = np.asarray(reg["stress_offsets"])*(1 if stage=="pilot" else rng.uniform(.55,.85,4))
    stress = np.array([anchor+h*row for row in (v,acc,ast) for h in offsets])
    theta = np.vstack((bounds[:,0]+width*broad,stress))
    check(np.all((theta>bounds[:,0]) & (theta<bounds[:,1])),"Interior stress and broad probes")
    check(len({row.tobytes() for row in theta})==len(theta),"Distinct centers")
    old_sets = [historical_theta,arrays(R["ARCHIVE"]/"p66-tdcii-lc56/reference.npz")["theta"]]
    check(not {a.tobytes() for a in theta}.intersection(a.tobytes() for t in old_sets for a in t),
          "Historical centers excluded")
    return theta,np.arange(len(theta))>=n


def statistics_labels(y, mean, derivative, covariance, covariance_derivative):
    f = J.covariance_factor(covariance)
    z = J.whiten_rows(y-mean,f)
    p = np.stack([J.whiten_covariance(a,*f) for a in covariance_derivative])
    mu = J.whiten_rows(derivative,f)
    return J.whitened_joint_score(z,mu,p)


def simulate(root,reg,cfg,phys,anchor,dirs,bounds,stage):
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    start = perf_counter()
    policy = reg[stage] if stage=="pilot" else read(root.parent/"screen-registration.json")["policy"]
    if stage=="pilot":
        check((root.parent/"fits/fits.json").is_file(),"Fit before pilot")
    else:
        frozen = read(root.parent/"screen-registration.json")
        check(frozen["fits_sha256"]==digest(root.parent/"fits/fits.json"),"Frozen weights before screen")
        check(frozen["pilot_sha256"]==digest(root.parent/"pilot-analysis.json"),"Frozen pilot")
    theta,stress = centers(reg,policy,dirs,bounds,stage)
    if stage=="screen":
        pilot = arrays(root.parent/"pilot/observations.npz")["theta"]
        check(not {a.tobytes() for a in pilot}.intersection(a.tobytes() for a in theta),"New screen centers")
    counts = np.where(stress,policy["stress_repeats"],policy["broad_repeats"])
    keys = [(kind,c,j) for c,n in enumerate(counts) for kind in ("ten_test","G_control") for j in range(n)]
    # phase_library uses fixed tags and namespaces. Its upper center key is
    # translated deterministically by the scope-specific phase seed.
    phys = deepcopy(phys)
    phys["namespaces"] = {"ten_test":policy["p_keys"], "G_control":policy["g_keys"]}
    positions = np.asarray(phys["registered_design"]["retained_bin_positions"])
    pn = runpy.run_path(str(SCRIPTS/"run-tdcii-p6-pn.py"))
    ctx = pn["load_context"](point_index=1)
    check(len(ctx[7])==218547 and len(ctx[3])==395,"Frozen TDC II context")
    cache = arrays(R["ARCHIVE"].parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz")
    psds,project,freq = L["M"]["stationary_setup"](ctx)
    stop = 2*int(counts[~stress].sum())
    b1,band_cov = L["phase_library"](ctx,cache,phys,keys[:stop],positions)
    phys["namespaces"] = {"ten_test":policy["stress_p_keys"], "G_control":policy["stress_g_keys"]}
    b2,band_cov_stress = L["phase_library"](ctx,cache,phys,keys[stop:],positions)
    check(L["M"]["LC5"]["relative_peak"](band_cov,band_cov_stress)<=phys["gates"]["component_cov_rel"],
          "Broad and stress quadrature covariance agreement")
    bands = np.concatenate((b1,b2),axis=1)
    del b1,b2
    order = np.arange(D).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    sign = np.tile([1,1,1,-1,-1,-1],10)
    transform = np.kron(np.eye(20),XYZ_BASIS)[order]*sign[:,None]
    overlap = L["M"]["LC5"]["relative_peak"](
        band_cov,transform@complex_to_real(cache["galactic_left"],cache["galactic_pseudo"])@transform.T)
    check(overlap<=phys["gates"]["component_cov_rel"],"Physical DWD moment overlap")
    *_,anchor_cov,_ = L["center_moments"](anchor,cache,band_cov,project,psds,freq,positions)
    kc = R["covariance_kernel"](arrays(OLD/"kernel/kernel.npz"))
    check(np.max(np.abs(J.whiten_covariance(kc(anchor)-anchor_cov,*J.covariance_factor(anchor_cov))))<1e-7,
          "Physical online whitening anchor")
    rng = L["M"]["LC5"]["LC3"]["rng"]
    tags = phys["phase_and_component_tags"]
    v = dirs[1:2]
    model_derivatives, model_covariance = [],[]
    outputs = {k:[] for k in ("center","is_p","replicate","y","teacher","reference","noise_hash",
                              "foreground_hash","observation_hash")}
    fd_errors, online_errors = [],[]
    first = 0
    for c, (n,t) in enumerate(zip(counts,theta,strict=True)):
        w,dw,parts,dn,cg,dg = L["center_moments"](t,cache,band_cov,project,psds,freq,positions)
        moments = slice(first,first+2*n)
        f = bands[:,moments]
        first = moments.stop
        fg = np.einsum("b,bnd->nd",w,f)
        fg_derivative = np.einsum("vb,bnd->nvd",v[:,2:6]@dw,f)
        rows = keys[moments]
        ns0,ns1 = ((policy["stress_p_keys"],policy["stress_g_keys"]) if stress[c]
                   else (policy["p_keys"],policy["g_keys"]))
        assert all(k[1]==c for k in rows)
        noise = np.zeros_like(fg)
        for key,mat in zip(("ACC","OMS","AST","SW"),parts,strict=True):
            factor,scale = J.covariance_factor(mat)
            normals = np.stack([rng(ns0 if k=="ten_test" else ns1,c,tags[key],j).standard_normal(D)
                                for k,_,j in rows])
            noise += (normals@factor.T)*scale
        y = noise+fg
        cen_derivative = L["einsum_cov"](v,dg)
        noise_derivative = L["einsum_cov"](v,dn)
        gt = statistics_labels(y,np.zeros_like(fg),np.zeros_like(fg_derivative),cg,cen_derivative)[:,0]
        pt = statistics_labels(y,fg,fg_derivative,parts.sum(axis=0),noise_derivative)[:,0]
        is_p = np.array([k=="ten_test" for k,_,_ in rows])
        for k,a in dict(center=[c]*(2*n),is_p=is_p,replicate=[j for _,_,j in rows],
                        y=y,teacher=np.where(is_p,pt,gt),reference=gt,
                        noise_hash=[J.row_hash(a) for a in noise],
                        foreground_hash=[J.row_hash(a) for a in fg],
                        observation_hash=[J.row_hash(a) for a in y]).items():
            outputs[k].extend(a)
        h = 1/1024
        endpoints = []
        for sign in (-1.,1.):
            t1 = t+sign*h*v[0]
            ww = L["M"]["foreground_weights"](cache,t1)[0]
            yy = y[0]-(ww@f[:,0])
            cc = project(psds(t1).sum(axis=0),positions)
            endpoints.append(float(L["exact_gaussian"](yy[None],cc)[0]))
        fd_errors.append(abs((endpoints[1]-endpoints[0])/(2*h)-pt[0]))
        online_errors.append(float(np.max(np.abs(J.whiten_covariance(kc(t)-cg,*J.covariance_factor(cg))))))
        model_covariance.append(cg)
        model_derivatives.append(cen_derivative[0])
        if c%16==0 or c+1==len(theta):
            print(stage,c+1,len(theta),flush=True)
    check(max(fd_errors)<=phys["gates"]["label_replay_max"],"Fresh joint score finite differences")
    check(max(online_errors)<1e-7,"Fresh moments agree with online covariance")
    hist = read(OLD/"physical/cohort/physical.json")["splits"]
    prev = read(R["ARCHIVE"]/"p66-tdcii-lc56/physical.json")["splits"]
    compare = {"noise_hash":"noise_hashes","foreground_hash":"foreground_hashes"}
    for k,name in compare.items():
        old = {s for book in (hist,prev) for v in book.values() for s in v[name]}
        new = set(outputs[k])
        check(len(new)==len(keys) and not old.intersection(new),f"No historical {k} reuse")
    if stage=="screen":
        with np.load(root.parent/"pilot/observations.npz",allow_pickle=False) as pilot:
            for k in (*compare,"observation_hash"):
                check(not set(pilot[k]).intersection(outputs[k]),"No pilot reuse")
    path = root/"observations.npz"
    np.savez_compressed(path,theta=theta,stress=stress,C=np.array(model_covariance),
                        C_score=np.array(model_derivatives),direction=v[0],bounds=bounds,**outputs)
    receipt(root/"generation.json",start,stage=stage,archive_sha256=digest(path),n_observations=len(keys),
            broad_centers=int(np.count_nonzero(~stress)),stress_centers=int(stress.sum()),seeds=policy,
            max_label_fd_nat_per_u=max(fd_errors),online_whitened_max=max(online_errors),dwd_overlap=overlap,
            role="diagnostic",reserved_opened=False)



def score_data(o):
    theta,bounds,v = o["theta"],o["bounds"],o["direction"]
    width = np.diff(bounds,axis=1).ravel()
    p = np.empty_like(o["y"])
    dz = np.empty_like(p)
    factor = np.empty(len(p))
    d_factor = np.empty(len(p))
    gauges = np.stack([gauge(c,d) for c,d in zip(o["C"],o["C_score"],strict=True)])
    for i,t in enumerate(theta):
        select = o["center"]==i
        p[select],_,factor[select] = online_transform(o["C"][i],o["y"][select],t,bounds)
        dz[select] = -p[select]@gauges[i].T
        d_factor[select] = -np.trace(gauges[i])
    q = 2*(theta-bounds[:,0])/width-1
    dq = 2*v/width
    exact = -.5*np.sum(p*p+np.log(2*np.pi),axis=1)+factor
    expected_score = -np.sum(p*dz,axis=1)+d_factor
    check(np.max(np.abs(expected_score-o["reference"]))<1e-6,"Reference score transform")
    return dict(z=p,q=q[o["center"]],dz=dz[:,None],dq=np.broadcast_to(dq,(len(p),1,10)),
                det=factor,ddet=d_factor,exact_log=exact,gauges=gauges,center_q=q,direction_q=dq)


def fit_weights(root,domain,arm,seed):
    p = root/"fits"
    book = read(p/"fits.json")
    entry, = [j for j in book["jobs"] if (j["domain"],j["arm"],j["seed"])==(domain,arm,seed)]
    count = entry["saves"]["20000"]
    path = p/count["file"]
    check(digest(path)==count["sha256"],"Frozen fit bytes")
    return R["ema"](path)


def prediction(root,reg,cfg,stage):
    start = perf_counter()
    source = root/stage
    gen = read(source/"generation.json")
    path = source/"observations.npz"
    check(gen["archive_sha256"]==digest(path),"Observation custody")
    o = arrays(path)
    data = score_data(o)
    payload = {k:o[k] for k in ("center","is_p","stress","teacher","reference")}
    rows = []
    for arm in reg["arms"]:
        ops = make_model(cfg,arm)
        for seed in reg["model_seeds"]:
            w = fit_weights(root,"physical",arm,seed)
            p = np.asarray(ops["parameter"](w,data["z"],data["q"],data["dz"],data["dq"]))[:,0]+data["ddet"]
            log = np.asarray(ops["log"](w,data["z"],data["q"],np.zeros(len(p))))+data["det"]
            g,err = expected_g(ops,w,data["center_q"],data["gauges"],data["direction_q"],R["bases"]())
            check(np.isfinite(log).all() and np.isfinite(p).all(),"Finite predictions")
            tag = f"{arm}/{seed}"
            payload.update({f"{tag}/pred":p,f"{tag}/nll_excess":(data["exact_log"]-log)/D,
                            f"{tag}/G_expected_components":g})
            if arm=="moment-hybrid":
                import jax
                import jax.numpy as jnp

                m,variance,delta = jax.vmap(ops["distribution"],in_axes=(None,0,None))(
                    w,jnp.asarray(data["center_q"]),0.)
                check(max(np.max(np.abs(m)),np.max(np.abs(variance+delta**2-1)))<1e-13,
                      "Moment preservation")
            rows.append(dict(arm=arm,seed=seed,max_quadrature_error=err))
            print(stage,tag,"predictions",flush=True)
    out = source/"predictions.npz"
    np.savez_compressed(out,**payload)
    receipt(source/"prediction.json",start,archive_sha256=digest(out),scope=stage,models=rows,
            fit_sha256=digest(root/"fits/fits.json"),observations_sha256=digest(path))


def summarize(x,c,alpha,seed,draws):
    by_id = np.unique(c)
    cluster = np.stack([x[c==i].mean(axis=0) for i in by_id])
    n = len(cluster)
    boot = np.random.default_rng(seed).integers(n,size=(draws,n))
    draws = cluster[boot].mean(axis=1)
    lo,hi,up = np.quantile(draws,[.025,.975,1-alpha],axis=0)
    return dict(mean=cluster.mean(axis=0),lower95=lo,upper95=hi,adjusted_upper=up,
                clusters=n,observations=len(x),cluster_values=cluster)


def per_arm(data,reg,arm):
    seed = reg["model_seeds"]
    teacher,reference = data["teacher"],data["reference"]
    preds = np.stack([data[f"{arm}/{s}/pred"] for s in seed])
    nll = np.stack([data[f"{arm}/{s}/nll_excess"] for s in seed])
    g = np.stack([data[f"{arm}/{s}/G_expected_components"].sum(axis=1) for s in seed])
    diff = preds-reference
    risk = diff**2 + 2*diff*(reference-teacher)
    return dict(risk=risk.mean(axis=0),risk_by_seed=risk,nll=nll.mean(axis=0),
                residual=diff.mean(axis=0),g_exact=g,
                forecast=preds.mean(axis=0),mean_displacement_sq=np.mean(diff**2,axis=0))


def variance_parts(values,center):
    groups = np.unique(center)
    matrix = np.stack([values[center==g] for g in groups])
    m = matrix.shape[1]
    across = matrix.mean(axis=1).var(ddof=1)
    within = matrix.var(axis=1,ddof=1).mean()
    return dict(within=within,between=max(0.,across-within/m),cluster_var=across,repeats=m)


def cross_fitted_control(values,x,center):
    def coeff(use):
        # Centering within the design cell leaves center weighting intact.
        # The population mean of each raw feature is zero at every theta.
        m = np.column_stack((np.ones(use.sum()),x[use]))
        return np.linalg.lstsq(m,values[use],rcond=None)[0][1:]
    groups = np.unique(center)
    reduced = np.empty_like(values)
    for split in np.array_split(groups,4):
        take = np.isin(center,split)
        reduced[take] = values[take]-x[take]@coeff(~take)
    return reduced,coeff(np.ones(len(x),bool))


def bound_summary(data,a,cfg,coeff):
    center,ip,ref,teacher = (data[k] for k in ("center","is_p","reference","teacher"))
    broad = ~data["stress"][center]
    p,g = broad & ip,broad & ~ip
    x = np.stack((ref,teacher-ref),axis=1)
    r = a["risk"]-x@coeff
    opt = cfg["primary"]
    call = lambda values,which: summarize(values[which],center[which],.05/opt["family_size"],
                                          opt["bootstrap_seed"],opt["bootstrap_samples"])
    return dict(risk=call(r,p),risk_raw=call(a["risk"],p),P_nll=call(a["nll"],p),G_nll=call(a["nll"],g),
                raw_risk_by_seed=[call(q,p) for q in a["risk_by_seed"]],
                P_mean_score=call(a["forecast"],p),P_relative_score=call(a["residual"],p),
                P_stress_relative_score=call(a["residual"],~broad & ip),
                G_exact_broad=a["g_exact"][:,~data["stress"]],G_exact_stress=a["g_exact"][:,data["stress"]],
                excess_mean_square=call(a["mean_displacement_sq"],p))


def pilot_analysis(root,reg,cfg):
    start = perf_counter()
    check(not (root/"screen").exists(),"Pilot precedes screen")
    path = root/"pilot/predictions.npz"
    pred = read(root/"pilot/prediction.json")
    check(digest(path)==pred["archive_sha256"],"Pilot predictions")
    data = arrays(path)
    c,ref,teacher = data["center"],data["reference"],data["teacher"]
    broad = ~data["stress"][c] & data["is_p"]
    groups = c[broad]
    x = np.stack((ref[broad],(teacher-ref)[broad]),axis=1)
    alpha = .05/cfg["primary"]["family_size"]
    m = reg["screen"]["broad_repeats"]
    delta = cfg["primary"]["excess_risk_limit"]-reg["planning_true_risk"]
    reports = {}
    repaired_required = None
    for arm in reg["arms"]:
        a = per_arm(data,reg,arm)
        rv = a["risk"][broad]
        reduced,coef = cross_fitted_control(rv,x,groups)
        raw = variance_parts(rv,groups)
        cv = variance_parts(reduced,groups)
        gain = 1-cv["cluster_var"]/raw["cluster_var"]
        use = gain>=reg["cv_min_reduction"]
        planning = cv if use else raw
        var = planning["between"]+planning["within"]/m
        exact_n = int(np.ceil((norm.ppf(1-alpha)+norm.ppf(reg["planning_power"]))**2*var/delta**2))
        reports[arm] = dict(estimator="pilot_frozen_control_variate" if use else "raw",
                            weights=coef if use else np.zeros(2),candidate_weights=coef,cv_gain=gain,
                            raw_variance=raw,cv_variance=cv,variance_per_planning_center=var,
                            required_centers=exact_n,
                            summary=bound_summary(data,a,cfg,coef if use else np.zeros(2)))
        if arm=="moment-hybrid":
            repaired_required = exact_n
    setup = deepcopy(reg["screen"])
    n = min(setup["max_centers"],max(setup["min_centers"],repaired_required))
    setup["broad_centers"] = n
    for row in reports.values():
        se = np.sqrt(row["variance_per_planning_center"]/n)
        row["power_at_frozen_size_if_zero"] = norm.cdf(delta/se-norm.ppf(1-alpha)) if se else 1.
    r = receipt(root/"pilot-analysis.json",start,prediction_sha256=digest(path),
                points=int(np.unique(groups).size),P_per_center=int(broad.sum()//len(np.unique(groups))),
                fits_sha256=digest(root/"fits/fits.json"),arm_stats=reports,
                screen_broad_centers=n,cap_binds=repaired_required>setup["max_centers"])
    receipt(root/"screen-registration.json",start,policy=setup,
            estimator={k:dict(type=v["estimator"],weights=v["weights"]) for k,v in reports.items()},
            planning_alpha=alpha,planning_true_risk=reg["planning_true_risk"],
            planned_power=reg["planning_power"],one_shot=True,
            pilot_sha256=digest(root/"pilot-analysis.json"),fits_sha256=r["fits_sha256"],
            reserved_confirmation_access=False)



def synthetic_screen(root,reg,cfg,phys,anchor,dirs,bounds):
    start = perf_counter()
    frozen = read(root/"screen-registration.json")
    xy = frozen["policy"]
    # The mixture uses 32 separately seeded broad conditions and one joint
    # direction with nonconstant mixture moments. It is the original LC5.7 law.
    policy = {**xy,"broad_centers":32,"design_seed":xy["synthetic_key"]}
    theta,is_stress = centers(reg,policy,dirs,bounds,"screen")
    width = np.diff(bounds,axis=1).ravel()
    condition = 2*(theta-bounds[:,0])/width-1
    directions = 2*dirs/width
    unit = directions[1]/np.linalg.norm(directions[1])
    count = np.full(len(theta),16)
    batch = np.repeat(condition,count,axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([xy["synthetic_key"],47]))
    basis = R["bases"]()
    noise = rng.standard_normal((len(batch),D))
    mu = R["mu_at"](batch,unit)
    noise[:,0] = rng.choice([-1.,1.],size=len(batch))*mu+noise[:,0]*np.sqrt(1-mu*mu)
    z = noise@basis.T
    offsets = np.asarray(cfg["synthetic_pair_u"])
    new_conditions = batch[:,None,None,:]+directions[None,:,None,:]*offsets[None,None,:,None]
    new_z = np.broadcast_to(z[:,None,None,:],new_conditions.shape[:-1]+(D,))
    exact = R["mix_log"](z,batch,unit)
    exact_delta = (R["mix_log"](new_z,new_conditions,unit)-exact[:,None,None])
    base = np.sqrt(np.mean(exact_delta**2))
    p = cfg["primary"]
    gate = min(p["mixture_pair_abs"],p["mixture_pair_ratio"]*base)
    values = dict(observation=z,condition=batch,test_centers=theta,stress_center=is_stress,
                  offsets=offsets,exact_log=exact,exact_pairs=exact_delta)
    results = {}
    for arm in reg["arms"]:
        ops = make_model(cfg,arm)
        for seed in reg["model_seeds"]:
            w = fit_weights(root,"mixture",arm,seed)
            log = np.asarray(ops["log"](w,z,batch,np.zeros(len(z))))
            probe = np.asarray(ops["log"](w,new_z.reshape(-1,D),new_conditions.reshape(-1,10),
                                           np.zeros(np.prod(new_z.shape[:-1]))))
            delta = probe.reshape(exact_delta.shape)-log[:,None,None]
            error = float(np.sqrt(np.mean((delta-exact_delta)**2)))
            name = f"{arm}/{seed}"
            values[f"{name}/log"] = log
            values[f"{name}/pair"] = delta
            results[name] = dict(rmse=error,exact_log_rmse=float(np.sqrt(np.mean((log-exact)**2))),
                                 by_direction_rmse=np.sqrt(np.mean((delta-exact_delta)**2,axis=(0,2))),
                                 passed=error<=gate)
    path = root/"screen/mixture.npz"
    np.savez_compressed(path,**values)
    return dict(sha256=digest(path),gate=gate,zero_rmse=base,rows=len(z),centers=len(theta),
                results=results,wall_seconds=perf_counter()-start)


def fixed_observation_controls(ops,w,cov,y,t,bounds,dirs,cfg,domain="physical"):
    import jax.numpy as jnp
    from sgwb_diffusion.likelihoods.probability_flow import (
        FlowSettings,integrate_probability_flow,standard_normal_logpdf,
    )
    from sgwb_diffusion.models.residual_score import ScoreEvaluation
    from sgwb_diffusion.models.vp import VPSchedule

    hp = cfg["numerical"]
    optimizer = cfg["optimizer"]
    width = np.diff(bounds,axis=1).ravel()
    settings = [FlowSettings(rtol=hp[f"{level}_rtol"],state_atol=hp[f"{level}_atol"],
                             integral_atol=hp[f"{level}_atol"])
                for level in ("strict","tighter")]
    schedule = VPSchedule(optimizer["beta_start"],optimizer["beta_end"])

    def transformed(theta):
        if domain=="mixture":
            return y[0],2*(theta-bounds[:,0])/width-1,0.
        z,q,det = online_transform(cov(theta),y,theta,bounds)
        return z[0],q[0],det

    def log(theta):
        z,q,det = transformed(theta)
        return float(ops["single_log"](w,z,q,0.))+det

    h = 1/128
    score_errors = []
    dx_errors = []
    curvature_changes = []
    exact = log(t)
    z,q,det = transformed(t)
    for v in dirs:
        first = log(t+h*v)
        second = log(t-h*v)
        thin_up,thin_down = log(t+.5*h*v),log(t-.5*h*v)
        z_up,q_up,det_up = transformed(t+.00001*v)
        z_down,q_down,det_down = transformed(t-.00001*v)
        pd = ops["parameter"](w,z[None],q[None],
                              ((z_up-z_down)/.00002)[None,None],((q_up-q_down)/.00002)[None,None])
        score = pd[0,0]+(det_up-det_down)/.00002
        young = (thin_up-thin_down)/h
        dx_errors.append(abs(float(score)-young))
        score_errors.append(abs(young-(first-second)/(2*h)))
        curvature_changes.append(abs((first+second-2*exact)/h**2-
                                     (thin_up+thin_down-2*exact)/(h/2)**2))
    noised_pair_u = (-.20,-.01,.01,.20)
    nodes = np.vstack((t,np.array([t+h*v for v in dirs for h in noised_pair_u])))
    check(np.all((nodes>bounds[:,0]) & (nodes<bounds[:,1])),"Numerical probe within prior")
    probe = []
    for point in nodes:
        z,q,_ = transformed(point)
        endpoint = lambda x,t: float(ops["single_log"](w,x,q,t))
        def field(x,t):
            s,tr = ops["single_field"](w,x,q,t)
            return ScoreEvaluation(np.asarray(s),float(tr))
        strict,tight = [integrate_probability_flow(z,field,schedule,endpoint,s) for s in settings]
        s0,tr0 = ops["single_field"](w,z,q,0.)
        truth = endpoint(z,0.)
        ad_s = ops["density_vec"](w,z,q,0.)
        ad_tr = jnp.trace(ops["trace_vec"](w,z,q,0.))
        probe.append(dict(error=tight.model_logpdf-truth,refinement=abs(strict.model_logpdf-tight.model_logpdf),
                          normal_terminal_error=abs(standard_normal_logpdf(tight.terminal_state,1.)-tight.terminal_logpdf),
                          score_ad_error=float(np.max(np.abs(ad_s-s0))),trace_ad_error=float(abs(ad_tr-tr0)),
                          nfe=tight.nfe,wall_seconds=tight.elapsed_seconds))
    threshold = hp["strict_or_terminal_nat"]
    exact_pass = np.ptp([x["error"] for x in probe])<=hp["lc1_range_nat"] and all(x["refinement"]<threshold for x in probe)
    noised_pass = max(x["normal_terminal_error"] for x in probe)<threshold
    derivative_pass = max(*score_errors,*dx_errors)<=hp["score_fd_max"]
    ad_pass = max(max(x["score_ad_error"],x["trace_ad_error"]) for x in probe)<1e-9
    return dict(passed=bool(exact_pass and noised_pass and derivative_pass and ad_pass),
                exact_pass=bool(exact_pass),standard_terminal_pass=noised_pass,derivative_pass=derivative_pass,
                score_fd_max=max(score_errors),analytic_direction_max=max(dx_errors),
                curvature_step_delta=curvature_changes,probe=probe)


def screen_analysis(root,reg,cfg,phys,anchor,dirs,bounds):
    start = perf_counter()
    frozen = read(root/"screen-registration.json")
    path = root/"screen/predictions.npz"
    check(read(root/"screen/prediction.json")["archive_sha256"]==digest(path),"Screen prediction hash")
    check(frozen["fits_sha256"]==digest(root/"fits/fits.json"),"Unchanged fits")
    data = arrays(path)
    obs = arrays(root/"screen/observations.npz")
    synthetic = synthetic_screen(root,reg,cfg,phys,anchor,dirs,bounds)
    cov = R["covariance_kernel"](arrays(OLD/"kernel/kernel.npz"))
    cfg_cost = cfg["cost"]
    points = np.flatnonzero(obs["is_p"] & ~obs["stress"][obs["center"]])
    tests = points[np.linspace(0,len(points)-1,cfg_cost["timing_cases"],dtype=int)]
    pivot = tests[len(tests)//2]
    online_reference = score_data(obs)["exact_log"]
    arm_reviews = {}
    k = read(root/"fits/fits.json")
    for arm in reg["arms"]:
        a = per_arm(data,reg,arm)
        b = bound_summary(data,a,cfg,np.array(frozen["estimator"][arm]["weights"]))
        timing = {}
        numerical = {}
        for seed in reg["model_seeds"]:
            ops = make_model(cfg,arm)
            w = fit_weights(root,"physical",arm,seed)

            def complete(i):
                t = obs["theta"][obs["center"][i]]
                z,q,log_det = online_transform(cov(t),obs["y"][i:i+1],t,bounds)
                return float(ops["single_log"](w,z[0],q[0],0.))+log_det

            b0 = perf_counter()
            complete(tests[0])
            warm = perf_counter()-b0
            values,wall = [],[]
            for i in tests:
                b0 = perf_counter()
                values.append(complete(i))
                wall.append(perf_counter()-b0)
            error = np.max(np.abs(np.asarray(values)-(online_reference[tests]-D*data[f"{arm}/{seed}/nll_excess"][tests])))
            check(error<1e-7,"Online likelihood agrees with archived prediction")
            p95 = float(np.quantile(wall,.95))*1000
            timing[str(seed)] = dict(first_call_seconds=warm,p95_ms=p95,seconds=wall,
                                     indices=tests,logpdf=values,agreement_nat=error,ode_nfe=0,
                                     passed=p95<=cfg_cost["p95_full_ms"])
            try:
                numerical[f"physical/{seed}"] = fixed_observation_controls(
                    ops,w,cov,obs["y"][pivot:pivot+1],obs["theta"][obs["center"][pivot]],bounds,dirs,cfg)
                w_mix = fit_weights(root,"mixture",arm,seed)
                with np.load(root/"screen/mixture.npz",allow_pickle=False) as mf:
                    j = len(mf["observation"])//2
                    synthetic_obs = mf["observation"][j:j+1]
                    theta = bounds[:,0]+.5*(mf["condition"][j]+1)*np.diff(bounds,axis=1).ravel()
                numerical[f"mixture/{seed}"] = fixed_observation_controls(
                    ops,w_mix,None,synthetic_obs,theta,bounds,dirs,cfg,domain="mixture")
            except (ValueError,RuntimeError,ArithmeticError) as err:
                numerical[f"failed/{seed}"] = dict(passed=False,error=str(err))
        pri = cfg["primary"]
        threshold = pri["excess_nll_limit"]
        gate = dict(ACC_AST=bool(b["risk"]["adjusted_upper"]<=pri["excess_risk_limit"]),
                    P_nll=bool(b["P_nll"]["adjusted_upper"]<=threshold),
                    G_nll=bool(b["G_nll"]["adjusted_upper"]<=threshold),
                    known_mixture=all(synthetic["results"][f"{arm}/{s}"]["passed"] for s in reg["model_seeds"]),
                    numerical=len(numerical)==2*len(reg["model_seeds"]) and all(v["passed"] for v in numerical.values()),
                    cost=(all(v["passed"] for v in timing.values()) and
                          all(j["postjit_seconds"]<=cfg_cost["postjit_max_seconds"] and
                              j["compile_seconds"]<=cfg_cost["compile_max_seconds"]
                              for j in k["jobs"] if j["arm"]==arm)))
        arm_reviews[arm] = dict(estimator=frozen["estimator"][arm],summary=b,timing=timing,
                               numerical=numerical,gates=gate,eligible=all(gate.values()))
        print(arm,gate,flush=True)
    core = data["is_p"] & ~data["stress"][data["center"]]
    delta = per_arm(data,reg,"moment-hybrid")["risk"]-per_arm(data,reg,"linear-full")["risk"]
    paired = summarize(delta[core],data["center"][core],.05,cfg["primary"]["bootstrap_seed"],
                       cfg["primary"]["bootstrap_samples"])
    eligible = [k for k,r in arm_reviews.items() if r["eligible"]]
    selected = min(eligible,key=lambda k:read(root/"pilot-analysis.json")["arm_stats"][k]["summary"]["risk"]["mean"]) if eligible else None
    receipt(root/"screen-decision.json",start,registration_sha256=digest(root/"screen-registration.json"),
            predictions_sha256=digest(path),synthetic=synthetic,arms=arm_reviews,eligible=eligible,selected=selected,
            moment_minus_linear_paired_risk=paired,status="candidate_pending_lc58_freeze" if eligible else "no_candidate",
            confirmation_opened=False,P66_long_chains_paused=True)



def verify(root,reg,cfg):
    start = perf_counter()
    register = read(root/"screen-registration.json")
    decision = read(root/"screen-decision.json")
    pilot = read(root/"pilot-analysis.json")
    fits = read(root/"fits/fits.json")
    check(register["pilot_sha256"]==digest(root/"pilot-analysis.json") and
          register["fits_sha256"]==digest(root/"fits/fits.json"),"Frozen registration custody")
    check(decision["registration_sha256"]==digest(root/"screen-registration.json"),"Decision custody")
    check(len(fits["jobs"])==2*len(reg["arms"])*len(reg["model_seeds"]) and not fits["test_data_opened"],"Fit matrix")
    for job in fits["jobs"]:
        for key,item in job["saves"].items():
            path = root/"fits"/item["file"]
            check(digest(path)==item["sha256"] and arrays(path)["count"].item()==item["updates"],"Fit identity")
            if key=="wall":
                check(item["seconds"]<=cfg["cost"]["equal_wall_seconds"],"Equal wall cap")
    seen = set()
    for stage in ("pilot","screen"):
        source = root/stage
        raw = arrays(source/"observations.npz")
        generation = read(source/"generation.json")
        prediction = read(source/"prediction.json")
        check(digest(source/"observations.npz")==generation["archive_sha256"]==prediction["observations_sha256"] and
              digest(source/"predictions.npz")==prediction["archive_sha256"],"Cohort receipts")
        check(not seen.intersection(raw["observation_hash"]),"No phase realization reused")
        seen.update(raw["observation_hash"].tolist())
        check(len(raw["y"])==generation["n_observations"],"Cohort count")
        check([J.row_hash(row) for row in raw["y"]]==raw["observation_hash"].tolist(),"Observation digest")
        for i in np.unique(raw["center"]):
            use = raw["center"]==i
            n = (generation["seeds"]["stress_repeats"] if raw["stress"][i] else generation["seeds"]["broad_repeats"])
            check(np.count_nonzero(use & raw["is_p"])==np.count_nonzero(use & ~raw["is_p"])==n,
                  "Independent balanced G/P rows per center")
    frozen_pilot_size = pilot["arm_stats"]["moment-hybrid"]["required_centers"]
    setup = register["policy"]
    check(min(setup["max_centers"],max(setup["min_centers"],frozen_pilot_size))==setup["broad_centers"],
          "Predetermined sample-size rule")
    check(digest(root/"screen/predictions.npz")==decision["predictions_sha256"] and
          digest(root/"screen/mixture.npz")==decision["synthetic"]["sha256"],"Screen inputs")
    sv = arrays(root/"screen/predictions.npz")
    synth = arrays(root/"screen/mixture.npz")
    for arm in reg["arms"]:
        a = per_arm(sv,reg,arm)
        expected = decision["arms"][arm]
        e = register["estimator"][arm]
        np.testing.assert_allclose(e["weights"],pilot["arm_stats"][arm]["weights"])
        scores = bound_summary(sv,a,cfg,np.array(e["weights"]))
        for key in ("risk","risk_raw","P_nll","G_nll"):
            for col in ("mean","adjusted_upper","cluster_values"):
                np.testing.assert_allclose(scores[key][col],expected["summary"][key][col],atol=1e-11,rtol=1e-12)
        check(expected["gates"]["ACC_AST"]==(scores["risk"]["adjusted_upper"]<=cfg["primary"]["excess_risk_limit"]),
              "ACC–AST gate")
        for split in ("P_nll","G_nll"):
            check(expected["gates"][split]==(scores[split]["adjusted_upper"]<=cfg["primary"]["excess_nll_limit"]),
                  "NLL gate")
        known = []
        for seed in reg["model_seeds"]:
            tag = f"{arm}/{seed}"
            error = np.sqrt(np.mean((synth[f"{tag}/pair"]-synth["exact_pairs"])**2))
            np.testing.assert_allclose(error,decision["synthetic"]["results"][tag]["rmse"])
            known.append(error<=decision["synthetic"]["gate"])
            cost = expected["timing"][str(seed)]
            np.testing.assert_allclose(np.quantile(cost["seconds"],.95)*1000,cost["p95_ms"])
        check(expected["gates"]["known_mixture"]==all(known),"Synthetic gate")
        check(all(expected["gates"].values())==expected["eligible"],"All gates for advancement")
    eligible = [k for k,v in decision["arms"].items() if v["eligible"]]
    check(eligible==decision["eligible"] and (decision["selected"] in eligible if eligible else decision["selected"] is None),
          "Promotion record")
    check(not decision["confirmation_opened"] and decision["P66_long_chains_paused"],"Scope")
    receipt(root/"replay.json",start,verified=True,cohort_rows=len(seen),fit_count=len(fits["jobs"]),
            primary_broad_centers=setup["broad_centers"],screen_sha256=digest(root/"screen-decision.json"),
            eligible=eligible,LC58_started=False,P66_long_chains_paused=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("diagnose","fit","generate-pilot","analyze-pilot","generate-screen",
                                     "analyze-screen","verify"))
    p.add_argument("--root",type=Path,required=True)
    a = p.parse_args()
    setup_args = setup()
    reg,cfg,phys,*_ = setup_args
    root = a.root
    root.mkdir(parents=True,exist_ok=True)
    if a.stage=="diagnose":
        historical(root,reg,cfg,phys)
    elif a.stage=="fit":
        check((root/"diagnosis.json").is_file(),"Diagnosis before refit")
        (root/"fits").mkdir()
        fit(root/"fits",reg,cfg,phys)
    elif a.stage.startswith("generate-"):
        stage = a.stage.removeprefix("generate-")
        path = root/stage
        path.mkdir()
        simulate(path,*setup_args,stage)
    elif a.stage=="analyze-pilot":
        prediction(root,reg,cfg,"pilot")
        pilot_analysis(root,reg,cfg)
    elif a.stage=="analyze-screen":
        prediction(root,reg,cfg,"screen")
        screen_analysis(root,*setup_args)
    else:
        verify(root,reg,cfg)


if __name__=="__main__":
    main()
