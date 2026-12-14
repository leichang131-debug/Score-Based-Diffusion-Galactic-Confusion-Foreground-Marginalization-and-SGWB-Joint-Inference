#!/usr/bin/env python3
"""Train and audit the registered LC5.7 normalized VP likelihood ablations."""
import argparse
import json
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.fft import dct
from scipy.special import logsumexp

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts/research/route-b"
ARCHIVE = ROOT / "results/research/route-b"
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc57.json"
PROTOCOL = ARCHIVE / "p66-tdcii-lc57/protocol.md"
PREVIOUS_CONFIG = CONFIG.with_name("tdcii-p66-lc56.json")
LC56 = runpy.run_path(str(SCRIPTS / "run-tdcii-p66-lc56.py"))
J = LC56["J"]
read, digest, check = (LC56[k] for k in ("read", "digest", "check"))
P_SPLITS = ("seen_test", "direction_test", "ten_test")
DIRECTION_NAMES = ("Galactic", "ACC–AST", "Sound wave")
DIM = 60


def numpy_archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def manifest(out, name, start, **fields):
    record = dict(config_sha256=digest(CONFIG), protocol_sha256=digest(PROTOCOL),
                  runner_sha256=digest(Path(__file__)), elapsed_seconds=perf_counter()-start,
                  peak_rss_bytes=rss(), platform=platform.platform(),
                  python=sys.version.split()[0], numpy=np.__version__, **fields)
    (out / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False,
                                                 default=lambda x: x.item()) + "\n")
    return record


def settings():
    cfg = read(CONFIG)
    for name, value in cfg["source_sha256"].items():
        check(digest(ROOT / name) == value, f"Changed registered artifact {name}")
    check(read(ARCHIVE / "p66-tdcii-lc56/replay.json")["passed"], "LC5.6 prerequisite")
    phys = read(PREVIOUS_CONFIG)
    _, anchor, directions, bounds = LC56["setup"]()
    history_cfg = LC56["M"]["LC5"]["setup"]()
    blocked = set(history_cfg[-1]) | set(phys["namespaces"].values())
    blocked |= {history_cfg[0][k]["namespace"] for k in ("reserved", "diagnostic")}
    blocked |= {LC56["M"]["registered"]()["physical"]["namespace"],
                read(LC56["M"]["L54"]["CONFIG"])["draws"]["namespace"]}
    ns = list(cfg["physical_namespaces"].values()) + list(cfg["synthetic_namespaces"].values())
    check(not set(ns) & blocked and len(ns) == len(set(ns)), "LC5.7 RNG namespace collision")
    check(cfg["p66_long_chains_paused"] and not cfg["lc58_or_p5_locked_read"], "Registered scope")
    phys["seed_design"] = cfg["physical_design_seed"]
    phys["namespaces"] = cfg["physical_namespaces"]
    n = cfg["physical_test_rows_per_center"]
    phys["registered_design"].update(new_direction_per_center=n, new_ten_per_center=n,
                                      G_control_per_center=n)
    return cfg, phys, anchor, directions, bounds


def bases():
    # Column k is the kth cosine projection in the common, packed real layout.
    return dct(np.eye(DIM), type=2, norm="ortho", axis=0).T


def matched_blocks():
    study = runpy.run_path(str(SCRIPTS / "run-tdcii-p6-gp-sampler.py"))
    plan, frequency, _ = study["read_contract"](ROOT, study["PLAN"])
    dummy = np.zeros((2, len(frequency), 3), dtype=np.complex128)
    ref, _ = study["frozen_reference"](dummy, frequency, plan)
    return ref.conditioned_covariance


def matched_density(y, blocks):
    y = np.asarray(y).reshape(-1, len(blocks), 6)
    factor = np.linalg.cholesky(blocks)
    z = np.linalg.solve(factor[None], y[..., None])[..., 0]
    jac = 2*len(blocks)*np.log(6) - np.log(factor.diagonal(axis1=-2, axis2=-1)).sum()
    return jac - .5*np.sum(z*z + np.log(2*np.pi), axis=(1, 2))


def matched_data(out, cfg, phys, physical):
    """Evaluate the registered P6 block reference on the identical observations."""
    cov = matched_blocks()
    f = numpy_archive(physical / "reference.npz")
    take = np.asarray(phys["registered_design"]["retained_bin_positions"])
    vectors = f["vectors"]
    u = cfg["numerical"]["score_step_u"]
    steps = [phys["architectural_pilot"][k] for k in ("near_u", "far_u")]
    start = perf_counter()
    values = {}
    for split in ("dev", *P_SPLITS, "G_control"):
        a = numpy_archive(physical / f"{split}.npz")
        y, centers = a["observation"], a["center"]
        scores = np.empty((len(y), len(vectors)))
        ratios = np.empty((len(y), 3, 2))
        nll = np.empty(len(y))
        for ix in np.unique(centers):
            mask = centers == ix
            theta = f["theta"][ix]

            def log(t):
                return matched_density(y[mask], cov(t)[:, take].reshape(-1, 6, 6))

            center = log(theta)
            nll[mask] = -center/DIM
            for k, v in enumerate(vectors):
                # Richardson refinement on the registered stencil and its half step.
                coarse = (log(theta+u*v)-log(theta-u*v))/(2*u)
                fine = (log(theta+.5*u*v)-log(theta-.5*u*v))/u
                scores[mask, k] = (4*fine-coarse)/3
                if k < 3:
                    ratios[mask, k] = np.stack([log(theta+h*v)-center for h in steps], axis=-1)
        for k, a in (("nll", nll), ("pred", scores), ("ratios", ratios)):
            values[f"{split}/{k}"] = a
    path = out / "matched.npz"
    np.savez_compressed(path, **values)
    manifest(out, "matched", start, archive_sha256=digest(path), covariance="frozen P6 A-matched")


def physical(out, cfg, phys, anchor, directions, bounds):
    start = perf_counter()
    p = out / "cohort"
    p.mkdir()
    LC56["generate"](p, phys, anchor, directions, bounds)
    pair = out / "pairs"
    pair.mkdir()
    LC56["pair_references"](pair, phys, anchor, directions, bounds, p)


def complete_physical(out, cfg, phys):
    start = perf_counter()
    p, pair = out / "cohort", out / "pairs"
    matched_data(out, cfg, phys, p)
    current = read(p / "physical.json")
    previous = read(ARCHIVE / "p66-tdcii-lc56/physical.json")
    intersection = {}
    for name in ("noise_hashes", "foreground_hashes", "observation_hash"):
        if name == "observation_hash":
            old = set().union(*(set(numpy_archive(ARCHIVE / "p66-tdcii-lc56" / f"{split}.npz")
                                     ["observation_sha256"]) for split in previous["splits"]))
            new = set().union(*(set(numpy_archive(p / f"{split}.npz")["observation_sha256"])
                               for split in current["splits"]))
        else:
            old = set().union(*(set(a[name]) for a in previous["splits"].values()))
            new = set().union(*(set(a[name]) for a in current["splits"].values()))
        intersection[name] = len(old & new)
    check(not any(intersection.values()), "Physical reuse")
    manifest(out, "generation", start, matched=digest(out/"matched.npz"),
             physical=digest(p/"physical.json"), pair=digest(pair/"pairs.json"),
             intersection_with_lc56=intersection, observations=current["independent_draws"],
             passed=True)


def mu_at(q, axis):
    return .72 + .24*np.tanh(2*(q @ axis))


def mix_log(z, q, axis):
    mu = mu_at(q, axis)
    x = z @ bases()[:, 0]
    var = 1-mu**2
    comps = -.5*(np.stack(((x-mu)**2, (x+mu)**2), axis=-1)/var[..., None]
                 +np.log(2*np.pi*var)[..., None])
    return -.5*(np.sum(z*z, axis=-1)-x*x+(DIM-1)*np.log(2*np.pi)) + logsumexp(comps, axis=-1)-np.log(2)


def synthetic(out, cfg, phys, anchor, directions, bounds):
    start = perf_counter()
    synth = {**phys, "registered_design": {**phys["registered_design"]}}
    synth["registered_design"].update(new_direction_per_center=16, new_ten_per_center=16)
    theta, _, groups, _ = LC56["design"](synth, anchor, directions, bounds)
    rows = LC56["ledger"](synth, groups)
    width = np.diff(bounds, axis=1).ravel()
    q = 2*(theta-bounds[:, 0])/width-1
    vectors = np.vstack((directions, np.diag(.1*width)))
    dq = 2*vectors/width
    w = dq[1]/np.linalg.norm(dq[1])
    Q = bases()
    check(np.max(np.abs(Q.T@Q-np.eye(DIM))) <= 1e-13, "Shared basis orthogonality")
    archive = {}
    max_fd = 0.
    for name, ns in cfg["synthetic_namespaces"].items():
        rng = np.random.default_rng(ns)
        center = np.asarray([r[0] for r in rows[name]])
        condition = q[center]
        mu = mu_at(condition, w)
        tanh = np.tanh(2*(condition@w))
        dmu = .48*(1-tanh*tanh)[:, None]*(dq@w)
        s = rng.choice([-1., 1.], size=len(center))
        e = rng.standard_normal((len(center), DIM))
        var = 1-mu*mu
        x = s*mu + e[:, 0]*np.sqrt(var)
        e[:, 0] = x
        z = e@Q.T
        raw = np.stack(((x-mu)/np.sqrt(var),(x+mu)/np.sqrt(var)), axis=1)
        derivative = raw * np.array([1.,-1.])[None]/np.sqrt(var)[:, None]
        derivative -= (raw**2-1)*mu[:, None]/var[:, None]
        resp = np.exp(-.5*raw**2-logsumexp(-.5*raw**2,axis=1,keepdims=True))
        exact = np.sum(resp*derivative, axis=1)[:, None]*dmu
        joint = derivative[np.arange(len(s)), (s<0).astype(int), None]*dmu
        fisher = np.sqrt(1/var+2*mu*mu/(var*var))[:, None]*np.abs(dmu)
        exact_log = mix_log(z,condition,w)
        h = 2**-16
        fd = np.stack([(mix_log(z,condition+h*d,w)-mix_log(z,condition-h*d,w))/(2*h)
                       for d in dq], axis=1)
        max_fd = max(max_fd, float(np.max(np.abs(exact-fd))))
        data = dict(center=center, z=z, q=condition, joint=joint, teacher=exact, fisher=fisher,
                    dq=np.broadcast_to(dq,(len(z),len(vectors),10)), exact_log=exact_log)
        archive.update({f"{name}/{k}":a for k,a in data.items()})
    check(max_fd < 1e-6, "Known mixture score finite difference")
    path = out/"mixture.npz"
    np.savez_compressed(path, **archive, axis=w)
    manifest(out, "mixture", start, archive_sha256=digest(path), analytic_oracle_score_fd=max_fd,
             trained_samples=len(rows["train"]), dev_samples=len(rows["dev"]),
             analytic_mean=0., analytic_variance=1., namespaces=cfg["synthetic_namespaces"])



def dataset(domain, source, name, phys):
    if domain == "mixture":
        with np.load(source / "mixture.npz", allow_pickle=False) as arrays:
            a = {k.split("/")[1]: arrays[k] for k in arrays.files if k.startswith(name + "/")}
        zeros = np.zeros((len(a["z"]), a["dq"].shape[1], DIM))
        a.update(y=a["z"], dz=zeros, det=np.zeros(len(zeros)), ddet=zeros[..., 0],
                 gaussian=zeros[..., 0])
        return a
    p = source / "cohort"
    ref = numpy_archive(p / "reference.npz")
    return LC56["load_split"](p, name, ref, phys, training=name == "train")


def model(cfg, architecture, nll, joint):
    import jax
    import jax.numpy as jnp
    import optax

    jax.config.update("jax_enable_x64", True)
    o = cfg["optimizer"]
    rank = o["rank"]
    basis = jnp.asarray(np.eye(DIM) if architecture == "affine" else bases())
    is_hybrid = architecture in ("hybrid", "symmetric")
    size = 2*DIM + rank*is_hybrid
    hidden = o["hidden"]
    log2pi = np.log(2*np.pi)

    def initialize(seed):
        key = jax.random.PRNGKey(seed)
        # Identical encoder, mean and variance initialization across arms.
        return dict(encoder=.1*jax.random.normal(key, (10,hidden), dtype=jnp.float64),
                    bias=jnp.zeros(hidden), head=jnp.zeros((hidden,size)), offset=jnp.zeros(size))

    def distribution(params, q, time):
        ar = jnp.tanh(q @ params["encoder"] + params["bias"]) @ params["head"] + params["offset"]
        mean = 3*jnp.tanh(ar[:DIM]/3)
        if architecture == "symmetric":
            mean = jnp.zeros_like(mean)
        var = jnp.exp(1.2*jnp.tanh(ar[DIM:2*DIM]))
        signal = jnp.exp(-time*(o["beta_start"]+.5*(o["beta_end"]-o["beta_start"])*time))
        signal_sqrt = jnp.sqrt(signal)
        # Total variance includes the displacement. Using the same var in the
        # linear control makes the moment contract explicit.
        delta = jnp.zeros(DIM)
        if is_hybrid:
            delta = delta.at[:rank].set(jnp.sqrt(var[:rank])*.97*jax.nn.sigmoid(ar[2*DIM:]))
        within_var = signal*(var-delta**2)+(1-signal)
        return signal_sqrt*mean, within_var, signal_sqrt*delta

    def log_density(params, z, q, time):
        mean, var, delta = distribution(params, q, time)
        x = z @ basis - mean
        a = .5*delta**2/var
        b = x*delta/var
        return jnp.sum(-.5*(x*x/var + jnp.log(var) + log2pi) - a +
                       jnp.logaddexp(b, -b) - np.log(2.))

    def score_trace(params, z, q, time):
        mean, var, delta = distribution(params, q, time)
        x = z @ basis-mean
        coeff = delta/var
        tanh = jnp.tanh(x*coeff)
        return basis @ (-x/var+coeff*tanh), jnp.sum(-1/var+coeff**2*(1-tanh**2))

    def parameter(params,z,q,dz,dq):
        a,b = jax.grad(log_density, argnums=(1,2))(params,z,q,0.)
        return dz@a+dq@b

    b_log = jax.jit(jax.vmap(log_density, in_axes=(None,0,0,0)))
    b_field = jax.jit(jax.vmap(score_trace, in_axes=(None,0,0,0)))
    b_parameter = jax.jit(jax.vmap(parameter, in_axes=(None,0,0,0,0)))

    def loss(params, a, time, noise):
        s = jnp.exp(-time*(o["beta_start"]+.5*(o["beta_end"]-o["beta_start"])*time))
        sigma = jnp.sqrt(1-s)
        z = a["z"]*jnp.sqrt(s)[:,None]+sigma[:,None]*noise
        prediction, _ = b_field(params,z,a["q"],time)
        value = jnp.mean((sigma[:,None]*prediction+noise)**2)
        if nll:
            value -= o["lambda_nll"]*jnp.mean(b_log(params,a["z"],a["q"],jnp.zeros_like(time))+a["det"])/DIM
        if joint:
            score = b_parameter(params,a["z"],a["q"],a["dz"],a["dq"])+a["ddet"]
            weights = 1/jnp.maximum(o["score_floor"],a["fisher"])**2
            value += o["lambda_joint"]*J.supervision_loss(score,a["joint"],weights)/weights.shape[1]
        return value

    optimizer = optax.adamw(o["learning_rate"], weight_decay=o["weight_decay"])

    def block(carry, data):
        def step(state, _):
            p, ema, opt, rng = state
            rng, draw, time, noise = jax.random.split(rng, 4)
            n = o["batch"]
            ids = jax.random.randint(draw,(n,),0,len(data["z"]))
            a = {k:v[ids] for k,v in data.items()}
            t = jax.random.uniform(time,(n,),minval=.001,maxval=.999,dtype=jnp.float64)
            e = jax.random.normal(noise,(n,DIM),dtype=jnp.float64)
            value,deriv = jax.value_and_grad(loss)(p,a,t,e)
            step,opt = optimizer.update(deriv,opt,p)
            p = optax.apply_updates(p,step)
            decay = o["ema"]
            ema = jax.tree.map(lambda a,b:decay*a+(1-decay)*b,ema,p)
            return (p,ema,opt,rng),value
        return jax.lax.scan(step,carry,None,length=o["block"])

    return dict(init=initialize, log=b_log, parameter=b_parameter,
                field=b_field, single_log=jax.jit(log_density), single_field=jax.jit(score_trace),
                distribution=jax.jit(distribution), optimizer=optimizer, update=jax.jit(block),
                density_vec=jax.jit(jax.grad(log_density,argnums=1)),
                trace_vec=jax.jit(jax.hessian(log_density,argnums=1)))


def save_state(path, state, history, count):
    p,ema,_,rng = state
    np.savez_compressed(path, **{f"raw_{k}":np.asarray(v) for k,v in p.items()},
                        **{f"ema_{k}":np.asarray(v) for k,v in ema.items()},
                        loss=np.asarray(history), count=count, rng=np.asarray(rng))


def fit(out,cfg,phys,source,domain):
    import jax
    import jax.numpy as jnp

    start = perf_counter()
    jax.config.update("jax_enable_x64",True)
    train = dataset(domain,source,"train",phys)
    data = {k:jnp.asarray(train[k]) for k in ("z","q","dz","dq","joint","fisher","det","ddet")}
    checkpoints = cfg["optimizer"]["updates"]
    inc = cfg["optimizer"]["block"]
    jobs = []
    for name, variant in cfg["arms"].items():
        ops = model(cfg,*variant)
        for seed in cfg["seeds"]:
            r = Path(f"{name}-{seed}")
            (out/r).mkdir()
            begin = perf_counter()
            job = dict(arm=name,seed=seed,status="failed",files={},completed_updates=0)
            try:
                p = ops["init"](seed)
                cost = cfg["cost"]
                state = (p,p,ops["optimizer"].init(p),jax.random.PRNGKey(seed+17))
                compile_start = perf_counter()
                update = ops["update"].lower(state,data).compile()
                jit_seconds = perf_counter()-compile_start
                check(jit_seconds<=cost["compile_max_seconds"],"Compile budget exceeded")
                job["compile_seconds"] = jit_seconds
                history = []
                wall_ckpt = None
                train_seconds = 0.
                for count in range(inc,max(checkpoints)+1,inc):
                    ts = perf_counter()
                    state,value = update(state,data)
                    loss = float(np.mean(np.asarray(value)))
                    train_seconds += perf_counter()-ts
                    check(np.isfinite(loss), "Nonfinite fit loss")
                    history.append(loss)
                    job.update(completed_updates=count,update_seconds=train_seconds)
                    check(train_seconds<=cost["postjit_max_seconds"] and rss()<=cost["peak_rss_gib"]*2**30,
                          "Execution budget exceeded")
                    if train_seconds <= cost["equal_wall_seconds"]:
                        wall_ckpt = (state,tuple(history),count,train_seconds)
                    if count in checkpoints:
                        path = r/f"ema-{count}.npz"
                        save_state(out/path,state,history,count)
                        job["files"][str(count)] = dict(path=str(path),sha256=digest(out/path),
                                                       stable_seconds=train_seconds,updates=count)
                check(wall_ckpt is not None, "No equal-wall budget checkpoint")
                state,loss,count,elapsed = wall_ckpt
                path = r/"ema-wall.npz"
                save_state(out/path,state,loss,count)
                job["files"]["wall"] = dict(path=str(path),sha256=digest(out/path),stable_seconds=elapsed,updates=count)
                job.update(status="ok", parameters=sum(x.size for x in jax.tree.leaves(p)),
                           compile_seconds=jit_seconds,update_seconds=train_seconds,
                           cost_passed=bool(train_seconds<=cost["postjit_max_seconds"]
                                            and jit_seconds<=cost["compile_max_seconds"]
                                            and rss()<=cost["peak_rss_gib"]*2**30),
                           first_loss=history[0],last_loss=history[-1])
            except (ValueError,RuntimeError,FloatingPointError) as error:
                job.update(error=str(error),cost_passed=False)
            job["elapsed_seconds"] = perf_counter()-begin
            jobs.append(job)
            print(domain,name,seed,job["status"],job["completed_updates"],
                  f'{job["elapsed_seconds"]:.2f}s',flush=True)
    if domain == "physical":
        inputs = {k:digest(source/"cohort"/f"{k}.npz") for k in ("train","train-labels","reference")}
    else:
        inputs = {"mixture_sha256":digest(source/"mixture.npz")}
    manifest(out,"fits",start,domain=domain,rows=len(data["z"]),backend=jax.default_backend(),
             jax=jax.__version__,jobs=jobs,input_hashes=inputs,locked_data_access=False)



def ema(path):
    return LC56["load_ema"](path)


def pair_data(domain, source, name, data, phys, cfg):
    if domain == "physical":
        reference = numpy_archive(source/"cohort/reference.npz")
        pairs = numpy_archive(source/"pairs/pairs.npz")
        return LC56["scaffold"](name,data,reference,pairs,phys), None
    steps = np.asarray(cfg["synthetic_pair_u"])
    q = data["q"][:,None,None,:]+steps[None,None,:,None]*data["dq"][:,:3,None,:]
    z = np.broadcast_to(data["z"][:,None,None,:],q.shape[:-1]+(DIM,))
    axis = numpy_archive(source/"mixture.npz")["axis"]
    return (dict(pair_q=q,pair_z=z,pair_det=np.zeros(q.shape[:-1]),g_ratio=np.zeros(q.shape[:-1])),
            mix_log(z,q,axis)-data["exact_log"][:,None,None])


def normal_density(data):
    return data["det"]-.5*np.sum(data["z"]**2+np.log(2*np.pi),axis=1)


def predict(ops, w, data, pair, cfg, noise):
    size = len(data["z"])
    pred = np.asarray(ops["parameter"](w,data["z"],data["q"],data["dz"],data["dq"]))+data["ddet"]
    log = np.asarray(ops["log"](w,data["z"],data["q"],np.zeros(size)))+data["det"]
    time = .08
    o = cfg["optimizer"]
    alpha = np.exp(-.5*time*(o["beta_start"]+.5*(o["beta_end"]-o["beta_start"])*time))
    sigma = np.sqrt(1-alpha**2)
    noised = data["z"]*alpha+noise*sigma
    score,_ = ops["field"](w,noised,data["q"],np.full(size,time))
    dsm = np.mean((noise+sigma*np.asarray(score))**2,axis=1)
    shape = pair["pair_det"].shape
    l = np.asarray(ops["log"](w,pair["pair_z"].reshape(-1,DIM),pair["pair_q"].reshape(-1,10),
                              np.zeros(np.prod(shape)))).reshape(shape)+pair["pair_det"]
    return dict(pred=pred,nll=-log/DIM,dsm=dsm,
                dsm_ref=np.mean((noise-sigma*noised)**2,axis=1),ratios=l-log[:,None,None])


def grouped(value, center):
    return np.stack([value[center==i].mean(axis=0) for i in np.unique(center)])


def stats(value, center, cfg, adjusted=False):
    by = grouped(value,center)
    rng = np.random.default_rng(cfg["primary"]["bootstrap_seed"])
    sampled = rng.integers(len(by),size=(cfg["primary"]["bootstrap_samples"],len(by)))
    dist = by[sampled].mean(axis=1)
    alpha = cfg["primary"]["alpha"]
    family = cfg["primary"]["family_size"] if adjusted else 1
    interval = np.quantile(dist,[alpha/2,1-alpha/2,1-alpha/family],axis=0)
    return dict(mean=by.mean(axis=0).tolist(),ci95=interval[:2].tolist(),upper95=interval[2].tolist())


def errors(result, data, known):
    teacher = data["joint"] if known is None else known
    signed = result["pred"]-teacher
    base = data["gaussian"]-teacher
    return signed, signed**2-base**2


def split_metrics(result, data, pair, known, true_ratio, cfg):
    signed, risk_delta = errors(result,data,known)
    c = data["center"]
    log_error = -DIM*result["nll"]-data["exact_log"] if known is not None else None
    ratio = pair["g_ratio"] if true_ratio is None else true_ratio
    return dict(rows=len(c),centers=len(np.unique(c)),nll_pc=float(result["nll"].mean()),
                excess_nll=stats(result["nll"]+normal_density(data)/DIM,c,cfg,True),
                score_bias=stats(signed[:,:3],c,cfg),
                score_rmse=np.sqrt(np.mean(signed[:,:3]**2,axis=0)).tolist(),
                score_risk=stats(risk_delta[:,:3],c,cfg,True),
                ten_axis_rmse=np.sqrt(np.mean(signed[:,3:]**2,axis=0)).tolist(),
                dsm=float(result["dsm"].mean()) if "dsm" in result else None,
                dsm_ref=float(result["dsm_ref"].mean()) if "dsm_ref" in result else None,
                density_rmse_nat=float(np.sqrt(np.mean(log_error**2))) if log_error is not None else None,
                pair_rmse_nat=np.sqrt(np.mean((result["ratios"]-ratio)**2,axis=0)).tolist(),
                all_pair_rmse_nat=float(np.sqrt(np.mean((result["ratios"]-ratio)**2))),
                base_pair_rmse_nat=float(np.sqrt(np.mean((pair["g_ratio"]-ratio)**2))))


def exact_reference(domain,data,pair,true_ratio):
    if domain == "mixture":
        exact = dict(pred=data["teacher"],nll=-data["exact_log"]/DIM,ratios=true_ratio)
        return "mixture-oracle", exact
    exact = dict(pred=data["gaussian"],nll=-normal_density(data)/DIM,ratios=pair["g_ratio"])
    return "A-correlated-dense", exact


def build_score_stencil(domain, source, data, cfg, kernel):
    """Precompute candidate transforms with the selected observation held fixed."""
    i = len(data["z"])//2
    step = cfg["numerical"]["score_step_u"]
    q = data["q"][i]
    dq = data["dq"][i, :3]
    delta = step*np.array([-1.,-.5,.5,1.])
    q_at = q+dq[:,None,:]*delta[None,:,None]
    z_at = np.broadcast_to(data["z"][i],(*q_at.shape[:-1],DIM)).copy()
    jac = np.zeros(q_at.shape[:-1])
    if domain=="physical":
        reference = numpy_archive(source/"cohort/reference.npz")
        center = reference["theta"][data["center"][i]]
        make_cov = covariance_kernel(numpy_archive(kernel/"kernel.npz"))
        vec = reference["vectors"][:3]
        y = data["y"][i]
        for direction in range(3):
            for probe,u in enumerate(delta):
                l,s = J.covariance_factor(make_cov(center+u*vec[direction]))
                z_at[direction,probe] = J.whiten_rows(y[None],(l,s))[0]
                jac[direction,probe] = 20*np.log(6)-np.log(l.diagonal()*s).sum()
    return dict(i=i,step=step,q=q_at,z=z_at,jac=jac)


def score_stencil_error(ops,w,data,stencil):
    i = stencil["i"]
    j = slice(i,i+1)
    pred = np.asarray(ops["parameter"](w,data["z"][j],data["q"][j],
                                       data["dz"][j],data["dq"][j]))[0,:3]+data["ddet"][i,:3]
    values = np.asarray(ops["log"](w,stencil["z"].reshape(-1,DIM),stencil["q"].reshape(-1,10),
                                    np.zeros(12))).reshape(3,4)+stencil["jac"]
    h = stencil["step"]
    coarse = (values[:,3]-values[:,0])/(2*h)
    half = (values[:,2]-values[:,1])/h
    return dict(predicted=pred.tolist(),finite_difference=half.tolist(),
                max_half_step_error=float(np.max(np.abs(half-pred))),
                max_step_difference=float(np.max(np.abs(half-coarse))))


def numerical_flow(w, ops, data, pair, cfg, stencil):
    from sgwb_diffusion.likelihoods.probability_flow import (
        FlowError, FlowSettings, integrate_probability_flow, standard_normal_logpdf,
    )
    from sgwb_diffusion.models.residual_score import ScoreEvaluation
    from sgwb_diffusion.models.vp import VPSchedule

    o, n = cfg["optimizer"], cfg["numerical"]
    dose = VPSchedule(o["beta_start"],o["beta_end"])
    # One observation and every registered near/far endpoint.
    i = len(data["z"])//2
    z = np.vstack((data["z"][i],pair["pair_z"][i].reshape(-1,DIM)))
    q = np.vstack((data["q"][i],pair["pair_q"][i].reshape(-1,10)))
    probe = []
    for zi,qi in zip(z,q,strict=True):
        start = perf_counter()
        log = lambda x,t: float(ops["single_log"](w,x,qi,t))
        truth = log(zi,0.)
        score,trace = ops["single_field"](w,zi,qi,0.)
        ad = np.asarray(ops["density_vec"](w,zi,qi,0.))
        ad_trace = float(np.trace(np.asarray(ops["trace_vec"](w,zi,qi,0.))))

        def field(x,t):
            s,div = ops["single_field"](w,x,qi,t)
            return ScoreEvaluation(np.asarray(s),float(div))

        def integrate(name, endpoint):
            rtol,atol = (n[f"{name}_{k}"] for k in ("rtol","atol"))
            return integrate_probability_flow(zi,field,dose,endpoint,FlowSettings(
                rtol=rtol,state_atol=atol,integral_atol=atol))

        try:
            strict,tighter = [integrate(k,log) for k in ("strict","tighter")]
            terminal = standard_normal_logpdf(tighter.terminal_state,1.)
            probe.append(dict(
                status="ok",truth_nat=truth,strict_error_nat=strict.model_logpdf-truth,
                tighter_error_nat=tighter.model_logpdf-truth,
                strict_minus_tighter_nat=strict.model_logpdf-tighter.model_logpdf,
                normal_terminal_minus_exact_nat=terminal-tighter.terminal_logpdf,
                score_ad_max=float(np.max(np.abs(ad-np.asarray(score)))),
                trace_ad_abs=abs(float(trace)-ad_trace),nfe_strict=strict.nfe,nfe_tighter=tighter.nfe,
                wall_strict_seconds=strict.elapsed_seconds,wall_tighter_seconds=tighter.elapsed_seconds,
                audit_seconds=perf_counter()-start))
        except FlowError as err:
            probe.append(dict(status="failed",details=str(err),nfe=err.nfe,elapsed=err.elapsed_seconds))
    successful = [p for p in probe if p["status"]=="ok"]
    err = np.array([p["tighter_error_nat"] for p in successful])
    passes = (len(successful)==len(probe) and np.ptp(err)<=n["lc1_range_nat"]
              and max(abs(p["strict_minus_tighter_nat"]) for p in successful)<n["strict_or_terminal_nat"]
              and max(abs(p["normal_terminal_minus_exact_nat"]) for p in successful)<n["strict_or_terminal_nat"]
              and max(max(p["score_ad_max"],p["trace_ad_abs"]) for p in successful) < 1e-9)
    score_check = score_stencil_error(ops,w,data,stencil)
    passes = passes and max(score_check["max_half_step_error"],score_check["max_step_difference"]) <= n["score_fd_max"]
    return dict(passed=bool(passes),probe=probe,score_stencil=score_check)


def condition_pair_decision(cfg, rows, datasets):
    """Apply frozen gates once using paired rows and average-of-seed losses."""
    result = []
    p = cfg["primary"]
    for arm in cfg["arms"]:
        rf = rows.get(arm,[])
        if len(rf)!=len(cfg["seeds"]):
            result.append(dict(arm=arm,status="fit_or_evaluation_failed"))
            continue
        sources = datasets["physical"]
        g = sources["G_control"]
        actual = sources["ten_test"]
        general = np.isin(g["center"], np.unique(actual["center"]))
        gc = g["center"][general]
        check(np.array_equal(np.unique(gc),np.unique(actual["center"])), "Paired G/P centers")
        ppred = [x["prediction"]["ten_test"] for x in rf]
        gpred = [x["prediction"]["G_control"] for x in rf]
        sub_p = [a["nll"]+normal_density(actual)/DIM for a in ppred]
        sub_g = [(a["nll"]+normal_density(g)/DIM)[general] for a in gpred]
        risk = np.mean([errors(a,actual,None)[1][:,p["direction_index"]] for a in ppred],axis=0)
        pr = stats(risk,actual["center"],cfg,True)
        nll_p = stats(np.mean(sub_p,axis=0),actual["center"],cfg,True)
        nll_g = stats(np.mean(sub_g,axis=0),gc,cfg,True)
        excess_interaction = grouped(np.mean(sub_g,axis=0),gc)-grouped(np.mean(sub_p,axis=0),actual["center"])
        interaction = stats(excess_interaction,np.unique(gc),cfg)
        oracle = []
        for x in rf:
            ratio = [x["mixture"][k]["pair_error"] for k in ("direction_test","ten_test")]
            baseline = [x["mixture"][k]["base_error"] for k in ("direction_test","ten_test")]
            e = float(np.sqrt(np.mean(np.concatenate(ratio)**2)))
            e0 = float(np.sqrt(np.mean(np.concatenate(baseline)**2)))
            lim = min(p["mixture_pair_abs"],p["mixture_pair_ratio"]*e0)
            oracle.append(dict(seed=x["seed"],rmse_nat=e,zero_rmse_nat=e0,threshold_nat=lim,passed=e<=lim))
        result.append(dict(arm=arm,status="complete",P_ACC_AST=pr,P_NLL=nll_p,G_NLL=nll_g,
                           P_minus_G_NLL_gain=interaction,mixture=oracle,
                           risk_passed=pr["upper95"]<=p["excess_risk_limit"],
                           P_nll_passed=nll_p["upper95"]<=p["excess_nll_limit"],
                           G_nll_passed=nll_g["upper95"]<=p["excess_nll_limit"]))
    return result


def evaluate(out,cfg,phys,physical,mixture,fit_p,fit_m,kernel):
    start = perf_counter()
    train_domains = {"mixture":(mixture,fit_m),"physical":(physical,fit_p)}
    saved = {}
    metrics = {}
    flow = {}
    mixture_pairs = {}
    physical_predictions = {}
    failures = []
    datasets = {}
    for domain,(source,training) in train_domains.items():
        fit_doc = read(training/"fits.json")
        names = ("dev",*P_SPLITS,"G_control") if domain=="physical" else ("dev",*P_SPLITS)
        datasets[domain] = data = {k:dataset(domain,source,k,phys) for k in names}
        pairs = {k:pair_data(domain,source,k,data[k],phys,cfg) for k in names}
        stencil = build_score_stencil(domain,source,data["ten_test"],cfg,kernel)
        fold_noise = {k:np.random.default_rng(cfg["primary"]["bootstrap_seed"]+j).standard_normal(data[k]["z"].shape)
                      for j,k in enumerate(names)}
        matched = numpy_archive(physical/"matched.npz") if domain=="physical" else None
        metrics[domain] = domain_metrics = {}
        for k in names:
            d = data[k]
            pair, ratio = pairs[k]
            known = d["teacher"] if domain=="mixture" else (d["gaussian"] if k=="G_control" else None)
            if known is not None and domain=="physical":
                d["exact_log"] = normal_density(d)
            prefix, ref = exact_reference(domain,d,pair,ratio)
            control = dict(pred=d["gaussian"],nll=-normal_density(d)/DIM,ratios=pair["g_ratio"])
            m = {prefix:ref, ("A-matched" if matched is not None else "zero-correction"):
                 ({f:matched[f"{k}/{f}"] for f in ("nll","pred","ratios")} if matched is not None else control)}
            for label,r in m.items():
                domain_metrics.setdefault(label,{})[k] = split_metrics(r,d,pair,known,ratio,cfg)
                saved.update({f"{domain}/{label}/{k}/{v}":a for v,a in r.items()})
        for job in fit_doc["jobs"]:
            name, seed = job["arm"],job["seed"]
            if job["status"]!="ok":
                failures.append(dict(domain=domain,arm=name,seed=seed,stage="fit"))
                continue
            ops = model(cfg,*cfg["arms"][name])
            for checkpoint,weight in job["files"].items():
                key = f"{name}-{seed}-{checkpoint}"
                w_path = training/weight["path"]
                check(digest(w_path)==weight["sha256"],"Weight custody")
                w = ema(w_path)
                m = domain_metrics[key] = {}
                predictions = {}
                for k in names:
                    d = data[k]
                    pair, ratio = pairs[k]
                    try:
                        result = predict(ops,w,d,pair,cfg,fold_noise[k])
                        check(all(np.isfinite(v).all() for v in result.values()),"Nonfinite model evaluation")
                    except (ValueError,RuntimeError,FloatingPointError) as err:
                        failures.append(dict(domain=domain,arm=name,seed=seed,stage=k,checkpoint=checkpoint,
                                             details=str(err)))
                        continue
                    known = d["teacher"] if domain=="mixture" else (d["gaussian"] if k=="G_control" else None)
                    m[k] = split_metrics(result,d,pair,known,ratio,cfg)
                    predictions[k] = result
                    saved.update({f"{domain}/{key}/{k}/{v}":a for v,a in result.items()})
                if checkpoint==str(max(cfg["optimizer"]["updates"])) and len(m)==len(names):
                    suite = "ten_test"
                    flow[f"{domain}/{name}-{seed}"] = numerical_flow(w,ops,data[suite],pairs[suite][0],cfg,stencil)
                    if domain=="mixture":
                        mixture_pairs[name,seed] = {
                            k:dict(pair_error=predictions[k]["ratios"]-pairs[k][1],base_error=pairs[k][0]["g_ratio"]-pairs[k][1])
                            for k in ("direction_test","ten_test")}
                    else:
                        physical_predictions[name,seed] = predictions
            print(domain,name,seed,"evaluated",flush=True)
    ready = {name:[dict(seed=s,mixture=mixture_pairs[name,s],prediction=physical_predictions[name,s])
                   for s in cfg["seeds"] if (name,s) in mixture_pairs and (name,s) in physical_predictions]
             for name in cfg["arms"]}
    decisions = condition_pair_decision(cfg,ready,datasets)
    contrast = {}
    for d in ("physical","mixture"):
        bunch = datasets[d]["ten_test"]
        test_center = bunch["center"]
        contrast[d] = {}
        cpt = str(max(cfg["optimizer"]["updates"]))
        for a in ("hybrid-dsm","hybrid-full","symmetric-full"):
            b = "linear-dsm" if a=="hybrid-dsm" else "linear-full"
            try:
                paired = [[saved[f"{d}/{model_name}-{seed}-{cpt}/ten_test/{name}"]
                           for seed in cfg["seeds"] for model_name in (a,b)]
                          for name in ("nll","pred")]
            except KeyError:
                continue
            n1,n0 = np.asarray(paired[0])[::2],np.asarray(paired[0])[1::2]
            s1,s0 = np.asarray(paired[1])[::2],np.asarray(paired[1])[1::2]
            teacher = bunch["joint"] if d=="physical" else bunch["teacher"]
            risk = np.mean((s1-teacher)**2-(s0-teacher)**2,axis=0)
            contrast[d][f"{a} vs {b}"] = dict(
                nll=stats((n1-n0).mean(axis=0),test_center,cfg),
                score_risk=stats(risk[:,:3],test_center,cfg))
    path = out/"predictions.npz"
    np.savez_compressed(path,**saved)
    manifest(out,"evaluation",start,predictions_sha256=digest(path),metrics=metrics,
             flow=flow,decision_screen=decisions,same_basis_contrast=contrast,failures=failures,
             physical_fit_sha256=digest(fit_p/"fits.json"),mixture_fit_sha256=digest(fit_m/"fits.json"))



def prepare_timing_kernel(out,cfg,phys,physical):
    """Archive the frozen exact physical covariance ingredients for online timing."""
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity,snapshot_xyz_tables
    from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection

    start = perf_counter()
    pn = runpy.run_path(str(SCRIPTS / "run-tdcii-p6-pn.py"))
    context = pn["load_context"](point_index=1)
    _,_,layout,_,driver,orbit,_,_,_,_,_,pair,h0 = context
    n,dt = len(driver.time_tcb_s),driver.cadence_s
    freq = np.fft.rfftfreq(n,dt)[1:-1]
    positions = np.asarray(phys["registered_design"]["retained_bin_positions"])
    nt = len(positions)
    transfer = np.fft.rfft(real_fft_projection(layout,positions),axis=-1)[:,1:-1]
    # real_fft_projection emits day and bin with independent real/imaginary rows.
    order = np.arange(4*nt).reshape(2,2,nt).transpose(1,2,0).ravel()
    sign = np.tile([1,-1],2*nt)
    transfer = np.ascontiguousarray(transfer[order]*sign[:,None])
    d = pair["sky_quadrature"]
    lat,w = np.polynomial.legendre.leggauss(d["latitude_nodes"])
    lon = d["longitude_nodes"]
    sky = [(2*np.pi*i/lon,np.arcsin(x),v/(2*lon)) for i in range(lon) for x,v in zip(lat,w)]
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit,driver.time_tcb_s[0],n*dt),freq,sky)
    project = LC56["M"]["LC5"]["project_stationary"]
    term = lambda m: XYZ_BASIS@m@XYZ_BASIS.T
    acc = project(transfer,term(tables["acc_transfer"])*1e-30,n,dt)
    oms = project(transfer,term(tables["oms_transfer"])*1e-24,n,dt)
    scale = 2*3*h0*h0/(4*np.pi**2*freq**3)
    gw = term(tables["response"])*scale[:,None,None]
    reference = numpy_archive(physical/"cohort/reference.npz")
    cache_path = ARCHIVE.parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz"
    cache = numpy_archive(cache_path)
    path = out/"kernel.npz"
    np.savez_compressed(path,n=n,dt=dt,transfer=transfer,freq=freq,band_covariance=reference["band_covariance"],
                         acc=acc,oms=oms,gw=gw,**{k:cache[k] for k in (
                             "band_edges_hz","populated_band_indices","hubble_si","reference_frequency_hz",
                             "uncut_catalogue_power","quadrature_order")})
    calc = covariance_kernel(numpy_archive(path))
    errors = []
    for t, expected in zip(reference["theta"],reference["C"],strict=True):
        result = calc(t)
        lower, diag = J.covariance_factor(expected)
        errors.append(float(np.max(np.abs(J.whiten_covariance(result-expected, lower, diag)))))
    check(max(errors)<=1e-7,"Online covariance cache/whitening overlap")
    manifest(out,"kernel",start,archive_sha256=digest(path),max_whitened_error=max(errors),
             centers=len(errors),finite_window_cache_sha256=digest(cache_path))


def covariance_kernel(arr):
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.physics.foreground import target_band_power

    project = LC56["M"]["LC5"]["project_stationary"]
    n,dt = arr["n"].item(),arr["dt"].item()
    edges,bands = arr["band_edges_hz"],arr["populated_band_indices"]
    h0,f0 = arr["hubble_si"].item(),arr["reference_frequency_hz"].item()
    def cov(t):
        powers = target_band_power(edges,t[2:6],h0,f0,order=arr["quadrature_order"].item())
        galactic = np.einsum("b,bij->ij",powers[bands]/arr["uncut_catalogue_power"],arr["band_covariance"])
        omega = spectrum_components(arr["freq"],t)[1:].sum(axis=0)
        common = project(arr["transfer"],omega[:,None,None]*arr["gw"],n,dt)
        total = galactic+common+t[0]**2*arr["acc"]+t[1]**2*arr["oms"]
        return (total+total.T)*.5
    return cov


def timed(out,cfg,physical,kernel,training):
    import jax

    start = perf_counter()
    data = numpy_archive(physical/"cohort/ten_test.npz")
    ref = numpy_archive(physical/"cohort/reference.npz")
    table = read(training/"fits.json")
    n = cfg["cost"]["timing_cases"]
    positions = np.linspace(0,len(data["center"])-1,n,dtype=int)
    case = [(data["observation"][i],ref["theta"][data["center"][i]]) for i in positions]
    cov = covariance_kernel(numpy_archive(kernel/"kernel.npz"))
    matched = matched_blocks()
    take = read(PREVIOUS_CONFIG)["registered_design"]["retained_bin_positions"]
    settings = cfg["cost"]
    results = []
    choices = [("A-matched",None,None),("A-correlated-dense",None,None)]
    choices += [(j["arm"],j["seed"],training/j["files"]["20000"]["path"])
                for j in table["jobs"] if j["status"]=="ok"]
    for arm,seed,path in choices:
        if path is None:
            log = lambda x,t: -.5*np.sum(x*x+np.log(2*np.pi))
            nfe = 0
        else:
            ops = model(cfg,*cfg["arms"][arm])
            weights = ema(path)
            log = lambda x,t: float(ops["single_log"](weights,x,t,0.))
            nfe = 1

        def call(y, theta):
            if arm=="A-matched":
                return matched_density(y,matched(theta)[:,take].reshape(-1,6,6))[0]
            low = J.covariance_factor(cov(theta))
            z = J.whiten_rows(y[None],low)[0]
            q = 2*(theta-ref["bounds"][:,0])/np.diff(ref["bounds"],axis=1).ravel()-1
            return log(z,q)+20*np.log(6)-np.log(low[0].diagonal()*low[1]).sum()

        ts = perf_counter()
        call(*case[0])
        warmup = perf_counter()-ts
        seconds, values, failures = [], [], []
        for index,(y,theta) in enumerate(case):
            now = perf_counter()
            try:
                value = call(y,theta)
                check(np.isfinite(value),"Nonfinite likelihood")
                values.append(float(value))
                seconds.append(perf_counter()-now)
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as err:
                failures.append(dict(case=index,failure=str(err)))
        valid = bool(seconds)
        p95 = float(np.quantile(seconds,.95))*1000 if valid else None
        results.append(dict(arm=arm,seed=seed,n_density_evaluations=nfe,ode_nfe=0,
                            first_call_seconds=warmup,steady_seconds=seconds,values=values,failures=failures,
                            median_ms=float(np.median(seconds))*1000 if valid else None,p95_ms=p95,
                            passed=valid and not failures and p95<=settings["p95_full_ms"]))
        print(arm,seed,"p95 ms",p95,flush=True)
    manifest(out,"timing",start,backend=jax.default_backend(),jax=jax.__version__,
             scope="60D, covariance constructed anew for each theta",indices=positions.tolist(),
             physical_sha256=digest(physical/"generation.json"),kernel_sha256=digest(kernel/"kernel.npz"),
             arms=results)



def promotion(out,cfg,physical,mixture,fit_phys,fit_mix,evaluation,timing):
    start = perf_counter()
    evaluated = read(evaluation/"evaluation.json")
    costs = read(timing/"timing.json")
    trans = {name:read(p/"fits.json") for name,p in (("physical",fit_phys),("mixture",fit_mix))}
    hashes = dict(physical_generation=digest(physical/"generation.json"),
                  mixture_generation=digest(mixture/"mixture.json"),
                  evaluation=digest(evaluation/"evaluation.json"),
                  timing=digest(timing/"timing.json"))
    timing_gate = {(r["arm"],r["seed"]):r["passed"] for r in costs["arms"]}
    response = []
    for row in evaluated["decision_screen"]:
        name = row["arm"]
        seeds = cfg["seeds"]
        jobs = [j for fit_doc in trans.values() for j in fit_doc["jobs"] if j["arm"]==name]
        cost = (len(jobs)==2*len(seeds) and all(j["cost_passed"] for j in jobs)
                and all(timing_gate.get((name,s),False) for s in seeds))
        flow = all(evaluated["flow"].get(f"{key}/{name}-{s}",{}).get("passed",False)
                   for key in trans for s in seeds)
        criteria = dict(complete=row["status"]=="complete", cost=cost, numerical=flow,
                        mixture=bool(row.get("mixture")) and all(m["passed"] for m in row["mixture"]),
                        primary_risk=row.get("risk_passed",False),
                        P_nll=row.get("P_nll_passed",False),G_nll=row.get("G_nll_passed",False))
        response.append(dict(arm=name,eligible=all(criteria.values()),gates=criteria,screen=row))
    eligible = [r["arm"] for r in response if r["eligible"]]
    dev = evaluated["metrics"]["physical"]
    updates = max(cfg["optimizer"]["updates"])
    def priority(arm):
        dev_risk = np.mean([dev[f"{arm}-{s}-{updates}"]["dev"]["score_risk"]["mean"][1]
                            for s in cfg["seeds"]])
        full_cost = np.mean([r["median_ms"] for r in costs["arms"] if r["arm"]==arm])
        return float(dev_risk),float(full_cost)
    candidate = min(eligible,key=priority) if eligible else None
    valid_fits = sum(r["status"]=="ok" for fits in trans.values() for r in fits["jobs"])
    check(len(response)==len(cfg["arms"]), "Incomplete named ablation ledger")
    compute_receipts = [read(physical/"cohort/physical.json"),read(physical/"pairs/pairs.json"),
                        read(physical/"generation.json"),read(mixture/"mixture.json"),
                        *trans.values(),evaluated,costs]
    peak = max(r["peak_rss_bytes"] for r in compute_receipts)
    check(peak<=cfg["cost"]["peak_rss_gib"]*2**30, "Process memory budget exceeded")
    status = "candidate_for_new_confirmation" if candidate else "no_candidate_promoted"
    manifest(out,"decision",start,completed=True,eligible=eligible,selected=candidate,status=status,
             arms=response,fit_count=valid_fits,provenance=hashes,long_chains_paused=True,
             max_stage_rss_bytes=peak)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("physical","matched","mixture","fit-mixture","fit-physical",
                                     "evaluate","kernel","timing","decision"))
    p.add_argument("--root",type=Path,required=True,help="Fresh experiment output root")
    a = p.parse_args()
    cfg,phys,anchor,directions,bounds = settings()
    root = a.root
    root.mkdir(parents=True,exist_ok=True)
    p,m = root/"physical",root/"synthetic"
    fp,fm = root/"fits-physical",root/"fits-mixture"
    e,k,t = root/"evaluation",root/"kernel",root/"timing"
    if a.stage=="matched":
        check(not (p/"generation.json").exists(), "Existing matched receipt")
        complete_physical(p,cfg,phys)
        return
    target, call, args = {
        "physical":(p,physical,(cfg,phys,anchor,directions,bounds)),
        "mixture":(m,synthetic,(cfg,phys,anchor,directions,bounds)),
        "fit-mixture":(fm,fit,(cfg,phys,m,"mixture")),
        "fit-physical":(fp,fit,(cfg,phys,p,"physical")),
        "evaluate":(e,evaluate,(cfg,phys,p,m,fp,fm,k)),
        "kernel":(k,prepare_timing_kernel,(cfg,phys,p)),
        "timing":(t,timed,(cfg,p,k,fp)),
        "decision":(root/"decision",promotion,(cfg,p,m,fp,fm,e,t)),
    }[a.stage]
    target.mkdir()
    call(target,*args)


if __name__=="__main__":
    main()
