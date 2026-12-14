#!/usr/bin/env python3
"""Bind, dry-run and plan projected LC5.8 exclusively on development observations."""
import argparse
import json
import platform
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2, norm, t

ROOT = Path.cwd()
SCRIPTS = ROOT/"scripts/research/route-b"
S = runpy.run_path(str(SCRIPTS/"run-tdcii-p66-lc57-shrink.py"))
H, R = S["H"], S["R"]
L, J = H["L"], H["J"]
read, digest, check, arrays = (H[k] for k in ("read","digest","check","arrays"))
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc58-prep.json"
EVIDENCE = R["ARCHIVE"]/"p66-tdcii-lc58-prep"
SCREEN = R["ARCHIVE"]/"p66-tdcii-lc57-shrink"
LC3 = L["M"]["LC5"]["LC3"]
D = 60


def write(path,start,**obj):
    rss = R["rss"]()
    cfg = read(CONFIG)
    check(rss<=cfg["max_rss_gib"]*2**30,"Host memory envelope")
    info = dict(config_sha256=digest(CONFIG),protocol_sha256=digest(EVIDENCE/"protocol.md"),
                runner_sha256=digest(Path(__file__)),wall_seconds=perf_counter()-start,
                peak_rss_bytes=rss,platform=platform.platform(),python=sys.version.split()[0],
                numpy=np.__version__,confirmation_opened=False,p66_long_chains_paused=True,**obj)
    with path.open("x") as stream:
        json.dump(info,stream,indent=2,allow_nan=False,
                  default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
        stream.write("\n")


def setup():
    cfg = read(CONFIG)
    for path,sha in cfg["hashes"].items():
        check(digest(ROOT/path)==sha,f"Pinned input {path}")
    shrink,parent,model_cfg,phys,anchor,vd,bounds = S["settings"]()
    decision = read(SCREEN/"screen-decision.json")
    check(decision["selected"]=="primary" and all(decision["result"]["primary"]["gates"].values()),
          "LC5.7 eligibility")
    check(cfg["lambda"]==shrink["lambdas"]["primary"] and cfg["seeds"]==shrink["seeds"] and
          cfg["dimension"]==D and cfg["positions"]==phys["registered_design"]["retained_bin_positions"],
          "Frozen target")
    check(not cfg["confirmation_opened"] and cfg["old_chain_paused"],"Preparation only")
    historical = L["M"]["LC5"]["setup"]()
    blocked = set(historical[-1]) | {historical[0][k]["namespace"] for k in ("reserved","diagnostic")}
    for meta in (shrink["physical"],shrink["mixture"],parent["pilot"],parent["screen"],phys["namespaces"]):
        blocked.update(meta.values())
    new = [*cfg["dev_namespaces"].values(),*cfg["future_namespace"].values()]
    check(len(new)==len(set(new)) and not set(new)&blocked,"Unseen namespace partition")
    lc3,reg,centers,_ = LC3["protocol"]()
    check(lc3["positions"]==cfg["positions"] and cfg["step"]==lc3["h"],"Historical condition contract")
    check(cfg["family_size"]==len(centers)*3*2*len(cfg["seeds"]),"Fixed confirmatory family")
    reference = arrays(H["OLD"]/"physical/cohort/reference.npz")
    stress = reference["theta"][parent["historical_neighborhood_center"]]
    centers = np.vstack((centers,stress))
    names = [x[0] for x in lc3["centers"]]+["historic_61_diagnostic"]
    return dict(cfg=cfg,shrink=shrink,model_cfg=model_cfg,phys=phys,centers=centers,names=names,
                dirs=vd,bounds=bounds,direction_names=lc3["direction_names"],
                weights=shrink["weights"],reg=reg)


def kernel():
    return R["covariance_kernel"](arrays(H["OLD"]/"kernel/kernel.npz"))


def models(s):
    import jax
    jax.config.update("jax_enable_x64",True)
    ops = S["model"](s["model_cfg"],s["cfg"]["lambda"])
    return ops,[S["fit_weight"](s["shrink"],"physical",i) for i in s["cfg"]["seeds"]]


def state(cov,y,theta,s):
    return H["online_transform"](cov,y,theta,s["bounds"])


def density(ops,weights,z,q,det):
    norm = -.5*np.sum(z*z+np.log(2*np.pi),axis=1)+det
    values = [np.asarray(ops["log"](w,z,q,np.zeros(len(z))))+det for w in weights]
    out = np.stack([norm,*values],axis=1)
    check(np.isfinite(out).all(),"Finite target scores")
    return out


def scores(s,op,weights,y,theta,cov,derivative,online):
    z,q,det = state(cov,y,theta,s)
    matrices = np.stack([H["gauge"](cov,d) for d in derivative])
    dz = -np.einsum("vij,nj->nvi",matrices,z)
    dq = np.broadcast_to(2*s["dirs"]/np.diff(s["bounds"],axis=1).ravel(),(len(z),3,10))
    ddet = -np.trace(matrices,axis1=-2,axis2=-1)
    gaussian = -np.einsum("ni,nvi->nv",z,dz)+ddet
    analytic = np.stack([gaussian,*[np.asarray(op["parameter"](w,z,q,dz,dq))+ddet
                                    for w in weights]],axis=1)
    h = s["cfg"]["step"]
    stencils = []
    for delta in (h,h/2):
        v = []
        for vdir in s["dirs"]:
            def endpoint(t):
                return density(op,weights,*state(online(t),y,t,s))
            v.append((endpoint(theta+delta*vdir)-endpoint(theta-delta*vdir))/(2*delta))
        stencils.append(np.stack(v,axis=-1))
    check(np.isfinite(analytic).all() and np.isfinite(stencils).all(),"Finite three-direction outputs")
    return analytic,np.stack(stencils)


def grid_geometry(s,anchor,narrow):
    config = read(ROOT/"configs/research/route-b/tdcii-p66-truth-grid.json")
    names = read(ROOT/"configs/research/route-b/tdcii-p6-matrix.json")["prior"]["parameter_order"]
    ranges = s["bounds"]
    coords = [anchor.copy()]
    index = {tuple(anchor):0}
    descriptors = []

    def add(p):
        k = tuple(p)
        if k not in index:
            index[k] = len(coords)
            coords.append(p)
        return index[k]

    def axis(j,n,local):
        lo,hi = ranges[j]
        h = (hi-lo)*config["local_half_prior_fraction"]
        start,end = (max(lo,anchor[j]-h),min(hi,anchor[j]+h)) if local else (lo,hi)
        return np.unique(np.r_[np.linspace(start,end,n),anchor[j]])

    for j,key in enumerate(names):
        for mode in ("local","wide"):
            n = 5 if narrow else config[f"{mode}_points"]
            x = axis(j,n,mode=="local")
            ids = []
            for u in x:
                row = anchor.copy(); row[j] = u
                ids.append(add(row))
            descriptors.append(dict(axes=[key],mode=mode,coordinates=[x],ids=ids))
    for left,right in config["pairs"]:
        i,j = names.index(left),names.index(right)
        n = 5 if narrow else config["two_dimensional_points_per_axis"]
        a,b = axis(i,n,False),axis(j,n,False)
        ids = []
        for u in a:
            line = []
            for v in b:
                row = anchor.copy(); row[[i,j]] = (u,v)
                line.append(add(row))
            ids.append(line)
        descriptors.append(dict(axes=[left,right],mode="joint",coordinates=[a,b],ids=ids))
    points = np.array(coords)
    check(np.all((points>=ranges[:,0]) & (points<=ranges[:,1])),"Grid within frozen prior")
    return points,descriptors


def grid(s,ops,weights,y,anchor,narrow=False):
    points,descriptors = grid_geometry(s,anchor,narrow)
    cov = kernel()
    z,q,det = zip(*(state(cov(p),y,p,s) for p in points),strict=True)
    raw = density(ops,weights,np.concatenate(z),np.concatenate(q),np.repeat(det,len(y)))
    raw = raw.reshape(len(points),len(y),3).transpose(1,2,0)
    delta = raw-raw[:,:,[0]]
    return points,raw,delta,descriptors


def smoke(out,s):
    start = perf_counter()
    hist = arrays(SCREEN/"physical/observations.npz")
    first = np.flatnonzero(hist["center"]==0)
    take = [next(j for j in first if hist["is_p"][j]==is_p) for is_p in (False,True)]
    y = hist["y"][take]
    anchor = hist["theta"][0]
    op,w = models(s)
    cov = kernel()
    v = s["dirs"]
    step = 2**-13
    dc = np.stack([(cov(anchor+step*a)-cov(anchor-step*a))/(2*step) for a in v])
    score,fd = scores(s,op,w,y,anchor,cov(anchor),dc,cov)
    # The original ACC–AST score serves as an independent regression oracle.
    old = arrays(SCREEN/"screen-predictions.npz")
    wanted = np.column_stack([old["reference"][take],*[old[f"primary/{j}/score"][take] for j in s["cfg"]["seeds"]]])
    check(np.max(np.abs(score[:,:,1]-wanted))<1e-5,"ACC–AST reproduces LC5.7")
    theta,raw,delta,geometry = grid(s,op,w,y,anchor,narrow=False)
    path = out/"grid-dev.npz"
    np.savez_compressed(path,theta=theta,anchor=anchor,observation=y,logpdf=raw,delta=delta,
                        scores=score,finite_difference=fd)
    probes = {}
    for i,seed in enumerate(s["cfg"]["seeds"]):
        probes[str(seed)] = H["fixed_observation_controls"](
            op,w[i],cov,y[:1],anchor,s["bounds"],v,s["model_cfg"])
    check(all(a["passed"] for a in probes.values()),"Archived smoke numerical checks")
    write(out/"grid-dev.json",start,archive_sha256=digest(path),role="previously studied LC5.7 development",
          observation_fingerprints=[J.row_hash(x) for x in y],geometry=geometry,distinct_nodes=len(theta),
          acc_ast_regression_error=float(np.max(np.abs(score[:,:,1]-wanted))),numerical=probes,
          all_one_and_two_dimensional_nodes_finite=True)



def generate_pilot(out,s):
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    start = perf_counter()
    check(read(out/"grid-dev.json")["all_one_and_two_dimensional_nodes_finite"],"Grid first")
    cfg = s["cfg"]
    ctx = runpy.run_path(str(SCRIPTS/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    check(len(ctx[7])==218547 and len(ctx[3])==395,"Frozen physical catalogue")
    pos = np.asarray(cfg["positions"])
    cache = arrays(R["ARCHIVE"].parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz")
    psds,project,freq = L["M"]["stationary_setup"](ctx)
    n = np.array([cfg["pilot_n"]]*4+[cfg["stress_n"]])
    keys = [(law,c,j) for c,num in enumerate(n) for law in ("G_control","ten_test") for j in range(num)]
    phys = {**s["phys"],"namespaces":{"G_control":cfg["dev_namespaces"]["G"],
                                     "ten_test":cfg["dev_namespaces"]["P"]}}
    quadratures,band = L["phase_library"](ctx,cache,phys,keys,pos)
    order = np.arange(D).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    transform = np.kron(np.eye(20),XYZ_BASIS)[order]*np.tile([1,1,1,-1,-1,-1],10)[:,None]
    overlap = L["M"]["LC5"]["relative_peak"](
        band,transform@complex_to_real(cache["galactic_left"],cache["galactic_pseudo"])@transform.T)
    check(overlap<1e-10,"DWD cached moments")
    online = kernel()
    max_error = 0.
    ys,cov,dc,noise_hash,fg_hash = [],[],[],[],[]
    tags = phys["phase_and_component_tags"]
    for c,theta in enumerate(s["centers"]):
        rows = [ix for ix,key in enumerate(keys) if key[1]==c]
        w,_,parts,_,C,dC = L["center_moments"](theta,cache,band,project,psds,freq,pos)
        fg = np.einsum("b,bnd->nd",w,quadratures[:,rows])
        noise = np.zeros_like(fg)
        for channel,mat in zip(("ACC","OMS","AST","SW"),parts,strict=True):
            ll,sc = J.covariance_factor(mat)
            draws = np.stack([LC3["rng"](phys["namespaces"][law],c,tags[channel],j).standard_normal(D)
                              for law,_,j in (keys[ix] for ix in rows)])
            noise += (draws@ll.T)*sc
        ys.extend(fg+noise)
        noise_hash.extend(J.row_hash(row) for row in noise)
        fg_hash.extend(J.row_hash(row) for row in fg)
        cov.append(C)
        dc.append(L["einsum_cov"](s["dirs"],dC))
        max_error = max(max_error,np.max(np.abs(J.whiten_covariance(online(theta)-C,*J.covariance_factor(C)))))
    check(max_error<1e-7,"Independent projection/online overlap")
    obs_hash = [J.row_hash(row) for row in ys]
    old = S["prior_sets"]()
    for name,values in (("noise_hash",noise_hash),("foreground_hash",fg_hash),("observation_hash",obs_hash)):
        with np.load(SCREEN/"physical/observations.npz",allow_pickle=False) as previous:
            covered = set(previous[name])
        check(len(set(values))==len(keys) and not set(values)&covered and
              not any(set(values).intersection(rec[name]) for rec in old),f"Generated values disjoint {name}")
    path = out/"pilot.npz"
    np.savez_compressed(path,theta=s["centers"],directions=s["dirs"],C=np.array(cov),C_score=np.array(dc),
                        y=np.array(ys),center=[c for _,c,_ in keys],
                        law=["G" if k=="G_control" else "P" for k,_,_ in keys],
                        replicate=[j for _,_,j in keys],noise_hash=noise_hash,
                        foreground_hash=fg_hash,observation_hash=obs_hash)
    write(out/"pilot.json",start,role="development_pilot",archive_sha256=digest(path),observations=len(keys),
          counts_per_law=n,namespace=cfg["dev_namespaces"],band_cov_relative_error=overlap,
          projection_online_whitened_error=max_error,centers=s["names"])


def ode_stencil(s,op,w,y,theta,cov):
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings,integrate_probability_flow
    from sgwb_diffusion.models.residual_score import ScoreEvaluation
    from sgwb_diffusion.models.vp import VPSchedule

    model = s["model_cfg"]
    timeline = VPSchedule(model["optimizer"]["beta_start"],model["optimizer"]["beta_end"])
    errors, strict_diffs, terminal = [],[],[]
    h = s["cfg"]["step"]/2
    for v in s["dirs"]:
        strict,refined,exact = [],[],[]
        for sign in (-1,1):
            p = theta+sign*h*v
            z,q,norm = state(cov(p),y,p,s)
            z,q = z[0],q[0]
            def f(x,time):
                a,b = op["single_field"](w,x,q,time)
                return ScoreEvaluation(np.asarray(a),float(b))
            def log(x,time):
                return float(op["single_log"](w,x,q,time))
            settings = model["numerical"]
            lo,hi = [integrate_probability_flow(z,f,timeline,log,FlowSettings(
                         rtol=settings[f"{name}_rtol"],state_atol=settings[f"{name}_atol"],
                         integral_atol=settings[f"{name}_atol"]))
                     for name in ("strict","tighter")]
            strict.append(lo.model_logpdf+norm)
            refined.append(hi.model_logpdf+norm)
            exact.append(log(z,0.)+norm)
            terminal.append(abs(hi.terminal_logpdf+.5*np.sum(hi.terminal_state**2+np.log(2*np.pi))))
        d = lambda x:(x[1]-x[0])/(2*h)
        errors.append(abs(d(refined)-d(exact)))
        strict_diffs.append(abs(d(strict)-d(refined)))
    return np.array(errors),np.array(strict_diffs),max(terminal)


def evaluate_pilot(out,s):
    start = perf_counter()
    source = out/"pilot.npz"
    check(read(out/"pilot.json")["archive_sha256"]==digest(source),"Frozen pilot bytes")
    a = arrays(source)
    op,w = models(s)
    online = kernel()
    analytic = np.empty((len(a["y"]),3,3))
    finite = np.empty((2,len(a["y"]),3,3))
    scrutiny = []
    for i,theta in enumerate(a["theta"]):
        select = a["center"]==i
        y = a["y"][select]
        analytic[select],finite[:,select] = scores(s,op,w,y,theta,a["C"][i],a["C_score"][i],online)
        for law in ("G","P"):
            candidates = np.flatnonzero(select & (a["law"]==law))
            # Use a reproducible representative and the largest whitened
            # state norm as a pilot tail stress on the numerical paths.
            z,_,_ = state(a["C"][i],a["y"][candidates],theta,s)
            for j in np.unique([candidates[0],candidates[np.argmax(np.sum(z*z,axis=1))]]):
                for k,seed in enumerate(s["cfg"]["seeds"]):
                    error, refinement, terminal = ode_stencil(s,op,w[k],a["y"][j:j+1],theta,online)
                    scrutiny.append(dict(center=i,law=law,row=int(j),seed=seed,strict_vs_exact=error,
                                          strict_vs_tighter=refinement,terminal_abs=terminal))
    path = out/"pilot-scores.npz"
    np.savez_compressed(path,center=a["center"],law=a["law"],analytic=analytic,finite=finite,
                        observation_hash=a["observation_hash"])
    step = np.max(np.abs(finite[1]-finite[0]),axis=0)
    analytic_delta = np.max(np.abs(analytic-finite[1]),axis=0)
    ode = max(np.max(np.maximum(x["strict_vs_exact"],x["strict_vs_tighter"])) for x in scrutiny)
    terminal = max(x["terminal_abs"] for x in scrutiny)
    cfg = s["cfg"]
    # Keep diagnostics for center 61 without admitting them to the 48-test family.
    included = a["center"]<4
    formal_step = np.max(np.abs(finite[1,included,1:]-finite[0,included,1:]))
    formal_ode = max(np.max(np.maximum(x["strict_vs_exact"],x["strict_vs_tighter"]))
                     for x in scrutiny if x["center"]<4)
    write(out/"pilot-scores.json",start,archive_sha256=digest(path),source_sha256=digest(source),
          model_axis=["A-correlated-dense",*s["cfg"]["seeds"]],directions=s["direction_names"],
          max_fd_step_nat_per_u=step,max_analytic_vs_half_step=analytic_delta,
          max_ode_nat_per_u=ode,max_terminal_nat=terminal,ode_audit=scrutiny,
          formal_step_buffer_estimate=float(formal_step),formal_ode_buffer_estimate=float(formal_ode),
          numerical_pass=bool(formal_step<=cfg["max_derivative_error"] and formal_ode<=cfg["max_derivative_error"]
                             and terminal<cfg["lc1_refine_terminal"]))



def benchmark(out,s):
    """Exercise a formal-size chunk on the development stream only."""

    start = perf_counter()
    cfg = s["cfg"]
    p = read(out/"pilot-scores.json")
    check(p["archive_sha256"]==digest(out/"pilot-scores.npz"),"Score pilot before resource rehearsal")
    ctx = runpy.run_path(str(SCRIPTS/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    cache = arrays(R["ARCHIVE"].parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz")
    positions = np.asarray(cfg["positions"])
    tags = s["phys"]["phase_and_component_tags"]
    phys = {**s["phys"],"namespaces":{"G_control":cfg["dev_namespaces"]["G"],
                                     "ten_test":cfg["dev_namespaces"]["P"]}}
    # Use a disjoint replicate interval in the pilot namespace, never a
    # reserved namespace. Two paths bound both kinds of source generation.
    records = []
    for law,kind in (("G","G_control"),("P","ten_test")):
        ids = list(range(10000,10000+cfg["chunk_rows"]))
        t0=perf_counter()
        b,band = L["phase_library"](ctx,cache,phys,[(kind,1,j) for j in ids],positions)
        per_draw = perf_counter()-t0
        check(np.isfinite(b).all() and np.isfinite(band).all(),"Finite development block")
        records.append(dict(law=law,n=len(ids),replicate_start=ids[0],seconds=per_draw))
    write(out/"chunk-benchmark.json",start,role="development_only_generation_benchmark",
          pilot_score_receipt_sha256=digest(out/"pilot-scores.json"),source_blocks=records,
          combined_threads=2,peak_resident_budget_gib=cfg["max_rss_gib"])


def detection_power(n,sd,alpha,effect):
    # A noncentral t is (Z + nc)/sqrt(U/df). Integrate the conditional
    # normal tails over U's quantile to avoid nonfinite scipy nct tails.
    df=n-1
    k=t.isf(alpha,df)
    nc=effect*np.sqrt(n)/sd
    def tail(u):
        threshold=k*np.sqrt(chi2.ppf(u,df)/df)
        return norm.sf(threshold-nc)+norm.cdf(-threshold-nc)
    value,error=quad(tail,0.,1.,epsabs=1e-9,limit=100)
    check(error<1e-7 and np.isfinite(value),"Noncentral-t power integration")
    return min(1.,value)


def register_probes(out,s):
    """Freeze confirmation parameter nodes with observation identifiers only."""
    start=perf_counter()
    cfg=s["cfg"]
    p=s["bounds"]
    rows={}
    coverage={}
    obs=[]
    for ci,x in enumerate(s["centers"][:4]):
        theta,geometry = grid_geometry(s,x,False)
        sentinels={0}
        # Both ends of every local cut, every full-prior cut, and all joint corners.
        for g in geometry:
            a=np.asarray(g["ids"])
            sentinels.update(a[[0,-1]].ravel() if a.ndim==1 else a[np.ix_([0,-1],[0,-1])].ravel())
        near=np.vstack([x+sign*cfg["step"]*v for v in s["dirs"] for sign in (-1,1)])
        # Historical LC1 B-linear support is descriptive for this target. Add
        # deterministic interior low/high joint probes and bridge peak scale.
        stride=np.diff(p,axis=1).ravel()
        edges=np.clip(x,p[:,0]+.01*stride,p[:,1]-.01*stride)
        tail=np.stack([np.clip(edges+sgn*.25*stride,p[:,0]+.01*stride,p[:,1]-.01*stride)
                       for sgn in (-1,1)])
        transition=np.broadcast_to(x,(3,10)).copy()
        transition[:,9]=[-2.97,-2.95,-2.93]
        check(np.all((transition>=p[:,0]) & (transition<=p[:,1])),"Peak transition in prior")
        for domain in ("G","P"):
            obs.append(dict(center=ci,law=domain,replicate=0,use=["LC1","LC4"]))
        prefix=f"center-{ci}"
        rows[f"{prefix}/grid"]=theta
        rows[f"{prefix}/lc1"]=np.unique(np.vstack((x,theta[sorted(sentinels)],near,tail,transition)),axis=0)
        shape = rows[f"{prefix}/lc1"].shape
        check(shape[1]==10 and np.isfinite(rows[f"{prefix}/lc1"]).all(),"Registered LC1 nodes")
        coverage[prefix]=dict(grid_coordinates=len(theta),lc1_nodes=len(rows[f"{prefix}/lc1"]),geometry=geometry)
    path=out/"confirmation-probes.npz"
    np.savez_compressed(path,**rows)
    write(out/"confirmation-probes.json",start,archive_sha256=digest(path),observation_keys=obs,
          layout=coverage,LC1_probe_kinds=["matched anchors","local and prior endpoints","joint corners",
          "three direction stencils","interior tail representatives","peak frequency bridge"],
          LC2=dict(normalization_G="zero-correction versus exact same-measure G, absolute oracle tolerance 1e-7 nat",
                   related_gaussian="candidate versus A-matched with A-correlated-dense oracle; predeclare E0 on identical pairs",
                   gaussian_ratio_max=.5,gaussian_absolute_max_nat=.5,
                   matched_mixture="unused domain-specific stream, 32 broad plus 12 stress x 16 replicates, all new conditions",
                   same_moment_absolute_max_nat=.1,same_moment_ratio_max=.7,
                   pair_offsets=[-.20,-.01,.01,.20],target_both_synthetic_seeds=True),
          awaiting_confirmation_executor=True)


def confirmation_plan(out,s):
    start = perf_counter()
    cfg = s["cfg"]
    path = out/"pilot-scores.npz"
    receipt = read(out/"pilot-scores.json")
    check(receipt["archive_sha256"]==digest(path),"Pilot prediction lineage")
    a = arrays(path)
    controls = []
    fb = max(.001,np.ceil(receipt["formal_step_buffer_estimate"]*1000)/1000)
    ob = max(.001,np.ceil(receipt["formal_ode_buffer_estimate"]*1000)/1000)
    allowed = cfg["halfwidth"]-fb-ob
    check(allowed>0,"Numerical uncertainty exhausts interval budget")
    alpha = cfg["alpha"]/(2*cfg["family_size"])
    for i,name in enumerate(s["names"]):
        for law in ("G","P"):
            use = (a["center"]==i)&(a["law"]==law)
            x = a["finite"][1,use,1:,:]
            n0 = len(x)
            raw_sd = x.std(axis=0,ddof=1)
            upper_sd = raw_sd*np.sqrt((n0-1)/chi2.ppf(.05,n0-1))
            sd = upper_sd.max()
            mean = x.mean(axis=0)
            item = dict(center=i,name=name,law=law,pilot_n=n0,pilot_mean=mean,sd=raw_sd,
                        planning_upper_sd=upper_sd,
                        exact_G_sample_mean=a["finite"][1,use,0,:].mean(axis=0),
                        paired_mean=(x-a["finite"][1,use,0,None,:]).mean(axis=0))
            if i<4:
                m = cfg["round_to"]
                # The noncentral-t calculation below is the actual power gate.
                asym = max((norm.isf(alpha)*sd/allowed)**2,
                           ((norm.isf(alpha)+norm.ppf(cfg["power"]))*sd/cfg["equivalence"])**2)
                n = max(cfg["minimum_n"],int(np.ceil(asym/m))*m)
                def performance(n):
                    k = t.isf(alpha,n-1)
                    return k*sd/np.sqrt(n)+fb+ob, detection_power(n,sd,alpha,cfg["equivalence"])
                width,power = performance(n)
                while width>cfg["halfwidth"] or power<cfg["power"]:
                    n += m
                    width,power = performance(n)
                item.update(projected_count=n,projected_buffered_half_width=width,projected_power=power)
            controls.append(item)
    counts = [r for r in controls if "projected_count" in r]
    total = sum(r["projected_count"] for r in counts)
    pilot = read(out/"pilot.json")
    benchmark = read(out/"chunk-benchmark.json")
    check(benchmark["pilot_score_receipt_sha256"]==digest(out/"pilot-scores.json"),"Resource pilot lineage")
    chunks=sum(int(np.ceil(r["projected_count"]/cfg["chunk_rows"])) for r in counts)
    # Conservative envelope: repeat simulator startup and the slower measured
    # source block per chunk, use full pilot score-audit time plus margin.
    envelope=1.5*chunks*(benchmark["wall_seconds"]+receipt["wall_seconds"])
    timing = dict(pilot_generation_seconds=pilot["wall_seconds"],pilot_diagnostic_seconds=receipt["wall_seconds"],
                  scratch_minimum_bytes=total*(D*8+2*3*3*8),chunk_rows=cfg["chunk_rows"],
                  projected_chunk_count=chunks, conservative_projected_wall_seconds=envelope,
                  max_rss_gib=cfg["max_rss_gib"],cpu_threads=2,stage_seconds=cfg["stage_seconds"],
                  development_chunk_within_budget=envelope<=cfg["stage_seconds"],
                  chunk_benchmark_sha256=digest(out/"chunk-benchmark.json"))
    write(out/"confirmation-plan.json",start,pilot_sha256=digest(out/"pilot.json"),
          pilot_scores_sha256=digest(out/"pilot-scores.npz"),pilot_score_receipt_sha256=digest(out/"pilot-scores.json"),geometry_sha256=digest(out/"grid-dev.json"),
          frozen_probes_sha256=digest(out/"confirmation-probes.json"),
          weights=s["weights"],lambda_value=cfg["lambda"],prospective_inference_seed=cfg["prospective_inference_seed"],
          bounds=s["bounds"],coordinate_positions=cfg["positions"],directions=s["dirs"],
          direction_names=s["direction_names"],candidate_measures=["absolute B mean score by seed"],
          diagnostic_measures=["exact Gaussian absolute score","paired B minus Gaussian","center 61 (excluded)"],
          controls=controls,formal_family_size=cfg["family_size"],formal_count_total=total,
          alpha_family=cfg["alpha"],planned_numeric_buffer=dict(step=fb,ode=ob),
          thresholds=dict(equivalence_abs_nat_per_u=cfg["equivalence"],buffered_halfwidth=cfg["halfwidth"],
                          target_power=cfg["power"],derivative_numerical_budget_each=cfg["max_derivative_error"],
                          h=cfg["step"],lc1_pair_range_nat=cfg["lc1_pair_range"],
                          lc1_refinement_and_terminal_sensitivity_nat=cfg["lc1_refine_terminal"]),
          replays_order=["LC1","LC2","LC3","LC4 grids"],
          row_failure="keep intended denominator and invalidate affected required inferential result",
          namespace=cfg["future_namespace"],historical_sealed_namespace=cfg["historical_sealed_namespace"],
          streaming=dict(chunk_rows=cfg["chunk_rows"],retain_unrounded_scores=True,
                         hashes_and_counts_per_chunk=True),resources=timing,one_shot=True,
          statistical_plan_frozen=True,full_confirmation_ready=False,
          full_confirmation_blockers=["bind frozen chunk and probe plan to a confirmation-only executor, then rehearse on development with resume and refusal checks"],
          pilot_numeric_pass=receipt["numerical_pass"])


def verify(out,s):
    start = perf_counter()
    g = read(out/"grid-dev.json")
    a = arrays(out/"grid-dev.npz")
    check(g["archive_sha256"]==digest(out/"grid-dev.npz") and len(g["geometry"])==24,"20 cuts and 4 planes")
    check(a["logpdf"].shape==a["delta"].shape==(2,3,g["distinct_nodes"]),"Grid values")
    np.testing.assert_allclose(a["delta"],a["logpdf"]-a["logpdf"][:,:,[0]],atol=0,rtol=0)
    for item in g["geometry"]:
        ids=np.asarray(item["ids"])
        check(np.any(ids==0) and np.max(ids)<len(a["theta"]),"Common anchor and indices")
    p = read(out/"pilot-scores.json")
    plan = read(out/"confirmation-plan.json")
    x = arrays(out/"pilot-scores.npz")
    raw = arrays(out/"pilot.npz")
    check(p["archive_sha256"]==digest(out/"pilot-scores.npz")==plan["pilot_scores_sha256"]
          and p["source_sha256"]==digest(out/"pilot.npz"),"Pilot custody")
    np.testing.assert_array_equal(x["observation_hash"],raw["observation_hash"])
    a1, a2 = plan["planned_numeric_buffer"].values()
    total=0
    for row in plan["controls"]:
        mask=(x["center"]==row["center"])&(x["law"]==row["law"])
        values=x["finite"][1,mask,1:,:]
        np.testing.assert_allclose(row["sd"],values.std(axis=0,ddof=1))
        np.testing.assert_allclose(row["pilot_mean"],values.mean(axis=0))
        upper=values.std(axis=0,ddof=1)*np.sqrt((len(values)-1)/chi2.ppf(.05,len(values)-1))
        np.testing.assert_allclose(row["planning_upper_sd"],upper)
        if "projected_count" not in row:
            continue
        n=row["projected_count"]
        k=t.isf(s["cfg"]["alpha"]/(2*plan["formal_family_size"]),n-1)
        smax=upper.max()
        h=k*smax/np.sqrt(n)+a1+a2
        pow_=detection_power(n,smax,s["cfg"]["alpha"]/(2*plan["formal_family_size"]),.5)
        np.testing.assert_allclose([h,pow_],[row["projected_buffered_half_width"],row["projected_power"]])
        check(h<=.25 and pow_>=.8 and n%32==0,"Frozen precision/power")
        total+=n
    probe=read(out/"confirmation-probes.json")
    check(probe["archive_sha256"]==digest(out/"confirmation-probes.npz") and
          plan["frozen_probes_sha256"]==digest(out/"confirmation-probes.json"),"Frozen confirmation probe tables")
    check(total==plan["formal_count_total"] and not plan["confirmation_opened"],"No confirmation")
    write(out/"replay.json",start,verified=True,grid_nodes=g["distinct_nodes"],observations=len(raw["y"]),
          total_planned_observations=total,formal_family=plan["formal_family_size"],
          plan_sha256=digest(out/"confirmation-plan.json"),formal_confirmation_ready=plan["full_confirmation_ready"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("grid-dev","pilot","scores","benchmark","probes","plan","verify"))
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    func={"grid-dev":smoke,"pilot":generate_pilot,"scores":evaluate_pilot,
          "benchmark":benchmark,"probes":register_probes,"plan":confirmation_plan,"verify":verify}[args.stage]
    func(args.out,setup())


if __name__=="__main__":
    main()
