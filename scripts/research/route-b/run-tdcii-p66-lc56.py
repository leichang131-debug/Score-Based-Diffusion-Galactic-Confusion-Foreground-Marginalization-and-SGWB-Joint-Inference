#!/usr/bin/env python3
"""Build fresh TDC II parameter cohorts and measure LC5.6 learning curves."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import pdist

ROOT=Path.cwd()
ROUTE=ROOT/"scripts/research/route-b"
RESULTS=ROOT/"results/research/route-b"
REGISTER=ROOT/"configs/research/route-b/tdcii-p66-lc56.json"
PROTOCOL=RESULTS/"p66-tdcii-lc56/protocol.md"
HELD=("seen_test","direction_test","ten_test","G_control")
M=runpy.run_path(str(ROUTE/"audit-tdcii-p66-lc55.py"))
J=M["JOINT"]
check,read,digest=(M[k] for k in ("check","read","digest"))
MAXSTART=perf_counter()


def receipt(out,file,cfg,**kw):
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    elapsed=perf_counter()-MAXSTART
    check(rss<=cfg["budgets"]["rss_gib"]*2**30 and elapsed<=cfg["budgets"]["max_seconds_compute"],"compute budget")
    rec=dict(config_sha256=digest(REGISTER),protocol_sha256=digest(PROTOCOL),
             runner_sha256=digest(Path(__file__)),elapsed_seconds=elapsed,peak_rss_bytes=rss,
             python=sys.version.split()[0],numpy=np.__version__,machine=platform.platform(),**kw)
    (out/file).write_text(json.dumps(rec,indent=2,allow_nan=False,default=lambda x:x.item())+"\n")


def setup():
    cfg=read(REGISTER)
    for f,sha in cfg["sha256"].items():
        check(digest(ROOT/f)==sha,f)
    p55=M["registered"]()
    check(read(RESULTS/"p66-tdcii-lc55/replay.json")["passed"],"LC5.5 prerequisite")
    prior,reg,x,history=M["LC5"]["setup"]()
    _,_,_,grid,_,_,directions=M["L54"]["setup"]()
    ns=list(cfg["namespaces"].values())
    blocked=set(history)|{prior["diagnostic"]["namespace"],prior["reserved"]["namespace"],
                          p55["physical"]["namespace"],read(M["L54"]["CONFIG"])["draws"]["namespace"]}
    check(len(set(ns))==len(ns) and not set(ns)&blocked and
          cfg["reserved_confirmation"]==prior["reserved"]["namespace"],"stream separation")
    check(cfg["pd_no_sampling"] and not cfg["locked_test_access"],"registered scope")
    return cfg,grid[0],directions,np.asarray(reg["bounds"])


def design(cfg, anchor, directions, bounds):
    width=np.diff(bounds,axis=1).ravel()
    local=cfg["registered_design"]
    rng=np.random.default_rng(cfg["seed_design"])
    centers=[]
    records=[]
    def add(theta, group, axis):
        centers.append(np.asarray(theta))
        records.append(dict(id=len(centers)-1,family=group,direction=axis))
    for group, key in (("direction_train","direction_u"),("direction_test","direction_test_u")):
        for axis,v in enumerate(directions):
            active=np.flatnonzero(v)
            for u in local[key]:
                t=anchor+u*v
                add(t,group,axis)
                offset=np.zeros(10)
                offset[active]=local["neighborhood_frac"]*width[active]*np.sign(v[active[::-1]])
                # Perpendicular within the active normalized code pair.
                offset[active[0]] *= -1.
                add(t+offset,group+"_neighbor",axis)
    n=local["mixture_10d_centers"]
    for group in ("ten_train","ten_test"):
        uniform=(np.stack([rng.permutation(n) for _ in range(10)],axis=1)+rng.random((n,10)))/n
        lo,hi=local["broad_min_prior_fraction"],local["broad_max_prior_fraction"]
        theta=bounds[:,0]+width*(lo+(hi-lo)*uniform)
        for t in theta:
            add(t,group,-1)
    theta=np.stack(centers)
    check(np.all((theta>bounds[:,0])&(theta<bounds[:,1])),"Interior center support")
    dist=float(pdist(theta/width).min())
    check(dist>=local["min_dist_normalized"],f"Unseen center separation {dist}")
    ar=lambda p: int(np.linalg.matrix_rank((p-p[0])/width,tol=1e-9))
    def indices(predicate):
        return [r["id"] for r in records if predicate(r["family"])]
    dirs=indices(lambda f:f.startswith("direction_train"))
    training=indices(lambda f:f.startswith("direction_train") or f=="ten_train")
    dt=indices(lambda f:f.startswith("direction_test"))
    tt=indices(lambda f:f=="ten_test")
    check(ar(theta[dirs])==6 and ar(theta[training])==10 and ar(theta[tt])==10,"ten-dimensional affine rank")
    for r,t in zip(records,theta,strict=True):
        r["theta"]=t.tolist()
    return theta,records,dict(directional_train=dirs,train=training,direction_test=dt,ten_test=tt),dist


def ledger(cfg,groups):
    n=cfg["registered_design"]
    plan={}
    training=groups["train"]
    # Interlace by replicate so every budget covers all registered centers.
    plan["train"]=[(c,j) for j in range(26) for c in training][:max(cfg["cohort_sizes"])]
    for k,inds,count in (
        ("dev",training,n["same_center_development_per_center"]),
        ("seen_test",training,n["same_center_test_per_center"]),
        ("direction_test",groups["direction_test"],n["new_direction_per_center"]),
        ("ten_test",groups["ten_test"],n["new_ten_per_center"]),
        ("G_control",groups["direction_test"]+groups["ten_test"],n["G_control_per_center"]),
    ):
        plan[k]=[(c,i) for c in inds for i in range(count)]
    check(all(len(set(v))==len(v) for v in plan.values()),"Physical key repetition")
    return plan


def phase_library(ctx,cache,cfg,keys,positions):
    """Calculate the selected-bin source quadratures once for all namespaces."""
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.physics.foreground import frequency_band_indices
    from sgwb_diffusion.physics.tdcii_convergence import complex_envelope,windowed_branches
    from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters

    _,_,layout,_,driver,orbit,_,rows,_,engine,pilot,_,_=ctx
    bins=layout["rfft_bin_indices"][positions]
    nfft,dt,count=layout["fft_samples"],layout["cadence_s"],layout["raw_samples_per_segment"]
    crop=(count-nfft)//2
    bands=cache["populated_band_indices"]
    labels=frequency_band_indices(rows[:,1],cache["band_edges_hz"])
    group_bin=np.rint(rows[:,1]*nfft*dt).astype(int)
    grouped=np.lexsort((labels,group_bin))
    table=np.column_stack((group_bin[grouped],labels[grouped]))
    groups=np.split(grouped,np.flatnonzero(np.any(np.diff(table,axis=0),axis=1))+1)
    rng=M["LC5"]["LC3"]["rng"]
    ns=cfg["namespaces"]
    tags=cfg["phase_and_component_tags"]
    is_g=np.asarray([k=="G_control" for k,_,_ in keys])
    phase=[rng(ns[k],c,tags["G_DWD"] if k=="G_control" else tags["phase"],i)
           for k,c,i in keys]
    harmonics=np.arange(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1)
    generators=[TDIFlyGB(orbit,xyz2_p_strings(),driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                         Nsparse=engine["envelope_samples"],drop_points=pilot["waveform_drop_points"])
                for d in range(2)]
    band_index={int(b):i for i,b in enumerate(bands)}
    dimension=len(bins)*12
    states=np.zeros((len(bands),len(keys),dimension))
    covariance=np.zeros((len(bands),dimension,dimension))
    slots=np.arange(dimension).reshape(2,len(bins),6)
    for group in groups:
        active=np.flatnonzero(np.abs(bins-group_bin[group[0]])<=engine["radius_bins"])
        if not len(active):
            continue
        indices=slots[:,active].ravel()
        b=band_index[labels[group[0]]]
        for begin in range(0,len(group),engine["batch_size"]):
            subset=rows[group[begin:begin+engine["batch_size"]]]
            params=tdifly_parameters(subset)
            branches=[windowed_branches(complex_envelope(gen(params,domain="frequency"),gen,
                       subset[:,1],harmonics),subset[:,1],bins[active][None],harmonics,nfft,dt)
                      for gen in generators]
            plus,minus=(np.stack(pair,axis=1) for pair in zip(*branches,strict=True))
            co,si=(M["LC5"]["pack"](v).reshape(len(subset),-1) for v in (plus+minus,1j*(plus-minus)))
            covariance[b][np.ix_(indices,indices)]+=(co.T@co+si.T@si)*.5
            for first in range(0,len(keys),128):
                stop=min(first+128,len(keys))
                cos=np.empty((stop-first,len(subset)))
                sin=np.empty_like(cos)
                for j,k in enumerate(range(first,stop)):
                    if is_g[k]:
                        coeff=phase[k].standard_normal((2,len(subset)))/np.sqrt(2)
                        cos[j],sin[j]=coeff
                    else:
                        phi=phase[k].uniform(0,2*np.pi,len(subset))
                        cos[j],sin[j]=np.cos(phi),np.sin(phi)
                states[b,first:stop][:,indices]+=cos@co+sin@si
    return states,covariance


def center_moments(t,cache,band,project,psds,frequency,bins):
    w,dw=M["foreground_weights"](cache,t)
    parts=psds(t)
    # Keep the independent component covariances for per-stream realizations.
    nc=np.stack([project(p,bins) for p in parts])
    d_noise=np.zeros((10,60,60))
    for axis,value in zip((0,1,6,7,8,9),M["noise_derivatives"](parts,frequency,t),strict=True):
        d_noise[axis]=project(value,bins)
    total=nc.sum(axis=0)+np.einsum("b,bij->ij",w*w,band)
    d_total=d_noise.copy()
    d_total[2:6]+=np.einsum("pb,bij->pij",2*w*dw,band)
    return w,dw,nc,d_noise,total,d_total


def exact_gaussian(y,c):
    f=J.covariance_factor(c)
    return -.5*(np.sum(J.whiten_rows(y,f)**2,axis=-1)+y.shape[-1]*np.log(2*np.pi))-np.log(
        np.diag(f[0])*f[1]).sum()+20*np.log(6)


def generate(out,cfg,anchor,dirs,bounds):
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    theta,records,groups,dist=design(cfg,anchor,dirs,bounds)
    rows=ledger(cfg,groups)
    keys=[(k,c,i) for k in rows for c,i in rows[k]]
    global_ids={key:j for j,key in enumerate(keys)}
    check(len(keys)==len(global_ids),"Unique keyed realization identity")
    bins=np.asarray(cfg["registered_design"]["retained_bin_positions"])
    pn=runpy.run_path(str(ROUTE/"run-tdcii-p6-pn.py"))
    ctx=pn["load_context"](point_index=1)
    check(len(ctx[7])==218547 and len(ctx[3])==395,"Physical simulator identity")
    cache_file=RESULTS.parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz"
    with np.load(cache_file,allow_pickle=False) as f:
        cache=dict(f)
    psds,project,freq=M["stationary_setup"](ctx)
    bands,band_cov=phase_library(ctx,cache,cfg,keys,bins)
    order=np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    sign=np.tile([1,1,1,-1,-1,-1],10)
    transform=np.kron(np.eye(20),XYZ_BASIS)[order]*sign[:,None]
    expected=transform@complex_to_real(cache["galactic_left"],cache["galactic_pseudo"])@transform.T
    err=M["LC5"]["relative_peak"](band_cov,expected)
    check(err<=cfg["gates"]["component_cov_rel"],f"Archived band moments {err}")
    *_,g_anchor,_=center_moments(anchor,cache,band_cov,project,psds,freq,bins)
    with np.load(RESULTS/"p66-tdcii-lc54/known-answer.npz",allow_pickle=False) as f:
        indices=np.arange(4740).reshape(2,395,6)[:,bins].ravel()
        old_y=f["G_observations"][:,indices]
        np.testing.assert_array_equal(f["theta"][0],anchor)
    with np.load(RESULTS/"p66-tdcii-lc54/curvature.npz",allow_pickle=False) as f:
        old=f["marginal_stable_reference"][0]
    recheck=float(np.max(np.abs(exact_gaussian(old_y,g_anchor)-old)))
    check(recheck<=cfg["gates"]["exact_G_center_abs_nat"],f"Known G reference {recheck}")
    width=np.diff(bounds,axis=1).ravel()
    axes=np.diag(width*.1)
    vectors=np.vstack((dirs,axes))
    rng=M["LC5"]["LC3"]["rng"]
    tags=cfg["phase_and_component_tags"]
    offsets=np.zeros((len(keys),60))
    nuisance=np.zeros((len(keys),60))
    observations=np.zeros_like(offsets)
    labels=np.zeros((len(keys),13))
    gaussian=np.zeros_like(labels)
    scale_labels=np.zeros_like(labels)
    finite_err=[]
    noise_checks=[]
    packed_shas={}
    center_keys={i:[] for i in range(len(theta))}
    for j,(_,center,_) in enumerate(keys):
        center_keys[center].append(j)
    cache_cov=[]
    cache_deriv=[]
    timings=[]
    for i,t in enumerate(theta):
        start=perf_counter()
        ids=np.asarray(center_keys[i])
        w,dw,noise,dn,cg,dg=center_moments(t,cache,band_cov,project,psds,freq,bins)
        cn=noise.sum(axis=0)
        g_factor=J.covariance_factor(cg)
        n_factor=J.covariance_factor(cn)
        fg=np.einsum("b,bnd->nd",w,bands[:,ids])
        dc=einsum_cov(vectors,dn)
        dg_dir=einsum_cov(vectors,dg)
        d_w=vectors[:,2:6]@dw
        dmean=np.einsum("vb,bnd->nvd",d_w,bands[:,ids])
        e=np.zeros_like(fg)
        component_seed_hashes=[]
        for component,component_cov in zip(("ACC","OMS","AST","SW"),noise,strict=True):
            factor=J.covariance_factor(component_cov)
            normals=[]
            for j in ids:
                split,center,rep=keys[j]
                token=[cfg["namespaces"][split],center,tags[component],rep]
                rr=rng(*token)
                draw=rr.standard_normal(60)
                normals.append(draw)
                component_seed_hashes.append(J.row_hash(draw))
            e+=(np.asarray(normals)@factor[0].T)*factor[1]
        check(len(set(component_seed_hashes))==len(component_seed_hashes),"Stationary stream collision")
        for split in cfg["namespaces"]:
            subset=[int(j) for j in ids if keys[j][0]==split]
            if subset:
                packed_shas[f"{split}/{i}"]=len(subset)
        y=e+fg
        observations[ids]=y
        nuisance[ids]=e
        offsets[ids]=fg
        z=J.whiten_rows(e,n_factor)
        zg=J.whiten_rows(y,g_factor)
        bc=np.stack([J.whiten_covariance(a,*n_factor) for a in dc])
        bg=np.stack([J.whiten_covariance(a,*g_factor) for a in dg_dir])
        labels[ids]=J.whitened_joint_score(z,J.whiten_rows(dmean,n_factor),bc)
        gaussian[ids]=J.whitened_joint_score(zg,np.zeros_like(dmean),bg)
        tr=np.asarray([np.trace(J.whiten_covariance(a,*n_factor)) for a in band_cov])
        fisher=.5*np.sum(bc**2,axis=(1,2))+(d_w**2)@tr
        scale_labels[ids]=np.sqrt(fisher)
        cache_cov.append(cg)
        cache_deriv.append(dg_dir)
        # A new fixed-observation label check at each center. Freeze latent
        # responses and regenerate conditional covariance at both endpoints.
        j_loc=next((k for k,j in enumerate(ids) if keys[j][0]!="G_control"),None)
        check(j_loc is not None,"Need a P row at every center")
        j=ids[j_loc]
        unit=e[j_loc]
        white=J.whiten_rows(unit[None],n_factor)[0]
        noise_checks.append(float(white@white))
        for k in range(13):
            coeff=vectors[k]
            h=1/512
            values=[]
            for direction in (-1.,1.):
                candidate=t+direction*h*coeff
                wk=M["foreground_weights"](cache,candidate)[0]
                delta=(wk-w)@bands[:,j]
                cov=project(psds(candidate).sum(axis=0),bins)
                value=J.whiten_rows((unit-delta)[None],J.covariance_factor(cov))[0]
                logdet=np.linalg.slogdet(cov)[1]
                values.append(float(-.5*(value@value+logdet)))
            finite_err.append(dict(center=i,axis=k,abs_error=abs((values[1]-values[0])/(2*h)-labels[j,k])))
        timings.append(perf_counter()-start)
        print(f"center {i+1}/{len(theta)}, {len(ids)} draws, {timings[-1]:.2f}s",flush=True)
    hashes=[J.row_hash(a) for a in observations]
    own_noise=[J.row_hash(a) for a in nuisance]
    own_fg=[J.row_hash(a) for a in offsets]
    check(all(len(set(a))==len(keys) for a in (hashes,own_noise,own_fg)),"Phase/noise/observation collision")
    check(np.isfinite(observations).all() and np.isfinite(labels).all(),"Finite inputs/labels")
    check(max(x["abs_error"] for x in finite_err)<=cfg["gates"]["label_replay_max"],"Fixed phase, fixed observation score")
    m=np.mean(noise_checks)
    gate=abs(m-60)/np.sqrt(120/len(noise_checks))
    check(gate<=cfg["gates"]["max_residual_noise_deviation"],"Conditional noise variance diagnostic")
    check(np.linalg.matrix_rank((theta[groups["train"]]-theta[groups["train"]][0])/width,tol=1e-9)>=
          cfg["gates"]["min_affine_rank_final"],"Rank gate")
    reference=out/"reference.npz"
    np.savez_compressed(reference,theta=theta,C=np.stack(cache_cov),C_derivatives=np.stack(cache_deriv),
                        vectors=vectors,bounds=bounds,band_covariance=band_cov)
    manifest={}
    for name,subset in rows.items():
        idx=np.array([global_ids[(name,c,j)] for c,j in subset])
        path=out/f"{name}.npz"
        data=dict(observation=observations[idx],center=[c for c,_ in subset],replicate=[j for _,j in subset],
                  observation_sha256=[hashes[j] for j in idx])
        # Keep supervision separate from observations for every split.
        target=out/f"{name}-labels.npz"
        np.savez_compressed(path,**data)
        np.savez_compressed(target,joint=labels[idx],gaussian=gaussian[idx],fisher_sd=scale_labels[idx],
                            observation_sha256=data["observation_sha256"],
                            role=np.asarray("training" if name=="train" else "diagnostic"))
        manifest[name]=dict(rows=len(idx),parameter_centers=len(set(data["center"])),namespace=cfg["namespaces"][name],
                            observation_sha256=digest(path),label_sha256=digest(target),
                            noise_hashes=[own_noise[j] for j in idx],foreground_hashes=[own_fg[j] for j in idx])
    receipt(out,"physical.json",cfg,passed=True,groups=groups,centers=records,
            ten_coordinate_min=theta[groups["train"]].min(axis=0).tolist(),
            ten_coordinate_max=theta[groups["train"]].max(axis=0).tolist(),
            max_derivative_error=max(x["abs_error"] for x in finite_err),label_checks=finite_err,
            independent_draws=len(keys),splits=manifest,reuse_check="zero duplicated physical streams or component/observation values",
            minimum_normalized_center_distance=dist,parameter_rank=dict(directional=6,ten_dimensional=10),
            G_anchor_density_error_nat=recheck,DWD_overlap_relative=err,conditional_noise_chi2_deviation_sigma=gate,
            reference_sha256=digest(reference),seconds_by_center=timings)


def einsum_cov(vectors,derivative):
    return np.einsum("vp,pij->vij",vectors,derivative)


def pair_references(out,cfg,anchor,dirs,bounds,physical):
    """Build exact finite-window marginal covariance at the held-out probes."""
    th,_,groups,_=design(cfg,anchor,dirs,bounds)
    setup=cfg["registered_design"]
    settings=cfg["architectural_pilot"]
    bins=np.asarray(setup["retained_bin_positions"])
    repo_cache=RESULTS.parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz"
    with np.load(repo_cache,allow_pickle=False) as f:
        policy=dict(f)
    with np.load(physical/"reference.npz",allow_pickle=False) as f:
        band=f["band_covariance"]
    pn=runpy.run_path(str(ROUTE/"run-tdcii-p6-pn.py"))
    ctx=pn["load_context"](point_index=1)
    psds,project,_=M["stationary_setup"](ctx)
    selected=sorted(set(groups["train"]+groups["direction_test"]+groups["ten_test"]))
    tables=[]
    for i in selected:
        nodes=[]
        for v in dirs:
            cases=[]
            for u in (settings["near_u"],settings["far_u"]):
                t=th[i]+u*v
                check(np.all((t>bounds[:,0])&(t<bounds[:,1])),"Pair endpoint outside physical domain")
                weight=M["foreground_weights"](policy,t)[0]
                cov=project(psds(t).sum(axis=0),bins)+np.einsum("b,bij->ij",weight**2,band)
                cases.append(cov)
            nodes.append(cases)
        tables.append(nodes)
    path=out/"pairs.npz"
    np.savez_compressed(path,centers=selected,cov=np.asarray(tables))
    receipt(out,"pairs.json",cfg,centers=len(selected),points=len(selected)*6,pairs_archive_sha256=digest(path),
            physical_hash=digest(physical/"physical.json"))


def transform_rows(y, center, reference, cfg):
    theta=reference["theta"]
    vectors=reference["vectors"]
    width=np.diff(reference["bounds"],axis=1).ravel()
    condition=2*(theta-reference["bounds"][:,0])/width-1
    z=np.empty_like(y)
    jac=np.empty(len(y))
    dz=np.empty((len(y),len(vectors),y.shape[-1]))
    det_score=np.empty((len(y),len(vectors)))
    for ix in np.unique(center):
        keep=center==ix
        c=reference["C"][ix]
        factor=J.covariance_factor(c)
        state=J.whiten_rows(y[keep],factor)
        derivative=np.stack([J.whiten_covariance(a,*factor) for a in reference["C_derivatives"][ix]])
        derivative=(derivative+derivative.swapaxes(-1,-2))*.5
        gauge=np.tril(derivative)
        diagonal=np.arange(len(c))
        gauge[:,diagonal,diagonal]*=.5
        z[keep]=state
        dz[keep]=-np.einsum("vij,nj->nvi",gauge,state)
        det_score[keep]=-.5*np.trace(derivative,axis1=-1,axis2=-2)
        jac[keep]=20*np.log(6)-np.log(factor[0].diagonal()*factor[1]).sum()
    dq=np.broadcast_to((2*vectors/width)[None],(len(y),*vectors.shape))
    return dict(z=z,dz=dz,q=condition[center],dq=dq,det=jac,ddet=det_score)


def load_split(folder, name, ref, cfg, training=False):
    check(not training or name=="train","Train process split boundary")
    checks=read(folder/"physical.json")["splits"][name]
    state=folder/f"{name}.npz"
    scores=folder/f"{name}-labels.npz"
    check(digest(state)==checks["observation_sha256"] and digest(scores)==checks["label_sha256"],
          f"Split archive {name}")
    with np.load(state,allow_pickle=False) as a,np.load(scores,allow_pickle=False) as b:
        wanted={"observation","center","replicate","observation_sha256"}
        check(set(a.files)==wanted and set(b.files)=={"joint","gaussian","fisher_sd","observation_sha256","role"},
              f"Phase-free split schema {name}")
        check(b["role"].item()==("training" if training else "diagnostic"),f"Role {name}")
        values=a["observation"]
        center=a["center"]
        check(np.array_equal(a["observation_sha256"],b["observation_sha256"]) and
              a["observation_sha256"].tolist()==[J.row_hash(row) for row in values],"Ordered label join")
        results=transform_rows(values,center,ref,cfg)
        results.update(y=values,center=center,joint=b["joint"],gaussian=b["gaussian"],fisher=b["fisher_sd"])
    check(np.max(np.abs(-np.sum(results["z"][:,None,:]*results["dz"],axis=-1)+results["ddet"]-
                        results["gaussian"]))<=1e-7,"G derivative/whitening gauge")
    return results


def model_ops(cfg):
    import jax
    import jax.numpy as jnp
    import optax

    jax.config.update("jax_enable_x64",True)
    m=cfg["architectural_pilot"]
    k=m["components"]
    d=60
    hidden=m["hidden"]

    def init(seed):
        keys=jax.random.split(jax.random.PRNGKey(seed),2)
        return dict(input=jax.random.normal(keys[0],(10,hidden))*.2, bias=jnp.zeros(hidden),
                    head=jax.random.normal(keys[1],(hidden,k*(1+2*d)))*.02,
                    intercept=jnp.zeros(k*(1+2*d)))

    def distribution(params,q):
        a=jnp.tanh(q@params["input"]+params["bias"])
        raw=(a@params["head"]+params["intercept"]).reshape(k,1+2*d)
        # Fixed smooth bounds keep all candidate components nondegenerate.
        return jax.nn.log_softmax(raw[:,0]),3*jnp.tanh(raw[:,1:d+1]/3),.6*jnp.tanh(raw[:,d+1:])

    def log_density(params,z,q,time):
        weight,mean,log_sigma=distribution(params,q)
        vari=jnp.exp(2*log_sigma)
        signal=jnp.exp(-time*(.1+9.95*time))
        covariance=signal*vari+(1-signal)
        value=-.5*jnp.sum((z[None,:]-jnp.sqrt(signal)*mean)**2/covariance+
                           jnp.log(covariance)+jnp.log(2*jnp.pi),axis=-1)
        return jax.scipy.special.logsumexp(value+weight)

    def derivatives(params,z,q,dz,dq):
        g_z,g_q=jax.grad(log_density,argnums=(1,2))(params,z,q,0.)
        return dz@g_z+dq@g_q

    b_log=jax.jit(jax.vmap(log_density,in_axes=(None,0,0,0)))
    b_params=jax.jit(jax.vmap(derivatives,in_axes=(None,0,0,0,0)))
    b_score=jax.jit(jax.vmap(jax.grad(log_density,argnums=1),in_axes=(None,0,0,0)))

    def batch_loss(params,b,t,noise):
        sig=jnp.sqrt(-jnp.expm1(-t*(.1+9.95*t)))
        zt=jnp.sqrt(1-sig**2)[:,None]*b["z"]+sig[:,None]*noise
        data=b_score(params,zt,b["q"],t)
        dsm=jnp.mean((sig[:,None]*data+noise)**2)
        nll=-jnp.mean(b_log(params,b["z"],b["q"],jnp.zeros_like(t))+b["det"])/d
        pred=b_params(params,b["z"],b["q"],b["dz"],b["dq"])+b["ddet"]
        weight=1/jnp.maximum(m["score_floor"],b["fisher"])**2
        label=J.supervision_loss(pred,b["joint"],weight)/b["joint"].shape[1]
        return m["lambda_dsm"]*dsm+m["lambda_nll"]*nll+m["lambda_joint"]*label

    optimizer=optax.adamw(m["learning_rate"],weight_decay=1e-4)
    bs=m["batch"]
    ema_rate=m["ema"]

    @jax.jit
    def steps(params,ema,opt_state,key,dataset,rows):
        def next_step(carry,_):
            p,aver,state,key=carry
            key,k_draw,k_time,k_noise=jax.random.split(key,4)
            index=rows[jax.random.randint(k_draw,(bs,),0,rows.size)]
            batch={k:v[index] for k,v in dataset.items()}
            t=jax.random.uniform(k_time,(bs,),minval=.001,maxval=.999,dtype=jnp.float64)
            noise=jax.random.normal(k_noise,(bs,d),dtype=jnp.float64)
            loss,grad=jax.value_and_grad(batch_loss)(p,batch,t,noise)
            u,state=optimizer.update(grad,state,p)
            p=optax.apply_updates(p,u)
            aver=jax.tree_util.tree_map(lambda a,b:ema_rate*a+(1-ema_rate)*b,aver,p)
            return (p,aver,state,key),loss
        return jax.lax.scan(next_step,(params,ema,opt_state,key),None,length=100)

    return dict(jax=jax,jnp=jnp,init=init,steps=steps,optimizer=optimizer,log=b_log,
                parameter=b_params,score=b_score)


def ordinary_recipe(cfg,source):
    receipt0=read(source/"physical.json")
    groups=receipt0["groups"]
    with np.load(source/"train.npz",allow_pickle=False) as f:
        all_center=f["center"]
    prefix=np.flatnonzero(np.isin(all_center,groups["directional_train"]))
    recipes=[("expanded",n,np.arange(n)) for n in cfg["cohort_sizes"]]
    recipes += [("directional",n,prefix[:n]) for n in cfg["architectural_pilot"]["axis_extra_train_rungs"]]
    return recipes


def train(out,cfg,physical,selection):
    # No evaluation split is loaded by this process.
    with np.load(physical/"reference.npz",allow_pickle=False) as f:
        ref=dict(f)
    train=load_split(physical,"train",ref,cfg,training=True)
    ops=model_ops(cfg)
    jax,jnp=ops["jax"],ops["jnp"]
    data={k:jnp.asarray(train[k]) for k in ("z","dz","q","dq","det","ddet","joint","fisher")}
    jobs=[]
    for track,n,ids in ordinary_recipe(cfg,physical):
        for seed in cfg["architectural_pilot"]["seed_model"]:
            if selection and f"{track}-{n}-{seed}"!=selection:
                continue
            params=ops["init"](seed)
            ema=params
            rng=jax.random.PRNGKey(seed+17)
            state=ops["optimizer"].init(params)
            rows=jnp.asarray(ids)
            start=perf_counter()
            history=[]
            for i in range(cfg["architectural_pilot"]["updates"]//100):
                (params,ema,state,rng),last=ops["steps"](params,ema,state,rng,data,rows)
                history.append(float(np.mean(np.asarray(last))))
            check(np.isfinite(history).all(),"Finite optimization")
            path=out/f"{track}-{n}-{seed}.npz"
            np.savez_compressed(path,**{f"ema_{k}":np.asarray(v) for k,v in ema.items()},
                **{f"raw_{k}":np.asarray(v) for k,v in params.items()},loss=history,train_rows=ids,seed=seed,
                updates=cfg["architectural_pilot"]["updates"],scope=np.asarray(track),size=n)
            jobs.append(dict(scope=track,rows=n,seed=seed,parameter_centers=len(set(train["center"][ids].tolist())),
                 updates=cfg["architectural_pilot"]["updates"],seconds=perf_counter()-start,params_sha256=digest(path),
                 file=path.name,first_loss=history[0],last_loss=history[-1]))
            print(track,n,seed,f"{jobs[-1]['seconds']:.1f}s",history[0],history[-1],flush=True)
    check(jobs,"No registered train jobs")
    receipt(out,"training.json",cfg,train_rows_sha256=digest(physical/"train.npz"),
            training_labels_sha256=digest(physical/"train-labels.npz"),test_data_access=False,
            jax=jax.__version__,jobs=jobs)


def load_ema(path):
    with np.load(path,allow_pickle=False) as data:
        return {k.removeprefix("ema_"):data[k] for k in data.files if k.startswith("ema_")}


def scaffold(name, dataset, reference, pairs, cfg):
    y=dataset["y"]
    c=dataset["center"]
    th=reference["theta"][c]
    lo,hi=reference["bounds"].T
    dirs=reference["vectors"][:3]
    points=th[:,None,None,:]+dirs[None,:,None,:]*np.asarray(
        [cfg["architectural_pilot"]["near_u"],cfg["architectural_pilot"]["far_u"]])[None,None,:,None]
    around=2*(points-lo)/(hi-lo)-1
    q=np.broadcast_to(dataset["q"][:,None,None,:],around.shape)
    centers=dataset["det"]-.5*np.sum(dataset["z"]**2+np.log(2*np.pi),axis=-1)
    end=np.empty((len(y),3,2,60))
    norm=np.empty((len(y),3,2))
    loc={i:j for j,i in enumerate(pairs["centers"].tolist())}
    for n in np.unique(c):
        ii=c==n
        for j in range(3):
            for k in range(2):
                factor=J.covariance_factor(pairs["cov"][loc[n],j,k])
                end[ii,j,k]=J.whiten_rows(y[ii],factor)
                norm[ii,j,k]=20*np.log(6)-np.log(factor[0].diagonal()*factor[1]).sum()
    g_pair_end=norm-.5*np.sum(end**2+np.log(2*np.pi),axis=-1)
    drift=g_pair_end-centers[:,None,None]
    return dict(pair_z=end,pair_q=around,pair_det=norm,g_ratio=drift)


def evaluate_split(ops,params,data,pair,cfg,noise):
    d=60
    size=len(data["z"])
    z=data["z"]
    q=data["q"]
    pred=np.asarray(ops["parameter"](params,z,q,data["dz"],data["dq"]))+data["ddet"]
    estimated=np.asarray(ops["log"](params,z,q,np.zeros(size)))+data["det"]
    alpha=np.exp(-.5*cfg["architectural_pilot"]["low_t_eval"]*(.1+9.95*cfg["architectural_pilot"]["low_t_eval"]))
    sigma=np.sqrt(1-alpha**2)
    noised=z*alpha+noise*sigma
    t=np.full(size,cfg["architectural_pilot"]["low_t_eval"])
    denoise=np.asarray(ops["score"](params,noised,q,t))
    control_nll=-data["det"]+.5*np.sum(z*z+np.log(2*np.pi),axis=1)
    shape=pair["pair_det"].shape
    nfe=pair["pair_z"].size//60
    endpoint=np.asarray(ops["log"](params,pair["pair_z"].reshape(nfe,60),pair["pair_q"].reshape(nfe,10),
                                  np.zeros(nfe))).reshape(shape)+pair["pair_det"]
    pair_delta=endpoint-estimated[:,None,None]
    return dict(pred=pred, nll=-estimated/d, nll_G=control_nll/d,
                dsm=np.mean((noise+sigma*denoise)**2,axis=1),
                dsm_G=np.mean((noise-sigma*noised)**2,axis=1),
                ratios=pair_delta,g_ratio=pair["g_ratio"])


def reduce_metrics(a,data,split,cfg,seed):
    is_g=split=="G_control"
    known=data["gaussian"] if is_g else data["joint"]
    score_delta=(a["pred"]-known)**2-(data["gaussian"]-known)**2
    cluster=np.unique(data["center"])
    cluster_delta=np.stack([score_delta[data["center"]==i,:3].mean(axis=0) for i in cluster])
    rng=np.random.default_rng(261266579+int(seed))
    sampled=rng.integers(0,len(cluster),(cfg["architectural_pilot"]["bootstrap"],len(cluster)))
    ci=np.quantile(cluster_delta[sampled].mean(axis=1),[.025,.975],axis=0)
    return dict(split=split,rows=len(known),centers=len(cluster),
         nll_pc=float(np.mean(a["nll"])),nll_G_pc=float(np.mean(a["nll_G"])),
         dsm=float(np.mean(a["dsm"])),dsm_G=float(np.mean(a["dsm_G"])),
         direction_rmse=np.sqrt(np.mean((a["pred"][:,:3]-known[:,:3])**2,axis=0)).tolist(),
         ten_scaled_axis_rmse=np.sqrt(np.mean((a["pred"][:,3:]-known[:,3:])**2,axis=0)).tolist(),
         direction_G_baseline=np.sqrt(np.mean((data["gaussian"][:,:3]-known[:,:3])**2,axis=0)).tolist(),
         mean_direction=(a["pred"][:,:3]).mean(axis=0).tolist(),
         direction_risk_delta=score_delta[:,:3].mean(axis=0).tolist(),center_bootstrap_interval=ci.tolist(),
         paired_delta_vs_G_rmse=np.sqrt(np.mean((a["ratios"]-a["g_ratio"])**2,axis=0)).tolist(),
         paired_near_far_max=np.max(np.abs(a["ratios"]-a["g_ratio"]),axis=(0,1)).tolist())


def evaluate(out,cfg,physical,training,pairdir):
    tr=read(training/"training.json")
    with np.load(physical/"reference.npz",allow_pickle=False) as data:
        ref=dict(data)
    with np.load(pairdir/"pairs.npz",allow_pickle=False) as data:
        pairs=dict(data)
    check(digest(pairdir/"pairs.npz")==read(pairdir/"pairs.json")["pairs_archive_sha256"],"pair reference")
    checks=read(physical/"physical.json")
    split_data={k:load_split(physical,k,ref,cfg) for k in ("dev",*HELD)}
    seen=set(checks["groups"]["train"])
    check(not seen&set(split_data["direction_test"]["center"]) and not seen&set(split_data["ten_test"]["center"]),
          "Held-out centers leaked")
    designs={k:scaffold(k,a,ref,pairs,cfg) for k,a in split_data.items()}
    noise={k:np.random.default_rng(2612660590+i).standard_normal(a["z"].shape)
           for i,(k,a) in enumerate(split_data.items())}
    ops=model_ops(cfg)
    payload={}
    metrics=[]
    for job in tr["jobs"]:
        w=training/job["file"]
        check(digest(w)==job["params_sha256"],"Fixed model archive")
        params=load_ema(w)
        model=w.stem
        row=dict(job,splits={})
        for split,data in split_data.items():
            a=evaluate_split(ops,params,data,designs[split],cfg,noise[split])
            check(all(np.isfinite(x).all() for x in a.values()),"Finite out-of-sample predictions")
            row["splits"][split]=reduce_metrics(a,data,split,cfg,job["seed"])
            payload.update({f"{model}/{split}/{k}":v for k,v in a.items()})
        metrics.append(row)
    path=out/"predictions.npz"
    np.savez_compressed(path,**payload)
    receipt(out,"evaluation.json",cfg,passed=True,rows=metrics,prediction_sha256=digest(path),
            pair_reference_sha256=digest(pairdir/"pairs.json"),training_sha256=digest(training/"training.json"),
            test_used_for_selection=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("generate","pairs","train","evaluate"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--physical",type=Path)
    p.add_argument("--training",type=Path)
    p.add_argument("--pairs",type=Path)
    p.add_argument("--model")
    a=p.parse_args()
    cfg,anchor,dirs,bounds=setup()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.stage=="generate":
        generate(a.out,cfg,anchor,dirs,bounds)
    elif a.stage=="pairs":
        pair_references(a.out,cfg,anchor,dirs,bounds,a.physical)
    elif a.stage=="train":
        train(a.out,cfg,a.physical,a.model)
    else:
        evaluate(a.out,cfg,a.physical,a.training,a.pairs)


if __name__=="__main__":
    main()
