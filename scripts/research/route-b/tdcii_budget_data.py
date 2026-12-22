"""Develop paired TDC II and known-mixture inputs for the frozen 02.8 study."""

import copy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree

from tdcii_domain_pairs import build_source_bank, paired_observations, prior_identity_hashes
from tdcii_explicit_covariance import CovarianceKernel
from tdcii_explicit_density import phase_blocks
from tdcii_explicit_tensor import build_caches, compare_tensors

C = Path("configs/research/route-b")
S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
CONFIG = C/"tdcii-v191-step028.json"
PARENT = R/"v191-step027"
DIM = 60


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def save(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False, indent=2)+"\n")


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def registration():
    cfg = read(CONFIG)
    commit = subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)], text=True).strip()
    registered = subprocess.check_output(["git","show",f"{commit}:{CONFIG}"])
    require(registered == CONFIG.read_bytes(), "Uncommitted 02.8 settings")
    for path, wanted in cfg["pinned_sha256"].items():
        require(sha(path) == wanted, f"Registered input changed: {path}")
    parent = read(PARENT/"verification.json")
    require(parent["disposition"]["step028_full_domain_admission"] and
            not parent["disposition"]["E1_engineering_admission"], "Expected 02.7 admission")
    require(cfg["sampling"] == parent["sampling"] and not parent["held_streams_opened"], "Existing pauses")
    streams = [v for x in cfg["streams"].values() for v in (x if isinstance(x,list) else [x])]
    streams.append(cfg["power"]["development_seed"])
    require(len(set(streams)) == len(streams), "Random stream reused")
    return cfg, commit


def whitening(y, chol, dc, basis):
    """Whiten fixed observations and propagate covariance tangents in the same chart."""
    unrotated = solve_triangular(chol, y.T, lower=True).T
    standardized = solve_triangular(chol, dc.transpose(1,0,2).reshape(DIM,-1), lower=True)
    standardized = standardized.reshape(DIM,len(dc),DIM).transpose(1,0,2)
    lowered = np.stack([solve_triangular(chol, c.T, lower=True).T for c in standardized])
    lower_factor = np.tril(lowered, -1) + .5*np.diagonal(lowered,axis1=1,axis2=2)[:, :, None]*np.eye(DIM)
    dz = -(unrotated @ lower_factor.transpose(0,2,1)).transpose(1,0,2) @ basis
    return unrotated @ basis, dz


def aunit(directions):
    lengths = np.linalg.norm(directions, axis=1)
    return directions/lengths[:, None]


def make_parameter_panel(cfg, parent):
    old = archive(PARENT/"panel.npz")
    ph = cfg["experiments"]["physical"]
    bounds = np.asarray(cfg["bounds"])
    rng = np.random.default_rng(cfg["streams"]["physical_power_centers"])
    quantile = rng.uniform(*ph["power_q_interval"], size=(ph["power_centers"],len(bounds)))
    new = bounds[:,0]+quantile*np.ptp(bounds,axis=1)
    from_previous = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    distances = from_previous["parameter_history"](parent, new)[2]
    nearest = cKDTree(old["theta"]/np.ptp(bounds,axis=1)).query(new/np.ptp(bounds,axis=1),p=np.inf)[0]
    support = archive(R/"v191-step024/pilot.npz")["theta"]
    extra = cKDTree(support/np.ptp(bounds,axis=1)).query(new/np.ptp(bounds,axis=1),p=np.inf)[0]
    require(min(nearest.min(),extra.min()) > 1e-10,"New power centers overlap earlier experiments")
    return old, new, dict(**distances, min_to_027=float(nearest.min()), min_to_024=float(extra.min()))


def library(cfg, scale, selected):
    old = runpy.run_path(str(S/"verify-tdcii-v19-step02.py"))
    old_cfg = read(old["CONFIG"])
    step1, _ = old["input_checks"](old_cfg)
    raw = archive(old["KERNEL"])
    ctx = runpy.run_path(str(S/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    batches, gram, ids, summation, band = build_source_bank(
        old, ctx, raw, cfg["observation"]["positions"], step1, old_cfg, scale)
    require(len(ids)==cfg["observation"]["source_count"] and max(summation,band)<=1e-10,"Source bank closure")
    mask=np.zeros(len(ids),dtype=bool)
    mask[selected]=True
    project = runpy.run_path(str(S/"audit-tdcii-p66-lc5.py"))["project_stationary"]
    kernel = CovarianceKernel(raw, project, scale)
    basis = runpy.run_path(str(S/"run-tdcii-p66-lc57.py"))["bases"]()
    instruments=[raw[x]/scale[:,None]/scale for x in ("acc","oms")]
    banks = ([], phase_blocks(batches), phase_blocks(batches, take=mask))
    return batches,gram,ids,kernel,basis,instruments,banks,build_caches(batches,[mask]),(summation,band)


def contractions(batches, transform, amplitudes, directions):
    """Continuous phase cumulants and total source variance in shared white axes."""
    pull = transform @ directions.T
    var, k4, k6 = np.zeros((3, len(directions)))
    for band, cols, a, b in batches:
        t = amplitudes[band]*pull[cols]
        s = ((a@t)**2+(b@t)**2)/2
        var += s.sum(axis=0)
        k4 -= 1.5*np.einsum("ij,ij->j",s,s)
        k6 += 10*np.einsum("ij,ij,ij->j",s,s,s)
    return var, k4, k6


def physical_data(root, cfg):
    start=perf_counter()
    parent=read(C/"tdcii-v191-step027.json")
    old, fresh, distances = make_parameter_panel(cfg,parent)
    d=cfg["experiments"]["physical"]
    scale=old["fixed_scale"]
    theta=np.concatenate((old["theta"],fresh))
    split=np.r_[old["split"],np.full(len(fresh),3)]
    layer=np.r_[old["layer"],np.full(len(fresh),-1)]
    require(np.array_equal(np.bincount(split),[38,24,48,64]),"Registered physical partitions")
    directions=old["directions"]
    rng=cfg["streams"]["projections"]
    core_directions=old["white_directions"]
    white_directions=np.vstack((core_directions,
                         aunit(np.random.default_rng([rng,2]).normal(size=(24,DIM)))))
    training_directions=aunit(np.random.default_rng([rng,1]).normal(size=(16,DIM)))
    all_directions=np.vstack((white_directions,training_directions))
    axes=core_directions[d["axes_indices"]].T
    start_bank=perf_counter()
    batches,gram,ids,kernel,basis,inst,banks,caches,source=library(cfg,scale,old["anchor_selection"])
    bank_seconds=perf_counter()-start_bank
    require(np.array_equal(ids,old["source_ids"]), "Frozen catalogue and order")
    prior = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    historic = prior["historical_observations"](parent,scale)
    historic.update(prior_identity_hashes(ids))
    for name, arr in (("phase",old["draw_hashes"][:,:,3]),("G_source",old["draw_hashes"][:,:,4]),
                      ("stationary",old["stationary_hash"]),("observation",old["observation_hash"]),
                      ("foreground",old["foreground_hash"])):
        historic[name].update(arr.ravel())
    keys=["ACC_standard","OMS_standard","SGWB_standard","phase","G_source","stationary","observation","foreground"]
    current={k:[] for k in keys}
    new_cfg=copy.deepcopy(parent)
    new_cfg["design"]["replicates"] = d["pairs_per_train_center"]
    new_cfg["design"]["streams"]["phase_and_noise"] = [
        cfg["streams"]["physical_training"], cfg["streams"]["physical_power_realizations"]]
    like_cfg=dict(lambda_value=d["lambda_value"],delta_cap=d["delta_cap"])
    max_moment=max_old=0.
    all_rows=[]
    log_scale=np.log(scale).sum()
    for i,point in enumerate(theta):
        cov,amp,dc,dl = kernel.evaluate(point,directions)
        chol=np.linalg.cholesky(cov)
        tw=solve_triangular(chol.T,basis,lower=False)
        tensor=compare_tensors(caches,tw,amp,all_directions)
        sv,k4,k6=contractions(batches,tw,amp,all_directions)
        c_fg=np.einsum("b,bij->ij",amp**2,gram)
        rest=tw.T@(cov-c_fg)@tw
        closure=max(np.max(np.abs(k4-tensor["k4_ref"])),
                    np.max(np.abs(np.einsum("ni,ij,nj->n",all_directions,rest,all_directions)+sv-1)))
        max_moment=max(max_moment,float(closure))
        if i<len(old["theta"]):
            err=max(np.max(np.abs(k4[:100]-old["physical_k4"][i])),
                    np.max(np.abs(k6[:100]-old["physical_k6"][i])))
            max_old=max(max_old,float(err))
        if split[i] in (0,3):
            replica=0 if split[i]==0 else 1
            probe=paired_observations(batches,gram,ids,cov,amp,dc,dl,*inst,point,directions,
                                      new_cfg,i,replica)
            y,teacher=probe["y"],probe["teacher"]
            for j,key in enumerate(keys[:5]):
                current[key].extend(probe["hashes"][:,j].tolist())
            current["stationary"].extend(prior["row_hash"](v*scale) for v in probe["components"].sum(axis=1))
            current["observation"].extend(prior["row_hash"](v*scale) for v in y)
            current["foreground"].extend(prior["row_hash"](v*scale) for v in probe["foreground"].reshape(-1,DIM))
            logs,scores,_,valid,delta=prior["prepared"]((cov,amp,dc,dl),banks,log_scale,like_cfg,y)
        else:
            y,teacher=old["obs"][i],old["teacher"][i]
            logs,scores,valid,delta=old["loglike"][i],old["score"][i],old["model_valid"][i],old["center_delta"][i]
        z,dz=whitening(y,chol,dc,basis)
        n=len(y)
        pad=2*d["pairs_per_train_center"]-n

        def padding(x, row_axis=0):
            sizes=[(0,0)]*x.ndim
            sizes[row_axis]=(0,pad)
            return np.pad(x,sizes)
        tail=old["tail_truth"][i] if split[i]==2 else np.zeros((8,3))
        tail_ref=old["tails"][i] if split[i]==2 else np.zeros((3,8,3))
        all_rows.append(dict(obs=padding(y),z=padding(z),dz=padding(dz),teacher=padding(teacher),
                             reference_log=padding(logs,1),reference_score=padding(scores,1),
                             reference_valid=valid,reference_delta=delta,
                             covariance=cov,covariance_tangent=dc,physical_K=tensor["K_ref"],
                             physical_k4=k4,physical_k6=k6,tensor_norm_sq=tensor["norm_ref_squared"],
                             E1_tensor_excess=tensor["compressed_delta_T"][0],
                             tail_truth=tail,reference_tails=tail_ref,valid=np.arange(n+pad)<n))
        if (i+1)%16==0 or i==0:
            print(f"Physical 02.8 fixtures {i+1}/{len(theta)} ({perf_counter()-start:.1f}s)",flush=True)
    require(max_moment <= 1e-10 and max_old <= 1e-10,"Source and archived whitened moments")
    require(len(set(sum([current[k] for k in keys[:3]],[]))) == sum(len(current[k]) for k in keys[:3]),
            "Duplicate standard component draw")
    duplication={}
    for key,draws in current.items():
        matches=len(set(draws)&historic.get(key,set()))
        require(len(draws)==len(set(draws)) and not matches, f"Development duplicate {key}")
        duplication[key]=dict(new_unique=len(draws),prior_comparable=len(historic.get(key,set())),overlap=matches)
    data={k:np.stack([r[k] for r in all_rows]) for k in all_rows[0]}
    path=root/"physical.npz"
    np.savez_compressed(path,**data,theta=theta,split=split,layer=layer,
                        directions=directions,white_directions=white_directions,
                        training_directions=training_directions,axes=axes,basis=basis,
                        scale=scale,tail_roles=old["tail_roles"],source_ids=ids,
                        reference_k4_027=old["k4"],reference_k6_027=old["k6"],
                        reference_tensor_excess_027=old["tensor_excess"],
                        draw_hashes=np.asarray([current[k] for k in keys[:6]]),
                        observation_hashes=np.asarray([current[k] for k in keys[6:]]))
    save(root/"physical-receipt.json",dict(panel_sha256=sha(path), bank_seconds=bank_seconds,
                    seconds=perf_counter()-start, source_count=len(ids), source_sum=source[0], band_gram=source[1],
                    max_physical_moment_error=max_moment,max_prior_moment_difference=max_old,
                    history_distances=distances,duplicate_checks=duplication))


def mixture_data(root,cfg):
    start=perf_counter()
    m=cfg["experiments"]["mixture"]
    base=archive(PARENT/"panel.npz")
    widths=np.ptp(cfg["bounds"],axis=1)
    dirs=base["directions"]
    shapes=m["counts"]
    q=np.concatenate([np.random.default_rng(seed).uniform(*m["q_interval"],size=(n,10))
                      for seed,n in zip(cfg["streams"]["mixture_centers"],shapes,strict=True)])
    split=np.repeat(np.arange(len(shapes)),shapes)
    dq=2*dirs/widths
    u=dq[1]/np.linalg.norm(dq[1])
    r=m["repeats"]
    pairs=q[:,None,None,:]+np.asarray(m["offsets"])[None,None,:,None]*dq[None,:3,None,:]
    require(np.max(np.abs(pairs))<1.,"Known mixture pair within prior")
    z=np.empty((len(q),r,DIM))
    sign=np.empty((len(q),r))
    for sp,seed in enumerate(cfg["streams"]["mixture_realizations"]):
        rng=np.random.default_rng(seed)
        z[split==sp]=rng.standard_normal(((split==sp).sum(),r,DIM))
        sign[split==sp]=2*rng.integers(0,2, size=((split==sp).sum(),r))-1
    tangent=np.tanh(2*q@u)
    mean=.72+.24*tangent
    variance=1-mean**2
    z[:,:,0]=mean[:,None]*sign+np.sqrt(variance[:,None])*z[:,:,0]
    dx=z[:,:,0]-mean[:,None]*sign
    dmean=.48*(1-tangent*tangent)[:,None]*(dq@u)
    derivative = sign*dx/variance[:,None]+mean[:,None]*(1/variance[:,None]-dx*dx/variance[:,None]**2)
    raw_teacher=derivative[:,:,None]*dmean[:,None,:]
    truth=runpy.run_path(str(S/"run-tdcii-p66-lc57.py"))
    raw_for_oracle=z@truth["bases"]().T
    exact=truth["mix_log"](raw_for_oracle,q[:,None,:],u)
    exact_pairs=truth["mix_log"](raw_for_oracle[:,:,None,None,:],pairs[:,None,:,:,:],u)-exact[:,:,None,None]
    dense=-.5*np.sum(z*z+np.log(2*np.pi),axis=-1)
    require(np.isfinite(exact_pairs),"Known mixture finite")
    old=archive(R/"p66-tdcii-lc57/synthetic/mixture.npz")
    old_q=[old[k].reshape(-1,10) for k in old if k.endswith("/q")]
    old_shrink=archive(R/"p66-tdcii-lc57-shrink/synthetic.npz")
    old_q.append(old_shrink["q"])
    old_repair=archive(R/"p66-tdcii-lc57-repair/screen/mixture.npz")
    old_q.append(2*(old_repair["test_centers"]-np.asarray(cfg["bounds"])[:,0])/widths-1)
    nearest=cKDTree(np.concatenate(old_q)).query(q,p=np.inf)[0]
    internal=cKDTree(q).query(q,p=np.inf,k=2)[0][:,1]
    require(min(nearest.min(),internal.min())>1e-10,"Independence of mixture centers")
    hash_row=lambda x: hashlib.sha256(np.ascontiguousarray(x,dtype="<f8")).hexdigest()
    q_hashes=[hash_row(row) for row in raw_for_oracle.reshape(-1,DIM)]
    before={hash_row(row) for old_k in old if old_k.endswith("/z") for row in old[old_k].reshape(-1,DIM)}
    before |= {hash_row(row) for row in old_shrink["y"]}
    before |= {hash_row(row) for row in old_repair["observation"]}
    require(len(set(q_hashes))==len(q_hashes) and not set(q_hashes)&before, "Known-mixture y duplicate")
    path=root/"mixture.npz"
    np.savez_compressed(path,q=q,split=split,z=z,sign=sign,axis=u,mean=mean,score=raw_teacher,
                        q_tangent=dq,exact=exact,exact_pair=exact_pairs,dense=dense,pair_q=pairs,
                        observation_hashes=q_hashes)
    save(root/"mixture-receipt.json",dict(panel_sha256=sha(path), development_centers=shapes,
                         repeats=r, history_minimum=float(nearest.min()),
                         internal_minimum=float(internal.min()), observation_duplicates=0,
                         historical_observations_checked=len(before),seconds=perf_counter()-start))


def generate(root,cfg,commit):
    root.mkdir(exist_ok=False,parents=True)
    # The production slot is intentionally unavailable until development handoff.
    save(root/"registration.json",dict(protocol_commit=commit,protocol_sha256=sha(CONFIG),
                  reserved_streams_opened=False,sampling=cfg["sampling"]))
    mixture_data(root,cfg)
    physical_data(root,cfg)
