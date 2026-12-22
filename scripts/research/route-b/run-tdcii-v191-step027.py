#!/usr/bin/env python3
"""Run the registered parameter coverage and fixed-observation checks for item 02.7."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import roots_hermitenorm

from tdcii_axis_diagnostics import explicit_tails, gaussian_mixture_tails
from tdcii_axis_tail import physical_tails
from tdcii_domain_design import layer_coverage, make_centers, stencil
from tdcii_domain_pairs import build_source_bank, paired_observations, prior_identity_hashes
from tdcii_explicit_covariance import CovarianceKernel
from tdcii_explicit_density import ExplicitDensity, phase_blocks
from tdcii_explicit_tensor import build_caches, compare_tensors

C = Path("configs/research/route-b")
R = Path("results/research/route-b")
S = Path("scripts/research/route-b")
CONFIG = C / "tdcii-v191-step027.json"
MODEL_NAMES = ("D", "E", "E1")
STENCIL_IDS = {"unavailable":-1, "central":0, "forward":1, "backward":2}
DIM = 60


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_hash(row):
    return hashlib.sha256(np.ascontiguousarray(row, dtype="<f8")).hexdigest()


def check(ok, message):
    if not np.all(ok):
        raise ValueError(message)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def registration():
    cfg = read(CONFIG)
    revision = subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    check(CONFIG.read_bytes() == subprocess.check_output(["git","show",f"{revision}:{CONFIG}"]),
          "Uncommitted protocol")
    for path, checksum in cfg["pinned_sha256"].items():
        check(digest(Path(path)) == checksum, f"Changed input {path}")
    check(read(R/"v191-step026/verification.json")["disposition"]["step027_development"],
          "02.6 handoff")
    check(cfg["sampling"] == {"LC5.9_formal_paused":True,"P6.6.6_original_paused":True},
          "Sampling remains paused")
    d = cfg["design"]
    namespaces = [*d["streams"]["centers"],*d["streams"]["phase_and_noise"],*d["reserved"]]
    check(len(namespaces) == len(set(namespaces)), "Repeated or reserved seed")
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        check(os.environ.get(var) == str(cfg["evaluation"]["threads"]), f"Incorrect {var}")
    return cfg, revision


def parameter_history(cfg, theta):
    design = cfg["design"]
    bounds = np.array(design["bounds"])
    width = np.ptp(bounds,axis=1)
    old = []
    for name in design["historical_theta_archives"]:
        with np.load(name,allow_pickle=False) as f:
            old.append(f["theta"].reshape(-1,10))
    additional = [
        ("v19-step02/cumulants.npz", ("dev_centers","evaluation_centers")),
        ("v191-step024/pilot.npz", ("theta",)),
        ("v191-step025/panel.npz", ("centers",)),
        ("v191-step026/panel.npz", ("centers","train_curves")),
        *[(str(Path(p).relative_to(R)),("draws",)) for p in design["historical_checkpoints"]]
    ]
    for name, fields in additional:
        with np.load(R/name,allow_pickle=False) as f:
            old.extend(f[field].reshape(-1,10) for field in fields)
    with np.load(R/"p66-tdcii-lc58-lc4/lc4/lc4-grids.npz",allow_pickle=False) as f:
        old.extend(f[name].reshape(-1,10) for name in f.files if name.endswith("/theta"))
    old = np.unique(np.concatenate(old),axis=0)
    history_dist = cKDTree(old/width).query(theta/width,p=np.inf)[0]
    internal_dist = cKDTree(theta/width).query(theta/width,k=2,p=np.inf)[0][:,1]
    with np.load(R/"p66-tdcii-lc57/physical/cohort/train.npz",allow_pickle=False) as f:
        train_ids = np.unique(f["center"])
    with np.load(R/"p66-tdcii-lc57/physical/cohort/reference.npz",allow_pickle=False) as f:
        train = f["theta"][train_ids]
    check(len(train) == 40,"Historical training centers")
    nearest = cKDTree(train/width).query(theta/width,p=2)[0]
    excursion = (theta<train.min(axis=0)) | (theta>train.max(axis=0))
    check(np.min(history_dist)>1e-10 and np.min(internal_dist)>1e-10, "Parameter duplicate")
    return nearest, excursion, dict(historical_unique_parameters=len(old),
                                    min_to_history=float(history_dist.min()),
                                    min_between_new=float(internal_dist.min()),
                                    training_centers=len(train))


def cross_membership(theta, layer, cfg):
    """Overlapping physical predicates. Keep the declared layer for weighting."""
    selected=[]
    d=cfg["design"]
    eps=1e-12
    bounds=np.array(d["bounds"])
    for j,spec in enumerate(d["layers"]):
        q=(theta-bounds[:,0])/np.ptp(bounds,axis=1)
        hit=np.ones(len(theta),dtype=bool)
        for key,interval in spec.get("q_ranges",{}).items():
            i=int(key)
            hit&=(q[:,i]>=interval[0]-eps)&(q[:,i]<=interval[1]+eps)
        for key,interval in spec.get("code_ranges",{}).items():
            i=int(key)
            hit&=(theta[:,i]>=interval[0]-eps)&(theta[:,i]<=interval[1]+eps)
        if spec["name"]=="interior":
            hit=np.all((q>=.15-eps)&(q<=.85+eps),axis=1)
        if "galactic_side" in spec:
            origin=np.array(d["galactic_anchor"])[4:6]
            direction=np.array(d["galactic_direction"])*spec["galactic_side"]
            amount=(theta[:,4:6]-origin)/direction
            hit&=np.abs(amount[:,0]-amount[:,1])<eps
            hit&=(amount[:,0]>=d["galactic_step"][0]-eps)&(amount[:,0]<=d["galactic_step"][1]+eps)
        if spec["name"]=="prior_faces":
            hit=np.any((theta==bounds[:,0])|(theta==bounds[:,1]),axis=1)
        check(hit[layer==j], f"Measured point missed original layer {spec['name']}")
        selected.append(hit)
    return np.stack(selected,axis=1)


def historical_observations(cfg, scale):
    """Take hash families in their native coordinates or hash known raw packet rows."""
    digest_sets={name:set() for name in ("stationary","phase","G_source","observation","foreground")}
    for candidate in [*cfg["design"]["historical_theta_archives"],
                      str(R/"p66-tdcii-lc57/physical/cohort/train.npz")]:
        with np.load(candidate,allow_pickle=False) as f:
            for name,key in [("stationary","noise_hash"),("foreground","foreground_hash"),
                             ("observation","observation_hash"),("observation","observation_sha256")]:
                if key in f:
                    digest_sets[name].update(str(x) for x in f[key].ravel())
            for k in {"y","observation"}.intersection(f.files):
                arr=f[k]
                if arr.ndim>=2 and arr.shape[-1]==DIM:
                    digest_sets["observation"].update(row_hash(x) for x in arr.reshape(-1,DIM))
    for item in ("p66-tdcii-lc56","p66-tdcii-lc57/physical/cohort"):
        old=read(R/item/"physical.json")
        for split in old["splits"].values():
            digest_sets["stationary"].update(split.get("noise_hashes",[]))
            digest_sets["foreground"].update(split.get("foreground_hashes",[]))
    with np.load(R/"v19-step01/observations.npz",allow_pickle=False) as f:
        digest_sets["observation"].update(row_hash(x) for x in f["canonical_projection"].reshape(-1,DIM))
    with np.load(R/"v191-step025/panel.npz",allow_pickle=False) as f:
        check(np.array_equal(f["fixed_scale"],scale),"Fixed scale")
        digest_sets["observation"].update(row_hash(x*scale) for x in f["scaled_y"].reshape(-1,DIM))
    return digest_sets


def check_duplicates(panel, reference):
    z=panel["draw_hashes"]
    new={"ACC_standard":list(z[:,:,0].ravel()),"OMS_standard":list(z[:,:,1].ravel()),
         "SGWB_standard":list(z[:,:,2].ravel()),"phase":list(z[:,:,3].ravel()),
         "G_source":list(z[:,:,4].ravel()),"stationary":list(panel["stationary_hash"].ravel()),
         "observation":list(panel["observation_hash"].ravel()),"foreground":list(panel["foreground_hash"].ravel())}
    all_standard=new["ACC_standard"]+new["OMS_standard"]+new["SGWB_standard"]
    check(len(set(all_standard))==len(all_standard),"Repeated Gaussian component RNG draw")
    checks={}
    for k,hashes in new.items():
        overlap=set(hashes) & reference.get(k,set())
        check(len(set(hashes))==len(hashes) and not overlap,f"Fixture overlap: {k}")
        checks[k]=dict(new_unique=len(set(hashes)),prior_comparable=len(reference.get(k,set())),
                       overlap=len(overlap))
    return checks


def dimensionless_tensor(caches, g, dirs, batches, gram, mask, old26):
    transform,amp,cov=g
    t=compare_tensors(caches,transform,amp,dirs)
    v,k4,k6,phase,_,_,w,p,kept,K1=old26["physical_and_explicit"](
        batches,mask,g,dirs,old26["tail_roles"])
    H,H1=w.sum(),w[kept].sum()
    pg=p**2
    k4E=-w @ pg**2
    k4E1=-w[kept] @ pg[kept]**2
    k6E=8*np.sqrt(H)*(w @ pg**3)
    k6E1=8*np.sqrt(H1)*(w[kept] @ pg[kept]**3)
    exact_t=np.sqrt(t["full_error_squared"])
    e4=max(np.max(np.abs(k4E-k4)),np.max(np.abs(t["K_E"]-t["K_ref"])),
           np.max(np.abs(t["k4_E"]-k4)),np.max(np.abs(phase[0]-k4[old26["tail_roles"]])))
    remainder=transform.T@(cov-np.einsum("b,bij->ij",amp**2,gram))@transform
    projected_variance=np.einsum("ni,ij,nj->n",dirs,remainder,dirs)+v
    h_error=max(abs(H-t["H_E"]), abs(H1-t["H_compressed"][0]))
    k6_check=np.max(np.abs(phase[1]-k6[old26["tail_roles"]]))
    var_error=max(np.max(np.abs(transform.T@cov@transform-np.eye(DIM))),
                  np.max(np.abs(projected_variance-1)))
    outputs=dict(
        center_H=np.array([0,H,H1]),physical_k4=k4,physical_k6=k6,
        k4=np.stack((np.zeros_like(k4),k4E,k4E1)),k6=np.stack((np.zeros_like(k6),k6E,k6E1)),
        relative_tensor_error=np.sqrt([1.,0.,t["omitted_norm_squared"][0]/t["norm_E_squared"]]),
        tensor_excess=np.array([0.,-t["norm_E_squared"],t["compressed_delta_T"][0]]),
        numerical=np.array([exact_t,e4,h_error,var_error,k6_check]),
    )
    return outputs,w,p,kept


def tail_extension(g,batches,dirs,tail_roles,lam,gate,w,p,kept,valid):
    tw,amp,_=g
    a,b=[],[]
    pull=tw @ dirs[tail_roles].T
    for band,col,co,si in batches:
        block=amp[band]*pull[col]
        a.append(co@block)
        b.append(si@block)
    A,B=(np.concatenate(rows) for rows in (a,b))
    P=physical_tails(np.sqrt(A*A+B*B))
    root=gate["tail_mixture_root_abs"]
    normal=gaussian_mixture_tails(np.zeros(1),np.ones(1),np.ones(1),root)
    variants=[np.tile(normal,(len(tail_roles),1))]
    for masses, projections, j in ((w,p,1),(w[kept],p[kept],2)):
        if valid[j]:
            variants.append(explicit_tails(masses,projections[:,tail_roles],masses.sum(),lam,root))
        else:
            variants.append(np.zeros_like(P["values"]))
    return dict(tail_truth=P["values"],tails=np.stack(variants),
                tail_refinement=P["refinement_abs"],
                tail_cdf_bound=np.stack((P["truncation_bound"],P["taylor_cdf_bound"]),axis=-1))


def prepared(ev, banks, scale_log, d, y, nodes=None):
    c,amp,dc,dlog=ev
    like=np.zeros((3,len(y)))
    score=np.zeros((3,len(y),0 if dc is None else len(dc)))
    moments=np.zeros((3,4))
    valid=np.ones(3,dtype=bool)
    delta=np.zeros(3)
    for j,bank in enumerate(banks):
        try:
            model=ExplicitDensity(c,dc,bank,amp,dlog,scale_log,d["lambda_value"],d["delta_cap"])
        except ValueError as exc:
            if j==0 or not str(exc).startswith("Fourth-order amplitude exceeds cap:"):
                raise
            valid[j]=False
            # Compute and archive the unrounded amplitude even when the density is unsupported.
            q=np.linalg.solve(c,np.eye(len(c)))
            mass=0.
            for b in bank:
                r=b.vectors
                p0=np.einsum("ij,ij->i",r@q[np.ix_(b.columns,b.columns)],r)
                mass+=np.sum((amp[b.band]**2*p0)**2)/4
            delta[j]=(mass/(2*d["lambda_value"]))**.25
        else:
            density,scores=model.evaluate(y)
            like[j]=density
            if scores is not None:
                score[j]=scores
            delta[j]=model.delta
            if nodes is not None:
                moments[j]=model.moment_errors(*nodes)
    return like,score,moments,valid,delta


def check_stencils(theta,y,directions,kernel,banks,scale_log,cfg,center_values):
    d=cfg["design"]
    steps=cfg["evaluation"]["thresholds"]["steps"]
    q=len(directions)
    values=np.zeros((3,q,2,3,len(y)))
    deltas=np.zeros((3,q,2,3))
    offsets=np.zeros((q,2,3))
    coeff=np.zeros_like(offsets)
    node_valid=np.zeros((3,q,2,3),dtype=bool)
    form=np.zeros((q,2),dtype=int)
    node_count=np.zeros_like(form)
    for k,v in enumerate(directions):
        for j,h in enumerate(steps):
            times,coef,kind=stencil(theta,v,h,d["bounds"])
            form[k,j]=STENCIL_IDS[kind]
            node_count[k,j]=len(times)
            offsets[k,j,:len(times)]=times
            coeff[k,j,:len(times)]=coef
            for i,offset in enumerate(times):
                if offset==0:
                    pred=center_values
                else:
                    pred=prepared(kernel.evaluate(theta+offset*h*v),banks,scale_log,d,y)
                values[:,k,j,i]=pred[0]
                node_valid[:,k,j,i]=pred[3]
                deltas[:,k,j,i]=pred[4]
    required=np.arange(3)<node_count[:,:,None]
    available=np.all(node_valid | ~required,axis=-1)&(form>=0)&center_values[3][:,None,None]
    # Subtract the reference center before taking the stencil to minimize cancellation.
    fd=np.einsum("mktno,ktn->mtok",values-center_values[0][:,None,None,None,:],coeff)
    fd=np.where(available.transpose(0,2,1)[:,:,None,:],fd,0.)
    return dict(fd_loglike=values,fd_delta=deltas,fd_node_valid=node_valid,fd_valid=available,
                fd_stencil=form,fd_offsets=offsets,fd_coefficients=coeff,fd_node_count=node_count,fd_score=fd)


def assemble_center(i,theta,split,cfg,kernel,batches,gram,ids,mask,banks,caches,axes,dirs,
                    basis,scale,nodes,kernel_acc,kernel_oms,old26):
    d=cfg["design"]; gate=cfg["evaluation"]["thresholds"]
    ev=kernel.evaluate(theta,dirs)
    c,amp,dc,dl=ev
    transform=np.linalg.solve(np.linalg.cholesky(c).T,basis)
    g=(transform,amp,c)
    probes=paired_observations(batches,gram,ids,c,amp,dc,dl,kernel_acc,kernel_oms,theta,dirs,cfg,i,split)
    obs=probes["y"]
    density=prepared(ev,banks,np.log(scale).sum(),d,obs,nodes)
    arrays,w,p,take=dimensionless_tensor(caches,g,axes,batches,gram,mask,old26)
    delta=density[4]
    check(np.max(np.abs((arrays["center_H"]/(2*d["lambda_value"]))**.25-delta))<1e-12,
          "Amplitude closure")
    tail_roles=old26["tail_roles"]
    if split==2:
        arrays.update(tail_extension(g,batches,axes,tail_roles,d["lambda_value"],gate,w,p,take,density[3]))
    else:
        arrays.update(tail_truth=np.zeros((len(tail_roles),3)),tails=np.zeros((3,len(tail_roles),3)),
                      tail_refinement=np.zeros((len(tail_roles),3)),tail_cdf_bound=np.zeros((len(tail_roles),2)))
    arrays.update(check_stencils(theta,obs,dirs,kernel,banks,np.log(scale).sum(),cfg,density))
    arrays.update(obs=obs,teacher=probes["teacher"],draw_hashes=probes["hashes"],
                  noise_base=probes["noise_base"],components=probes["components"],
                  foreground=probes["foreground"],
                  stationary_hash=np.array([row_hash(x*scale) for x in probes["components"].sum(axis=1)]),
                  observation_hash=np.array([row_hash(x*scale) for x in obs]),
                  foreground_hash=np.array([row_hash(x*scale) for x in probes["foreground"].reshape(-1,DIM)]),
                  loglike=density[0],score=density[1],moments=density[2],model_valid=density[3],
                  center_delta=delta,pair_covariance_closure=probes["covariance_closure"],
                  residual_min_eigenvalue=probes["min_nonforeground_eigenvalue"])
    return arrays


def evaluate(out):
    start = perf_counter()
    cfg, commit = registration()
    d = cfg["design"]
    limits = cfg["evaluation"]["thresholds"]
    theta, layer, split = make_centers(cfg)
    certificate = layer_coverage(theta, layer, split, cfg)
    check(all(row["coverage_pass"] for row in certificate), "Registered layer coverage")
    nearest, outside, unique = parameter_history(cfg, theta)
    membership = cross_membership(theta, layer, cfg)
    low_acc = theta[:, 0] <= 3.
    shallow_ast = (theta[:, 6] >= -10.25) & (theta[:, 7] <= -.4)
    jointly_stressed = np.column_stack((low_acc, shallow_ast, low_acc & shallow_ast))
    registered = read(R/"p66-tdcii-lc58-prep/confirmation-plan.json")["directions"]
    directions = np.vstack((registered, np.diag(np.ptp(d["bounds"], axis=1))))
    with np.load(R/"v191-step025/panel.npz", allow_pickle=False) as f:
        scale = f["fixed_scale"]
        chosen = f["anchor_order"][:1264]
    with np.load(R/"v191-step026/panel.npz", allow_pickle=False) as f:
        axes = f["directions"]
    history = historical_observations(cfg, scale)
    print("Registered input, parameter separation and all layer windows checked", flush=True)

    source_start = perf_counter()
    orig = runpy.run_path(str(S/"verify-tdcii-v19-step02.py"))
    orig_cfg = read(orig["CONFIG"])
    step1, _ = orig["input_checks"](orig_cfg)
    with np.load(orig["KERNEL"], allow_pickle=False) as f:
        raw_kernel = dict(f)
    context = runpy.run_path(str(S/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    batches, gram, ids, source_err, gram_err = build_source_bank(
        orig, context, raw_kernel, cfg["observation"]["positions"], step1, orig_cfg, scale)
    del context
    history.update(prior_identity_hashes(ids))
    check(len(ids) == cfg["observation"]["source_count"] and len(np.unique(chosen)) == len(chosen),
          "Source bank count and anchor selection")
    mask = np.zeros(len(ids), dtype=bool)
    mask[chosen] = True
    banks = ([], phase_blocks(batches), phase_blocks(batches, take=mask))
    caches = build_caches(batches, [mask])
    acc, oms = (raw_kernel[name]/scale[:, None]/scale for name in ("acc", "oms"))
    projection = runpy.run_path(str(S/"audit-tdcii-p66-lc5.py"))["project_stationary"]
    basis = runpy.run_path(str(S/"run-tdcii-p66-lc57.py"))["bases"]()
    kernel = CovarianceKernel(raw_kernel, projection, scale)
    old26 = runpy.run_path(str(S/"run-tdcii-v191-step026.py"))
    old26["tail_roles"] = read(C/"tdcii-v191-step026.json")["design"]["tail_direction_indices"]
    source = dict(source_sum=source_err, band_gram=gram_err, source_count=len(ids),
                  seconds=perf_counter()-source_start)
    print(f"Rebuilt {len(ids)} projected sources in {source['seconds']:.1f}s", flush=True)

    nodes = roots_hermitenorm(512)
    rows = []
    for i, (point, partition) in enumerate(zip(theta, split, strict=True)):
        rows.append(assemble_center(
            i, point, partition, cfg, kernel, batches, gram, ids, mask, banks,
            caches, axes, directions, basis, scale, nodes, acc, oms, old26))
        if (i+1) % 5 == 0 or i == 0:
            print(f"Completed {i+1}/{len(theta)} centers in {perf_counter()-start:.1f}s", flush=True)
        check(perf_counter()-start <= limits["max_wall_seconds"], "Registered wall budget")
        check(peak_rss_gib() <= limits["max_rss_gib"], "Registered memory budget")

    panel = {key:np.stack([row[key] for row in rows]) for key in rows[0]}
    panel.update(theta=theta, layer=layer, split=split, directions=directions, white_directions=axes,
                 source_ids=ids, anchor_selection=chosen, fixed_scale=scale,
                 nearest_training_L2=nearest, train_box_excursion=outside, membership=membership,
                 jointly_stressed=jointly_stressed, tail_roles=np.array(old26["tail_roles"]))
    duplicates = check_duplicates(panel, history)
    coverage = dict(layers=certificate, parameter_separation=unique, duplicates=duplicates,
                    nominal_membership_by_split=[membership[split==k].sum(axis=0).tolist() for k in range(3)],
                    stress_predicates=["low_ACC", "high_shallow_AST", "intersection"],
                    stress_by_split=[jointly_stressed[split==k].sum(axis=0).tolist() for k in range(3)])
    out.mkdir(parents=True, exist_ok=False)
    archive = out/"panel.npz"
    np.savez_compressed(archive, **panel)
    save(out/"coverage.json", coverage)
    save(out/"run.json", dict(protocol_commit=commit, protocol_sha256=digest(CONFIG), source=source,
                             panel_sha256=digest(archive), coverage_sha256=digest(out/"coverage.json"),
                             runtime=dict(seconds=perf_counter()-start, peak_rss_gib=peak_rss_gib()),
                             code_sha256={name:digest(Path(__file__).parent/name) for name in (
                                 "run-tdcii-v191-step027.py", "tdcii_domain_design.py", "tdcii_domain_pairs.py")},
                             held_streams_opened=False, sampling=cfg["sampling"]))
    print(f"Archived executed panel at {out}", flush=True)


def peak_rss_gib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    evaluate(args.out)


if __name__ == "__main__":
    main()
