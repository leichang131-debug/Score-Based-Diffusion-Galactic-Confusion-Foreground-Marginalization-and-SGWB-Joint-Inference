#!/usr/bin/env python3
"""Item 02.6: source-level physical reference, registered axis fitting and tails."""

import argparse
import csv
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

from tdcii_axis_diagnostics import empirical_tails, explicit_tails, gaussian_mixture_tails, rank_eight_tails, report
from tdcii_axis_fit import METHODS, fit
from tdcii_axis_tail import physical_tails
from tdcii_explicit_covariance import CovarianceKernel
from tdcii_explicit_tensor import build_caches, compare_tensors

R = Path("results/research/route-b")
S = Path("scripts/research/route-b")
C = Path("configs/research/route-b")
AUDIT = Path("docs/research-plan/route-ab/v1.9.1-audit")
CONFIG = C / "tdcii-v191-step026.json"
MODELS = ("D","E","E1",*METHODS)
DIM = 60
DIAG = np.diag_indices(DIM)
UPPER = np.triu_indices(DIM,1)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def registration():
    cfg = read(CONFIG)
    commit = subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],
                                     text=True).strip()
    check(subprocess.check_output(["git","show",f"{commit}:{CONFIG}"]) == CONFIG.read_bytes(),
          "Use the committed registration")
    for p, digest in cfg["pinned_sha256"].items():
        check(sha(Path(p)) == digest, f"Changed pinned artifact {p}")
    check(read(R/"v191-step025/verification.json")["disposition"]["step026_development"],
          "02.5 handoff")
    check(all(cfg["sampling"].values()), "Sampling pause")
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        check(os.environ.get(var) == str(cfg["engineering"]["threads"]), "Frozen CPU threads")
    return cfg, commit


def frozen_centers(cfg, bounds):
    design = cfg["design"]
    decision = read(C/"tdcii-v191-step024.json")["design"]
    width = np.ptp(bounds,axis=1)
    theta = bounds[:,0] + width*np.random.default_rng(design["streams"]["centers"]).uniform(
        *design["holdout_quantiles"], (design["holdout_centers"],len(bounds)))
    references = []
    for path in decision["historical_theta_archives"]:
        with np.load(path,allow_pickle=False) as f:
            references.append(f["theta"].reshape(-1,len(bounds)))
    with np.load(R/"v19-step02/cumulants.npz",allow_pickle=False) as f:
        references.extend(f[name] for name in decision["extra_history_from_step02"])
    with np.load(R/"v191-step024/pilot.npz",allow_pickle=False) as f:
        references.append(f["theta"])
    with np.load(R/"p66-tdcii-lc58-lc4/lc4/lc4-grids.npz",allow_pickle=False) as f:
        references.extend(f[k] for k in f.files if k.endswith("/theta"))
    unique = np.unique(np.concatenate(references),axis=0)
    historical = cKDTree(unique/width).query(theta/width,p=np.inf)[0].min()
    internal = cKDTree(theta/width).query(theta/width,k=2,p=np.inf)[0][:,1].min()
    check(min(historical,internal) > 1e-10,"Holdout parameter separation")
    return theta, dict(historical_unique_parameters=len(unique),
                       min_to_history=float(historical), min_between_new=float(internal))


def context(cfg):
    start=perf_counter()
    orig = runpy.run_path(str(S/"verify-tdcii-v19-step02.py"))
    orig_cfg = read(orig["CONFIG"])
    step1,_ = orig["input_checks"](orig_cfg)
    e25 = runpy.run_path(str(S/"run-tdcii-v191-step025.py"))
    lc = runpy.run_path(str(S/"run-tdcii-p66-lc57.py"))
    project = runpy.run_path(str(S/"audit-tdcii-p66-lc5.py"))["project_stationary"]
    with np.load(R/"v191-step025/panel.npz",allow_pickle=False) as f:
        scale = f["fixed_scale"]
        chosen = f["anchor_order"][:1264]
    with np.load(orig["KERNEL"],allow_pickle=False) as f:
        raw_kernel=dict(f)
    src = runpy.run_path(str(S/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    batches,gram,source,band = e25["source_bank"](
        orig,src,raw_kernel,np.array(cfg["observation"]["positions"]),step1,orig_cfg,scale)
    limits=cfg["engineering"]
    check(source <= limits["source_sum_rel"] and band <= limits["band_gram_rel"],"Source bank closure")
    count=sum(len(x[-1]) for x in batches)
    check(count==cfg["observation"]["source_count"] and len(np.unique(chosen))==len(chosen),
          "Frozen projected source bank")
    mask=np.zeros(count,dtype=bool)
    mask[chosen]=True
    return (batches,gram,mask,chosen,build_caches(batches,[mask]),
            CovarianceKernel(raw_kernel,project,scale),lc["bases"](),
            dict(source_sum=source,band_gram=band,source_count=count,seconds=perf_counter()-start))


def center_geometry(kernel,basis,theta):
    cov,amp,_,_ = kernel.evaluate(theta)
    transform = np.linalg.solve(np.linalg.cholesky(cov).T,basis)
    return transform,amp,cov


def tensor_projection(caches,geometry,directions):
    transform,amp,_=geometry
    return compare_tensors(caches,transform,amp,directions)


def fitted_slice(axes,strength):
    return -(axes**2*strength) @ (axes**2).T


def fitted_k4(axes,strength,dirs):
    return -(dirs@axes)**4 @ strength


def fitted_k6(axes,strength,dirs,lam):
    delta=(strength/(2*lam))**.25
    return 16*lam*(dirs@axes)**6 @ delta**6


def legacy_fits(cfg,caches,training,geometry,old_preset):
    base,cross,own,tensor = [],[],[],[]
    eq=cfg["engineering"]
    expected={}
    with (AUDIT/"loo.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            expected[int(row["center"]),row["method"]]=[float(row[key]) for key in
                                                        ("diag_mse","mixed_mse","projection_mse")]
    with (AUDIT/"fit_contracted.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            expected[int(row["center"]),"rotated_source"]=[float(row[key]) for key in
                                                          ("diag_mse","mixed_mse","projection_mse")]
    for i in range(len(training)):
        keep=np.arange(len(training))!=i
        def labels(dirs):
            values=np.array([tensor_projection(caches,g,dirs)["k4_E"] for g in geometry])
            cross.append(values)
            return values[keep]
        axes,a,_=fit(training[keep],labels,cfg["design"]["rank"])
        row,own_i,tensor_i=[],[],[]
        for j,(label,u,b) in enumerate(zip(("first8","best8","rotated","rotated_source"),
                                         axes,a,strict=True)):
            scores=fitted_slice(u,b)-training[i]
            proj=tensor_projection(caches,geometry[i],np.vstack((old_preset,u.T)))["k4_E"]
            delta=fitted_k4(u,b,old_preset)-proj[:len(old_preset)]
            self_fit=-b-proj[len(old_preset):]
            loss=[(scores[DIAG]**2).mean(),(scores[UPPER]**2).mean(),(delta**2).mean()]
            np.testing.assert_allclose(loss,expected[i,label],rtol=eq["legacy_loo_rtol"],
                                       atol=eq["legacy_loo_abs"],err_msg=f"Archived LOO {i}, {j}")
            row.append(loss)
            own_i.append((self_fit**2).mean())
            tensor_i.append(np.dot(b,b+2*proj[len(old_preset):]))
        base.append(row)
        own.append(own_i)
        tensor.append(tensor_i)
    return dict(loo=np.array(base),loo_rotation_k4=np.array(cross),
                loo_own_mse=np.array(own),loo_tensor_excess=np.array(tensor))


def physical_and_explicit(batches,mask,g,basis_dirs,tail_ids):
    """Per-source physical labels and positive full/retained E mixture contractions."""
    transform,amp,cov=g
    n=len(basis_dirs)
    v2=np.zeros(n)
    k4=np.zeros(n)
    k6=np.zeros(n)
    phase_cum=np.zeros((2,len(tail_ids)))
    blocks_a,blocks_b,mixture=[],[],[]
    retained_K=np.zeros((DIM,DIM))
    cursor=0
    for band,cols,a,b in batches:
        w=amp[band] * transform[cols]
        x,y=a @ w,b @ w
        ax,by=x@basis_dirs.T,y@basis_dirs.T
        v=.5*(ax**2+by**2)
        v2 += v.sum(axis=0)
        k4 -= 1.5*np.sum(v**2,axis=0)
        k6 += 10*np.sum(v**3,axis=0)
        A,B=ax[:,tail_ids],by[:,tail_ids]
        blocks_a.append(A)
        blocks_b.append(B)
        # Scalar cumulants computed independently from the eight-node raw moments.
        half=(A,(A+B)/np.sqrt(2.),B,(B-A)/np.sqrt(2.))
        r2,r4,r6=[np.mean(np.array([d**power for d in half]),axis=0) for power in (2,4,6)]
        phase_cum[0] += (r4-3*r2**2).sum(axis=0)
        phase_cum[1] += (r6-15*r4*r2+30*r2**3).sum(axis=0)
        keep=mask[cursor:cursor+len(a)]
        cursor+=len(a)
        for b_white,b_proj in zip((x,(x+y)/np.sqrt(2.),y,(y-x)/np.sqrt(2.)),
                                 (ax,(ax+by)/np.sqrt(2.),by,(by-ax)/np.sqrt(2.)),strict=True):
            norm2=np.sum(b_white*b_white,axis=1)
            active=norm2>0
            sq=b_white[keep]**2
            retained_K -= sq.T @ sq / 4
            mixture.append((norm2[active]**2/4,b_proj[active]/np.sqrt(norm2[active,None]),
                            keep[active]))
    weights,projected,retained=(np.concatenate(group) for group in zip(*mixture,strict=True))
    check(cursor==len(mask) and np.isfinite(projected).all() and np.max(np.abs(projected))<=1+1e-12,
          "Projected source mixture")
    return (v2,k4,k6,phase_cum,np.concatenate(blocks_a),np.concatenate(blocks_b),
            weights,projected,retained,retained_K)


def calc_center(cfg,geometry,batches,gram,mask,caches,dirs,axes,strengths):
    d=cfg["design"]
    transform,amp,cov=geometry
    limits=cfg["engineering"]
    lam=d["lambda_value"]
    tails_ids=d["tail_direction_indices"]
    hemi=lambda x:float(np.max(np.abs(x)))
    t=tensor_projection(caches,geometry,dirs)
    v,k4,k6,phase,a,b,weights,projections,retained,K1=physical_and_explicit(
        batches,mask,geometry,dirs,tails_ids)
    H, H1=weights.sum(), weights[retained].sum()
    delta=(H/(2*lam))**.25
    delta1=(H1/(2*lam))**.25
    check(0<delta<d["delta_cap"] and 0<delta1<d["delta_cap"],"Explicit mixture delta cap")
    projection_power=projections**2
    k4E=-weights @ projection_power**2
    k41=-weights[retained] @ projection_power[retained]**2
    k6E=8*delta**2*(weights @ projection_power**3)
    k61=8*delta1**2*(weights[retained] @ projection_power[retained]**3)
    C_fg=np.einsum("n,nij->ij",amp**2,gram)
    white=transform.T @ cov @ transform
    remaining=transform.T@(cov-C_fg)@transform
    pv=np.einsum("ni,ij,nj->n",dirs,remaining,dirs) + v
    G8=dirs[tails_ids] @ remaining @ dirs[tails_ids].T
    check(hemi(white-np.eye(DIM))<=limits["white_and_projection_cov_abs"],"Full whitening closure")
    check(hemi(pv-1)<=limits["white_and_projection_cov_abs"],"Projected second moment")
    phase4=hemi(phase[0]-k4[tails_ids])
    phase6=hemi(phase[1]-k6[tails_ids])
    E4=max(hemi(k4E-k4),hemi(t["k4_E"]-k4),hemi(t["K_E"]-t["K_ref"]))
    norm_closure=np.sqrt(t["full_error_squared"])
    H_closure=max(abs(H-t["H_E"]),abs(H1-t["H_compressed"][0]))
    check(max(phase4,E4,norm_closure,H_closure) <= limits["fourth_closure_abs"],"Fourth moments")
    check(phase6 <= limits["sixth_closure_abs"],"Sixth moment")
    Ptail=physical_tails(np.sqrt(a*a+b*b))
    check(Ptail["refinement_abs"]<=limits["tail_refinement_abs"],"Physical tail refinement")
    check(hemi(Ptail["gaussian_variance"]-np.diag(G8))<=limits["white_and_projection_cov_abs"],
          "Matched Gaussian tail residual")
    bound=np.column_stack((Ptail["truncation_bound"],Ptail["taylor_cdf_bound"]))
    root=limits["tail_mixture_root_abs"]
    d_tail=gaussian_mixture_tails(np.zeros(1),np.ones(1),np.ones(1),root)
    all_tails=np.stack([
        np.tile(d_tail,(len(tails_ids),1)),
        explicit_tails(weights,projections[:,tails_ids],H,lam,root),
        explicit_tails(weights[retained],projections[retained][:,tails_ids],H1,lam,root),
        *[rank_eight_tails(u,strength,dirs[tails_ids],lam,root) for u,strength in
          zip(axes,strengths,strict=True)],
    ])
    K=np.stack([np.zeros((DIM,DIM)),t["K_E"],K1,
                *[fitted_slice(u,b) for u,b in zip(axes,strengths,strict=True)]])
    k4_rows=np.stack([np.zeros_like(k4),k4E,k41,
                      *[fitted_k4(u,b,dirs) for u,b in zip(axes,strengths,strict=True)]])
    k6_rows=np.stack([np.zeros_like(k6),k6E,k61,
                      *[fitted_k6(u,b,dirs,lam) for u,b in zip(axes,strengths,strict=True)]])
    T_norm=t["norm_E_squared"]
    own=(np.arange(8), np.argmax(axes[1],axis=0), np.arange(68,76),np.arange(68,76))
    excess=np.array([T_norm,0.,t["omitted_norm_squared"][0],
                      *[(b@b+2*b@k4[i])+T_norm for b,i in zip(strengths,own,strict=True)]])
    check(excess >= -limits["fourth_closure_abs"],"Nonnegative squared errors")
    return dict(
        K=K,physical_K=t["K_E"],k4=k4_rows,k6=k6_rows,physical_k4=k4,physical_k6=k6,
        tensor_norm_ref_sq=T_norm,tensor_error_sq=excess,tensor_excess=excess-T_norm,
        projection_variance=pv,tails=all_tails,physical_tail=Ptail["values"],physical_coarse=Ptail["coarse"],
        tail_gaussian_variance=Ptail["gaussian_variance"],tail_direct_sources=Ptail["direct_sources"],
        tail_cdf_bound=bound,phase_k4=phase[0],phase_k6=phase[1],
        E_K4_error=E4,E_tensor_residual=norm_closure,E_H_error=H_closure,
        E_H=H,E1_H=H1,gaussian_remainder=G8,
    ),a,b


def evaluate(args):
    start=perf_counter()
    cfg,commit=registration()
    bounds=np.array(read(C/"tdcii-v19-step02.json")["design"]["bounds_code"])
    batches,gram,mask,selected,caches,kernel,basis,source=context(cfg)
    old=np.load(R/"v19-step02/development-cumulants.npz",allow_pickle=False)
    train=old["dev_centers"]
    old_preset=old["directions"]
    geometry=[center_geometry(kernel,basis,t) for t in train]
    training=np.array([tensor_projection(caches,g,old_preset)["K_E"] for g in geometry])
    arc=float(np.max(np.abs(training-old["physical_dev"])))
    check(arc<=cfg["engineering"]["fourth_closure_abs"],"Match physical archive")
    historical=legacy_fits(cfg,caches,training,geometry,old_preset)
    contractions=[]
    def contraction(dirs):
        k=np.array([tensor_projection(caches,g,dirs)["k4_E"] for g in geometry])
        contractions.append(k)
        return k
    # No held-out centers or draws have been generated yet.
    axes,a,eigenvalues=fit(training,contraction,cfg["design"]["rank"])
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"fit.npz",axes=axes,strengths=a,eigenvalues=eigenvalues,
                        train_curves=train,train_K=training,train_rotation_k4=contractions[0])
    cfg_hash=sha(args.out/"fit.npz")
    print("PASS historical 12-fold recovery; froze fit before generating holdout",flush=True)
    centers,overlap=frozen_centers(cfg,bounds)
    rng=np.random.default_rng(cfg["design"]["streams"]["independent_projections"])
    independent=rng.normal(size=(cfg["design"]["independent_direction_count"],DIM))
    independent/=np.linalg.norm(independent,axis=1,keepdims=True)
    dirs=np.vstack((np.eye(DIM),axes[1].T,axes[2].T,independent))
    selection=np.argmax(axes[1],axis=0)
    own_idx=np.stack((np.arange(8),selection,np.arange(68,76),np.arange(68,76)))
    results=[]
    d=cfg["design"]
    for i,theta in enumerate(centers):
        g=center_geometry(kernel,basis,theta)
        row,a8,b8=calc_center(cfg,g,batches,gram,mask,caches,dirs,axes,a)
        draws,n,expected=empirical_tails(a8,b8,row.pop("gaussian_remainder"),
                                        row["physical_tail"],[d["streams"]["tail_counts"],i],
                                        d["draws_per_center"])
        row.update(tail_counts_draws=draws,empirical_counts=n,empirical_expected=expected)
        results.append(row)
        print(f"02.6 exact moments, projected tails and counts {i+1}/{len(centers)}",flush=True)
    panel={key:np.stack([row[key] for row in results]) for key in results[0]}
    panel.update(centers=centers,directions=dirs,axes=axes,strengths=a,eigenvalues=eigenvalues,
                 train_curves=train,train_K=training,train_rotation_k4=contractions[0],own_indices=own_idx,
                 models=np.array(MODELS),anchor_selection=selected,**historical)
    check(all(np.isfinite(v).all() for k,v in panel.items() if k!="models"),"Finite panel")
    np.savez_compressed(args.out/"panel.npz",**panel)
    report(args.out/"summary.csv",panel,cfg)
    tail=d["tail_direction_indices"]
    limits=cfg["engineering"]
    summary=dict(
        max_K_archive_error=arc,
        max_E_K4_error=float(panel["E_K4_error"].max()),
        max_E_tensor_residual=float(panel["E_tensor_residual"].max()),
        max_E_H_error=float(panel["E_H_error"].max()),
        max_projection_variance_error=float(np.max(np.abs(panel["projection_variance"]-1))),
        max_phase_k4_error=float(np.max(np.abs(panel["phase_k4"]-panel["physical_k4"][:,tail]))),
        max_phase_k6_error=float(np.max(np.abs(panel["phase_k6"]-panel["physical_k6"][:,tail]))),
        max_tail_refinement=np.max(np.abs(panel["physical_tail"]-panel["physical_coarse"]),axis=(0,1)).tolist(),
        max_tail_cdf_bound=panel["tail_cdf_bound"].max(axis=(0,1)).tolist(),
    )
    elapsed=perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    check(elapsed<=limits["max_wall_seconds"] and peak <= limits["max_rss_gib"]*1024**3,
          "Resource budget")
    receipt=dict(
        protocol_commit=commit,protocol_sha256=sha(CONFIG),panel_sha256=sha(args.out/"panel.npz"),
        fit_sha256=cfg_hash,summary_sha256=sha(args.out/"summary.csv"),
        code_sha256={k:sha(Path(__file__).with_name(k)) for k in
                     [Path(__file__).name,"tdcii_axis_fit.py","tdcii_axis_tail.py","tdcii_axis_diagnostics.py"]},
        source_closure=source,overlap=overlap,numerical=summary,
        resources=dict(wall_seconds=elapsed,peak_rss_bytes=peak,source_seconds=source["seconds"],
                       python=sys.version.split()[0],numpy=np.__version__),
        disposition=dict(step026_complete=True,step027_development=True,formal_step03=False),
        sampling=cfg["sampling"],
    )
    (args.out/"verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(json.dumps(receipt,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    evaluate(parser.parse_args())


if __name__=="__main__":
    main()
