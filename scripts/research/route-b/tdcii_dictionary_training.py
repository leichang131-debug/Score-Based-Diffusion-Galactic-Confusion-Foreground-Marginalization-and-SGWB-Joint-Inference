"""Conditionally fit and archive matched positive-dictionary score experiments."""

from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from tdcii_budget_data import R, archive, mixture_data, read, require, save, sha
from tdcii_dictionary_fit import evaluate, fit, fit_anchor, fit_scales, geometry
from tdcii_budget_model import fixed_whitening

DIM = 60
TRAINED_ARMS = ("L","B","B_noDSM")
DOMAINS = ("physical","mixture")
OLD = R/"v191-step028"


def mixture_config(config):
    return {"bounds":config["design"]["bounds"],"experiments":{"mixture":config["post_screen"]["mixture_definition"]},
            "streams":{name:config["streams"][name] for name in ("mixture_centers","mixture_realizations")}}


def prepare_mixture(root,cfg):
    """Use the verified LC5.7 chart and reject collision with earlier 02.8 as well."""
    require(read(root/"screen.json")["selected_rank"] is not None,"Dictionary stage has not passed")
    require(not (root/"mixture.npz").exists(),"No duplicate known-mixture development generation")
    mixture_data(root,mixture_config(cfg))
    data, old = archive(root/"mixture.npz"),archive(OLD/"mixture.npz")
    distance = cKDTree(old["q"]).query(data["q"],p=np.inf)[0].min()
    duplicates=set(old["observation_hashes"]) & set(data["observation_hashes"])
    require(distance>1e-10 and not duplicates,"Prior 02.8 synthetic development collision")
    report=read(root/"mixture-receipt.json")
    report.update(previous_028_min_distance=float(distance),previous_028_duplicate_observations=len(duplicates))
    save(root/"mixture-receipt.json",report)
    verify_mixture(root,cfg,data)
    return data


def verify_mixture(root,cfg,m):
    """Recompute exact mixture likelihood differences directly from the scalar law."""
    q,z,axis=m["q"],m["z"],m["axis"]
    center=.72+.24*np.tanh(2*(q@axis))
    endpoints=.72+.24*np.tanh(2*(m["pair_q"]@axis))
    x=z[...,0]

    def log_relative(x,delta):
        var=1-delta**2
        log_pos=-.5*(x-delta)**2/var
        log_neg=-.5*(x+delta)**2/var
        return np.logaddexp(log_pos,log_neg)-np.log(2.)-.5*np.log(var)+.5*x*x

    center_log=log_relative(x,center[:,None])
    target=log_relative(x[...,None,None],endpoints[:,None])-center_log[...,None,None]
    h=1e-6
    sign=m["sign"]

    def sign_joint(q):
        delta=(.72+.24*np.tanh(2*(q@axis)))[:,None]
        var=1-delta**2
        return -.5*(x-sign*delta)**2/var-.5*np.log(var)

    fd=np.stack([(sign_joint(q+h*d)-sign_joint(q-h*d))/(2*h) for d in m["q_tangent"]],axis=-1)
    errors=dict(exact_center_log=float(np.max(np.abs(center_log-
                                          (m["exact"]-m["dense"])))),
                exact_paired_log_difference=float(np.max(np.abs(target-m["exact_pair"]))),
                complete_joint_score_central_difference=float(np.max(np.abs(fd-m["score"]))))
    require(max(errors["exact_center_log"],errors["exact_paired_log_difference"])<=cfg["numeric"]["replay_abs"]
            and errors["complete_joint_score_central_difference"]<=cfg["numeric"]["vp_score_fd_abs"],
            f"Independent known mixture replay: {errors}")
    evidence=dict(maximum_absolute_error=errors,dimension=z.shape[-1],centers=len(q),
                  draws_per_center=z.shape[1],score_fd_step=h,mixture_sha256=sha(root/"mixture.npz"))
    save(root/"mixture-independent.json",evidence)
    return evidence


def chart(cfg,theta):
    bounds=np.asarray(cfg["design"]["bounds"])
    return 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1


def training_config(cfg,domain):
    i=DOMAINS.index(domain)
    r=cfg["post_screen"]
    mass=cfg["dictionary"] if i==0 else r["mixture_definition"]
    cap=mass["delta_limit"] if i==0 else mass["delta_cap"]
    return {**r,**r["schedule"],"lambda_value":mass["lambda_value"],"delta_cap":cap,
            "batch_key":cfg["streams"]["batches"][i],"noise_key":cfg["streams"]["perturbations"][i]}


def physical_dataset(cfg,p,root):
    """Freeze positive-mixture targets only on physical fitting centers and P rows."""
    mask=p["partition"]==0
    ix=np.flatnonzero(mask)
    require(len(ix)==38,"Registered physical fitting count")
    reference=np.arange(p["valid"].shape[1])%2==1
    i,j=np.where(p["valid"][ix]&reference[None,:])
    require(len(i)==38*cfg["post_screen"]["physical_pairs_per_fit_center"],"Registered P fitting rows")
    ids=ix[i]
    basis=p["basis"]
    selected=read(root/"screen.json")["selected_rank"]
    raw=p["raw_basis"]
    require(raw.shape==(selected,DIM),"Selected physical dictionary")
    cov,dc = p["covariance"][mask],p["covariance_tangent"][mask,:3]
    geom=[geometry(raw,c,basis,d) for c,d in zip(cov,dc,strict=True)]
    U,dU=map(np.stack,zip(*geom,strict=True))
    derivatives=np.empty((len(i),3,DIM))
    for slot,(c,d) in enumerate(zip(cov,dc,strict=True)):
        rows=i==slot
        position=ix[slot]
        z,derivatives[rows]=fixed_whitening(p["obs"][position,j[rows]],c,d,basis)
        require(np.max(np.abs(z-p["z"][position,j[rows]]))<=cfg["numeric"]["replay_abs"],
                "Archived fitting observations disagree with fixed whitening")
    dq=2*p["directions"][:3]/np.ptp(cfg["design"]["bounds"],axis=1)
    count=cfg["dictionary"]["projection_roles"]["train"]
    return dict(centers=i,features=chart(cfg,p["theta"][mask]),feature_tangents=dq,
                z=p["z"][ids,j], z_tangent=derivatives,
                U=U,dU=dU,target=p["teacher"][ids,j,:3]-p["reference_score"][ids,0,j,:3],
                physical_K=p["physical_K"][mask],physical_b=p["physical_b"][mask],
                physical_k4=p["physical_k4"][mask,:count],oracle=p["oracle"][mask],
                training_directions=p["white_directions"][:count],tensor_norm_sq=p["tensor_norm_sq"][mask])


def mixture_dataset(cfg,m,training_directions):
    """Known matched-covariance law with the registered first eight white axes."""
    mask=m["split"]==0
    q,z,teacher=m["q"][mask],m["z"][mask],m["score"][mask,:,:3]
    centers,repeats,d=z.shape
    inds=cfg["post_screen"]["mixture_definition"]["axes_indices"]
    axes=np.eye(d)[inds]
    a=2*m["mean"][mask]**4
    K=np.zeros((centers,d,d))
    K[:,0,0]=-a
    ak=np.zeros((centers,len(axes)))
    ak[:,0]=a
    return dict(centers=np.repeat(np.arange(centers),repeats),features=q,
                feature_tangents=m["q_tangent"][:3],z=z.reshape(-1,d),
                z_tangent=np.zeros((centers*repeats,3,d)),U=np.tile(axes[None],(centers,1,1)),
                dU=np.zeros((centers,3,len(axes),d)),target=teacher.reshape(-1,3),
                physical_K=K,physical_b=ak,physical_k4=-a[:,None]*training_directions[:,0]**4,
                oracle=ak,training_directions=training_directions,tensor_norm_sq=a*a)


def fit_domain(root,cfg,domain,data):
    """Fit each registered arm and verify exact training replay in one domain."""
    start=perf_counter()
    screen=read(root/"screen.json")
    require(screen["selected_rank"] is not None,"Dictionary stage has not passed")
    weights=root/"weights"
    weights.mkdir(exist_ok=True)
    ap=weights/f"{domain}-anchor.npz"
    require(not ap.exists(),"A domain has already been fitted in this directory")
    opt=training_config(cfg,domain)
    start_anchor=perf_counter()
    anchor=fit_anchor(opt,data["features"],data["oracle"])
    np.savez_compressed(ap,**anchor)
    anchor_receipt=dict(anchor_seconds=perf_counter()-start_anchor,sha256=sha(ap))
    scale=fit_scales(data)
    result,replay={},{}
    for method in TRAINED_ARMS:
        result[method]={}
        for seed in cfg["streams"]["initialization"]:
            model,log=fit(opt,method,seed,data,opt["weights"],scale,anchor)
            path=weights/f"{domain}-{method}-{seed}.npz"
            arrays=model.state_arrays()
            np.savez_compressed(path,**arrays)
            log.update(weights_sha256=sha(path), anchor_sha256=sha(ap),
                       initialization_seed=seed, batch_key=opt["batch_key"],noise_key=opt["noise_key"])
            result[method][str(seed)]=log
            second,replay_log=fit(opt,method,seed,data,opt["weights"],scale,anchor)
            repeated=second.state_arrays()
            same=(set(arrays)==set(repeated) and all(np.array_equal(v,repeated[k]) for k,v in arrays.items())
                  and log["ema_sha256"]==replay_log["ema_sha256"] and np.array_equal(log["losses"],replay_log["losses"]))
            require(same,f"Deterministic replay failed for {domain} {method} {seed}")
            replay[path.name]=dict(state_and_loss_exact=True,secondary_wall_seconds=replay_log["wall_seconds"])
            print(f"Matched rank-{screen['selected_rank']} {domain} {method} {seed} terminal EMA in {log['wall_seconds']:.2f}s.",flush=True)
    logs=[record for method in result.values() for record in method.values()]
    for key in ("batch_sha256","perturbations_sha256"):
        require(len({a[key] for a in logs})==1,"Common registered minibatches and VP noise")
    require(all(result["B"][str(s)]["initial_sha256"]==result["B_noDSM"][str(s)]["initial_sha256"]
                for s in cfg["streams"]["initialization"]),"B/noDSM common initialization")
    document=dict(training=result,scale=scale,replay=replay,anchor=anchor_receipt,total_seconds=perf_counter()-start)
    save(root/f"training-{domain}.json",document)
    return document


def finish_training(root, domains):
    results={d:v["training"] for d,v in domains.items()}
    measure={d:v["scale"] for d,v in domains.items()}
    measure["screening"]={k:measure["physical"][k] for k in ("diag","mixed","projection","tensor")}
    save(root/"fit-scales.json",measure)
    save(root/"training-replay.json",dict(
        replay={k:v for entry in domains.values() for k,v in entry["replay"].items()},
        bitwise_state_and_loss=True,
        anchor={d:v["anchor"] for d,v in domains.items()},
        elapsed_seconds=sum(v["total_seconds"] for v in domains.values()),
        screen_sha256=sha(root/"screen.json"),physical_sha256=sha(root/"physical.npz"),
        mixture_sha256=sha(root/"mixture.npz"),held_streams_opened=False))
    save(root/"training.json",results)
    return results


def fit_all(root,cfg,p,m):
    """All three learning arms on both domains, and independent exact training replay."""
    train=physical_dataset(cfg,p,root)
    syn=mixture_dataset(cfg,m,train["training_directions"])
    domains={d:fit_domain(root,cfg,d,data) for d,data in zip(DOMAINS,(train,syn),strict=True)}
    return finish_training(root,domains)


def mixture_predictions(root,cfg,m):
    """Exact signed near-far comparisons by seed, domain-specific fitted states only."""
    x=m["z"]
    n,r,d=x.shape
    a=m["q"]
    target=m["pair_q"]
    opt=training_config(cfg,"mixture")
    axes=np.eye(d)[opt["mixture_definition"]["axes_indices"]]
    basis=archive(root/"weights/mixture-anchor.npz")
    result={}
    labels=("D","L","physics_anchor","B","B_noDSM","E")
    offsets=np.asarray(opt["mixture_definition"]["offsets"])
    pred=np.zeros((len(labels),2,n,r,target.shape[1],target.shape[2]))
    tail=m["split"]==2
    oracle=m["exact_pair"]
    E0=float(np.sqrt(np.mean(oracle[tail]**2)))
    limit=min(.1,.7*E0)
    for j,label in enumerate(labels):
        result[label]={}
        for i, sd in enumerate(cfg["streams"]["initialization"]):
            if label=="E":
                pred[j,i]=oracle
            elif label!="D":
                model=(None if label=="physics_anchor" else archive(root/"weights"/f"mixture-{label}-{sd}.npz"))

                def one(features):
                    return evaluate(model,basis,opt,x.reshape(n*r,d),axes,
                                    np.repeat(features,r,axis=0))[0].reshape(n,r)

                center=one(a)
                for k in range(target.shape[1]):
                    for w in range(target.shape[2]):
                        pred[j,i,:,:,k,w]=one(target[:,k,w])-center
            squares=(pred[j,i,tail]-oracle[tail])**2
            e=float(np.sqrt(np.mean(squares)))
            near=float(np.sqrt(np.mean(squares[...,abs(offsets)<.1])))
            far=float(np.sqrt(np.mean(squares[...,abs(offsets)>.1])))
            result[label][str(sd)]=dict(rmse=e,near=near,far=far,passed=bool(e<=limit))
    np.savez_compressed(root/"mixture-predictions.npz", model_names=labels, pair=pred,
                        seeds=cfg["streams"]["initialization"], known_exact=oracle, heldout=tail)
    save(root/"mixture-comparison.json",dict(zero_correction_rmse=E0,marker_limit=limit,models=result))
    return pred,result
