#!/usr/bin/env python3
"""Independently replay formal 02.9 likelihood inputs and its frozen bounds."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
C = Path("configs/research/route-b")
A = R/"v191-step028-risk-calibration"
B = R/"v191-step028-risk-development-b"
REDO = R/"v191-step028-redo"
CONFIG = C/"tdcii-v191-step029-formal.json"
DIM = 60
SOURCE_COUNT = 126308
REFERENCE = runpy.run_path(str(S/"verify-tdcii-risk-b.py"))
sha = REFERENCE["sha"]
read = REFERENCE["read"]
array = REFERENCE["array"]
close = REFERENCE["close"]
require = REFERENCE["require"]
numeric_hash = REFERENCE["numeric_hash"]
duplicate = REFERENCE["duplicate"]
_check_ancestry = REFERENCE["_check_ancestry"]
mix_log_ratio = REFERENCE["mix_log_ratio"]
true_log_ratio = REFERENCE["true_log_ratio"]


def verify_physical(root,cfg,digest):
    prior=read(C/"tdcii-v191-step028-redo.json")
    path=root/"physical.npz"
    m=array(path)
    if "physical_k4" not in m:
        direct=array(root/"moment-tail-diagnostics.npz","physical_k4")["physical_k4"]
        m["physical_k4"]=direct[:,:cfg["physical"]["independent_projections"]]
    ka=cfg["physical"]
    stream=cfg["streams"]
    n,r=512,32
    bounds=np.asarray(prior["design"]["bounds"])
    widths=np.ptp(bounds,axis=1)
    expected=bounds[:,0]+widths*np.random.Generator(np.random.PCG64(stream["broad_centers"])).uniform(
        *ka["prior_fraction_interval"],size=(n,10))
    np.testing.assert_array_equal(m["theta"],expected)
    angles=np.random.Generator(np.random.PCG64(stream["projection"])).standard_normal((24,DIM))
    close(angles/np.linalg.norm(angles,axis=1)[:,None],m["projection_directions"],
          "Independently seeded fourth projections",1e-14)
    require(m["physical"].shape==(n,r,2,3) and m["fourth"].shape==(n,2,4),"Registered observed risk dimensions")
    require(m["draw_hashes"].shape==(n,r,6) and m["obs"].shape==(n,r,2,DIM),"Latent and observed dimensions")
    require(m["teacher"].shape==m["base_score"].shape==m["base_loglike"].shape==(n,r,2),
            "Registered dense score shapes")
    require(m["candidate_score"].shape==m["candidate_loglike"].shape==(n,r,2,2),"Registered seed shapes")
    require(all(np.isfinite(value).all() for value in m.values() if value.dtype.kind in "fc"),
            "Finite production evidence")
    require(m["covariance_closure"]<=ka["covariance_tolerance"],"Matrix closure")
    require(m["minimum_conditional_eigenvalue"]>0,"Conditional covariance")
    require(m["teacher_replay_error"]<=ka["numerical_replay_tolerance"],"Dense G teacher")
    require(m["tensor_closure"]<=prior["numeric"]["normalized_moment_abs"],"Fourth tensor")
    past_paths=(A/"physical.npz",A/"special-target.npz",A/"special-neighbors.npz",
                REDO/"physical.npz",R/"v191-step028/physical.npz",R/"v191-step027/panel.npz",
                R/"v191-step024/pilot.npz",B/"physical.npz")
    history=[]
    for history_path in past_paths:
        with np.load(history_path,allow_pickle=False) as panel:
            keys=set(panel.files)
            history.append({key:panel[key] for key in (
                "theta","draw_hashes","observation_scaled_hashes","observation_hashes",
                "foreground_hashes","stationary_hashes") if key in keys})
    parent=array(REDO/"physical.npz","basis","raw_basis","scale","directions","source_ids")
    nearest=float(cKDTree(np.concatenate([h["theta"] for h in history])/widths).query(
        expected/widths,p=np.inf)[0].min())
    internal=float(cKDTree(expected/widths).query(expected/widths,k=2,p=np.inf)[0][:,1].min())
    require(min(nearest,internal)>ka["near_duplicate_prior_fraction"],"New centers overlap")
    np.testing.assert_array_equal(parent["scale"],m["scale"])
    observation_hashes=np.asarray([[numeric_hash(y) for y in row.reshape(-1,DIM)] for row in m["obs"]])
    raw_hashes=np.asarray([[numeric_hash(y*parent["scale"]) for y in row.reshape(-1,DIM)] for row in m["obs"]])
    stationary_hashes=np.asarray([[numeric_hash(y) for y in row] for row in m["stationary"]])
    np.testing.assert_array_equal(m["observation_scaled_hashes"],observation_hashes)
    np.testing.assert_array_equal(m["observation_hashes"],raw_hashes)
    np.testing.assert_array_equal(m["draw_hashes"][:,:,5],stationary_hashes)
    scaled_noise=m["stationary"]*parent["scale"]
    noise_hashes=np.asarray([[numeric_hash(row) for row in block] for block in scaled_noise])
    np.testing.assert_array_equal(noise_hashes,m["stationary_hashes"])
    old_scaled=set().union(*(set(h["observation_scaled_hashes"].ravel()) for h in history if "observation_scaled_hashes" in h))
    old_raw=set().union(*(set(h["observation_hashes"].ravel()) for h in history if "observation_hashes" in h))
    require(not duplicate(observation_hashes,old_scaled) and not duplicate(raw_hashes,old_raw),
            "An observation was reused")
    for key in ("foreground_hashes","stationary_hashes"):
        old_extra=set().union(*(set(h[key].ravel()) for h in history if key in h))
        require(not duplicate(m[key],old_extra),f"Component replay overlap {key}")
    historic_unit_draws=set()
    for h in history:
        if "draw_hashes" in h:
            hashes=h["draw_hashes"]
            unit_draws=hashes[:3] if hashes.ndim==2 and hashes.shape[0]==6 else hashes[...,:3]
            historic_unit_draws.update(unit_draws.ravel())
        if "observation_hashes" in h and "foreground_hashes" not in h:
            hashes=h["observation_hashes"]
            if hashes.ndim==2 and hashes.shape[0]==2:
                require(not duplicate(m["foreground_hashes"],set(hashes[1])),
                        "Foreground response reused from an older cohort")
    require(not duplicate(m["draw_hashes"][...,:3],historic_unit_draws),
            "Historical cross-component Gaussian reuse")
    old_timing=array(REDO/"screen-data.npz","timing_hashes")["timing_hashes"]
    for j in range(6):
        known=set(old_timing[:,j])
        for h in history:
            if "draw_hashes" not in h:
                continue
            hashes=h["draw_hashes"]
            if hashes.shape[0]==6 and hashes.ndim==2:
                known.update(hashes[j].ravel())
            elif j<hashes.shape[-1]:
                known.update(hashes[...,j].ravel())
        require(not duplicate(m["draw_hashes"][...,j],known),f"Duplicated draw component {j}")
    require(not duplicate(m["draw_hashes"][...,:3]),"Instrument/SGWB cross-component reuse")
    tags=ka["source_and_component_tags"]
    nsource=len(m["source_ids"])
    require(nsource==SOURCE_COUNT==ka["source_count"],"Changed registered source count")
    for i in range(n):
        for rep in range(r):
            for j,name in enumerate(("acc","oms","sgwb","P_phase","G_coeff")):
                if j>=3 and rep not in (0,r-1):
                    continue
                gen=np.random.Generator(np.random.PCG64([stream["broad_pairs"],i,rep,tags[name]]))
                if j<3:
                    draw=gen.standard_normal(DIM)
                elif j==3:
                    draw=gen.uniform(0,2*np.pi,nsource)
                else:
                    draw=gen.standard_normal((nsource,2))/np.sqrt(2.)
                require(numeric_hash(draw)==m["draw_hashes"][i,rep,j],
                        f"Latent stream differs at center {i}, pair {rep}, component {name}")
    d=m["base_score"][:,:,1,None]
    b=m["candidate_score"][:,:,1]
    t=m["teacher"][:,:,1,None]
    nll=(m["base_loglike"][...,None]-m["candidate_loglike"])/DIM
    risk=np.stack(((b-d)*(b+d-2*t),nll[:,:,1],nll[:,:,0]),axis=-1)
    close(risk,m["physical"],"Observation-level risk reduction",1e-11)
    verification=runpy.run_path(str(S/"verify-tdcii-risk-development.py"))
    delta=verification["model_replay"](m,parent,prior,cfg)
    receipt=_check_ancestry(root,"physical",digest)
    require(receipt["center_counts"]==[512] and receipt["pairs_per_center"]==[32],"Physical receipt shape")
    require(receipt["formal_029_generated"] and receipt["formal_02_9_stream_opened"] and
            all(receipt[k] is False for k in ("development_B_generated","step03_generated","reserved_streams_opened")),
            "Physical receipt phase flags")
    require(receipt["physical_engine_sha256"]==sha(S/"tdcii_risk_physical.py") and
            receipt["pilot_A_panel_sha256"]==sha(A/"physical.npz") and
            receipt["pilot_B_panel_sha256"]==sha(B/"physical.npz") and
            receipt["sample_lock_sha256"]==cfg["sample_lock_sha256"],"Physical frozen engine and both development parents")
    expected_engine=Path(__file__).with_name("tdcii_formal_029_physical.py")
    require(receipt["code_sha256"]==sha(expected_engine),"Frozen formal physical implementation identity")
    for key,result in receipt["duplicate_checks"].items():
        require(result["overlap"]==0,f"Receipt duplication {key}")
    fd_size=cfg["physical"]["fd_audit_centers"]
    audit_rows=np.linspace(0,n-1,fd_size,dtype=int)
    np.testing.assert_array_equal(m["fd_center_index"],audit_rows)
    np.testing.assert_array_equal(m["fd_steps"],prior["numeric"]["fd_steps"])
    require(m["fd_score"].shape==(fd_size,2,r,2,3),"Dual-step fixed-y check denominator")
    analytic=np.concatenate((m["base_score"][audit_rows,...,None],m["candidate_score"][audit_rows]),axis=-1)
    errors=np.max(abs(m["fd_score"]-analytic[:,None]),axis=(0,2,3,4))
    replay_fd=replay_fixed_y(m,parent,prior,audit_rows)
    close(m["fd_score"],replay_fd,"Recomputed fixed-y finite differences",5e-6)
    close(errors,m["fd_max_abs_by_step"],"Fixed-y audit computed errors",1e-13)
    require(np.all(errors<=ka["numerical_score_tolerance"]),"Fixed-y derivative tolerance")
    fd_rec=receipt["fixed_y_derivative_audit"]
    np.testing.assert_array_equal(fd_rec["centers"],audit_rows)
    np.testing.assert_array_equal(fd_rec["steps"],m["fd_steps"])
    close(fd_rec["max_abs_error_by_step"],errors,"Fixed-y derivative receipt")
    chunks=read(root/"physical-chunk-receipt.json")
    np.testing.assert_array_equal(m["source_ids"],parent["source_ids"])
    ordered=hashlib.sha256(np.ascontiguousarray(m["source_ids"],dtype="<i8")).hexdigest()
    require(receipt["ordered_source_sha256"]==ordered,"Ordered source identities")
    require(chunks["protocol_sha256"]==digest and chunks["code_sha256"]==receipt["code_sha256"],
            "Physical chunk identity")
    indices=[row["index"] for row in chunks["chunks"]]
    require(indices==list(range(n)),"Full physical chunk sequence")
    require(all(row["seed"]==stream["broad_pairs"] and row["pairs"]==r and
                np.isfinite(row["seconds"]) and row["seconds"]>0 and len(row["sha256"])==64
                for row in chunks["chunks"]),"Physical chunk pairing, digest and timing")
    require(len({row["sha256"] for row in chunks["chunks"]})==n,"Repeated chunk integrity digest")
    cache=root/".physical-chunks"
    if cache.is_dir():
        for row in chunks["chunks"]:
            at=cache/f"broad-{row['index']:03d}.npz"
            require(sha(at)==row["sha256"] and read(at.with_suffix(".json"))==row,
                    f"Physical checkpoint integrity {row['index']}")
    close(sum(row["seconds"] for row in chunks["chunks"]),receipt["center_compute_seconds"]["broad"],
          "Physical center cost accounting",1e-8)
    return m,dict(centers=n,pairs_per_center=r,pairs=n*r,source_count=nsource,
                  verified_physical_checkpoints=n if cache.is_dir() else 0,
                  matches_direct_model_max_abs=delta,near_prior=nearest,near_internal=internal,
                  latent_hashes_replayed=n*(3*r+4)+n*r,scaled_and_raw_observation_hashes_replayed=4*n*r,
                  fixed_y_centers_verified=fd_size,fixed_y_max_abs_each_step=errors.tolist(),
                  independent_fixed_y_replay_error=float(np.abs(m["fd_score"]-replay_fd).max()))


def replay_fixed_y(physical, parent, prior, rows):
    """Evaluate fixed-y derivatives at the two preregistered displacements."""
    reference=runpy.run_path(str(S/"verify-tdcii-risk-development.py"))
    oracle=runpy.run_path(str(S/"verify-tdcii-v191-step028.py"))
    kernel=array(reference["KERNEL"])
    variables=np.asarray(prior["design"]["bounds"])
    width=np.ptp(variables,axis=1)
    basis, raw, scale=(parent[key] for key in ("basis","raw_basis","scale"))
    direction=physical["direction"].reshape(10)
    seeds=prior["streams"]["initialization"]
    fitted=[array(REDO/"weights"/f"physical-B-{seed}.npz") for seed in seeds]
    anchor=array(REDO/"weights/physical-anchor.npz")
    opts=dict(cap=prior["dictionary"]["delta_limit"],
              residual_logit_limit=prior["post_screen"]["residual_logit_limit"])
    mass=prior["dictionary"]["lambda_value"]
    normalization=DIM*np.log(2*np.pi)/2+np.log(scale).sum()

    def at(theta, y):
        cov=oracle["independent_covariance"](kernel,scale,theta)
        lower=np.linalg.cholesky(cov)
        raw_z=solve_triangular(lower,y.T,lower=True).T
        gaussian=-normalization-np.log(np.diag(lower)).sum()-.5*np.einsum("ij,ij->i",raw_z,raw_z)
        u=solve_triangular(lower,raw.T,lower=True).T@basis
        u/=np.linalg.norm(u,axis=1)[:,None]
        z=raw_z@basis
        q=2*(theta-variables[:,0])/width-1.
        ratios=[]
        for state in fitted:
            shape=reference["frozen_shape"](q,np.zeros(10),anchor,state,opts)
            ratio,*_=reference["direct_positive"](z,np.zeros_like(z),u,np.zeros_like(u),shape,mass)
            ratios.append(ratio)
        return gaussian[:,None]+np.column_stack((np.zeros(len(y)),*ratios))

    def evaluate(i):
        theta=physical["theta"][i]
        y=physical["obs"][i]
        return np.stack([((at(theta+h*direction,y.reshape(-1,DIM))
                           -at(theta-h*direction,y.reshape(-1,DIM)))/(2*h)).reshape(*y.shape[:2],3)
                         for h in physical["fd_steps"]])

    return np.stack([evaluate(i) for i in rows])


def verify_mixture(root,cfg,digest):
    old=read(C/"tdcii-v191-step028-redo.json")
    m=array(root/"mixture.npz")
    ref=array(REDO/"mixture.npz","q","q_tangent","axis","observation_hashes","z")
    policy=old["post_screen"]["mixture_definition"]
    stream=cfg["streams"]
    q=np.random.Generator(np.random.PCG64(stream["mixture_centers"])).uniform(*policy["q_interval"],(64,10))
    rng=np.random.Generator(np.random.PCG64(stream["mixture_realizations"]))
    z0=rng.standard_normal((64,16,DIM))
    sign=2*rng.integers(0,2,size=(64,16))-1
    np.testing.assert_array_equal(m["q"],q)
    np.testing.assert_array_equal(m["sign"],sign)
    close(m["axis"],ref["axis"],"Frozen calibration mixture direction",1e-14)
    offsets=np.asarray(policy["offsets"])
    pair_q=q[:,None,None,:]+ref["q_tangent"][None,:3,None,:]*offsets[None,None,:,None]
    close(m["pair_q"],pair_q,"Frozen fixed-observation displacements",1e-14)
    mean=.72+.24*np.tanh(2*(q@ref["axis"]))
    z0[:,:,0]=mean[:,None]*sign+np.sqrt(1-mean[:,None]**2)*z0[:,:,0]
    close(z0,m["z"],"Independent mixture observation replay",1e-14)
    pair_mean=.72+.24*np.tanh(2*(pair_q@ref["axis"]))
    exact=true_log_ratio(z0[:,:,0],mean[:,None])
    pair=true_log_ratio(z0[:,:,0,None,None],pair_mean[:,None])-exact[:,:,None,None]
    close(m["exact_pair"],pair,"Independent true likelihood pair",1e-12)
    nearest=float(cKDTree(ref["q"]).query(q,p=np.inf)[0].min())
    within=float(cKDTree(q).query(q,k=2,p=np.inf)[0][:,1].min())
    require(min(within,nearest)>1e-10,"Repeated same-moment mixture parameter")
    independent_hashes=np.array([numeric_hash(y) for y in z0.reshape(-1,DIM)])
    earlier=array(R/"v191-step028/mixture.npz","q","z","observation_hashes")
    ref_hashes=set(numeric_hash(y) for y in np.concatenate((ref["z"],earlier["z"]),axis=0).reshape(-1,DIM))
    require(not duplicate(independent_hashes,ref_hashes),"Shared frozen white mixture observation")
    require(not duplicate(m["observation_hashes"],set(ref["observation_hashes"])|set(earlier["observation_hashes"])),
            "Shared known mixture raw hash")
    basis=array(REDO/"physical.npz","basis")["basis"]
    normalized_raw=m["z"]@basis.T
    raw_hashes=np.array([numeric_hash(y) for y in normalized_raw.reshape(-1,DIM)])
    np.testing.assert_array_equal(raw_hashes,m["observation_hashes"])
    earlier_nearest=float(cKDTree(earlier["q"]).query(q,p=np.inf)[0].min())
    require(earlier_nearest>1e-10,"Repeated earlier mixture center")
    development_b=array(B/"mixture.npz","q","z","observation_hashes")
    b_distance=float(cKDTree(development_b["q"]).query(q,p=np.inf)[0].min())
    b_white={numeric_hash(y) for y in development_b["z"].reshape(-1,DIM)}
    require(b_distance>1e-10 and not duplicate(independent_hashes,b_white)
            and not duplicate(m["observation_hashes"],set(development_b["observation_hashes"])),
            "Mixture data reused from Development B")
    opt=dict(cap=policy["delta_cap"],axes=policy["axes_indices"],mass=policy["lambda_value"],
              residual_logit_limit=old["post_screen"]["residual_logit_limit"])
    weights=REDO/"weights"
    anchor=array(weights/"mixture-anchor.npz")
    diff=[]
    for seed in old["streams"]["initialization"]:
        state=array(weights/f"mixture-B-{seed}.npz")
        center=mix_log_ratio(z0,q,anchor,state,opt)
        pred=np.empty_like(pair)
        for a in range(pair.shape[2]):
            for b in range(pair.shape[3]):
                pred[...,a,b]=mix_log_ratio(z0,pair_q[:,a,b],anchor,state,opt)-center
        diff.append(pred)
    predicted=np.stack(diff,axis=2)
    close(m["candidate_pair"],predicted.transpose(2,0,1,3,4),"Both frozen B mixture predictions",2e-12)
    err=((predicted-pair[:,:,None])**2).mean(axis=(-2,-1))
    zero=(pair**2).mean(axis=(-2,-1))
    close(m["mixture"],err,"Fresh paired B squared errors",2e-12)
    close(m["zero"],zero,"Fresh zero-correction squared errors",2e-12)
    receipt=_check_ancestry(root,"mixture",digest)
    e=np.sqrt(err.mean(axis=(0,1)))
    e0=float(np.sqrt(zero.mean()))
    limit=min(.1,.7*e0)
    for name,d in receipt["frozen_weights_sha256"].items():
        require(sha(name)==d,f"Changed mixture weight {name}")
    require(receipt["active_stream"]=="formal_02_9" and not receipt["reserves_opened"]
            and receipt["formal_02_9_stream_opened"] and not receipt["reserved_item_03_opened"] and
            receipt["centers"]==64 and receipt["repeats"]==16,"Registered mixture cohort and phase")
    require(receipt["development_b_mixture_sha256"]==sha(B/"mixture.npz")
            and receipt["formal_wrapper_sha256"]==sha(Path(__file__).with_name("run-tdcii-formal-029.py")),
            "Known mixture execution and prior ancestry")
    close(receipt["development_b_distance"],b_distance,"B mixture separation")
    close(receipt["rmse_nat"],e,"Mixture receipt RMSE")
    close(receipt["zero_rmse_nat"],e0,"Mixture baseline receipt")
    close(receipt["limit_nat"],limit,"Mixture threshold receipt")
    require(bool(np.all(e<=limit))==receipt["passed"],"Mixture receipt decision")
    return m,dict(centers=64,repeats=16,rmse=e.tolist(),baseline_rmse=e0,
                  acceptance_limit=limit,pass_mixture_gate=bool(np.all(e<=limit)),
                  min_prior_q_distance=min(nearest,earlier_nearest,b_distance),observation_hashes_replayed=len(raw_hashes))




def registration(path, root):
    cfg = read(path)
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(path)], text=True).strip()
    require(commit and subprocess.check_output(["git", "show", f"{commit}:{path}"]) == path.read_bytes(),
            "Formal protocol differs from the committed document")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"], check=False)
    require(ancestry.returncode == 0, "Formal protocol is absent from GitHub main ancestry")
    digest = sha(path)
    record = read(root/"registration.json")
    registered_remote = record["remote_registration_ancestor"]
    for ancestor, descendant in ((commit, registered_remote), (registered_remote, "refs/remotes/origin/main")):
        require(subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant],
                               check=False).returncode == 0, "Invalid remote registration ancestry")
    require(record["protocol_commit"] == commit
            and record["protocol_sha256"] == digest and record["active_stream"] == "formal_02_9"
            and record["formal_02_9_stream_opened"]
            and not record["reserved_item_03_opened"] and not record["formal_stress_stream_opened"],
            "Formal evidence registration identity and phase")
    lock = read(B/"formal-029-sample-lock.json")
    decisions = read(B/"decision.json")
    calibration = read(B/"calibration.json")
    verifier = read(B/"independent-verification.json")
    require(cfg["sample_lock"] == lock == decisions["formal_sample_size_lock"]
            and cfg["sample_lock_sha256"] == sha(B/"formal-029-sample-lock.json")
            and not lock["executed"], "Frozen sample-size authorization")
    for relative, expected in lock["prerequisite_file_sha256"].items():
        require(sha(B/relative) == expected, f"Development B handoff changed {relative}")
    for relative, expected in (lock["pinned_inputs_sha256"] | cfg["pinned_sha256"]).items():
        require(sha(relative) == expected, f"Frozen dependency changed {relative}")
    null = np.asarray(calibration["null_upper"])
    power = np.asarray(calibration["joint_lower"])
    require(decisions["eligible_for_formal_02_9"] and decisions["development_B_passed"]
            and verifier["passed"] and verifier["independent_admission"]
            and calibration["passed_statistical_validation"]
            and null.shape == (4,3) and power.shape == (2,)
            and np.all((null >= 0.) & (null <= .05)) and np.all((power >= .80) & (power <= 1.)),
            "Independent Development B approval, coverage and power")
    require(cfg["design"] == dict(n=512, r=32, method="percentile", cost_pairs=16384, mixture_centers=64)
            and (lock["physical_centers"], lock["physical_pairs_per_center"],
                 lock["mixture_centers"], lock["mixture_repeats"], lock["physical_dimension"])
            == (512,32,64,16,DIM), "Frozen physical and mixture denominators")
    p = cfg["phase_policy"]
    require(p["allow_generation"] == ["formal_02_9"] and not p["item_02_10_started"]
            and p["sampling"] == lock["sampling"] == record["sampling"] and all(p["sampling"].values()),
            "Sampling remains paused and no later stage authorized")
    contract = read(C/"tdcii-v191-step028-risk-calibration.json")
    streams = cfg["streams"]
    reserves = cfg["sealed_streams"]
    require(streams == lock["formal_streams"] == contract["streams"]["formal_02_9"]
            and reserves["item_03_and_later"] == contract["phase_policy"]["reserved_item_03_and_later"]
            and reserves["unused_formal_stress"] == streams["stress"], "Reserved stream declaration differs")
    seen = set(contract["streams"]["A"].values()) | set(contract["streams"]["B"].values())
    seen.update(reserves["item_03_and_later"])
    require(len(set(streams.values())) == len(streams) and not (seen & set(streams.values())),
            "Shared development/formal/future random namespace")
    for name in ("02.10", "step02.10", "03", "step03", "formal-stress"):
        require(not (root/name).exists(), f"Unexpected later-phase artifact {name}")
    return cfg, commit, digest, dict(max_null_upper=float(null.max()), joint_power_lower=power.tolist())


def verify_statistics(root, cfg, digest, physical, mixture):
    result = read(root/"screening.json")
    require(result["stage"] == "formal_02_9" and result["protocol_sha256"] == digest
            and result["cohort_sha256"] == {name:sha(root/name) for name in
                ("physical.npz","mixture.npz","moment-tail-diagnostics.npz")}
            and result["script_sha256"] == sha(Path(__file__).with_name("tdcii_formal_029_statistics.py"))
            and not result["item_02_10_started"] and not result["item_03_opened"]
            and result["sampling"] == cfg["phase_policy"]["sampling"], "Formal screen scope and identity")
    for name, expected in result["artifact_sha256"].items():
        require(sha(root/name) == expected, f"Changed screen evidence {name}")
    panels = array(root/"screening-statistics.npz")
    lock = cfg["sample_lock"]
    rule = cfg["statistics"]
    n, r, draws = lock["physical_centers"], lock["physical_pairs_per_center"], lock["bootstrap_resamples"]
    require((n,r,draws,rule["bootstrap_chunk_size"]) == (512,32,16000,256)
            and lock["risk_interval"] == "percentile" and result["quantile"] == "ordinary linear percentile"
            and result["number_of_G_P_pairs"] == n*r and result["bootstrap_resamples"] == draws,
            "Registered center and bootstrap denominators")
    require(
        lock["physical_risk_endpoint_alpha"] == .05/24 == rule["risk_alpha"]
        and lock["original_fourth_endpoint_alpha"] == .05/4 == rule["fourth_original_alpha"]
        and lock["expanded_fourth_endpoint_alpha"] == .05/8 == rule["fourth_expanded_alpha"]
        and lock["fourth_numerical_allowance"] == rule["fourth_allowance"]
        and lock["physical_risk_numerical_allowance"] == rule["risk_allowance"]
        and lock["physical_risk_margins"] == rule["risk_margins"]
        and rule["strict_both_complete_tensor"] and lock["require_strict_complete_tensor_upper_both_seeds"],
        "Frozen multiplicity, strict tensor sign, and numerical allowances")
    risks = physical["physical"].mean(axis=1)
    pooled = risks.mean(axis=1)
    fourth = physical["fourth"]
    frame = np.column_stack((fourth.reshape(n,8), pooled, risks.reshape(n,6)))
    close(panels["center_fourth"], fourth, "All physical centers counted with their signs")
    close(panels["center_risk_by_seed"], risks, "All paired repeat risk averages")
    close(panels["center_risk_pooled"], pooled, "Both frozen seeds pooled before inference")
    require(panels["bootstrap_indices"].dtype == np.dtype("<u2")
            and panels["bootstrap_indices"].shape == (draws,n), "Whole-center index archive")
    require(panels["bootstrap_means"].shape == (draws,17), "Means for each resample and endpoint")
    rng = np.random.Generator(np.random.PCG64(cfg["streams"]["inference"]))
    book = hashlib.sha256()
    bootstrap = np.empty_like(panels["bootstrap_means"])
    for start in range(0,draws,256):
        count = min(256, draws-start)
        indices = rng.integers(n, size=(count,n), dtype=np.uint16)
        np.testing.assert_array_equal(indices, panels["bootstrap_indices"][start:start+count])
        book.update(indices.astype("<u2",copy=False).tobytes())
        for lo in range(0,count,16):
            hi = min(lo+16,count)
            bootstrap[start+lo:start+hi] = frame[indices[lo:hi]].mean(axis=1)
    require(book.hexdigest() == result["bootstrap_index_sha256"], "Common registered bootstrap digest")
    close(bootstrap, panels["bootstrap_means"], "Explicit-index bootstrap means", 2e-11)

    def quantile(columns, alpha):
        return np.quantile(bootstrap[:,columns], 1-alpha, axis=0, method="linear")

    padding = np.tile(lock["fourth_numerical_allowance"],2)
    original = [0,1,4,5]
    upper_4 = (quantile(original, .05/4) + padding[original]).reshape(2,2)
    upper_8 = (quantile(slice(0,8), .05/8) + padding).reshape(2,4)
    upper_risk = quantile(slice(8,17), .05/24).reshape(3,3) + lock["physical_risk_numerical_allowance"]
    bounds = dict(fourth_original_upper=upper_4, fourth_expanded_upper=upper_8,
                  risk_upper_pooled=upper_risk[0], risk_upper_by_seed=upper_risk[1:])
    for key, expected in bounds.items():
        close(result[key], expected, f"Numerical upper in receipt {key}", 2e-11)
        close(panels[key], expected, f"Numerical upper in archive {key}", 2e-11)
    close(result["fourth_original_means"], fourth[:,:,:2].mean(axis=0), "Original fourth mean")
    close(result["fourth_expanded_means"], fourth.mean(axis=0), "Expanded fourth mean")
    close(result["risk_mean_pooled"], pooled.mean(axis=0), "Risk mean")
    close(result["risk_mean_by_seed"], risks.mean(axis=0), "Seed-specific risk mean")
    np.testing.assert_array_equal(result["complete_tensor_positive_center_counts"], (fourth[:,:,3]>0).sum(axis=0))

    err = np.sqrt(mixture["mixture"].mean(axis=(0,1)))
    baseline = float(np.sqrt(mixture["zero"].mean()))
    ceiling = min(lock["mixture_rmse_max"], lock["mixture_rmse_relative_max"]*baseline)
    mix = result["mixture"]
    close(mix["rmse_by_seed"], err, "Formal known-mixture RMSE")
    close(mix["zero_rmse"], baseline, "Realized known-mixture null RMSE")
    close(mix["limit"], ceiling, "Frozen known-mixture ceiling")
    gates = dict(fourth_original=bool(np.all(upper_4<=0.)),
                 fourth_expanded=bool(np.all(upper_8<=0.) and np.all(upper_8[:,3]<0.)),
                 physical_risk=bool(np.all(upper_risk[0]<=lock["physical_risk_margins"])),
                 mixture_two_seeds=bool(np.all(err<=ceiling)))
    require(gates == result["gates"] and all(gates.values()) == result["passed_statistical_screen"],
            "Independent formal statistical decision differs")
    return dict(passed=all(gates.values()), gates=gates, exact_bootstrap_indices=draws*n,
                bootstrap_resamples=draws, bootstrap_index_sha256=book.hexdigest(),
                ordinary_percentile=True, **{key:value.tolist() for key,value in bounds.items()})


def verify_moments(root, cfg, physical):
    """Recompute dictionary geometry, signed cumulants, Gram terms and folded tails."""
    panel = array(root/"moment-tail-diagnostics.npz")
    prior = read(CONFIG.with_name("tdcii-v191-step028-redo.json"))
    reference = runpy.run_path(str(S/"verify-tdcii-risk-development.py"))
    shape_model = reference["frozen_shape"]
    past = array(REDO/"physical.npz", "basis", "raw_basis", "scale")
    seed_order = cfg["physical"]["seed_order"]
    states = [array(REDO/"weights"/f"physical-B-{seed}.npz") for seed in seed_order]
    anchor = array(REDO/"weights/physical-anchor.npz")
    variables = np.asarray(prior["design"]["bounds"])
    lam = prior["dictionary"]["lambda_value"]
    opt = dict(cap=prior["dictionary"]["delta_limit"],
               residual_logit_limit=prior["post_screen"]["residual_logit_limit"])
    n, r = cfg["design"]["n"], cfg["design"]["r"]
    dictionaries, projections, tails = 64, 24, 8
    directions = dictionaries + projections + tails
    expected_shapes = dict(own_directions=(n,dictionaries,DIM), physical_k4=(n,directions),
                           physical_k6=(n,directions), candidate_k4=(n,2,directions),
                           candidate_k6=(n,2,directions), candidate_strength=(n,2,dictionaries),
                           candidate_displacement=(n,2), gram_cross=(n,2), gram_diag=(n,2),
                           gram_quadratic=(n,2), reference_inner_products=(n,2),
                           physical_tail=(n,tails,3), candidate_tail=(n,2,tails,3), dense_tail=(tails,3),
                           tail_refinement_abs=(n,tails,3), tail_cf_bound=(n,tails,2),
                           tail_gaussian_variance=(n,tails), empirical_tail_exceedances=(n,2,tails),
                           physical_contraction_error=(n,), gram_replay_error=(n,))
    for name, expected in expected_shapes.items():
        require(panel[name].shape == expected and np.isfinite(panel[name]).all(),
                f"Missing, incomplete or nonfinite high-order diagnostic {name}")
    np.testing.assert_array_equal(panel["theta"], physical["theta"])
    np.testing.assert_array_equal(panel["seeds"], seed_order)
    np.testing.assert_array_equal(panel["projection_directions"], physical["projection_directions"])
    np.testing.assert_array_equal(panel["direction_roles"],
                                  np.repeat(("independent_24","dictionary_64","fixed_tails_8"),(24,64,8)))
    np.testing.assert_array_equal(panel["empirical_law_order"],["G","P"])
    fixed = array(Path(cfg["diagnostics"]["fixed_tail_roles_source"]),
                  "white_directions", "tail_roles", "anchor_selection", "source_ids")
    tail_directions = fixed["white_directions"][fixed["tail_roles"]]
    np.testing.assert_array_equal(panel["tail_directions"], tail_directions)
    dense = np.array([ndtri(.975), ndtri(.995), 2*ndtr(-3.)])
    close(panel["dense_tail"], np.broadcast_to(dense,(tails,3)), "Analytic D folded tails",1e-12)
    historical_projections = (
        (A/"physical.npz","projection_directions"), (A/"special-target.npz","projection_directions"),
        (A/"special-neighbors.npz","projection_directions"), (B/"physical.npz","projection_directions"),
        (REDO/"physical.npz","white_directions"), (REDO/"screen-data.npz","directions"))
    new_projection = panel["projection_directions"]
    for history, key in historical_projections:
        old = array(history,key)[key]
        require(not np.any(np.abs(new_projection@old.T) >= 1-1e-10),
                f"Formal random projections reuse {history}")
    off_diag = ~np.eye(projections,dtype=bool)
    require(not np.any(np.abs(new_projection@new_projection.T)[off_diag]>=1-1e-10),
            "A formal random direction was duplicated up to sign")
    direct = (0, n//2, n-1)
    from tdcii_axis_tail import physical_tails
    from tdcii_budget_data import library
    from tdcii_domain_pairs import paired_observations

    batches, gram, ids, kernel, basis, instruments, _, _, _ = library(
        {"observation":prior["observations"]}, past["scale"], fixed["anchor_selection"])
    np.testing.assert_array_equal(ids, physical["source_ids"])
    np.testing.assert_array_equal(ids, fixed["source_ids"])
    np.testing.assert_array_equal(basis, past["basis"])
    direction = physical["direction"]
    pair_config = dict(
        design=dict(replicates=r, streams={"phase_and_noise":[cfg["streams"]["broad_pairs"]]},
                    component_tags=cfg["physical"]["source_and_component_tags"]),
        evaluation={"thresholds":{"mean_cov_abs":cfg["physical"]["covariance_tolerance"]}})
    tail_delta = 0.
    direct_delta = 0.
    observation_tolerance = cfg["physical"]["numerical_replay_tolerance"]
    observation_gap_by_law = np.zeros(2)
    stationary_gap = 0.
    foreground_gap = 0.
    full_excess = np.empty((n,2))
    tensor_scale = read(REDO/"fit-scales.json")["screening"]["tensor"]
    for i, center in enumerate(panel["theta"]):
        cov = physical["covariance"][i]
        transform = solve_triangular(np.linalg.cholesky(cov).T, basis, lower=False)
        axis = past["raw_basis"]@transform
        axis /= np.linalg.norm(axis,axis=1)[:,None]
        close(panel["own_directions"][i], axis,"Whitened nonorthogonal dictionary",1e-12)
        all_directions = np.vstack((new_projection, axis, tail_directions))
        delta = 2*(center-variables[:,0])/np.ptp(variables,axis=1)-1
        inner = axis @ all_directions.T
        gram4 = (axis@axis.T)**4
        truth_projection = physical["physical_k4"][i]
        truth_inner = physical["physical_b"][i]
        close(panel["physical_k4"][i,:projections], truth_projection, "Physical independent quartics")
        close(panel["physical_k4"][i,projections:-tails], -truth_inner, "Physical dictionary quartics")
        y = physical["obs"][i]
        implied_counts = (np.abs(y@transform@tail_directions.T)>3.).sum(axis=0)
        np.testing.assert_array_equal(panel["empirical_tail_exceedances"][i], implied_counts)
        for j, state in enumerate(states):
            displacement, _, weights, _ = shape_model(delta,np.zeros(10),anchor,state,opt)
            strength = 2*lam*displacement**4*weights
            close(panel["candidate_displacement"][i,j], displacement,"Frozen physical displacement")
            close(panel["candidate_strength"][i,j], strength,"Frozen physical strengths")
            close(panel["candidate_k4"][i,j], -strength@(inner**4), "All candidate projected quartics")
            close(panel["candidate_k6"][i,j], 8*displacement**2*(strength@(inner**6)),
                  "All candidate projected sixth cumulants")
            cross = strength@gram4@strength
            diagonal = strength@strength
            ref_cross = strength@truth_inner
            for name, expected in (("gram_quadratic",cross),("gram_diag",diagonal),
                                   ("gram_cross",cross-diagonal),("reference_inner_products",ref_cross)):
                close(panel[name][i,j],expected,f"Nonorthogonal tensor {name}")
            full_excess[i,j] = (cross-2*ref_cross)/tensor_scale**2
            q95, q99, survival = panel["candidate_tail"][i,j].T
            location = displacement*inner[:,-tails:].T
            width = np.sqrt(1-location**2)

            def survival_at(x):
                return ((1-lam)*2*ndtr(-x)
                        + lam*((ndtr((location-x[:,None])/width)
                                + ndtr((-location-x[:,None])/width))@weights))

            close(survival_at(q95),np.full(tails,.05),"Candidate folded 95% quantile",2e-12)
            close(survival_at(q99),np.full(tails,.01),"Candidate folded 99% quantile",2e-12)
            close(survival_at(np.full(tails,3.)),survival,"Candidate folded survival at 3",2e-12)
        if i in direct:
            own_cov, amplitudes, dc, log_derivative = kernel.evaluate(center,direction)
            close(own_cov,cov,"Physical sentinel covariance")
            rebuilt = paired_observations(batches,gram,ids,own_cov,amplitudes,dc,log_derivative,
                                          *instruments,center,direction,pair_config,i,0)
            archive_stationary = physical["stationary"][i]
            rebuild_stationary = rebuilt["components"].sum(axis=1)
            rebuild_observation = rebuilt["y"].reshape(r,2,DIM)
            archive_foreground = y - archive_stationary[:,None]
            # The component covariance roots can differ at roundoff across numerical
            # replays. The latent draw bytes still have to be identical.
            np.testing.assert_array_equal(rebuilt["hashes"][:,:5],physical["draw_hashes"][i,:,:5])
            close(rebuild_stationary,archive_stationary,"Sentinel stationary component",observation_tolerance)
            close(rebuild_observation,y,"Sentinel physical pair reconstruction",observation_tolerance)
            close(rebuilt["foreground"],archive_foreground,"Sentinel source sums",observation_tolerance)
            observation_gap_by_law = np.maximum(observation_gap_by_law,
                                                abs(rebuild_observation-y).max(axis=(0,2)))
            stationary_gap = max(stationary_gap,float(abs(rebuild_stationary-archive_stationary).max()))
            foreground_gap = max(foreground_gap,float(abs(rebuilt["foreground"]-archive_foreground).max()))
            pulled = transform@all_directions.T
            powers, projected_tail = np.zeros((2,directions)), []
            for band, cols, a, b in batches:
                p = amplitudes[band]*pulled[cols]
                magnitude = np.hypot(a@p, b@p)
                variance = magnitude**2/2
                powers[0] -= 1.5*(variance**2).sum(axis=0)
                powers[1] += 10*(variance**3).sum(axis=0)
                projected_tail.append(magnitude[:,-tails:])
            expected = np.stack((panel["physical_k4"][i],panel["physical_k6"][i]))
            close(powers,expected,"Independent source-by-source random-phase cumulants",2e-12)
            direct_delta = max(direct_delta,float(np.abs(powers-expected).max()))
            exact_tail = physical_tails(np.concatenate(projected_tail))
            for archived, field in (("physical_tail","values"),("tail_gaussian_variance","gaussian_variance"),
                                    ("tail_refinement_abs","refinement_abs")):
                close(panel[archived][i],exact_tail[field],"Physical phase folded tail replay",2e-11)
            close(panel["tail_cf_bound"][i], np.column_stack((exact_tail["truncation_bound"],
                  exact_tail["taylor_cdf_bound"])), "Phase-CDF truncation and Taylor bounds",1e-14)
            tail_delta = max(tail_delta,float(np.abs(panel["physical_tail"][i]-exact_tail["values"]).max()))
    close(physical["fourth"][:,:,3],full_excess,"Full fourth Gram tensor excess",1e-10)
    require(np.all(panel["tail_gaussian_variance"]>0) and np.all(panel["tail_cf_bound"]>=0)
            and np.all(panel["physical_tail"][...,0]<panel["physical_tail"][...,1])
            and np.all((panel["physical_tail"][...,2]>0)&(panel["physical_tail"][...,2]<1)),
            "Normalized physical folded tail constraints")
    receipt=read(root/"physical-receipt.json")["diagnostics"]
    require(receipt["tail_centers"]==n and receipt["moment_roles"]==[projections,dictionaries,tails]
            and receipt["sixth_and_tail_descriptive_only"], "Higher diagnostics scope")
    close(receipt["maximum_tail_refinement"],panel["tail_refinement_abs"].max(axis=(0,1)),
          "Physical tails numerical refinement receipt")
    counts = panel["empirical_tail_exceedances"].sum(axis=0)
    np.testing.assert_array_equal(receipt["empirical_tail_counts"],counts)
    return dict(centers=n, projected_directions=directions, candidate_seed_count=2,
                fixed_tail_directions=tails, direct_source_sentinel_centers=list(direct),
                sentinel_pairs_per_center=r, max_sentinel_projected_cumulant_error=direct_delta,
                max_sentinel_observation_gap_by_law=observation_gap_by_law.tolist(),
                max_sentinel_stationary_gap=stationary_gap, max_sentinel_foreground_gap=foreground_gap,
                sentinel_tolerance=observation_tolerance, sentinel_exact_latent_hashes=5*r*len(direct),
                max_sentinel_folded_tail_error=tail_delta,
                max_stored_tail_refinement=panel["tail_refinement_abs"].max(axis=(0,1)).tolist(),
                folded_exceedance_counts=counts.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--write-receipt", type=Path)
    parser.add_argument("--physical-only", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    root = args.verify_dir
    cfg, commit, digest, prerequisite = registration(args.config, root)
    physical, pinfo = verify_physical(root, cfg, digest)
    pinfo["high_order"] = verify_moments(root, cfg, physical)
    files = ("registration.json", "physical.npz", "physical-receipt.json", "physical-chunk-receipt.json",
             "moment-tail-diagnostics.npz")
    minfo, stats = None, None
    if not args.physical_only:
        mixture, minfo = verify_mixture(root, cfg, digest)
        stats = verify_statistics(root, cfg, digest, physical, mixture)
        files += ("mixture.npz", "mixture-receipt.json", "screening.json",
                  "screening-statistics.npz", "risk-and-tail-diagnostics.json")
    result = dict(passed=True, independent_admission=bool(stats and stats["passed"]),
                  protocol_commit=commit, protocol_sha256=digest, prerequisite=prerequisite,
                  physical=pinfo, mixture=minfo, statistics=stats, verifier_sha256=sha(Path(__file__)),
                  verified_file_sha256={name:sha(root/name) for name in files},
                  formal_02_9_generated=True, item_03_generated=False,
                  sampling=cfg["phase_policy"]["sampling"],
                  elapsed_seconds=perf_counter()-start,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                    (2**30 if sys.platform == "darwin" else 2**20))
    payload = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.write_receipt:
        path = args.write_receipt
        pending = path.with_name("."+path.name+".tmp")
        pending.write_text(payload)
        pending.replace(path)
    print(payload,end="")


if __name__ == "__main__":
    main()
