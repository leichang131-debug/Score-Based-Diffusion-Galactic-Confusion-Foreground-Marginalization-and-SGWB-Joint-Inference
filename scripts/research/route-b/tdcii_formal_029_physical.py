"""Only the signed-off formal 02.9 physical cohort and diagnostics."""

import platform
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree

from tdcii_axis_diagnostics import gaussian_mixture_tails
from tdcii_axis_tail import physical_tails
from tdcii_budget_data import C, DIM, S, archive, aunit, library, read, require, sha
from tdcii_dictionary_fit import geometry, moment_fields
from tdcii_dictionary_inputs import HASH_KEYS
from tdcii_dictionary_training import chart, training_config
from tdcii_domain_pairs import _array_hash
from tdcii_risk_b_physical import A_CONFIG, A_FILES, _historical, _numeric_probes
from tdcii_risk_physical import (
    FOURTH, HISTORY_CFG, OBSERVATION_HASH_COLUMN, PAIR_LABELS, PARENT, RISK_LABELS,
    FrozenModels, _check_unique_panels, _generate_one, atomic_json, atomic_npz,
)

CONFIG = C/"tdcii-v191-step029-formal.json"
PHYSICAL_FILES = ("physical.npz","moment-tail-diagnostics.npz","physical-chunk-receipt.json")
MODEL_RANK = 64
DIAGNOSTIC_KEYS = (
    "own_directions","physical_k4","physical_k6","candidate_k4","candidate_k6",
    "candidate_strength","candidate_displacement","gram_cross","gram_quadratic","gram_diag",
    "reference_inner_products","physical_tail","candidate_tail","tail_refinement_abs","tail_cf_bound",
    "tail_gaussian_variance","empirical_tail_exceedances","physical_contraction_error",
    "gram_replay_error",
)


def _locked(root,cfg,protocol_sha256):
    revision=subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    require(revision and subprocess.check_output(["git","show",f"{revision}:{CONFIG}"])==CONFIG.read_bytes()
            and sha(CONFIG)==protocol_sha256 and read(CONFIG)==cfg,
            "Formal protocol is not the registered commit and working input")
    require(subprocess.run(["git","merge-base","--is-ancestor",revision,"refs/remotes/origin/main"],
             check=False).returncode==0,"Formal protocol must be present in GitHub main ancestry")
    opened=read(root/"registration.json")
    require(opened["protocol_sha256"]==protocol_sha256 and opened["protocol_commit"]==revision
            and opened.get("active_stream")=="formal_02_9","Formal 02.9 registration missing or altered")
    require(cfg["phase_policy"]["allow_generation"]==["formal_02_9"] and
            all(cfg["phase_policy"]["sampling"].values()),"Only formal 02.9 is executable")
    require(not opened.get("reserved_item_03_opened",False),"Item 03 remains sealed")
    a,b=Path(cfg["development_a"]),Path(cfg["development_b"])
    lock=read(b/"formal-029-sample-lock.json")
    completed=read(b/"decision.json")
    verifier=read(b/"independent-verification.json")
    require(completed["eligible_for_formal_02_9"] and verifier["independent_admission"]
            and completed["formal_sample_size_lock"]==lock and not lock["executed"]
            and not completed["formal_02_9_stream_opened"] and not completed["reserved_item_03_opened"],
            "Signed Development B handoff is absent or inconsistent")
    for path,digest in lock["prerequisite_file_sha256"].items():
        require(sha(b/path)==digest,f"Development B handoff input differs: {path}")
    for path,digest in lock["pinned_inputs_sha256"].items():
        require(sha(path)==digest,f"Frozen model differs: {path}")
    design=cfg["design"]
    require((design["n"],design["r"],design["method"],design["mixture_centers"])
            ==(lock["physical_centers"],lock["physical_pairs_per_center"],lock["risk_interval"],
               lock["mixture_centers"])==(512,32,"percentile",64),"Changed signed design")
    orig=read(A_CONFIG)
    streams=cfg["streams"]
    require(streams==lock["formal_streams"]==orig["streams"]["formal_02_9"]
            and len(set(streams.values()))==len(streams),"Changed formal random streams")
    forbidden=set(orig["streams"]["A"].values())|set(orig["streams"]["B"].values())
    require(cfg["sealed_streams"]["item_03_and_later"]==orig["phase_policy"]["reserved_item_03_and_later"],
            "Changed item 03 reserve declaration")
    forbidden.update(cfg["sealed_streams"]["item_03_and_later"])
    require(not (forbidden & set(streams.values())),"A phase stream overlaps a sealed namespace")
    return a,b,lock


def _extend_history(seen,path):
    """Check complete observational, source-phase and stationary fingerprints."""
    additions={}
    with np.load(path,allow_pickle=False) as old:
        theta=old["theta"]
        previous_projection=old["projection_directions"]
        hashes=old["draw_hashes"]
        for j,key in enumerate(OBSERVATION_HASH_COLUMN):
            values=set(hashes[...,j].ravel())
            seen[key].update(values)
            additions[key]=len(values)
        for key in ("foreground","stationary","observation","observation_scaled"):
            values=set(old[f"{key}_hashes"].ravel())
            seen[key].update(values)
            additions[key]=len(values)
    return theta,previous_projection,additions


def _separate_axes(new,old,label,tolerance=1e-10):
    old=np.asarray(old)
    require(not (np.abs(new@old.T)>1.-tolerance).any(),
            f"Formal random projection duplicates {label}")


def _projected_phase_cumulants(batches,transform,amp,directions,tail_roles):
    """Continuous random phase labels and the 8 amplitude inputs to the CDF."""
    pull=transform@directions.T
    k4=np.zeros(len(directions))
    k6=np.zeros(len(directions))
    for_tail=[]
    for band,support,a,b in batches:
        v=amp[band]*pull[support]
        u,w=a@v,b@v
        s=(u*u+w*w)/2.
        k4-=1.5*np.einsum("ij,ij->j",s,s)
        k6+=10.*np.einsum("ij,ij,ij->j",s,s,s)
        for_tail.append(np.sqrt(2.*s[:,tail_roles]))
    return k4,k6,np.concatenate(for_tail)


def _higher(points,model,batches,amp,independent,tail,row,scales,tolerance):
    cov=row["covariance"]
    chol=np.linalg.cholesky(cov)
    transform=solve_triangular(chol.T,model.basis,lower=False)
    u,_=geometry(model.templates,cov,model.basis)
    dirs=np.vstack((independent,u,tail))
    tail_ids=np.arange(len(dirs)-len(tail),len(dirs))
    fourth,sixth,tail_inputs=_projected_phase_cumulants(batches,transform,amp,dirs,tail_ids)
    physical_tail=physical_tails(tail_inputs)
    errors=max(np.max(np.abs(row["physical_k4"]-fourth[:len(independent)])),
               np.max(np.abs(row["physical_b"]+fourth[len(independent):-len(tail)])))
    require(errors<=tolerance,"Exact pair-space tensor and direct source contractions differ")
    q=chart(model.cfg,points)[None]
    models=[moment_fields(state,model.anchor,model.fit_opt,u,q,dirs,tail_directions=tail)
            for state in model.states]
    strength=np.stack([candidate["a"] for candidate in models])
    G=np.square(np.square(u@u.T))
    gram_q=np.einsum("bi,ij,bj->b",strength,G,strength)
    gram_diag=np.einsum("bi,bi->b",strength,strength)
    inner=strength@row["physical_b"]
    tensor_replay=np.max(np.abs((gram_q-2.*inner)/scales[-1]**2-row["fourth"][:,-1]))
    require(tensor_replay<=tolerance,"Formal nonorthogonal Gram contraction differs from test input")
    excess=np.sum(np.abs(row["obs"]@transform@tail.T)>3.,axis=0)
    return dict(own_directions=u,physical_k4=fourth,physical_k6=sixth,
                candidate_k4=np.stack([m["k4"] for m in models]),
                candidate_k6=np.stack([m["k6"] for m in models]),
                candidate_strength=strength,
                candidate_displacement=np.array([m["delta"] for m in models]),
                gram_cross=gram_q-gram_diag,gram_quadratic=gram_q,
                gram_diag=gram_diag,reference_inner_products=inner,
                physical_tail=physical_tail["values"],
                candidate_tail=np.stack([m["tails"] for m in models]),
                tail_refinement_abs=physical_tail["refinement_abs"],
                tail_cf_bound=np.column_stack((physical_tail["truncation_bound"],
                                              physical_tail["taylor_cdf_bound"])),
                tail_gaussian_variance=physical_tail["gaussian_variance"],
                empirical_tail_exceedances=excess,physical_contraction_error=errors,
                gram_replay_error=tensor_replay)


def generate_physical(root,cfg,protocol_sha256):
    """Generate the registered formal holdout and per-center diagnostics once."""
    root=Path(root)
    a,b,lock=_locked(root,cfg,protocol_sha256)
    previous=Path(cfg["previous_redo"])
    n,r=cfg["design"]["n"],cfg["design"]["r"]
    keys=cfg["streams"]
    opts=cfg["physical"]
    identity=dict(protocol_sha256=protocol_sha256,code_sha256=sha(Path(__file__)),
                  physical_engine_sha256=sha(S/"tdcii_risk_physical.py"),
                  pilot_A_panel_sha256=sha(a/"physical.npz"),pilot_B_panel_sha256=sha(b/"physical.npz"),
                  sample_lock_sha256=sha(b/"formal-029-sample-lock.json"))
    receipt_path=root/"physical-receipt.json"
    if receipt_path.exists():
        receipt=read(receipt_path)
        require(all(receipt[k]==v for k,v in identity.items()) and receipt["formal_029_generated"]
                and not receipt["step03_generated"],"A different protocol made the final physical receipt")
        require(set(receipt["artifacts_sha256"])==set(PHYSICAL_FILES),"Incomplete physical receipt")
        for name,checksum in receipt["artifacts_sha256"].items():
            require(sha(root/name)==checksum,f"Changed finalized formal physical artifact {name}")
        return receipt
    chunks=root/".physical-chunks"
    chunks.mkdir(exist_ok=True)
    stamp=chunks/"identity.json"
    if stamp.exists():
        require(read(stamp)==identity,"A different formal protocol or implementation made these chunks")
    else:
        atomic_json(stamp,identity)

    start=perf_counter()
    reg=read(cfg["previous_config"])
    old=archive(previous/"physical.npz")
    stage=archive(previous/"screen-data.npz")
    prior=archive(PARENT)
    history_cfg=read(HISTORY_CFG)
    scale=prior["fixed_scale"]
    lib_start=perf_counter()
    batches,gram,ids,kernel,basis,instruments,_,caches,closure=library(
        dict(observation=reg["observations"]),scale,prior["anchor_selection"])
    library_seconds=perf_counter()-lib_start
    np.testing.assert_array_equal(ids,prior["source_ids"])
    np.testing.assert_array_equal(ids,old["source_ids"])
    np.testing.assert_array_equal(scale,old["scale"])
    np.testing.assert_array_equal(basis,old["basis"])
    require(len(ids)==opts["source_count"] and read(previous/"screen.json")["selected_rank"]==MODEL_RANK,
            "The formal catalogue or dictionary differs from the signed specification")
    seeds=tuple(reg["streams"]["initialization"])
    require(tuple(opts["seed_order"])==seeds,"Frozen seed order")
    direction=old["directions"][1:2]
    expected=np.zeros((1,10))
    expected[0,[0,6]]=1.6,-2.35
    np.testing.assert_allclose(direction,expected,atol=1e-15,rtol=0.)
    states=tuple(archive(previous/"weights"/f"physical-B-{seed}.npz") for seed in seeds)
    anchor=archive(previous/"weights/physical-anchor.npz")
    model=FrozenModels(reg,kernel,basis,old["raw_basis"],scale,direction,seeds,states,
                       anchor,training_config(reg,"physical"))
    np.testing.assert_array_equal(model.templates,stage["templates_raw"][:MODEL_RANK])
    saved_scales=read(previous/"fit-scales.json")["screening"]
    scales=np.array([saved_scales[name] for name in FOURTH])
    bounds=np.array(reg["design"]["bounds"])
    widths=np.ptp(bounds,axis=1)
    require(lock["prior_fraction_interval"]==reg["design"]["base_quantiles"]==opts["prior_fraction_interval"],
            "Frozen physical prior population changed")
    loader=runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    history,_,old_a,a_digest_count=_historical(a,old,prior,stage,ids,scale,history_cfg,loader)
    old_b,b_projection,b_digest_count=_extend_history(history,b/"physical.npz")
    old_standard=set().union(*(history[key] for key in OBSERVATION_HASH_COLUMN[:3]))

    projection=aunit(np.random.default_rng(keys["projection"]).standard_normal((opts["independent_projections"],DIM)))
    theta=bounds[:,0]+np.random.default_rng(keys["broad_centers"]).uniform(
        *lock["prior_fraction_interval"],(n,len(bounds)))*widths
    tails=prior["white_directions"][prior["tail_roles"]]
    require(projection.shape==(24,DIM) and tails.shape==(8,DIM)
            and Path(cfg["diagnostics"]["fixed_tail_roles_source"])==PARENT
            and cfg["diagnostics"]["tail_evaluation_centers"]==n
            and cfg["diagnostics"]["own_axes"]==MODEL_RANK,
            "Independent projection or fixed tail role registration changed")
    _separate_axes(projection,b_projection,"development B projections")
    _separate_axes(projection,stage["directions"],"dictionary training and tune projection")
    _separate_axes(projection,old["white_directions"],"previous redo projections")
    _separate_axes(projection,prior["white_directions"],"02.7 projections")
    for path in A_FILES:
        with np.load(a/path,allow_pickle=False) as f:
            _separate_axes(projection,f["projection_directions"],path)

    _,_,parameter_history=loader["parameter_history"](history_cfg,theta)
    for name,past in (("development_A",old_a),("development_B",old_b),("redo",old["theta"]),
                      ("02_7",prior["theta"])):
        distance=cKDTree(past/widths).query(theta/widths,p=np.inf)[0].min()
        require(distance>opts["near_duplicate_prior_fraction"],f"Formal parameter overlaps {name}")
        parameter_history[f"min_to_{name}"]=float(distance)
    require(parameter_history["min_between_new"]>opts["near_duplicate_prior_fraction"],
            "Repeated formal parameter center")
    del old,old_a,old_b,stage,prior
    tolerance=reg["numeric"]["normalized_moment_abs"]
    manifest=[]
    rows=[]
    computed=0
    for i,point in enumerate(theta):
        name=chunks/f"broad-{i:03d}.npz"
        record=name.with_suffix(".json")
        metadata=dict(index=i,seed=keys["broad_pairs"],pairs=r)
        if record.exists():
            entry=read(record)
            require(all(entry[k]==v for k,v in metadata.items()) and sha(name)==entry["sha256"],
                    f"Changed formal physical checkpoint {i}")
            data=archive(name)
            np.testing.assert_array_equal(data["theta"],point)
        else:
            tick=perf_counter()
            data=_generate_one(point,i,r,keys["broad_pairs"],model,batches,gram,ids,
                               instruments,caches,projection,scales,cfg,reg["numeric"],"broad")
            amp=model.prepare(point)[1]
            data.update(_higher(point,model,batches,amp,projection,tails,data,scales,tolerance))
            atomic_npz(name,**data)
            entry=dict(**metadata,seconds=perf_counter()-tick,sha256=sha(name))
            atomic_json(record,entry)
            computed+=1
        manifest.append(entry)
        rows.append(data)
        if (i+1)%32==0 or i+1==n:
            print(f"Formal 02.9 physical {i+1}/{n} centers ({r} paired realizations each)",flush=True)

    main={k:np.stack([v[k] for v in rows]) for k in rows[0] if k not in DIAGNOSTIC_KEYS}
    diag={k:np.stack([v[k] for v in rows]) for k in DIAGNOSTIC_KEYS}
    del rows
    require(main["physical"].shape==(n,r,2,3) and main["fourth"].shape==(n,2,4),
            "Formal physical and fourth-order row count")
    require(np.all((diag["empirical_tail_exceedances"]>=0)&(diag["empirical_tail_exceedances"]<=r)),
            "Invalid empirical tail row counts")
    for key in DIAGNOSTIC_KEYS:
        require(np.isfinite(diag[key]).all(),f"Nonfinite formal diagnostics {key}")
    overlap=_check_unique_panels([main],history)
    require(not set(main["draw_hashes"][...,:3].ravel())&old_standard,
            "A formal instrument draw overlaps another cohort")
    indices=np.linspace(0,n-1,opts["fd_audit_centers"],dtype=int)
    numeric=_numeric_probes(main,theta,model,indices,opts,reg["numeric"])
    atomic_npz(root/"physical.npz",**main,**numeric,source_ids=ids,scale=scale,coordinate_scale=scale,
               basis=basis,direction=direction,projection_directions=projection,pair_labels=PAIR_LABELS,
               risk_labels=RISK_LABELS,fourth_labels=FOURTH,draw_hash_columns=OBSERVATION_HASH_COLUMN,seeds=seeds)
    dense_tail=gaussian_mixture_tails(np.zeros(1),np.ones(1),np.ones(1),
                            history_cfg["evaluation"]["thresholds"]["tail_mixture_root_abs"])
    roles=np.repeat(("independent_24","dictionary_64","fixed_tails_8"),(24,MODEL_RANK,8))
    atomic_npz(root/"moment-tail-diagnostics.npz",**diag,theta=theta,projection_directions=projection,
               tail_directions=tails,dense_tail=np.tile(dense_tail,(len(tails),1)),
               direction_roles=roles,seeds=seeds,empirical_law_order=PAIR_LABELS,
               tail_columns=("folded_q95","folded_q99","p_abs_gt_3"))
    atomic_json(root/"physical-chunk-receipt.json",dict(**identity,chunks=manifest))
    receipt=dict(stage="formal-02.9",**identity,artifacts_sha256={f:sha(root/f) for f in PHYSICAL_FILES},
                 panel_sha256=sha(root/"physical.npz"),center_counts=[n],pairs_per_center=[r],
                 source_count=len(ids),ordered_source_sha256=_array_hash(ids,"<i8"),
                 closure=dict(source=closure[0],gram=closure[1],covariance=float(main["covariance_closure"].max()),
                              tensor=float(main["tensor_closure"].max()),
                              teacher_replay=float(main["teacher_replay_error"].max())),
                 fixed_y_derivative_audit=dict(centers=indices.tolist(),
                                               max_abs_error_by_step=numeric["fd_max_abs_by_step"].tolist(),
                                               steps=numeric["fd_steps"].tolist()),
                 diagnostics=dict(moment_roles=[24,MODEL_RANK,8],tail_centers=n,
                                  reference_tail_integration="Gil-Pelaez folded CDF, Gaussian stationary term and independent uniform phases",
                                  tail_estimates_use_marginalized_law=True,gauss_legendre_nodes=[96,192],
                                  maximum_tail_refinement=diag["tail_refinement_abs"].max(axis=(0,1)).tolist(),
                                  maximum_tail_cdf_analytic_bounds=diag["tail_cf_bound"].max(axis=(0,1)).tolist(),
                                  minimum_stationary_tail_variance=float(diag["tail_gaussian_variance"].min()),
                                  projected_fourth_closure_max=float(diag["physical_contraction_error"].max()),
                                  nonorthogonal_gram_replay_max=float(diag["gram_replay_error"].max()),
                                  empirical_tail_counts=diag["empirical_tail_exceedances"].sum(axis=0).tolist(),
                                  sixth_and_tail_descriptive_only=True),
                 parameter_history=parameter_history,duplicate_checks=overlap,
                 development_A_unique_draws_compared=a_digest_count,
                 development_B_unique_draws_compared=b_digest_count,
                 library_seconds=library_seconds,run_seconds=perf_counter()-start,
                 center_compute_seconds={"broad":float(sum(entry["seconds"] for entry in manifest))},
                 newly_computed_chunks_this_invocation=computed,platform=platform.platform(),
                 numpy=np.__version__,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                     (2**30 if sys.platform=="darwin" else 2**20),
                 development_B_generated=False,formal_029_generated=True,formal_02_9_stream_opened=True,
                 step03_generated=False,reserved_streams_opened=False)
    atomic_json(receipt_path,receipt)
    return receipt
