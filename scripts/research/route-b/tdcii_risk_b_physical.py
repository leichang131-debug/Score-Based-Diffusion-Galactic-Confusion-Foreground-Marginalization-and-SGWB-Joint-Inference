"""Create only the independent Development B physical cohort at the locked design."""

import platform
import resource
import runpy
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from tdcii_budget_data import C, S, DIM, archive, aunit, library, read, require, sha
from tdcii_dictionary_inputs import HASH_KEYS, historical_hashes
from tdcii_dictionary_training import training_config
from tdcii_domain_pairs import _array_hash
from tdcii_risk_physical import (
    FrozenModels, FOURTH, HISTORY_CFG, INITIAL_028, OBSERVATION_HASH_COLUMN,
    PAIR_LABELS, PARENT, RISK_LABELS, _check_unique_panels, _generate_one,
    atomic_json, atomic_npz,
)

A_CONFIG = C/"tdcii-v191-step028-risk-calibration.json"
A_FILES = ("physical.npz","special-target.npz","special-neighbors.npz")


def _panel_identity(root, data, identity):
    require(data["stage"]=="development-B" and data["development_B_generated"]
            and not any(data[key] for key in ("formal_029_generated","step03_generated","reserved_streams_opened")),
            "Refusing physical evidence from another phase")
    require(all(data[key]==value for key,value in identity.items()),
            "Development B physical receipt differs from locked protocol or implementation")
    for name,checksum in data["artifacts_sha256"].items():
        require(sha(root/name)==checksum,f"Changed finalized B physical artifact {name}")


def _historical(earlier, redo, prior, stage, ids, scale, history_cfg, loader):
    """Collect existing hashes. No fresh A realization enters the B diagnostic."""
    seen = historical_hashes(archive(INITIAL_028),prior,stage,ids,
                             loader["historical_observations"](history_cfg,scale))
    for column,key in enumerate(OBSERVATION_HASH_COLUMN):
        seen[key].update(redo["draw_hashes"][column].ravel())
    for column,key in enumerate(("observation","foreground")):
        seen[key].update(redo["observation_hashes"][column].ravel())
    seen["stationary"].update(redo["draw_hashes"][5].ravel())
    seen["observation_scaled"].update(redo["observation_scaled_hashes"].ravel())
    centers = []
    a_digest_count = {name:0 for name in HASH_KEYS}
    for name in A_FILES:
        with np.load(earlier/name,allow_pickle=False) as f:
            centers.append(f["theta"])
            hashes = f["draw_hashes"]
            for column,key in enumerate(OBSERVATION_HASH_COLUMN):
                past = set(hashes[...,column].ravel())
                seen[key].update(past)
                a_digest_count[key] += len(past)
            for key in ("foreground","stationary","observation","observation_scaled"):
                past = set(f[f"{key}_hashes"].ravel())
                seen[key].update(past)
                a_digest_count[key] += len(past)
    seen_standard = set().union(*(seen[key] for key in OBSERVATION_HASH_COLUMN[:3]))
    return seen, seen_standard, np.vstack(centers), a_digest_count


def _numeric_probes(out, theta, model, indices, opts, numeric):
    """Keep y fixed and compare raw log-density derivatives at both old steps."""
    steps = np.asarray(numeric["fd_steps"])
    rows = []
    for i in indices:
        point = theta[i]
        y = out["obs"][i].reshape(-1,DIM)
        d = model.direction[0]
        fd = np.stack([
            (model.clean_log_likelihood(y,point+h*d)-model.clean_log_likelihood(y,point-h*d))/(2*h)
            for h in steps
        ])
        score = np.concatenate((out["base_score"][i,...,None],out["candidate_score"][i]),axis=-1)
        rows.append(fd.reshape((len(steps),*score.shape)))
        require(np.max(abs(fd-score.reshape(-1,3)))<=opts["numerical_score_tolerance"],
                f"Fixed-observation numerical audit fails at B center {i}")
    probe = np.stack(rows)
    truth = np.concatenate((out["base_score"][indices,...,None],out["candidate_score"][indices]),axis=-1)
    err = np.max(abs(probe-truth[:,None]),axis=(0,2,3,4))
    return dict(fd_center_index=indices,fd_steps=steps,fd_score=probe,fd_max_abs_by_step=err)


def generate_physical(root,cfg,protocol_sha256):
    """Build B in resumable whole-center chunks with disjoint locked randomness."""
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    a = read(A_CONFIG)
    opts = cfg["physical"]
    earlier = Path(cfg["development_a"])
    nomination = read(earlier/"development-b-nomination.json")
    status = read(earlier/"decision.json")
    n,size = cfg["design"]["n"],cfg["design"]["r"]
    streams = cfg["streams"]
    require(cfg["design"]==nomination["design"] and cfg["design"]["method"]=="percentile"
            and (n,size)==(512,32) and n*size==cfg["design"]["cost_pairs"],
            "B must retain the Development A nominated physical design")
    require(status["eligible_for_development_B"] and status["development_B_design_nomination"]==cfg["design"]
            and not status["development_B_executed"] and not status["formal_02_9_executed"]
            and not status["reserved_item_03_opened"],"Invalid A handoff")
    require(streams==a["streams"]["B"]==nomination["reserved_B_namespaces"],
            "B stream does not match preregistration")
    forbidden = set(a["streams"]["A"].values()) | set(a["streams"]["formal_02_9"].values())
    forbidden |= set(a["phase_policy"]["reserved_item_03_and_later"])
    require(not set(streams.values()) & forbidden,"B overlaps a sealed or development A namespace")
    require(all(nomination["sampling"].values()),"Inherited sampling pauses must remain active")
    require(len(set(streams.values()))==len(streams),"B stream namespaces must be disjoint")
    identity = dict(protocol_sha256=protocol_sha256,code_sha256=sha(Path(__file__)),
                    physical_engine_sha256=sha(S/"tdcii_risk_physical.py"),pilot_A_panel_sha256=sha(earlier/"physical.npz"))
    receiptpath = root/"physical-receipt.json"
    if receiptpath.exists():
        receipt = read(receiptpath)
        _panel_identity(root,receipt,identity)
        return receipt
    chunks=root/".physical-chunks"
    chunks.mkdir(exist_ok=True)
    identitypath=chunks/"identity.json"
    if identitypath.exists():
        require(read(identitypath)==identity,"A different B protocol or implementation made these chunks")
    else:
        atomic_json(identitypath,identity)

    start=perf_counter()
    reg=read(cfg["previous_config"])
    redo_path=Path(cfg["previous_redo"])
    redo=archive(redo_path/"physical.npz")
    stage=archive(redo_path/"screen-data.npz")
    prior=archive(PARENT)
    scale=prior["fixed_scale"]
    require(nomination["prior_fraction_interval"]==reg["design"]["base_quantiles"],
            "Frozen prior population changed")
    lib_start=perf_counter()
    batches,gram,ids,kernel,basis,instruments,_,caches,closure=library(
        dict(observation=reg["observations"]),scale,prior["anchor_selection"])
    library_seconds=perf_counter()-lib_start
    np.testing.assert_array_equal(ids,prior["source_ids"])
    np.testing.assert_array_equal(ids,redo["source_ids"])
    np.testing.assert_array_equal(scale,redo["scale"])
    np.testing.assert_array_equal(basis,redo["basis"])
    require(len(ids)==opts["source_count"] and read(redo_path/"screen.json")["selected_rank"]==64,
            "Frozen source count or dictionary changed")
    seeds=tuple(reg["streams"]["initialization"])
    require(tuple(opts["seed_order"])==seeds,"Frozen B seed order")
    direction=redo["directions"][1:2]
    expected=np.zeros((1,10))
    expected[0,[0,6]]=1.6,-2.35
    np.testing.assert_allclose(direction,expected,atol=1e-15,rtol=0.)
    states=tuple(archive(redo_path/"weights"/f"physical-B-{seed}.npz") for seed in seeds)
    anchor=archive(redo_path/"weights/physical-anchor.npz")
    model=FrozenModels(reg,kernel,basis,redo["raw_basis"],scale,direction,seeds,states,
                       anchor,training_config(reg,"physical"))
    np.testing.assert_array_equal(model.templates,stage["templates_raw"][:64])
    saved_scales=read(redo_path/"fit-scales.json")["screening"]
    scales=np.array([saved_scales[name] for name in FOURTH])
    projection=aunit(np.random.default_rng(streams["projection"]).standard_normal(
        (opts["independent_projections"],DIM)))
    bounds=np.array(reg["design"]["bounds"])
    widths=np.ptp(bounds,axis=1)
    uniform=np.random.default_rng(streams["broad_centers"]).uniform(
        *nomination["prior_fraction_interval"],(n,len(bounds)))
    theta=bounds[:,0]+uniform*widths
    loader=runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    history_cfg=read(HISTORY_CFG)
    _,_,parameter_history=loader["parameter_history"](history_cfg,theta)
    history,old_standard,old_A,digests_A=_historical(earlier,redo,prior,stage,ids,scale,history_cfg,loader)
    for name,parameters in (("development_A",old_A),("redo",redo["theta"]),("02_7",prior["theta"])):
        distance=cKDTree(parameters/widths).query(theta/widths,p=np.inf)[0].min()
        require(distance>opts["near_duplicate_prior_fraction"],f"B parameter repeated from {name}")
        parameter_history[f"min_to_{name}"]=float(distance)
    for name in A_FILES:
        with np.load(earlier/name,allow_pickle=False) as f:
            matches=np.all(projection[:,None,:]==f["projection_directions"][None,:,:],axis=2)
            require(not matches.any(),"Development B reused a Development A projection")
    del redo,prior,stage,old_A

    manifest=[]
    rows=[]
    center_counts = 0
    for i,point in enumerate(theta):
        filename=chunks/f"broad-{i:03d}.npz"
        chunk_receipt=filename.with_suffix(".json")
        metadata=dict(index=i,seed=streams["broad_pairs"],pairs=size)
        if chunk_receipt.exists():
            entry=read(chunk_receipt)
            require(all(entry[k]==v for k,v in metadata.items()) and sha(filename)==entry["sha256"],
                    f"Changed B physical checkpoint {i}")
            arrays=archive(filename)
            np.testing.assert_array_equal(arrays["theta"],point)
        else:
            tick=perf_counter()
            arrays=_generate_one(point,i,size,streams["broad_pairs"],model,batches,gram,ids,
                                 instruments,caches,projection,scales,cfg,reg["numeric"],"broad")
            atomic_npz(filename,**arrays)
            entry=dict(**metadata,seconds=perf_counter()-tick,sha256=sha(filename))
            atomic_json(chunk_receipt,entry)
            center_counts+=1
        manifest.append(entry)
        rows.append(arrays)
        if (i+1)%32==0 or i+1==n:
            print(f"Development B physical {i+1}/{n} centers ({size} pairs each)",flush=True)
    out={key:np.stack([row[key] for row in rows]) for key in rows[0]}
    del rows
    require(out["physical"].shape==(n,size,2,3) and out["fourth"].shape==(n,2,4),
            "B physical and fourth-order range")
    overlap=_check_unique_panels([out],history)
    combined=set(out["draw_hashes"][...,:3].ravel())
    require(not combined & old_standard,"An instrument draw overlaps a historical component")
    numeric_count=opts.get("fd_audit_centers",16)
    probe_index=np.linspace(0,n-1,numeric_count,dtype=int)
    numeric=_numeric_probes(out,theta,model,probe_index,opts,reg["numeric"])
    atomic_npz(root/"physical.npz",**out,**numeric,source_ids=ids,coordinate_scale=scale,scale=scale,
               basis=basis,direction=direction,projection_directions=projection,pair_labels=PAIR_LABELS,
               risk_labels=RISK_LABELS,fourth_labels=FOURTH,draw_hash_columns=OBSERVATION_HASH_COLUMN,seeds=seeds)
    atomic_json(root/"physical-chunk-receipt.json",dict(**identity,chunks=manifest))
    files=("physical.npz","physical-chunk-receipt.json")
    receipt=dict(stage="development-B",**identity,artifacts_sha256={f:sha(root/f) for f in files},
                 panel_sha256=sha(root/"physical.npz"),center_counts=[n],pairs_per_center=[size],
                 source_count=len(ids),ordered_source_sha256=_array_hash(ids,"<i8"),
                 closure=dict(source=closure[0],gram=closure[1],
                              covariance=float(out["covariance_closure"].max()),
                              tensor=float(out["tensor_closure"].max()),
                              teacher_replay=float(out["teacher_replay_error"].max())),
                 fixed_y_derivative_audit=dict(centers=probe_index.tolist(),
                                               max_abs_error_by_step=numeric["fd_max_abs_by_step"].tolist(),
                                               steps=numeric["fd_steps"].tolist()),
                 parameter_history=parameter_history,duplicate_checks=overlap,
                 development_A_unique_draws_compared=digests_A,library_seconds=library_seconds,
                 run_seconds=perf_counter()-start,
                 center_compute_seconds={"broad":float(sum(entry["seconds"] for entry in manifest))},
                 newly_computed_chunks_this_invocation=center_counts,platform=platform.platform(),
                 numpy=np.__version__,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                     (2**30 if sys.platform=="darwin" else 2**20),
                 development_B_generated=True,formal_029_generated=False,step03_generated=False,
                 reserved_streams_opened=False)
    atomic_json(receiptpath,receipt)
    return receipt
