"""Produce the frozen item 03 TDC II extrapolation ensemble in atomic center chunks."""

import math
from pathlib import Path
import platform
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree

from tdcii_budget_data import C, DIM, R, S, archive, contractions, library, read, require, sha
from tdcii_budget_model import fixed_whitening
from tdcii_dictionary_fit import evaluate, geometry, moment_fields
from tdcii_dictionary_inputs import HASH_KEYS, archive_hashes
from tdcii_dictionary_training import chart, training_config
from tdcii_domain_design import stencil
from tdcii_domain_pairs import _array_hash, paired_observations
from tdcii_explicit_density import ExplicitDensity
from tdcii_formal_029_physical import _extend_history, _separate_axes
from tdcii_pressure_0210_physical import _checkpoint
from tdcii_risk_b_physical import _historical
from tdcii_risk_physical import (
    FOURTH, HISTORY_CFG, OBSERVATION_HASH_COLUMN, PAIR_LABELS, PARENT, RISK_LABELS,
    FrozenModels, _check_unique_panels, _fourth, atomic_json, atomic_npz,
)

CONFIG = C / "tdcii-v191-step03.json"
FORMAL_029 = C / "tdcii-v191-step029-formal.json"
FORMAL_PRESSURE = R / "v191-step0210-pressure"
ROOT = 2612691904
SEALED = 2612691905
ARTIFACTS = ("physical.npz", "moment-diagnostics.npz", "physical-chunk-receipt.json")
MOMENTS = (
    "own_directions", "physical_k4_all", "physical_k6", "candidate_k4", "candidate_k6",
    "candidate_strength", "candidate_displacement", "gram_cross", "gram_quadratic", "gram_diag",
    "reference_inner_products", "empirical_tail_exceedances", "physical_contraction_error",
    "gram_replay_error",
)


def _lock(root, cfg, protocol_sha256, pressure_payload):
    """Reject changed code, ancestry, data and phase flags before drawing a center."""
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(CONFIG)], text=True).strip()
    require(revision and subprocess.check_output(
            ["git", "show", f"{revision}:{CONFIG}"]) == CONFIG.read_bytes()
            and sha(CONFIG) == protocol_sha256 and read(CONFIG) == cfg,
            "Item 03 config differs from its committed protocol")
    require(subprocess.run(["git", "merge-base", "--is-ancestor", revision, "refs/remotes/origin/main"],
                           check=False).returncode == 0, "Item 03 protocol is not on GitHub main")
    registration = read(root / "registration.json")
    require(registration["protocol_commit"] == revision and registration["protocol_sha256"] == protocol_sha256
            and registration.get("item_04_opened", False) is False, "Incorrect item 03 run registration")
    phase = cfg["phase_policy"]
    require(phase["sampling"] == {"LC5.9_formal_paused":True, "P6.6.6_original_paused":True}
            and not phase.get("item_04_opened", False), "Later computations remain paused")
    for name, digest in cfg["pinned_sha256"].items():
        require(sha(name) == digest, f"Changed item 03 prerequisite: {name}")
    prior_formal = read(FORMAL_029)
    require(cfg["physical"] == prior_formal["physical"], "Item 03 must use the frozen physical target")
    streams = cfg["streams"]
    require(streams["item_03"] == ROOT and cfg["sealed_streams"]["item_04_and_later"] == [SEALED]
            and streams["audit_projection"] == [ROOT,len(cfg["strata"]),4]
            and phase["allow_generation"] == ["step_03_extrapolation"],
            "Stage 03 and 04 namespaces changed")
    require(Path(cfg["pressure_reference"]) == FORMAL_PRESSURE and
            Path(cfg["formal_reference"]) == R / "v191-step029-formal",
            "Formal pressure or 02.9 observation path changed")
    p = read(FORMAL_PRESSURE / "decision.json")
    require(p["eligible_for_item_03_execution"] and p["step_02_10_handoff_passed"]
            and not p["item_03_opened"] and p["sampling"] == phase["sampling"], "Pressure handoff absent")
    payload_hash = p["verified_file_sha256"]["physical.npz"]
    require(sha(pressure_payload) == payload_hash == cfg["pressure_payload_sha256"],
            "Restored pressure raw archive does not match handoff")
    return revision, prior_formal, payload_hash


def pair_namespace(layer):
    return int(np.random.SeedSequence([ROOT, layer, 2]).generate_state(1, dtype=np.uint64)[0])


def _centers(cfg, bounds):
    centers, layers, indices, pair_streams = [], [], [], []
    for lane, row in enumerate(cfg["strata"]):
        number = row["centers"]
        support = np.asarray(row["physical_bounds"], dtype=float)
        require(support.shape == bounds.shape and np.isfinite(support).all()
                and (support[:, 0] >= bounds[:, 0]).all() and (support[:, 1] <= bounds[:, 1]).all()
                and (support[:, 0] <= support[:, 1]).all(), f"Invalid prior support for {row['name']}")
        fixed = support[:, 0] == support[:, 1]
        require((~fixed | (support[:, 0] == bounds[:, 0]) | (support[:, 0] == bounds[:, 1])).all(),
                f"Point restrictions must be registered at a prior face: {row['name']}")
        pair_stream = pair_namespace(lane)
        require(row["center_namespace"] == [ROOT, lane, 1] and
                row["pair_namespace"] == pair_stream and row["inference_namespace"] == [ROOT, lane, 3],
                "Input did not freeze the registered split of the item 03 RNG")
        rng = np.random.Generator(np.random.PCG64(row["center_namespace"]))
        rows = support[:, 0] + np.ptp(support, axis=1) * rng.random((number, len(bounds)))
        centers.append(rows)
        layers.append(np.full(number, lane, dtype=np.int64))
        indices.append(np.arange(number, dtype=np.int64))
        pair_streams.append(pair_stream)
    require(len(set(pair_streams)) == len(pair_streams), "Derived per-stratum pair stream collision")
    return np.concatenate(centers), np.concatenate(layers), np.concatenate(indices), pair_streams


def evaluate_scores(model, y, theta, event):
    """Evaluate exact D and normalized learned heads in all fixed-y tangent directions."""
    cov, amp, dc, dl = event
    d = ExplicitDensity(cov, dc, (), amp, dl, model.log_scale,
                        model.fit_opt["lambda_value"], model.fit_opt["delta_cap"])
    likelihood, score = d.evaluate(y)
    z, dz = fixed_whitening(y, cov, dc, model.basis)
    u, du = geometry(model.templates, cov, model.basis, dc)
    features = np.broadcast_to(chart(model.cfg, theta), (len(y), 10))
    dq = 2 * model.direction / np.ptp(model.cfg["design"]["bounds"], axis=1)
    results = [evaluate(state, model.anchor, model.fit_opt, z, u, features, dz, du, dq)
               for state in model.states]
    return likelihood, score, np.stack([x[0] for x in results], axis=1), np.stack([x[1] for x in results], axis=1)


def _moments(theta, model, batches, amp, projection, tails, data, scales, tolerance):
    covariance = data["covariance"]
    transform = solve_triangular(np.linalg.cholesky(covariance).T, model.basis, lower=False)
    u, _ = geometry(model.templates, covariance, model.basis)
    axes = np.vstack((projection, u, tails))
    _, physical_fourth, physical_sixth = contractions(batches, transform, amp, axes)
    count = len(projection)
    error = max(float(abs(data["physical_k4"] - physical_fourth[:count]).max()),
                float(abs(data["physical_b"] + physical_fourth[count:count+len(u)]).max()))
    require(error <= tolerance, "Exact tensor and independent source projection fail closure")
    features = chart(model.cfg, theta)[None]
    moments = [moment_fields(state, model.anchor, model.fit_opt, u, features, axes, include_tails=False)
               for state in model.states]
    strength = np.stack([m["a"] for m in moments])
    gram = (u @ u.T)**4
    quadratic = np.einsum("si,ij,sj->s", strength, gram, strength)
    diag = np.einsum("si,si->s", strength, strength)
    reference_product = strength @ data["physical_b"]
    error_gram = float(abs((quadratic - 2*reference_product) / scales[-1]**2 - data["fourth"][:, -1]).max())
    require(error_gram <= tolerance, "Full tensor loss and nonorthogonal Gram contraction fail closure")
    return dict(
        own_directions=u, physical_k4_all=physical_fourth, physical_k6=physical_sixth,
        candidate_k4=np.stack([m["k4"] for m in moments]),
        candidate_k6=np.stack([m["k6"] for m in moments]),
        candidate_strength=strength, candidate_displacement=np.asarray([m["delta"] for m in moments]),
        gram_cross=quadratic-diag, gram_quadratic=quadratic, gram_diag=diag,
        reference_inner_products=reference_product,
        empirical_tail_exceedances=(abs(data["obs"] @ transform @ tails.T)>3.).sum(axis=0),
        physical_contraction_error=error, gram_replay_error=error_gram)


def _physical_row(theta, index, stream, repeats, model, batches, gram, ids, instruments,
                  caches, projection, tails, scales, cfg):
    covariance, amp, tangent, log_amp = model.prepare(theta)
    options = cfg["physical"]
    pair = dict(design=dict(replicates=repeats, streams={"phase_and_noise":[stream]},
                            component_tags=options["source_and_component_tags"]),
                evaluation={"thresholds":{"mean_cov_abs":options["covariance_tolerance"]}})
    generated = paired_observations(batches, gram, ids, covariance, amp, tangent, log_amp,
                                    *instruments, theta, model.direction, pair, index, 0)
    y = generated["y"]
    likelihood, score, ratio, gradient = evaluate_scores(model, y, theta, (covariance, amp, tangent, log_amp))
    teacher = generated["teacher"]
    d = len(model.direction)
    pair_shape = (repeats,2)
    dense = score.reshape(*pair_shape,d)
    candidate = (score[:,None] + gradient).reshape(*pair_shape,2,d)
    aim = teacher.reshape(*pair_shape,d)
    cov_fg = np.einsum("b,bij->ij", amp**2, gram)
    require(generated["min_nonforeground_eigenvalue"] > 0., "Conditional P covariance is not positive definite")
    closure = float(abs(aim[:,0] - dense[:,0]).max())
    require(closure <= options["numerical_replay_tolerance"], "Exact G teacher and analytic dense score differ")
    acc = 1
    change = gradient[1::2,:,acc]
    loss = change * (2*(score[1::2,acc,None] - teacher[1::2,acc,None])+change)
    risk = np.stack((loss,-ratio[1::2]/DIM,-ratio[::2]/DIM),axis=-1)
    fourth = _fourth(theta,covariance,amp,model,caches,projection,scales)
    tolerance = model.cfg["numeric"]["normalized_moment_abs"]
    require(fourth["tensor_closure"] <= tolerance, "Full fourth cumulant closure failed")
    result = dict(theta=np.array(theta),obs=y.reshape(*pair_shape,DIM),
                  stationary=generated["components"].sum(axis=1),draw_hashes=generated["hashes"],
                  teacher=aim[...,acc],base_score=dense[...,acc],candidate_score=candidate[...,acc],
                  direction_teacher=aim,direction_base_score=dense,direction_candidate_score=candidate,
                  base_loglike=likelihood.reshape(pair_shape),
                  candidate_loglike=(likelihood[:,None]+ratio).reshape(*pair_shape,2),
                  log_ratio=ratio.reshape(*pair_shape,2),score_correction=gradient[...,acc].reshape(*pair_shape,2),
                  physical=risk,covariance=covariance,covariance_tangent=tangent[acc],foreground_covariance=cov_fg,
                  covariance_closure=generated["covariance_closure"],teacher_replay_error=closure,
                  minimum_conditional_eigenvalue=generated["min_nonforeground_eigenvalue"],**fourth)
    hashes = {name:[] for name in HASH_KEYS}
    archive_hashes(hashes,generated,model.scale)
    for name in ("stationary","observation","foreground","observation_scaled"):
        result[f"{name}_hashes"] = np.asarray(hashes[name])
    result.update(_moments(theta,model,batches,amp,projection,tails,result,scales,tolerance))
    return result


def _scores_and_contrasts(data, cfg, model, bounds, strata):
    """Centered or one-sided finite differences, plus near/far fixed G slices."""
    index = []
    for layer in range(len(cfg["strata"])):
        members = np.flatnonzero(strata == layer)
        index.extend(members[[0,len(members)//2,len(members)-1]])
    index = np.asarray(index, dtype=np.int64)
    steps = np.asarray(cfg["statistics"]["numeric"]["fd_steps"])
    contrasts = np.asarray(cfg["statistics"]["numeric"]["contrast_offsets"])
    widths = np.ptp(bounds, axis=1)
    directions = model.direction
    codes = {"unavailable":-1, "central":0, "forward":1, "backward":2}
    repeats = data["obs"].shape[1]
    fd_shape = (len(index),len(steps),repeats,2,3,len(directions))
    fd = np.zeros(fd_shape, dtype=float)
    style = np.full((len(index),len(steps),len(directions)),-1,dtype=np.int8)
    slice_shape = (len(index),len(contrasts),repeats,3,len(directions))
    likelihood = np.zeros(slice_shape, dtype=float)
    choice = np.zeros((len(index),len(contrasts),len(directions)),dtype=float)
    valid = np.zeros(choice.shape,dtype=bool)
    error = 0.
    for j,i in enumerate(index):
        row = data["theta"][i]
        y = data["obs"][i].reshape(-1,DIM)
        center = model.clean_log_likelihood(y,row)
        baseline = np.concatenate((data["direction_base_score"][i,...,None,:],
                                   data["direction_candidate_score"][i]),axis=-2).reshape(-1,3,len(directions))
        active = set(cfg["strata"][int(strata[i])]["active_direction_indices"])
        for k,v in enumerate(directions):
            for h_idx,h in enumerate(steps):
                offsets, coeff, kind = stencil(row,v,float(h),bounds)
                style[j,h_idx,k] = codes[kind]
                if not len(offsets):
                    require(k not in active,"Inapplicable fixed-observation stencil for primary direction")
                    continue
                terms = np.stack([
                    model.clean_log_likelihood(y,row+t*h*v)-center if t else np.zeros_like(center)
                    for t in offsets
                ])
                result = np.einsum("i,iry->ry",coeff,terms)
                fd[j,h_idx,...,k] = result.reshape(repeats,2,3)
                error = max(error,float(abs(result-baseline[...,k]).max()))
            for t,offset in enumerate(contrasts):
                for side in (offset,-offset):
                    point = row + side*v
                    if not np.all((point-bounds[:,0])/widths >= -1e-13) or not np.all((point-bounds[:,1])/widths <= 1e-13):
                        continue
                    choice[j,t,k] = side
                    valid[j,t,k] = True
                    likelihood[j,t,...,k] = model.clean_log_likelihood(y[::2],point)-center[::2]
                    break
                require(bool(valid[j,t,k] or k not in active),"Inapplicable prior-contained exact G contrast")
    return dict(fd_center_index=index,fd_steps=steps,fd_score=fd,fd_stencil=style,fd_max_abs=float(error),
                contrast_requested_offsets=contrasts,contrast_offsets=choice,contrast_valid=valid,
                G_loglike_contrasts=likelihood)


def generate_physical(root, cfg, protocol_sha256, pressure_payload):
    """Replay or generate only preregistered item 03 centers, grouping all G/P pairs."""
    root, pressure_payload = Path(root), Path(pressure_payload)
    revision, formal, pressure_hash = _lock(root,cfg,protocol_sha256,pressure_payload)
    identity = dict(protocol_sha256=protocol_sha256,protocol_commit=revision,code_sha256=sha(Path(__file__)),
                    pressure_payload_sha256=pressure_hash)
    existing = root/"physical-receipt.json"
    if existing.exists():
        receipt = read(existing)
        require(all(receipt[k] == value for k,value in identity.items()),"Item 03 receipt belongs to another run")
        require(set(receipt["artifacts_sha256"]) == set(ARTIFACTS),"Missing item 03 physical artifacts")
        for name,digest in receipt["artifacts_sha256"].items():
            require(sha(root/name)==digest,f"Item 03 physical artifact changed: {name}")
        return receipt
    checkpoint = _checkpoint(root,identity)
    start = perf_counter()
    paths = {key:Path(formal[key]) for key in ("previous_redo","development_a","development_b")}
    model_cfg = read(Path(formal["previous_config"]))
    prior = archive(PARENT)
    redo = archive(paths["previous_redo"]/"physical.npz")
    screen = archive(paths["previous_redo"]/"screen-data.npz")
    formal_root = R/"v191-step029-formal"
    scale = prior["fixed_scale"]
    lib_start = perf_counter()
    batches,gram,ids,kernel,basis,instruments,_,caches,closure = library(
        {"observation":model_cfg["observations"]},scale,prior["anchor_selection"])
    library_elapsed = perf_counter()-lib_start
    np.testing.assert_array_equal(ids, prior["source_ids"])
    np.testing.assert_array_equal(ids, redo["source_ids"])
    np.testing.assert_array_equal(scale, redo["scale"])
    np.testing.assert_array_equal(basis, redo["basis"])
    with np.load(formal_root/"physical.npz",allow_pickle=False) as frozen:
        for key,value in (("source_ids",ids),("scale",scale),("basis",basis),("direction",redo["directions"][1:2])):
            np.testing.assert_array_equal(frozen[key],value)
        projection_029 = frozen["projection_directions"]
    directions = redo["directions"]
    require(directions.shape==(13,10) and len(ids)==cfg["physical"]["source_count"],"Frozen directions/source count")
    np.testing.assert_array_equal(directions,cfg["directions"])
    np.testing.assert_array_equal(directions[3:],np.diag(np.ptp(model_cfg["design"]["bounds"],axis=1)))
    with np.load(formal_root/"moment-tail-diagnostics.npz",allow_pickle=False) as frozen:
        tails = frozen["tail_directions"]
    options = cfg["physical"]
    rng = np.random.Generator(np.random.PCG64(cfg["streams"]["audit_projection"]))
    projection = rng.standard_normal((options["independent_projections"],DIM))
    projection /= np.linalg.norm(projection,axis=1,keepdims=True)
    _separate_axes(projection,projection_029,"formal 02.9")
    _separate_axes(projection,screen["directions"],"dictionary fitting and calibration")
    _separate_axes(projection,redo["white_directions"],"02.8 redo")
    _separate_axes(projection,prior["white_directions"],"02.7 development and fixed tails")
    cross = np.abs(projection @ projection.T)
    np.fill_diagonal(cross,0.)
    require(cross.max() < 1. - 1e-10, "Duplicate item 03 directions")
    seeds = tuple(cfg["physical"]["seed_order"])
    require(seeds==tuple(model_cfg["streams"]["initialization"]), "Formal weights changed")
    anchor = archive(paths["previous_redo"]/"weights/physical-anchor.npz")
    states = tuple(archive(paths["previous_redo"]/f"weights/physical-B-{seed}.npz") for seed in seeds)
    model = FrozenModels(model_cfg,kernel,basis,redo["raw_basis"],scale,directions,seeds,
                         states,anchor,training_config(model_cfg,"physical"))
    np.testing.assert_array_equal(model.templates,screen["templates_raw"][:64])
    scales0 = read(paths["previous_redo"]/"fit-scales.json")["screening"]
    scales = np.asarray([scales0[name] for name in FOURTH])
    bounds = np.asarray(model_cfg["design"]["bounds"])
    width = np.ptp(bounds, axis=1)
    np.testing.assert_array_equal(bounds,cfg["prior_bounds"])
    theta, strata, local, streams = _centers(cfg,bounds)
    require(len(theta) == cfg["design"]["total_centers"] == sum(layer["centers"] for layer in cfg["strata"]),
            "Item 03 denominator changed")
    loader = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    hcfg = read(HISTORY_CFG)
    _,_,parameters = loader["parameter_history"](hcfg,theta)
    require(all(isinstance(k,int) and 0 <= k < len(directions)
                for layer in cfg["strata"] for k in layer["active_direction_indices"]),
            "Primary direction indices are outside the shared 13-direction basis")
    seen,_,prior_A, _ = _historical(paths["development_a"],redo,prior,screen,ids,scale,hcfg,loader)
    additional = {"development_A":prior_A,"redo":redo["theta"],"02_7":prior["theta"]}
    counts = {}
    for name,path in (
        ("development_B",paths["development_b"]/"physical.npz"),
        ("formal_02_9",formal_root/"physical.npz"),
        ("pressure_development",Path(cfg["pressure_development"])/"physical.npz"),
        ("pressure_formal",pressure_payload),
    ):
        past,old_directions,counts[name] = _extend_history(seen,path)
        _separate_axes(projection,old_directions,name)
        additional[name] = past
    for name in ("physical.npz","special-target.npz","special-neighbors.npz"):
        with np.load(paths["development_a"]/name,allow_pickle=False) as f:
            _separate_axes(projection,f["projection_directions"],f"development A {name}")
    threshold = cfg["physical"]["near_duplicate_prior_fraction"]
    distances = {}
    scaled = theta/width
    for label,past in additional.items():
        distance = float(cKDTree(past/width).query(scaled,p=np.inf)[0].min())
        require(distance>threshold,f"Historical parameter duplicate with {label}")
        distances[label] = distance
    existing_roots = {ROOT,SEALED}
    prior_keys = set(read(C/"tdcii-v191-step028-risk-calibration.json")["streams"]["formal_02_9"].values())
    pressure_cfg = read(C/"tdcii-v191-step0210-pressure.json")
    prior_keys.update(value for entry in pressure_cfg["strata"] for key,value in entry.items()
                      if key.endswith("_seed"))
    require(not (set(streams) & (existing_roots | prior_keys)), "Item 03 derived stream collides with protected history")
    fit = redo["theta"][redo["partition"]==0]
    require(len(fit)==38,"Expected the 38 centers which fitted the frozen rank-64 candidate")
    nearest = cKDTree(fit/width).query(scaled,p=2)[0]
    outside = (theta<fit.min(axis=0)) | (theta>fit.max(axis=0))
    normal_seen = set().union(*(seen[label] for label in OBSERVATION_HASH_COLUMN[:3]))
    del redo, prior, screen, additional, prior_A
    manifest, rows = [], []
    repeats = cfg["design"]["repeats"]
    generated = 0
    for i,point in enumerate(theta):
        j,k = int(strata[i]),int(local[i])
        lane = cfg["strata"][j]["name"]
        name = checkpoint/f"{lane}-{k:04d}.npz"
        pointer = name.with_suffix(".json")
        identifiers = dict(index=i,stratum_index=j,center_index=k,stratum=lane,seed=streams[j],pairs=repeats)
        if pointer.exists():
            entry = read(pointer)
            require(all(entry[key]==value for key,value in identifiers.items()) and entry["sha256"]==sha(name),
                    f"Artifact mismatch for item 03 center {i}")
            row = archive(name)
            np.testing.assert_array_equal(row["theta"],point)
        else:
            tick = perf_counter()
            row = _physical_row(point,k,streams[j],repeats,model,batches,gram,ids,instruments,
                                caches,projection,tails,scales,cfg)
            atomic_npz(name,**row)
            entry = dict(**identifiers,sha256=sha(name),seconds=perf_counter()-tick)
            atomic_json(pointer,entry)
            generated += 1
        manifest.append(entry)
        rows.append(row)
        if (k+1)%32==0 or k+1==cfg["strata"][j]["centers"]:
            print(f"Item 03 physical: {lane} {k+1}/{cfg['strata'][j]['centers']} centers",flush=True)
    data = {key:np.stack([r[key] for r in rows]) for key in rows[0] if key not in MOMENTS}
    moments = {key:np.stack([r[key] for r in rows]) for key in MOMENTS}
    del rows
    require(all(np.isfinite(a).all() for fields in (data,moments) for a in fields.values() if a.dtype.kind!="U"),
            "Nonfinite item 03 data")
    duplicates = _check_unique_panels([data],seen)
    require(not set(data["draw_hashes"][...,:3].ravel()) & normal_seen,"Cross-role latent reused")
    probes = _scores_and_contrasts(data,cfg,model,bounds,strata)
    require(probes["fd_max_abs"] <= cfg["statistics"]["numeric"]["derivative_abs"] ==
            cfg["physical"]["numerical_score_tolerance"],
            f"Item 03 fixed-y validation failed: {probes['fd_max_abs']}")
    atomic_npz(root/"physical.npz",**data,**probes,source_ids=ids,scale=scale,coordinate_scale=scale,basis=basis,
               direction=directions[1:2],directions=directions,seeds=seeds,stratum_index=strata,center_index=local,
               stratum_names=np.asarray([layer["name"] for layer in cfg["strata"]]),
               pair_namespaces=np.asarray(streams,dtype=np.uint64),
               projection_directions=projection,pair_labels=PAIR_LABELS,risk_labels=RISK_LABELS,
               fourth_labels=FOURTH,draw_hash_columns=OBSERVATION_HASH_COLUMN,
               nearest_training_distance=nearest,outside_training_box=outside,training_theta=fit)
    atomic_npz(root/"moment-diagnostics.npz",**moments,theta=theta,stratum_index=strata,center_index=local,
               projection_directions=projection,tail_directions=tails,seeds=seeds,
               direction_roles=np.repeat(("independent_24","dictionary_64","fixed_tails_8"),(24,64,8)))
    atomic_json(root/"physical-chunk-receipt.json",dict(**identity,chunks=manifest))
    elapsed = perf_counter()-start
    receipt = dict(**identity,item_03_opened=True,item_04_opened=False,sampling=cfg["phase_policy"]["sampling"],
                   artifacts_sha256={name:sha(root/name) for name in ARTIFACTS},
                   panel_sha256=sha(root/"physical.npz"),source_count=len(ids),
                   ordered_source_sha256=_array_hash(ids,"<i8"),center_counts=[layer["centers"] for layer in cfg["strata"]],
                   pairs_per_center=repeats,derived_pair_namespaces=streams,duplicate_checks=duplicates,
                   parameter_history=parameters,nearest_prior_normalized_distances=distances,historical_counts=counts,
                   source_gram_closure=list(closure),fixed_y_max_abs=probes["fd_max_abs"],
                   fd_center_index=probes["fd_center_index"].tolist(),run_seconds=elapsed,
                   library_seconds=library_elapsed,center_compute_seconds=math.fsum(row["seconds"] for row in manifest),
                   newly_computed_chunks_this_invocation=generated,platform=platform.platform(),
                   peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20))
    atomic_json(existing,receipt)
    return receipt
