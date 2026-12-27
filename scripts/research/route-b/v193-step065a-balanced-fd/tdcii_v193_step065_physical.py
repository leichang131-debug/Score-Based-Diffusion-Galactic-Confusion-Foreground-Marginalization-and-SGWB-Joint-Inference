"""Exact two-day paired TDC II conditional observations and score diagnostics."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import expit, logsumexp

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from tdcii_v193_step062_gaussian import DenseGaussian


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
PROTOCOL_064 = Path("configs/research/route-b/v193-step064/protocol.json")
ARCHIVE_063 = RESULTS / "v193-step063"
ARCHIVE_064 = RESULTS / "v193-step064"
TABLES = RESULTS / "v193-step0603/spectral-tables.npz"
KERNEL = RESULTS / "p66-tdcii-lc57/kernel/kernel.npz"
ARMS = ("E_group", "B", "B_noDSM")
LEGACY = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(array, dtype="<f8"):
    return sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def rng(*key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny))


def submatrix(matrix, positions):
    return matrix if len(positions) == len(matrix) else matrix[np.ix_(positions, positions)]


def symmetric(matrix):
    return (matrix+matrix.T)*.5


def group_head(state, theta, directions=None):
    theta = np.asarray(theta)
    bounds = state["bounds"]
    width = np.ptp(bounds, axis=1)
    hidden = np.tanh(2*(theta-bounds[:,0]) / width @ state["hidden_in"]
                     - state["hidden_in"].sum(axis=0) + state["hidden_bias"])
    logits = hidden @ state["hidden_out"] + state["output_bias"]
    groups, rank = state["axis"].shape[:2]
    lp = logits[:groups] - logsumexp(logits[:groups])
    probability = np.exp(lp)
    gate = expit(logits[groups:].reshape(groups, rank))
    delta = np.nextafter(float(state["delta_cap"]), 0.) * gate**.25
    candidate = GroupedNormalization(state["axis"], delta, probability, float(state["lam"]))
    if directions is None:
        return candidate, None, None
    dh = ((2*np.atleast_2d(directions)/width)@state["hidden_in"])*(1-hidden**2)
    dlogits = dh @ state["hidden_out"]
    dw = probability[None,:]*(dlogits[:,:groups]-dlogits[:,:groups]@probability[:,None])
    dd = .25*dlogits[:,groups:].reshape(-1, groups, rank)*delta*(1-gate)
    return candidate, dd, dw


@dataclass
class Context:
    cfg: dict
    old: dict
    opts: dict
    protocol_sha256: str
    stream: str
    root: int
    source_dir: Path
    source: dict
    roster: np.ndarray
    planes: list
    frames: dict
    models: dict
    windows: dict
    directions: dict
    independent: dict
    means: dict
    table: dict
    kernel: dict
    spectral: object
    proofs: dict
    cache: list | None


def prepare_context(protocol, source_dir, stream, stage064=ARCHIVE_064, *, coefficient_cache=None):
    protocol, source_dir, stage064 = map(Path, (protocol, source_dir, stage064))
    cfg = read(protocol)
    old = read(PROTOCOL_064)
    opts = cfg["physical_runner"]
    for file, expected in cfg["pinned_sha256"].items():
        require(digest(file)==expected, f"Changed registered input {file}")
    source_path = source_dir/"source-bank.json"
    require(digest(source_path) == digest(ARCHIVE_063/"source-bank.json"),
            "The source bank differs from the accepted 06.3 archive")
    source = read(source_path)
    catalogue = old["foreground"]
    require(source["passed"] and source["source_count"]==catalogue["source_ids_count"]
            and source["source_ids_sha256"]==catalogue["source_ids_sha256"]
            and source["phase_epoch_tcb_s"]==catalogue["phase_epoch_tcb_s"],
            "Registered source labels and phase epoch differ")
    require(cfg.get("legacy_sampling", LEGACY) == LEGACY, "Forbidden legacy sampling change")
    for name in (TABLES, KERNEL):
        require(digest(name)==old["pinned_repository_sha256"][str(name)], "Spectral inputs differ")
    path = source_dir/source["source_ids_file"]["file"]
    require(digest(path)==source["source_ids_file"]["sha256"], "Changed source ID roster")
    roster = np.load(path, allow_pickle=False)
    require(len(roster) == source["source_count"] and len(np.unique(roster))==len(roster)
            and array_sha(roster, "<i8") == source["source_ids_sha256"], "Malformed source ID roster")
    planes = []
    for ix, record in enumerate(source["moments"]):
        path = source_dir/record["file"]
        require(record["band_index"]==ix and digest(path)==record["sha256"], "Changed source moment")
        planes.append(np.load(path, mmap_mode="r", allow_pickle=False))
    for row in source["coefficient_files"]:
        require(digest(source_dir/row["file"])==row["sha256"], "Changed source quadrature batch")
    cache = None
    cache_sha = None
    if coefficient_cache is not None:
        coefficient_cache = Path(coefficient_cache)
        cache_file = coefficient_cache/"cache.json"
        cache_record = read(cache_file)
        cache_sha = digest(cache_file)
        require(cache_record["source_bank_sha256"]==digest(source_path)
                and len(cache_record["units"])==len(source["coefficient_files"]), "Cache source changed")
        cache = []
        for expected,original in zip(cache_record["units"],source["coefficient_files"],strict=True):
            copied = {}
            with np.load(source_dir/original["file"],allow_pickle=False) as original_arrays:
                for field in ("columns","source_rows","source_ids","cosine","sine"):
                    path = coefficient_cache/expected[field]["file"]
                    require(digest(path)==expected[field]["sha256"], "Cached quadrature bytes changed")
                    cached = np.load(path,mmap_mode="r",allow_pickle=False)
                    require(np.array_equal(cached,original_arrays[field]), "Cache differs from original quadrature values")
                    copied[field] = cached
            cache.append(copied)
    previous = read(stage064/"decision.json")
    trained = read(stage064/"training-receipt.json")
    panel = read(stage064/"panel-receipt.json")
    frame_path = stage064/"frames.npz"
    require(previous["protocol_sha256"]==trained["protocol_sha256"]==panel["protocol_sha256"]==digest(PROTOCOL_064)
            and previous["passed"] and trained["panel_receipt_sha256"]==digest(stage064/"panel-receipt.json")
            and panel["frame_sha256"]==trained["frame_file_sha256"]==digest(frame_path),
            "Invalid 06.4 weights, panel or basis")
    frames = load(frame_path)
    models = {}
    proofs = {}
    layout = old["layout"]
    d = layout["full_real_dimension"]
    first,last = layout["full_fft_bin_inclusive"]
    full = np.arange(first, last+1)
    require(source["frequency_bins"]==full.tolist() and d==len(full)*12, "Changed two-day chart")
    p = opts.get("tail_projection_count",24)
    independent = {}
    proof_rng = rng(opts["tail_projection_root"],opts["root_roles"]["diagnostic_projection"])
    common_probes = proof_rng.standard_normal((p,d))
    windows = {}
    for spec in old["windows"]:
        key = spec["id"]
        positions = np.arange(d).reshape(2,len(full),6)[:, np.array(spec["fft_bins"])-first].ravel()
        windows[key] = positions
        probes = common_probes[:,positions]
        independent[key] = probes/np.linalg.norm(probes,axis=1,keepdims=True)
        block = {}
        model_receipts = {}
        for seed in old["training"]["seeds"]:
            record = trained["windows"][key]["runs"][str(seed)]["arms"]
            for arm in ARMS:
                path = stage064/record[arm]["model_file"]
                expect = record[arm]["model_sha256"]
                require(digest(path)==expect, "Frozen 06.4 checkpoint changed")
                state = load(path)
                state["axis"] = frames[f"{key}__axis"]
                block[f"{arm}-{seed}"] = state
                model_receipts[f"{arm}-{seed}"]=expect
        models[key] = block
        proofs[key] = model_receipts
    dirs = old["derivatives"]
    directions = dict(zip(dirs["direction_labels"], np.asarray(dirs["directions"]), strict=True))
    spectral = runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    means = runpy.run_path(str(SCRIPTS/"measure-tdcii-v193-step063-information.py"))
    stream_root = opts["stream_roots"][stream]
    return Context(cfg,old,opts,digest(protocol),stream,int(stream_root),source_dir,source,roster,planes,
                   frames,models,windows,directions,independent,means,load(TABLES),load(KERNEL),spectral,
                   {"source_bank_sha256":digest(source_path),"source_ids_sha256":source["source_ids_sha256"],
                    "reference_sha256":digest(stage064/"decision.json"),"frames_sha256":digest(frame_path),
                    "training_receipt_sha256":digest(stage064/"training-receipt.json"),
                    "table_sha256":digest(TABLES),"kernel_sha256":digest(KERNEL),
                    "model_sha256":proofs,
                    "independent_probe_sha256":{name:array_sha(x) for name,x in independent.items()},
                    "coefficient_cache_manifest_sha256":cache_sha},cache)


def dense_periodic(context, psd):
    layout = context.old["layout"]
    dt = layout["cadence_s"]
    full = context.source["frequency_bins"]
    return context.spectral(psd.conj()/(2*dt),layout["raw_samples_per_day"],layout["fft_samples"],full)


def foreground_covariance(context, weights):
    d = context.old["layout"]["full_real_dimension"]
    weighted = np.zeros((d,d))
    for scalar, plane in zip(weights, context.planes, strict=True):
        if scalar:
            weighted += scalar*plane
    return weighted


def walk_sources(context, weights, positions=None):
    lookup = None
    if positions is not None:
        lookup = np.full(context.old["layout"]["full_real_dimension"],-1,dtype=int)
        lookup[positions] = np.arange(len(positions))
    visited = np.zeros(len(context.roster),dtype=bool)
    for index, info in enumerate(context.source["coefficient_files"]):
        fields = ("columns","source_rows","source_ids","cosine","sine")
        if context.cache is None:
            with np.load(context.source_dir/info["file"],allow_pickle=False) as source:
                columns,rows,ids,cosine,sine = (source[k] for k in fields)
        else:
            columns,rows,ids,cosine,sine = (context.cache[index][k] for k in fields)
        require(len(rows)==info["count"] and len(np.unique(rows))==len(rows)
                and not visited[rows].any() and np.array_equal(context.roster[rows],ids),
                "Incomplete or repeated source coefficients")
        visited[rows]=True
        band = info["band_index"]
        amplitude = np.sqrt(weights[band])
        if lookup is None:
            yield index, band, columns, rows, amplitude*cosine, amplitude*sine
        else:
            selected = lookup[columns]
            keep = selected>=0
            if np.any(keep):
                yield index, band, selected[keep], rows, amplitude*cosine[:,keep], amplitude*sine[:,keep]
    require(visited.all(), "Incomplete source roster traversal")


@dataclass
class Center:
    theta: np.ndarray
    dense: np.ndarray
    stationary: np.ndarray
    foreground: np.ndarray
    foreground_weights: np.ndarray
    foreground_gradients: np.ndarray
    stationary_spectrum: dict
    stationary_gradients: dict
    factors: dict
    arms: dict


def prepare_center(context, row):
    theta = np.asarray(row["theta"],dtype=float)
    bounds = np.asarray(context.old["prior_bounds"])
    require(theta.shape==(10,) and np.isfinite(theta).all() and
            np.all(theta>=bounds[:,0]) and np.all(theta<=bounds[:,1]), "Center outside the frozen prior")
    h0 = float(context.table["hubble_si"])
    weights,dweights,error = context.means["galaxy_ratios"](context.kernel,theta,h0)
    require(error<=context.old["acceptance"]["moment_relative_max"], "Foreground weight formula changed")
    values,ds = context.means["stationary_derivatives"](context.table,theta,h0)
    stationary = dense_periodic(context,sum(values.values()))
    foreground = foreground_covariance(context,weights)
    dense = symmetric(stationary+foreground)
    factors = {key:DenseGaussian.factor(submatrix(dense,positions)) for key,positions in context.windows.items()}
    arms = {key:{name:group_head(state,theta)[0] for name,state in states.items()}
            for key,states in context.models.items()}
    return Center(theta,dense,stationary,foreground,weights,dweights,values,ds,factors,arms)


def source_draws(context, row, center, count, offset):
    d = len(center.dense)
    stamp = int(row["ordinal"])
    require(count>0 and offset>=0,"Missing or invalid realization interval")
    common = np.column_stack([rng(context.root,context.opts["root_roles"]["stationary"],stamp,i).standard_normal(d)
                               for i in range(offset,offset+count)])
    matched = np.stack([rng(context.root,context.opts["root_roles"]["matched_foreground"],stamp,i).standard_normal((2,len(context.roster)))
                        for i in range(offset,offset+count)],axis=-1)/np.sqrt(2.)
    phase = np.column_stack([rng(context.root,context.opts["root_roles"]["random_phase"],stamp,i).uniform(0.,2*np.pi,len(context.roster))
                              for i in range(offset,offset+count)])
    physical_cos,physical_sin = np.cos(phase),np.sin(phase)
    stationary_factor = DenseGaussian.factor(center.stationary)
    instrumental = stationary_factor.unwhiten(common)
    paired = np.stack([instrumental,instrumental])
    by_band = np.zeros((len(center.foreground_weights),d,count))
    energy_probe = np.sin(np.arange(2*d,dtype=float)).reshape(d,2)
    energy = np.zeros_like(energy_probe)
    projected = {name:(np.zeros(len(vectors)),np.zeros(len(vectors)))
                 for name,vectors in context.independent.items()}
    white_tensors = {}
    for name,index in context.windows.items():
        pull = center.factors[name].whiten_adjoint(context.independent[name].T)
        padded = np.zeros((d,len(pull.T)))
        padded[index]=pull
        white_tensors[name]=padded
    for _,band,col,src,c,s in walk_sources(context,center.foreground_weights):
        paired[0,col] += c.T @ matched[0,src]+s.T @ matched[1,src]
        sources_p = c.T @ physical_cos[src]+s.T @ physical_sin[src]
        paired[1,col] += sources_p
        by_band[band,col] += sources_p
        energy[col] += .5*(c.T@(c@energy_probe[col])+s.T@(s@energy_probe[col]))
        for key, pull in white_tensors.items():
            radius_squared = (c@pull[col])**2+(s@pull[col])**2
            k4,k6=projected[key]
            k4 -= .375*np.sum(radius_squared**2,axis=0)
            k6 += 1.25*np.sum(radius_squared**3,axis=0)
    foreground_error = relative(energy,center.foreground@energy_probe)
    stationary_error = relative(stationary_factor.matvec(energy_probe),center.stationary@energy_probe)
    limit = context.old["acceptance"]["moment_relative_max"]
    require(max(foreground_error,stationary_error)<=limit,"Physical realization covariance decomposition failed")
    require(np.isfinite(paired).all(), "Nonfinite physical pair")
    receipt = {"raw_pair_sha256":array_sha(paired),"stationary_innovations_sha256":array_sha(common),
               "matched_gaussian_coefficient_sha256":array_sha(matched),"phase_sha256":array_sha(phase),
               "foreground_action_relative":foreground_error,"stationary_action_relative":stationary_error,
               "ordinal":stamp,"draw_index_first":offset,"draw_index_stop":offset+count,
               "source_count":len(context.roster)}
    return paired, instrumental, by_band, projected, receipt


def request_directions(context, center):
    directions = context.directions.copy()
    if center.theta[7] == np.asarray(context.old["prior_bounds"])[7,0]:
        directions["ast_slope_inward"] = np.eye(len(center.theta))[7]
    return directions


def derivative_chart(factor, tangent_m):
    cov = symmetric(factor.whiten(factor.whiten(tangent_m).T).T)
    tangent = np.tril(cov)
    tangent.flat[::len(tangent)+1] *= .5
    return cov,tangent


def directional_stencil(theta, direction, bounds, steps):
    steps = np.asarray(steps)
    require(steps.shape==(2,) and np.all(steps>0) and steps[0]>steps[1], "Two ordered positive FD magnitudes required")

    def inside(offsets):
        trial = theta[None,:]+np.asarray(offsets)[:,None]*direction
        return bool(np.all(trial>=bounds[:,0]) and np.all(trial<=bounds[:,1]))

    if inside(np.r_[-steps,steps]):
        offsets = np.column_stack((-steps,steps))
        coeff = np.array([-1,1])[None,:]/(2*steps[:,None])
        return "centered_second_order", offsets, coeff
    for side in (1,-1):
        if inside(side*np.r_[steps,2*steps]):
            offsets=side*steps[:,None]*np.array([0,1,2])[None,:]
            coeff=side*np.array([-3,4,-1])[None,:]/(2*steps[:,None])
            return "inward_second_order", offsets, coeff
    return "out_of_domain", None, None


def chart_change(factor, perturbation, z):
    relative_matrix = symmetric(factor.whiten(factor.whiten(perturbation).T).T)
    out = relative_matrix.copy()
    out.flat[::len(out)+1] += 1
    lower = cholesky(out,lower=True,check_finite=False)
    moved = solve_triangular(lower,z,lower=True,check_finite=False)
    # Stable quadratic-form delta, avoiding subtraction of near-equal norms.
    move = relative_matrix @ z
    change = -np.log(lower.diagonal()).sum()
    return moved,change+.5*np.sum(move*cho_solve((lower,True),z,check_finite=False),axis=0)


def balanced_chart_change(factor, covariance, perturbation, z):
    """Direct exact native Cholesky and stable log density ratio for fixed raw y."""
    scale = factor.scale
    balanced_delta = perturbation / scale[:,None] / scale[None,:]
    balanced = covariance / scale[:,None] / scale[None,:]
    balanced += balanced_delta
    lower = cholesky(symmetric(balanced), lower=True, check_finite=False)

    scaled_observations = factor.lower @ z
    moved = solve_triangular(lower, scaled_observations, lower=True, check_finite=False)
    previous_precision = solve_triangular(factor.lower, z, lower=True, trans="T", check_finite=False)
    changed_precision = solve_triangular(lower, moved, lower=True, trans="T", check_finite=False)
    previous_diagonal = factor.lower.diagonal()
    determinant = -np.log1p((lower.diagonal() - previous_diagonal) / previous_diagonal).sum()
    quadratic = .5*np.einsum("ij,ij->j", previous_precision, balanced_delta @ changed_precision)
    return moved, determinant + quadratic


def covariance_increments(context, center, direction):
    pieces = [value*direction[index] for index,value in center.stationary_gradients.items()
              if direction[index]!=0.]
    ds = dense_periodic(context,sum(pieces)) if pieces else None
    dw = direction[2:6]@center.foreground_gradients
    return ds,dw


def covariance_stencil_delta(context, center, direction, offset):
    changed = center.theta+offset*direction
    affected = any(direction[i]!=0. for i in center.stationary_gradients)
    d = len(center.dense)
    delta = np.zeros((d,d))
    if affected:
        alter = stationary_component_psds(context.table,changed,float(context.table["hubble_si"]))
        parts = [key for key,which in (("ACC",(0,)),("OMS",(1,)),("AST",(6,7)),("SW",(8,9)))
                 if np.any(direction[list(which)]!=0.)]
        delta = dense_periodic(context,sum(alter[key]-center.stationary_spectrum[key] for key in parts))
    if np.any(direction[2:6]!=0.):
        moved = context.means["galaxy_ratios"](context.kernel,changed,float(context.table["hubble_si"]))[0]
        delta += foreground_covariance(context,moved-center.foreground_weights)
    return symmetric(delta)


def center_likelihoods(context, center, paired):
    out = {}
    for label, ix in context.windows.items():
        raw = paired[:,ix].transpose(1,0,2).reshape(len(ix),-1)
        factor = center.factors[label]
        z = factor.whiten(raw)
        gaussian = factor.logpdf(raw,raw_xyz_measure=True)
        rows = {"white":z,"dense_logpdf":gaussian}
        for model,candidate in center.arms[label].items():
            ratio = candidate.evaluate(z.T).log_ratio
            rows.update({model+"_log_ratio":ratio,model+"_logpdf":gaussian+ratio})
        out[label]=rows
    return out


def same_observation_scores(context, row, center, paired, shared_stationary, band_p, *,
                            check_finite_difference, compute_teacher, fd_chart="relative"):
    require(fd_chart in {"relative","balanced_direct"}, "Unknown FD chart")
    bounds = np.asarray(context.old["prior_bounds"])
    directions = request_directions(context,center)
    pair_count = paired.shape[-1]
    scores = {label:{} for label in context.windows}
    derivative_receipt = {}
    existing = center_likelihoods(context,center,paired)
    count = min(pair_count,context.opts["fd_observations_per_law"])
    selection = np.r_[0:count,pair_count:pair_count+count]
    steps = context.opts["fd_two_prior_scaled_step_sizes"]
    limit = context.old["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
    stationary = {}
    if compute_teacher:
        for key,indices in context.windows.items():
            f = DenseGaussian.factor(submatrix(center.stationary,indices))
            stationary[key] = (f,f.solve(shared_stationary[indices]))
    for term,direction in directions.items():
        difference,dweights = covariance_increments(context,center,direction)
        dc = foreground_covariance(context,dweights) if np.any(dweights) else np.zeros(center.dense.shape)
        if difference is not None:
            dc += difference
        if check_finite_difference:
            geometry, offsets, coefficients = directional_stencil(center.theta,direction,bounds,steps)
            derivative_receipt[term] = {"scheme":geometry,"windows":{}}
        else:
            geometry, offsets, coefficients = "not_selected", None, None
        fd_values = {}
        for key,indices in context.windows.items():
            values = existing[key]
            z = values["white"]
            fact = center.factors[key]
            cov,tangent = derivative_chart(fact,submatrix(dc,indices))
            dz = -tangent@z
            base = np.sum(z*(cov@z),axis=0)*.5-.5*np.trace(cov)
            vals = {"D_score":base}
            if compute_teacher:
                s_factor,u = stationary[key]
                teacher = np.zeros(pair_count)
                if difference is not None:
                    ds0 = submatrix(difference,indices)
                    sw0 = s_factor.whiten(s_factor.whiten(ds0).T).T
                    teacher += .5*(np.sum(u*(ds0@u),axis=0)-np.trace(sw0))
                if np.any(dweights):
                    dsignal = np.tensordot(.5*dweights/center.foreground_weights,band_p[:,indices],axes=1)
                    teacher += np.sum(dsignal*u,axis=0)
                vals["P_joint_score_teacher"]=teacher
            for arm in center.arms[key]:
                candidate,dd,dw = group_head(context.models[key][arm],center.theta,direction)
                result = candidate.evaluate(z.T,d_z=dz.T[:,None,:],d_deltas=dd,d_weights=dw)
                vals[arm+"_score"]=base+result.parameter_log_ratio_gradient[:,0]
            scores[key].update({term+"__"+label:values for label,values in vals.items()})
            if offsets is not None:
                fd_values[key] = {0.:{name:np.zeros(len(selection)) for name in vals
                                      if name!="P_joint_score_teacher"}}
        if offsets is not None:
            analytic_by_window = {
                window:{name:scores[window][term+"__"+name][selection] for name in endpoints[0.]}
                for window,endpoints in fd_values.items()
            }
            chosen = fd_chart
            attempts = []
            fallback_reason = None
            for method in (fd_chart,"relative") if fd_chart=="balanced_direct" else ("relative",):
                begin = perf_counter()
                try:
                    evaluated,final_stencils = check_stencils(context,center,direction,offsets,coefficients,
                        existing,selection,fd_values,analytic_by_window,limit,method)
                except (np.linalg.LinAlgError,FloatingPointError) as error:
                    if method=="relative":
                        raise
                    fallback_reason = str(error)
                    attempts.append({"method":method,"wall_seconds":perf_counter()-begin,
                                     "error":fallback_reason,"passed":False})
                    continue
                passed = all(row["passed"] for group in evaluated.values() for row in group.values())
                attempts.append({"method":method,"wall_seconds":perf_counter()-begin,
                    "passed":passed,"worst_frozen_gate_abs_nat_per_u":max(
                    max(row["analytic_fine_max"],row["coarse_fine_max"])
                    for group in evaluated.values() for row in group.values())})
                if passed or method=="relative":
                    chosen = method
                    break
                fallback_reason = "Direct chart exceeded the unchanged fixed-y derivative tolerance"
            for key,term_stencils in final_stencils.items():
                for model,stencil in term_stencils.items():
                    scores[key][term+"__"+model+"__finite_difference"] = stencil
            derivative_receipt[term].update({"windows":evaluated,"fd_chart":chosen,"fd_attempts":attempts,
                                              "fallback_reason":fallback_reason})
    return scores, derivative_receipt


def check_stencils(context,center,direction,offsets,coefficients,existing,selection,zeros,
                   analytic_by_window,limit,method):
    """Evaluate and accept the two frozen derivative stencils on a chosen exact chart."""
    endpoints = {key:terms.copy() for key,terms in zeros.items()}
    for offset in np.unique(offsets):
        if offset==0.:
            continue
        move = covariance_stencil_delta(context,center,direction,float(offset))
        for key,indices in context.windows.items():
            factor = center.factors[key]
            observation = existing[key]["white"][:,selection]
            local_delta = submatrix(move,indices)
            if method=="relative":
                shifted,diff = chart_change(factor,local_delta,observation)
            else:
                shifted,diff = balanced_chart_change(factor,submatrix(center.dense,indices),local_delta,observation)
            alternate = {"D_score":diff}
            for arm in center.arms[key]:
                state = context.models[key][arm]
                candidate,_,_ = group_head(state,center.theta+offset*direction)
                previous = existing[key][arm+"_log_ratio"][selection]
                alternate[arm+"_score"] = diff+candidate.evaluate(shifted.T).log_ratio-previous
            endpoints[key][offset] = alternate
    estimates,receipts = {},{}
    for key,values in endpoints.items():
        estimates[key],receipts[key] = {},{}
        for model,analytic in analytic_by_window[key].items():
            scores = np.stack([scale@np.stack([values[step][model] for step in stencil])
                              for stencil,scale in zip(offsets,coefficients,strict=True)])
            err = float(np.max(np.abs(analytic-scores[1])))
            spread = float(np.max(np.abs(scores[0]-scores[1])))
            if not np.isfinite([err,spread]).all():
                raise FloatingPointError("Nonfinite derivative audit")
            estimates[key][model] = scores
            receipts[key][model] = {"analytic_fine_max":err,"coarse_fine_max":spread,"passed":max(err,spread)<=limit}
    return receipts,estimates


def tail_counts(values, probabilities):
    from scipy.special import ndtri

    observed = np.abs(values)
    thresholds = ndtri((1 + np.array(probabilities))*.5)
    exceed = observed[:,:,None] > thresholds[None,None,:,None]
    joint = (observed[:,:,0] > thresholds[0]) & (observed[:,:,1] > thresholds[0])
    return exceed,joint


def evaluate_center(context,row,draws_per_center, *, tensor=False, audit_scores=False,
                    check_finite_difference=False, keep_white=False, fd_chart="relative"):
    """Advance one independently frozen center without changing any other row's draws."""
    start = perf_counter()
    center = prepare_center(context,row)
    block_size = context.opts["draw_block_size"]
    receipts, paired, stationary, bands = [],[],[],[]
    for offset in range(0, draws_per_center, block_size):
        size=min(block_size,draws_per_center-offset)
        raw, shared, physical, projected, receipt = source_draws(context,row,center,size,offset)
        paired.append(raw)
        stationary.append(shared)
        bands.append(physical)
        receipts.append(receipt)
    paired = np.concatenate(paired,axis=-1)
    receipt = {"center":row, "raw_GP_sha256":array_sha(paired), "draw_blocks":receipts,
               "independent_source_count":len(context.roster),"windows":{}}
    likelihood = center_likelihoods(context,center,paired)
    arrays = {"raw_GP":paired.transpose(0,2,1)}
    score_results,fd = {},{}
    if audit_scores or check_finite_difference:
        score_results,fd = same_observation_scores(context,row,center,paired,
            np.concatenate(stationary,axis=-1),np.concatenate(bands,axis=-1),
            check_finite_difference=check_finite_difference,compute_teacher=True,fd_chart=fd_chart)
    for window,positions in context.windows.items():
        values = likelihood[window]
        shape=(2,draws_per_center)
        white = values["white"].T.reshape(2,draws_per_center,len(positions))
        directions = context.independent[window]
        measured = white@directions.T
        exceed,joint = tail_counts(measured,context.opts["tail_probs"])
        arrays.update({window+"__"+name:np.asarray(val).reshape(shape)
                       for name,val in values.items() if name!="white"})
        if keep_white:
            arrays[window+"__white_GP"]=white
        arrays[window+"__fixed_projections"]=measured
        arrays[window+"__tail_events"]=exceed
        arrays[window+"__joint_tail_events"]=joint
        k4,k6 = projected[window]
        arms = center.arms[window]
        window_receipt = {
            "dimension":len(positions),
            "dense_logdet":center.factors[window].logdet,
            "min_dense_equilibrated_chol_diagonal":float(center.factors[window].lower.diagonal().min()),
            "tail_counts_by_law_prob_projection":exceed.sum(axis=1).tolist(),
            "joint_tail_count_by_law":joint.sum(axis=1).tolist(),
            "tail_denominator_per_law":draws_per_center,
            "mean_G_P_NLL_diff_per_dimension":{
                name:(-values[name+"_log_ratio"].reshape(shape).mean(axis=1)/len(positions)).tolist()
                for name in arms},
            "physical_k4_on_fixed_projections":k4.tolist(),
            "physical_k6_on_fixed_projections":k6.tolist(),
            "candidate_k4_and_k6_on_fixed_projections":{
                name:[x.tolist() for x in arm.projected_cumulants(directions)]
                for name,arm in arms.items()},
        }
        if tensor:
            from tdcii_v193_step065_tensor import audit_tensor
            names = list(arms)
            axes = arms[names[0]].fourth_atoms()[0]
            masses = np.stack([-arms[name].fourth_atoms()[1] for name in names])

            def batches():
                for _,_,col,_,c,s in walk_sources(context,center.foreground_weights,positions):
                    yield col,c,s

            window_receipt["tensor"]=audit_tensor(center.factors[window],batches,axes,masses,directions,
                retained_atoms=max(context.cfg["statistics"]["tensor_slice_refine_levels"]),
                exact_slices=len(positions) in context.cfg["statistics"]["exact_slice_dimensions"],candidate_names=names)
        if score_results:
            for name,data in score_results[window].items():
                if name.endswith("__finite_difference") or name.endswith("P_joint_score_teacher"):
                    arrays[window+"__"+name]=data
                else:
                    arrays[window+"__"+name]=data.reshape(shape)
        receipt["windows"][window]=window_receipt
    receipt["fixed_y"] = fd
    receipt["fixed_y_passed"] = all(item["scheme"]!="out_of_domain" and all(
        row["passed"] for check in item["windows"].values() for row in check.values()) for item in fd.values())
    receipt["wall_seconds"]=perf_counter()-start
    return receipt,arrays
