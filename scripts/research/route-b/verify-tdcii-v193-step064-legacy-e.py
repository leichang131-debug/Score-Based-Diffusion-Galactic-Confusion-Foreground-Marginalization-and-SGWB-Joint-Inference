#!/usr/bin/env python3
"""Replay the full-source explicit E only where its displacement is feasible."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from tdcii_explicit_density import ExplicitDensity, PhaseBlock, phase_blocks


CONFIG = Path("configs/research/route-b/v193-step064/protocol.json")
EXPLICIT = Path("configs/research/route-b/tdcii-v191-step025.json")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def require(accept, reason):
    if not accept:
        raise ValueError(reason)


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),np.finfo(float).tiny))


def build_blocks(source_dir,source,windows):
    """Retain every nonzero registered source quadrant under each selected marginal."""
    batch_by_window = {w:[] for w in windows}
    lookup = {}
    for key,take in windows.items():
        indices = np.full(source["matrix_dimension"],-1,dtype=np.int64)
        indices[take] = np.arange(len(take))
        lookup[key] = indices
    visited = np.zeros(source["source_count"],dtype=bool)
    moment_names = ("columns","source_rows","source_ids","cosine","sine")
    roster = np.load(source_dir/source["source_ids_file"]["file"],allow_pickle=False)
    for row in source["coefficient_files"]:
        file = source_dir/row["file"]
        require(digest(file)==row["sha256"],"Frozen coefficient batch failed its SHA-256")
        with np.load(file,allow_pickle=False) as data:
            cols,idx,ids,cosine,sine = (data[k] for k in moment_names)
        require(len(idx)==len(np.unique(idx)) and not visited[idx].any() and np.array_equal(roster[idx],ids),
                "Frozen source roster omitted or repeated a row")
        visited[idx] = True
        for key,indices in lookup.items():
            local = indices[cols]
            keep = local>=0
            if np.any(keep):
                batch_by_window[key].append((row["band_index"],local[keep],cosine[:,keep],sine[:,keep]))
    require(visited.all(),"Incomplete full-source mixture roster")
    return {key:phase_blocks(raw) for key,raw in batch_by_window.items()}


def axis_known_answer(delta):
    """Integrate each Gaussian pair in its own chart with independent quadrature."""
    x,w = hermegauss(12)
    w /= 2*np.sqrt(2*np.pi)
    plus = np.sqrt(1.-delta**2)*x + delta
    minus = np.sqrt(1.-delta**2)*x - delta
    return [abs(w@(plus**i+minus**i)-known) for i,known in
            ((0,1.),(1,0.),(2,1.),(4,3.-2*delta**4))]


def independent_terms(g,obs,axes,prec,basis,mass_total):
    """Expand ± scalar exponents independently of ExplicitDensity and check tensor rays."""
    qy = obs@g.q
    normal = g.log_normal-.5*np.sum(qy*obs,axis=1)
    aggregate = np.full(len(obs),np.log1p(-g.lam))
    polynomial = np.zeros(axes.shape[:2])
    calibrated_probability = 0.
    var = 1.-g.delta**2
    for b in g.blocks:
        t = (qy[:,b.block.columns]@b.block.vectors.T)*b.inv_norm
        epos = .5*(t*t-(t-g.delta)**2/var)
        eneg = .5*(t*t-(t+g.delta)**2/var)
        ell = np.logaddexp(epos,eneg)-np.log(2.)-.5*np.log(var)
        mass = g.lam*b.weights/mass_total
        group = logsumexp(np.log(mass)[None]+ell,axis=1)
        aggregate = np.logaddexp(aggregate,group)
        projection = np.einsum("ij,grj->igr",b.block.vectors,basis[:,:,b.block.columns],optimize=True)
        axes_values = projection*b.inv_norm[:,None,None]
        polynomial += 2*g.delta**4*np.einsum("i,igr->gr",mass,axes_values**4)
        calibrated_probability += float(mass.sum())
    return normal,aggregate,polynomial,calibrated_probability


def score_case(raw_matrix,raw_gp,registered_axes,unscaled,amp,lam,delta_cap,truth,tols):
    """Density normalization and exact fourth tensor on a feasible frozen case."""
    start = perf_counter()
    d = len(raw_matrix)
    scale = np.sqrt(np.diag(raw_matrix))
    covariance = raw_matrix/scale[:,None]/scale[None,:]
    covariance = .5*(covariance+covariance.T)
    blocks = [PhaseBlock(b.band,b.columns,b.vectors/scale[b.columns]) for b in unscaled]
    # Scaled data density plus the stable XYZ-to-original-coordinate Jacobian.
    normal_measure_shift = float(np.log(scale).sum()-(d//3)*np.log(6.))
    candidate = ExplicitDensity(covariance,None,blocks,amp,None,normal_measure_shift,lam,delta_cap)
    factor = np.linalg.cholesky(covariance)
    basis = solve_triangular(factor,registered_axes.reshape(-1,d).T,trans="T",lower=True).T
    basis = basis.reshape(registered_axes.shape)

    observed = raw_gp.reshape(-1,d)
    # Anchor has no generated observations. Deterministic raw engineering probes
    # make that law executable while staying outside the comparison cohort.
    if not len(observed):
        v = np.arange(1,d+1,dtype=np.float64)
        observed = (np.stack([np.sin(v*.51),np.cos(v*.17)])@factor.T)*scale
    observation = observed/scale
    value,_ = candidate.evaluate(observation)
    dense,ratio,directions,p = independent_terms(candidate,observation,registered_axes,candidate.q,basis,candidate.H)
    # Reconstruct -2 λ π δ⁴ exactly. Each candidate atom coefficient is the
    # physical signed-phase mass, establishing equality of the complete tensor.
    masses = np.concatenate([b.weights for b in candidate.blocks])
    model_masses = 2*candidate.delta**4*g_law_mass(candidate,masses)
    diagnostics = {
        "H_against_assembled_source_roster_relative":relative(candidate.H,truth["H"]),
        "full_signed_tensor_coefficients_relative":relative(model_masses,masses),
        "tensor_registered_rays_relative":relative(directions,truth["target"]),
        "independent_raw_likelihood_absolute_nat":float(np.max(np.abs(dense+ratio-value))),
        "mixture_mass_absolute":abs((1.-candidate.lam)+p-1.),
        "axis_quadrature_errors":axis_known_answer(candidate.delta),
    }
    require(max(diagnostics[key] for key in ("H_against_assembled_source_roster_relative",
                "full_signed_tensor_coefficients_relative","tensor_registered_rays_relative",
                "mixture_mass_absolute"))<=tols["tensor_contraction_relative_max"]
            and diagnostics["independent_raw_likelihood_absolute_nat"]<=tols["zero_correction_nat_max"]
            and max(diagnostics["axis_quadrature_errors"])<=tols["normalized_small_quadrature_abs_max"],
            "Feasible E failed the frozen exact density or tensor comparison")
    fit = value.reshape(2,-1) if len(raw_gp[0]) else np.empty((2,0))
    raw_ratio = (value-dense).reshape(2,-1) if len(raw_gp[0]) else np.empty((2,0))
    note = {**diagnostics,"full_source_atoms":len(masses),"H":candidate.H,"delta":candidate.delta,
            "raw_observations_by_law":int(raw_gp.shape[1]),"deterministic_anchor_probes":len(value) if not raw_gp.shape[1] else 0,
            "E_legacy_executable":True,
            "fourth_tensor_matches_physical_algebraically":True,
            "complete_tensor_difference_vs_D":"-||K_P||² by exact all-source atom identity",
            "cost_seconds":perf_counter()-start}
    if len(raw_gp[0]):
        note["average_log_ratio_nat_by_law"] = raw_ratio.mean(axis=1).tolist()
    return note,fit,raw_ratio


def g_law_mass(candidate,mass):
    return candidate.lam*mass/candidate.H


def run(protocol,panel,source_dir,dense_dir,out):
    start = perf_counter()
    cfg = read(protocol)
    pcfg = read(EXPLICIT)["design"]
    lam,delta_cap = pcfg["lambda"],pcfg["delta_max"]
    contract = digest(protocol)
    require(lam==cfg["models"]["lambda"] and delta_cap==cfg["models"]["delta_cap"]
            and cfg["legacy_sampling"]=={"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
            and not cfg["held_out_physical_confirmation_opened"] and not cfg["production_admitted"],
            "Frozen comparison scope or E capacity changed")
    cap = 2*lam*delta_cap**4
    panel_receipt = panel/"training-panel.json"
    if not panel_receipt.is_file():
        candidates = sorted(panel.glob("*.json"))
        require(len(candidates)==1,"Missing/ambiguous shared panel receipt")
        panel_receipt = candidates[0]
    registration = read(panel_receipt)
    source = read(source_dir/"source-bank.json")
    dense = read(dense_dir/"covariance-bank.json")
    require(registration["passed"] and registration["protocol_sha256"]==dense["protocol_sha256"]==contract
            and registration["source_bank_sha256"]==digest(source_dir/"source-bank.json")
            and registration["dense_bank_sha256"]==digest(dense_dir/"covariance-bank.json")
            and registration["frame_sha256"]==digest(panel/"frames.npz"),
            "E comparison is not bound to the accepted physical panel")
    require(registration["source_count"]==source["source_count"]==cfg["foreground"]["source_ids_count"]
            and registration["source_ids_sha256"]==source["source_ids_sha256"]==cfg["foreground"]["source_ids_sha256"],
            "E full-source roster differs")
    require(len(registration["centers"])==len(dense["nodes"])==len(cfg["centers"]),
            "E center listing differs from freeze")
    require(digest(source_dir/source["source_ids_file"]["file"])==source["source_ids_file"]["sha256"],
            "E source roster payload differs")
    steps = {w["id"]:w for w in cfg["windows"]}
    first,last = cfg["layout"]["full_fft_bin_inclusive"]
    full_dim = 12*(last-first+1)
    global_ids = np.arange(full_dim).reshape(2,-1,6)
    indices = {key:global_ids[:,np.asarray(w["fft_bins"])-first].ravel() for key,w in steps.items()}
    feasible = {key for key in indices
                if any(c["windows"][key]["H"]<cap for c in registration["centers"])}
    blocks = build_blocks(source_dir,source,{key:indices[key] for key in feasible})
    out.mkdir(parents=True,exist_ok=False)
    outcome,arrays = {},{}
    with np.load(panel/"frames.npz",allow_pickle=False) as f:
        axes = {name:f[name+"__axis"] for name in indices}
    for expected,center,node in zip(cfg["centers"],registration["centers"],dense["nodes"],strict=True):
        ident = center["id"]
        require(ident==expected["id"]==node["id"] and expected["theta"]==center["theta"]==node["theta"],
                "E target was moved relative to the frozen center")
        obs_path,matrix_file = panel/center["file"],dense_dir/node["file"]
        require(digest(obs_path)==center["sha256"] and digest(matrix_file)==node["sha256"],
                "Frozen observation or D matrix changed")
        raw_matrix = np.load(matrix_file,allow_pickle=False,mmap_mode="r")
        amp = np.sqrt(np.asarray(node["foreground_band_weights"]))
        notes = {}
        with np.load(obs_path,allow_pickle=False) as archive:
            gp = archive["raw_GP"]
            for key,ix in indices.items():
                data = gp[:,:,ix]
                source_H = center["windows"][key]["H"]
                require(relative(archive[key+"__H"],source_H)<=cfg["acceptance"]["moment_relative_max"],
                        "E physical fourth mass differs between data and receipt")
                required = float((source_H/(2*lam))**.25)
                if not source_H<cap:
                    notes[key] = {
                        "E_legacy_executable":False,"H":source_H,"delta_required":required,
                        "raw_observations_by_law":int(data.shape[1]),"failure":"Strict displacement cap exceeded",
                    }
                    continue
                truth = {"H":source_H,"target":archive[key+"__b"]}
                together = raw_matrix if len(ix)==full_dim else raw_matrix[np.ix_(ix,ix)]
                note,value,ratio = score_case(together,data,axes[key],blocks[key],amp,lam,
                                               delta_cap,truth,cfg["acceptance"])
                notes[key] = note
                tag = ident+"__"+key
                arrays[tag+"__raw_xyz_logpdf"] = value
                arrays[tag+"__logratio_to_D"] = ratio
        outcome[ident] = {"role":expected["role"],"windows":notes}
        print("06.4 E replay",ident,[x for x in notes if notes[x]["E_legacy_executable"]],flush=True)
    witness = out/"legacy-E.npz"
    np.savez_compressed(witness,**arrays)
    execution = {
        "stage":"v1.9.3 06.4 full-source explicit legacy E",
        "protocol_sha256":contract,"verifier_sha256":digest(__file__),
        "explicit_density_source_sha256":digest(Path("scripts/research/route-b/tdcii_explicit_density.py")),
        "old_E_config_sha256":digest(EXPLICIT),"panel_sha256":digest(panel_receipt),
        "covariance_bank_sha256":digest(dense_dir/"covariance-bank.json"),
        "source_bank_sha256":digest(source_dir/"source-bank.json"),
        "witness_sha256":digest(witness),
        "lambda":lam,"strict_delta_cap":delta_cap,"strict_H_cap":cap,
        "source_count":source["source_count"],"case_count":sum(len(x["windows"]) for x in outcome.values()),
        "executable_case_count":sum(m["E_legacy_executable"] for x in outcome.values() for m in x["windows"].values()),
        "scope":"Every nonzero coherent phase atom from the inherited source roster. At a feasible case, polynomial agreement uses all atom weights and every registered group ray. Anchor-only deterministic probes are outside the G/P comparison.",
        "released_draw_order":["G","P"],"centers":outcome,"legacy_sampling":cfg["legacy_sampling"],
        "held_out_physical_confirmation_opened":False,"production_admitted":False,
        "passed":True,"wall_seconds":perf_counter()-start,
    }
    with (out/"legacy-E.json").open("x") as file:
        json.dump(execution,file,indent=2,allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--dense",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.protocol,args.panel,args.source,args.dense,args.out)


if __name__=="__main__":
    main()
