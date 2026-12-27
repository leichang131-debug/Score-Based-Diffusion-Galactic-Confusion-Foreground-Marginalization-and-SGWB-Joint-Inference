#!/usr/bin/env python3
"""Exact coherent fourth cumulants and normalized-model capacity on the 06.3 panel."""
import argparse
from hashlib import file_digest, sha256
import json
from math import floor, sqrt
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import expit

from sgwb_diffusion.physics.foreground import target_band_power
from tdcii_v193_step062_gaussian import DenseGaussian

CONFIG = Path("configs/research/route-b/v193-step063/protocol.json")
KERNEL = Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz")
E_CONFIG = Path("configs/research/route-b/tdcii-v191-step025.json")
B_CONFIG = Path("configs/research/route-b/tdcii-v191-step028-redo.json")
WEIGHTS = Path("results/research/route-b/v191-step028-redo/weights")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_hash(array,dtype="<f8"):
    return sha256(np.ascontiguousarray(array,dtype=dtype)).hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def write(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,allow_nan=False,indent=2)
        stream.write("\n")


def close_rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))


def geometric_closure(a,b,i,j):
    """K_ijkl via the symmetric pair lift, with no full observed d^4 allocation."""
    aa,bb = a[:,i]*a[:,j],b[:,i]*b[:,j]
    ab = a[:,i]*b[:,j]+b[:,i]*a[:,j]
    return -3/8*(aa.T@aa+bb.T@bb)-1/8*(aa.T@bb+bb.T@aa+ab.T@ab)


def phase_lift(a,i,j):
    u = a[:,i]*a[:,j]
    return -.25*(u.T@u)


def expand_symmetric(lifted,dimension):
    i,j = np.triu_indices(dimension)
    pair_index = np.zeros((dimension,dimension),dtype=np.int64)
    pair_index[i,j] = np.arange(len(i))
    pair_index[j,i] = np.arange(len(i))
    return lifted[np.ix_(pair_index.ravel(),pair_index.ravel())].reshape((dimension,)*4)


def init_probes(cfg):
    keys = cfg["tensor"]
    seed = np.random.SeedSequence([keys["projection_rng_root"],keys["projection_rng_role"]])
    return np.random.Generator(np.random.PCG64(seed)).standard_normal(
        (cfg["layout"]["full_real_dimension"],keys["projection_count"]))


def project_probe(probes, indices, count):
    directions = probes[indices].copy()
    directions /= np.linalg.norm(directions,axis=0)
    qr,r = np.linalg.qr(directions[:,:count])
    return directions.T, (qr*np.sign(np.diag(r))).T


def caps(theta):
    """Track each old family's configured ceiling and the archived 60D B mass."""
    b_cfg = read(B_CONFIG)
    e_cfg = read(E_CONFIG)
    b_lam,b_delta = (b_cfg["dictionary"][key] for key in ("lambda_value","delta_limit"))
    e_lam,e_delta = (e_cfg["design"][key] for key in ("lambda","delta_max"))
    bounds = np.asarray(b_cfg["design"]["bounds"])
    q = 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1
    with np.load(WEIGHTS/"physical-anchor.npz",allow_pickle=False) as a:
        base = a["anchor_bias"]+q@a["anchor_linear"]+(q*q)@a["anchor_square"]
    seeded = {}
    for seed in b_cfg["streams"]["initialization"]:
        path = WEIGHTS/f"physical-B-{seed}.npz"
        with np.load(path,allow_pickle=False) as state:
            activation = np.tanh(q@state["hidden_in"]+state["hidden_bias"])
            residual = np.tanh(state["residual_bias"]+q@state["residual_linear"]+activation@state["hidden_out"])
            limit = b_cfg["post_screen"].get("residual_logit_limit",b_cfg["post_screen"].get("residual_cap",.15))
            delta = np.nextafter(b_delta,0.)*expit(base[0]+limit*residual[0])**.25
        seeded[str(seed)] = {"H_fitted_scatter_only":float(2*b_lam*delta**4),
                             "delta_fitted_scatter_only":float(delta),"weights_sha256":digest(path)}
    return {
        "B":{"lambda":b_lam,"delta_strict_max":b_delta,"H_strict_cap":2*b_lam*b_delta**4},
        "E":{"lambda":e_lam,"delta_strict_max":e_delta,"H_strict_cap":2*e_lam*e_delta**4},
        "B_60D_seeded":seeded,
    }


class TensorMoments:
    """Exact phase sums for sparse source quadratures after window whitening."""

    def __init__(self, covariance, band_moments, ratio, fft_bins, cfg, full_probes, n_sources):
        total = cfg["layout"]["full_real_dimension"]
        first = cfg["layout"]["full_fft_bin_inclusive"][0]
        self.indices = np.arange(total).reshape(2,total//12,6)[:,np.asarray(fft_bins)-first].ravel()
        d = len(self.indices)
        block = covariance if d==len(covariance) else covariance[np.ix_(self.indices,self.indices)]
        self.fitted = DenseGaussian.factor(block)
        # Source norms need only precision on the two-day physical source support.
        inverse = cho_solve((self.fitted.lower,True),np.eye(d),check_finite=False)
        inverse = (inverse+inverse.T)*.5
        self.precision = inverse/self.fitted.scale[:,None]/self.fitted.scale[None,:]
        trace = 0.
        for weight,moment in zip(ratio,band_moments,strict=True):
            selected = moment if d==len(covariance) else moment[np.ix_(self.indices,self.indices)]
            trace += weight*np.einsum("ij,ji->",self.precision,selected)
        self.source_trace = float(trace)
        self.columns = np.full(total,-1,dtype=np.int64)
        self.columns[self.indices] = np.arange(d)
        self.directions,self.subspace = project_probe(full_probes,self.indices,cfg["tensor"]["explicit_subspace_dimension"])
        self.pull = self.fitted.whiten_adjoint(self.directions.T)
        self.subspace_pull = self.fitted.whiten_adjoint(self.subspace.T)
        self.coord_pull = self.fitted.whiten_adjoint(np.eye(d)) if d==60 else None
        angles = np.pi*np.asarray(cfg["tensor"]["source_four_phases_rad_over_pi"])
        self.phases = np.column_stack((np.cos(angles),np.sin(angles)))
        self.pair_i,self.pair_j = np.triu_indices(len(self.subspace))
        pairs = len(self.pair_i)
        self.n_active = 0
        self.trace = 0.
        self.h = np.zeros(2)
        self.jensen = 0.
        self.squared_self = 0.
        self.projection = np.zeros((2,len(self.directions)))
        self.tensor = np.zeros((2,pairs,pairs))
        self.coords = None if self.coord_pull is None else np.zeros((2,d,d))
        self.phase_mass_by_row = np.zeros((n_sources,len(self.phases)))

    def append(self, selected, rows, c, s, amplitude):
        u,v = amplitude*c, amplitude*s
        precision = self.precision[np.ix_(selected,selected)]
        pu,pv = u@precision,v@precision
        aa = np.einsum("ij,ij->i",pu,u)
        bb = np.einsum("ij,ij->i",pv,v)
        ab = np.einsum("ij,ij->i",pu,v)
        energy = (aa+bb)*.5
        self.n_active += int(np.count_nonzero(energy>0.))
        self.trace += float(energy.sum())
        self.jensen += float(energy@energy)
        self.h[0] += np.sum((3*(aa**2+bb**2)+2*aa*bb+4*ab**2)/8)
        a,b = u@self.pull[selected],v@self.pull[selected]
        a8,b8 = u@self.subspace_pull[selected],v@self.subspace_pull[selected]
        self.projection[0] -= 3/8*np.sum((a*a+b*b)**2,axis=0)
        self.tensor[0] += geometric_closure(a8,b8,self.pair_i,self.pair_j)
        if self.coords is not None:
            ac,bc = u@self.coord_pull[selected],v@self.coord_pull[selected]
            a2,b2,axb = ac*ac,bc*bc,ac*bc
            self.coords[0] -= 3/8*(a2.T@a2+b2.T@b2)+(a2.T@b2+b2.T@a2+4*axb.T@axb)/8
        for i,(x,y) in enumerate(self.phases):
            phase_quad = x*x*aa+y*y*bb+2*x*y*ab
            squared_norm = phase_quad*phase_quad
            self.h[1] += .25*squared_norm.sum()
            self.squared_self += float(np.dot(squared_norm,squared_norm)/16)
            self.phase_mass_by_row[rows,i] = squared_norm*.25
            self.projection[1] -= .25*np.sum((x*a+y*b)**4,axis=0)
            self.tensor[1] += phase_lift(x*a8+y*b8,self.pair_i,self.pair_j)
            if self.coords is not None:
                phase_sq = (x*ac+y*bc)**2
                self.coords[1] -= .25*(phase_sq.T@phase_sq)

    def chosen_atoms(self):
        """Select the 512 largest exact phase masses, with deterministic tie breaking."""
        order = np.argsort(-self.phase_mass_by_row.ravel(),kind="stable")[:512]
        require(np.all(self.phase_mass_by_row.ravel()[order]>0), "Too few nonzero phase atoms")
        rows, phases = np.unravel_index(order,self.phase_mass_by_row.shape)
        return rows,phases,self.phase_mass_by_row.ravel()[order]


def top_atom_grams(states,source_bank,entries,ratio,source_batch_index,limit):
    selections = {name:state.chosen_atoms() for name,state in states.items()}
    raw = {name:np.zeros((len(state.indices),len(selections[name][0]))) for name,state in states.items()}
    filled = {name:np.zeros(len(value[0]),dtype=bool) for name,value in selections.items()}
    necessary = sorted({int(batch) for rows,_,_ in selections.values() for batch in source_batch_index[rows]})
    for index in necessary:
        entry = entries[index]
        with np.load(source_bank/entry["file"],allow_pickle=False) as b:
            cols,take,c,s = (b[name] for name in ("columns","source_rows","cosine","sine"))
        invert = {int(row):i for i,row in enumerate(take)}
        amp = sqrt(ratio[entry["band_index"]])
        for key,state in states.items():
            rows,phase,_ = selections[key]
            saved = np.flatnonzero(source_batch_index[rows]==index)
            if not len(saved):
                continue
            rel = [invert[row] for row in rows[saved]]
            x,y = state.phases[phase[saved]].T
            mapped = state.columns[cols]
            mask = mapped>=0
            phase_vectors = amp*(x[:,None]*c[rel][:,mask]+y[:,None]*s[rel][:,mask])
            raw[key][np.ix_(mapped[mask],saved)] = phase_vectors.T
            filled[key][saved] = True
    results = {}
    for key,state in states.items():
        require(filled[key].all(),"Did not materialize every selected phase atom")
        columns = state.fitted.whiten(raw[key])
        gram = columns.T@columns
        ranked = np.square(np.einsum("ij,ij->j",columns,columns))/4
        _,_,raw_mass = selections[key]
        internal_error = close_rel(gram.diagonal()**2/4,ranked)
        require(internal_error<=limit,"Selected atom Gram diagonal and native whitening do not close")
        results[key] = (selections[key],gram,ranked,internal_error,close_rel(raw_mass,ranked))
    return results


def release_stats(candidate,models,n_all,tol,atoms):
    d = len(candidate.indices)
    t = np.stack([expand_symmetric(x,len(candidate.subspace)) for x in candidate.tensor])
    h = float(candidate.h[0])
    lower_all = candidate.source_trace**2 / n_all
    lower_active = candidate.source_trace**2 / candidate.n_active
    (rows,phases,raw_mass),gram,mass,atom_error,raw_atom_gap = atoms
    gram_fourth_sums = np.sum(gram**4,axis=1)
    top_norm = float(np.sqrt(gram_fourth_sums.sum()/16))
    remainder = max(0.,h-float(mass.sum()))
    frob_lower = max(h/sqrt(d*(d+2)/3),float(np.linalg.norm(t[0])),sqrt(candidate.squared_self),top_norm)
    frob = (frob_lower,min(h,top_norm+remainder))
    orthogonal_closure = close_rel(candidate.subspace@candidate.subspace.T,np.eye(len(candidate.subspace)))
    gates = {
        "fourth_double_trace_analytic_vs_phase_relative":close_rel(candidate.h[0],candidate.h[1]),
        "second_trace_analytic_vs_assembled_gram_relative":close_rel(candidate.trace,candidate.source_trace),
        "fourth_directions_analytic_vs_phase_relative":close_rel(*candidate.projection),
        "fourth_complete_subspace_analytic_vs_phase_relative":close_rel(*t),
        "orthonormal_subspace_relative":orthogonal_closure,
        "top_atom_white_norm_relative":atom_error,
    }
    if candidate.coords is not None:
        gates.update(fourth_60D_diagonal_and_mixed_relative=close_rel(*candidate.coords),
                     fourth_60D_double_trace_relative=close_rel(-candidate.coords[0].sum(),h))
    require(h>0 and frob[0]<=frob[1]*(1+tol)
            and h >= candidate.jensen*(1-tol)
            and candidate.jensen >= lower_active*(1-tol) >= lower_all*(1-tol)**2,
            "Expected ordered Frobenius and phase/Jensen bounds")
    capacity = {}
    for method in ("B","E"):
        model = models[method]
        cap = model["H_strict_cap"]
        delta = (h/(2*model["lambda"]))**.25
        capacity[method] = {
            **model, "H_over_cap":h/cap,"required_single_active_delta":delta,
            "exact_double_trace_exceeds_cap":h>=cap,
            "roster_jensen_bound_exceeds_cap":lower_all>=cap,
            "active_source_jensen_bound_exceeds_cap":lower_active>=cap,
            "minimum_number_simultaneously_active_axes_at_existing_cap":floor(h/cap)+1,
        }
    stats = {
        "dimension":d, "source_count":candidate.n_active, "trace(C_inverse_C_GB)":candidate.source_trace,
        "rho":candidate.source_trace/d, "H_P":h,
        "jensen_sum_source_mean_energy_squared":candidate.jensen,
        "jensen_lower_all_roster":lower_all, "jensen_lower_active_roster":lower_active,
        "tensor_frobenius_lower":frob[0],"tensor_frobenius_upper":frob[1],
        "tensor_frobenius_self_lower":sqrt(candidate.squared_self),
        "tensor_frobenius_subspace_lower":float(np.linalg.norm(t[0])),
        "tensor_frobenius_top_atoms_lower":top_norm,"tensor_omitted_atom_double_trace":remainder,
        "top_atom_raw_precision_vs_direct_whitening_relative_diagnostic":raw_atom_gap,
        "shape_gates_relative":gates, "passed_numerical":max(gates.values())<=tol,
        "capacity":capacity,
    }
    if candidate.coords is not None:
        stats["B_60D_seeded"] = models["B_60D_seeded"]
    fields = {
        "H_analytic":h, "H_phase":candidate.h[1], "jensen":candidate.jensen,
        "trace_solve":candidate.source_trace,"trace_sources":candidate.trace,
        "source_count":candidate.n_active,"frobenius_self_squared":candidate.squared_self,
        "frobenius_bounds":np.asarray(frob),
        "top_atom_rows":rows,"top_atom_phases":phases,"top_atom_trace_mass":mass,
        "top_atom_raw_precision_mass":raw_mass,
        "top_atom_gram_diag":gram.diagonal().copy(),"top_atom_gram_fourth_sums":gram_fourth_sums,
        "projection_closed":candidate.projection[0],"projection_phase":candidate.projection[1],
        "subspace_tensor_closed":t[0],"subspace_tensor_phase":t[1],
    }
    if candidate.coords is not None:
        fields.update(coord_iijj_closed=candidate.coords[0],coord_iijj_phase=candidate.coords[1])
    return stats,fields


def center_ratios(theta,records):
    with np.load(KERNEL,allow_pickle=False) as k:
        indices = k["populated_band_indices"]
        require([row["catalogue_band_index"] for row in records] == indices.tolist(),
                "Rebuilt foreground moment planes are permuted")
        return target_band_power(k["band_edges_hz"],theta[2:6],k["hubble_si"].item(),
                                 k["reference_frequency_hz"].item(),
                                 order=k["quadrature_order"].item())[indices] / k["uncut_catalogue_power"]


def authenticate_bank(protocol,cfg,source_bank,dense_bank):
    source_record = read(source_bank/"source-bank.json")
    dense_record = read(dense_bank/"covariance-bank.json")
    require(source_record["protocol_sha256"] == dense_record["protocol_sha256"] == digest(protocol)
            and source_record["passed"]
            and source_record["source_ids_sha256"] == cfg["foreground"]["source_ids_sha256"]
            and source_record["source_count"] == cfg["foreground"]["source_ids_count"]
            and dense_record["foreground_moments_receipt_sha256"] == digest(source_bank/"source-bank.json")
            and max(source_record["moment_witness"].values())<=cfg["acceptance"]["moment_and_tensor_relative_max"],
            "Physical bank has mismatched protocol, roster or prior moment closure")
    require(len(dense_record["nodes"])==len(cfg["centers"]), "Wrong registered parameter center count")
    for row in [*source_record["moments"],*source_record["coefficient_files"],source_record["source_ids_file"]]:
        require(digest(source_bank/row["file"]) == row["sha256"],f"Changed source-bank payload {row['file']}")
    ids = np.load(source_bank/source_record["source_ids_file"]["file"],allow_pickle=False)
    require(ids.shape == (source_record["source_count"],) and array_hash(ids,"<i8")==source_record["source_ids_sha256"],
            "Source ID roster did not round-trip")
    return source_record,dense_record,ids


def run(protocol,source_bank,dense_bank,output):
    begin = perf_counter()
    cfg = read(protocol)
    source,dense,ids = authenticate_bank(protocol,cfg,source_bank,dense_bank)
    require(cfg["tensor"]["source_four_phases_rad_over_pi"] == [0,.25,.5,.75],
            "Unexpected separated phase quadrature")
    specs = {row["id"]:row["fft_bins"] for level in cfg["ladders"] for row in level["windows"]}
    require(len(specs)==14,"Changed ladder denominator")
    probes = init_probes(cfg)
    miniset,rank = (cfg["tensor"][key] for key in ("explicit_subspace_dimension","projection_count"))
    require(miniset == 8 and rank == 24, "Frozen projection dimensions changed")
    planes = [np.load(source_bank/row["file"],mmap_mode="r",allow_pickle=False) for row in source["moments"]]
    tolerance = cfg["acceptance"]["moment_and_tensor_relative_max"]
    output.mkdir(parents=True,exist_ok=False)
    results = []
    arrays = {window: {} for window in specs}
    for i,(center,row) in enumerate(zip(cfg["centers"],dense["nodes"],strict=True)):
        start = perf_counter()
        require(row["index"]==i and row["theta"]==center["theta"],"Dense center improperly indexed")
        path = dense_bank/row["file"]
        require(digest(path)==row["sha256"],f"Changed dense covariance at center {i}")
        covariance = np.load(path,mmap_mode="r",allow_pickle=False)
        theta = np.array(center["theta"])
        ratio = center_ratios(theta,source["moments"])
        require(np.max(np.abs(ratio/row["foreground_band_weights"]-1.)) <= tolerance,
                "Galaxy source amplitudes and D use different power weights")
        model_limits = caps(theta)
        states = {win:TensorMoments(covariance,planes,ratio,bins,cfg,probes,len(ids)) for win,bins in specs.items()}
        source_batch = np.full(len(ids),-1,dtype=np.int64)
        for number,entry in enumerate(source["coefficient_files"]):
            with np.load(source_bank/entry["file"],allow_pickle=False) as b:
                cols,take,raw_ids,c,s = (b[name] for name in ("columns","source_rows","source_ids","cosine","sine"))
                require(np.array_equal(raw_ids,ids[take]) and len(take)==entry["count"]
                        and len(np.unique(take))==len(take) and np.all(source_batch[take]<0),
                        "Tensor source order must match the physical source bank")
                source_batch[take] = number
            amplitude = sqrt(ratio[entry["band_index"]])
            for state in states.values():
                mapped = state.columns[cols]
                active = mapped>=0
                if active.any():
                    state.append(mapped[active],take,c[:,active],s[:,active],amplitude)
        require(np.all(source_batch>=0),"Lost or duplicate source during tensors")
        gram = top_atom_grams(states,source_bank,source["coefficient_files"],ratio,source_batch,tolerance)
        summary = {}
        for key,value in states.items():
            metrics,fields = release_stats(value,model_limits,len(ids),tolerance,gram[key])
            summary[key] = metrics
            for field,measure in fields.items():
                arrays[key].setdefault(field,[]).append(measure)
            if i==0:
                arrays[key]["projection_directions"] = value.directions
                arrays[key]["subspace_directions"] = value.subspace
                if key in {"five-scattered","f395-0"}:
                    atom_gram = gram[key][1]
                    arrays[key]["top_atom_anchor_gram_packed_upper"] = atom_gram[np.triu_indices(len(atom_gram))]
        results.append({"index":i,"id":center["id"],"theta":center["theta"],"windows":summary,
                        "wall_seconds":perf_counter()-start})
        print(f"06.3 tensor {i+1}/{len(cfg['centers'])}: full H={summary['f395-0']['H_P']:.8g}, "
              f"scatter H={summary['five-scattered']['H_P']:.8g} ({results[-1]['wall_seconds']:.1f}s)",flush=True)
        write(output/f"center-{i:02d}.json",results[-1])
    fields = {f"{window}__{key}":np.asarray(values)
              for window,measurements in arrays.items() for key,values in measurements.items()}
    witness = output/"tensor-witness.npz"
    np.savez_compressed(witness,theta=np.asarray([x["theta"] for x in cfg["centers"]]),**fields)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = {
        "stage":"v1.9.3 06.3 source-based fourth cumulants and old normalized model capacity",
        "protocol_sha256":digest(protocol),"script_sha256":digest(Path(__file__)),
        "source_bank_sha256":digest(source_bank/"source-bank.json"),
        "dense_covariance_bank_sha256":digest(dense_bank/"covariance-bank.json"),
        "witness_sha256":digest(witness),"projection_root":cfg["tensor"]["projection_rng_root"],
        "projection_role":cfg["tensor"]["projection_rng_role"],
        "B_config_sha256":digest(B_CONFIG),"E_config_sha256":digest(E_CONFIG),
        "source_count":len(ids),"source_ids_sha256":source["source_ids_sha256"],
        "phase_epoch_tcb_s":source["phase_epoch_tcb_s"],
        "full_tensor_representation":"K=-1/4 sum of all source and four merged phase vectors' fourth outer powers. Reconstruct each white atom from the complete sparse raw + coherent sine/cosine bank and the selected full D Cholesky factor.",
        "full_tensor_evidence":"Exact negative double trace, deterministic Frobenius bounds including top-512 phase-atom Gram fourth-power row sums, 24 exact contractions, exact full tensor restricted to eight orthonormal white coordinates, and 60x60 K_iijj on the five-scattered control. Full O(d^4) array is implicit.",
        "frobenius_bounds_precision_scope":"Bounds are exact algebra evaluated in FP64, without interval rounding. Phase atoms are ranked in the sparse raw precision support, then directly whitened with the dense D factor. Directly whitened masses and Gram row sums determine the bound. Raw dense precision mass is a chart-conditioning diagnostic.",
        "anchor_top_atom_full_gram_windows":["five-scattered","f395-0"],
        "registered_selector_count":len(specs),"independent_new_center_count":len(cfg["centers"])-1,
        "explicit_subspace_dimension":miniset,"projection_count_per_selector":rank,
        "closure_relative_max":tolerance,"centers":results,
        "passed":all(x["passed_numerical"] for r in results for x in r["windows"].values()),
        "wall_seconds":perf_counter()-begin,"peak_rss_bytes":rss*(1 if sys.platform=="darwin" else 1024),
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
    }
    write(output/"tensor-receipt.json",receipt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=CONFIG)
    ap.add_argument("--source-bank",type=Path,required=True)
    ap.add_argument("--dense-bank",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    opts = ap.parse_args()
    run(opts.protocol,opts.source_bank,opts.dense_bank,opts.out)


if __name__ == "__main__":
    main()
