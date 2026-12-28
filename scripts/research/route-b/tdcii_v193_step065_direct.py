"""Deterministic blocked source whitening and all-coordinate fourth contractions."""

import ctypes
from ctypes import POINTER, c_double, c_int
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular


def _accelerate():
    try:
        library = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        multiply = library.cblas_dgemm
    except (OSError, AttributeError):
        return None
    pointer = POINTER(c_double)
    multiply.argtypes = [c_int]*6+[c_double,pointer,c_int,pointer,c_int,c_double,pointer,c_int]
    multiply.restype = None
    return multiply


_ACCELERATE = _accelerate()


def matmul(left,right):
    """Double-precision GEMM. Use platform BLAS when available."""
    if _ACCELERATE is None:
        return left@right
    left,right = (np.asarray(a,dtype=np.float64,order="C") for a in (left,right))
    m,k = left.shape
    inner,n = right.shape
    if k!=inner:
        raise ValueError("Mismatched dimensions for matrix multiplication")
    result = np.empty((m,n),dtype=np.float64)
    pointer = POINTER(c_double)
    _ACCELERATE(101,111,111,m,n,k,1.,left.ctypes.data_as(pointer),k,
                right.ctypes.data_as(pointer),n,0.,result.ctypes.data_as(pointer),n)
    return result


def _norm_ratio(candidate,reference):
    return float(np.linalg.norm(candidate-reference) /
                 max(np.linalg.norm(reference),np.finfo(float).tiny))


def _input_batch(batch,dimension):
    col,cosine,sine = (np.asarray(a) for a in batch)
    if (col.dtype.kind not in "iu" or col.ndim!=1 or np.any(col<0) or np.any(col>=dimension)
            or len(np.unique(col))!=len(col) or cosine.ndim!=2 or cosine.shape!=sine.shape
            or cosine.shape[1]!=len(col) or not np.isfinite(cosine).all() or not np.isfinite(sine).all()):
        raise ValueError("Invalid sparse source batch")
    return col,cosine,sine


def _direct_check(factor,col,raw,white,metrics):
    original = np.zeros((len(factor.scale),len(raw)))
    original[col] = raw.T
    truth = factor.whiten(original).T
    if not np.isfinite(truth).all():
        raise ArithmeticError("Nonfinite reference whitening")
    gap = _norm_ratio(white,truth)
    vector_norm = np.linalg.norm(truth,axis=1)
    error_norm = np.linalg.norm(white-truth,axis=1)
    gap_per_row = float(np.max(error_norm/np.maximum(vector_norm,np.finfo(float).tiny)))
    squared_norm = (truth*truth).sum(axis=1)
    mass_gap = _norm_ratio(np.sum(white*white,axis=1)**2,squared_norm**2)
    metrics["direct_whitening_relative"] = max(metrics["direct_whitening_relative"],gap)
    metrics["worst_direct_whitening_row_relative"] = max(metrics["worst_direct_whitening_row_relative"],gap_per_row)
    metrics["direct_atom_mass_relative"] = max(metrics["direct_atom_mass_relative"],mass_gap)
    metrics["direct_reference_rows"] += len(raw)


def _check_rank(frame,weights,probes):
    if (frame.ndim!=2 or not len(frame) or not frame.shape[1] or weights.ndim!=2 or not len(weights)
            or weights.shape[1]!=len(frame) or probes.ndim!=2 or probes.shape[1]!=frame.shape[1]
            or not len(probes) or np.any(weights<0)
            or not all(np.isfinite(state).all() for state in (frame,weights,probes))):
        raise ValueError("Invalid model atoms, coefficients or probes")
    for group in (frame,probes):
        if not np.allclose(np.linalg.norm(group,axis=1),1.,atol=1e-10,rtol=0.):
            raise ValueError("Frame and probe rows must be unit vectors")


class _PhaseRetention:
    """Fixed slots avoid copying the entire retained direction bank per batch."""

    def __init__(self,capacity,dimension):
        self.capacity=capacity
        self.axes=np.empty((capacity,dimension))
        self.mass=np.empty(0)
        self.slots=np.empty(0,dtype=int)

    def update(self,white,mass):
        cutoff=max(0.,self.mass[-1] if len(self.mass)==self.capacity else 0.)
        chosen=np.flatnonzero(mass>cutoff)
        if not len(chosen):
            return
        pool=np.concatenate((self.mass,mass[chosen]))
        keep=np.argsort(-pool,kind="stable")[:self.capacity]
        is_old=keep<len(self.mass)
        kept_slots=self.slots[keep[is_old]]
        released=np.ones(self.capacity,dtype=bool)
        released[kept_slots]=False
        new_slots=np.flatnonzero(released)[:np.count_nonzero(~is_old)]
        new_rows=chosen[keep[~is_old]-len(self.mass)]
        norm=(4.*mass[new_rows])**.25
        self.axes[new_slots]=white[new_rows]/norm[:,None]
        self.mass=pool[keep]
        self.slots=np.concatenate((kept_slots,new_slots))
        self.slots[is_old]=kept_slots
        self.slots[~is_old]=new_slots

    def contents(self):
        return self.axes[self.slots],self.mass


def _phase_batch(cosine,sine):
    yield cosine
    yield np.sqrt(.5)*(cosine+sine)
    yield sine
    yield np.sqrt(.5)*(sine-cosine)


def _endpoint(model_sq,cross,truth_norm):
    raw = [model_sq-2.*cross[1],model_sq-2.*cross[0]]
    rates = [v / n**2 for v in raw for n in truth_norm] if truth_norm[0]>0. else []
    return {"model_norm_squared":float(model_sq),"physical_contraction":list(map(float,cross)),
            "physical_norm":list(map(float,truth_norm)),"raw_squared_error_delta":list(map(float,raw)),
            "relative_squared_error_delta":list(map(float,(min(rates),max(rates)))) if rates else None}


def _accumulate_active(white_a,white_b,squared_axes,stats,exact_mixed):
    aa,bb,ab = white_a**2,white_b**2,white_a*white_b
    covariance_rows = .5*(aa+bb).sum(axis=0)
    stats["white_foreground_variance"] += covariance_rows
    norm_a,norm_b,cross = (part.sum(axis=1) for part in (aa,bb,ab))
    h_by_source = (3.*(norm_a**2+norm_b**2)+2.*norm_a*norm_b+4.*cross**2)*.125
    diag_by_source = (3.*(aa**2+bb**2)+6.*ab**2)*.125
    stats["physical_diagonal"] += diag_by_source.sum(axis=0)
    stats["active_source_count"] += int(np.count_nonzero(h_by_source))
    if exact_mixed:
        ma,mb,mc = (matmul(part,squared_axes) for part in (aa,bb,ab))
        stats["coordinate_total_axis_cross"] += (
            (3.*(ma**2+mb**2)+2.*ma*mb+4.*mc**2)*.125).sum(axis=0)
    new_mass = np.zeros(len(white_a))
    phase_self,phase_count = 0.,0
    for phase in _phase_batch(white_a,white_b):
        phase_squared = phase**2
        stats["phase_diagonal"] += .25*np.sum(phase_squared**2,axis=0)
        mass = .25*np.sum(phase_squared,axis=1)**2
        stats["retainer"].update(phase,mass)
        new_mass += mass
        phase_self += float(mass@mass)
        phase_count += int(np.count_nonzero(mass))
    stats["H"] += float(h_by_source.sum())
    stats["quadrature_H"] += float(new_mass.sum())
    stats["phase_self_squared"] += phase_self
    stats["phase_atom_count"] += phase_count
    stats["mass_phase_max_relative"] = max(stats["mass_phase_max_relative"],
        _norm_ratio(new_mass,h_by_source))
    return float(h_by_source.sum()),float(new_mass.sum())


def direct_tensor(factor,batches,axes,candidate_masses,probes,*, candidate_names=None,
                  block_rows=320,retained_atoms=4096,exact_mixed=True,reference_batches=(0,277,719)):
    """All-source fourth contractions in the existing equilibrated Cholesky chart.

    Each sparse raw source batch supplies native column indices and quadratures.
    Coordinates outside sparse support are exact zeros. Both whitening and the
    blocked exact mixed contractions share the same physical vectors across arms.
    The retained 4096 bound and exact fallback each cover the full coordinate
    denominator. An exact fallback can be evaluated in the same traversal.
    """
    axes = np.asarray(axes,dtype=float)
    masses = np.atleast_2d(np.asarray(candidate_masses,dtype=float))
    probes = np.asarray(probes,dtype=float)
    _check_rank(axes,masses,probes)
    dimension = axes.shape[-1]
    if not isinstance(block_rows,(int,np.integer)) or block_rows<1:
        raise ValueError("block_rows must be positive")
    if not isinstance(retained_atoms,(int,np.integer)) or retained_atoms<1:
        raise ValueError("retained atom limit must be positive")
    names = list(range(len(masses))) if candidate_names is None else list(candidate_names)
    if len(names)!=len(masses) or len(set(names))!=len(names):
        raise ValueError("Expected one unique candidate name per mass row")
    if len(factor.scale)!=dimension or np.asarray(factor.lower).shape!=(dimension,dimension):
        raise ValueError("Factor does not match the native coordinate layout")
    begin = perf_counter()
    # A^{-1} applied to sparse supported scaled inputs. This never squares the
    # condition in a precision matrix. The original triangular solve is
    # independently replayed for deterministic source quadrature witnesses.
    inverse_transpose = np.ascontiguousarray(solve_triangular(
        factor.lower,np.eye(dimension),check_finite=False,lower=True).T)
    squared_axes = np.ascontiguousarray((axes**2).T)
    directions = np.vstack((probes,axes))
    pulled = factor.whiten_adjoint(directions.T)
    stats = {
        "source_count":0,"active_source_count":0,"phase_atom_count":0,
        "H":0.,"quadrature_H":0.,"phase_self_squared":0.,"physical_diagonal":np.zeros(dimension),
        "white_foreground_variance":np.zeros(dimension),"phase_diagonal":np.zeros(dimension),
        "coordinate_total_axis_cross":np.zeros(len(axes)),
        "retainer":_PhaseRetention(retained_atoms,dimension),
        "mass_phase_max_relative":0.,
    }
    metrics = {"direct_whitening_relative":0.,"worst_direct_whitening_row_relative":0.,
               "direct_atom_mass_relative":0.,"direct_reference_rows":0}
    physical_k4,phase_k4,physical_k6 = (np.zeros(len(directions)) for _ in range(3))
    phase_factor = np.sqrt(.5)
    batch_mass_records = []
    start_source = perf_counter()
    for number,batch in enumerate(batches()):
        col,a,b = _input_batch(batch,dimension)
        stats["source_count"] += len(a)
        h_pair = np.zeros(2)
        if len(col) and len(a):
            inv = inverse_transpose[col]
            scale = factor.scale[col]
            pull = pulled[col]
            for first in range(0,len(a),block_rows):
                x,y = a[first:first+block_rows],b[first:first+block_rows]
                white_a = matmul(x/scale,inv)
                white_b = matmul(y/scale,inv)
                if not np.isfinite(white_a).all() or not np.isfinite(white_b).all():
                    raise FloatingPointError("Nonfinite white foreground quadratures")
                if first==0 and number in reference_batches:
                    pick = np.unique(np.linspace(0,len(x)-1,8,dtype=int))
                    matrix = np.concatenate((x[pick],y[pick],(x[pick]+y[pick])*phase_factor),axis=0)
                    witness = np.concatenate((white_a[pick],white_b[pick],
                                              (white_a[pick]+white_b[pick])*phase_factor),axis=0)
                    _direct_check(factor,col,matrix,witness,metrics)
                h_pair += _accumulate_active(white_a,white_b,squared_axes,stats,exact_mixed)
                ca,sa = matmul(x,pull),matmul(y,pull)
                amp2 = ca**2+sa**2
                physical_k4 += .375*np.sum(amp2**2,axis=0)
                physical_k6 += 1.25*np.sum(amp2**3,axis=0)
                phase_k4 += .25*np.sum(ca**4+sa**4+(.5*(ca+sa)**2)**2+(.5*(sa-ca)**2)**2,axis=0)
        batch_mass_records.append(h_pair)
    if not stats["source_count"]:
        raise ValueError("Empty source roster")
    stats["retained_axes"],stats["retained_masses"] = stats.pop("retainer").contents()
    stats["source_sec"] = perf_counter()-start_source
    stats["inverse_setup_sec"] = start_source-begin
    return _finish(stats,metrics,axes,masses,probes,names,physical_k4,phase_k4,
                   physical_k6,np.asarray(batch_mass_records),exact_mixed,retained_atoms)


def _partial_norm(axes,masses,power,block=256):
    accumulated=0.
    for first in range(0,len(axes),block):
        end=first+block
        gram=matmul(axes[first:end],axes.T)**power
        accumulated += float(masses[first:end]@(gram@masses))
    return max(0.,accumulated)


def _retention(cap,stats,model_squared,model_masses,diagonal_model):
    complete = len(stats["retained_masses"])==stats["phase_atom_count"]
    h,u = stats["H"],stats["quadrature_H"]
    t,axes=stats["retained_masses"][:cap],stats["retained_axes"][:cap]
    retained=float(t.sum())
    eps_h = abs(h-u)+1e-12*h
    omitted = 0. if complete and cap>=len(stats["retained_masses"]) else max(0.,h-retained)+eps_h
    # Each discarded norm² <= sqrt(4 mass_cap). An inclusive bound remains
    # valid for equal masses and for the union of all physically active batches.
    rho = 2*np.sqrt(t[-1])*(1.+1e-10) if len(t) and omitted else 0.
    squared_axes=axes**2
    partial_atom_cross = (matmul(squared_axes,model_squared)**2).T@t
    cross_partial = model_masses@partial_atom_cross
    diag_retained = t@(squared_axes**2)
    diag_partial = diagonal_model@diag_retained
    released_mixed = np.maximum(0.,(cross_partial-diag_partial)*.5)
    # An omitted atom with unit white direction v contributes
    # beta*v_i²*v_j², whose i<j sum is <= beta/2.
    # M_ij <= sqrt(M_ii*M_jj) by PSD, hence a bound from the top distinct pair.
    largest=np.partition(diagonal_model,-2,axis=1)[:,-2:] if diagonal_model.shape[1]>1 else np.zeros(
        (len(diagonal_model),2))
    max_model_pair=np.sqrt(np.prod(largest,axis=1))
    # Sum of the omitted mixed physical entries also <= rho times the
    # trace of its matched covariance / 2. The unused phase covariance is
    # positive semidefinite and bounded above by the whole source covariance.
    trace=float(np.sum(stats["white_foreground_variance"]))
    burden=min(omitted, rho*trace)*.5
    # Direct phases also give a positive matched second moment:
    # covariance = 1/4 Σ p p^T, and β=1/4||p||^4. Bound each
    # omitted projected coordinate sum using Cauchy and its exact
    # remaining diagonal second moment. Subtract the known omitted
    # diagonal fourth overlap before converting to strict i<j.
    retained_cov_diag = (.5*np.sqrt(t))@squared_axes
    cov_remainder = np.maximum(0., stats["white_foreground_variance"]-retained_cov_diag)
    cov_remainder += 1e-10*stats["white_foreground_variance"]
    total_axis_bound = rho*np.minimum(
        (model_squared**2).T@cov_remainder,
        (model_squared.T@cov_remainder)*model_squared.max(axis=0))
    diag_remainder_by_model = diagonal_model@np.maximum(0.,stats["physical_diagonal"]-diag_retained)
    positive_tolerance = 1e-10*(diagonal_model@stats["physical_diagonal"])
    projected_mixed_bound = .5*np.maximum(0.,model_masses@total_axis_bound-diag_remainder_by_model+positive_tolerance)
    if not omitted:
        projected_mixed_bound.fill(0.)
    return {"retained_count":len(t),"retained_mass":retained,"omitted_mass_upper":omitted,
            "omitted_norm_squared_upper":float(rho),
            "mixed_lower_by_model":released_mixed,
            "mixed_upper_by_model":released_mixed+np.minimum(burden*max_model_pair,projected_mixed_bound),
            "retained_diagonal":diag_retained,"retained_total_axis_cross":partial_atom_cross,
            "retained_covariance_diagonal":retained_cov_diag}


def _finish(stats,metrics,axes,masses,probes,names,k4,k4_phase,k6,batch_mass,exact_mixed,retained_atoms):
    start=perf_counter()
    d=axes.shape[1]
    tiny=np.finfo(float).tiny
    physical_diag=stats["physical_diagonal"]
    diag_norm=float(np.linalg.norm(physical_diag))
    k4_probe,k4_axis=k4[:len(probes)],k4[len(probes):]
    probe_norm=float(np.linalg.norm(k4_probe))
    m_squared = np.ascontiguousarray((axes**2).T)
    diag_model=masses@(axes**4)
    diag_q=np.sum(diag_model**2,axis=1)
    ax_self=(matmul(m_squared.T,m_squared))**2
    slice_q=np.einsum("ai,ij,aj->a",masses,ax_self,masses,optimize=True)
    mix_q=np.maximum(0.,(slice_q-diag_q)*.5)
    cross_diag_atom = (axes**4)@physical_diag
    cross_diag=masses@cross_diag_atom
    cross_total_atom=stats["coordinate_total_axis_cross"]
    cross_mix_atom=None
    if exact_mixed:
        mixed=0.5*(cross_total_atom-cross_diag_atom)
        cancellation=1e-10*(cross_total_atom+cross_diag_atom)
        if np.any(mixed < -cancellation):
            raise ArithmeticError("Exact mixed coordinate contraction is negative beyond rounding")
        cross_mix_atom=np.maximum(0.,mixed)
    levels = sorted({min(1024,retained_atoms),retained_atoms})
    retained={cap:_retention(cap,stats,m_squared,masses,diag_model) for cap in levels}
    top=retained[retained_atoms]
    h,remaining=stats["H"],top["omitted_mass_upper"]
    top_axes,top_mass=stats["retained_axes"],stats["retained_masses"]
    top_full=np.sqrt(_partial_norm(top_axes,top_mass,4))
    floor=max(top_full,h/np.sqrt(d*(d+2.)/3.),np.sqrt(stats["phase_self_squared"]))
    full_norm=[floor,max(floor,min(h+1e-12*h,top_full+remaining))]
    top_diag=top["retained_diagonal"]
    top_slice=_partial_norm(top_axes**2,top_mass,2)
    top_mixed=np.sqrt(max(0.,.5*(top_slice-float(top_diag@top_diag))))
    # K_ij >= 0; sum_{i<j} K_ij=(H-trace(K))/2 provides a
    # cheap absolute mixed norm upper bound with all coordinates.
    mix_ceiling = max(top_mixed,.5*max(0.,h-physical_diag.sum())+1e-12*h)
    mix_norm=[top_mixed,min(mix_ceiling,top_mixed+.5*remaining)]
    q_full=np.einsum("ai,ij,aj->a",masses,matmul(axes,axes.T)**4,masses,optimize=True)
    probe_model=masses@((probes@axes.T)**4).T
    cases={}
    for idx,key in enumerate(names):
        w=masses[idx]
        c_full=float(w@k4_axis)
        c_proj=float(probe_model[idx]@k4_probe)
        q_proj=float(probe_model[idx]@probe_model[idx])
        q_diag=float(diag_q[idx]); c_diag=float(cross_diag[idx]); q_mix=float(mix_q[idx])
        retained_modes={}
        for limit,row in retained.items():
            interval=[float(row["mixed_lower_by_model"][idx]),float(row["mixed_upper_by_model"][idx])]
            bound=_endpoint(q_mix,interval,mix_norm)
            error=1e-10*(q_mix+2.*interval[1])
            bound["guarded_delta"]=[float(np.nextafter(bound["raw_squared_error_delta"][0]-error,-np.inf)),
                                    float(np.nextafter(bound["raw_squared_error_delta"][1]+error,np.inf))]
            retained_modes[str(limit)]=bound
        bracket=retained_modes[str(retained_atoms)]["guarded_delta"]
        straddled=bracket[0]<=0.<=bracket[1]
        if cross_mix_atom is None:
            mixed_term=retained_modes[str(retained_atoms)].copy()
            mode="unresolved_certificate" if straddled else "certified_nonnegative_phase_bound"
        else:
            c_mix=float(w@cross_mix_atom)
            mixed_term=_endpoint(q_mix,[c_mix,c_mix],mix_norm)
            mode="exact_fallback" if straddled else "exact_supersedes_certificate"
        if cross_mix_atom is not None:
            cancellation_scale = .5*float(w@(cross_total_atom+cross_diag_atom))
            rounding = 1e-10*(q_mix + 2.*max(c_mix,cancellation_scale))
            signed = mixed_term["raw_squared_error_delta"][0]
            mixed_term["guarded_delta"] = [float(np.nextafter(signed-rounding,-np.inf)),
                                           float(np.nextafter(signed+rounding,np.inf))]
            mixed_term["cross_positive_cancellation_scale"] = cancellation_scale
        cases[str(key)]={
            "model_atom_mass":float(w.sum()),
            "model_atom_mass_absolute_error":abs(float(w.sum())-h),
            "model_atom_mass_relative_error":abs(float(w.sum())-h)/max(h,tiny),
            "axis_k4_magnitudes":w.tolist(),"projection_k4":(-probe_model[idx]).tolist(),
            "full":_endpoint(q_full[idx],[c_full,c_full],full_norm),
            "diagonal":_endpoint(q_diag,[c_diag,c_diag],[diag_norm]*2),"mixed":mixed_term,
            "direction":_endpoint(q_proj,[c_proj,c_proj],[probe_norm]*2),
            "mixed_mode":mode,"mixed_retention_history":retained_modes,
        }
    report={"dimension":d,"projection_count":len(probes),"candidate_axis_count":len(axes),
            "physical":{
                "source_count":stats["source_count"],"active_source_count":stats["active_source_count"],
                "phase_atom_count":stats["phase_atom_count"],"retained_atom_count":top["retained_count"],
                "retained_atom_limit":retained_atoms,"exact_coordinate_slices":exact_mixed,
                "complete_phase_roster_retained":top["retained_count"]==stats["phase_atom_count"],
                "second_trace":float(stats["white_foreground_variance"].sum()),
                "total_atom_mass":h,"retained_atom_mass":top["retained_mass"],
                "omitted_atom_mass_upper":remaining,"rounding_slack":1e-12*h+abs(h-stats["quadrature_H"]),
                "full_norm":list(map(float,full_norm)),"diagonal_norm":[diag_norm]*2,
                "mixed_norm":list(map(float,mix_norm)),"projection_k4":(-k4_probe).tolist(),
                "projection_k6":k6[:len(probes)].tolist(),"axis_k4":(-k4_axis).tolist(),
                "coordinate_phase_closure_relative_error":_norm_ratio(physical_diag,stats["phase_diagonal"]),
                "mass_phase_closure_relative_error":abs(h-stats["quadrature_H"])/max(h,tiny),
                "direction_phase_closure_relative_error":_norm_ratio(k4,k4_phase),
            },"candidates":cases,"whitening":metrics,
            "cost_seconds":{"source_pass":stats["source_sec"],"inverse_setup":stats["inverse_setup_sec"],
                            "finish":perf_counter()-start},
            "blas":"Accelerate dgemm" if _ACCELERATE else "NumPy matmul"}
    witness={"physical_diagonal":physical_diag,"phase_diagonal":stats["phase_diagonal"],
             "coordinate_diagonal_axis_cross":cross_diag_atom,
             "native_fourth_axis":-k4_axis,"projected_fourth":-k4_probe,
             "projected_sixth":k6[:len(probes)],"batch_H":batch_mass,
             "retained_masses":top_mass,"white_foreground_variance":stats["white_foreground_variance"]}
    for cap,row in retained.items():
        witness[f"retained_{cap}_diagonal"] = row["retained_diagonal"]
        witness[f"retained_{cap}_total_axis_cross"] = row["retained_total_axis_cross"]
        witness[f"retained_{cap}_covariance_diagonal"] = row["retained_covariance_diagonal"]
    if exact_mixed:
        witness["coordinate_total_axis_cross"]=cross_total_atom
        witness["coordinate_mixed_axis_cross"]=cross_mix_atom
    return {"tensor":report,"certificate":witness}
