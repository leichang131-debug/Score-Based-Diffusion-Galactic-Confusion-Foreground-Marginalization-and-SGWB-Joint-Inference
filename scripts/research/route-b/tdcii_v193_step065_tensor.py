"""Complete fourth-tensor comparison for independent random-phase sources."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve


PHASES = np.array([[1., 0.], [2.**-.5, 2.**-.5], [0., 1.], [-2.**-.5, 2.**-.5]])


def _precision(factor, dimension):
    eye = np.eye(dimension)
    if hasattr(factor, "lower") and hasattr(factor, "scale"):
        result = cho_solve((factor.lower, True), eye, check_finite=False)
        result /= factor.scale[:, None]
        result /= factor.scale[None, :]
        return result
    if hasattr(factor, "solve"):
        return factor.solve(eye)
    return factor.whiten_adjoint(factor.whiten(eye))


def _source_gram(precision, col, a, b):
    block = precision[np.ix_(col, col)]
    pa, pb = a@block, b@block
    aa, bb, ab = ((p*x).sum(axis=1) for p, x in ((pa,a),(pb,b),(pa,b)))
    slack = 64*np.finfo(float).eps*np.maximum(0., aa+bb)
    if np.any(aa < -slack) or np.any(bb < -slack):
        raise ArithmeticError("Source norm is negative in the white chart")
    return np.maximum(aa,0.),np.maximum(bb,0.),ab


def _exact_slices(pull, col, a, b, analytic, quadrature):
    x, y = a@pull[col], b@pull[col]
    xx, yy, xy = x*x, y*y, x*y
    cross = xx.T@yy
    analytic += (3.*(xx.T@xx+yy.T@yy)+cross+cross.T+4.*(xy.T@xy))*.125
    for u,v in PHASES:
        xphase = (u*x+v*y)**2
        quadrature += (xphase.T@xphase)*.25


@dataclass
class _Retained:
    limit: int
    rows: list
    mass: np.ndarray

    def append(self,col,a,b,phase_mass):
        new_mass = phase_mass.ravel()
        cutoff = self.mass[-1] if len(self.mass)==self.limit else 0.
        eligible = np.flatnonzero(new_mass>cutoff)
        if not eligible.size:
            return
        joined = np.concatenate((self.mass,new_mass[eligible]))
        order = np.argsort(-joined,kind="stable")[:self.limit]
        previous = len(self.mass)
        rows = []
        for index in order:
            if index < previous:
                rows.append(self.rows[index])
            else:
                row,phase = divmod(int(eligible[index-previous]),len(PHASES))
                u,v = PHASES[phase]
                rows.append((col,u*a[row]+v*b[row]))
        self.rows = rows
        self.mass = joined[order]

    def whiten(self,factor,dimension):
        if not self.rows:
            return np.empty((0,dimension)),np.empty(0),0.
        raw = np.zeros((dimension,len(self.rows)))
        for index,(cols,vector) in enumerate(self.rows):
            raw[cols,index] = vector
        white = factor.whiten(raw).T
        norms = np.linalg.norm(white,axis=1)
        mass = norms**4*.25
        relative = np.linalg.norm(mass-self.mass)/max(np.linalg.norm(mass),np.finfo(float).tiny)
        return white/norms[:,None],mass,float(relative)


def _slice_stats(squared_axes,weights):
    total = float(weights@((squared_axes@squared_axes.T)**2)@weights)
    diag = weights@(squared_axes**2)
    diag_squared = float(diag@diag)
    return diag,diag_squared,max(0.,(total-diag_squared)*.5)


def _norm_bracket(top, remaining, mass, extra_lower=0.):
    floor = max(top,extra_lower)
    return [floor,max(floor,min(top+remaining,mass))]


def _endpoint(q,cross,physical):
    delta = [q-2.*cross[1],q-2.*cross[0]]
    relative = [v/n**2 for v in delta for n in physical] if physical[0]>0. else []
    return {"model_norm_squared":q,"physical_contraction":list(cross),
            "physical_norm":list(physical),"raw_squared_error_delta":delta,
            "relative_squared_error_delta":[min(relative),max(relative)] if relative else None}


def audit_tensor(factor,batches,axes,candidate_masses,probe_axis,*,retained_atoms=512,
                 exact_slices=False,candidate_names=None):
    """Compare negative rank-one model atoms against physical P and zero-K4 D.

    Batches yield a window-local support and amplitude-scaled cosine/sine
    matrices. Candidate masses are nonnegative; their tensor carries a minus
    sign. Mixed-coordinate errors count each i<j once. The full squared-error
    contrast uses the whole source roster, even when the physical norm and
    coordinate-slice contrasts use certified all-coordinate intervals.
    """
    axes = np.asarray(axes,dtype=float)
    probes = np.asarray(probe_axis,dtype=float)
    weights = np.atleast_2d(np.asarray(candidate_masses,dtype=float))
    if axes.ndim!=2 or not axes.shape[0] or not axes.shape[1]:
        raise ValueError("Expected a nonempty shared row frame")
    n_axes,dimension = axes.shape
    if (probes.ndim!=2 or not len(probes) or probes.shape[1]!=dimension or weights.shape[1]!=n_axes
            or not np.isfinite(axes).all() or not np.isfinite(probes).all()
            or not np.isfinite(weights).all() or np.any(weights<0.)):
        raise ValueError("Invalid direction bank or candidate masses")
    combined = np.vstack((probes,axes))
    if not np.allclose(np.linalg.norm(combined,axis=1),1.,rtol=0.,atol=1e-10):
        raise ValueError("All tensor atom and probe rows must have unit white norm")
    if not isinstance(retained_atoms,(int,np.integer)) or retained_atoms<1:
        raise ValueError("The retained atom limit must be positive")
    names = list(range(len(weights))) if candidate_names is None else list(candidate_names)
    if len(names)!=len(weights) or len(set(names))!=len(names):
        raise ValueError("The candidate names must be unique and match the mass rows")

    pull = factor.whiten_adjoint(combined.T)
    precision = _precision(factor,dimension)
    coord_pull = factor.whiten_adjoint(np.eye(dimension)) if exact_slices else None
    coord = np.zeros((dimension,dimension)) if exact_slices else None
    phase_coord = np.zeros_like(coord) if exact_slices else None
    retained = _Retained(retained_atoms,[],np.empty(0))
    sources,active,atoms = 0,0,0
    mass,phase_total,raw_atom_squared,second = 0.,0.,0.,0.
    k4,k4_phase,k6 = (np.zeros(len(combined)) for _ in range(3))
    for col,a,b in batches():
        col = np.asarray(col)
        a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        if (col.ndim!=1 or col.dtype.kind not in "iu" or np.any(col<0) or np.any(col>=dimension)
                or len(np.unique(col))!=len(col) or a.ndim!=2 or a.shape!=b.shape
                or a.shape[1]!=len(col) or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("A source batch has invalid support or waveform quadratures")
        sources += len(a)
        if not (len(a) and len(col)):
            continue
        aa,bb,ab = _source_gram(precision,col,a,b)
        active += int(np.count_nonzero(aa+bb))
        second += float(np.sum(aa+bb)*.5)
        mass += float(np.sum((3.*(aa*aa+bb*bb)+2.*aa*bb+4.*ab*ab)*.125))
        x,y = a@pull[col],b@pull[col]
        amplitude2 = x*x+y*y
        k4 += .375*np.sum(amplitude2**2,axis=0)
        k6 += 1.25*np.sum(amplitude2**3,axis=0)
        phase_mass = np.empty((len(a),len(PHASES)))
        for index,(u,v) in enumerate(PHASES):
            phase_norm2 = u*u*aa+v*v*bb+2.*u*v*ab
            phase_mass[:,index] = phase_norm2**2*.25
            k4_phase += .25*np.sum((u*x+v*y)**4,axis=0)
        atoms += int(np.count_nonzero(phase_mass))
        phase_total += float(phase_mass.sum())
        raw_atom_squared += float(np.sum(phase_mass**2))
        retained.append(col,a,b,phase_mass)
        if exact_slices:
            _exact_slices(coord_pull,col,a,b,coord,phase_coord)
    return _release(factor,axes,weights,probes,names,retained,sources,active,atoms,
                    second,mass,phase_total,raw_atom_squared,k4,k4_phase,k6,coord,phase_coord)


def _release(factor,axes,weights,probes,names,retained,sources,active,atoms,second,mass,phase_mass,
             raw_atom_squared,k4,k4_phase,k6,coord,phase_coord):
    dimension = axes.shape[1]
    n_probe = len(probes)
    exact_slices = coord is not None
    top_axes,top_mass,white_error = retained.whiten(factor,dimension)
    complete = len(top_mass)==atoms
    retained_mass = float(top_mass.sum())
    rounding = abs(mass-phase_mass)+abs(retained_mass-float(retained.mass.sum()))+1e-12*mass
    remainder = 0. if complete else max(0.,mass-retained_mass)+rounding
    top_squared = float(top_mass@((top_axes@top_axes.T)**4)@top_mass)
    top_norm = float(np.sqrt(top_squared))
    dimensional_bound = mass/np.sqrt(dimension*(dimension+2.)/3.)
    full_norm = ([top_norm]*2 if complete else
                 _norm_bracket(top_norm,remainder,mass+rounding,
                               max(dimensional_bound,np.sqrt(raw_atom_squared))))

    tiny = np.finfo(float).tiny
    top_axis_squared = top_axes**2
    top_diag,top_diag_squared,top_mixed_squared = _slice_stats(top_axis_squared,top_mass)
    coordinate_closure = None
    if exact_slices:
        true_diag = coord.diagonal()
        diag_squared = float(true_diag@true_diag)
        mixed_squared = max(0.,(float(np.sum(coord**2))-diag_squared)*.5)
        diag_norm,mixed_norm = [float(np.sqrt(diag_squared))]*2,[float(np.sqrt(mixed_squared))]*2
        coordinate_closure = float(np.linalg.norm(coord-phase_coord)/max(np.linalg.norm(coord),tiny))
    else:
        true_diag = top_diag
        diag_norm = _norm_bracket(np.sqrt(top_diag_squared),remainder,mass+rounding)
        mixed_norm = _norm_bracket(np.sqrt(top_mixed_squared),remainder*.5,(mass+rounding)*.5)

    phys_probe,phys_axis = k4[:n_probe],k4[n_probe:]
    probe_norm = [float(np.linalg.norm(phys_probe))]*2
    gram4 = (axes@axes.T)**4
    axes_squared = axes**2
    probe_gram4 = (probes@axes.T)**4
    top_overlap = (top_axis_squared@axes_squared.T)**2
    candidates={}
    for name,w in zip(names,weights,strict=True):
        model_diag,model_diag_squared,model_mixed_squared = _slice_stats(axes_squared,w)
        exact_cross = float(w@phys_axis)
        diag_cross = float(true_diag@model_diag)
        if exact_slices:
            all_cross=0.
            for begin in range(0,dimension,128):
                end = min(begin+128,dimension)
                model = (axes_squared[:,begin:end].T*w)@axes_squared
                all_cross += float(np.sum(coord[begin:end]*model))
        else:
            all_cross = float(top_mass@top_overlap@w)
        mixed_cross = max(0.,(all_cross-diag_cross)*.5)
        # The omitted nonnegative atoms have total whitened mass at most
        # remainder. For each unit v, sum_i v_i^4<=1 and
        # sum_{i<j} v_i^2 v_j^2 <= 1/2. The model slice is PSD, so
        # M_ij <= sqrt(M_ii M_jj) <= its two largest distinct diagonal entries.
        largest = np.partition(model_diag,-2)[-2:] if dimension>1 else np.zeros(2)
        tile_max = float(np.sqrt(largest.prod()))
        missing_diag = 0. if exact_slices else remainder*float(np.max(model_diag))
        missing_mixed = 0. if exact_slices else remainder*.5*min(tile_max,np.sqrt(model_mixed_squared))
        model_probe = probe_gram4@w
        direction_cross = float(model_probe@phys_probe)
        candidates[str(name)] = {
            "model_atom_mass":float(w.sum()),
            "model_atom_mass_absolute_error":abs(float(w.sum())-mass),
            "model_atom_mass_relative_error":abs(float(w.sum())-mass)/max(mass,tiny),
            "axis_k4_magnitudes":w.tolist(),
            "projection_k4":(-model_probe).tolist(),
            "full":_endpoint(float(w@gram4@w),[exact_cross]*2,full_norm),
            "diagonal":_endpoint(model_diag_squared,[diag_cross,diag_cross+missing_diag],diag_norm),
            "mixed":_endpoint(model_mixed_squared,[mixed_cross,mixed_cross+missing_mixed],mixed_norm),
            "direction":_endpoint(float(model_probe@model_probe),[direction_cross]*2,probe_norm),
        }
    return {
        "dimension":dimension,
        "projection_count":n_probe,
        "candidate_axis_count":len(axes),
        "physical":{
            "source_count":sources,"active_source_count":active,"phase_atom_count":atoms,
            "retained_atom_count":len(top_mass),"retained_atom_limit":int(retained.limit),
            "complete_phase_roster_retained":complete,
            "exact_coordinate_slices":bool(exact_slices or complete),
            "second_trace":second,"total_atom_mass":mass,"retained_atom_mass":retained_mass,
            "omitted_atom_mass_upper":remainder,"rounding_slack":rounding,
            "full_norm":full_norm,"diagonal_norm":diag_norm,"mixed_norm":mixed_norm,
            "projection_k4":(-phys_probe).tolist(),"projection_k6":k6[:n_probe].tolist(),
            "axis_k4":(-phys_axis).tolist(),"coordinate_phase_closure_relative_error":coordinate_closure,
            "mass_phase_closure_relative_error":abs(mass-phase_mass)/max(mass,tiny),
            "direction_phase_closure_relative_error":float(np.linalg.norm(k4-k4_phase)/max(np.linalg.norm(k4),tiny)),
            "retained_precision_vs_white_relative_error":white_error,
        },
        "candidates":candidates,
    }
