"""Nonorthogonal source-phase dictionary and exact fourth-tensor oracle screening."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import brentq, nnls

from tdcii_explicit_tensor import DIMENSION, FREQUENCY_BLOCKS, compare_tensors


def white_axes(templates, transform):
    """Map raw templates to the current fixed-chart white coordinates."""
    white = templates @ transform
    length = np.linalg.norm(white, axis=1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Every retained phase direction must have a finite nonzero response")
    return white/length[:, None]


def _top_rows(priority, source, phase, cap):
    """Select most massive rows, with ties resolved by source and phase ordinal."""
    return np.lexsort((phase, source, -priority))[:cap]


def _pool(batches, transforms, amplitudes, norm2, cap, duplicate_cosine=1.-1e-10):
    """Retain mass-ranked source-phase candidates in each raw frequency block."""
    dim = transforms.shape[-1]
    if dim != DIMENSION:
        raise ValueError("This source ordering is defined for the frozen two-day projection")
    packed = np.arange(dim).reshape(2,5,6)
    group_for_column = np.empty(dim, dtype=np.int64)
    for group, columns in enumerate(FREQUENCY_BLOCKS):
        group_for_column[packed[:,columns,:].ravel()] = group
    grouped = [None]*len(FREQUENCY_BLOCKS)
    precision = transforms @ transforms.transpose(0,2,1)
    cursor = 0
    root2 = np.sqrt(2.)
    for band, columns, cos, sin in batches:
        groups = group_for_column[columns]
        if not np.all(groups == groups[0]):
            raise ValueError("A phase packet cannot span disconnected supports")
        group = int(groups[0])
        source = np.arange(cursor,cursor+len(cos), dtype=np.int64)
        cursor += len(cos)
        q_block = precision[:,columns[:, None],columns]
        for phase, local in enumerate((cos,(cos+sin)/root2,sin,(sin-cos)/root2)):
            eligible = np.any(local != 0, axis=1)
            if not eligible.any():
                continue
            locally = local[eligible]
            source_ids = source[eligible]
            white_norm_sq = np.einsum("ri,sij,rj->sr",locally,q_block,locally,optimize=True)
            mass = np.mean(amplitudes[:,band,None]**4 * white_norm_sq**2/norm2[:,None],axis=0)
            if not np.all(np.isfinite(mass) & (mass > 0)):
                raise ValueError("Degenerate ranked phase weight")
            phases = np.full(len(locally),phase,dtype=np.int64)
            take = _top_rows(mass,source_ids,phases,cap)
            vectors = np.zeros((len(take),dim))
            vectors[:,columns] = locally[take]
            entry = (mass[take], source_ids[take], phases[take], vectors)
            if grouped[group] is not None:
                entry = tuple(np.concatenate((before,new),axis=0)
                              for before,new in zip(grouped[group],entry,strict=True))
            use = _top_rows(entry[0],entry[1],entry[2],cap)
            grouped[group] = tuple(value[use] for value in entry)
    if any(entry is None for entry in grouped):
        raise ValueError("Missing candidate sources in a registered frequency block")
    mass, source, phase, raw = (np.concatenate(group,axis=0) for group in zip(*grouped,strict=True))
    support = np.concatenate([np.full(len(entry[0]),i,dtype=np.int64) for i,entry in enumerate(grouped)])
    v = raw/np.linalg.norm(raw,axis=1,keepdims=True)
    sign = np.sign(v[np.arange(len(v)),np.argmax(np.abs(v),axis=1)])
    v *= sign[:,None]
    good = []
    for i in _top_rows(mass,source,phase,len(mass)):
        if not good or np.max(np.abs(v[good] @ v[i])) < duplicate_cosine:
            good.append(int(i))
    good = np.asarray(good,dtype=np.int64)
    return dict(templates=v[good],mass_score=mass[good],source_index=source[good],
                phase_index=phase[good],group=support[good],
                pool_count_before_antipodal_screen=len(v),pool_count=len(good))


def select_dictionary(batches, train_transforms, train_amplitudes, caches,
                      sizes=(64,128,256), top_per_group=256):
    """Build one nested dictionary from training parameters only.

    The six callers' training geometries set the prescreen mass rank and the
    equally centered, physical-norm-scaled fourth tensor matching pursuit.
    The raw template identity is fixed for all subsequent likelihood calls.
    """
    transforms, amplitudes = np.asarray(train_transforms), np.asarray(train_amplitudes)
    if transforms.shape != (6,DIMENSION,DIMENSION) or len(amplitudes) != 6:
        raise ValueError("Dictionary selection must use precisely the six registered training geometries")
    if tuple(sizes) != (64,128,256) or top_per_group != 256:
        raise ValueError("Unregistered dictionary count or phase-pool budget")
    ref_norms = np.array([compare_tensors(caches,t,a,np.eye(DIMENSION))["norm_ref_squared"]
                          for t,a in zip(transforms,amplitudes,strict=True)])
    if not np.all(np.isfinite(ref_norms) & (ref_norms > 0)):
        raise ValueError("Invalid physical tensor scale for matching pursuit")
    pool = _pool(batches,transforms,amplitudes,ref_norms,top_per_group)
    raw = pool["templates"]
    if len(raw) < max(sizes):
        raise ValueError("Too few unique physical phase directions")
    gram = np.zeros((len(raw),len(raw)))
    target = np.zeros(len(raw))
    for t,a,norm in zip(transforms,amplitudes,ref_norms,strict=True):
        axes = white_axes(raw,t)
        gram += (axes@axes.T)**4/norm
        truth = compare_tensors(caches,t,a,axes)
        target -= truth["k4_ref"]/norm
    gram /= len(transforms)
    target /= len(transforms)
    diag = np.diag(gram)
    available = np.ones(len(raw),dtype=bool)
    residual = target.copy()
    subset, gains, steps = [], [], []
    for _ in range(max(sizes)):
        improvement = np.where(available,np.maximum(residual,0.)**2/diag,-np.inf)
        maxima = np.flatnonzero(improvement == improvement.max())
        canonical = np.lexsort((pool["phase_index"][maxima],pool["source_index"][maxima]))
        winner = int(maxima[canonical[0]])
        step = max(0.,float(residual[winner]/diag[winner]))
        available[winner] = False
        residual -= step*gram[:,winner]
        subset.append(winner)
        gains.append(float(improvement[winner]))
        steps.append(step)
    chosen = np.asarray(subset,dtype=np.int64)
    return dict(
        **{k:pool[k][chosen] for k in ("templates","mass_score","source_index","phase_index","group")},
        pool_count_before_antipodal_screen=pool["pool_count_before_antipodal_screen"],
        pool_count=pool["pool_count"],
        pool_templates=raw,pool_mass_score=pool["mass_score"],
        pool_source_index=pool["source_index"],pool_phase_index=pool["phase_index"],
        pool_group=pool["group"],
        training_norms=ref_norms,pursuit_order=chosen,pursuit_gain=np.array(gains),
        pursuit_step=np.array(steps),pursuit_gram=gram,pursuit_target=target)


def constrained_oracle(gram, target, cap, ridge=1e-13):
    """Solve the convex nonnegative Gram system with a total-strength bound."""
    gram, target = np.asarray(gram), np.asarray(target)
    scale = float(np.max(np.abs(target)))
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Invalid positive oracle mass scale")
    rank = len(target)
    factor = cholesky((gram+gram.T)*.5+np.eye(rank)*ridge)
    scaled = target/scale
    total_cap = cap/scale

    def unconstrained(multiplier):
        rhs = solve_triangular(factor.T,scaled-multiplier,lower=True)
        return nnls(factor,rhs,maxiter=max(1000,12*rank))[0]

    a = unconstrained(0.)
    multiplier = 0.
    if a.sum() > total_cap:
        midpoint = brentq(lambda mu: unconstrained(mu).sum()-total_cap,
                           0.,float(scaled.max()),xtol=2e-14,rtol=1e-13)
        a = unconstrained(midpoint)
        multiplier = float(midpoint*scale)
    a = a*scale
    g = gram @ a-target+multiplier
    active = a>np.finfo(float).eps*scale
    # KKT is calculated against the unregularized target. The ridge is
    # only used for numerical conditioning of the optimizer.
    kkt = max(np.max(np.maximum(-g,0.))/scale,
              np.max(np.abs(g[active]),initial=0.)/scale,
              max(0.,-a.min())/scale,
              max(0.,a.sum()-cap)/cap,
              abs(multiplier*(cap-a.sum()))/(cap*scale))
    return a,multiplier,float(kkt)


def oracle_screen(caches, transform, amplitudes, templates, probe_directions,
                  sizes=(64,128,256), mass_cap=.965**4, lambda_value=.5):
    """Compute the normalized density's achievable moments in each nested prefix."""
    templates, probes = np.asarray(templates), np.asarray(probe_directions)
    axes = white_axes(templates,transform)
    geometry = np.vstack((probes,axes))
    exact = compare_tensors(caches,transform,amplitudes,geometry)
    true_probe = exact["k4_ref"][:len(probes)]
    b = -exact["k4_ref"][len(probes):]
    if not np.all(np.isfinite(b) & (b >= 0)):
        raise ValueError("The physical phase law must have nonpositive projected fourth cumulants")
    gram = (axes @ axes.T)**4
    squared_axes = axes**2
    probe_map = (probes @ axes.T)**4
    norm2 = exact["norm_ref_squared"]
    if not (np.isfinite(norm2) and norm2>0 and 0<lambda_value<=1):
        raise ValueError("Invalid reference tensor norm or explicit mass")
    shapes = (len(sizes),len(templates))
    strengths = np.zeros(shapes)
    tensor_difference = np.zeros(len(sizes))
    tensor_error = np.zeros(len(sizes))
    cross_terms = np.zeros(len(sizes))
    kkt = np.zeros(len(sizes))
    dual = np.zeros(len(sizes))
    delta = np.zeros(len(sizes))
    masses = np.zeros(len(sizes))
    active = np.zeros(len(sizes),dtype=np.int64)
    slices = np.zeros((len(sizes),squared_axes.shape[1],squared_axes.shape[1]))
    k4 = np.zeros((len(sizes),len(probes)))
    for i,k in enumerate(sizes):
        G = gram[:k,:k]
        a,dual[i],kkt[i] = constrained_oracle(G,b[:k],mass_cap)
        strengths[i,:k] = a
        masses[i] = a.sum()
        delta[i] = (masses[i]/(2*lambda_value))**.25
        active[i] = np.count_nonzero(a)
        norm_a = a @ G @ a
        cross_terms[i] = norm_a-a@a
        tensor_difference[i] = norm_a-2*(a@b[:k])
        total = norm2+tensor_difference[i]
        if total < -512*np.finfo(float).eps*max(norm2,norm_a):
            raise ValueError("Negative complete tensor least-squares residual")
        tensor_error[i] = max(0.,total)
        X = squared_axes[:k]
        slices[i] = -(X.T*a) @ X
        k4[i] = -(probe_map[:,:k] @ a)
    closure = np.sqrt(exact["full_error_squared"])
    eigenvalue = np.linalg.eigvalsh(gram)[0]
    return dict(axes=axes,gram=gram,b=b,strength=strengths,
                true_K=exact["K_ref"],true_k4=true_probe,norm2_true=norm2,
                physical_mass=exact["H_ref"],closure=closure,gram_min_eigenvalue=eigenvalue,
                delta_T=tensor_difference,residual_norm2=tensor_error,gram_cross=cross_terms,
                mass=masses,delta=delta,kkt=kkt,dual=dual,active_count=active,K=slices,k4=k4)
