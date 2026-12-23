"""Fit and freeze a joint importance-refined proposal before opening pilot streams."""
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from scipy.stats import multivariate_t, t


# Retain distinct components on both sides of all three prior-region cuts.
FREQUENCY_FRACTIONS = (.003, .009, .017, .025, .046, .072, .10, .145, .189,
                       .23, .34, .50, .68, .83, .94, .985)
PROPOSAL_DESIGN = dict(
    conditional_axes=[[0,6,7,8,9],[8,9],[2,3,4,5]],
    transition_probabilities=[.38,.18,.24,.10,.10],
    fp_regions=[-3.0,-2.95,-2.8,-2.5,-.5],
    fp_region_masses=[.08,.14,.22,.56],
)


def evaluate(value_grad, points):
    points = np.atleast_2d(points)
    values, gradients = value_grad(points)
    values, gradients = np.asarray(values), np.asarray(gradients)
    if (values.shape != (len(points),) or gradients.shape != points.shape
            or not np.isfinite(values).all() or not np.isfinite(gradients).all()):
        raise ValueError("Nonfinite frozen target in proposal fit")
    return values, gradients


def symmetric(a):
    return (a+a.T)/2


def component(center, shape, df):
    shape = symmetric(shape)
    np.linalg.cholesky(shape)
    return dict(center=center.tolist(),shape=shape.tolist(),df=df)


def as_model(row):
    return multivariate_t(row["center"],row["shape"],df=row["df"])


def stratum_fit(value_grad, injection, location):
    """Fit stratified modes and profile covariance in the logit chart."""
    edges = np.r_[location[0]-.8, (location[1:]+location[:-1])/2, location[-1]+.8]
    previous = injection
    diagnostics, rows, logmass = [], [], []
    step = .01
    hessian_offsets = step*np.eye(10)
    for zf, spacing in zip(location,np.diff(edges),strict=True):
        starts = np.stack((previous,injection,np.zeros(10)))
        starts[:,-1] = zf
        lv, _ = evaluate(value_grad,starts)
        best = int(np.argmax(lv))
        origin = lv[best]

        def objective(x):
            value, score = evaluate(value_grad,np.r_[x,zf])
            return origin-value[0],-score[0,:9]

        result = minimize(objective,starts[best,:9],jac=True,method="L-BFGS-B",bounds=[(-9.,9.)]*9,
                          options={"maxiter":60,"gtol":4e-5,"ftol":1e-11})
        if not np.isfinite(result.fun) or result.fun > 1e-8:
            raise ValueError("Conditional fit worsened its registered starting point")
        point = previous = np.r_[result.x,zf]
        values, gradients = evaluate(value_grad,np.vstack((point,point+hessian_offsets,point-hessian_offsets)))
        precision = symmetric(-(gradients[1:11]-gradients[11:])/(2*step))
        eig, vec = np.linalg.eigh(precision[:9,:9])
        cov = (vec/np.maximum(eig,.09)) @ vec.T
        tilt = np.r_[-cov @ precision[:9,9],1.]
        shape = np.pad(1.08*cov,((0,1),(0,1))) + (.56*spacing)**2*np.outer(tilt,tilt)
        rows.append(component(point,shape,14))
        lv_weight = values[0]+.5*np.linalg.slogdet(cov)[1]+np.log(spacing)
        logmass.append(lv_weight)
        diagnostics.append(dict(center=point.tolist(),log_density=float(values[0]),log_mass=float(lv_weight),
                                converged=bool(result.success),iterations=int(result.nit),
                                gradient_max=float(np.max(abs(result.jac))), eigenvalues=eig.tolist()))
    return rows, np.asarray(logmass), diagnostics


def weighted_geometry(rows, weights):
    points = np.asarray([row["center"] for row in rows])
    covariances = np.asarray([row["shape"] for row in rows])
    mean = weights@points
    offset = points-mean
    cov = np.einsum("i,ijk->jk",weights,covariances) + (offset.T*weights) @ offset
    return mean,symmetric(cov)


def draw_parts(rows, weights, n, rng):
    models = [as_model(row) for row in rows]
    picked = rng.choice(len(rows),size=n,p=weights)
    points = np.empty((n,10))
    for k in range(len(rows)):
        selected = np.flatnonzero(picked == k)
        if selected.size:
            points[selected] = np.atleast_2d(models[k].rvs(size=len(selected),random_state=rng))
    logs = np.stack([np.log(w)+model.logpdf(points) for w,model in zip(weights,models,strict=True)])
    return points,logs


def importance_fit(rows, weights, n, rng, value_only):
    points, logs = draw_parts(rows,weights,n,rng)
    # Double precision expit rounds to the upper boundary beyond ~36.7.
    # Such points have negligible target and no representable strictly interior theta.
    valid = np.all((abs(points) < 30.),axis=1)
    points, logs = points[valid],logs[:,valid]
    if len(points)<n*.99:
        raise ValueError("Proposal has excessive nonrepresentable draws")
    target = np.asarray(value_only(points))
    if target.shape != (len(points),) or not np.isfinite(target).all():
        raise ValueError("Invalid target values on development importance sample")
    logq = logsumexp(logs,axis=0)
    shifted = target-logq
    importance = softmax(shifted)
    responsibilities = np.exp(logs-logq)
    estimated_mass = responsibilities @ importance
    fit = []
    for old, shell, mass in zip(rows[:-1],responsibilities[:-1],estimated_mass[:-1],strict=True):
        if mass < np.finfo(float).tiny:
            fit.append(old)
            continue
        local = (shell*importance)/mass
        ess = float(1/(local@local))
        mean = local @ points
        disp = points-mean
        cov = (disp.T*local) @ disp
        rate = .62*min(1.,ess/100)
        shape = (1.-rate)*np.asarray(old["shape"]) + rate*(cov + .01*np.eye(10))
        center = (1.-rate)*np.asarray(old["center"]) + rate*mean
        fit.append(component(center,shape,old["df"]))
    fit.append(rows[-1])
    # Keep the defensive component exact and preserve a nonzero floor.
    # Use normalized mass within the profiled part instead of adapting its total weight.
    factory = weights[:-1]/weights[:-1].sum()
    update = estimated_mass[:-1]/estimated_mass[:-1].sum()
    weight = np.r_[.97*(.36*factory+.64*update),.03]
    record = dict(valid_rows=len(points),effective_sample_size=float(1/(importance@importance)),
                  max_normalized_weight=float(importance.max()),
                  component_importance_mass=estimated_mass.tolist())
    return fit,weight,record


def probability_below(rows, weights, lo, hi, cut):
    z_cut = logit((cut-lo)/(hi-lo))
    return float(sum(
        w*t.cdf((z_cut-row["center"][9])/np.sqrt(np.asarray(row["shape"])[9,9]),row["df"])
        for w,row in zip(weights,rows,strict=True)
    ))


def selected_starts(points, scores, bounds, mean, shape):
    """Choose dispersed eligible development points before pilot RNG is enabled."""
    lo,hi = bounds[-1]
    fp = lo+(hi-lo)*expit(points[:,9])
    metric = 1/np.sqrt(np.diag(shape))
    kept, provenance = [], []
    for low in (True,True,False,False):
        eligible = np.flatnonzero(fp < -2.95 if low else fp > -2.5)
        eligible = np.array([idx for idx in eligible if not any(np.array_equal(points[idx],old) for old in kept)])
        if len(eligible)==0:
            raise ValueError("Insufficient distinct development points in a required start region")
        count = min(len(eligible),max(12,len(eligible)//3))
        order = eligible[np.argsort(scores[eligible],kind="stable")[-count:]]
        from_x = np.asarray(kept) if kept else mean[None]
        scale = np.linalg.norm((points[order,None]-from_x[None])*metric,axis=2).min(axis=1)
        # Separate chains within each tail while retaining a bounded density penalty.
        pick = order[int(np.argmax(scale + .25*(scores[order]-scores[order].max())))]
        kept.append(points[pick])
        provenance.append(dict(index=int(pick),logit_density=float(scores[pick]),log_fp=float(fp[pick])))
    return np.asarray(kept).tolist(),provenance


def fit(value_grad, bounds, truth, seed, *, value_only=None, importance_rows=4096):
    """Construct a reusable frozen proposal from a non-pilot development stream.

    The input density includes the normalized uniform prior and its Jacobian.
    Fitted approximate weights never replace the posterior in MH acceptance.
    """
    begin = perf_counter()
    bounds, truth = np.asarray(bounds,dtype=float), np.asarray(truth,dtype=float)
    if (bounds.shape != (10,2) or truth.shape != (10,) or not (bounds[:,0] < bounds[:,1]).all()
            or int(seed) != seed or importance_rows < 512 or tuple(bounds[-1]) != (-3.,-.5)):
        raise ValueError("Expected frozen ten-parameter bounds and a development seed")
    x_truth = (truth-bounds[:,0])/np.ptp(bounds,axis=1)
    injection = logit(np.clip(x_truth,.003,.997))
    rows, logmass, profiles = stratum_fit(value_grad,injection,logit(FREQUENCY_FRACTIONS))
    fixed_profiles = np.asarray([row["center"] for row in rows])
    fixed_profile_values = np.asarray([row["log_density"] for row in profiles])
    mw = softmax(logmass)
    mean, shape = weighted_geometry(rows,mw)
    defense = 1.75*shape
    defense[9,9] += 2.
    rows.append(component(mean,defense,5))
    weights = np.r_[.87*mw + .1/len(mw),.03]
    if value_only is None:
        value_only = lambda points: evaluate(value_grad,points)[0]
    rng = np.random.default_rng(seed)
    rows, weights, info = importance_fit(rows,weights,importance_rows,rng,value_only)
    # Re-evaluate the final proposal on a disjoint continuation of the fit stream.
    second, lq = draw_parts(rows,weights,max(512,importance_rows//2),rng)
    select = np.all(abs(second)<30.,axis=1)
    second, lq = second[select],lq[:,select]
    logp = np.asarray(value_only(second))
    if logp.shape != (len(second),) or not np.isfinite(logp).all():
        raise ValueError("Invalid target values on development proposal verification")
    ip = softmax(logp-logsumexp(lq,axis=0))
    mean, shape = weighted_geometry(rows,weights)
    # Start selection uses scores from the verified final-proposal sample directly.
    starts, proof = selected_starts(np.vstack((second,fixed_profiles)),
                                    np.r_[logp,fixed_profile_values],bounds,mean,shape)
    for row in proof:
        row["origin"] = "importance_validation" if row["index"]<len(second) else "fixed_frequency_profile"
    return dict(center=mean.tolist(), covariance=shape.tolist(), method="profiled Student-t mixture with development importance fit",
                tail_mixture=dict(version=1,weights=weights.tolist(),components=rows),
                start_logits=starts,start_evidence=proof,profiles=profiles,proposal_design=PROPOSAL_DESIGN,
                rng=dict(purpose="proposal-development-only", seed=int(seed)), fit=info,
                development_validation=dict(rows=len(second),effective_sample_size=float(1/(ip@ip)),
                    max_normalized_weight=float(ip.max()), distinct_source_rows=int(np.unique(second,axis=0).shape[0]),
                    region_mass_below=[probability_below(rows,weights,*bounds[-1],cut)
                                       for cut in PROPOSAL_DESIGN["fp_regions"][1:-1]]),
                elapsed_seconds=perf_counter()-begin)
