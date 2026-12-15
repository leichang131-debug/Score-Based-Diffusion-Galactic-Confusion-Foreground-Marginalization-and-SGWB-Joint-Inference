"""Deterministically fit a frozen logit Student-t proposal to one projected target."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax


# Fixed fractions of the registered log-frequency prior. The first three
# straddle its lowest cut and the last two supply the opposite extreme.
FREQUENCY_FRACTIONS = (.004, .012, .021, .037, .060, .105, .166, .275, .430, .615, .795, .920, .982)
GRADIENT_STEP = 3e-4
HESSIAN_STEP = .012
CURVATURE_FLOOR = .085
MAXITER = 65


def _finite_log_density(density, points):
    values = np.asarray(density(points), dtype=float)
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError("Nonfinite target during the registered deterministic proposal fit")
    return values


def _precision(density, point):
    eye = HESSIAN_STEP * np.eye(10)
    first, second = np.triu_indices(10, 1)
    a, b = eye[first], eye[second]
    offsets = np.concatenate((np.zeros((1, 10)), eye, -eye, a+b, a-b, -a+b, -a-b))
    y = _finite_log_density(density, point + offsets)
    precision = np.diag(-(y[1:11] + y[11:21] - 2*y[0])/HESSIAN_STEP**2)
    cross = y[21:].reshape(4, len(first))
    precision[first, second] = precision[second, first] = (
        -(cross[0]-cross[1]-cross[2]+cross[3]) / (4*HESSIAN_STEP**2)
    )
    return precision, float(y[0])


def fit(density, bounds, truth):
    """Return a normalized 10D proposal compatible with run-tdcii-p6-mixing.Proposal.

    The density accepts logit batches and includes the target Jacobian. All
    starts and fits are deterministic, and only the proposal uses the fitted
    approximation. Every global MH move uses the true frozen target and the
    full serialized mixture density.
    """
    bounds, truth = np.asarray(bounds, dtype=float), np.asarray(truth, dtype=float)
    if bounds.shape != (10, 2) or truth.shape != (10,) or not np.all(bounds[:, 0] < bounds[:, 1]):
        raise ValueError("Expected ten registered bounded coordinates")
    low, high = bounds.T
    injection = logit(np.clip((truth-low)/(high-low), .003, .997))
    frequency = logit(FREQUENCY_FRACTIONS)
    edges = np.r_[frequency[0]-.8, (frequency[:-1]+frequency[1:])/2, frequency[-1]+.8]
    eye = np.eye(10)[:9]
    centers, volumes, diagnostics, conditional_shapes = [], [], [], []
    previous = injection.copy()

    for zfp, stride in zip(frequency, np.diff(edges), strict=True):
        starts = np.stack((previous, injection, np.zeros(10)))
        starts[:, 9] = zfp
        starting = _finite_log_density(density, starts)
        index = int(np.argmax(starting))
        offset = float(starting[index])

        def target_and_gradient(free):
            point = np.r_[free, zfp]
            step = GRADIENT_STEP*(1+.2*np.abs(free))
            offsets = step[:, None]*eye
            logp = _finite_log_density(density, np.vstack((point, point+offsets, point-offsets)))
            return offset-logp[0], (logp[10:]-logp[1:10])/(2*step)

        result = minimize(target_and_gradient, starts[index, :9], method="L-BFGS-B",
                          bounds=[(-9., 9.)]*9, jac=True,
                          options={"maxiter": MAXITER, "gtol": 6e-4, "ftol": 2e-11})
        point = np.r_[result.x, zfp]
        if np.isfinite(result.fun) and result.fun <= 1e-8:
            previous = point
        else:
            raise ValueError("Deterministic conditional optimization worsened its registered start")
        precision, value = _precision(density, point)
        spectrum, vectors = np.linalg.eigh(precision[:9, :9])
        condition = (vectors / np.maximum(spectrum, CURVATURE_FLOOR)) @ vectors.T
        condition = (condition+condition.T)/2
        tilt = np.r_[-condition@precision[:9, 9], 1.]
        # Conditional fit + linear transport in the frequency slice.
        shape = np.pad(1.12*condition, ((0, 1), (0, 1))) + (.55*stride)**2*np.outer(tilt, tilt)
        shape = (shape+shape.T)/2
        np.linalg.cholesky(shape)
        log_volume = value + .5*np.linalg.slogdet(condition)[1] + np.log(stride)
        centers.append({"center": point.tolist(), "shape": shape.tolist(), "df": 12})
        volumes.append(float(log_volume))
        conditional_shapes.append(shape)
        diagnostics.append({
            "logit_log_fp": float(zfp),
            "log_fp": float(low[9] + (high[9]-low[9])/(1+np.exp(-zfp))),
            "log_density": value, "start_log_density": offset,
            "log_volume": float(log_volume), "optimizer_success": bool(result.success),
            "optimizer_iterations": int(result.nit), "optimizer_message": str(result.message),
            "max_gradient": float(np.max(np.abs(result.jac))), "curvature_eigenvalues": spectrum.tolist(),
        })

    approximate_weights = softmax(volumes)
    best = int(np.argmax(volumes))
    mode = np.asarray(centers[best]["center"])
    typical_shape = np.einsum("n,nij->ij", approximate_weights, conditional_shapes)
    # A defensive Student-t centered in the bulk preserves easy reachability
    # away from the Laplace modes. A floor retains each frequency stratum.
    defensive = 1.8*typical_shape
    defensive[9, 9] += 3.
    defensive = (defensive+defensive.T)/2
    centers.append({"center": mode.tolist(), "shape": defensive.tolist(), "df": 5})
    weights = np.r_[.86*approximate_weights + .11/len(frequency), .03]
    # Include the actual spread of stratum centers in the full symmetric
    # random walk, whose fixed branch probability does not depend on state.
    xyz = np.asarray([component["center"] for component in centers[:-1]])
    residuals = xyz - approximate_weights @ xyz
    global_shape = typical_shape + np.einsum("n,ni,nj->ij", approximate_weights, residuals, residuals)
    global_shape = (global_shape+global_shape.T)/2
    local_shape = .36**2*global_shape
    np.linalg.cholesky(local_shape)
    return dict(
        center=mode.tolist(), covariance=global_shape.tolist(), diagnostics=diagnostics,
        method="deterministic frequency-stratified conditional Laplace Student-t mixture",
        frequency_prior_fractions=list(FREQUENCY_FRACTIONS), gradient_step=GRADIENT_STEP,
        hessian_step=HESSIAN_STEP, curvature_floor=CURVATURE_FLOOR, optimizer_maxiter=MAXITER,
        mixture_softmax_mass=.86, per_stratum_floor_mass=.11, defensive_mass=.03,
        tail_mixture=dict(version=1, weights=weights.tolist(), components=centers),
        local_kernel=dict(version=1, probability=.50, axes=list(range(10)), covariance=local_shape.tolist()),
    )
