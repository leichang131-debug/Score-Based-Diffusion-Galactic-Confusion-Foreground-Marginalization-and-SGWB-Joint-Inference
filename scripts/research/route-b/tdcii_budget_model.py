"""Normalized conditional orthogonal-product corrections for v1.9.1 item 02.8.

Evaluation needs only the retained projections of the frozen finite-window
Gaussian chart. The mixture is analytically normalized before and after VP
noising. Its exact clean density is the inference target.
"""

from math import log, log1p

import numpy as np
import torch
from scipy.linalg import solve_triangular
from torch import nn

from tdcii_explicit_density import log_ratio as scalar_log_ratio
from tdcii_explicit_density import ratio_derivatives as scalar_ratio_derivatives


def fixed_whitening(y, covariance, covariance_tangents, basis):
    """Return row-vector z and fixed-y tangents from the pinned Cholesky chart.

    With C=L L', L'=L tril_halfdiag(L^-1 C' L^-T) for a direction. The
    orthogonal analysis basis is right-multiplied after the triangular solve.
    """
    lower = np.linalg.cholesky(covariance)
    whitened = solve_triangular(lower, y.T, lower=True, check_finite=False)
    tangents = []
    for dc in covariance_tangents:
        left = solve_triangular(lower, dc, lower=True, check_finite=False)
        middle = solve_triangular(lower, left.T, lower=True, check_finite=False).T
        derivative = np.tril(middle, -1) + np.diag(np.diag(middle) / 2)
        tangents.append((-derivative @ whitened).T @ basis)
    return whitened.T @ basis, np.stack(tangents, axis=1)


class ArrayWeights(nn.Module):
    """Checkpoint arrays contain parameters only and can be loaded without pickle."""

    def state_arrays(self):
        return {name:value.detach().cpu().numpy().copy() for name,value in self.state_dict().items()}

    def load_arrays(self, state):
        current = self.state_dict()
        if current.keys() != state.keys():
            raise ValueError("Checkpoint architecture does not match")
        for key, item in state.items():
            if np.shape(item) != current[key].shape or not np.isfinite(item).all():
                raise ValueError(f"Invalid checkpoint parameter {key}")
        self.load_state_dict({key:torch.as_tensor(item, dtype=torch.float64)
                              for key,item in state.items()})


class ConditionalProduct(ArrayWeights):
    """Linear or residual displacement conditioning, in a common output basis.

    The nonlinear arm differs from the linear arm only by the tanh branch.
    B and B_noDSM use precisely this same class, initialized by the same seed.
    """

    def __init__(self, rank, hidden, lambda_value, delta_cap, linear_only=False,
                 initial_delta=.10, seed=0):
        super().__init__()
        if not 0 < lambda_value <= 1 or not 0 < delta_cap < 1:
            raise ValueError("Invalid mixture mass or displacement cap")
        if not 1 <= rank <= 60 or hidden <= 0:
            raise ValueError("Invalid rank or hidden width")
        delta0 = np.broadcast_to(initial_delta, (rank,)).astype(np.float64)
        if not (np.isfinite(delta0).all() and np.all((delta0 > 0) & (delta0 < delta_cap))):
            raise ValueError("Initialization displacements must be interior")
        seed_rng = np.random.Generator(np.random.PCG64(seed))
        self.lambda_value, self.delta_cap = float(lambda_value), float(delta_cap)
        self.rank, self.hidden, self.linear_only = rank, hidden, linear_only
        self.logit_bias = nn.Parameter(torch.from_numpy(np.log(delta0/(delta_cap-delta0))))
        # Draw the same linear initialization independent of nonlinear arm.
        self.linear = nn.Parameter(torch.from_numpy(seed_rng.normal(0., .01, (10, rank))))
        if not linear_only:
            self.hidden_in = nn.Parameter(torch.from_numpy(seed_rng.normal(0., .15, (10, hidden))))
            self.hidden_bias = nn.Parameter(torch.zeros(hidden, dtype=torch.float64))
            self.hidden_out = nn.Parameter(torch.from_numpy(seed_rng.normal(0., .01, (hidden, rank))))

    def displacement(self, features, feature_tangents=None):
        """Return displacement and directional derivatives in the coded prior chart."""
        logit = self.logit_bias + features @ self.linear
        dlogit = None if feature_tangents is None else feature_tangents @ self.linear
        if not self.linear_only:
            hidden = torch.tanh(features @ self.hidden_in + self.hidden_bias)
            logit = logit + hidden @ self.hidden_out
            if dlogit is not None:
                dh = (feature_tangents @ self.hidden_in)*(1-hidden[:, None, :]**2)
                dlogit = dlogit + dh @ self.hidden_out
        p = torch.sigmoid(logit)
        delta = self.delta_cap*p
        if dlogit is None:
            return delta, None
        return delta, delta[:, None, :]*(1-p[:, None, :])*dlogit

    def evaluate(self, z_projected, features, z_tangents=None, feature_tangents=None):
        """Return log(q_B/φ), and optional fixed-y directional correction."""
        if (z_tangents is None) != (feature_tangents is None):
            raise ValueError("Both input tangents are needed for the fixed-y score")
        delta, ddelta = self.displacement(features, feature_tangents)
        log_value, dx, dd = torch_ratio(z_projected, delta, self.lambda_value)
        direction = None if ddelta is None else (
            torch.einsum("nk,ndk->nd", dx, z_tangents)
            + torch.einsum("nk,ndk->nd", dd, ddelta)
        )
        return log_value, direction



class GaussianLinear(ArrayWeights):
    """Zero-mean conditional Gaussian with a score linear in state."""

    def __init__(self, rank, seed):
        super().__init__()
        rng = np.random.Generator(np.random.PCG64(seed))
        self.variance_weight = nn.Parameter(torch.from_numpy(rng.normal(0., .01, (10, rank))))
        self.variance_bias = nn.Parameter(torch.zeros(rank, dtype=torch.float64))

    def distribution(self, features, feature_tangents=None):
        logit = torch.tanh(features @ self.variance_weight + self.variance_bias)
        variance = torch.exp(.7*logit)
        if feature_tangents is None:
            return variance, None
        dvar = (.7*variance*(1-logit**2))[:, None, :]*(feature_tangents @ self.variance_weight)
        return variance, dvar

    def evaluate(self, z_projected, features, z_tangents=None, feature_tangents=None):
        if (z_tangents is None) != (feature_tangents is None):
            raise ValueError("Both input tangents are needed for the fixed-y score")
        variance, dvar = self.distribution(features, feature_tangents)
        log_value, dx, dv = gaussian_ratio(z_projected, variance)
        direction = None if dvar is None else (
            torch.einsum("nk,ndk->nd", dx, z_tangents)
            + torch.einsum("nk,ndk->nd", dv, dvar)
        )
        return log_value, direction


def gaussian_ratio(projected, variance):
    """Orthogonal rank-k Gaussian ratio, usable with torch and NumPy."""
    log_variance = torch.log(variance) if torch.is_tensor(variance) else np.log(variance)
    relative_precision = 1-1/variance
    value = .5*(projected**2*relative_precision-log_variance).sum(-1)
    return value, projected*relative_precision, .5*(projected**2/variance-1)/variance


def torch_ratio(projected, delta, lam):
    """Evaluate the mixture correction and its derivatives in torch float64."""
    var = 1-delta**2
    squared = projected**2
    a = delta*projected/var
    log_axis = -.5*torch.log(var) - delta**2*(1+squared)/(2*var) + torch.logaddexp(a,-a)-log(2.)
    log_product = log_axis.sum(dim=-1)
    if lam == 1.:
        correction = log_product
        responsibility = torch.ones_like(log_product)
    else:
        with_weight = log(lam) + log_product
        correction = torch.logaddexp(with_weight, torch.full_like(with_weight, log1p(-lam)))
        responsibility = torch.exp(with_weight-correction)
    th = torch.tanh(a)
    dx = (delta*th-delta**2*projected)/var
    dd = delta/var + ((1+delta**2)*projected*th-delta*(1+squared))/var**2
    return correction, responsibility[:, None]*dx, responsibility[:, None]*dd


def numpy_ratio(projected, delta, lam):
    """Independent NumPy evaluation using the existing explicit scalar factors."""
    log_prod = scalar_log_ratio(projected, delta).sum(axis=-1)
    if lam == 1.:
        value, responsibility = log_prod, np.ones_like(log_prod)
    else:
        weighted = log(lam) + log_prod
        value = np.logaddexp(weighted, log1p(-lam))
        responsibility = np.exp(weighted-value)
    dx, dd = scalar_ratio_derivatives(projected, delta)
    return value, responsibility[..., None]*dx, responsibility[..., None]*dd


def numpy_displacement(features, state, cap, feature_tangents=None):
    """Evaluate safe NPZ parameters and their condition derivative without torch."""
    from scipy.special import expit

    logit = state["logit_bias"] + features @ state["linear"]
    dlogit = None if feature_tangents is None else feature_tangents @ state["linear"]
    if "hidden_in" in state:
        hidden = np.tanh(features @ state["hidden_in"] + state["hidden_bias"])
        logit += hidden @ state["hidden_out"]
        if dlogit is not None:
            dh = (feature_tangents @ state["hidden_in"])*(1-hidden[:,None,:]**2)
            dlogit = dlogit+dh @ state["hidden_out"]
    sigma = expit(logit)
    delta = cap*sigma
    return delta, None if dlogit is None else delta[:,None,:]*(1-sigma[:,None,:])*dlogit


def numpy_gaussian(features, state, feature_tangents=None):
    """Return rank-k variances and optional tangents for the linear control."""
    logit = np.tanh(features @ state["variance_weight"] + state["variance_bias"])
    variance = np.exp(.7*logit)
    if feature_tangents is None:
        return variance, None
    dvar = (.7*variance*(1-logit**2))[:,None,:]*(feature_tangents @ state["variance_weight"])
    return variance, dvar


def numpy_evaluate(z, features, axes, state, lam, cap, z_tangent=None, feature_tangents=None):
    """Check archived weights in the original z chart on any CPU."""
    if (z_tangent is None) != (feature_tangents is None):
        raise ValueError("Both input tangents are needed for the fixed-y score")
    projected = z @ axes
    if "variance_weight" in state:
        variance, ddelta = numpy_gaussian(features, state, feature_tangents)
        value, dx, dd = gaussian_ratio(projected, variance)
    else:
        delta, ddelta = numpy_displacement(features, state, cap, feature_tangents)
        value, dx, dd = numpy_ratio(projected, delta, lam)
    if ddelta is None:
        return value, None
    tangent = np.einsum("nk,ndk->nd", dx, z_tangent @ axes) + np.einsum("nk,ndk->nd", dd, ddelta)
    return value, tangent


def moments(delta, axes, directions, lam):
    """Full slices K_ij and projected κ4 and κ6; all three are exact."""
    strengths = (2*lam)*np.asarray(delta)**4
    squares = np.asarray(axes)**2
    k = -np.einsum("ia,na,ja->nij", squares, strengths, squares)
    cosines = np.asarray(directions) @ axes
    k4 = -strengths @ (cosines**4).T
    k6 = (16*lam)*delta**6 @ (cosines**6).T
    return k, k4, k6


def full_tensor_excess(delta, physical_own_k4, lam):
    """Squared error relative to D in the full fourth tensor Frobenius metric."""
    a = (2*lam)*np.asarray(delta)**4
    return np.sum(a*(a+2*np.asarray(physical_own_k4)), axis=-1)
