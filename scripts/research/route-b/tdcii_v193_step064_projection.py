"""Marginal replacement with the exact conditional complement under dense D."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from tdcii_v193_step062_gaussian import DenseGaussian


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def ratio_1d(x, delta, strength=.5):
    """Diagnostic same-moment symmetric doublet mixed with a standard normal."""
    require(0 <= delta < 1 and 0 <= strength <= 1, "Invalid two-point control")
    x = np.array(x, dtype=np.float64)
    if strength == 0 or delta == 0:
        return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    v = 1-delta**2
    t = delta*x/v
    log_cosh = np.logaddexp(t,-t)-np.log(2.)
    log_r = -.5*np.log(v) - .5*(x*x+delta**2)/v + .5*x*x + log_cosh
    if strength == 1:
        mixture = log_r
        posterior = 1.
    else:
        alternative = np.log(strength)+log_r
        mixture = np.logaddexp(np.log1p(-strength),alternative)
        posterior = np.exp(alternative-mixture)
    slope = (-delta**2*x+delta*np.tanh(t))/v
    amplitude = (-(x*x+delta**2)*delta + x*(1+delta**2)*np.tanh(t))/v**2
    return mixture,posterior*slope,posterior*amplitude


@dataclass
class ConditionalMarginalReplacement:
    """A same-observation joint density given a normalized selected-white correction."""

    full: DenseGaussian
    marginal: DenseGaussian
    selected: np.ndarray
    complement: np.ndarray
    covariance: np.ndarray

    @classmethod
    def factor(cls, covariance, selector):
        covariance = np.asarray(covariance,dtype=np.float64)
        chosen = np.asarray(selector)
        require(covariance.ndim==2 and covariance.shape[0]==covariance.shape[1],
                "A square full covariance is required")
        n = len(covariance)
        require(chosen.ndim==1 and chosen.dtype.kind in "iu" and 0<len(chosen)<n
                and np.all((0<=chosen)&(chosen<n)) and len(set(chosen))==len(chosen),
                "Selected observation indices must be unique, in range, and leave a complement")
        complement = np.setdiff1d(np.arange(n),chosen)
        full = DenseGaussian.factor(covariance)
        marginal = DenseGaussian.factor(covariance[np.ix_(chosen,chosen)])
        return cls(full,marginal,chosen,complement,covariance)

    def marginal_white(self, values):
        """Whiten the selected coordinates only, preserving the registered order."""
        return self.marginal.whiten(np.asarray(values)[self.selected]).T

    def logpdf(self, values, marginal_logratio, *, raw_xyz_measure=False):
        base = self.full.logpdf(values,raw_xyz_measure=raw_xyz_measure)
        correction = np.asarray(marginal_logratio(self.marginal_white(values)),dtype=np.float64)
        require(correction.shape==np.shape(base) and np.isfinite(correction).all(),
                "Expected a finite scalar correction per observed column")
        return base+correction

    def lift(self):
        """Return the full-white lift B, where z_S = B^T z and B^T B = I."""
        transform = self.full.lower[self.selected]*self.full.scale[self.selected,None]
        return self.marginal.whiten(transform).T

    def schur(self):
        """Conditional regression R|S, plus full Schur complement and its dense factor."""
        s,r = self.selected,self.complement
        cross = self.covariance[np.ix_(r,s)]
        coupling = self.marginal.whiten(cross.T).T
        marginal_regression = self.marginal.solve(cross.T).T
        residual = self.covariance[np.ix_(r,r)]-coupling@coupling.T
        residual = .5*(residual+residual.T)
        return marginal_regression,residual,DenseGaussian.factor(residual)

    def independent_logpdf(self, values, marginal_logratio, *, raw_xyz_measure=False):
        """Evaluate q_S times a direct Schur conditional, without a full-density subtraction."""
        regression,_,factor = self.schur()
        y = np.asarray(values)
        s,r = self.selected,self.complement
        marginal = self.marginal.logpdf(y[s])
        correction = marginal_logratio(self.marginal_white(y))
        cond = factor.logpdf(y[r]-regression@y[s])
        jacobian = len(y)/3*np.log(6.) if raw_xyz_measure else 0.
        return marginal+correction+cond+jacobian


def fixed_value_tangents(factor, coordinates, covariance_tangent):
    """Derivative of the normalized Gaussian and its Cholesky white coordinates."""
    y = np.asarray(coordinates)
    dy = np.asarray(covariance_tangent,dtype=np.float64)
    q = factor.whiten(y)
    dc = factor.whiten(factor.whiten(dy).T).T
    dc = .5*(dc+dc.T)
    half = np.tril(dc,-1)+np.diag(np.diag(dc)*.5)
    gauss = .5*(np.sum(q*(dc@q),axis=0)-np.trace(dc))
    return gauss,(-half@q).T


def analytic_projected_logpdf_tangent(model, values, covariance_tangent, axis, delta,
                                      delta_tangent=0., strength=.5):
    """Deterministic score including D normalization and selected white dynamics."""
    _d_log_gauss, _ = fixed_value_tangents(model.full,values,covariance_tangent)
    selected = model.selected
    s_value = np.asarray(values)[selected]
    s_change = np.asarray(covariance_tangent)[np.ix_(selected,selected)]
    _,dz = fixed_value_tangents(model.marginal,s_value,s_change)
    _,sx,sd = ratio_1d(model.marginal_white(values)@axis,delta,strength)
    return _d_log_gauss+sx*(dz@axis)+sd*delta_tangent
