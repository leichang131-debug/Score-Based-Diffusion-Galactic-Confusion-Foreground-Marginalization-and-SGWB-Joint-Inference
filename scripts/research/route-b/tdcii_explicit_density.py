"""Normalized explicit Gaussian mixture on fixed sparse source response directions."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import logsumexp


@dataclass(frozen=True)
class PhaseBlock:
    band: int
    columns: np.ndarray
    vectors: np.ndarray


def phase_blocks(batches, take=None, rows_per_block=8192, merged=True):
    """Create the complete or truncated, fixed signed-phase dictionary."""
    grouped = {}
    cursor = 0
    for band, cols, a, b in batches:
        keep = slice(None) if take is None else take[cursor:cursor+len(a)]
        cursor += len(a)
        aa, bb = a[keep], b[keep]
        if len(aa):
            grouped.setdefault((band, tuple(cols)), []).append((aa, bb))
    if take is not None and len(take) != cursor:
        raise ValueError("Source mask shape does not match the bank")
    blocks = []
    root2 = np.sqrt(2.)
    for (band, columns), entries in grouped.items():
        cos = np.concatenate([item[0] for item in entries])
        sin = np.concatenate([item[1] for item in entries])
        for start in range(0, len(cos), rows_per_block):
            a, b = cos[start:start+rows_per_block], sin[start:start+rows_per_block]
            # The negative vectors are exact antipodes.
            phases = [a, (a+b)/root2, b, (b-a)/root2]
            if not merged:
                phases += [-v for v in phases]
            r = np.concatenate(phases, axis=0)
            r = np.ascontiguousarray(r[np.any(r != 0, axis=1)])
            if len(r):
                if not np.isfinite(r).all():
                    raise ValueError("Nonfinite source vectors")
                blocks.append(PhaseBlock(band, np.asarray(columns), r))
    return blocks


def log_ratio(t, delta):
    """Stable log of the symmetric unit-variance pair density divided by phi."""
    variance = 1 - delta**2
    x = delta * t / variance
    return -.5*np.log(variance) - delta**2*(1+t*t)/(2*variance) + np.logaddexp(x, -x) - np.log(2.)


def ratio_derivatives(t, delta):
    variance = 1 - delta**2
    tr = np.tanh(delta*t/variance)
    dx = (delta*tr - delta**2*t)/variance
    dd = delta/variance + ((1+delta**2)*t*tr - delta*(1+t*t))/variance**2
    return dx, dd


@dataclass
class PreparedBlock:
    block: PhaseBlock
    inv_norm: np.ndarray
    weights: np.ndarray
    log_weight_gradient: np.ndarray | None
    half_log_norm_gradient: np.ndarray | None


class ExplicitDensity:
    """Prepared E, with an optional fixed-observation parameter score.

    Coordinates are scaled by a single, parameter-independent diagonal matrix.
    Q = C^-1 is in that chart. In it, r^T Q r and r^T Q y contain all
    changes in whitener and unit directions without differentiating Cholesky.
    """

    def __init__(self, covariance, covariance_derivatives, bank,
                 amplitudes, log_amplitude_derivatives, log_fixed_scale,
                 lam=.5, delta_max=.97, phase_count=4):
        self.dim = len(covariance)
        if not (0 < lam <= 1) or not (0 < delta_max < 1):
            raise ValueError("Invalid mixing strength or amplitude cap")
        if phase_count not in (4, 8):
            raise ValueError("Use four merged or eight full phases")
        self.lam = lam
        lo = np.linalg.cholesky(covariance)
        self.q = cho_solve((lo, True), np.eye(self.dim), check_finite=False)
        self.q = (self.q + self.q.T) * .5
        self.log_normal = -.5*self.dim*np.log(2*np.pi) - np.log(np.diag(lo)).sum() - log_fixed_scale
        self.derivatives = covariance_derivatives
        if covariance_derivatives is None:
            self.dq, self.dlog_normal = None, None
        else:
            self.dq = -self.q @ covariance_derivatives @ self.q
            self.dlog_normal = -.5*np.einsum("ij,dji->d", self.q, covariance_derivatives)
            if log_amplitude_derivatives is None:
                raise ValueError("Missing amplitude derivatives")
        self.blocks = []
        self.H = 0.
        dH = np.zeros(len(self.dq)) if self.dq is not None else None
        for block in bank:
            cols, r, band = block.columns, block.vectors, block.band
            q_part = self.q[np.ix_(cols, cols)]
            p = np.einsum("ij,ij->i", r @ q_part, r)
            if not np.isfinite(p).all() or not np.all(p > 0):
                raise ValueError("Invalid squared white source norm")
            weights = ((amplitudes[band]**2 * p)**2) / phase_count
            if not np.isfinite(weights).all() or not np.all(weights > 0):
                raise ValueError("Invalid explicit quadrature weights")
            self.H += weights.sum()
            dlogw, half_dlogp = None, None
            if self.dq is not None:
                q_deriv = self.dq[:, cols[:, None], cols]
                # Reuse the matrix product across all registered directions.
                dp = np.einsum("dij,ij->di", r @ q_deriv, r)
                half_dlogp = .5 * dp / p
                dlogw = 4*(log_amplitude_derivatives[:, band, None] + half_dlogp)
                dH += dlogw @ weights
            self.blocks.append(PreparedBlock(block, p**-.5, weights, dlogw, half_dlogp))
        self.delta = float((self.H/(2*lam))**.25)
        if self.delta >= delta_max:
            raise ValueError(f"Fourth-order amplitude exceeds cap: {self.delta:.8f}")
        self.dlogH = dH / self.H if dH is not None and self.H > 0 else None

    def evaluate(self, observations):
        """Evaluate all rows of fixed y in this chart, retaining the raw-data Jacobian."""
        y = np.atleast_2d(observations)
        qy = y @ self.q
        dense = self.log_normal - .5*np.einsum("ij,ij->i", qy, y)
        score = None
        if self.derivatives is not None:
            score = self.dlog_normal + .5*np.einsum("ni,dij,nj->nd", qy, self.derivatives, qy)
        if self.H == 0:
            return dense, score
        d_ratio = np.zeros_like(score) if score is not None else None
        mixture = np.full(len(y), np.log1p(-self.lam) if self.lam < 1 else -np.inf)
        if self.dq is not None:
            dqy = y @ self.dq
        dd = self.delta * self.dlogH / 4 if self.dlogH is not None else None
        for ready in self.blocks:
            b = ready.block
            r, cols = b.vectors, b.columns
            t = (qy[:, cols] @ r.T) * ready.inv_norm
            log_terms = log_ratio(t, self.delta) + np.log((self.lam/self.H)*ready.weights)
            block_log = logsumexp(log_terms, axis=1)
            total = np.logaddexp(mixture, block_log)
            if score is not None:
                responsibilities = np.exp(log_terms - total[:, None])
                gx, gd = ratio_derivatives(t, self.delta)
                for i in range(len(y)):
                    dt = (dqy[:, i, cols] @ r.T) * ready.inv_norm - t[i]*ready.half_log_norm_gradient
                    rg = (ready.log_weight_gradient - self.dlogH[:, None] +
                          gx[i]*dt + dd[:, None]*gd[i])
                    d_ratio[i] = np.exp(mixture[i]-total[i])*d_ratio[i] + rg @ responsibilities[i]
            mixture = total
        return dense + mixture, score if score is None else score + d_ratio

    def moment_errors(self, g_nodes, g_weights):
        """Numerically integrate the 1D factor, then lift its moments to 60D."""
        if self.H == 0:
            return np.zeros(4)
        # Every rotated component uses this same normalized scalar pair.
        r = np.exp(log_ratio(g_nodes, self.delta))
        base = g_weights / np.sqrt(2*np.pi)
        integrals = np.array([base @ (r * g_nodes**power) for power in (0, 1, 2, 4)])
        # Projection and orthogonal complement are independent. A radial scalar
        # variance error bounds every lifted covariance entry.
        combined_mass = (1-self.lam) + (self.lam/self.H)*sum(x.weights.sum() for x in self.blocks)
        return np.array([
            max(abs(combined_mass-1), abs(integrals[0]-1)),
            abs(integrals[1]),
            abs(integrals[2]-integrals[0]-integrals[1]**2),
            abs(integrals[3] - (3-2*self.delta**4)),
        ])
