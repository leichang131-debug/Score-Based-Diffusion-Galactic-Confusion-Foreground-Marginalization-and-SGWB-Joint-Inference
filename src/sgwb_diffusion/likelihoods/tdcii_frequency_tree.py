"""Frequency-first Gaussian covariance factorization for the TDC II finite window.

A tree node stores the two inverse-square-root actions for its children and
the SVD of their whitened sibling cross block. Leaf Cholesky factors and
all internal coupling factors describe a single represented covariance.
The same representation supplies its action, whitening, solve and logdet.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd


class NonPositiveCoupling(ValueError):
    """A sibling split failed without clipping the coupling or adding jitter."""

    def __init__(self, positions, rho):
        self.frequency_positions = positions
        self.rho = rho
        super().__init__(f"Noncontractive frequency split {positions}: {rho:.17g}")


def _nonzero_fraction(matrix):
    return float(np.count_nonzero(matrix) / matrix.size)


def _readonly(array):
    array.setflags(write=False)
    return array


def _rhs(value, dimension):
    x = np.asarray(value)
    if x.ndim not in (1, 2) or x.shape[0] != dimension or x.dtype.kind not in "fiu":
        raise ValueError(f"Expected a real ({dimension},) or ({dimension}, nrhs) array")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite frequency-tree input")
    return x.astype(np.float64, copy=False)


@dataclass
class _Leaf:
    factor: np.ndarray
    logdet: float
    storage_bytes: int
    eta: float = 0.

    def white(self, rhs):
        return solve_triangular(self.factor, rhs, lower=True, check_finite=False)

    def white_transpose(self, rhs):
        return solve_triangular(self.factor, rhs, lower=True, trans="T", check_finite=False)

    def unwhite(self, rhs):
        return self.factor @ rhs

    def unwhite_transpose(self, rhs):
        return self.factor.T @ rhs


@dataclass
class _Branch:
    left: object
    right: object
    left_count: int
    u: np.ndarray
    v: np.ndarray
    powers_minus_half: np.ndarray
    powers_half: np.ndarray
    logdet: float
    storage_bytes: int
    eta: float | None

    def _children(self, first, second, method):
        return np.concatenate((getattr(self.left, method)(first),
                               getattr(self.right, method)(second)), axis=0)

    def _couple(self, rhs, powers):
        first, second = rhs[:self.left_count], rhs[self.left_count:]
        a, b = self.u.T @ first, self.v.T @ second
        positive, negative = powers
        if rhs.ndim == 2:
            positive, negative = positive[:, None], negative[:, None]
        add = positive * (a+b)
        subtract = negative * (a-b)
        return np.concatenate((first+self.u @ (add+subtract),
                               second+self.v @ (add-subtract)), axis=0)

    def white(self, rhs):
        result = self._children(rhs[:self.left_count], rhs[self.left_count:], "white")
        return self._couple(result, self.powers_minus_half)

    def white_transpose(self, rhs):
        coupled = self._couple(rhs, self.powers_minus_half)
        return self._children(coupled[:self.left_count], coupled[self.left_count:], "white_transpose")

    def unwhite(self, rhs):
        coupled = self._couple(rhs, self.powers_half)
        return self._children(coupled[:self.left_count], coupled[self.left_count:], "unwhite")

    def unwhite_transpose(self, rhs):
        result = self._children(rhs[:self.left_count], rhs[self.left_count:], "unwhite_transpose")
        return self._couple(result, self.powers_half)


def _cross_action(left, right, cross, vectors):
    return left.white(cross @ right.white_transpose(vectors))


def _frozen_axes(data, positions, shape):
    if positions not in data:
        raise ValueError(f"Missing frozen axes for frequency split {positions}")
    left, right = (np.asarray(x,dtype=np.float64) for x in data[positions])
    if (left.ndim != 2 or right.ndim != 2 or left.shape[0] != shape[0]
            or right.shape[0] != shape[1] or not left.shape[1] or not right.shape[1]
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError(f"Invalid frozen axes for frequency split {positions}")
    for axes in (left,right):
        ident = axes.T @ axes
        if not np.allclose(ident,np.eye(axes.shape[1]),rtol=0,atol=1e-10):
            raise ValueError(f"Frozen axes are not orthonormal at frequency split {positions}")
    return left, right


def _coupling(left, right, cross, positions, frozen_basis, cross_builder, audit_residual):
    if cross_builder is not None:
        # The caller supplies a factored approximation in child-whitened
        # coordinates. Its provider can preserve exact raw near-field terms.
        u, s, v = (np.asarray(x,dtype=np.float64) for x in cross_builder(cross,positions,left,right))
        if (s.ndim != 1 or not len(s) or u.shape != (cross.shape[0],len(s))
                or v.shape != (cross.shape[1],len(s)) or not np.isfinite(s).all()
                or np.min(s) < 0 or np.any(np.diff(s) > 0)
                or any(not np.isfinite(x).all() for x in (u,v))):
            raise ValueError(f"Invalid supplied coupling factor at frequency split {positions}")
        identity = np.eye(len(s))
        if any(not np.allclose(x.T@x,identity,rtol=0,atol=1e-10) for x in (u,v)):
            raise ValueError(f"Nonorthonormal supplied coupling at frequency split {positions}")
        data = right.white(left.white(cross).T).T if audit_residual else None
        error = None if data is None else float(np.linalg.norm(data - (u*s)@v.T))
        return u, s, v, None, error, data
    if frozen_basis is None:
        data = right.white(left.white(cross).T).T
        u, s, vh = svd(data,full_matrices=False,check_finite=False)
        return u, s, vh.T, float(s[0]), None, data if audit_residual else None
    # Only actions on the frozen columns are required for the reduced core.
    # No full SVD of the candidate coupling is performed in this path.
    a, b = _frozen_axes(frozen_basis, positions, cross.shape)
    projected = a.T @ _cross_action(left,right,cross,b)
    u, s, vh = svd(projected,full_matrices=False,check_finite=False)
    data = right.white(left.white(cross).T).T if audit_residual else None
    error = None if data is None else float(np.linalg.norm(data - a@projected@b.T))
    return a@u, s, b@vh.T, None, error, data


def _error_bound(left_eta, right_eta, omitted, rho):
    """Convert a signed block envelope in child coordinates to parent scale.

    In block-diagonal child-whitened coordinates, the true-minus-represented
    covariance has diagonal norms bounded by child etas and an off-diagonal
    norm bounded by omitted. Its absolute quadratic form is bounded by the
    spectral radius of the 2x2 norm envelope. Congruence by the parent inverse
    square root divides by the parent minimum eigenvalue (1 - retained rho).
    This formula bounds truncation in exact arithmetic. Numerical error must
    be assessed separately on the actual factors and target.
    """
    if omitted is None or left_eta is None or right_eta is None:
        return None
    envelope = .5*(left_eta + right_eta + np.hypot(left_eta-right_eta,2*omitted))
    return float(envelope/(1-rho))


def _build(covariance, start, end, width, leaf_width, rank, frozen_basis, cross_builder,
           audit_residual, nodes, capture):
    started = perf_counter()
    bins = end-start
    if bins <= leaf_width:
        lower = _readonly(cholesky(covariance,lower=True,check_finite=False))
        logdet = float(2*np.log(lower.diagonal()).sum())
        storage = lower.nbytes
        nodes.append(dict(
            kind="leaf", frequency_positions=[start,end], dimension=len(lower),
            min_cholesky_pivot=float(lower.diagonal().min()), logdet=logdet,
            fill_fraction=_nonzero_fraction(covariance), storage_bytes=storage,
            relative_covariance_error_bound=0., seconds=perf_counter()-started,
        ))
        return _Leaf(lower,logdet,storage)
    mid = (start+end)//2
    count = (mid-start)*width
    left = _build(covariance[:count,:count],start,mid,width,leaf_width,rank,
                  frozen_basis,cross_builder,audit_residual,nodes,capture)
    right = _build(covariance[count:,count:],mid,end,width,leaf_width,rank,
                   frozen_basis,cross_builder,audit_residual,nodes,capture)
    combine_started = perf_counter()
    positions = (start,mid,end)
    cross = covariance[:count,count:]
    u, all_s, v, rho_max, proj_residual, data = _coupling(
        left,right,cross,positions,frozen_basis,cross_builder,audit_residual)
    if not np.isfinite(all_s).all():
        raise ValueError(f"Nonfinite cross-block singular values at frequency split {positions}")
    rho_checked = float(all_s[0])
    if rho_checked >= 1.:
        raise NonPositiveCoupling(positions,rho_checked)
    keep = len(all_s) if rank is None else min(rank,len(all_s))
    s = all_s[:keep]
    discarded = all_s[keep:]
    first = float(discarded[0]) if len(discarded) else 0.
    tail = float(np.linalg.norm(discarded))
    if frozen_basis is None and cross_builder is None:
        omitted = first
    elif proj_residual is None:
        omitted = None
    else:
        # Frobenius is a conservative spectral-norm bound for projection
        # error. Add the first omitted singular value of the small core.
        omitted = proj_residual + first
    rho_retained = float(s[0]) if keep else 0.
    u = _readonly(np.ascontiguousarray(u[:,:keep]))
    v = _readonly(np.ascontiguousarray(v[:,:keep]))
    if capture is not None:
        capture[positions] = (u,v)
    log_plus, log_minus = np.log1p(s), np.log1p(-s)
    # Apply the gain minus identity in each plus/minus direction.
    powers_minus_half = _readonly(.5*np.expm1(-.5*np.stack((log_plus,log_minus))))
    powers_half = _readonly(.5*np.expm1(.5*np.stack((log_plus,log_minus))))
    logdet = float(left.logdet + right.logdet + np.log1p(-s*s).sum())
    local_storage = sum(a.nbytes for a in (u,v,powers_minus_half,powers_half))
    storage = left.storage_bytes+right.storage_bytes+local_storage
    eta = _error_bound(left.eta,right.eta,omitted,rho_retained)
    stats = dict(
        kind="coupling",frequency_positions=list(positions),cross_shape=list(cross.shape),
        retained_rank=keep,available_rank=len(all_s),rho_max=rho_max,rho_retained=rho_retained,
        first_discarded=first,tail_frobenius=tail,tail_singular_values=discarded.tolist(),
        local_tail_spectral_upper=omitted,projection_residual_frobenius=proj_residual,
        local_whitened_residual_bound=None if omitted is None else omitted/(1-rho_retained),
        relative_covariance_error_bound=eta,fill_fraction=_nonzero_fraction(cross),
        nearest_bin_block_frobenius=float(np.linalg.norm(cross[-width:,:width])),
        storage_bytes=local_storage,logdet=logdet,
        local_seconds=perf_counter()-combine_started,subtree_seconds=perf_counter()-started,
    )
    if data is not None:
        residual = data - (u*s)@v.T
        stats["actual_tail_frobenius_in_child_coordinates"] = float(np.linalg.norm(residual))
    nodes.append(stats)
    return _Branch(left,right,count,u,v,powers_minus_half,powers_half,logdet,storage,eta)


class FrequencyGaussianTree:
    """Factor a real covariance grouped in consecutive frequency bins.

    Factor and right-hand sides use the same coordinates. Upstream scaling,
    fixed-window prewhitening and changes of data measure are supplied outside
    this factorization. Right-hand sides are vectors or columns of a matrix.
    """

    def __init__(self, root, dimension, nodes, basis):
        self._root = root
        self.dimension = dimension
        self.nodes = nodes
        self._basis = basis
        self.logdet = root.logdet
        self.storage_bytes = root.storage_bytes
        self.relative_covariance_error_bound = root.eta

    @classmethod
    def factor(cls, covariance, *, coordinates_per_bin=12, leaf_width=32, rank=None,
               frozen_basis=None, cross_builder=None, audit_residual=False, capture_basis=False):
        """Build exact, rank-truncated or frozen-axis coupling factors.

        Frozen axes must map each (start,split,end) tuple to orthonormal
        column bases from a separate development factorization. Candidate
        updates perform only a small SVD after applying the cross operator
        to those columns. Omitted-space bounds are absent without a residual
        audit. A cross_builder may instead provide orthonormal U, sorted
        singular values and orthonormal V after both child factors exist.
        Set capture_basis to return retained axes from .basis().
        """
        if frozen_basis is not None and cross_builder is not None:
            raise ValueError("Choose either frozen axes or an external cross-block builder")
        c = np.asarray(covariance)
        if (c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0 or c.dtype.kind not in "fiu"
                or not np.isfinite(c).all()):
            raise ValueError("Expected a finite, nonempty, square real covariance")
        if (not isinstance(coordinates_per_bin,(int,np.integer))
                or not isinstance(leaf_width,(int,np.integer))
                or coordinates_per_bin < 1 or leaf_width < 1
                or len(c)%coordinates_per_bin
                or (rank is not None and (not isinstance(rank,(int,np.integer)) or rank < 1))):
            raise ValueError("Invalid frequency bins, leaf width or positive rank")
        c = np.asarray(c,dtype=np.float64)
        scale = max(float(np.max(np.abs(c))),np.finfo(float).tiny)
        if float(np.max(np.abs(c-c.T))) > 1e-10*scale:
            raise ValueError("Frequency covariance is not symmetric")
        nodes, basis = [], {} if capture_basis else None
        root = _build(c,0,len(c)//coordinates_per_bin,coordinates_per_bin,leaf_width,
                      rank,frozen_basis,cross_builder,audit_residual,nodes,basis)
        return cls(root,len(c),nodes,basis)

    def basis(self):
        """Return read-only axis arrays captured while factoring development data."""
        if self._basis is None:
            raise ValueError("Factor with capture_basis=True to retain the frozen-axis registry")
        return dict(self._basis)

    def whiten(self, rhs):
        """Apply Q with Q C Q.T = I for the represented covariance."""
        return self._root.white(_rhs(rhs,self.dimension))

    def whiten_adjoint(self, rhs):
        """Apply the transpose of the stored whitening map."""
        return self._root.white_transpose(_rhs(rhs,self.dimension))

    def unwhiten(self, rhs):
        """Apply the inverse of the whitening map."""
        return self._root.unwhite(_rhs(rhs,self.dimension))

    def unwhiten_adjoint(self, rhs):
        """Apply the transpose of the inverse whitening map."""
        return self._root.unwhite_transpose(_rhs(rhs,self.dimension))

    def solve(self, rhs):
        """Solve for all supplied right-hand side columns using Q.T Q."""
        return self.whiten_adjoint(self.whiten(rhs))

    def matvec(self, rhs):
        """Apply the represented covariance (Q inverse times Q inverse transpose)."""
        return self.unwhiten(self.unwhiten_adjoint(rhs))

    def logpdf(self, rhs, log_jacobian=0.0):
        """Normalized log density for each column in the requested data measure."""
        if not np.isfinite(log_jacobian):
            raise ValueError("Nonfinite data Jacobian")
        z = self.whiten(rhs)
        return -.5*(np.sum(z*z,axis=0)+self.logdet+self.dimension*np.log(2*np.pi))+log_jacobian
