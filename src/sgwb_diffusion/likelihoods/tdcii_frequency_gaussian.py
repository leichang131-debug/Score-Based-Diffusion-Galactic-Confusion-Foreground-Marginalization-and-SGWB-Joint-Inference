"""Bind the frequency tree to the fixed finite-window TDC II data measure."""

from dataclasses import dataclass

import numpy as np

from .tdcii_fixed_prewhitening import FixedWindowPrewhitening
from .tdcii_frequency_tree import FrequencyGaussianTree


@dataclass(frozen=True)
class FrequencyGaussianLayout:
    """Fixed Hann factors and permutations for an equal set of bins per day."""

    window: FixedWindowPrewhitening
    permutation: np.ndarray
    inverse_permutation: np.ndarray
    channels_per_bin: int

    @classmethod
    def from_window(cls, fft_samples, days, bins):
        bins = np.asarray(bins)
        if not isinstance(days,(int,np.integer)) or days < 1:
            raise ValueError("The TDC II layout requires one or more complete days")
        window = FixedWindowPrewhitening.from_window(fft_samples,[bins]*days)
        order = np.arange(window.dimension).reshape(days,len(bins),6).transpose(1,0,2).ravel()
        inverse = np.argsort(order)
        order.setflags(write=False)
        inverse.setflags(write=False)
        return cls(window,order,inverse,6*days)

    def covariance(self, original):
        """Transform the full covariance, including all cross terms."""
        matrix = self.window.covariance(original)[np.ix_(self.permutation,self.permutation)]
        scale = np.linalg.norm(matrix)
        if not scale > 0 or np.linalg.norm(matrix-matrix.T) > 1e-10*scale:
            raise ValueError("Window congruence has invalid scale or lost covariance symmetry")
        return (matrix+matrix.T)*.5

    def to_frequency(self, rhs):
        """Apply W and frequency order to columns, in the packed input chart."""
        value = np.asarray(rhs)
        return self.window.forward(value.T)[...,self.permutation].T

    def from_frequency(self, rhs):
        return self.window.inverse(np.asarray(rhs).T[...,self.inverse_permutation]).T

    def frequency_adjoint(self, rhs):
        return self.window.adjoint(np.asarray(rhs).T[...,self.inverse_permutation]).T

    def inverse_frequency_adjoint(self, rhs):
        return self.window.inverse_adjoint(np.asarray(rhs).T)[...,self.permutation].T


class TDCIIFrequencyGaussian:
    """One frequency factorization with matrix-free actions in either chart.

    The unmodified dense factor entry point is appropriate for the validated
    two-day engineering reference. Truncation changes the represented target;
    acceptance of any approximation belongs to the caller's error budget.
    """

    def __init__(self, layout, tree, scales):
        if tree.dimension != layout.window.dimension:
            raise ValueError("Tree and observation-layout dimensions must match")
        scale = np.array(scales,dtype=float,copy=True)
        if scale.shape != (tree.dimension,) or not np.isfinite(scale).all() or np.min(scale)<=0:
            raise ValueError("Expected positive finite exact equilibration scales")
        scale.setflags(write=False)
        self.layout = layout
        self.tree = tree
        self.scales = scale
        self.logdet_scaled_window = float(tree.logdet+2*np.log(scale).sum())
        self.logdet = self.logdet_scaled_window-2*layout.window.logabsdet

    @classmethod
    def factor(cls, layout, covariance, *, leaf_width=32, rank=None, **tree_options):
        matrix = layout.covariance(covariance)
        scale = np.sqrt(np.diag(matrix))
        if not np.isfinite(scale).all() or np.min(scale)<=0:
            raise ValueError("Expected positive covariance variances")
        matrix /= scale[:,None]
        matrix /= scale[None,:]
        tree = FrequencyGaussianTree.factor(
            matrix,coordinates_per_bin=layout.channels_per_bin,leaf_width=leaf_width,rank=rank,**tree_options)
        return cls(layout,tree,scale)

    def _scales_for(self, rhs):
        return self.scales[:,None] if np.ndim(rhs)==2 else self.scales

    def whiten(self, rhs):
        y = self.layout.to_frequency(rhs)
        return self.tree.whiten(y/self._scales_for(y))

    def whiten_adjoint(self, rhs):
        y = self.tree.whiten_adjoint(rhs)
        return self.layout.frequency_adjoint(y/self._scales_for(y))

    def unwhiten(self, rhs):
        y = self.tree.unwhiten(rhs)
        return self.layout.from_frequency(y*self._scales_for(y))

    def solve(self, rhs):
        """Apply the precision to one or more columns in the input chart."""
        return self.whiten_adjoint(self.whiten(rhs))

    def matvec(self, rhs):
        """Apply the same represented covariance in the input chart."""
        y = self.layout.inverse_frequency_adjoint(rhs)
        scale = self._scales_for(y)
        return self.layout.from_frequency(scale*self.tree.matvec(scale*y))

    def logpdf_from_whitened(self, whitened, *, raw_xyz_measure=False):
        """Reuse whitened observations with this factor's determinant and measure."""
        value = np.asarray(whitened)
        dimension = self.tree.dimension
        if (value.ndim not in (1, 2) or value.shape[0] != dimension
                or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
            raise ValueError("Whitened observation does not match the Gaussian factor")
        value = value.astype(float, copy=False)
        density = -.5*(dimension*np.log(2*np.pi)+self.logdet+np.sum(value*value,axis=0))
        return density+(dimension//3)*np.log(6.) if raw_xyz_measure else density

    def logpdf(self, rhs, *, raw_xyz_measure=False):
        """Normalize in stable XYZ coordinates or in the upstream raw XYZ measure."""
        return self.logpdf_from_whitened(self.whiten(rhs), raw_xyz_measure=raw_xyz_measure)
