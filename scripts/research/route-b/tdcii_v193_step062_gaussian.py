"""Exact and registered banded Gaussian factors in the two-day XYZ2 chart."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, cholesky_banded, lu_factor, lu_solve, solve_triangular
from scipy.linalg.blas import dtbmv
from scipy.linalg.lapack import dtbtrs

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import (
    FixedWindowPrewhitening,
    _Block,
    _fingerprint,
)
from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import (
    FrequencyGaussianLayout,
    TDCIIFrequencyGaussian,
)


WINDOW_ARCHIVE = Path("results/research/route-b/v193-step0604/window-factors.npz")
WINDOW_SHA256 = "2dac4b45d28689709de5fac23bcd28ebee021f96a3a3445dd82f51144f80ef9f"


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def rhs_array(rhs, dimension):
    matrix = np.asarray(rhs)
    expect(matrix.ndim in (1, 2) and matrix.shape[0] == dimension
           and matrix.dtype.kind in "fiu" and np.isfinite(matrix).all(),
           "Expected finite real Gaussian RHS columns")
    return matrix.astype(np.float64, copy=False)


def scales_for(scales, rhs):
    return scales[:, None] if rhs.ndim == 2 else scales


def balanced_covariance(covariance):
    matrix = np.asarray(covariance)
    expect(matrix.ndim == 2 and len(matrix) > 0 and matrix.shape[1] == len(matrix)
           and matrix.dtype.kind in "fiu" and np.isfinite(matrix).all(),
           "Expected a finite covariance matrix")
    diagonal = matrix.diagonal()
    expect(np.all(diagonal > 0), "Covariance diagonal must be positive")
    scale = np.sqrt(diagonal)
    normalized = matrix / scale[:, None] / scale[None, :]
    expect(np.linalg.norm(normalized-normalized.T) <= 1e-10*np.linalg.norm(normalized),
           "Covariance is not symmetric")
    return (normalized + normalized.T) * .5, scale


def fixed_hann_layout(fft_samples, bins, archive=WINDOW_ARCHIVE, archive_sha256=WINDOW_SHA256):
    """Restrict the exact archived Hann Gram and refactor for each selected chart."""
    archive = Path(archive)
    with archive.open("rb") as stream:
        expect(file_digest(stream, "sha256").hexdigest() == archive_sha256,
               "Archived fixed Hann factors changed")
    bins = np.asarray(bins)
    expect(bins.ndim == 1 and bins.size > 0 and bins.dtype.kind in "iu"
           and np.all(np.diff(bins) > 0), "Expected ordered interior frequency bins")
    bins = bins.astype(np.int64, copy=True)
    with np.load(archive, allow_pickle=False) as bank:
        original = bank["bins"]
        select = np.searchsorted(original, bins)
        expect(np.all(select < len(original)) and np.array_equal(original[select], bins)
               and int(bank["fft_samples"]) == fft_samples, "Fixed Hann chart differs")
        all_bins = np.array_equal(bins, original)
        lowers = []
        for name in ("cosine", "sine"):
            gram = bank[f"{name}_gram"][np.ix_(select, select)]
            lower = bank[f"{name}_lower"] if all_bins else cholesky(
                (gram + gram.T)*.5, lower=True, check_finite=True)
            error = np.linalg.norm(lower @ lower.T - gram) / np.linalg.norm(gram)
            expect(error <= 1e-10, "Replayed Hann Gram closure failed")
            lowers.append(lower)
        archived_fingerprint = bank["fingerprint"].item()
    days = 2
    packing = np.arange(days*len(bins)*6).reshape(days, len(bins), 2, 3)
    blocks = [_Block(packing[day, :, part, channel], lower, day, part, channel)
              for day in range(days) for part, lower in enumerate(lowers) for channel in range(3)]
    valid = np.ones(fft_samples, dtype=np.bool_)
    design = _fingerprint(np.full(days, fft_samples, dtype=np.int64), valid, valid)
    window = FixedWindowPrewhitening((bins, bins.copy()), blocks, "window_only", design)
    if all_bins:
        expect(window.fingerprint == archived_fingerprint, "Rebuilt full Hann identity changed")
    permutation = packing.transpose(1, 0, 2, 3).ravel()
    inverse = np.argsort(permutation)
    permutation.setflags(write=False)
    inverse.setflags(write=False)
    return FrequencyGaussianLayout(window, permutation, inverse, 6*days)


class GaussianFactor:
    """Shared normalized likelihood operations on original-chart RHS columns."""

    def solve(self, rhs):
        return self.whiten_adjoint(self.whiten(rhs))

    def matvec(self, rhs):
        return self.unwhiten(self.unwhiten_adjoint(rhs))

    def quad(self, rhs):
        return np.square(self.whiten(rhs)).sum(axis=0)

    def logpdf(self, rhs, *, raw_xyz_measure=False):
        dimension = len(rhs)
        value = -.5 * (dimension*np.log(2*np.pi) + self.logdet + self.quad(rhs))
        return value + ((dimension//3)*np.log(6.) if raw_xyz_measure else 0.)


class DenseGaussian(GaussianFactor):
    """Natural-chart Cholesky with exact diagonal equilibration."""

    def __init__(self, lower, scale):
        self.lower = lower
        self.scale = scale
        self.dimension = len(scale)
        self.logdet = float(2*np.log(lower.diagonal()).sum()+2*np.log(scale).sum())

    @classmethod
    def factor(cls, covariance):
        corr, scale = balanced_covariance(covariance)
        lower = cholesky(corr, lower=True, check_finite=False)
        return cls(lower, scale)

    def whiten(self, rhs):
        value = rhs_array(rhs, self.dimension)
        rhs_scaled = value/scales_for(self.scale, value)
        return solve_triangular(self.lower, rhs_scaled, lower=True, check_finite=False)

    def whiten_adjoint(self, rhs):
        value = rhs_array(rhs, self.dimension)
        y = solve_triangular(self.lower, value, lower=True, trans="T", check_finite=False)
        return y/scales_for(self.scale, y)

    def unwhiten(self, rhs):
        value = rhs_array(rhs, self.dimension)
        y = self.lower @ value
        return y*scales_for(self.scale, y)

    def unwhiten_adjoint(self, rhs):
        value = rhs_array(rhs, self.dimension)
        return self.lower.T @ (value*scales_for(self.scale, value))


class FixedHannGaussian(GaussianFactor):
    """Full Cholesky after a fixed Hann congruence with raw measure restored."""

    def __init__(self, layout, chart_factor):
        self.layout = layout
        self.chart = chart_factor
        self.dimension = self.chart.dimension
        self.logdet = self.chart.logdet - 2*layout.window.logabsdet

    @classmethod
    def factor(cls, layout, covariance):
        return cls(layout, DenseGaussian.factor(layout.covariance(covariance)))

    def whiten(self, rhs):
        return self.chart.whiten(self.layout.to_frequency(rhs))

    def whiten_adjoint(self, rhs):
        return self.layout.frequency_adjoint(self.chart.whiten_adjoint(rhs))

    def unwhiten(self, rhs):
        return self.layout.from_frequency(self.chart.unwhiten(rhs))

    def unwhiten_adjoint(self, rhs):
        return self.chart.unwhiten_adjoint(self.layout.inverse_frequency_adjoint(rhs))


class ExactHannGaussian(TDCIIFrequencyGaussian):
    """Existing frequency-prioritized tree, with a shared quadratic-form API."""

    def quad(self, rhs):
        return np.square(self.whiten(rhs)).sum(axis=0)


class Radius128Gaussian(GaussianFactor):
    """Registered natural-chart |FFT bin distance| ≤ 128, across both days."""

    def __init__(self, root, scale, permutation):
        self.root = root
        self.scale = scale
        self.permutation = permutation
        self.inverse = np.argsort(permutation)
        self.dimension = len(scale)
        self.logdet = float(2*np.log(root[0]).sum()+2*np.log(scale).sum())

    @classmethod
    def factor(cls, covariance, bins):
        bins = np.asarray(bins)
        expect(bins.ndim == 1 and bins.size > 0 and bins.dtype.kind in "iu"
               and np.all(np.diff(bins) > 0), "Expected ordered FFT bin IDs")
        m = len(bins)
        d = m * 12
        matrix = np.asarray(covariance)
        expect(matrix.shape == (d, d) and matrix.dtype.kind in "fiu"
               and np.isfinite(matrix).all(), "Invalid packed covariance on radius 128 domain")
        order = np.arange(d).reshape(2, m, 6).transpose(1, 0, 2).ravel()
        diagonal = matrix.diagonal()[order]
        expect(np.all(diagonal > 0), "Radius 128 requires positive covariance variances")
        scale = np.sqrt(diagonal)
        limits = np.searchsorted(bins, bins+128, side="right")-np.arange(m)
        width = 12*int(limits.max())
        band = np.zeros((width, d), dtype=np.float64, order="F")
        for offset in range(width):
            first = np.arange(d-offset)
            second = first+offset
            keep = bins[second//12]-bins[first//12] <= 128
            i, j = first[keep], second[keep]
            band[offset, i] = matrix[order[j], order[i]]/(scale[j]*scale[i])
        root = cholesky_banded(band, lower=True, check_finite=False, overwrite_ab=True)
        return cls(root, scale, order)

    def _triangular_solve(self, rhs, *, transpose=False):
        value = rhs[:, None] if rhs.ndim == 1 else rhs
        solved, info = dtbtrs(self.root, value, uplo="L", trans="T" if transpose else "N")
        expect(info == 0 and np.isfinite(solved).all(), "Radius 128 triangular solve failed")
        return solved[:, 0] if rhs.ndim == 1 else solved

    def _triangular_apply(self, rhs, *, transpose=False):
        width = self.root.shape[0]-1
        if rhs.ndim == 1:
            return dtbmv(width, self.root, rhs, lower=1, trans=int(transpose))
        return np.column_stack(
            [dtbmv(width, self.root, value, lower=1, trans=int(transpose)) for value in rhs.T]
        )

    def whiten(self, rhs):
        value = rhs_array(rhs, self.dimension)[self.permutation]
        return self._triangular_solve(value/scales_for(self.scale, value))

    def whiten_adjoint(self, rhs):
        value = self._triangular_solve(rhs_array(rhs, self.dimension), transpose=True)
        return (value/scales_for(self.scale, value))[self.inverse]

    def unwhiten(self, rhs):
        value = self._triangular_apply(rhs_array(rhs, self.dimension))
        return (value*scales_for(self.scale, value))[self.inverse]

    def unwhiten_adjoint(self, rhs):
        value = rhs_array(rhs, self.dimension)[self.permutation]
        return self._triangular_apply(value*scales_for(self.scale, value), transpose=True)


def independent_lu_parts(covariance, rhs):
    """Independent equilibrated pivoted-LU oracle, returning (quadratic, logdet)."""
    normalized, scale = balanced_covariance(covariance)
    y = rhs_array(rhs, len(scale))
    scaled_rhs = y/scales_for(scale, y)
    lu, pivots = lu_factor(normalized, overwrite_a=True, check_finite=False)
    diagonal = lu.diagonal()
    sign = (np.count_nonzero(diagonal < 0) + np.count_nonzero(pivots != np.arange(len(scale)))) % 2
    expect(sign == 0 and np.all(diagonal != 0.), "Dense LU determinant is not positive")
    estimate = lu_solve((lu, pivots), scaled_rhs, check_finite=False)
    quad = np.sum(scaled_rhs*estimate, axis=0)
    determinant = float(np.log(np.abs(diagonal)).sum()+2*np.log(scale).sum())
    return quad, determinant


def independent_lu_logpdf(covariance, rhs, *, raw_xyz_measure=False):
    quad, determinant = independent_lu_parts(covariance, rhs)
    dimension = len(covariance)
    value = -.5 * (dimension*np.log(2*np.pi) + determinant + quad)
    return value + ((dimension//3)*np.log(6.) if raw_xyz_measure else 0.)


def column_relative(actual, reference):
    numerator = np.linalg.norm(actual - reference, axis=0)
    denominator = np.maximum(np.linalg.norm(reference, axis=0), np.finfo(float).tiny)
    return float(np.max(numerator/denominator))


def algebra_probes(model, dense, covariance, probes):
    """Check exact and represented actions in reference or candidate white units.

    Covariance residuals in raw coordinates can be nearly zero on the largest
    mode while important weak directions are inaccurate. Report dimensionless
    residuals after exact reference equilibration as well as compatibility
    with the operator the candidate actually represents.
    """
    natural_rhs = dense.unwhiten(probes)
    model_white = model.whiten(natural_rhs)
    inverse_solution = model.solve(natural_rhs)
    reference_white = dense.whiten(natural_rhs)
    dual = model.whiten_adjoint(probes)
    represented_test = model.whiten(model.matvec(dual))
    actual_test = model.whiten(covariance @ dual)
    denom = (np.linalg.norm(probes)*np.linalg.norm(model_white)
             + np.linalg.norm(dual)*np.linalg.norm(natural_rhs))
    return {
        "whitening_roundtrip_relative": column_relative(
            dense.whiten(model.unwhiten(model_white)), reference_white),
        "whitening_adjoint_relative": float(max(abs(np.vdot(model_white, probes)-
                                                np.vdot(natural_rhs, dual)), 0.)/denom),
        "represented_white_congruence_relative": column_relative(represented_test, probes),
        "true_white_congruence_relative": column_relative(actual_test, probes),
        "represented_solve_residual_relative": column_relative(
            dense.whiten(model.matvec(inverse_solution)), reference_white),
        "true_solve_residual_relative": column_relative(
            dense.whiten(covariance @ inverse_solution), reference_white),
    }



def native_algebra_probes(model, covariance, probes):
    """Independently check factor operations in the model's equilibrated chart."""
    if isinstance(model, ExactHannGaussian):
        matrix = model.layout.covariance(covariance)
        scale = model.scales
        white, dual = model.tree.whiten, model.tree.whiten_adjoint
        unwhite, undual = model.tree.unwhiten, model.tree.unwhiten_adjoint
    elif isinstance(model, Radius128Gaussian):
        matrix = covariance[np.ix_(model.permutation, model.permutation)]
        scale = model.scale
        white = model._triangular_solve
        unwhite = model._triangular_apply

        def dual(rhs):
            return model._triangular_solve(rhs, transpose=True)

        def undual(rhs):
            return model._triangular_apply(rhs, transpose=True)
    else:
        dense = model.chart if isinstance(model, FixedHannGaussian) else model
        matrix = model.layout.covariance(covariance) if isinstance(model, FixedHannGaussian) else covariance
        scale = dense.scale

        def white(rhs):
            return solve_triangular(dense.lower, rhs, lower=True, check_finite=False)

        def dual(rhs):
            return solve_triangular(dense.lower, rhs, lower=True, trans="T", check_finite=False)

        def unwhite(rhs):
            return dense.lower @ rhs

        def undual(rhs):
            return dense.lower.T @ rhs

    matrix = matrix / scale[:, None] / scale[None, :]
    e = rhs_array(probes, len(scale))
    rhs = unwhite(e)
    y = white(rhs)
    dual_rhs = dual(e)
    solution = dual(y)
    represented = unwhite(undual(solution))
    normalization = np.linalg.norm(y)*np.linalg.norm(e) + np.linalg.norm(rhs)*np.linalg.norm(dual_rhs)
    return {
        "whitening_roundtrip_relative": column_relative(y,e),
        "whitening_adjoint_relative": float(abs(np.vdot(y,e)-np.vdot(rhs,dual_rhs))/normalization),
        "represented_white_congruence_relative": column_relative(white(unwhite(undual(dual_rhs))),e),
        "true_white_congruence_relative": column_relative(white(matrix @ dual_rhs),e),
        "represented_solve_residual_relative": column_relative(white(represented),y),
        "true_solve_residual_relative": column_relative(white(matrix @ solution),y),
    }
