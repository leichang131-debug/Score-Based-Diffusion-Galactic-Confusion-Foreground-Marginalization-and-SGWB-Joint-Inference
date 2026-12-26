"""Fixed frequency-coordinate transformations for finite-window TDC II XYZ.

Input uses per-day, then per-bin, then [Re(U XYZ), -Im(U XYZ)] packing.
The transforms here act in that measure. In a likelihood expressed in raw XYZ,
account for the existing channel-basis Jacobian separately.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svdvals


_CHANNELS = 3
_PARTS = 2
_WIDTH = _CHANNELS * _PARTS


def _fingerprint(*values):
    digest = hashlib.sha256()
    for value in values:
        array = np.asarray(value)
        array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        digest.update(np.asarray([array.ndim, *array.shape], dtype="<i8").tobytes())
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _bins_by_day(values):
    bins = tuple(np.asarray(day) for day in values)
    if not bins:
        raise ValueError("Provide at least one day of retained FFT bins")
    for day in bins:
        if (day.ndim != 1 or not len(day) or day.dtype.kind not in "iu"
                or np.any(day <= 0) or np.any(day[1:] <= day[:-1])):
            raise ValueError("Retained interior bins must be positive, distinct and ordered")
    return tuple(day.astype(np.int64, copy=True) for day in bins)


def _array(value, shape, label):
    array = np.asarray(value)
    if array.shape[-len(shape):] != shape or array.dtype.kind not in "fiu":
        raise ValueError(f"Expected a real {label} with trailing shape {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite {label}")
    return array.astype(np.float64, copy=False)


def _day_groups(bins):
    offset = 0
    for day in bins:
        indices = np.arange(offset, offset + _WIDTH*len(day)).reshape(-1, _PARTS, _CHANNELS)
        yield indices.transpose(1, 2, 0)
        offset += _WIDTH*len(day)


def _lower_factor(gram):
    # Round-off asymmetry does not define a valid triangular factor by itself.
    scale = np.abs(gram).max()
    if np.abs(gram-gram.T).max() > 64*np.finfo(float).eps*scale:
        raise ValueError("Fixed Gram matrix is not symmetric")
    try:
        return cholesky((gram+gram.T)*0.5, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Observation mask or fixed anchor produced a rank-deficient block") from exc


@dataclass(frozen=True)
class _Block:
    indices: np.ndarray
    factor: np.ndarray
    day: int
    part: int
    channel: int


class FixedWindowPrewhitening:
    """Hold an invertible, observation-design-dependent or fixed-anchor map.

    The two covariance-domain methods apply full congruences. This preserves
    cross-day, cross-channel and real/negative-imaginary cross-covariances.
    Only the transformation's factors are block diagonal.
    """

    def __init__(self, bins, blocks, family, design):
        self.dimension = _WIDTH*sum(map(len,bins))
        self.family = family
        self._blocks = tuple(blocks)
        for block in self._blocks:
            block.indices.setflags(write=False)
            block.factor.setflags(write=False)
        self._bins = bins
        self._design = design
        self.logabsdet = -sum(
            np.log(block.factor if block.factor.ndim == 1 else block.factor.diagonal()).sum()
            for block in self._blocks
        ).item()
        self.fingerprint = _fingerprint(
            np.frombuffer(family.encode("ascii"),dtype=np.uint8),
            np.frombuffer(design.encode("ascii"),dtype=np.uint8),
            *bins,
            *(value for block in self._blocks for value in (block.indices, block.factor)),
        )

    @classmethod
    def from_window(cls, nfft, bins_by_day, valid_samples=None):
        """Build a separate cosine and sine Gram for every effective day mask.

        A Boolean mask selects valid positions on each original uniform FFT
        grid. Trigonometric rows and the full-grid Hann taper are restricted
        to those positions, and the retained rows are demeaned over those
        positions. Data with missing positions must use this same convention.
        """
        bins = _bins_by_day(bins_by_day)
        lengths = np.broadcast_to(np.asarray(nfft), (len(bins),))
        if lengths.dtype.kind not in "iu" or np.min(lengths) < 3:
            raise ValueError("Supply valid integer FFT lengths")
        if valid_samples is None:
            masks = tuple(np.ones(length, dtype=bool) for length in lengths)
        else:
            masks = tuple(np.asarray(mask) for mask in valid_samples)
            if len(masks) != len(bins):
                raise ValueError("Supply one validity mask per day")
        masks_hash = _fingerprint(lengths.astype(np.int64), *masks)
        factors, blocks = {}, []
        for day, (length, indices, groups, mask) in enumerate(
            zip(lengths, bins, _day_groups(bins), masks, strict=True)
        ):
            if (mask.dtype.kind != "b" or mask.shape != (length,) or np.sum(mask) <= len(indices)
                    or indices[-1] > (length-1)//2):
                raise ValueError("Incompatible mask, FFT endpoints or insufficient valid samples")
            key = _fingerprint(np.asarray(length,np.int64), indices, mask)
            if key not in factors:
                angle = (2*np.pi/length)*indices[:, None]*np.flatnonzero(mask)
                taper = np.hanning(length)[mask]
                lowers = []
                for func in (np.cos, np.sin):
                    rows = func(angle)*taper
                    rows -= rows.mean(axis=1, keepdims=True)
                    lowers.append(_lower_factor(rows @ rows.T))
                factors[key] = tuple(lowers)
            for part, lower in enumerate(factors[key]):
                for channel, group in enumerate(groups[part]):
                    blocks.append(_Block(group,lower,day,part,channel))
        return cls(bins, blocks, "window_only", masks_hash)

    @classmethod
    def from_anchor(cls, covariance, bins_by_day, *, diagonal_only=False):
        """Freeze coordinate scales or frequency block factors at a fixed anchor."""
        bins = _bins_by_day(bins_by_day)
        dim = _WIDTH*sum(map(len,bins))
        anchor = _array(covariance, (dim,dim), "anchor covariance")
        if anchor.ndim != 2 or np.any(anchor.diagonal() <= 0):
            raise ValueError("Anchor must be one covariance with all positive coordinate variances")
        blocks = []
        for day, groups in enumerate(_day_groups(bins)):
            for part, channels in enumerate(groups):
                for channel, group in enumerate(channels):
                    if diagonal_only:
                        lower = np.sqrt(anchor.diagonal()[group])
                    else:
                        lower = _lower_factor(anchor[np.ix_(group,group)])
                    blocks.append(_Block(group, lower, day, part, channel))
        family = "diagonal_only" if diagonal_only else "development_anchor"
        return cls(bins, blocks, family, _fingerprint(anchor))

    def _apply(self, value, *, invert, transpose):
        source = _array(value, (self.dimension,), "packed observation")
        result = np.empty_like(source)
        for block in self._blocks:
            indices, lower = block.indices, block.factor
            rhs = source[..., indices]
            if lower.ndim == 1:
                result[..., indices] = rhs*lower if invert else rhs/lower
                continue
            flat_rhs = rhs.reshape(-1,len(indices)).T
            if invert:
                transformed = (lower.T if transpose else lower) @ flat_rhs
            else:
                transformed = solve_triangular(
                    lower, flat_rhs, lower=True, trans="T" if transpose else "N", check_finite=False,
                )
            result[..., indices] = transformed.T.reshape(rhs.shape)
        if not np.isfinite(result).all():
            raise FloatingPointError("Fixed change of observation coordinates produced a nonfinite result")
        return result

    def forward(self, value):
        """Compute W times each packed observation or template."""
        return self._apply(value, invert=False, transpose=False)

    def inverse(self, value):
        """Unpack a transformed observation via the original Cholesky factors."""
        return self._apply(value, invert=True, transpose=False)

    def adjoint(self, value):
        """Apply W transposed to each packed observation."""
        return self._apply(value, invert=False, transpose=True)

    def inverse_adjoint(self, value):
        """Apply the inverse transposed coordinate transform."""
        return self._apply(value, invert=True, transpose=True)

    def _congruence(self, value, transform):
        covariance = _array(value, (self.dimension,self.dimension), "covariance")
        left = transform(covariance.swapaxes(-1,-2)).swapaxes(-1,-2)
        return transform(left)

    def covariance(self, value):
        """Apply W C W.T to a covariance, or batch of covariances."""
        return self._congruence(value, self.forward)

    def inverse_covariance(self, value):
        """Reconstruct the input covariance after an untruncated transformation."""
        return self._congruence(value, self.inverse)

    def matvec(self, action, value):
        """Apply W C W.T to value without forming an inverse or dense covariance."""
        return self.forward(action(self.adjoint(value)))

    def diagnostics(self):
        """Report factor extrema, numerical conditioning and the coordinate ledger."""
        unique = {}
        groups = []
        for block in self._blocks:
            factor = block.factor
            key = _fingerprint(factor)
            if key not in unique:
                diagonal = factor if factor.ndim == 1 else np.diag(factor)
                singular = np.abs(diagonal) if factor.ndim == 1 else svdvals(factor,check_finite=False)
                unique[key] = {
                    "min_cholesky_pivot":float(np.min(diagonal)),
                    "max_cholesky_pivot":float(np.max(diagonal)),
                    "gram_condition":float((np.max(singular)/np.min(singular))**2),
                    "factor_sha256":key,
                }
            groups.append({
                "day":block.day, "part":("real","negative_imaginary")[block.part],
                "channel":block.channel, "length":len(block.indices),
                "coordinate_sha256":_fingerprint(block.indices), **unique[key],
            })
        return {
            "family":self.family, "dimension":self.dimension,
            "fingerprint":self.fingerprint, "design_sha256":self._design,
            "bin_sha256_by_day":[_fingerprint(bins) for bins in self._bins],
            "logabsdet":self.logabsdet, "groups":groups,
        }
