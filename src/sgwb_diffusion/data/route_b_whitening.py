"""Fixed shared or position-dependent transforms in Route B coordinates."""

from dataclasses import dataclass
import hashlib
from itertools import chain

import numpy as np


@dataclass(frozen=True)
class FixedWhitening:
    matrix: np.ndarray
    center: np.ndarray
    shape: tuple[int, int, int]

    def __post_init__(self):
        days, bins, channels = self.shape
        matrix, center = (np.array(value, dtype=np.float64, copy=True)
                          for value in (self.matrix, self.center))
        if (channels != 6 or min(days, bins) < 1
                or matrix.shape not in ((6, 6), (bins, 6, 6), (days, bins, 6, 6))
                or center.shape != matrix.shape[:-1]
                or not np.isfinite(matrix).all() or not np.isfinite(center).all()):
            raise ValueError("Expected aligned shared, frequency or day/frequency whitening blocks")
        sign, logdet = np.linalg.slogdet(matrix)
        if np.any(sign == 0) or not np.isfinite(logdet).all():
            raise ValueError("Whitening blocks must be invertible")
        matrix.flags.writeable = center.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "center", center)

    @property
    def fingerprint(self):
        """Canonical SHA-256 of the applied map, independent of archive encoding."""
        digest = hashlib.sha256(b"route-b-fixed-whitening-v1")
        digest.update(np.asarray(self.shape, dtype="<i8").tobytes())
        digest.update(np.asarray([self.matrix.ndim, *self.matrix.shape], dtype="<i8").tobytes())
        digest.update(self.matrix.astype("<f8", copy=False).tobytes(order="C"))
        digest.update(self.center.astype("<f8", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    @property
    def log_abs_det(self):
        logdet = np.linalg.slogdet(self.matrix)[1]
        return float(np.broadcast_to(logdet, self.shape[:2]).sum())

    def apply(self, packed):
        packed = np.asarray(packed, dtype=np.float64)
        if packed.shape != (6, *self.shape[:2]) or not np.isfinite(packed).all():
            raise ValueError("Unexpected packed observation for this whitening grid")
        return np.einsum("...ij,...j->...i", self.matrix, np.moveaxis(packed, 0, -1) - self.center)

    def reference_moments(self, covariance):
        if np.shape(covariance) != (*self.shape, 6):
            raise ValueError("Covariance blocks do not match the whitening grid")
        mean = -np.einsum("...ij,...j->...i", self.matrix, self.center)
        return mean, self.matrix @ covariance @ self.matrix.swapaxes(-1, -2)

    def save(self, path):
        np.savez_compressed(path, matrix=self.matrix, center=self.center, shape=self.shape)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["matrix"], data["center"], tuple(map(int, data["shape"])))


def fit_whitening(train_members, mode, shrinkage=0.1):
    """Fit training members only, with scalar-identity covariance shrinkage.

    Each member has packed shape [6, day, frequency]. The caller owns split
    selection and archives its manifest hash with the resulting transform.
    """
    axes = {"shared": (0, 1, 2), "frequency": (0, 1), "day_frequency": (0,)}
    if mode not in axes or not 0 < shrinkage <= 1:
        raise ValueError("Expected a whitening mode and shrinkage in (0, 1]")
    members = iter(train_members)
    first = next(members, None)
    if first is None or np.ndim(first) != 3 or np.shape(first)[0] != 6:
        raise ValueError("Expected packed training observations")
    shape = (*np.shape(first)[1:], 6)
    sums, products, count = 0, 0, 0
    for member in chain((first,), members):
        x = np.moveaxis(np.asarray(member, dtype=np.float64), 0, -1)[None]
        if x.shape != (1, *shape) or not np.isfinite(x).all():
            raise ValueError("Training observations must share one finite grid")
        sums += x.sum(axis=axes[mode])
        products += (x[..., :, None] * x[..., None, :]).sum(axis=axes[mode])
        count += int(np.prod([x.shape[i] for i in axes[mode]]))
    if count < 2:
        raise ValueError("At least two samples are required per whitening block")
    center = sums / count
    covariance = products / count - center[..., :, None] * center[..., None, :]
    scale = np.trace(covariance, axis1=-2, axis2=-1) / 6
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Training whitening covariance has no positive finite scale")
    regular = (1 - shrinkage) * covariance + shrinkage * scale[..., None, None] * np.eye(6)
    matrix = np.linalg.solve(np.linalg.cholesky(regular), np.broadcast_to(np.eye(6), regular.shape))
    return FixedWhitening(matrix, center, shape)
