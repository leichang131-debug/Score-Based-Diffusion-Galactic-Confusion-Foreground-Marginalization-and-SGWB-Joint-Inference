"""Candidate binary64 batch Gram updates for the v1.9.4 C engineering panel."""

import ctypes
import math
from types import SimpleNamespace

import numpy as np
from scipy.linalg.blas import dgemm, dsyrk


BACKENDS = ("production_platform", "split_numpy", "portable_dsyrk", "tiled_dsyrk_dgemm")


def _native_syrk():
    try:
        function = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").cblas_dsyrk
    except (OSError, AttributeError):
        return None
    function.argtypes = [ctypes.c_int] * 5 + [
        ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int
    ]
    function.restype = None
    return function


def _add_upper(destination, product):
    width = destination.shape[0]
    for start in range(0, width, 64):
        stop = min(start + 64, width)
        block = destination[start:stop, start:]
        np.add(block, product[start:stop, start:], out=block,
               where=np.arange(start, stop)[:, None] <= np.arange(start, width)[None, :])


class RankUpdateWorkspace:
    """Compute each batch into independent storage before one addition per cell."""

    def __init__(self, dimension, backend, tile_width=512):
        if dimension <= 0 or backend not in BACKENDS or tile_width <= 0:
            raise ValueError("Invalid Gram workspace configuration")
        self.dimension = dimension
        self.backend = backend
        self.tile_width = tile_width
        self.native = _native_syrk() if backend == "production_platform" else None
        self._product = None

    @property
    def implementation(self):
        if self.backend == "production_platform":
            return "Accelerate CBLAS split DSYRK" if self.native is not None else "NumPy platform fallback"
        return self.backend

    def add(self, group_upper, matrix, cut, alpha=1.0):
        n, depth = matrix.shape
        if (cut < 0 or n != self.dimension - cut or n == 0 or depth == 0
                or group_upper.shape != (self.dimension, self.dimension)
                or group_upper.dtype != np.float64 or matrix.dtype != np.float64
                or not group_upper.flags.f_contiguous or not matrix.flags.f_contiguous
                or not math.isfinite(alpha)):
            raise ValueError("Invalid batch rank-update layout")
        target = group_upper[cut:, cut:]
        if self.backend == "tiled_dsyrk_dgemm":
            self._add_tiled(target, matrix, alpha)
        elif self.native is not None:
            if self._product is None:
                self._product = np.empty_like(group_upper)
            product = self._product[:n, :n]
            self.native(102, 121, 111, n, depth, alpha, matrix.ctypes.data, n, 0.,
                        product.ctypes.data, self.dimension)
            _add_upper(target, product)
        elif self.backend == "portable_dsyrk":
            if self._product is None or self._product.shape != (n, n):
                self._product = np.empty((n, n), dtype=np.float64, order="F")
            product = dsyrk(alpha, matrix, c=self._product, beta=0., lower=0, overwrite_c=1)
            _add_upper(target, product)
        else:
            # The Linux coordinates path adds only the upper contribution, with
            # a separate addition to the previously accumulated batch.
            target += np.triu(matrix @ matrix.T if alpha == 1. else (matrix @ matrix.T) * alpha)

    def _add_tiled(self, target, matrix, alpha):
        n = len(matrix)
        tiles = [(start, min(start + self.tile_width, n))
                 for start in range(0, n, self.tile_width)]
        packed = [np.asfortranarray(matrix[start:stop]) for start, stop in tiles]
        for row, (first, last) in enumerate(tiles):
            block = packed[row]
            diagonal = dsyrk(alpha, block, beta=0., lower=0)
            _add_upper(target[first:last, first:last], diagonal)
            for col in range(row + 1, len(tiles)):
                start, stop = tiles[col]
                off_diagonal = dgemm(alpha, block, packed[col], beta=0., trans_b=True)
                target[first:last, start:stop] += off_diagonal

    def hook(self, group):
        """Preserve the frozen QuarticIntervals.add CBLAS hook and ray inputs."""
        if not hasattr(group, "upper"):
            group = SimpleNamespace(upper=group)

        def split_syrk(layout, uplo, trans, width, depth, alpha, pointer, leading,
                       beta, destination, destination_leading):
            cut = self.dimension - width
            if (cut < 0 or (layout, uplo, trans, leading, beta, destination, destination_leading)
                    != (102, 121, 111, width, 1., group.upper[cut:, cut:].ctypes.data, self.dimension)):
                raise ValueError("Unexpected frozen upper-rank update request")
            values = np.ctypeslib.as_array((ctypes.c_double * (width * depth)).from_address(pointer))
            self.add(group.upper, values.reshape((width, depth), order="F"), cut, alpha)

        return split_syrk

    def attach(self, intervals):
        for group in intervals.arrays:
            group.syrk = self.hook(group)
        return intervals
