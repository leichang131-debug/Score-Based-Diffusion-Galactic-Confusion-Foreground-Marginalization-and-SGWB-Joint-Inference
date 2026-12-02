"""Integer XYZ basis isolating the nearly null common TDI channel."""

from math import fsum
import numpy as np


XYZ_BASIS = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]])
XYZ_BASIS_DETERMINANT = 6


def channel_congruence(matrices):
    """Apply U C U^T with accurately summed terms before adding components."""
    values = np.asarray(matrices)
    result = np.empty_like(values)
    for i, a in enumerate(XYZ_BASIS):
        for j, b in enumerate(XYZ_BASIS):
            coefficients = a[:, None]*b
            ii, jj = np.nonzero(coefficients)
            terms = values[..., ii, jj] * coefficients[ii, jj]
            flat = terms.reshape(-1, len(ii))
            total = np.array([fsum(row) for row in flat.real])
            if np.iscomplexobj(values):
                total = total + 1j*np.array([fsum(row) for row in flat.imag])
            result[..., i, j] = total.reshape(values.shape[:-2])
    return result


def real_probe_congruence(matrices):
    """Apply the channel map to every real or imaginary XYZ triple."""
    q = matrices.shape[-1]//3
    blocks = matrices.reshape(*matrices.shape[:-2], q, 3, q, 3).swapaxes(-3, -2)
    return channel_congruence(blocks).swapaxes(-3, -2).reshape(matrices.shape)
