"""Deterministic rank-eight development controls for v1.9.1 item 02.6."""

import numpy as np
from scipy.optimize import nnls


METHODS = ("fixed8", "best8", "rotated_nnls", "rotated_source")
LAMBDA = 0.50
DELTA_CAP = 0.97
DIMENSION = 60
DIAGONAL = np.diag_indices(DIMENSION)
MIXED = np.triu_indices(DIMENSION, 1)


def fit(cumulants, contraction, rank=8):
    """Fit the four frozen-axis controls using only the supplied fitting centers.

    The tensors' signed K_iijj slices have shape (centers, 60, 60).
    contraction(directions) takes unit rows and returns signed physical
    fourth cumulants from precisely the same centers. Strengths a are
    nonnegative in T_M = -sum_k a_k u_k**(tensor power 4). The two rotated
    controls share an orthonormal basis. Their optimization targets differ.

    Return axes (methods, 60, rank), strengths (methods, rank), and the
    descending eigenvalues of the fitting centers' mean -K.
    """
    signed = np.asarray(cumulants, dtype=float)
    if (signed.ndim != 3 or signed.shape[1:] != (DIMENSION, DIMENSION)
            or not len(signed) or not np.isfinite(signed).all()):
        raise ValueError("Invalid fitting cumulant matrices")
    if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= DIMENSION:
        raise ValueError("Invalid number of fitting directions")
    np.testing.assert_allclose(signed, signed.swapaxes(-1, -2), rtol=1e-12, atol=1e-15)
    if np.any(signed > 1e-15):
        raise ValueError("Expected nonpositive sign of K_iijj on the physical reference")

    physical = -signed
    average = physical.mean(axis=0)
    training_diagonal = physical[:, DIAGONAL[0], DIAGONAL[1]]
    selected = np.argsort(-np.mean(training_diagonal**2, axis=0), kind="stable")[:rank]
    eigenvalues, eigenvectors = np.linalg.eigh((average + average.T) * 0.5)
    eigenvalues, rotation = eigenvalues[::-1], eigenvectors[:, -1:-rank-1:-1].copy()
    pivots = np.argmax(np.abs(rotation), axis=0)
    rotation *= np.copysign(1.0, rotation[pivots, np.arange(rank)])

    # Family normalization is the fitting mean of the sum of squared K_iijj
    # entries. It is equivalent to familywise RMS normalization of the MSE.
    squared_axes = rotation**2
    design, target = [], []
    for row, col in (DIAGONAL, MIXED):
        scale = np.sqrt(np.mean(np.sum(physical[:, row, col]**2, axis=1)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("A fitting slice family has no positive error scale")
        design.append((squared_axes[row] * squared_axes[col]) / scale)
        target.append(average[row, col] / scale)
    slice_fit = nnls(np.vstack(design), np.concatenate(target))[0]

    exact_axis = np.asarray(contraction(rotation.T), dtype=float)
    if (exact_axis.shape != (len(signed), rank) or not np.isfinite(exact_axis).all()
            or np.any(exact_axis > 1e-15)):
        raise ValueError("Invalid fitting data for rotated physical contractions")
    axes = np.stack((np.eye(DIMENSION)[:, :rank], np.eye(DIMENSION)[:, selected],
                     rotation, rotation))
    strengths = np.stack((average.diagonal()[:rank], average.diagonal()[selected],
                          slice_fit, -exact_axis.mean(axis=0)))
    if not np.all((strengths >= 0) & (strengths < 2*LAMBDA*DELTA_CAP**4)):
        raise ValueError("Fitted directional strengths violate the amplitude bound")
    np.testing.assert_allclose(
        axes.transpose(0, 2, 1) @ axes,
        np.broadcast_to(np.eye(rank), (len(METHODS), rank, rank)),
        rtol=0, atol=1e-12,
    )
    return axes, strengths, eigenvalues
