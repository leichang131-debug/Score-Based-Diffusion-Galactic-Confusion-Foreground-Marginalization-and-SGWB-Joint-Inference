"""Prepared conditional residual score fields for Route B."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class ScoreEvaluation:
    score: np.ndarray
    divergence: float


class ScoreField(Protocol):
    """One candidate's field in fixed real coordinates.

    Score has the shape of the unbatched input. Divergence is one scalar
    summed over every coordinate. Conditioning parameters are prepared once
    by the caller and held fixed across evaluations.
    """

    def __call__(self, x: np.ndarray, time: float) -> ScoreEvaluation: ...


def zero_residual(x: np.ndarray, time: float) -> ScoreEvaluation:
    """Exact control for a conditional target equal to its reference."""
    return ScoreEvaluation(np.zeros_like(x, dtype=np.float64), 0.0)


class StructuredResidual:
    """A local sparse plus global low-rank score with exact divergence.

    Each projection row v contributes a * v * tanh(v @ x + b). Projection
    rows, amplitudes and offsets are fixed with respect to x. The local
    operator is sparse and the global operator stores only its rank-many
    rows. Columns use C-order flattening of the unbatched state.
    """

    def __init__(self, local, global_modes, *, local_amplitudes, local_offsets,
                 global_amplitudes, global_offsets):
        local = csr_matrix(local, dtype=np.float64, copy=True)
        local.sum_duplicates()
        modes = np.array(global_modes, dtype=np.float64, copy=True)
        dimension = local.shape[1]
        if dimension == 0 or modes.ndim != 2 or modes.shape[1] != dimension:
            raise ValueError("Local and global projections must share a positive input dimension")
        self.dimension = dimension
        self._local = self._prepare(local, local_amplitudes, local_offsets)
        self._global = self._prepare(modes, global_amplitudes, global_offsets)

    @staticmethod
    def _prepare(projection, amplitudes, offsets):
        rows = projection.shape[0]
        amplitudes = np.array(amplitudes, dtype=np.float64, copy=True)
        offsets = np.array(offsets, dtype=np.float64, copy=True)
        if amplitudes.shape != (rows,) or offsets.shape != (rows,):
            raise ValueError("Expected one amplitude and offset per projection row")
        if isinstance(projection, csr_matrix):
            row_squared = np.asarray(projection.multiply(projection).sum(axis=1)).ravel()
        else:
            row_squared = np.einsum("ij,ij->i", projection, projection)
        trace_weights = amplitudes * row_squared
        if not all(np.isfinite(value).all() for value in (amplitudes, offsets, trace_weights)):
            raise ValueError("Expected finite projection rows, amplitudes and offsets")
        return projection, amplitudes, offsets, trace_weights

    @staticmethod
    def _evaluate(x, term):
        projection, amplitudes, offsets, trace_weights = term
        field = projection @ x + offsets
        activated = np.tanh(field)
        # Stable sech squared, including large finite activations.
        tail = np.exp(-2.0 * np.abs(field))
        trace = float(trace_weights @ (4.0 * tail / (1.0 + tail)**2))
        return projection.T @ (amplitudes * activated), trace

    def __call__(self, x: np.ndarray, time: float) -> ScoreEvaluation:
        x = np.asarray(x, dtype=np.float64)
        if x.size != self.dimension:
            raise ValueError("State size differs from the structured projection dimension")
        flat = x.reshape(-1)
        local, local_trace = self._evaluate(flat, self._local)
        global_score, global_trace = self._evaluate(flat, self._global)
        return ScoreEvaluation((local + global_score).reshape(x.shape), local_trace + global_trace)
