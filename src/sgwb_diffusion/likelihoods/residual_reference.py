"""Route B composition of a Gaussian VP reference and a residual score."""

from dataclasses import dataclass

import numpy as np

from ..models.residual_score import ScoreEvaluation, ScoreField
from .gaussian_reference import GaussianVPReference, ReferenceError


@dataclass(frozen=True)
class GaussianScoreDifference:
    """Known answer for two Gaussian VP fields in the same coordinates."""

    reference: GaussianVPReference
    target: GaussianVPReference

    def __call__(self, x: np.ndarray, time: float) -> ScoreEvaluation:
        target = self.target.evaluate(x, time)
        reference = self.reference.evaluate(x, time)
        return ScoreEvaluation(target.score - reference.score, target.divergence - reference.divergence)


@dataclass(frozen=True)
class CorrectedScore:
    """Combined field for a prepared candidate, with an explicit failure status."""

    reference: GaussianVPReference
    residual: ScoreField

    def __call__(self, x: np.ndarray, time: float) -> ScoreEvaluation:
        reference = self.reference.evaluate(x, time)
        delta = self.residual(x, time)
        score = np.asarray(delta.score, dtype=np.float64)
        divergence = np.asarray(delta.divergence, dtype=np.float64)
        if score.shape != reference.score.shape or divergence.ndim != 0:
            raise ReferenceError("invalid_residual", "Expected a state-shaped residual and scalar divergence")
        with np.errstate(over="ignore", invalid="ignore"):
            total = score + reference.score
            trace = float(divergence) + reference.divergence
        if not np.isfinite(total).all() or not np.isfinite(trace):
            raise ReferenceError("numerical_failure", "Nonfinite corrected score or divergence")
        return ScoreEvaluation(total, trace)
