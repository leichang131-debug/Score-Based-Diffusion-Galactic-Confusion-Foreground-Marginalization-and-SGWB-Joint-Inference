"""Linear variance-preserving diffusion in real-valued data coordinates."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, sqrt

import numpy as np


@dataclass(frozen=True)
class VPCoefficients:
    beta: float
    alpha: float
    signal_variance: float
    noise_variance: float


@dataclass(frozen=True)
class VPSchedule:
    """Linear beta schedule on the unit interval."""

    beta_start: float
    beta_end: float

    def __post_init__(self):
        if not (isfinite(self.beta_start) and isfinite(self.beta_end)
                and 0 < self.beta_start <= self.beta_end):
            raise ValueError("Expected finite, positive, nondecreasing VP rates")

    def coefficients(self, time: float) -> VPCoefficients:
        if not isfinite(time) or not 0 <= time <= 1:
            raise ValueError("VP time must be in [0, 1]")
        slope = self.beta_end - self.beta_start
        integrated_rate = time * (self.beta_start + 0.5 * slope * time)
        return VPCoefficients(
            beta=self.beta_start + slope * time,
            alpha=exp(-0.5 * integrated_rate),
            signal_variance=exp(-integrated_rate),
            noise_variance=-expm1(-integrated_rate),
        )

    def perturb(self, initial, standard_noise, time: float) -> np.ndarray:
        """Apply the exact VP marginal kernel with a caller-provided noise draw."""
        initial = np.asarray(initial, dtype=np.float64)
        noise = np.asarray(standard_noise, dtype=np.float64)
        if initial.shape != noise.shape:
            raise ValueError("VP noise must have the same shape as the initial state")
        coefficients = self.coefficients(time)
        return coefficients.alpha * initial + sqrt(coefficients.noise_variance) * noise
