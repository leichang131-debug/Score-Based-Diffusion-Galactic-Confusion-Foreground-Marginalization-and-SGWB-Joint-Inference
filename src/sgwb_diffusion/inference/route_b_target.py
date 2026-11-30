"""Likelihood and posterior adapter for fixed Route B observations."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..data.route_b_features import fft_real_covariance
from ..data.route_b_whitening import FixedWhitening
from ..likelihoods.gaussian_reference import GaussianVPReference, ReferenceError
from ..likelihoods.probability_flow import FlowSettings, evaluate_corrected_likelihood
from ..likelihoods.residual_reference import CorrectedScore
from ..models.vp import VPSchedule
from ..physics.parameters import ParameterContract


@dataclass(frozen=True)
class RouteBTarget:
    observation: np.ndarray
    whitening: FixedWhitening
    covariance_at: Callable
    parameters: ParameterContract
    fft_factor: float
    schedule: VPSchedule
    settings: FlowSettings
    bind_residual: Callable
    terminal_logpdf: Callable

    def __post_init__(self):
        state = self.whitening.apply(self.observation)
        state.flags.writeable = False
        object.__setattr__(self, "_state", state)

    def prepare_reference(self, theta):
        """Build the same reference used by DSM and corrected inference."""
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (10,) or not np.isfinite(theta).all():
            raise ReferenceError("invalid_parameter", "Expected one finite ten-parameter candidate")
        lower, upper = np.asarray(self.parameters.prior_bounds).T
        if np.any(theta < lower) or np.any(theta > upper):
            raise ReferenceError("outside_prior", "Candidate outside the registered prior")
        try:
            physical = fft_real_covariance(self.covariance_at(theta), self.fft_factor)
        except ValueError as error:
            raise ReferenceError("invalid_covariance", "Invalid A-matched covariance lift") from error
        mean, covariance = self.whitening.reference_moments(physical)
        return GaussianVPReference(mean, covariance, self.schedule)

    def evaluate(self, theta):
        reference = self.prepare_reference(theta)
        field = CorrectedScore(reference, self.bind_residual(self.parameters.code_to_network(theta)))
        return evaluate_corrected_likelihood(
            self._state, reference, field, self.schedule,
            lambda x, time: self.terminal_logpdf(theta, x, time), self.settings,
            log_abs_det=self.whitening.log_abs_det,
        )

    def log_posterior(self, theta):
        """Uniform ten-parameter code prior and full corrected likelihood."""
        try:
            result = self.evaluate(theta)
        except ReferenceError as error:
            if error.status == "outside_prior":
                return -np.inf
            raise
        return result.log_b - float(np.log(np.diff(self.parameters.prior_bounds, axis=1)).sum())
