"""Likelihood and posterior adapter for fixed Route B observations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..data.route_b_features import fft_real_covariance
from ..data.route_b_whitening import FixedWhitening
from ..likelihoods.gaussian_reference import GaussianVPReference, ReferenceError
from ..likelihoods.probability_flow import FlowSettings, evaluate_corrected_likelihood
from ..likelihoods.residual_reference import CorrectedScore
from ..models.vp import VPSchedule
from ..physics.parameters import ParameterContract

if TYPE_CHECKING:
    from ..likelihoods.tdcii_route_b_reference import TDCIIRouteBReference


@dataclass(frozen=True)
class RouteBTarget:
    observation: np.ndarray
    whitening: FixedWhitening
    covariance_at: Callable | None
    parameters: ParameterContract
    fft_factor: float
    schedule: VPSchedule
    settings: FlowSettings
    bind_residual: Callable
    terminal_logpdf: Callable
    _tdcii_reference: TDCIIRouteBReference | None = field(default=None, repr=False, kw_only=True)

    @classmethod
    def from_tdcii(cls, matrix, fixture, cache, experiment_id, *, whitening, parameters,
                   schedule, settings, bind_residual, terminal_logpdf, expected_matrix_sha256,
                   expected_fixture_sha256, expected_cache_sha256, selection="primary_interior_pair"):
        """Bind the frozen observation and stable reference to a common local parameter contract."""
        from ..likelihoods.tdcii_route_b_reference import load_tdcii_route_b_reference

        entry, reference = load_tdcii_route_b_reference(
            matrix, fixture, cache, experiment_id, selection,
            expected_matrix_sha256=expected_matrix_sha256,
            expected_fixture_sha256=expected_fixture_sha256,
            expected_cache_sha256=expected_cache_sha256,
        )
        return cls._from_tdcii_case(entry["case"], reference, whitening, parameters, schedule,
                                    settings, bind_residual, terminal_logpdf)

    @classmethod
    def from_tdcii_paired(cls, matrix, fixture, cache, observation, realization_id, law, *,
                          whitening, parameters, schedule, settings, bind_residual, terminal_logpdf,
                          expected_matrix_sha256, expected_fixture_sha256, expected_cache_sha256,
                          expected_observation_sha256, expected_role, expected_seed_namespace):
        """Bind a fresh pair member by realization ID without copying any P3 data."""
        from ..likelihoods.tdcii_route_b_reference import load_fresh_tdcii_route_b_reference

        case, reference = load_fresh_tdcii_route_b_reference(
            matrix, fixture, cache, observation, realization_id, law,
            expected_matrix_sha256=expected_matrix_sha256, expected_fixture_sha256=expected_fixture_sha256,
            expected_cache_sha256=expected_cache_sha256, expected_observation_sha256=expected_observation_sha256,
            expected_role=expected_role, expected_seed_namespace=expected_seed_namespace,
        )
        return cls._from_tdcii_case(case, reference, whitening, parameters, schedule,
                                    settings, bind_residual, terminal_logpdf)

    @classmethod
    def _from_tdcii_case(cls, case, reference, whitening, parameters, schedule, settings,
                         bind_residual, terminal_logpdf):
        if tuple(case["parameter_names"]) != parameters.names:
            raise ValueError("Route B parameter order does not match the registered TDC II case")
        if whitening.shape != reference.data_shape:
            raise ValueError("Fixed whitening does not match the registered TDC II grid")
        local_parameters = replace(
            parameters, prior_bounds=tuple(tuple(row) for row in reference.prior_bounds),
            injection=tuple(case["parameters_true"]),
        )
        return cls(
            case["data/packed_xyz"], whitening, None, local_parameters, reference.fft_psd_factor,
            schedule, settings, bind_residual, terminal_logpdf, _tdcii_reference=reference,
        )

    def __post_init__(self):
        if self.covariance_at is None and self._tdcii_reference is None:
            raise ValueError("A Route B Gaussian reference is required")
        state = self.whitening.apply(self.observation)
        state.flags.writeable = False
        object.__setattr__(self, "_state", state)

    @property
    def initial_state(self):
        """The fixed observation in the same coordinates used by the flow and DSM."""
        return self._state

    def prepare_reference(self, theta):
        """Build the same reference used by DSM and corrected inference."""
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (10,) or not np.isfinite(theta).all():
            raise ReferenceError("invalid_parameter", "Expected one finite ten-parameter candidate")
        lower, upper = np.asarray(self.parameters.prior_bounds).T
        if np.any(theta < lower) or np.any(theta > upper):
            raise ReferenceError("outside_prior", "Candidate outside the registered prior")
        if self._tdcii_reference is not None:
            return self._tdcii_reference.prepare(theta, self.schedule, whitening=self.whitening).gaussian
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
