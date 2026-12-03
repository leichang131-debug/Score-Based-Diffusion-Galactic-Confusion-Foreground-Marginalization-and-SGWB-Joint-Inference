"""Forward VP probability-flow density for a prepared conditional score."""

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ..models.residual_score import ScoreField
from ..models.vp import VPSchedule
from .gaussian_reference import GaussianVPReference, ReferenceError


def standard_normal_logpdf(state, time):
    flat = np.ravel(state)
    return -0.5 * float(flat @ flat + flat.size * np.log(2.0 * np.pi))


@dataclass(frozen=True)
class FlowSettings:
    terminal_time: float = 1.0
    rtol: float = 1e-9
    state_atol: float = 1e-11
    integral_atol: float = 1e-11
    start_time: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.start_time < self.terminal_time <= 1.0:
            raise ValueError("Flow times must satisfy 0 <= start < terminal <= 1")
        tolerances = np.array([self.rtol, self.state_atol, self.integral_atol])
        if not np.isfinite(tolerances).all() or np.any(tolerances <= 0):
            raise ValueError("Flow tolerances must be finite and positive")


@dataclass(frozen=True)
class FlowEvaluation:
    terminal_state: np.ndarray
    terminal_logpdf: float
    divergence_integral: float
    model_logpdf: float
    integral_identity_logpdf: float | None
    nfe: int
    accepted_steps: int
    elapsed_seconds: float


@dataclass(frozen=True)
class LikelihoodEvaluation:
    log_g: float
    log_r: float
    log_b: float
    flow: FlowEvaluation
    elapsed_seconds: float
    status: str = "ok"


class FlowError(ReferenceError):
    """An invalid field or unsuccessful integration with its evaluation count."""

    def __init__(self, status, message, nfe, elapsed_seconds):
        super().__init__(status, message)
        self.nfe = nfe
        self.elapsed_seconds = elapsed_seconds


def integrate_probability_flow(
    initial,
    field: ScoreField,
    schedule: VPSchedule,
    terminal_logpdf: Callable[[np.ndarray, float], float],
    settings: FlowSettings,
    *,
    check_integral_identity: bool = False,
) -> FlowEvaluation:
    """Return the density at the supplied start-time state in model coordinates.

    A positive start evaluates that time's marginal density. To transport a
    density back to time zero requires the preceding flow and its Jacobian.
    The caller supplies an explicit normalized terminal density. The optional
    second integral tracks a standard-Gaussian log density along the path
    and includes the terminal density's exact offset from that Gaussian.
    """
    start = perf_counter()
    x0 = np.asarray(initial, dtype=np.float64)
    if not x0.size or not np.isfinite(x0).all():
        raise FlowError("numerical_failure", "Expected a finite nonempty flow state", 0,
                        perf_counter() - start)
    shape, dimension = x0.shape, x0.size
    count = 0

    def rhs(time, augmented):
        nonlocal count
        count += 1
        # Older SciPy versions can probe beyond the VP domain when estimating
        # their first step on a weak field. Accepted integration times are bounded.
        time = min(time, 1.0)
        x = augmented[:dimension]
        result = field(x.reshape(shape), time)
        score = np.asarray(result.score, dtype=np.float64)
        trace = np.asarray(result.divergence, dtype=np.float64)
        if score.shape != shape or trace.ndim != 0:
            raise ReferenceError("invalid_field", "Flow needs a state-shaped score and scalar divergence")
        half_negative_beta = -0.5 * schedule.coefficients(time).beta
        with np.errstate(over="ignore", invalid="ignore"):
            velocity = half_negative_beta * (x + score.ravel())
            divergence = half_negative_beta * (dimension + float(trace))
            integrands = [divergence]
            if check_integral_identity:
                integrands.append(divergence - x @ velocity)
        if not np.isfinite(velocity).all() or not np.isfinite(integrands).all():
            raise ReferenceError("numerical_failure", "Nonfinite probability-flow velocity or integrand")
        return np.concatenate((velocity, integrands))

    accumulators = 2 if check_integral_identity else 1
    atol = np.concatenate((np.full(dimension, settings.state_atol),
                           np.full(accumulators, settings.integral_atol)))
    try:
        result = solve_ivp(rhs, (settings.start_time, settings.terminal_time),
                           np.concatenate((x0.ravel(), np.zeros(accumulators))),
                           method="DOP853", rtol=settings.rtol, atol=atol)
        if not result.success or result.t[-1] != settings.terminal_time:
            raise ReferenceError("solver_failure", result.message)
        state = result.y[:dimension, -1].reshape(shape)
        terminal = float(terminal_logpdf(state, settings.terminal_time))
        integral = float(result.y[dimension, -1])
        model = terminal + integral
        identity = None
        if check_integral_identity:
            offset = terminal - standard_normal_logpdf(state, settings.terminal_time)
            identity = (standard_normal_logpdf(x0, settings.start_time)
                        + float(result.y[dimension + 1, -1]) + offset)
        if not np.isfinite([terminal, integral, model]).all() or (
            identity is not None and not np.isfinite(identity)
        ):
            raise ReferenceError("numerical_failure", "Nonfinite normalized flow density")
    except ReferenceError as error:
        raise FlowError(error.status, str(error), count, perf_counter() - start) from error
    return FlowEvaluation(state, terminal, integral, model, identity, count, len(result.t) - 1,
                          perf_counter() - start)


def evaluate_corrected_likelihood(
    initial,
    reference: GaussianVPReference,
    field: ScoreField,
    schedule: VPSchedule,
    terminal_logpdf: Callable[[np.ndarray, float], float],
    settings: FlowSettings,
    *,
    log_abs_det: float = 0.0,
    check_integral_identity: bool = False,
) -> LikelihoodEvaluation:
    """Evaluate the corrected likelihood in stored coordinates at a fixed candidate."""
    start = perf_counter()
    if settings.start_time != 0.0:
        raise ValueError("Stored-observation likelihood must start at t=0")
    if not np.isfinite(log_abs_det):
        raise ValueError("Expected a finite log absolute determinant")
    log_g_model = reference.evaluate(initial, 0.0).logpdf
    flow = integrate_probability_flow(initial, field, schedule, terminal_logpdf, settings,
                                     check_integral_identity=check_integral_identity)
    # The same fixed Jacobian cancels in the ratio.
    log_g = log_g_model + log_abs_det
    log_b = flow.model_logpdf + log_abs_det
    log_r = flow.model_logpdf - log_g_model
    if not np.isfinite([log_g, log_r, log_b]).all():
        raise FlowError("numerical_failure", "Nonfinite stored-coordinate likelihood",
                        flow.nfe, perf_counter() - start)
    return LikelihoodEvaluation(log_g, log_r, log_b, flow, perf_counter() - start)
