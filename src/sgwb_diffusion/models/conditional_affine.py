"""Sparse condition-dependent affine residual for the registered TDC II layout."""

from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from .conditional_residual import ConditionalResidual
from .residual_score import ScoreEvaluation
from .vp import VPSchedule


def _require_float64():
    if not jax.config.x64_enabled:
        raise ValueError("B-affine requires JAX_ENABLE_X64=1")


@dataclass(frozen=True)
class ConditionalAffineResidual:
    """Return -M(q,t)x + b(q,t) and -trace(M) without forming M."""

    shape: tuple[int, int, int]
    hidden: int = 32

    def __post_init__(self):
        if (len(self.shape) != 3 or self.shape[-1] != 6
                or any(not isinstance(n, Integral) or n < 1 for n in self.shape)
                or not isinstance(self.hidden, Integral) or self.hidden < 1):
            raise ValueError("Expected a positive [day, frequency, 6] layout and hidden width")

    @property
    def dimension(self):
        return int(np.prod(self.shape))

    @cached_property
    def edges(self):
        """Unique C-order pairs along day, frequency and conjugated XYZ features."""
        index = np.arange(self.dimension, dtype=np.int32).reshape(self.shape)
        edges = np.concatenate((
            np.column_stack((index[:-1].ravel(), index[1:].ravel())),
            np.column_stack((index[:, :-1].ravel(), index[:, 1:].ravel())),
            np.column_stack((index[..., :3].ravel(), index[..., 3:].ravel())),
        ))
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges = edges[order]
        edges.flags.writeable = False
        return edges

    @property
    def coefficient_count(self):
        return 2 * self.dimension + len(self.edges)

    @property
    def size(self):
        return 13 * self.hidden + (self.hidden + 1) * self.coefficient_count

    def initialize(self, key):
        _require_float64()
        # An exact zero correction at step zero, with a nonconstant hidden embedding.
        hidden = 0.025 * jax.random.normal(key, (13 * self.hidden,), dtype=jnp.float64)
        return jnp.concatenate((hidden, jnp.zeros((self.hidden + 1) * self.coefficient_count,
                                                  dtype=hidden.dtype)))

    def coefficients(self, weights, time, theta_net):
        _require_float64()
        cut = 13 * self.hidden
        inputs = jnp.concatenate((theta_net, jnp.array([time, jnp.sin(jnp.pi * time), 1.])))
        hidden = jnp.tanh(inputs @ weights[:cut].reshape(13, self.hidden))
        head = weights[cut:].reshape(self.hidden + 1, self.coefficient_count)
        values = hidden @ head[:-1] + head[-1]
        return jnp.split(values, (self.dimension, 2 * self.dimension))

    def evaluate(self, weights, x, time, theta_net):
        """JAX state-shaped score and scalar divergence for DSM and probability flow."""
        if x.shape != self.shape:
            raise ValueError("Affine state shape does not match the registered grid")
        diagonal, bias, coupling = self.coefficients(weights, time, theta_net)
        i, j = self.edges.T
        flat = x.ravel()
        score = (bias - diagonal * flat).at[i].add(-coupling * flat[j])
        score = score.at[j].add(-coupling * flat[i])
        return score.reshape(self.shape), -diagonal.sum()

    def bind(self, weights, theta_net, *, evaluator=None):
        _require_float64()
        weights = np.asarray(weights, dtype=np.float64)
        theta = np.asarray(theta_net, dtype=np.float64)
        if (weights.shape != (self.size,) or theta.shape != (10,)
                or not np.isfinite(weights).all() or not np.isfinite(theta).all()):
            raise ValueError("Invalid affine weights or ten-parameter conditioning")
        weights, theta = jnp.asarray(weights), jnp.asarray(theta)
        evaluate = self.evaluate if evaluator is None else evaluator

        def field(x, time):
            score, trace = evaluate(weights, x, time, theta)
            return ScoreEvaluation(np.asarray(score), float(trace))

        return field

@dataclass(frozen=True)
class VPConditionalAffineResidual(ConditionalAffineResidual):
    """Affine residual with the VP decay rates of mean and covariance changes."""

    beta_start: float = 0.1
    beta_end: float = 100.0

    def __post_init__(self):
        super().__post_init__()
        VPSchedule(self.beta_start, self.beta_end)

    def coefficients(self, weights, time, theta_net):
        diagonal, bias, edge = super().coefficients(weights, time, theta_net)
        integrated = time * (self.beta_start + 0.5 * (self.beta_end - self.beta_start) * time)
        alpha = jnp.exp(-0.5 * integrated)
        return diagonal * alpha**2, bias * alpha, edge * alpha**2

@dataclass(frozen=True)
class VPNonlinearAffineResidual(VPConditionalAffineResidual):
    """VP affine field plus a VP-damped B-small nonlinear potential gradient."""

    rank: int = 8

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.rank, Integral) or not 1 <= self.rank <= self.dimension:
            raise ValueError("Invalid nonlinear global rank")

    @cached_property
    def nonlinear(self):
        return ConditionalResidual(self.shape, self.hidden, self.rank)

    @property
    def affine_size(self):
        return super().size

    @property
    def size(self):
        return self.affine_size + self.nonlinear.size

    def initialize(self, key):
        affine = super().initialize(key)
        nonlinear = self.nonlinear.initialize(jax.random.fold_in(key, 1))
        # Preserve the shared affine initialization and the zero initial field.
        nonlinear = nonlinear.at[13 * self.hidden:].set(0.0)
        return jnp.concatenate((affine, nonlinear))

    def coefficients(self, weights, time, theta_net):
        return super().coefficients(weights[:self.affine_size], time, theta_net)

    def evaluate(self, weights, x, time, theta_net):
        affine_score, affine_trace = super().evaluate(weights, x, time, theta_net)
        nonlinear_score, nonlinear_trace = self.nonlinear.evaluate(weights[self.affine_size:], x, time, theta_net)
        integrated = time * (self.beta_start + 0.5 * (self.beta_end - self.beta_start) * time)
        scale = jnp.exp(-integrated)
        return affine_score + scale * nonlinear_score, affine_trace + scale * nonlinear_trace


@dataclass(frozen=True)
class LinearizedResidual(ConditionalResidual):
    """Tangent at the origin with the same parameters and bases as the hybrid."""

    def evaluate(self, weights, x, time, theta_net):
        def field(state):
            return super(LinearizedResidual, self).evaluate(weights, state, time, theta_net)
        (offset, trace), (linear, _) = jax.jvp(field, (jnp.zeros_like(x),), (x,))
        return offset + linear, trace


@dataclass(frozen=True)
class VPLinearControl(VPNonlinearAffineResidual):
    @cached_property
    def nonlinear(self):
        return LinearizedResidual(self.shape, self.hidden, self.rank)
