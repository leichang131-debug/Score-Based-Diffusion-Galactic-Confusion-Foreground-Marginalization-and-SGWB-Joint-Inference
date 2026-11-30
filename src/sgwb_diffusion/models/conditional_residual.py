"""Differentiable condition-dependent residual and its exact trace."""

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from .residual_score import ScoreEvaluation


@dataclass(frozen=True)
class ConditionalResidual:
    """Condition coefficients on ten network coordinates and VP time.

    Local pair projections act on days, bins and XYZ components. Global modes
    have rank-by-state storage. All coefficients are independent of the state.
    """

    shape: tuple[int, int, int]
    hidden: int = 32
    rank: int = 8

    def __post_init__(self):
        if len(self.shape) != 3 or self.shape[-1] != 6 or min(self.shape) < 1:
            raise ValueError("Expected [day, frequency, 6] model coordinates")
        if not 1 <= self.rank <= np.prod(self.shape) or self.hidden < 1:
            raise ValueError("Invalid hidden width or global rank")

    @property
    def size(self):
        return 13 * self.hidden + (self.hidden + 1) * (4 + 2 * self.rank)

    @cached_property
    def modes(self):
        size = int(np.prod(self.shape))
        k = np.arange(self.rank)[:, None]
        modes = np.cos(np.pi * k * (np.arange(size) + 0.5) / size)
        return modes / np.linalg.norm(modes, axis=1, keepdims=True)

    def initialize(self, key):
        return 0.025 * jax.random.normal(key, (self.size,), dtype=jnp.float64)

    def evaluate(self, weights, x, time, theta_net):
        """JAX score and trace. Supports jit, grad and vmap."""
        cut = 13 * self.hidden
        width = 4 + 2 * self.rank
        inputs = jnp.concatenate((theta_net, jnp.array([time, jnp.sin(jnp.pi * time), 1.])))
        hidden = jnp.tanh(inputs @ weights[:cut].reshape(13, self.hidden))
        coefficients = jnp.concatenate((hidden, jnp.ones(1))) @ weights[cut:].reshape(self.hidden + 1, width)
        activation = jnp.tanh(x)
        score = coefficients[0] * activation
        divergence = coefficients[0] * jnp.sum(1 - activation**2)
        for axis in range(3):
            if self.shape[axis] == 1:
                continue
            left = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
            right = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
            z = jnp.tanh((x[right] - x[left]) / jnp.sqrt(2.))
            value = coefficients[axis + 1] * z / jnp.sqrt(2.)
            score = score.at[left].add(-value).at[right].add(value)
            divergence += coefficients[axis + 1] * jnp.sum(1 - z**2)
        scales, offsets = jnp.split(coefficients[4:], 2)
        z = jnp.tanh(self.modes @ x.ravel() + offsets)
        score += (self.modes.T @ (scales * z)).reshape(self.shape)
        divergence += jnp.sum(scales * (1 - z**2))
        return score, divergence

    def bind(self, weights, theta_net, *, evaluator=None):
        weights = np.asarray(weights, dtype=np.float64)
        theta = np.asarray(theta_net, dtype=np.float64)
        if weights.shape != (self.size,) or theta.shape != (10,) or not (
            np.isfinite(theta).all() and np.isfinite(weights).all()
        ):
            raise ValueError("Invalid frozen weights or ten-parameter conditioning")
        weights, theta = jnp.asarray(weights), jnp.asarray(theta)
        evaluate = self.evaluate if evaluator is None else evaluator

        def field(x, time):
            score, trace = evaluate(weights, x, time, theta)
            return ScoreEvaluation(np.asarray(score), float(trace))

        return field
