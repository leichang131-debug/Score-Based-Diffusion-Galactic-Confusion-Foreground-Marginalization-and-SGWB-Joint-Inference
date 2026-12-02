"""Small CPU-compatible DSM update and checkpoint contract for Route B."""

from dataclasses import dataclass
import json

import jax
import jax.numpy as jnp
import numpy as np

from ..data.checkpoint import atomic_npz
from .conditional_residual import ConditionalResidual


@dataclass(frozen=True)
class TrainingState:
    step: int
    weights: np.ndarray
    ema: np.ndarray
    first_moment: np.ndarray
    second_moment: np.ndarray
    key: np.ndarray

    @classmethod
    def initialize(cls, model, seed):
        key, model_key = jax.random.split(jax.random.PRNGKey(seed))
        weights = model.initialize(model_key)
        zero = jnp.zeros_like(weights)
        return cls(0, weights, weights, zero, zero, key)

    def save(self, path, identity):
        atomic_npz(path, identity=json.dumps(identity, sort_keys=True), **vars(self))

    @classmethod
    def load(cls, path, identity):
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["identity"])) != identity:
                raise ValueError("Training checkpoint identity mismatch")
            return cls(int(data["step"]), *(data[name] for name in
                       ("weights", "ema", "first_moment", "second_moment", "key")))


def prepare_dsm_example(initial, noise, time, theta_net, reference, schedule):
    """Build one unbatched DSM example using the same reference as inference."""
    initial, noise = np.asarray(initial), np.asarray(noise)
    theta = np.asarray(theta_net, dtype=np.float64)
    if theta.shape != (10,) or not np.isfinite(theta).all() or not 0.0 < time <= 1.0:
        raise ValueError("DSM needs a finite ten-parameter condition and time in (0, 1]")
    xt = schedule.perturb(initial, noise, time)
    return (xt, float(time), theta, reference.evaluate(xt, time).score,
            np.sqrt(schedule.coefficients(time).noise_variance), noise)


def prepare_target_dsm_example(target, theta, noise, time):
    """Build a DSM example with the target's observation, reference and conditioning."""
    reference = target.prepare_reference(theta)
    return prepare_dsm_example(target.initial_state, noise, time,
                               target.parameters.code_to_network(theta), reference, target.schedule)


def make_dsm_update(model, *, learning_rate=1e-3, ema_decay=0.99, weight_decay=1e-4):
    """Return one AdamW/EMA update on externally prepared VP training inputs."""
    def loss(weights, states, times, conditions, gaussian_scores, sigma, noise):
        residual, _ = jax.vmap(model.evaluate, in_axes=(None, 0, 0, 0))(
            weights, states, times, conditions
        )
        error = sigma.reshape((-1, 1, 1, 1)) * (gaussian_scores + residual) + noise
        return jnp.mean(error**2)

    @jax.jit
    def update(step, weights, ema, first, second, batch):
        value, grad = jax.value_and_grad(loss)(weights, *batch)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        corrected = (first / (1 - 0.9**step)) / (jnp.sqrt(second / (1 - 0.999**step)) + 1e-8)
        weights -= learning_rate * (corrected + weight_decay * weights)
        return value, weights, ema_decay * ema + (1 - ema_decay) * weights, first, second

    return update


def export_inference(path, model, state, identity):
    atomic_npz(path, schema_version=1, shape=model.shape, hidden=model.hidden, rank=model.rank,
               weights=state.ema, weight_version="ema", step=state.step,
               identity=json.dumps(identity, sort_keys=True))


def load_inference(path, identity):
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != 1 or json.loads(str(data["identity"])) != identity:
            raise ValueError("Inference model identity mismatch")
        model = ConditionalResidual(tuple(map(int, data["shape"])), int(data["hidden"]), int(data["rank"]))
        weights = data["weights"]
    return model, weights
