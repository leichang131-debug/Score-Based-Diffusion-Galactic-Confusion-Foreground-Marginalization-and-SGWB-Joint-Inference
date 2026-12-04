"""Small CPU-compatible DSM update and checkpoint contract for Route B."""

from dataclasses import dataclass, field
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from ..data.checkpoint import atomic_npz
from .conditional_affine import (
    ConditionalAffineResidual, VPConditionalAffineResidual, VPLinearControl, VPNonlinearAffineResidual,
)
from .conditional_residual import ConditionalResidual


@dataclass(frozen=True)
class TrainingState:
    step: int
    weights: np.ndarray
    ema: np.ndarray
    first_moment: np.ndarray
    second_moment: np.ndarray
    key: np.ndarray
    requires_affine_checkpoint: bool = field(default=False, kw_only=True)

    @classmethod
    def initialize(cls, model, seed):
        key, model_key = jax.random.split(jax.random.PRNGKey(seed))
        weights = model.initialize(model_key)
        zero = jnp.zeros_like(weights)
        return cls(0, weights, weights, zero, zero, key,
                   requires_affine_checkpoint=isinstance(model, ConditionalAffineResidual))

    def save(self, path, identity, *, model=None, data_rng=None):
        identity_json = json.dumps(identity, sort_keys=True)
        entries = {name: getattr(self, name) for name in
                   ("step", "weights", "ema", "first_moment", "second_moment", "key")}
        if not self.requires_affine_checkpoint and model is None and data_rng is None:
            atomic_npz(path, identity=identity_json, **entries)
            return
        _require_affine_rng(model, data_rng)
        metadata = _affine_metadata(model, identity)
        _validate_affine_state(self, model)
        atomic_npz(path, schema_version=2, model_metadata=json.dumps(metadata, sort_keys=True),
                   data_rng=json.dumps(data_rng.bit_generator.state, sort_keys=True),
                   identity=identity_json, **entries)

    @classmethod
    def load(cls, path, identity, *, model=None, data_rng=None):
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["identity"])) != identity:
                raise ValueError("Training checkpoint identity mismatch")
            step = data["step"]
            state = cls(int(step), *(data[name] for name in
                        ("weights", "ema", "first_moment", "second_moment", "key")),
                        requires_affine_checkpoint="schema_version" in data)
            if "schema_version" not in data and model is None and data_rng is None:
                return state
            _require_affine_rng(model, data_rng)
            if ("schema_version" not in data or int(data["schema_version"]) != 2
                    or json.loads(str(data["model_metadata"])) != _affine_metadata(model, identity)):
                raise ValueError("Training checkpoint model metadata mismatch")
            _validate_step(step)
            _validate_affine_state(state, model)
            # Validate in a separate bit generator before changing the caller's stream.
            recovered = np.random.PCG64()
            recovered.state = json.loads(str(data["data_rng"]))
            data_rng.bit_generator.state = recovered.state
            return state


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


def make_dsm_update(model, *, learning_rate=1e-3, ema_decay=0.99, weight_decay=1e-4,
                    objective="dsm"):
    """Return one AdamW/EMA update on externally prepared VP training inputs."""
    if objective not in ("dsm", "residual_score_matching"):
        raise ValueError("Unknown residual score objective")

    def loss(weights, states, times, conditions, gaussian_scores, sigma, noise):
        residual, trace = jax.vmap(model.evaluate, in_axes=(None, 0, 0, 0))(
            weights, states, times, conditions
        )
        if objective == "residual_score_matching":
            # Hyvarinen objective after removing terms independent of the
            # residual. Its optimum is the same data score as positive-time DSM.
            return (jnp.mean(0.5 * residual**2 + gaussian_scores * residual)
                    + jnp.mean(trace) / np.prod(states.shape[1:]))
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


def _require_affine_rng(model, data_rng):
    if (not isinstance(model, ConditionalAffineResidual)
            or not isinstance(data_rng, np.random.Generator)
            or type(data_rng.bit_generator) is not np.random.PCG64):
        raise ValueError("Affine training checkpoints require the matching model and PCG64 stream")


def _affine_metadata(model, identity):
    for key in ("config_sha256", "whitening_sha256"):
        digest = identity.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Affine checkpoints require a lowercase {key}")
    metadata = {"variant": "B-affine", "shape": list(model.shape), "hidden": model.hidden,
            "layout": "C-order day, frequency, feature",
            "edge_sha256": hashlib.sha256(model.edges.astype("<i4").tobytes()).hexdigest(),
            "conditioning": "ten normalized coordinates in config order, t, sin(pi*t), 1",
            "config_sha256": identity["config_sha256"], "whitening_sha256": identity["whitening_sha256"]}
    if isinstance(model, VPConditionalAffineResidual):
        metadata.update(variant="B-affine-VP", beta_start=model.beta_start, beta_end=model.beta_end)
    if isinstance(model, VPNonlinearAffineResidual):
        metadata.update(variant="B-affine-VP+nonlinear", rank=model.rank)
    if isinstance(model, VPLinearControl):
        metadata.update(variant="B-affine-VP+same-basis-linear")
    return metadata


def _validate_step(step):
    value = np.asarray(step)
    if value.ndim or value.dtype.kind not in "iu" or value < 0:
        raise ValueError("Invalid affine checkpoint step")


def _validate_affine_weights(weights, model):
    value = np.asarray(weights)
    if value.shape != (model.size,) or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError("Invalid float64 affine checkpoint weights")


def _validate_affine_state(state, model):
    _validate_step(state.step)
    for value in (state.weights, state.ema, state.first_moment, state.second_moment):
        _validate_affine_weights(value, model)
    key = np.asarray(state.key)
    if key.shape != (2,) or key.dtype != np.uint32 or np.any(np.asarray(state.second_moment) < 0):
        raise ValueError("Invalid affine optimizer moments or JAX key")


def export_inference(path, model, state, identity):
    identity_json = json.dumps(identity, sort_keys=True)
    if isinstance(model, ConditionalAffineResidual):
        _validate_step(state.step)
        _validate_affine_weights(state.ema, model)
        atomic_npz(path, schema_version=2, model_metadata=json.dumps(_affine_metadata(model, identity), sort_keys=True),
                   weights=state.ema, weight_version="ema", step=state.step, identity=identity_json)
    else:
        atomic_npz(path, schema_version=1, shape=model.shape, hidden=model.hidden, rank=model.rank,
                   weights=state.ema, weight_version="ema", step=state.step, identity=identity_json)


def load_inference(path, identity, *, whitening=None):
    """Read a frozen model, optionally verifying the actual whitening used for inference."""
    with np.load(path, allow_pickle=False) as data:
        schema = int(data["schema_version"])
        if schema not in (1, 2) or json.loads(str(data["identity"])) != identity:
            raise ValueError("Inference model identity mismatch")
        weights = data["weights"]
        if schema == 1:
            model = ConditionalResidual(tuple(map(int, data["shape"])), int(data["hidden"]), int(data["rank"]))
        else:
            metadata = json.loads(str(data["model_metadata"]))
            size = (tuple(metadata["shape"]), metadata["hidden"])
            if metadata["variant"] == "B-affine-VP+nonlinear":
                model = VPNonlinearAffineResidual(*size, metadata["beta_start"], metadata["beta_end"], metadata["rank"])
            elif metadata["variant"] == "B-affine-VP+same-basis-linear":
                model = VPLinearControl(*size, metadata["beta_start"], metadata["beta_end"], metadata["rank"])
            elif metadata["variant"] == "B-affine-VP":
                model = VPConditionalAffineResidual(*size, metadata["beta_start"], metadata["beta_end"])
            else:
                model = ConditionalAffineResidual(*size)
            if metadata != _affine_metadata(model, identity) or str(data["weight_version"]) != "ema":
                raise ValueError("Inference affine model metadata mismatch")
            _validate_step(data["step"])
            _validate_affine_weights(weights, model)
            if whitening is not None and (whitening.shape != model.shape
                                          or whitening.fingerprint != metadata["whitening_sha256"]):
                raise ValueError("Inference whitening does not match the affine export")
    return model, weights
