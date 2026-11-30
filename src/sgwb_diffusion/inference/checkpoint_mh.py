"""A complete-likelihood MH baseline with recoverable transition state."""

from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from ..data.checkpoint import atomic_npz


@dataclass
class ChainState:
    theta: np.ndarray
    log_posterior: float
    rng: np.random.Generator
    steps: int = 0
    target_calls: int = 1
    likelihood_calls: int = 1
    accepted: int = 0
    wall_seconds: float = 0.0

    @classmethod
    def initialize(cls, theta, target, seed):
        theta = np.asarray(theta, dtype=np.float64)
        start = perf_counter()
        value = float(target(theta))
        if not np.isfinite(value):
            raise ValueError("Initial chain state must have a finite posterior")
        return cls(theta, value, np.random.default_rng(seed), wall_seconds=perf_counter() - start)

    def advance(self, target, scale):
        """Use a symmetric random walk. Preserve duplicate states on rejection."""
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != self.theta.shape or np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Expected positive finite proposal scales")
        start = perf_counter()
        # Restore the random state on a numerical failure so this transition
        # can be inspected and explicitly retried after fixing the cause.
        before = self.rng.bit_generator.state
        proposal = self.theta + scale * self.rng.normal(size=self.theta.shape)
        try:
            candidate = float(target(proposal))
            if np.isnan(candidate) or np.isposinf(candidate):
                raise ValueError("Invalid target evaluation")
        except Exception:
            self.rng.bit_generator.state = before
            raise
        accepted = np.log(self.rng.random()) < min(0.0, candidate - self.log_posterior)
        self.steps += 1
        self.target_calls += 1
        self.likelihood_calls += int(np.isfinite(candidate))
        self.wall_seconds += perf_counter() - start
        if accepted:
            self.theta, self.log_posterior = proposal, candidate
            self.accepted += 1
        return self.theta.copy(), bool(accepted)

    def save(self, path, identity):
        atomic_npz(path, identity=json.dumps(identity, sort_keys=True), theta=self.theta,
                   log_posterior=self.log_posterior, rng=json.dumps(self.rng.bit_generator.state),
                   steps=self.steps, target_calls=self.target_calls, likelihood_calls=self.likelihood_calls,
                   accepted=self.accepted, wall_seconds=self.wall_seconds)

    @classmethod
    def load(cls, path, identity):
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["identity"])) != identity:
                raise ValueError("Sampler checkpoint identity mismatch")
            rng = np.random.default_rng()
            rng.bit_generator.state = json.loads(str(data["rng"]))
            return cls(data["theta"], float(data["log_posterior"]), rng, int(data["steps"]),
                       int(data["target_calls"]), int(data["likelihood_calls"]), int(data["accepted"]), float(data["wall_seconds"]))
