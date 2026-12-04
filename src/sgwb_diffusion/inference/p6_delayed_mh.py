"""Recoverable symmetric-proposal MH and two-stage delayed acceptance."""

from copy import deepcopy
from dataclasses import dataclass, field
import json
from time import perf_counter

import numpy as np

from ..data.checkpoint import atomic_npz


@dataclass(frozen=True)
class Density:
    log_value: float
    nfe: int = 0


def _density(fn, theta):
    x = fn(theta)
    if not isinstance(x, Density):
        x = Density(float(x))
    if np.isnan(x.log_value) or np.isposinf(x.log_value) or x.nfe < 0:
        raise ValueError("Invalid target evaluation")
    return x


def _counters():
    return dict(attempted_transitions=0, prior_rejections=0, proxy_calls=0,
                stage_one_passes=0, full_target_calls=0, stage_two_passes=0,
                numerical_failures=0, ode_nfe=0, wall_seconds=0.)


@dataclass
class DelayedMH:
    theta: np.ndarray
    value: float
    proxy_value: float | None
    scale: np.ndarray
    rng: np.random.Generator
    counts: dict = field(default_factory=_counters)

    @classmethod
    def initialize(cls, theta, scale, seed, target, proxy=None, *, inside=None):
        theta, scale = np.array(theta,dtype=float), np.array(scale,dtype=float)
        if (theta.ndim!=1 or theta.shape!=scale.shape or not np.isfinite(theta).all()
                or not np.isfinite(scale).all() or np.any(scale<=0)):
            raise ValueError("Expected a finite initial and positive symmetric proposal scale")
        if inside is not None and not inside(theta):
            raise ValueError("Initial point is outside the prior")
        now = perf_counter()
        current = _density(target,theta)
        v = _density(proxy,theta).log_value if proxy is not None else None
        if not np.isfinite(current.log_value) or (v is not None and not np.isfinite(v)):
            raise ValueError("Initial target and proxy must be finite")
        counts = _counters()
        counts.update(proxy_calls=int(proxy is not None),full_target_calls=1,ode_nfe=current.nfe,
                      wall_seconds=perf_counter()-now)
        return cls(theta,current.log_value,v,scale,np.random.default_rng(seed),counts)

    def advance(self, target, proxy=None, *, inside=None):
        """Advance once, returning the retained state and its transition outcome."""
        if (proxy is None) != (self.proxy_value is None):
            raise ValueError("Sampler proxy identity changed")
        now = perf_counter()
        prior_rng = deepcopy(self.rng.bit_generator.state)
        self.counts["attempted_transitions"] += 1
        candidate = self.theta+self.scale*self.rng.standard_normal(self.theta.shape)
        try:
            if inside is not None and not inside(candidate):
                self.counts["prior_rejections"] += 1
                return self.theta.copy(), "prior"
            correction = 0.
            proposed_proxy = None
            if proxy is not None:
                self.counts["proxy_calls"] += 1
                proposed_proxy = _density(proxy,candidate).log_value
                if not np.isfinite(proposed_proxy):
                    raise ValueError("Proxy must be finite throughout registered target support")
                correction = proposed_proxy-self.proxy_value
                if np.log(self.rng.random()) >= min(0.,correction):
                    return self.theta.copy(), "stage_one"
            self.counts["stage_one_passes"] += 1
            self.counts["full_target_calls"] += 1
            proposed = _density(target,candidate)
            self.counts["ode_nfe"] += proposed.nfe
            delta = proposed.log_value-self.value-correction
            if np.log(self.rng.random()) >= min(0.,delta):
                return self.theta.copy(), "stage_two"
            self.theta, self.value, self.proxy_value = candidate, proposed.log_value, proposed_proxy
            self.counts["stage_two_passes"] += 1
            return self.theta.copy(), "accepted"
        except Exception as error:
            self.rng.bit_generator.state = prior_rng
            self.counts["attempted_transitions"] -= 1
            self.counts["numerical_failures"] += 1
            self.counts["ode_nfe"] += int(getattr(error,"nfe",0))
            raise
        finally:
            self.counts["wall_seconds"] += perf_counter()-now

    def save(self,path,identity,draws,outcomes):
        """Write states and chain progress atomically to avoid duplicate output rows."""
        if len(draws)!=self.counts["attempted_transitions"] or len(draws)!=len(outcomes):
            raise ValueError("Checkpoint history does not match sampler state")
        atomic_npz(path,identity=json.dumps(identity,sort_keys=True),theta=self.theta,
                   value=self.value,proxy_value=np.nan if self.proxy_value is None else self.proxy_value,
                   scale=self.scale,rng=json.dumps(self.rng.bit_generator.state),
                   counts=json.dumps(self.counts),draws=draws,outcomes=outcomes)

    @classmethod
    def load(cls,path,identity,scale):
        with np.load(path,allow_pickle=False) as data:
            if (json.loads(data["identity"].item())!=identity or not np.array_equal(data["scale"],scale)):
                raise ValueError("Checkpoint identity or proposal changed")
            rng=np.random.default_rng()
            rng.bit_generator.state=json.loads(data["rng"].item())
            proxy=float(data["proxy_value"])
            counts=json.loads(data["counts"].item())
            state=cls(data["theta"],float(data["value"]),None if np.isnan(proxy) else proxy,
                      data["scale"],rng,counts)
            draws,outcomes=data["draws"],data["outcomes"]
        if (len(draws)!=counts["attempted_transitions"] or len(draws)!=len(outcomes)
                or (len(draws) and not np.array_equal(draws[-1],state.theta))):
            raise ValueError("Checkpoint history is inconsistent")
        return state,draws,outcomes
