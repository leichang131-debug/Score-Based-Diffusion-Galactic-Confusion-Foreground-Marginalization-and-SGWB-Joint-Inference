"""Frozen physical P6.5 numerical posterior in unconstrained coordinates."""

from types import MappingProxyType

import numpy as np
from scipy.special import expit

from .gaussian_reference import ReferenceError
from .p6_batched_flow import FlowBatch


class Posterior:
    def __init__(self, target, contract, screen):
        self.target = target
        self._rk4 = MappingProxyType(contract["rk4"].copy())
        self._screen = MappingProxyType(screen.copy())
        self._base_floor = contract["base_floor"]
        self.lower, self.upper = target.ref.prior_bounds.T
        self.width = self.upper-self.lower
        self.correction = FlowBatch(target, screen["steps"], screen["mesh_stretch"]).compile()
        self.reference = FlowBatch(target, contract["rk4"]["steps"],
                                   contract["rk4"]["mesh_stretch"]).compile()
        self.calls = dict.fromkeys(("full","screen","strict","rhs","prior_boundary",
                                   "nonfinite_mesh","fallback_failure","screen_fallback"),0)

    @property
    def base_floor(self):
        return self._base_floor

    def transform(self, z):
        return self.lower+self.width*expit(z)

    def log_jac(self, z):
        return np.log(self.width).sum() - (np.logaddexp(0,z)+np.logaddexp(0,-z)).sum(axis=-1)

    def smooth(self, z, flow):
        return np.asarray(flow(self.transform(z)))+self.log_jac(z)

    def evaluate(self, z, *, screen=False):
        if not len(z):
            return np.empty(0)
        theta = self.transform(z)
        valid = np.all((theta > self.lower) & (theta < self.upper), axis=1)
        values = np.full(len(z), -np.inf)
        self.calls["prior_boundary"] += int((~valid).sum())
        if not valid.any():
            return values
        active = theta[valid]
        base = np.array([self.target.proxy(t) for t in active])
        flow = self.correction if screen else self.reference
        if screen:
            out = np.asarray(flow(active)).copy()
            use_mesh = np.isfinite(out) & (base >= self.base_floor)
            self.calls["nonfinite_mesh"] += int((~np.isfinite(out)).sum())
            self.calls["screen_fallback"] += int((~use_mesh).sum())
            out = np.where(use_mesh, out, base)
            self.calls["screen"] += len(active)
            self.calls["rhs"] += 4*self._screen["steps"]*len(active)
        else:
            out = np.asarray(flow(active)).copy()
            self.calls["full"] += len(active)
            self.calls["rhs"] += 4*self._rk4["steps"]*len(active)
            self.calls["nonfinite_mesh"] += int((~np.isfinite(out)).sum())
            for i in np.flatnonzero((base < self.base_floor) | ~np.isfinite(out)):
                self.calls["strict"] += 1
                try:
                    value = self.target.evaluate(active[i], self.target.tight)
                    out[i] = value.log_b-self.target.normalization
                    self.calls["rhs"] += value.nfe
                    if not np.isfinite(out[i]):
                        raise ReferenceError("numerical_failure", "Nonfinite adaptive result")
                except (ReferenceError, np.linalg.LinAlgError, FloatingPointError):
                    self.calls["fallback_failure"] += 1
                    raise
        if not np.isfinite(out).all():
            raise ReferenceError("numerical_failure", "Nonfinite in-support density")
        values[valid] = out+self.log_jac(z[valid])
        return values
