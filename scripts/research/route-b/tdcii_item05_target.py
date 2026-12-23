"""Frozen ten-parameter density in prior logit coordinates."""
from hashlib import sha256
from pathlib import Path
import runpy

import numpy as np
from scipy.special import expit, logit

from tdcii_budget_data import R, S, archive, read, require
from tdcii_dictionary_training import training_config
from tdcii_explicit_covariance import CovarianceKernel
from tdcii_item03_physical import evaluate_scores
from tdcii_risk_physical import FrozenModels


class Target:
    def __init__(self, cfg, law):
        require(law in ("G", "P"), "Select a registered observation law")
        parent = archive(Path(cfg["observation_path"]))
        center = cfg["observation_center"]
        self.y = parent["obs"][center, 0, "GP".index(law)][None]
        self.truth = parent["theta"][center]
        self.bounds = np.asarray(cfg["prior_bounds"])
        self.lower, self.upper = self.bounds.T
        self.width = self.upper-self.lower
        self.observation_sha256 = sha256(self.y.astype("<f8").tobytes()).hexdigest()
        if "observation_sha256" in cfg:
            require(self.observation_sha256 == cfg["observation_sha256"][law],
                    "Fixed G/P observation identity mismatch")
        redo = R/"v191-step028-redo"
        design = read(Path("configs/research/route-b/tdcii-v191-step028-redo.json"))
        state = archive(redo/"physical.npz")
        seed = cfg["seed"]
        np.testing.assert_array_equal(self.bounds, design["design"]["bounds"])
        np.testing.assert_array_equal(state["scale"],parent["scale"])
        np.testing.assert_array_equal(state["source_ids"],parent["source_ids"])
        project = runpy.run_path(str(S/"audit-tdcii-p66-lc5.py"))["project_stationary"]
        kernel = CovarianceKernel(archive(R/"p66-tdcii-lc57/kernel/kernel.npz"),project,state["scale"])
        self.model = FrozenModels(design,kernel,state["basis"],state["raw_basis"],state["scale"],np.eye(10),
                                  (seed,), (archive(redo/"weights"/f"physical-B-{seed}.npz"),),
                                  archive(redo/"weights/physical-anchor.npz"),training_config(design,"physical"))
        self.calls = 0

    def theta(self, z):
        return self.lower+self.width*expit(z)

    def logits(self, theta):
        return logit((np.asarray(theta)-self.lower)/self.width)

    @staticmethod
    def log_prior_eta(z):
        return -(np.logaddexp(0.,-z)+np.logaddexp(0.,z)).sum(axis=-1)

    def valid(self, z):
        theta = self.theta(z)
        return np.isfinite(z).all(axis=-1) & (theta > self.lower).all(axis=-1) & (theta < self.upper).all(axis=-1)

    def values(self, z):
        z = np.atleast_2d(z)
        good = self.valid(z)
        out = np.full(len(z),-np.inf)
        for k in np.flatnonzero(good):
            out[k] = self.model.clean_log_likelihood(self.y,self.theta(z[k]))[0,1] + self.log_prior_eta(z[k])
        self.calls += int(good.sum())
        return out

    def value_grad(self, z):
        z = np.atleast_2d(z)
        good = self.valid(z)
        value, gradient = np.full(len(z),-np.inf), np.zeros_like(z)
        for k in np.flatnonzero(good):
            theta = self.theta(z[k])
            event = self.model.prepare(theta)
            like, score, delta, diff = evaluate_scores(self.model,self.y,theta,event)
            x = expit(z[k])
            value[k] = like[0]+delta[0,0]+self.log_prior_eta(z[k])
            gradient[k] = (score[0]+diff[0,0])*self.width*x*(1.-x)+1.-2.*x
        self.calls += int(good.sum())
        return value,gradient
