"""Complete Gaussian target and split-stream MH for the fixed Item 05 observations."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from sgwb_diffusion.data.checkpoint import atomic_npz
from tdcii_budget_data import R, S, archive, require
from tdcii_explicit_covariance import CovarianceKernel
from tdcii_item05_acc_sampler import Moves
from tdcii_item05_sampler import HISTORY
from tdcii_item05_target import Target


METHODS = ("D", "B2")
LAWS = ("G", "P")
CONFIRMATIONS = ("confirmation_1", "confirmation_2")
OPTIONS = ("short", "formal", *CONFIRMATIONS)
CONFIG = Path("configs/research/route-b/v193-step0601/protocol.json")
STREAMS = CONFIG.with_name("streams.json")
OUT = Path("results/research/route-b/v193-step0601")
CHECKPOINT_NPZ_FIELDS = frozenset((*HISTORY, "starts", "start_target", "rng_json",
                                   "accept_rng_json", "next_step", "likelihood_calls", "wall_seconds"))


class DenseTarget(Target):
    """Reuse the Item 05 chart while evaluating only the full Gaussian D."""

    def __init__(self, cfg, law):
        require(law in LAWS and cfg["observation_pair"] == 0, "Unregistered D observation")
        parent = archive(Path(cfg["observation_path"]))
        center = cfg["observation_center"]
        self.y = parent["obs"][center, cfg["observation_pair"], LAWS.index(law)][None]
        self.truth = parent["theta"][center]
        self.bounds = np.asarray(cfg["prior_bounds"])
        self.lower, self.upper = self.bounds.T
        self.width = self.upper - self.lower
        self.observation_sha256 = sha256(self.y.astype("<f8").tobytes()).hexdigest()
        require(self.observation_sha256 == cfg["observation_sha256"][law]
                and self.y.shape == (1, 60) and np.isfinite(self.y).all(),
                "D observation fingerprint or dimension mismatch")
        project = runpy.run_path(str(S / "audit-tdcii-p66-lc5.py"))["project_stationary"]
        raw_kernel = archive(R / "p66-tdcii-lc57/kernel/kernel.npz")
        self.kernel = CovarianceKernel(raw_kernel, project, parent["scale"])
        self.normal_constant = .5 * self.y.shape[-1] * np.log(2 * np.pi) + np.log(parent["scale"]).sum()
        self.calls = 0

    def loglike(self, theta):
        covariance, *_ = self.kernel.evaluate(theta)
        lower = np.linalg.cholesky(covariance)
        z = solve_triangular(lower, self.y[0], lower=True, check_finite=False)
        return -.5 * (z @ z) - np.log(np.diag(lower)).sum() - self.normal_constant

    def values(self, z):
        z = np.atleast_2d(z)
        valid = self.valid(z)
        out = np.full(len(z), -np.inf)
        for index in np.flatnonzero(valid):
            out[index] = self.loglike(self.theta(z[index])) + self.log_prior_eta(z[index])
        self.calls += int(valid.sum())
        return out

    def value_grad(self, _):
        raise NotImplementedError("The registered complete-D chain uses value-only MH")


def target_for(cfg, method, law):
    if method == "D":
        return DenseTarget(cfg, law)
    require(method == "B2", "Unknown target method")
    return Target({**cfg, "seed": cfg["B2"]["seed"]}, law)


def generators(keys):
    proposal, accept = keys["proposal"], keys["accept"]
    require(len(proposal) == len(accept) == 4
            and len(set(proposal + accept)) == 8, "Use eight distinct chain stream seeds")
    return tuple([np.random.Generator(np.random.PCG64(seed)) for seed in group]
                 for group in (proposal, accept))


def rng_state(rngs):
    return json.dumps([rng.bit_generator.state for rng in rngs], sort_keys=True)


def restore_rng(rngs, array):
    for rng, state in zip(rngs, json.loads(array.item()), strict=True):
        rng.bit_generator.state = state


def sample(target, proposal, design, keys, steps, path, restart=None):
    """Run independent proposal/accept streams and store every MH transition."""
    require(not path.exists(), "Refusing to overwrite a checkpoint")
    prop_rng, accept_rng = generators(keys)
    moves = Moves(proposal, design)
    starts = np.asarray(proposal["start_logits"], dtype=float)
    require(starts.shape == (4, 10) and target.valid(starts).all(), "Invalid dispersed starts")
    history = {}
    for key in HISTORY:
        shape = (4, steps, 10) if key in ("theta", "eta", "proposal_eta") else (4, steps)
        dtype = np.uint8 if key == "branch" else bool if key == "accepted" else float
        history[key] = np.empty(shape, dtype=dtype)
    started = perf_counter()
    if restart is None:
        first_step = 0
        position = starts.copy()
        target.calls = 0
        start_target = target.values(position)
        values = start_target.copy()
        previous_seconds = 0.
    else:
        saved = archive(restart)
        require(set(saved) == CHECKPOINT_NPZ_FIELDS, "Unknown checkpoint fields")
        first_step = int(saved["next_step"])
        require(0 < first_step < steps, "Invalid continuation boundary")
        np.testing.assert_array_equal(saved["starts"], starts)
        restore_rng(prop_rng, saved["rng_json"])
        restore_rng(accept_rng, saved["accept_rng_json"])
        for key in HISTORY:
            history[key][:, :first_step] = saved[key]
        position = saved["eta"][:, -1].copy()
        values = saved["target"][:, -1].copy()
        start_target = saved["start_target"]
        target.calls = int(saved["likelihood_calls"])
        previous_seconds = float(saved["wall_seconds"])

    for step in range(first_step, steps):
        draws = [moves.draw(point, rng) for point, rng in zip(position, prop_rng, strict=True)]
        branch, candidate, ratio = zip(*draws, strict=True)
        eta = np.asarray(candidate)
        objective = target.values(eta)
        uniforms = np.log([rng.random() for rng in accept_rng])
        accepted = uniforms < np.minimum(0., objective - values + ratio)
        position[accepted] = eta[accepted]
        values[accepted] = objective[accepted]
        fields = (target.theta(position), position, values, eta, objective, ratio, uniforms, branch, accepted)
        for key, field in zip(HISTORY, fields, strict=True):
            history[key][:, step] = field

    atomic_npz(path, **history, starts=starts, start_target=start_target,
               rng_json=np.asarray(rng_state(prop_rng)), accept_rng_json=np.asarray(rng_state(accept_rng)),
               next_step=np.asarray(steps), likelihood_calls=np.asarray(target.calls),
               wall_seconds=np.asarray(previous_seconds + perf_counter() - started))
