"""Fixed-target Item 05 sampler with a stratified physical ACC proposal."""

import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logit

from sgwb_diffusion.data.checkpoint import atomic_npz
from tdcii_budget_data import archive, require
from tdcii_item05_sampler import HISTORY, ConditionalProposal, Frequency, Joint


class Acceleration:
    """Independence proposal in physical ACC, evaluated in the prior chart."""

    def __init__(self, design):
        self.edges = np.asarray(design["acc_region_edges"], dtype=float)
        self.mass = np.asarray(design["acc_region_mass"], dtype=float)
        require(np.array_equal(self.edges, [0., .03, .3, 1., 20.])
                and self.mass.shape == (4,) and (self.mass > 0).all()
                and abs(self.mass.sum() - 1.) < 1e-12, "Invalid physical ACC strata")
        self.width = np.diff(self.edges)
        self.total = self.edges[-1] - self.edges[0]

    def logpdf(self, z):
        value = self.edges[0] + self.total * expit(z)
        region = np.clip(np.searchsorted(self.edges, value, side="right") - 1, 0, len(self.mass) - 1)
        log_jacobian = np.log(self.total) - np.logaddexp(0., z) - np.logaddexp(0., -z)
        return float(np.log(self.mass[region] / self.width[region]) + log_jacobian)

    def draw(self, point, rng):
        region = rng.choice(len(self.mass), p=self.mass)
        value = rng.uniform(self.edges[region], self.edges[region + 1])
        candidate = point.copy()
        candidate[0] = logit((value - self.edges[0]) / self.total)
        return candidate, self.logpdf(point[0]) - self.logpdf(candidate[0])


class Moves:
    """Use a fixed mixture of MH kernels with separately normalized proposals."""

    def __init__(self, spec, design):
        self.joint = Joint(spec)
        conditional_weights = spec.get("conditional_weights", {})
        require(set(conditional_weights) <= {"1"}, "Unknown conditional weight override")
        block_weights = np.asarray(conditional_weights.get("1", self.joint.weights), dtype=float)
        require(block_weights.shape == self.joint.weights.shape and (block_weights > 0).all()
                and abs(block_weights.sum() - 1.) < 1e-12, "Invalid ACC–AST component weights")
        block_joint = SimpleNamespace(weights=block_weights, models=self.joint.models)
        axes = design["conditional_axes"]
        require(len(axes) == 3 and axes[0] == [0, 6, 7], "Invalid conditional blocks")
        self.blocks = [
            ConditionalProposal(block_joint, axes[0]),
            ConditionalProposal(self.joint, axes[1]),
            ConditionalProposal(self.joint, axes[2]),
        ]
        self.fp = Frequency(design)
        self.acc = Acceleration(design)
        self.p = np.asarray(design["branch_probabilities"], dtype=float)
        self.scale = np.asarray(design["random_walk_scale"], dtype=float)
        require(self.p.shape == (7,) and (self.p > 0).all() and abs(self.p.sum() - 1.) < 1e-12
                and self.scale.shape == (10,) and np.isfinite(self.scale).all()
                and (self.scale > 0).all(), "Invalid ACC transition schedule")

    def draw(self, point, rng):
        branch = rng.choice(len(self.p), p=self.p)
        if branch == 0:
            z = self.joint.draw(rng)
            return branch, z, self.joint.logpdf(point) - self.joint.logpdf(z)
        if branch <= 3:
            z, ratio = self.blocks[branch - 1].draw(point, rng)
        elif branch == 4:
            z, ratio = self.fp.draw(point, rng)
        elif branch == 5:
            z, ratio = point + self.scale * rng.standard_normal(10), 0.
        else:
            z, ratio = self.acc.draw(point, rng)
        return branch, z, ratio


def sample(target, proposal, design, seeds, steps, path, restart=None):
    """Record the complete transition history and restore exact PCG64 states."""
    path = Path(path)
    require(not path.exists(), "Refusing to overwrite an existing checkpoint")
    require(len(seeds) == len(set(seeds)) == 4, "Expected four distinct chain seeds")
    rngs = [np.random.Generator(np.random.PCG64(seed)) for seed in seeds]
    moves = Moves(proposal, design)
    starts = np.asarray(proposal["starts"], dtype=float)
    require(starts.shape == (4, 10) and target.valid(starts).all(), "Invalid dispersed starts")
    records = {}
    for key in HISTORY:
        shape = (4, steps, 10) if key in ("theta", "eta", "proposal_eta") else (4, steps)
        dtype = np.uint8 if key == "branch" else bool if key == "accepted" else float
        records[key] = np.empty(shape, dtype=dtype)
    started = perf_counter()
    if restart is None:
        previous = 0
        position = starts.copy()
        start_target = target.values(position)
        values = start_target.copy()
        before = 0.
    else:
        saved = archive(Path(restart))
        np.testing.assert_array_equal(saved["starts"], starts)
        previous = int(saved["next_step"])
        require(0 < previous < steps, "Invalid split checkpoint")
        for rng, state in zip(rngs, json.loads(saved["rng_json"].item()), strict=True):
            rng.bit_generator.state = state
        for key in HISTORY:
            records[key][:, :previous] = saved[key]
        position = saved["eta"][:, -1].copy()
        values = saved["target"][:, -1].copy()
        start_target = saved["start_target"]
        target.calls = int(saved["likelihood_calls"])
        before = float(saved["wall_seconds"])
    for step in range(previous, steps):
        draws = [moves.draw(point, rng) for point, rng in zip(position, rngs, strict=True)]
        branch, candidate, ratio = zip(*draws, strict=True)
        z = np.asarray(candidate)
        objective = target.values(z)
        uniforms = np.log([rng.random() for rng in rngs])
        accepted = uniforms < np.minimum(0., objective - values + ratio)
        position[accepted] = z[accepted]
        values[accepted] = objective[accepted]
        fields = (target.theta(position), position, values, z, objective, ratio, uniforms, branch, accepted)
        for key, field in zip(HISTORY, fields, strict=True):
            records[key][:, step] = field
    atomic_npz(path, **records, starts=starts, start_target=start_target,
               rng_json=np.asarray(json.dumps([rng.bit_generator.state for rng in rngs], sort_keys=True)),
               next_step=np.asarray(steps), likelihood_calls=np.asarray(target.calls),
               wall_seconds=np.asarray(before + perf_counter() - started))
