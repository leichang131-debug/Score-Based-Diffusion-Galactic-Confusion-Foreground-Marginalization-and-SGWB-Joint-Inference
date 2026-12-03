#!/usr/bin/env python3
"""Measure learned log-likelihood error against independent exact densities."""
import argparse
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from sgwb_diffusion.likelihoods.probability_flow import (
    FlowSettings, evaluate_corrected_likelihood, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.likelihoods.tdcii_correlated import MODES, load_tdcii_correlated
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.models.conditional_affine import VPConditionalAffineResidual, VPNonlinearAffineResidual
from sgwb_diffusion.models.conditional_residual import ConditionalResidual
from sgwb_diffusion.models.residual_score import ScoreEvaluation
from sgwb_diffusion.models.residual_training import TrainingState
from sgwb_diffusion.models.vp import VPSchedule

HERE = Path(__file__).resolve()
TRAIN = runpy.run_path(str(HERE.with_name("train-tdcii-p5-known-answers.py")))
ROOT = TRAIN["ROOT"]
CONFIG = ROOT / "configs/research/route-b/tdcii-p5-error-separation.json"
RESULTS = ROOT / "results/research"
MATRIX = RESULTS / "route-b/p5-tdcii-likelihood-matrix/matrix.json"
HANDOFF = RESULTS / "route-b/p4-tdcii-b2-handoff/p5-interface.json"
CACHE = RESULTS / "route-a/p3-tdcii-correlated/finite-window-cache.npz"
STRICT = FlowSettings(rtol=1e-11, state_atol=1e-13, integral_atol=1e-13)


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


def probe_builder(spec, handoff):
    from scipy.linalg import solve_triangular

    context = handoff["observation"]
    paths = {name: ROOT / path for name, path in context["paths"].items()}
    entry, modes = load_tdcii_correlated(paths["matrix"], paths["engineering_fixture"], CACHE, spec["experiment"])
    shape = (2, 5, 6)
    names = handoff["parameter_contract"]["names"]
    bounds = np.asarray(entry["prior_bounds_code"])
    theta0 = bounds.mean(axis=1)
    direction = np.array([spec["path_axes"].get(name, 0.) for name in names])
    root = np.linalg.cholesky(np.asarray(modes[MODES[0]].covariance(theta0)))
    whitener = solve_triangular(root, np.eye(root.shape[0]), lower=True)
    order = np.arange(np.prod(shape)).reshape(2, -1, 3).transpose(1, 0, 2).ravel()
    signs = np.tile([1, 1, 1, -1, -1, -1], np.prod(shape[:2]))
    white = signs[:, None] * whitener[order]

    def moments(q):
        theta = theta0 + q * np.diff(bounds, axis=1).ravel() * direction
        standard, target = [white @ np.asarray(modes[mode].covariance(theta)) @ white.T
                            for mode in (MODES[0], MODES[2])]
        return theta.tolist(), (standard + standard.T)/2, (target + target.T)/2

    return shape, moments


def coefficients(schedule, time):
    integral = time * (schedule.beta_start + .5 * (schedule.beta_end - schedule.beta_start) * time)
    return np.exp(-.5 * integral), -np.expm1(-integral)


def law(case, shape, spec, q, moments):
    size = int(np.prod(shape))
    if case == "tdcii_correlated":
        theta, ref, target = moments(q)
        return theta, ref, target, np.zeros(size)
    # A single even global mode carries the mixture; orthogonal directions are Gaussian.
    direction = np.ones(size) / np.sqrt(size)
    mean = (spec["mean_magnitude_intercept"] + spec["mean_magnitude_slope"] * q) * direction
    return None, np.eye(size), np.eye(size) - np.outer(mean, mean), mean


def mixture_oracle(x, t, schedule, vectors, values, mean):
    alpha, variance = coefficients(schedule, t)
    inverse = 1 / (alpha**2 * values + variance)
    x = np.asarray(x).ravel()
    offsets = x[None, :] - alpha * np.stack((mean, -mean))
    precision_x = ((offsets @ vectors) * inverse) @ vectors.T
    logs = -.5 * (np.sum(offsets * precision_x, axis=1) - np.log(inverse).sum() + len(x)*np.log(2*np.pi))
    normalizer = logsumexp(logs)
    responsibility = np.exp(logs-normalizer)
    score = -responsibility @ precision_x
    trace = -inverse.sum() + responsibility @ np.sum(precision_x**2, axis=1) - score @ score
    return normalizer - np.log(2), ScoreEvaluation(score, float(trace))


def train(case_index, shape, model, schedule, budget, laws, seed_index, update, stream):
    rng = np.random.default_rng(np.random.SeedSequence([budget["stream_namespace"], case_index, seed_index]))
    state = TrainingState.initialize(model, budget["initialization_seeds"][seed_index])
    carry = (0, state.weights, state.ema, state.first_moment, state.second_moment)
    count, batch = budget["chunk"], budget["batch_size"]
    roots = np.linalg.cholesky(np.stack([law[2] for law in laws]))
    means = np.stack([law[3] for law in laws])
    eigenvalues, eigenvectors = np.linalg.eigh(np.stack([law[1] for law in laws]))
    d = means.shape[-1]
    for _ in range(budget["updates"] // count):
        i = rng.integers(len(laws), size=(count, batch))
        q = np.zeros((*i.shape, 10))
        q[..., 2] = np.asarray(budget["training_q"])[i]
        x = np.einsum("...ij,...j->...i", roots[i], rng.standard_normal((*i.shape, d)))
        x += rng.choice([-1., 1.], size=i.shape)[..., None]*means[i]
        u = rng.random(i.shape)
        time = 1e-4 + (1-1e-4)*np.where(u < .8, .25*u/.8, .25 + .75*(u-.8)/.2)
        noise = rng.standard_normal(x.shape)
        alpha, variance = coefficients(schedule, time)
        x = alpha[..., None]*x + np.sqrt(variance)[..., None]*noise
        rotation = eigenvectors[i]
        rotated = np.einsum("...ji,...j->...i", rotation, x)
        rotated /= alpha[..., None]**2 * eigenvalues[i] + variance[..., None]
        gaussian = -np.einsum("...ij,...j->...i", rotation, rotated)
        for value in (x, time, q, noise):
            stream.update(value.tobytes())
        size = (count, batch, *shape)
        carry, losses = update(carry, (x.reshape(size), time, q, gaussian.reshape(size),
                                       np.sqrt(variance), noise.reshape(size)))
        if not np.isfinite(np.asarray(losses)).all():
            raise ValueError("Nonfinite training loss")
    return np.asarray(carry[2])


def evaluate(model, weights, evaluator, shape, schedule, laws, conditions, states, spec):
    exact, learned, oracle_errors, nfe = [], [], [], []
    for (_, covariance, target, mean), condition in zip(laws, conditions, strict=True):
        d = int(np.prod(shape))
        gaussian = GaussianVPReference(np.zeros(d), covariance, schedule)
        eigenvalues, eigenvectors = np.linalg.eigh(target)
        def oracle(x, t):
            lp, score = mixture_oracle(x, t, schedule, eigenvectors, eigenvalues, mean)
            return lp, ScoreEvaluation(score.score.reshape(shape), score.divergence)

        def reference(x, t):
            ev = gaussian.evaluate(x.ravel(), t)
            return ScoreEvaluation(ev.score.reshape(shape), ev.divergence)

        # GaussianVPReference consumes flat states for dense covariances.
        field = lambda x, t: combine(reference(x, t), model_field(x, t))
        model_field = model.bind(weights, condition, evaluator=evaluator)
        exact.append([])
        learned.append([])
        for index, state in enumerate(states):
            x = state.reshape(shape)
            exact[-1].append(float(oracle(x, 0.)[0] - gaussian.evaluate(state, 0.).logpdf))
            result = evaluate_corrected_likelihood(state, gaussian, lambda y, t: flatten(field(y.reshape(shape), t)),
                                                   schedule, standard_normal_logpdf, STRICT)
            learned[-1].append(result.log_r)
            nfe.append(result.flow.nfe)
            if index == 0:
                truth = evaluate_corrected_likelihood(
                    state, gaussian, lambda y, t: flatten(oracle(y, t)[1]), schedule,
                    lambda y, t: oracle(y, t)[0], STRICT)
                oracle_errors.append(abs(truth.log_r-exact[-1][-1]))
    error = np.asarray(learned)-exact
    i, j = np.triu_indices(len(conditions), 1)
    pair_err = error[i]-error[j]
    zero_pair = (np.asarray(exact)[i]-np.asarray(exact)[j])
    rmse = float(np.sqrt(np.mean(pair_err**2)))
    zero_rmse = float(np.sqrt(np.mean(zero_pair**2)))
    limit = min(spec["candidate_pair_rmse_nat_max"], spec["candidate_pair_rmse_fraction_of_zero_max"]*zero_rmse)
    return {"exact_log_r": exact, "learned_log_r": learned, "pair_rmse_nat": rmse,
            "zero_correction_pair_rmse_nat": zero_rmse, "pair_limit_nat": limit,
            "max_absolute_nat": float(np.max(np.abs(error))), "max_pair_absolute_nat": float(np.max(np.abs(pair_err))),
            "oracle_flow_max_absolute_nat": max(oracle_errors), "nfe": nfe, "learning_passed": rmse <= limit}


def combine(reference, residual):
    return ScoreEvaluation(reference.score + residual.score, reference.divergence + residual.divergence)


def flatten(evaluation):
    return ScoreEvaluation(evaluation.score.ravel(), evaluation.divergence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    config, matrix, handoff = map(TRAIN["read"], (CONFIG, MATRIX, HANDOFF))
    schedule = VPSchedule(**matrix["vp_schedule"])
    spec = config["training"]
    digest = TRAIN["file_sha"]
    for name in ("matrix", "engineering_fixture", "band_cache"):
        path = handoff["observation"]["paths"][name]
        if digest(ROOT / path) != matrix["input_sha256"][path]:
            raise ValueError(f"Frozen input changed: {path}")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    report = {"config_sha256": digest(CONFIG), "matrix_sha256": digest(MATRIX), "cache_sha256": digest(CACHE),
              "runner_sha256": digest(HERE), "training_driver_sha256": digest(HERE.with_name(
                  "train-tdcii-p5-known-answers.py")), "jax": jax.__version__, "backend": jax.default_backend(),
              "status": "running", "cases": {}}
    save = lambda: TRAIN["write"](args.run_dir / "verification.json", report)
    for case_index, (case, key) in enumerate((("tdcii_correlated", "gaussian"), ("matched_mixture", "mixture"))):
        controls = config[key]
        shape, moments = probe_builder(controls, handoff) if key == "gaussian" else ((1, 2, 6), None)
        training = [law(case, shape, controls, q, moments) for q in spec["training_q"]]
        holdout = [law(case, shape, controls, q, moments) for q in spec["evaluation_q"]]
        grid = np.zeros((len(holdout), 10))
        grid[:, 2] = spec["evaluation_q"]
        rng = np.random.default_rng(np.random.SeedSequence([spec["evaluation_seed"], case_index]))
        states = rng.standard_normal((spec["fixed_states"], np.prod(shape)))
        # Fix observation states across candidate parameters, using the midpoint reference scale.
        states = states @ np.linalg.cholesky(holdout[1][1]).T
        record = report["cases"][case] = {
            "shape": shape, "heldout_theta": [v[0] for v in holdout], "fixed_states": states.tolist(),
            "training_reference_covariance": [x[1].tolist() for x in training],
            "training_target_covariance": [(x[2]+np.outer(x[3],x[3])).tolist() for x in training],
            "models": {}}
        for name, model_type in (("affine", VPConditionalAffineResidual), ("same_basis_linear", VPLinearControl),
                                 ("hybrid", VPNonlinearAffineResidual)):
            model = model_type(shape, beta_start=schedule.beta_start, beta_end=schedule.beta_end)
            update = TRAIN["make_scan"](model, spec | {"objective": "residual_score_matching"})
            evaluator = jax.jit(model.evaluate)
            entries = record["models"][name] = []
            for seed in range(len(spec["initialization_seeds"])):
                stream = sha256()
                weights = train(case_index, shape, model, schedule, spec, training, seed, update, stream)
                file = args.run_dir / f"{case}-{name}-{seed}.npz"
                np.savez_compressed(file, weights=weights)
                evidence = evaluate(model, weights, evaluator, shape, schedule, holdout, grid, states, controls)
                if evidence["oracle_flow_max_absolute_nat"] >= config["oracle_flow_abs_nat_max"]:
                    raise ValueError("Exact-density oracle and strict oracle flow disagree")
                entries.append(evidence | {"seed_index": seed, "weights_sha256": digest(file),
                                          "stream_sha256": stream.hexdigest()})
                print(case, name, seed, evidence["pair_rmse_nat"], evidence["pair_limit_nat"], flush=True)
                save()
        for matched in zip(*record["models"].values(), strict=True):
            if len({entry["stream_sha256"] for entry in matched}) != 1:
                raise ValueError("Models saw different training batches")
    report["status"] = "completed"
    save()


if __name__ == "__main__":
    main()
