#!/usr/bin/env python3
"""Exercise P5 data, training, inference and recovery interfaces on small controls."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_dataset import load_member, read_manifest, sha256
from sgwb_diffusion.data.route_b_features import pack_xyz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening, fit_whitening
from sgwb_diffusion.inference.checkpoint_mh import ChainState
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference, ReferenceError
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, evaluate_corrected_likelihood, standard_normal_logpdf
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.models.conditional_residual import ConditionalResidual
from sgwb_diffusion.models.residual_score import ScoreEvaluation, zero_residual
from sgwb_diffusion.models.residual_training import (
    TrainingState, export_inference, load_inference, make_dsm_update, prepare_dsm_example,
)
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

SCHEDULE = VPSchedule(0.1, 100.0)
IDENTITY = {"run": "p5_interface_smoke", "basis": "synthetic", "optimizer": "adamw",
            "learning_rate": 0.001, "ema_decay": 0.99, "weight_decay": 0.0001}
SETTINGS = FlowSettings(rtol=1e-10)
TEST_PARAM = ROOT / "configs/research/shared/parameters.json"


def reject(fn, reason):
    try:
        fn()
    except ValueError as error:
        if reason not in str(error):
            raise
        return
    raise AssertionError(reason)


def check_data(path, replay_path):
    manifest = read_manifest(path)
    replay = read_manifest(replay_path)
    assert manifest["status"] == replay["status"] == "generated"
    assert manifest["scope"] == replay["scope"] == "interface_smoke"
    rows = manifest["observations"]
    assert [r["id"] for r in rows] == [r["id"] for r in replay["observations"]]
    assert all(r["sha256"] == q["sha256"] for r, q in zip(rows, replay["observations"], strict=True))
    for row in rows:
        for member in ("P", "G_matched"):
            x = load_member(path, row, member)
            assert x.shape == (6, 4, 396)
        if row["split"] == "locked_test":
            assert "label" not in row
            reject(lambda: load_member(path, row, include_training_truth=True), "Locked")
        else:
            _, theta = load_member(path, row, include_training_truth=True)
            assert theta.shape == (10,)
    pilot_report = json.loads((path.parent / "verification.json").read_text())
    replay_report = json.loads((replay_path.parent / "verification.json").read_text())
    assert pilot_report["manifest_sha256"] == sha256(path)
    train = [r for r in rows if r["split"] == "train"]
    assert set(pilot_report["training_member_hashes"]) == {r["id"] for r in train}
    for mode, meta in pilot_report["whitening"].items():
        assert meta["sha256"] == replay_report["whitening"][mode]["sha256"]
        file = path.parent / meta["name"]
        assert sha256(file) == meta["sha256"]
        white = FixedWhitening.load(file)
        recomputed = fit_whitening((load_member(path, row) for row in train), mode)
        np.testing.assert_array_equal(white.matrix, recomputed.matrix)
        np.testing.assert_array_equal(white.center, recomputed.center)
    return {"counts": pilot_report["counts"], "same_observations_on_replay": len(rows),
            "whitening": pilot_report["whitening"], "manifest_sha256": sha256(path)}


def check_physical_dsm(manifest_path, quadratures):
    sys.path.insert(0, str(ROOT / "scripts/research/route-a"))
    generator = importlib.import_module("run-p3-6-injections")
    from sgwb_diffusion.data.route_b_features import unpack_xyz
    from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian

    manifest = read_manifest(manifest_path)
    point = next(row for row in manifest["observations"] if row["split"] == "train")
    packed, theta = load_member(manifest_path, point, include_training_truth=True)
    white = FixedWhitening.load(manifest_path.parent / "whitening-frequency.npz")
    handoff, _, cache, cal, quad_hash = generator.prepare(quadratures)
    assert quad_hash == manifest["source_quadratures_sha256"]
    cfg = {"frequency": handoff["frequency_hz"], "data/obs_csd_star": generator.left_csd(unpack_xyz(packed))}
    cfg.update({f"tables/{key}": handoff[key] for key in ("response", "acc_transfer", "oms_transfer")})
    factor = manifest["likelihood_factor"]
    upstream = make_matched_gaussian(cfg, factor, float(handoff["hubble_s_inv"]),
                                     **generator.matched_options(cache, cal))
    params = ParameterContract.load(TEST_PARAM)

    def unused_terminal(theta, x, t):
        raise AssertionError("This check prepares the physical batch without integrating it")

    target = RouteBTarget(packed, white, upstream.covariance, params, factor, SCHEDULE, SETTINGS,
                          lambda theta: zero_residual, unused_terminal)
    reference = target.prepare_reference(theta)
    initial = white.apply(packed)
    raw_error = abs(reference.evaluate(initial, 0.).logpdf + white.log_abs_det - float(upstream.loglike(theta)))
    np.testing.assert_allclose(raw_error, 0., atol=1e-5, rtol=0)
    rng = np.random.default_rng(62)
    batch = prepare_dsm_example(initial, rng.normal(size=initial.shape), 0.1,
                                params.code_to_network(theta), reference, SCHEDULE)
    assert np.asarray(batch[0]).shape == np.asarray(batch[3]).shape == (4, 396, 6)
    assert all(np.isfinite(value).all() for value in batch)
    return {"shape": list(initial.shape), "absolute_a_matched_density_error": raw_error,
            "finite_dsm_example": True, "point_id": point["id"]}


def check_white_and_target():
    params = ParameterContract.load(TEST_PARAM)
    rng = np.random.default_rng(19)
    shape = (2, 3, 6)
    d = rng.normal(size=shape[:2] + (3,)) + 1j * rng.normal(size=shape[:2] + (3,))
    y = pack_xyz(d)
    c = np.broadcast_to(2 * np.eye(3), shape[:2] + (3, 3)).copy()
    raw = np.moveaxis(y, 0, -1)
    exact = -0.5 * float(np.sum(raw**2 + np.log(2 * np.pi)))
    errors = {}
    for axes in ((), (3,), (2, 3)):
        mode = {(): "shared", (3,): "frequency", (2, 3): "day_frequency"}[axes]
        center = rng.normal(size=axes + (6,)) * 0.2
        matrix = np.broadcast_to(np.eye(6), axes + (6, 6)).copy()
        matrix[..., 0, 1] = 0.1
        matrix[..., 0, 0] = 1.2 + 0.1 * rng.random(axes)
        white = FixedWhitening(matrix, center, shape)
        cov = np.broadcast_to(np.eye(6), shape[:2] + (6, 6))
        mean, whitened_cov = white.reference_moments(cov)
        test_ref = GaussianVPReference(mean, whitened_cov, SCHEDULE)
        target = RouteBTarget(
            y, white, lambda theta: c, params, 1.0, SCHEDULE, SETTINGS, lambda theta: zero_residual,
            lambda theta, state, t: test_ref.evaluate(state, t).logpdf,
        )
        result = target.evaluate(params.injection)
        width = np.log(np.diff(params.prior_bounds, axis=1)).sum()
        np.testing.assert_allclose(target.log_posterior(params.injection), exact - width, atol=1e-8, rtol=0)
        errors[mode] = abs(result.log_b - exact)
        np.testing.assert_allclose([result.log_g, result.log_b, result.log_r],
                                   [exact, exact, 0], atol=1e-8, rtol=0)
        assert target.log_posterior(np.full(10, 1e6)) == -np.inf
        reject(lambda: FixedWhitening(np.zeros_like(matrix), center, shape), "invertible")
    invalid = RouteBTarget(
        y, white, lambda theta: -c, params, 1.0, SCHEDULE, SETTINGS, lambda theta: zero_residual,
        lambda theta, state, t: test_ref.evaluate(state, t).logpdf,
    )
    try:
        invalid.log_posterior(params.injection)
    except ReferenceError as error:
        assert error.status == "invalid_covariance"
    else:
        raise AssertionError("In-prior invalid covariance was not surfaced")
    return errors


def check_mixture():
    """Independent conditional two-component density, with a closed-form trace."""
    reference = GaussianVPReference(np.zeros(2), np.eye(2), SCHEDULE)
    observation = np.array([0.65, -0.8])
    errors, flow, exact = [], [], []
    for condition in np.linspace(-0.9, 0.9, 11):
        means = np.array([[1.3 + condition, -0.4], [-1.1, 0.5 + condition]])
        variances = np.array([[0.54, 1.12], [0.9, 0.73]])
        weight = (condition + 1.1) / 2.2
        log_weights = np.log([weight, 1 - weight])

        def values(x, time):
            vp = SCHEDULE.coefficients(time)
            cov = vp.signal_variance * variances + vp.noise_variance
            delta = x - vp.alpha * means
            logs = log_weights - 0.5 * np.sum(np.log(2 * np.pi * cov) + delta**2 / cov, axis=1)
            logp = logsumexp(logs)
            responsibility = np.exp(logs - logp)
            scores = -delta / cov
            score = responsibility @ scores
            trace = responsibility @ (-np.sum(1 / cov, axis=1) + np.sum(scores**2, axis=1)) - score @ score
            return logp, score, trace

        def field(x, t):
            _, score, trace = values(x, t)
            return ScoreEvaluation(score, trace)

        evaluation = evaluate_corrected_likelihood(
            observation, reference, field, SCHEDULE, lambda x, t: values(x, t)[0], SETTINGS,
        )
        scale, t = 1e-5, 0.03
        divergence_fd = sum((field(observation + e * scale, t).score[i]
                             - field(observation - e * scale, t).score[i]) / (2 * scale)
                            for i, e in enumerate(np.eye(2)))
        errors.append(abs(divergence_fd - field(observation, t).divergence))
        flow.append(evaluation.log_b)
        exact.append(values(observation, 0.0)[0])
    log_error = float(np.max(np.abs(np.asarray(flow) - exact)))
    tv = float(0.5 * np.sum(abs(np.exp(flow - logsumexp(flow)) - np.exp(exact - logsumexp(exact)))))
    assert max(errors) < 1e-8 and log_error < 1e-8 and tv < 1e-9
    return {"points": len(flow), "density_max_abs_error": log_error, "posterior_tv": tv,
            "divergence_max_abs_error": max(errors)}


def advance_training(model, state, steps):
    update = make_dsm_update(model)
    ref = GaussianVPReference(np.zeros(6), np.broadcast_to(np.eye(6), (*model.shape, 6)), SCHEDULE)
    losses = []
    for _ in range(steps):
        key, noise_key, data_key, time_key, condition_key = jax.random.split(state.key, 5)
        time = float(jax.random.uniform(time_key, minval=0.01, maxval=0.95, dtype=jnp.float64))
        noise = jax.random.normal(noise_key, model.shape, dtype=jnp.float64)
        condition = jax.random.uniform(condition_key, (10,), minval=-1, maxval=1, dtype=jnp.float64)
        initial = jax.random.normal(data_key, model.shape, dtype=jnp.float64) + 0.15 * condition[0]
        inputs = prepare_dsm_example(initial, noise, time, condition, ref, SCHEDULE)
        value, weights, ema, first, second = update(
            state.step + 1, state.weights, state.ema, state.first_moment, state.second_moment,
            tuple(jnp.expand_dims(v, 0) for v in inputs),
        )
        losses.append(float(value))
        state = TrainingState(state.step + 1, weights, ema, first, second, key)
    assert np.isfinite(losses).all()
    return state, losses


def mh_target(x):
    return -0.5 * float(x @ x) if np.max(abs(x)) <= 2 else -np.inf


def advance_chain(state, steps):
    return [state.advance(mh_target, np.ones(2) * 1.8) for _ in range(steps)]


def child(path):
    model = ConditionalResidual((2, 2, 6), hidden=8, rank=3)
    state = TrainingState.load(path / "training.npz", IDENTITY)
    state, losses = advance_training(model, state, 5)
    state.save(path / "training-resumed.npz", IDENTITY)
    (path / "losses-resumed.json").write_text(json.dumps(losses))
    chain = ChainState.load(path / "chain.npz", IDENTITY)
    rows = advance_chain(chain, 15)
    chain.save(path / "chain-resumed.npz", IDENTITY)
    (path / "chain-rows-resumed.json").write_text(json.dumps([(x.tolist(), ok) for x, ok in rows]))


def check_recovery(path):
    model = ConditionalResidual((2, 2, 6), hidden=8, rank=3)
    state, _ = advance_training(model, TrainingState.initialize(model, 55), 4)
    state.save(path / "training.npz", IDENTITY)
    uninterrupted, losses = advance_training(model, state, 5)
    chain = ChainState.initialize(np.array([0.1, -0.2]), mh_target, 32)
    advance_chain(chain, 12)
    chain.save(path / "chain.npz", IDENTITY)
    rows = advance_chain(chain, 15)
    subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    "--output", str(path), "--resume-child"], check=True)
    resumed = TrainingState.load(path / "training-resumed.npz", IDENTITY)
    for name in vars(resumed):
        np.testing.assert_array_equal(getattr(resumed, name), getattr(uninterrupted, name))
    np.testing.assert_array_equal(losses, json.loads((path / "losses-resumed.json").read_text()))
    recreated = ChainState.load(path / "chain-resumed.npz", IDENTITY)
    assert (recreated.steps, recreated.accepted, recreated.target_calls, recreated.likelihood_calls, recreated.log_posterior) == (
        chain.steps, chain.accepted, chain.target_calls, chain.likelihood_calls, chain.log_posterior
    )
    assert recreated.rng.bit_generator.state == chain.rng.bit_generator.state
    assert recreated.wall_seconds >= ChainState.load(path / "chain.npz", IDENTITY).wall_seconds
    assert [(x.tolist(), ok) for x, ok in rows] == [tuple(row) for row in
        json.loads((path / "chain-rows-resumed.json").read_text())]
    assert any(not ok for _, ok in rows)
    reject(lambda: TrainingState.load(path / "training.npz", {}), "identity mismatch")
    reject(lambda: ChainState.load(path / "chain.npz", {}), "identity mismatch")

    export_inference(path / "frozen.npz", model, resumed, IDENTITY)
    loaded, weights = load_inference(path / "frozen.npz", IDENTITY)
    evaluator = jax.jit(loaded.evaluate)
    theta = jnp.linspace(-0.7, 0.7, 10)
    x = jnp.linspace(-1.3, 1.2, int(np.prod(model.shape))).reshape(model.shape)
    t = 0.21
    score, trace = model.evaluate(uninterrupted.ema, x, t, theta)
    frozen = loaded.bind(weights, theta, evaluator=evaluator)(x, t)
    jac = jax.jacfwd(lambda state: model.evaluate(uninterrupted.ema, state.reshape(model.shape), t, theta)[0].ravel())(x.ravel())
    np.testing.assert_allclose(frozen.score, score, atol=1e-12, rtol=0)
    np.testing.assert_allclose(frozen.divergence, jnp.trace(jac), atol=1e-12, rtol=0)
    changed = loaded.bind(weights, -theta, evaluator=evaluator)(x, t)
    assert np.max(abs(frozen.score - changed.score)) > 1e-8

    params = ParameterContract.load(TEST_PARAM)
    packed = np.moveaxis(np.asarray(x), -1, 0)
    covariance = np.broadcast_to(2 * np.eye(3), (2, 2, 3, 3))
    white = FixedWhitening(np.eye(6), np.zeros(6), model.shape)
    target = RouteBTarget(
        packed, white, lambda theta: covariance, params, 1., SCHEDULE, FlowSettings(rtol=1e-8),
        lambda theta: loaded.bind(weights, theta, evaluator=evaluator),
        lambda theta, state, time: standard_normal_logpdf(state, time),
    )
    fitted = target.evaluate(params.injection)
    np.testing.assert_allclose(fitted.log_g + fitted.log_r, fitted.log_b, atol=1e-12, rtol=0)
    fitted_chain = ChainState.initialize(params.injection, target.log_posterior, 83)
    for _ in range(3):
        fitted_chain.advance(target.log_posterior, np.full(10, 0.01))
    return {"training_steps_before_restart": state.step, "training_steps_after_restart": resumed.step,
            "chain_steps_after_restart": recreated.steps,
            "chain_target_calls": recreated.target_calls, "chain_likelihood_calls": recreated.likelihood_calls, "rejections_in_resumed_chain": sum(not ok for _, ok in rows),
            "score_trace_autodiff_abs_error": abs(frozen.divergence - float(jnp.trace(jac))),
            "same_training_weights_ema_optimizer_rng_and_losses": True,
            "same_chain_transitions_and_rng": True,
            "frozen_model_likelihood": {"log_g": fitted.log_g, "log_r": fitted.log_r,
                                        "log_b": fitted.log_b, "nfe": fitted.flow.nfe},
            "frozen_model_mh_steps": fitted_chain.steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--observations-replay", type=Path)
    parser.add_argument("--source-quadratures", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.resume_child:
        child(args.output)
        return
    if not all((args.observations, args.observations_replay, args.source_quadratures)):
        parser.error("Both observation manifests and the verified quadratures are required")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "pass_p5_interface_preflight",
              "physical_data_smoke": check_data(args.observations, args.observations_replay),
              "physical_dsm_interface": check_physical_dsm(args.observations, args.source_quadratures),
              "affine_likelihood_max_errors": check_white_and_target(),
              "in_prior_invalid_covariance_surfaces_error": True,
              "analytic_mixture": check_mixture(), "synthesized_training_and_sampler": check_recovery(out)}
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"])


if __name__ == "__main__":
    main()
