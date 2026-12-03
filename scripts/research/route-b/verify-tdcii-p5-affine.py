#!/usr/bin/env python3
"""Verify the P5.2 sparse affine score, exported target and process restart."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.checkpoint import atomic_npz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_tdcii_route_b_reference
from sgwb_diffusion.models.conditional_affine import ConditionalAffineResidual
from sgwb_diffusion.models.conditional_residual import ConditionalResidual
from sgwb_diffusion.models.residual_training import (
    TrainingState, export_inference, load_inference, make_dsm_update, prepare_target_dsm_example,
)
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = ROOT / "configs/research/route-b/tdcii-p5-experiment-matrix.json"
EVIDENCE = ROOT / "results/research/route-b/p5-tdcii-experiment-matrix"
HANDOFF = ROOT / "results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"
PARAMETERS = ROOT / "configs/research/shared/parameters.json"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def close(a, b, atol):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)
    return float(np.max(np.abs(np.asarray(a) - b)))


def reject(call, text):
    try:
        call()
    except ValueError as error:
        if text not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection: {text}")


def weights_for(model, M, b):
    """Set the output bias to an exact, state-independent coefficient vector."""
    p = np.zeros(model.size)
    i, j = model.edges.T
    p[-model.coefficient_count:] = np.concatenate((np.diag(M), b, M[i, j]))
    return p


def oracle_controls(cfg, fixture):
    reports = {}
    gate = cfg["gates"]["autodiff_divergence_max_absolute_small_float64"]
    with np.load(fixture, allow_pickle=False) as data:
        for case in cfg["controls"]["cases"]:
            name = case["id"]
            key = name + "__"
            model = ConditionalAffineResidual(tuple(map(int, data[key + "shape"])))
            np.testing.assert_array_equal(model.edges, data[key + "affine_edges"])
            evaluate = jax.jit(jax.vmap(model.evaluate, in_axes=(None, 0, None, None)))
            conditions = data[key + "q"][data[key + "heldout_conditions"]]
            states, matrices, biases = (data[key + item] for item in ("states", "M", "b"))
            scores, traces = (data[key + item] for item in ("score", "divergence"))
            d = model.dimension
            i, j = model.edges.T
            max_score, max_trace, max_ad, minimum_precision = 0., 0., 0., np.inf
            omitted = 0.
            jacobian = jax.jit(jax.jacfwd(
                lambda p, x, t, q: model.evaluate(p, x.reshape(model.shape), t, q)[0].ravel(), argnums=1))
            for ci, q in enumerate(conditions):
                for ti, t in enumerate(data["vp_times"]):
                    M, b = matrices[ci, ti], biases[ci, ti]
                    subset = np.diag(np.diag(M))
                    subset[i, j] = subset[j, i] = M[i, j]
                    omitted = max(omitted, float(np.max(np.abs(M - subset))))
                    p = weights_for(model, M, b)
                    x = states[ci, ti]
                    actual, trace = evaluate(p, x.reshape((-1, *model.shape)), t, q)
                    expected = b - x @ subset.T if name == "tdcii_probe" else scores[ci, ti]
                    max_score = max(max_score, close(actual.reshape(-1, d), expected, gate))
                    max_trace = max(max_trace, close(trace, traces[ci, ti], gate))
                    jac = np.asarray(jacobian(p, x[0], t, q))
                    close(jac, -subset, gate)
                    max_ad = max(max_ad, close(trace[0], np.trace(jac), gate))
                    minimum_precision = min(minimum_precision, float(np.linalg.eigvalsh(np.eye(d) + subset)[0]))
            if minimum_precision <= 0 or (name == "tdcii_probe" and omitted <= gate):
                raise AssertionError(f"Unexpected sparse precision check for {name}")
            reports[name] = {"score_checks": int(np.prod(states.shape[:3])),
                             "autodiff_trace_checks": states.shape[0] * states.shape[1],
                             "maximum_score_error": max_score, "maximum_trace_error": max_trace,
                             "maximum_autodiff_trace_error": max_ad,
                             "minimum_projected_total_precision_eigenvalue": minimum_precision,
                             "maximum_precision_coefficient_outside_local_support": omitted,
                             "score_target": "sparse projection" if name == "tdcii_probe" else "exact P5.1 oracle"}
        full = ConditionalAffineResidual(tuple(cfg["scope"]["block_shape"]))
        np.testing.assert_array_equal(full.edges, data["full_grid_affine_edges"])
    return reports


def training_inputs(fixture, budget, model, rng):
    # Case index 3 is the local off-diagonal target in the frozen matrix.
    with np.load(fixture, allow_pickle=False) as data:
        prefix = "local_off_diagonal__"
        mask = data[prefix + "train_conditions"]
        conditions = data[prefix + "q"][mask]
        means = data[prefix + "clean_mean"][mask]
        roots = np.linalg.cholesky(data[prefix + "clean_covariance"][mask])
    samples = budget["batch_size"]
    indices = rng.integers(len(conditions), size=samples)
    normal = rng.standard_normal((samples, model.dimension))
    initial = means[indices] + np.einsum("nij,nj->ni", roots[indices], normal)
    times = rng.uniform(budget["dsm_times"]["low"], budget["dsm_times"]["high"], size=samples)
    noise = rng.standard_normal((samples, *model.shape))
    return initial.reshape(samples, *model.shape), times, conditions[indices], noise


def advance(model, state, rng, cfg, fixture, count):
    budget = cfg["training_budget"]
    schedule = VPSchedule(**read(HANDOFF)["vp_schedule"])
    update = make_dsm_update(model, **{k: budget[k] for k in ("learning_rate", "ema_decay", "weight_decay")})
    receipts = []
    for _ in range(count):
        initial, t, q, noise = training_inputs(fixture, budget, model, rng)
        variance = np.array([schedule.coefficients(x).noise_variance for x in t])
        a = np.array([schedule.coefficients(x).alpha for x in t])
        scalar_shape = (len(t), 1, 1, 1)
        x = a.reshape(scalar_shape) * initial + np.sqrt(variance).reshape(scalar_shape) * noise
        batch = (x, t, q, -x, np.sqrt(variance), noise)
        key, _ = jax.random.split(state.key)
        loss, weights, ema, first, second = update(state.step + 1, state.weights, state.ema,
                                                   state.first_moment, state.second_moment, batch)
        if not np.isfinite(float(loss)):
            raise AssertionError("Nonfinite DSM loss")
        state = replace(state, step=state.step + 1, weights=weights, ema=ema,
                        first_moment=first, second_moment=second, key=key)
        receipt = hashlib.sha256()
        for item in batch:
            receipt.update(item.tobytes())
        receipts.append({"batch_sha256": receipt.hexdigest(), "loss": float(loss)})
    return state, receipts


def experiment():
    cfg = read(CONFIG)
    model = ConditionalAffineResidual(tuple(cfg["controls"]["toy_layout"]), cfg["models"]["B-affine"]["hidden"])
    white = FixedWhitening(np.eye(6), np.zeros(6), model.shape)
    identity = {"case": "local_off_diagonal", "seed_index": 0, "config_sha256": digest(CONFIG),
                "whitening_sha256": white.fingerprint}
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([cfg["training_budget"]["data_seed_namespace"], 3, 0])))
    return cfg, identity, model, rng


def checkpoint_controls(path, fixture, child):
    cfg, identity, model, rng = experiment()
    checkpoint = path / "training.npz"
    if child:
        state = TrainingState.load(checkpoint, identity, model=model, data_rng=rng)
        state, rows = advance(model, state, rng, cfg, fixture, 7)
        state.save(path / "resumed.npz", identity, model=model, data_rng=rng)
        (path / "resumed-batches.json").write_text(json.dumps(rows))
        return

    state = TrainingState.initialize(model, cfg["training_budget"]["initialization_seeds"][0])
    initial = state.weights
    unsafe_path = path / "missing-rng-checkpoint.npz"
    reject(lambda: state.save(unsafe_path, identity), "PCG64 stream")
    if unsafe_path.exists():
        raise AssertionError("An affine save wrote an incomplete legacy checkpoint")
    with jax.experimental.disable_x64():
        reject(lambda: model.initialize(state.key), "JAX_ENABLE_X64=1")
        reject(lambda: model.bind(initial, np.zeros(10)), "JAX_ENABLE_X64=1")
    state, head = advance(model, state, rng, cfg, fixture, 5)
    state.save(checkpoint, identity, model=model, data_rng=rng)
    uninterrupted, tail = advance(model, state, rng, cfg, fixture, 7)
    if not np.any(np.asarray(uninterrupted.weights) != initial):
        raise AssertionError("DSM smoke did not update the model")
    uninterrupted.save(path / "uninterrupted.npz", identity, model=model, data_rng=rng)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run-dir", str(path),
                    "--resume-child"], check=True)
    resumed = TrainingState.load(path / "resumed.npz", identity, model=model, data_rng=rng)
    reject(lambda: resumed.save(unsafe_path, identity), "PCG64 stream")
    np.testing.assert_equal(tail, read(path / "resumed-batches.json"))
    for k in vars(uninterrupted):
        np.testing.assert_array_equal(getattr(uninterrupted, k), getattr(resumed, k))
    # The independently advanced generator must match the resumed checkpoint too.
    if digest(path / "uninterrupted.npz") != digest(path / "resumed.npz"):
        raise AssertionError("Training checkpoint bytes differ after restart")

    out = path / "inference.npz"
    export_inference(out, model, resumed, identity)
    white = FixedWhitening(np.eye(6), np.zeros(6), model.shape)
    loaded, weights = load_inference(out, identity, whitening=white)
    changed_white = FixedWhitening(np.eye(6), np.full(6, 0.01), model.shape)
    reject(lambda: load_inference(out, identity, whitening=changed_white), "whitening does not match")
    np.testing.assert_array_equal(weights, resumed.ema)
    np.testing.assert_array_equal(loaded.edges, model.edges)
    t, q = 0.27, np.linspace(-0.6, 0.6, 10)
    x = np.linspace(-0.8, 0.7, model.dimension).reshape(model.shape)
    bound = loaded.bind(weights, q, evaluator=jax.jit(loaded.evaluate))(x, t)
    score, trace = model.evaluate(resumed.ema, x, t, q)
    exported_error = max(close(bound.score, score, 1e-12), close(bound.divergence, trace, 1e-12))
    perturbed = loaded.bind(weights, -q)(x, t)
    conditioning_effect = float(np.max(np.abs(bound.score - perturbed.score)))
    if conditioning_effect <= 1e-9:
        raise AssertionError("No q dependence after the short DSM run")

    legacy = ConditionalResidual((1, 2, 6))
    old = TrainingState.initialize(legacy, 171)
    old.save(path / "legacy-training.npz", {"case": "legacy"})
    np.testing.assert_array_equal(TrainingState.load(path / "legacy-training.npz", {"case": "legacy"}).weights,
                                  old.weights)
    export_inference(path / "legacy-inference.npz", legacy, old, {"case": "legacy"})
    old_model, old_weights = load_inference(path / "legacy-inference.npz", {"case": "legacy"})
    if old_model != legacy:
        raise AssertionError("The version-1 model changed")
    np.testing.assert_array_equal(old_weights, old.ema)

    reject(lambda: load_inference(out, {**identity, "seed_index": 1}), "identity mismatch")
    reject(lambda: TrainingState.load(checkpoint, identity, model=ConditionalAffineResidual((1, 2, 6), 8),
                                      data_rng=rng), "metadata mismatch")
    reject(lambda: TrainingState.load(checkpoint, identity), "PCG64 stream")
    with np.load(out, allow_pickle=False) as archive:
        fields = {k: archive[k] for k in archive}
    metadata = json.loads(str(fields["model_metadata"]))
    atomic_npz(path / "bad-edges.npz", **{**fields,
               "model_metadata": json.dumps({**metadata, "edge_sha256": "0" * 64})})
    reject(lambda: load_inference(path / "bad-edges.npz", identity), "metadata mismatch")
    atomic_npz(path / "bad-weights.npz", **{**fields, "weights": np.full(model.size, np.nan)})
    reject(lambda: load_inference(path / "bad-weights.npz", identity), "Invalid float64")
    with np.load(checkpoint, allow_pickle=False) as archive:
        fields = {k: archive[k] for k in archive}
    atomic_npz(path / "bad-rng.npz", **{**fields, "data_rng": '{"bit_generator":"MT19937"}'})
    remembered = rng.bit_generator.state
    reject(lambda: TrainingState.load(path / "bad-rng.npz", identity, model=model, data_rng=rng), "PCG64")
    if remembered != rng.bit_generator.state:
        raise AssertionError("Invalid recovery modified the caller's random stream")
    return {"pre_restart_steps": 5, "final_step": resumed.step, "identical_checkpoints": True,
            "batch_and_loss_receipts": head + tail, "inference_export_error": exported_error,
            "conditioning_effect": conditioning_effect, "legacy_v1_export_and_training_compatible": True,
            "rejected": ["wrong identity", "wrong model width", "missing RNG", "wrong edge fingerprint",
                         "nonfinite weights", "invalid data RNG", "legacy save of initialized or restored affine state",
                         "disabled JAX float64", "wrong whitening map"], "checkpoint_sha256": digest(path / "resumed.npz"),
            "inference_sha256": digest(out)}


def likelihood_controls(cfg, schedule, parameters, run_dir):
    small = ConditionalAffineResidual((1, 2, 6))
    x = np.linspace(-0.7, 0.9, small.dimension).reshape(small.shape)
    M = np.diag(np.linspace(-0.07, 0.06, small.dimension))
    M[0, 6] = M[6, 0] = 0.04
    weights = weights_for(small, M, np.zeros(small.dimension))
    evaluator = jax.jit(small.evaluate)
    # Identity model covariance via F/2 times the complex covariance 2I.
    tiny = RouteBTarget(np.moveaxis(x, -1, 0), FixedWhitening(np.eye(6), np.zeros(6), small.shape),
                        lambda theta: np.broadcast_to(2 * np.eye(3), (1, 2, 3, 3)),
                        parameters, 1., schedule, FlowSettings(terminal_time=0.17, rtol=1e-11),
                        lambda q: small.bind(weights, q, evaluator=evaluator),
                        lambda theta, state, t: standard_normal_logpdf(state, t))
    result = tiny.evaluate(parameters.injection)
    integrated_beta = -np.log(schedule.coefficients(0.17).signal_variance)
    transported = expm(0.5 * integrated_beta * M) @ x.ravel()
    expected = standard_normal_logpdf(transported, 0.17) + 0.5 * integrated_beta * np.trace(M)
    flow_error = close(result.log_b, expected, 1e-9)
    close(result.log_g + result.log_r, result.log_b, 1e-12)
    if abs(result.log_r) < 1e-3:
        raise AssertionError("Nonzero affine flow control is too weak")

    _, identity, _, _ = experiment()
    learned, exported_weights = load_inference(run_dir / "inference.npz", identity, whitening=tiny.whitening)
    learned_evaluate = jax.jit(learned.evaluate)
    loaded_target = replace(
        tiny, settings=FlowSettings(rtol=1e-10),
        bind_residual=lambda q: learned.bind(exported_weights, q, evaluator=learned_evaluate),
    )
    loaded_result = loaded_target.evaluate(parameters.injection)
    close(loaded_result.log_g + loaded_result.log_r, loaded_result.log_b, 1e-12)

    handoff = read(HANDOFF)
    obs = handoff["observation"]
    paths = tuple(ROOT / obs["paths"][key] for key in ("matrix", "engineering_fixture", "band_cache"))
    hashes = obs["fingerprints"]
    selection = "primary_interior_pair"
    entry, stable = load_tdcii_route_b_reference(*paths, "E3", selection, **hashes)
    theta = entry["case"]["parameters_true"]
    shape = tuple(cfg["scope"]["block_shape"])
    model = ConditionalAffineResidual(shape)
    white = FixedWhitening(np.linalg.solve(np.linalg.cholesky(stable.conditioned_covariance(theta)),
                                           CHANNEL_BASIS), np.zeros(shape), shape)
    initial = model.initialize(jax.random.PRNGKey(3))
    evaluate = jax.jit(model.evaluate)
    exact_terminal = stable.prepare(theta, schedule, whitening=white).gaussian
    target = RouteBTarget.from_tdcii(
        *paths, "E3", selection=selection, whitening=white, parameters=parameters, schedule=schedule,
        settings=FlowSettings(terminal_time=0.1, rtol=1e-10, state_atol=1e-12, integral_atol=1e-12),
        bind_residual=lambda q: model.bind(initial, q, evaluator=evaluate),
        terminal_logpdf=lambda point, state, t: exact_terminal.evaluate(state, t).logpdf, **hashes,
    )
    state = target.initial_state
    score = evaluate(initial, state, 0.1, np.zeros(10))
    np.testing.assert_array_equal(score[0], np.zeros(shape))
    np.testing.assert_array_equal(score[1], 0.)
    # Exercise the full-grid DSM preparation through the same adapter as inference.
    dsm = prepare_target_dsm_example(target, theta, np.ones(shape), 0.01)
    if dsm[0].shape != shape or any(not np.isfinite(value).all() for value in dsm):
        raise AssertionError("Invalid full-grid DSM example")
    null = target.evaluate(theta)
    close(null.log_r, 0., 1e-5)
    training = TrainingState.initialize(model, 7)
    update = make_dsm_update(model)
    loss, stepped, ema, first, second = update(1, training.weights, training.ema, training.first_moment,
                                training.second_moment, tuple(np.expand_dims(v, 0) for v in dsm))
    if not np.isfinite(loss) or not np.isfinite(stepped).all() or not np.any(stepped != training.weights):
        raise AssertionError("Full-grid DSM smoke update failed")
    stepped_state = replace(training, step=1, weights=stepped, ema=ema,
                            first_moment=first, second_moment=second)
    full_export = run_dir / "tdcii-E3-step-1-ema.npz"
    full_identity = {"case": "primary_interior_pair/E3", "scope": "engineering_smoke",
                     "config_sha256": digest(CONFIG), "whitening_sha256": white.fingerprint}
    export_inference(full_export, model, stepped_state, full_identity)
    full_model, full_weights = load_inference(full_export, full_identity, whitening=white)
    np.testing.assert_array_equal(full_weights, stepped_state.ema)
    full_eval = jax.jit(full_model.evaluate)
    q = target.parameters.code_to_network(theta)
    expected_score, expected_trace = evaluate(stepped_state.ema, state, 0.01, q)
    exported_field = full_model.bind(full_weights, q, evaluator=full_eval)(state, 0.01)
    max_roundtrip_error = max(close(exported_field.score, expected_score, 1e-12),
                              close(exported_field.divergence, expected_trace, 1e-12))
    loaded_full = replace(target, bind_residual=lambda q: full_model.bind(full_weights, q, evaluator=full_eval))
    full_likelihood = loaded_full.evaluate(theta)
    if abs(full_likelihood.log_r) <= 1e-8:
        raise AssertionError("Exported full-grid update produced no measurable flow correction")
    close(full_likelihood.log_b, full_likelihood.log_g + full_likelihood.log_r, 1e-9)
    return {"small_nonzero": {"log_r": result.log_r, "closed_form_log_b_error": flow_error,
                               "nfe": result.flow.nfe},
            "exported_smoke_model": {"log_r": loaded_result.log_r, "nfe": loaded_result.flow.nfe},
            "tdcii_E3_zero_initialization": {"shape": list(shape), "trainable_parameters": model.size,
                                              "edges": len(model.edges), "log_r": null.log_r,
                                              "nfe": null.flow.nfe, "dsm_example_passed": True,
                                              "one_step_dsm_update_loss": float(loss)},
            "tdcii_E3_trained_ema_export": {"step": 1, "sha256": digest(full_export),
                                           "whitening_sha256": white.fingerprint,
                                           "roundtrip_score_and_trace_max_error": max_roundtrip_error,
                                           "log_r": full_likelihood.log_r, "nfe": full_likelihood.flow.nfe}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--resume-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    fixture = EVIDENCE / "known-answers.npz"
    if args.resume_child:
        checkpoint_controls(args.run_dir, fixture, child=True)
        return
    args.run_dir.mkdir(parents=True, exist_ok=False)
    verification = read(EVIDENCE / "verification.json")
    if (digest(fixture) != verification["known_answers_sha256"]
            or digest(CONFIG) != verification["config_sha256"]
            or digest(HANDOFF) != verification["inputs_sha256"][str(HANDOFF.relative_to(ROOT))]):
        raise ValueError("P5.1 matrix, oracle or handoff fingerprint mismatch")
    cfg = read(CONFIG)
    result = {"phase": "P5-TDCII.2", "status": "passed",
              "p5_1_matrix_sha256": digest(CONFIG), "p5_1_oracle_sha256": digest(fixture),
              "p5_1_verification_sha256": digest(EVIDENCE / "verification.json"),
              "program_sha256": digest(Path(__file__)), "jax": jax.__version__,
              "implementation_sha256": {name: digest(ROOT / "src/sgwb_diffusion" / name) for name in
                                        ("models/conditional_affine.py", "models/residual_training.py",
                                         "likelihoods/probability_flow.py", "data/route_b_whitening.py")},
              "backend": jax.default_backend(),
              "oracle_controls": oracle_controls(cfg, fixture),
              "checkpoint_and_export": checkpoint_controls(args.run_dir, fixture, child=False),
              "likelihood_controls": likelihood_controls(cfg, VPSchedule(**read(HANDOFF)["vp_schedule"]),
                                                         ParameterContract.load(PARAMETERS), args.run_dir)}
    (args.run_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print("P5-TDCII.2 PASS: affine oracles, checkpoint restart, and nonzero/full-grid flow controls")


if __name__ == "__main__":
    main()
