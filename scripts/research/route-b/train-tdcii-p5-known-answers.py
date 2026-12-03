#!/usr/bin/env python3
"""Train and evaluate both residuals on the frozen TDC II known-answer matrix."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from sgwb_diffusion.data.route_b_dataset import sha256 as file_sha
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, evaluate_corrected_likelihood
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.models.conditional_affine import (
    ConditionalAffineResidual, VPConditionalAffineResidual, VPNonlinearAffineResidual,
)
from sgwb_diffusion.models.conditional_residual import ConditionalResidual
from sgwb_diffusion.models.residual_training import TrainingState, export_inference, load_inference, make_dsm_update
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/tdcii-p5-experiment-matrix.json"
P51 = ROOT / "results/research/route-b/p5-tdcii-experiment-matrix"
CHUNK = 250


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train_batch(rng, count, batch_size, means, roots, conditions, schedule, time_limits, stratification):
    """Draw in the registered PCG64 order, pairing the two model streams."""
    d = means.shape[-1]
    x = np.empty((count, batch_size, d))
    q = np.empty((count, batch_size, 10))
    t = np.empty((count, batch_size))
    eps = np.empty_like(x)
    for j in range(count):
        selection = rng.integers(len(means), size=batch_size)
        normal = rng.standard_normal((batch_size, d))
        x[j] = means[selection] + np.einsum("bij,bj->bi", roots[selection], normal)
        q[j] = conditions[selection]
        t[j] = rng.uniform(*time_limits, size=batch_size)
        eps[j] = rng.standard_normal((batch_size, d))
    if stratification:
        lower, upper = time_limits
        u = (t - lower) / (upper - lower)
        p, boundary = stratification["early_probability"], stratification["early_boundary"]
        t = np.where(u < p, lower + u/p * (boundary-lower),
                     boundary + (u-p)/(1-p) * (upper-boundary))
    integrated = t * (schedule.beta_start + 0.5 * (schedule.beta_end - schedule.beta_start) * t)
    sigma = np.sqrt(-np.expm1(-integrated))
    x = np.exp(-0.5 * integrated)[..., None] * x + sigma[..., None] * eps
    return x, t, q, sigma, eps


def make_scan(model, budget):
    update = make_dsm_update(model, objective=budget.get("objective", "dsm"),
                             **{key: budget[key] for key in ("learning_rate", "weight_decay", "ema_decay")})

    @jax.jit
    def scan(carry, batches):
        def body(state, batch):
            step, w, ema, first, second = state
            loss, w, ema, first, second = update(step + 1, w, ema, first, second, batch)
            return (step + 1, w, ema, first, second), loss

        return jax.lax.scan(body, carry, batches)

    return scan


def train(model, scan, budget, case, seed_index, training, schedule, path, identity):
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([budget["data_seed_namespace"], case, seed_index])))
    state = TrainingState.initialize(model, budget["initialization_seeds"][seed_index])
    carry = (0, state.weights, state.ema, state.first_moment, state.second_moment)
    stream_hash = sha256()
    checkpoint_hashes, timeline = {}, []
    total = budget["updates_per_seed"]
    start = perf_counter()
    dsm = budget["dsm_times"]
    for step in range(CHUNK, total + 1, CHUNK):
        x, t, q, sigma, eps = train_batch(
            rng, CHUNK, budget["batch_size"], *training, schedule, (dsm["low"], dsm["high"]),
            budget.get("vp_time_sampling"))
        for array in (x, t, q, sigma, eps):
            stream_hash.update(array.tobytes())
        x = x.reshape(CHUNK, budget["batch_size"], *model.shape)
        eps = eps.reshape(x.shape)
        carry, loss = scan(carry, (x, t, q, -x, sigma, eps))
        values = np.asarray(loss)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite training at update {step}")
        timeline.append({"step": step, "mean_loss": float(values.mean())})
        if step in budget["checkpoints"]:
            state = replace(state, step=step, weights=carry[1], ema=carry[2],
                            first_moment=carry[3], second_moment=carry[4])
            checkpoint = path / f"step-{step}.npz"
            kwargs = dict(model=model, data_rng=rng) if isinstance(model, ConditionalAffineResidual) else {}
            state.save(checkpoint, identity, **kwargs)
            write(path / f"step-{step}-pcg64.json", rng.bit_generator.state)
            checkpoint_hashes[str(step)] = file_sha(checkpoint)
    export = path / "ema.npz"
    export_inference(export, model, state, identity)
    return {"loss_history": timeline, "paired_batch_stream_sha256": stream_hash.hexdigest(),
            "checkpoint_sha256": checkpoint_hashes, "ema_sha256": file_sha(export),
            "seconds": perf_counter()-start, "updates": state.step}


def evaluate(model, weights, arrays, schedule, gate):
    shape = model.shape
    states = arrays["states"]
    q = arrays["q"][arrays["heldout_conditions"]]
    timing = arrays["vp_times"]
    score, trace = arrays["score"], arrays["divergence"]
    evaluator = jax.jit(model.evaluate)
    vmapped = jax.jit(jax.vmap(model.evaluate, in_axes=(None, 0, None, None)))
    predicted, divergence, shuffled = np.empty_like(score), np.empty(states.shape[:3]), np.empty_like(score)
    for ci, condition in enumerate(q):
        for ti, t in enumerate(timing):
            x = states[ci, ti].reshape(-1, *shape)
            s, d = vmapped(weights, x, t, condition)
            rev, _ = vmapped(weights, x, t, q[-1-ci])
            predicted[ci, ti] = np.asarray(s).reshape(len(x), -1)
            shuffled[ci, ti] = np.asarray(rev).reshape(len(x), -1)
            divergence[ci, ti] = d
    low, high = gate["time_range"]
    kept = (timing >= low) & (timing <= high)
    err = predicted - score
    low_rmse = float(np.sqrt(np.mean(err[:, kept]**2)))
    low_truth = float(np.sqrt(np.mean(score[:, kept]**2)))
    modes = q.shape[0]
    time_metrics = [{"t": float(t), "score_rmse": float(np.sqrt(np.mean(err[:, ti]**2))),
                     "divergence_rmse": float(np.sqrt(np.mean(
                         (divergence[:, ti] - trace[:, ti, None])**2)))}
                    for ti, t in enumerate(timing)]

    # Exact Gaussian terminal for the control, and a strict integration so the
    # known-answer error measures learning rather than a loose solver.
    reference = GaussianVPReference(np.zeros(shape), np.broadcast_to(np.eye(6), (*shape, 6)), schedule)
    settings = FlowSettings(rtol=1e-11, state_atol=1e-13, integral_atol=1e-13)
    fixed = arrays["fixed_states"]
    indices = np.flatnonzero(arrays["heldout_conditions"])
    ratios = np.empty((modes, len(fixed)))
    nfe = []
    stability = np.inf
    for ci, (condition, index) in enumerate(zip(q, indices, strict=True)):
        terminal = GaussianVPReference(arrays["clean_mean"][index], arrays["clean_covariance"][index], schedule)
        field = CorrectedScore(reference, model.bind(weights, condition, evaluator=evaluator))
        for xi, x in enumerate(fixed):
            answer = evaluate_corrected_likelihood(
                x.reshape(shape), reference, field, schedule,
                lambda xt, t: terminal.evaluate(xt.ravel(), t).logpdf, settings)
            ratios[ci, xi] = answer.log_r
            nfe.append(answer.flow.nfe)
        if isinstance(model, ConditionalAffineResidual):
            i, j = model.edges.T
            for t in timing:
                diag, _, coupling = model.coefficients(weights, t, condition)
                matrix = np.diag(1 + np.asarray(diag))
                matrix[i, j] = matrix[j, i] = coupling
                stability = min(stability, np.linalg.eigvalsh(matrix)[0])
    pairs = arrays["heldout_pairs"]
    diffs = ratios[pairs[:, 0]] - ratios[pairs[:, 1]]
    exact = arrays["clean_pair_log_r"]
    return {"score_rmse_low_t": low_rmse, "relative_score_rmse_low_t": low_rmse / low_truth if low_truth else None,
            "reversed_condition_score_rmse_low_t": float(np.sqrt(np.mean((shuffled-score)[:, kept]**2))),
            "time_metrics": time_metrics, "fixed_state_log_r": ratios.tolist(),
            "fixed_state_exact_log_r": arrays["fixed_log_r"][:, 0].tolist(),
            "pair_log_r_rmse": float(np.sqrt(np.mean((diffs-exact)**2))) if len(pairs) else None,
            "zero_correction_pair_rmse": float(np.sqrt(np.mean(exact**2))) if len(pairs) else None,
            "median_flow_nfe": float(np.median(nfe)),
            "minimum_affine_total_precision": float(stability) if np.isfinite(stability) else None}


def report_gate(case, model, report, gate):
    if model not in ("B-affine", "B-affine-VP+nonlinear") or case == "tdcii_probe":
        return "diagnostic"
    if case == "block_null":
        return report["score_rmse_low_t"] <= gate["affine_null_score_rmse_per_coordinate_max"]
    limit = min(gate["affine_nonzero_toy_clean_parameter_pair_log_r_rmse_max"],
                gate["affine_nonzero_toy_pair_rmse_fraction_of_zero_correction_max"]
                * report["zero_correction_pair_rmse"])
    return (report["relative_score_rmse_low_t"] <= gate["affine_nonzero_toy_relative_score_rmse_max"]
            and report["pair_log_r_rmse"] <= limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    cfg, frozen = read(CONFIG), read(P51 / "verification.json")
    oracle = P51 / "known-answers.npz"
    config_hash, oracle_hash = file_sha(CONFIG), file_sha(oracle)
    if frozen["config_sha256"] != config_hash or frozen["known_answers_sha256"] != oracle_hash:
        raise ValueError("P5.1 matrix fingerprint mismatch")
    budget = cfg["training_budget"].copy()
    followup_hash = None
    followup = {}
    if args.followup:
        followup = read(args.followup)
        followup_hash = file_sha(args.followup)
        budget.update({key: followup[key] for key in ("objective", "vp_time_sampling", "data_seed_namespace",
                                                       "initialization_seeds")})
        budget.update(followup.get("budget_override", {}))
    if any(step % CHUNK for step in (*budget["checkpoints"], budget["updates_per_seed"])):
        raise ValueError("Scan boundaries must preserve the registered checkpoint steps")
    schedule = VPSchedule(**frozen["vp_schedule"])
    gate = cfg["gates"]["known_answer_learning_pilot"]
    args.run_dir.mkdir(parents=True, exist_ok=False)
    models = {}
    all_reports = []
    with np.load(oracle, allow_pickle=False) as data:
        for ci, control in enumerate(cfg["controls"]["cases"]):
            name = control["id"]
            prefix = name + "__"
            case = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
            case["vp_times"] = data["vp_times"]
            shape = tuple(map(int, case["shape"]))
            train_mask = case["train_conditions"]
            training = (case["clean_mean"][train_mask], np.linalg.cholesky(case["clean_covariance"][train_mask]),
                        case["q"][train_mask])
            white = FixedWhitening(np.eye(6), np.zeros(6), shape)
            for si in range(len(budget["initialization_seeds"])):
                pair_stream = None
                for variant in followup.get("models", ("B-small", "B-affine")):
                    if (variant, shape) not in models:
                        params = cfg["models"].get(variant, cfg["models"]["B-affine"])
                        if variant == "B-small":
                            model = ConditionalResidual(shape, params["hidden"], params["global_rank"])
                        elif variant == "B-affine-VP+nonlinear":
                            model = VPNonlinearAffineResidual(shape, params["hidden"],
                                    schedule.beta_start, schedule.beta_end, followup["rank"])
                        elif followup.get("affine_parameterization") == "vp_envelope":
                            model = VPConditionalAffineResidual(shape, params["hidden"],
                                                               schedule.beta_start, schedule.beta_end)
                        else:
                            model = ConditionalAffineResidual(shape, params["hidden"])
                        models[variant, shape] = model, make_scan(model, budget)
                    model, scan = models[variant, shape]
                    path = args.run_dir / name / variant / f"seed-{si}"
                    path.mkdir(parents=True)
                    identity = {"case": name, "variant": variant, "seed_index": si, "config_sha256": config_hash,
                                "oracle_sha256": oracle_hash, "whitening_sha256": white.fingerprint,
                                "followup_sha256": followup_hash}
                    receipts = train(model, scan, budget, ci, si, training, schedule, path, identity)
                    stream = receipts["paired_batch_stream_sha256"]
                    if pair_stream is not None and stream != pair_stream:
                        raise ValueError("Training streams differ between model variants")
                    pair_stream = stream
                    loaded, weights = load_inference(path / "ema.npz", identity, whitening=white)
                    metrics = evaluate(loaded, weights, case, schedule, gate)
                    status = report_gate(name, variant, metrics, gate)
                    report = {"identity": identity, "training": receipts, "metrics": metrics, "gate": status}
                    write(path / "report.json", report)
                    all_reports.append(report)
                    print(name, variant, si, status, "score", metrics["relative_score_rmse_low_t"],
                          "pair", metrics["pair_log_r_rmse"], "wall", round(receipts["seconds"], 1), flush=True)
    write(args.run_dir / "verification.json", {
        "phase": "P5-TDCII.5", "runs": all_reports, "matrix_sha256": config_hash, "oracle_sha256": oracle_hash,
        "driver_sha256": file_sha(Path(__file__)), "backend": jax.default_backend(), "jax": jax.__version__,
        "followup_sha256": followup_hash,
    })


if __name__ == "__main__":
    main()
