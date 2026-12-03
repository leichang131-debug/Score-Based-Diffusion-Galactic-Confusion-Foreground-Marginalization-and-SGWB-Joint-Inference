#!/usr/bin/env python3
"""Repair both known-answer controls with sample-fitted, normalized score families."""
import argparse
from pathlib import Path
import runpy

import jax
import numpy as np
from scipy.optimize import minimize_scalar

ORACLE = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-p5-learning-error.py")))
ROOT, RESULTS, CONFIG, MATRIX = (ORACLE[key] for key in ("ROOT", "RESULTS", "CONFIG", "MATRIX"))
REPAIR = CONFIG.with_name("tdcii-p5-structured-learning-repair.json")
PREVIOUS = RESULTS / "route-b/p5-tdcii-error-separation/known-answer-learning.json"
read, write, digest = (ORACLE["TRAIN"][key] for key in ("read", "write", "file_sha"))
Gaussian = ORACLE["GaussianVPReference"]


def train_covariance(rng, covariance, count, chunk):
    """Clean-time Hyvarinen optimum for a zero-mean Gaussian in full precision."""
    root = np.linalg.cholesky(covariance)
    cross = np.zeros_like(covariance)
    for _ in range(count // chunk):
        sample = rng.standard_normal((chunk, len(root))) @ root.T
        cross += sample.T @ sample
    return cross / count


def train_mixture(rng, covariance, mean, count, bounds):
    """Scalar clean-time score matching in the registered projection."""
    direction = np.ones(len(mean)) / np.sqrt(len(mean))
    projected_mean = mean @ direction
    deviation = np.sqrt(direction @ covariance @ direction)
    samples = rng.standard_normal(count)*deviation + rng.choice([-1., 1.], size=count)*projected_mean

    def objective(magnitude):
        variance = 1-magnitude**2
        activation = np.tanh(samples*magnitude/variance)
        score = (-samples+magnitude*activation)/variance
        trace = -1/variance + (magnitude/variance)**2*(1-activation**2)
        return np.mean(0.5*score**2 + trace)

    optimum = minimize_scalar(objective, bounds=bounds, method="bounded")
    if not optimum.success:
        raise ValueError("Mixture score fitting failed")
    return float(optimum.x)


def evaluate_set(case, conditions, states, build_truth, coefficients, schedule, gate):
    true, predicted, flow_errors = [], [], []
    poly = np.polynomial.polynomial.polyval
    for q in conditions:
        _, base, covariance, mean = build_truth(q)
        reference = Gaussian(np.zeros(len(mean)), base, schedule)
        exact_gaussian = Gaussian(np.zeros(len(mean)), covariance, schedule) if case == "tdcii_correlated" else None
        if exact_gaussian is not None:
            predicted_covariance = poly(q, coefficients)
            model = Gaussian(np.zeros(len(mean)), predicted_covariance, schedule)
            def actual(x, t):
                return exact_gaussian.evaluate(x, t).logpdf
            def fitted(x, t):
                ev = model.evaluate(x, t)
                return ev.logpdf, ORACLE["ScoreEvaluation"](ev.score, ev.divergence)
        else:
            magnitude = float(poly(q, coefficients))
            if not 0 < magnitude < 1:
                raise ValueError("Mixture parameter outside normalized family")
            fitted_mean = np.full(len(mean), magnitude/np.sqrt(len(mean)))
            fit_eig, fit_vectors = np.linalg.eigh(np.eye(len(mean))-np.outer(fitted_mean, fitted_mean))
            eig, vectors = np.linalg.eigh(covariance)
            def actual(x, t):
                return ORACLE["mixture_oracle"](x, t, schedule, vectors, eig, mean)[0]
            def fitted(x, t):
                return ORACLE["mixture_oracle"](x, t, schedule, fit_vectors, fit_eig, fitted_mean)

        log_g = np.array([reference.evaluate(x, 0.).logpdf for x in states])
        true.append([actual(x, 0.) for x in states]-log_g)
        predicted.append([fitted(x, 0.)[0] for x in states]-log_g)
        for x, log_r in zip(states[:3], predicted[-1][:3], strict=True):
            flow = ORACLE["evaluate_corrected_likelihood"](
                x, reference, lambda y, t: fitted(y, t)[1], schedule,
                lambda y, t: fitted(y, t)[0], ORACLE["STRICT"])
            flow_errors.append(abs(flow.log_r-log_r))
    true, predicted = np.asarray(true), np.asarray(predicted)
    i, j = np.triu_indices(len(conditions), 1)
    error = predicted-true
    pair_error = error[i]-error[j]
    pair_rmse = float(np.sqrt(np.mean(pair_error**2)))
    zero_rmse = float(np.sqrt(np.mean((true[i]-true[j])**2)))
    limit = min(gate["candidate_pair_rmse_nat_max"], gate["candidate_pair_rmse_fraction_of_zero_max"]*zero_rmse)
    return {"pair_rmse_nat": pair_rmse, "zero_correction_pair_rmse_nat": zero_rmse, "limit_nat": limit,
            "max_absolute_nat": float(np.max(np.abs(error))), "max_pair_absolute_nat": float(np.max(np.abs(pair_error))),
            "ode_vs_fitted_density_max_nat": max(flow_errors), "learning_passed": pair_rmse <= limit,
            "exact_log_r": true.tolist(), "learned_log_r": predicted.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    repair, previous, config, matrix = map(read, (REPAIR, PREVIOUS, CONFIG, MATRIX))
    if previous["matrix_sha256"] != digest(MATRIX) or previous["config_sha256"] != digest(CONFIG):
        raise ValueError("Original learning control does not match the matrix")
    for name, expected in matrix["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen matrix input changed: {name}")
    if previous["cache_sha256"] != digest(ORACLE["CACHE"]):
        raise ValueError("Original E5 cache changed")
    schedule = ORACLE["VPSchedule"](**matrix["vp_schedule"])
    handoff = read(ORACLE["HANDOFF"])
    train_q, heldout_q = [config["training"][name] for name in ("training_q", "evaluation_q")]
    args.run_dir.mkdir(parents=True, exist_ok=False)
    report = {"runner_sha256": digest(Path(__file__)), "repair_protocol_sha256": digest(REPAIR),
              "prior_report_sha256": digest(PREVIOUS), "original_threshold_config_sha256": digest(CONFIG),
              "backend": jax.default_backend(), "locked_test_accessed": False, "cases": {}}
    for case_index, (case, key) in enumerate((("tdcii_correlated", "gaussian"), ("matched_mixture", "mixture"))):
        gate = config[key]
        previous_case = previous["cases"][case]
        shape, moments = (ORACLE["probe_builder"](gate, handoff) if key == "gaussian"
                          else (tuple(previous_case["shape"]), None))

        def law(q):
            return ORACLE["law"](case, shape, gate, q, moments)

        training = [law(q) for q in train_q]
        legacy_states = np.asarray(previous_case["fixed_states"])
        fresh_q = repair["fresh_validation_conditions"]
        rng = np.random.default_rng(np.random.SeedSequence([repair["fresh_validation_seed"], case_index]))
        fresh = rng.standard_normal((repair["fresh_validation_states"], legacy_states.shape[1]))
        fresh = fresh @ np.linalg.cholesky(law(0)[1]).T
        row = report["cases"][case] = {"fresh_conditions": fresh_q, "fresh_states": fresh.tolist(), "runs": []}
        for seed in repair["training_seeds"]:
            estimates = []
            for index, (_, _, target, mean) in enumerate(training):
                rng = np.random.default_rng(np.random.SeedSequence([seed, case_index, index]))
                count = repair["samples_per_training_condition"]
                if key == "gaussian":
                    estimate = train_covariance(rng, target, count, repair["sample_chunk"])
                else:
                    estimate = train_mixture(rng, target, mean, count, repair["mixture_amplitude_search_bounds"])
                estimates.append(estimate)
            values = np.asarray(estimates)
            degree = repair["gaussian_covariance_polynomial_degree"] if key == "gaussian" else (
                repair["mixture_amplitude_polynomial_degree"])
            coefficients = np.polynomial.polynomial.polyfit(train_q, values.reshape(len(train_q), -1), degree)
            coefficients = coefficients.reshape(degree+1, *values.shape[1:])
            fitted = args.run_dir / f"{case}-{seed}.npz"
            np.savez_compressed(fitted, coefficients=coefficients, training_estimates=values)
            legacy = evaluate_set(case, heldout_q, legacy_states, law, coefficients, schedule, gate)
            added = evaluate_set(case, fresh_q, fresh, law, coefficients, schedule, gate)
            row["runs"].append({"seed": seed, "fit_sha256": digest(fitted), "legacy": legacy, "fresh": added})
            print(case, seed, legacy["pair_rmse_nat"], added["pair_rmse_nat"], flush=True)
    report["status"] = "passed" if all(
        result["learning_passed"] and result["ode_vs_fitted_density_max_nat"] < repair["max_ode_vs_fitted_density_nat"]
        for case in report["cases"].values() for run in case["runs"] for result in (run["legacy"], run["fresh"])
    ) else "failed"
    write(args.run_dir / "verification.json", report)


if __name__ == "__main__":
    main()
