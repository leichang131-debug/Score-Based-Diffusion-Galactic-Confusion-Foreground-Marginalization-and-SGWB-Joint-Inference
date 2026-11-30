#!/usr/bin/env python3
"""Verify the prepared Route B residual field and its exact trace."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.models.residual_score import ScoreEvaluation, StructuredResidual, zero_residual
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/p4.3-residual-score.json"
P4_2_VERIFIER = ROOT / "scripts/research/route-b/verify-p4-2-vp-reference.py"


def check_gaussians(fixture, schedule, times, tolerance, direct_logpdf):
    transform = np.asarray(fixture["test_W"])
    mean = np.asarray(fixture["transformed_mean"])
    ref_cov = transform @ np.asarray(fixture["reference_covariance"]) @ transform.T
    target_cov = transform @ np.asarray(fixture["correlated_target_covariance"]) @ transform.T
    reference = GaussianVPReference(mean, ref_cov, schedule)
    target = GaussianVPReference(mean, target_cov, schedule)
    exact_null = GaussianVPReference(mean, ref_cov.copy(), schedule)
    residual = GaussianScoreDifference(reference, target)
    null_difference = GaussianScoreDifference(reference, exact_null)
    corrected = CorrectedScore(reference, residual)
    unchanged = CorrectedScore(reference, zero_residual)

    def direct_ratio(x, m, g, p):
        return direct_logpdf(x, m, p) - direct_logpdf(x, m, g)

    score_ad = jax.jit(jax.grad(direct_ratio))
    hess_ad = jax.jit(jax.hessian(direct_ratio))
    rows = []
    for time in times:
        vp = schedule.coefficients(time)
        g = vp.signal_variance * ref_cov + vp.noise_variance * np.eye(mean.size)
        p = vp.signal_variance * target_cov + vp.noise_variance * np.eye(mean.size)
        for label, probe in fixture["probes"].items():
            x = np.asarray(probe["x"])
            expected_g = reference.evaluate(x, time)
            expected_target = target.evaluate(x, time)
            null = null_difference(x, time)
            np.testing.assert_array_equal(null.score, np.zeros_like(x))
            np.testing.assert_equal(null.divergence, 0.0)
            unchanged_result = unchanged(x, time)
            np.testing.assert_array_equal(unchanged_result.score, expected_g.score)
            np.testing.assert_equal(unchanged_result.divergence, expected_g.divergence)
            delta = residual(x, time)
            actual = corrected(x, time)
            expected_score = score_ad(x, vp.alpha * mean, g, p)
            expected_trace = float(jnp.trace(hess_ad(x, vp.alpha * mean, g, p)))
            errors = {
                "residual_score_abs": float(np.max(abs(delta.score - np.asarray(expected_score)))),
                "residual_divergence_abs": abs(delta.divergence - expected_trace),
                "composed_score_abs": float(np.max(abs(actual.score - expected_target.score))),
                "composed_divergence_abs": abs(actual.divergence - expected_target.divergence),
            }
            np.testing.assert_array_less(list(errors.values()), tolerance)
            rows.append({"time": time, "probe": label, **errors})
    x = np.asarray(next(iter(fixture["probes"].values()))["x"])
    i, j, step = 0, 6, 1e-5
    dx = np.eye(x.size)[j] * step
    fd = float((residual(x + dx, 0.).score[i] - residual(x - dx, 0.).score[i]) / (2 * step))
    expected = float(hess_ad(x, mean, ref_cov, target_cov)[i, j])
    return rows, fd, expected, reference


def global_rows(dimension):
    positions = np.arange(dimension, dtype=np.float64)
    modes = np.array([np.cos(0.7 * positions), np.sin(0.35 * positions + 0.2)])
    return modes / np.linalg.norm(modes, axis=1, keepdims=True)


def build_local(pairs, weights, dimension):
    row_ids = np.repeat(np.arange(len(pairs)), 2)
    return csr_matrix(
        (np.ravel(weights), (row_ids, np.ravel(pairs))), shape=(len(pairs), dimension),
    )


def check_structured(spec, tolerance):
    shape = tuple(spec["shape"])
    dimension = int(np.prod(shape))
    local = build_local(spec["local_pairs"], spec["local_weights"], dimension)
    modes = global_rows(dimension)
    kwargs = {name: spec[name] for name in
              ("local_amplitudes", "local_offsets", "global_amplitudes", "global_offsets")}
    residual = StructuredResidual(local, modes, **kwargs)
    dense_local = jnp.asarray(local.toarray())
    dense_modes = jnp.asarray(modes)

    def potential(x):
        # Use a scalar potential so the score and its trace are both
        # validated by automatic differentiation, independent of NumPy code.
        values = []
        for projection, prefix in ((dense_local, "local"), (dense_modes, "global")):
            u = projection @ x + jnp.asarray(spec[f"{prefix}_offsets"])
            values.append(jnp.asarray(spec[f"{prefix}_amplitudes"]) @ jnp.logaddexp(u, -u))
        return sum(values)

    score_ad = jax.jit(jax.grad(potential))
    hess_ad = jax.jit(jax.hessian(potential))
    rows = []
    for scale in spec["probe_scales"]:
        vector = scale * np.linspace(-1.2, 1.1, dimension)
        state = vector.reshape(shape)
        field = residual(state, 0.25)
        expected_score = np.asarray(score_ad(vector)).reshape(shape)
        hess = np.asarray(hess_ad(vector))
        error_score = float(np.max(abs(field.score - expected_score)))
        error_trace = abs(field.divergence - float(np.trace(hess)))
        np.testing.assert_array_less([error_score, error_trace], tolerance)
        i, j = 7, 19
        delta = np.eye(dimension)[j] * 1e-5
        derivative = (residual((vector + delta).reshape(shape), 0.25).score.ravel()[i]
                      - residual((vector - delta).reshape(shape), 0.25).score.ravel()[i]) / (2e-5)
        rows.append({"scale": scale, "score_abs": error_score, "divergence_abs": error_trace,
                     "cross_day_derivative": float(derivative),
                     "cross_day_derivative_error": float(abs(derivative - hess[i, j]))})
    return rows


def check_pilot_shapes(fixtures, schedule):
    results = {}
    for name in ("P_packed", "expanded-00_packed"):
        x = np.moveaxis(fixtures[name], 0, -1) * 1e19
        dimension = x.size
        indices = np.arange(dimension).reshape(x.shape)
        # Connect adjacent bins and days, with two nonzero entries per row.
        pairs = np.concatenate([
            np.column_stack([indices[:, :-1].ravel(), indices[:, 1:].ravel()]),
            np.column_stack([indices[:-1].ravel(), indices[1:].ravel()]),
        ])
        local = build_local(pairs, np.tile([0.25, -0.5], (len(pairs), 1)), dimension)
        modes = global_rows(dimension)
        residual = StructuredResidual(local, modes, local_amplitudes=np.full(len(pairs), 0.125),
                                      local_offsets=np.zeros(len(pairs)), global_amplitudes=[0.5, -0.25],
                                      global_offsets=[0.2, -0.1])
        block_covariance = np.broadcast_to(np.eye(x.shape[-1]), (*x.shape, x.shape[-1]))
        reference = GaussianVPReference(np.zeros(x.shape[-1]), block_covariance, schedule)
        expected = reference.evaluate(x, 0.25)
        exact = CorrectedScore(reference, zero_residual)(x, 0.25)
        np.testing.assert_array_equal(exact.score, expected.score)
        np.testing.assert_equal(exact.divergence, expected.divergence)
        delta = residual(x, 0.25)
        total = CorrectedScore(reference, residual)(x, 0.25)
        np.testing.assert_array_equal(total.score, expected.score + delta.score)
        np.testing.assert_equal(total.divergence, expected.divergence + delta.divergence)
        results[name] = {"shape": list(total.score.shape), "local_nnz": int(local.nnz),
                         "global_rank": len(modes), "state_dimension": dimension,
                         "zero_control_exact": True, "finite_composed_field": True}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    helpers = runpy.run_path(str(P4_2_VERIFIER))
    load, checked_paths, digest = (helpers[key] for key in ("load", "checked_paths", "digest"))
    config = load(args.config)
    paths = checked_paths(config["inputs"])
    p4_2 = load(paths["p4_2_config"])
    p4_2_report = load(paths["p4_2_report"])
    checked_paths({path: {"path": path, "sha256": sha}
                   for path, sha in p4_2_report["implementation_sha256"].items()})
    with tempfile.TemporaryDirectory(prefix="sgwb-p4-2-") as temporary:
        replay = Path(temporary) / "replay"
        subprocess.run([sys.executable, str(paths["p4_2_verifier"]), "--config",
                        str(paths["p4_2_config"]), "--output", str(replay)], cwd=ROOT, check=True)
        comparison = load(replay / "verification.json")
        if (comparison["status"] != "pass_p4_2_analytic_vp_reference"
                or comparison["summary"]["physical_diffusion_time_checks"] !=
                p4_2_report["summary"]["physical_diffusion_time_checks"]
                or comparison["failure_status_checks"] != p4_2_report["failure_status_checks"]):
            raise ValueError("P4.2 replay did not pass the registered checks")
        replay_identical = digest(replay / "verification.json") == digest(paths["p4_2_report"])

    prior = checked_paths(p4_2["inputs"])
    p4_1 = load(prior["p4_1_config"])
    upstream = checked_paths(p4_1["inputs"])
    with np.load(upstream["handoff_fixtures"], allow_pickle=False) as inputs:
        fixtures = dict(inputs)
    schedule = VPSchedule(**p4_2["schedule"])
    fixture = load(prior["analytic_fixtures"])
    limits = config["tolerances"]
    gaussian, cross_fd, cross_expected, reference = check_gaussians(
        fixture, schedule, p4_2["times"], limits["autodiff_absolute"], helpers["direct_logpdf_jax"]
    )
    np.testing.assert_allclose(cross_fd, cross_expected, rtol=0, atol=limits["finite_difference_absolute"])
    if abs(cross_expected) <= limits["minimum_cross_block_effect"]:
        raise AssertionError("Gaussian control did not exercise a cross-block derivative")
    structured = check_structured(config["structured"], limits["autodiff_absolute"])
    np.testing.assert_array_less([row["cross_day_derivative_error"] for row in structured],
                                limits["finite_difference_absolute"])
    if max(abs(row["cross_day_derivative"]) for row in structured) <= limits["minimum_cross_block_effect"]:
        raise AssertionError("Structured control did not exercise an across-day derivative")
    x = np.asarray(next(iter(fixture["probes"].values()))["x"])
    assert_status = helpers["assert_status"]
    failures = {
        "wrong_score_shape": assert_status("invalid_residual", lambda: CorrectedScore(
            reference, lambda x, t: ScoreEvaluation(x[:-1], 0.0))(x, 0.0)),
        "nonscalar_divergence": assert_status("invalid_residual", lambda: CorrectedScore(
            reference, lambda x, t: ScoreEvaluation(x, np.array([0.0])))(x, 0.0)),
        "nonfinite_score": assert_status("numerical_failure", lambda: CorrectedScore(
            reference, lambda x, t: ScoreEvaluation(np.full_like(x, np.nan), 0.0))(x, 0.0)),
        "nonfinite_divergence": assert_status("numerical_failure", lambda: CorrectedScore(
            reference, lambda x, t: ScoreEvaluation(x, float("inf")))(x, 0.0)),
    }
    report = {
        "status": "pass_p4_3_prepared_residual_and_divergence", "source_revision": config["source_revision"],
        "config_sha256": digest(args.config), "verifier_sha256": digest(Path(__file__)),
        "implementation_sha256": {path: digest(ROOT / path) for path in (
            "src/sgwb_diffusion/models/residual_score.py",
            "src/sgwb_diffusion/likelihoods/residual_reference.py",
        )},
        "runtime": {"machine": platform.machine(), "python": platform.python_version(),
                    "numpy": np.__version__, "scipy": version("scipy"),
                    "jax": jax.__version__, "backend": jax.default_backend(), "jax_enable_x64": True},
        "p4_2_replay": {"status": comparison["status"], "byte_identical": replay_identical,
                        "physical_diffusion_time_checks": comparison["summary"]["physical_diffusion_time_checks"]},
        "gaussian_checks": gaussian, "exact_zero_controls": len(gaussian),
        "gaussian_cross_block_probe": {"finite_difference": cross_fd, "expected": cross_expected,
                                       "abs_error": abs(cross_fd - cross_expected)},
        "structured_checks": structured, "interface_failures": failures,
        "pilot_shape_checks": check_pilot_shapes(fixtures, schedule),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
