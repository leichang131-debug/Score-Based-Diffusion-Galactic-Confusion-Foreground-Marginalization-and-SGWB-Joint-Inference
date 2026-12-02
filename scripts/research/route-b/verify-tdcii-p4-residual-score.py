#!/usr/bin/env python3
"""Validate Route B residual fields and independent trace oracles for P4-TDCII.3."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.probability_flow import FlowError, FlowSettings, standard_normal_logpdf
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import load_tdcii_route_b_reference
from sgwb_diffusion.models.residual_score import ScoreEvaluation, StructuredResidual, zero_residual
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = Path("configs/research/route-b/tdcii-p4-residual-score.json")
VP_DRIVER = Path("scripts/research/route-b/verify-tdcii-p4-vp-reference.py")
VP_REPORT = Path("results/research/route-b/p4-tdcii-vp-reference/verification.json")
VP_CONFIG = Path("configs/research/route-b/tdcii-p4-vp-reference.json")
VP_REPLAY = VP_REPORT.with_name("replay.json")
P4_1 = Path("results/research/route-b/p4-tdcii-analytic-controls")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
PARAMS = Path("configs/research/shared/parameters.json")


def error(actual, expected, tolerance, context):
    maximum = float(np.max(np.abs(np.asarray(actual) - expected)))
    if not np.isfinite(maximum) or maximum > tolerance:
        raise ValueError(f"{context}: {maximum:.12g} exceeds {tolerance:.12g}")
    return maximum


def require_exact(actual, expected):
    np.testing.assert_array_equal(actual.score, expected.score)
    np.testing.assert_equal(actual.divergence, expected.divergence)


def logpdf(x, mean, cov):
    delta = x - mean
    return -0.5 * (jnp.linalg.slogdet(cov)[1] + delta @ jnp.linalg.solve(cov, delta))


def log_ratio(x, g_mean, g_cov, p_mean, p_cov):
    return logpdf(x, p_mean, p_cov) - logpdf(x, g_mean, g_cov)


ratio_score = jax.jit(jax.grad(log_ratio))
ratio_hessian = jax.jit(jax.hessian(log_ratio))


def check_gaussian(x, time, schedule, mean_g, cov_g, mean_p, cov_p, g, p, tolerance, frozen=None):
    vp = schedule.coefficients(time)
    I = vp.noise_variance * np.eye(x.size)
    inputs = (x, vp.alpha * mean_g, vp.signal_variance * cov_g + I,
              vp.alpha * mean_p, vp.signal_variance * cov_p + I)
    score = np.asarray(ratio_score(*inputs))
    hessian = np.asarray(ratio_hessian(*inputs))
    trace = float(np.trace(hessian))
    if frozen is not None:
        error(score, frozen["residual_score"], tolerance, "frozen Gaussian residual score")
        error(trace, frozen["residual_divergence"], tolerance, "frozen Gaussian residual divergence")
    delta_field = GaussianScoreDifference(g, p)
    delta = delta_field(x, time)
    total = CorrectedScore(g, delta_field)(x, time)
    expected = p.evaluate(x, time)
    return {
        "time": time,
        "score_error_absolute": error(delta.score, score, tolerance, "Gaussian residual score"),
        "divergence_error_absolute": error(delta.divergence, trace, tolerance, "Gaussian residual divergence"),
        "composition_score_error_absolute": error(total.score, expected.score, tolerance, "Gaussian composition"),
        "composition_divergence_error_absolute": error(total.divergence, expected.divergence, tolerance,
                                                       "Gaussian composition divergence"),
    }, hessian


def gaussian_controls(known, fixtures, schedule, times, cfg):
    gates = cfg["gates"]
    tol = gates["autodiff_absolute"]
    toy = known["dense_gaussian_toy"]
    gm, gc, pm, pc = (np.asarray(toy[k]) for k in ("reference_mean", "reference_covariance",
                                                   "target_mean", "target_covariance"))
    g, p = GaussianVPReference(gm, gc, schedule), GaussianVPReference(pm, pc, schedule)
    toy_rows = []
    for row in toy["known_answers"]:
        x = np.asarray(toy["evaluation_points"][row["point_index"]])
        time = row["time"]
        result, hess = check_gaussian(x, time, schedule, gm, gc, pm, pc, g, p, tol, row)
        require_exact(CorrectedScore(g, zero_residual)(x, time), g.evaluate(x, time))
        require_exact(GaussianScoreDifference(g, g)(x, time), zero_residual(x, time))
        if time == 0.0:
            field = GaussianScoreDifference(g, p)
            step = cfg["finite_difference_step"]
            direction = np.eye(x.size)[6] * step
            derivative = (field(x + direction, time).score[0] - field(x - direction, time).score[0]) / (2 * step)
            result["cross_block_derivative"] = float(hess[0, 6])
            if abs(hess[0, 6]) <= gates["minimum_cross_block_effect"]:
                raise ValueError("Gaussian cross-block control is too weak")
            result["cross_block_fd_error"] = error(derivative, hess[0, 6], gates["finite_difference_absolute"],
                                                   "Gaussian cross-block finite difference")
        toy_rows.append({"point": row["point_index"], **result})

    probe = {}
    with np.load(fixtures, allow_pickle=False) as data:
        for key in known["observation_controls"]:
            prefix = key.replace("/", "_")
            matched = data[f"{prefix}_matched_probe_covariance"]
            correlated = data[f"{prefix}_correlated_probe_covariance"]
            whitening = np.linalg.solve(np.linalg.cholesky(matched), np.eye(len(matched)))
            raw = data[f"{prefix}_probe_observation"]
            x = whitening @ raw
            gm = np.zeros(x.size)
            gc = whitening @ matched @ whitening.T
            pc = whitening @ correlated @ whitening.T
            g = GaussianVPReference(gm, (gc + gc.T) / 2, schedule)
            p = GaussianVPReference(gm, (pc + pc.T) / 2, schedule)
            ratio_t0 = p.evaluate(x, 0.).logpdf - g.evaluate(x, 0.).logpdf
            expected = known["observation_controls"][key]["probe_at_anchor"]["log_r"]
            # The original raw probe solve and the whitened solve include separate roundoff.
            initial_error = error(ratio_t0, expected, 1e-9, "same-coordinate probe density ratio")
            rows = [check_gaussian(x, t, schedule, gm, gc, gm, pc, g, p, tol)[0] for t in times]
            probe[key] = {"clean_log_r_absolute_error": initial_error, "rows": rows}
    return toy_rows, probe


def make_structured(shape, cfg):
    """Sparse nearest-neighbor edges and two deterministic orthonormal global modes."""
    dimension = int(np.prod(shape))
    grid = np.arange(dimension).reshape(shape)
    grouped = [
        np.column_stack((grid[..., :-1].ravel(), grid[..., 1:].ravel())),
        np.column_stack((grid[:, :-1].ravel(), grid[:, 1:].ravel())),
        np.column_stack((grid[:-1].ravel(), grid[1:].ravel())),
    ]
    counts = [len(group) for group in grouped]
    pairs = np.concatenate(grouped)
    weights, amplitudes, offsets = [np.repeat(values, counts, axis=0) for values in
                                    (cfg["local_weights"], cfg["local_amplitudes"], cfg["local_offsets"])]
    projection = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())),
                            shape=(len(pairs), dimension))
    pos = np.arange(dimension)
    waves = np.stack((np.cos(.7 * pos), np.sin(.35 * pos + .2)), axis=-1)
    modes = np.linalg.qr(waves)[0].T
    kwargs = dict(local_amplitudes=amplitudes, local_offsets=offsets,
                  global_amplitudes=cfg["global_amplitudes"], global_offsets=cfg["global_offsets"])
    field = StructuredResidual(projection, modes, **kwargs)

    ij = jnp.asarray(pairs)
    weights_jax = jnp.asarray(weights)
    modes_jax = jnp.asarray(modes)

    def local_potential(x):
        u = jnp.sum(weights_jax * x[ij], axis=-1) + offsets
        return amplitudes @ jnp.logaddexp(u, -u)

    def global_potential(x):
        u = modes_jax @ x + jnp.asarray(cfg["global_offsets"])
        return jnp.asarray(cfg["global_amplitudes"]) @ jnp.logaddexp(u, -u)

    # Each color has no coupled pair. Each JVP contraction therefore contributes only
    # diagonal Hessian terms of the sparse score. The global Jacobian acts in span(Q).
    d, f, c = np.indices(shape)
    labels = (((d % 2) * 2 + f % 2) * shape[-1] + c).ravel()
    if np.any(labels[pairs[:, 0]] == labels[pairs[:, 1]]):
        raise ValueError("Trace coloring has an edge within one color")
    color_vectors = jnp.asarray(np.eye(4 * shape[-1])[labels].T)
    local_score, global_score = jax.grad(local_potential), jax.grad(global_potential)

    @jax.jit
    def oracle(x):
        def trace(score, vectors):
            def contraction(v):
                return v @ jax.jvp(score, (x,), (v,))[1]
            return jnp.sum(jax.vmap(contraction)(vectors))

        return local_score(x) + global_score(x), trace(local_score, color_vectors) + trace(global_score, modes_jax)

    def removed_row(index):
        modified = amplitudes.copy()
        modified[index] = 0.
        return StructuredResidual(projection, modes, **{**kwargs, "local_amplitudes": modified})

    def combined_score(x):
        return local_score(x) + global_score(x)

    @jax.jit
    def directional(x, v):
        return jax.jvp(combined_score, (x,), (v,))[1]

    return field, oracle, jax.jit(jax.jacfwd(combined_score)), directional, {
        "shape": shape, "edges": dict(zip(("channel", "frequency", "day"), counts)),
        "colors": len(color_vectors), "global_rank": len(modes),
    }, [(pairs[index], removed_row(index)) for index in np.cumsum([0, *counts[:-1]])]


def check_edge_omissions(shape, field, directional, removals, cfg):
    vector = np.zeros(shape)
    step = cfg["finite_difference_step"]
    gates = cfg["gates"]
    rows = {}
    for label, (pair, without_edge) in zip(("channel", "frequency", "day"), removals, strict=True):
        i, j = pair
        direction = np.zeros(shape)
        direction.flat[j] = 1.
        derivative = float(directional(vector.ravel(), direction.ravel())[i])

        def finite_difference(residual):
            plus = residual(vector + step * direction, 0.).score.flat[i]
            minus = residual(vector - step * direction, 0.).score.flat[i]
            return float((plus - minus) / (2 * step))

        good = finite_difference(field)
        bad = finite_difference(without_edge)
        good_error = error(good, derivative, gates["finite_difference_absolute"], label)
        missing_error = abs(bad - derivative)
        if missing_error <= gates["minimum_cross_block_effect"]:
            raise ValueError(f"The {label} edge deletion control was not detected")
        rows[label] = {
            "edge_flat_indices": pair.tolist(),
            "expected_derivative": derivative, "centered_fd_error": good_error,
            "omitted_edge_error": missing_error,
        }
    return rows


def structured_small(cfg):
    shape = tuple(cfg["small_shape"])
    field, oracle, hessian, directional, meta, removals = make_structured(shape, cfg)
    step = cfg["finite_difference_step"]
    tolerance = cfg["gates"]["autodiff_absolute"]
    rows = []
    for scale in cfg["small_probe_scales"]:
        x = scale * np.linspace(-1.2, 1.1, int(np.prod(shape)))
        expected_score, oracle_trace = oracle(x)
        dense_trace = float(jnp.trace(hessian(x)))
        case = field(x.reshape(shape), .25)
        fd = 0.
        for i in range(x.size):
            direction = np.zeros_like(x)
            direction[i] = step
            plus = field((x + direction).reshape(shape), .25).score.flat[i]
            minus = field((x - direction).reshape(shape), .25).score.flat[i]
            fd += (plus - minus) / (2 * step)
        rows.append({
            "probe_scale": scale,
            "score_error_absolute": error(case.score.ravel(), np.asarray(expected_score), tolerance, "small score"),
            "dense_autodiff_trace_error": error(case.divergence, dense_trace, tolerance, "dense AD trace"),
            "colored_jvp_vs_dense_trace_error": error(oracle_trace, dense_trace, tolerance, "colored vs dense trace"),
            "centered_fd_trace_error": error(fd, dense_trace, cfg["gates"]["finite_difference_absolute"],
                                             "small centered trace"),
        })
    return {**meta, "rows": rows, "edge_omissions": check_edge_omissions(shape, field, directional, removals, cfg)}


def check_failure_path(target, theta):
    wrong = {
        "wrong_score_shape": ("invalid_residual", lambda x, t: ScoreEvaluation(x[..., :-1], 0.)),
        "nonscalar_divergence": ("invalid_residual", lambda x, t: ScoreEvaluation(x, np.array([0.]))),
        "nonfinite_score": ("numerical_failure", lambda x, t: ScoreEvaluation(np.full_like(x, np.nan), 0.)),
        "nonfinite_divergence": ("numerical_failure", lambda x, t: ScoreEvaluation(x, np.inf)),
    }
    failures = {}
    for label, (status, bad_field) in wrong.items():
        try:
            replace(target, bind_residual=lambda _: bad_field).evaluate(theta)
        except FlowError as exc:
            if exc.status != status or exc.nfe != 1:
                raise
            failures[label] = {"status": exc.status, "nfe": exc.nfe}
        else:
            raise AssertionError(f"The inference entry point accepted {label}")
    return failures


def check_full_grid(cfg, vp_config, known, matrices, args, helpers, schedule, times):
    shape = tuple(cfg["scope"]["block_shape"])
    field, oracle, _, directional, details, removals = make_structured(shape, cfg)
    affine = helpers["affine_for_mode"]
    handoff, registry, params = matrices
    points = registry["candidates"]
    anchor = np.asarray(points[registry["anchor"]])
    hashes = handoff["fixture_and_cache_hashes"]
    fingerprints = {key: hashes[key] for key in (
        "expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    paths = (ROOT / MATRIX, args.fixture, ROOT / CACHE)
    zero_count = 0
    rows = []
    tolerance = cfg["gates"]["autodiff_absolute"]
    # Use a fixed noise draw shared with P4.2 solely for numerical replay.
    noise = np.random.default_rng(vp_config["noise_seed"]).standard_normal(shape)
    failure = None
    zero_labels = registry["candidate_order"]
    for key in known["observation_controls"]:
        selection, experiment = key.split("/")
        _, stable = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
        anchor_cov = stable.conditioned_covariance(anchor)
        for mode in vp_config["affine_modes"]:
            target = RouteBTarget.from_tdcii(
                *paths, experiment, selection=selection, whitening=affine(mode, anchor_cov, shape, vp_config),
                parameters=params, schedule=schedule, settings=FlowSettings(),
                bind_residual=lambda _: field,
                terminal_logpdf=lambda theta, x, t: standard_normal_logpdf(x, t),
                **fingerprints,
            )
            if failure is None:
                failure = check_failure_path(target, anchor)
            for label in zero_labels:
                theta = np.asarray(points[label])
                ref = target.prepare_reference(theta)
                unchanged = CorrectedScore(ref, zero_residual)
                composed = CorrectedScore(ref, target.bind_residual(target.parameters.code_to_network(theta)))
                for time in times:
                    x = schedule.perturb(target.initial_state, noise, time)
                    base = ref.evaluate(x, time)
                    require_exact(unchanged(x, time), base)
                    zero_count += 1
                    if label not in cfg["structured_candidates"] or time not in cfg["structured_times"]:
                        continue
                    partial = field(x, time)
                    ad_score, ad_trace = oracle(x.ravel())
                    total = composed(x, time)
                    require_exact(total, ScoreEvaluation(base.score + partial.score,
                                                         base.divergence + partial.divergence))
                    rows.append({
                        "observation": key, "affine_mode": mode, "candidate": label, "time": time,
                        "score_error_absolute": error(partial.score.ravel(), np.asarray(ad_score),
                                                      tolerance, "full-grid nonlinear score"),
                        "divergence_error_absolute": error(partial.divergence, ad_trace,
                                                           tolerance, "full-grid nonlinear trace"),
                        "residual_divergence": float(partial.divergence),
                    })
    variants = len(known["observation_controls"]) * len(vp_config["affine_modes"])
    if (zero_count != variants * len(zero_labels) * len(times)
            or len(rows) != variants * len(cfg["structured_candidates"]) * len(cfg["structured_times"])):
        raise ValueError("The matrix of zero and structured residual cases is incomplete")
    omissions = check_edge_omissions(shape, field, directional, removals, cfg)
    return {**details, "zero_residual_exact": zero_count, "nonlinear_rows": rows,
            "edge_omissions": omissions, "inference_failure_paths": failure}


def main(args):
    if not jax.config.x64_enabled:
        raise ValueError("This residual trace audit requires JAX_ENABLE_X64=1")
    helpers = runpy.run_path(str(ROOT / VP_DRIVER))
    cfg = json.loads((ROOT / CONFIG).read_text())
    inputs = (VP_REPORT, VP_CONFIG, VP_REPLAY, P4_1 / "verification.json", P4_1 / "known-answers.json",
              P4_1 / "candidate-registry.json", HANDOFF, PARAMS, MATRIX)
    frozen = {path: helpers["pinned"](path, cfg["source_revision"]) for path in inputs}
    vp, vp_cfg, replay = (frozen[k] for k in (VP_REPORT, VP_CONFIG, VP_REPLAY))
    p4_1 = frozen[P4_1 / "verification.json"]
    digest = helpers["digest"]
    if (vp["status"] != "pass_tdcii_p4_2_analytic_vp_reference_and_adapters"
            or replay["status"] != "pass_byte_identical_vp_and_interface_replays"
            or p4_1["status"] != "pass_tdcii_p4_1_frozen_validation_matrix_and_oracles"
            or not cfg["scope"] == vp["scope"] == p4_1["scope"]
            or digest(ROOT / VP_REPORT) != replay["vp_output_sha256"]["verification.json"]
            or digest(args.fixture) != vp["fixture_sha256"]):
        raise ValueError("P4.1, P4.2 or fixture acceptance is inconsistent")
    for path, expected in vp["code_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed P4.2 implementation: {path}")
    for relative_path, expected in p4_1["outputs"].items():
        if digest(ROOT / P4_1 / relative_path) != expected:
            raise ValueError(f"Changed P4.1 product: {relative_path}")
    known = frozen[P4_1 / "known-answers.json"]
    registry = frozen[P4_1 / "candidate-registry.json"]
    params = ParameterContract.load(ROOT / PARAMS)
    coefficients = vp["coefficients"]
    times = [float(t) for t in coefficients]
    schedule = VPSchedule(coefficients["0.0"]["beta"], coefficients["1.0"]["beta"])
    toy, probe = gaussian_controls(known, ROOT / P4_1 / "probe-and-grid-fixtures.npz", schedule, times, cfg)
    small = structured_small(cfg)
    group = check_full_grid(cfg, vp_cfg, known, (frozen[HANDOFF], registry, params),
                            args, helpers, schedule, times)
    report = {
        "status": "pass_tdcii_p4_3_residual_interface_and_divergence",
        "source_revision": cfg["source_revision"], "scope": cfg["scope"],
        "runtime": {"system": platform.system(), "architecture": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__,
                    "scipy": version("scipy"), "jax": jax.__version__, "backend": jax.default_backend(),
                    "jax_x64": jax.config.x64_enabled},
        "input_sha256": {str(p): digest(ROOT / p) for p in (
            *inputs, CONFIG, CACHE, P4_1 / "probe-and-grid-fixtures.npz")},
        "code_sha256": {str(p): digest(ROOT / p) for p in (
            Path(__file__).resolve().relative_to(ROOT), VP_DRIVER,
            Path("src/sgwb_diffusion/models/residual_score.py"),
            Path("src/sgwb_diffusion/likelihoods/residual_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/probability_flow.py"),
            Path("src/sgwb_diffusion/inference/route_b_target.py"))},
        "fixture_sha256": digest(args.fixture), "gates": cfg["gates"],
        "known_dense_gaussian": toy, "same_coordinate_physical_probe": probe,
        "small_structured": small, "full_grid": group,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "verification.json").open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
