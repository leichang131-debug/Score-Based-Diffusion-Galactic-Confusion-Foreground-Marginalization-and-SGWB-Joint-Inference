#!/usr/bin/env python3
"""Freeze the P5 learning controls and verify their Gaussian oracle independently."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.checkpoint import atomic_npz
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = "configs/research/route-b/tdcii-p5-experiment-matrix.json"
HANDOFF = "results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"
P4 = Path("results/research/route-b/p4-tdcii-analytic-controls")


def read(path):
    return json.loads((ROOT / path).read_text())


def verify_hashes(inputs):
    for path, expected in inputs.items():
        with (ROOT / path).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"P5 input fingerprint mismatch: {path}")


def toy_moments(case, size, strength):
    mean = np.zeros(size)
    cov = np.eye(size)
    for i, value in case["mean_shift"]:
        mean[i] = strength * value
    for i, value in case["variance_delta"]:
        cov[i, i] += strength * value
    for i, j, value in case["edges"]:
        cov[i, j] = cov[j, i] = strength * value
    return mean, cov


def normalize_probe(archive, labels, shape, coordinate_order):
    # The P4 layout groups all real parts, then all positive imaginary parts.
    # Preserve its whitening map and apply a signed permutation after whitening.
    days = sorted({row[1] for row in coordinate_order})
    bins = sorted({row[2] for row in coordinate_order})
    order = [coordinate_order.index([part, day, index, channel])
             for day in days for index in bins
             for part in ("real", "imag") for channel in "XYZ"]
    signs = np.tile([1, 1, 1, -1, -1, -1], shape[0] * shape[1])
    observations = []
    covariances = []
    for label in labels:
        prefix = label.replace("/", "_")
        g = archive[prefix + "_matched_probe_covariance"]
        p = archive[prefix + "_correlated_probe_covariance"]
        root = np.linalg.cholesky(g)
        whiten = np.linalg.solve(root, np.eye(len(g)))
        covariances.append((g, p))
        observations.append(signs * np.linalg.solve(root, archive[prefix + "_probe_observation"])[order])
    g, p = covariances[0]
    if not all(np.array_equal(g, other_g) and np.array_equal(p, other_p)
               for other_g, other_p in covariances):
        raise ValueError("The P5 probe expects one common archived covariance pair")
    target = whiten @ p @ whiten.T
    target = (target + target.T) / 2
    target = target[np.ix_(order, order)] * np.outer(signs, signs)
    return target, np.stack(observations)


def local_edges(shape, rules):
    """Enumerate the registered unordered sparse edges in the C-order layout."""
    grid = np.arange(np.prod(shape)).reshape(shape)
    day = rules["day_offset"]
    freq = rules["frequency_offset"]
    pairs = [np.column_stack((grid[:-day].ravel(), grid[day:].ravel())),
             np.column_stack((grid[:, :-freq].ravel(), grid[:, freq:].ravel()))]
    pairs.extend(np.column_stack((grid[..., a].ravel(), grid[..., b].ravel()))
                 for a, b in rules["within_bin_feature_pairs"])
    return np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)


def check_affine_support(moments, times, schedule, edges, tolerance):
    """Check the exact oracle precision on all train and evaluation conditions."""
    size = len(moments[0][0])
    outside = ~np.eye(size, dtype=bool)
    i, j = edges.T
    outside[i, j] = outside[j, i] = False
    max_outside, min_eigenvalue = 0.0, np.inf
    for mean, cov in moments:
        for time in times:
            mt, ct = moments_at(mean, cov, time, schedule)
            _, _, _, precision = oracle(mt, mt, ct)
            max_outside = max(max_outside, float(np.max(np.abs(precision[outside]))))
            min_eigenvalue = min(min_eigenvalue, float(np.linalg.eigvalsh(ct)[0]))
    if max_outside > tolerance:
        raise ValueError(f"Exact precision uses unregistered affine edges: {max_outside}")
    return {"max_precision_outside_local_support": max_outside,
            "min_target_covariance_eigenvalue": min_eigenvalue}


def validate_training_protocol(cfg, handoff):
    controls, budget = cfg["controls"], cfg["training_budget"]
    namespaces = cfg["physical_data"]["namespaces"]
    streams = [controls["heldout_pcg64_namespace"], budget["data_seed_namespace"],
               *budget["initialization_seeds"], *namespaces.values()]
    if len(set(streams)) != len(streams):
        raise ValueError("P5 train, evaluation and physical random streams must be distinct")
    if namespaces != handoff["cohorts"]["namespaces"]:
        raise ValueError("P5 physical random namespaces disagree with the handoff")
    if cfg["physical_data"]["counts_train_validation"] != handoff["cohorts"]["pilot_train_validation_target_counts"]:
        raise ValueError("P5 pilot counts disagree with the handoff")
    train, evaluation = set(controls["training_q"]), set(controls["heldout_q"])
    if (train & evaluation) != {0.0} or len(evaluation - train) != 2:
        raise ValueError("P5 toy evaluation requires two unseen conditions and the shared midpoint")


def moments_at(mean, cov, time, schedule):
    integral = schedule.beta_start * time + (schedule.beta_end - schedule.beta_start) * time**2 / 2
    return np.exp(-integral / 2) * mean, np.exp(-integral) * cov - np.expm1(-integral) * np.eye(len(cov))


def oracle(x, mean, cov):
    """Dense Cholesky oracle, independent of the production square-root SVD."""
    root = np.linalg.cholesky(cov)
    whiten = np.linalg.solve(root, np.eye(len(mean)))
    precision = whiten.T @ whiten
    z = (x - mean) @ whiten.T
    score = -z @ whiten
    logpdf = -0.5 * (len(mean) * np.log(2 * np.pi)
                     + 2 * np.log(np.diag(root)).sum() + np.sum(z**2, axis=-1))
    return score, -np.trace(precision), logpdf, precision


def compare(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def evaluate_condition(mean, cov, times, normals, fixed_states, schedule):
    """Store residuals on held-out draws and ratios on common likelihood states."""
    size = len(mean)
    zeros, eye = np.zeros(size), np.eye(size)
    g = GaussianVPReference(zeros, eye, schedule)
    p = GaussianVPReference(mean, cov, schedule)
    rows = {key: [] for key in ("states", "score", "divergence", "log_r", "fixed_log_r", "M", "b")}
    max_error = 0.0
    for time in times:
        mt, ct = moments_at(mean, cov, time, schedule)
        states = mt + normals @ np.linalg.cholesky(ct).T
        all_states = np.concatenate((states, fixed_states))
        sg, dg, lg, kg = oracle(all_states, zeros, eye)
        sp, dp, lp, kp = oracle(all_states, mt, ct)
        M, b = kp - kg, kp @ mt
        score, div, ratio = sp - sg, dp - dg, lp - lg
        max_error = max(max_error, compare(score, -all_states @ M.T + b), compare(div, -np.trace(M)))
        for x, s, log_r in zip(all_states, score, ratio, strict=True):
            gp, pp = g.evaluate(x, time), p.evaluate(x, time)
            max_error = max(max_error, compare(pp.score - gp.score, s),
                            compare(pp.divergence - gp.divergence, div),
                            compare(pp.logpdf - gp.logpdf, log_r))
        for key, value in zip(rows, (states, score[:len(states)], div, ratio[:len(states)],
                                     ratio[len(states):], M, b), strict=True):
            rows[key].append(value)
    return {key: np.asarray(value) for key, value in rows.items()}, max_error


def full_block_null(known, schedule, shape):
    with np.load(ROOT / known["archive"], allow_pickle=False) as archive:
        raw = np.moveaxis(archive[known["packed_key"]], 0, -1)
        cov = archive[known["covariance_key"]]
    if raw.shape != shape:
        raise ValueError("Full-grid null layout disagrees with the P5 contract")
    dimension = raw.shape[-1]
    g = GaussianVPReference(np.zeros_like(raw), cov, schedule)
    root = np.linalg.cholesky(cov)
    white = np.linalg.solve(root, raw[..., None])[..., 0]
    logpdf = -0.5 * float(raw.size * np.log(2 * np.pi) + np.sum(white**2)
                        + 2 * np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum())
    actual = g.evaluate(raw, 0.0).logpdf
    return {"coordinates": raw.size, "blocks": raw.size // dimension,
            "theta": known["theta"], "log_r": 0.0,
            "log_g": logpdf, "maximum_logpdf_error": max(abs(actual - logpdf), abs(logpdf - known["log_g"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(CONFIG)
    verify_hashes(cfg["inputs_sha256"])
    handoff = read(HANDOFF)
    obs = handoff["observation"]
    paths = obs["paths"]
    fingerprints = obs["fingerprints"]
    runtime_hashes = {paths[path_key]: fingerprints[f"expected_{hash_key}_sha256"]
                      for path_key, hash_key in (("matrix", "matrix"), ("band_cache", "cache"),
                                                 ("engineering_fixture", "fixture"))}
    verify_hashes(runtime_hashes)
    if not all(handoff["observation"]["scope"][k] == cfg["scope"][k]
               for k in ("geometry", "preset", "block_shape")):
        raise ValueError("P5 observation scope disagrees with the handoff")
    validate_training_protocol(cfg, handoff)

    schedule = VPSchedule(**handoff["vp_schedule"])
    controls, gates = cfg["controls"], cfg["gates"]
    known = read(P4 / "known-answers.json")
    labels = sorted(known["observation_controls"])
    params = handoff["parameter_contract"]
    limits = np.asarray(params["bounds_code"])
    axis = params["names"].index(controls["condition_axis"])
    arrays = {"vp_times": np.asarray(controls["vp_times"])}
    reports = {}
    n_checks = 0
    edge_rules = cfg["models"]["B-affine"]["local_edge_rules"]
    physical_edges = local_edges(tuple(cfg["scope"]["block_shape"]), edge_rules)
    arrays["full_grid_affine_edges"] = physical_edges

    with np.load(ROOT / P4 / "probe-and-grid-fixtures.npz", allow_pickle=False) as archive:
        for index, case in enumerate(controls["cases"]):
            name = case["id"]
            probe = name == "tdcii_probe"
            shape = tuple(case.get("shape", controls["toy_layout"]))
            size = int(np.prod(shape))
            axis_train = np.asarray([0.0] if probe else controls["training_q"])
            axis_holdout = np.asarray([0.0] if probe else controls["heldout_q"])
            if probe:
                target, observations = normalize_probe(archive, labels, shape, known["probe_coordinate_order"])
            else:
                observations = np.empty((0, size))

            namespace = controls["heldout_pcg64_namespace"]
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([namespace, index, 0])))
            normals = rng.normal(size=(controls["heldout_target_draws_per_condition_time"], size))
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([namespace, index, 1])))
            states = np.concatenate((rng.normal(size=(controls["fixed_likelihood_states_per_case"], size)),
                                     observations))
            axis_grid = np.union1d(axis_train, axis_holdout)
            q = np.full((len(axis_grid), len(limits)), controls["other_q"])
            q[:, axis] = axis_grid
            moments = [(np.zeros(size), target) if probe else toy_moments(
                case, size, controls["condition_strength"]["intercept"]
                + controls["condition_strength"]["slope"] * value) for value in axis_grid]
            train = np.isin(axis_grid, axis_train)
            heldout = np.isin(axis_grid, axis_holdout)
            prefix = name + "__"
            edges = local_edges(shape, edge_rules)
            arrays.update({prefix + key: value for key, value in {
                "shape": np.asarray(shape), "q": q,
                "theta": limits[:, 0] + (q + 1) / 2 * (limits[:, 1] - limits[:, 0]),
                "clean_mean": np.stack([item[0] for item in moments]),
                "clean_covariance": np.stack([item[1] for item in moments]),
                "train_conditions": train, "heldout_conditions": heldout, "fixed_states": states,
                "affine_edges": edges,
            }.items()})
            rows, max_error = [], 0.0
            for mean, cov in (m for m, selected in zip(moments, heldout, strict=True) if selected):
                row, error = evaluate_condition(mean, cov, controls["vp_times"], normals, states, schedule)
                rows.append(row)
                max_error = max(max_error, error)
            if max_error > gates["analytic_oracle_max_absolute"]:
                raise ValueError(f"{name}: analytic oracle disagreement {max_error}")
            arrays.update({prefix + k: np.stack([row[k] for row in rows]) for k in rows[0]})
            observed = arrays[prefix + "fixed_log_r"]
            if name == "block_null" and any(np.any(arrays[prefix + k])
                                            for k in ("fixed_log_r", "score", "divergence", "log_r")):
                raise ValueError("Matched toy null must be exactly zero")
            if probe:
                probe_error = compare(observed[0, 0, -len(labels):],
                                      [known["observation_controls"][label]["probe_at_anchor"]["log_r"]
                                       for label in labels])
                if probe_error > gates["archived_probe_ratio_max_absolute"]:
                    raise ValueError("Physical probe disagrees with the P4 archive")
            pairs = np.asarray(list(zip(*np.triu_indices(len(rows), k=1), strict=True)), dtype=np.int64)
            pairs = pairs.reshape(-1, 2)
            arrays[prefix + "heldout_pairs"] = pairs
            arrays[prefix + "clean_pair_log_r"] = observed[pairs[:, 0], 0] - observed[pairs[:, 1], 0]
            checks = len(rows) * len(controls["vp_times"]) * (len(normals) + len(states))
            n_checks += checks
            reports[name] = {"shape": list(shape), "training_conditions": int(train.sum()),
                             "heldout_conditions": int(heldout.sum()), "state_time_cases": checks,
                             "max_absolute_oracle_error": max_error, "local_edges": len(edges)}
            if not probe:
                tolerance = gates["oracle_affine_unregistered_support_max_absolute"]
                report = reports[name]
                report.update(check_affine_support(moments, controls["vp_times"], schedule, edges, tolerance))
                if name != "block_null":
                    low, high = gates["known_answer_learning_pilot"]["time_range"]
                    times = (arrays["vp_times"] >= low) & (arrays["vp_times"] <= high)
                    states_low = arrays[prefix + "states"][:, times]
                    score = arrays[prefix + "score"][:, times]
                    reversed_M = arrays[prefix + "M"][::-1, times]
                    reversed_b = arrays[prefix + "b"][::-1, times]
                    shuffled = -np.einsum("ctij,ctnj->ctni", reversed_M, states_low) + reversed_b[:, :, None]
                    shuffled_rmse = float(np.sqrt(np.sum((score - shuffled)**2) / np.sum(score**2)))
                    pair_rms = float(np.sqrt(np.mean(arrays[prefix + "clean_pair_log_r"]**2)))
                    if (shuffled_rmse < gates["minimum_shuffled_condition_relative_score_rmse"]
                            or pair_rms < gates["minimum_nonzero_pair_log_r_rms"]):
                        raise ValueError(f"Toy condition negative control is too weak: {name}")
                    report["reversed_condition_relative_score_rmse"] = shuffled_rmse
                    pilot = gates["known_answer_learning_pilot"]
                    pair_limit = min(pilot["affine_nonzero_toy_clean_parameter_pair_log_r_rmse_max"],
                                     pair_rms * pilot["affine_nonzero_toy_pair_rmse_fraction_of_zero_correction_max"])
                    if not 0 < pair_limit < pair_rms:
                        raise ValueError("The likelihood gate must reject a zero correction on a nonzero toy")
                    report["zero_correction_clean_pair_rmse"] = pair_rms
                    report["learned_clean_pair_rmse_limit"] = pair_limit
                if name == "local_off_diagonal":
                    a, b, _ = case["edges"][0]
                    missing_edge = ~np.all(edges == (a, b), axis=1)
                    if missing_edge.all():
                        raise ValueError("The registered edge list omits a required toy pair")
                    try:
                        check_affine_support(moments, controls["vp_times"], schedule,
                                             edges[missing_edge], tolerance)
                    except ValueError as error:
                        if "unregistered affine edges" not in str(error):
                            raise
                    else:
                        raise ValueError("The dropped-edge negative control failed")

    block_null = full_block_null(known["block_null"], schedule, tuple(cfg["scope"]["block_shape"]))
    if block_null["maximum_logpdf_error"] > gates["full_block_logpdf_max_absolute"]:
        raise ValueError("Full-grid A-matched block null disagrees with the archive")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    answers = out / "known-answers.npz"
    atomic_npz(answers, **arrays)
    answers.chmod(0o644)
    config_sha = hashlib.sha256((ROOT / CONFIG).read_bytes()).hexdigest()
    report = {
        "phase": cfg["phase"], "decision": "pass_frozen_engineering_matrix",
        "scope": cfg["scope"], "parameter_contract": params, "vp_schedule": handoff["vp_schedule"],
        "config_sha256": config_sha, "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": cfg["inputs_sha256"] | runtime_hashes,
        "known_answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
        "total_state_time_cases": n_checks, "cases": reports, "physical_probe_labels": labels,
        "full_grid_affine_edge_count": len(physical_edges),
        "negative_controls": {"missing_required_local_edge_rejected": True,
                              "condition_reversal_measured_for_nonzero_toys": True,
                              "zero_correction_fails_learned_pair_gate_for_all_nonzero_toys": True},
        "archived_probe_ratio_max_absolute_error": probe_error, "full_grid_block_null": block_null,
        "pending": ["affine implementation", "independent physical cohort", "trained likelihood", "A800 and sampling"],
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{cfg['phase']} PASS: {n_checks} score/divergence/density cases and a full-grid block null")


if __name__ == "__main__":
    main()
