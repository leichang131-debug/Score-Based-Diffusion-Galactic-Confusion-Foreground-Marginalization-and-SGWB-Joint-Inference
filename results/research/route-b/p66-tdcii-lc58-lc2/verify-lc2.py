#!/usr/bin/env python3
"""Verify formal LC2 custody and recompute the frozen gates from the saved arrays."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


def check(condition, description):
    if not condition:
        raise ValueError(description)


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def mixture_log(y, q, direction):
    # First column of the orthonormal 60-dimensional cosine basis.
    x = y.mean(axis=-1) * np.sqrt(y.shape[-1])
    mu = .72 + .24 * np.tanh(2 * (q @ direction))
    variance = 1 - mu**2
    plus = -.5 * ((x - mu)**2 / variance + np.log(2 * np.pi * variance))
    minus = -.5 * ((x + mu)**2 / variance + np.log(2 * np.pi * variance))
    rest = -.5 * (np.sum(y*y, axis=-1) - x*x + (y.shape[-1] - 1) * np.log(2*np.pi))
    return rest + np.logaddexp(plus, minus) - np.log(2)


def verify(archive, lc1_archive, live=False):
    scripts = Path("scripts/research/route-b")
    api = runpy.run_path(str(scripts / "run-tdcii-p66-lc58-confirm.py"))
    P = runpy.run_path(str(scripts / "run-tdcii-p66-lc58-prep.py"))
    read, digest, arrays = (api[name] for name in ("read", "digest", "load_npz"))
    for path, sha in api["PINNED"].items():
        check(digest(path) == sha, f"Changed frozen input: {path}")
    plan = read(api["PREP"] / "confirmation-plan.json")
    layout = read(api["PREP"] / "confirmation-probes.json")
    config = layout["LC2"]
    s = P["setup"]()
    seeds = s["cfg"]["seeds"]
    run = read(lc1_archive / "run.json")
    run_hash = digest(lc1_archive / "run.json")
    check(run == api["expected_run"]("formal", plan), "Exact formal target and source identity")
    previous = read(lc1_archive / "acceptance.json")
    lc1_hash = digest(lc1_archive / "lc1/receipt.json")
    check(previous["lc1_passed"] and previous["run_sha256"] == run_hash
          and previous["lc1_receipt_sha256"] == lc1_hash, "Accepted LC1 handoff")
    receipt = read(archive / "lc2/receipt.json")
    result = receipt["result"]
    receipt_hash = digest(archive / "lc2/receipt.json")
    payload = archive / "lc2/lc2-values.npz"
    value_hash = digest(payload)
    check(read(archive / "stage-committed/lc2/receipt.json") == {"stage_receipt_sha256": receipt_hash},
          "LC2 receipt marker")
    check(receipt["artifacts"] == {payload.name: value_hash}
          and result["archive"] == {"path": payload.name, "sha256": value_hash}
          and not receipt["error"], "LC2 result identity")
    check(receipt["bindings"] == dict(run_sha256=run_hash, lc1=lc1_hash,
                                      probe_receipts=previous["probe_receipt_sha256"]),
          "LC1 stage and probe lineage")
    check(result["mixture_namespace"] == run["namespaces"]["mixture"]
          == plan["namespace"]["mixture"] and run["p66_long_chains_paused"], "Registered stream")
    a = arrays(payload)
    check(all(np.isfinite(v).all() for v in a.values()), "Finite archived evaluations")
    offsets = np.asarray(config["pair_offsets"])
    np.testing.assert_array_equal(result["offsets_u"], offsets)

    physical, by_center, identity_terms = [], {}, []
    for center, theta in enumerate(s["centers"][:4]):
        prefix = f"physical/{center}"
        nodes = np.vstack((theta, (theta + s["dirs"][:, None, :] * offsets[:, None]).reshape(-1, 10)))
        pairs = np.column_stack(np.triu_indices(len(nodes), 1))
        np.testing.assert_array_equal(a[f"{prefix}/theta"], nodes)
        np.testing.assert_array_equal(a[f"{prefix}/pair_indices"], pairs)
        np.testing.assert_array_equal(a[f"{prefix}/replicate"], [0])
        logs = a[f"{prefix}/log"]
        check(logs.shape == (13, 1, 6), "Physical G evaluations")
        np.testing.assert_array_equal(a[f"{prefix}/anchor_delta"], logs[1:] - logs[0])
        delta = logs[pairs[:,1], 0] - logs[pairs[:,0], 0]
        np.testing.assert_array_equal(a[f"{prefix}/pair_delta"][:,0], delta)
        physical.append(delta)
        identity_terms.append(np.max(np.abs(logs[...,1:3] - logs[...,:1])))
        by_center[s["names"][center]] = dict(
            pairs=len(delta), A_matched_rmse_nat=rmse(delta[:,3] - delta[:,0]),
            seeds={str(seed): rmse(delta[:,4+i] - delta[:,0]) for i, seed in enumerate(seeds)},
        )

    identity_max = float(max(identity_terms))
    identity_limit = 1e-7
    np.testing.assert_equal(identity_max, result["identity_error_nat"])
    np.testing.assert_equal(identity_limit, result["identity_threshold_nat"])
    analytic_score_rmse = result["analytic_null_score_rmse"]
    score_recomputed = False
    physical_oracle_max_difference = None
    later = ("chunks", "chunks-committed", "scores", "scores-committed", "lc3", "lc3-failure", "lc4")
    lc3_started = any((archive / name).exists() for name in later)
    if live:
        check(not lc3_started, "LC2-only live check")
        bindings, probes, *_ = api["stage_bindings"](archive, "lc2", run, run_hash)
        check(bindings == receipt["bindings"], "Exact live LC1 payloads")
        online = P["kernel"]()
        ops = P["S"]["model"](s["model_cfg"], 0.)
        weight = P["S"]["fit_weight"](s["shrink"], "physical", seeds[0])
        scores, oracle_errors = [], []
        for spec, values in probes:
            if spec["law"] != "G":
                continue
            center = spec["center"]
            theta = s["centers"][center]
            y = values["y"]
            z, q, _ = P["state"](online(theta), y, theta, s)
            scores.append(np.asarray(ops["single_field"](weight, z[0], q[0], .01)[0]) + z[0])
            prefix = f"physical/{center}"
            for node, saved in zip(a[f"{prefix}/theta"], a[f"{prefix}/log"][:,0,0], strict=True):
                cov = online(node)
                scale = np.sqrt(np.diag(cov))
                standardized = cov / np.outer(scale, scale)
                eigen, vectors = np.linalg.eigh(standardized)
                check(np.all(eigen > 0), "Positive physical G covariance")
                projected = vectors.T @ (y[0] / scale)
                density = (y.shape[-1] / 3 * np.log(6) - np.log(scale).sum()
                           - .5 * (np.sum(projected**2/eigen) + np.log(eigen).sum()
                                   + y.shape[-1] * np.log(2*np.pi)))
                oracle_errors.append(abs(float(saved) - density))
        np.testing.assert_equal(rmse(scores), analytic_score_rmse)
        score_recomputed = True
        physical_oracle_max_difference = float(max(oracle_errors))
        check(physical_oracle_max_difference <= identity_limit, "Physical G eigensolver oracle")

    cohort = {key: a[f"mixture/{key}"] for key in ("theta", "stress", "center", "y", "q", "pair_q")}
    theta, stress, index, y, q, pair_q = (cohort[k] for k in ("theta", "stress", "center", "y", "q", "pair_q"))
    check(theta.shape == (44,10) and stress.shape == (44,) and int(stress.sum()) == 12
          and y.shape == (704,60), "32 broad, 12 stress, 16 draws per condition")
    np.testing.assert_array_equal(index, np.repeat(np.arange(44),16))
    lo = s["bounds"][:,0]
    scale = np.diff(s["bounds"], axis=1).ravel()
    dirs = 2 * s["dirs"] / scale
    np.testing.assert_array_equal(q, (2*(theta-lo)/scale-1)[index])
    np.testing.assert_array_equal(pair_q, q[:,None,None,:] + dirs[:,None,:]*offsets[:,None])
    fingerprint = P["J"].row_hash
    def hashes(rows):
        return {fingerprint(row) for row in rows}

    check(np.all(np.abs(pair_q) < 1) and len(hashes(y)) == 704,
          "Unique same-moment realizations and in-prior offsets")
    prior = arrays(api["PREP"].parent / "p66-tdcii-lc58-executor/lc2/lc2-values.npz")
    overlap = {key: len(hashes(values) & hashes(prior[f"mixture/{key}"]))
               for key, values in (("theta", theta), ("y", y))}
    check(not any(overlap.values()), "Fresh formal mixture relative to the development rehearsal")
    direction = dirs[1] / np.linalg.norm(dirs[1])
    exact_log = mixture_log(y, q, direction)
    exact_delta = mixture_log(y[:,None,None,:], pair_q, direction) - exact_log[:,None,None]
    np.testing.assert_allclose(exact_log, a["mixture/exact_log"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(exact_delta, a["mixture/exact_delta"], rtol=0, atol=1e-10)
    check((result["mixture_centers"], result["mixture_observations"]) == (len(theta), len(y)),
          "Mixture count lineage")

    combined = np.concatenate(physical)
    check(len(combined) == result["physical_gaussian_total_pairs"] == 312, "Physical pair denominator")
    e0_g = rmse(combined[:,3] - combined[:,0])
    e0_m = rmse(exact_delta)
    g_limit = min(config["gaussian_absolute_max_nat"], config["gaussian_ratio_max"] * e0_g)
    m_limit = min(config["same_moment_absolute_max_nat"], config["same_moment_ratio_max"] * e0_m)
    np.testing.assert_allclose([e0_g,e0_m], [result["physical_G_E0_nat"],result["mixture_E0_nat"]],
                               rtol=0, atol=1e-10)
    evaluations = []
    for i, seed in enumerate(seeds):
        g_error = rmse(combined[:,4+i] - combined[:,0])
        residual = a[f"mixture/seed-{seed}/delta"] - exact_delta
        m_error = rmse(residual)
        g_pass = bool(g_error <= (g_limit if e0_g else identity_limit))
        m_pass = bool(m_error <= (m_limit if e0_m else identity_limit))
        for row, values, passed in (
            (result["physical_gaussian"][i], (g_error,g_limit), g_pass),
            (result["same_moment_mixture"][i], (m_error,m_limit), m_pass),
        ):
            check(row["seed"] == seed and row["passed"] == passed, "Independent per-seed gate")
            np.testing.assert_allclose(values, [row["rmse_nat"],row["threshold_nat"]],
                                       rtol=0, atol=1e-10)
        evaluations.append(dict(seed=seed, physical_G_rmse_nat=g_error, physical_G_passed=g_pass,
                                mixture_rmse_nat=m_error, mixture_passed=m_pass,
                                mixture_broad_rmse_nat=rmse(residual[~stress[index]]),
                                mixture_stress_rmse_nat=rmse(residual[stress[index]])))

    gates = dict(exact_zero_correction=identity_max <= identity_limit,
                 zero_correction_score_identity=analytic_score_rmse <= identity_limit,
                 physical_gaussian=all(row["physical_G_passed"] for row in evaluations),
                 same_moment_mixture=all(row["mixture_passed"] for row in evaluations))
    passed = all(gates.values())
    check(gates == result["gates"] and passed == result["passed"], "Independent formal LC2 gates")
    if live and passed:
        handoff, *_ = api["stage_bindings"](archive, "generate", run, run_hash)
        check(handoff["lc2"] == receipt_hash, "LC3 generation read-only preflight")

    return dict(independent_replay_passed=True, lc2_passed=passed, lc3_eligible=passed,
                lc3_started_at_capture=lc3_started, live_lc3_handoff_verified=live and passed,
                formal_plan_sha256=run["plan_sha256"], lc2_receipt_sha256=receipt_hash,
                lc2_payload_sha256=value_hash, lc1_receipt_sha256=lc1_hash, run_sha256=run_hash,
                p66_long_chains_paused=True, gates=gates, evaluations=evaluations, by_center=by_center,
                zero_identity_max_error_nat=identity_max, zero_identity_threshold_nat=identity_limit,
                analytic_null_score_rmse=analytic_score_rmse, null_score_recomputed_on_live_probes=score_recomputed,
                independent_physical_oracle_max_difference_nat=physical_oracle_max_difference,
                independent_mixture_delta_max_difference_nat=float(np.max(np.abs(exact_delta - a["mixture/exact_delta"]))),
                mixture_overlap_with_executor_development=overlap,
                physical_G_observations=4, physical_G_pairs=len(combined), rows_per_mixture_condition=16,
                mixture_namespace=result["mixture_namespace"], mixture_observations=len(y),
                mixture_conditions=len(theta), mixture_comparisons=exact_delta.size,
                E0_nat=dict(physical_G=e0_g, mixture=e0_m),
                limits_nat=dict(physical_G=g_limit, mixture=m_limit),
                wall_seconds=receipt["wall_seconds"], peak_rss_bytes=receipt["peak_rss_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--lc1-archive", type=Path, required=True)
    parser.add_argument("--live", action="store_true",
                        help="Also verify live probe payloads and the LC3 entry without generating data")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.lc1_archive, args.live),
                     indent=2, sort_keys=True, allow_nan=False))
