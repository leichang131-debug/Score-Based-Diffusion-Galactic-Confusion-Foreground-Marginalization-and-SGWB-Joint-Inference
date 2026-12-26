#!/usr/bin/env python3
"""Independently audit every checkpoint, transition and selected density values."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import expit

from tdcii_budget_data import R, S, archive, read, require, sha
from tdcii_item05_acc_replay import IndependentACCProposal, check_shapes, mixing
from tdcii_item05_acc_screen import metrics
from tdcii_item05_audit import numeric_gap
from tdcii_item05_sampler import HISTORY
from tdcii_risk_physical import atomic_json
from tdcii_v193_step0601 import CONFIG, STREAMS, OUT, METHODS, LAWS, OPTIONS, CHECKPOINT_NPZ_FIELDS

runner = import_module("run-tdcii-v193-step0601-d")
formal = import_module("verify-tdcii-item05-formal")


def score_oracle(cfg, method, law):
    """Recompute the Gaussian using independent covariance and eigensolves."""
    parent = archive(Path(cfg["observation_path"]))
    observation = parent["obs"][cfg["observation_center"], cfg["observation_pair"], LAWS.index(law)]
    bounds = np.asarray(cfg["prior_bounds"])
    span = np.ptp(bounds, axis=1)

    if method == "D":
        independent = runpy.run_path(str(S / "verify-tdcii-item03.py"))["IndependentKernel"]
        independent.project = runpy.run_path(str(S / "verify-item03-channel-blas.py"))["channel_blas"]
        kernel = independent(archive(R / "p66-tdcii-lc57/kernel/kernel.npz"), parent["scale"])
        constant = .5 * len(observation) * np.log(2 * np.pi) + np.log(parent["scale"]).sum()

        def density(theta):
            covariance = kernel.evaluate(theta)[0]
            eigen, vectors = np.linalg.eigh(covariance)
            require((eigen > 0).all(), "Independent D covariance is not positive definite")
            return -.5 * (np.sum((vectors.T @ observation)**2 / eigen) + np.log(eigen).sum()) - constant
    else:
        from tdcii_item04_grid import independent_density
        reference = independent_density()
        column = 1 + list(parent["seeds"]).index(cfg["B2"]["seed"])

        def density(theta):
            return reference.at(theta, observation[None])[0, column]

    def score(eta):
        values = np.full(len(eta), -np.inf)
        for i, z in enumerate(eta):
            theta = bounds[:, 0] + span * expit(z)
            if np.isfinite(z).all() and np.all((theta > bounds[:, 0]) & (theta < bounds[:, 1])):
                prior = -(np.logaddexp(0., -z) + np.logaddexp(0., z)).sum()
                values[i] = density(theta) + prior
        return values

    return score


def load_checkpoint(path, steps):
    raw = archive(path)
    require(set(raw) == CHECKPOINT_NPZ_FIELDS, f"Unexpected checkpoint fields at {path}")
    check_shapes(raw, steps, str(path))
    return raw


def compare_prefix(previous, current):
    n = int(previous["next_step"])
    for field in HISTORY:
        np.testing.assert_array_equal(previous[field], current[field][:, :n], err_msg=f"Prefix {field}")
    for field in ("starts", "start_target"):
        np.testing.assert_array_equal(previous[field], current[field], err_msg=f"Prefix {field}")


def replay(raw, checkpoints, proposal, design, bounds, keys, score):
    """Check stored transitions against SciPy densities and both RNG streams."""
    reference = IndependentACCProposal(proposal, design, bounds)
    step_count = int(raw["next_step"])
    np.testing.assert_array_equal(raw["starts"], proposal["start_logits"])
    state = np.concatenate((raw["starts"][:, None], raw["eta"][:, :-1]), axis=1)
    value = np.column_stack((raw["start_target"], raw["target"][:, :-1]))
    candidates = raw["proposal_eta"]
    target = raw["proposal_target"]
    theta = reference.transform(candidates)
    supported = np.all((theta > reference.lower) & (theta < reference.upper), axis=-1)
    np.testing.assert_array_equal(np.isfinite(target), supported)
    np.testing.assert_array_equal(target[~supported], np.full((~supported).sum(), -np.inf))
    chart_error = numeric_gap(reference.transform(raw["eta"]), raw["theta"], "Logit chart", 5e-14)
    branch = raw["branch"]
    corrected = reference.ratios(state, candidates, branch)
    ratio_error = numeric_gap(corrected, raw["log_hastings"], "Hastings", 1e-8)
    moves = raw["log_uniform"] < np.minimum(0., target - value + corrected)
    np.testing.assert_array_equal(raw["accepted"], moves)
    np.testing.assert_array_equal(raw["eta"], np.where(moves[..., None], candidates, state))
    np.testing.assert_array_equal(raw["target"], np.where(moves, target, value))

    rng_at = {}
    witness = set()
    for frame in (*checkpoints, raw):
        step = int(frame["next_step"])
        require(int(frame["likelihood_calls"]) == 4 + int(supported[:, :step].sum()), "Wrong likelihood count")
        rng_at[step] = (json.loads(frame["rng_json"].item()), json.loads(frame["accept_rng_json"].item()))
        witness.update((chain, step - 1) for chain in range(4))
    max_proposal_error = 0.
    for chain in range(4):
        proposal_rng = np.random.Generator(np.random.PCG64(keys["proposal"][chain]))
        acceptance_rng = np.random.Generator(np.random.PCG64(keys["accept"][chain]))
        exact_uniforms = np.log(acceptance_rng.random(step_count))
        numeric_gap(exact_uniforms, raw["log_uniform"][chain], "Acceptance random uniforms", 5e-15)
        acceptance_rng = np.random.Generator(np.random.PCG64(keys["accept"][chain]))
        for step in range(step_count):
            actual_branch, proposed = reference.draw(state[chain, step], proposal_rng)
            require(actual_branch == branch[chain, step], f"RNG branch mismatch at {chain}, {step}")
            error = float(np.max(np.abs(proposed - candidates[chain, step])))
            require(error <= 1e-8, f"Proposal mismatch at {chain}, {step}: {error}")
            max_proposal_error = max(max_proposal_error, error)
            acceptance_rng.random()
            if step + 1 in rng_at:
                expected_proposal, expected_acceptance = rng_at[step + 1]
                require(proposal_rng.bit_generator.state == expected_proposal[chain]
                        and acceptance_rng.bit_generator.state == expected_acceptance[chain],
                        f"Split-stream RNG state mismatch at {chain}, {step}")
        for move in range(7):
            rows = np.flatnonzero((branch[chain] == move) & supported[chain])
            if len(rows):
                witness.add((chain, int(rows[0])))
        witness.add((chain, 0))
    retained = tuple(np.asarray(sorted(witness)).T)
    proposed = tuple(np.asarray(sorted(p for p in witness if supported[p])).T)
    errors = (
        numeric_gap(score(raw["starts"]), raw["start_target"], "Initial normalized target", 1e-8),
        numeric_gap(score(raw["eta"][retained]), raw["target"][retained], "Retained normalized target", 1e-8),
        numeric_gap(score(candidates[proposed]), target[proposed], "Proposed normalized target", 1e-8),
    )
    return dict(
        rng_transitions_replayed=int(branch.size), exact_rng_prefix_and_final=True,
        rng_states_verified=8 * len(rng_at),
        likelihood_calls_verified=int(raw["likelihood_calls"]),
        absolute_target_error_max_nat=max(errors), chart_error_max=chart_error,
        independent_hastings_error_max_nat=ratio_error, proposal_error_max=max_proposal_error,
        retained_witnesses=len(retained[0]), proposed_witnesses=len(proposed[0]),
    )


def short_audit(directory, cfg, stamp, body, oracle):
    short = cfg["short"]
    n, split = short["steps"], short["split"]
    frames = {name: load_checkpoint(directory / (name + ".npz"), split if name == "prefix" else n)
              for name in ("continuous", "prefix", "restart-continuous", "resumed")}
    main, continuous, resumed = (frames[name] for name in ("continuous", "restart-continuous", "resumed"))
    prefix = frames["prefix"]
    compare_prefix(prefix, continuous)
    for key in CHECKPOINT_NPZ_FIELDS - {"wall_seconds"}:
        np.testing.assert_array_equal(continuous[key], resumed[key], err_msg=f"Recovery {key}")
    diagnostics = mixing(main["theta"], main["branch"], main["accepted"], short)
    accuracy = metrics(main, stamp["law"], short["discard"], cfg["prior_bounds"])
    options = cfg["proposal"], cfg["prior_bounds"]
    return dict(
        passed=diagnostics["passed"], extend_eligible=False, exact_checkpoint_recovery=True,
        checkpoint_sha256={name + ".npz": sha(directory / (name + ".npz")) for name in frames},
        replay={"short": replay(main, [], body, *options, stamp["keys"], oracle),
                "restart": replay(resumed, [prefix], body, *options, stamp["restart_keys"], oracle)},
        result=diagnostics, acc_focus=accuracy, likelihood_calls=int(main["likelihood_calls"]),
        wall_seconds=float(main["wall_seconds"]),
        restart_calls={key: int(frames[key]["likelihood_calls"])
                       for key in ("prefix", "restart-continuous", "resumed")},
        restart_wall_seconds={key: float(frames[key]["wall_seconds"])
                              for key in ("prefix", "restart-continuous", "resumed")},
    )


def formal_audit(directory, cfg, stamp, body, oracle, extend):
    gates = cfg["formal_gates"]
    n = gates["limit_steps" if extend else "first_steps"]
    frames = []
    files = {}
    previous = None
    previous_digest = None
    previous_time = 0.
    for step in range(1536, n + 1, 1536):
        path = directory / f"checkpoint-{step:05d}.npz"
        receipt = path.with_suffix(".json")
        raw = load_checkpoint(path, step)
        record = read(receipt)
        expected = runner.checkpoint_identity(stamp["method"], stamp["phase"], stamp["law"],
                                               step, sha(CONFIG), previous_digest)
        elapsed = float(raw["wall_seconds"])
        require(all(record[k] == v for k, v in expected.items())
                and record["sha256"] == sha(path) and record["likelihood_calls"] == int(raw["likelihood_calls"])
                and record["wall_seconds"] == elapsed and elapsed >= previous_time
                and abs(record["segment_wall_seconds"] - (elapsed - previous_time)) < 1e-6,
                "Formal checkpoint custody/telemetry mismatch")
        if previous is not None:
            compare_prefix(previous, raw)
        files[path.name], files[receipt.name] = record["sha256"], sha(receipt)
        previous, previous_digest, previous_time = raw, record["sha256"], elapsed
        frames.append(raw)
    raw = frames[-1]
    replayed = replay(raw, frames[:-1], body, cfg["proposal"], cfg["prior_bounds"], stamp["keys"], oracle)
    result = formal.formal_diagnostics({**raw, "branch": np.minimum(raw["branch"], 5)}, cfg, cfg)
    short = {**cfg["short"], "discard": gates["discard"], "min_crossings": gates["region_crossings_per_chain"]}
    detail = mixing(raw["theta"], raw["branch"], raw["accepted"], short, gates)
    require(detail["formal_gates_descriptive"] == result["gates"], "ACC branch changed diagnostic gates")
    result["branches"], result["regions"] = detail["branches"], detail["peak_frequency"]
    focus = metrics(raw, stamp["law"], gates["discard"], cfg["prior_bounds"])["accuracy"]
    acc_ok = (focus["acc_05_ess"] is not None and focus["acc_05_ess"] >= gates["ess_tail_min"]
              if stamp["law"] == "G" else
              focus["acc_025_mcse"] is not None and 0. < focus["acc_025_mcse"] <= cfg["acc_focus"]["p_mcse_cap"])
    passed = bool(result["passed"] and result["finite_parameter_mean_mcse"] and acc_ok)
    return dict(passed=passed, extend_eligible=bool(result["extend_eligible"] and not passed),
                formal_gates_passed=result["passed"], acc_precision_passed=bool(acc_ok),
                acc_focus=focus, result=result, replay=replayed, checkpoint_sha256=files,
                final_checkpoint_sha256=previous_digest, likelihood_calls=int(raw["likelihood_calls"]),
                exact_checkpoint_prefixes_verified=True, wall_seconds=float(raw["wall_seconds"]),
                budget_per_chain=n, retained_per_chain=n-gates["discard"])


def main():
    # Older ArviZ assumes Matplotlib styles are already available.
    from matplotlib.style import core  # noqa: F401
    import arviz as az

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--law", choices=LAWS, required=True)
    cli.add_argument("--method", choices=METHODS, default="D")
    cli.add_argument("--phase", choices=OPTIONS, required=True)
    cli.add_argument("--extend", action="store_true")
    args = cli.parse_args()
    started = perf_counter()
    cfg, streams, rev = runner.register()
    require(az.__version__ == cfg["runtime"]["diagnostics"].removeprefix("ArviZ "),
            "The registered ArviZ version is required")
    directory = args.out / args.method / args.phase / args.law
    path = directory / "registration.json"
    stamp = read(path)
    expected = runner.identity(cfg, rev, streams, args.method, args.phase, args.law)
    require(all(stamp[key] == value for key, value in expected.items()), "Run differs from frozen registration")
    proposal = cfg["proposals"][args.law]
    require(sha(proposal["path"]) == proposal["sha256"], "Proposal hash mismatch")
    body = read(Path(proposal["path"]))
    score = score_oracle(cfg, args.method, args.law)
    if args.phase == "short":
        require(not args.extend, "Short recovery has one fixed budget")
        result = short_audit(directory, cfg, stamp, body, score)
    else:
        result = formal_audit(directory, cfg, stamp, body, score, args.extend)
    record = dict(expected, **result, independent_replay_passed=True,
                  registration_sha256=sha(path), verifier_sha256=sha(__file__),
                  verification_wall_seconds=perf_counter()-started)
    if args.phase != "short" and not args.extend:
        atomic_json(directory / "first-budget-verification.json", record)
    atomic_json(directory / "independent-verification.json", record)
    print(json.dumps({k: record.get(k) for k in ("method", "phase", "law", "passed", "extend_eligible",
                                                "likelihood_calls", "wall_seconds")},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
