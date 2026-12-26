#!/usr/bin/env python3
"""Enumerate fixed-target detailed balance and explicitly exercise invalid DA cases."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sgwb_diffusion.inference.fixed_delayed_acceptance import (
    assert_exact_restart,
    log_acceptance,
    sample_fixed,
)


DEFAULT_PROTOCOL = Path("configs/research/route-b/v193-step0607/protocol.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def transition(target, proxy, proposal, *, omit_hastings=False, second_proxy=None):
    if np.any((target > 0.) & (proxy <= 0.)):
        raise ValueError("Proxy has an extra support hole")
    log_p = np.log(target)
    log_s = np.log(proxy)
    correction = np.log(proposal.T) - np.log(proposal)
    if omit_hastings:
        correction = np.zeros_like(correction)
    gate_one = log_acceptance(log_s[None, :], log_s[:, None], correction)
    log_s_stage2 = log_s if second_proxy is None else np.log(second_proxy)
    gate_two = log_acceptance(log_p[None, :], log_p[:, None],
                              log_s_stage2[:, None] - log_s_stage2[None, :])
    matrix = proposal * np.exp(gate_one + gate_two)
    np.fill_diagonal(matrix, 0.)
    np.fill_diagonal(matrix, 1. - matrix.sum(axis=1))
    return matrix, gate_one, gate_two


def independent_oracle(target, proxy, proposal):
    """Direct products in probability coordinates, independent of log algebra."""
    n = len(target)
    matrix = np.zeros((n, n))
    for x in range(n):
        for y in range(n):
            if y != x:
                first = min(1., proxy[y] * proposal[y, x] / (proxy[x] * proposal[x, y]))
                second = min(1., target[y] * proxy[x] / (target[x] * proxy[y]))
                matrix[x, y] = proposal[x, y] * first * second
        matrix[x, x] = 1. - matrix[x].sum()
    return matrix


def errors(target, matrix):
    flux = target[:, None] * matrix
    return {
        "row_sum_max_abs": float(np.max(np.abs(1. - matrix.sum(axis=1)))),
        "detailed_balance_max_abs": float(np.max(np.abs(flux - flux.T))),
        "stationarity_max_abs": float(np.max(np.abs(target @ matrix - target))),
        "minimum_probability": float(np.min(matrix)),
    }


def expected_failure(call, reason):
    try:
        call()
    except (ValueError, FloatingPointError) as exc:
        if reason not in str(exc):
            raise
        return str(exc)
    raise AssertionError(f"Invalid delayed-acceptance input was not refused: {reason}")


def chain_fixtures(target, proxy, proposal, protocol_sha, root, role, split):
    n = len(target)
    starts = np.arange(n, dtype=float).reshape(n, 1)
    identities = {"enumerated_protocol_sha256": protocol_sha}
    local = np.random.SeedSequence([root, role]).generate_state(3 * n, dtype=np.uint64)
    streams = dict(zip(("proposal", "stage1", "stage2"), np.split(local, 3), strict=True))

    def inside(point):
        return ((point[:, 0] >= 0) & (point[:, 0] < n)
                & (point[:, 0] == np.floor(point[:, 0])))

    def propose(point, rng):
        x = int(point[0])
        y = rng.choice(n, p=proposal[x])
        return 0, np.array([y], dtype=float), np.log(proposal[y, x]) - np.log(proposal[x, y])

    def log_target(point):
        return np.log(target[point[:, 0].astype(int)])

    def log_proxy(point):
        return np.log(proxy[point[:, 0].astype(int)])

    with TemporaryDirectory(prefix="0607-discrete-") as directory:
        directory = Path(directory)
        paths = {tag: directory / f"{tag}.npz" for tag in ("natural", "prefix", "resumed", "identity",
                                                         "support", "changed", "numeric", "corrupt")}
        steps = split + 19
        same = sample_fixed(log_target, log_target, inside, propose, starts, streams, steps,
                            identities, paths["identity"])
        if not np.all(same["accepted"][same["stage_one"]]):
            raise AssertionError("Second stage rejected when proxy and target matched exactly")
        normal = sample_fixed(log_target, log_proxy, inside, propose, starts, streams, steps,
                              identities, paths["natural"])
        sample_fixed(log_target, log_proxy, inside, propose, starts, streams, split,
                     identities, paths["prefix"])
        resumed = sample_fixed(log_target, log_proxy, inside, propose, starts, streams, steps,
                               identities, paths["resumed"], restart=paths["prefix"])
        replay = assert_exact_restart(normal, resumed)
        mismatch = expected_failure(
            lambda: sample_fixed(log_target, log_proxy, inside, propose, starts, streams, steps,
                                 {"changed_binding": protocol_sha}, paths["changed"], restart=paths["prefix"]),
            "identity mismatch",
        )

        def hole(point):
            values = log_proxy(point)
            values[point[:, 0] == 1.] = -np.inf
            return values

        support = expected_failure(
            lambda: sample_fixed(log_target, hole, inside, propose, starts, streams, 2,
                                 identities, paths["support"]),
            "invalid value within registered support",
        )

        def invalid(point):
            return np.full(len(point), np.nan)

        bad_value = expected_failure(
            lambda: sample_fixed(invalid, log_proxy, inside, propose, starts, streams, 2,
                                 identities, paths["numeric"]),
            "invalid value within registered support",
        )
        if any(paths[k].exists() for k in ("support", "changed", "numeric")):
            raise AssertionError("Invalid runs left a checkpoint")

        return {
            "steps": steps,
            "restart_at": split,
            "exact_checkpoint_replay": replay,
            "identity_proxy_stage_one_passes": int(same["stage_one"].sum()),
            "identity_proxy_stage_two_rejections": int(np.count_nonzero(same["stage_one"] & ~same["accepted"])),
            "support_hole_engine_rejection": support,
            "target_numeric_failure_rejection": bad_value,
            "changed_binding_restart_rejection": mismatch,
        }


def verify(protocol_path):
    protocol = json.loads(protocol_path.read_text())
    design = protocol["finite"]
    target = np.asarray(design["target"], dtype=float)
    proxy = np.asarray(design["proxy"], dtype=float)
    proposal = np.asarray(design["proposal"], dtype=float)
    row_gate = design["row_sum_max_abs"]
    flow_gate = design["probability_flow_max_abs"]
    if target.shape != proxy.shape or proposal.shape != (len(target), len(target)):
        raise ValueError("Frozen finite fixture dimensions differ")
    if (np.min(target) <= 0. or np.min(proxy) <= 0. or np.min(proposal) <= 0.
            or abs(target.sum() - 1.) > row_gate or abs(proxy.sum() - 1.) > row_gate
            or np.max(np.abs(proposal.sum(axis=1) - 1.)) > row_gate
            or np.allclose(proposal, proposal.T)):
        raise ValueError("Expected a normalized, positive asymmetric finite fixture")

    matrix, one, two = transition(target, proxy, proposal)
    independent = independent_oracle(target, proxy, proposal)
    discrepancy = float(np.max(np.abs(matrix - independent)))
    metrics = errors(target, matrix)
    if (metrics["row_sum_max_abs"] > row_gate or metrics["minimum_probability"] < 0.
            or max(metrics["detailed_balance_max_abs"], metrics["stationarity_max_abs"],
                   discrepancy) > flow_gate):
        raise AssertionError("Correct delayed acceptance failed its finite-state gate")

    identity_matrix, _, identical_second = transition(target, target, proposal)
    direct = independent_oracle(target, target, proposal)
    identity_gap = float(np.max(np.abs(identity_matrix - direct)))
    same_gap = float(np.max(np.abs(identical_second)))
    direct_metrics = errors(target, direct)
    if (identity_gap > flow_gate or same_gap > flow_gate
            or direct_metrics["row_sum_max_abs"] > row_gate
            or max(direct_metrics["detailed_balance_max_abs"],
                   direct_metrics["stationarity_max_abs"]) > flow_gate):
        raise AssertionError("Target-as-proxy second step is not an identity")

    missing = errors(target, transition(target, proxy, proposal, omit_hastings=True)[0])
    swapped = errors(target, transition(target, proxy, proposal,
                                         second_proxy=proxy[design["stage_two_swapped_indices"]])[0])
    if min(missing["detailed_balance_max_abs"], swapped["detailed_balance_max_abs"]) <= flow_gate:
        raise AssertionError("Invalid Hastings or swapped stage-2 weights escaped")
    support_hole = proxy.copy()
    support_hole[1] = 0.
    rejection = expected_failure(lambda: transition(target, support_hole, proposal), "extra support hole")
    sha = digest(protocol_path)
    random = protocol["development_randomness"]
    injected = chain_fixtures(target, proxy, proposal, sha, random["root"],
                              random["roles"]["finite"], protocol["physical"]["short"]["split"])
    return {
        "passed": True,
        "scope": "Four finite states, an explicitly asymmetric proposal and frozen positive weight vectors",
        "protocol_sha256": sha,
        "row_sum_limit": row_gate,
        "probability_flow_limit": flow_gate,
        "detailed_balance": metrics,
        "independent_transition_discrepancy": discrepancy,
        "transition_matrix": matrix.tolist(),
        "independent_transition_matrix": independent.tolist(),
        "stage_one_probability": np.exp(one).tolist(),
        "stage_two_probability": np.exp(two).tolist(),
        "identity_stage_two_log_acceptance_max_abs": same_gap,
        "identity_vs_direct_mh_max_abs": identity_gap,
        "direct_mh": direct_metrics,
        "direct_transition_matrix": direct.tolist(),
        "negative_controls": {"missing_hastings": missing, "swapped_stage2_proxy_weights": swapped,
                              "support_hole_refusal": rejection},
        "sampler_engine": injected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    decision = verify(args.protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(decision, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
