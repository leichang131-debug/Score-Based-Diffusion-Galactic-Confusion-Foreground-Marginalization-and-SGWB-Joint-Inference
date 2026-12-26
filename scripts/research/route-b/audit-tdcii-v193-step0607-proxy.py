#!/usr/bin/env python3
"""Verify physical proxy support, fixed-input fallback, and exact-target identity."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import logit

from tdcii_item05_target import Target
from tdcii_v193_step0607_proxy import CovarianceProxy


CONFIG = Path("configs/research/route-b/v193-step0607/protocol.json")
SCRIPTS = Path("scripts/research/route-b")
POINTS = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def register_panel(target, proposal, spec):
    dim = len(target.lower)
    edge = []
    for axis in range(dim):
        for prob in spec["uniform_in_prior_quantile"]:
            row = np.full(dim, spec["base_quantile"])
            row[axis] = prob
            edge.append(logit(row))
    with np.load(POINTS, allow_pickle=False) as ref:
        history = target.logits(ref["theta"])
    blocks = {
        "near_prior_edges": edge,
        "proposal_starts": proposal["start_logits"],
        "archived_nodes": history,
        "joint_stress": target.logits(np.array(spec["stress_physical"])),
    }
    return (np.concatenate([np.asarray(v) for v in blocks.values()]),
            {k: len(v) for k, v in blocks.items()})


def audit(protocol_path, policy):
    details = policy["physical"]
    configuration = read(details["target_config"])
    panel_spec = details["support_panel"]
    referee = runpy.run_path(str(SCRIPTS / "tdcii_item04_grid.py"))["independent_density"]()
    checked = {}
    for law in details["laws"]:
        target = Target(configuration, law)
        distribution = CovarianceProxy(target, details["proxy"])
        proposal = read(configuration["proposals"][law]["path"])
        points, sizes = register_panel(target, proposal, panel_spec)
        if not target.valid(points).all():
            bad = np.flatnonzero(~target.valid(points))
            raise ValueError(f"Registered interior panel contains out-of-support rows {bad.tolist()}")
        begin = perf_counter()
        surrogate = distribution.values(points)
        proxy_seconds = perf_counter() - begin
        begin = perf_counter()
        full = target.values(points)
        full_seconds = perf_counter() - begin
        independently = np.asarray([referee.at(point, target.y)[0, 1]
                                    for point in target.theta(points)])
        independently += target.log_prior_eta(points)
        target_gap = float(np.max(np.abs(full - independently)))
        if target_gap > panel_spec["target_witness_max_abs_nat"] or not np.isfinite(surrogate).all():
            raise ValueError(f"Physical support panel or independent B1 replay failed for {law}")
        support_queries = np.array([[np.nan] * len(target.lower), [1000.] * len(target.lower),
                                    [-1000.] * len(target.lower)])
        if target.valid(support_queries).any() or not np.isneginf(distribution.values(support_queries)).all():
            raise ValueError("Prior support and proxy support differ outside the registered chart")
        fallback_before = distribution.fallback_calls
        with patch.object(distribution, "_shortcut", side_effect=np.linalg.LinAlgError("injected failure")):
            guarded = distribution.values(points[-2:])
        expected = Target.log_prior_eta(points[-2:]) + details["proxy"]["fallback_log_likelihood"]
        np.testing.assert_array_equal(guarded, expected)
        if distribution.fallback_calls != fallback_before + 2 or not np.isfinite(guarded).all():
            raise ValueError("The forced supported proxy failure did not take the finite guard")
        with patch.object(distribution, "_shortcut", return_value=np.array([np.inf])):
            overflow_guard = distribution.values(points[-1:])
        np.testing.assert_array_equal(overflow_guard, expected[-1:])
        abs_difference = np.abs(surrogate - full)
        offset = 0
        discrepancies = {}
        for name, count in sizes.items():
            discrepancies[name] = float(np.max(abs_difference[offset:offset + count]))
            offset += count
        checked[law] = {
            "passed": True, "observation_sha256": target.observation_sha256,
            "panel_sizes": sizes, "supported_finite": len(points), "outside_exactly_rejected": len(support_queries),
            "guard_probes": 3, "guard_values": np.r_[guarded, overflow_guard].tolist(),
            "counter_before_injection": int(fallback_before),
            "complete_target_witness_max_abs_nat": target_gap,
            "proxy_minus_B1_abs_nat_by_region": discrepancies,
            "proxy_table_metadata": distribution.metadata,
            "timing_seconds": {"table_construction": distribution.build_seconds, "proxy_batch": proxy_seconds,
                               "complete_serial_batch": full_seconds},
        }
    return {
        "passed": True, "protocol_sha256": digest(protocol_path),
        "scope": "Public engineering probes only. No confirmation stream or sampling opened by this script.",
        "checked": checked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    for path, expected in protocol["pinned_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Pinned 06.0.7 input changed: {path}")
    results = audit(args.protocol, protocol)
    with args.out.open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
