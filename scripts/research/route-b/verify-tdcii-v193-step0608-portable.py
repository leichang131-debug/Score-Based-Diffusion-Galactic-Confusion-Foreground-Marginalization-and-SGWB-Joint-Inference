#!/usr/bin/env python3
"""Independently replay the A800 release on hosts with a different libm."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tdcii_item05_acc_replay import IndependentACCProposal


RELEASE = import_module("verify-tdcii-v193-step0608-release")
TRACE = RELEASE.CHAIN
MAX_ULP = 2
HASTINGS_ATOL = 1e-8


def uint64(values):
    return np.ascontiguousarray(values, dtype="<f8").view("<u8")


def max_ulp(actual, expected):
    """Both sequences are finite nonpositive logs, with equal sign bits."""
    if not (actual.shape == expected.shape and actual.dtype == expected.dtype
            and np.isfinite(actual).all() and np.array_equal(np.signbit(actual), np.signbit(expected))):
        raise ValueError("Acceptance variate changed sign, shape or floating type")
    a, b = uint64(actual), uint64(expected)
    return int((np.maximum(a, b) - np.minimum(a, b)).max(initial=0))


class PortableUniformAudit:
    """Recheck raw PCG64 draws and exact states; measure only libm roundoff in ULP."""

    def __init__(self):
        self.max_ulp_by_role = dict.fromkeys(TRACE.ROLES[1:], 0)
        self.log_values_compared = 0
        self.pcg64_acceptance_endpoints = 0

    def check_uniforms(self, binding, frames, trace):
        seeds = binding["seed_keys"]
        chains = trace["starts"].shape[0]
        TRACE.ensure(set(seeds) == set(TRACE.ROLES) and all(len(seeds[k]) == chains for k in TRACE.ROLES),
                     "Missing independent stream roles")
        TRACE.ensure(len({seed for role in TRACE.ROLES for seed in seeds[role]}) == chains * len(TRACE.ROLES),
                     "Coincident proposal or acceptance streams")
        for role, field in (("stage1", "log_u1"), ("stage2", "log_u2")):
            for chain, seed in enumerate(seeds[role]):
                pcg = np.random.PCG64(seed)
                begin = 0
                for step, frame in frames:
                    raw = pcg.random_raw(step - begin)
                    # NumPy's Generator.random uses the 53 most significant bits.
                    uniform = (raw >> np.uint64(11)).astype(np.float64) * 2**-53
                    rebuilt_log = np.log1p(-uniform)
                    stored = trace[field][chain, begin:step]
                    ulp = max_ulp(stored, rebuilt_log)
                    TRACE.ensure(ulp <= MAX_ULP, f"{role} acceptance log differs by {ulp} ULP")
                    self.max_ulp_by_role[role] = max(self.max_ulp_by_role[role], ulp)
                    self.log_values_compared += stored.size
                    states = json.loads(frame[f"{role}_rng_json"].item())
                    TRACE.ensure(len(states) == chains and states[chain] == pcg.state,
                                 f"{role} raw PCG64 state changed at step {step}")
                    self.pcg64_acceptance_endpoints += 1
                    begin = step
        for _, frame in frames:
            states = json.loads(frame["proposal_rng_json"].item())
            TRACE.ensure(len(states) == chains and all(state["bit_generator"] == "PCG64" for state in states),
                         "Invalid proposal PCG64 state")
        return len(TRACE.ROLES[1:]) * chains * len(frames)


def audit_proposals(root, protocol):
    """Replay each proposal branch, its Hastings term and exact PCG64 cursors."""
    settings = protocol["chains"]
    target = RELEASE.read(protocol["physical"]["target_config"])
    bounds = np.asarray(target["prior_bounds"], dtype=np.float64)
    result = {}
    for law in settings["laws"]:
        proposal_file = target["proposals"][law]
        TRACE.ensure(RELEASE.sha(proposal_file["path"]) == proposal_file["sha256"], "Frozen mixture changed")
        proposal = RELEASE.read(proposal_file["path"])
        reference = IndependentACCProposal(proposal, target["proposal"], bounds)
        for model in settings["target_ids"]:
            key = f"{model}-{law}"
            records = []
            for workers in settings["worker_modes"]:
                for path in sorted((root / "chains" / key / f"workers-{workers}").glob("worker-*/continuous.npz")):
                    if not (path.parent.parent.parent / "chains.json").is_file():
                        continue
                    raw = TRACE.read_trace(path)
                    prefix = TRACE.read_trace(path.with_name("checkpoint-00137.npz"))
                    TRACE.ensure(int(raw["next_step"]) == settings["steps"]
                                 and int(prefix["next_step"]) == settings["restart"],
                                 "Wrong proposal cursor or total steps")
                    binding = json.loads(raw["identity_json"].item())
                    prefix_state = json.loads(prefix["proposal_rng_json"].item())[0]
                    final_state = json.loads(raw["proposal_rng_json"].item())[0]
                    rng = np.random.Generator(np.random.PCG64(binding["seed_keys"]["proposal"][0]))
                    index = int(path.parent.name.removeprefix("worker-"))
                    np.testing.assert_array_equal(raw["starts"][0], proposal["start_logits"][index])
                    anchors = np.vstack((raw["starts"], raw["eta"][0, :-1]))
                    kinds, sampled = raw["branch"][0], raw["proposal_eta"][0]
                    worst_coord = 0.
                    for i, anchor in enumerate(anchors):
                        kind, point = reference.draw(anchor, rng)
                        TRACE.ensure(kind == kinds[i], f"Portable proposal branch changed at {path}/{i+1}")
                        worst_coord = max(worst_coord, float(np.max(np.abs(point - sampled[i]))))
                        if i + 1 == settings["restart"]:
                            TRACE.ensure(rng.bit_generator.state == prefix_state, "Step-137 proposal PCG64 state changed")
                    TRACE.ensure(rng.bit_generator.state == final_state, "Final proposal PCG64 state changed")
                    ratios = reference.ratios(anchors, sampled, kinds)
                    expected = raw["log_q_ratio"][0]
                    np.testing.assert_array_equal(np.isfinite(ratios), np.isfinite(expected))
                    finite = np.isfinite(expected)
                    worst_ratio = float(np.max(np.abs(ratios[finite]-expected[finite]), initial=0.))
                    TRACE.ensure(max(worst_coord, worst_ratio) <= HASTINGS_ATOL,
                                 f"Portable proposal or Hastings error exceeded the original threshold at {path}")
                    records.append({"worker": index, "workers": workers, "steps": len(anchors),
                                    "max_coordinate_error": worst_coord, "max_log_hastings_error": worst_ratio,
                                    "checkpoint_and_final_proposal_pcg64_exact": True})
            result[key] = records
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=RELEASE.PROTOCOL)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        RELEASE.verify_checksums(args.root)
    state = PortableUniformAudit()
    with patch.object(TRACE, "check_uniforms", new=state.check_uniforms):
        decision = RELEASE.resource_decision(args.root, args.protocol)
    canonical = args.root / "decision.json"
    match = decision == RELEASE.read(canonical) if canonical.is_file() else None
    if args.manifest:
        TRACE.ensure(match is True, "Portable science/resource decision differs from the published decision")
    report = {"scope": "Cross-platform replay; strict on-host original decision remains canonical",
              "portable_acceptance_ulp_gate": MAX_ULP, "max_acceptance_ulp_by_role": state.max_ulp_by_role,
              "acceptance_log_values_compared": state.log_values_compared,
              "acceptance_pcg64_endpoints_exact": state.pcg64_acceptance_endpoints,
              "proposal_replays": audit_proposals(args.root, RELEASE.read(args.protocol)),
              "published_decision_matched": match, "decision": decision}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
