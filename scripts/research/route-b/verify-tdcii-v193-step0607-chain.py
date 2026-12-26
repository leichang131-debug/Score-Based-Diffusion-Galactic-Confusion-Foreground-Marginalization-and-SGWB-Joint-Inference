#!/usr/bin/env python3
"""Check archived DA traces, stream custody and cached endpoint without sampler imports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HISTORY = (
    "eta", "target", "proxy", "proposal_eta", "proposal_target", "proposal_proxy",
    "log_q_ratio", "log_u1", "log_u2", "branch", "inside", "stage_one", "accepted",
)
ROLES = ("proposal", "stage1", "stage2")
CHECKPOINT = {
    *HISTORY, "starts", "start_target", "start_proxy", "identity_json", "cache_key",
    "counts_json", "timing_json", "next_step", *(f"{role}_rng_json" for role in ROLES),
}


def assert_equal(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.tobytes() != expected.tobytes()):
        raise ValueError(f"{label} differs from archived trace")


def ensure(condition, label):
    if not condition:
        raise ValueError(label)


def read_trace(archive):
    if isinstance(archive, (str, Path)):
        with np.load(archive, allow_pickle=False) as stream:
            return dict(stream)
    return archive


def check_schema(trace):
    ensure(set(trace) <= CHECKPOINT | {"checkpoint_write_seconds"}
           and CHECKPOINT <= set(trace), "Trace fields differ from fixed checkpoint schema")
    chains, dimension = trace["starts"].shape
    steps = int(trace["next_step"])
    ensure(chains > 0 and dimension > 0 and steps > 0, "Empty chain history")
    for field in HISTORY:
        width = (dimension,) if field in ("eta", "proposal_eta") else ()
        ensure(trace[field].shape == (chains, steps, *width), f"Trace shape changed for {field}")
    ensure(trace["start_target"].shape == trace["start_proxy"].shape == (chains,), "Invalid initial cache")
    for field in ("inside", "stage_one", "accepted"):
        ensure(trace[field].dtype == np.bool_, f"Proposal mask {field} is malformed")
    return chains, dimension, steps


def check_prefix(prefix, trace):
    chains, dimension, steps = check_schema(prefix)
    ensure(steps < int(trace["next_step"]) and (chains, dimension) == trace["starts"].shape,
           "Restart checkpoint is not a strict prefix")
    for field in ("identity_json", "starts", "start_target", "start_proxy"):
        assert_equal(prefix[field], trace[field], field)
    for field in HISTORY:
        assert_equal(prefix[field], trace[field][:, :steps], field)
    return steps


def check_cache(trace, binding, delayed):
    ensure(np.isfinite(trace["eta"]).all() and np.isfinite(trace["starts"]).all()
           and np.isfinite(trace["target"]).all() and np.isfinite(trace["start_target"]).all(),
           "Full target or retained parameter is nonfinite")
    proxies = (trace["start_proxy"], trace["proxy"])
    ensure(all(np.isfinite(x).all() if delayed else np.isnan(x).all() for x in proxies),
           "Retained proxy value invalid for sampler method")
    digest = sha256(binding.encode())
    for key in ("eta", "target", "proxy"):
        endpoint = trace[key][:, -1]
        digest.update(np.ascontiguousarray(endpoint, dtype="<f8").tobytes())
    ensure(digest.hexdigest() == trace["cache_key"].item(), "Endpoint cache fingerprint changed")


def check_ledger(trace, delayed, chain_count):
    supported = int(trace["inside"].sum())
    passes = int(trace["stage_one"].sum())
    moved = int(trace["accepted"].sum())
    proposals = trace["inside"].size
    expected = {
        "proposed": proposals, "prior_rejections": proposals - supported,
        "proxy_initial_calls": chain_count if delayed else 0,
        "proxy_proposal_calls": supported if delayed else 0,
        "full_initial_calls": chain_count, "full_proposal_calls": passes,
        "stage_one_passes": passes, "stage_one_rejections": supported - passes,
        "stage_two_rejections": passes - moved, "accepted": moved,
    }
    ensure(expected == json.loads(trace["counts_json"].item()), "Transition call ledger changed")
    ensure(all(np.isfinite(x) and x >= 0. for x in json.loads(trace["timing_json"].item()).values()),
           "Checkpoint times malformed")
    return expected


def check_uniforms(binding, frames, trace):
    streams = binding["seed_keys"]
    chains = trace["starts"].shape[0]
    ensure(set(streams) == set(ROLES) and all(len(streams[k]) == chains for k in ROLES),
           "Missing independent stream roles")
    all_seeds = [seed for role in ROLES for seed in streams[role]]
    ensure(len(set(all_seeds)) == len(all_seeds), "Coincident proposal or acceptance streams")
    for role, field in (("stage1", "log_u1"), ("stage2", "log_u2")):
        for chain, seed in enumerate(streams[role]):
            rng = np.random.Generator(np.random.PCG64(seed))
            offset = 0
            for step, frame in frames:
                uniforms = -np.log1p(-rng.random(step - offset))
                np.testing.assert_array_equal(
                    -uniforms, trace[field][chain, offset:step], err_msg=f"{role} uniform changed",
                )
                states = json.loads(frame[f"{role}_rng_json"].item())
                ensure(len(states) == chains and states[chain] == rng.bit_generator.state,
                       f"{role} RNG fingerprint differs at step {step}")
                offset = step
    # The saved proposal states are structurally valid. Model-specific proposal
    # replay regenerates actual candidates and verifies these cursor positions.
    for _, frame in frames:
        states = json.loads(frame["proposal_rng_json"].item())
        ensure(len(states) == chains and all(state["bit_generator"] == "PCG64" for state in states),
               "Invalid proposal RNG state")
    return 2 * chains * len(frames)


def check_transitions(trace, delayed):
    supported = trace["inside"]
    proxy_new = trace["proposal_proxy"]
    objective_new = trace["proposal_target"]
    q_ratio = trace["log_q_ratio"]
    ensure(np.isfinite(trace["proposal_eta"]).all() and
           (np.isfinite(q_ratio) | np.isneginf(q_ratio)).all(),
           "Invalid recorded proposal value")
    last_theta = np.concatenate((trace["starts"][:, None], trace["eta"][:, :-1]), axis=1)
    last_full = np.column_stack((trace["start_target"], trace["target"][:, :-1]))
    last_proxy = np.column_stack((trace["start_proxy"], trace["proxy"][:, :-1]))
    eval_proxy = supported & delayed
    ensure(np.isfinite(proxy_new[eval_proxy]).all() and np.isnan(proxy_new[~eval_proxy]).all(),
           "Proxy must be evaluated exactly on supported DA proposals")
    if delayed:
        delta_proxy = proxy_new[eval_proxy] - last_proxy[eval_proxy]
        log_gate_one = q_ratio[eval_proxy] + delta_proxy
        first = np.zeros_like(supported)
        first[eval_proxy] = (log_gate_one >= 0.) | (trace["log_u1"][eval_proxy] <= log_gate_one)
        correction = last_proxy[first] - proxy_new[first]
    else:
        first = supported
        correction = q_ratio[first]
    assert_equal(trace["stage_one"], first, "First-stage decision")
    ensure(np.isfinite(objective_new[first]).all() and np.isnan(objective_new[~first]).all(),
           "Full target must be evaluated only when stage one passes")
    posterior_delta = objective_new[first] - last_full[first]
    log_gate_two = posterior_delta + correction
    accepted = np.zeros_like(supported)
    accepted[first] = (log_gate_two >= 0.) | (trace["log_u2"][first] <= log_gate_two)
    assert_equal(trace["accepted"], accepted, "Second-stage decision")
    assert_equal(trace["eta"], np.where(accepted[..., None], trace["proposal_eta"], last_theta),
                 "Retained parameter across a rejection")
    assert_equal(trace["target"], np.where(accepted, objective_new, last_full),
                 "Retained full target across a rejection")
    assert_equal(trace["proxy"], np.where(accepted, proxy_new, last_proxy),
                 "Retained proxy across a rejection")


def verify_trace(archive, prefixes=()):
    """Recompute stored statistics without using the sampler, proxy or target implementation."""
    trace = read_trace(archive)
    chains, dimension, steps = check_schema(trace)
    binding = trace["identity_json"].item()
    settings = json.loads(binding)
    ensure(settings["schema"] == "fixed-delayed-acceptance-v1"
           and settings["sampler"] in ("delayed", "direct")
           and isinstance(settings["inputs"], dict) and settings["inputs"],
           "Missing immutable transition identity")
    delayed = settings["sampler"] == "delayed"
    frames = []
    for source in prefixes:
        prefix = read_trace(source)
        shard = check_prefix(prefix, trace)
        frames.append((shard, prefix))
    ensure(len(frames) == len({step for step, _ in frames}), "Duplicate checkpoint prefixes")
    frames = sorted(frames)
    frames.append((steps, trace))

    check_transitions(trace, delayed)
    for _, frame in frames:
        check_cache(frame, binding, delayed)
        counts = check_ledger(frame, delayed, chains)
    rng = check_uniforms(settings, frames, trace)
    return {
        "passed": True, "method": settings["sampler"], "dimension": dimension, "chains": chains,
        "steps": steps, "prefixes": [step for step, _ in frames[:-1]],
        "cached_endpoints_recomputed": len(frames), "checked_accept_rng_endpoints": rng,
        "all_transitions": chains * steps, "counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--prefix", type=Path, action="append", default=[])
    args = parser.parse_args()
    report = verify_trace(args.trace, args.prefix)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
