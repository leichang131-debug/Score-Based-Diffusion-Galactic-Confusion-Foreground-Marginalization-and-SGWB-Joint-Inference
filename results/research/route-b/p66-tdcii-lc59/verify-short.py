#!/usr/bin/env python3
"""Replay LC5.9 short-chain identities, checkpoint equality and mixing diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import arviz as az
import numpy as np
from scipy.special import expit

from sgwb_diffusion.inference.p6_diagnostics import diagnose
from sgwb_diffusion.inference.p66_evidence import stream_keys


PRIOR = Path("configs/research/route-b/tdcii-p6-matrix.json")
GATE = Path("configs/research/route-b/tdcii-p66-sampling.json")
FIELDS = {"q", "values", "logq", "draws", "actions", "local", "rng", "calls", "identity", "wall_seconds"}



def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def evaluate_identity(array, expected):
    identity = json.loads(str(array["identity"]))
    require(all(identity.get(key) == value for key, value in expected.items()),
            "Checkpoint target, proposal or stream identity differs")
    require(len(identity["initialization_keys"]) == len(identity["transition_keys"]) == 4,
            "Expected four seeded initializations and transitions")
    streams = [tuple(key) for k in ("initialization_keys", "transition_keys") for key in identity[k]]
    require(len(set(streams)) == 8, "Chain streams overlap")
    for field in ("proposal_sha256", "target_implementation_sha256", "observation_hash"):
        value = identity[field]
        require(len(value) == 64 and all(char in "0123456789abcdef" for char in value),
                f"Invalid identity field {field}")
    return identity


def verify_state(path, expected, steps, bounds, cuts):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == FIELDS, f"Wrong checkpoint fields in {path}")
        data = {key: archive[key] for key in archive.files}
    identity = evaluate_identity(data, expected)
    start = np.asarray(identity["starts"])
    draws, actions, local = (data[key] for key in ("draws", "actions", "local"))
    lower, upper = bounds.T
    require(draws.shape == (4, steps, 10) and actions.shape == local.shape == (4, steps),
            f"Wrong checkpoint shape or step count in {path}")
    require(start.shape == (4, 10) and np.isfinite(start).all() and
            np.all(start[:2, 9] < cuts[0]) and np.all(start[2:, 9] > cuts[1]),
            "Starts do not bracket the two registered frequency tails")
    require(np.isin(actions, (1, 2, 3)).all() and local.dtype == np.bool_,
            f"Wrong MH action encoding in {path}")
    require(draws.dtype == np.float64 and np.isfinite(draws).all() and
            np.all((draws > lower) & (draws < upper)), f"Invalid in-prior coordinates in {path}")
    previous = np.concatenate((start[:, None], draws[:, :-1]), axis=1)
    np.testing.assert_array_equal(draws[actions != 2], previous[actions != 2],
                                  err_msg=f"Rejected transition changed state in {path}")
    require(data["q"].shape == (4, 10) and
            data["values"].shape == data["logq"].shape == (4,) and
            all(np.isfinite(data[key]).all() for key in ("q", "values", "logq")),
            f"Invalid terminal state in {path}")
    np.testing.assert_array_equal(draws[:, -1], lower + (upper - lower) * expit(data["q"]),
                                  err_msg=f"Terminal state and physical coordinates differ in {path}")
    calls = json.loads(str(data["calls"]))
    outside = int(np.count_nonzero(actions == 3))
    require(calls["prior_boundary"] == outside and calls["full"] == 4 * (steps + 1) - outside,
            f"Call ledger disagrees with transitions in {path}")
    states = json.loads(str(data["rng"]))
    require(len(states) == 4 and len({json.dumps(row, sort_keys=True) for row in states}) == 4,
            f"Wrong saved RNG states in {path}")
    for state in states:
        rng = np.random.default_rng()
        rng.bit_generator.state = state
    wall = float(data["wall_seconds"])
    require(np.isfinite(wall) and wall >= 0, f"Invalid wall-clock counter in {path}")
    return data, identity


def same_checkpoint(continuous, split, resumed):
    for name in sorted(FIELDS - {"wall_seconds"}):
        np.testing.assert_array_equal(continuous[name], resumed[name],
                                      err_msg=f"Continuous versus resumed field {name}")
    prefix = split["draws"].shape[1]
    for name in ("draws", "actions", "local"):
        np.testing.assert_array_equal(split[name], continuous[name][:, :prefix],
                                      err_msg=f"Stopped prefix versus continuous field {name}")
        np.testing.assert_array_equal(split[name], resumed[name][:, :prefix],
                                      err_msg=f"Stopped prefix versus resumed field {name}")
    np.testing.assert_array_equal(split["identity"], resumed["identity"], err_msg="Prefix target identity")


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def dwell(binary):
    below, above = [], []
    path_changes = np.flatnonzero(binary[:-1] != binary[1:]) + 1
    starts = np.r_[0, path_changes]
    lengths = np.diff(np.r_[starts, len(binary)])
    for begin, length in zip(starts, lengths, strict=True):
        (below if binary[begin] else above).append(int(length))
    return {
        "below_count": int(binary.sum()), "above_or_equal_count": int((~binary).sum()),
        "downcrossings": int(np.count_nonzero(binary[1:] & ~binary[:-1])),
        "upcrossings": int(np.count_nonzero(~binary[1:] & binary[:-1])),
        "longest_below": max(below, default=0), "longest_above_or_equal": max(above, default=0),
    }


def regions(peak, cuts, local):
    result = {}
    for cut in cuts:
        event = peak < cut
        per_chain = [dwell(chain) for chain in event]
        changes = event[:, 1:] != event[:, :-1]
        crossing = changes.sum(axis=1).tolist()
        local_crossings = (changes & local[:, 1:]).sum(axis=1).tolist()
        global_crossings = (changes & ~local[:, 1:]).sum(axis=1).tolist()
        ess = mcse = None
        if np.any(event) and np.any(~event):
            values = event.astype(float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ess = finite_or_none(float(az.ess(values, method="mean")))
                mcse = finite_or_none(float(az.mcse(values, method="mean")))
        result[str(cut)] = dict(
            below_mass=float(event.mean()), below_ess=ess, below_mcse=mcse,
            above_or_equal_mass=float((~event).mean()), above_or_equal_ess=ess, above_or_equal_mcse=mcse,
            crossings_per_chain=crossing, local_crossings_per_chain=local_crossings,
            global_crossings_per_chain=global_crossings, per_chain=per_chain,
        )
    return result


def per_kernel(actions, local):
    branches = {}
    for label, mask in (("local", local), ("global", ~local)):
        denominator = int(mask.sum())
        numerator = int((mask & (actions == 2)).sum())
        rates = []
        for a, m in zip(actions, mask, strict=True):
            rates.append(float((a[m] == 2).mean()) if np.any(m) else None)
        branches[label] = dict(attempted=denominator, accepted=numerator,
                               rate=numerator / denominator if denominator else 0.,
                               per_chain_rate=rates)
    return branches


def replay_law(root, law, plan, plan_hash, bounds, implementation_hash):
    settings = plan["short_chain"]
    length, split, discard = (settings[key] for key in ("pilot_steps", "pilot_split", "pilot_discard"))
    origin = root / law
    supplement = plan["supplemental_short_chain"]
    cuts = supplement["lower_cut"], supplement["high_cut"]
    proposal = origin / "proposal.json"
    binding = dict(plan_sha256=plan_hash, law=law, proposal_sha256=digest(proposal))
    p = read(proposal)
    require(p["plan_sha256"] == plan_hash and p["law"] == law, "Proposal frozen target identity")
    expected = dict(
        **binding, target_implementation_sha256=implementation_hash,
        observation_hash=plan["laws"][law]["observation_hash"],
        initialization_keys=stream_keys(plan["streams"]["pilot"], "LC59-pilot-initialization", binding),
        transition_keys=stream_keys(plan["streams"]["pilot"], "LC59-pilot-transition", binding),
    )
    paths = {stage: origin / stage / "checkpoint.npz" for stage in ("continuous", "split", "resumed")}
    continuous, identity = verify_state(paths["continuous"], expected, length, bounds, cuts)
    stopped, _ = verify_state(paths["split"], expected, split, bounds, cuts)
    resumed, _ = verify_state(paths["resumed"], expected, length, bounds, cuts)
    same_checkpoint(continuous, stopped, resumed)

    raw = continuous["draws"]
    peak = raw[:, discard:, 9]
    local_rows = continuous["local"][:, discard:]
    by_region = regions(peak, settings["regions"], local_rows)
    kernels = per_kernel(continuous["actions"][:, discard:], local_rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        parameters = diagnose(raw, discard)
        tail5 = finite_or_none(float(az.ess(peak, method="quantile", prob=.05)))
        tail95 = finite_or_none(float(az.ess(peak, method="quantile", prob=.95)))
    cutoff_minima = {
        cuts[0]: settings["pilot_min_crossings_per_chain"],
        cuts[1]: supplement["high_cut_crossings_per_chain_min"],
    }
    crossing_ok = {str(cut): min(by_region[str(cut)]["crossings_per_chain"]) >= limit
                   for cut, limit in cutoff_minima.items()}
    tails_present = {str(cut): all(row["below_count"] > 0 and row["above_or_equal_count"] > 0
                                  for row in by_region[str(cut)]["per_chain"]) for cut in cuts}
    tails_finite = {str(cut): all(by_region[str(cut)][name] is not None
                                 for name in ("below_ess", "below_mcse")) for cut in cuts}
    formal = plan["formal_gates"]
    formal_snapshot = dict(
        rhat_rank=all(v is not None and v <= formal["rhat_rank_max"] for v in parameters["rhat_rank"]),
        ess_bulk=all(v is not None and v >= formal["ess_bulk_min"] for v in parameters["ess_bulk"]),
        ess_tail=all(v is not None and v >= formal["ess_tail_min"] for v in parameters["ess_tail"]),
        region_crossings=all(min(row["crossings_per_chain"]) >= formal["region_crossings_per_chain"]
                             for row in by_region.values()),
        region_ess=all(row["below_ess"] is not None and row["below_ess"] >= formal["region_ess_min"]
                       for row in by_region.values()),
        region_mcse=all(row["below_mcse"] is not None and row["below_mcse"] <= formal["region_mcse_max"]
                        for row in by_region.values()),
    )
    gate = dict(
        exact_recovery=True,
        local_acceptance=kernels["local"]["rate"] >= settings["pilot_min_local_acceptance"],
        global_acceptance=kernels["global"]["rate"] >= settings["pilot_min_global_acceptance"],
        peak_frequency_tails=crossing_ok, both_sides_nonempty=tails_present,
        end_cut_ess_mcse_finite=tails_finite,
    )
    passed = (all(gate[key] for key in ("exact_recovery", "local_acceptance", "global_acceptance"))
              and all(crossing_ok.values())
              and (not supplement["both_sides_require_nonempty_per_chain"] or all(tails_present.values()))
              and (not supplement["region_ess_mcse_required_finite_at_end_cuts"] or all(tails_finite.values())))
    return dict(
        pilot_passed=passed, law=law, scope="four chains sharing one projected likelihood target",
        gates=gate, checkpoint_sha256={key: digest(path) for key, path in paths.items()},
        compared_fields=sorted(FIELDS - {"wall_seconds"}), split_prefix_exact=True,
        checks=dict(steps_per_chain=length, split_at=split, discard=discard, retained_per_chain=length - discard),
        identity=identity, kernel_acceptance=kernels, parameters=parameters, peak_frequency_regions=by_region,
        formal_thresholds_on_pilot_descriptive=formal_snapshot,
        peak_frequency_quantile_ess={"lower_five_percent": tail5, "upper_five_percent": tail95},
        likelihood_calls=json.loads(str(continuous["calls"])),
        wall_seconds={"continuous": float(continuous["wall_seconds"]),
                      "stopped": float(stopped["wall_seconds"]), "resumed_total": float(resumed["wall_seconds"])},
    )


def verify(plan, path):
    plan, path = Path(plan), Path(path)
    frozen = read(plan)
    sampling = frozen["short_chain"]
    base_gates = read(GATE)
    for name in ("pilot_steps", "pilot_split", "pilot_discard", "pilot_min_local_acceptance",
                 "pilot_min_global_acceptance", "pilot_min_crossings_per_chain", "regions"):
        require(sampling[name] == base_gates[name], f"Pilot criterion changed: {name}")
    require(set(frozen["laws"]) == {"G", "P"}, "Both registered G and P targets required")
    require(frozen["formal_gates"]["chains"] == 4 and not frozen["formal_sampling_authorized"]
            and frozen["p66_long_chains_paused"], "Four exploratory chains only")
    every_stream = [value for value in frozen["streams"].values() if value is not None]
    require(len(set(every_stream)) == len(every_stream), "Predeclared RNG masters overlap")
    for file, sha in frozen["hashes"].items():
        require(digest(Path(file)) == sha, f"Incorrect preregistration dependency {file}")
    plan_hash = digest(plan)
    prior = read(PRIOR)["prior"]
    require(frozen["prior"] == prior, "Changed prior in code coordinates")
    bounds = np.asarray(prior["bounds_code"], dtype=float)
    implementation_hash = digest(plan.with_name("run-short.py"))
    reports = {law: replay_law(path, law, frozen, plan_hash, bounds, implementation_hash) for law in ("G", "P")}
    streams = [tuple(key) for item in reports.values() for field in ("initialization_keys", "transition_keys")
               for key in item["identity"][field]]
    require(len(set(streams)) == len(streams), "G and P pilot streams overlap")
    return dict(
        replay_passed=True, pilot_passed=all(row["pilot_passed"] for row in reports.values()),
        p66_long_chains_paused=True, formal_chain_executed=False, plan_sha256=plan_hash,
        arviz_version=az.__version__, likelihood_scope="two-day equal-arm five-bin projection",
        tested_tail_splits=[frozen["supplemental_short_chain"][key]
                            for key in ("lower_cut", "high_cut")], laws=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.plan, args.run), indent=2, sort_keys=True, allow_nan=False))
