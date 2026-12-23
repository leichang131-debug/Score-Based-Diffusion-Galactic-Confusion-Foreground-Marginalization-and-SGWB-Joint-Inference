#!/usr/bin/env python3
"""Independently verify the frozen production draws for v1.9.1 item 05."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np

from tdcii_item05_audit import (
    LAWS, TRAJECTORY, IndependentMixture, check_shapes, digest, finite,
    independent_score, load_arrays, mixing, replay_path, require,
)


CUTS = [-2.95, -2.8, -2.5]
PAUSES = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
ORIGINAL_GATES = dict(
    chains=4, discard=256, ess_bulk_min=400, ess_tail_min=200, first_steps=12288,
    limit_steps=24576, region_crossings_per_chain=8, region_ess_min=200,
    region_mcse_max=.05, rhat_rank_max=1.01,
)
ORIGINAL_EXTENSION = dict(
    first_steps=12288, last_steps=24576, rhat_max=1.05, bulk_ess_min=150,
    tail_and_regional_ess_min=100, crossings_min_all_cuts=8,
    require_unchanged_target_and_proposal_and_verified_prefix=True,
)


def read(path):
    return json.loads(Path(path).read_text())


def protocol(config_path):
    """Require the same target, proposal and cutoffs that the pilot qualified."""
    cfg = read(config_path)
    pilot_path = Path(cfg["item05_pilot_config"])
    pilot = read(pilot_path)
    for key in ("formal_gates", "proposal", "proposals", "sampling", "prior", "prior_bounds", "parameter_order",
                "seed", "positions", "observation_path", "observation_sha256", "observation_center",
                "observation_pair"):
        require(cfg[key] == pilot[key], f"Formal registration changed {key}")
    require(cfg["formal_gates"] == ORIGINAL_GATES
            and cfg["extension"] == pilot["formal_extension"] == ORIGINAL_EXTENSION
            and pilot["short"]["cuts"] == cfg["peak_frequency_cuts"] == CUTS and cfg["sampling"] == PAUSES,
            "Original formal or extension thresholds changed")
    required_stages = tuple(range(1536, ORIGINAL_GATES["first_steps"] + 1, 1536))
    require(tuple(cfg["checkpoint_steps"]) == required_stages, "Unregistered checkpoint schedule")
    expected = pilot["new_formal_reserved"]
    streams = cfg["streams"]
    require(streams["production_master"] == expected["production"]
            and streams["confirmation_1_reserved"] == expected["confirmation_1"]
            and streams["confirmation_2_reserved"] == expected["confirmation_2"]
            and not cfg["confirmation_streams_opened"],
            "Formal or confirmation namespace changed")
    derived = {
        law: [int(np.random.SeedSequence([streams["production_master"], j, i])
                  .generate_state(1, dtype=np.uint64)[0]) for i in range(4)]
        for j,law in enumerate(LAWS)
    }
    require(cfg["production_seeds"] == derived, "Production seeds do not derive from the authorized master")
    new = [seed for law in LAWS for seed in derived[law]]
    used = {seed for group in pilot["pilot_seeds"].values() for seed in group}
    used.update(pilot["fit_seeds"].values())
    used.update(pilot["historical_reserved"])
    used.update(expected.values())
    require(all(type(seed) is int and seed > 0 for seed in new)
            and len(new) == len(set(new)) == 8 and not set(new) & used
            and all(len(cfg["production_seeds"][law]) == 4 for law in LAWS),
            "Production must use eight independent preregistered streams")
    # The formal registration binds the entire qualified input set.
    for name, checksum in pilot["pinned_sha256"].items():
        require(digest(name) == checksum, f"Qualified dependency changed: {name}")
    for name, checksum in cfg.get("pinned_sha256", {}).items():
        require(digest(name) == checksum, f"Formal dependency changed: {name}")
    for spec in cfg["proposals"].values():
        require(digest(spec["path"]) == spec["sha256"], "Frozen proposal changed")
    return cfg, pilot


def read_checkpoint(root, step, law, cfg, protocol_sha, previous):
    stem = f"checkpoint-{step:05d}"
    path, info_path = (root / f"{stem}{suffix}" for suffix in (".npz", ".json"))
    status = read(info_path)
    prior_sha = previous["sha256"] if previous is not None else None
    proposal_sha = cfg["proposals"][law]["sha256"]
    require(status["step"] == step and status["law"] == law
            and status["sha256"] == digest(path) and status["prefix_sha256"] == prior_sha
            and status["protocol_sha256"] == protocol_sha and status["proposal_sha256"] == proposal_sha
            and not status["confirmation_streams_opened"],
            f"{law} {step} checkpoint receipt does not bind its declared prefix and target")
    raw = load_arrays(path)
    check_shapes(raw, step, f"{law} {step}")
    require(status["likelihood_calls"] == int(raw["likelihood_calls"])
            and status["wall_seconds"] == float(raw["wall_seconds"]), "Checkpoint telemetry and data differ")
    previous_wall = previous["wall_seconds"] if previous is not None else 0.
    for field in ("wall_seconds", "segment_wall_seconds", "peak_rss_gib"):
        require(np.isfinite(status[field]) and status[field] >= 0, f"Invalid measured {field}")
    require(status["wall_seconds"] >= previous_wall
            and abs(status["wall_seconds"] - previous_wall - status["segment_wall_seconds"]) < 1e-6,
            "Segment time does not sum to cumulative sampling wall time")
    status["archive_name"] = path.name
    status["receipt_sha256"] = digest(info_path)
    return raw, status


def verify_prefixes(out, law, cfg, pilot, protocol_sha):
    """Check that every archived checkpoint is an exact prefix of the final chain."""
    checkpoints = {}
    previous = None
    raw = None
    starting = None
    for step in cfg["checkpoint_steps"]:
        frame, status = read_checkpoint(out / law, step, law, cfg, protocol_sha, previous)
        if raw is not None:
            require(frame.keys() == raw.keys(), f"{law} changed the checkpoint field set")
            for key in TRAJECTORY:
                np.testing.assert_array_equal(raw[key], frame[key][:, :previous["step"]],
                                              err_msg=f"{law} {step} changed archived prefix {key}")
            for key in ("starts", "start_target"):
                np.testing.assert_array_equal(raw[key], frame[key],
                                              err_msg=f"{law} restarted from different {key}")
        else:
            starting = frame
        raw = frame
        checkpoints[step] = status
        previous = status
    proposal = read(cfg["proposals"][law]["path"])
    expected_starts = proposal.get("starts", proposal.get("start_logits"))
    require(expected_starts is not None, f"{law} missing frozen starts")
    np.testing.assert_array_equal(raw["starts"], expected_starts)
    reference = IndependentMixture(proposal["tail_mixture"], cfg["proposal"], pilot["prior_bounds"])
    theta = reference.transform(raw["proposal_eta"])
    valid = np.all((theta > reference.lower) & (theta < reference.upper), axis=-1)
    for step, custody in checkpoints.items():
        require(custody["likelihood_calls"] == 4+np.count_nonzero(valid[:, :step]),
                f"{law} {step} cumulative likelihood call count is inconsistent")
    return raw, starting, checkpoints, reference


class CheckpointReplay(IndependentMixture):
    """Inspect RNG state at each restart boundary during one independent replay."""

    def __init__(self, proposal, design, bounds, nsteps, expected_states):
        super().__init__(proposal, design, bounds)
        self.nsteps = nsteps
        self.expected_states = expected_states
        self.moves_seen = 0
        self.states_matched = 0

    def draw(self, eta, rng):
        chain, previous = divmod(self.moves_seen, self.nsteps)
        if previous in self.expected_states:
            require(rng.bit_generator.state == self.expected_states[previous][chain],
                    f"Restart RNG state differs at completed step {previous}, chain {chain+1}")
            self.states_matched += 1
        self.moves_seen += 1
        return super().draw(eta, rng)


def extreme(values, mode, names=None):
    if any(value is None for value in values):
        return dict(value=None, member=None)
    index = int(mode(range(len(values)), key=values.__getitem__))
    return dict(value=values[index], member=names[index] if names is not None else index)


def limit(value, predicate):
    return value is not None and bool(predicate(value))


def formal_diagnostics(raw, cfg, pilot):
    """Apply formal cutoffs separately from pilot diagnostics and focus checks."""
    gates = cfg["formal_gates"]
    short = {**pilot["short"], "discard": gates["discard"],
             "min_crossings": gates["region_crossings_per_chain"]}
    stats = mixing(raw["theta"], raw["branch"], raw["accepted"], short, gates)
    diagnostics = stats["diagnostics"]
    regions = stats["peak_frequency"]
    names = pilot["parameter_order"]
    propagation = {
        "rhat": extreme(diagnostics["rhat_rank"], max, names),
        "bulk": extreme(diagnostics["ess_bulk"], min, names),
        "tail": extreme(diagnostics["ess_tail"], min, names),
        "regional_ess": extreme([r["indicator_ess"] for r in regions.values()], min, list(regions)),
        "regional_mcse": extreme([r["indicator_mcse"] for r in regions.values()], max, list(regions)),
    }
    form = dict(stats["formal_gates_descriptive"])
    accepted = all(form.values())
    finite_parameter_mean_mcse = all(x is not None for x in diagnostics["mean_mcse"])
    ext = cfg["extension"]
    extension = {
        "first_budget": int(raw["next_step"]) == ext["first_steps"],
        "not_yet_passed": not accepted,
        "all_crossings": all(min(r["crossing_counts"]) >= ext["crossings_min_all_cuts"]
                             for r in regions.values()),
        "rank_rhat": limit(propagation["rhat"]["value"], lambda x: x <= ext["rhat_max"]),
        "bulk_ess": limit(propagation["bulk"]["value"], lambda x: x >= ext["bulk_ess_min"]),
        "tail_ess": limit(propagation["tail"]["value"], lambda x: x >= ext["tail_and_regional_ess_min"]),
        "regional_ess": limit(propagation["regional_ess"]["value"],
                              lambda x: x >= ext["tail_and_regional_ess_min"]),
        "numerics_and_prefix_verified": finite_parameter_mean_mcse,
    }
    costs = float(raw["wall_seconds"])/3600
    rates = {kind+"_per_hour": bound["value"]/costs if costs and bound["value"] is not None else None
             for kind,bound in propagation.items() if kind in ("bulk","tail")}
    return dict(
        passed=accepted, gates=form, extend_eligible=all(extension.values()),
        extension_gates=extension, extrema=propagation, parameter_order=names,
        finite_parameter_mean_mcse=finite_parameter_mean_mcse,
        diagnostics=diagnostics, regions=regions, branches=stats["branches"],
        half_chains=stats["half_chains"], retained_per_chain=stats["retained_per_chain"],
        per_chain_tail_ess=stats["per_chain_tail_ess_descriptive"],
        per_chain_half_tail_ess=stats["per_chain_half_tail_ess_descriptive"],
        per_chain_peak_frequency_quantile_ess=stats["per_chain_peak_frequency_quantile_ess_descriptive"],
        peak_frequency_quantile_ess=stats["peak_frequency_quantile_ess"],
        lowest_effective_parameter_throughput=rates,
    )


def focus_on_p(record, raw, discard):
    """Follow the historical P1 second-half and P4 tail issues without fresh gates."""
    import arviz as az
    names = record["parameter_order"]
    draws = raw["theta"][:, discard:]
    tail4 = record["per_chain_tail_ess"][3]
    focal = {"chain_1_global_acceptance": record["half_chains"][0],
             "chain_4_global_acceptance": record["half_chains"][3],
             "chain_4_tail_ess_by_parameter": dict(zip(names,tail4,strict=True)),
             "chain_4_lowest_parameter_tail_ess": extreme(tail4,min,names),
             "chain_4_peak_frequency_5_95_ess": record["per_chain_peak_frequency_quantile_ess"][3]}
    per_half = record["per_chain_half_tail_ess"][3]
    focal["chain_4_lowest_parameter_tail_ess_by_half"] = {
        half: extreme(values,min,names) for half,values in per_half.items()}
    count = len(draws[3])
    halves = {"first": draws[3,:count//2,9], "second": draws[3,count//2:,9]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        focal["chain_4_peak_frequency_5_95_ess_by_half"] = {
            name: {str(q): finite(az.ess(peak,method="quantile",prob=q)) for q in (.05,.95)}
            for name,peak in halves.items()}
    for index in (0,3):
        retained_slice = slice(discard,None)
        branch = raw["branch"][index,retained_slice]
        accepted = raw["accepted"][index,retained_slice]
        updates = (branch == 0) & accepted
        positions = np.flatnonzero(updates)
        longest = np.diff(np.r_[-1,positions,len(updates)]).max()-1
        focal[f"chain_{index+1}_longest_steps_without_global_acceptance"] = int(longest)
    return focal


def verify_law(out, law, cfg, pilot, protocol_sha, score_eta):
    expected = {f"checkpoint-{step:05d}.{suffix}"
                for step in cfg["checkpoint_steps"] for suffix in ("npz","json")}
    found = {path.name for path in (out/law).glob("checkpoint-*")}
    require(found == expected, f"{law} has unexpected or missing registered checkpoints")
    registration_path = out/law/"registration.json"
    registration = read(registration_path)
    require(registration["law"] == law and registration["protocol_sha256"] == protocol_sha
            and registration["proposal_sha256"] == cfg["proposals"][law]["sha256"]
            and registration["observation_sha256"] == pilot["observation_sha256"][law]
            and registration["transition_keys"] == cfg["production_seeds"][law]
            and registration["seed"] == pilot["seed"] and registration["sampling"] == PAUSES
            and not registration["confirmation_streams_opened"]
            and registration["first_budget_steps"] == cfg["formal_gates"]["first_steps"]
            and registration["device"] == cfg["runtime"]["device"] and registration["gpu_memory_bytes"] == 0
            and all(isinstance(registration[k],str) and registration[k]
                    for k in ("host","python","numpy","protocol_commit")),
            f"{law} registration identity mismatch")
    raw, first, checkpoints, initial = verify_prefixes(out, law, cfg, pilot, protocol_sha)
    steps = cfg["checkpoint_steps"]
    # Load only restart RNG states after checking the bytes of every prefix.
    states = {}
    for step in steps[1:-1]:
        with np.load(out/law/checkpoints[step]["archive_name"], allow_pickle=False) as frame:
            states[step] = json.loads(str(frame["rng_json"]))
    ref = CheckpointReplay(
        read(cfg["proposals"][law]["path"])["tail_mixture"], cfg["proposal"], pilot["prior_bounds"],
        steps[-1], states,
    )
    # IndependentMixture construction in the prefix audit verifies the entire prior chart.
    np.testing.assert_array_equal(initial.lower,ref.lower)
    replay = replay_path(raw,first,ref,cfg["production_seeds"][law],steps[0],score_eta,law)
    require(ref.moves_seen == 4*steps[-1] and ref.states_matched == 4*len(states),
            f"{law} did not replay every archived RNG state")
    replay["all_checkpoint_rng_chain_states_verified"] = ref.states_matched+8
    # Check additional retained likelihood values at restart states, beyond branch witnesses.
    at_restart = [step-1 for step in steps[1:-1]]
    observed = raw["target"][:,at_restart].ravel()
    expected = score_eta(law,raw["eta"][:,at_restart].reshape(-1,10))
    require(np.isfinite(expected).all(), f"{law} nonfinite checkpoint target")
    gap = float(np.max(abs(observed-expected))) if len(observed) else 0.
    require(gap <= 1e-8, f"{law} mismatch in intermediate checkpoint likelihoods")
    replay["additional_restart_target_witnesses"] = len(observed)
    replay["additional_restart_target_max_error_nat"] = gap
    result = formal_diagnostics(raw,cfg,pilot)
    if law == "P":
        result["focal_p_diagnostics"] = focus_on_p(result,raw,cfg["formal_gates"]["discard"])
    result.update(
        replay=replay, exact_checkpoint_prefixes_verified=True, checkpoint_receipts=checkpoints,
        proposal_sha256=cfg["proposals"][law]["sha256"], observation_sha256=pilot["observation_sha256"][law],
        final_checkpoint_sha256=checkpoints[steps[-1]]["sha256"], likelihood_calls=int(raw["likelihood_calls"]),
        wall_seconds=float(raw["wall_seconds"]), peak_rss_gib=max(x["peak_rss_gib"] for x in checkpoints.values()),
        production_seeds=cfg["production_seeds"][law], first_budget_steps=steps[-1],
        registration_sha256=digest(registration_path), protocol_commit=registration["protocol_commit"],
        numeric_environment={
            k:registration[k] for k in ("host","python","numpy","device","gpu_memory_bytes")
        },
    )
    return result


def verify(out, config_path):
    from matplotlib.style import core
    import arviz as az

    begun = perf_counter()
    out, config_path = Path(out), Path(config_path)
    cfg, pilot = protocol(config_path)
    protocol_sha = digest(config_path)
    require(az.__version__ == "0.21.0", "Formal diagnostics require ArviZ 0.21.0")
    score_eta = independent_score(pilot)
    require(not list(out.glob("checkpoint-*")), "Unexpected checkpoint at production root")
    results = {law:verify_law(out,law,cfg,pilot,protocol_sha,score_eta) for law in LAWS}
    require(results["G"]["numeric_environment"] == results["P"]["numeric_environment"]
            and results["G"]["protocol_commit"] == results["P"]["protocol_commit"],
            "G/P were not run on the same registered host and numeric runtime")
    passed = all(record["passed"] for record in results.values())
    return dict(
        protocol_sha256=protocol_sha, short_configuration_sha256=digest(cfg["item05_pilot_config"]),
        verifier_sha256=digest(Path(__file__)),
        replay_helper_sha256=digest(Path(replay_path.__code__.co_filename)),
        diagnostics_helper_sha256=digest(__import__("sgwb_diffusion.inference.p6_diagnostics",
                                                    fromlist=["diagnose"]).__file__),
        arviz_version=az.__version__, independent_replay_passed=True,
        scope="v1.9.1 item 05 first production budget",
        formal_first_budget_passed=passed, eligible_for_confirmation_registration=passed,
        confirmation_streams_opened=False, confirmation_streams_reserved={
            key: value for key,value in cfg["streams"].items() if key.startswith("confirmation")
        },
        laws=results, sampling=cfg["sampling"], independent_verification_wall_seconds=perf_counter()-begun,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = verify(args.out,args.config)
    payload = json.dumps(result,allow_nan=False,indent=2)+"\n"
    if args.receipt is not None:
        with args.receipt.open("x") as handle:
            handle.write(payload)
    else:
        print(payload,end="")


if __name__ == "__main__":
    main()
