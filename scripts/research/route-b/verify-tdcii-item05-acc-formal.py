#!/usr/bin/env python3
"""Independently replay the registered ACC-aware Item 05 formal chains."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_item05_acc_replay import ACC_BRANCH, BRANCH_NAMES, IndependentACCProposal, check_shapes, mixing
from tdcii_item05_acc_screen import metrics
from tdcii_item05_audit import LAWS, TRAJECTORY, digest, independent_score, load_arrays, numeric_gap, replay_path, require

ORIGINAL = import_module("verify-tdcii-item05-formal")
PREVIOUS_CONFIRMATION = Path("configs/research/route-b/tdcii-v191-step05-confirmations.json")
DEFAULT_OUT = Path("results/research/route-b/v191-step05-acc-formal")


class CheckpointReplay(IndependentACCProposal):
    """Check all saved intermediate PCG64 states within the independent replay."""

    def __init__(self, proposal, design, bounds, final_step, history):
        super().__init__(proposal, design, bounds)
        self.final_step = final_step
        self.history = history
        self.draws_seen = 0
        self.states_matched = 0

    def draw(self, eta, rng):
        chain, step = divmod(self.draws_seen, self.final_step)
        if step in self.history:
            require(rng.bit_generator.state == self.history[step][chain],
                    f"Chain {chain+1} RNG differs at checkpoint {step}")
            self.states_matched += 1
        self.draws_seen += 1
        return super().draw(eta, rng)


def read_checkpoint(directory, step, law, protocol_sha, proposal_sha, previous):
    stem = f"checkpoint-{step:05d}"
    path, receipt = directory/f"{stem}.npz", directory/f"{stem}.json"
    status = ORIGINAL.read(receipt)
    require(status["step"] == step and status["law"] == law and digest(path) == status["sha256"]
            and status["prefix_sha256"] == (previous["sha256"] if previous else None)
            and status["proposal_sha256"] == proposal_sha and status["protocol_sha256"] == protocol_sha
            and not status["confirmation_streams_opened"], f"{law} checkpoint {step} custody failed")
    raw = load_arrays(path)
    check_shapes(raw, step, f"{law} checkpoint {step}")
    require(int(raw["likelihood_calls"]) == status["likelihood_calls"]
            and float(raw["wall_seconds"]) == status["wall_seconds"],
            f"{law} checkpoint {step} telemetry differs")
    previous_wall = previous["wall_seconds"] if previous else 0.
    require(all(np.isfinite(status[k]) and status[k] >= 0.
                for k in ("wall_seconds", "segment_wall_seconds", "peak_rss_gib"))
            and status["wall_seconds"] >= previous_wall
            and abs(status["wall_seconds"] - previous_wall - status["segment_wall_seconds"]) < 1e-6,
            f"{law} checkpoint {step} has invalid sampling time")
    status.update(archive_name=path.name, receipt_sha256=digest(receipt))
    return raw, status


def read_chain(directory, law, cfg, protocol_sha, proposal_sha):
    steps = cfg["checkpoint_steps"]
    names = {f"checkpoint-{step:05d}.{suffix}" for step in steps for suffix in ("npz", "json")}
    require({path.name for path in directory.glob("checkpoint-*")} == names,
            f"{law} has missing or unregistered checkpoints")
    previous = None
    statuses, states = {}, {}
    first = raw = None
    for step in steps:
        frame, status = read_checkpoint(directory, step, law, protocol_sha, proposal_sha, previous)
        if raw is None:
            first = frame
        else:
            require(frame.keys() == raw.keys(), f"{law} checkpoint {step} changed field set")
            for key in TRAJECTORY:
                np.testing.assert_array_equal(frame[key][:, :previous["step"]], raw[key],
                                              err_msg=f"{law} checkpoint {step} changed {key} prefix")
            for key in ("starts", "start_target"):
                np.testing.assert_array_equal(frame[key], raw[key],
                                              err_msg=f"{law} checkpoint {step} changed {key}")
        if step in steps[1:-1]:
            states[step] = json.loads(str(frame["rng_json"]))
            require(len(states[step]) == 4, f"{law} checkpoint {step} lacks a chain RNG state")
        statuses[step] = status
        raw, previous = frame, status
    return raw, first, statuses, states


def replay_chain(raw, first, statuses, states, proposal, cfg, base, law, score):
    steps = cfg["checkpoint_steps"]
    np.testing.assert_array_equal(raw["starts"], proposal["start_logits"])
    ref = CheckpointReplay(proposal, cfg["proposal"], base["prior_bounds"], steps[-1], states)
    candidates = ref.transform(raw["proposal_eta"])
    valid = np.all((candidates > ref.lower) & (candidates < ref.upper), axis=-1)
    for step, status in statuses.items():
        require(status["likelihood_calls"] == 4 + np.count_nonzero(valid[:, :step]),
                f"{law} checkpoint {step} cumulative likelihood count differs")
    replay = replay_path(raw, first, ref, cfg["production_seeds"][law], steps[0], score, law)
    require(ref.draws_seen == 4*steps[-1] and ref.states_matched == 4*len(states)
            and replay["exact_rng_prefix_and_final"], f"{law} replay did not verify all checkpoint states")

    # Supplement the legacy oracle with one ACC-only proposal per chain.
    witnesses = [(i, int(indices[0])) for i, row in enumerate((raw["branch"] == ACC_BRANCH) & valid)
                 if (indices := np.flatnonzero(row)).size]
    require(len(witnesses) == 4, f"{law} did not exercise ACC-only proposals on all chains")
    idx = tuple(np.asarray(witnesses).T)
    gaps = [
        numeric_gap(raw[value][idx], score(law, raw[point][idx]), f"ACC branch {value} witness", 1e-8)
        for value, point in (("target", "eta"), ("proposal_target", "proposal_eta"))
    ]
    restart_at = np.asarray(steps[1:-1], dtype=int) - 1
    restart_gap = numeric_gap(raw["target"][:, restart_at].ravel(),
                              score(law, raw["eta"][:, restart_at].reshape(-1, 10)),
                              "Checkpoint target witness", 1e-8)
    replay["score_replay"]["acc_branch_witnesses"] = len(witnesses)
    replay["score_replay"]["witness_target_max_error"] = max(
        *gaps, replay["score_replay"]["witness_target_max_error"])
    replay.update(
        all_checkpoint_rng_chain_states_verified=ref.states_matched+8,
        additional_restart_target_witnesses=4*len(restart_at),
        additional_restart_target_max_error_nat=restart_gap,
        branches_replayed=np.bincount(raw["branch"].ravel(), minlength=len(BRANCH_NAMES)).tolist(),
    )
    return replay


def verify_law(out, law, cfg, base, commit, protocol_sha, score, p_cap):
    directory = out/law
    stamp = directory/"registration.json"
    registration = ORIGINAL.read(stamp)
    spec = cfg["proposals"][law]
    observation = base["observation_sha256"][law]
    seeds = cfg["production_seeds"][law]
    require(registration["law"] == law and registration["protocol_commit"] == commit
            and registration["protocol_sha256"] == protocol_sha and registration["proposal_sha256"] == spec["sha256"]
            and registration["observation_sha256"] == observation and registration["transition_keys"] == seeds
            and registration["seed"] == base["seed"] and registration["sampling"] == ORIGINAL.PAUSES
            and not registration["confirmation_streams_opened"]
            and registration["first_budget_steps"] == ORIGINAL.ORIGINAL_GATES["first_steps"]
            and registration["device"] == cfg["runtime"]["device"] == "CPU" and registration["gpu_memory_bytes"] == 0
            and all(isinstance(registration[k], str) and registration[k] for k in ("host", "python", "numpy")),
            f"{law} run identity differs from the formal registration")
    require(digest(spec["path"]) == spec["sha256"], f"{law} proposal hash differs")
    raw, first, statuses, states = read_chain(directory, law, cfg, protocol_sha, spec["sha256"])
    replay = replay_chain(raw, first, statuses, states, ORIGINAL.read(spec["path"]), cfg, base, law, score)
    result = ORIGINAL.formal_diagnostics(raw, cfg, base)
    gates = cfg["formal_gates"]
    discard = gates["discard"]
    short = {**base["short"], "discard": discard, "min_crossings": gates["region_crossings_per_chain"]}
    seven = mixing(raw["theta"], raw["branch"], raw["accepted"], short, gates)
    require(seven["formal_gates_descriptive"] == result["gates"], "The new branch changed formal diagnostics")
    result["branches"], result["regions"] = seven["branches"], seven["peak_frequency"]
    focus = metrics(raw, law, discard, base["prior_bounds"])
    accuracy = focus["accuracy"]
    value = accuracy["acc_05_ess"] if law == "G" else accuracy["acc_025_mcse"]
    precision_passed = value is not None and (value >= gates["ess_tail_min"] if law == "G" else 0. < value <= p_cap)
    final = statuses[cfg["checkpoint_steps"][-1]]
    result.update(
        replay=replay, exact_checkpoint_prefixes_verified=True, checkpoint_receipts=statuses,
        proposal_sha256=spec["sha256"], observation_sha256=observation, production_seeds=seeds,
        final_checkpoint_sha256=final["sha256"], first_budget_steps=final["step"],
        likelihood_calls=final["likelihood_calls"], wall_seconds=final["wall_seconds"],
        peak_rss_gib=max(status["peak_rss_gib"] for status in statuses.values()),
        registration_sha256=digest(stamp), protocol_commit=commit,
        numeric_environment={key: registration[key] for key in ("host", "python", "numpy", "device", "gpu_memory_bytes")},
        acc_focus=focus, acc_precision_passed=bool(precision_passed),
    )
    return result


def verify(out, selected_law=None):
    from matplotlib.style import core  # Load styles before older ArviZ.
    import arviz as az

    started = perf_counter()
    runner = import_module("run-tdcii-item05-acc-formal")
    cfg, commit, base = runner.register()
    require(cfg["formal_gates"] == base["formal_gates"] == ORIGINAL.ORIGINAL_GATES
            and cfg["extension"] == base["formal_extension"] == ORIGINAL.ORIGINAL_EXTENSION
            and cfg["sampling"] == base["sampling"] == ORIGINAL.PAUSES and base["short"]["cuts"] == ORIGINAL.CUTS
            and tuple(cfg["checkpoint_steps"]) == tuple(range(1536, 12289, 1536))
            and not cfg["confirmation_streams_opened"], "Formal conditions differ from the original protocol")
    p_cap = ORIGINAL.read(PREVIOUS_CONFIRMATION)["comparison"]["quantile_absolute_criteria"]["N_acc_amp"]["max_mcse_each"]
    require(p_cap == .4 and az.__version__ == "0.21.0", "Frozen precision cap or ArviZ version changed")
    out = Path(out)
    require(not list(out.glob("checkpoint-*")), "Unexpected checkpoint at production root")
    protocol_sha = digest(runner.CONFIG)
    score = independent_score(base)
    laws = LAWS if selected_law is None else (selected_law,)
    results = {law: verify_law(out, law, cfg, base, commit, protocol_sha, score, p_cap) for law in laws}
    complete = selected_law is None
    if complete:
        require(results["G"]["numeric_environment"] == results["P"]["numeric_environment"],
                "G and P used different registered numerical runtimes")
    formal_pass = complete and all(record["passed"] for record in results.values())
    precision = {law: record["acc_precision_passed"] for law, record in results.items()}
    return dict(
        protocol_commit=commit, protocol_sha256=protocol_sha, verifier_sha256=digest(__file__),
        replay_helper_sha256=digest(IndependentACCProposal.__init__.__code__.co_filename),
        diagnostics_helper_sha256=digest(metrics.__code__.co_filename), arviz_version=az.__version__,
        production_master=cfg["streams"]["production_master"], independent_replay_passed=True,
        both_laws_verified=complete, formal_first_budget_passed=formal_pass,
        acc_precision_pass_by_law=precision, g_acc_05_ess_min=cfg["formal_gates"]["ess_tail_min"],
        p_acc_025_mcse_max=p_cap, eligible_for_confirmation_registration=formal_pass and all(precision.values()),
        confirmation_streams_opened=False, confirmation_streams_reserved={
            key: value for key, value in cfg["streams"].items() if key.startswith("confirmation")
        },
        laws=results, sampling=cfg["sampling"], independent_verification_wall_seconds=perf_counter()-started,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--law", choices=LAWS, help="Replay one law without a paired verdict.")
    args = parser.parse_args()
    payload = json.dumps(verify(args.out, args.law), allow_nan=False, indent=2) + "\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        with args.receipt.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
