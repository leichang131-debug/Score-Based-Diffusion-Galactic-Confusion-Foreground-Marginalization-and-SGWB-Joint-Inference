#!/usr/bin/env python3
"""Run the two reserved confirmation batches for the fixed Item 05 G/P targets."""
import argparse
import fcntl
from importlib import import_module
from pathlib import Path
import subprocess

from tdcii_budget_data import read, require, sha
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-confirmations.json")
OUT = Path("results/research/route-b/v191-step05-confirmations")
PARENT = OUT.with_name("v191-step05-formal-retry-extension")
PREDECESSOR = OUT.with_name("v191-step05-formal-retry")
BATCHES = ("confirmation_1", "confirmation_2")
LAWS = ("G", "P")
extension = import_module("run-tdcii-item05-formal-retry-extension")
production = extension.production.runner


def register():
    extended_cfg, _, pilot, _ = extension.register()
    base_cfg, _ = extension.production.register()
    plan = read(CONFIG)
    rev = extension.production.qualification.committed(CONFIG)
    require(subprocess.run(["git", "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main"],
                           check=False).returncode == 0, "Publish confirmation protocol before opening reserved RNGs")
    for filename, expected in plan["pinned_sha256"].items():
        require(sha(filename) == expected, f"Confirmation dependency changed: {filename}")
    decision = read(PARENT/"decision.json")
    receipt = read(PARENT/"independent-verification.json")
    require(decision["independent_receipt_sha256"] == sha(PARENT/"independent-verification.json")
            and decision["eligible_for_confirmation_registration"]
            and receipt["eligible_for_confirmation_registration"] and receipt["independent_replay_passed"]
            and decision["gate_pass_by_law"] == dict.fromkeys(LAWS, True)
            and all(receipt["laws"][law]["passed"] for law in LAWS)
            and not any(x["confirmation_streams_opened"] for x in (plan, decision, receipt))
            and plan["sampling"] == base_cfg["sampling"] == decision["sampling"] == receipt["sampling"],
            "A passing, independently verified G/P pair with sealed roots is required")
    for law, root, final in (("G", PARENT, 24576), ("P", PREDECESSOR, 12288)):
        final_path = root/law/f"checkpoint-{final:05d}.npz"
        require(sha(final_path) == receipt["laws"][law]["final_checkpoint_sha256"]
                == decision["final_checkpoint_sha256"][law] == plan["reference_final_sha256"][law],
                f"Qualified {law} reference chain changed")
    require(plan["formal_gates"] == base_cfg["formal_gates"] and plan["extension"] == base_cfg["extension"]
            and plan["peak_frequency_cuts"] == base_cfg["peak_frequency_cuts"]
            and plan["first_checkpoints"] == base_cfg["checkpoint_steps"]
            and plan["extended_checkpoints"] == extended_cfg["checkpoint_steps"]
            and set(plan["batches"]) == set(BATCHES),
            "Original acceptance or checkpoint protocol changed")
    retry = read(base_cfg["item05_retry_config"])
    old = read(extension.production.LEGACY_CONFIG)
    used = (set(base_cfg["streams"].values()) | set(pilot["historical_reserved"])
            | set(pilot["fit_seeds"].values()) | set(retry["fit_seeds"].values()))
    original_pilot = read(base_cfg["item05_pilot_config"])
    used.update(original_pilot["new_formal_reserved"].values())
    used.update(original_pilot["fit_seeds"].values())
    for by_law in (original_pilot["pilot_seeds"], pilot["pilot_seeds"], retry["development"]["seeds"],
                   base_cfg["production_seeds"], old["production_seeds"]):
        used.update(seed for group in by_law.values() for seed in group)
    fresh = []
    for batch in BATCHES:
        entry = plan["batches"][batch]
        root = base_cfg["streams"][batch+"_reserved"]
        require(entry["root"] == root and entry["production_seeds"] == {
                law: production.seeds(root, law) for law in LAWS}, "Reserved RNG namespace changed")
        fresh.extend(v for law in LAWS for v in entry["production_seeds"][law])
    require(len(fresh) == len(set(fresh)) == 16 and not set(fresh).intersection(used),
            "Confirmation transition RNGs must be independent of each other and all used streams")
    return plan, rev, base_cfg, pilot


def batch_config(plan, base_cfg, batch, law, steps=12288):
    require(batch in BATCHES and law in LAWS and steps in
            (plan["extension"]["first_steps"], plan["extension"]["last_steps"]),
            "Unknown batch, law, or continuation budget")
    schedule = plan["first_checkpoints"] if steps == plan["extension"]["first_steps"] else plan["extended_checkpoints"]
    return {**base_cfg, "checkpoint_steps": schedule,
            "production_seeds": plan["batches"][batch]["production_seeds"]}


def custody(plan, rev, base_cfg, batch, law):
    entry = plan["batches"][batch]
    return dict(batch=batch, law=law, confirmation_protocol_commit=rev, protocol_sha256=sha(CONFIG),
                reserved_root=entry["root"], transition_keys=entry["production_seeds"][law],
                observation_sha256=base_cfg["observation_sha256"][law],
                proposal_sha256=base_cfg["proposals"][law]["sha256"],
                reference_checkpoint_sha256=plan["reference_final_sha256"][law],
                confirmation_streams_opened=True, sampling=plan["sampling"])


def require_extension(directory, plan, rev, cfg, batch, law):
    first = plan["extension"]["first_steps"]
    path = directory/f"checkpoint-{first:05d}.npz"
    receipt = read(directory/"first-budget-verification.json")
    result = receipt["result"]
    verifier = Path(__file__).with_name("verify-tdcii-item05-confirmations.py")
    require(receipt["protocol_commit"] == rev and receipt["protocol_sha256"] == sha(CONFIG)
            and receipt["verifier_sha256"] == sha(verifier)
            and receipt["batch"] == batch and receipt["law"] == law
            and receipt["independent_replay_passed"] and receipt["extend_eligible"]
            and result["extend_eligible"] and all(result["extension_gates"].values())
            and result["exact_checkpoint_prefixes_verified"] and not result["passed"]
            and result["replay"]["rng_transitions_replayed"] == 4*first
            and result["final_checkpoint_sha256"] == sha(path)
            and result["checkpoint_receipts"][str(first)]["receipt_sha256"] == sha(path.with_suffix(".json"))
            and result["registration_sha256"] == sha(directory/"registration.json")
            and result["production_seeds"] == cfg["production_seeds"][law],
            "Continuation requires a passing original extension gate and independent first-budget receipt")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--batch", choices=BATCHES, required=True)
    cli.add_argument("--law", choices=LAWS, required=True)
    cli.add_argument("--extend", action="store_true")
    args = cli.parse_args()
    plan, rev, base_cfg, _ = register()
    limit = plan["extension"]["last_steps" if args.extend else "first_steps"]
    cfg = batch_config(plan, base_cfg, args.batch, args.law, steps=limit)
    directory = args.out/args.batch/args.law
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".run.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = directory/"confirmation-registration.json"
        identity = custody(plan, rev, base_cfg, args.batch, args.law)
        if stamp.exists():
            require(read(stamp) == identity, "Confirmation registration changed")
        else:
            require(not args.extend, "A confirmation chain must start with its first budget")
            atomic_json(stamp, identity)
        if args.extend:
            require_extension(directory, plan, rev, cfg, args.batch, args.law)
        print(f"{args.batch} {args.law} registered for {limit} steps per chain", flush=True)
        production.CONFIG = CONFIG
        production.SETTINGS = tuple(cfg["checkpoint_steps"])
        production.run(cfg, rev, args.out/args.batch, args.law)


if __name__ == "__main__":
    main()
