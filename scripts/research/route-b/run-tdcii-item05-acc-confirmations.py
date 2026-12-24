#!/usr/bin/env python3
"""Run two fresh confirmations of the qualified ACC-aware Item 05 G/P targets."""
import argparse
import fcntl
from importlib import import_module
from pathlib import Path

from tdcii_budget_data import read, require, sha
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-acc-confirmations.json")
OUT = Path("results/research/route-b/v191-step05-acc-confirmations")
PARENT = OUT.with_name("v191-step05-acc-formal")
BATCHES = ("confirmation_1", "confirmation_2")
LAWS = ("G", "P")
formal = import_module("run-tdcii-item05-acc-formal")
production = formal.production


def prior_streams(base, base_cfg):
    q = formal.qualification
    old, plan = read(q.FORMAL), read(q.CONFIG)
    used = formal.previous_streams(base, old, plan)
    used.add(base_cfg["production_master"])
    used.update(seed for group in base_cfg["production_seeds"].values() for seed in group)
    return used


def register():
    from tdcii_item05_confirm_stats import comparison_plan

    base_cfg, formal_rev, pilot = formal.register()
    plan = read(CONFIG)
    rev = formal.qualification.published(CONFIG)
    for filename, expected in plan["pinned_sha256"].items():
        require(sha(filename) == expected, f"Confirmation dependency changed: {filename}")
    receipt_path = PARENT/"independent-verification.json"
    receipt, decision = read(receipt_path), read(PARENT/"decision.json")
    previous = formal.qualification.ARCHIVE
    previous_receipt = previous/"independent-verification.json"
    require(decision["independent_receipt_sha256"] == sha(receipt_path)
            and decision["eligible_for_confirmation_registration"]
            and receipt["eligible_for_confirmation_registration"] and receipt["independent_replay_passed"]
            and decision["gate_pass_by_law"] == dict.fromkeys(LAWS, True)
            and decision["acc_precision_pass_by_law"] == receipt["acc_precision_pass_by_law"]
            == dict.fromkeys(LAWS, True)
            and all(receipt["laws"][law]["passed"] for law in LAWS)
            and decision["protocol_commit"] == receipt["protocol_commit"] == formal_rev
            and decision["protocol_sha256"] == receipt["protocol_sha256"] == sha(formal.CONFIG)
            and decision["preserved_previous_confirmation_sha256"] == sha(previous_receipt)
            and read(previous/"decision.json")["independent_receipt_sha256"] == sha(previous_receipt)
            and not read(previous/"decision.json")["eligible_for_item_06"]
            and not any(x["confirmation_streams_opened"] for x in (plan, decision, receipt))
            and plan["sampling"] == base_cfg["sampling"] == decision["sampling"] == receipt["sampling"]
            and all(plan["sampling"].values()),
            "A passing independent production pair and preserved original confirmations are required")
    first = base_cfg["formal_gates"]["first_steps"]
    limit = base_cfg["formal_gates"]["limit_steps"]
    for law in LAWS:
        final_path = PARENT/law/f"checkpoint-{first:05d}.npz"
        require(sha(final_path) == receipt["laws"][law]["final_checkpoint_sha256"]
                == decision["final_checkpoint_sha256"][law] == plan["reference_final_sha256"][law],
                f"Qualified {law} production chain changed")
    prior_comparison = read(formal.qualification.PREVIOUS)["comparison"]
    require(plan["formal_gates"] == base_cfg["formal_gates"] and plan["extension"] == base_cfg["extension"]
            and plan["peak_frequency_cuts"] == base_cfg["peak_frequency_cuts"]
            and plan["first_checkpoints"] == base_cfg["checkpoint_steps"]
            and plan["extended_checkpoints"] == list(range(1536,limit+1,1536))
            and plan["comparison"] == prior_comparison == comparison_plan(
                pilot["parameter_order"], pilot["prior_bounds"], plan["peak_frequency_cuts"])
            and set(plan["batches"]) == set(BATCHES),
            "Original gates, endpoints, precision or checkpoint protocol changed")
    used = prior_streams(pilot, base_cfg)
    roots, fresh = [], []
    for batch in BATCHES:
        entry = plan["batches"][batch]
        root = entry["root"]
        require(type(root) is int and root > 0 and entry["production_seeds"] == {
                law: production.seeds(root, law) for law in LAWS}, "Invalid new batch RNG derivation")
        roots.append(root)
        fresh.extend(seed for law in LAWS for seed in entry["production_seeds"][law])
    require(len(set(roots + fresh)) == 18 and not set(roots + fresh).intersection(used),
            "Confirmation roots and all sixteen chain seeds must be fresh and disjoint")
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
    stamp = directory/"confirmation-registration.json"
    verifier = Path(__file__).with_name("verify-tdcii-item05-acc-confirmations.py")
    require(receipt["protocol_commit"] == rev and receipt["protocol_sha256"] == sha(CONFIG)
            and receipt["verifier_sha256"] == sha(verifier)
            and receipt["batch"] == batch and receipt["law"] == law
            and receipt["confirmation_registration_sha256"] == sha(stamp)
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
        registered_read = read
        fit_path = Path(cfg["proposals"][args.law]["path"])

        def read_legacy_fit(path):
            value = registered_read(path)
            if Path(path) == fit_path:
                return {**value, "training_seed": value["target_seed"]}
            return value

        production.CONFIG = CONFIG
        production.SETTINGS = tuple(cfg["checkpoint_steps"])
        production.sample = formal.sample
        production.read = read_legacy_fit
        production.run(cfg, rev, args.out/args.batch, args.law)


if __name__ == "__main__":
    main()
