#!/usr/bin/env python3
"""Run the first formal budget for the qualified ACC-aware Item 05 proposal."""
import argparse
import fcntl
from importlib import import_module
import os
from pathlib import Path

from tdcii_budget_data import read, require, sha
from tdcii_item05_acc_sampler import sample

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-acc-formal.json")
OUT = Path("results/research/route-b/v191-step05-acc-formal")
qualification = import_module("run-tdcii-item05-acc-retry")
production = import_module("run-tdcii-item05-formal")
LAWS = ("G", "P")


def previous_streams(base, old, plan):
    retry = read(old["item05_retry_config"])
    previous = read(qualification.PREVIOUS)
    legacy = read(qualification.FORMAL.with_name("tdcii-v191-step05-formal.json"))
    used = set(base["historical_reserved"]) | set(base["new_formal_reserved"].values())
    used.update(old["streams"].values())
    for stage in (base, retry, plan):
        used.update(stage["fit_seeds"].values())
    families = [base["pilot_seeds"], retry["pilot_seeds"], retry["development"]["seeds"],
                old["production_seeds"], legacy["production_seeds"], plan["short_seeds"]]
    families.extend(plan["development"]["replicas"].values())
    for batch in previous["batches"].values():
        used.add(batch["root"])
        families.append(batch["production_seeds"])
    used.update(key for by_law in families for group in by_law.values() for key in group)
    return used


def register():
    base, old, plan, plan_rev = qualification.registration()
    proposals, candidate_rev = qualification.candidate_registry(plan_rev)
    cfg, rev = read(CONFIG), qualification.published(CONFIG)
    for path, expected in cfg["pinned_sha256"].items():
        require(sha(path) == expected, f"Formal dependency changed: {path}")
    keys = ("observation_path", "observation_center", "observation_pair", "observation_sha256",
            "prior_bounds", "prior", "seed", "parameter_order", "positions", "formal_gates", "sampling")
    require(all(cfg[k] == base[k] == old[k] for k in keys)
            and cfg["proposal"] == plan["proposal"] and cfg["proposals"] == proposals
            and cfg["extension"] == base["formal_extension"] == old["extension"]
            and cfg["peak_frequency_cuts"] == base["short"]["cuts"] == old["peak_frequency_cuts"]
            and cfg["checkpoint_steps"] == old["checkpoint_steps"]
            and cfg["phase"] == "first_budget_only" and not cfg["permit_extend_this_run"],
            "Frozen target, transition or original formal gates changed")

    root = qualification.OUT
    decision, audit = read(root/"decision.json"), read(root/"independent-verification.json")
    require(decision["eligible_to_register_new_formal"] and audit["formal_registration_eligible"]
            and audit["independent_replay_passed"] and audit["development_passed"]
            and decision["final_receipt_sha256"] == sha(root/"independent-verification.json")
            and decision["development_receipt_sha256"] == sha(root/"development-verification.json")
            and decision["preserved_previous_confirmation_sha256"] == sha(qualification.ARCHIVE/"independent-verification.json")
            and audit["plan_commit"] == decision["plan_commit"] == plan_rev
            and audit["candidate_commit"] == decision["candidate_commit"] == candidate_rev
            and cfg["sampling"] == audit["sampling"] == decision["sampling"] and all(cfg["sampling"].values())
            and not any(x["confirmation_streams_opened"] for x in (cfg, audit, decision))
            and not any(x["formal_streams_opened"] for x in (audit, decision)),
            "Original confirmation custody and independent ACC qualification are required")
    require(cfg["short_root"] == str(root/"short"), "Unexpected short-chain reference")
    for law, entry in proposals.items():
        short = audit["short"][law]
        path = root/"short"/law
        stamp, fit = read(path/"registration.json"), read(entry["path"])
        require(short["passed"] and short["exact_checkpoint_recovery"]
                and stamp["proposal_sha256"] == entry["sha256"] == sha(entry["path"])
                and stamp["observation_sha256"] == fit["observation_sha256"] == base["observation_sha256"][law]
                and fit["target_seed"] == base["seed"]
                and all(sha(path/f"{kind}.npz") == value for kind,value in short["checkpoint_sha256"].items()),
                f"{law} qualified proposal or short checkpoints changed")

    used = previous_streams(base, old, plan)
    master = cfg["production_master"]
    derived = {law: production.seeds(master, law) for law in LAWS}
    new = {s for group in derived.values() for s in group}
    require(type(master) is int and master > 0 and len(new) == 8
            and master not in new and not ({master} | new).intersection(used)
            and derived == cfg["production_seeds"] and cfg["new_confirmation_roots"] is None,
            "Use a distinct production master and eight chain streams")
    previous_precision = read(qualification.PREVIOUS)["comparison"]["quantile_absolute_criteria"]["N_acc_amp"]
    require(cfg["acc_focus"] == {"g_lower_quantile": .05, "p_quantile": .025, "p_mcse_cap": .4}
            and cfg["acc_focus"]["p_mcse_cap"] == previous_precision["max_mcse_each"],
            "Keep the previously frozen confirmation precision for the P diagnostic")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key) == "1", "Use the qualified one-thread numerical environment")
    return cfg, rev, base


def run(out, law, cfg, rev):
    """Reuse the formal writer with the qualified ACC transition kernel."""
    fit_path = Path(cfg["proposals"][law]["path"])

    def read_registered_input(path):
        record = read(path)
        if Path(path) == fit_path:
            # The original checkpoint writer uses the earlier fit metadata key.
            return {**record, "training_seed": record["target_seed"]}
        return record

    production.CONFIG = CONFIG
    production.sample = sample
    production.read = read_registered_input
    directory = out/law
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".run.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        production.run(cfg, rev, out, law)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--law", choices=LAWS, required=True)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    cfg, rev, _ = register()
    run(args.out, args.law, cfg, rev)


if __name__ == "__main__":
    main()
