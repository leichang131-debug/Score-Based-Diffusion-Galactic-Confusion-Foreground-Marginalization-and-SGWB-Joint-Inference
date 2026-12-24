#!/usr/bin/env python3
"""Run the registered Item 05 retry on the original fixed G/P posterior targets."""

import argparse
import fcntl
from importlib import import_module
import os
from pathlib import Path
import subprocess

from tdcii_budget_data import read, require, sha

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-formal-retry.json")
LEGACY_CONFIG = CONFIG.with_name("tdcii-v191-step05-formal.json")
runner = import_module("run-tdcii-item05-formal")
qualification = import_module("run-tdcii-item05-retry")


def pilot_config(cfg):
    """Expose the same target and the newly qualified transition design to replay."""
    base = read(cfg["item05_pilot_config"])
    retry = read(cfg["item05_retry_config"])
    return {**base, "proposal": retry["proposal"], "proposals": cfg["proposals"],
            "pilot_seeds": retry["pilot_seeds"], "fit_seeds": retry["fit_seeds"]}


def register():
    cfg = read(CONFIG)
    rev = qualification.committed(CONFIG)
    require(subprocess.run(["git", "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main"],
                           check=False).returncode == 0, "Publish registration to GitHub main before opening production")
    for name, value in cfg["pinned_sha256"].items():
        require(sha(name) == value, f"Formal dependency changed: {name}")
    previous = read(LEGACY_CONFIG)
    base, retry, qualification_commit, candidate_commit = qualification.registered()
    require(Path(cfg["item05_pilot_config"]) == qualification.BASE
            and Path(cfg["item05_retry_config"]) == qualification.PLAN
            and Path(cfg["item05_retry_candidate"]) == qualification.CANDIDATE,
            "The approved proposal and target registries must be used")
    shared = ("observation_path", "observation_center", "observation_pair", "observation_sha256", "prior_bounds",
              "prior", "seed", "parameter_order", "positions", "formal_gates", "sampling")
    require(all(cfg[key] == previous[key] == base[key] for key in shared)
            and cfg["peak_frequency_cuts"] == previous["peak_frequency_cuts"] == base["short"]["cuts"]
            and cfg["extension"] == previous["extension"] == base["formal_extension"]
            and tuple(cfg["checkpoint_steps"]) == runner.SETTINGS
            and cfg["phase"] == "first_budget_only" and not cfg["permit_extend_this_run"]
            and cfg["proposal"] == retry["proposal"] and cfg["proposals"] == retry["proposals"],
            "Frozen target, proposal, or original acceptance protocol changed")

    evidence = read(cfg["short_parent_path"])
    audit = read(cfg["short_independent_path"])
    require(evidence["eligible_to_register_new_formal"] and audit["eligible_to_register_formal"]
            and audit["short"]["independent_replay_passed"] and audit["short"]["pilot_passed"]
            and audit["development"]["passed"]
            and all(evidence[key] == {"G": True, "P": True}
                    for key in ("development_passed", "short_passed", "exact_checkpoint_recovery"))
            and evidence["independent_receipt_sha256"] == sha(cfg["short_independent_path"])
            and evidence["protocol_commit"] == audit["protocol_commit"] == qualification_commit
            and evidence["candidate_commit"] == audit["candidate_commit"] == candidate_commit
            and not (evidence["formal_started"] or evidence["confirmation_streams_opened"]
                     or audit["formal_started"] or audit["confirmation_streams_opened"]
                     or cfg["confirmation_streams_opened"])
            and cfg["sampling"] == evidence["sampling"] == audit["sampling"] and all(cfg["sampling"].values()),
            "The completed independent development and exact-restart evidence is required")
    for law in ("G", "P"):
        spec = cfg["proposals"][law]
        short = audit["short"]["laws"][law]
        short_dir = Path(cfg["short_root"])/law
        require(short["passed"] and short["exact_checkpoint_recovery"]
                and spec["sha256"] == short["proposal_sha256"] == sha(spec["path"])
                and all(sha(short_dir/f"{kind}.npz") == value
                        for kind, value in short["checkpoint_sha256"].items()),
                f"{law} qualified proposal or short-chain archive changed")

    reserved = base["new_formal_reserved"]
    streams = cfg["streams"]
    require(streams["confirmation_1_reserved"] == reserved["confirmation_1"]
            and streams["confirmation_2_reserved"] == reserved["confirmation_2"]
            and evidence["confirmation_streams_reserved"] == retry["reserved_confirmation"],
            "Confirmation roots must stay sealed")
    used = (set(reserved.values()) | set(base["historical_reserved"]) | set(base["fit_seeds"].values())
            | set(retry["fit_seeds"].values()))
    for seeds_by_law in (base["pilot_seeds"], retry["pilot_seeds"], retry["development"]["seeds"],
                         previous["production_seeds"]):
        used.update(seed for group in seeds_by_law.values() for seed in group)
    master = streams["production_master"]
    effective = {law: runner.seeds(master, law) for law in ("G", "P")}
    new = {seed for group in effective.values() for seed in group}
    require(type(master) is int and master > 0 and master not in used and master not in new
            and len(new) == 8 and not new.intersection(used) and effective == cfg["production_seeds"],
            "The retry must use a fresh production master and eight distinct streams")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key) == "1", "Use the qualified one-thread numerical environment")
    return cfg, rev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", choices=("G", "P"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, rev = register()
    runner.CONFIG = CONFIG
    directory = args.out/args.law
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".run.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.run(cfg, rev, args.out, args.law)


if __name__ == "__main__":
    main()
