#!/usr/bin/env python3
"""Execute ACC-aware proposal fit, development and short-chain qualification."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from tdcii_budget_data import read, require, sha
from tdcii_item05_acc_sampler import sample
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-acc-retry.json")
CANDIDATES = CONFIG.with_name("tdcii-v191-step05-acc-retry-candidates.json")
BASE = CONFIG.with_name("tdcii-v191-step05.json")
FORMAL = CONFIG.with_name("tdcii-v191-step05-formal-retry.json")
PREVIOUS = CONFIG.with_name("tdcii-v191-step05-confirmations.json")
ARCHIVE = Path("results/research/route-b/v191-step05-confirmations")
OUT = ARCHIVE.with_name("v191-step05-acc-retry")
LAWS = ("G", "P")


def published(path):
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(path)], text=True).strip()
    require(commit and subprocess.check_output(["git", "show", f"{commit}:{path}"]) == path.read_bytes()
            and subprocess.run(["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"],
                               check=False).returncode == 0,
            f"Publish {path} to GitHub main before generating draws")
    return commit


def registration():
    plan, base, old = read(CONFIG), read(BASE), read(FORMAL)
    prev, retry = read(PREVIOUS), read(old["item05_retry_config"])
    revision = published(CONFIG)
    for path, expected in {**base["pinned_sha256"], **old["pinned_sha256"], **plan["pinned_sha256"]}.items():
        require(sha(path) == expected, f"Frozen dependency changed: {path}")
    prior = read(ARCHIVE/"decision.json")
    require(prior["both_confirmation_batches_completed"] and not prior["eligible_for_item_06"]
            and prior["independent_receipt_sha256"] == sha(ARCHIVE/"independent-verification.json")
            and plan["sampling"] == base["sampling"] == prior["sampling"] and all(plan["sampling"].values())
            and not plan["formal_sampling_authorized"] and not plan["confirmation_streams_opened"],
            "Preserve the completed original confirmation and current pauses")
    require(all(plan[key] == base[key] for key in ("short","formal_gates","formal_extension")),
            "Preserve original short and formal gates")

    used = set(base["new_formal_reserved"].values()) | set(base["historical_reserved"])
    used.update(old["streams"].values())
    legacy = read(FORMAL.with_name("tdcii-v191-step05-formal.json"))
    used.update(base["fit_seeds"].values())
    used.update(retry["fit_seeds"].values())
    for batch in prev["batches"].values():
        used.add(batch["root"])
    families = [base["pilot_seeds"], old["production_seeds"], legacy["production_seeds"],
                retry["pilot_seeds"], retry["development"]["seeds"]]
    families.extend(b["production_seeds"] for b in prev["batches"].values())
    for by_law in families:
        used.update(s for group in by_law.values() for s in group)
    new = list(plan["fit_seeds"].values())
    for by_law in (*plan["development"]["replicas"].values(), plan["short_seeds"]):
        require(set(by_law) == set(LAWS) and all(len(v) == 4 for v in by_law.values()),
                "Each run needs four distinct chain streams")
        new.extend(s for seeds in by_law.values() for s in seeds)
    require(len(new) == len(set(new)) == 26 and not used.intersection(new),
            "Development or short streams overlap")
    return base, old, plan, revision


def candidate_registry(plan_revision):
    revision = published(CANDIDATES)
    registered = read(CANDIDATES)
    require(registered["plan_commit"] == plan_revision and registered["plan_sha256"] == sha(CONFIG)
            and subprocess.run(["git", "merge-base", "--is-ancestor", plan_revision, revision],
                               check=False).returncode == 0
            and set(registered["proposals"]) == set(LAWS), "Candidate registry does not bind the design")
    for candidate in registered["proposals"].values():
        path = Path(candidate["path"])
        require(candidate["sha256"] == sha(path)
                and subprocess.check_output(["git", "show", f"{revision}:{path}"]) == path.read_bytes(),
                "Candidate differs from its published registration")
    return registered["proposals"], revision


def fit_law(out, law, base, old, plan, revision):
    from tdcii_item05_acc_proposal import fit

    parent = old["proposals"][law]
    require(sha(parent["path"]) == parent["sha256"], "Inherited proposal changed")
    require(not out.exists(), "Refusing to replace the registered fit")
    out.parent.mkdir(parents=True, exist_ok=True)
    target = Target(base, law)
    now = perf_counter()
    proposal = fit(target, read(parent["path"]), plan["fit_seeds"][law])
    proposal.update(law=law, observation_sha256=target.observation_sha256,
                    target_seed=base["seed"], old_proposal_sha256=parent["sha256"],
                    plan_commit=revision, plan_sha256=sha(CONFIG), fit_calls=target.calls,
                    fit_wall_seconds=perf_counter()-now)
    atomic_json(out, proposal)


def qualified(out, study, plan, proposals, revision, candidate_rev):
    statement = read(out/"development-verification.json")
    verifier = Path(__file__).with_name("verify-tdcii-item05-acc-retry.py")
    require(statement["development_passed"] and statement["independent_replay_passed"]
            and statement["plan_sha256"] == sha(CONFIG) and statement["plan_commit"] == revision
            and statement["candidate_commit"] == candidate_rev and statement["verifier_sha256"] == sha(verifier),
            "Passing independent development receipt required")
    for tag in plan["development"]["replicas"]:
        for law in LAWS:
            run = statement["development"][law]["replicas"][tag]
            require(run["checkpoint_sha256"] == sha(study/tag/law/"stress.npz")
                    and run["proposal_sha256"] == proposals[law]["sha256"]
                    and run["replay"]["exact_rng_prefix_and_final"], "Development archive changed")


def run(out, law, phase, replica, base, old, plan, revision, proposals, candidate_rev):
    target = Target(base, law)
    entry = proposals[law]
    fit = read(entry["path"])
    require(fit["law"] == law and fit["observation_sha256"] == target.observation_sha256
            and fit["old_proposal_sha256"] == old["proposals"][law]["sha256"]
            and fit["plan_commit"] == revision and fit["plan_sha256"] == sha(CONFIG)
            and fit["target_seed"] == base["seed"] and fit["rng"]["seed"] == plan["fit_seeds"][law],
            "Fit is not bound to the frozen observation, plan and stream")
    coverage = fit["development_validation"]["acc_coverage"]["0.03"]["global_mass_after"]
    require(coverage >= plan["min_proposal_acc_below_003_mass"], "Low-ACC fitted proposal lacks coverage")
    x = target.theta(np.asarray(fit["start_logits"]))
    require(np.all(x[:2, 9] < -2.95) and np.all(x[2:, 9] > -2.5) and x[0,0] < .03
            and x[0,6] >= -11.5 and x[1,6] < -13.9 and x[3,5] >= -5.725,
            "The declared extreme, weak AST, peak or Galactic starts are absent")
    study = out/"development"
    if phase == "stress":
        require(replica in plan["development"]["replicas"], "Choose a registered development replica")
        seeds = plan["development"]["replicas"][replica][law]
        directory = study/replica/law
        steps = plan["development"]["steps"]
    else:
        qualified(out, study, plan, proposals, revision, candidate_rev)
        seeds = plan["short_seeds"][law]
        directory = out/"short"/law
        steps = plan["short"]["split"] if phase == "prefix" else plan["short"]["steps"]
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory/"registration.json"
    identity = dict(law=law, plan_commit=revision, candidate_commit=candidate_rev,
                    proposal_sha256=entry["sha256"], observation_sha256=target.observation_sha256,
                    seeds=seeds, formal_streams_opened=False, confirmation_streams_opened=False)
    if stamp.exists():
        require(read(stamp) == identity, "Run identity changed")
    else:
        atomic_json(stamp, identity)
    restart = directory/"prefix.npz" if phase == "resumed" else None
    sample(target, {**fit, "starts": fit["start_logits"]}, plan["proposal"], seeds,
           steps, directory/f"{phase}.npz", restart)
    print(f"{law} {replica or 'short'} {phase} completed {steps} steps/chain, {target.calls} calls", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--law", choices=LAWS, required=True)
    cli.add_argument("--phase", choices=("fit","stress","continuous","prefix","resumed"), required=True)
    cli.add_argument("--replica")
    args = cli.parse_args()
    base, old, plan, revision = registration()
    if args.phase == "fit":
        fit_law(args.out, args.law, base, old, plan, revision)
        return
    proposals, candidate_rev = candidate_registry(revision)
    run(args.out,args.law,args.phase,args.replica,base,old,plan,revision,proposals,candidate_rev)


if __name__ == "__main__":
    main()
