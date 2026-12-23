#!/usr/bin/env python3
"""Run the registered Item 05 proposal development and short-chain retry."""
import argparse
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from tdcii_budget_data import read, require, sha
from tdcii_item05_sampler import sample
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json

BASE = Path("configs/research/route-b/tdcii-v191-step05.json")
PLAN = BASE.with_name("tdcii-v191-step05-retry.json")
CANDIDATE = BASE.with_name("tdcii-v191-step05-retry-candidate.json")
LAWS = ("G", "P")


def committed(path):
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(path)],
                                     text=True).strip()
    require(bool(commit), f"Missing registration commit for {path}")
    stored = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    require(stored == path.read_bytes(), f"Uncommitted registry changes in {path}")
    return commit


def plan_registration():
    plan_commit = committed(PLAN)
    retry = read(PLAN)
    base = read(BASE)
    require(retry["base_sha256"] == sha(BASE), "Inherited observation, target or gates changed")
    for name, digest in {**base["pinned_sha256"], **retry["pinned_sha256"]}.items():
        require(sha(name) == digest, f"Registered dependency changed: {name}")
    for entry in base["proposals"].values():
        require(sha(entry["path"]) == entry["sha256"], "Original proposal changed")
    require(retry["sampling"] == base["sampling"] and all(base["sampling"].values())
            and not base["formal_sampling_authorized"] and not retry["formal_sampling_authorized"],
            "This runner accepts only development and short-chain phases")
    original = (set(base["new_formal_reserved"].values()) | set(base["historical_reserved"])
                | set(base["fit_seeds"].values()) | {v for a in base["pilot_seeds"].values() for v in a})
    development = retry["development"]
    new = [retry["fit_seeds"][law] for law in LAWS]
    for group in (development["seeds"], retry["pilot_seeds"]):
        for law in LAWS:
            require(len(group[law]) == base["formal_gates"]["chains"], "Incomplete chain streams")
            new.extend(group[law])
    require(len(new) == len(set(new)) == 18 and not (set(new) & original), "Random streams overlap")
    require(retry["reserved_confirmation"] == {
        k: v for k, v in base["new_formal_reserved"].items() if k.startswith("confirmation")
    }, "Confirmation streams changed")
    require(development["steps"] == 2048 and development["discard"] == base["short"]["discard"],
            "Development screen budget changed")
    return base, retry, plan_commit


def registered():
    base, retry, plan_commit = plan_registration()
    candidate_commit = committed(CANDIDATE)
    candidate = read(CANDIDATE)
    require(candidate["protocol_sha256"] == sha(PLAN) and candidate["protocol_commit"] == plan_commit
            and set(candidate["proposals"]) == set(LAWS), "Candidate is missing the committed protocol")
    require(subprocess.run(["git", "merge-base", "--is-ancestor", plan_commit, candidate_commit],
                           check=False).returncode == 0, "Candidate must follow the protocol commit")
    for spec in candidate["proposals"].values():
        path = Path(spec["path"])
        require(path.parts[:3] == PLAN.parent.parts and sha(path) == spec["sha256"],
                "Candidate proposal integrity failed")
        require(subprocess.check_output(["git", "show", f"{candidate_commit}:{path}"]) == path.read_bytes(),
                "Proposal bytes must be present in the candidate commit")
    return base, {**retry, "proposals": candidate["proposals"]}, plan_commit, candidate_commit


def fit_law(out, law, base, retry, plan_commit):
    from tdcii_item05_retry_proposal import fit

    require(not out.exists(), "Refusing to replace a development proposal")
    out.parent.mkdir(parents=True, exist_ok=True)
    target = Target(base, law)
    seed = retry["fit_seeds"][law]
    started = perf_counter()
    body = fit(target, seed)
    body.update(law=law, observation_sha256=target.observation_sha256, training_seed=base["seed"],
                fit_seed=seed, protocol_commit=plan_commit, protocol_sha256=sha(PLAN),
                fit_likelihood_calls=target.calls, fit_seconds=perf_counter()-started)
    atomic_json(out, body)


def qualified_development(receipt_path, dev, retry, plan_commit, candidate_commit):
    receipt = read(receipt_path)
    require(receipt["protocol_commit"] == plan_commit and receipt["candidate_commit"] == candidate_commit
            and receipt["retry_sha256"] == sha(PLAN) and receipt["base_sha256"] == sha(BASE)
            and receipt["verifier_sha256"] == sha(Path(__file__).with_name("verify-tdcii-item05-retry.py"))
            and receipt["development"]["passed"] and receipt["short"] is None
            and not receipt["formal_started"] and not receipt["confirmation_streams_opened"],
            "Independent development pass is required before using pilot seeds")
    for law in LAWS:
        info = receipt["development"]["laws"][law]
        require(info["archive_sha256"] == sha(dev/law/"stress.npz")
                and info["proposal_sha256"] == retry["proposals"][law]["sha256"]
                and info["metrics"]["passed"] and info["replay"]["exact_rng_prefix_and_final"],
                f"{law} development provenance or replay failed")


def run_law(out, law, phase, base, retry, plan_commit, candidate_commit, receipt_path):
    law_dir = out/law
    law_dir.mkdir(parents=True, exist_ok=True)
    target = Target(base, law)
    entry = retry["proposals"][law]
    spec = read(entry["path"])
    require(spec["law"] == law and spec["training_seed"] == base["seed"]
            and spec["observation_sha256"] == target.observation_sha256
            and spec["fit_seed"] == retry["fit_seeds"][law]
            and spec["protocol_commit"] == plan_commit and spec["protocol_sha256"] == sha(PLAN),
            "Proposal target or fit stream binding differs")
    starts = np.asarray(spec["start_logits"])
    theta = target.theta(starts)
    criteria = retry["development"]["criteria"]
    require(np.all(theta[:2, 9] < -2.95) and np.all(theta[2:, 9] > -2.5)
            and theta[0, 6] < criteria["ast_cuts"][0] and theta[3, 5] >= criteria["alpha2_cut"],
            "Challenge starts must retain frequency spread and cover both target tails")

    dev = phase == "stress"
    settings = retry["development"] if dev else base["short"]
    seeds = settings["seeds"][law] if dev else retry["pilot_seeds"][law]
    info = dict(protocol_commit=plan_commit, candidate_commit=candidate_commit,
                proposal_sha256=entry["sha256"], observation_sha256=target.observation_sha256,
                law=law, training_seed=base["seed"], transition_seeds=seeds,
                formal_streams_opened=False, confirmation_streams_opened=False,
                development_receipt_sha256=None if dev else sha(receipt_path))
    stamp = law_dir/"registration.json"
    if stamp.exists():
        require(read(stamp) == info, "Archive has different transition settings")
    else:
        atomic_json(stamp, info)
    if not dev:
        copy = law_dir/"proposal.json"
        if not copy.exists():
            shutil.copyfile(entry["path"], copy)
        require(sha(copy) == entry["sha256"], "Short-chain proposal copy changed")

    steps = settings["split"] if phase == "prefix" else settings["steps"]
    restart = law_dir/"prefix.npz" if phase == "resumed" else None
    require(restart is None or restart.is_file(), "Missing exact split checkpoint")
    sample(target, {**spec, "starts": spec["start_logits"]}, retry["proposal"], seeds, steps,
           law_dir/f"{phase}.npz", restart=restart)
    print(f"{law} {phase}: {steps} steps per chain, {target.calls} likelihood calls", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", choices=LAWS, required=True)
    parser.add_argument("--phase", choices=("fit", "stress", "continuous", "prefix", "resumed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--development-receipt", type=Path)
    args = parser.parse_args()
    if args.phase == "fit":
        fit_law(args.out, args.law, *plan_registration())
        return
    base, retry, plan_commit, candidate_commit = registered()
    if args.phase != "stress":
        require(args.dev is not None and args.development_receipt is not None,
                "Short chains require a separate independent development receipt")
        qualified_development(args.development_receipt, args.dev, retry, plan_commit, candidate_commit)
    run_law(args.out, args.law, args.phase, base, retry, plan_commit, candidate_commit,
            args.development_receipt)


if __name__ == "__main__":
    main()
