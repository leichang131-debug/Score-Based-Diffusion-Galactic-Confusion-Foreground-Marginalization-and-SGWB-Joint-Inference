#!/usr/bin/env python3
"""Independently replay the registered ACC development challenges and both pilots."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter

from tdcii_budget_data import archive, read, require, sha
from tdcii_item05_acc_replay import verify_chain, mixing, exact_checkpoints
from tdcii_item05_acc_screen import judge, metrics
from tdcii_item05_audit import independent_score


def verify(out, include_short):
    now = perf_counter()
    runner = import_module("run-tdcii-item05-acc-retry")
    base, _, plan, rev = runner.registration()
    candidates, crev = runner.candidate_registry(rev)
    score = independent_score(base)
    design, bounds = plan["proposal"], base["prior_bounds"]
    dev = plan["development"]
    reports = {}
    for law, identity in candidates.items():
        proposal = read(identity["path"])
        rep = {}
        for tag, keys in dev["replicas"].items():
            path = out/"development"/tag/law/"stress.npz"
            raw = archive(path)
            require(int(raw["next_step"]) == dev["steps"], "Incomplete development trajectory")
            verify_identity(path.parent, law, rev, crev, identity["sha256"], keys[law], base["observation_sha256"][law])
            rep[tag] = dict(
                checkpoint_sha256=sha(path), proposal_sha256=identity["sha256"],
                replay=verify_chain(raw, raw, proposal, design, bounds, keys[law], dev["steps"], score, law),
                metrics=metrics(raw, law, dev["discard"], bounds),
                wall_seconds=float(raw["wall_seconds"]), likelihood_calls=int(raw["likelihood_calls"]),
            )
        decision = judge({key: value["metrics"] for key,value in rep.items()}, law, dev["acceptance"])
        reports[law] = dict(replicas=rep, acceptance=decision)
    passed = all(value["acceptance"]["passed"] for value in reports.values())
    short_results = {}
    if include_short:
        require(passed, "Independent development gates did not all pass")
        runner.qualified(out, out/"development", plan, candidates, rev, crev)
        for law, identity in candidates.items():
            root = out/"short"/law
            seeds = plan["short_seeds"][law]
            verify_identity(root, law, rev, crev, identity["sha256"], seeds, base["observation_sha256"][law])
            paths = {kind: root/f"{kind}.npz" for kind in ("continuous","prefix","resumed")}
            archives = {kind: archive(path) for kind,path in paths.items()}
            primary, prefix = archives["continuous"], archives["prefix"]
            short = plan["short"]
            require(int(primary["next_step"]) == short["steps"], "Incomplete short chain")
            fields, prefix_fields = exact_checkpoints(archives, short["split"])
            check = verify_chain(primary, prefix, read(identity["path"]), design, bounds,
                                 seeds, short["split"], score, law)
            diag = mixing(primary["theta"], primary["branch"], primary["accepted"], short, base["formal_gates"])
            short_results[law] = dict(
                passed=diag["passed"], exact_checkpoint_recovery=True,
                matched_fields=fields, prefix_fields=prefix_fields, replay=check, diagnostics=diag,
                supplemental=metrics(primary, law, short["discard"], bounds),
                checkpoint_sha256={kind: sha(path) for kind,path in paths.items()},
                seconds={kind: float(raw["wall_seconds"]) for kind,raw in archives.items()},
                likelihood_calls=int(primary["likelihood_calls"]),
            )
    return dict(
        plan_commit=rev, candidate_commit=crev, plan_sha256=sha(runner.CONFIG), verifier_sha256=sha(__file__),
        independent_replay_passed=True, development_passed=passed, development=reports,
        short=short_results, formal_registration_eligible=bool(
            passed and short_results and all(x["passed"] for x in short_results.values())),
        formal_streams_opened=False, confirmation_streams_opened=False, sampling=plan["sampling"],
        independent_verification_wall_seconds=perf_counter()-now,
    )


def verify_identity(root, law, rev, crev, proposal, seeds, observation):
    expected = dict(law=law, plan_commit=rev, candidate_commit=crev, proposal_sha256=proposal,
                    observation_sha256=observation, seeds=seeds, formal_streams_opened=False,
                    confirmation_streams_opened=False)
    require(read(root/"registration.json") == expected, "Trajectory registration custody changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--include-short", action="store_true")
    args = parser.parse_args()
    result = verify(args.out, args.include_short)
    with args.receipt.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
