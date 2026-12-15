#!/usr/bin/env python3
"""Recompute G retry recovery and mixing while preserving the accepted P pilot."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


BRANCHES = ("global_joint", "conditional_ridge", "peak_frequency_region")
PRIOR_PILOT = Path("results/research/route-b/p66-tdcii-lc59")
PRIOR_PILOT_PLAN = "b51eb25a80026a91080887497b563b10f6e1415d13b16f55b867a28d619fd3f6"
PRIOR_PILOT_RECEIPT = "9c7363abf850faef4465d9fb62625f924f217268caa8a20ead498591d3229cc1"
PRIOR_VERIFIER = "1dc63cabb7ff797e263266da641990bdee37e78e12d772597fd38abd2a09d1e0"
PHASES = ("continuous", "split", "resumed")
UNCHANGED = (
    "scope",
    "model",
    "training_seed",
    "lambda_value",
    "weight_sha256",
    "prior",
    "positions",
    "parameter_sampling_coordinates",
    "short_chain",
    "supplemental_short_chain",
    "formal_gates",
    "resources",
    "formal_sampling_authorized",
    "p66_long_chains_paused",
)


def evidence_digests(read, digest, require, plan):
    previous = PRIOR_PILOT / "plan.json"
    receipt = PRIOR_PILOT / "short-acceptance.json"
    require(digest(previous) == PRIOR_PILOT_PLAN and digest(receipt) == PRIOR_PILOT_RECEIPT,
            "The archived first LC5.9 qualification has changed")
    first = read(previous)
    require(all(first[k] == plan[k] for k in UNCHANGED),
            "The retry changed a frozen target, prior or acceptance setting")
    require(plan["laws"] == {"G": first["laws"]["G"]}, "Expected only the original G observation")

    required = {previous, receipt, PRIOR_PILOT / "target-replay.json", PRIOR_PILOT / "handoff.json"}
    for law in ("G", "P"):
        required.add(PRIOR_PILOT / law / "proposal.json")
        required.update(PRIOR_PILOT / law / phase / "checkpoint.npz" for phase in PHASES)
    pinned = {Path(path): sha for path, sha in plan["original_pilot"].items()}
    require(required <= set(pinned), "Missing original LC5.9 pilot pins")
    for path, sha in pinned.items():
        require(digest(path) == sha, f"Changed frozen original pilot file {path}")
    for path, sha in plan["hashes"].items():
        require(digest(Path(path)) == sha, f"Changed retry preregistration dependency {path}")
    require(all(plan["hashes"].get(k) == v for k, v in first["hashes"].items()),
            "Retry dropped a dependency of the original frozen likelihood")
    return first, receipt


def verify_stream_plan(require, first, plan):
    old = first["streams"]
    new = plan["streams"]
    reserved = ("production_reserved", "confirmation_1_reserved", "confirmation_2_reserved")
    require(all(new[k] == old[k] for k in reserved), "Reserved formal or replication stream changed")
    original_masters = {value for value in old.values() if value is not None}
    fresh = {new["pilot"], new["proposal_fit"]}
    require(len(fresh) == 2 and not fresh & original_masters
            and all(type(value) is int and value > 0 for value in fresh),
            "Retry proposal fitting and pilot require separate fresh master keys")


def pilot_keys(report):
    return {tuple(row) for field in ("initialization_keys", "transition_keys")
            for row in report["identity"][field]}


def verify_branches(run, plan, retry, digest, require):
    root = run / "G"
    discard = plan["short_chain"]["pilot_discard"]
    expected_steps = dict(continuous=plan["short_chain"]["pilot_steps"],
                          split=plan["short_chain"]["pilot_split"],
                          resumed=plan["short_chain"]["pilot_steps"])
    labels, sidecar_hashes = {}, {}
    for phase in PHASES:
        checkpoint = root / phase / "checkpoint.npz"
        sidecar = root / phase / "branches.npz"
        with np.load(checkpoint, allow_pickle=False) as archive, np.load(sidecar, allow_pickle=False) as audit:
            require(set(audit.files) == {"kernel", "checkpoint_sha256"}, f"Wrong branch sidecar fields {phase}")
            require(str(audit["checkpoint_sha256"]) == retry["checkpoint_sha256"][phase] == digest(checkpoint),
                    f"Branch sidecar references another checkpoint {phase}")
            kernel = audit["kernel"]
            require(kernel.shape == (4, expected_steps[phase]) and kernel.dtype == np.uint8
                    and np.isin(kernel, range(len(BRANCHES))).all(), f"Wrong kernel labels {phase}")
            np.testing.assert_array_equal(kernel != 0, archive["local"],
                                          err_msg=f"Branch tags and inherited local flag differ {phase}")
            labels[phase] = kernel
        sidecar_hashes[phase] = digest(sidecar)
    np.testing.assert_array_equal(labels["continuous"], labels["resumed"],
                                  err_msg="Continuous versus resumed kernel labels")
    np.testing.assert_array_equal(labels["split"], labels["resumed"][:, :expected_steps["split"]],
                                  err_msg="Stopped prefix kernel labels")
    with np.load(root / "continuous" / "checkpoint.npz", allow_pickle=False) as archived:
        draws = archived["draws"]
        actions_all = archived["actions"]
        previous = np.concatenate((np.asarray(retry["identity"]["starts"])[:, None], draws[:, :-1]), axis=1)
        for index, updated_axes in ((1, plan["proposal_design"]["conditional_axes"]), (2, [9])):
            frozen_axes = np.setdiff1d(np.arange(draws.shape[-1]), updated_axes)
            moved = (labels["continuous"] == index) & (actions_all == 2)
            np.testing.assert_array_equal(draws[moved][:, frozen_axes], previous[moved][:, frozen_axes],
                                          err_msg=f"Proposal changed unregistered axes in branch {BRANCHES[index]}")
        actions = actions_all[:, discard:]
        fp = draws[:, discard:, 9]
    retained = labels["continuous"][:, discard:]
    report = {}
    for i, label in enumerate(BRANCHES):
        selected = retained == i
        counts = selected.sum(axis=1)
        accepted = (selected & (actions == 2)).sum(axis=1)
        counts_total = int(counts.sum())
        require(counts_total > 0 and np.all(counts > 0), f"Unexercised production proposal branch {label}")
        crossings = {}
        for cut in plan["short_chain"]["regions"]:
            mask = fp < cut
            changes = mask[:, 1:] != mask[:, :-1]
            crossings[str(cut)] = (changes & selected[:, 1:]).sum(axis=1).tolist()
        report[label] = dict(
            attempted_per_chain=counts.tolist(), accepted_per_chain=accepted.tolist(),
            rate=float(accepted.sum() / counts_total), crossings_per_chain=crossings,
        )
    for cut in plan["short_chain"]["regions"]:
        total = np.sum([r["crossings_per_chain"][str(cut)] for r in report.values()], axis=0)
        np.testing.assert_array_equal(total, retry["peak_frequency_regions"][str(cut)]["crossings_per_chain"])
    return dict(exact_kernel_label_recovery=True, prefix_kernel_labels_exact=True,
                sidecar_sha256=sidecar_hashes, branches=report)


def verify(registered_plan, run):
    parser = PRIOR_PILOT / "verify-short.py"
    # Check the verification implementation itself before importing it.
    import hashlib
    require_sha = hashlib.sha256(parser.read_bytes()).hexdigest()
    if require_sha != PRIOR_VERIFIER:
        raise ValueError("Changed original verifier")

    base = runpy.run_path(str(parser))
    read, digest, require = (base[k] for k in ("read", "digest", "require"))
    new_plan = read(registered_plan)
    original, old_receipt = evidence_digests(read, digest, require, new_plan)
    verify_stream_plan(require, original, new_plan)
    original_report = base["verify"](PRIOR_PILOT / "plan.json", PRIOR_PILOT)
    saved = read(old_receipt)
    require(original_report == saved, "Could not replay original P acceptance and G failure")
    require(not saved["pilot_passed"] and not saved["laws"]["G"]["pilot_passed"]
            and saved["laws"]["P"]["pilot_passed"], "Expected first G failure and preserved P pass")
    low_cut = str(original["supplemental_short_chain"]["lower_cut"])
    require(saved["laws"]["G"]["peak_frequency_regions"][low_cut]["crossings_per_chain"][3] == 0,
            "Missing first G chain-4 low-tail failure")

    plan_sha = digest(registered_plan)
    proposal_sha = digest(run / "G" / "proposal.json")
    marker = run / "G" / "proposal-freeze.json"
    require(read(marker) == {"plan_sha256": plan_sha, "proposal_sha256": proposal_sha},
            "G retry proposal freeze marker differs from the verified files")
    retry = base["replay_law"](
        run, "G", new_plan, plan_sha,
        np.asarray(original["prior"]["bounds_code"], dtype=float),
        digest(registered_plan.with_name("run-short.py")),
    )
    require(not (pilot_keys(retry) & (pilot_keys(saved["laws"]["G"]) | pilot_keys(saved["laws"]["P"]))),
            "G retry reused a first-attempt random stream")

    branch_report = verify_branches(run, new_plan, retry, digest, require)
    paired = bool(retry["pilot_passed"] and saved["laws"]["P"]["pilot_passed"])
    return dict(
        replay_passed=True,
        pilot_passed=paired,
        original_G_pilot_passed=False,
        G_retry_pilot_passed=retry["pilot_passed"],
        original_P_pilot_passed=True,
        paired_pilot_passed=paired,
        formal_chain_ready_after_separate_freeze=paired,
        formal_chain_executed=False,
        p66_long_chains_paused=True,
        plan_sha256=plan_sha,
        retry_G_proposal_freeze_sha256=digest(marker),
        original_pilot_receipt_sha256=digest(old_receipt),
        original_P_proposal_sha256=saved["laws"]["P"]["identity"]["proposal_sha256"],
        original_P_checkpoints_sha256=saved["laws"]["P"]["checkpoint_sha256"],
        original_G_critical_cut_crossings_per_chain=(
            saved["laws"]["G"]["peak_frequency_regions"][low_cut]["crossings_per_chain"]
        ),
        laws={"G": dict(retry, branch_replay=branch_report)},
        preserved_P_pilot=dict(
            pilot_passed=True,
            exact_recovery=saved["laws"]["P"]["gates"]["exact_recovery"],
            retained_critical_cut_crossings_per_chain=(
                saved["laws"]["P"]["peak_frequency_regions"][low_cut]["crossings_per_chain"]
            ),
            evidence_path=str(old_receipt),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.plan, args.run), indent=2, sort_keys=True, allow_nan=False))
