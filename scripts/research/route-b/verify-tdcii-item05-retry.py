#!/usr/bin/env python3
"""Independently replay Item 05 proposal retry development and short chains."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from tdcii_item05_audit import (
    LAWS, IndependentMixture, check_shapes, digest, independent_score,
    load_arrays, replay_path, require, verify,
)
from tdcii_item05_retry_diagnostics import diagnostics


def read(path):
    return json.loads(Path(path).read_text())


def pilot_config(base, retry):
    """Bind the original target and gates to the registered retry proposal."""
    return {**base, "proposal": retry["proposal"], "pilot_seeds": retry["pilot_seeds"]}


def verify_development(dev, pilot, retry, score):
    registered = retry["development"]
    require(registered["steps"] == 2048 and registered["discard"] == 128,
            "Development screen budget changed")
    reports = {}
    for law in LAWS:
        spec = retry["proposals"][law]
        body = read(spec["path"])
        archive = dev / law / "stress.npz"
        raw = load_arrays(archive)
        nsteps = registered["steps"]
        check_shapes(raw, nsteps, f"{law} development")
        np.testing.assert_array_equal(raw["starts"], body["start_logits"],
                                      err_msg=f"{law} development starts changed")
        reference = IndependentMixture(body["tail_mixture"], pilot["proposal"], pilot["prior_bounds"])
        # The stress checkpoint supplies the trajectory and its terminal RNG states.
        replay = replay_path(raw, raw, reference, registered["seeds"][law], nsteps, score, law)
        summary = diagnostics(raw, law, registered["discard"], registered["criteria"],
                              prior_bounds=pilot["prior_bounds"])
        reports[law] = dict(metrics=summary, replay=replay, archive_sha256=digest(archive),
                            proposal_sha256=spec["sha256"], likelihood_calls=int(raw["likelihood_calls"]),
                            wall_seconds=float(raw["wall_seconds"]))
    return dict(passed=all(r["metrics"]["passed"] for r in reports.values()), laws=reports)


def verify_short(out, pilot, retry, score):
    for law in LAWS:
        digest_expected = retry["proposals"][law]["sha256"]
        require(digest(out / law / "proposal.json") == digest_expected,
                f"{law} proposal differs across development and pilot")
    result = verify(out, pilot, score_eta=score)
    require(result["diagnostics_arviz_version"] == "0.21.0",
            "Retry short-chain replay must use the original ArviZ version")
    for law in LAWS:
        raw = load_arrays(out / law / "continuous.npz")
        result["laws"][law]["tail_focus_descriptive"] = diagnostics(
            raw, law, pilot["short"]["discard"], retry["development"]["criteria"],
            prior_bounds=pilot["prior_bounds"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Short-chain archive. Omit for a development-only receipt.")
    parser.add_argument("--config", type=Path, required=True, help="Original frozen Item 05 pilot configuration.")
    parser.add_argument("--retry", type=Path, required=True, help="Registered proposal retry configuration.")
    parser.add_argument("--receipt", type=Path, help="Create a new receipt file instead of printing JSON.")
    args = parser.parse_args()

    runner = import_module("run-tdcii-item05-retry")
    base, retry, protocol_commit, candidate_commit = runner.registered()
    require(base == read(args.config), "Supplied original config differs from the registered base")
    supplied_retry = read(args.retry)
    require(supplied_retry and all(retry.get(key) == value for key, value in supplied_retry.items()),
            "Supplied retry config differs from the registered retry plan")
    pilot = pilot_config(base, retry)
    score = independent_score(pilot)
    development = verify_development(args.dev, pilot, retry, score)
    short = None
    if args.out is not None:
        require(development["passed"], "Independent development screen failed")
        short = verify_short(args.out, pilot, retry, score)
    receipt = dict(
        base_sha256=digest(args.config), retry_sha256=digest(args.retry), verifier_sha256=digest(__file__),
        protocol_commit=protocol_commit, candidate_commit=candidate_commit,
        replay_helper_sha256=digest(replay_path.__code__.co_filename),
        diagnostics_helper_sha256=digest(diagnostics.__code__.co_filename),
        development=development, short=short, eligible_to_register_formal=bool(short and short["pilot_passed"]),
        formal_started=False, confirmation_streams_opened=False,
        confirmation_streams_reserved={k: v for k, v in base["new_formal_reserved"].items()
                                       if k.startswith("confirmation")}, sampling=base["sampling"],
    )
    payload = json.dumps(receipt, allow_nan=False, indent=2) + "\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        with args.receipt.open("x") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
