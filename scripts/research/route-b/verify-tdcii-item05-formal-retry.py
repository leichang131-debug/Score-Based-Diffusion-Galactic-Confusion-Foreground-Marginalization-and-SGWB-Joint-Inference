#!/usr/bin/env python3
"""Independently replay Item 05 retry production and apply the original gates."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np

from tdcii_item05_audit import LAWS, digest, finite, independent_score, load_arrays, require
from tdcii_item05_retry_diagnostics import crossing_record, diagnostics


def quantile_tails(draws, az):
    if np.ptp(draws) == 0:
        return {key: None for key in ("tail_ess", "lower_05_ess", "upper_95_ess")}
    return {
        "tail_ess": finite(az.ess(draws, method="tail")),
        "lower_05_ess": finite(az.ess(draws, method="quantile", prob=.05)),
        "upper_95_ess": finite(az.ess(draws, method="quantile", prob=.95)),
    }


def acc_focus(raw, pilot, discard, az):
    """Report both ACC tails, with pooled thresholds for comparable dwell counts."""
    axis = pilot["parameter_order"].index("N_acc_amp")
    theta = raw["theta"]
    kept = theta[:, discard:, axis]
    halves = np.split(kept, 2, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pooled = quantile_tails(kept, az)
        chains = [
            dict(chain=i+1, full=quantile_tails(kept[i], az),
                 first=quantile_tails(halves[0][i], az),
                 second=quantile_tails(halves[1][i], az))
            for i in range(len(kept))
        ]
    regions = {}
    low, high = np.quantile(kept, [.05, .95])
    prior = pilot["prior_bounds"][axis]
    for label, q, upper in [("lower", low, False), ("upper", high, True)]:
        regions[label] = crossing_record(theta, raw["proposal_eta"], raw["branch"][:, discard:],
                                         raw["accepted"][:, discard:], discard, axis, q, prior, upper=upper)
    return dict(pooled=pooled, per_chain=chains, pooled_quantile_regions=regions)


def verify(out, config_path=None, selected_law=None):
    from matplotlib.style import core  # Load styles before older ArviZ.
    import arviz as az

    start = perf_counter()
    runner = import_module("run-tdcii-item05-formal-retry")
    original = import_module("verify-tdcii-item05-formal")
    # The run registry checks candidate, input and receipt hashes independently
    # of the checkpoint replay and has no sampling side effect.
    cfg, commit = runner.register()
    config_path = Path(config_path) if config_path is not None else runner.CONFIG
    require(config_path.resolve() == runner.CONFIG.resolve(), "Use the registered retry configuration")
    pilot = runner.pilot_config(cfg)
    require(cfg["formal_gates"] == pilot["formal_gates"] == original.ORIGINAL_GATES
            and cfg["extension"] == pilot["formal_extension"] == original.ORIGINAL_EXTENSION
            and cfg["peak_frequency_cuts"] == pilot["short"]["cuts"] == original.CUTS
            and cfg["sampling"] == original.PAUSES
            and tuple(cfg["checkpoint_steps"]) == tuple(range(1536, 12289, 1536)),
            "Inherited formal gates, pause states or checkpoint schedule changed")
    require(az.__version__ == "0.21.0", "Formal diagnostics require ArviZ 0.21.0")
    out = Path(out)
    require(not list(out.glob("checkpoint-*")), "Unexpected checkpoint at production root")
    protocol_sha = digest(config_path)
    score_eta = independent_score(pilot)
    retry = original.read(cfg["item05_retry_config"])
    laws = LAWS if selected_law is None else (selected_law,)
    results = {}
    for law in laws:
        result = original.verify_law(out, law, cfg, pilot, protocol_sha, score_eta)
        require(result["protocol_commit"] == commit, f"{law} was run under another registration")
        checkpoint = out/law/f"checkpoint-{cfg['checkpoint_steps'][-1]:05d}.npz"
        raw = load_arrays(checkpoint)
        discard = cfg["formal_gates"]["discard"]
        tail = diagnostics(raw, law, discard, retry["development"]["criteria"], prior_bounds=pilot["prior_bounds"])
        result["supplemental_tail_diagnostics"] = {
            key: tail[key] for key in ("criteria", "ast", "global", "alpha2")
        }
        if law == "P":
            focus = result["focal_p_diagnostics"]
            focus["acc_quantile_tail_diagnostics"] = acc_focus(raw, pilot, discard, az)
            focus["chain_1_global_gap"] = tail["global"][0]["longest_no_global_accept"]
            focus["chain_4_alpha2_upper_region"] = tail["alpha2"]["per_chain"][3]
            focus["chain_4_alpha2_tail_ess"] = {
                phase: row["alpha2"] for phase, row in tail["alpha2"]["p4_tail_ess_descriptive"].items()
            }
        results[law] = result
    complete = selected_law is None
    if complete:
        require(results["G"]["numeric_environment"] == results["P"]["numeric_environment"],
                "G/P were not run on the same registered host and numeric runtime")
    passed = complete and all(record["passed"] for record in results.values())
    return dict(
        protocol_commit=commit, protocol_sha256=protocol_sha,
        short_configuration_sha256=digest(cfg["item05_pilot_config"]),
        short_independent_receipt_sha256=digest(cfg["short_independent_path"]),
        verifier_sha256=digest(__file__), legacy_verifier_sha256=digest(original.__file__),
        replay_helper_sha256=digest(original.replay_path.__code__.co_filename),
        diagnostics_helper_sha256=digest(diagnostics.__code__.co_filename),
        production_master=cfg["streams"]["production_master"], arviz_version=az.__version__,
        independent_replay_passed=True, both_laws_verified=complete,
        scope="v1.9.1 Item 05 tail-aware formal first budget",
        formal_first_budget_passed=passed, eligible_for_confirmation_registration=passed,
        confirmation_streams_opened=False, confirmation_streams_reserved={
            key: value for key, value in cfg["streams"].items() if key.startswith("confirmation")
        },
        laws=results, sampling=cfg["sampling"], independent_verification_wall_seconds=perf_counter()-start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--law", choices=LAWS, help="Diagnostic replay of one law, without a paired verdict.")
    args = parser.parse_args()
    result = verify(args.out, args.config, args.law)
    payload = json.dumps(result, allow_nan=False, indent=2)+"\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        with args.receipt.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
