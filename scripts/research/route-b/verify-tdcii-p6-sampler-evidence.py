#!/usr/bin/env python3
"""Audit P6.5 archived draws, counters, frozen inputs and rejected failure paths."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from sgwb_diffusion.inference.p6_delayed_mh import DelayedMH, Density
from sgwb_diffusion.inference.p6_diagnostics import diagnose


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b"


def load(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def log_gaussian(theta):
    return -float(theta @ theta) / 2


class InjectedFailure(Exception):
    nfe = 7


def fail(_):
    raise InjectedFailure


def audit_failure_paths():
    s = DelayedMH.initialize([0., 0.], [1., 1.], 42, log_gaussian)
    rng = s.rng.bit_generator.state
    try:
        s.advance(fail)
    except InjectedFailure:
        pass
    else:
        raise ValueError("Numerical failure was silently classified as a rejection")
    check(s.rng.bit_generator.state == rng, "Failure changed proposal RNG")
    np.testing.assert_array_equal(s.theta, [0., 0.])
    check(s.counts["attempted_transitions"] == 0 and s.counts["numerical_failures"] == 1,
          "Failure was included in retained sampling")
    check(s.counts["ode_nfe"] == 7 and s.counts["full_target_calls"] == 2,
          "Failure cost was lost")
    s.advance(lambda _: Density(0., 3), inside=lambda _: False)
    check(s.counts["prior_rejections"] == 1 and s.counts["full_target_calls"] == 2,
          "Prior rejection called the full target")
    s = DelayedMH.initialize([0., 0.], [1., 1.], 42, log_gaussian, log_gaussian)
    try:
        s.advance(log_gaussian, lambda _: -np.inf)
    except ValueError as e:
        check("Proxy must be finite" in str(e), "Unexpected proxy exception")
    else:
        raise ValueError("Zero-support proxy was silently accepted")
    check(s.counts["full_target_calls"] == 1 and s.counts["numerical_failures"] == 1,
          "Invalid proxy called the full target")
    return {"failed_ode_cost_counted": True, "failed_transition_rng_unchanged": True,
            "prior_reject_skips_target": True, "zero_proxy_support_detected": True}


def audit_archives(paths, hashes, expected_counts, stats, warmup, region, delayed, transitions):
    draws = []
    for path, expected_hash, counts in zip(paths, hashes, expected_counts, strict=True):
        check(digest(path) == expected_hash, f"SHA-256 mismatch for {path}")
        with np.load(path, allow_pickle=False) as archive:
            history = archive["draws"]
            outcomes = archive["outcomes"]
            identity = json.loads(archive["identity"].item())
            scale = archive["scale"]
            np.testing.assert_array_equal(history[-1], archive["theta"])
            check(np.isfinite(archive["value"]), f"Invalid terminal density in {path}")
        state, _, _ = DelayedMH.load(path, identity, scale)
        try:
            DelayedMH.load(path, identity | {"changed": True}, scale)
        except ValueError:
            pass
        else:
            raise ValueError(f"Changed identity passed checkpoint validation for {path}")
        check(len(history) == transitions and np.isfinite(history).all(), f"Invalid draws in {path}")
        check(all(state.counts[k] == counts[k] for k in state.counts), f"Counts mismatch in {path}")
        accepted = np.count_nonzero(outcomes == "accepted")
        rejected = np.count_nonzero(outcomes == "stage_two")
        prior = np.count_nonzero(outcomes == "prior")
        screened = np.count_nonzero(outcomes == "stage_one")
        check(sum((accepted, rejected, prior, screened)) == transitions, "Invalid action label")
        check(accepted == counts["stage_two_passes"] and prior == counts["prior_rejections"],
              "Stage or prior count mismatch")
        check(accepted + rejected == counts["stage_one_passes"] == counts["full_target_calls"] - 1,
              "Full target accounting mismatch")
        check(counts["proxy_calls"] == (1 + transitions - prior if delayed else 0),
              "Proxy accounting mismatch")
        check(counts["numerical_failures"] == 0 and (delayed or screened == 0),
              "Unexpected failure or screening in completed chain")
        draws.append(history)
    replay = diagnose(np.stack(draws), warmup, region)
    for key in ("rhat_rank", "ess_bulk", "ess_tail", "mean_mcse"):
        actual = [np.nan if v is None else v for v in replay[key]]
        expected = [np.nan if v is None else v for v in stats[key]]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    if region is not None:
        check(replay["region"] == stats["region"], "Region statistics mismatch")
    return sum(c["full_target_calls"] for c in expected_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence
    oracle = load(evidence / "oracle.json")
    physical = load(evidence / "physical.json")
    generation = load(evidence / "gp/generation.json")
    known_path = CONFIG / "tdcii-p6-sampler-preflight.json"
    physical_path = CONFIG / "tdcii-p6-physical-sampler-smoke.json"
    known = load(known_path)
    smoke = load(physical_path)
    check(oracle["status"] == "passed" and oracle["config_sha256"] == digest(known_path),
          "Oracle completion or protocol identity mismatch")
    check(physical["status"] == "short_chain_probe_completed"
          and physical["config_sha256"] == digest(physical_path)
          and physical["oracle_sha256"] == digest(evidence / "oracle.json"),
          "Physical completion or configuration identity mismatch")
    check(not physical["truth_read"] and not physical["p5_locked_read"], "Physical isolation mismatch")

    known_calls = {}
    for spec in known["targets"]:
        for method in known["sampler"]["methods"]:
            case = f"{spec['id']}/{method}"
            receipt = oracle["runs"][case]
            check(receipt["restart_exact"] and all(receipt["gates"].values()), f"Oracle gate failed {case}")
            paths = [evidence / "oracle-chains" / case / f"{i}.npz" for i in range(4)]
            known_calls[case] = audit_archives(
                paths, receipt["archive_sha256"], receipt["counts"], receipt["diagnostics"],
                known["sampler"]["warmup_draws_per_chain"], spec.get("mode_region"),
                method == "delayed_acceptance_mh", known["sampler"]["maximum_transitions_per_chain"])
    physical_calls, physical_gates = {}, {}
    thresholds = load(CONFIG / "tdcii-p6-matrix.json")["acceptance"]["mcmc"]
    for law in smoke["laws"]:
        pair, = [row for row in generation["bundles"]
                 if row["run"]["method"] == smoke["method"] and row["run"]["cell"] == law]
        bundle = evidence / "gp" / pair["archive"]
        check(digest(bundle) == pair["sha256"], f"Invalid input bundle for {law}")
        with np.load(bundle, allow_pickle=False) as archive:
            check(set(archive.files) == {"fft_xyz", "frequency_hz", "run_token"}, "Extra inference fields")
        record = physical["laws"][law]
        check(record["tail_gate"]["passed"], f"Tail gate failed for {law}")
        for method in smoke["methods"]:
            receipt = record["runs"][method]
            paths = [evidence / "physical-chains" / law / f"{method}-{i}.npz" for i in range(4)]
            for path in paths:
                with np.load(path, allow_pickle=False) as archive:
                    identity = json.loads(archive["identity"].item())
                    check(identity["bundle_sha256"] == pair["sha256"] and identity["method"] == method
                          and identity["weights_sha256"] == pair["run"]["weights_sha256"],
                          f"Invalid target identity in {path}")
            physical_calls[f"{law}/{method}"] = audit_archives(
                paths, receipt["archive_sha256"], receipt["chains"], receipt["diagnostics"], smoke["warmup"],
                {"axis": 9, "upper_exclusive": -2.5}, method == "delayed_acceptance_mh", smoke["transitions"])
            stats = receipt["diagnostics"]
            bulk = min(stats["ess_bulk"]) if None not in stats["ess_bulk"] else None
            tail = min(stats["ess_tail"]) if None not in stats["ess_tail"] else None
            rhat = max(stats["rhat_rank"]) if None not in stats["rhat_rank"] else None
            mixed = (rhat is not None and rhat <= thresholds["rhat_max"]
                     and bulk is not None and bulk >= thresholds["bulk_ess_min"]
                     and tail is not None and tail >= thresholds["tail_ess_min"])
            physical_gates[f"{law}/{method}"] = {
                "formal_mixing_passed": mixed,
                "min_bulk_ess_per_hour": (bulk * 3600 / sum(row["wall_seconds"] for row in receipt["chains"])
                                          if mixed else None),
            }
    report = {"status": "passed", "oracle_full_target_calls": known_calls,
              "physical_full_target_calls": physical_calls, "physical_mixing": physical_gates,
              "failure_paths": audit_failure_paths()}
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
