#!/usr/bin/env python3
"""Independently replay the registered Item 05 G extension and apply the original gates."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from tdcii_item05_audit import digest, independent_score, load_arrays, require
from tdcii_item05_retry_diagnostics import diagnostics


PARENT = Path("results/research/route-b/v191-step05-formal-retry")
DEFAULT_OUT = PARENT.with_name("v191-step05-formal-retry-extension")


def checkpoint_name(step, suffix):
    return f"checkpoint-{step:05d}.{suffix}"


def check_archived_p(parent, cfg, first_budget):
    """Carry forward the independently verified P chain using its archive identities."""
    record = parent["laws"]["P"]
    archived = PARENT/"P"
    custody = record["checkpoint_receipts"][str(first_budget)]
    require(record["passed"] and all(record["gates"].values())
            and record["exact_checkpoint_prefixes_verified"]
            and record["proposal_sha256"] == cfg["proposals"]["P"]["sha256"]
            and record["observation_sha256"] == cfg["observation_sha256"]["P"]
            and record["production_seeds"] == cfg["production_seeds"]["P"],
            "The archived P result does not pass the registered first budget")
    require(digest(archived/"registration.json") == record["registration_sha256"]
            and digest(archived/checkpoint_name(first_budget, "npz")) == record["final_checkpoint_sha256"]
            and digest(archived/checkpoint_name(first_budget, "json")) == custody["receipt_sha256"],
            "The archived P registration, final chain, or checkpoint receipt changed")
    return record


def make_replay_view(view, out, steps, first_budget):
    """Join checked, immutable files as a temporary read-only view for replay."""
    first = PARENT/"G"
    extended = out/"G"
    require(not (out/"P").exists(), "The G extension must preserve the archived P chain")
    expected = {checkpoint_name(step, suffix)
                for step in steps if step > first_budget for suffix in ("npz", "json")}
    originals = {checkpoint_name(step, suffix)
                 for step in steps if step <= first_budget for suffix in ("npz", "json")}
    found = {f.name for f in extended.glob("checkpoint-*")}
    require(expected <= found <= expected | originals, "Missing or unregistered G extension checkpoints")
    # Compare any duplicated prefix before linking the published original.
    for name in sorted((found & originals) | {"registration.json"}):
        duplicate = extended/name
        if duplicate.exists():
            require(duplicate.is_file() and digest(duplicate) == digest(first/name),
                    f"G continuation changed the archived {name}")
    target = view/"G"
    target.mkdir()
    (target/"registration.json").symlink_to((first/"registration.json").resolve(strict=True))
    for step in steps:
        directory = first if step <= first_budget else extended
        for suffix in ("npz", "json"):
            name = checkpoint_name(step, suffix)
            (target/name).symlink_to((directory/name).resolve(strict=True))


def verify(out):
    from matplotlib.style import core  # Load styles before older ArviZ.
    import arviz as az

    started = perf_counter()
    runner = import_module("run-tdcii-item05-formal-retry-extension")
    retry_runner = import_module("run-tdcii-item05-formal-retry")
    original = import_module("verify-tdcii-item05-formal")
    retry_audit = import_module("verify-tdcii-item05-formal-retry")
    cfg, commit, pilot, parent = runner.register()
    formal_sha = digest(retry_runner.CONFIG)
    parent_receipt = PARENT/"independent-verification.json"
    first_budget = original.ORIGINAL_GATES["first_steps"]
    last_step = original.ORIGINAL_GATES["limit_steps"]
    steps = tuple(range(1536, last_step+1, 1536))
    require(cfg["formal_gates"] == pilot["formal_gates"] == original.ORIGINAL_GATES
            and cfg["extension"] == pilot["formal_extension"] == original.ORIGINAL_EXTENSION
            and cfg["peak_frequency_cuts"] == pilot["short"]["cuts"] == original.CUTS
            and cfg["sampling"] == original.PAUSES
            and tuple(cfg["checkpoint_steps"]) == steps,
            "The original gate, cap, or checkpoint schedule changed")
    require(parent["independent_replay_passed"] and parent["both_laws_verified"]
            and parent["protocol_sha256"] == formal_sha
            and parent["laws"]["G"]["extend_eligible"]
            and not (parent["confirmation_streams_opened"] or cfg["confirmation_streams_opened"]),
            "A verified and eligible first budget with sealed confirmation is required")
    require(az.__version__ == "0.21.0", "Formal diagnostics require ArviZ 0.21.0")
    p = check_archived_p(parent, cfg, first_budget)
    prior_g = parent["laws"]["G"]
    discard = cfg["formal_gates"]["discard"]
    out = Path(out)
    custody_path = out/"G"/"extension-registration.json"
    require(original.read(custody_path) == runner.custody(cfg, commit, parent),
            "The G extension registration does not match the committed plan")
    score = independent_score(pilot)
    with TemporaryDirectory(prefix="item05-g-extension-replay-") as scratch:
        view = Path(scratch)
        make_replay_view(view, out, steps, first_budget)
        result = original.verify_law(view, "G", cfg, pilot, formal_sha, score)

    original_custody = result["checkpoint_receipts"][first_budget]
    require(result["protocol_commit"] == prior_g["protocol_commit"] == parent["protocol_commit"]
            and result["registration_sha256"] == prior_g["registration_sha256"]
            and original_custody == prior_g["checkpoint_receipts"][str(first_budget)]
            and original_custody["sha256"] == prior_g["final_checkpoint_sha256"]
            and result["production_seeds"] == prior_g["production_seeds"]
            and result["replay"]["all_checkpoint_rng_chain_states_verified"] == 4*len(steps)
            and result["replay"]["rng_transitions_replayed"] == 4*last_step,
            "The replay did not preserve the verified step-12,288 state and original streams")
    raw = load_arrays(out/"G"/checkpoint_name(last_step, "npz"))
    acc = retry_audit.acc_focus(raw, pilot, discard, az)
    acc_gate = cfg["formal_gates"]["ess_tail_min"]
    axis = pilot["parameter_order"].index("N_acc_amp")
    require(acc["pooled"]["tail_ess"] == result["diagnostics"]["ess_tail"][axis],
            "ACC tail ESS differs between the focused measurement and formal diagnostics")
    target = original.read(cfg["item05_retry_config"])
    tail = diagnostics(raw, "G", discard, target["development"]["criteria"], prior_bounds=pilot["prior_bounds"])
    result.update(
        first_budget_steps=first_budget, final_budget_steps=last_step,
        acc_focus=acc,
        acc_tail_ess_passed=acc["pooled"]["tail_ess"] is not None and acc["pooled"]["tail_ess"] >= acc_gate,
        supplemental_tail_diagnostics={key: tail[key] for key in ("criteria", "ast", "global", "alpha2")},
        preserved_first_budget_sha256=original_custody["sha256"],
        extension_likelihood_calls=result["likelihood_calls"]-original_custody["likelihood_calls"],
        extension_sampling_wall_seconds=result["wall_seconds"]-original_custody["wall_seconds"],
    )
    return dict(
        extension_protocol_commit=commit, extension_protocol_sha256=digest(runner.CONFIG),
        extension_registration_sha256=digest(custody_path),
        original_formal_configuration_sha256=formal_sha,
        verifier_sha256=digest(__file__), reused_formal_verifier_sha256=digest(original.__file__),
        arviz_version=az.__version__, independent_replay_passed=True,
        original_formal_receipt_sha256=digest(parent_receipt),
        formal_extension_completed=True,
        eligible_for_confirmation_registration=bool(result["passed"] and p["passed"]),
        confirmation_streams_opened=False,
        confirmation_streams_reserved=parent["confirmation_streams_reserved"],
        sampling=cfg["sampling"],
        laws={
            "G": result,
            "P": dict(p, preserved_from_first_budget=True),
        },
        independent_verification_wall_seconds=perf_counter()-started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    payload = json.dumps(verify(args.out), allow_nan=False, indent=2)+"\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        with args.receipt.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
