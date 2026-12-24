#!/usr/bin/env python3
"""Independently replay both registered ACC-aware Item 05 confirmation batches."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from tdcii_item05_audit import LAWS, digest, independent_score, load_arrays, require

BATCHES = ("confirmation_1", "confirmation_2")
LAW_REPLAY = import_module("verify-tdcii-item05-acc-formal")
FIRST_RECEIPT = "first-budget-verification.json"


def expected_names(steps):
    return {f"checkpoint-{step:05d}.{suffix}" for step in steps for suffix in ("npz", "json")}


def selection(runner, original, plan, base_cfg, batch, law, steps):
    cfg = runner.batch_config(plan, base_cfg, batch, law, steps=steps)
    require(cfg["formal_gates"] == original.ORIGINAL_GATES
            and cfg["extension"] == original.ORIGINAL_EXTENSION
            and cfg["sampling"] == original.PAUSES
            and cfg["peak_frequency_cuts"] == original.CUTS
            and cfg["acc_focus"]["p_mcse_cap"] == .4
            == plan["comparison"]["quantile_absolute_criteria"]["N_acc_amp"]["max_mcse_each"]
            and tuple(cfg["checkpoint_steps"]) == tuple(range(1536, steps+1, 1536)),
            "The confirmation changed an original formal criterion or checkpoint schedule")
    return cfg


def verified_law(out, batch, law, cfg, pilot, commit, protocol_sha, score):
    result = LAW_REPLAY.verify_law(out/batch, law, cfg, pilot, commit, protocol_sha, score,
                                   cfg["acc_focus"]["p_mcse_cap"])
    require(result["protocol_commit"] == commit and result["exact_checkpoint_prefixes_verified"]
            and result["replay"]["rng_transitions_replayed"] == 4*cfg["checkpoint_steps"][-1]
            and result["replay"]["all_checkpoint_rng_chain_states_verified"] == 4*len(cfg["checkpoint_steps"]),
            f"{batch}/{law} replay or registration does not match the frozen stages")
    return result


def first_budget(runner, original, out, plan, commit, base_cfg, pilot, batch, law, score):
    protocol_sha = digest(runner.CONFIG)
    steps = original.ORIGINAL_GATES["first_steps"]
    cfg = selection(runner, original, plan, base_cfg, batch, law, steps)
    directory = out/batch/law
    stamp = directory/"confirmation-registration.json"
    require(original.read(stamp) == runner.custody(plan, commit, base_cfg, batch, law),
            f"{batch}/{law} confirmation custody differs")
    # Replay only the registered first-budget prefixes, even after an approved extension.
    with TemporaryDirectory(prefix="item05-confirmation-first-budget-") as tmp:
        view = Path(tmp)/batch/law
        view.mkdir(parents=True)
        for name in expected_names(cfg["checkpoint_steps"]) | {"registration.json"}:
            (view/name).symlink_to((directory/name).resolve(strict=True))
        result = verified_law(Path(tmp), batch, law, cfg, pilot, commit, protocol_sha, score)
    return dict(
        protocol_commit=commit, protocol_sha256=protocol_sha,
        verifier_sha256=digest(__file__), batch=batch, law=law,
        independent_replay_passed=True, formal_first_budget_passed=result["passed"],
        extend_eligible=result["extend_eligible"], confirmation_registration_sha256=digest(stamp),
        result=result, sampling=cfg["sampling"],
    )


def verify_final_law(runner, original, out, plan, commit, base_cfg, pilot, batch, law, score):
    protocol_sha = digest(runner.CONFIG)
    directory = out/batch/law
    stamp = directory/"confirmation-registration.json"
    stamp_sha = digest(stamp)
    require(original.read(stamp) == runner.custody(plan, commit, base_cfg, batch, law),
            f"{batch}/{law} confirmation custody differs")
    receipt_path = directory/FIRST_RECEIPT
    receipt = original.read(receipt_path)
    first, limit = (original.ORIGINAL_GATES[k] for k in ("first_steps", "limit_steps"))
    cfg_first = selection(runner, original, plan, base_cfg, batch, law, first)
    files = {p.name for p in directory.glob("checkpoint-*")}
    steps = first if files == expected_names(cfg_first["checkpoint_steps"]) else limit
    cfg = selection(runner, original, plan, base_cfg, batch, law, steps)
    require(files == expected_names(cfg["checkpoint_steps"]),
            f"{batch}/{law} has incomplete or unexpected registered checkpoints")
    initial = receipt["result"]
    require(receipt["batch"] == batch and receipt["law"] == law
            and receipt["protocol_commit"] == commit and receipt["protocol_sha256"] == protocol_sha
            and receipt["verifier_sha256"] == digest(__file__) and receipt["independent_replay_passed"]
            and receipt["confirmation_registration_sha256"] == stamp_sha and receipt["sampling"] == cfg["sampling"]
            and receipt["formal_first_budget_passed"] == initial["passed"]
            and receipt["extend_eligible"] == initial["extend_eligible"]
            and ((steps == first and not initial["extend_eligible"])
                 or (steps == limit and initial["extend_eligible"])),
            f"{batch}/{law} full trajectory differs from the independently verified first-budget decision")
    result = verified_law(out, batch, law, cfg, pilot, commit, protocol_sha, score)
    require(all(initial["checkpoint_receipts"][str(i)] == result["checkpoint_receipts"][i]
                for i in cfg_first["checkpoint_steps"])
            and initial["registration_sha256"] == result["registration_sha256"]
            and initial["final_checkpoint_sha256"] == result["checkpoint_receipts"][first]["sha256"]
            and initial["production_seeds"] == result["production_seeds"],
            f"{batch}/{law} changed its first-budget custody")
    start = load_arrays(directory/f"checkpoint-{first:05d}.npz")
    recomputed = original.formal_diagnostics(start, cfg_first, pilot)
    for key in ("gates", "passed", "extension_gates", "extend_eligible"):
        require(recomputed[key] == initial[key], f"{batch}/{law} first-budget gate {key} differs on replay")
    raw = start if steps == first else load_arrays(directory/f"checkpoint-{steps:05d}.npz")
    discard = cfg["formal_gates"]["discard"]
    return result, raw, initial, receipt_path, stamp_sha, steps, discard


def verify(out, batch=None, law=None):
    from matplotlib.style import core  # Load styles before ArviZ 0.21.
    import arviz as az

    started = perf_counter()
    runner = import_module("run-tdcii-item05-acc-confirmations")
    original = import_module("verify-tdcii-item05-formal")
    out = Path(out) if out is not None else runner.OUT
    plan, commit, base_cfg, pilot = runner.register()
    require(az.__version__ == "0.21.0", "Confirmation diagnostics require ArviZ 0.21.0")
    require(set(plan["batches"]) == set(BATCHES), "Expected only the two registered confirmation batches")
    score = independent_score(pilot)
    if batch is not None:
        receipt = first_budget(runner, original, out, plan, commit, base_cfg, pilot, batch, law, score)
        receipt["independent_verification_wall_seconds"] = perf_counter()-started
        return receipt

    from tdcii_item05_confirm_stats import compare

    require({x.name for x in out.iterdir() if x.is_dir()} == set(BATCHES),
            "Unexpected simulation or missing batch in the confirmation root")
    batches, thetas = {}, {}
    numeric_environment = None
    for name in BATCHES:
        require({x.name for x in (out/name).iterdir() if x.is_dir()} == set(LAWS),
                f"Unexpected simulation or missing law in {name}")
        records, thetas[name] = {}, {}
        for label in LAWS:
            result, raw, initial, receipt_path, stamp_sha, steps, discard = verify_final_law(
                runner, original, out, plan, commit, base_cfg, pilot, name, label, score,
            )
            result.update(
                final_budget_steps=steps,
                first_budget_extended=steps > original.ORIGINAL_GATES["first_steps"],
                first_budget_receipt_sha256=digest(receipt_path),
                confirmation_registration_sha256=stamp_sha,
                extension_likelihood_calls=result["likelihood_calls"]-initial["likelihood_calls"],
                extension_sampling_wall_seconds=result["wall_seconds"]-initial["wall_seconds"],
            )
            records[label] = result
            thetas[name][label] = raw["theta"][:, discard:]
            if numeric_environment is None:
                numeric_environment = result["numeric_environment"]
            require(result["numeric_environment"] == numeric_environment,
                    "Confirmation batches used different registered hosts or numerical environments")
        batches[name] = dict(laws=records, passed=all(result["passed"] for result in records.values()))
    comparisons = {label: compare(thetas[BATCHES[0]][label], thetas[BATCHES[1]][label], plan["comparison"])
                   for label in LAWS}
    require(all(c["count"] == 38 and len(c["metrics"]) == 38 for c in comparisons.values()),
            "Both laws must retain all 76 frozen comparison endpoints")
    focus_passed = {batch: {law: r["acc_precision_passed"] for law, r in b["laws"].items()}
                    for batch, b in batches.items()}
    metric = comparisons["P"]["metrics"]["parameter/N_acc_amp/quantile/0.025"]
    for batch, label in zip(BATCHES, ("first", "second"), strict=True):
        require(metric["gates"][f"{label}_absolute_mcse"] == focus_passed[batch]["P"],
                f"{batch}/P focused ACC MCSE differs from batch comparison")
    passed = (all(b["passed"] for b in batches.values())
              and all(v for laws in focus_passed.values() for v in laws.values())
              and all(c["passed"] for c in comparisons.values()))
    return dict(
        protocol_commit=commit, protocol_sha256=digest(runner.CONFIG),
        verifier_sha256=digest(__file__), legacy_replay_verifier_sha256=digest(original.__file__),
        acc_formal_verifier_sha256=digest(LAW_REPLAY.__file__), acc_precision_pass_by_batch=focus_passed,
        arviz_version=az.__version__, independent_replay_passed=True,
        confirmation_streams_opened=True, confirmation_roots={k: plan["batches"][k]["root"] for k in BATCHES},
        sampling=base_cfg["sampling"], batches=batches, comparisons=comparisons,
        eligible_for_item_06=passed, independent_verification_wall_seconds=perf_counter()-started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--first-budget", action="store_true")
    parser.add_argument("--batch", choices=BATCHES)
    parser.add_argument("--law", choices=LAWS)
    args = parser.parse_args()
    if not (args.first_budget and args.batch and args.law
            or not args.first_budget and not args.batch and not args.law):
        parser.error("--first-budget, --batch and --law must be used together")
    payload = json.dumps(verify(args.out, args.batch, args.law), allow_nan=False, indent=2)+"\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        with args.receipt.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
