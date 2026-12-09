#!/usr/bin/env python3
"""Recompute the P6.6 gates for an imported A800 attempt before archiving it."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.inference import p66_evidence as evidence
from sgwb_diffusion.inference.p66_evidence import digest, run_streams

SAMPLER = runpy.run_path(str(Path(__file__).with_name("sample-tdcii-p66.py")))
M = SAMPLER["M"]
R = SAMPLER["R5"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(args, *, emit=True):
    protocol, matrix, _, _ = SAMPLER["P"]["registry"]()
    settings = M["read"](SAMPLER["SETTINGS"])
    gates = matrix["acceptance"]["mcmc"]
    report = M["read"](args.audit)
    identity = report["identity"]
    admission = M["read"](args.admission)
    target = M["read"](args.target)
    contract = target["contract"]
    require(digest(args.target) == identity["receipt_sha256"] and target["qualified"] is True
            and contract["generation_sha256"] == identity["generation_sha256"]
            and all(identity[k] == v for k, v in contract["run"].items()),
            "Audit does not identify the qualified target contract")
    generation = args.observation / "generation.json"
    require(digest(generation) == identity["generation_sha256"], "Generation manifest changed")
    expected_bundle = contract["archive_sha256"]
    bundle = args.observation / f"{identity['cell']}-{identity['method']}.npz"
    require(digest(bundle) == expected_bundle, "Admitted observation bundle changed")
    require(contract["matrix_sha256"] == digest(SAMPLER["P"]["PLAN"])
            and contract["protocol_sha256"] == digest(SAMPLER["P"]["PROTOCOL"]),
            "Target matrix or protocol changed")
    weights = contract.get("weights")
    if weights:
        SAMPLER["P"]["S"]["verify_file"](SAMPLER["ROOT"], weights)
        require(identity["weights_sha256"] == weights["sha256"], "Target weights differ")
    whitening = matrix["sources"]["p5_whitening"] if "whitening_sha256" in contract else None
    if whitening:
        SAMPLER["P"]["S"]["verify_file"](SAMPLER["ROOT"], whitening)
    key = f"{identity['cell']}-{identity['method']}"
    require(identity["receipt_sha256"] == admission["receipt_sha256"][key] and
            identity["admission_sha256"] == digest(args.admission) and
            identity["generation_sha256"] == admission["generation_sha256"],
            "Audit does not identify the admitted observation and target")
    require(identity["proposal_sha256"] == digest(args.proposal) and
            identity["protocol_sha256"] == digest(SAMPLER["SETTINGS"]) and
            identity["implementation_sha256"] == digest(args.sampler),
            "Audit does not identify the frozen proposal, protocol and sampler")
    stage = identity["stage"]
    require(stage in ("pilot", "formal"), "Unrecognized sampling stage")
    formal = stage == "formal"
    streams = identity.get("rng_plan")
    if streams is not None:
        require(not formal or args.stream is None or streams["purpose"] == args.stream,
                "Formal audit belongs to another random stream")
        require(args.rng_plan is not None and streams == run_streams(
            args.rng_plan, stage, streams["purpose"], identity["receipt_sha256"],
            identity["proposal_sha256"]) and identity["rng_keys"] == streams["transition_keys"],
            "Checkpoint does not use the registered random streams")
    else:
        require(args.rng_plan is None, "Historical random streams cannot be relabeled")
    n = report["steps"]
    warmup = protocol["discard"] if formal else settings["pilot_discard"]
    allowed_steps = (protocol["first_budget_per_chain"], protocol["maximum_budget_per_chain"]) if formal else (settings["pilot_steps"],)
    checkpoint = args.audit.with_name("checkpoint.npz")
    require(report["warmup"] == warmup and n in allowed_steps, "Checkpoint has an unregistered budget")
    require(report["checkpoint_sha256"] == digest(checkpoint), "Checkpoint SHA-256 differs")
    parent = args.audit.parent.parent
    pilot_receipt = first_receipt = replay_sha = None
    with np.load(checkpoint, allow_pickle=False) as saved:
        require(json.loads(saved["identity"].item()) == identity and
                json.loads(saved["calls"].item()) == report["calls"], "Checkpoint metadata differs")
        draws = saved["draws"]
        require(draws.shape == (4,n,10) and np.isfinite(draws).all(), "Invalid retained draws")
        if formal:
            pilot_path = parent / "restart/audit.json"
            pilot = verify(argparse.Namespace(**{**vars(args), "audit": pilot_path}), emit=False)
            pilot_receipt = pilot["audit_sha256"]
            if streams is not None:
                require(pilot["identity"]["rng_plan"]["plan_sha256"] == streams["plan_sha256"],
                        "Pilot and formal run differ in RNG plan")
            require(pilot["passed"] and pilot["identity"]["stage"] == "pilot" and
                    all(pilot["identity"][k] == identity[k] for k in
                        ("receipt_sha256","proposal_sha256","implementation_sha256","protocol_sha256")),
                    "Formal run does not match a passing, frozen pilot")
            if n == protocol["maximum_budget_per_chain"]:
                first = parent / "formal-first-budget"
                require(args.audit.parent.resolve() != first.resolve(),
                        "First-budget path contains an extended-budget audit")
                a = verify(argparse.Namespace(**{**vars(args), "audit": first / "audit.json"}),
                           emit=False)
                first_receipt = a["audit_sha256"]
                require(a["extend_eligible"] and a["identity"] == identity,
                        "Extended chain has no independently qualifying first budget")
                with np.load(first / "checkpoint.npz", allow_pickle=False) as source:
                    for field in ("draws", "actions", "local"):
                        np.testing.assert_array_equal(source[field],saved[field][:,:a["steps"]])
        else:
            replay = parent / "continuous/checkpoint.npz"
            if not replay.is_file():
                replay = args.audit.with_name("uninterrupted.npz")
            replay_sha = digest(replay)
            with np.load(replay, allow_pickle=False) as original:
                require(set(original.files) == set(saved.files), "Pilot replay fields differ")
                for field in (x for x in original.files if x != "wall_seconds"):
                    np.testing.assert_array_equal(original[field],saved[field])
        actions, local = saved["actions"][:,warmup:], saved["local"][:,warmup:]
        require(saved["actions"].shape == saved["local"].shape == (4, n)
                and saved["local"].dtype.kind == "b" and np.isin(saved["actions"], (0, 1, 2, 3)).all(),
                "Invalid transition states")
        checkpoint_wall = float(saved["wall_seconds"].item())
        require(0 <= checkpoint_wall <= report["wall_seconds"] < float("inf"),
                "Invalid or inconsistent wall time")

    stats = M["diagnose"](draws, warmup, M["REGION"])
    regions = R["measure_regions"](draws[:,warmup:], settings)
    for field in ("rhat_rank", "ess_bulk", "ess_tail"):
        for actual, recorded in zip(stats[field],report["diagnostics"][field],strict=True):
            if actual is None or recorded is None:
                require(actual is recorded, f"Undefined diagnostic differs for {field}")
            else:
                np.testing.assert_allclose(actual, recorded, atol=1e-9, rtol=1e-9)
    for region, values in regions.items():
        recorded = report["regions"][region]
        require(values["crossings"] == recorded["crossings"], "Peak-frequency crossings differ")
        for field in ("ess","mass","mcse","per_chain_mass"):
            if values[field] is None or recorded[field] is None:
                require(values[field] is recorded[field], f"Undefined region metric differs for {field}")
            else:
                np.testing.assert_allclose(values[field],recorded[field],atol=1e-9,rtol=1e-9)

    local_acceptance = float((actions[local] == 2).mean()) if local.any() else 0.
    global_acceptance = float((actions[~local] == 2).mean()) if (~local).any() else 0.
    np.testing.assert_allclose([local_acceptance,global_acceptance],
                               [report["local_acceptance"],report["global_acceptance"]], atol=1e-12,rtol=0.)
    rhat = R["extrema"](stats["rhat_rank"],max)
    bulk = R["extrema"](stats["ess_bulk"],min)
    tail = R["extrema"](stats["ess_tail"],min)
    region_ess = R["extrema"]([row["ess"] for row in regions.values()],min)
    crossings = all(min(row["crossings"]) >= settings["crossings_per_chain"] for row in regions.values())
    le, ge = R["at_most"], R["at_least"]
    if formal:
        passed = (le(rhat,gates["rhat_max"]) and ge(bulk,gates["bulk_ess_min"]) and
                  ge(tail,gates["tail_ess_min"]) and ge(region_ess,settings["region_ess_min"]) and crossings and
                  all(le(row["mcse"],settings["region_mcse_max"]) for row in regions.values()))
    else:
        passed = (local_acceptance >= settings["pilot_min_local_acceptance"] and
                  global_acceptance >= settings["pilot_min_global_acceptance"] and
                  min(regions["-2.95"]["crossings"]) >= settings["pilot_min_crossings_per_chain"])
    extend = (formal and not passed and n == protocol["first_budget_per_chain"]
              and crossings and le(rhat,1.05) and ge(bulk,150) and ge(tail,100) and ge(region_ess,100))
    require(passed == report["passed"] and extend == report["extend_eligible"], "Recomputed gate differs from audit")
    payload = dict(schema=evidence.SCHEMA, key=key, stage=stage, identity=identity,
        target_contract=contract, observation_sha256=expected_bundle, whitening_file=whitening,
        verifier_sha256=digest(Path(__file__)), receipt_interface_sha256=digest(Path(evidence.__file__)),
        diagnostics_sha256=digest(Path(M["diagnose"].__code__.co_filename)),
        arviz_version=version("arviz"), pilot_audit_sha256=pilot_receipt,
        uninterrupted_checkpoint_sha256=replay_sha,
        first_budget_audit_sha256=first_receipt, passed=passed, extend_eligible=extend,steps=n,
        checkpoint_sha256=digest(checkpoint),audit_sha256=digest(args.audit),
        calls=report["calls"], full_calls=report["calls"]["full"],wall_seconds=report["wall_seconds"],
        checkpoint_wall_seconds=checkpoint_wall,
        rhat=rhat,bulk_ess=bulk,tail_ess=tail,local_acceptance=local_acceptance,
        global_acceptance=global_acceptance,minimum_crossings={k:min(v["crossings"]) for k,v in regions.items()})
    if emit:
        evidence.write_receipt(args.audit.with_name("verification-receipt.json"), payload)
        print(json.dumps(payload, allow_nan=False))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("audit", "admission", "proposal", "target", "observation"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--sampler", type=Path, default=Path(SAMPLER["__file__"]),
                        help="Exact historical sampler source, if importing an older run")
    parser.add_argument("--rng-plan", type=Path)
    parser.add_argument("--stream")
    verify(parser.parse_args())
