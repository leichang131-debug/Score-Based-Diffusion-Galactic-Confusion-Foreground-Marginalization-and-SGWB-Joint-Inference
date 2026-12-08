#!/usr/bin/env python3
"""Recompute the P6.6 gates for an imported A800 attempt before archiving it."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np

SAMPLER = runpy.run_path(str(Path(__file__).with_name("sample-tdcii-p66.py")))
M = SAMPLER["M"]
R = SAMPLER["R5"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(args):
    protocol, matrix, _, _ = SAMPLER["P"]["registry"]()
    settings = M["read"](SAMPLER["SETTINGS"])
    gates = matrix["acceptance"]["mcmc"]
    report = M["read"](args.audit)
    identity = report["identity"]
    admission = M["read"](args.admission)
    key = f"{identity['cell']}-{identity['method']}"
    require(identity["receipt_sha256"] == admission["receipt_sha256"][key] and
            identity["admission_sha256"] == digest(args.admission) and
            identity["generation_sha256"] == admission["generation_sha256"],
            "Audit does not identify the admitted observation and target")
    require(identity["proposal_sha256"] == digest(args.proposal) and
            identity["protocol_sha256"] == digest(SAMPLER["SETTINGS"]) and
            identity["implementation_sha256"] == digest(Path(SAMPLER["__file__"])),
            "Audit does not identify the frozen proposal, protocol and sampler")
    stage = identity["stage"]
    require(stage in ("pilot", "formal"), "Unrecognized sampling stage")
    formal = stage == "formal"
    n = report["steps"]
    warmup = protocol["discard"] if formal else settings["pilot_discard"]
    allowed_steps = (protocol["first_budget_per_chain"], protocol["maximum_budget_per_chain"]) if formal else (settings["pilot_steps"],)
    checkpoint = args.audit.with_name("checkpoint.npz")
    require(report["warmup"] == warmup and n in allowed_steps, "Checkpoint has an unregistered budget")
    require(report["checkpoint_sha256"] == digest(checkpoint), "Checkpoint SHA-256 differs")
    with np.load(checkpoint, allow_pickle=False) as saved:
        require(json.loads(saved["identity"].item()) == identity and
                json.loads(saved["calls"].item()) == report["calls"], "Checkpoint metadata differs")
        draws = saved["draws"]
        require(draws.shape == (4,n,10) and np.isfinite(draws).all(), "Invalid retained draws")
        resumed = args.audit.parent.parent
        if formal:
            pilot_path = resumed / "restart/audit.json"
            pilot = M["read"](pilot_path)
            require(pilot["passed"] and pilot["identity"]["stage"] == "pilot" and
                    all(pilot["identity"][k] == identity[k] for k in
                        ("receipt_sha256","proposal_sha256","implementation_sha256","protocol_sha256")),
                    "Formal run does not match a passing, frozen pilot")
            if n == protocol["maximum_budget_per_chain"]:
                first = resumed / "formal-first-budget"
                a = M["read"](first / "audit.json")
                require(a["extend_eligible"] and a["identity"] == identity and
                        digest(first / "checkpoint.npz") == a["checkpoint_sha256"],
                        "Extended chain has no qualifying first budget")
                with np.load(first / "checkpoint.npz", allow_pickle=False) as source:
                    for field in ("draws", "actions", "local"):
                        np.testing.assert_array_equal(source[field],saved[field][:,:a["steps"]])
        else:
            with np.load(resumed / "continuous/checkpoint.npz", allow_pickle=False) as original:
                require(set(original.files) == set(saved.files), "Pilot replay fields differ")
                for field in (x for x in original.files if x != "wall_seconds"):
                    np.testing.assert_array_equal(original[field],saved[field])
        actions, local = saved["actions"][:,warmup:], saved["local"][:,warmup:]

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
    print(json.dumps(dict(key=key,stage=stage,passed=passed,extend_eligible=extend,steps=n,
        checkpoint_sha256=digest(checkpoint),audit_sha256=digest(args.audit),
        full_calls=report["calls"]["full"],wall_seconds=report["wall_seconds"],
        rhat=rhat,bulk_ess=bulk,tail_ess=tail,local_acceptance=local_acceptance,
        global_acceptance=global_acceptance,minimum_crossings={k:min(v["crossings"]) for k,v in regions.items()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("audit","admission","proposal"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    verify(parser.parse_args())
