#!/usr/bin/env python3
"""Independently check the completed partitions against the preflight node audit."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path


ROOT = Path("configs/research/route-b/v193-step065a")
PLAN = ROOT/"high-precision-delay-repair.json"
SOURCE = Path("scripts/research/route-b/rebuild-tdcii-v193-step065a-precise-delay.py")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bind(registration, policy, protocol, implementation, runner):
    require(registration["protocol_sha256"] == protocol
            and registration["runner_sha256"] == runner
            and all(implementation.get(str(SOURCE.parent/name)) == pin
                    for name,pin in registration["source_sha256"].items())
            and registration["new_observation_draws"] == 0, "Implementation/protocol binding failed")
    nodes = registration["delay_node_verification"]
    require(registration["delay_node_sha256"] == nodes["packed_delay_sha256"]
            and nodes["nodes"] == 3072 and nodes["scalar_delay_values"] == 6144
            and nodes["production_decimal_digits"] == 100 and nodes["interval_decimal_digits"] == 85
            and nodes["independent_decimal_digits"] == [70, 100], "Delay denominator or precision changed")
    require([r["day"] for r in nodes["days"]] == [1, 2], "Wrong registered days")
    for entry in nodes["days"]:
        checks = {"split_error_outward_s": policy["node_packing_limit_s"],
                  "produced_vs_independent_100_s": policy["basis_crosscheck_limit_s"],
                  "independent_70_vs_100_s": policy["basis_crosscheck_limit_s"]}
        require(entry["scalar_values_checked"] == 3072 and all(
            math.isfinite(entry[key]) and 0 <= entry[key] <= limit for key, limit in checks.items()),
            "Delay node audit exceeded its original tolerances")
    geometry = nodes["compiled_geometry_sha256"]
    require(len(geometry) == 2 and all(len(side) == 2 and all(len(pin) == 64 for pin in side)
                                       for side in geometry), "Compiled geometry seal changed")
    return nodes


def run(preflight, partitions):
    plan = read(PLAN)
    protocol = digest(PLAN)
    implementation = plan["implementation"]["source_code_sha256"]
    require(not plan["held_out_physical_confirmation_opened"] and plan["new_observation_draws"] == 0,
            "Wrong implementation scope")
    require(all(digest(Path(path)) == pin for path,pin in implementation.items()),
            "An implementation source changed")
    runner = digest(SOURCE)
    require(implementation[SOURCE.as_posix()] == runner, "Source runner changed")
    policy = plan["implementation"]["delay_nodes"]
    baseline = bind(read(preflight), policy, protocol, implementation, runner)
    artifacts = []
    for root in partitions:
        prereg = root/"partition-registration.json"
        final = root/"partition-result.json"
        require(bind(read(prereg), policy, protocol, implementation, runner) == baseline,
                "A partition used different nodes from the registered preflight")
        result = read(final)
        require(result["registration_sha256"] == digest(prereg)
                and result["delay_node_sha256"] == baseline["packed_delay_sha256"]
                and result["protocol_sha256"] == protocol and result["runner_sha256"] == runner
                and not result["original_sha256_gate_passed"]
                and result["new_observation_draws"] == 0, "Completed partition binding failed")
        artifacts.append({"partition":root.name,"registration_sha256":digest(prereg),
                          "result_sha256":digest(final),"batches":result["batches"],
                          "sources":result["sources"]})
    require(len(artifacts) == len({r["partition"] for r in artifacts}) == 6
            and sum(r["batches"] for r in artifacts) == 114
            and sum(r["sources"] for r in artifacts) == 57251, "Wrong independent denominator")
    return {"schema":"tdcii-v193-step065a-precise-delay-partition-precheck-v1",
            "protocol_sha256":protocol,
            "auditor_sha256":digest(Path(__file__)), "preflight_sha256":digest(preflight),
            "delay_node_audit":baseline, "partitions":artifacts, "new_observation_draws":0,
            "original_sha256_gate_passed":False, "held_out_physical_confirmation_opened":False,
            "sealed_streams":plan["sealed_streams"], "legacy_sampling":plan["legacy_sampling"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--partition",type=Path,required=True,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    receipt = run(args.preflight, args.partition)
    with args.out.open("x") as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write("\n")
