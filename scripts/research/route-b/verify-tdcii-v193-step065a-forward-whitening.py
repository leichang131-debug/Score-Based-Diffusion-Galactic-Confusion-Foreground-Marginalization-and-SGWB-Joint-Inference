#!/usr/bin/env python3
"""Bind the repaired numerical certification to fresh Triangle hybrid source banks."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
PARENT = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
SPATIAL = Path("results/research/route-b/v193-step065a-spatial-whitening-recheck")
ALGOS = {
    key: SCRIPTS / name for key, name in (
        ("directions", "replay-tdcii-v193-step065a-repaired-whitening.py"),
        ("inverse", "build-tdcii-v193-step065a-one-step-inverse.py"),
        ("inverse_base", "build-tdcii-v193-step065a-two-limb-whitener.py"),
        ("factors", "verify-tdcii-v193-step065a-refined-cholesky.py"),
        ("full", "tdcii_v193_step065a_full_proof_tight.py"),
        ("full_base", "tdcii_v193_step065a_full_proof.py"),
        ("full_family", "tdcii_v193_step065a_full_family_caps.py"),
        ("arithmetic", "tdcii_v193_step065a_arithmetic_proof_weighted.py"),
        ("actual", "tdcii_v193_step065a_full_contraction_block_split.py"),
        ("solve", "tdcii_fine_direction_solve.py"),
        ("solve_native", "tdcii_dd_triangular.c"),
        ("projection", "tdcii_v193_step065a_direction_contract.py"),
        ("projection_native", "tdcii_direction_eft.c"),
        ("coordinate_native", "tdcii_coordinate_quartic.c"),
    )
}
MODELS = [f"{model}-{seed}" for model in ("E_group", "B", "B_noDSM")
          for seed in (2612930742, 2612930743)]
BUDGETS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
           "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}
FLAGS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
TARGETS = ["factor_only", "combined"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def protocol(args):
    parent = read(PARENT)
    require(parent["schema"] == "tdcii-v193-step065a-triangle-forward-missing-only-v1"
            and all(parent[key] == val for key, val in FLAGS.items())
            and all(parent["gates"][key] == BUDGETS[value] for key, value in (
                ("total_relative", "total_relative"),
                ("covariance_whitening_at_endpoint", "whitening_relative"),
                ("source_at_endpoint", "source_relative_allocation"),
                ("arithmetic_at_endpoint", "arithmetic_relative_allocation"))),
            "Parent protocol changed")
    source_pins = {}
    for side in "AB":
        base = args.banks / ("first" if side == "A" else "second")
        manifest = base / "source-bank.json"
        gram = base / "fine/receipt.json"
        bank = read(manifest)
        cert = read(gram)
        source_pins[side] = {
            "bank_manifest_sha256": digest(manifest), "gram_receipt_sha256": digest(gram),
            "assembly_receipt_sha256": digest(base / "assembly-receipt.json"),
            "fine_gram_bundle_sha256": [digest(base / "fine" / f"band-{i:02d}.npy") for i in range(7)],
        }
        require(bank["phase_epoch_tcb_s"] == 0 and bank["source_count"] == 218547
                and bank["matrix_dimension"] == 4740 and len(bank["coefficient_files"]) == 720
                and bank["source_ids_sha256"] == parent["source_roster"]["source_ids_sha256"]
                and cert["bank_manifest_sha256"] == source_pins[side]["bank_manifest_sha256"]
                and [r["bundle_sha256"] for r in cert["bands"]] == source_pins[side]["fine_gram_bundle_sha256"],
                f"Frozen bank or precise Gram changed on side {side}")
    return {"schema": "tdcii-v193-step065a-forward-hybrid-whitening-v1",
            "parent_protocol_sha256": digest(PARENT), "thresholds": BUDGETS, "dimension": 4740,
            "controls": {"centers": parent["controls"]["centers"], "banks": ["A", "B"],
                         "targets": TARGETS, "hypotheses": MODELS, "expected_endpoint_count": 384},
            "source_pins": source_pins, "implementation_sha256": {
                p.name: digest(p) for p in [Path(__file__), *ALGOS.values()]},
            "scope": "Re-certify whitening and implemented arithmetic for new hybrid source manifests. Does not certify missing historical-source error.",
            **FLAGS}


def registration(args):
    p = read(args.protocol)
    require(p == protocol(args), "Protected numerical certification protocol changed")
    bundle = args.banks / "charts" / args.center / args.bank
    chart_path = bundle / "chart/chart.json"
    factor_path = bundle / "factor/receipt.json"
    dominance_path = bundle / "dominance.json"
    source = args.banks / ("first" if args.bank == "A" else "second")
    chart, factor, dominance, gram = map(read, (chart_path, factor_path, dominance_path, source / "fine/receipt.json"))
    frozen = p["source_pins"][args.bank]
    prior = read(SPATIAL / f"endpoint-moments-chol-{args.center}.json")
    require(all((r["center"], r["bank"]) == (args.center, args.bank) for r in (chart, factor, dominance))
            and (factor["dimension"], chart["model_names"]) == (4740, MODELS)
            and all(r["protocol_sha256"] == p["parent_protocol_sha256"] for r in (chart, factor, dominance))
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"]
            == gram["bank_manifest_sha256"] == frozen["bank_manifest_sha256"]
            and chart["stationary_sha256"] == dominance["stationary_sha256"] == prior["stationary_sha256"]
            and chart["fine_gram_sha256"] == frozen["gram_receipt_sha256"]
            and chart["fine_gram_bundle_sha256"] == frozen["fine_gram_bundle_sha256"]
            and factor["chart_receipt_sha256"] == dominance["chart_receipt_sha256"] == digest(chart_path)
            and dominance["factor_receipt_sha256"] == digest(factor_path)
            and all(r[key] == val for r in (factor, dominance) for key, val in FLAGS.items()),
            "Fresh chart/factor/Gram/stationary lineage failed")
    priority = None
    if args.scope == "priority":
        require((args.center, args.bank) == ("a-012", "A"), "Unexpected priority control")
    else:
        directions = runpy.run_path(str(ALGOS["directions"]))
        priority = directions["validated_priority"](args.priority, digest(args.protocol))
        sibling_registration = read(args.priority.parent / "registration.json")
        require(read(args.priority)["registration_sha256"] == digest(args.priority.parent / "registration.json")
                and sibling_registration["input_sha256"]["bank"] == p["source_pins"]["A"]["bank_manifest_sha256"],
                "Priority receipt not bound to the new first replay")
    pins = {p: digest(file) for p, file in
            (("chart", chart_path), ("factor", factor_path), ("dominance", dominance_path),
             ("bank", source / "source-bank.json"), ("gram", source / "fine/receipt.json"))}
    reg = {"schema": "tdcii-v193-step065a-forward-hybrid-whitening-registration-v1",
           "protocol_sha256": digest(args.protocol), "thresholds": p["thresholds"],
           "mode": args.scope, "center": args.center, "bank": args.bank, "input_sha256": pins,
           "priority_receipt_sha256": priority, **FLAGS}
    return reg, bundle, source, (chart, factor, dominance)


def directional(args):
    reg, bundle, source, state = registration(args)
    if args.mode == "freeze-direction":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "registration.json", reg)
        return
    require(read(args.out / "registration.json") == reg and not (args.out / "receipt.json").exists(),
            "Actual fresh directional run is not registered")
    chart, factor, dominance = state
    sub = SimpleNamespace(chart=bundle / "chart", factor=bundle / "factor", source=source,
                          contract_native=ALGOS["projection_native"], out=args.out, scope=args.scope)
    runpy.run_path(str(ALGOS["directions"]))["run"](sub, reg, {
        "chart": chart, "factor": factor, "dominance": dominance, "bank": read(source / "source-bank.json")})


def inverse(args):
    reg, bundle, source, state = registration(args)
    chart, factor, _ = state
    direction = args.directions / "receipt.json"
    proof = read(direction)
    require(proof["registration_sha256"] == digest(args.directions / "registration.json")
            and read(args.directions / "registration.json") == reg
            and proof["all_directional_numerical_passed"] is True,
            "Shared whitening requires a passed same-chart directional receipt")
    factor_path = bundle / "factor"
    pins = {"inverse": factor["original_inverse_outputs"]["inverse.npy"],
            **factor["targets"][args.target]["outputs"]}
    inputs = (factor_path / "inverse.npy",
              factor_path / args.target / "factor-hi.npy", factor_path / args.target / "factor-lo.npy")
    require([digest(path) for path in inputs] == [pins[key] for key in ("inverse", "factor-hi.npy", "factor-lo.npy")],
            "Changed shared whitening operands")
    frozen = {"schema": "tdcii-v193-step065a-forward-hybrid-inverse-registration-v1",
              "center": args.center, "bank": args.bank, "target": args.target,
              "protocol_sha256": reg["protocol_sha256"], "chart_sha256": reg["input_sha256"]["chart"],
              "factor_sha256": reg["input_sha256"]["factor"], "directions_sha256": digest(direction),
              "input_arrays_sha256": pins, "implementation_sha256": digest(ALGOS["inverse"]),
              "thresholds": BUDGETS, **FLAGS}
    path = args.out / "registration.json"
    if args.mode == "freeze-inverse":
        args.out.mkdir(parents=True, exist_ok=False)
        write(path, frozen)
        return
    require(read(path) == frozen and not (args.out / "receipt.json").exists(),
            "Shared whitening action is not registered")
    methods = runpy.run_path(str(ALGOS["inverse"]))
    known = methods["known_answer"]()
    require(known["passed"] is True, "Shared whitening independent mpmath test failed")
    h, l, result = methods["refine"](*(np.load(p, mmap_mode="r", allow_pickle=False) for p in inputs))
    outputs = {}
    for limb, value in (("hi", h), ("lo", l)):
        name = f"inverse-{limb}.npy"
        file = args.out / name
        with file.open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
        outputs[name] = digest(file)
    write(args.out / "receipt.json", {**frozen, **result, "outputs": outputs, "known_answer": known,
          "schema": "tdcii-v193-step065a-shared-two-limb-whitener-v1", "registration_sha256": digest(path)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("freeze-protocol", "freeze-direction", "run-direction",
                                      "freeze-inverse", "run-inverse"), required=True)
    for key in ("banks", "protocol", "out", "priority", "directions"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--center", choices=("a-010", "a-012", "a-013", "a-040"))
    p.add_argument("--bank", choices=("A", "B"))
    p.add_argument("--scope", choices=("priority", "control"))
    p.add_argument("--target", choices=TARGETS)
    args = p.parse_args()
    if args.mode == "freeze-protocol":
        write(args.protocol, protocol(args))
    elif args.mode.endswith("direction"):
        directional(args)
    else:
        inverse(args)


if __name__ == "__main__":
    main()
