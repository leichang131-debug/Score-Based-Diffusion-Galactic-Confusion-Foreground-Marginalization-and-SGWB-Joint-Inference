#!/usr/bin/env python3
"""Compute joint bounds and independently admit the coverage round's fit-only teachers."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter, process_time

from tdcii_v1961_d3_followup_feasible import (
    arrays, digest, joint_bounds, known_answers, load_center, read, require, write,
)
from tdcii_v1961_d3_teacher_feasible import frozen_fit_mask

SCRIPTS = Path(__file__).parent
ROOT = Path("results/research/route-b/v1961-d3-coverage")
PLAN = Path("configs/research/route-b/v1961-d3-coverage/protocol.json")
PLAN_SHA = "2067ad852fab14de41f64aa526b9383e144d91c12f2f3053a82d5074314fef46"
COHORT = SCRIPTS / "prepare-tdcii-v1961-d3-coverage-cohort.py"
AUDITOR = SCRIPTS / "audit-tdcii-v1961-d3-physical-fit.py"
WITNESS = SCRIPTS / "verify-tdcii-v1961-d3-teacher-feasible.py"
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}
ROLES = ("fit", "fit_targeted", "selection", "independent_retest")
COUNT, AXES = 22, 256


def binding(role):
    require(role in ROLES and digest(PLAN) == PLAN_SHA, "Unknown role or changed protocol")
    plan = read(PLAN)
    opening = runpy.run_path(str(COHORT))["authority"](role)
    weak_source = Path(plan["coverage"]["common_weak_mask"])
    root = ROOT / "cohort" / role
    path = root / "feasible-input.json"
    manifest = read(path)
    documents = {
        "protocol": PLAN, "registry": root / "registry.json", "isolation": root / "isolation.json",
        "formal_axis_audit": root / "axes/formal-axis-audit.json", "authorization": opening,
        "weak_axis_source": weak_source,
    }
    for name, doc in documents.items():
        require(Path(manifest[f"{name}_path"]).resolve() == doc.resolve()
                and manifest[f"{name}_sha256"] == digest(doc), f"{role}: changed {name}")
    require(manifest["role"] == role and manifest["weak_count"] == 64 and manifest["risk_limit"] == 1e-4
            and digest(weak_source) == plan["input_sha256"][str(weak_source)], "Changed role or weak mask")
    mask = frozen_fit_mask()
    registry, isolation, formal = (read(documents[key]) for key in ("registry", "isolation", "formal_axis_audit"))
    reread_path = root / "axes/independent-bounds.json"
    reread = read(reread_path)
    require(registry["role"] == isolation["role"] == reread["role"] == role and isolation["passed"]
            and registry["protocol_sha256"] == isolation["protocol_sha256"]
            == formal["protocol_sha256"] == reread["protocol_sha256"] == PLAN_SHA
            and registry["authorization_sha256"] == digest(opening)
            and isolation["registry_sha256"] == formal["registry_sha256"] == manifest["registry_sha256"]
            and reread["formal_axis_audit_sha256"] == manifest["formal_axis_audit_sha256"]
            and digest(reread_path) == manifest["independent_axis_audit_sha256"], "Different numerical custody")
    retained = isolation["held"]
    require(retained["old_retained_flows_unchanged"] and not retained["held_out_physical_confirmation_opened"]
            and retained["new_roles_not_promoted_to_held_physical_confirmation"]
            and all(retained["legacy_sampling"].get(k, False) for k in ("LC5.9_formal_paused", "P6.6.6_original_paused"))
            and not formal["any_held_prior_stream_opened"] and formal["original_sha256_failure_preserved"],
            "Retained stream custody differs")
    require(formal["formal_axis_condition_passed"] and reread["exact_rational_replay_passed"]
            and formal["terminal_centers"] == reread["n_centers"] == COUNT
            and formal["axes_passed"] == reread["n_axes"] == COUNT * AXES
            and formal["limits"] == reread["limits"] == LIMITS, "Incomplete numerical certification")
    rows = manifest["centers"]
    ids = [row["id"] for row in rows]
    require(len(ids) == len(set(ids)) == COUNT and ids == [r["id"] for r in registry["centers"]]
            and set(ids) == set(formal["centers"]), "Role membership changed")
    for row, record in zip(rows, registry["centers"], strict=True):
        name = row["id"]
        axis_path = root / "axes" / f"{name}-axes.npz"
        receipt_path = axis_path.with_suffix(".json")
        signed, raw = formal["centers"][name], read(receipt_path)
        require(Path(row["axis_path"]).resolve() == axis_path.resolve()
                and raw["center"] == record and record["role"] == row["role"] == signed["role"] == role
                and record["layer"] == row["layer"] == signed["layer"]
                and signed["axes_passed"] == raw["axes_passed"] == AXES
                and raw["protocol_sha256"] == PLAN_SHA and raw["registry_sha256"] == manifest["registry_sha256"]
                and raw["axes_payload_sha256"] == plan["chart"]["axes_payload_sha256"]
                and digest(receipt_path) == signed["axis_receipt_sha256"]
                and digest(axis_path) == row["axis_sha256"] == raw["payload_sha256"] == signed["axis_file_sha256"],
                f"Changed role or whitened chart for {name}")
    return root, path, rows, mask


def calculate(role):
    root, manifest, rows, mask = binding(role)
    pin = digest(manifest)
    known = known_answers()
    proofs = {}
    for row in rows:
        wall, cpu = perf_counter(), process_time()
        proof = joint_bounds(*arrays(load_center(row["axis_path"])), mask)
        proofs[row["id"]] = dict(role=role, axis_sha256=row["axis_sha256"], **proof,
                                 wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu)
        print(json.dumps({"center": row["id"], "status": proof["status"], "width": proof["width"]}), flush=True)
    held = [key for key, proof in proofs.items() if proof["status"] != "pass"]
    require(digest(manifest) == pin, "Feasibility input changed during computation")
    write(root / "joint-feasible.json", dict(schema="tdcii-v1961-d3-coverage-feasible-v1", role=role,
          input_sha256=pin, weak_axes=mask, centers=proofs, total_centers=COUNT,
          fully_passed=not held, held_centers=held, known_answers=known))


def verify(role):
    root, manifest, rows, mask = binding(role)
    path = root / "joint-feasible.json"
    pin = digest(path)
    receipt = read(path)
    require(receipt["schema"] == "tdcii-v1961-d3-coverage-feasible-v1" and receipt["role"] == role
            and receipt["input_sha256"] == digest(manifest) and receipt["weak_axes"] == mask
            and receipt["total_centers"] == COUNT and sorted(receipt["centers"]) == sorted(row["id"] for row in rows),
            "Incomplete or mismatched witness receipt")
    auditor = runpy.run_path(str(AUDITOR))
    exact = runpy.run_path(str(WITNESS))["check_center"]
    proofs = {row["id"]: exact(row, receipt["centers"][row["id"]], mask, auditor) for row in rows}
    held = [key for key, proof in proofs.items() if proof["status"] != "pass"]
    require(receipt["fully_passed"] == (not held) and receipt["held_centers"] == held and digest(path) == pin,
            "Independent witness status or identity differs")
    summary = dict(role=role, input_sha256=digest(manifest), result_sha256=pin, verified_centers=COUNT,
                   passed_centers=COUNT-len(held), weak_axes=mask, fully_passed=not held)
    independent = root / "joint-feasible-independent.json"
    write(independent, dict(schema="tdcii-v1961-d3-coverage-feasible-independent-v1", **summary,
                            held_centers=held, centers=proofs, original_independent_auditor_sha256=digest(AUDITOR)))
    token = dict(schema="tdcii-v1961-d3-coverage-feasible-token-v1", **summary,
                 independent_sha256=digest(independent))
    if role in ("fit", "fit_targeted") and not held:
        labels = {}
        for name, proof in receipt["centers"].items():
            entry = {key: proof[key] for key in ("lower", "upper", "axis_sha256")}
            entry.update({key: proof["witness"][key] for key in ("m", "pi_group0", "signed_weak_risk")})
            labels[name] = entry
        label_file = root / "teacher-labels.json"
        write(label_file, dict(schema="tdcii-v1961-d3-coverage-labels-v1", role=role,
                               input_sha256=digest(manifest), result_sha256=pin,
                               independent_sha256=digest(independent), weak_axes=mask, centers=labels))
        token["fit_labels_sha256"] = digest(label_file)
    write(root / "joint-feasible-token.json", token)
    print(json.dumps({"role": role, "passed": COUNT-len(held), "total": COUNT}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calculate", "verify"))
    parser.add_argument("--role", required=True, choices=ROLES)
    args = parser.parse_args()
    (calculate if args.stage == "calculate" else verify)(args.role)


if __name__ == "__main__":
    main()
