#!/usr/bin/env python3
"""Recompute the frozen a-012/A directional whitening bounds at higher Gram precision."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/legacy-origin-fine-gram.json")
PREVIOUS = Path("results/research/route-b/v193-step065a-direct-ray-recovery")
RAYS_PATH = SCRIPTS / "replay-tdcii-v193-step065a-direct-rays.py"
RAYS = runpy.run_path(str(RAYS_PATH))
CORE = RAYS["CORE"]
PROJECTION = RAYS["projected"]
ALLOCATION = 2e-11
TOTAL = 1e-10
CENTER, SIDE = "a-012", "A"


def read(path):
    return json.loads(path.read_text())


digest, require = CORE["digest"], CORE["require"]


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def scope_and_inputs(args):
    plan, registration = read(PLAN), read(args.registration)
    require(plan["schema"] == "tdcii-v193-step065a-legacy-origin-fine-gram-v1"
            and plan["whitening_scope"]["center"] == CENTER and plan["whitening_scope"]["bank"] == SIDE
            and plan["thresholds"] == {"total_relative": TOTAL, "whitening_relative": ALLOCATION}
            and not plan["original_sha256_gate_passed"] and not plan["formal_52_started"]
            and not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"]
            and all(plan["legacy_sampling"].values()), "Changed frozen scope")
    require(all(digest(Path(p)) == key for p, key in plan["pinned_files"].items()),
            "Changed archive or implementation")
    require(registration["protocol_sha256"] == digest(PLAN)
            and registration["runner_sha256"] == digest(Path(__file__))
            and registration["previous_gram_receipt_sha256"] == digest(args.old_gram / "receipt.json")
            and registration["fine_gram_receipt_sha256"] == digest(args.fine_gram / "receipt.json")
            and registration["fine_gram_registration_sha256"] == digest(args.fine_registration)
            and registration["fine_gram_known_answer_sha256"] == digest(args.fine_known_answer),
            "Endpoint freeze does not identify these exact inputs")
    trusted_old = PREVIOUS / "recovered-gram-a.json"
    previous = read(PREVIOUS / "priority-a-012-A.json")
    require(digest(args.old_gram / "receipt.json") == digest(trusted_old)
            and registration["bank_manifest_sha256"] == previous["banks"]["A"]["bank_manifest_sha256"]
            == digest(args.source / "source-bank.json")
            and registration["original_total_relative_gate"] == TOTAL
            and registration["original_whitening_allocation"] == ALLOCATION, "Wrong old comparator or gate")
    manifest = read(args.source / "source-bank.json")
    require(manifest["diagnostic_only"] and not manifest["original_sha256_gate_passed"]
            and manifest["source_count"] == 218547 and len(manifest["coefficient_files"]) == 720,
            "Source bank custody changed")
    old, fine = (read(root / "receipt.json") for root in (args.old_gram, args.fine_gram))
    for item in (old, fine):
        require(item["bank_manifest_sha256"] == registration["bank_manifest_sha256"]
                and item["label"] == SIDE and item["sources"] == 218547 and item["batches"] == 720
                and item["historical_sha_matches"] == {"moments": 3, "coefficient_files": 606}
                and [b["band"] for b in item["bands"]] == list(range(7)),
                "Wrong Gram denominator, chart or historical custody")
    fine_enrollment, fine_known = read(args.fine_registration), read(args.fine_known_answer)
    require(fine["schema"] == "tdcii-v193-step065a-fine-spatial-compensated-Gram-v1"
            and fine["registration_sha256"] == digest(args.fine_registration)
            and fine["shared_protocol_sha256"] == digest(PLAN)
            and fine["runner_sha256"] == fine_enrollment["runner_sha256"] == fine_known["runner_sha256"]
            and fine["known_answer"] == fine_known["known_answer"] and fine["known_answer"]["passed"]
            and [r["previous_bundle_sha256"] for r in fine["bands"]] == [r["bundle_sha256"] for r in old["bands"]]
            and all(r["disjoint_gram_cells"] == 0 and r["old_to_fine_radius_ratio"] > 1 for r in fine["bands"])
            and [r["stored_plane_sha256"] for r in fine["bands"]]
            == [r["stored_plane_sha256"] for r in old["bands"]]
            == [r["sha256"] for r in manifest["moments"]],
            "Fine Gram must keep the same represented covariance inputs")
    return plan, registration, previous, manifest, old, fine


def point(args, lib, matrix, weights, model, manifest, gram_root, gram, prior, label):
    begin = perf_counter()
    print(label, CENTER, SIDE, "compensated closure", flush=True)
    inputs = args.source, gram_root, manifest, gram
    scales, inv, inverse_radius, inverse_rows, maps, metrics, pin = RAYS["closure"](
        lib, inputs, matrix, weights, SIDE)
    RAYS["check_reference"](prior, matrix, weights, SIDE, pin)
    print(label, CENTER, SIDE, "same factor, weights and chart", flush=True)
    pin["local_endpoint_enclosures"] = PROJECTION.projected_source_endpoints(
        args.source, manifest, *model, scales, weights, inv, inverse_radius,
        inverse_rows, maps, metrics, families=("direction",))
    pin["wall_seconds"] = perf_counter() - begin
    return pin


def compare(old, fine, previous):
    results = {}
    for target in ("factor_only", "combined"):
        before = old["local_endpoint_enclosures"][target]
        after = fine["local_endpoint_enclosures"][target]
        prior = previous["banks"][SIDE]["local_endpoint_enclosures"][target]
        require(before == prior, "Independent legacy-precision replay changed the point or bounds")
        if target == "factor_only":
            require(before == after and old["matrix_enclosures"][target] == fine["matrix_enclosures"][target],
                    "Fine Gram affected factor-only control")
        require(all(row["source_count"] == 218547 and row["coefficient_batch_count"] == 720
                    and row["phase_rays_each_source"] == 4 and row["signed_ray_projection_count"] == 24
                    and len(row["endpoints"]) == 6 for row in (before, after)),
                "Endpoint denominator or model roster changed")
        rows = {}
        for name, entries in after["endpoints"].items():
            require(set(entries) == {"direction"} and set(before["endpoints"][name]) == {"direction"},
                    "Direction only")
            a, b = before["endpoints"][name]["direction"], entries["direction"]
            x, y = (p["conditional_whitening_upper_over_q_lower"] for p in (a, b))
            require(a["positive_q_lower"] == b["positive_q_lower"] > 0 and x > 0 and y >= 0
                    and all(p["whitening_allocation_passed"] == (v <= ALLOCATION)
                            for p, v in ((a, x), (b, y))), "Invalid or changed budget/divisor")
            rows[name] = {"previous": a, "fine": b, "upper_ratio_fine_over_old": y / x}
        matrices = {
            key: {"previous": old["matrix_enclosures"][target][key],
                  "fine": fine["matrix_enclosures"][target][key]}
            for key in old["matrix_enclosures"][target]
        }
        results[target] = {"endpoint_comparisons": rows, "matrix_comparisons": matrices,
                           "tested": len(rows), "fine_passes": sum(
                               r["fine"]["whitening_allocation_passed"] for r in rows.values())}
    return results


def run(args):
    started = perf_counter()
    plan, registration, previous, manifest, old, fine = scope_and_inputs(args)
    lib, native = RAYS["native_library"](args.out)
    known = RAYS["known_answers"](lib, "priority")
    require(native["c_source_sha256"] == registration["endpoint_native_sha256"]
            and known == read(PREVIOUS / "projected-priority-known.json")["known_answer"],
            "Known answers or native closure changed")
    history, _, _ = CORE["REF"]["history"](12)
    theta = np.asarray(history["center"]["theta"])
    model = CORE["build_model"](theta, history)
    matrix, weights = CORE["OLD"]["centered_stationary"](theta, manifest)
    common = args, lib, matrix, weights, model, manifest
    before = point(*common, args.old_gram, old, previous, "original_gram")
    after = point(*common, args.fine_gram, fine, previous, "fine_gram")
    results = compare(before, after, previous)
    flags = RAYS["paused_flags"](plan)
    return {
        "schema": "tdcii-v193-step065a-fine-gram-direction-comparison-v1",
        "center": CENTER, "bank": SIDE,
        "protocol_sha256": digest(PLAN), "registration_sha256": digest(args.registration),
        "runner_sha256": digest(Path(__file__)), "native": native, "known_answer": known,
        "scope": "Conditional Cholesky whitening of the same decoded bank and stationary matrix. Historical "
                 "archive differences and total forward error are separately adjudicated.",
        "old_and_fine_factor_bytes_equal": (
            before["factor_representation_sha256"] == after["factor_representation_sha256"]),
        "stationary_sha256": CORE["array_pin"](matrix), "represented_weights": weights.tolist(),
        "history_reference_eligible": False, "may_start_formal_52": False,
        "original_gram": before, "fine_gram": after, "comparison": results,
        "original_whitening_allocation": ALLOCATION, "original_total_relative_gate": TOTAL,
        **flags, "wall_seconds": perf_counter() - started,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "old-gram", "fine-gram", "registration", "fine-registration", "fine-known-answer", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    a = p.parse_args()
    require(not a.out.exists(), "Do not overwrite the endpoint receipt")
    write(a.out, run(a))


if __name__ == "__main__":
    main()
