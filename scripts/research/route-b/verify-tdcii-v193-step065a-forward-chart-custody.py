#!/usr/bin/env python3
"""Independently bind all eight reconstructed charts and domination certificates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
CENTERS = ("a-010", "a-012", "a-013", "a-040")
STAGES = (("A", "first"), ("B", "second"))
TARGETS = ("factor_only", "combined")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_pins(root, archive, flags):
    if archive:
        def paths_for(stage):
            return (root / f"bank-{stage}-assembly.json", root / f"bank-{stage}-fine.json",
                    root / f"bank-{stage}-registration.json")
    else:
        def paths_for(stage):
            return (root / stage / "assembly-receipt.json", root / stage / "fine/receipt.json",
                    root / f"{stage}-registration.json")
    results = {}
    for bank, stage in STAGES:
        assembly_path, fine_path, registration_path = paths_for(stage)
        assembly, fine, registration = (load(path) for path in (assembly_path, fine_path, registration_path))
        assembly_sha = digest(assembly_path)
        registration_sha = digest(registration_path)
        bank_sha = assembly["bank_manifest_sha256"]
        require(all(item["protocol_sha256"] == digest(PLAN)
                    and all(item[key] == value for key, value in flags.items())
                    for item in (assembly, fine, registration))
                and assembly["execution"] == registration["execution"] == stage
                and assembly["prior_bank_label"] == registration["prior_bank_label"] == fine["label"] == bank
                and assembly["registration_sha256"] == fine["registration_sha256"] == registration_sha
                and fine["assembly_receipt_sha256"] == assembly_sha
                and fine["bank_manifest_sha256"] == bank_sha and assembly["source_geometry_verified"]
                and fine["sources"] == 218547 and fine["batches"] == 720 and fine["known_answer"]["passed"]
                and len(fine["bands"]) == len(assembly["moments"]) == 7,
                "Original-forward bank receipt does not bind the current fine Gram")
        for i, (moment, band) in enumerate(zip(assembly["moments"], fine["bands"], strict=True)):
            require(moment["band_index"] == band["band"] == i
                    and moment["sha256"] == band["stored_plane_sha256"],
                    "Published moment SHA differs from the fine Gram")
        if archive:
            for center in CENTERS:
                receipt = load(root / center / "registration.json")
                chart_ref = receipt["inputs"]["banks"]["1" if bank == "A" else "2"]
                require(receipt["center"] == center and receipt["protocol_sha256"] == digest(PLAN)
                        and chart_ref["manifest_sha256"] == bank_sha
                        and chart_ref["hybrid_bank_receipt_sha256"] == assembly_sha,
                        "Published canary registration binds a different reconstructed bank")
        else:
            require(digest(root / stage / "source-bank.json") == bank_sha,
                    "Local candidate manifest differs from its published SHA")
        results[bank] = {"bank": bank_sha, "fine_gram": digest(fine_path), "assembly": assembly_sha}
    require(results["A"]["bank"] != results["B"]["bank"], "Independent bank bindings collapsed")
    return results


def charts(root, archive=False):
    plan = load(PLAN)
    flags = {k: plan[k] for k in ("formal_52_started", "original_sha256_gate_passed",
                                  "new_observation_draws", "sealed_streams",
                                  "legacy_sampling", "held_out_physical_confirmation_opened")}
    require(tuple(plan["controls"]["centers"]) == CENTERS, "Historical control roster changed")
    pins = source_pins(root, archive, flags)
    charts_root = root / "whitening/charts" if archive else root / "charts"
    proof = {}
    for center, bank in ((center, bank) for center in CENTERS for bank, _ in STAGES):
        folder = charts_root / center / bank
        paths = dict(registration=folder/"registration.json", chart=folder/"chart/chart.json",
                     factor=folder/"factor/receipt.json", dominance=folder/"dominance.json")
        files = {name: load(path) for name, path in paths.items()}
        registration, chart, factor, dominance = (files[key] for key in paths)
        checksums = {name: digest(path) for name, path in paths.items()}
        require(all(row["center"] == center and row["bank"] == bank
                    and row["protocol_sha256"] == digest(PLAN)
                    and all(row[k] == val for k, val in flags.items()) for row in files.values()),
                "Changed chart scope or unrelated chart receipt")
        require(all(row["registration_sha256"] == checksums["registration"]
                    for row in (chart, factor, dominance))
                and factor["chart_receipt_sha256"] == dominance["chart_receipt_sha256"] == checksums["chart"]
                and dominance["factor_receipt_sha256"] == checksums["factor"]
                and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"] == pins[bank]["bank"]
                and chart["fine_gram_sha256"] == pins[bank]["fine_gram"]
                and all(registration["input_file_sha256"][k] == val for k, val in pins[bank].items()),
                "Chart depends on a different bank, Gram or current factor")
        require(chart["dimension"] == factor["dimension"] == 4740
                and len(chart["fine_gram_bundle_sha256"]) == 7
                and tuple(factor["targets"]) == TARGETS and factor["known_answer"]["passed"]
                and factor["known_answer"]["block_product"]["passed"]
                and chart["stationary_sha256"] == dominance["stationary_sha256"]
                and dominance["shared_stationary_proof_sha256"] is None
                and dominance["stationary_positive_definite"]["positive_definite"]
                and dominance["stationary_positive_definite"]["preconditioned_min_eigen_lower"] > 0
                and dominance["certified_foreground_upper_ratio_fine"] == 1.0
                and dominance["certified_foreground_upper_ratio_rounded"] >= 1.0,
                "Missing fresh factor proof or stationary dominance certificate")
        epsilon = {name: factor["targets"][name]["factor_refinement"][
            "reference_left_relative_to_exact_factor_error_frobenius_upper"] for name in TARGETS}
        require(all(0 <= value < 1.0 for value in epsilon.values()), "Invalid fresh factor enclosure")
        proof[f"{center}/{bank}"] = {
            "receipt_sha256": checksums, "factor_relative_bound": epsilon,
            "stationary_sha256": dominance["stationary_sha256"],
            "stationary_lower": dominance["stationary_positive_definite"]["preconditioned_min_eigen_lower"],
            "rounded_foreground_dominance_upper": dominance["certified_foreground_upper_ratio_rounded"],
            "factor_wall_seconds": factor["wall_seconds"], "stationary_wall_seconds": dominance["wall_seconds"],
        }
    require(len(proof) == 8 and all(proof[f"{center}/A"]["stationary_sha256"]
                                   == proof[f"{center}/B"]["stationary_sha256"]
                                   for center in plan["controls"]["centers"]), "Incomplete paired chart roster")
    return {
        "schema": "tdcii-v193-step065a-forward-chart-custody-v1",
        "verification_runner_sha256": digest(Path(__file__)), "protocol_sha256": digest(PLAN),
        "source_pins": pins, "charts": proof, "chart_count": len(proof),
        "checked_factor_targets": len(proof) * len(TARGETS),
        "all_fresh_charts_bound": True, "establishes_historical_source_error": False, **flags,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--root", type=Path, help="Local reconstruction directory")
    inputs.add_argument("--archive", type=Path, help="Published report directory")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = charts(args.root or args.archive, archive=args.archive is not None)
    with args.out.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
