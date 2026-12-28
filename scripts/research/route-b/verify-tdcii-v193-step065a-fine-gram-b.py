#!/usr/bin/env python3
"""Repeat the pinned three-limb spatial Gram and dyadic witnesses for bank B."""

import argparse
from pathlib import Path
import runpy
import sys

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
FINE_CODE = SCRIPTS / "audit-tdcii-v193-step065a-fine-gram.py"
CELL_CODE = SCRIPTS / "verify-tdcii-v193-step065a-fine-gram-cells.py"
BANK_A_ARCHIVE = RESULTS / "v193-step065a-legacy-fine-gram"
BANK_B_OLD = RESULTS / "v193-step065a-direct-ray-recovery/recovered-gram-b.json"
HISTORICAL_REJECTION = RESULTS / "v193-step065a-numerical-repair/input-rejection.json"
CUSTODY = RESULTS / "v193-step065a-spatial-whitening-recheck/spatial-gram-registration.json"
FINE = runpy.run_path(str(FINE_CODE))
CELLS = runpy.run_path(str(CELL_CODE))
digest, read, write, require = (FINE[name] for name in ("digest", "read", "write", "require"))


def registration(source, old, known):
    plan = FINE["check_plan"]()
    pinned = read(BANK_A_ARCHIVE / "fine-gram-registration.json")
    require(digest(FINE_CODE) == pinned["runner_sha256"]
            and digest(FINE["NATIVE"]) == pinned["native_sha256"]
            and digest(FINE["BASE_PATH"]) == pinned["base_sha256"],
            "The three-limb implementation differs from the accepted bank A runner")
    prior = read(BANK_B_OLD)
    hashes = {str(path): digest(path) for path in (
        FINE_CODE, CELL_CODE, FINE["NATIVE"], FINE["BASE_PATH"], CUSTODY, BANK_B_OLD,
        BANK_A_ARCHIVE / "fine-gram-a.json", BANK_A_ARCHIVE / "decision.json",
        HISTORICAL_REJECTION, CONFIG / "high-precision-direction-controls.json")}
    source_sha = digest(source / "source-bank.json")
    require(source_sha == prior["bank_manifest_sha256"] == read(CUSTODY)["bank_manifests"]["B"]
            and digest(old / "receipt.json") == digest(BANK_B_OLD), "Changed registered bank B")
    batches = read(source / "source-bank.json")
    require(batches["stable_response_copy"] == "B" and batches["source_count"] == 218547
            and len(batches["coefficient_files"]) == 720 and len(batches["moments"]) == 7,
            "Changed registered bank B denominator")
    known_receipt = read(known)
    require(known_receipt["known_answer"]["passed"]
            and known_receipt["runner_sha256"] == digest(FINE_CODE),
            "Missing unchanged bank A rational known-answer fixture")
    for b in prior["bands"]:
        require(digest(old / f"band-{b['band']:02}.npy") == b["bundle_sha256"],
                "Original B comparison bundle differs")
    return {
        "schema": "tdcii-v193-step065a-independent-fine-gram-bank-b-freeze-v1",
        "runner_sha256": digest(Path(__file__)), "pinned_files": hashes, "bank": "B",
        "bank_manifest_sha256": source_sha, "original_sha256_gate_passed": False,
        "previous_gram_b_sha256": digest(BANK_B_OLD), "known_answer_sha256": digest(known),
        "original_total_relative_gate": 1e-10, "original_whitening_allocation": 2e-11,
        "source_count": 218547, "batches": 720, "bands": 7, "formal_52_started": False,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
    }


def freeze_cells(source, old, fine):
    manifest_path = source / "source-bank.json"
    manifest, prior, comparison = (read(path) for path in (
        manifest_path, old / "receipt.json", fine / "receipt.json"))
    require(prior == read(BANK_B_OLD)
            and comparison["label"] == manifest["stable_response_copy"] == "B"
            and comparison["runner_sha256"] == digest(FINE_CODE)
            and digest(manifest_path) == prior["bank_manifest_sha256"]
            == comparison["bank_manifest_sha256"], "Changed independent exact-cell inputs")
    return {
        "schema": "tdcii-v193-step065a-fine-gram-cells-B-freeze-v1",
        "algorithm_sha256": digest(Path(__file__)), "cell_algorithm_sha256": digest(CELL_CODE),
        "weak_coordinate_sha256": digest(CELLS["WEAK"]), "manifest_sha256": digest(manifest_path),
        "baseline_gram_sha256": digest(old / "receipt.json"),
        "fine_gram_sha256": digest(fine / "receipt.json"),
        "selector": "Reuse exact frozen weak coordinates and deduplicated first/middle/last supports",
        "cells": CELLS["derive_cells"](source, manifest),
        "original_total_relative_gate": 1e-10, "original_whitening_allocation": 2e-11,
        "original_sha256_gate_passed": False, "formal_52_started": False, "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False,
        "sealed_streams": comparison["sealed_streams"], "legacy_sampling": comparison["legacy_sampling"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "run", "freeze-cells", "cells"))
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--old", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fine", type=Path)
    p.add_argument("--registration", type=Path)
    p.add_argument("--known-answer-receipt", type=Path)
    args = p.parse_args()
    require(not args.out.exists(), "Refusing to overwrite an enrolled artifact")
    if args.mode == "freeze":
        write(args.out, registration(args.source, args.old, args.known_answer_receipt))
    elif args.mode == "run":
        args.previous = args.old
        def enrolled(source, old, known):
            return registration(source, old, known)
        # The numerical runner is exactly the accepted A implementation. Bind
        # only the registered manifest, predecessor and bank label for B.
        run = FINE["run"]
        frozen_a_plan = runpy.run_path(str(FINE_CODE))["check_plan"]
        run.__globals__.update({"registration": enrolled, "LABEL": "B"})
        FINE["check_plan"] = frozen_a_plan
        args.out.mkdir(parents=True)
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib, native = FINE["BASE"]["native_engine"](FINE["NATIVE"], args.out.with_suffix(suffix))
        known = FINE["known_answer"](lib)
        result = run(args, lib, native, known)
        result["independent_bank_wrapper_sha256"] = digest(Path(__file__))
        write(args.out / "receipt.json", result)
    elif args.mode == "freeze-cells":
        write(args.out, freeze_cells(args.source, args.old, args.fine))
    else:
        replay = CELLS["replay"]
        replay.__globals__["register"] = freeze_cells
        result = replay(args)
        result["independent_bank_wrapper_sha256"] = digest(Path(__file__))
        write(args.out, result)


if __name__ == "__main__":
    main()

