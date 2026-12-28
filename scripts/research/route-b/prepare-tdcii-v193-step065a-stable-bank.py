#!/usr/bin/env python3
"""Build a stable-response diagnostic bank and re-evaluate all seven covariances."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import numpy as np


BASE = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
ORIGINAL = BASE / "v193-step063/source-bank.json"
INVENTORY = BASE / "v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
PARENT = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
PREVIOUS = BASE / "v193-step065a-rebuilt-equivalence/path-a-source-bank.json"
DATA = Path("data/processed/tdcii")
RECOVERED = DATA / "v193-065a-original-source-recovery"
METADATA_BANK = DATA / "v193-065a-rebuilt-reference/path-a"
VALIDATOR = SCRIPTS / "verify-tdcii-v193-step065a-rebuilt-covariances.py"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def verify_protocol(protocol):
    plan = read(protocol)
    require(plan.get("schema") == "tdcii-v193-step065a-stable-response-repair-v1"
            and plan.get("new_observation_draws") == 0
            and not plan.get("held_out_physical_confirmation_opened"),
            "Stable protocol may not draw observations or unseal confirmation")
    old = read(PARENT)
    require(plan["sealed_streams"] == old["sealed_streams"]
            and plan["legacy_sampling"] == old["legacy_sampling"], "Changed seal or legacy state")
    require(plan["pinned_files"][PARENT.as_posix()] == digest(PARENT), "Frozen covariance protocol changed")
    require(plan["pinned_files"][PREVIOUS.as_posix()] == digest(PREVIOUS), "Frozen source geometry changed")
    archived_validator = subprocess.check_output(["git", "show", f'{plan["parent_commit"]}:{VALIDATOR.as_posix()}'])
    require(sha256(archived_validator).hexdigest() == digest(VALIDATOR), "Frozen covariance validator changed")
    require(plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == 1e-10,
            "Original covariance threshold changed")
    require(plan["exact_original_plane_indices"] == old["freeze_inputs"]["original_planes_mandatory"],
            "Exact original covariance denominator changed")
    for raw, value in plan["pinned_files"].items():
        require(digest(Path(raw)) == value, f"Changed immutable artifact: {raw}")
    return plan


def link_payload(source, dest, pin):
    require(digest(source) == pin, f"Frozen source payload changed: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve())


def bind_producer(producer, selected, protocol, expected_geometry):
    book = read(producer)
    require(book.get("protocol_sha256") == digest(protocol) and book.get("geometry") == expected_geometry,
            "Wrong stable producer protocol or geometry")
    rows = book["coefficient_files"]
    by_name = {row["file"]: row for row in rows}
    require(set(by_name) == selected and len(rows) == len(by_name) == 114,
            "Producer must bind all and only 114 missing batches")
    require(sum(row["count"] for row in rows) == 57251, "Missing catalogue rows")
    return by_name


def stage(args, plan):
    archive = read(ORIGINAL)
    previous = read(PREVIOUS)
    require(digest(args.metadata / "source-bank.json") == digest(PREVIOUS),
            "Metadata bank differs from the previous immutable A bank")
    missing = set(read(INVENTORY)["missing_files"])
    selected = {name for name in missing if name.startswith("coefficients/")}
    require(set(plan["frozen_replacement_files"]) == selected, "Stable coefficient subset changed")
    supplied = bind_producer(args.producer, selected, args.protocol, args.label)
    sources = archive["source_ids_file"]
    args.out.mkdir(parents=True, exist_ok=False)
    link_payload(args.recovered / sources["file"], args.out / sources["file"], sources["sha256"])
    roster = np.load(args.out / sources["file"], allow_pickle=False)
    roster_sha = sha256(np.ascontiguousarray(roster, dtype="<i8").tobytes()).hexdigest()
    require(len(roster) == len(np.unique(roster)) == 218547 and roster_sha == archive["source_ids_sha256"],
            "Original source ID roster differs")
    walked = np.zeros(roster.shape, dtype=bool)
    files = []
    for source, earlier in zip(archive["coefficient_files"], previous["coefficient_files"], strict=True):
        name = source["file"]
        if name in selected:
            item = supplied[name]
            require(all(source[k] == item[k] for k in ("file", "count", "band_index")),
                    f"Stable producer changed file geometry: {name}")
            parent = args.producer.parent
        else:
            item = source
            parent = args.recovered
        link_payload(parent / name, args.out / name, item["sha256"])
        geom = args.metadata / name
        if name in selected:
            require(digest(geom) == earlier["sha256"], f"Previous source geometry payload changed: {name}")
        with np.load(args.out / name, allow_pickle=False) as bank, np.load(geom, allow_pickle=False) as old:
            for key in ("columns", "source_rows", "source_ids"):
                require(np.array_equal(bank[key], old[key]), f"Original source geometry changed in {name}: {key}")
            rows, ids, cols = (bank[k] for k in ("source_rows", "source_ids", "columns"))
            require(len(np.unique(rows)) == len(rows) == source["count"]
                    and np.all((0 <= rows) & (rows < len(roster)))
                    and np.array_equal(ids, roster[rows]) and not walked[rows].any(), f"Repeated/wrong source rows: {name}")
            require(np.all((0 <= cols) & (cols < 4740))
                    and len(np.unique(cols)) == len(cols), f"Invalid packed-coordinate support: {name}")
            for part in ("cosine", "sine"):
                x = bank[part]
                require(x.shape == (len(rows), len(cols)) and x.dtype == np.float64 and np.isfinite(x).all(),
                        f"Invalid quadrature: {name} {part}")
            walked[rows] = True
        files.append({**source, "sha256": item["sha256"]})
    require(len(files) == 720 and walked.all(), "Incomplete source bank walk")
    stages = {k: v for k, v in archive.items() if k not in ("moments", "coefficient_files", "moment_witness", "passed", "wall_seconds", "protocol_sha256")}
    stages.update({"schema": "tdcii-v193-step065a-stable-response-coefficients-v1",
                   "stable_response_protocol_sha256": digest(args.protocol),
                   "historical_equivalence_protocol_sha256": digest(PARENT),
                   "equivalence_protocol_sha256": digest(PARENT),
                   "stable_producer_sha256": digest(args.producer),
                   "original_custody_gate_passed": False, "coefficient_files": files,
                   "stable_response_copy": args.label, "new_observation_draws": 0,
                   "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"]})
    write(args.out / "coefficient-manifest.json", stages)
    return stages, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--covariance-receipt", type=Path, required=True)
    parser.add_argument("--recovered", type=Path, default=RECOVERED)
    parser.add_argument("--metadata", type=Path, default=METADATA_BANK)
    parser.add_argument("--label", choices=["A", "B"], required=True)
    args = parser.parse_args()
    require(not args.covariance_receipt.exists(), "Refusing to overwrite covariance receipt")
    plan = verify_protocol(args.protocol)
    staged, archive = stage(args, plan)
    validation = runpy.run_path(str(VALIDATOR))
    plane_root = args.out / "computed-planes"
    band = validation["verify"](SimpleNamespace(
        protocol=PARENT, recovered=args.recovered, coefficient_manifest=args.out / "coefficient-manifest.json",
        planes_out=plane_root, bank=args.out,
    ))
    band["stable_response_protocol_sha256"] = digest(args.protocol)
    band["stable_producer_sha256"] = digest(args.producer)
    band["stable_stage_implementation_sha256"] = digest(Path(__file__))
    band["stable_response_copy"] = args.label
    band["is_stable_response_covariance_arithmetic_only"] = True
    write(args.covariance_receipt, band)
    moments = []
    for plane, verified in zip(archive["moments"], band["bands"], strict=True):
        require(plane["file"] == verified["file"], "Covariance registration order changed")
        link_payload(plane_root / plane["file"], args.out / plane["file"], verified["output_sha256"])
        moments.append({**plane, "sha256": verified["output_sha256"]})
    document = {**staged, "schema": "tdcii-v193-step065a-stable-response-bank-v1",
                "moments": moments, "covariance_receipt_sha256": digest(args.covariance_receipt),
                "covariance_subgate_passed": band["all_seven_band_metrics_pass"],
                "complete_for_diagnostic_replay": True}
    write(args.out / "source-bank.json", document)
    print(f"Stable {args.label}: {sum(row['passed'] for row in band['bands'])}/7 covariance planes pass",
          flush=True)


if __name__ == "__main__":
    main()
