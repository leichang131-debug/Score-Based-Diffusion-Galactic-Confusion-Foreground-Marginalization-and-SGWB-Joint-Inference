#!/usr/bin/env python3
"""Assemble independent frozen historical Triangle forward input banks."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path("results/research/route-b")
CODE = Path("scripts/research/route-b")
CONF = Path("configs/research/route-b/v193-step065a")
ARCHIVE = ROOT / "v193-step063/source-bank.json"
FORWARD = ROOT / "v193-step0602/population-forward/streamed-actions.npz"
PLAN = CONF / "triangle-forward-missing-only.json"
EQUIVALENCE = CONF / "rebuilt-equivalence.json"
ASSEMBLY = CODE / "build-tdcii-v193-step065a-spatial-controlled-banks.py"
FINE = CODE / "audit-tdcii-v193-step065a-fine-gram.py"
PREVIOUS = {
    "first": ROOT / "v193-step065a-legacy-fine-gram/fine-gram-a.json",
    "second": ROOT / "v193-step065a-repaired-whitening/fine-gram-b/receipt.json",
}
BASE = runpy.run_path(str(ASSEMBLY))
read, write, digest, require, link, load_factors, topology = (
    BASE[key] for key in ("read", "write", "digest", "require", "link", "load_factors", "check_topology")
)
FLAGS = {
    "original_sha256_gate_passed": False, "formal_52_started": False,
    "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}
SIZE = 4740


def metadata(row):
    return {k: v for k, v in row.items() if k != "sha256"}


def registration(args):
    plan = read(PLAN)
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(PLAN)], text=True).strip()
    require(commit and subprocess.check_output(["git", "show", f"{commit}:{PLAN}"]) == PLAN.read_bytes(),
            "Protocol is not committed")
    require(all(plan[k] == v for k, v in FLAGS.items())
            and plan["gates"]["total_relative"] == 1e-10
            and plan["gates"]["covariance_whitening_at_endpoint"] == 2e-11,
            "Changed paused scope or thresholds")
    for name, expected in plan["pinned_files"].items():
        require(digest(Path(name)) == expected, f"Frozen asset changed: {name}")
    label = {"first": "A", "second": "B"}[args.trial]
    base = digest(args.base / "source-bank.json")
    require(base == plan["source_roster"]["spatial_bank_sha256"][label], "Changed prior spatial bank")
    archived_fine = PREVIOUS[args.trial]
    actual_fine = args.prior_fine / "receipt.json"
    require(read(actual_fine)["bands"] == read(archived_fine)["bands"]
            and read(actual_fine)["bank_manifest_sha256"] == base, "Changed prior fine Gram")
    triangle_pin = digest(args.triangle_registration)
    require(read(args.triangle_registration)["protocol_sha256"] == digest(PLAN), "Changed Triangle freeze")
    return {
        "schema": "tdcii-v193-step065a-triangle-forward-hybrid-bank-freeze-v1",
        "execution": args.trial, "prior_bank_label": label, "protocol_commit": commit,
        "protocol_sha256": digest(PLAN), "archive_manifest_sha256": digest(ARCHIVE),
        "prior_bank_manifest_sha256": base, "triangle_registration_sha256": triangle_pin,
        "prior_fine_receipt_sha256": digest(actual_fine),
        "prior_fine_archive_receipt_sha256": digest(archived_fine),
        "implementation_sha256": {str(path): digest(path) for path in (Path(__file__), ASSEMBLY, FINE, EQUIVALENCE)},
        "canonical_moment_algorithm": "Original ordered per-batch binary64 half Gram",
        "fine_moment_algorithm": "Three exact fixed-point limbs with certified residual",
        **FLAGS,
    }


def encoded(items):
    result = sha256()
    for value, dtype in items:
        result.update(np.asarray(value, dtype=dtype).tobytes())
    return result.hexdigest()


def check_rendered(record, value):
    for field in ("source_ids", "source_rows", "columns"):
        singular = "source_id" if field == "source_ids" else field
        require(record[f"{singular}_sha256"] == encoded([(value[field], "<i8")]), f"Replay {field} mismatch")
    require(record["coefficient_payload_sha256"] == encoded(
        [(value[name], dtype) for name, dtype in
         (("source_ids", "<i8"), ("columns", "<i8"), ("cosine", "<f8"), ("sine", "<f8"))]),
        "Replay phase-factor digest mismatch")


def assemble(args, reg):
    started = perf_counter()
    original, old, plan = read(ARCHIVE), read(args.base / "source-bank.json"), read(PLAN)
    replay_path = args.triangle / "receipt.json"
    replay = read(replay_path)
    require(replay["registration_sha256"] == reg["triangle_registration_sha256"]
            and replay["protocol_sha256"] == reg["protocol_sha256"] and replay["run"] == args.trial
            and replay["phase_epoch_tcb_s"] == old["phase_epoch_tcb_s"] == original["phase_epoch_tcb_s"] == 0
            and replay["phase_verified"] and replay["source_ids_verified"]
            and replay["cross_day_same_tcb_epoch"] and all(replay[k] == v for k, v in FLAGS.items()),
            "Changed forward receipt or phase convention")
    fresh, recovered = ({row["file"]: row for band in plan["bands"].values() for row in band[key]}
                        for key in ("fresh_triangle_forward", "original_recovered_and_retained"))
    outside = {row["file"] for row in plan["original_missing_outside_00_01_prior_paths_retained"]}
    rendered = {row["file"]: row for row in replay["batches"]}
    payloads = {str(path.relative_to(args.triangle)) for path in (args.triangle / "coefficients").glob("*.npz")}
    require(len(rendered) == len(replay["batches"]) == len(fresh) == 104
            and rendered.keys() == fresh.keys() == payloads and len(recovered) == 7 and len(outside) == 3,
            "Missing-only denominator mismatch")
    args.out.mkdir(parents=True)
    roster_file = original["source_ids_file"]
    link(args.base / roster_file["file"], args.out / roster_file["file"], roster_file["sha256"])
    roster = np.load(args.out / roster_file["file"], allow_pickle=False)
    require(len(roster) == len(np.unique(roster)) == 218547
            and encoded([(roster, "<i8")]) == original["source_ids_sha256"],
            "Historical source roster changed")
    seen = np.zeros(len(roster), dtype=bool)
    custody, records, moments = [], [], []
    counts = Counter()
    with np.load(FORWARD, allow_pickle=False) as reference:
        numerators = reference["source_count_per_band"]
        require(np.array_equal(reference["bins"], original["frequency_bins"]), "Changed frequency map")
    for band, (archived, prior) in enumerate(zip(original["moments"], old["moments"], strict=True)):
        require(metadata(archived) == metadata(prior) and archived["band_index"] == band, "Band chart changed")
        matrix = np.zeros((SIZE, SIZE)) if band in (0, 1) else None
        for expected, previous in zip(original["coefficient_files"], old["coefficient_files"], strict=True):
            if expected["band_index"] != band:
                continue
            require(metadata(expected) == metadata(previous), "Coefficient chart changed")
            name = expected["file"]
            path, expected_sha = args.base / name, previous["sha256"]
            role = "out_of_scope_prior_replacement" if name in outside else "original_retained"
            if name in fresh:
                check = rendered[name]
                path, expected_sha, role = args.triangle / name, check["sha256"], "fresh_triangle_forward"
                require(check["original_archive_sha256"] == expected["sha256"]
                        and check["count"] == expected["count"] and check["band_index"] == band,
                        f"Replay changed archive metadata for {name}")
            elif name in recovered:
                witness = recovered[name]
                expected_sha, role = expected["sha256"], "previously_recovered_original"
                path = args.witnesses / witness["verified_paths"][0]
                require(all(digest(args.witnesses / relative) == expected_sha
                            for relative in witness["verified_paths"]), f"Durable original changed: {name}")
            elif name not in outside:
                require(expected_sha == expected["sha256"], f"Retained original payload changed: {name}")
            destination = args.out / name
            link(path, destination, expected_sha)
            values = load_factors(destination)
            cols, rows, ids = (values[key] for key in ("columns", "source_rows", "source_ids"))
            c, s = values["cosine"], values["sine"]
            require(all(a.ndim == 1 and a.dtype.kind in "iu" for a in (cols, rows, ids))
                    and len(np.unique(cols)) == len(cols) and np.all((cols >= 0) & (cols < SIZE))
                    and len(np.unique(rows)) == len(rows) == len(ids) == expected["count"]
                    and np.all((rows >= 0) & (rows < len(roster))) and not np.any(seen[rows])
                    and np.array_equal(roster[rows], ids)
                    and c.dtype == s.dtype == np.float64 and c.shape == s.shape == (len(rows), len(cols))
                    and np.isfinite(c).all() and np.isfinite(s).all(), f"Invalid original geometry: {name}")
            if role in ("fresh_triangle_forward", "previously_recovered_original"):
                topology(values, load_factors(args.base / name), expected["count"])
            if role == "fresh_triangle_forward":
                check_rendered(rendered[name], values)
            if matrix is not None:
                matrix[np.ix_(cols, cols)] += (c.T @ c + s.T @ s) * 0.5
            seen[rows] = True
            counts[band] += len(rows)
            records.append(dict(expected, sha256=expected_sha))
            custody.append({"file": name, "role": role, "band": band, "count": len(rows),
                            "sha256": expected_sha, "archive_sha256": expected["sha256"],
                            "archive_sha_matches": expected_sha == expected["sha256"]})
        require(counts[band] == numerators[band], f"Band {band} source count changed")
        destination = args.out / archived["file"]
        if matrix is None:
            link(args.base / prior["file"], destination, prior["sha256"])
        else:
            np.save(destination, matrix, allow_pickle=False)
        moments.append(dict(archived, sha256=digest(destination)))
        print(args.trial, f"band {band:02d}", counts[band], flush=True)
    require(seen.all() and len(records) == 720, "Incomplete source traversal")
    by_name = {record["file"]: record for record in records}
    records = [by_name[r["file"]] for r in original["coefficient_files"]]
    bank = dict(original, schema="tdcii-v193-step065a-triangle-forward-hybrid-bank-v1",
                coefficient_files=records, moments=moments, protocol_sha256=digest(EQUIVALENCE),
                triangle_forward_protocol_sha256=digest(PLAN), stable_response_copy=reg["prior_bank_label"],
                diagnostic_only=True, **FLAGS)
    write(args.out / "source-bank.json", bank)
    stream = {}
    for band in (0, 1):
        parts = [x for x in custody if x["band"] == band]
        actual = sha256(b"".join(bytes.fromhex(r["sha256"]) for r in parts)).hexdigest()
        archived = sha256(b"".join(bytes.fromhex(r["archive_sha256"]) for r in parts)).hexdigest()
        stream[str(band)] = {"ordered_sha256": actual, "archived_ordered_sha256": archived,
                             "archived_stream_sha_matches": actual == archived, "batches": len(parts),
                             "archive_exact_batches": sum(r["archive_sha_matches"] for r in parts)}
    write(args.out / "assembly-receipt.json", {
        **reg, "registration_sha256": digest(args.registration), "triangle_receipt_sha256": digest(replay_path),
        "bank_manifest_sha256": digest(args.out / "source-bank.json"), "band_streams": stream,
        "scope_counts": dict(Counter(r["role"] for r in custody)), "band_source_counts": dict(counts),
        "coefficient_custody": custody, "moments": moments, "source_geometry_verified": True,
        "seconds": perf_counter() - started,
    })
    print(args.trial, "hybrid bank assembled", flush=True)


def refine(args, reg):
    started = perf_counter()
    primary = read(args.out / "source-bank.json")
    assembly = read(args.out / "assembly-receipt.json")
    require(assembly["registration_sha256"] == digest(args.registration)
            and assembly["bank_manifest_sha256"] == digest(args.out / "source-bank.json"),
            "Complete the independent rounded bank first")
    prior = read(args.prior_fine / "receipt.json")
    fine = runpy.run_path(str(FINE))
    target = args.out / "fine"
    target.mkdir()
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib, native = fine["BASE"]["native_engine"](fine["NATIVE"], target / f"native{suffix}")
    known = fine["known_answer"](lib)
    require(known["passed"], "Independent decoded-Gram fixture failed")
    bands = []
    for band, (moment, archived) in enumerate(zip(primary["moments"], prior["bands"], strict=True)):
        original_plane = args.out / moment["file"]
        require(digest(original_plane) == moment["sha256"], "Stored moment changed")
        output = target / f"band-{band:02}.npy"
        if band not in (0, 1):
            require(moment["sha256"] == archived["stored_plane_sha256"], "Prior unchanged band changed")
            link(args.prior_fine / output.name, output, archived["bundle_sha256"])
            bands.append(dict(archived, lineage="carried unchanged from enrolled spatial fine Gram"))
            continue
        high, low, radius = (np.zeros((SIZE, SIZE)) for _ in range(3))
        count = 0
        batches = [batch for batch in primary["coefficient_files"] if batch["band_index"] == band]
        for batch in batches:
            path = args.out / batch["file"]
            require(digest(path) == batch["sha256"], "Source coefficient changed before fine covariance")
            payload = load_factors(path)
            phases = np.concatenate([payload["cosine"], payload["sine"]], axis=0)
            limbs = [np.ascontiguousarray(a) for a in fine["split_product"](phases, phases)]
            cols = np.asarray(payload["columns"], dtype=np.intc)
            lib.tdcii_cov_insert_banded(SIZE, len(cols), cols, high, low, radius, *limbs)
            count += batch["count"]
        values = (high, low, radius)
        radius_frob = fine["frob"](radius)
        require(all(np.isfinite(a).all() for a in values) and np.all(radius >= 0)
                and count == archived["sources"] and len(batches) == archived["batches"],
                "Invalid compensated planes or incomplete band")
        arr = np.lib.format.open_memmap(output, mode="w+", dtype=np.float64, shape=(3, SIZE, SIZE))
        for i, a in enumerate(values):
            arr[i] = a
        arr.flush()
        del arr, high, low, radius, values
        bands.append({
            "band": band, "sources": count, "batches": len(batches),
            "stored_plane_sha256": moment["sha256"], "bundle_sha256": digest(output),
            "accumulation_radius_frobenius_upper": radius_frob,
            "previous_bundle_sha256": archived["bundle_sha256"], "lineage": "fresh three-limb compensated Gram",
        })
        print(args.trial, f"fine band {band:02d}", count, flush=True)
    write(target / "receipt.json", {
        "schema": "tdcii-v193-step065a-triangle-forward-fine-Gram-v1",
        "label": reg["prior_bank_label"], "bank_manifest_sha256": assembly["bank_manifest_sha256"],
        "bands": bands, "batches": 720, "sources": 218547, "known_answer": known, "native": native,
        "assembly_receipt_sha256": digest(args.out / "assembly-receipt.json"),
        "protocol_sha256": reg["protocol_sha256"], "registration_sha256": digest(args.registration),
        "runner_sha256": digest(FINE), "wrapper_sha256": digest(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, **FLAGS,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "assemble", "refine"))
    parser.add_argument("--trial", choices=("first", "second"), required=True)
    for name in ("base", "prior-fine", "witnesses", "triangle", "triangle-registration", "registration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    enroll = registration(args)
    if args.mode == "freeze":
        write(args.registration, enroll)
    else:
        require(read(args.registration) == enroll, "Input differs from frozen execution")
        (assemble if args.mode == "assemble" else refine)(args, enroll)


if __name__ == "__main__":
    main()
