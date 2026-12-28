#!/usr/bin/env python3
"""Independently verify missing-only Triangle forward banks against the archived bands."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from fractions import Fraction
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
ARCHIVE = ROOT / "v193-step063/source-bank.json"
RECOVERY = ROOT / "v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
REJECTION = ROOT / "v193-step065a-numerical-repair/input-rejection.json"
WITNESSES = ROOT / "v193-step065a-legacy-fine-gram/triangle-durable-witnesses.json"
PRIOR_WEAK = ROOT / "v193-step065a-spatial-whitening-recheck/spatial-matched-weak.json"
PLAN = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
NEW_PLAN = PLAN.with_name("triangle-forward-missing-only.json")
FORWARD = ROOT / "v193-step0602/population-forward/streamed-actions.npz"
FORWARD_META = FORWARD.with_suffix(".json")
RETARDED = ROOT / "v193-step0602/population-retarded/streamed-actions.npz"
COVARIANCE = SCRIPTS / "verify-tdcii-v193-step065a-rebuilt-covariances.py"
EXACT = SCRIPTS / "verify-tdcii-v193-step065a-weak-coordinate-exact.py"
TRIANGLE = SCRIPTS / "audit-tdcii-v193-step065a-triangle-matched-replay.py"
TOL = Fraction(1, 10**10)
PAUSES = {
    "original_sha256_gate_passed": False, "new_observation_draws": 0,
    "formal_52_started": False, "held_out_physical_confirmation_opened": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def manifests(args):
    return {"first": args.first / "source-bank.json", "second": args.second / "source-bank.json"}


def archive_scope(archive):
    files = {item["file"]: item for item in archive["coefficient_files"]}
    missing = set(read(RECOVERY)["missing_files"]) & set(files)
    witnesses = {"coefficients/" + x["file"] for x in read(WITNESSES)["batches"]
                 if not x["original_payload_available_before_replay"]
                 and any(r["persisted_matched_archive_witness"] for r in x["runs"])}
    require(len(files) == 720 and len(missing) == 114 and len(witnesses) == 7 and witnesses <= missing,
            "Original batch or durable witness inventory changed")
    target = {name for name in missing - witnesses if files[name]["band_index"] in (0, 1)}
    require(len(target) == 104 and sum(files[name]["band_index"] == 0 for name in target) == 24,
            "Frozen missing-only 24+80 roster changed")
    return files, missing, witnesses, target


def freeze(args):
    archive = read(ARCHIVE)
    plan = read(NEW_PLAN)
    pins = (ARCHIVE, RECOVERY, REJECTION, WITNESSES, PRIOR_WEAK, PLAN, NEW_PLAN,
            FORWARD, FORWARD_META, RETARDED, COVARIANCE, EXACT, TRIANGLE)
    _, missed, witnesses, target = archive_scope(archive)
    ids = archive["source_ids_file"]
    require(plan["source_roster"]["phase_epoch_tcb_s"] == archive["phase_epoch_tcb_s"] == 0
            and archive["source_count"] == 218547 and archive["matrix_dimension"] == 4740
            and len(archive["moments"]) == 7,
            "Frozen source dimensions or epoch changed")
    require(args.first.resolve() != args.second.resolve()
            and all(digest(path.parent / ids["file"]) == ids["sha256"]
                    for path in manifests(args).values()),
            "Independent candidate paths or original source ID fingerprints changed")
    preserved_planes = {item["file"]: item["sha256"] for item in archive["moments"]
                        if item["band_index"] in (3, 4, 6)}
    require(all(digest(args.recovered / f) == sha for f, sha in preserved_planes.items()),
            "Changed an originally retained covariance plane")
    return {
        "schema": "tdcii-v193-step065a-historical-forward-band-freeze-v1",
        "implementation_sha256": digest(Path(__file__)),
        "dependency_sha256": {path.as_posix(): digest(path) for path in pins},
        "global_protocol_sha256": digest(NEW_PLAN), "prior_equivalence_protocol_sha256": digest(PLAN),
        "candidate_manifest_sha256": {label: digest(path) for label, path in manifests(args).items()},
        "original_recovery_plane_sha256": preserved_planes,
        "original_missing_coefficient_batches": len(missed),
        "retained_byte_identical_durable_witnesses": sorted(witnesses),
        "triangle_forward_fresh_batch_roster": sorted(target),
        "weak_coordinate_count": {"0": 112, "1": 108},
        "source_batches": 720, "sources": 218547, "matrix_dimension": 4740,
        "phase_epoch_tcb_s": 0, "original_total_relative_gate": float(TOL),
        "original_whitening_relative_budget": 2e-11, **PAUSES,
    }


def verified_manifests(args, archive, frozen):
    books = {label: read(path) for label, path in manifests(args).items()}
    originals, missing, witnesses, _ = archive_scope(archive)
    keep = {name: x["sha256"] for name, x in originals.items() if name not in missing or name in witnesses}
    keep |= frozen["original_recovery_plane_sha256"]
    for book in books.values():
        for k in ("source_count", "source_ids_sha256", "source_ids_file", "frequency_bins",
                  "phase_epoch_tcb_s", "matrix_dimension"):
            require(book[k] == archive[k], f"Candidate changed original metadata {k}")
        for family in ("coefficient_files", "moments"):
            for item, ref in zip(book[family], archive[family], strict=True):
                require(all(item[k] == v for k, v in ref.items() if k != "sha256"),
                        f"Candidate changed original array geometry {item['file']}")
                if item["file"] in keep:
                    require(item["sha256"] == keep[item["file"]],
                            f"A retained SHA-256 payload was changed: {item['file']}")
    return books


def replay_evidence(args, target):
    registration_sha = digest(args.replay / "registration.json")
    records = {}
    for role in ("first", "second"):
        book = read(args.replay / role / "receipt.json")
        require(book["run"] == role and book["registration_sha256"] == registration_sha
                and book["protocol_sha256"] == digest(NEW_PLAN)
                and book["phase_epoch_tcb_s"] == 0 and book["cross_day_same_tcb_epoch"]
                and book["phase_verified"] and book["source_ids_verified"]
                and not book["new_observation_draws"] and not book["formal_52_started"]
                and not book["held_out_physical_confirmation_opened"]
                and book["phase_rays"] == [[1, 0, .25], [1, 1, .0625], [0, 1, .25], [1, -1, .0625]],
                f"Changed Triangle {role} registration or phase convention")
        touched = [r for r in book["batches"] if r["provenance"] == "fresh_triangle_forward"]
        require(len(touched) == book["missing_batches_replayed"] == len(target)
                and {r["file"] for r in touched} == target, f"Unexpected Triangle {role} replay roster")
        records[role] = book
    for key in ("catalogue_zero_phase_sha256", "frozen_observation_times_tcb_sha256",
                "frozen_observation_start_times_tcb_s", "catalogue_phase_convention"):
        require(records["first"][key] == records["second"][key], f"Replay phase mismatch: {key}")
    return records


def weak_scope(archive, exact):
    columns = {item["band_index"]: [row["packed_coordinate"] for row in item["rows"]]
               for item in read(PRIOR_WEAK)["weak_bands"] if item["band_index"] in (0, 1)}
    require({b: len(set(q)) for b, q in columns.items()} == {0: 112, 1: 108},
            "Weak roster changed")
    historical = {}
    for name, artifact in (("forward", FORWARD), ("retarded", RETARDED)):
        with np.load(artifact, allow_pickle=False) as ref:
            require(np.array_equal(ref["bins"], archive["frequency_bins"]), "Archived bin geometry changed")
            historical[name] = {b: [exact["stored_units"](v) for v in ref["diagonal_by_band"][b, q]]
                                for b, q in columns.items()}
    return columns, historical


def compare_source_factors(arrays, ids, norm_check):
    first, second = (tuple(arrays[r][k] for k in ("cosine", "sine")) for r in ("first", "second"))
    forward, reverse = norm_check(first, second, ids), norm_check(second, first, ids)
    dot = np.sum(first[0] * second[0] + first[1] * second[1], axis=1)
    phase = bool((dot > 0.).all())
    return {"first_vs_second": forward, "second_vs_first": reverse,
            "every_signed_phase_dot_product_positive": phase,
            "passed": not (forward["sources_over_gate"] or reverse["sources_over_gate"]) and phase}


def audit_batch(name, reference, args, files, rendered, check, roster, dim, hashes, byte_matches):
    arrays = {}
    band = reference["band_index"]
    for role in ("first", "second"):
        path = getattr(args, role) / name
        file_sha = digest(path)
        require(file_sha == files[role][name]["sha256"], f"Changed sealed payload {role}/{name}")
        byte_matches[role][band] += file_sha == reference["sha256"]
        if name in rendered[role]:
            record = rendered[role][name]
            require(file_sha == record["sha256"] == digest(args.replay / role / name),
                    f"Wrong Triangle payload lineage {role}/{name}")
        arrays[role] = (arrays["first"] if role == "second" and file_sha == files["first"][name]["sha256"]
                        else check["load_npz"](path, check["FIELDS"]))
        cols, rows, ids, c, s = (arrays[role][field] for field in check["FIELDS"])
        check["check_geometry"](c, s, cols, rows, ids, reference, roster, dim)
        for arr, dtype in ((ids, "<i8"), (cols, "<i8"), (c, "<f8"), (s, "<f8")):
            hashes[role][band].update(np.ascontiguousarray(arr, dtype=dtype))
        if name in rendered[role]:
            for key, arr in (("source_id_sha256", ids), ("source_rows_sha256", rows), ("columns_sha256", cols)):
                require(sha256(np.ascontiguousarray(arr, dtype="<i8")).hexdigest() == record[key],
                        f"Changed independently rendered {key}: {role}/{name}")
    left, right = arrays["first"], arrays["second"]
    require(all(np.array_equal(left[k], right[k]) for k in ("columns", "source_rows", "source_ids")),
            f"Triangle repeats differ in source ID/order or coordinate layout: {name}")
    return arrays


def add_powers(power, columns, arrays, band, legacy, exact):
    keys = {i: j for j, i in enumerate(columns[band])}
    selected = [(keys[int(coord)], i) for i, coord in enumerate(arrays["first"]["columns"]) if int(coord) in keys]
    values = None
    for role, payload in arrays.items():
        if role == "first" or payload is not arrays["first"]:
            factors = payload["cosine"], payload["sine"]
            values = legacy["powers"](factors, [i for _, i in selected], exact["variance_units"])
        for (slot, _), value in zip(selected, values, strict=True):
            power[role][band][slot] += value


def source_and_weak(args, archive, books, replay):
    roles = "first", "second"
    originals, missing, witnesses, target = archive_scope(archive)
    check = runpy.run_path(str(COVARIANCE))
    exact = runpy.run_path(str(EXACT))
    legacy = runpy.run_path(str(TRIANGLE))
    exact["verify_bit_decoder"]()
    columns, historical = weak_scope(archive, exact)
    fingerprints = read(FORWARD_META)["unweighted_band_factor_fingerprints"]
    files = {role: {x["file"]: x for x in books[role]["coefficient_files"]} for role in roles}
    rendered = {role: {x["file"]: x for x in replay[role]["batches"] if x["file"] in target} for role in roles}
    roster = np.load(args.first / archive["source_ids_file"]["file"], allow_pickle=False)
    require(sha256(np.ascontiguousarray(roster, dtype="<i8")).hexdigest() == archive["source_ids_sha256"],
            "Original decoded source roster changed")
    seen = np.zeros(len(roster), dtype=bool)
    count = [0] * 7
    hashes = {role: [sha256() for _ in range(7)] for role in roles}
    power = {role: {b: [0] * len(q) for b, q in columns.items()} for role in roles}
    replacements = []
    byte_matches = {role: [0] * 7 for role in roles}
    for name, reference in originals.items():
        band = reference["band_index"]
        arrays = audit_batch(name, reference, args, files, rendered, check,
                             roster, archive["matrix_dimension"], hashes, byte_matches)
        rows, ids = (arrays["first"][field] for field in ("source_rows", "source_ids"))
        require(not seen[rows].any(), f"Roster duplicated at {name}")
        seen[rows] = True
        count[band] += len(rows)
        if name in missing:
            provenance = ("Triangle forward" if name in target else "retained archive witness"
                          if name in witnesses else "inherited prior spatial")
            replacements.append({"file": name, "band_index": band, "count": len(ids),
                                 "provenance": provenance,
                                 "first_sha256": files["first"][name]["sha256"],
                                 "second_sha256": files["second"][name]["sha256"],
                                 "both_sha256_match_archive": all(files[r][name]["sha256"] == reference["sha256"]
                                                                  for r in roles),
                                 **compare_source_factors(arrays, ids, legacy["norm_check"])})
        if band in columns:
            add_powers(power, columns, arrays, band, legacy, exact)
    require(seen.all() and count[:2] == [24501, 155935] and len(replacements) == 114,
            "Incomplete source ID and coefficient audit")
    return weak_receipt(replay, hashes, byte_matches, count, originals, historical,
                        fingerprints, power, columns, replacements, legacy["dyad"])


def weak_receipt(replay, hashes, byte_matches, counts, originals, historical,
                 fingerprints, power, columns, replacements, dyad):
    bands = []
    for band, coordinates in columns.items():
        rows = []
        errors = {key: [] for key in ("first_vs_forward", "second_vs_forward", "repeat_vs_forward",
                                    "first_vs_retarded", "second_vs_retarded")}
        for slot, coordinate in enumerate(coordinates):
            first, second = (power[role][band][slot] for role in ("first", "second"))
            forward, retarded = (historical[role][band][slot] for role in ("forward", "retarded"))
            require(forward > 0 and retarded > 0, f"Nonpositive historical anchor {band}/{coordinate}")
            rationals = {
                "first_vs_forward": Fraction(first - forward, forward),
                "second_vs_forward": Fraction(second - forward, forward),
                "repeat_vs_forward": Fraction(first - second, forward),
                "first_vs_retarded": Fraction(first - retarded, retarded),
                "second_vs_retarded": Fraction(second - retarded, retarded),
            }
            for key, value in rationals.items():
                errors[key].append(abs(value))
            rows.append({"packed_coordinate": coordinate,
                         "power_dyads": {k: dyad(v) for k, v in (("first", first), ("second", second),
                                                               ("forward", forward), ("retarded", retarded))},
                         "signed_relative_errors": {k: float(v) for k, v in rationals.items()}})
        summary = {key: {"failures": sum(value > TOL for value in values),
                         "maximum_absolute_relative": float(max(values)),
                         "worst_packed_coordinate": coordinates[max(range(len(values)), key=values.__getitem__)]}
                   for key, values in errors.items()}
        pass_keys = "first_vs_forward", "second_vs_forward", "repeat_vs_forward"
        bands.append({"band_index": band, "coordinate_count": len(coordinates), "metrics": summary,
                      "passed": all(summary[key]["failures"] == 0 for key in pass_keys), "coordinates": rows})
    fingerprints_receipt = []
    for band, historical_fingerprint in enumerate(fingerprints):
        candidate_fingerprints = {role: paths[band].hexdigest() for role, paths in hashes.items()}
        fingerprints_receipt.append({"band_index": band, "historical_forward": historical_fingerprint,
                                     "candidate_sha256": candidate_fingerprints,
                                     "historical_identity": {role: value == historical_fingerprint
                                                             for role, value in candidate_fingerprints.items()},
                                     "identical_repeat_unweighted_coefficients":
                                         candidate_fingerprints["first"] == candidate_fingerprints["second"],
                                     "source_count": counts[band],
                                     "batch_count": sum(item["band_index"] == band for item in originals.values()),
                                     "archive_coefficient_hash_matches": {role: batch_counts[band]
                                                                          for role, batch_counts in byte_matches.items()}})
    return {"schema": "tdcii-v193-step065a-historical-forward-source-and-weak-v1",
            "all_triangle_repeat_batches_passed": all(r["passed"] for r in replacements
                                                       if r["provenance"] == "Triangle forward"),
            "all_114_previous_missing_batches_cross_bank_repeatability_passed":
                all(r["passed"] for r in replacements),
            "phase_epoch_tcb_s": 0, "phase_rays": replay["first"]["phase_rays"],
            "catalogue_zero_phase_sha256": replay["first"]["catalogue_zero_phase_sha256"],
            "frozen_observation_times_sha256": replay["first"]["frozen_observation_times_tcb_sha256"],
            "historical_weak_bands_passed": all(band["passed"] for band in bands),
            "positive_historical_forward_relative_threshold": float(TOL),
            "absolute_source_bound_at_whitened_endpoints_established": False,
            "full_bank_fingerprints": fingerprints_receipt, "replacements": replacements, "weak_bands": bands,
            **PAUSES}


def build_bands(args, archive, books):
    funcs = runpy.run_path(str(COVARIANCE))
    receipts, planes, producer = {}, {}, {}
    for label in ("first", "second"):
        bank = getattr(args, label)
        binding = args.out / f"{label}-coefficient-binding.json"
        write(binding, {"coefficient_files": books[label]["coefficient_files"]})
        receipts[label] = args.out / f"{label}-band-verification.json"
        planes[label] = args.out / f"{label}-independent-planes"
        test = funcs["verify"](SimpleNamespace(protocol=PLAN, bank=bank, recovered=args.recovered,
                                             coefficient_manifest=binding, planes_out=planes[label]))
        write(receipts[label], test)
        producer[label] = []
        for report, supplied in zip(test["bands"], books[label]["moments"], strict=True):
            name = supplied["file"]
            candidate = bank / name
            recalculated = planes[label] / name
            require(digest(candidate) == supplied["sha256"] and digest(recalculated) == report["output_sha256"],
                    f"Producer or recalculated covariance file changed: {label}/{name}")
            a, b = (np.load(p, mmap_mode="r", allow_pickle=False) for p in (candidate, recalculated))
            difference = {"relative_frobenius": funcs["rel"](a, b),
                          "maximum_positive_diagonal_relative": funcs["nonzero_relative_max"](a.diagonal(), b.diagonal())}
            producer[label].append({"band_index": supplied["band_index"], **difference,
                                    "candidate_plane_sha256": supplied["sha256"],
                                    "independent_plane_sha256": report["output_sha256"],
                                    "passed": max(difference.values()) <= float(TOL)})
        print(label, "covariance bands passing", sum(x["passed"] for x in test["bands"]), "/ 7", flush=True)
    summary = funcs["compare_rebuilt_banks"](planes["first"], planes["second"],
                                              receipts["first"], receipts["second"], PLAN)
    summary["producer_to_independent_covariance_comparison"] = producer
    summary["both_producer_planes_agree_with_independent"] = all(row["passed"] for members in producer.values()
                                                                  for row in members)
    write(args.out / "covariance-pair.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("first", "second", "replay", "registration", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--recovered", type=Path, default=Path("data/processed/tdcii/v193-065a-original-source-recovery"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    frozen = freeze(args)
    archive = read(ARCHIVE)
    _, _, _, target = archive_scope(archive)
    replay = replay_evidence(args, target)
    frozen["triangle_replay_sha256"] = {label: digest(args.replay / label / "receipt.json") for label in replay}
    frozen["triangle_replay_registration_sha256"] = digest(args.replay / "registration.json")
    if args.freeze:
        write(args.registration, frozen)
        return
    require(frozen == read(args.registration), "Frozen script, dependencies, or candidate inputs changed")
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    books = verified_manifests(args, archive, frozen)
    sources = source_and_weak(args, archive, books, replay)
    source_path = args.out / "sources-and-exact-weak.json"
    write(source_path, sources)
    print("Weak cells", [(band["band_index"], band["coordinate_count"], band["passed"])
                         for band in sources["weak_bands"]], flush=True)
    covariance = build_bands(args, archive, books)
    receipt = {
        "schema": "tdcii-v193-step065a-historical-forward-bands-v1",
        "registration_sha256": digest(args.registration),
        "global_protocol_sha256": frozen["global_protocol_sha256"],
        "source_phase_and_weak_receipt_sha256": digest(source_path),
        "covariance_receipt_sha256": digest(args.out / "covariance-pair.json"),
        "both_historical_forward_weak_bands_pass": sources["historical_weak_bands_passed"],
        "new_triangle_repeat_raw_gate_passed": sources["all_triangle_repeat_batches_passed"],
        "all_114_raw_source_repetition_pass": sources["all_114_previous_missing_batches_cross_bank_repeatability_passed"],
        "all_independent_covariance_metrics_pass": covariance["all_seven_rebuilt_band_pairs_pass"]
            and covariance["both_producer_planes_agree_with_independent"],
        "historical_complete_stream_bytes_both_00_01_matched":
            all(all(r["historical_identity"].values()) for r in sources["full_bank_fingerprints"][:2]),
        "endpoint_forward_error_budget_certified": False,
        "runtime_s": perf_counter() - started,
        **PAUSES,
    }
    write(args.out / "band-handoff.json", receipt)
    print("Evidence completed:", args.out, flush=True)


if __name__ == "__main__":
    main()
