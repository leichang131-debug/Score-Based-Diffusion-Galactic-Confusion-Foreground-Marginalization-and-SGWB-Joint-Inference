#!/usr/bin/env python3
"""Independently verify both fresh missing-only Triangle runs and source agreement."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

ARCHIVE = Path("results/research/route-b/v193-step063/source-bank.json")
FIELDS = ("columns", "source_rows", "source_ids", "cosine", "sine")
GATE = 1e-10
CHECKED_PHASE_RAYS = [[1., 0., .25], [1., 1., .0625], [0., 1., .25], [1., -1., .0625]]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def raw(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


def array_sha(a):
    return sha256(raw(a, "<i8")).hexdigest()


def files_for(path):
    with ZipFile(path, "r") as packed:
        require(packed.namelist() == [x + ".npy" for x in FIELDS],
                f"Original NPZ serialization changed for {path.name}")
    with np.load(path, allow_pickle=False) as payload:
        return tuple(payload[key] for key in FIELDS)


def file_control(path, row, roster):
    require(digest(path) == row["sha256"], f"Reported file hash wrong {path}")
    cols, ix, ids, c, s = files_for(path)
    ns, d = len(ix), len(cols)
    require(ns == row["count"] and len(set(ix)) == ns and np.array_equal(roster[ix], ids)
            and len(set(cols)) == d and np.all((0 <= cols) & (cols < 4740))
            and c.shape == s.shape == (ns, d) and c.dtype == s.dtype == np.float64
            and np.isfinite(c).all() and np.isfinite(s).all(), "Source payload packing changed")
    core = sha256()
    for x, dtype in ((ids, "<i8"), (cols, "<i8"), (c, "<f8"), (s, "<f8")):
        core.update(raw(x, dtype))
    require(core.hexdigest() == row["coefficient_payload_sha256"]
            and [array_sha(v) for v in (ids, ix, cols)] ==
            [row[k] for k in ("source_id_sha256", "source_rows_sha256", "columns_sha256")],
            f"Reported canonical payload hash wrong {path}")
    return cols, ix, ids, c, s


def relative_source_l2(a_c, a_s, b_c, b_s):
    scale = np.maximum(np.max(np.abs(b_c), axis=1), np.max(np.abs(b_s), axis=1))
    require(np.all(scale > 0), "Original active source packed norm is zero")
    scale = scale[:, None]
    delta = np.sum(((a_c - b_c) / scale)**2 + ((a_s - b_s) / scale)**2, axis=1)
    base = np.sum((b_c / scale)**2 + (b_s / scale)**2, axis=1)
    return np.sqrt(delta / base)


def audit(args):
    start = perf_counter()
    plan, reg = read(args.protocol), read(args.registration)
    first_file, second_file = (directory/"receipt.json" for directory in (args.first, args.second))
    first, second = read(first_file), read(second_file)
    require(reg["protocol_sha256"] == digest(args.protocol)
            and first["registration_sha256"] == second["registration_sha256"] == digest(args.registration)
            and first["protocol_sha256"] == second["protocol_sha256"] == digest(args.protocol)
            and (first["run"], second["run"]) == ("first", "second")
            and first["implementation_sha256"] == second["implementation_sha256"]
            == reg["implementation_sha256"]
            and first["phase_rays"] == second["phase_rays"] == CHECKED_PHASE_RAYS
            and first["phase_epoch_tcb_s"] == second["phase_epoch_tcb_s"] == 0,
            "Replay orders or epoch changed")
    metadata = ("catalogue_zero_phase_sha256", "frozen_observation_times_tcb_sha256",
                "frozen_observation_start_times_tcb_s", "source_ids_verified", "phase_verified",
                "cross_day_same_tcb_epoch")
    require(all(first[name] == second[name] for name in metadata)
            and all(first[name] is True for name in metadata[3:]),
            "Independent original phase verdicts disagree")
    safe_keys = ("original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
                 "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")
    require(all(plan[key] == reg[key] == first[key] == second[key] for key in safe_keys),
            "Protected scope changed")
    archive = read(ARCHIVE)
    roster_file = args.spatial / "path-a" / archive["source_ids_file"]["file"]
    require(digest(roster_file) == archive["source_ids_file"]["sha256"], "Source roster bytes changed")
    roster = np.load(roster_file, allow_pickle=False)
    require(roster.shape == (218547,) and array_sha(roster) == archive["source_ids_sha256"]
            and archive["source_ids_sha256"] == reg["source_ids_sha256"], "Source roster identity changed")
    rows = [r for r in reg["batches"] if r["provenance"] == "fresh_triangle_forward"]
    require(len(rows) == len(first["batches"]) == len(second["batches"]) == 104
            and all(x["missing_batches_replayed"] == x["triangle_waveform_calls_per_day"] == 104
                    and x["original_batches_preserved"] == 297 for x in (first, second)),
            "Incomplete replay denominator")
    results = []
    for enrolled, row_first, row_second in zip(rows, first["batches"], second["batches"], strict=True):
        fname = enrolled["file"]
        require((row_first["file"], row_second["file"]) == (fname, fname)
                and all(row[key] == value for row in (row_first,row_second)
                        for key, value in enrolled.items()), "Missing-only registration differs")
        first_data = file_control(args.first / fname, row_first, roster)
        second_data = file_control(args.second / fname, row_second, roster)
        require(all(np.array_equal(x, y) for x,y in zip(first_data[:3],second_data[:3],strict=True)),
                "Original source ID, selection, or coordinate ordering differs")
        require(all((row["original_archive_sha256"] == row["sha256"]) is row["matches_archive"]
                    for row in (row_first, row_second)), "Original-byte classification differs")
        _, _, ids, c, s = first_data
        d, t = second_data[-2:]
        forward = relative_source_l2(c, s, d, t)
        backward = relative_source_l2(d, t, c, s)
        relative = np.maximum(forward, backward)
        worst = int(np.argmax(relative))
        results.append({
            "file": fname, "band_index": enrolled["band_index"], "source_count": len(ids),
            "exact_source_rows_and_columns_repeat": True,
            "archive_signature_match_first": row_first["matches_archive"],
            "archive_signature_match_second": row_second["matches_archive"],
            "npz_sha_repeat": row_first["sha256"] == row_second["sha256"],
            "coefficient_payload_sha_repeat": row_first["coefficient_payload_sha256"]
            == row_second["coefficient_payload_sha256"],
            "maximum_source_phase_coefficient_relative_l2": float(relative[worst]),
            "worst_source_id": int(ids[worst]),
            "sources_over_original_relative": int(np.count_nonzero(relative > GATE)),
        })
    summary = {}
    for b in (0, 1):
        r = [item for item in results if item["band_index"] == b]
        summary[str(b)] = {
            "batches": len(r), "source_count": sum(z["source_count"] for z in r),
            "byte_identical_npz_across_replays": sum(z["npz_sha_repeat"] for z in r),
            "identical_coefficient_payload_across_replays": sum(z["coefficient_payload_sha_repeat"] for z in r),
            "more_exact_archive_matches_first": sum(z["archive_signature_match_first"] for z in r),
            "more_exact_archive_matches_second": sum(z["archive_signature_match_second"] for z in r),
            "maximum_source_phase_coefficient_relative_l2": max(
                z["maximum_source_phase_coefficient_relative_l2"] for z in r),
            "sources_over_original_relative": sum(z["sources_over_original_relative"] for z in r),
            "retained_sha_identical_batches": first["bands"][str(b)]["original_retained"]
            + first["bands"][str(b)]["original_recovered_and_retained"],
            "source_ids_sha_repeat": first["bands"][str(b)]["ordered_source_ids_sha256"]
            == second["bands"][str(b)]["ordered_source_ids_sha256"],
            "matches_historical_forward_full_stream_first":
                first["bands"][str(b)]["matches_historical_forward_factor_fingerprint"],
            "matches_historical_forward_full_stream_second":
                second["bands"][str(b)]["matches_historical_forward_factor_fingerprint"],
        }
    return {
        "schema": "tdcii-v193-step065a-forward-missing-repeat-independent-v1",
        "implementation_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(args.protocol), "registration_sha256": digest(args.registration),
        "replay_sha256": {"first": digest(first_file), "second": digest(second_file)},
        "threshold": GATE, "matrix_dimension": 4740, "phase_epoch_tcb_s": 0,
        "phase_and_window_identity_verified": True,
        "source_rows_and_phase_coefficient_repeat_passed":
            all(s["source_ids_sha_repeat"] and s["sources_over_original_relative"] == 0
                for s in summary.values()),
        "numerical_scope": "Agreement of the two replays, not an error bound against absent original bytes.",
        "retained_validation": "Retained 297 payloads verified read-only separately in each producer process.",
        "band_summary": summary, "batches": results, "wall_seconds": perf_counter()-start,
        **{key: plan[key] for key in safe_keys},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "registration", "spatial", "first", "second", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    report = audit(args)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
