#!/usr/bin/env python3
"""Replay only missing historical Triangle-forward coefficient payloads."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np

ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
ARCHIVE = ROOT / "v193-step063/source-bank.json"
ORIGINAL = ROOT / "v193-step065a-legacy-fine-gram/triangle-replay-registration.json"
HISTORICAL = SCRIPTS / "audit-tdcii-v193-step065a-historical-replay.py"
STAGE04 = SCRIPTS / "build-tdcii-v193-step0604-physical.py"
FORWARD = ROOT / "v193-step0602/population-forward/streamed-actions.json"
FLAGS = {
    "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
    "original_sha256_gate_passed": False, "formal_52_started": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


def array_sha(a, dtype):
    return sha256(raw(a, dtype)).hexdigest()


def freeze_plan(args):
    plan = read(args.protocol)
    old = read(ORIGINAL)
    archive = read(ARCHIVE)
    require(plan["schema"] == "tdcii-v193-step065a-triangle-forward-missing-only-v1"
            and all(plan[key] == value for key, value in FLAGS.items()), "Protected scope changed")
    pins = {**plan["pinned_files"], **old["inputs"]}
    require(all(digest(Path(name)) == sig for name, sig in pins.items()),
            "Changed Triangle forward dependency")
    _, historical_rev = runpy.run_path(str(HISTORICAL))["guard_scope"]()
    original = {row["file"]: (i, row) for i, row in enumerate(archive["coefficient_files"])}
    roster_path = args.spatial / "path-a" / archive["source_ids_file"]["file"]
    require(digest(roster_path) == archive["source_ids_file"]["sha256"],
            "Exact original roster unavailable")
    for side in "AB":
        path = args.spatial / f"path-{side.lower()}/source-bank.json"
        require(digest(path) == plan["source_roster"]["spatial_bank_sha256"][side]
                == old["spatial_banks"][side.lower()] and read(path)["phase_epoch_tcb_s"] == 0,
                "Original diagnostic bank changed")
    rows = []
    coverage = {}
    for band, section in plan["bands"].items():
        tally = {"original_retained": 0, "original_recovered_and_retained": 0,
                 "fresh_triangle_forward": 0}
        for provenance in tally:
            for row in section[provenance]:
                filename = row["file"]
                ordinal, archived = original[filename]
                require(row["sha256"] == archived["sha256"]
                        and int(band) == archived["band_index"] and
                        row.get("count", archived["count"]) == archived["count"],
                        f"Archive scope differs for {filename}")
                relative = None
                if provenance == "original_retained":
                    relative = "path-a/" + filename
                    require(digest(args.spatial / relative) == digest(args.spatial / "path-b" / filename)
                            == row["sha256"], f"Original retained bytes changed {filename}")
                elif provenance == "original_recovered_and_retained":
                    require(all(digest(args.witnesses / path) == row["sha256"]
                                for path in row["verified_paths"]),
                            f"Durable retained original changed {filename}")
                    relative = sorted(row["verified_paths"])[0]
                rows.append({"ordinal": ordinal, "file": filename, "band_index": int(band),
                             "count": archived["count"], "original_archive_sha256": row["sha256"],
                             "provenance": provenance, "retained_relative_path": relative})
                tally[provenance] += 1
        coverage[band] = {"all_batches": section["all_batches"], "sources": section["all_sources"],
                          "replayed_sources": section["fresh_source_count"], **tally}
    rows.sort(key=lambda r: r["ordinal"])
    require([row["ordinal"] for row in rows] == list(range(401)) and
            [coverage[b]["fresh_triangle_forward"] for b in ("0", "1")] == [24, 80],
            "Incorrect missing-only cohort")
    return {
        "schema": "tdcii-v193-step065a-forward-missing-only-freeze-v1",
        "protocol_sha256": digest(args.protocol), "implementation_sha256": digest(Path(__file__)),
        "historical_revision": historical_rev, "input_sha256": pins,
        "source_ids_sha256": archive["source_ids_sha256"], "phase_epoch_tcb_s": 0,
        "matrix_dimension": archive["matrix_dimension"],
        "thresholds": {"total_relative": 1e-10, "whitening_relative": 2e-11},
        "selection": "Filter original forward batch selection before waveform call. Read retained originals only.",
        "coverage": coverage, "batches": rows, **FLAGS,
    }


def fields(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[name] for name in ("columns", "source_rows", "source_ids", "cosine", "sine"))


def retained_path(args, row):
    root = args.spatial if row["provenance"] == "original_retained" else args.witnesses
    return root / row["retained_relative_path"]


def replay(args, enrollment):
    start = perf_counter()
    context, old, kernel, dim, bins, _, ids, *_ = runpy.run_path(str(STAGE04))["layout_setup"]()
    _, _, layout, _, driver, _, _, catalog, _, engine, _, _, _ = context
    count, windows, cadence = (layout[k] for k in
                              ("raw_samples_per_segment", "fft_samples", "cadence_s"))
    offset = (count - windows) // 2
    times = np.stack([driver.time_tcb_s[d*count+offset:d*count+offset+windows] for d in range(2)])
    require(dim == enrollment["matrix_dimension"] == 4740 and len(ids) == len(set(ids)) == 218547
            and array_sha(ids, "<i8") == enrollment["source_ids_sha256"]
            and np.all(catalog[:, 5] == 0) and np.all(np.diff(times, axis=1) == 5),
            "Frozen roster, original zero-phase mode or temporal sample changed")
    producer = old["coefficient_batches"]
    glob = producer.__globals__
    glob["DIM"] = dim
    stage1 = glob["STAGE01"]
    iterator = stage1["batches"]
    expected_bands = glob["frequency_band_indices"](catalog[:, 1], kernel["band_edges_hz"])
    expected_carriers = np.rint(catalog[:, 1] * windows * cadence).astype(int)
    band_indices = {int(b): i for i, b in enumerate(kernel["populated_band_indices"])}
    packed = np.arange(dim).reshape(2, len(bins), 6)
    selected = enrollment["batches"]
    tracked = {}
    touched = np.zeros(len(ids), dtype=bool)
    stream_ids = {b: sha256() for b in (0, 1)}
    streams = {b: sha256() for b in (0, 1)}
    evidence = []
    retained_count = [0, 0]

    def selected_batches(rows, carriers, bands, batch_size, reverse):
        require(not reverse and np.array_equal(rows, catalog) and np.array_equal(carriers, expected_carriers)
                and np.array_equal(bands, expected_bands) and batch_size == engine["batch_size"],
                "Original Triangle selection arguments changed")
        ordinal = -1
        for center, ix, subset in iterator(rows, carriers, bands, batch_size, reverse):
            active = np.flatnonzero(np.abs(bins - center) <= engine["radius_bins"])
            if not len(active):
                continue
            ordinal += 1
            if ordinal == len(selected):
                break
            row = selected[ordinal]
            band = band_indices[bands[ix[0]]]
            require(row["ordinal"] == ordinal and row["band_index"] == band and row["count"] == len(ix)
                    and np.array_equal(subset, catalog[ix]) and not touched[ix].any(),
                    "Selected original cohort changed")
            columns = packed[:, active].ravel()
            official = ids[ix]
            touched[ix] = True
            tracked[ordinal] = (ix, columns, official)
            stream_ids[band].update(raw(official, "<i8"))
            if row["retained_relative_path"] is not None:
                retained_count[band] += 1
                continue
            tracked["active"] = (ordinal, ix, columns, official)
            yield center, ix, subset

    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "coefficients").mkdir()
    glob["STAGE01"] = {**stage1, "batches": selected_batches}
    for band, ix, columns, positive, negative in producer(context, kernel, np.arange(len(bins))):
        ordinal, expected_rows, expected_cols, official = tracked["active"]
        row = selected[ordinal]
        require(band == row["band_index"] and np.array_equal(ix, expected_rows)
                and np.array_equal(columns, expected_cols) and row["retained_relative_path"] is None,
                "Waveform returned outside missing-only cohort")
        c, s = (old["pack"](v).reshape(len(ix), -1)
                for v in (positive + negative, 1j * (positive - negative)))
        out_path = args.out / row["file"]
        np.savez(out_path, columns=columns, source_rows=ix, source_ids=official, cosine=c, sine=s)
        actual = digest(out_path)
        payload = sha256()
        for x, dtype in ((official, "<i8"), (columns, "<i8"), (c, "<f8"), (s, "<f8")):
            payload.update(raw(x, dtype))
        evidence.append({
            **row, "sha256": actual, "source_id_sha256": array_sha(official, "<i8"),
            "source_rows_sha256": array_sha(ix, "<i8"), "columns_sha256": array_sha(columns, "<i8"),
            "coefficient_payload_sha256": payload.hexdigest(),
            "matches_archive": actual == row["original_archive_sha256"],
        })
        if len(evidence) % 20 == 0:
            print(f"{args.run_id} rendered {len(evidence)}/104 missing Triangle batches", flush=True)
    require(len(evidence) == 104 and len(tracked) == 402 and int(touched.sum()) == 180436
            and retained_count == [26, 271], "Incomplete original source denominator")
    batches_by_name = {row["file"]: row for row in evidence}
    for row in selected:
        band = row["band_index"]
        expected_rows, expected_cols, expected_ids = tracked[row["ordinal"]]
        if row["retained_relative_path"] is None:
            path = args.out / row["file"]
            sha = batches_by_name[row["file"]]["sha256"]
        else:
            path = retained_path(args, row)
            sha = row["original_archive_sha256"]
        require(digest(path) == sha, f"Source coefficient bytes changed during replay {path}")
        columns, ix, official, c, s = fields(path)
        require(np.array_equal(official, expected_ids) and np.array_equal(columns, expected_cols)
                and np.array_equal(ix, expected_rows) and c.shape == s.shape == (len(official), len(columns))
                and c.dtype == s.dtype == np.float64 and np.isfinite(c).all() and np.isfinite(s).all(),
                f"Historical packing mismatch {path}")
        for v, dtype in ((official, "<i8"), (columns, "<i8"), (c, "<f8"), (s, "<f8")):
            streams[band].update(raw(v, dtype))
    fwd = read(FORWARD)["unweighted_band_factor_fingerprints"]
    summaries = {}
    for b in (0, 1):
        current = streams[b].hexdigest()
        summaries[str(b)] = {
            **enrollment["coverage"][str(b)], "ordered_source_ids_sha256": stream_ids[b].hexdigest(),
            "unweighted_band_factor_fingerprint": current,
            "historical_forward_factor_fingerprint": fwd[b],
            "matches_historical_forward_factor_fingerprint": current == fwd[b],
        }
    write(args.out / "receipt.json", {
        "schema": "tdcii-v193-step065a-forward-missing-only-replay-v1", "run": args.run_id,
        "registration_sha256": digest(args.registration),
        "protocol_sha256": enrollment["protocol_sha256"],
        "implementation_sha256": enrollment["implementation_sha256"],
        "input_sha256": {"original_archive": digest(ARCHIVE), "roster": enrollment["source_ids_sha256"]},
        "phase_epoch_tcb_s": 0, "catalogue_phase_convention": "Exact phase0=0 for original two branches",
        "catalogue_zero_phase_sha256": array_sha(catalog[:, 5], "<f8"),
        "frozen_observation_times_tcb_sha256": array_sha(times, "<f8"),
        "frozen_observation_start_times_tcb_s": times[:, 0].tolist(),
        "cross_day_same_tcb_epoch": True, "source_ids_verified": True, "phase_verified": True,
        "phase_rays": [[1., 0., .25], [1., 1., .0625], [0., 1., .25], [1., -1., .0625]],
        "original_batches_preserved": 297, "missing_batches_replayed": 104,
        "triangle_waveform_calls_per_day": 104,
        "replayed_source_count": sum(row["count"] for row in evidence),
        "bands": summaries, "batches": evidence,
        "archive_matches_newly_observed": [row["file"] for row in evidence if row["matches_archive"]],
        "platform": {"python": platform.python_version(), "numpy": np.__version__,
                     "platform": platform.platform()},
        **FLAGS, "runtime_seconds": perf_counter() - start,
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial", "witnesses", "protocol", "registration"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--run-id", choices=("first", "second"))
    args = cli.parse_args()
    frozen = freeze_plan(args)
    if args.freeze:
        write(args.registration, frozen)
        return
    require(args.run_id and args.out and read(args.registration) == frozen,
            "Frozen missing-only regeneration inputs changed")
    replay(args, frozen)


if __name__ == "__main__":
    main()
