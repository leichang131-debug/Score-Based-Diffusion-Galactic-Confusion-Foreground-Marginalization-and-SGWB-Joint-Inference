#!/usr/bin/env python3
"""Independently reconcile the C kernel receipt and weighted workload projection."""

import argparse
from decimal import Decimal
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import median


FREEZE = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
SCRIPTS = Path("scripts/research/route-b")
PROFILE = "docs/research-plan/route-ab/v1.9.4-audit/evidence/batch_profile.csv"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)


def linear_p95(samples):
    values = sorted(samples)
    x = .95 * (len(values)-1)
    low = math.floor(x)
    return values[low] + (x-low) * (values[math.ceil(x)]-values[low])


def independent(protocol_path, receipt_path, scripts):
    require(sha(protocol_path) == FREEZE, "Unknown freeze")
    p = json.loads(protocol_path.read_bytes())
    r = json.loads(receipt_path.read_bytes())
    require(r["protocol_sha256"] == FREEZE and r["held"] == p["held"]
            and r["all_source_physical_certified"] is False and r["deployment_authorized"] is False,
            "Changed authority")
    c = p["c"]
    for path, checksum in p["input_sha256"].items():
        require(sha(Path(path)) == checksum, f"Changed frozen input {path}")
    for file, checksum in r["implementation_sha256"].items():
        local = scripts / file
        path = local if local.is_file() else SCRIPTS / file
        require(sha(path) == checksum, f"Changed benchmark implementation {file}")

    # Parse the archived table in a separate way from the benchmark.
    lines = Path(PROFILE).read_bytes().decode("ascii").splitlines()
    require(lines[0] == "order,batch,n,k,n2k", "Unexpected profile CSV schema")
    entries = []
    for ordinal, line in enumerate(lines[1:], 1):
        ix, fname, n, k, work = line.split(",")
        width, depth, weight = int(n), int(k), int(work)
        require(ordinal == int(ix) and fname == f"batch-{c['source_batches']-ordinal:04d}.npz"
                and 0 < width <= c["dimension"] and 0 < depth <= 2048
                and width * width * depth == weight, "Unbound batch/profile arithmetic")
        entries.append((width, depth, weight))
    totals = r["profile"]
    work = sum(t[2] for t in entries)
    require(len(entries) == totals["batch_denominator"] == c["source_batches"]
            and work == totals["total_n2k"]
            and close(sum(t[2] for t in entries if t[1] == 2048)/work, totals["share_k_2048"])
            and close(sum(t[2] for t in entries[:360])/work, totals["share_first_360"])
            and close(sum(t[2] for t in entries[-90:])/work, totals["share_last_90"]),
            "Archived workload decomposition does not reproduce")
    require([[shape["width"], shape["depth"]] for shape in r["timings"]] == c["timing_shapes"],
            "Timing shapes differ")
    medians, comparisons = {}, 0
    for shape in r["timings"]:
        n, k = shape["width"], shape["depth"]
        require(shape["synthetic_values"] and list(shape["backends"]) == c["backends"],
                "Timing group or scope differs")
        for backend, record in shape["backends"].items():
            require(record["upper_cells_compared"] == n*(n+1)//2
                    and record["max_relative_difference"] <= record["two_implementation_gamma_screen"],
                    "Invalid candidate-vs-production panel")
            outcome = record["timing"]
            samples = outcome["trials"]
            require(len(samples) >= c["minimum_timed_trials"], "Insufficient timed rotations")
            for kind in ("cpu_seconds", "wall_seconds"):
                values = [v[kind] for v in samples]
                require(all(math.isfinite(x) and x > 0 for x in values)
                        and close(outcome[kind]["minimum"], min(values))
                        and close(outcome[kind]["maximum"], max(values))
                        and close(outcome[kind]["median"], median(values))
                        and close(outcome[kind]["p95"], linear_p95(values)),
                        "Timing statistics differ from recorded trial rows")
                medians[(n, k, backend, kind)] = median(values)
            comparisons += record["upper_cells_compared"]
    cells, fallback_paths = 0, 0
    for name in c["backends"]:
        # Multiplicative absolute relative shape distance, identical to
        # exponentiating the documented L1 distance on logarithmic scales.
        modeled = {field: [] for field in ("cpu_seconds", "wall_seconds")}
        for n, k, weight in entries:
            width, depth = min(c["timing_shapes"], key=lambda s:
                               max(n/s[0], s[0]/n) * max(k/s[1], s[1]/k))
            for field in modeled:
                modeled[field].append(medians[(width, depth, name, field)]*weight/(width*width*depth))
        require(all(close(math.fsum(values), totals["rank_update_estimates"][name][field]["single_matrix_scaled_seconds"])
                    for field, values in modeled.items()), "Weighted throughput projection differs")
        micro = r["microincrement"]["paths"][name]
        require(micro["exact_upper_cells"] == c["microincrement_count"]
                and micro["envelope_accumulators"] == 4
                and micro["structural_prefix_and_lower_triangle_unchanged"], "Microincrement replay failed")
        checks = r["high_precision_small_weak"]["results"][name]
        bounds = checks["max_relative_envelopes"]
        require(all(Decimal(str(bounds[k])) <= Decimal(value) for k, value in p["thresholds"].items()),
                "Original threshold exceeded")
        cells += checks["diagonal"] + checks["strict_mixed"]
        if name in ("portable_dsyrk", "tiled_dsyrk_dgemm"):
            restart = r["restart"][name]
            require(restart["exact"] and restart["fresh_process"] and restart["interrupted_process_returncode"] < 0
                    and restart["checkpoint_committed_batches"] == 2 and restart["resumed"]["fields"]["groups"] == 6
                    and all(restart["negative"].values()), "Candidate restore status inconsistent")
            fallback_paths += len(restart["negative"])

    return {"protocol_sha256": FREEZE, "primary_receipt_sha256": sha(receipt_path),
            "implementation_sha256": sha(Path(__file__)), "scope": "independent_receipt_arithmetic",
            "source_batch_profile_rows": len(entries), "throughput_projections_verified": len(c["backends"])*2,
            "shape_backend_counts_verified": len(c["backends"])*len(c["timing_shapes"]),
            "shape_upper_cells_reconciled_across_backends": comparisons,
            "rational_small_coordinate_envelopes_reconciled": cells,
            "checkpoint_refusals_reconciled": fallback_paths,
            "deployable": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--implementation-dir", type=Path, default=SCRIPTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = independent(args.protocol, args.receipt, args.implementation_dir)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
