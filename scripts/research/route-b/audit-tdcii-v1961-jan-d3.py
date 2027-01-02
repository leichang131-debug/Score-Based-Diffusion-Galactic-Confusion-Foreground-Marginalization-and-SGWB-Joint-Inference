#!/usr/bin/env python3
"""Certify axis labels and check role intake using only opened development A."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import tarfile
import time

import numpy as np

RESULTS = Path("results/research/route-b")
R7 = RESULTS / "v1961-d2-round7/d3"
CAPACITY = RESULTS / "v196-first-parallel/capacity"
FINAL = RESULTS / "v195-step065a-a800-handoff/final"
SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
AUDIT = runpy.run_path(str(SCRIPTS / "audit-tdcii-v1961-d2-round7-d3.py"))
read, digest, require = (AUDIT[key] for key in ("read", "digest", "require"))
MODELS = ("B-2612930742", "B-2612930743")
ARRAY_NAMES = ("gram", "gram_radius", "trace", "trace_radius", "label", "arithmetic_radius",
               "whitening_radius", "independent_label", "independent_arithmetic_radius",
               "independent_whitening_radius", "passed")
ORIGIN_LOCAL_FILES = (
    "chart/chart.json", "chart/axes.npy", "chart/masses.npy", "chart/scale.npy", "chart/weights.npy",
    "factor/receipt.json", "factor/combined/factor-hi.npy", "factor/combined/factor-lo.npy",
    "inverse/receipt.json", "inverse/inverse-hi.npy", "inverse/inverse-lo.npy",
)


def protocol_read(path):
    if not __debug__:
        raise RuntimeError("Numerical checks require assertions")
    plan = read(path)
    require(plan["schema"] == "tdcii-v1961-jan04-07-d3-preflight-v1", "Wrong protocol")
    for name, pin in plan["inputs_sha256"].items():
        require(digest(Path(name)) == pin, f"Frozen input changed: {name}")
    scope = plan["scope"]
    require(scope["development_a_only"] and not scope["new_random_draws"]
            and not scope["may_fit"] and not scope["may_open_retained_streams"], "Scope is not a preflight")
    p = read(CAPACITY / "protocol.json")
    limits = plan["numerical"]
    require((p["arithmetic_relative"], p["whitening_relative"], p["source_relative"], p["total_relative"])
            == (limits["arithmetic"], limits["whitening"], limits["source"], limits["total"]),
            "Changed error allocations")
    return plan


def snapshot_json(tree, center, suffix, pin):
    matches = [part for part in tree.getmembers() if part.isfile() and part.name.endswith(f"/{center}/{suffix}")]
    require(len(matches) == 1, f"{center} lacks unique {suffix} in signed snapshot")
    raw = tree.extractfile(matches[0]).read()
    require(sha256(raw).hexdigest() == pin, f"{center} has changed snapshot bytes in {suffix}")
    return json.loads(raw)


def run_center(center, runtime, local_production, output):
    sys.path.insert(0, str(CAPACITY))
    import reachability as reference

    began, cpu = time.monotonic(), time.process_time()
    p = read(CAPACITY / "protocol.json")
    origin = read(FINAL / "origin-rehash.json")["centers"][center]
    chart_root = local_production / f"worker-{int(center[-1]) % 2}" / center / "chart"
    pinned = origin["chart"]["files_sha256"]
    for name in ORIGIN_LOCAL_FILES:
        require(digest(chart_root / name) == pinned[name], f"{center} changed chart bytes in {name}")
    with tarfile.open(FINAL / "evidence.tar.gz", "r:gz") as tree:
        coords = snapshot_json(tree, center, "coordinates/coordinates.json",
                               origin["coordinates"]["files_sha256"]["coordinates.json"])
        models = snapshot_json(tree, center, "contraction/models.json",
                               origin["contraction"]["files_sha256"]["models.json"])
    trace = coords["all_source_double_trace"]
    require(trace["passed"] and coords["cells_passed"] and models["passed"] and models["replay"]["batches"] == 720,
            f"{center} lacks certified contraction or trace")
    full = [{"model": name, "family": "full", "whitening_relative_upper":
             models["rows"][name]["full"]["white_relative_upper"], **models["rows"][name]["full"]}
            for name in MODELS]
    archive = {"chart_receipt_sha256": pinned["chart/chart.json"],
               "factor_receipt_sha256": pinned["factor/receipt.json"],
               "coordinates_tight_fallback": {"all_source_double_trace": trace}, "models": full}
    bank = runtime / "primary"
    manifest = reference.verified(bank / "source-bank.json", p["bank_manifest_sha256"])
    with redirect_stdout(sys.stderr):
        values = reference.labels(p, bank, chart_root, chart_root / "inverse",
                                  center, archive, manifest, split=True, shared_action=True)
    path = output / f"{center}-labels.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **dict(zip(ARRAY_NAMES, values[:-1], strict=True)))
    return center, {"projection": values[-1], "array_sha256": digest(path),
                    "wall_seconds": time.monotonic() - began, "cpu_seconds": time.process_time() - cpu}


def axis_audit(center, source, limits):
    with np.load(source, allow_pickle=False) as pack:
        require(tuple(pack.files) == ARRAY_NAMES, f"{center} axis artifact layout changed")
        arr = {name: pack[name] for name in ARRAY_NAMES}
    for key, value in arr.items():
        shape = (256, 256) if key in ("gram", "gram_radius") else (256,)
        require(value.shape == shape and np.isfinite(value).all() and np.all(value >= 0),
                f"{center} invalid axis component {key}")
    require(arr["passed"].dtype == np.bool_, f"{center} invalid axis acceptance dtype")
    rows = []
    for i in range(256):
        row = {"center": center, "group": i // 128, "axis": i % 128, "ordinal": i}
        terms = [tuple(Fraction(float(arr[prefix + key][i])) for key in
                       ("label", "arithmetic_radius", "whitening_radius")) for prefix in ("", "independent_")]
        (label, arithmetic, _), (second, second_arithmetic, _) = terms
        row["labels_overlap_before_white"] = abs(label - second) <= arithmetic + second_arithmetic
        qualified = row["labels_overlap_before_white"]
        for method, (value, ar, wh) in zip(("phase", "four_ray"), terms, strict=True):
            lower = value - ar - wh
            row[method+"_estimate"] = float(value)
            bounds = {"arithmetic": ar, "whitening": wh, "total": ar + wh}
            passes = lower > 0 and all(error / lower <= Fraction(str(limits[key]))
                                         for key, error in bounds.items())
            row.update({f"{method}_{key}_relative": float(error / lower) if lower > 0 else None
                        for key, error in bounds.items()})
            if method == "phase":
                require(arr["passed"][i] == passes, "Inherited and rational phase flags disagree")
            qualified &= passes
        row["qualified"] = qualified
        rows.append(row)
    return rows


def isolation_material(plan):
    p = read(CONFIG / "v1961-d2-round7/d3/protocol.json")
    manifest = AUDIT["inventory"](p, read(CONFIG / "v193-step065a/protocol.json"))
    require(manifest == read(R7 / "role-inventory.json"), "Recomputed opened identities changed")
    accepted = AUDIT["check_manifest"](manifest, allow_pending=True, allow_synthetic=False)
    fixtures = AUDIT["known_answers"]()
    require(accepted["counts"]["center"] == 52 and accepted["counts"]["pair"] == 832
            and accepted["counts"]["random_key"] == 2496 and fixtures["count_rejected"] == 14,
            "Wrong isolation denominator")
    material = {
        "status": "preflight_only",
        "certified_isolation": False,
        "formal_intake": [{"role": role, "stream_status": "future_distinct_cohort_unissued",
                           "assigned_center_count": 0} for role in AUDIT["ROLE_NAMES"]],
        "formal_fields_required": plan["role_intake"]["required_fingerprints"],
        "shared_static": manifest["shared_static"],
        "cross_role_stochastic_exceptions": [],
        "opened_A_role": "archive_diagnostic_only",
        "opened_A_fingerprints": accepted["counts"],
        "opened_A_strata": dict(Counter(x["layer"] for x in manifest["centers"])),
        "held_out_scope": plan["scope"]["sealed_physical_streams"],
        "known_answer": fixtures,
        "opened_archive_inventory_sha256": digest(R7 / "role-inventory.json"),
        "role_authorization": "Verify parameter and actual random realization fingerprints before assigning a future physical role. Development A remains in the denylist.",
    }
    return manifest, material


def aggregate(plan, manifest, records, source):
    origin = read(FINAL / "origin-rehash.json")["centers"]
    bank_sha = read(CAPACITY / "protocol.json")["bank_manifest_sha256"]
    handoff = read(FINAL / "numerical-handoff.json")
    original_failures = set(plan["scope"]["preserved_original_failures"])
    require(handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"]
            and not handoff["held"]["original_sha256_gate_passed"], "Missing .3/.4 handoff")
    sha_rows = {row["center"]: row for row in handoff["original_byte_audit"]["rows"]}
    require({center for center, row in sha_rows.items() if not row["passed"]} == original_failures,
            "Original verdict flags disagree")
    indexed = {row["id"]: row for row in manifest["centers"]}
    require(set(origin) == set(indexed) == set(sha_rows), "Opened archive lineage incomplete")
    rows, rollup = [], {}
    with tarfile.open(FINAL / "evidence.tar.gz", "r:gz") as tree:
        for center, record in records.items():
            path = source / f"{center}-labels.npz"
            require(digest(path) == record["array_sha256"], f"{center} label packet hash mismatch")
            pins = origin[center]["chart"]["files_sha256"]
            report = record["projection"]
            require(all(report[key + "_sha256"] == pins[name] for key, name in
                        (("chart", "chart/chart.json"), ("factor", "factor/receipt.json"),
                         ("inverse", "inverse/receipt.json"), ("axes", "chart/axes.npy")))
                    and report["orthogonality_error_upper"] <= plan["numerical"]["total"]
                    and report["independent_projection_count"] == 4096
                    and all(x["overlap"] for x in report["known_cross_checks"]),
                    f"{center} chart identity or independent cross-check failed")
            chart = snapshot_json(tree, center, "chart/chart/chart.json", pins["chart/chart.json"])
            require(AUDIT["array_sha"](chart["theta"]) == indexed[center]["theta"]
                    and chart["bank_manifest_sha256"] == bank_sha, "Axis chart is not in the registered cell")
            full = axis_audit(center, path, plan["numerical"])
            rows.extend(full)
            n_pass = sum(x["qualified"] for x in full)
            maxima = {key: max(row[key] for row in full if row[key] is not None)
                      for key in full[0] if key.endswith("_relative") and any(row[key] is not None for row in full)}
            rollup[center] = {"axis_counts": {"passed": n_pass, "total": 256},
                              "archive_original_passed": sha_rows[center]["passed"],
                              "chart_theta_sha256": indexed[center]["theta"], "maxima": maxima}

    previous = set(plan["scope"]["previous_controls"])
    require(previous == {row["center"] for row in read(R7 / "axis-receipts.json")}, "Prior denominator drift")
    qualified = {center for center, row in rollup.items() if row["axis_counts"]["passed"] == 256}
    coverage = {center: ("prior_control" if center in previous else "new_development_preflight_passed"
                         if center in qualified else "new_development_preflight_failed" if center in rollup
                         else "axis_payload_not_replayed_in_this_scope")
                for center in indexed}
    return rows, {
        "status": "development_preflight_only",
        "centers": rollup,
        "opened_A_preflight_coverage": len(previous | qualified),
        "new_physical_draws": 0,
        "opened_A_all_52_coverage": coverage,
        "eligible_formal_cohort_axis_gate": False,
        "formal_fit_selection_retest_isolation_gate": False,
        "D3_admitted": False,
        "root_streams_consumed": [],
        "formal_target_or_training_started": False,
        "original_failed_center_ids_preserved": sorted(original_failures),
        "historical_source_bank_matched": False,
    }


def write_json(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        out.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--runtime", type=Path)
    cli.add_argument("--local-production", type=Path)
    cli.add_argument("--verify", type=Path)
    args = cli.parse_args()
    plan = protocol_read(args.protocol)
    args.out.mkdir(parents=True, exist_ok=True)
    centers = plan["scope"]["additional_local_charts"]
    if args.verify:
        record = read(args.verify / "run-receipt.json")
        require(record["protocol_sha256"] == digest(args.protocol), "Archive protocol changed")
        details, raw_source = record["centers"], args.verify / "axis"
    else:
        require(args.runtime and args.local_production, "Local Development A roots required")
        raw_source = args.out / "axis"
        raw_source.mkdir()
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_center, center, args.runtime, args.local_production, raw_source)
                       for center in centers]
            details = dict(future.result() for future in futures)
        write_json(args.out / "run-receipt.json", {"protocol_sha256": digest(args.protocol), "centers": details})
    require(set(details) == set(centers), "Wrong additional local chart list")
    manifest, isolation = isolation_material(plan)
    rows, numeric = aggregate(plan, manifest, details, raw_source)
    with (args.out / "axis-bounds.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.out / "numerical-review.json", numeric)
    write_json(args.out / "isolation-preflight.json", isolation)
    print(f"D3 DEVELOPMENT PREFLIGHT: {numeric['opened_A_preflight_coverage']}/52 axis receipts; formal split unissued")


if __name__ == "__main__":
    main()
