#!/usr/bin/env python3
"""Replay closed Development A controls with the C FP64 candidate updates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from tdcii_v194_c_rank_update import RankUpdateWorkspace


SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/formal-executor.json")
CANONICAL = Path("configs/research/route-b/v193-step065a/development-reference.json")
PROTOCOL_HASH = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
CANONICAL_HASH = "acd0f4569dea60161f9790792d49958bf6e572e734f11e292046d9b4673ac1e6"
PROFILE = Path("docs/research-plan/route-ab/v1.9.4-audit/evidence/batch_profile.csv")
EVIDENCE = Path("results/research/route-b/v193-step065a-development-reference/canaries")
FROZEN_WEAK = {
    "a-010": "98064046ec903ad59ed7ea918344869ecec6a37491336339ab83078efbe15b4a",
    "a-012": "5f5697f7dcbed73a59df80f9d283de52d20c494c06ff097f739529ec1726a540",
    "a-040": "96187c444647d6add4d803fd971d4118452dab8044499318be1f47f3d6380375",
}
TIGHT = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-canonical-cells-tight.py"))
FORMAL = runpy.run_path(str(SCRIPTS / "run-tdcii-v193-step065a-formal-center.py"))
METHOD = TIGHT["METHOD"]
OUT = TIGHT["outward"]
TINY = TIGHT["TINY"]
D = 4740


def check(condition, error):
    if not condition:
        raise ValueError(error)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_threads():
    import os

    threads = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    check(all(os.environ.get(key) == "1" for key in threads), "Run with all three BLAS thread limits at 1")
    return {key: 1 for key in threads}


def input_charts(opts, protocol):
    check(digest(CANONICAL) == CANONICAL_HASH, "Frozen rebuilt reference changed")
    center = opts.center
    parent, source, _, _, _ = FORMAL["statements"](
        SimpleNamespace(center=center, bank=opts.bank, plan=PLAN)
    )
    old_receipt_path = EVIDENCE / center / "coordinates.json"
    check(digest(old_receipt_path) == FROZEN_WEAK[center], "Registered weak-coordinate receipt changed")
    stage = opts.controls / "charts" / center / "A"
    inverse = opts.controls / "whitening" / center / "A" / "combined" / "inverse"
    sheet = opts.reference_sheets / center / "A"
    registered = read(EVIDENCE / center / "coordinates-tight" / "coordinates-registration.json")
    check(registered["chart_receipt_sha256"] == digest(stage / "chart/chart.json")
          and registered["factor_receipt_sha256"] == digest(stage / "factor/receipt.json")
          and registered["inverse_receipt_sha256"] == digest(inverse / "receipt.json")
          and registered["reference_sheet_receipt_sha256"] == digest(sheet / "receipt.json")
          and registered["new_protocol_sha256"] == CANONICAL_HASH
          and registered["source_manifest_sha256"] == parent["bank_manifest_sha256"]
          and registered["thresholds"] == TIGHT["THRESHOLDS"],
          "Committed tight-control registration or its source covariance changed")
    lineage = SimpleNamespace(center=center, chart=stage / "chart", factor=stage / "factor/receipt.json",
                              inverse=inverse, reference_sheet=sheet, protocol=CANONICAL, source=opts.bank,
                              parent_protocol=TIGHT["OLD_CHART"].parent / "protocol.json")
    _, chart, factor, inverse_info = TIGHT["lineage"](lineage)
    check(chart["dimension"] == protocol["c"]["dimension"] == D, "Changed coordinate dimension")

    def arrays(directory, names):
        return tuple(np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names)

    combined, scale, weights = arrays(lineage.chart, ("combined", "scale", "weights"))
    f_hi, f_lo = arrays(lineage.factor.parent / "combined", ("factor-hi", "factor-lo"))
    b_hi, b_lo = arrays(inverse, ("inverse-hi", "inverse-lo"))
    eps = factor["targets"]["combined"]["factor_refinement"][
        "reference_left_relative_to_exact_factor_error_frobenius_upper"
    ]
    rho = inverse_info["left_defect_frobenius_upper"]
    e = OUT(eps + rho + eps * rho + 16 * TINY, 12)
    scalar = float(OUT(e / np.nextafter(1. - e, -np.inf), 12))
    archive = np.load(sheet / "upper.npy", mmap_mode="r", allow_pickle=False)
    original = read(old_receipt_path)
    weak = [tuple(item) for group in ("diagonal", "strict_mixed")
            for item in original["counts"][group]["unresolved_first"]]
    check(len(weak) == len(set(weak)) == 32 and all(0 <= i <= j < D for i, j in weak),
          "Unexpected historical weak endpoint denominator")
    proof_binding = {
        "center": center,
        "source_manifest_sha256": parent["bank_manifest_sha256"],
        "published_weak_receipt_sha256": FROZEN_WEAK[center],
        "published_tight_registration_sha256": digest(EVIDENCE / center / "coordinates-tight" / "coordinates-registration.json"),
        "factor_receipt_sha256": registered["factor_receipt_sha256"],
        "inverse_receipt_sha256": registered["inverse_receipt_sha256"],
        "chart_receipt_sha256": registered["chart_receipt_sha256"],
        "reference_sheet_receipt_sha256": registered["reference_sheet_receipt_sha256"],
        "archived_sheet_upper_sha256": read(sheet / "receipt.json")["coordinate_files_sha256"]["upper.npy"],
    }
    bundle = (combined, scale, weights, f_hi, f_lo, b_hi, b_lo, scalar)
    return source, bundle, archive, weak, proof_binding


def weak_projection(coefficients, cols, operator, select, cap, weights, linear, nonlinear, scalar):
    """Original limb projection on all output coordinates needed by the local chart bound."""
    dim = len(linear)
    cut = int(min(cols))
    rows = len(coefficients)
    result = np.zeros((rows, len(select)))
    arithmetic = np.zeros_like(result)
    whitening = np.zeros_like(result)
    selected = select >= cut
    if not selected.any():
        return result, arithmetic, whitening
    # Exact inverse chart and elementwise first-order perturbation are lower
    # triangular. The nonlocal second-order term still uses a full-vector norm.
    prefixes = [a[cut:cap] for a in operator]
    component = METHOD["operator_support"](prefixes, cols)
    vals, arith = TIGHT["second_limb_project"](coefficients, component)
    scaled = OUT(np.abs(coefficients) / weights[cols] + 16 * TINY, 12)
    global_norm = OUT(dim * np.max(scaled, axis=1) + 16 * TINY, 12)
    local_cols = select[selected] - cut
    magnitude = OUT(np.abs(vals) + arith, 8)
    linear_effect = TIGHT["power_product"](
        magnitude, np.ascontiguousarray(linear[select[selected], cut:cap].T)
    )
    remainder = OUT(nonlinear * global_norm + 32 * TINY, 10)[:, None]
    upper = OUT(linear_effect + remainder + 32 * TINY, 10)
    # Use the independently proved, fully safe reduced bound for the prefix.
    result[:, selected] = vals[:, local_cols]
    arithmetic[:, selected] = arith[:, local_cols]
    whitening[:, selected] = upper
    return result, arithmetic, whitening


def coordinate_values(gram, independent, archived, i, j):
    midpoint, (alo, ahi), (tlo, thi), white = gram.products(i, j)
    arithmetic = OUT(np.maximum(np.abs(alo-midpoint), np.abs(ahi-midpoint)) + 16*TINY, 10)
    total = OUT(np.maximum(np.abs(tlo-midpoint), np.abs(thi-midpoint)) + 16*TINY, 10)
    witness = np.maximum(np.abs(tlo-independent), np.abs(thi-independent))
    if archived is not None:
        witness = np.maximum(witness, np.maximum(np.abs(tlo-archived), np.abs(thi-archived)))
    witness = OUT(witness + 16*TINY, 10)
    v = [OUT(np.divide(x, tlo, where=tlo>0, out=np.full_like(tlo,np.inf)), 10)
         for x in (arithmetic, white, total, witness)]
    check(np.isfinite(midpoint).all() and np.isfinite(thi).all() and np.isfinite(independent).all()
          and np.all(independent >= 0), "Nonfinite or negative harmonic coordinate")
    return midpoint, tlo, thi, v


def bind_harmonic(dimension):
    return FORMAL["IndependentCells"](TIGHT["SHEET"], dimension)


def weak_replay(opts, spec, source, charts, archive, weak, work):
    start = perf_counter()
    combined, scale, weights, f_hi, f_lo, b_hi, b_lo, scalar = charts
    cov_lib, _ = TIGHT["CORE"]["PART"]["native_engine"](SCRIPTS / "tdcii_cov_eft.c", work / "cov.dylib")
    linear, nonlinear, white = TIGHT["supported_map"](
        combined, scale, f_hi, f_lo, b_hi, b_lo, cov_lib, scalar
    )
    lib, _ = METHOD["build_native"](work)
    operator = METHOD["projection_operator"](lib, b_hi, b_lo, scale)
    # For z = B (a / S), ||z||_2 <= ||B||_F sqrt(d) max_i |a_i/S_i|.
    # Precompute a conservative Frobenius bound (upward sums and sqrt).
    b_abs = OUT(np.abs(b_hi) + np.abs(b_lo) + 16*TINY, 10)
    largest = float(b_abs.max())
    # Frobenius <= d max |B_ij|. Combining with sqrt(d) <= d is
    # conservative and keeps the all-input remainder bound simple.
    scale_upper = OUT(largest*D + 32*TINY, 10)
    del b_abs
    nonlinear = float(OUT(nonlinear*scale_upper + 16*TINY, 12))
    select = np.unique(np.asarray(weak))
    cap = int(select[-1]) + 1
    locator = {k: v for v, k in enumerate(map(int, select))}
    i = np.asarray([locator[a] for a, _ in weak])
    j = np.asarray([locator[b] for _, b in weak])
    d = len(select)
    grammars = {
        backend: RankUpdateWorkspace(d, backend, spec["tile_width"]).attach(TIGHT["QuarticIntervals"](d))
        for backend in spec["backends"]
    }
    harmonic = bind_harmonic(d)
    active = 0
    source_rows = FORMAL["source_rows"]
    for count, (item, cols, c, s) in enumerate(source_rows(opts, source), 1):
        w = float(weights[item["band_index"]])
        left = weak_projection(c, cols, operator, select, cap, scale, linear, nonlinear, scalar)
        right = weak_projection(s, cols, operator, select, cap, scale, linear, nonlinear, scalar)
        u, uc, uw = left
        v, vc, vw = right
        cut = int(min(cols))
        if cut < cap:
            active += item["count"]
            compact = [p[select] for p in operator]
            oracle_support = METHOD["operator_support"](compact, cols)
            hc, _ = METHOD["blocked_project"](c, oracle_support)
            hs, _ = METHOD["blocked_project"](s, oracle_support)
        else:
            hc, hs = np.zeros_like(u), np.zeros_like(v)
        harmonic.add(hc, hs, 0, w)
        for gram in grammars.values():
            gram.add(TIGHT["rays"](u, v, uc, vc, uw, vw, w), 0)
        if count % 180 == 0:
            print(opts.center, "all-source weak controls", count, flush=True)
    check(harmonic.mat.rows == 3*source["source_count"] and harmonic.mat.groups == spec["source_batches"]
          and all(g.rows == 4*source["source_count"] and g.groups == spec["source_batches"] for g in grammars.values()),
          "Incomplete verified batch or phase denominator")
    ai = np.asarray([a for a, _ in weak])
    aj = np.asarray([b for _, b in weak])
    actual = archive[ai, aj]
    limits = (4e-11, 2e-11, 1e-10, 1e-10)
    records = {}
    for backend, grammar in grammars.items():
        mid, lo, hi, relative = coordinate_values(grammar, harmonic.mat.upper[i,j], actual, i,j)
        mask = np.logical_and.reduce([err <= limit for err, limit in zip(relative, limits, strict=True)])
        records[backend] = {
            "passed": bool(mask.all()),
            "endpoint_count": len(i),
            "diagonal_count": int(np.count_nonzero(i == j)),
            "mixed_count": int(np.count_nonzero(i != j)),
            "independent_harmonic_point_and_archived_point_checked": True,
            "maximum_arithmetic_relative": float(relative[0].max()),
            "maximum_whitening_relative": float(relative[1].max()),
            "maximum_total_relative": float(relative[2].max()),
            "maximum_independent_and_archive_relative": float(relative[3].max()),
            "points": [
                {"coordinate": [int(a), int(b)], "midpoint": float(m), "lower": float(l),
                 "upper": float(h), "archived_point": float(ref), "harmonic_point": float(hp),
                 "passed": bool(ok)}
                for (a,b),m,l,h,ref,hp,ok in zip(weak,mid,lo,hi,actual,harmonic.mat.upper[i,j],mask,strict=True)
            ],
        }
    detail = {
        "source_count": source["source_count"], "source_batches": spec["source_batches"],
        "sources_touching_selected_prefix": active, "coordinate_count": len(i),
        "weak_control_rule": "All 32 unresolved-first endpoints of the original committed loose certificate",
        "white_proof": white,
        "candidate_source_relative_against_frozen_rebuilt_bank": 0.,
        "historical_source_error_certified": False,
        "backends": records, "elapsed_seconds": perf_counter()-start,
    }
    return detail, (linear, white["nonlinear_action_bound"], operator)


def read_named_source(bank, source, filename):
    items = [item for item in source["coefficient_files"] if Path(item["file"]).name == filename]
    check(len(items) == 1, "Frozen real batch missing or duplicated")
    item = items[0]
    name = bank / item["file"]
    check(digest(name) == item["sha256"], "Changed selected batch")
    ids = source["source_ids_file"]
    check(digest(bank/ids["file"]) == ids["sha256"], "Changed selected-batch roster")
    roster = np.load(bank/ids["file"], allow_pickle=False)
    with np.load(name, allow_pickle=False) as data:
        rows, subset, cols, c, s = [data[k] for k in ("source_rows","source_ids","columns","cosine","sine")]
    check(len(rows)==item["count"]==len(np.unique(rows)) and np.all((rows>=0) & (rows<len(roster)))
          and np.array_equal(subset, roster[rows]) and len(cols)==len(np.unique(cols))
          and np.all((cols>=0) & (cols<D)) and c.shape==s.shape==(len(rows),len(cols))
          and c.dtype==s.dtype==np.float64 and np.isfinite(c).all() and np.isfinite(s).all(),
          "Frozen selected batch source rows or geometry changed")
    return item, cols, c, s


def selected_batch_replay(opts, spec, source, charts, ctx):
    _, _, weights, _, _, _, _, scalar = charts
    linear, nonlinear, operator = ctx
    requested = {tuple(row) for row in spec["timing_shapes"]}
    with PROFILE.open() as stream:
        profile = list(csv.DictReader(stream))
    geometry = {}
    for row in profile:
        shape = int(row["n"]), int(row["k"])
        if shape in requested:
            geometry.setdefault(shape, row["batch"])
    check(set(geometry) == requested and len(profile) == spec["source_batches"], "Missing frozen shapes")
    results = []
    for shape, filename in geometry.items():
        item, cols, c, s = read_named_source(opts.bank, source, filename)
        cut = int(min(cols))
        n, depth = shape
        check((D-cut, 4*len(c)) == (n,depth), "Selected real batch geometry changed")
        support = METHOD["operator_support"]([a[cut:] for a in operator], cols)
        u, uc = TIGHT["second_limb_project"](c, support)
        v, vc = TIGHT["second_limb_project"](s, support)
        white_u = TIGHT["chart_projection_error"](u, uc, linear[cut:,cut:], nonlinear, scalar)
        white_v = TIGHT["chart_projection_error"](v, vc, linear[cut:,cut:], nonlinear, scalar)
        hc, _ = METHOD["blocked_project"](c, support)
        hs, _ = METHOD["blocked_project"](s, support)
        w = float(weights[item["band_index"]])
        oracle = bind_harmonic(n)
        oracle.add(hc, hs, 0, w)
        records = {}
        for backend in spec["backends"]:
            gram = RankUpdateWorkspace(n, backend, spec["tile_width"]).attach(TIGHT["QuarticIntervals"](n))
            t, wall = process_time(), perf_counter()
            gram.add(TIGHT["rays"](u,v,uc,vc,white_u,white_v,w), 0)
            timing = {"cpu_seconds": process_time()-t, "wall_seconds": perf_counter()-wall}
            metrics = {k: 0 for k in ("cells", "with_positive_lower_bound", "without_positive_lower_bound",
                                      "positive_cells_passing_budgets", "unbounded_positive_lower_cells")}
            peaks = np.zeros(4)
            for first in range(0,n,64):
                a = np.arange(first,min(first+64,n))
                i, j = np.where(a[:,None]<=np.arange(n))
                i = a[i]
                _, lower, upper, relative = coordinate_values(gram, oracle.mat.upper[i,j], None, i,j)
                positive = lower>0.
                good = np.logical_and.reduce([rel<=cutoff for rel,cutoff in
                                             zip(relative,(4e-11,2e-11,1e-10,1e-10),strict=True)])
                metrics["cells"] += len(i)
                metrics["with_positive_lower_bound"] += int(np.count_nonzero(positive))
                metrics["without_positive_lower_bound"] += int(np.count_nonzero(~positive))
                metrics["positive_cells_passing_budgets"] += int(np.count_nonzero(good & positive))
                metrics["unbounded_positive_lower_cells"] += int(np.count_nonzero(~positive & (upper > 0)))
                peaks = np.maximum(peaks, [np.max(v[positive], initial=0.) for v in relative])
            check(metrics["cells"]==n*(n+1)//2 and gram.rows==depth
                  and gram.groups==1 and oracle.mat.rows==3*len(c)
                  and oracle.mat.groups==1, "Incomplete selected batch envelope/harmonic comparison")
            records[backend] = {
                **metrics, "native_dimensions": [n,depth], "four_envelope_accumulators": 4,
                "max_arithmetic_relative_on_positive_cells": float(peaks[0]),
                "max_whitening_relative_on_positive_cells": float(peaks[1]),
                "max_total_relative_on_positive_cells": float(peaks[2]),
                "max_harmonic_relative_on_positive_cells": float(peaks[3]),
                "single_batch_timing": timing,
            }
            del gram
        results.append({"batch": filename, "batch_sha256": item["sha256"],
                        "scope": "one real batch, all represented upper cells without cross-batch aggregation",
                        "backends": records})
        print(opts.center, filename, "real-source batch controls complete", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","bank","controls","reference-sheets","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--center", choices=tuple(FROZEN_WEAK), required=True)
    parser.add_argument("--real-batches", action="store_true", help="Include one genuine batch per frozen timing shape")
    opts = parser.parse_args()
    threads = check_threads()
    check(digest(opts.protocol)==PROTOCOL_HASH and not opts.out.exists(),
          "Changed protocol or preexisting output")
    protocol = read(opts.protocol)
    for filename, expected in protocol["input_sha256"].items():
        check(digest(Path(filename))==expected, f"Frozen input changed: {filename}")
    spec = protocol["c"]
    check(opts.center in spec["geometry_controls"], "Center lacks frozen authorization")
    source, charts, archive, weak, binding = input_charts(opts, protocol)
    with TemporaryDirectory(prefix="tdcii-physical-rank-") as d:
        records, ctx = weak_replay(opts, spec, source, charts, archive, weak, Path(d))
        real_batches = selected_batch_replay(opts, spec, source, charts, ctx) if opts.real_batches else []
    result = {
        "schema": "tdcii-v194-physical-rank-update-controls-v1",
        "protocol_sha256": PROTOCOL_HASH,
        "implementation_sha256": digest(Path(__file__)),
        "kernel_sha256": digest(Path(sys.modules["tdcii_v194_c_rank_update"].__file__)),
        "lineage": binding, "held": protocol["held"],
        "threads": threads,
        "scope": "Committed Development A control, existing coefficients only, no new observations",
        "weak_all_source": records, "selected_real_batches": real_batches,
        "archived_production_changed": False,
        "whole_center_full_coordinate_replay": False,
        "original_production_thresholds": TIGHT["THRESHOLDS"],
        "peak_process_RSS_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with opts.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
