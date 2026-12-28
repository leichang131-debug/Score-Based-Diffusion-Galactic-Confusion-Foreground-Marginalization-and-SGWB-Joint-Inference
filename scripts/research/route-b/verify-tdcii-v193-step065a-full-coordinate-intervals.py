#!/usr/bin/env python3
"""Verify two fine-coordinate sheets including bounds for their exact whitening charts."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

SCRIPT = Path(__file__).with_name("replay-tdcii-v193-step065a-coordinate-sheet.py")
SHEET = runpy.run_path(str(SCRIPT))
outward, digest, read, require, write = (SHEET[k] for k in ("outward", "digest", "read", "require", "write"))
TINY, UNIT = SHEET["TINY"], SHEET["UNIT"]


def load(args, bank, protocol):
    unit = args.sheets / args.center / bank
    chart = args.whitening / "charts" / args.center / bank
    target = args.whitening / args.center / bank / "combined"
    receipt_path = unit / "receipt.json"
    receipt = read(receipt_path)
    measured_path = target / "actual.json"
    measured = read(measured_path)
    factor = chart / "factor/receipt.json"
    inverse = target / "inverse/receipt.json"
    dominance = chart / "dominance.json"
    source = protocol["source_pins"][bank]["bank_manifest_sha256"]
    require(receipt["coordinate_sheet_runner_sha256"] == digest(SCRIPT)
            and receipt["registration_sha256"] == digest(unit / "registration.json")
            and receipt["known_answer"]["passed"]
            and (receipt["center"], receipt["bank"], receipt["target"]) == (args.center, bank, "combined")
            and receipt["phase_rays"] == 4 and receipt["source_count"] == 218547
            and receipt["coefficient_batches"] == 720
            and all(receipt[k] == protocol[k] and measured[k] == protocol[k] for k in SHEET["FLAGS"])
            and all(receipt["inputs_sha256"][name] == measured["inputs_sha256"][name] == sha
                    for name, sha in (("protocol", digest(args.whitening / "protocol.json")),
                                      ("source", source), ("chart", digest(chart / "chart/chart.json")),
                                      ("factor", digest(factor)), ("inverse", digest(inverse)),
                                      ("dominance", digest(dominance)))
                ), "Coordinate sheet, physical endpoint or factor lineage changed")
    require(all(receipt["inputs_sha256"][name] == measured["inputs_sha256"][name]
                for name in ("implementation", "geometry_implementation", "native_contraction", "native_coordinate"))
            and measured["registration_sha256"] == digest(target / "actual-registration.json")
            and receipt["arrays_sha256"] == measured["arrays_sha256"], "Unbound physical endpoint comparator")
    require(receipt["factor_error_frobenius_upper"] == read(factor)["targets"]["combined"]["factor_refinement"][
                "reference_left_relative_to_exact_factor_error_frobenius_upper"]
            and receipt["solve_error_frobenius_upper"] == read(inverse)["left_defect_frobenius_upper"]
            and receipt["source_covariance_ratio_upper"] == read(dominance)["certified_foreground_upper_ratio_fine"],
            "Chart error inputs changed")
    arrays = []
    for name in ("upper.npy", "norm.npy", "error.npy"):
        path = unit / name
        require(digest(path) == receipt["coordinate_files_sha256"][name], "Materialized coordinate sheet changed")
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    upper, norm, error = arrays
    require(upper.shape == (4740, 4740) and norm.shape == error.shape == (4740,)
            and np.all(np.isfinite(norm)) and np.all(norm > 0) and np.all(error >= 0), "Invalid sheet norms")
    eps, rho, kappa = (receipt[k] for k in ("factor_error_frobenius_upper", "solve_error_frobenius_upper",
                                            "source_covariance_ratio_upper"))
    require(0 <= eps < 1 and 0 <= rho < 1 and 1 <= kappa <= 2, "Invalid exact-chart envelope operands")
    # v are the exact weighted phase rays, sum v v^T <= 2 kappa I. The
    # represented rays equal (I+E)v. At any coordinate, the row-l2 and l-inf
    # norms of the perturbation are both bounded by ||E|| sqrt(2 kappa).
    e = outward(outward(eps + rho + eps*rho + 16*TINY)*np.sqrt(outward(2*kappa)), 16)
    represented_square_norm = outward(norm + error, 8)
    represented_amplitude_inf = outward(np.sqrt(represented_square_norm), 8)
    exact_square_error = outward(e * (2 * represented_amplitude_inf + e) + 16*TINY, 16)
    return {
        "arrays": arrays, "whitening_square_error": exact_square_error,
        "represented_square_norm": represented_square_norm,
        "receipt": receipt, "receipt_sha256": digest(receipt_path), "actual_sha256": digest(measured_path),
        "exact_white_ray_l2_error_upper": float(e),
    }


def chart_bounds(item, i, j):
    upper, norm, error = item["arrays"]
    x = upper[i,j]
    arithmetic = SHEET["entry_radius"](x, norm[i], norm[j], error[i], error[j],
                                       item["receipt"]["positive_dot_accumulation_operations"], 874188)
    step, cap = item["whitening_square_error"], item["represented_square_norm"]
    white = outward(step[i]*cap[j] + step[j]*cap[i] + step[i]*step[j] + 16*TINY, 20)
    return x, arithmetic, white


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheets", type=Path, required=True)
    parser.add_argument("--whitening", type=Path, required=True)
    parser.add_argument("--center", choices=SHEET["CENTERS"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.whitening / "protocol.json")
    require(protocol["thresholds"]["total_relative"] == 1e-10, "Original coordinate threshold changed")
    data = [load(args, side, protocol) for side in "AB"]
    counts = {key: {"denominator": 0, "point_at_or_below": 0, "certified_at_or_below": 0,
                    "certified_above": 0, "unresolved": 0, "largest_proved_relative_lower_bound": 0.,
                    "row_column_of_largest_proved_lower_bound": None}
              for key in ("diagonal", "strict_mixed")}
    n = 4740
    for start in range(0, n, 128):
        r = np.arange(start, min(n, start+128))
        si, sj = np.where(r[:,None] < np.arange(n))
        for key, i, j in (("diagonal", r, r), ("strict_mixed", r[si], sj)):
            if not len(i):
                continue
            (x, ax, wx), (y, ay, wy) = (chart_bounds(item,i,j) for item in data)
            require(np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(x >= 0) and np.all(y >= 0),
                    "Corrupted positive Gram cells")
            aywy = outward(ay + wy)
            total = outward(ax + wx + aywy)
            gap = x-y
            delta_max = outward(np.abs(gap) + total)
            delta_min = np.maximum(0., np.nextafter(np.abs(gap)-total-4*UNIT*np.abs(gap)-16*TINY, -np.inf))
            ref_hi = outward(y + aywy)
            ref_lo = np.maximum(0., np.nextafter(y - aywy, -np.inf))
            on = delta_max <= np.nextafter(ref_lo * 1e-10, -np.inf)
            off = delta_min > np.nextafter(ref_hi * 1e-10, np.inf)
            require(not np.any(on & off), "Disjoint coordinate outcomes")
            lower = np.maximum(0., np.nextafter(np.divide(delta_min, ref_hi, out=np.zeros_like(y),
                                                           where=ref_hi>0), -np.inf))
            idx = int(np.argmax(lower))
            t = counts[key]
            t["denominator"] += len(y)
            t["point_at_or_below"] += int((np.abs(gap) <= y*1e-10).sum())
            t["certified_at_or_below"] += int(on.sum())
            t["certified_above"] += int(off.sum())
            t["unresolved"] += int((~on & ~off).sum())
            if lower[idx] > t["largest_proved_relative_lower_bound"]:
                t["largest_proved_relative_lower_bound"] = float(lower[idx])
                t["row_column_of_largest_proved_lower_bound"] = [int(i[idx]), int(j[idx])]
    require(tuple(t["denominator"] for t in counts.values()) == (4740, 11231430)
            and all(t["denominator"] == sum(t[k] for k in ("certified_at_or_below","certified_above","unresolved"))
                    for t in counts.values()), "Complete coordinate denominator changed")
    write(args.out, {
        "schema": "tdcii-v193-step065a-exact-whitening-coordinate-interval-comparison-v1",
        "center": args.center, "implemented_original_relative_comparison": 1e-10,
        "represented_and_exact_whitening_chart_arithmetic_included": True,
        "historical_missing_source_error_certified": False,
        "replaced_original_point_gate": False, "program_sha256": digest(Path(__file__)),
        "sheets": {side: {key: row[key] for key in ("receipt_sha256","actual_sha256","exact_white_ray_l2_error_upper")}
                   for side,row in zip("AB",data,strict=True)},
        "counts": counts, **{key: protocol[key] for key in SHEET["FLAGS"]},
    })


if __name__ == "__main__":
    main()
