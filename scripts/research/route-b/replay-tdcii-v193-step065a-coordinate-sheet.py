#!/usr/bin/env python3
"""Materialize the registered fourth-moment sheets on the fine covariance charts."""

import argparse
from ctypes import CDLL, c_double, c_int, c_void_p
from fractions import Fraction
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ENGINE = Path("scripts/research/route-b/tdcii_v193_step065a_full_contraction_block_split.py")
METHOD = runpy.run_path(str(ENGINE))
digest, require, outward, twosum = (METHOD[k] for k in ("digest", "require", "outward", "twosum"))
RAYS = ((1, 0, .5), (0, 1, .5), (1, 1, .25), (1, -1, .25))
TINY, UNIT = (METHOD[k] for k in ("TINY", "UNIT"))
CENTERS = ("a-010", "a-012", "a-013", "a-040")
FLAGS = ("original_sha256_gate_passed", "formal_52_started", "held_out_physical_confirmation_opened",
         "new_observation_draws", "sealed_streams", "legacy_sampling")


def read(path):
    return json.loads(path.read_text())


def write(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


class PhaseGram:
    """Positive dot products of quadrature-ray coordinate squares."""

    def __init__(self, dimension):
        self.upper = np.zeros((dimension, dimension), dtype=np.float64, order="F")
        self.error_squared = np.zeros(dimension)
        self.rows = self.groups = self.width = 0
        try:
            self.syrk = CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").cblas_dsyrk
        except (OSError, AttributeError):
            self.syrk = None
        if self.syrk is not None:
            self.syrk.argtypes = [c_int] * 5 + [c_double, c_void_p, c_int, c_double, c_void_p, c_int]
            self.syrk.restype = None

    def add(self, c, s, ec, es, cut, weight):
        require(c.shape == s.shape == ec.shape == es.shape
                and c.shape[1] == len(self.upper) - cut and weight >= 0,
                "Invalid source phase shapes")
        n = c.shape[1]
        vectors, err2 = [], np.zeros(n)
        for a, b, root in RAYS:
            if a and b:
                value, residual = twosum(c, b * s)
                radius = outward(ec + es + np.abs(residual) + 16 * TINY)
            elif a:
                value, radius = c, ec
            else:
                value, radius = s, es
            squared = value * value
            scaled = (root * weight) * squared
            error = outward(root * weight * radius * (2 * np.abs(value) + radius)
                            + 12 * UNIT * np.abs(scaled) + 64 * TINY, 18)
            vectors.append(scaled)
            err2 = outward(err2 + outward(np.sum(error**2, axis=0) + 64 * len(value) * TINY,
                                           2 * len(value) + 12))
        matrix = np.asfortranarray(np.concatenate(vectors).T)
        count = matrix.shape[1]
        require(count <= 2048, "Frozen phase batch exceeds dot-product envelope")
        self.error_squared[cut:] = outward(self.error_squared[cut:] + err2)
        tile = self.upper[cut:, cut:]
        if self.syrk:
            self.syrk(102, 121, 111, n, count, 1., matrix.ctypes.data, n, 1.,
                      tile.ctypes.data, len(self.upper))
        else:
            tile += np.triu(matrix @ matrix.T)
        self.rows += count
        self.groups += 1
        self.width = max(count, self.width)

    def operand_norms(self):
        steps = 2 * self.width + 2 * self.groups + 24
        require(steps * UNIT < 1 and np.all(np.isfinite(self.upper.diagonal()))
                and np.all(self.upper.diagonal() >= 0), "Invalid positive Gram")
        norm = outward(np.sqrt(outward(self.upper.diagonal() + 128 * self.rows * TINY, steps)), 12)
        return norm, outward(np.sqrt(self.error_squared), 12), steps


def entry_radius(mid, ui, uj, ei, ej, steps, rows):
    dot_rounding = (steps * UNIT / (1 - steps * UNIT)) * np.abs(mid)
    return outward(dot_rounding + ei * uj + ej * ui + ei * ej + 128 * rows * TINY, 24)


def known_answer():
    c = np.array([[-.2, .37, -.61], [.15, -.4, .25]])
    s = np.array([[.45, -.8, .12], [.25, -.1, -.14]])
    dc = np.full(c.shape, 2.**-48)
    ds = np.full(s.shape, -2.**-48)
    gram = PhaseGram(3)
    pairs = [(c, s, dc, ds, .33), (c[:, 1:], s[:, 1:], dc[:, 1:], ds[:, 1:], .58)]
    for index, (a,b,da,db,w) in enumerate(pairs):
        gram.add(a,b,np.abs(da),np.abs(db),index,w)
    norm, error, steps = gram.operand_norms()
    cells = 0
    for j in range(3):
        for i in range(j+1):
            truth = Fraction(0)
            for cut, (a,b,da,db,w) in enumerate(pairs):
                if i < cut:
                    continue
                for k in range(len(a)):
                    for x,y,r in RAYS:
                        def ray(col):
                            col -= cut
                            return (x * (Fraction(a[k,col]) + Fraction(da[k,col]))
                                    + y * (Fraction(b[k,col]) + Fraction(db[k,col])))
                        truth += (Fraction(w)*Fraction(r))**2 * (ray(i)*ray(j))**2
            mid = gram.upper[i,j]
            bound = entry_radius(mid, norm[i], norm[j], error[i], error[j], steps, gram.rows)
            require(abs(truth-Fraction(mid)) <= Fraction(float(bound)), "Exact quartic cell missed enclosure")
            cells += 1
    return {"passed": True, "exact_rational_coordinate_tests": cells, "phase_rays": 4, "groups": len(pairs)}


def registration(args):
    require(args.target == "combined", "Explicit sheets use the frozen fine covariance")
    old, files, manifest = METHOD["certification"](args)
    plan = read(args.protocol)
    require(tuple(plan["controls"]["centers"]) == CENTERS and plan["dimension"] == 4740
            and all(old[k] == plan[k] for k in FLAGS), "Full coordinate replay scope changed")
    return {**old, "schema": "tdcii-v193-step065a-fine-coordinate-sheet-freeze-v1",
            "coordinate_sheet_runner_sha256": digest(Path(__file__)),
            "diagonal_coordinates": 4740, "strict_mixed_coordinates": 11231430,
            "arithmetic_scope": "represented two-limb inverse; factor and solve separately certified at model endpoints"}, files, manifest


def replay(args, frozen, files, manifest):
    start = perf_counter()
    arrays = {name.removesuffix(".npy"): np.load(path, mmap_mode="r", allow_pickle=False)
              for name, path in files.items()}
    ids_file = manifest["source_ids_file"]
    roster_file = args.source / ids_file["file"]
    require(digest(roster_file) == ids_file["sha256"], "Source roster SHA changed")
    roster = np.load(roster_file, allow_pickle=False)
    seen = np.zeros(len(roster), dtype=bool)
    dimension = frozen["diagonal_coordinates"]
    gram = PhaseGram(dimension)
    with TemporaryDirectory(prefix="coordinate-sheet-") as scratch:
        lib, compiled = METHOD["build_native"](Path(scratch))
        operator = METHOD["projection_operator"](lib, arrays["inverse-hi"], arrays["inverse-lo"], arrays["scale"])
        previous = None
        timing = []
        for number, row in enumerate(manifest["coefficient_files"], 1):
            path = args.source / row["file"]
            require(digest(path) == row["sha256"], "Source coefficient SHA changed")
            with np.load(path, allow_pickle=False) as batch:
                rows, ids, cols, c, s = (batch[k] for k in ("source_rows", "source_ids", "columns", "cosine", "sine"))
            require(len(rows) == row["count"] == len(np.unique(rows))
                    and np.all((rows >= 0) & (rows < len(roster))) and not seen[rows].any()
                    and np.array_equal(ids, roster[rows]) and len(cols) == len(np.unique(cols))
                    and np.all((cols >= 0) & (cols < dimension))
                    and c.shape == s.shape == (len(rows), len(cols))
                    and c.dtype == s.dtype == np.float64, "Frozen row, coordinates or precision changed")
            seen[rows] = True
            cut = int(min(cols))
            if previous is None or not np.array_equal(previous, cols):
                tail = [arr[cut:] for arr in operator]
                support = METHOD["operator_support"](tail, cols)
                previous = cols.copy()
            wc, ec = METHOD["blocked_project"](c, support)
            ws, es = METHOD["blocked_project"](s, support)
            gram.add(wc, ws, ec, es, cut, float(arrays["weights"][row["band_index"]]))
            if number % 90 == 0:
                timing.append({"batches": number, "sources": int(seen.sum()), "wall_seconds": perf_counter()-start})
                print(f"{frozen['center']}/{frozen['bank']} {number}/720 explicit coordinate batches", flush=True)
    require(seen.all() and len(seen) == 218547 and gram.groups == 720 and gram.rows == 4 * len(roster),
            "Incomplete frozen source and phase denominator")
    norm, error, steps = gram.operand_norms()
    paths = {}
    for name, array in (("upper", gram.upper), ("norm", norm), ("error", error)):
        path = args.out / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        paths[path.name] = digest(path)
    write(args.out / "receipt.json", {
        **frozen, "schema": "tdcii-v193-step065a-fine-coordinate-sheet-v1",
        "registration_sha256": digest(args.out / "registration.json"),
        "source_count": len(roster), "coefficient_batches": gram.groups, "phase_rays": 4,
        "coordinate_files_sha256": paths, "positive_dot_accumulation_operations": steps,
        "native": compiled, "known_answer": known_answer(), "batch_checkpoints": timing,
        "matrix_backend": "Accelerate dsyrk" if gram.syrk else "NumPy",
        "maximum_column_operand_norm": float(norm.max()),
        "maximum_column_projection_error_norm": float(error.max()),
        "wall_seconds": perf_counter()-start,
    })


def compare(args):
    receipts, data = [], []
    for side, unit in zip("AB", (args.first, args.second), strict=True):
        receipt = read(unit / "receipt.json")
        require(receipt["bank"] == side and receipt["target"] == "combined"
                and receipt["registration_sha256"] == digest(unit / "registration.json")
                and receipt["known_answer"]["passed"], "Unbound fine coordinate sheet")
        require(all(digest(unit/file) == sha for file, sha in receipt["coordinate_files_sha256"].items()),
                "Fine fourth coordinate arrays changed")
        data.append([np.load(unit/f"{name}.npy", allow_pickle=False, mmap_mode="r")
                     for name in ("upper", "norm", "error")])
        receipts.append(receipt)
    first, second = receipts
    require(all(first[k] == second[k] for k in ("center", "thresholds", "source_count", "phase_rays",
                "diagonal_coordinates", "strict_mixed_coordinates", *FLAGS))
            and first["center"] in CENTERS and first["thresholds"]["total_relative"] == 1e-10,
            "Sheets lack common frozen identities or original threshold")
    n = first["diagonal_coordinates"]
    threshold = first["thresholds"]["total_relative"]
    totals = {k: {"entries": 0, "nonzero_reference": 0, "structural_or_rounded_zeros": 0,
                  "observed_maximum_relative": 0., "observed_over_total_gate": 0,
                  "proved_represented_gap_over_total_gate": 0, "worst_observed_coordinate": None}
              for k in ("diagonal", "strict_mixed")}
    for start in range(0, n, 128):
        stop = min(n, start+128)
        m = np.arange(start, stop)
        i, j = np.where(m[:, None] < np.arange(n))
        for name, left, right in (("diagonal", m, m), ("strict_mixed", m[i], j)):
            if not len(left):
                continue
            x, y = (d[0][left,right] for d in data)
            bounds = [entry_radius(upper[left,right], norm[left], norm[right], error[left], error[right],
                                   rec["positive_dot_accumulation_operations"], rec["source_count"]*4)
                      for (upper,norm,error),rec in zip(data,receipts,strict=True)]
            delta = np.abs(x-y)
            delta_lo = np.nextafter(np.nextafter(delta-np.nextafter(bounds[0]+bounds[1], np.inf), -np.inf), -np.inf)
            y_cap = np.nextafter(y+bounds[1], np.inf)
            ratio = np.divide(delta, y, where=y>0, out=np.zeros_like(delta))
            stat = totals[name]
            stat["entries"] += len(left)
            stat["nonzero_reference"] += int((y>0).sum())
            stat["structural_or_rounded_zeros"] += int((y==0).sum())
            stat["observed_over_total_gate"] += int(((ratio>threshold) | ((y==0) & (delta>0))).sum())
            stat["proved_represented_gap_over_total_gate"] += int(
                (delta_lo > np.nextafter(y_cap*threshold, np.inf)).sum())
            idx = int(ratio.argmax())
            if ratio[idx] > stat["observed_maximum_relative"]:
                stat["observed_maximum_relative"] = float(ratio[idx])
                stat["worst_observed_coordinate"] = [int(left[idx]),int(right[idx])]
    require(totals["diagonal"]["entries"] == n and totals["strict_mixed"]["entries"] == n*(n-1)//2,
            "Explicit comparison omitted coordinates")
    write(args.out, {
        "schema": "tdcii-v193-step065a-fine-coordinate-explicit-comparison-v1", "center": first["center"],
        "threshold": threshold, "scope": "independently evaluated A/B represented fine whitening charts",
        "first_sha256": digest(args.first / "receipt.json"), "second_sha256": digest(args.second / "receipt.json"),
        "runner_sha256": digest(Path(__file__)), "entry_arithmetic_intervals_included": True,
        "factor_and_solve_propagated_into_each_cell": False,
        "historical_source_forward_error_certified": False, "entries": totals,
        **{k: first[k] for k in FLAGS},
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run", "compare", "known-answer"))
    for name in ("protocol", "chart", "source", "factor-receipt", "dominance", "inverse", "out", "first", "second"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--target", default="combined")
    args = cli.parse_args()
    if args.mode == "known-answer":
        print(json.dumps(known_answer(), indent=2))
    elif args.mode == "compare":
        compare(args)
    else:
        frozen, files, manifest = registration(args)
        if args.mode == "freeze":
            args.out.mkdir(parents=True)
            write(args.out / "registration.json", frozen)
        else:
            require(read(args.out / "registration.json") == frozen and not (args.out / "receipt.json").exists(),
                    "Coordinate sheet must follow its frozen registration")
            replay(args, frozen, files, manifest)


if __name__ == "__main__":
    main()
