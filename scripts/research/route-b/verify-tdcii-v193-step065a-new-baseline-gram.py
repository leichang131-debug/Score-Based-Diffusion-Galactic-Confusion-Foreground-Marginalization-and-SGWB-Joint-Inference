#!/usr/bin/env python3
"""Independently verify seven Gram planes of the registered hybrid source bank."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

DIMENSION = 4740
BANDS = 7
BATCHES = 720
SOURCES = 218547
ROW_BLOCK = 64
COORDINATE_BLOCK = 128
U = np.finfo(np.float64).eps / 2
TINY = np.finfo(np.float64).tiny
THRESHOLDS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
              "arithmetic_relative_allocation": 4e-11, "source_relative_allocation": 4e-11}
HOLDS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def up(value):
    return np.nextafter(value, np.inf)


def down(value):
    return np.nextafter(value, -np.inf)


def gamma(ops):
    return float(up(ops * U / (1 - ops * U)))


def dot_error_model(chunks):
    # One rounding multiplication and addition per dot operand, then phase
    # addition, the factor 1/2 and band scatter-add for each chunk on a path.
    operations = 4 * ROW_BLOCK + 8 * chunks + 16
    # Use the smallest *normal* number to cover absolute underflow on any
    # operation, including backends that flush results below that magnitude.
    floor = float(up(4 * (4 * ROW_BLOCK + 16) * (chunks + 1) * TINY))
    return operations, gamma(operations), floor


def add_batch(gram, columns, c, s):
    support = np.ix_(columns, columns)
    partial = gram[support]
    chunks = 0
    for start in range(0, len(c), ROW_BLOCK):
        cb, sb = c[start:start + ROW_BLOCK], s[start:start + ROW_BLOCK]
        partial += (cb.T @ cb + sb.T @ sb) * 0.5
        chunks += 1
    gram[support] = partial
    return chunks


def bounds_on_diagonal(diagonal, support, g, floor):
    require(np.all(diagonal[support] > floor) and np.all(diagonal[~support] == 0),
            "A nonzero source coordinate lacks a positive Gram scale")
    variance_up = np.where(support, up(up(diagonal + floor) / down(1 - g)), 0)
    variance_low = np.where(support, down(down(diagonal - floor) / up(1 + g)), 0)
    return variance_low, variance_up


def phase_product_bounds(variance_low, variance_up, support, i, g, floor):
    # Cauchy bounds the sum of the absolute cosine/sine products by the
    # product of exact standard deviations. Structural zero is established
    # by an all-source exact zero coefficient column.
    root_up, root_low = up(np.sqrt(variance_up)), down(np.sqrt(variance_low))
    col_active = support[i, None] & support[None, :]
    scale_low = np.where(col_active, down(root_low[i, None] * root_low[None, :]), 0)
    scale_up = up(root_up[i, None] * root_up[None, :])
    radius = np.where(col_active, up(up(g * scale_up) + floor), 0)
    return col_active, scale_low, radius


def exact_witness():
    # Paired signed cross products, large cancellation, a weak positive
    # diagonal and a structural zero. Two chunk accumulations overlap.
    c = np.array([[1., 1., 2**-80, 0.], [1., -1., 2**-81, 0.],
                  [2**-30, 2**-70, 2**-79, 0.], [2**-32, -2**-72, 2**-78, 0.]])
    s = np.array([[1., -1., 2**-81, 0.], [1., 1., 2**-82, 0.],
                  [2**-29, 2**-72, 2**-77, 0.], [2**-33, 2**-71, 2**-76, 0.]])
    gram = np.zeros((4, 4))
    cols = np.arange(4)
    chunks = add_batch(gram, cols, c[:2], s[:2]) + add_batch(gram, cols, c[2:], s[2:])
    ops, g, floor = dot_error_model(chunks)
    support = np.any((c != 0) | (s != 0), axis=0)
    variance_low, variance_up = bounds_on_diagonal(gram.diagonal(), support, g, floor)
    _, _, radius = phase_product_bounds(variance_low, variance_up, support, cols, g, floor)
    for i in cols:
        for j in cols:
            exact = sum(Fraction(float(x)) * Fraction(float(y))
                        for vectors in (c, s)
                        for x, y in zip(vectors[:, i], vectors[:, j], strict=True)) / 2
            require(abs(exact - Fraction(float(gram[i, j]))) <= Fraction(float(radius[i, j])),
                    f"Exact decoded Gram falls outside the binary64 envelope at {(i, j)}")
    return {"cells": 16, "rounding_operations_upper": ops, "passed": True}


def checked_manifest(args):
    protocol = read(args.protocol)
    registration = read(args.registration)
    bank = args.bank
    manifest_file, fine_receipt = bank / "source-bank.json", bank / "fine/receipt.json"
    require(all(protocol.get(k) == val for k, val in HOLDS.items())
            and protocol["thresholds"] == THRESHOLDS
            and protocol["gram"]["relative_max"] == THRESHOLDS["total_relative"]
            and protocol["gram"]["block_rows"] == ROW_BLOCK, "Hold or numerical scope differs")
    require(digest(manifest_file) == protocol["bank_manifest_sha256"]
            and digest(fine_receipt) == protocol["fine_receipt_sha256"], "Canonical input manifests differ")
    book, fine = read(manifest_file), read(fine_receipt)
    require(fine["bank_manifest_sha256"] == protocol["bank_manifest_sha256"]
            and (book["matrix_dimension"], book["source_count"], book["phase_epoch_tcb_s"]) ==
                (DIMENSION, SOURCES, 0)
            and len(book["coefficient_files"]) == BATCHES
            and len({r["file"] for r in book["coefficient_files"]}) == BATCHES
            and len(book["moments"]) == len(fine["bands"]) == BANDS
            and [r["band_index"] for r in book["moments"]] == list(range(BANDS))
            and [r["band"] for r in fine["bands"]] == list(range(BANDS))
            and all(0 <= r["band_index"] < BANDS for r in book["coefficient_files"]),
            "Incorrect frozen denominator, order or source metadata")
    require(registration == {
        "schema": "tdcii-v193-step065a-new-baseline-gram-registration-v1",
        "protocol_sha256": digest(args.protocol), "implementation_sha256": digest(Path(__file__)),
        "bank_manifest_sha256": protocol["bank_manifest_sha256"],
        "fine_receipt_sha256": protocol["fine_receipt_sha256"],
        "row_block": ROW_BLOCK, "coordinate_block": COORDINATE_BLOCK, "thresholds": THRESHOLDS, **HOLDS,
    }, "Gram implementation or numerical scope differs from preregistration")
    return book, fine


def physical_plane(bank, batches, roster, seen):
    gram = np.zeros((DIMENSION, DIMENSION))
    active = np.zeros(DIMENSION, dtype=bool)
    chunks, sources = 0, 0
    for batch in batches:
        name = Path(batch["file"])
        require(not name.is_absolute() and ".." not in name.parts, "Invalid coefficient path")
        path = bank / name
        require(digest(path) == batch["sha256"], f"Coefficient changed: {name}")
        with np.load(path, allow_pickle=False) as data:
            columns, rows, ids, c, s = (data[k] for k in ("columns", "source_rows", "source_ids", "cosine", "sine"))
        require(all(v.ndim == 1 and v.dtype.kind in "iu" for v in (columns, rows, ids))
                and len(np.unique(columns)) == len(columns) > 0
                and np.all((columns >= 0) & (columns < DIMENSION))
                and len(np.unique(rows)) == len(rows) == len(ids) == batch["count"]
                and np.all((rows >= 0) & (rows < SOURCES))
                and not np.any(seen[rows]) and np.array_equal(ids, roster[rows])
                and c.dtype == s.dtype == np.float64 and c.shape == s.shape == (len(rows), len(columns))
                and np.isfinite(c).all() and np.isfinite(s).all(),
                f"Incorrect coefficient geometry or source IDs: {name}")
        seen[rows] = True
        active[columns] |= np.any((c != 0) | (s != 0), axis=0)
        chunks += add_batch(gram, columns, c, s)
        sources += len(rows)
    return gram, active, chunks, sources


def scaled_norm(parts, scale, lower=False):
    # Each nonnegative squared sum is evaluated on entries scaled by the
    # largest variance. Use a conservative reduction bound and arithmetic
    # floor for the full block-ordered norm computation.
    g = gamma(12 * DIMENSION ** 2 + 128)
    total = math.fsum(parts)
    pad = 16 * DIMENSION ** 2 * TINY
    if lower:
        return max(0, float(down(down(math.sqrt(max(0., down((total - pad) * (1 - g))))) * scale)))
    return float(up(up(math.sqrt(up((total + pad) * up(1 + g)))) * scale))


def compare(gram, active, chunks, stored, fine):
    ops, g, floor = dot_error_model(chunks)
    variance_low, variance_up = bounds_on_diagonal(gram.diagonal(), active, g, floor)
    require(np.all(np.isfinite(gram)) and np.all(np.isfinite(variance_up)) and np.all(variance_low[active] > 0),
            "Nonfinite Gram or invalid positive scale")
    base_scale = float(variance_up.max())
    require(base_scale > 0, "Empty physical band")
    names = ("stored", "fine")
    deviations = {k: {"entry_cauchy_scaled_upper": 0., "diagonal_relative_upper": 0.,
                      "observed_entry_cauchy_scaled_max": 0., "symmetry_cauchy_scaled_upper": 0.,
                      "row_zero_hits": 0, "norm_pieces": []} for k in names}
    independent_error_pieces, true_norm_lower_pieces = [], []
    for start in range(0, DIMENSION, COORDINATE_BLOCK):
        i = np.arange(start, min(start + COORDINATE_BLOCK, DIMENSION))
        nonzero, scale, radius = phase_product_bounds(variance_low, variance_up, active, i, g, floor)
        x = gram[i]
        independent_error_pieces.append(float(np.sum((radius / base_scale) ** 2)))
        true_norm_lower_pieces.append(float(np.sum((np.maximum(0, down(np.abs(x) - radius)) / base_scale) ** 2)))
        offsets = np.arange(len(i))
        for name in names:
            if name == "stored":
                ref = stored[i]
                rt = stored[:, i].T
                enclose = np.zeros_like(x)
            else:
                hi, lo, bound = fine[:, i, :]
                require(np.isfinite(bound).all() and np.all(bound >= 0), "Invalid fine Gram radius")
                ref = hi + lo
                rt = fine[0, :, i] + fine[1, :, i]
                enclose = up(bound + up(gamma(3) * np.abs(ref)) + TINY)
            require(np.isfinite(ref).all() and np.isfinite(rt).all(), "Nonfinite enrolled Gram")
            # The fine reference mean is represented by hi+lo. Compare the
            # independent result with the full enrolled enclosure as well.
            delta = np.abs(x - ref)
            rd = deviations[name]
            rd["row_zero_hits"] += int(np.count_nonzero(((ref != 0) | (x != 0)) & ~nonzero))
            seen_error = np.zeros_like(x)
            envelope = np.zeros_like(x)
            symmetry = np.zeros_like(x)
            np.divide(delta, scale, out=seen_error, where=nonzero)
            total_radius = up(up(up(delta) + radius) + enclose)
            np.divide(total_radius, scale, out=envelope, where=nonzero)
            np.divide(up(np.abs(ref - rt)), scale, out=symmetry, where=nonzero)
            rd["observed_entry_cauchy_scaled_max"] = max(rd["observed_entry_cauchy_scaled_max"],
                                                         float(up(seen_error.max())))
            rd["entry_cauchy_scaled_upper"] = max(rd["entry_cauchy_scaled_upper"],
                                                   float(up(envelope.max())))
            rd["diagonal_relative_upper"] = max(rd["diagonal_relative_upper"],
                                                  float(up(envelope[offsets, i].max())))
            rd["symmetry_cauchy_scaled_upper"] = max(rd["symmetry_cauchy_scaled_upper"],
                                                      float(up(symmetry.max())))
            rd["norm_pieces"].append(float(np.sum((np.where(nonzero, total_radius, 0) / base_scale) ** 2)))
    norm_lower = scaled_norm(true_norm_lower_pieces, base_scale, lower=True)
    require(norm_lower > 0, "Cannot bound the true Gram norm below")
    norm_independent = scaled_norm(independent_error_pieces, base_scale)
    for row in deviations.values():
        difference = scaled_norm(row.pop("norm_pieces"), base_scale)
        row["frobenius_relative_upper"] = float(up(difference / norm_lower))
        row["negative_eigenvalue_absolute_upper"] = difference
        row["passed"] = row["row_zero_hits"] == 0 and max(row[k] for k in (
            "frobenius_relative_upper", "entry_cauchy_scaled_upper",
            "diagonal_relative_upper", "symmetry_cauchy_scaled_upper")) <= THRESHOLDS["total_relative"]
    return {
        "rounding_operations_upper": ops, "rounding_underflow_pad_absolute": floor,
        "independent_frobenius_radius_upper": norm_independent, "exact_frobenius_lower": norm_lower,
        "active_variance_coordinates": int(active.sum()),
        "structural_zero_cells_in_full_plane": int(DIMENSION ** 2 - active.sum() ** 2),
        "entry_denominator": DIMENSION ** 2,
        "exact_gram_psd_by_nonnegative_phase_factor_sum": True,
        "comparisons": deviations,
    }


def run(args):
    started = perf_counter()
    book, fine_manifest = checked_manifest(args)
    roster_path = args.bank / book["source_ids_file"]["file"]
    require(digest(roster_path) == book["source_ids_file"]["sha256"], "Wrong ordered roster")
    roster = np.load(roster_path, allow_pickle=False)
    require(roster.shape == (SOURCES,) and roster.dtype.kind in "iu"
            and len(np.unique(roster)) == SOURCES, "Invalid source roster")
    known = exact_witness()
    args.out.mkdir(parents=True, exist_ok=False)
    seen = np.zeros(SOURCES, dtype=bool)
    bands = []
    for band, (row, fine_row) in enumerate(zip(book["moments"], fine_manifest["bands"], strict=True)):
        start = perf_counter()
        stored_path = args.bank / row["file"]
        fine_path = args.bank / "fine" / f"band-{band:02}.npy"
        require(digest(stored_path) == row["sha256"] == fine_row["stored_plane_sha256"]
                and digest(fine_path) == fine_row["bundle_sha256"], f"Enrolled Gram changed at band {band:02}")
        stored = np.load(stored_path, mmap_mode="r", allow_pickle=False)
        fine = np.load(fine_path, mmap_mode="r", allow_pickle=False)
        require(stored.shape == (DIMENSION, DIMENSION) and fine.shape == (3, DIMENSION, DIMENSION)
                and stored.dtype == fine.dtype == np.float64, f"Wrong Gram geometry at band {band:02}")
        batches = [b for b in book["coefficient_files"] if b["band_index"] == band]
        gram, active, chunks, sources = physical_plane(args.bank, batches, roster, seen)
        require(len(batches) == fine_row["batches"] and sources == fine_row["sources"],
                f"Incorrect source denominator at band {band:02}")
        detail = compare(gram, active, chunks, stored, fine)
        output = args.out / f"band-{band:02}.npy"
        np.save(output, gram, allow_pickle=False)
        bands.append({"band": band, "batches": len(batches), "sources": sources, "chunks": chunks,
                      "stored_plane_sha256": row["sha256"], "fine_bundle_sha256": fine_row["bundle_sha256"],
                      "independent_plane_sha256": digest(output), "seconds": perf_counter() - start, **detail,
                      "passed": all(item["passed"] for item in detail["comparisons"].values())})
        del gram, stored, fine
        print(f"Band {band:02}: {sources} sources, {len(batches)} batches, "
              f"{'pass' if bands[-1]['passed'] else 'hold'}", flush=True)
    require(seen.all() and sum(r["batches"] for r in bands) == BATCHES, "Missing source or coefficient batch")
    report = {
        "schema": "tdcii-v193-step065a-new-baseline-gram-audit-v1",
        "protocol_sha256": digest(args.protocol), "registration_sha256": digest(args.registration),
        "bank_manifest_sha256": digest(args.bank / "source-bank.json"),
        "fine_receipt_sha256": digest(args.bank / "fine/receipt.json"),
        "implementation_sha256": digest(Path(__file__)), "dimension": DIMENSION,
        "batches": BATCHES, "sources": SOURCES, "phase_epoch_tcb_s": 0, "row_block": ROW_BLOCK,
        "method": "Separate cosine and sine binary64 block products and independent masked accumulation from every authenticated batch; high-precision fine planes compared through their stored outward enclosures.",
        "entry_normalization": "Per entry absolute error divided by a lower bound on the exact geometric mean of its two marginal variances. Zero-variance rows and columns require structural zeros. Diagonal uses its own positive variance.",
        "applicable_to": "Frozen coefficient bytes and their exact decoded-input Gram, with no claim about lost historical source coefficients.",
        "known_answer": known, "bands": bands, "seven_bands_passed": sum(r["passed"] for r in bands),
        "passed": all(r["passed"] for r in bands), "wall_seconds": perf_counter() - started,
        "thresholds": THRESHOLDS, **HOLDS,
    }
    with args.receipt.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "registration", "bank", "out", "receipt"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
