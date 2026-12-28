#!/usr/bin/env python3
"""Independently assess a conservative subnormal guard for completed ray runs."""

import argparse
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
import runpy

import numpy as np

SCRIPT = Path("scripts/research/route-b")
CORE = runpy.run_path(str(SCRIPT / "audit-tdcii-v193-step065a-endpoint-cholesky.py"))
CENTERS = ("a-010", "a-012", "a-013", "a-040")


def verify(inputs):
    certified, checked = {}, 0
    smallest_q = 1.
    strict_padding = 1e-80
    budget = CORE["BUDGET"]
    for center, path in zip(CENTERS, inputs, strict=True):
        receipt = CORE["read"](path)
        if receipt["center"] != center or receipt["mode"] != "complete":
            raise ValueError("Coordinate certificate requires complete ordered receipts")
        if receipt["modules"]["coordinate"] != "b1251ec265a78a7c8da702782a21d052b8acd2099b36fd53d62ba833cccd3b50":
            raise ValueError("Coordinate implementation differs from the assessed past replay")
        history, *_ = CORE["REF"]["history"](int(center[-3:]))
        names, axes, _, masses, q = CORE["build_model"](np.asarray(history["center"]["theta"]), history)
        if axes.shape != (256, 4740) or not np.all(np.max(np.abs(axes), axis=0) > 0.):
            raise ValueError("Unexpected coordinate roster or incomplete axis cover")
        axis_abs = np.abs(axes)
        least_nonzero_axis = float(np.min(axis_abs[axis_abs > 0.]))
        if not np.all(axis_abs < 2.) or least_nonzero_axis <= 1e-40 or not np.all(masses > .001):
            raise ValueError("Axis or positive-mass check failed")
        mmax = float(CORE["upper"](max(CORE["positive_sum"](masses, 1)), 12))
        if mmax >= 32.:
            raise ValueError("Unexpected total model mass")
        low_q = float(np.min(q[:, 2:4]))
        smallest_q = min(low_q, smallest_q)
        readback = {}
        for side, side_data in receipt["banks"].items():
            readback[side] = {}
            for target, row in side_data["local_endpoint_enclosures"].items():
                results = {}
                for i, name in enumerate(names):
                    for j, family in enumerate(("diagonal", "mixed"), 2):
                        point = row["endpoints"][name][family]
                        existing = point["conditional_whitening_upper_over_q_lower"]
                        if not math.isfinite(existing) or existing < 0. or point["positive_q_lower"] != q[i, j]:
                            raise ValueError("Invalid archived bound or changed denominator")
                        new = math.nextafter(existing + strict_padding, math.inf)
                        if (new <= budget) != point["whitening_allocation_passed"]:
                            raise ValueError("Additional underflow allowance changes acceptance")
                        results[f"{name}/{family}"] = new
                        checked += 1
                readback[side][target] = results
        certified[center] = {
            "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_maximum_mass_sum_upper": mmax,
            "minimum_nonzero_frozen_axis_magnitude": least_nonzero_axis,
            "minimum_frozen_model_mass": float(np.min(masses)),
            "coordinate_minimum_q_lower": low_q,
            "rounded_up_padded_bounds": readback,
        }
    with localcontext() as ctx:
        ctx.prec = 250
        ctx.rounding = "ROUND_CEILING"
        tiny = Decimal(2) ** -1074
        recomputed = (Decimal(2) ** 24 * tiny * Decimal("1e104") ** 2
                      * 218547 * 4740 * 256 * 32 * 16 * 2 / Decimal.from_float(smallest_q))
        if Decimal.from_float(strict_padding) < recomputed:
            raise ValueError("Generous padding does not enclose the calculated underflow allowance")
    if checked != 192:
        raise ValueError("Missing coordinate endpoint")
    return {
        "schema": "tdcii-v193-step065a-ray-frozen-coordinate-underflow-v1",
        "checked_coordinate_endpoints": checked,
        "total_relative_gate": 1e-10,
        "whitening_allocation": budget,
        "strict_padded_guard_relative": strict_padding,
        "conservative_extra_underflow_upper": str(recomputed),
        "lowest_coordinate_q_lower": smallest_q,
        "all_acceptance_flags_agree_after_additional_guard": True,
        "centers": certified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("receipts", nargs=4, type=Path)
    args = parser.parse_args()
    result = verify(args.receipts)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
