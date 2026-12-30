"""Deterministically sign or decline a positive synthetic D2 candidate."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from tdcii_v194_d2_stability_common import (
    PROTOCOL_SHA256, SELECTION_SCHEMA, digest, load_protocol, read_json, require, write_json,
)


DEVELOPMENT_FILES = {
    "optimizer": "optimizer-development.json",
    "gram": "gram-development.json",
}


def candidate_rows(receipt):
    rows = receipt["candidates"]
    table = {(row["eta"], row["ridge"]): row for row in rows}
    require(len(rows) == len(table), "Duplicate D2 candidate")
    return table


def risk_map(row, name):
    value = row[name]
    require(isinstance(value, dict) and value, f"Empty {name}")
    require(all(math.isfinite(x) and x >= 0 for x in value.values()), f"Invalid {name}")
    return value


def optimizer_screen(rows, row, limits):
    base = rows[(0, 0)]
    weak0, weak1 = (r["weak_excess_mean"] for r in (base, row))
    require(min(weak0, weak1) >= 0.0 and math.isfinite(weak0) and math.isfinite(weak1),
            "Invalid synthetic weak excess")
    improvement = (weak0 - weak1) / weak0 if weak0 else 0.0
    strong = {}
    for name in ("strong_full_tensor_error_relative", "strong_probe_error_relative"):
        ref, val = (risk_map(r, name) for r in (base, row))
        require(ref.keys() == val.keys(), f"Synthetic per-case coverage differs for {name}")
        slacks = {
            key: (float(val[key]) - ref[key]
                  - max(limits["strong_risk_absolute_noninferiority"],
                        limits["strong_risk_relative_noninferiority"] * ref[key]))
            for key in ref
        }
        strong[name] = {"passed": max(slacks.values()) <= 0.0, "max_excess_beyond_margin": max(slacks.values())}
    return {
        "paired_weak_improvement": improvement,
        "weak_passed": weak0 > 0.0 and improvement >= limits["weak_excess_relative_improvement_min"],
        "strong": strong,
        "optimizer_checks_passed": row["checks_passed"] is True,
        "baseline_optimizer_checks_passed": base["checks_passed"] is True,
    }


def development_lock(base_dir, protocol):
    rules = protocol["followup"]
    loaded = {role: read_json(base_dir / name) for role, name in DEVELOPMENT_FILES.items()}
    grid = {(eta, rho) for eta in rules["eta_grid"] for rho in rules["ridge_grid"]}
    tables = {}
    for role, receipt in loaded.items():
        require(receipt["phase"] == "development" and receipt["protocol_sha256"] == PROTOCOL_SHA256,
                f"Invalid D2 development scope for {role}")
        implementation = receipt["implementation_sha256"]
        require(isinstance(implementation, str) and len(bytes.fromhex(implementation)) == 32,
                f"Invalid implementation pin for {role}")
        table = candidate_rows(receipt)
        require(table.keys() == grid, f"Incomplete registered D2 grid for {role}")
        require(all(isinstance(row["checks_passed"], bool) for row in table.values()),
                f"Invalid candidate pass marker for {role}")
        tables[role] = table
    logs = []
    qualifying = []
    for eta in rules["eta_grid"][1:]:
        gram = tables["gram"]
        ridge = next((rho for rho in rules["ridge_grid"] if gram[(eta, rho)]["checks_passed"]), None)
        record = {"eta": eta, "gram_selected_ridge": ridge, "passed": False}
        if ridge is not None:
            opts = optimizer_screen(tables["optimizer"], tables["optimizer"][(eta, ridge)], rules["acceptance"])
            record["screen"] = opts
            record["passed"] = (opts["weak_passed"] and opts["optimizer_checks_passed"]
                                and opts["baseline_optimizer_checks_passed"]
                                and all(c["passed"] for c in opts["strong"].values()))
            if record["passed"]:
                qualifying.append((eta, ridge))
        logs.append(record)
    candidate = qualifying[0] if qualifying else (0.0, 0.0)
    return {
        "schema": SELECTION_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "status": "candidate_locked" if qualifying else "baseline_only",
        "candidate": {"eta": candidate[0], "ridge": candidate[1]},
        "development_receipts": {
            role: {"file": name, "sha256": digest(base_dir / name)} for role, name in DEVELOPMENT_FILES.items()
        },
        "all_positive_eta_screened": logs,
        "scope": "synthetic_only",
        "held": protocol["held"],
    }


def validate_lock(path, protocol):
    lock = read_json(path)
    expected = development_lock(path.parent, protocol)
    require(lock == expected, "Synthetic confirmation lock or bound development receipts differ")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="Write once next to optimizer-development.json and gram-development.json")
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    write_json(args.out, development_lock(args.out.parent, protocol))


if __name__ == "__main__":
    main()
