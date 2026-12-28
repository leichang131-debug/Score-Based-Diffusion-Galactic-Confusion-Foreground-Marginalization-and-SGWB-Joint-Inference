#!/usr/bin/env python3
"""Bind the full-coordinate physical and analytic certificates to the same endpoints."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

FAMILIES = ("full", "diagonal", "mixed")
THRESHOLDS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
              "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}
LINEAGE = ("protocol", "chart", "source", "inverse", "factor", "dominance")
HOLDS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def verified(target, name):
    registered = target / f"{name}-registration.json"
    receipt = target / f"{name}.json"
    out = read(receipt)
    require(out["registration_sha256"] == digest(registered), f"Input lineage broken for {name}")
    return out, {registered.name: digest(registered), receipt.name: digest(receipt)}


def bounded(value):
    require(isinstance(value, float) and value >= 0, "Invalid upper bound")
    return Fraction.from_float(value)


def decision(white, arithmetic):
    w, a = bounded(white), bounded(arithmetic)
    return (w <= bounded(THRESHOLDS["whitening_relative"])
            and a <= bounded(THRESHOLDS["arithmetic_relative_allocation"])
            and w + a <= bounded(THRESHOLDS["total_relative"]))


def audit(directory, protocol_path):
    protocol = read(protocol_path)
    require(protocol["thresholds"] == THRESHOLDS and all(protocol[k] == v for k, v in HOLDS.items()),
            "Protected protocol changed")
    actual, actual_pins = verified(directory, "actual")
    proof, proof_pins = verified(directory, "proof")
    arithmetic, arithmetic_pins = verified(directory, "arithmetic")
    references = (actual, proof, arithmetic["charts_and_source_runner"])
    scope_keys = ("center", "bank", "target")
    center, bank, target = (actual[k] for k in scope_keys)
    fingerprints = actual["inputs_sha256"]
    require(
        all(tuple(row[k] for k in scope_keys) == (center, bank, target)
            and all(row["inputs_sha256"][key] == fingerprints[key] for key in LINEAGE)
            and row["thresholds"] == THRESHOLDS and all(row[k] == v for k, v in HOLDS.items())
            for row in references)
        and fingerprints["protocol"] == digest(protocol_path)
        and fingerprints["source"] == protocol["source_pins"][bank]["bank_manifest_sha256"]
        and fingerprints["inverse"] == digest(directory / "inverse/receipt.json")
        and arithmetic["proof_sha256"] == proof_pins["proof.json"],
        "Source, chart, covariance target, inverse, or limits changed",
    )
    expected = protocol["controls"]["hypotheses"]
    require(all(tuple(expected) == tuple(packet["endpoints"]) for packet in (actual, proof, arithmetic)),
            "Model roster changed")
    replay = actual["replay"]
    require((replay["sources"], replay["batches"], replay["four_phase_rays"]) == (218547, 720, 4)
            and (proof["real_dimensions"], proof["sources_covered_by_gram"],
                 proof["coefficient_batches_covered_by_gram"], proof["phase_rays"]) == (4740, 218547, 720, 4),
            "The observed all-source denominator changed")
    rows = []
    for model in expected:
        packets = [packet["endpoints"][model] for packet in (actual, proof, arithmetic)]
        require(all(set(packet) == set(FAMILIES) for packet in packets), "Endpoint families changed")
        for family in FAMILIES:
            m, p, a = (packet[family] for packet in packets)
            q = m["q_lower"]
            require(bounded(q) == bounded(p["q_lower"]) > 0, "Endpoints used different q lower bounds")
            mw = m["shared_factor_solver_whitening_relative_upper"]
            ma = m["contraction_arithmetic_relative_upper"]
            pw = p["whitening_relative_upper"]
            pa = a["arithmetic_relative_upper"]
            require(bounded(mw) + bounded(ma) <= bounded(m["combined_white_arithmetic_relative_upper"]),
                    "Measured combined bound was rounded down")
            require(bounded(m["contraction_arithmetic_radius"]) <= bounded(q) * bounded(ma),
                    "Measured arithmetic normalization was rounded down")
            require(m["whitening_pass"] == (bounded(mw) <= bounded(THRESHOLDS["whitening_relative"]))
                    and m["arithmetic_pass"] == (bounded(ma) <= bounded(THRESHOLDS["arithmetic_relative_allocation"]))
                    and p["whitening_pass"] == (bounded(pw) <= bounded(THRESHOLDS["whitening_relative"]))
                    and a["within_original_arithmetic_budget"]
                    == (bounded(pa) <= bounded(THRESHOLDS["arithmetic_relative_allocation"])),
                    "Recomputed budget decision disagrees with input receipt")
            rows.append({"model": model, "family": family, "q_lower": q, "signed_minus_2c": m["signed_minus_2c"],
                         "measured_whitening_relative_upper": mw, "measured_arithmetic_relative_upper": ma,
                         "analytic_whitening_relative_upper": pw, "design_arithmetic_relative_upper": pa,
                         "measured_whitening_bound_exceeds_analytic": mw > pw,
                         "measured_arithmetic_bound_exceeds_design": ma > pa,
                         "measured_conditional_pass": decision(mw, ma),
                         "analytic_design_conditional_pass": decision(pw, pa)})
    require(len(rows) == 18, "Incorrect model-family denominator")
    return {"schema": "tdcii-v193-step065a-actual-vs-analytic-coordinate-audit-v1",
            "center": center, "bank": bank, "target": target,
            "input_sha256": {**actual_pins, **proof_pins, **arithmetic_pins,
                             "inverse/receipt.json": fingerprints["inverse"],
                             "protocol.json": fingerprints["protocol"], "auditor": digest(Path(__file__))},
            "sources": 218547, "coefficient_batches": 720, "phase_rays": 4,
            "real_dimensions": 4740, "strict_mixed_terms_in_contraction": 11231430,
            "actual_wall_seconds": actual["wall_seconds"], "rows": rows,
            "measured_passes": sum(row["measured_conditional_pass"] for row in rows),
            "analytic_design_passes": sum(row["analytic_design_conditional_pass"] for row in rows),
            "bound_comparison_note": "Each method supplies a distinct upper enclosure. Ordering is diagnostic.",
            "historical_source_forward_error_certified": False, "may_start_formal_52": False, **HOLDS}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = audit(args.directory, args.protocol)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
