#!/usr/bin/env python3
"""Recompute v1.7 descriptive statistics from pinned archived quantiles.

Read-only with respect to the repository. This does not rerun chains or
independently certify convergence; it verifies document statistics against
the archived quantiles and the paired-summary calculation.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

DEFAULT_REPO = Path(__file__).resolve().parents[3]
REVISION = "561599ca946fde1052487002d4852a5bd43e9743"
FILES = {
    "ledger": "results/research/route-b/p66-tdcii-first-fit/slot-outcomes.json",
    "paired": "results/research/route-b/p66-tdcii-first-fit/paired-status.json",
    "matrix": "configs/research/route-b/tdcii-p6-matrix.json",
}


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError((a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(DEFAULT_REPO))
    parser.add_argument("--output", type=Path, default=Path("/tmp/v17-science-recomputed.json"))
    args = parser.parse_args()
    data, inputs = {}, {}
    for key, relative in FILES.items():
        raw = subprocess.check_output(["git", "show", f"{REVISION}:{relative}"], cwd=args.repo)
        data[key] = json.loads(raw)
        inputs[key] = {
            "path": relative,
            "sha256": sha256(raw).hexdigest(),
            "bytes": len(raw),
            "working_copy_matches_pinned_revision": (args.repo / relative).read_bytes() == raw,
            "root_keys": list(data[key]),
        }
    ledger, paired, matrix = data["ledger"], data["paired"], data["matrix"]
    parameters = matrix["prior"]["parameter_order"]
    truth = matrix["fixed_registered_points"][1]
    obs_id = "tdcii-p6-gp-development-000001"
    assert len(truth) == len(parameters) == 10
    derived_states = {}
    for slot in ledger["slots"]:
        formal = [x for x in slot["attempts"] if x["stage"] == "formal"]
        state = "passed" if any(x["passed"] for x in formal) else "failed" if formal else "pending"
        assert state == slot["formal"]
        derived_states[slot["key"]] = state
    counts = Counter(derived_states.values())
    for state in ("passed", "failed", "pending"):
        assert counts[state] == ledger[f"formal_{state}"] == paired[f"formal_{state}"]
    first_pair_states = {k: v for k, v in derived_states.items() if k.startswith(obs_id + "/")}
    core = {k: v for k, v in first_pair_states.items() if k.rsplit("/", 1)[1] in ("A-matched", "B-linear")}
    assert len(core) == 4
    results = {}
    source_attempts = {}
    for method in ("A-matched", "B-linear"):
        slot = next(x for x in ledger["slots"] if x["key"] == f"{obs_id}/P/{method}")
        accepted = [x for x in slot["attempts"] if x["stage"] == "formal" and x["passed"]]
        assert len(accepted) == 1, "Document comparison must not silently select among multiple accepted attempts"
        attempt = accepted[0]
        quantiles = attempt["quantiles"]
        assert len(quantiles) == 5 and all(len(row) == 10 for row in quantiles)
        source_attempts[method] = {
            "checkpoint_sha256": attempt["checkpoint_sha256"],
            "audit_sha256": attempt["audit_sha256"],
            "proposal_sha256": attempt["proposal_sha256"],
            "stage": attempt["stage"],
            "steps_per_chain": attempt["steps"],
            "wall_seconds": attempt["wall_seconds"],
            "attempt_keys": list(attempt),
        }
        rows = {}
        for i, name in enumerate(parameters):
            vals = [q[i] for q in quantiles]
            assert vals == sorted(vals)
            lo, q16, med, q84, hi = vals
            row = {
                "truth": truth[i],
                "median": med,
                "signed_median_error": med - truth[i],
                "absolute_median_error": abs(med - truth[i]),
                "interval_68": [q16, q84],
                "interval_95": [lo, hi],
                "width_68": q84 - q16,
                "width_95": hi - lo,
                "inside_68": q16 <= truth[i] <= q84,
                "inside_95": lo <= truth[i] <= hi,
            }
            for key in ("signed_median_error", "absolute_median_error", "width_68", "width_95"):
                close(row[key], attempt[key][i])
            for key in ("inside_68", "inside_95"):
                assert row[key] == attempt[key][i]
            rows[name] = row
        results[method] = rows
    pair = next(x for x in paired["pairs"] if x["law"] == "P" and x["methods"] == ["A-matched", "B-linear"])
    assert pair["paired_ids"] == [obs_id] and pair["valid_pairs"] == 1
    for name in parameters:
        a, b, recorded = results["A-matched"][name], results["B-linear"][name], pair["parameters"][name]
        for output_key, row_key in (("median_shift_delta", "median"), ("absolute_error_delta", "absolute_median_error"),
                                    ("interval_width_68_delta", "width_68"), ("interval_width_95_delta", "width_95")):
            assert len(recorded[output_key]) == 1
            close(b[row_key] - a[row_key], recorded[output_key][0])
        for level in (68, 95):
            assert recorded[f"included_{level}"] == [int(a[f"inside_{level}"]), int(b[f"inside_{level}"])]
        for actual, recorded_value in zip((a["absolute_median_error"], b["absolute_median_error"]), recorded["rmse"]):
            close(actual, recorded_value)
    primary = paired["primary_parameter_order"]
    output = {
        "schema_version": 1,
        "source_revision": REVISION,
        "scope": "Independent arithmetic recomputation from archived posterior quantiles; not new sampling or an independent convergence certification.",
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": inputs,
        "observed_schema": {
            "slot_keys": list(ledger["slots"][0]),
            "paired_entry_keys": list(pair),
            "paired_parameter_keys": list(pair["parameters"][parameters[0]]),
            "quantile_probabilities": [0.025, 0.16, 0.5, 0.84, 0.975],
            "quantile_shape": [5, 10],
            "parameter_order": parameters,
        },
        "counts_recomputed_from_attempts": dict(counts),
        "planned_slots": len(ledger["slots"]),
        "first_pair_states": first_pair_states,
        "first_pair_core_states": core,
        "first_pair_core_passed": sum(x == "passed" for x in core.values()),
        "first_pair_core_total": len(core),
        "observation_id": obs_id,
        "law": "P",
        "truth": dict(zip(parameters, truth)),
        "source_attempts": source_attempts,
        "primary_parameter_order": primary,
        "primary_results": {method: {p: rows[p] for p in primary} for method, rows in results.items()},
        "all_ten_parameter_results": results,
        "b_linear_95_exclusions": {p: results["B-linear"][p] for p in parameters if not results["B-linear"][p]["inside_95"]},
        "comparisons": {
            "valid_pairs": pair["valid_pairs"],
            "planned_pairs": pair["planned_pairs"],
            "primary_95_inclusion_counts": {method: sum(rows[p]["inside_95"] for p in primary) for method, rows in results.items()},
            "sw_amplitude_95_widths": [results[m]["log_Omega_0"]["width_95"] for m in ("A-matched", "B-linear")],
            "note": "Four correlated parameters on one observation are not independent coverage trials.",
        },
        "all_archived_summaries_agree": True,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "counts": dict(counts), "core": output["first_pair_core_passed"],
                      "primary_inclusion_counts": output["comparisons"]["primary_95_inclusion_counts"]}))


if __name__ == "__main__":
    main()
