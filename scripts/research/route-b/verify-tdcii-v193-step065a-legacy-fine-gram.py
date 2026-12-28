#!/usr/bin/env python3
"""Independently reduce historical Triangle and fine Gram admission witnesses."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

PLAN = Path("configs/research/route-b/v193-step065a/legacy-origin-fine-gram.json")
PREVIOUS = Path("results/research/route-b/v193-step065a-direct-ray-recovery")
S = Path("scripts/research/route-b")
NAMES = ("first", "second")
TOTAL, BUDGET = 1e-10, 2e-11


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_seals(record, plan):
    for key in ("sealed_streams", "legacy_sampling", "new_observation_draws",
                "held_out_physical_confirmation_opened", "original_sha256_gate_passed"):
        require(record[key] == plan[key], f"Changed scope flag {key}")
    require(record.get("formal_52_started", False) is False, "52 run started")


def historic(root, plan):
    reg_path = root / "triangle-replay-registration.json"
    first_path, second_path = (root / f"triangle-matched-{suffix}.json"
                               for suffix in ("replay", "repeat"))
    reg = read(reg_path)
    source_sha = sha(S / "audit-tdcii-v193-step065a-triangle-matched-replay.py")
    require(reg["inputs"][PLAN.as_posix()] == sha(PLAN)
            and reg["runner_sha256"] == source_sha
            and reg["total_relative_gate"] == TOTAL and reg["unchanged_cholesky_budget"] == BUDGET
            and all(sha(Path(path)) == pin for path, pin in reg["inputs"].items()),
            "Triangle preregistration or input changed")
    summaries, files = [], []
    for path in (first_path, second_path):
        row = read(path)
        check_seals(row, plan)
        require(row["protocol_sha256"] == sha(reg_path) and row["runner_sha256"] == source_sha
                and row["total_relative_gate"] == TOTAL
                and row["known_answer_binary64_decoder_verified"], "Historical Triangle lineage mismatch")
        run, roster = {}, {}
        for b in row["bands"]:
            ordinal = b["band"]
            frozen = reg["bands"][str(ordinal)]
            require(frozen["batch_count"] == b["batch_count"] == len(b["batch_rows"])
                    and frozen["source_count"] == b["source_count"]
                    and frozen["weak_coordinates"] == b["registered_weak_coordinates"] == len(b["weak_rows"]),
                    "A historical band denominator changed")
            for x in b["batch_rows"]:
                require(x["file"] not in roster and x["triangle_sha256_matches_archive"] == (
                    x["triangle_payload_sha256"] == x["archive_original_sha256"]), "Bad batch flag")
                roster[x["file"]] = x
            require(len(b["control_batches"]) == 3 and all(
                c["triangle_payload_sha256"] == c["archive_original_sha256"]
                and c["triangle_to_original"]["coefficient_element_differences"] == 0
                and c["triangle_to_original_packed_power"]["failures"] == 0 for c in b["control_batches"]),
                "Matched control coefficients differ")
            run[str(ordinal)] = {
                "batch_count": b["batch_count"], "source_count": b["source_count"],
                "weak_coordinates": b["registered_weak_coordinates"],
                "available_original_batches": b["original_payloads_available"],
                "available_sha_matches": b["replay_archive_matches_available"],
                "whole_stream_sha_matches": b["historical_stream_hash_matches"], "metrics": b["summary"],
            }
        require(len(roster) == 401 and set(run) == {"0", "1"}, "Incomplete Triangle support")
        summaries.append({"receipt_sha256": sha(path), "wall_seconds": row["runtime_seconds"], "bands": run})
        files.append(roster)
    require(set(files[0]) == set(files[1]), "Different replay manifests")
    selected = {f"coefficients/batch-{n:04d}.npz"
                for ordinals in plan["historical_scope"]["frozen_controls"].values() for n in ordinals}
    durable = read(root / "triangle-durable-witnesses.json")
    check_seals(durable, plan)
    require(durable["execution_registration_sha256"] == sha(reg_path)
            and durable["first_replay_sha256"] == sha(first_path)
            and durable["second_replay_sha256"] == sha(second_path)
            and durable["no_witness_promoted_to_source_bank"], "Durable witnesses not bound")
    matched = [{f for f, x in run.items() if not x["archive_original_available"]
                and x["triangle_sha256_matches_archive"]} for run in files]
    repeated = sum(files[0][f]["triangle_payload_sha256"] == files[1][f]["triangle_payload_sha256"]
                   for f in files[0])
    require(durable["controls_matching_both_runs"] == len(selected)
            and {r["file"] for r in durable["batches"] if r["is_frozen_matched_control"]
                 and r["matched_archive_both_runs"]} == {Path(f).name for f in selected}
            and durable["formerly_missing_matching_both_runs"] == len(matched[0] & matched[1])
            and durable["ever_matched_missing"] == len(matched[0] | matched[1])
            and {r["file"] for r in durable["batches"] if not r["is_frozen_matched_control"]
                 and r["matched_archive_both_runs"]} == {Path(f).name for f in matched[0] & matched[1]}
            and durable["matched_files_durable_writes"] == 2 * len(selected) + sum(map(len, matched))
            and durable["triangle_payload_sha_exact_repeats"] == repeated,
            "Incorrect regeneration and durable write counts")
    for name, receipt, path in zip(NAMES, summaries, (first_path, second_path), strict=True):
        proof_path = root / f"independent-triangle-{name}.json"
        proof = read(proof_path)
        check_seals(proof, plan)
        require(proof["runner_sha256"] == sha(S / "verify-tdcii-v193-step065a-legacy-controls.py")
                and proof["archived_weak_coordinates_reproduced"] == 222
                and proof["fresh_triangle_replay"]["triangle_receipt_sha256"] == sha(path)
                and proof["fresh_triangle_replay"]["matched_control_count"] == 6,
                "Independent Triangle evidence is incomplete")
        independent = {str(b["band"]): b["metrics"] for b in proof["fresh_triangle_replay"]["bands"]}
        for band, numbers in receipt["bands"].items():
            for label, stats in numbers["metrics"].items():
                require(independent[band][label]["failures"] == stats["failures"]
                        and abs(independent[band][label]["signed_at_maximum"])
                        == stats["maximum_absolute_relative"], "Dyadic error mismatch")
        receipt["independent_receipt_sha256"] = sha(proof_path)
    final_proof = root / "independent-triangle-repeat.json"
    repetition = read(final_proof)
    check_seals(repetition, plan)
    require(repetition["runner_sha256"] == sha(S / "verify-tdcii-v193-step065a-triangle-repeat.py")
            and repetition["durable_witness_receipt_sha256"] == sha(root / "triangle-durable-witnesses.json")
            and repetition["independent_first_control_receipt_sha256"] == summaries[0]["independent_receipt_sha256"]
            and repetition["independent_second_control_receipt_sha256"] == summaries[1]["independent_receipt_sha256"]
            and repetition["verified_durable_file_count"] == durable["matched_files_durable_writes"]
            and repetition["same_bytes_both_triangle_renders"] == repeated
            and set(repetition["matched_missing_intersection"]) == {Path(f).name for f in matched[0] & matched[1]}
            and set(repetition["matched_missing_union"]) == {Path(f).name for f in matched[0] | matched[1]}
            and repetition["no_witness_promoted_to_source_bank"], "Independent durable SHA proof differs")
    return {
        "independent_durable_receipt_sha256": sha(final_proof),
        "executions": dict(zip(NAMES, summaries, strict=True)),
        "payload_sha_repeats": repeated, "payloads_per_replay": len(files[0]),
        "durable_original_sha_witness_writes": durable["matched_files_durable_writes"],
        "frozen_controls_matching_both": sorted(selected),
        "formerly_missing_sha_matches_by_run": [sorted(v) for v in matched],
        "formerly_missing_sha_matches_both": sorted(matched[0] & matched[1]),
        "durability_receipt_sha256": sha(root / "triangle-durable-witnesses.json"),
    }


def fine(root, plan):
    gram_path, cells_path = root / "fine-gram-a.json", root / "fine-gram-exact-cells.json"
    endpoint_path = root / "a-012-A-fine-gram-direction.json"
    gram, cells, endpoint = map(read, (gram_path, cells_path, endpoint_path))
    for record in (gram, cells, endpoint):
        check_seals(record, plan)
    gram_reg_path, gram_known_path = root / "fine-gram-registration.json", root / "fine-gram-known-answer.json"
    gram_reg, known = read(gram_reg_path), read(gram_known_path)
    orig = read(PREVIOUS / "recovered-gram-a.json")
    require(gram["registration_sha256"] == sha(gram_reg_path)
            and gram_reg["known_answer_sha256"] == sha(gram_known_path)
            and gram["known_answer"] == known["known_answer"] and gram["known_answer"]["passed"]
            and gram["runner_sha256"] == gram_reg["runner_sha256"] == known["runner_sha256"]
            == sha(S / "audit-tdcii-v193-step065a-fine-gram.py")
            and gram["shared_protocol_sha256"] == gram_reg["shared_protocol_sha256"] == sha(PLAN)
            and gram_reg["previous_gram_a_sha256"] == sha(PREVIOUS / "recovered-gram-a.json")
            and gram["bank_manifest_sha256"] == orig["bank_manifest_sha256"]
            and gram["sources"] == orig["sources"] == 218547 and gram["batches"] == orig["batches"] == 720
            and gram["historical_sha_matches"] == orig["historical_sha_matches"] == {"coefficient_files": 606, "moments": 3},
            "Fine Gram evidence is not bound to identical source data")
    radius_factors = []
    for i, (new, old) in enumerate(zip(gram["bands"], orig["bands"], strict=True)):
        factor = old["accumulation_radius_frobenius_upper"] / new["accumulation_radius_frobenius_upper"]
        require(new["band"] == old["band"] == i and new["stored_plane_sha256"] == old["stored_plane_sha256"]
                and new["previous_bundle_sha256"] == old["bundle_sha256"] and new["disjoint_gram_cells"] == 0
                and new["sources"] == old["sources"] and new["batches"] == old["batches"]
                and factor == new["old_to_fine_radius_ratio"] and factor > 1, "Bad fine Gram band comparison")
        radius_factors.append(factor)
    require(len(radius_factors) == 7 and cells["cells_checked"] == 333
            and cells["all_old_and_fine_cells_contain_exact_value"]
            and cells["fine_gram_sha256"] == sha(gram_path)
            and cells["baseline_gram_sha256"] == sha(PREVIOUS / "recovered-gram-a.json")
            and cells["registration_sha256"] == sha(root / "fine-cells-registration.json")
            and cells["runner_sha256"] == sha(S / "verify-tdcii-v193-step065a-fine-gram-cells.py")
            and sum(b["selected_diagonals"] for b in cells["bands"]) == 273
            and sum(b["selected_off_diagonals"] for b in cells["bands"]) == 60
            and all(x["both_contain"] for b in cells["bands"] for x in b["cells"]),
            "Exact independent cell audit missing")
    endpoint_reg = root / "endpoint-registration.json"
    reg = read(endpoint_reg)
    prior = read(PREVIOUS / "priority-a-012-A.json")
    require(endpoint["center"] == "a-012" and endpoint["bank"] == "A"
            and endpoint["protocol_sha256"] == sha(PLAN) == reg["protocol_sha256"]
            and endpoint["registration_sha256"] == sha(endpoint_reg)
            and endpoint["runner_sha256"] == reg["runner_sha256"]
            == sha(S / "replay-tdcii-v193-step065a-fine-gram-direction.py")
            and reg["fine_gram_receipt_sha256"] == sha(gram_path)
            and reg["fine_gram_registration_sha256"] == sha(gram_reg_path)
            and reg["fine_gram_known_answer_sha256"] == sha(gram_known_path)
            and endpoint["old_and_fine_factor_bytes_equal"]
            and endpoint["represented_weights"] == prior["represented_weights"]
            and endpoint["stationary_sha256"] == prior["stationary_sha256"]
            and endpoint["original_total_relative_gate"] == TOTAL and endpoint["original_whitening_allocation"] == BUDGET,
            "Endpoint comparison changed observation, scale, target or threshold")
    a, b = endpoint["original_gram"], endpoint["fine_gram"]
    for field in ("factor_representation_sha256", "scale_sha256", "bank_manifest_sha256",
                  "represented_inverse_residual_frobenius"):
        require(a[field] == b[field] == prior["banks"]["A"][field], "Changed covariance coordinate chart")
    require(a["gram_receipt_sha256"] == sha(PREVIOUS / "recovered-gram-a.json")
            and b["gram_receipt_sha256"] == sha(gram_path)
            and set(endpoint["comparison"]) == {"factor_only", "combined"}, "Wrong Gram targets")
    stats = {}
    for target in ("factor_only", "combined"):
        comparison = endpoint["comparison"][target]
        old, new = (x["local_endpoint_enclosures"][target] for x in (a, b))
        require(old == prior["banks"]["A"]["local_endpoint_enclosures"][target]
                and (old == new or target == "combined")
                and len(new["endpoints"]) == 6 and new["signed_ray_projection_count"] == 24
                and new["source_count"] == 218547 and new["coefficient_batch_count"] == 720
                and new["phase_rays_each_source"] == 4, "Changed direction endpoints or factor-only control")
        bounds = {}
        for label, item in comparison["endpoint_comparisons"].items():
            u, v = item["previous"], item["fine"]
            p, q = (z["conditional_whitening_upper_over_q_lower"] for z in (u, v))
            require(u == old["endpoints"][label]["direction"] and v == new["endpoints"][label]["direction"]
                    and u["positive_q_lower"] == v["positive_q_lower"] > 0
                    and all(math.isfinite(x) and x >= 0 for x in (p, q))
                    and (p <= BUDGET) == u["whitening_allocation_passed"]
                    and (q <= BUDGET) == v["whitening_allocation_passed"]
                    and item["upper_ratio_fine_over_old"] == q/p, "Wrong directional endpoint comparison")
            bounds[label] = q
        require(len(bounds) == comparison["tested"] == 6
                and sum(q <= BUDGET for q in bounds.values()) == comparison["fine_passes"],
                "Wrong endpoint denominator or count")
        maximum = max(bounds, key=bounds.get)
        stats[target] = {"tested": 6, "passes": comparison["fine_passes"], "worst_model": maximum,
                         "worst_model_comparison": comparison["endpoint_comparisons"][maximum],
                         "input_radius_after_congruence": comparison["matrix_comparisons"][
                             "input_radius_after_congruence_frobenius"]}
    return {"gram_receipt_sha256": sha(gram_path), "endpoint_receipt_sha256": sha(endpoint_path),
            "verified_exact_cells": 333, "per_band_gram_radius_reduction": radius_factors,
            "direction_endpoints": stats, "wall_seconds": endpoint["wall_seconds"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    plan = read(PLAN)
    require(plan["thresholds"] == {"total_relative": TOTAL, "whitening_relative": BUDGET}
            and all(sha(Path(path)) == pin for path, pin in plan["pinned_files"].items()),
            "Frozen plan pins changed")
    history = historic(args.evidence, plan)
    precision = fine(args.evidence, plan)
    previous = read(PREVIOUS / "decision.json")
    gates = {
        "original_sha256": plan["original_sha256_gate_passed"],
        "historical_coefficient_streams": all(b["whole_stream_sha_matches"]
            for run in history["executions"].values() for b in run["bands"].values()),
        "historical_current_spatial_weak_powers": all(b["metrics"][f"spatial_{side}_vs_forward"]["failures"] == 0
            for run in history["executions"].values() for b in run["bands"].values() for side in "ab"),
        "four_control_coordinate_point_gate": previous["gates"]["all_four_control_points"],
        "fine_gram_direction_whitening": all(x["passes"] == 6 for x in precision["direction_endpoints"].values()),
        "full_absolute_forward_budget": previous["gates"]["full_absolute_forward_budget"],
    }
    with args.out.open("x") as f:
        json.dump({
            "schema": "tdcii-v193-step065a-legacy-fine-gram-decision-v1",
            "protocol_sha256": sha(PLAN), "thresholds": plan["thresholds"],
            "historical_replay": history, "fine_gram_comparison": precision, "gates": gates,
            "may_start_formal_52": all(gates.values()),
            **{k: plan[k] for k in ("original_sha256_gate_passed", "original_rejection_sha256",
                                     "formal_52_started", "new_observation_draws",
                                     "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")},
        }, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
