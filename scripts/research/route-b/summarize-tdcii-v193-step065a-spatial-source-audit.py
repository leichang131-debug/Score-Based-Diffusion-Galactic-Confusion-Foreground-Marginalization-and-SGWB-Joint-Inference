#!/usr/bin/env python3
"""Independently check the physical partition source membership and oracle coverage."""
import argparse
from hashlib import file_digest
import itertools
import json
from pathlib import Path

import numpy as np


REPO = Path("results/research/route-b")
POLICY = Path("configs/research/route-b/v193-step065a/spatial-whitening-recheck.json")
ARCHIVE = REPO / "v193-step063" / "source-bank.json"
LEGACY_CHECK = REPO / "v193-step065a-rebuilt-equivalence" / "independent-coefficients.json"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def summarize(root, banks, parents):
    policy = load(POLICY)
    build = policy["spatial_render"]
    archive = load(ARCHIVE)
    legacy = {r["file"]: r for r in load(LEGACY_CHECK)["rows"]}
    replacements = {r["ordinal"] for r in build["replacement_rows"]}
    controls = set(build["matched_control_ordinals"])
    continuation = {r["ordinal"]: r for r in build["prior_spatial_unmodified_replacement_rows"]}
    manifests = [load(bank / "source-bank.json") for bank in banks]
    parent_manifests = []
    for side, parent in zip("ab", parents, strict=True):
        path = parent / "source-bank.json"
        require(digest(path) == policy["frozen_bank_manifests"][side], "Changed precise-delay bank manifest")
        parent_manifests.append(load(path))
    roster_paths = [bank / archive["source_ids_file"]["file"] for bank in banks]
    require(all(digest(path) == archive["source_ids_file"]["sha256"] for path in roster_paths),
            "Frozen catalogue identity book differs")
    roster = np.load(roster_paths[0], allow_pickle=False)
    require(roster.shape == (218547,) and len(np.unique(roster)) == len(roster),
            "Changed catalogue shape or duplicate source IDs")
    source_files = archive["coefficient_files"]
    replayed = set()
    source_sets = {"replacement": set(), "sha_matched_control_only": set(),
                   "prior_unchanged_replacement": set()}
    membership = []
    partition_data = []
    source_observations = []
    for partition in sorted(root.glob("job-*")):
        registration_path = partition / "partition-registration.json"
        result_path = partition / "partition-result.json"
        registration, metrics = load(registration_path), load(result_path)
        require(metrics["registration_sha256"] == digest(registration_path)
                and registration["protocol_sha256"] == metrics["protocol_sha256"] == digest(POLICY)
                and registration["runner_sha256"] == metrics["runner_sha256"]
                and registration["spatial_node_sha256"] == metrics["spatial_node_sha256"],
                "Invalid partition receipts")
        require(set(registration["ordinals"]).isdisjoint(replayed), "Partition overlap")
        partition_data.append({"partition": partition.name, "registration_sha256": digest(registration_path),
                               "result_sha256": digest(result_path), "wall_seconds": metrics["wall_seconds"],
                               "spatial_nodes_sha256": metrics["spatial_node_sha256"],
                               "source_sha256": registration["source_sha256"]})
        expected_ordinals=set(registration["ordinals"])
        for rec in metrics["rows"] + metrics["control_rows"]:
            ordinal = rec["ordinal"]
            archived = source_files[ordinal]
            key = "replacement" if ordinal in replacements else "sha_matched_control_only"
            require(ordinal in expected_ordinals and (ordinal in replacements or ordinal in controls)
                    and key == rec["role"] and rec["file"] == archived["file"],
                    "Changed partition assignments")
            expected_ordinals.remove(ordinal)
            replayed.add(ordinal)
            source_paths = tuple(partition / f"producer-{side}" / rec["file"] for side in "ab")
            for side, path in zip("ab", source_paths, strict=True):
                require(digest(path) == rec[f"stable_{side}_sha256"], "Changed endpoint payload")
            with np.load(source_paths[0], allow_pickle=False) as a, np.load(source_paths[1], allow_pickle=False) as b:
                fields = ("columns", "source_rows", "source_ids")
                require(all(np.array_equal(a[k], b[k]) for k in fields), "Path-specific source membership")
                rows, ids = a["source_rows"], a["source_ids"]
                require(len(ids) == archived["count"] == rec["source_count"] and len(np.unique(ids)) == len(ids)
                        and np.array_equal(ids, roster[rows]), "Changed roster membership")
                resolved_ids = set(map(int, ids))
                require(source_sets[key].isdisjoint(resolved_ids), "Cross-batch source overlap")
                source_sets[key].update(resolved_ids)
                want = {int(ids[0]), int(ids[-1])}
            previous_worst = None
            if key == "replacement" and not legacy[rec["file"]]["raw_gate_passed"]:
                previous_worst = int(legacy[rec["file"]]["worst_source_id"])
                require(previous_worst in resolved_ids, "Prior worst source moved")
                want.add(previous_worst)
            expected = set(itertools.product(want, (1, 2), ("A", "B")))
            actual = {(x["source_id"], x["day"], x["geometry"]) for x in rec["scalar_reference_controls"]}
            require(actual == expected and len(actual) == len(rec["scalar_reference_controls"]),
                    "Changed scalar-control denominator")
            if previous_worst is not None:
                source_observations.append({"ordinal": ordinal, "source_id": previous_worst,
                                            "scalar_comparisons": 4, "status": "rebuilt_and_checked_in_this_run"})
            membership.append(rec)
        require(not expected_ordinals, "Incomplete partition coverage")
    require(replayed == replacements | controls and len({p["spatial_nodes_sha256"] for p in partition_data}) == 1,
            "Incomplete frozen batches or inconsistent spatial snapshots")
    unchanged = []
    for ordinal, saved in continuation.items():
        archived = source_files[ordinal]
        require(saved == {**archived, "ordinal": ordinal}, "Changed archived carried-batch registration")
        name = saved["file"]
        payloads = [bank/name for bank in banks]
        rebuilt_pins = []
        for payload, parent, manifest, parent_manifest in zip(payloads, parents, manifests, parent_manifests, strict=True):
            pin = parent_manifest["coefficient_files"][ordinal]["sha256"]
            require(pin == manifest["coefficient_files"][ordinal]["sha256"]
                    == digest(payload) == digest(parent/name),
                    "Carried batch differs from frozen precise-delay parent")
            rebuilt_pins.append(pin)
        previous_worst = legacy[name]["worst_source_id"]
        with np.load(payloads[0], allow_pickle=False) as a, np.load(payloads[1], allow_pickle=False) as b:
            keys = ("columns", "source_rows", "source_ids")
            require(all(np.array_equal(a[k], b[k]) for k in keys), "Carried paths have different membership")
            ids = a["source_ids"]
            require(np.array_equal(ids, roster[a["source_rows"]])
                    and len(ids) == saved["count"] == len(set(ids))
                    and np.count_nonzero(ids == previous_worst) == 1,
                    "Changed carried source membership or prior worst")
            resolved_ids = set(map(int, ids))
        key = "prior_unchanged_replacement"
        require(source_sets[key].isdisjoint(resolved_ids), "Duplicate carried source IDs")
        source_sets[key].update(resolved_ids)
        unchanged.append({"ordinal": ordinal, "source_count": saved["count"],
                          "precise_delay_parent_sha256_a_b": rebuilt_pins,
                          "original_archived_sha256": saved["sha256"],
                          "previous_max_discrepancy_source_id": previous_worst,
                          "previous_failed_batch": not legacy[name]["raw_gate_passed"],
                          "status": "prior_rebuilt_payload_carried_exactly_no_new_scalar_check"})
    require(len(unchanged) == 3 and len(source_observations) == 19, "Changed historical comparison count")
    require(all(a.isdisjoint(b) for a,b in itertools.combinations(source_sets.values(), 2)),
            "Cross-stratum source-ID overlap")
    band_rows = []
    for band, category in itertools.product((0, 1), ("replacement", "sha_matched_control_only")):
        rows = [r for r in membership if r["band_index"] == band and r["role"] == category]
        band_rows.append({"band": band, "role": category, "batches": len(rows),
                          "sources": sum(r["source_count"] for r in rows),
                          "max_between_path_source_relative": max(r["max_geometry_difference_joint_relative"] for r in rows),
                          "between_path_source_failures": sum(r["geometry_source_failures"] for r in rows),
                          "scalar_cmp_count": sum(len(r["scalar_reference_controls"]) for r in rows),
                          "scalar_mp100_max_relative": max(r["scalar_mp100_max_relative"] for r in rows),
                          "scalar_mp70_vs_mp100_max_relative": max(
                              x["mp_70_vs_100_relative_binary64_projection"] for r in rows
                              for x in r["scalar_reference_controls"]),
                          "parent_delta_rel_by_path": [max(r["same_geometry_vs_previous_max"][i] for r in rows) for i in range(2)],
                          "parent_delta_failures_by_path": [sum(r["same_geometry_vs_previous_count_above_gate"][i] for r in rows) for i in range(2)]})
    return {"schema": "tdcii-v193-step065a-spatial-physical-summary-v1",
            "verifier_sha256": digest(Path(__file__)), "protocol_sha256": digest(POLICY),
            "source_roster_sha256": digest(roster_paths[0]), "previous_coeff_check_sha256": digest(LEGACY_CHECK),
            "shards": partition_data,
            "registry_exhaustive": True, "source_sets_pairwise_disjoint": True,
            "partition_packed_path_metadata_equal": True, "source_membership_both_paths_matches_frozen_roster": True,
            "distinct_roster_ids_by_role": {k: len(v) for k, v in source_sets.items()},
            "replacement_and_control_scalar_results": band_rows,
            "prior_discrepancy_failures_with_fresh_scalar_checks": sorted(source_observations, key=lambda x:x["ordinal"]),
            "unchanged_previously_rebuilt_batches": unchanged,
            "dyadic_known_answer_first_attempt": {
                "status": "fail_closed_for_zero_width_mock_interval",
                "fixture_endpoint": 4096, "day": 2,
                "affected_geometry_path": "B", "term_index_zero_based": 18, "node_index_zero_based": 6,
                "packed_scalar_indices_zero_based": [9, 12],
                "signed_independent_100_digit_rounding_above_exact_interval_max_abs": 1.82877982605164e-99,
                "second_fixture_endpoint": 4099,
                "frozen_physical_implementation_or_gate_changed": False},
            "original_sha256_gate_passed": False, "new_observation_draws": 0,
            "held_out_physical_confirmation_opened": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-parent", type=Path, required=True)
    parser.add_argument("--spatial-banks", type=Path, nargs=2, metavar=("A", "B"), required=True)
    parser.add_argument("--precise-delay-banks", type=Path, nargs=2, metavar=("A", "B"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = summarize(args.partition_parent, args.spatial_banks, args.precise_delay_banks)
    with args.out.open("x") as handle:
        json.dump(out, handle, indent=2)
        handle.write("\n")
