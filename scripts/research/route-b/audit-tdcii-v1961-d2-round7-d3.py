#!/usr/bin/env python3
"""Verify D3 prerequisite material from opened development A, without reading any holdout."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

RESULT = Path("results/research/route-b")
PREVIOUS = RESULT / "v1961-first-parallel"
CONFIG = Path("configs/research/route-b")
NUMERICAL = RESULT / "v193-step065a-development-reference"
LABELS = RESULT / "v196-first-parallel/capacity"
HANDOFF = RESULT / "v195-step065a-a800-handoff/final/numerical-handoff.json"
REGISTRY = RESULT / "v193-step065a/development-a-registry.json"
INVENTORY = NUMERICAL / "inventory-52-preflight.json"
ROLE_NAMES = ("fit", "selection", "independent_retest")
BLOCK_SIGNALS = ("source_phase", "stationary_innovation", "matched_gaussian", "block_pair")
PAIR_SIGNALS = ("G", "P", "pair")
SEED_ROLES = ("random_phase", "stationary", "matched_foreground")
STATIC_SHARING = ("catalogue_response", "window", "model_coordinates")
GATES = ("full_065a_3_and_4_signed", "independent_synthetic_candidate_confirmed",
         "256_matching_axis_labels_and_joint_certificate", "disjoint_fit_selection_retest_manifest")
SUB_PIN = "6fc74cbf6dcd0e405e824e93dea1e297e103599aba037bc38f7cc77a6c25a14a"
PARENT_PIN = "af19d7342cdf602a26038b8224b670024c6e99a3c6e4121b6be5c1747629c1a7"
REPLAY_PIN = "6cf7c0ea2f84718204ce53e9aa93e44752f9bdaacbde800f917b3012e5aada73"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def check_sha(value):
    require(isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value), "Missing or invalid fingerprint")
    return value


def check_manifest(plan, *, allow_pending, allow_synthetic):
    require(plan["schema"] == "tdcii-d3-role-inventory-v1", "Unknown inventory schema")
    require(plan["shared_static"] == list(STATIC_SHARING) and plan["stochastic_exceptions"] == [],
            "Unexpected sharing policy")
    require(not plan["physical_training_started"] and not plan["opened_retained_material"],
            "Incompatible execution state")
    scope = plan["scope"]
    require(scope == "opened_development_a" or (allow_synthetic and scope == "synthetic_known_answer"),
            "Material outside authorized open scope")
    role_count = Counter()
    whole = {kind: set() for kind in ("center", "theta", "raw_pair", "source_phase", "stationary_innovation",
                                      "matched_gaussian", "block_pair", "G", "P", "pair", "random_key")}
    distinct_observations = set()

    def once(kind, key):
        require(key not in whole[kind], f"Duplicate {kind} identity")
        whole[kind].add(key)

    for center in plan["centers"]:
        require(center["scope"] == scope, "Unexpected center scope")
        role = center["role"]
        require((allow_pending and role is None) or role in ROLE_NAMES, "Missing or invalid split role")
        require(scope != "opened_development_a" or role != "independent_retest",
                "Opened development A cannot be assigned independent retest")
        role_count[role] += 1
        once("center", center["id"])
        for key in ("theta", "raw_pair"):
            once(key, check_sha(center[key]))
        pairs = center["pairs"]
        require(bool(pairs), "Missing paired realizations")
        covered = []
        for block in center["blocks"]:
            first, stop = block["first"], block["stop"]
            require(isinstance(first, int) and isinstance(stop, int) and 0 <= first < stop <= len(pairs),
                    "Invalid draw-block interval")
            covered.extend(range(first, stop))
            for field in BLOCK_SIGNALS:
                once(field, check_sha(block[field]))
        require(covered == list(range(len(pairs))), "Missing, reordered or overlapping draw blocks")
        for index, pair in enumerate(pairs):
            require(index == pair["index"], "Missing or reordered draw")
            for field in PAIR_SIGNALS:
                once(field, check_sha(pair[field]))
                if field != "pair":
                    require(pair[field] not in distinct_observations, "Duplicate observation across laws")
                    distinct_observations.add(pair[field])
            keys = pair["seed_keys"]
            require(set(keys) == set(SEED_ROLES), "Missing phase/instrument/G seed key")
            for role, key in keys.items():
                require(isinstance(key, list) and len(key) == 4 and all(type(n) is int and n >= 0 for n in key)
                        and key[3] == index, "Invalid registered seed key")
                once("random_key", tuple(key))
    require(bool(plan["centers"]), "Empty split")
    require(allow_pending or all(role_count[k] for k in ROLE_NAMES), "Partial role assignment")
    return {
        "counts": {k: len(v) for k, v in whole.items()},
        "role_counts": {**{k: role_count[k] for k in ROLE_NAMES}, "unassigned": role_count[None]},
        "all_roles_assigned": not role_count[None] and all(role_count[k] for k in ROLE_NAMES),
    }


def inventory(protocol, physical):
    catalog, inventory = read(REGISTRY), read(INVENTORY)
    scope = protocol["scope"]
    roles = physical["physical_runner"]["root_roles"]
    stream = scope["opened_stream"]
    root = physical["physical_runner"]["stream_roots"][stream]
    sealed = ["development_b", "confirmation_a", "confirmation_b"]
    require(catalog["stream"] == stream and catalog["stream_root"] == root and catalog["sealed"] == sealed
            and inventory["registry_sha256"] == digest(REGISTRY)
            and inventory["eligible_unit_inventory_verified"]
            and inventory["sealed_streams"] == sealed
            and not inventory["held_out_physical_confirmation_opened"], "Wrong opened-stream registry")
    require(catalog["draws_per_center"] == scope["pairs_per_center"] == 16
            and len(catalog["centers"]) == len(inventory["jobs"]) == scope["center_count"] == 52,
            "Wrong physical denominator")
    folder = Path(scope["records_from"])
    opened = []
    for ordinal, (registration, job) in enumerate(zip(catalog["centers"], inventory["jobs"], strict=True)):
        ident = f"a-{ordinal:03d}"
        base = folder / f"center-{ordinal:03d}"
        receipt, arrays = base.with_suffix(".json"), base.with_suffix(".npz")
        require(digest(receipt) == job["archived_receipt_sha256"] and digest(arrays) == job["archived_witness_sha256"],
                "Archived development-A bytes changed")
        packet = read(receipt)
        status = packet["custody"]
        require(status["stream"] == stream and status["stream_root"] == root
                and status["registry_sha256"] == inventory["registry_sha256"]
                and status["protocol_sha256"] == digest(CONFIG / "v193-step065a/protocol.json")
                and not status["held_out_physical_confirmation_opened"] and status["legacy_sampling"] == scope["legacy_sampling"],
                "Registered invariants changed")
        require(packet["center"] == registration and registration["id"] == job["id"] == ident
                and registration["ordinal"] == job["ordinal"] == ordinal and registration["layer"] == job["layer"],
                "Wrong center identity or stratum")
        theta = array_sha(registration["theta"])
        require(theta == registration["theta_sha256"] == job["theta_sha256"], "Wrong parameter fingerprint")
        require(packet["witness_file"] == arrays.name and packet["witness_sha256"] == job["archived_witness_sha256"],
                "Receipt points to a different witness")
        with np.load(arrays, allow_pickle=False) as raw:
            data = raw["raw_GP"]
        require(data.shape == (2, 16, 4740) and data.dtype == np.float64
                and np.isfinite(data).all(), "Unexpected raw observation layout")
        pair = array_sha(data.transpose(0, 2, 1))
        require(pair == packet["raw_GP_sha256"] == job["raw_pair_sha256"], "Wrong raw observation fingerprint")
        blocks = []
        require(job["draw_blocks"] == len(packet["draw_blocks"]) == 2, "Wrong draw-block denominator")
        for sub, (first, stop) in zip(packet["draw_blocks"], [(0, 8), (8, 16)], strict=True):
            require(sub["ordinal"] == ordinal and sub["source_count"] == scope["source_count"]
                    and (sub["draw_index_first"], sub["draw_index_stop"]) == (first, stop)
                    and array_sha(data[:, first:stop].transpose(0, 2, 1)) == sub["raw_pair_sha256"],
                    "Wrong draw-block lineage")
            blocks.append({"first": first, "stop": stop, "source_phase": sub["phase_sha256"],
                           "stationary_innovation": sub["stationary_innovations_sha256"],
                           "matched_gaussian": sub["matched_gaussian_coefficient_sha256"],
                           "block_pair": sub["raw_pair_sha256"]})
        pairs = [
            {"index": index, "G": array_sha(data[0, index]), "P": array_sha(data[1, index]),
             "pair": array_sha(data[:, index]),
             "seed_keys": {role: [root, roles[role], ordinal, index] for role in SEED_ROLES}}
            for index in range(16)
        ]
        opened.append({"id": ident, "scope": "opened_development_a", "role": None, "layer": registration["layer"],
                       "theta": theta, "raw_pair": pair, "archive": job["archived_receipt_sha256"],
                       "witness": job["archived_witness_sha256"], "blocks": blocks, "pairs": pairs})
    coverage = Counter(row["layer"] for row in opened)
    require(len(coverage) == 13 and set(coverage.values()) == {4}
            and dict(coverage) == inventory["registered_support"]["layers"], "Wrong layer denominator")
    return {"schema": "tdcii-d3-role-inventory-v1", "scope": "opened_development_a",
            "shared_static": list(STATIC_SHARING), "stochastic_exceptions": [],
            "physical_training_started": False, "opened_retained_material": False,
            "role_policy": {"fit": "pending", "selection": "pending", "independent_retest": "sealed_pending"},
            "centers": opened}


def synthetic():
    def fingerprint(label):
        return hashlib.sha256(label.encode()).hexdigest()

    centers = []
    for index, role in enumerate(ROLE_NAMES):
        tag = f"synthetic-{index}"
        digests = {field: fingerprint(tag+field) for field in (*BLOCK_SIGNALS, *PAIR_SIGNALS, "theta", "raw_pair")}
        centers.append({
            "id": tag, "scope": "synthetic_known_answer", "role": role, "theta": digests["theta"],
            "raw_pair": digests["raw_pair"],
            "blocks": [{"first": 0, "stop": 1, **{k: digests[k] for k in BLOCK_SIGNALS}}],
            "pairs": [{"index": 0, **{k: digests[k] for k in PAIR_SIGNALS},
                       "seed_keys": {r: [101, i, index, 0] for i, r in enumerate(SEED_ROLES, 1)}}],
        })
    return {"schema": "tdcii-d3-role-inventory-v1", "scope": "synthetic_known_answer",
            "shared_static": list(STATIC_SHARING), "stochastic_exceptions": [],
            "physical_training_started": False, "opened_retained_material": False, "centers": centers}


def known_answers():
    accepted = synthetic()
    result = check_manifest(accepted, allow_pending=False, allow_synthetic=True)
    require(result["all_roles_assigned"], "Synthetic split failed to cover all roles")
    rejected = {}
    for test in ("theta", "source_phase", "stationary_innovation", "matched_gaussian", "observation", "pair",
                 "key", "duplicate_center", "overlapping_block", "missing_digest", "opened_data_as_independent",
                 "wrong_scope", "partial_role_assignment", "claimed_training_started"):
        case = deepcopy(accepted)
        left, right = case["centers"][0], case["centers"][2]
        if test == "theta":
            right["theta"] = left["theta"]
        elif test in BLOCK_SIGNALS:
            right["blocks"][0][test] = left["blocks"][0][test]
        elif test == "observation":
            right["pairs"][0]["P"] = left["pairs"][0]["G"]
        elif test == "pair":
            right["pairs"][0]["pair"] = left["pairs"][0]["pair"]
        elif test == "key":
            right["pairs"][0]["seed_keys"]["stationary"] = left["pairs"][0]["seed_keys"]["stationary"][:]
        elif test == "duplicate_center":
            right["id"] = left["id"]
        elif test == "overlapping_block":
            right["blocks"].append(deepcopy(right["blocks"][0]))
            for field in BLOCK_SIGNALS:
                right["blocks"][-1][field] = hashlib.sha256(("alternate-"+field).encode()).hexdigest()
        elif test == "missing_digest":
            right["blocks"][0]["source_phase"] = None
        elif test == "opened_data_as_independent":
            case["scope"] = "opened_development_a"
            for center in case["centers"]:
                center["scope"] = case["scope"]
        elif test == "wrong_scope":
            right["scope"] = "confirmation_a"
        elif test == "partial_role_assignment":
            right["role"] = left["role"]
        elif test == "claimed_training_started":
            case["physical_training_started"] = True
        try:
            check_manifest(case, allow_pending=False, allow_synthetic=True)
        except ValueError as failure:
            rejected[test] = str(failure)
        else:
            raise ValueError(f"Invalid fixture accepted: {test}")
    return {"accepted_known_answer": result, "rejected_cases": rejected, "count_rejected": len(rejected)}


def axis_receipts(parent, manifest, protocol, replay_path, writer):
    scope, limits = protocol["scope"], protocol["numerical"]
    bank_sha = read(INVENTORY)["bank_manifest_sha256"]
    cap = read(LABELS / "protocol.json")
    expected = ("gram", "gram_radius", "trace", "trace_radius", "label", "arithmetic_radius",
                "whitening_radius", "independent_label", "independent_arithmetic_radius",
                "independent_whitening_radius", "passed")
    old_replay = read(PREVIOUS / "moments/split-replay.json")
    replay = read(replay_path)
    require([item["center"] for item in replay["controls"]] == scope["certified_controls"]
            and [item["center"] for item in old_replay["controls"]] == scope["certified_controls"],
            "Replayed a different set of four control charts")
    require(parent["base_git"] == protocol["base"] and cap["bank_manifest_sha256"] == bank_sha
            and cap["shared_axes"] == [scope["groups"], scope["rank_per_group"]]
            and cap["dimension"] == scope["dimension"]
            and cap["total_relative"] == limits["total"] and cap["source_relative"] == limits["source"]
            and cap["arithmetic_relative"] == limits["arithmetic"] and cap["whitening_relative"] == limits["whitening"],
            "Changed chart or error budgets")
    result = []
    atoms = scope["groups"] * scope["rank_per_group"]
    for fresh, previous in zip(replay["controls"], old_replay["controls"], strict=True):
        ident = fresh["center"]
        require({k: fresh[k] for k in fresh if k not in {"wall_s", "cpu_s"}}
                == {k: previous[k] for k in previous if k not in {"wall_s", "cpu_s"}},
                "Full coefficient replay disagrees with previous proof")
        slots = NUMERICAL / "charts" / ident / "A"
        paths = {
            "chart": slots / "chart/chart.json",
            "factor": slots / "factor/receipt.json",
            "inverse": NUMERICAL / "whitening" / ident / "A/combined/inverse/receipt.json",
            "npz": LABELS / f"{ident}-labels.npz",
            "labels": LABELS / f"{ident}-labels.json",
        }
        key = next(row for row in manifest["centers"] if row["id"] == ident)
        packet = read(paths["labels"])
        chart, factor, inverse = (read(paths[k]) for k in ("chart", "factor", "inverse"))
        pins = {k: digest(p) for k, p in paths.items()}
        project = packet["projection_report"]
        require(packet["plan_sha256"] == digest(LABELS / "protocol.json")
                and packet["arithmetic_fallback_sha256"] == digest(LABELS / "arithmetic-fallback.json")
                and packet["whitening_action_sha256"] == digest(LABELS / "whitening-action.json"),
                "Wrong work protocol for axis certificate")
        require(all(e["center"] == ident and e["bank"] == "A" for e in (chart, factor, inverse))
                and packet["center"] == ident and chart["dimension"] == factor["dimension"] == scope["dimension"]
                and array_sha(chart["theta"]) == key["theta"] and chart["bank_manifest_sha256"] == bank_sha,
                "Mismatched theta, bank, centre, dimensions or derived chart")
        require(all(project[k+"_sha256"] == pins[k] for k in ("chart", "factor", "inverse"))
                and factor["chart_receipt_sha256"] == inverse["chart_sha256"] == pins["chart"]
                and inverse["factor_sha256"] == pins["factor"] and inverse["target"] == "combined"
                and bool(factor["known_answer"]["passed"]) and bool(inverse["known_answer"]["passed"])
                and project["axes_sha256"] == chart["array_sha256"]["axes"]
                and project["orthogonality_error_upper"] <= limits["total"]
                and project["independent_projection_count"] == 4096, "Incomplete chart or inverse lineage")
        require(packet["labels"] == packet["passed"] == fresh["label_count"] == atoms
                and fresh["npz_pin"] == packet["npz_sha256"] == pins["npz"]
                and fresh["projection_receipt_equal"] and tuple(fresh["identical_arrays"]) == expected
                and packet["source_count"] == scope["source_count"]
                and packet["coefficient_batches"] == scope["coefficient_batches"]
                and len(project["known_cross_checks"]) == 2 and all(q["overlap"] for q in project["known_cross_checks"]),
                "Incomplete source or label replay")
        with np.load(paths["npz"], allow_pickle=False) as container:
            require(tuple(container.files) == expected, "Unexpected component arrays")
            values = {name: container[name] for name in expected}
        for name, arr in values.items():
            require(arr.shape == ((atoms, atoms) if name in ("gram", "gram_radius") else (atoms,)),
                    "Unexpected label denominator")
            require(np.isfinite(arr).all() and (arr >= 0).all(), f"Nonfinite or negative {name}")
        require(values["passed"].dtype == np.bool_ and values["passed"].all(), "A label certificate failed")
        maximum = Counter()
        for i in range(atoms):
            endpoints = [
                tuple(Fraction(float(values[prefix + k][i])) for k in ("label", "arithmetic_radius", "whitening_radius"))
                for prefix in ("", "independent_")
            ]
            b, a, _ = endpoints[0]
            c, e, _ = endpoints[1]
            require(abs(b-c) <= a+e, "Independent phase and four-ray arithmetic intervals disjoint")
            row = {"center": ident, "group": i // scope["rank_per_group"],
                   "axis": i % scope["rank_per_group"], "ordinal": i, "labels_overlap_before_white": True}
            for method, (value, arithmetic, whitening) in zip(("phase", "four_ray"), endpoints, strict=True):
                lower = value - arithmetic - whitening
                require(lower > 0, "Nonpositive lower endpoint for relative label budget")
                errors = {"arithmetic": arithmetic/lower, "whitening": whitening/lower,
                          "total": (arithmetic+whitening)/lower}
                require(all(radius <= Fraction(str(limits[name])) for name, radius in errors.items()),
                        "Original per-axis error budget exceeded")
                row[method+"_estimate"] = float(value)
                for name, radius in errors.items():
                    column = method+"_"+name+"_relative"
                    row[column] = float(radius)
                    maximum[column] = max(maximum[column], float(radius))
            writer.append(row)
        result.append({"center": ident, "theta_sha256": key["theta"], "bank_manifest_sha256": bank_sha,
                       "axes_sha256": project["axes_sha256"], "pinned_receipts": pins,
                       "axes_certified": atoms, "phase_overlap_before_white": atoms,
                       "sources": packet["source_count"], "batches": packet["coefficient_batches"],
                       "max_relative": dict(maximum), "opened_development_only": True})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--coefficient-replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(digest(args.protocol) == SUB_PIN and digest(args.parent) == PARENT_PIN,
            "Changed parent or D3 subprotocol")
    protocol, parent = read(args.protocol), read(args.parent)
    for name, expected in protocol["inputs_sha256"].items():
        require(digest(Path(name)) == expected, f"Protocol input drift: {name}")
    require(digest(Path("scripts/research/route-b/replay-tdcii-v1961-moments-labels.py")) == REPLAY_PIN,
            "Coefficient replay script changed")
    scope = protocol["scope"]
    before = read(PREVIOUS / "closeout.json")
    require(tuple(before["d3"]) == GATES and tuple(before["d3"].values()) == (True, False, False, False),
            "Previous D3 decision changed")
    handoff = read(HANDOFF)
    require(handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"]
            and handoff["held"]["original_sha256_gate_passed"] is False
            and handoff["coverage"]["joint_directions_in_budget"] == 312
            and handoff["coverage"]["terminal_model_intervals_in_budget"] == 1248
            and len(handoff["model_endpoints"]) == scope["center_count"],
            "Uncertified full numerical handoff")
    physical = read(CONFIG / "v193-step065a/protocol.json")
    manifest = inventory(protocol, physical)
    isolated = check_manifest(manifest, allow_pending=True, allow_synthetic=False)
    fixtures = known_answers()
    require(list(fixtures["rejected_cases"]) == protocol["inventory"]["collision_tests"],
            "Changed isolation negative-test denominator")
    records = []
    receipts = axis_receipts(parent, manifest, protocol, args.coefficient_replay, records)

    args.out.mkdir(parents=True, exist_ok=True)
    ledgers = args.out / "axis-bounds.csv"
    with ledgers.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    write(args.out / "role-inventory.json", manifest)
    write(args.out / "axis-receipts.json", receipts)
    write(args.out / "isolation-audit.json", {"archive_inventory": isolated, "synthetic_checks": fixtures,
                                             "roles_issued": False, "final_isolation_issued": False})
    write(args.out / "decision.json", {"schema": "tdcii-r7-d3-materials-receipt-v1", "parent_sha256": PARENT_PIN,
          "protocol_sha256": SUB_PIN, "runner_sha256": digest(Path(__file__)),
          "coefficient_replay_sha256": digest(args.coefficient_replay),
          "four_controls_passed": len(receipts), "development_axes_certified": len(records),
          "registered_development_A_centers": len(manifest["centers"]), "pairs": scope["pairs_per_center"]*scope["center_count"],
          "pending_axis_coverage_for_registered_A": scope["center_count"]-len(receipts),
          "cohort_cut_issued": False, "final_axis_gate": False, "final_isolation_gate": False,
          "closed_by": ["independent synthetic candidate receipt is independent of this lane",
                        "256 matching axis intervals required for every center in the future registered eligible cut",
                        "formal fit/selection/retest roles and held material identities are not available under this scope"],
          "old_sha_status_preserved": True, "d3_admitted_by_materials": False, "new_physical_draws": 0,
          "streams_sealed": ["development_b", "confirmation_a", "confirmation_b"],
          "legacy_sampling": scope["legacy_sampling"]})


if __name__ == "__main__":
    main()
