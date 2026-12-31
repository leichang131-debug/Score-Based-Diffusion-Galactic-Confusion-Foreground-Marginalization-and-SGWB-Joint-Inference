"""Check frozen C6.1 receipts independently of the cache implementation."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sealed(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def pack(values):
    return np.ascontiguousarray(values, dtype="<f8").tobytes()


def max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def ratio_oracle(theta, observations, state):
    """Recompute using a weighted sum of explicit normal-component ratios."""
    low, high = state["bounds"].T
    standard = 2 * (theta - low) / (high - low) - 1
    hidden = np.tanh(np.dot(standard, state["hidden_in"]) + state["hidden_bias"])
    logits = np.dot(hidden, state["hidden_out"]) + state["output_bias"]
    group, rank = state["axis"].shape[:2]
    weight = np.exp(logits[:group] - np.max(logits[:group]))
    weight /= weight.sum()
    conditional = 1 / (1 + np.exp(-logits[group:])).reshape(group, rank)
    delta = np.nextafter(state["delta_cap"].item(), 0.) * np.power(conditional, 0.25)
    mixing = state["lam"].item()
    values = []
    for obs in observations:
        group_log = []
        for i, directions in enumerate(state["axis"]):
            projections = np.dot(directions, obs)
            displacement = delta[i]
            var = 1 - np.square(displacement)
            log_plus = -.5 * (np.square(projections - displacement) / var -
                              np.square(projections) + np.log(var))
            log_minus = -.5 * (np.square(projections + displacement) / var -
                               np.square(projections) + np.log(var))
            group_log.append(math.fsum(np.logaddexp(log_plus, log_minus) - math.log(2)))
        values.append(math.log1p(mixing * math.fsum(
            p * math.expm1(value) for p, value in zip(weight, group_log, strict=True))))
    return values


def load_models(root, seeds):
    loc = root / "results/research/route-b/v193-step064"
    manifest = read(loc / "training-receipt.json")
    with np.load(loc / "frames.npz", allow_pickle=False) as af:
        axes = af["f395-0__axis"]
    models = []
    for seed in seeds:
        name = manifest["windows"]["f395-0"]["runs"][seed]["arms"]["B"]["model_file"]
        with np.load(loc / name, allow_pickle=False) as f:
            models.append(dict(f, axis=axes))
    return models


def check_scalar(theta, densities, white, models):
    check(white.shape == (2, 4740) and np.isfinite(white).all(), "Malformed white vector")
    check(hashlib.sha256(pack(white)).hexdigest() == densities["whitened_key"],
          "White vector disagrees with receipt fingerprint")
    eps = 1e-9
    quad = [math.fsum(float(x*x) for x in vec) for vec in white]
    normalizer = 4740 * math.log(2 * math.pi)
    jacobian = 1580 * math.log(6.)
    logdet = densities["logdet"]
    gaussian = [-.5 * (normalizer + logdet + q) + jacobian for q in quad]
    d = max_diff(gaussian, densities["D"])
    q = max_diff(quad, densities["quad"])
    check(max(d, q) <= eps, "Independent scalar reduction failed")
    rho = [ratio_oracle(theta, white, model) for model in models]
    r = max_diff(rho, densities["rho"])
    b = max_diff(np.add(rho, gaussian), densities["B"])
    check(max(r, b) <= eps, "Independent grouped log density disagrees")
    return {"quadratic": q, "D": d, "rho": r, "B": b}


def protocol_points(root, plan):
    points = {}
    with np.load(root / "results/research/route-b/v193-step062/solver-witness.npz",
                 allow_pickle=False) as a:
        old = a["theta"]
        for tag, description in plan["known_answer_points"].items():
            theta = old[description["archive_row"]].copy()
            for index in (description.get("copy_background_indices_from_anchor", []) +
                          description.get("copy_shape_indices_from_anchor", [])):
                theta[index] = old[0, index]
            points[tag] = theta
    return points


def expectation_keys(mode, theta):
    if mode == "combined":
        return {"AST_SW": pack(theta[6:]).hex()}
    return {"AST": pack(theta[[7]]).hex(), "SW": pack(theta[[9]]).hex()}


def verify(protocol, continuous, resumed, root):
    plan = read(protocol)
    check(plan["inputs_only_no_draws"], "Missing scope boundary")
    for relative, expected in plan["pinned_repo_inputs_sha256"].items():
        check(digest(root / relative) == expected, f"Wrong frozen input: {relative}")
    a, b = [read(folder / "run.json") for folder in (continuous, resumed)]
    check(a["scope"] == b["scope"] and a["scope"]["protocol"] == digest(protocol),
          "Mismatched replay context")
    check(a["direct"] == b["direct"], "Direct evidence changed on replay")
    check(a["run_kind"] == "continuous" and b["run_kind"] == "resumed_new_process",
          "Incorrect replay order")
    points = protocol_points(root, plan)
    models = load_models(root, plan["seeds"])
    a_white, b_white = [np.load(folder / "white.npz", allow_pickle=False)
                        for folder in (continuous, resumed)]
    abs_gate = plan["acceptance"]["full_direct_reference_absolute_nat_max"]
    pair_gate = plan["acceptance"]["strict_reference_pair_nat_max"]
    algebra_gate = plan["acceptance"]["algebra_relative_max"]
    zero_gate = plan["acceptance"]["zero_correction_absolute_nat_max"]
    for tag, entry in a["direct"].items():
        row = entry["value"]
        check(np.array_equal(row["theta"], points[tag]), "Wrong direct point")
        row["independent"] = check_scalar(points[tag], row, a_white["direct_" + tag], models)

    with np.load(root / "results/research/route-b/v193-step062/solver-witness.npz",
                 allow_pickle=False) as witness:
        for tag, values in a["historical_062_D"].items():
            row = plan["known_answer_points"][tag]["archive_row"]
            check(np.array_equal(values, witness["f395-0__dense__logpdf"][row, 64:]),
                  "Wrong 06.2 historical reference")
    scope = {}
    for mode, track in a["tracks"].items():
        accepted = None
        counts = Counter()
        all_values = {}
        all_errors = {}
        last_at_checkpoint = None
        n = plan["checkpoint_after_proposal"]
        check(len(track) == len(plan["same_input_replays"][mode]), "Wrong plan denominator")
        for index, ((tag, action, known_hits), row) in enumerate(
                zip(plan["same_input_replays"][mode], track, strict=True), 1):
            intended_key = expectation_keys(mode, points[tag])
            previous_key = {} if accepted is None else expectation_keys(mode, points[accepted])
            expected_hits = [part for part, key in intended_key.items() if previous_key.get(part) == key]
            check(expected_hits == known_hits == row["hits"], "Inconsistent template reuse")
            value = row["value"]
            check(row["proposal"] == index and row["tag"] == tag and row["action"] == action,
                  "Mismatch in recorded trial")
            check(np.array_equal(points[tag], value["theta"]), "Wrong trial point")
            white_id = f"{mode}_{index:02}"
            recomputed = check_scalar(points[tag], value, a_white[white_id], models)
            if action == "commit":
                accepted = tag
                accepted_record = value
            check(np.array_equal(row["accepted_point_after"], points[accepted]) and
                  row["accepted_state_sha256"] == sealed(accepted_record), "Wrong accepted state")
            if tag in all_values:
                check(all_values[tag] == value, "Reordered repeated visit changed density or white state")
            all_values[tag] = value
            for key, error in recomputed.items():
                all_errors["independent_" + key] = max(all_errors.get("independent_" + key, 0.), error)
            direct = a["direct"][tag]["value"]
            for key in ("D", "B", "rho", "quad", "logdet"):
                v = max_diff(value[key], direct[key])
                check(v == row["same_bank_errors"][key], "Direct comparison was not reconstructed")
                all_errors["matched_" + key] = max(all_errors.get("matched_" + key, 0.), v)
            white_error = float(np.linalg.norm(a_white[white_id] - a_white["direct_" + tag]) /
                                np.linalg.norm(a_white["direct_" + tag]))
            check(abs(white_error-row["same_bank_errors"]["white_relative"]) <= 1e-20,
                  "White comparison was not reconstructed")
            all_errors["matched_white_relative"] = max(
                all_errors.get("matched_white_relative", 0.), white_error)
            for key, error in row["algebra"].items():
                check(0 <= error <= algebra_gate, "Algebra gate failed")
                all_errors[key] = max(all_errors.get(key, 0.), error)
            counts["trials"] += 1
            counts[action] += 1
            counts["component_hits"] += len(expected_hits)
            counts["projection_calls"] += len(intended_key) - len(expected_hits)
            if index == n:
                last_at_checkpoint = accepted_record
        check(max(all_errors[key] for key in ("matched_D", "matched_B")) <= abs_gate,
              "Same-bank absolute density gate failed")
        pair_errors = {"D": 0., "B": 0., "strict_direct_LU": 0.}
        for first, second in combinations(all_values, 2):
            for key in ("D", "B"):
                cache = np.subtract(all_values[first][key], all_values[second][key])
                direct = np.subtract(a["direct"][first]["value"][key], a["direct"][second]["value"][key])
                pair_errors[key] = max(pair_errors[key], max_diff(cache, direct))
            ll_first, ll_second = a["direct"][first], a["direct"][second]
            ref = np.subtract(ll_first["value"]["D"], ll_second["value"]["D"])
            lu = np.subtract(ll_first["lu"]["D"], ll_second["lu"]["D"])
            pair_errors["strict_direct_LU"] = max(pair_errors["strict_direct_LU"], max_diff(ref, lu))
        check(pair_errors["strict_direct_LU"] <= pair_gate and
              max(pair_errors["D"], pair_errors["B"]) <= plan["acceptance"]["near_max_nat"],
              "Same-input pair gate failed")
        checkpoint = read(continuous / f"{mode}-checkpoint.json")
        payload = checkpoint["payload"]
        check(sealed(payload) == checkpoint["sha256"] and payload["scope"] == a["scope"] and
              payload["position"] == n and payload["mode"] == mode and
              payload["current"] == last_at_checkpoint and payload["keys"] == expectation_keys(
                  mode, np.asarray(last_at_checkpoint["theta"])), "Wrong checkpoint")
        earlier = [{k: v for k, v in row.items() if k != "timing"} for row in track[n:]]
        later = [{k: v for k, v in row.items() if k != "timing"} for row in b["tracks"][mode]]
        check(earlier == later, "Exact continuous/restarted replay differed")
        for i in range(n+1, len(track)+1):
            key = f"{mode}_{i:02}"
            check(np.array_equal(a_white[key], b_white[key]), "Restart white vectors differ")
        scope[mode] = {"denominators": dict(counts), "unique_points": len(all_values),
                       "pairs": math.comb(len(all_values), 2), "max_errors": all_errors,
                       "max_pair_errors_nat": pair_errors,
                       "restarted_proposals_identical_except_timing": len(later)}

    check(all(x["checks"]["direct_lu_absolute_nat"] <= abs_gate and
              x["checks"]["zero_correction_absolute_nat"] <= zero_gate and
              max(x["checks"][key] for key in ("solve_backward_relative", "whiten_roundtrip_relative",
                                             "batched_relative")) <= algebra_gate
              for x in a["direct"].values()), "Direct independently factored gates failed")
    hist = {tag: max_diff(a["direct"][tag]["value"]["D"], old)
            for tag, old in a["historical_062_D"].items()}
    hist_pair = np.subtract(a["direct"]["registered_far_21"]["value"]["D"],
                            a["direct"]["registered_far_25"]["value"]["D"])
    old = np.subtract(a["historical_062_D"]["registered_far_21"], a["historical_062_D"]["registered_far_25"])
    white_diagnostic = max(p["max_errors"]["matched_white_relative"] for p in scope.values())
    return {"scope": plan["scope"], "inputs_only_no_draws": True,
            "review_passed_for_scalar_and_cache_state": True,
            "same_chart_candidate_vs_direct_white_relative_max": white_diagnostic,
            "white_relative_diagnostic_vs_algebra_tolerance": algebra_gate,
            "white_relative_diagnostic_exceeds_algebra_tolerance": bool(white_diagnostic > algebra_gate),
            "white_coordinate_equivalence_certified": False,
            "held_out_streams": plan["held_out_streams"], "legacy_sampling": plan["legacy_sampling"],
            "frozen_input_files": len(plan["pinned_repo_inputs_sha256"]),
            "frozen_bank_inputs": len(plan["pinned_bank_inputs_sha256"]),
            "same_bank_paths": scope, "direct_distinct_points": len(a["direct"]),
            "historical_cross_bank_absolute_per_point_nat_sensitivity_only": hist,
            "historical_cross_bank_21_25_pair_abs_nat_sensitivity_only": max_diff(hist_pair, old),
            "timing": {"continuous": a["timing"], "resumed": b["timing"]},
            "c6_2a_ready": False, "legacy_137_sampling_recovery_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--continuous", required=True, type=Path)
    parser.add_argument("--resumed", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    answer = verify(args.protocol, args.continuous, args.resumed, args.root)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(answer, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
