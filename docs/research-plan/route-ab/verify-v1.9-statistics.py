#!/usr/bin/env python3
"""Cross-check v1.9 tables against immutable LC5 receipts and checkpoint hashes.

Python 3.9+ and Git with REV available. This re-evaluates decisions from reported
metrics. It does not retrain, replay raw simulations or authorize sampling.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

REV = "2ae542b7ac1db86568243dd6589f2d989853724d"
BASE = "results/research/route-b/p66-tdcii-lc5"
SEEDS = [261267571, 261267572]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def pick(d, *keys):
    return {k: d[k] for k in keys}


class Archive:
    def __init__(self, root):
        self.root, self.inputs = root, {}

    def get(self, suffix, expected=None):
        path = BASE + suffix
        data = subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=self.root)
        digest = hashlib.sha256(data).hexdigest()
        check(expected is None or digest == expected, path)
        self.inputs[path] = {"sha256": digest, "bytes": len(data)}
        return data

    def read(self, name, expected=None):
        return json.loads(self.get(name + ".json", expected))


def reference(a, plan):
    old = a.read("/lc3-packing-recheck")
    stable = a.read("/verification")
    check(old["classification_changes"] == 0 and old["counts"]["failed_material_shift"] == 46,
          "legacy packing")
    check(stable["verified"] and stable["stable_dense_passed"] and stable["bands"] == 13,
          "stable reference")
    initial, replay = a.read("4/verification"), a.read("4/replay")
    check(replay["verified"] and replay["exact_after_refinement"]
          and replay["archive_sha256"] == initial["archive_sha256"], "curvature replay")
    check(plan["positions"] == [0, 1, 197, 198, 394] and len(plan["prior"]["parameter_order"]) == 10,
          "projection")
    out = {"packing": old["counts"], "dense_bands": stable["bands"], "positions": plan["positions"]}
    for name, bins in [("full", 395), ("marginal", len(plan["positions"]))]:
        domain = replay["domains"][name]
        n = 2 * bins * 3  # two days, three complex channels
        check(2 * n == initial["scoped_results"][name]["coordinates"]
              and domain["reference_after_stable_curvature"], name)
        metrics = domain["stable_candidate_metrics"]
        passed = []
        for mode, v in metrics.items():
            ok = (v["pair_rmse_nat"] <= v["limit_nat"] and max(v["near_max_nat"], v["far_max_nat"]) <= .1
                  and max(v["score_rmse"]) <= .05 and max(v["curvature_rmse"]) <= .01)
            check(ok == v["passed"], mode)
            if ok:
                passed.append(mode)
        check(sorted(passed) == sorted(domain["candidate_passes_stable"]), name)
        out[name] = dict(bins_per_day=bins, complex_coordinates=n, real_coordinates=2*n,
                         dense_passed=True, passed=sorted(passed), radius_128=metrics["radius_128"])
    check(not out["full"]["passed"] and out["full"]["radius_128"]["far_max_nat"] > .1
          and len(out["marginal"]["passed"]) == 3, "full-band limit")
    labels, training = a.read("5/replay"), a.read("6/replay")
    check(all(r["verified"] and r["passed"] for r in (labels, training))
          and not training["full_grid_claim"], "label and training scope")
    out["labels"] = pick(labels, "observation_count", "phase_checks", "operator_relative_error")
    out["training"] = pick(training, "physical_rank", "registered_parameter_centers", "full_grid_claim")
    return out


def screen(a):
    arms = a.read("7/evaluation/evaluation")["decision_screen"]
    initial, repair = a.read("7/replay"), a.read("7-repair/screen-decision")
    check(len({v["arm"] for v in arms}) == 8 and all(not v["risk_passed"] for v in arms)
          and initial["verified"] and initial["eligible_arms"] == [], "initial screen")
    check(len(repair["arms"]) == 3 and repair["eligible"] == [], "repair screen")
    shrunk = a.read("7-shrink/screen-decision")
    check(shrunk["selected"] == "primary", "selection")
    out = {"initial_failed": sorted(v["arm"] for v in arms), "repair_failed": sorted(repair["arms"])}
    for key, lam in [("primary", .5), ("comparison", .75)]:
        v = shrunk["result"][key]
        risk = v["metrics"]["risk"]
        check(math.isclose(math.fsum(risk["cluster_values"]) / risk["clusters"], risk["mean"])
              and (risk["adjusted_upper"] <= .25) == v["gates"]["ACC_AST"], key)
        check(v["lambda_value"] == lam and all(v["gates"].values()) == v["passed"] == (lam == .5), key)
        out[key] = dict(pick(v, "lambda_value", "gates", "passed"),
                        risk=pick(risk, "mean", "adjusted_upper", "observations", "clusters"))
    return out


def lc3(receipt, size, count, misses):
    rows = receipt["required_tests"]
    check(receipt["independent_replay_passed"] and len(rows) == count
          and receipt.get("cohort_observations", receipt.get("n")) == size, "LC3 count")
    failed, focus = [], []
    for r in rows:
        width = r["buffered_halfwidth"]
        ok = (r["numeric_passed"] and width <= .25 and abs(r["mean_nat_per_u"]) + width <= .5
              and r["two_sided_power_at_0_5_shift"] >= .8)
        check(ok == (r["status"] == "passed_equivalent"), "LC3 status")
        if not ok:
            check(r["nonpassing_reasons"] == ["buffered_halfwidth"], "precision only")
            failed.append(r)
        if (r["center"], r["law"], r["direction"]) == (3, "G", "acc_ast"):
            focus.append(r)
    check(sorted(r["seed"] for r in focus) == SEEDS and len(failed) == misses
          and all(r in focus for r in failed), "G ACC–AST at SW interior")
    return dict(observations=size, tests=count, passed=count-len(failed),
                focus=[pick(r, "seed", "mean_nat_per_u", "buffered_halfwidth", "status") for r in focus])


def confirmation(a, plan):
    one, two, three, extra = [a.read(f"8-lc{k}/acceptance") for k in ("1", "2", "3", "3-precision")]
    admission, grid, hand = [a.read("8-lc4/" + k) for k in ("admission", "acceptance", "lc59-handoff")]
    check(one["lc1_passed"] and one["observation_count"] == 8 and two["lc2_passed"]
          and one["plan_sha256"] == two["formal_plan_sha256"] == three["formal_plan_sha256"], "LC1–2")
    check(sorted(r["seed"] for r in two["evaluations"]) == SEEDS, "LC2 seeds")
    for r in two["evaluations"]:
        for key, limit in two["limits_nat"].items():
            check(r[key + "_rmse_nat"] <= limit, key)
    check(not three["lc3_passed"] and not three["lc4_eligible"] and extra["retest_passed"]
          and extra["original_observations_added"] == extra["original_observation_hash_overlap"] == 0
          and admission["original_lc3"] == three["lc3_receipt_sha256"]
          and admission["lc3_retest"] == extra["receipt_sha256"] and admission["admitted"], "LC3 entry")
    check(grid["independent_grid_replay_passed"] and grid["distinct_observation_nodes"] == 14770
          and 14770 * len(grid["columns"]) == grid["likelihood_evaluations"] == 59080
          and (grid["one_dimensional_cuts"], grid["two_dimensional_cuts"]) == (160, 32), "grids")
    check(hand["lc4_grid_sha256"] == grid["score_grid_sha256"] and hand["LC58_projected_grid_acceptance"]
          and hand["preferred_seed"] == plan["training_seed"] == SEEDS[0]
          and hand["lambda_value"] == plan["lambda_value"] == .5
          and hand["seed_ema_sha256"][str(SEEDS[0])] == plan["weight_sha256"], "LC5.9 identity")
    for law in ("G", "P"):
        check(grid["frozen_probe_fingerprints"]["center-0/" + law] == plan["laws"][law]["observation_hash"], law)
    return dict(LC1=one["per_seed_maxima_nat"], LC2=pick(two, "limits_nat", "evaluations"),
                LC3=lc3(three, 19200, 48, 2), LC3_separate_retest=lc3(extra, 3200, 2, 0),
                LC4=pick(grid, "one_dimensional_cuts", "two_dimensional_cuts", "distinct_observation_nodes",
                         "likelihood_evaluations", "by_law"))


def pilots(a, plan):
    h = a.read("9-g-retry/handoff")
    first = a.read("9/short-acceptance", h["original_P_receipt_sha256"])
    retry = a.read("9-g-retry/acceptance", h["new_G_acceptance_sha256"])
    check(h["paired_pilot_passed"] and h["p66_long_chains_paused"] and not h["formal_chain_started"]
          and not h["reserved_streams_used"] and not plan["formal_sampling_authorized"]
          and all(v["replay_passed"] and not v["formal_chain_executed"] for v in (first, retry)), "pilots only")
    out = pick(h, "paired_pilot_passed", "formal_chain_started", "p66_long_chains_paused", "reserved_streams_used")
    out.update(pick(plan, "training_seed", "lambda_value", "formal_gates"))
    for key, base, receipt, law in [("G_initial", "9", first, "G"), ("P", "9", first, "P"),
                                    ("G_retry", "9-g-retry", retry, "G")]:
        v = receipt["laws"][law]
        for run, expected in v["checkpoint_sha256"].items():
            a.get(f"{base}/{law}/{run}/checkpoint.npz", expected)
        counts = {k: r["crossings_per_chain"] for k, r in v["peak_frequency_regions"].items()}
        ok = all(len(counts[k]) == 4 and min(counts[k]) >= 2 for k in ("-2.95", "-2.5"))
        check(v["gates"]["exact_recovery"] and ok == v["pilot_passed"] == (key != "G_initial"), key)
        d = v["parameters"]
        out[key] = dict(pilot_passed=ok, crossings=counts, max_rank_rhat=max(d["rhat_rank"]),
                        min_bulk_ess=min(d["ess_bulk"]), min_tail_ess=min(d["ess_tail"]),
                        continuous_seconds=v["wall_seconds"]["continuous"])
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    a = Archive(args.root)
    plan = a.read("9/plan")
    report = dict(revision=REV, LC51_to_LC56=reference(a, plan), LC57=screen(a),
                  LC58=confirmation(a, plan), LC59=pilots(a, plan), inputs=a.inputs)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
