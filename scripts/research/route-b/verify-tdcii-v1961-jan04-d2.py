"""Independently check the January D2 engineering, development and planning receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import runpy
import subprocess
import sys

from tdcii_v194_d2_r2_common import digest, read_json, require

SCRIPTS = Path("scripts/research/route-b")
RUNNER = SCRIPTS / "run-tdcii-v1961-jan04-d2.py"
PREVIOUS = SCRIPTS / "verify-tdcii-v1961-d2-variance.py"
DEFAULT = Path("results/research/route-b/v1961-jan04-07/d2")


def verify_engineering(folder, plan, runner, old):
    evidence = read_json(folder / "engineering.json")
    gram = read_json(folder / "gram.json")
    require(evidence["protocol_sha256"] == digest(runner["PLAN"]) and
            evidence["runner_sha256"] == digest(RUNNER) and
            evidence["gram_sha256"] == digest(folder / "gram.json"), "Unbound engineering evidence")
    require(gram["passed"] and evidence["gram_passed"] and evidence["passed"], "Engineering failed")
    cases = ("perpendicular", "rotated", "mixed", "strong", "zero")
    require(tuple(evidence["restart"]) == cases and len(set(
        v["fingerprint"] for v in evidence["restart"].values())) == len(cases), "Wrong engineering fixtures")
    arms = runner["ARMS"]
    expected = {(case, arm, field) for case in cases for arm in arms for field in ("key", "arm")}
    require({tuple(x) for x in evidence["rejected"]} == expected, "Wrong restart refusal set")
    inspect = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r8-engineering.py"))["run_trace"]
    peak = max(inspect(record, arm) for p in evidence["restart"].values()
               for arm, record in p["arms"].items())
    require(peak <= .25, "Restart guard failed")
    require(evidence["perturbation"]["op_norm"] <= .5 + sys.float_info.epsilon and
            all(r["held_rows_independent"] and r["out_of_block_unchanged"]
                for r in evidence["known"]), "Initializer fixture failed")
    require(digest(old["CFG"] / "v1961-d2-variance-pilot/protocol.json") ==
            plan["inputs_sha256"][str(old["CFG"] / "v1961-d2-variance-pilot/protocol.json")],
            "Original comparison changed")
    return dict(gram_passed=True, restart_exact=len(expected) // 2,
                restart_refusals=len(expected), maximum_restart_gradient=peak,
                past_fit_fixture_count=len(evidence["known"]))


def robust_design(analysis, counts, contract, old, limits):
    plan = old["compute_size"](analysis, counts, contract, limits)
    gap = plan["planning_gap"]
    terms = {(r["family"], r["cell"]): r["weight"]**2 * r["variance"]
             for r in analysis["primary"]["cells"]}
    typical = sorted(terms, key=lambda c: (-terms[c], c))[:2]
    stress = sorted(set(map(tuple, plan["named"])) | set(typical))
    allocation = dict.fromkeys(counts, 32)
    alpha = limits["alpha"]
    size_options = contract["sizing"]["additional_greedy_totals"]
    require(size_options == sorted(set(size_options)) and
            len(counts)*32 < size_options[0] <= size_options[-1] <=
            contract["sizing"]["maximum_episodes"], "Wrong declared design sizes")

    def scenario_power(n):
        return {":".join(c): old["power_for_design"](n, terms, gap, alpha, stressed_cell=c)
                for c in stress}

    for size in size_options:
        while sum(allocation.values()) < size:
            def rank(cell):
                trial_variances = {
                    j: value / (allocation[j] + (j == cell)) for j, value in terms.items()
                }
                # Within a step all candidates have the same minimum cell
                # count because the unmodified zero and strong cells stay at 32.
                worst = 1.25 * fsum(trial_variances.values()) + .75 * max(
                    trial_variances[j] for j in stress)
                return worst, cell

            allocation[min(terms, key=rank)] += 1
        nominal = old["power_for_design"](allocation, terms, gap, alpha)
        stressed = scenario_power(allocation)
        worst = min(stressed, key=lambda k: stressed[k]["power"])
        low_power = min(nominal["power"], stressed[worst]["power"])
        plan["tested"].append(dict(
            design=f"robust-greedy-{size}", episodes=size, updates=size * 24 * 3,
            nominal=nominal, stress=stressed, minimum_power=low_power,
            worst_stress=worst, power_passed=gap > 0 and low_power >= limits["power_target"],
            counts={f: {c: n for (f0, c), n in allocation.items() if f0 == f}
                    for f in old["FAMILIES"]},
        ))
    plan["tested"].sort(key=lambda r: (r["episodes"], r["design"]))
    eligible = [r for r in plan["tested"] if r["power_passed"] and analysis["development_passed"]]
    out = eligible[0] if eligible else None
    plan.update(sized=out is not None, selected_design=out)
    return plan


def verify(folder, replay=False):
    runner = runpy.run_path(str(RUNNER))
    contract = runner["lock_plan"](runner["PLAN"])
    old = runpy.run_path(str(PREVIOUS))
    _, limits = old["verify_protocol"](old["CFG"] / "v1961-d2-variance-pilot/protocol.json")
    eng = verify_engineering(folder, contract, runner, old)
    raw = folder / "development.json.gz"
    data = old["read"](raw)
    require(data["phase"] == runner["PHASE"], "Wrong development scope")
    protocol_hash = digest(runner["PLAN"])
    # Keep the original ledger validator and adapt only its legacy phase label.
    legacy_shape = dict(data, phase="variance_development")
    counts, checks = old["verify_records"](legacy_shape, contract, protocol_hash,
                                          RUNNER, folder / "execution-lock.json")
    analysis = old["assess"](data["families"], limits)
    design = robust_design(analysis, counts, contract, old, limits)
    changed = Counter()
    for family, rows in data["families"].items():
        for row in rows:
            init = row["arms"]["reinit"]["initialization"]
            policy = init["jan04_policy"]
            if policy == "dominant_pair_shrink":
                require(family == "sparse_weak" and row["cell"] in runner["TARGETS"] and
                        len(set(init["selected_output_coordinates"])) == 8 and
                        init["minimum_dominance_margin"] > 0 and
                        init["certified_map_slope"] <= .5 + 32*sys.float_info.epsilon,
                        "Invalid localized initializer activation")
                changed[row["cell"]] += 1
            else:
                require(policy == "inherited", "Unknown initializer")
    current = {r["cell"]: r for r in analysis["primary"]["cells"] if r["family"] == "sparse_weak"}
    old_path = runner["ARCHIVE"] / "audit.json"
    archive = old["read"](old_path)
    archived_blob = subprocess.check_output(
        ["git", "show", f"{contract['base_git']}:{old_path}"])
    require(digest(old_path) == sha256(archived_blob).hexdigest(), "Changed pre-fix statistic")
    archived = {r["cell"]: r for r in archive["performance"]["primary"]["cells"]
                if r["family"] == "sparse_weak"}
    targeted = {c: dict(previous=archived[c], current=current[c], activated=changed[c])
                for c in runner["TARGETS"]}
    repair_resolved = all(r["activated"] == r["current"]["count"] and r["current"]["mean"] >= 0
                          for r in targeted.values())
    # A nominated sizing decision cannot authorize opening the sealed RNG.
    eligible = repair_resolved and design["sized"]
    prior_protected = runner["ARCHIVE"] / "development.json.gz"
    results = dict(schema="tdcii-v1961-jan04-d2-audit-v1", protocol_sha256=protocol_hash,
                   engineering=eng, runner_sha256=digest(RUNNER), development_sha256=digest(raw),
                   previous_development_sha256=digest(prior_protected), previous_audit_sha256=digest(old_path),
                   controls=old["legacy_control"](limits), statistical_known_answers=old["unequal_control"](),
                   audit=checks, performance=analysis, targeted_cells=targeted, planning=design,
                   target_bias_resolved=repair_resolved, ready_to_register_confirmation=eligible,
                   independent_confirmation_opened=False, restrictions=data["restrictions"],
                   cpu_seconds=data["cpu_seconds"], wall_seconds=data["wall_seconds"])
    # Check failures on the same independent ledger parser used for acceptance.
    results["refusals"] = {}
    original_key = legacy_shape["families"]["exact_zero"][1]["episode_seed"]
    for case, error in (("duplicate_key", "Reused input or invalid fingerprint"),
                        ("sealed_flag_changed", "Execution lock mismatch"),
                        ("missing_episode", "Invalid family denominators")):
        rows = legacy_shape["families"]
        if case == "duplicate_key":
            rows["exact_zero"][1]["episode_seed"] = rows["exact_zero"][0]["episode_seed"]
        elif case == "sealed_flag_changed":
            legacy_shape["restrictions"] = dict(contract["restrictions"], synthetic_confirmation_opened=True)
        else:
            removed = rows["strong"].pop()
        try:
            old["verify_records"](legacy_shape, contract, protocol_hash, RUNNER,
                                  folder / "execution-lock.json")
        except ValueError as exc:
            require(error in str(exc), f"Unexpected refusal: {exc}")
            results["refusals"][case] = str(exc)
        else:
            raise ValueError(f"Invalid evidence passed: {case}")
        if case == "duplicate_key":
            rows["exact_zero"][1]["episode_seed"] = original_key
        elif case == "sealed_flag_changed":
            legacy_shape["restrictions"] = data["restrictions"]
        else:
            rows["strong"].append(removed)
    if replay:
        r8, ops, _, _ = runner["load_operations"](contract)
        grid = ops.src["r3"]["cells"]("sparse_weak", ops.cfg["training"])
        tuples = {"|".join(f"{x:.12g}" for x in c): c for c in grid}
        terminals = {}
        for cell in runner["TARGETS"]:
            selected = old["group_cells"](data["families"])["sparse_weak"][cell]
            for row in (selected[0], selected[-1]):
                panel, cal = ops.prepare(r8["R5"]["make_panel"](
                    ops.src, ops.cfg, tuples[cell], row["episode_seed"]))
                require(panel.fingerprint == row["paired_input_sha256"], "Subset replay observation differs")
                for arm in runner["ARMS"]:
                    result = r8["train"](ops, panel, arm, cal, {})
                    require(result == row["arms"][arm], f"Subset trajectory differs: {row['episode_id']}/{arm}")
                    terminals[f"{row['episode_id']}/{arm}"] = result["terminal_sha256"]
        results["bitwise_trajectory_replays"] = terminals
        originals = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-round8.py"))
        failures = set(analysis["unit_safety"]["exact_zero"]["failed_episodes"])
        zero_grid = {"|".join(f"{x:.12g}" for x in c): c for c in
                     ops.src["r3"]["cells"]("exact_zero", ops.cfg["training"])}
        null_replays = {}
        for row in data["families"]["exact_zero"]:
            if row["episode_id"] not in failures:
                continue
            panel, cal = ops.prepare(r8["R5"]["make_panel"](
                ops.src, ops.cfg, zero_grid[row["cell"]], row["episode_seed"]))
            require(panel.fingerprint == row["paired_input_sha256"], "Null replay observation differs")
            result = originals["train"](ops, panel, "reinit", cal, {})
            saved = row["arms"]["reinit"]
            comparable = dict(saved, initialization={k: v for k, v in saved["initialization"].items()
                                                    if k != "jan04_policy"})
            require(result == comparable, "New sparse branch affected a null-failure case")
            null_replays[row["episode_id"]] = dict(
                original_terminal_sha256=result["terminal_sha256"], new_terminal_sha256=saved["terminal_sha256"])
        require(set(null_replays) == failures, "Missing all-zero failure replay")
        results["original_initializer_null_failure_replays"] = null_replays
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence, args.replay), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
