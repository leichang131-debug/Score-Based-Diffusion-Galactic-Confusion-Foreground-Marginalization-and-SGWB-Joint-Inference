#!/usr/bin/env python3
"""Reconstruct numerical and statistical D2 confirmation gates from the full terminal ledger."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path
import runpy
from statistics import mean

import numpy as np


SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
NAME = "v1961-d2-independent-confirmation"
PIN = "810b448286b26d9454f2a2a5e9dc7851434840e13686ee068217763be67b9ab4"
PLAN = CONFIG / NAME / "protocol.json"
EVIDENCE = RESULTS / NAME
RUNNER = SCRIPTS / "run-tdcii-v1961-d2-independent-confirmation.py"
PRIOR = RESULTS / "v1961-d2-initializer-recheck"
PRIOR_PROTOCOL = CONFIG / "v1961-d2-initializer-recheck/protocol.json"
VARIANCE_AUDIT = SCRIPTS / "verify-tdcii-v1961-d2-variance.py"
TRACE_AUDIT = SCRIPTS / "verify-tdcii-v1961-d2-r8-engineering.py"
NULL_AUDIT = SCRIPTS / "audit-tdcii-v1961-d2-initializer-null.py"
PHASE = "independent_synthetic_confirmation"
ARMS = ("baseline", "uniform", "reinit")
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
TARGETS = {"1.57079632679|3e-06|0": .65, "0.49|3e-06|0": .85}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def root_binding(plan_path, ledger_path, runner_path, lock_path):
    plan, raw, lock = map(read, (plan_path, ledger_path, lock_path))
    require(raw["protocol_sha256"] == PIN == sha(plan_path) == lock["protocol"], "Unbound confirmation protocol")
    require(raw["runner_sha256"] == sha(runner_path) == lock["runner"], "Unbound confirmation evaluator")
    require(raw["lock_sha256"] == sha(lock_path), "Unbound confirmation execution lock")
    require(raw["restrictions"] == lock["restrictions"] == plan["restrictions"], "Confirmation scope changed")
    require(raw["phase"] == PHASE and raw["arms"] == plan["arms"] == list(ARMS),
            "Wrong stream phase or unregistered arm")
    require(all(sha(name) == pin for name, pin in plan["input_sha256"].items()), "Pinned confirmation input changed")
    return plan, raw, lock


def validate_signed_design(plan, closed, sizing, design):
    """Do not reselect or modify the previously signed design."""
    require(closed["confirmation_size_signed"] and closed["eligible_to_register_separate_confirmation"] and
            closed["all_development_gates_passed"] and closed["full_null_passed"] and
            not closed["synthetic_confirmation_opened"],
            "Earlier evidence has no valid unused sizing")
    signed = closed["signed_design"]
    require(signed == sizing["decision"]["recommended_size"] and signed["design"] == design and
            signed["route"] == "preregistered_alternative", "Confirmation allocation differs from signed size")
    require(design["design"] == "robust-greedy-2336" and design["episodes"] == 2336 and
            design["updates"] == 168192 and design["power_passed"] is True and
            design["nominal"]["power"] >= .8 and design["minimum_power"] >= .8,
            "Signed candidate budget or original power gate differs")
    require(set(design["counts"]) == set(FAMILIES) and
            sum(sum(rows.values()) for rows in design["counts"].values()) == 2336 and
            sum(len(rows) for rows in design["counts"].values()) == 45 and
            all(type(n) is int and n >= 2 for rows in design["counts"].values() for n in rows.values()),
            "Confirmation cell denominator differs from signed size")
    require(tuple(plan["arms"]) == ARMS, "Wrong independent confirmation arms")


def roster(counts, stream_key):
    """Derive the registered keys after the completed authorized ledger is available."""
    settings = read(CONFIG / "v1961-first-parallel/d2/protocol.json")["training"]
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream_key)))
    ordinal = 0
    for family in FAMILIES:
        weak = settings["weak_H"] if family in ("sparse_weak", "mixed_weak") else (0.0,)
        strong = settings["strong_H"] if family in ("mixed_weak", "strong") else (0.0,)
        names = set()
        cells = product(settings["overlap_angles"], weak, strong)
        for index, cell in enumerate(cells):
            label = "|".join(f"{value:.12g}" for value in cell)
            names.add(label)
            require(label in counts[family], "Missing original cell in signed design")
            for replica in range(counts[family][label]):
                seed = int(generator.integers(0, 2**63, dtype=np.int64))
                yield dict(ordinal=ordinal, family=family, cell=label,
                           episode_id=f"c1-{family}-{index:03d}-{replica:03d}", replica=replica, episode_seed=seed)
                ordinal += 1
        require(names == set(counts[family]), "Extra cell in signed design")


def denylist(plan, previous):
    keys, panels = previous["historical_denylist"](plan)
    require(str(PRIOR / "development.json.gz") in plan["disjoint"]["development_archives"],
            "The selected candidate's prior development ledger is missing from exclusions")
    restarts = set(plan["disjoint"]["restart_archives"])
    require(restarts == {str(PRIOR / "engineering.json"),
                         str(RESULTS / "v1961-jan04-07/d2/engineering.json")}, "Restart exclusions changed")
    for filename in sorted(restarts):
        for row in read(filename)["restart"].values():
            keys.add(row["key"])
            panels.add(row["fingerprint"])
    return keys, panels


def verify_initializer(family, cell, arm, run):
    value = run["initialization"]
    action = None if value is None else value["recheck_policy"]
    if family == "exact_zero":
        require(action == "shared_exact_zero" and value["fit_full_null"] is True and
                value["common_null_delta_floor"] == .015 and
                value["shared_floor_axes"] == (240 if arm == "reinit" else 256),
                "Missing or changed certified full-null initialization")
        if arm == "reinit":
            require(value["fit_H"] == 0 and value["minimum_raw_mass"] == 0 and
                    value["maximum_raw_mass"] == 0 and value["minimum_interior_mass"] == 1e-10 and
                    value["maximum_interior_mass"] == 1e-10, "Changed null candidate weak floor")
        return action
    if arm != "reinit":
        require(value is None, "Control initializer changed on non-null input")
        return "original_nonnull_control"
    require(value["fit_full_null"] is False, "Null classifier altered a non-null population")
    if family == "sparse_weak" and cell in TARGETS:
        coordinates = value["selected_output_coordinates"]
        radius = value["certified_source_radius"]
        slope = value["certified_map_slope"]
        require(action == "dominant_pair" and value["mass_gain"] == TARGETS[cell] and
                value["minimum_dominance_margin"] > 0 and radius > 0 and math.isfinite(radius) and
                math.isfinite(slope) and 0 < slope <= TARGETS[cell] + 32 * np.finfo(float).eps and
                len(coordinates) == len(set(coordinates)) == 8 and
                all(type(i) is int and 2 <= i < 258 for i in coordinates) and
                len({(i-2) % 128 for i in coordinates}) == 8, "Changed focal candidate regime or support")
        return f"dominant_pair_{TARGETS[cell]:.2f}"
    require(action == "inherited", "Changed candidate initialization in other strata")
    return action


def verify_arm(run, calibration, where, original, trace_check):
    steps = run["guard_and_axis_block_trace"]
    violations = run["violations"]
    require(run["updates"] == len(steps) == 24 and run["guards_passed"] is True and
            set(violations) == {"gradient_absolute", "coherent_ratio", "adam_bound", "independent_reference"} and
            all(type(v) is int and v == 0 for v in violations.values()) and
            [step["update"] for step in steps] == list(range(1, 25)), f"Optimizer failure or altered steps: {where}")
    require(original["is_hash"](run["terminal_sha256"]), f"Missing terminal state identity: {where}")
    if "blocks" in calibration:
        caps = [block.get("static_fraction", block.get("fit_scale_q_max"))
                for block in calibration["blocks"].values()]
    else:
        caps = [calibration["fit_scale_q_max"]]
    require(caps and all(isinstance(v, (int, float)) and 0 <= v <= .25 for v in caps),
            f"Auxiliary static coefficient exceeds .25: {where}")
    for metric in original["METRICS"]:
        held = run["endpoint_rows"][metric]
        require(len(held) == 4 and all(math.isfinite(v) and v >= 0 for v in held), f"Invalid held metric: {where}")
        if metric.startswith(("zero_", "strong_")):
            require(run[metric] == max(held), f"Held absolute envelope differs: {where}/{metric}")
        else:
            require(math.isclose(run[metric], mean(held), rel_tol=1e-14, abs_tol=0),
                    f"Held mean differs: {where}/{metric}")
    return max(trace_check(step, False) for step in steps)


def audit_complete_matrix(raw, design, units, original, exclusions):
    trace_check = runpy.run_path(str(TRACE_AUDIT))["trace"]
    expected = {family: sum(cells.values()) for family, cells in design["counts"].items()}
    require(set(raw["families"]) == set(FAMILIES) and expected == raw["episode_counts"] ==
            {family: len(raw["families"][family]) for family in FAMILIES}, "Incomplete family denominator")
    excluded_keys, excluded_panels = exclusions
    initial_keys, initial_panels = len(excluded_keys), len(excluded_panels)
    received = ((family, row) for family in FAMILIES for row in raw["families"][family])
    cell_counts, activation = Counter(), Counter()
    gradient, updates, cpu_parts = 0., 0, []
    for reference, (family, row) in zip(units, received, strict=True):
        cell, replica = row["cell"], row["replica"]
        key, panel, unit = row["episode_seed"], row["paired_input_sha256"], row["episode_id"]
        require((reference["family"], reference["cell"], reference["replica"],
                 reference["episode_seed"], reference["episode_id"]) == (family, cell, replica, key, unit) and
                row["ordinal"] == reference["ordinal"] and row["family"] == family,
                f"Wrong registered key, cell or unit: {unit}")
        require(key not in excluded_keys and original["is_hash"](panel) and panel not in excluded_panels,
                f"Reused or invalid observation fingerprint: {unit}")
        excluded_keys.add(key)
        excluded_panels.add(panel)
        require(tuple(row["arms"]) == tuple(row["calibration"]) == tuple(row["cpu_seconds_by_arm"]) == ARMS,
                f"Arm table changed: {unit}")
        original["verify_label_probes"](row["label_probes"], 4, 6)
        costs = (row["calibration_cpu_seconds"], *row["cpu_seconds_by_arm"].values())
        require(all(math.isfinite(v) and v >= 0 for v in costs), f"Invalid CPU timing: {unit}")
        cpu_parts.extend(costs)
        cell_counts[family, cell] += 1
        for arm in ARMS:
            run = row["arms"][arm]
            action = verify_initializer(family, cell, arm, run)
            activation[family, cell, arm, action] += 1
            gradient = max(gradient, verify_arm(run, row["calibration"][arm], f"{unit}/{arm}", original, trace_check))
            updates += run["updates"]
    require(len(excluded_keys) == initial_keys + design["episodes"] and
            len(excluded_panels) == initial_panels + design["episodes"] and
            updates == raw["updates"] == design["updates"], "Incomplete observations or optimizer budget")
    require(dict(cell_counts) == {(f, c): n for f, rows in design["counts"].items() for c, n in rows.items()},
            "Cell allocation changed from signed design")
    original["require_close"](raw["cpu_seconds"], math.fsum(cpu_parts), "Summed completed CPU times")
    require(math.isfinite(raw["wall_seconds"]) and raw["wall_seconds"] > 0, "Missing wall clock timing")
    require(gradient <= .25, "Realized auxiliary gradient exceeds original .25")
    return dict(episodes=sum(cell_counts.values()), cells=len(cell_counts), updates=updates,
                maximum_realized_gradient_ratio=gradient, excluded_prior_keys=initial_keys,
                excluded_prior_observations=initial_panels, per_family_counts=expected,
                activations=[dict(family=f, cell=c, arm=a, mode=m, count=n)
                             for (f, c, a, m), n in sorted(activation.items())])


def focal_diagnostics(families, analysis):
    output = {}
    for cell in TARGETS:
        rows = [r for r in families["sparse_weak"] if r["cell"] == cell]
        endpoints = [r for r in analysis["primary"]["cells"] if r["family"] == "sparse_weak" and r["cell"] == cell]
        item, = endpoints
        errors = [r["arms"]["reinit"]["undershoot"] - r["arms"]["baseline"]["undershoot"] for r in rows]
        output[cell] = dict(episodes=len(rows), adjusted_excess_mean=item["mean"],
                            adjusted_excess_positive=len(rows) - item["count_nonpositive"],
                            undershoot_mean_difference=mean(errors), undershoot_worsened=sum(x > 0 for x in errors))
    return output


def independent_interval(families, family_names, metric, baseline_factor, reverse, alpha):
    """Compute fixed cell means and a paired Satterthwaite interval a second way."""
    from scipy.stats import t

    means, variance_terms, degrees = [], [], []
    for family in family_names:
        labels = sorted({row["cell"] for row in families[family]})
        w = 1 / (len(family_names) * len(labels))
        for label in labels:
            rows = [r for r in families[family] if r["cell"] == label]
            items = [baseline_factor * r["arms"]["baseline"][metric] - r["arms"]["reinit"][metric] for r in rows]
            if reverse:
                items = [-x for x in items]
            avg = math.fsum(items) / len(items)
            sample_variance = math.fsum((v - avg)**2 for v in items) / (len(items) - 1)
            means.append(w * avg)
            step = w * w * sample_variance / len(items)
            variance_terms.append(step)
            degrees.append(step * step / (len(items) - 1))
    estimate, variance = math.fsum(means), math.fsum(variance_terms)
    denominator = math.fsum(degrees)
    dof = variance**2 / denominator if denominator else None
    spread = float(t.ppf(1 - alpha, dof)) * math.sqrt(variance) if dof else 0.
    return dict(mean=estimate, lower=estimate-spread, upper=estimate+spread, variance=variance, df=dof)


def compare_intervals(families, original, limits, analysis):
    secondary = independent_interval(families, ("sparse_weak", "mixed_weak"), "excess",
                                     1 - limits["weak_improvement_min"], False, limits["alpha"])
    for name, value in secondary.items():
        if value is None:
            require(analysis["primary"][name] is None, "Wrong zero-variance rule")
        else:
            original["require_close"](value, analysis["primary"][name], f"Independent primary {name}")
    directional = {}
    for role in ("sparse_weak", "mixed_weak"):
        report = independent_interval(families, (role,), "weak_probe", 1., True, limits["alpha"])
        gate, = [x for x in analysis["noninferiority"][role] if x["metric"] == "weak_probe"]
        for result_key, gate_key in (("mean", "paired_mean"), ("upper", "upper"), ("variance", "variance"), ("df", "df")):
            value = report[result_key]
            if value is None:
                require(gate[gate_key] is None, "Wrong zero-variance directional rule")
            else:
                original["require_close"](value, gate[gate_key], f"Independent {role} directional {result_key}")
        directional[role] = report
    return dict(primary=secondary, directional=directional)


def corruption_checks(raw, limits, null_module):
    """Exercise original safety and newly registered initialization failure modes in memory."""
    zero = raw["families"]["exact_zero"][0]
    sparse = next(row for row in raw["families"]["sparse_weak"] if row["cell"] in TARGETS)
    null_run = zero["arms"]["uniform"]
    sparse_run = sparse["arms"]["reinit"]
    cases = (
        ("disabled_uniform_null", "exact_zero", zero["cell"], "uniform", dict(null_run, initialization=None)),
        ("wrong_null_floor", "exact_zero", zero["cell"], "uniform",
         dict(null_run, initialization=dict(null_run["initialization"], common_null_delta_floor=.02))),
        ("inactive_focal_candidate", "sparse_weak", sparse["cell"], "reinit",
         dict(sparse_run, initialization=dict(sparse_run["initialization"], recheck_policy="inherited"))),
        ("moved_or_reweighted_focal_candidate", "sparse_weak", sparse["cell"], "reinit",
         dict(sparse_run, initialization=dict(sparse_run["initialization"], mass_gain=.5))),
    )
    refused = []
    for label, family, cell, arm, damaged in cases:
        try:
            verify_initializer(family, cell, arm, damaged)
        except ValueError:
            refused.append(label)
        else:
            raise ValueError(f"Malformed receipt accepted: {label}")
    fixture = dict(null_run, guard_and_axis_block_trace=[dict(null_run["guard_and_axis_block_trace"][0],
                                                             added_gradient_fraction=.251),
                                                        *null_run["guard_and_axis_block_trace"][1:]])
    original = runpy.run_path(str(VARIANCE_AUDIT))
    check_trace = runpy.run_path(str(TRACE_AUDIT))["trace"]
    try:
        verify_arm(fixture, zero["calibration"]["uniform"], "out-of-budget update fixture", original, check_trace)
    except ValueError:
        refused.append("above_realized_gradient_cap")
    else:
        raise ValueError("Tampered over-budget update was accepted")
    return refused + null_module["verify_protection_fixture"](limits)


def audit(plan_path, folder, runner_path):
    ledger = folder / "confirmation.json.gz"
    registry_path, lock_path = (folder / name for name in ("registry.json", "execution-lock.json"))
    plan, raw, lock = root_binding(plan_path, ledger, runner_path, lock_path)
    require(plan["schema"] == "tdcii-v1961-d2-independent-confirmation-v1" and plan["phase"] == PHASE and
            plan["candidate"] == "reinit" and Path(plan["parent_protocol"]) == PRIOR_PROTOCOL and
            Path(plan["parent_closeout"]) == PRIOR / "closeout.json", "Different confirmation version or candidate")
    parent, sizing, closed = map(read, (PRIOR_PROTOCOL, PRIOR / "sizing.json", PRIOR / "closeout.json"))
    require(sha(PRIOR_PROTOCOL) == closed["protocol_sha256"] and plan["signed_design"] == closed["signed_design"],
            "Unbound original sizing evidence")
    design = plan["signed_design"]["design"]
    validate_signed_design(plan, closed, sizing, design)
    require(all(plan[k] == parent[k] for k in ("candidate", "arms", "acceptance", "shared_null", "specific_initializer")) and
            plan["restrictions"] == dict(parent["restrictions"], synthetic_confirmation_opened=True),
            "Original gates, optimization or physical holds altered")
    roster_spec = plan["roster"]
    require(all(roster_spec[k] == parent["roster"][k] for k in
                ("families", "cell_counts", "fit_rows", "held_rows", "steps_per_arm")) and
            roster_spec["default_repeats"] == 0 and roster_spec["overrides"] == design["counts"] and
            roster_spec["episodes"] == design["episodes"] and roster_spec["total_updates"] == design["updates"] and
            roster_spec["expected_family_counts"] == {k: sum(v.values()) for k, v in design["counts"].items()},
            "Frozen arm budget or signed allocation changed")
    original = runpy.run_path(str(VARIANCE_AUDIT))
    _, limits = original["verify_protocol"](CONFIG / "v1961-d2-variance-pilot/protocol.json")
    exclusions = denylist(plan, original)
    excluded_prior = tuple(map(len, exclusions))
    manifest = read(registry_path)
    rng = plan["rng"]
    stream = [rng["root"], rng["confirmation"]]
    registry_sha = sha(registry_path)
    require(lock["phase"] == PHASE and lock["workers"] == rng["workers"] == 3 and
            rng["root"] != parent["rng"]["root"] and rng["confirmation"] not in parent["rng"].values() and
            lock["stream_key"] == raw["stream_key"] == manifest["stream_key"] == stream and
            lock["registry_sha256"] == raw["registry_sha256"] == registry_sha and
            lock["versions"] == read(PRIOR / "execution-lock.json")["versions"],
            "Confirmation RNG, backend, lock or roster identity differs")
    require(manifest["schema"] == "tdcii-v1961-d2-independent-confirmation-registry-v1" and
            manifest["protocol_sha256"] == PIN and manifest["design"] == design["design"] and
            (manifest["excluded_prior_keys"], manifest["excluded_prior_fingerprints"]) == excluded_prior,
            "Registry scope or archived exclusions differ")
    expected_units = list(roster(design["counts"], stream))
    require(len(expected_units) == 2336 and manifest["units"] == expected_units,
            "Independent registry replay disagrees with the registered 2,336 units")
    integrity = audit_complete_matrix(raw, design, expected_units, original, exclusions)
    null_module = runpy.run_path(str(NULL_AUDIT))
    null_limits = null_module["original_acceptance"](parent)
    null_gate = null_module["protections"](raw["families"]["exact_zero"], null_limits)
    uniform_failures = sorted({ident for check in null_gate["endpoints"].values()
                               for ident in check["uniform_absolute_diagnostics"]})
    analysis = original["assess"](raw["families"], limits, plan["candidate"])
    require(analysis["unit_safety"]["exact_zero"]["failed_episodes"] == null_gate["failing_episodes"],
            "Original and independent all-null gates disagree")
    intervals = compare_intervals(raw["families"], original, limits, analysis)
    focal = focal_diagnostics(raw["families"], analysis)
    confirmed = analysis["development_passed"] and null_gate["passed"] and not uniform_failures
    return dict(schema="tdcii-v1961-d2-independent-confirmation-receipt-v1", phase=PHASE,
                protocol_sha256=PIN, runner_sha256=sha(runner_path), confirmation_sha256=sha(ledger),
                registry_sha256=registry_sha, execution_lock_sha256=sha(lock_path), auditor_sha256=sha(__file__),
                parent_protocol_sha256=sha(PRIOR_PROTOCOL), parent_closeout_sha256=sha(PRIOR / "closeout.json"),
                signed_design_name=design["design"], estimated_design_power=design["nominal"]["power"],
                estimated_min_stress_power=design["minimum_power"], integrity=integrity, performance=analysis,
                independently_recomputed_intervals=intervals, focal_diagnostics=focal, null_safety=null_gate,
                uniform_null_absolute_failures=uniform_failures, refusals=corruption_checks(raw, null_limits, null_module),
                confirmed=confirmed, synthetic_confirmation_opened=True, independent_synthetic_confirmation_passed=confirmed,
                new_physical_observations=0, physical_fit_admitted=False, restrictions=raw["restrictions"],
                cpu_seconds=raw["cpu_seconds"], wall_seconds=raw["wall_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--runner", type=Path, default=RUNNER)
    args = parser.parse_args()
    print(json.dumps(audit(args.protocol, args.evidence, args.runner), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
