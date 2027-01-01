#!/usr/bin/env python3
"""Verify fixed-cell D2 phase, recompute paired statistics and size decisions."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from statistics import mean, variance

import numpy as np
from scipy.stats import norm, t


CFG = Path("configs/research/route-b")
RES = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
R8 = RES / "v1961-d2-round8/d2"
ACCEPTANCE = CFG / "v1961-d2-round8/protocol.json"
BASELINE = "baseline"
UNIFORM = "uniform"
CANDIDATE = "reinit"
ARMS = (BASELINE, UNIFORM, CANDIDATE)
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
PRIMARY = ("sparse_weak", "mixed_weak")
METRICS = (
    "excess", "undershoot", "tensor", "probe", "weak_probe",
    "zero_tensor", "zero_trace", "zero_probe", "strong_null_probe",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def require_close(observed, reference, label):
    require(
        math.isclose(observed, reference, rel_tol=1e-10, abs_tol=1e-14),
        f"{label}: {observed} != {reference}",
    )


def pin(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def group_cells(families):
    groups = {}
    for family, rows in families.items():
        by_cell = defaultdict(list)
        for row in rows:
            by_cell[row["cell"]].append(row)
        groups[family] = dict(by_cell)
    return groups


def fixed_mean(cells, arm, metric):
    return mean(mean(row["arms"][arm][metric] for row in rows)
                for rows in cells.values())


def cell_diff(cells, metric, candidate, *, base_scale=1.0, reverse=False):
    differences = {}
    for label, rows in cells.items():
        values = [base_scale * row["arms"][BASELINE][metric] -
                  row["arms"][candidate][metric] for row in rows]
        differences[label] = [-x for x in values] if reverse else values
    return differences


def paired_interval(families, alpha):
    # Equal family mass, and equal cell mass within each family. Episode is n.
    parts = []
    for family, cells in families.items():
        weight = 1 / (len(families) * len(cells))
        for label, values in cells.items():
            count = len(values)
            sample_var = variance(values)
            contribution = weight**2 * sample_var / count
            parts.append(dict(family=family, cell=label, weight=weight, count=count,
                              mean=mean(values), sd=math.sqrt(sample_var),
                              variance=sample_var, contribution=contribution,
                              min=min(values), max=max(values),
                              quantile_05_50_95=np.quantile(values, (.05, .5, .95)).tolist(),
                              count_nonpositive=sum(v <= 0 for v in values)))
    estimate = math.fsum(p["weight"] * p["mean"] for p in parts)
    var = math.fsum(p["contribution"] for p in parts)
    denom = math.fsum(p["contribution"]**2 / (p["count"] - 1) for p in parts)
    df = var**2 / denom if denom else None
    half = float(t.isf(alpha, df)) * math.sqrt(var) if df else 0.0
    for part in parts:
        part["variance_share"] = part["contribution"] / var if var else 0.0
    return dict(mean=estimate, variance=var, df=df, lower=estimate - half,
                upper=estimate + half, cells=parts)


def episode_gate(rows, metric, relative, absolute, *, cap=None, candidate=CANDIDATE):
    def check(row):
        a = row["arms"][BASELINE][metric]
        b = row["arms"][candidate][metric]
        limit = max(a * relative, absolute)
        return a, b, b - a - limit

    values = [(row["episode_id"], *check(row)) for row in rows]
    worst = max(values, key=lambda x: x[3])
    max_value = max(max(a, b) for _, a, b, _ in values)
    failures = [ident for ident, a, b, excess in values
                if excess > 0 or (cap is not None and max(a, b) > cap)]
    return dict(metric=metric, passed=not failures, count=len(values),
                failures=failures, max_value=max_value, cap=cap,
                worst_paired_excess=worst[3], worst_episode=worst[0])


def assess(families, limits, candidate=CANDIDATE):
    cells = group_cells(families)
    primary = paired_interval({f: cell_diff(cells[f], "excess", candidate,
                                           base_scale=1 - limits["weak_improvement_min"])
                               for f in PRIMARY}, limits["alpha"])
    point, gates = {}, {}
    rel = limits["relative_noninferiority_margin"]
    absolute = limits["absolute_normalized_noninferiority_margin"]
    for family, rows in families.items():
        if family == "exact_zero":
            gates[family] = [
                episode_gate(rows, "zero_" + m, limits["zero_relative_margin"],
                             limits["zero_absolute_margins"][m], cap=cap,
                             candidate=candidate)
                for m, cap in limits["zero_absolute_caps"].items()
            ]
            continue
        gates[family] = []
        metrics = ("tensor", "probe") if family == "strong" else ("tensor", "probe", "undershoot")
        for metric in metrics:
            a = fixed_mean(cells[family], BASELINE, metric)
            b = fixed_mean(cells[family], candidate, metric)
            allowed = max(rel * a, absolute)
            gates[family].append(dict(metric=metric, baseline=a, candidate=b, margin=allowed,
                                      excess=b - a - allowed, passed=b <= a + allowed))
        if family == "strong":
            gates[family].append(episode_gate(
                rows, "strong_null_probe", limits["strong_null_probe_relative_margin"],
                limits["strong_null_probe_absolute_margin"], candidate=candidate,
            ))
            continue
        a, b, u = (fixed_mean(cells[family], arm, "excess") for arm in (BASELINE, candidate, UNIFORM))
        improvement = (a - b) / a if a > 0 else None
        point[family] = dict(baseline=a, candidate=b, uniform=u, improvement=improvement,
                             passed=improvement is not None and improvement >= limits["weak_improvement_min"])
        probe = paired_interval(
            {family: cell_diff(cells[family], "weak_probe", candidate, reverse=True)}, limits["alpha"],
        )
        base = fixed_mean(cells[family], BASELINE, "weak_probe")
        allowed = max(rel * base, absolute)
        gates[family].append(dict(metric="weak_probe", baseline=base, margin=allowed,
                                  paired_mean=probe["mean"], upper=probe["upper"],
                                  variance=probe["variance"], df=probe["df"],
                                  excess=probe["upper"] - allowed, passed=probe["upper"] <= allowed))

    guards = all(row["arms"][arm]["guards_passed"]
                 for rows in families.values() for row in rows for arm in (BASELINE, UNIFORM, candidate))
    point_pass = all(row["passed"] for row in point.values())
    noninferior = all(row["passed"] for tests in gates.values() for row in tests)
    safety = {}
    for family in ("exact_zero", "strong"):
        failing = sorted({episode for gate in gates[family] for episode in gate.get("failures", ())})
        count = len(families[family])
        safety[family] = dict(n_episodes=count, n_failing_episodes=len(failing),
                              failure_fraction=len(failing)/count, failed_episodes=failing)
    return dict(primary=primary, weak_point=point, noninferiority=gates, optimizer_passed=guards,
                unit_safety=safety,
                baseline_risk=mean(x["baseline"] for x in point.values()),
                weak_points_passed=point_pass, noninferiority_passed=noninferior,
                development_passed=guards and point_pass and noninferior and primary["lower"] >= 0)


def legacy_control(limits):
    old_data = read(R8 / "development.json.gz")
    old_audit = read(R8 / "selection-audit.json")
    selection = read(R8 / "selection.json")
    replayed = {}
    for candidate in ("reinit", "balanced", "joint", "guarded"):
        observed = assess(old_data["families"], limits, candidate)
        oracle = selection["tests"][candidate]["measure"]
        record = old_audit["scores"][candidate]
        for f, result in observed["weak_point"].items():
            require_close(result["improvement"], record["point"][f], (candidate, f, "point"))
        for local, legacy in (("mean", "adjusted_primary"), ("lower", "one_sided_lower"),
                              ("variance", "variance"), ("df", "degrees_of_freedom")):
            require_close(observed["primary"][local], oracle[legacy], (candidate, local))
        for family, cells in observed["noninferiority"].items():
            known = {r["metric"]: r for r in oracle["family"][family]["gates"]}
            for cell in cells:
                original = known[cell["metric"]]
                require(cell["passed"] == original["passed"], (candidate, family, cell["metric"]))
                for local, legacy in (("baseline", "base"), ("margin", "margin"), ("upper", "upper"),
                                      ("candidate", "candidate"), ("paired_mean", "paired_difference"),
                                      ("worst_paired_excess", "worst_paired_excess")):
                    if local in cell and (legacy in original or local != "baseline"):
                        require_close(cell[local], original[legacy], (candidate, family, cell["metric"], local))
        require(observed["development_passed"] == record["statistical_gates_passed"], "R8 verdict changed")
        for reps, score in record["power"].items():
            standard_error = math.sqrt(observed["primary"]["variance"] * 2 / int(reps))
            gap = (limits["planned_effect_fraction"] - limits["weak_improvement_min"]) * observed["baseline_risk"]
            pred = normal_power(gap, standard_error**2, int(reps) - 1, limits["alpha"])
            require_close(pred, score, (candidate, reps, "power"))
        replayed[candidate] = dict(development_passed=observed["development_passed"],
                                   pooled_lower=observed["primary"]["lower"],
                                   maximum_old_power=max(record["power"].values()))
    return replayed


def unequal_control():
    # Sample-weighted and estimand-weighted values intentionally differ.
    metric = "weak_probe"
    cells = {"a": [{"arms": {BASELINE: {metric: 1.0}, CANDIDATE: {metric: 2.0}}}] * 2,
             "b": [{"arms": {BASELINE: {metric: 3.0}, CANDIDATE: {metric: 3.5}}}] * 8}
    require(fixed_mean(cells, BASELINE, metric) == 2.0, "Baseline cell weighting")
    require(fixed_mean(cells, CANDIDATE, metric) == 2.75, "Candidate cell weighting")
    verdict_switch = {
        "a": [{"arms": {BASELINE: {"tensor": 1.}, CANDIDATE: {"tensor": 1.2}}}] * 2,
        "b": [{"arms": {BASELINE: {"tensor": 1.}, CANDIDATE: {"tensor": .92}}}] * 8,
    }
    weighted = fixed_mean(verdict_switch, CANDIDATE, "tensor")
    pooled = mean(row["arms"][CANDIDATE]["tensor"]
                  for rows in verdict_switch.values() for row in rows)
    require(weighted > 1.01 and pooled < 1.01, "NI negative control did not switch verdict")
    a = paired_interval({"a": {"x": [0., 2.], "y": [2.] * 8},
                         "b": {"z": [0., 1., 2., 3.]}}, .05)
    require_close(a["mean"], 1.5, "Unequal point known answer")
    v1, v2 = 1 / 16, 5 / 48
    require_close(a["variance"], v1 + v2, "Unequal covariance known answer")
    df = (v1 + v2)**2 / (v1**2 + v2**2 / 3)
    require_close(a["df"], df, "Unequal df known answer")
    require_close(a["lower"], 1.5 - t.isf(.05, df) * math.sqrt(v1 + v2), "Unequal bound")
    return dict(unequal_baseline=2., unequal_candidate=2.75, unequal_primary=a["mean"],
                unequal_variance=a["variance"], unequal_df=df,
                ni_pooled_false_pass_prevented=True)


def normal_power(gap, var, df, alpha):
    if not var:
        return float(gap > 0)
    return float(norm.cdf(gap / math.sqrt(var) - t.isf(alpha, df)))


def make_size_candidates(all_cells, sizing, named, ranked):
    candidates = {}
    for count in sizing["uniform"]:
        candidates[f"uniform-{count:03d}"] = {pair: count for pair in all_cells}
    for variant, targets in (("fixed", named), ("ranked", ranked)):
        for n0, n1, n2 in sizing["fixed_and_ranked_tiers"]:
            allocation = dict.fromkeys(all_cells, n0)
            allocation.update(zip(targets, (n1, n2), strict=True))
            candidates[f"{variant}-{n0:03d}-{n1:03d}-{n2:03d}"] = allocation
    return sorted(
        ((n, ident, alloc) for ident, alloc in candidates.items()
         if (n := sum(alloc.values())) <= sizing["maximum_episodes"]),
        key=lambda x: (x[0], x[1]),
    )


def power_for_design(allocation, terms, gap, alpha, *, stressed_cell=None):
    weighted_vars = math.fsum(
        contribution / allocation[pair] *
        (1. if stressed_cell is None else (2. if pair == stressed_cell else 1.25))
        for pair, contribution in terms.items()
    )
    df = min(allocation.values()) - 1
    return dict(power=normal_power(gap, weighted_vars, df, alpha), variance=weighted_vars, df=df)


def compute_size(analysis, all_cells, protocol, limits):
    pinned = protocol["roster"]["overrides"]
    named = [(family, next(iter(pinned[family]))) for family in ("mixed_weak", "sparse_weak")]
    terms = {(cell["family"], cell["cell"]): cell["weight"]**2 * cell["variance"]
             for cell in analysis["primary"]["cells"]}
    ranked = sorted(terms, key=lambda k: (-terms[k], k))[:2]
    stress = sorted(set(named + ranked))
    gap = (limits["planned_effect_fraction"] - limits["weak_improvement_min"]) * analysis["baseline_risk"]
    reports, issued = [], None
    for number, ident, counts in make_size_candidates(all_cells, protocol["sizing"], named, ranked):
        nominal = power_for_design(counts, terms, gap, limits["alpha"])
        stressed = dict((f"{f}:{c}", power_for_design(counts, terms, gap, limits["alpha"],
                                                     stressed_cell=(f, c))) for f, c in stress)
        worst_key = min(stressed, key=lambda name: stressed[name]["power"])
        robust = min(nominal["power"], stressed[worst_key]["power"])
        reduced_gap = normal_power(0.9 * gap, stressed[worst_key]["variance"],
                                   stressed[worst_key]["df"], limits["alpha"])
        eligible = gap > 0 and robust >= limits["power_target"]
        reports.append(dict(design=ident, episodes=number, updates=number * 24 * 3,
                            nominal=nominal, stress=stressed, minimum_power=robust,
                            worst_stress=worst_key, additional_gap_reduction_power=reduced_gap,
                            power_passed=eligible,
                            counts={f: {c: n for (fam, c), n in counts.items() if fam == f}
                                    for f in FAMILIES}))
        if issued is None and eligible and analysis["development_passed"]:
            issued = reports[-1]
    return dict(
        planning_gap=gap, target_power=limits["power_target"],
        actual_estimate_used_as_gap=False,
        named=[list(x) for x in named], estimated_two_largest=[list(x) for x in ranked],
        maximum_episodes=protocol["sizing"]["maximum_episodes"],
        tested=reports,
        sized=issued is not None, selected_design=issued,
        synthetic_confirmation_authorized=False, independent_confirmation_started=False,
    )


def roster(protocol):
    settings = read(CFG / "v1961-first-parallel/d2/protocol.json")["training"]
    grid = protocol["roster"]
    seed = protocol["rng"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed["root"], seed["development"]])))
    for family in FAMILIES:
        weak = settings["weak_H"] if family in PRIMARY else (0.,)
        strong = settings["strong_H"] if family in ("mixed_weak", "strong") else (0.,)
        index = 0
        for angle in settings["overlap_angles"]:
            for weak_value in weak:
                for strong_value in strong:
                    label = "|".join(f"{x:.12g}" for x in (angle, weak_value, strong_value))
                    count = grid["overrides"].get(family, {}).get(label, grid["default_repeats"])
                    for replica in range(count):
                        key = int(rng.integers(0, 2**63, dtype=np.int64))
                        yield family, label, replica, key, f"{family}-{index:03d}-{replica:02d}"
                    index += 1


def historical_denylist(protocol):
    settings = protocol["disjoint"]
    keys, fingerprints = set(), set()
    for filename in settings["development_archives"]:
        for rows in read(Path(filename))["families"].values():
            for row in rows:
                keys.add(row["episode_seed"])
                fingerprints.add(row["paired_input_sha256"])
    for schema, filename in settings["engineering_archives"]:
        value = read(Path(filename))
        rows = value["panels"].values() if schema == "panels" else value
        for row in rows:
            keys.add(row["key"] if schema == "panels" else row["seed"])
            fingerprints.add(row["panel"])
    return keys, fingerprints


def is_hash(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def verify_protocol(path):
    require(pin(path) == "4f45e18b6c0ba59d55435c15af4e44811befe338ba661a9790af5f6c9327e7de", "Wrong pilot freeze")
    protocol = read(path)
    require(tuple(protocol["arms"]) == ARMS and protocol["candidate"] == CANDIDATE, "Pilot arms changed")
    for id_, expected in protocol["inputs_sha256"].items():
        require(pin(Path(id_)) == expected, f"Registered input changed: {id_}")
    limits = read(Path(protocol["original_parent_protocol"]))["acceptance"]
    new = protocol["acceptance"]
    equate = {
        "weak_improvement_min": "weak_improvement_min", "alpha": "alpha",
        "power_target": "power_target", "planned_effect_fraction": "planned_effect_fraction",
        "noninferiority_absolute": "absolute_normalized_noninferiority_margin",
        "noninferiority_relative": "relative_noninferiority_margin",
        "zero_pair_rel": "zero_relative_margin", "strong_null_abs": "strong_null_probe_absolute_margin",
        "strong_null_rel": "strong_null_probe_relative_margin",
    }
    for a, b in equate.items():
        require_close(new[a], limits[b], a)
    for labels, vector in (("zero_absolute_caps", "zero_caps"), ("zero_absolute_margins", "zero_pair_abs")):
        require(len(new[vector]) == 3, "Incorrect number of zero checks")
        for m, got in zip(("tensor", "trace", "probe"), new[vector], strict=True):
            require_close(got, limits[labels][m], m)
    old = read(Path(protocol["original_d2_protocol"]))
    require(protocol["rng"]["root"] != old["streams"]["root"] and
            protocol["rng"]["development"] not in old["streams"].values(), "Prior RNG role reused")
    require(not protocol["sizing"]["independent_confirmation_authorized"] and
            not protocol["restrictions"]["synthetic_confirmation_opened"], "Scope expanded")
    return protocol, limits


def verify_label_probes(probes, expected_held, expected_fit):
    valid_counts = (
        ("weak_held_label_norm_squared", expected_held),
        ("weak_fit_label_norm_squared", expected_fit),
        ("weak_held_fit_distance", expected_held),
        ("held_features_outside_fit_box", expected_held),
    )
    for key, count in valid_counts:
        require(len(probes[key]) == count and all(math.isfinite(x) and x >= 0 for x in probes[key]),
                f"Invalid label diagnostics: {key}")
    require(probes["weak_label_floor"] == 1e-12, "Changed weak-risk floor")
    require(all(isinstance(n, int) and n <= 10 for n in probes["held_features_outside_fit_box"]),
            "Wrong held-feature dimension")


def collect_label_diagnostics(data, protocol):
    strata = group_cells(data["families"])
    groups = {}
    for family in FAMILIES:
        groups[family] = {}
        for cell, rows in strata[family].items():
            probes = [r["label_probes"] for r in rows]
            held = [x for r in probes for x in r["weak_held_label_norm_squared"]]
            fit = [x for r in probes for x in r["weak_fit_label_norm_squared"]]
            distances = [x for r in probes for x in r["weak_held_fit_distance"]]
            out_of_support = [x for r in probes for x in r["held_features_outside_fit_box"]]
            groups[family][cell] = dict(
                episodes=len(rows), n_held=len(held), held_denominator_min=min(held),
                n_at_or_below_floor=sum(x <= 1e-12 for x in held),
                n_fit=len(fit), fit_denominator_min=min(fit),
                held_fit_distance_quantile=np.quantile(distances, (.05, .50, .95)).tolist(),
                held_outside_fit_box_mean=mean(out_of_support),
            )
            if cell in protocol["roster"]["overrides"].get(family, {}):
                groups[family][cell]["paired_episodes"] = [
                    dict(episode_id=row["episode_id"], baseline=row["arms"][BASELINE]["excess"],
                         candidate=row["arms"][CANDIDATE]["excess"], uniform=row["arms"][UNIFORM]["excess"],
                         baseline_four=row["arms"][BASELINE]["endpoint_rows"]["excess"],
                         candidate_four=row["arms"][CANDIDATE]["endpoint_rows"]["excess"],
                         paired_difference=0.99 * row["arms"][BASELINE]["excess"] -
                         row["arms"][CANDIDATE]["excess"],
                         initializer=row["arms"][CANDIDATE]["initialization"],
                         label_probes=row["label_probes"])
                    for row in rows
                ]
    return groups


def verify_records(data, protocol, protocol_sha, runner, lock_path):
    r = protocol["roster"]
    rng = protocol["rng"]
    require(data["phase"] == "variance_development" and data["protocol_sha256"] == protocol_sha, "Wrong phase")
    require(data["stream_key"] == [rng["root"], rng["development"]] and tuple(data["arms"]) == ARMS,
            "Changed phase key or arm order")
    require(is_hash(data["runner_sha256"]) and (not runner or pin(runner) == data["runner_sha256"]),
            "Executor does not match raw ledger")
    lock = read(lock_path)
    require(data["lock_sha256"] == pin(lock_path), "Execution lock identity")
    require(lock["runner"] == data["runner_sha256"] and lock["protocol"] == protocol_sha and
            lock["stream_key"] == data["stream_key"] and
            lock["restrictions"] == data["restrictions"] == protocol["restrictions"],
            "Execution lock mismatch")
    require(set(data["families"]) == set(FAMILIES), "Unexpected families")
    require(data["episode_counts"] == r["expected_family_counts"] ==
            {family: len(rows) for family, rows in data["families"].items()},
            "Invalid family denominators")
    require(r["steps_per_arm"] == 24 and r["held_rows"] == 4 and r["fit_rows"] == 6, "Bad update definition")
    require(r["episodes"] == 800 and r["total_updates"] == data["updates"] == 57600, "Wrong budget")
    require(data["cpu_seconds"] > 0 and data["wall_seconds"] > 0, "Missing timing")
    opened_keys, opened_fps = historical_denylist(protocol)
    old_key_count, old_fp_count = len(opened_keys), len(opened_fps)
    control = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r8-engineering.py"))
    all_counts, updates, gradient, changes = {}, 0, 0., Counter()
    pairs = ((family, row) for family in FAMILIES for row in data["families"][family])
    for expected, (family, row) in zip(roster(protocol), pairs, strict=True):
        ident = row["episode_id"]
        key, fingerprint = row["episode_seed"], row["paired_input_sha256"]
        require(key not in opened_keys and is_hash(fingerprint) and fingerprint not in opened_fps,
                f"Reused input or invalid fingerprint: {ident}")
        require(expected == (family, row["cell"], row["replica"], key, ident),
                f"Wrong stratum/episode key: {ident}")
        opened_keys.add(key)
        opened_fps.add(fingerprint)
        require(tuple(row["arms"]) == ARMS and tuple(row["calibration"]) == ARMS,
                f"Independent arm roster mismatch: {ident}")
        for arm, arm_data in row["arms"].items():
            cal = row["calibration"][arm]
            coeff = [block.get("static_fraction", block.get("fit_scale_q_max"))
                     for block in cal["blocks"].values()] if "blocks" in cal else [cal["fit_scale_q_max"]]
            require(all(0. <= x <= 0.25 for x in coeff), f"Static block cap: {ident}/{arm}")
            require(all(math.isfinite(arm_data[key]) and arm_data[key] >= 0 for key in METRICS),
                    f"Nonfinite or negative metric: {ident}/{arm}")
            require(all(len(arm_data["endpoint_rows"][m]) == r["held_rows"] for m in METRICS),
                    f"Held-row denominator: {ident}/{arm}")
            require(all(math.isfinite(x) and x >= 0 for m in METRICS for x in arm_data["endpoint_rows"][m]),
                    f"Invalid held metric: {ident}/{arm}")
            require(is_hash(arm_data["terminal_sha256"]), f"Missing terminal fingerprint: {ident}/{arm}")
            require(all(math.isfinite(value) and value >= 0
                        for value in row["cpu_seconds_by_arm"].values()) and
                    math.isfinite(row["calibration_cpu_seconds"]) and row["calibration_cpu_seconds"] >= 0,
                    f"Invalid unit timing: {ident}")
            gradient = max(gradient, control["run_trace"](arm_data, arm))
            updates += arm_data["updates"]
            if arm == CANDIDATE:
                changes[(family, arm_data["initialization"].get("use_original", "started"))] += 1
        verify_label_probes(row["label_probes"], r["held_rows"], r["fit_rows"])
    for family, cells in group_cells(data["families"]).items():
        require(len(cells) == r["cell_counts"][family] and
                sum(map(len, cells.values())) == r["expected_family_counts"][family],
                f"Incomplete denominator in {family}")
        all_counts.update({(family, label): len(rows) for label, rows in cells.items()})
    require(len(opened_keys) == old_key_count + r["episodes"] and len(opened_fps) == old_fp_count + r["episodes"],
            "Wrong number of independent episodes")
    require(updates == r["total_updates"], "Wrong optimizer update count")
    cpu = math.fsum(row["calibration_cpu_seconds"] + math.fsum(row["cpu_seconds_by_arm"].values())
                    for rows in data["families"].values() for row in rows)
    require_close(data["cpu_seconds"], cpu, "Summed CPU timing")
    return all_counts, dict(optimizer_updates=updates, maximum_realized_gradient_fraction=gradient,
                                  independent_episodes=r["episodes"], disallowed_previous_keys=old_key_count,
                                  disallowed_previous_fingerprints=old_fp_count,
                                  initialization_by_family={f: {action: n for (fam, action), n in changes.items()
                                                               if fam == f} for f in FAMILIES})


def negative_controls(path, protocol, protocol_sha, runner, lock_path):
    cases = (
        ("duplicate_episode_key", "Reused input or invalid fingerprint"),
        ("missing_last_episode", "Invalid family denominators"),
        ("opened_synthetic_confirmation", "Execution lock mismatch"),
        ("replaced_candidate", "Independent arm roster mismatch"),
    )
    results = {}
    for name, expected in cases:
        data = read(path)
        zero = data["families"]["exact_zero"]
        if name == "duplicate_episode_key":
            zero[1]["episode_seed"] = zero[0]["episode_seed"]
        elif name == "missing_last_episode":
            data["families"]["strong"].pop()
        elif name == "opened_synthetic_confirmation":
            data["restrictions"]["synthetic_confirmation_opened"] = True
        else:
            zero[0]["arms"]["joint"] = zero[0]["arms"].pop(CANDIDATE)
        try:
            verify_records(data, protocol, protocol_sha, runner, lock_path)
        except ValueError as exc:
            require(expected in str(exc), f"Unexpected negative decision, {name}: {exc}")
            results[name] = str(exc)
        else:
            raise ValueError(f"Invalid evidence passed: {name}")
    return results


def run(args):
    protocol, limits = verify_protocol(args.protocol)
    report = dict(schema="tdcii-v1961-d2-variance-pilot-audit-v1", protocol_sha256=pin(args.protocol),
                  verifier_sha256=pin(Path(__file__)), regression_controls=legacy_control(limits),
                  design_known_answers=unequal_control())
    if args.checks_only:
        return report
    require(args.raw is not None and args.runner is not None, "Raw evidence and runner are required")
    lock_path = args.lock or args.raw.with_name("execution-lock.json")
    data = read(args.raw)
    roster_counts, trace = verify_records(data, protocol, report["protocol_sha256"], args.runner, lock_path)
    if args.negative_controls:
        report["negative_controls"] = negative_controls(args.raw, protocol, report["protocol_sha256"],
                                                        args.runner, lock_path)
    statistics = assess(data["families"], limits)
    report.update(raw_sha256=pin(args.raw), runner_sha256=pin(args.runner), lock_sha256=pin(lock_path), audit=trace,
                  label_diagnostics=collect_label_diagnostics(data, protocol),
                  episodes_by_family=data["episode_counts"], performance=statistics,
                  planning=compute_size(statistics, roster_counts, protocol, limits),
                  pilot_cpu_seconds=data["cpu_seconds"], pilot_wall_seconds=data["wall_seconds"],
                  restrictions=protocol["restrictions"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--negative-controls", action="store_true")
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
