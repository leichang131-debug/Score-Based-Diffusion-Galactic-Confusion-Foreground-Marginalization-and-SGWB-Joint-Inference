#!/usr/bin/env python3
"""Independently replay D3 coverage predictions against layout-matched controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy

import numpy as np


WORK = Path("results/research/route-b/v1961-d3-coverage")
PLAN = Path("configs/research/route-b/v1961-d3-coverage/protocol.json")
PLAN_SHA = "2067ad852fab14de41f64aa526b9383e144d91c12f2f3053a82d5074314fef46"
SCRIPTS = Path("scripts/research/route-b")
REPLAY = runpy.run_path(str(SCRIPTS / "audit-tdcii-v1961-d3-followup.py"))
TEACHER = runpy.run_path(str(SCRIPTS / "audit-tdcii-v1961-d3-teacher.py"))
ORIGINAL = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d3-physical-fit.py"))
PREDICTOR = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d3-teacher-fit.py"))
read, sha, require, exact = (REPLAY[key] for key in ("read", "sha", "require", "exact"))
write = ORIGINAL["write"]
TENSOR, RISK_NAMES = REPLAY["TENSOR"], REPLAY["RISK_NAMES"]
ROLES = ("selection", "independent_retest")
FIT_ROLES = ("fit", "fit_targeted")
LAYOUTS = ("reference", "targeted")
ARMS = tuple(f"{layout}_{variant}" for layout in LAYOUTS for variant in ("baseline", "mass", "split"))
PRIORITY = ("targeted_split", "targeted_mass", "reference_split", "reference_mass")
BASELINE = {arm: f"{arm.split('_', 1)[0]}_baseline" for arm in ARMS}
SEEDS = (19616101, 19616103)
FIT_SCHEMA = "tdcii-v1961-d3-coverage-fit-v1"
ROLE_SCHEMA = "tdcii-v1961-d3-coverage-role-v1"
LOCK_SCHEMA = "tdcii-v1961-d3-coverage-selection-lock-v1"
WEAK_SOURCE = Path("results/research/route-b/v1961-d3-teacher/fit.json")
FRAME = Path("results/research/route-b/v193-step064/frames.npz")


def subsets_for(plan, rows):
    layers = defaultdict(list)
    for row in rows:
        layers[row["layer"]].append(row["id"])
    full = list(layers.values())
    pressure = [layers[layer] for layer in plan["pressure_layers"]]
    subsets = {
        "all": (full, True), "all_equal_centers": (full, False),
        "pressure": (pressure, True), "pressure_equal_centers": (pressure, False),
        **{layer: ([layers[layer]], True) for layer in plan["focal_layers"]},
    }
    require(all(group for groups, _ in subsets.values() for group in groups), "Missing registered stratum")
    return subsets


def paired_role_gates(plan, rows, endpoints, selected_arms, baseline_by_arm):
    """Apply inherited gates using the same layout baseline for both risk signs."""
    subsets = subsets_for(plan, rows)
    pooled = REPLAY["pooled"]
    rules = plan["weak_risk"]
    absolute, relative = (exact(rules[name]) for name in ("absolute_noninferiority", "relative_noninferiority"))
    output = {}
    for arm in selected_arms:
        result = {}
        for seed in plan["model"]["seeds"]:
            current, baseline = f"{arm}_{seed}", f"{baseline_by_arm[arm]}_{seed}"
            checks = {}
            for label, (groups, equal_strata) in subsets.items():
                _, delta_upper = pooled(groups, endpoints, current, TENSOR, equal_strata)
                risks = {}
                for sign in RISK_NAMES:
                    reference, _ = pooled(groups, endpoints, baseline, sign, equal_strata)
                    _, candidate = pooled(groups, endpoints, current, sign, equal_strata)
                    limit = reference + max(absolute, relative * reference)
                    risks[sign] = dict(candidate_upper=float(candidate), original_limit=float(limit),
                                       baseline_lower=float(reference), passes=candidate <= limit)
                passed = delta_upper < 0
                checks[label] = dict(tensor_upper=float(delta_upper), tensor_passes=passed, **risks,
                                     passes=passed and all(item["passes"] for item in risks.values()))
            result[str(seed)] = checks
        original = all(all(by_subset[k]["passes"] for k in ("all", "all_equal_centers")) and
                       all(by_subset[k]["tensor_passes"] for k in ("pressure", "pressure_equal_centers"))
                       for by_subset in result.values())
        focal = all(all(by_subset[layer]["passes"] for layer in plan["focal_layers"])
                    for by_subset in result.values())
        output[arm] = dict(paired_baseline=baseline_by_arm[arm], original_passed=original, focal_passed=focal,
                           passes=original and focal, by_seed=result)
    return output


def cohort_contrasts(plan, rows, endpoints, arms):
    """Report the coverage-by-supervision contrasts at common evaluation centers."""
    (baseline_ref, candidate_ref), (baseline_targeted, candidate_targeted) = arms
    pooled = REPLAY["pooled"]
    metrics = (TENSOR, *RISK_NAMES)
    values = {}
    for label, (groups, equal_strata) in subsets_for(plan, rows).items():
        values[label] = {}
        for seed in plan["model"]["seeds"]:
            values[label][str(seed)] = {}
            for metric in metrics:
                intervals = {k: pooled(groups, endpoints, f"{k}_{seed}", metric, equal_strata)
                             for k in (baseline_ref, candidate_ref, baseline_targeted, candidate_targeted)}
                def difference(a, b):
                    return a[0]-b[1], a[1]-b[0]

                supervision_ref = difference(intervals[candidate_ref], intervals[baseline_ref])
                supervision_targeted = difference(intervals[candidate_targeted], intervals[baseline_targeted])
                contrast = {
                    "coverage_under_baseline": difference(intervals[baseline_targeted], intervals[baseline_ref]),
                    "coverage_under_supervision": difference(intervals[candidate_targeted], intervals[candidate_ref]),
                    "supervision_reference": supervision_ref,
                    "supervision_targeted": supervision_targeted,
                    "interaction": difference(supervision_targeted, supervision_ref),
                }
                values[label][str(seed)][metric] = {
                    key: REPLAY["REFERENCE"]["enclosure"](*interval) for key, interval in contrast.items()
                }
    return values


def planned_inputs(work, protocol):
    plan = read(protocol)
    require(sha(protocol) == PLAN_SHA and plan["schema"] == "tdcii-v1961-d3-coverage-v1" and all(plan["held"].values())
            and plan["historical_source_sha256_passed"] is False
            and tuple(plan["model"]["seeds"]) == SEEDS
            and set(plan["training"]["arms"]) == set(ARMS)
            and tuple(plan["training"]["selection_priority"]) == PRIORITY,
            "Changed coverage scope, arms or seed order")
    require(plan["coverage"]["paired_baseline"] == {a: BASELINE[a] for a in PRIORITY},
            "Changed layout peer for weak-risk comparison")
    for path, pin in plan["input_sha256"].items():
        require(sha(Path(path)) == pin, f"Changed coverage frozen input: {path}")
    fit_path = work / "fit.json"
    fit = read(fit_path)
    weak = read(WEAK_SOURCE)["weak_axes"]
    common = Path(plan["coverage"]["common_weak_mask"])
    mask_token = read(common)
    require(plan["input_sha256"][str(common)] == sha(common) and mask_token["fully_passed"]
            and mask_token["weak_axes"] == weak, "Archived fit-only weak mask certificate changed")
    require(plan["input_sha256"][str(WEAK_SOURCE)] == sha(WEAK_SOURCE) and
            fit["schema"] == FIT_SCHEMA and fit["role"] == "fit" and fit["protocol_sha256"] == sha(protocol)
            and sha(work / "fit-input.json") == fit["fit_input_sha256"]
            and sha(work / "execution-lock.json") == fit["execution_lock_sha256"]
            and fit["weak_axes"] == weak and len(weak) == len(set(weak)) == 64 and all(0 <= i < 256 for i in weak),
            "Immutable fit or one shared fit-only weak mask differs")
    states = TEACHER["verified_state_load"](work, fit, plan)
    with np.load(FRAME, allow_pickle=False) as frame:
        axes = frame[plan["model"]["fixed_axis_key"]]
        overlap = frame["f395-0__overlap"]
    require(axes.shape == (2, 128, 4740) and overlap.shape == (2, 128, 256)
            and np.max(abs(axes @ axes.transpose(0, 2, 1)-np.eye(128))) <= 1e-10,
            "Fixed-axis coverage trials lost their frame")
    return plan, fit, states, weak, axes, overlap


def paired_role_inputs(work, protocol, plan, role, authorization, weak):
    folder = work / "cohort" / role
    registry_path = folder / "registry.json"
    registry = read(registry_path)
    manifest = folder / "feasible-input.json"
    anchor = folder / "axes" / "formal-axis-audit.json"
    axis_audit = read(anchor)
    isolation = read(folder / "isolation.json")
    reread_path = folder / "axes" / "independent-bounds.json"
    reread = read(reread_path)
    manifest_receipt = read(manifest)
    token_path = folder / "joint-feasible-token.json"
    token = read(token_path)
    raw_path, audit_path = (folder / filename for filename in ("joint-feasible.json", "joint-feasible-independent.json"))
    witnesses, independent = read(raw_path), read(audit_path)
    rows = registry["centers"]
    n = len(rows)
    ids = [row["id"] for row in rows]
    expected_held = plan["held"]
    require(n == 22 and len(set(ids)) == n and all(row["role"] == role for row in rows)
            and registry["role"] == isolation["role"] == reread["role"] == token["role"] == role
            and registry["protocol_sha256"] == axis_audit["protocol_sha256"]
            == isolation["protocol_sha256"] == reread["protocol_sha256"] == sha(protocol)
            and isolation["registry_sha256"] == axis_audit["registry_sha256"] == sha(registry_path)
            and isolation["passed"] and axis_audit["formal_axis_condition_passed"]
            and axis_audit["axes_passed"] == reread["n_axes"] == n * 256
            and axis_audit["terminal_centers"] == reread["n_centers"] == n
            and not axis_audit["any_held_prior_stream_opened"] and axis_audit["original_sha256_failure_preserved"]
            and reread["exact_rational_replay_passed"] and reread["formal_axis_audit_sha256"] == sha(anchor)
            and registry["authorization_sha256"] == manifest_receipt["authorization_sha256"] == authorization
            and manifest_receipt["isolation_sha256"] == sha(folder / "isolation.json")
            and manifest_receipt["independent_axis_audit_sha256"] == sha(reread_path),
            "Common-model panel does not have the original all-center axis and isolation proof")
    require(token["input_sha256"] == sha(manifest) and token["result_sha256"] == sha(raw_path)
            and token["independent_sha256"] == sha(audit_path)
            and token["fully_passed"] and independent["fully_passed"]
            and token["verified_centers"] == token["passed_centers"] == n
            and token["weak_axes"] == independent["weak_axes"] == witnesses["weak_axes"] == weak
            and set(axis_audit["centers"]) == set(witnesses["centers"]) == set(independent["centers"]) == set(ids),
            "Common-role joint teacher is not independently signed in the shared axis chart")
    panel = work / "panel"
    panel_meta = read(panel / f"{role}-preparation.json")
    require(panel_meta["role"] == role and panel_meta["authorization_sha256"] == authorization
            and panel_meta["n_centers"] == n and panel_meta["n_G_P_pairs"] == 16*n
            and set(panel_meta["centers_sha256"]) == set(ids) and panel_meta["held"] == expected_held,
            "Common evaluation panel is incomplete or unauthorized")
    for row in rows:
        center = row["id"]
        chart = folder / "axes" / f"{center}-axes.npz"
        receipt = panel / f"{center}.json"
        values = receipt.with_suffix(".npz")
        signed = read(receipt)
        chart_hash, receipt_hash, values_hash = (sha(path) for path in (chart, receipt, values))
        require(chart_hash == axis_audit["centers"][center]["axis_file_sha256"]
                == independent["centers"][center]["axis_sha256"] == witnesses["centers"][center]["axis_sha256"]
                == signed["signed_axis_payload_sha256"] and signed["npz_sha256"] == values_hash
                and signed["center"] == row and signed["closed"]
                and signed["authorization_sha256"] == authorization
                and signed["panel_lock_sha256"] == panel_meta["panel_lock_sha256"]
                and receipt_hash == panel_meta["centers_sha256"][center],
                f"Changed common-axis or panel payload on {center}")
        custody = dict(axes_sha256=chart_hash, panel_receipt_sha256=receipt_hash, panel_sha256=values_hash)
        yield row, chart, values, custody, witnesses["centers"][center], independent["centers"][center]


def selected_arms(role, candidate):
    return ARMS if role == "selection" else (BASELINE[candidate], candidate)


def verified_selection_lock(work, protocol, fit):
    path, selection = work / "selection-lock.json", work / "selection.json"
    lock, result = read(path), read(selection)
    candidate = next((key for key in PRIORITY if result["summary"][key]["passed"]), None)
    require(lock["schema"] == LOCK_SCHEMA and lock["protocol_sha256"] == sha(protocol)
            and result["schema"] == ROLE_SCHEMA and result["role"] == "selection"
            and result["protocol_sha256"] == sha(protocol)
            and result["fit_sha256"] == result["authorization_sha256"] == sha(work / "fit.json")
            and lock["selection_sha256"] == sha(selection) and lock["fit_sha256"] == sha(work / "fit.json")
            and lock["model_states"] == fit["model_states"] and lock["held"] == fit["held"]
            and candidate == lock["locked_candidate"] == result["locked_candidate"]
            and lock["candidate_passed_both_seeds"] == lock["independent_retest_authorized"]
            == result["passed"] == (candidate is not None),
            "Selection is not the verified result of the untouched priority, heads and panel")
    return candidate, sha(path)


def evaluate_role(work, protocol, inputs, role, candidate, authorization, saved=None):
    plan, _, states, weak, axes, overlap = inputs
    arms = selected_arms(role, candidate)
    chosen = {key: value for key, value in states.items() if key.rsplit("_", 1)[0] in arms}
    replay_plan = {**plan, "model": {**plan["model"], "group_shift": {"bound": 0.}}}
    prior = runpy.run_path(str(SCRIPTS / "train-tdcii-v193-step064-grouped.py")) if saved is None else None
    observations, endpoints, joint_vertices, density, mass_distances, role_rows = [], {}, {}, {}, {}, []
    if saved is not None:
        require(saved["role"] == role and saved["authorization_sha256"] == authorization
                and saved["schema"] == ROLE_SCHEMA and saved["protocol_sha256"] == sha(protocol)
                and saved["fit_sha256"] == sha(work / "fit.json") and saved["held"] == plan["held"],
                "Saved authorization, schema or fit differs")
        previous_rows = {entry["id"]: entry for entry in saved["centers"]}
        require(len(saved["centers"]) == len(previous_rows) == 22, "Cached role lost a center")
    for row, chart, data, custody, witness, signed in paired_role_inputs(work, protocol, plan, role, authorization, weak):
        center = row["id"]
        teacher = witness["witness"]["m"]
        if saved is None:
            with np.load(data, allow_pickle=False) as values:
                extra = dict(values)
            extra["custody"] = custody
            packet = ORIGINAL["load_center"](chart)
            pure = ORIGINAL["feasible"](packet)
            joint = {"lower": witness["lower"], "upper": witness["upper"], **witness["witness"]}
            entry = PREDICTOR["predictions"](plan, prior, ORIGINAL, chosen, axes, overlap,
                                              np.asarray(weak), (row, packet, extra), pure, joint)
        else:
            entry = previous_rows[center]
            require(entry["custody"] == custody and entry["joint_feasible"]["m"] == teacher,
                    f"Cached common-panel prediction custody differs: {center}")
        endpoints[center], density[center] = REPLAY["audit_center"](
            row, entry, chosen, weak, replay_plan, chart, axes)
        mass_distances[center] = TEACHER["teacher_metric_audit"](chart, teacher, entry)
        joint_vertices[center] = signed
        role_rows.append(row)
        observations.append(entry)
    if saved is not None:
        require([row["id"] for row in observations] == [row["id"] for row in saved["centers"]],
                "Saved common comparison reordered or omitted registered centers")
    gates = paired_role_gates(plan, role_rows, endpoints, arms, BASELINE)
    closure = {arm: {str(seed): REPLAY["closure_gate"](plan, role_rows, endpoints, joint_vertices, arm, seed)
                     for seed in SEEDS} for arm in arms}
    if role == "selection":
        candidate = next((key for key in PRIORITY if gates[key]["passes"]), None)
    passed = candidate is not None and gates[candidate]["passes"]
    amplitude = candidate is not None and all(item["passed"] for seed in closure[candidate].values()
                                               for item in seed.values())
    contrasts = {}
    if role == "selection":
        for variant in ("mass", "split"):
            contrasts[variant] = cohort_contrasts(plan, role_rows, endpoints,
                                                  [(f"{layout}_baseline", f"{layout}_{variant}") for layout in LAYOUTS])
    return {
        "schema": ROLE_SCHEMA, "role": role, "protocol_sha256": sha(protocol),
        "fit_sha256": sha(work / "fit.json"), "authorization_sha256": authorization,
        "centers": observations, "summary": gates, "closure": closure,
        "matched_layout_contrasts": contrasts, "teacher_mass_distance_means": TEACHER["teacher_means"](role_rows, mass_distances),
        "density_and_head_derivative_checks": density, "locked_candidate": candidate, "passed": passed,
        "D4_amplitude_passed": amplitude, "D4_directional_residual_confirmed": False,
        "may_start_D4": False, "held": plan["held"],
    }


def audit_training(work, plan, fit):
    """Verify paired budgets, fit custody and independent signed limits."""
    settings = plan["training"]
    cfg = plan["model"]
    lock_path = work / "execution-lock.json"
    lock = read(lock_path)
    for file, pin in lock["input_sha256"].items():
        require(sha(Path(file)) == pin, f"Coverage execution dependency changed: {file}")
    fit_input = read(work / "fit-input.json")
    require(fit_input["weak_axes"] == fit["weak_axes"] and fit_input["historical_initializer_fit_sha256"] == sha(WEAK_SOURCE)
            and fit_input["continuity_sha256"] == sha(work / "continuity.json")
            and fit_input["engineering_sha256"] == sha(work / "fit-engineering.json")
            and fit_input["weak_mask_source_sha256"] == sha(Path(plan["coverage"]["common_weak_mask"])),
            "Coverage fit did not retain the common mask, archived initializer or paired prerequisites")
    ledger = {}
    for role, layout in zip(FIT_ROLES, LAYOUTS, strict=True):
        folder = work / "cohort" / role
        rows = read(folder / "registry.json")["centers"]
        receipt = fit_input["layouts"][layout]
        require(len(rows) == 22 and all(row["role"] == role for row in rows)
                and receipt["fit_centers"] == [row["id"] for row in rows]
                and receipt["fitting_draws"] == len(rows) * 16,
                f"Layout {layout} fitting denominator changed")
        token_path, label_path = (folder / name for name in ("joint-feasible-token.json", "teacher-labels.json"))
        token = read(token_path)
        require(token["role"] == role and token["fully_passed"] and token["weak_axes"] == fit["weak_axes"]
                and token["passed_centers"] == token["verified_centers"] == 22
                and token["input_sha256"] == sha(folder / "feasible-input.json")
                and token["result_sha256"] == sha(folder / "joint-feasible.json")
                and token["independent_sha256"] == sha(folder / "joint-feasible-independent.json")
                and token["fit_labels_sha256"] == sha(label_path) == receipt["teacher_labels_sha256"]
                and receipt["joint_feasibility_token_sha256"] == sha(token_path),
                f"Layout {layout} did not use its independently signed fit-only labels")
        panel = work / "panel"
        preparation = read(panel / f"{role}-preparation.json")
        axis_audit = read(folder / "axes" / "formal-axis-audit.json")
        require(preparation["role"] == role and preparation["n_centers"] == len(rows)
                and preparation["n_G_P_pairs"] == 16*len(rows)
                and preparation["authorization_sha256"] == fit["protocol_sha256"]
                and set(receipt["fit_panel_custody"]) == {row["id"] for row in rows}
                == set(preparation["centers_sha256"]),
                f"Layout {layout} fitting preview or center custody changed")
        for row in rows:
            center = row["id"]
            lineage = receipt["fit_panel_custody"][center]
            key = panel / f"{center}.json"
            chart = folder / "axes" / f"{center}-axes.npz"
            require(sha(key) == lineage["panel_receipt_sha256"] == preparation["centers_sha256"][center]
                    and sha(key.with_suffix(".npz")) == lineage["panel_sha256"]
                    and sha(chart) == lineage["axes_sha256"] == axis_audit["centers"][center]["axis_file_sha256"],
                    f"Fit center payload changed: {center}")
        for seed in cfg["seeds"]:
            descriptors = set()
            for variant in ("baseline", "mass", "split"):
                name = f"{layout}_{variant}_{seed}"
                record = fit["records"][name]
                trajectory = work / record["trajectory"]["file"]
                require(trajectory.resolve().is_relative_to(work.resolve())
                        and sha(trajectory) == record["trajectory"]["sha256"],
                        f"Coverage trace changed: {name}")
                with np.load(trajectory, allow_pickle=False) as checkpoint:
                    trace = checkpoint["trajectory"]
                require(trace.shape == (192, len(fit["trajectory_columns"])) and np.isfinite(trace).all()
                        and record["updates"] == settings["updates"] == 192 and record["parameter_count"] == 4562
                        and len(record["updates_per_center"]) == len(rows)
                        and sum(record["updates_per_center"]) == 192 * settings["batch_size"] == 3072,
                        f"Coverage comparison did not retain width or update budget: {name}")
                columns = dict(zip(fit["trajectory_columns"], trace.T, strict=True))
                audit_gradient_budget(columns, variant, settings, name)
                descriptors.add((record["batch_sha256"], record["vp_sha256"], record["initial_state_sha256"],
                                 tuple(record["updates_per_center"])))
                groups = defaultdict(list)
                for center, count in zip(rows, record["updates_per_center"], strict=True):
                    groups[center["layer"]].append(count)
                totals = [sum(group) for group in groups.values()]
                require(max(totals)-min(totals) <= 1 and all(max(g)-min(g) <= 1 for g in groups.values()),
                        f"Coverage layer exposures changed: {name}")
                require((columns["total_gradient_norm"] <= settings["gradient_absolute_cap"]).all(),
                        f"Coverage gradient absolute cap exceeded: {name}")
                ledger[name] = {"updates": record["updates"], "parameter_count": record["parameter_count"],
                                "wall_seconds": record["wall_seconds"], "cpu_seconds": record["cpu_seconds"],
                                "layout": layout, "trajectory_sha256": sha(trajectory)}
            require(len(descriptors) == 1, f"Physical rows, batches or VP are not paired within {layout}/{seed}")
    previous = read(WEAK_SOURCE)
    for seed in cfg["seeds"]:
        require({fit["records"][f"{arm}_{seed}"]["initial_state_sha256"] for arm in ARMS}
                == {previous["records"][f"baseline_{seed}"]["initial_state_sha256"]},
                "Archived same initial numerical state was not used across layouts")
    require(sum(x["updates"] for x in ledger.values()) == fit["paired_updates"] == 2304,
            "Coverage update denominator differs")
    return ledger


def audit_gradient_budget(columns, treatment, settings, name):
    """Replay separately clipped weak-sign and mass terms from the trace."""
    weights = ({"mass": .25, "positive": 0., "negative": 0.} if treatment == "mass" else
               settings["split_gradient_caps"] if treatment == "split" else
               {"mass": 0., "positive": 0., "negative": 0.})
    base_norm = columns["sum_base_norms"]
    epsilon = 8 * np.finfo(float).eps
    penalties = {"mass": "mass_loss", "positive": "weak_positive_hinge", "negative": "weak_negative_hinge"}
    total = np.zeros_like(base_norm)
    ratios = np.zeros_like(base_norm)
    for term, bound in weights.items():
        norm, coefficient, ratio = (columns[f"{term}_{suffix}"] for suffix in (
            "grad_norm", "coefficient", "effective_ratio",
        ))
        factor = (np.divide(bound*base_norm, norm, out=np.ones_like(norm), where=norm > 0).clip(0, 1)
                  if bound else np.zeros_like(norm))
        measured = np.divide(coefficient*norm, base_norm, out=np.zeros_like(norm), where=base_norm > 0)
        require(np.allclose(coefficient, factor, atol=epsilon, rtol=1e-12)
                and np.allclose(ratio, measured, atol=epsilon, rtol=1e-12)
                and (0 <= ratio).all() and (ratio <= bound+epsilon).all()
                and (columns[penalties[term]] >= 0).all(),
                f"Coverage {term} gradient budget or objective changed: {name}")
        total += coefficient*columns[penalties[term]]
        ratios += measured
    base_objective = sum(weight*columns[term] for term, weight in settings["base_loss"].items())
    require(np.allclose(total, columns["applied_aux_value"], atol=epsilon, rtol=1e-12)
            and np.allclose(ratios, columns["sum_component_ratios"], atol=epsilon, rtol=1e-12)
            and np.allclose(total+base_objective, columns["total_loss"], atol=epsilon, rtol=1e-12)
            and (ratios <= .25+epsilon).all()
            and (columns["aux_ratio"] <= ratios+epsilon).all() and (columns["aux_ratio"] >= 0).all(),
            f"Combined coverage auxiliary exceeds the original cap or changes the four base terms: {name}")


def audit_continuity(work, protocol, plan):
    path = work / "continuity.json"
    receipt = read(path)
    cfg = plan["coverage"]["continuation"]
    names = {f"{arm}_{seed}" for arm in cfg["arms"] for seed in SEEDS}
    require(receipt["schema"] == "tdcii-v1961-d3-coverage-continuity-v1"
            and receipt["protocol_sha256"] == sha(protocol)
            and receipt["execution_lock_sha256"] == sha(work / "execution-lock.json")
            and receipt["historical_fit_sha256"] == sha(WEAK_SOURCE)
            and receipt["historical_fit_sha256"] == plan["input_sha256"][str(WEAK_SOURCE)]
            and receipt["original_192_all_bitwise"] and receipt["exact_step_137_resume_all"]
            and receipt["checkpoint_steps"] == cfg["checkpoints"]
            and receipt["held"] == plan["held"] and set(receipt["records"]) == names,
            "Old-fit-only continuation does not match its frozen budget or restart")
    for key, entry in receipt["records"].items():
        record = work / entry["file"]
        require(sha(record) == entry["sha256"], f"Coverage continuation changed: {key}")
        completed = read(record)
        require(completed["metadata"]["updates"] == cfg["end_steps"]
                and set(completed["fixed_fit_centers"]) == {str(i) for i in cfg["checkpoints"]}
                and completed["exact_step_137_resume"]
                and all(sha(work / completed[other]["file"]) == completed[other]["sha256"]
                        for other in ("trace", "checkpoints")),
                f"Coverage continuation was incomplete: {key}")
    return sha(path)


def exact_role_replay(work, protocol, inputs, role, candidate, authorization):
    path = work / (role.replace("_", "-") + ".json")
    archived = read(path)
    computed = evaluate_role(work, protocol, inputs, role, candidate, authorization, saved=archived)
    require(computed == archived, f"Independent physical and gate replay differs for {role}")
    return {"receipt_sha256": sha(path), **{name: computed[name] for name in
            ("summary", "closure", "matched_layout_contrasts", "teacher_mass_distance_means",
             "density_and_head_derivative_checks", "passed", "D4_amplitude_passed")}}


def audit(work, protocol, inputs):
    plan, fit, *_ = inputs
    training = audit_training(work, plan, fit)
    continuation_sha = audit_continuity(work, protocol, plan)
    candidate, lock_sha = verified_selection_lock(work, protocol, fit)
    selection = exact_role_replay(work, protocol, inputs, "selection", None, sha(work / "fit.json"))
    outcome = {"selection": selection}
    if candidate is None:
        require(not (work / "cohort" / "independent_retest").exists()
                and not (work / "independent-retest.json").exists()
                and not (work / "panel" / "independent_retest-preparation.json").exists(),
                "Independent retest was opened after an empty model selection")
        promoted, amplitude = False, False
        reason = "no_candidate_passed_common_selection"
    else:
        outcome["independent_retest"] = exact_role_replay(
            work, protocol, inputs, "independent_retest", candidate, lock_sha)
        promoted = outcome["independent_retest"]["passed"]
        amplitude = promoted and all(row["D4_amplitude_passed"] for row in outcome.values())
        reason = ("signed_independent_direction_attribution_pending" if amplitude else
                  "fixed_axis_calibration_gates_not_closed")
    return {
        "schema": "tdcii-v1961-d3-coverage-independent-audit-v1",
        "protocol_sha256": sha(protocol), "fit_sha256": sha(work / "fit.json"),
        "selection_lock_sha256": lock_sha, "continuity_sha256": continuation_sha, "training": training, "roles": outcome,
        "locked_candidate": candidate, "promoted": promoted, "amplitude_closed": amplitude,
        "retest_opened": "independent_retest" in outcome,
        "may_start_D4": False, "D4_reason": reason,
        "fixed_observation_covariance_derivative_certified": False, "held": plan["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "independent_retest", "audit"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    inputs = planned_inputs(WORK, PLAN)
    plan, fit, *_ = inputs
    if args.stage == "audit":
        require(args.out is not None, "Write independent audit to an explicit new path")
        outcome = audit(WORK, PLAN, inputs)
        write(args.out, outcome)
        shown = ("locked_candidate", "promoted", "retest_opened", "may_start_D4")
    else:
        require(args.out is None, "Coverage roles use write-once canonical output paths")
        audit_training(WORK, plan, fit)
        audit_continuity(WORK, PLAN, plan)
        if args.stage == "selection":
            require(not (WORK / "cohort" / "independent_retest").exists()
                    and not (WORK / "selection-lock.json").exists(),
                    "Common selection precedes independent retest materialization")
            candidate, authorization = None, sha(WORK / "fit.json")
        else:
            candidate, authorization = verified_selection_lock(WORK, PLAN, fit)
            require(candidate is not None, "Independent retest is sealed after an empty selection")
        outcome = evaluate_role(WORK, PLAN, inputs, args.stage, candidate, authorization)
        path = WORK / (args.stage.replace("_", "-") + ".json")
        write(path, outcome)
        if args.stage == "selection":
            candidate = outcome["locked_candidate"]
            write(WORK / "selection-lock.json", {
                "schema": LOCK_SCHEMA, "protocol_sha256": sha(PLAN), "selection_sha256": sha(path),
                "fit_sha256": sha(WORK / "fit.json"), "model_states": fit["model_states"],
                "locked_candidate": candidate, "candidate_passed_both_seeds": candidate is not None,
                "independent_retest_authorized": candidate is not None, "held": plan["held"],
            })
        shown = ("locked_candidate", "passed", "may_start_D4")
    print(json.dumps({field: outcome[field] for field in shown}))


if __name__ == "__main__":
    main()
