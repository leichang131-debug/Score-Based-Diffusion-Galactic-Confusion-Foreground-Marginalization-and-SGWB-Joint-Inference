#!/usr/bin/env python3
"""Independently reconstruct D3 teacher training, numerical endpoints and gates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy

import numpy as np

WORK = Path("results/research/route-b/v1961-d3-teacher")
PLAN = Path("configs/research/route-b/v1961-d3-teacher/protocol.json")
SCRIPTS = Path("scripts/research/route-b")
REPLAY = runpy.run_path(str(SCRIPTS / "audit-tdcii-v1961-d3-followup.py"))
read, sha, require = (REPLAY[key] for key in ("read", "sha", "require"))


def verified_state_load(work, fit, plan):
    loader = REPLAY["load_states"]
    bindings = loader.__globals__
    previous = bindings["ARM_SCALE"]
    bindings["ARM_SCALE"] = set()
    try:
        return loader(work, fit, plan)
    finally:
        bindings["ARM_SCALE"] = previous


def fit_trajectory_audit(work, fit, plan, rows):
    settings = plan["training"]
    fields = fit["trajectory_columns"]
    result = {}
    for seed in plan["model"]["seeds"]:
        paired = set()
        for arm in settings["arms"]:
            key = f"{arm}_{seed}"
            record = fit["records"][key]
            info = record["trajectory"]
            path = work / info["file"]
            require(path.resolve().is_relative_to(work.resolve()) and sha(path) == info["sha256"],
                    f"Trajectory changed {key}")
            with np.load(path, allow_pickle=False) as data:
                trace = data["trajectory"]
            require(trace.shape == (192, len(fields)) and np.isfinite(trace).all()
                    and record["updates"] == 192 and record["parameter_count"] == 4562,
                    f"Budget or width differs {key}")
            col = dict(zip(fields, trace.T, strict=True))
            n, aux = col["sum_base_norms"], col["aux_gradient_norm"]
            factor = np.divide(.25*n, aux, out=np.ones_like(aux), where=aux > 0).clip(0, 1)
            if arm == "baseline":
                factor = np.zeros_like(factor)
            applied = col["aux_coefficient"]
            measured = np.divide(applied*aux, n, out=np.zeros_like(aux), where=n > 0)
            base_loss = sum(scale*col[name] for name, scale in settings["base_loss"].items())
            require(np.allclose(applied, factor, atol=1e-14, rtol=1e-12)
                    and np.allclose(measured, col["aux_ratio"], atol=1e-14, rtol=1e-12)
                    and (measured <= .25).all() and (measured >= 0.).all()
                    and (col["total_gradient_norm"] <= settings["gradient_absolute_cap"]).all()
                    and np.allclose(base_loss+applied*col["aux_loss"], col["total_loss"], atol=1e-14, rtol=1e-12),
                    f"Gradient cap or original objective changed {key}")
            mass, bilateral, legacy = (col[name] for name in ("mass_loss", "bilateral_loss", "legacy_aux"))
            require(all((value >= 0.).all() for value in (mass, bilateral, legacy)),
                    f"Negative auxiliary term {key}")
            expected_auxiliary = dict(baseline=legacy, existing=legacy, mass=mass, bilateral=bilateral,
                                      combined=.5*(mass+bilateral))[arm]
            require(np.allclose(col["aux_loss"], expected_auxiliary, atol=1e-15, rtol=1e-13),
                    f"Arm objective differs from the frozen comparison {key}")
            visits = record["updates_per_center"]
            paired.add((record["batch_sha256"], record["vp_sha256"],
                        record["initial_state_sha256"], tuple(visits)))
            require(len(visits) == len(rows) and sum(visits) == 192*16, f"Incomplete fit budget {key}")
            groups = defaultdict(list)
            for row, count in zip(rows, visits, strict=True):
                groups[row["layer"]].append(count)
            layer_counts = [sum(counts) for counts in groups.values()]
            require(max(layer_counts)-min(layer_counts) <= 1
                    and all(max(v)-min(v) <= 1 for v in groups.values()), "Balanced layer exposure changed")
            result[key] = dict(updates=record["updates"], max_aux_ratio=float(max(measured)),
                               cap_hits=int(np.count_nonzero(np.isclose(measured, .25, rtol=0, atol=1e-12))),
                               fit_draws=sum(visits), parameter_count=record["parameter_count"],
                               wall_seconds=float(record["wall_seconds"]), cpu_seconds=float(record["cpu_seconds"]))
        require(len(paired) == 1, "Training arms used different data, initial weights or noise")
    require(sum(r["updates"] for r in result.values()) == fit["paired_updates"] == 1_920,
            "Wrong registered update denominator")
    return result


def teacher_metric_audit(chart, target, entry):
    with np.load(chart, allow_pickle=False) as data:
        gram = data["gram"]
    vector = np.asarray(target)
    denom = float(np.dot(vector, gram @ vector))
    values = {}
    for key, model in entry["models"].items():
        residual = np.asarray(model["mass"]) - vector
        numer = float(np.dot(residual, gram @ residual))
        point = numer/max(1e-12, denom)
        saved = model["metrics"]["teacher_mass_error"]
        require(np.allclose([saved["point"], saved["numerator"], saved["teacher_norm_squared"]],
                            [point, numer, denom], atol=1e-14, rtol=5e-13),
                "Recorded physical mass distance differs")
        values[key] = point
    return values


def teacher_means(rows, by_center):
    layers = defaultdict(list)
    for row in rows:
        layers[row["layer"]].append(by_center[row["id"]])
    keys = next(iter(by_center.values()))
    return {key: {"equal_strata": float(np.mean([np.mean([r[key] for r in group]) for group in layers.values()])),
                  "equal_centers": float(np.mean([v[key] for v in by_center.values()]))} for key in keys}


def analyze_role(work, plan, role, states, weak, axes, fit_path, authorization):
    folder = work / "cohort" / role
    rows = read(folder / "registry.json")["centers"]
    require(len(rows) == 16 and all(row["role"] == role for row in rows), "Role denominator differs")
    file = work / (role.replace("_", "-") + ".json")
    raw = read(file)
    require(raw["role"] == role and raw["fit_sha256"] == sha(fit_path)
            and raw["authorization_sha256"] == authorization and raw["held"] == plan["held"],
            "Role authorization or held policy differs")
    require([r["id"] for r in raw["centers"]] == [r["id"] for r in rows], "Role centers reordered")
    panel = work / "panel"
    panel_meta = read(panel / f"{role}-preparation.json")
    require(panel_meta["authorization_sha256"] == authorization and panel_meta["n_centers"] == 16
            and panel_meta["n_G_P_pairs"] == 256, "Model-facing panel not authorized")
    independent = folder / "joint-feasible-independent.json"
    joint = read(independent)
    token = read(folder / "joint-feasible-token.json")
    require(token["independent_sha256"] == sha(independent) and joint["fully_passed"]
            and joint["verified_centers"] == 16 and joint["weak_axes"] == weak,
            "Incomplete independent feasible packet")
    if role == "independent_retest":
        arms = ("baseline", "existing", raw["locked_candidate"])
        states = {key: state for key, state in states.items() if key.rsplit("_", 1)[0] in arms}
        plan = {**plan, "training": {**plan["training"], "arms": list(arms)}}
    target_result = folder / "joint-feasible.json"
    require(token["result_sha256"] == sha(target_result)
            and token["input_sha256"] == sha(folder/"feasible-input.json"), "Role oracle lineage differs")
    witnesses = read(target_result)["centers"]
    endpoints, density, mass_points = {}, {}, {}
    # The inherited replayer accepts a zero bound; the supplied states
    # contain the original head layout with no group-shift coefficients.
    replay_plan = {**plan, "model": {**plan["model"], "group_shift": {"bound": 0.}}}
    for row, entry in zip(rows, raw["centers"], strict=True):
        name = row["id"]
        chart = folder / "axes" / f"{name}-axes.npz"
        receipt = panel / f"{name}.json"
        lineage = entry["custody"]
        require(sha(chart) == lineage["axes_sha256"] == joint["centers"][name]["axis_sha256"]
                and sha(receipt) == lineage["panel_receipt_sha256"] == panel_meta["centers_sha256"][name]
                and sha(receipt.with_suffix(".npz")) == lineage["panel_sha256"], "Role packet changed")
        target = witnesses[name]["witness"]["m"]
        require(entry["joint_feasible"]["m"] == target, "Evaluation silently replaced the oracle")
        mass_points[name] = teacher_metric_audit(chart, target, entry)
        endpoints[name], density[name] = REPLAY["audit_center"](
            row, entry, states, weak, replay_plan, chart, axes)
    gates = REPLAY["role_gate"](plan, rows, endpoints)
    closure = {arm: {str(seed): REPLAY["closure_gate"](plan, rows, endpoints, joint["centers"], arm, seed)
                     for seed in plan["model"]["seeds"]} for arm in gates}
    REPLAY["verify_summary"](gates, closure, raw["summary"])
    return dict(receipt_sha256=sha(file), centers=16, gates=gates, closure=closure,
                teacher_mass_distance_means=teacher_means(rows, mass_points),
                density_and_head_derivative_checks=density)


def decision(results, plan, locked_candidate):
    selection = results["selection"]["gates"]
    candidate = next((arm for arm in plan["training"]["selection_priority"] if selection[arm]["passes"]), None)
    require(candidate == locked_candidate, "Selection lock disagrees with independent role replay")
    if candidate is None:
        require("independent_retest" not in results, "Empty lock cannot authorize independent retest")
        return dict(locked_candidate=None, promoted=False, amplitude_closed=False, may_start_D4=False,
                    D4_reason="no_candidate_passed_selection")
    retest = results["independent_retest"]["gates"][candidate]["passes"]
    amplitude = retest and all(row["passed"] for role in results.values()
                               for seed in role["closure"][candidate].values() for row in seed.values())
    reason = ("signed_independent_direction_attribution_pending" if amplitude else
              "fixed_axis_calibration_gates_not_closed")
    return dict(locked_candidate=candidate, promoted=retest, amplitude_closed=amplitude,
                may_start_D4=False, D4_reason=reason)


def audit(work, protocol):
    plan = read(protocol)
    require(plan["schema"] == "tdcii-v1961-d3-teacher-v1" and all(plan["held"].values())
            and not plan["historical_source_sha256_passed"], "Invalid scientific or held scope")
    for file, pin in plan["input_sha256"].items():
        require(sha(Path(file)) == pin, f"Changed pinned input {file}")
    fit_path, lock_path = work / "fit.json", work / "selection-lock.json"
    fit, lock = read(fit_path), read(lock_path)
    execution_path, input_path = work/"execution-lock.json", work/"fit-input.json"
    require(sha(execution_path) == fit["execution_lock_sha256"]
            and sha(input_path) == fit["fit_input_sha256"]
            and fit["protocol_sha256"] == lock["protocol_sha256"] == sha(protocol)
            and lock["fit_sha256"] == sha(fit_path) and lock["selection_sha256"] == sha(work/"selection.json")
            and lock["model_states"] == fit["model_states"], "Training or selection lock changed")
    execution = read(execution_path)
    for file, pin in execution["input_sha256"].items():
        require(sha(Path(file)) == pin, f"Changed execution input {file}")
    fit_cohort = work/"cohort"/"fit"
    rows = read(fit_cohort/"registry.json")["centers"]
    weak = fit["weak_axes"]
    used = read(input_path)
    require(used["fit_centers"] == [row["id"] for row in rows] and used["fitting_draws"] == 256
            and len(weak) == len(set(weak)) == 64 and weak == used["weak_axes"],
            "Fit uses different center, weak-label or draw scope")
    token_path, label_path = (fit_cohort/f for f in ("joint-feasible-token.json", "teacher-labels.json"))
    token = read(token_path)
    require(token["verified_centers"] == token["passed_centers"] == 16
            and token["fully_passed"] and token["weak_axes"] == weak
            and token["independent_sha256"] == sha(fit_cohort/"joint-feasible-independent.json")
            and used["joint_feasibility_token_sha256"] == sha(token_path)
            and used["teacher_labels_sha256"] == sha(label_path)
            and used["engineering_sha256"] == sha(work/"fit-engineering.json"),
            "Fit-only teacher token or engineering is invalid")
    fit_panel = read(work/"panel/fit-preparation.json")
    require(fit_panel["authorization_sha256"] == sha(protocol) and fit_panel["n_centers"] == 16
            and set(used["fit_panel_custody"]) == {r["id"] for r in rows}, "Fit panel authorization differs")
    signed = read(fit_cohort/"joint-feasible-independent.json")["centers"]
    for center, lineage in used["fit_panel_custody"].items():
        panel = work/"panel"/f"{center}.json"
        chart = fit_cohort/"axes"/f"{center}-axes.npz"
        require(sha(panel) == lineage["panel_receipt_sha256"] == fit_panel["centers_sha256"][center]
                and sha(panel.with_suffix(".npz")) == lineage["panel_sha256"]
                and sha(chart) == lineage["axes_sha256"] == signed[center]["axis_sha256"],
                "Fit input changed after teacher supervision")
    states = verified_state_load(work, fit, plan)
    training = fit_trajectory_audit(work, fit, plan, rows)
    with np.load(work.parent/"v193-step064"/"frames.npz", allow_pickle=False) as data:
        axes = data[plan["model"]["fixed_axis_key"]]
    require(axes.shape == (2, 128, 4740) and np.max(abs(axes@axes.transpose(0, 2, 1)-np.eye(128))) <= 1e-10,
            "Inherited fixed basis changed")
    fit_metrics = fit["fit_center_metrics"]
    require([r["id"] for r in fit_metrics] == [r["id"] for r in rows], "Fit bench denominator changed")
    targets = read(label_path)["centers"]
    fit_mass = {r["id"]: teacher_metric_audit(fit_cohort/"axes"/f"{r['id']}-axes.npz",
                                               targets[r["id"]]["m"], entry)
                for r, entry in zip(rows, fit_metrics, strict=True)}
    results = {"selection": analyze_role(work, plan, "selection", states, weak, axes, fit_path, sha(fit_path))}
    retest_dir = work/"cohort"/"independent_retest"
    retest_file = work/"independent-retest.json"
    if lock["locked_candidate"] is not None:
        results["independent_retest"] = analyze_role(work, plan, "independent_retest", states, weak, axes,
                                                   fit_path, sha(lock_path))
    else:
        require(not retest_dir.exists() and not retest_file.exists()
                and not (work/"panel"/"independent_retest-preparation.json").exists(),
                "Independent retest files found after a nonqualifying lock")
    outcome = decision(results, plan, lock["locked_candidate"])
    return dict(schema="tdcii-v1961-d3-teacher-independent-audit-v1", protocol_sha256=sha(protocol),
                fit_sha256=sha(fit_path), fit_only_teacher_sha256=sha(label_path), fit_teacher_token_sha256=sha(token_path),
                selection_lock_sha256=sha(lock_path), training=training, roles=results,
                fitting_teacher_mass_distance_means=teacher_means(rows, fit_mass), **outcome,
                retest_opened="independent_retest" in results, held=plan["held"],
                fixed_observation_covariance_derivative_certified=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    result = audit(WORK, PLAN)
    with opts.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    summary = ("locked_candidate", "promoted", "retest_opened", "may_start_D4")
    print(json.dumps({name: result[name] for name in summary}))


if __name__ == "__main__":
    main()
