#!/usr/bin/env python3
"""Independently replay locked D3 heads, numerical risk envelopes and release decisions."""

import argparse
from collections import defaultdict
from fractions import Fraction
import math
from pathlib import Path
import runpy

import numpy as np
from scipy.special import expit

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization

WORK = Path("results/research/route-b/v1961-d3-followup")
PLAN = Path("configs/research/route-b/v1961-d3-followup/protocol.json")
SCRIPTS = Path("scripts/research/route-b")
REFERENCE = runpy.run_path(str(SCRIPTS / "audit-tdcii-v1961-d3-physical-fit.py"))
read, sha, require, exact = (REFERENCE[k] for k in ("read", "digest", "require", "exact"))
RISK_NAMES = ("excess", "undershoot")
TENSOR = "full_tensor_delta_vs_D"
ROLES = ("selection", "independent_retest")
ARM_SCALE = {"group", "combined"}


def replay(theta, state, bounds, scale_bound):
    q = 2 * (theta - bounds[:, 0]) / np.ptp(bounds, axis=1) - 1
    hidden = np.tanh(q @ state["hidden_in"] + state["hidden_bias"])
    logits = state["output_bias"] + hidden @ state["hidden_out"]
    derivative = (state["hidden_in"] * (1 - hidden**2)) @ state["hidden_out"]
    if "group_shift" in state:
        a, b, c = q[[0, 6, 7]]
        feature = np.array([a, b, c, a*b, a*c, b*c])
        jacobian = np.zeros((10, 6))
        jacobian[0] = (1, 0, 0, b, c, 0)
        jacobian[6] = (0, 1, 0, a, 0, c)
        jacobian[7] = (0, 0, 1, 0, a, b)
        shift = np.tanh(feature @ state["group_shift"])
        logits[2:] += np.repeat(scale_bound * shift, 128)
        derivative[:, 2:] += np.repeat(
            scale_bound * (jacobian @ state["group_shift"]) * (1 - shift**2), 128, axis=1)
    return logits, derivative


def prediction(logits, cap, lam):
    pi = np.exp(logits[:2] - max(logits[:2]))
    pi /= sum(pi)
    activation = expit(logits[2:].reshape(2, 128))
    delta = np.nextafter(cap, 0.) * activation**.25
    mass = (2 * lam * pi[:, None] * delta**4).ravel()
    return pi, delta, mass, activation


def load_states(work, fit, plan):
    seeds = plan["model"]["seeds"]
    arms = plan["training"]["arms"]
    keys = {f"{arm}_{seed}" for seed in seeds for arm in arms}
    require(set(fit["model_states"]) == set(fit["records"]) == keys, "Missing or extra training arm")
    width = plan["model"]["width"]
    shapes = {"hidden_in": (10, width), "hidden_bias": (width,),
              "hidden_out": (width, 258), "output_bias": (258,)}
    result = {}
    for key, record in fit["model_states"].items():
        path = work / record["file"]
        require(path.resolve().is_relative_to(work.resolve()) and sha(path) == record["sha256"], "Unbound EMA")
        with np.load(path, allow_pickle=False) as data:
            shape = dict(shapes)
            if key.rsplit("_", 1)[0] in ARM_SCALE:
                shape["group_shift"] = (6, 2)
            require(("group_shift" in data) == ("group_shift" in shape), "Wrong conditioned arm layout")
            require(tuple(data["axis_shape"]) == (2, 128, 4740), "Changed frame on model checkpoint")
            result[key] = {name: data[name] for name in shape}
        require(all(x.shape == shape[name] and x.dtype == np.float64 and np.isfinite(x).all()
                    for name, x in result[key].items()), "Malformed model state")
    return result


def audit_training(work, fit, plan, fit_rows):
    settings, model = plan["training"], plan["model"]
    fields = fit["trajectory_columns"]
    result = {}
    for seed in model["seeds"]:
        matched = None
        for arm in settings["arms"]:
            name = f"{arm}_{seed}"
            receipt = fit["records"][name]
            require(receipt["updates"] == settings["updates"], "Wrong update count")
            trace = receipt["trajectory"]
            path = work / trace["file"]
            require(path.resolve().is_relative_to(work.resolve()) and sha(path) == trace["sha256"],
                    "Unbound training trajectory")
            with np.load(path, allow_pickle=False) as data:
                array = data["trajectory"]
            require(array.shape == (settings["updates"], len(fields)) and np.isfinite(array).all(),
                    "Incomplete optimizer trajectory")
            x = {key: array[:, fields.index(key)] for key in fields}
            grads, raw, coef = x["sum_base_norms"], x["aux_gradient_norm"], x["aux_coefficient"]
            expected = np.minimum(1., np.divide(settings["aux_gradient_ratio_cap"] * grads, raw,
                                                out=np.ones_like(raw), where=raw > 0))
            if arm == "baseline":
                expected[:] = 0
            ratios = np.divide(raw * coef, grads, out=np.zeros_like(raw), where=grads > 0)
            loss = sum(weight*x[key] for key, weight in settings["base_loss"].items()) + coef*x["aux_loss"]
            require(np.allclose(expected, coef, atol=1e-14, rtol=1e-13)
                    and np.allclose(loss, x["total_loss"], atol=1e-14, rtol=1e-13)
                    and np.allclose(ratios, x["aux_ratio"], atol=1e-14, rtol=1e-13)
                    and (ratios <= settings["aux_gradient_ratio_cap"]).all()
                    and (x["total_gradient_norm"] <= settings["gradient_absolute_cap"]).all(),
                    "Original main losses or auxiliary gradient budget changed")
            require(receipt["parameter_count"] == (4562+12*(arm in ARM_SCALE))
                    and receipt["initial_group_shift_zero"] == (arm in ARM_SCALE),
                    "Conditioned arm count or initialization differs")
            schedule = (receipt["batch_sha256"], receipt["vp_sha256"], receipt["initial_state_sha256"],
                        receipt["updates_per_center"])
            require(matched is None or matched == schedule, "Paired seeds did not use identical training data/noise")
            matched = schedule
            visits = schedule[-1]
            if isinstance(visits, dict):
                require(set(visits) == {r["id"] for r in fit_rows}, "Wrong fitted center")
                visits = [visits[r["id"]] for r in fit_rows]
            require(len(visits) == len(fit_rows)
                    and sum(visits) == settings["batch_size"] * settings["updates"],
                    "Training examples differ from the frozen budget")
            layers = defaultdict(list)
            for row, count in zip(fit_rows, visits, strict=True):
                layers[row["layer"]].append(count)
            exposures = [sum(counts) for counts in layers.values()]
            require(max(exposures) - min(exposures) <= 1, "Stratum exposure balance changed")
            require(all(max(counts)-min(counts) <= 1 for counts in layers.values()),
                    "Within-layer exposure balance changed")
            result[name] = dict(updates=receipt["updates"], draws=sum(visits), max_aux_ratio=float(max(ratios)),
                                cap_hits=int(np.count_nonzero(np.isclose(ratios, .25, rtol=0, atol=1e-14))),
                                batch_sha256=schedule[0], vp_sha256=schedule[1])
    require(sum(r["updates"] for r in result.values()) == fit["paired_updates"], "Partial training budget")
    return result


def verify_radius(metrics, val):
    claimed = {"excess": metrics["weak"]["excess"]["interval"],
               "undershoot": metrics["weak"]["undershoot"]["interval"],
               TENSOR: metrics["tensor"]["delta_interval"]}
    for name, (lo, hi) in claimed.items():
        require(exact(lo) <= val[name][0] <= val[name][1] <= exact(hi),
                f"Stored {name} does not enclose the independent rational result")


def audit_center(row, entry, states, weak, plan, axis_path, axes):
    require(all(row[k] == entry[k] for k in ("id", "layer", "role", "theta"))
            and set(entry["models"]) == set(states), "Role membership or observation changed")
    with np.load(axis_path, allow_pickle=False) as data:
        g, gr, b, br = REFERENCE["arrays"](dict(data))
    bounds = np.asarray(plan["prior_bounds"])
    cap, lam = plan["model"]["delta_cap"], plan["model"]["lambda"]
    scale_bound = plan["model"]["group_shift"]["bound"]
    observations = np.vstack((np.cos(np.arange(4740)), np.sin(np.arange(4740)))) / 3
    endpoint_rows, checks = {}, {}
    for name, state in states.items():
        saved = entry["models"][name]
        theta = np.asarray(row["theta"])
        logits, gradient = replay(theta, state, bounds, scale_bound)
        pi, delta, mass, activation = prediction(logits, cap, lam)
        require(all(np.allclose(saved[field], replayed, rtol=5e-13, atol=2e-15)
                    for field, replayed in zip(("group_weights", "delta", "mass"), (pi, delta, mass), strict=True)),
                "Locked trained checkpoint does not reproduce the saved prediction")
        require(np.all(delta > 0) and np.all(delta < cap), "Displacement escaped intrinsic support")
        m = REFERENCE["exact_vector"](saved["mass"])
        REFERENCE["verify_caps"](m, saved["group_weights"][0])
        rational, _ = REFERENCE["physical_metrics"](g, gr, b, br, m, weak)
        verify_radius(saved["metrics"], rational)
        endpoint_rows[name] = rational
        zero = GroupedNormalization(axes, np.zeros_like(delta), pi, lam)
        expected_dd = gradient[:, 2:].reshape(10, 2, 128) * delta * (1-activation) / 4
        expected_pi = pi * (gradient[:, :2] - gradient[:, :2] @ pi[:, None])
        h = 2e-5 * np.ptp(bounds, axis=1) / 2
        gradient_error, probability_error = 0., 0.
        for j, offset in enumerate(np.diag(h)):
            upper, lower = [prediction(replay(theta+t*offset, state, bounds, scale_bound)[0], cap, lam)
                            for t in (1, -1)]
            gradient_error = max(gradient_error, float(np.max(abs((upper[1]-lower[1])/4e-5-expected_dd[j]))))
            probability_error = max(probability_error, float(np.max(abs((upper[0]-lower[0])/4e-5-expected_pi[j]))))
        checks[name] = {"mixing_normalization": float(abs(pi.sum()-1)),
                        "variance_identity": float(np.max(abs((1-delta**2)+delta**2-1))),
                        "zero_correction_nat": float(np.max(abs(zero.evaluate(observations).log_ratio))),
                        "head_gradient_error": gradient_error, "probability_gradient_error": probability_error}
        require(checks[name]["mixing_normalization"] <= 1e-8 and checks[name]["variance_identity"] <= 1e-10
                and checks[name]["zero_correction_nat"] <= 1e-7 and gradient_error <= 1e-6
                and probability_error <= 1e-6, "Fixed-basis density or head derivative regression failed")
    return endpoint_rows, checks


def pooled(groups, centers, arm, metric, equal_strata):
    rows = [centers[i][arm][metric] for group in groups for i in group]
    if equal_strata:
        rows = [tuple(sum(centers[i][arm][metric][j] for i in group) / len(group) for j in (0, 1))
                for group in groups]
    return tuple(sum(r[j] for r in rows) / len(rows) for j in (0, 1))


def role_gate(plan, rows, endpoints):
    model, settings = plan["model"], plan["training"]
    layers = {layer: [row["id"] for row in rows if row["layer"] == layer]
              for layer in sorted({row["layer"] for row in rows})}
    full = list(layers.values())
    pressure = [layers[layer] for layer in plan["pressure_layers"]]
    gates = {"all": (full, True), "all_equal_centers": (full, False),
             "pressure": (pressure, True), "pressure_equal_centers": (pressure, False)}
    gates.update({layer: ([layers[layer]], True) for layer in plan["focal_layers"]})
    results = {}
    for arm in settings["arms"]:
        if arm == "baseline":
            continue
        seed_results = {}
        for seed in model["seeds"]:
            current = f"{arm}_{seed}"
            baseline = f"baseline_{seed}"
            subsets = {}
            for label, (group, equal) in gates.items():
                tensor = pooled(group, endpoints, current, TENSOR, equal)
                risks = {}
                for metric in RISK_NAMES:
                    lo, _ = pooled(group, endpoints, baseline, metric, equal)
                    _, hi = pooled(group, endpoints, current, metric, equal)
                    limit = lo + max(exact(plan["weak_risk"]["absolute_noninferiority"]),
                                     exact(plan["weak_risk"]["relative_noninferiority"]) * lo)
                    risks[metric] = dict(candidate_upper=float(hi), original_limit=float(limit), passes=hi <= limit)
                subsets[label] = dict(tensor_upper=float(tensor[1]), tensor_passes=tensor[1] < 0, **risks)
            seed_results[str(seed)] = subsets
        def subset_passes(subset):
            return subset["tensor_passes"] and all(subset[k]["passes"] for k in RISK_NAMES)
        original = all(subset_passes(r[k]) for r in seed_results.values()
                       for k in ("all", "all_equal_centers"))
        original &= all(r[k]["tensor_passes"] for r in seed_results.values()
                        for k in ("pressure", "pressure_equal_centers"))
        focal = all(subset_passes(r[k]) for r in seed_results.values() for k in plan["focal_layers"])
        results[arm] = dict(original_passed=original, focal_passed=focal, passes=original and focal,
                            by_seed=seed_results)
    return results


def closure_gate(plan, rows, endpoints, joint, arm, seed):
    settings = plan["d4_gap_gate"]
    mask = {layer: [r["id"] for r in rows if r["layer"] == layer]
            for layer in {r["layer"] for r in rows}}
    groups = {"all": list(mask.values()), "all_equal_centers": [[r["id"]] for r in rows],
              **{layer: [mask[layer]] for layer in plan["focal_layers"]}}
    result = {}
    for label, members in groups.items():
        gain, gap = [], []
        for ids in members:
            gain.append(sum(-exact(joint[i]["verified_joint_upper"]) for i in ids) / len(ids))
            gap.append(sum(max(Fraction(0), endpoints[i][f"{arm}_{seed}"][TENSOR][1]
                               - exact(joint[i]["verified_relaxed_lower"])) for i in ids) / len(ids))
        gain_lower, gap_upper = sum(gain) / len(gain), sum(gap) / len(gap)
        ratio = gap_upper/gain_lower if gain_lower >= exact(settings["minimum_mean_oracle_gain"]) else None
        passed = (ratio <= exact(settings["max_gap_ratio"]) if ratio is not None
                  else gap_upper <= exact(settings["max_small_gap_absolute"]))
        result[label] = dict(joint_gain_lower=float(gain_lower), remaining_gap_upper=float(gap_upper),
                             relative_gap_upper=float(ratio) if ratio is not None else None,
                             passed=passed)
    return result


def verify_summary(outcomes, closure, claimed):
    for arm, record in outcomes.items():
        require(arm in claimed, "Arm missing from the runner verdict")
        report = claimed[arm]
        for seed, subsets in record["by_seed"].items():
            claimed_seed = report["seeds"][seed]
            for cohort, metrics in subsets.items():
                reported = claimed_seed["cohorts"][cohort]
                require(reported["strict_tensor_improvement"] == metrics["tensor_passes"],
                        f"Independent tensor decision differs for {arm}/{seed}/{cohort}")
                for name in RISK_NAMES:
                    require(reported["weak"][name]["passed"] == metrics[name]["passes"],
                            f"Independent weak decision differs for {arm}/{seed}/{cohort}/{name}")
                if cohort in closure[arm][seed]:
                    require(reported["D4_amplitude_gap"]["passed"] == closure[arm][seed][cohort]["passed"],
                            f"Independent amplitude closure differs for {arm}/{seed}/{cohort}")
        require(report["passed"] == record["passes"], f"Independent arm decision differs for {arm}")


def audit(work, protocol):
    plan = read(protocol)
    plan_sha = sha(protocol)
    require(plan["schema"] == "tdcii-v1961-d3-followup-v1" and all(plan["held"].values())
            and not plan["historical_source_sha256_passed"], "Wrong frozen scope")
    for file, pin in plan["input_sha256"].items():
        require(sha(Path(file)) == pin, f"Changed declared input {file}")
    fit_path, choice_path = work / "fit.json", work / "selection-lock.json"
    fit = read(fit_path)
    choice = read(choice_path)
    require(fit["protocol_sha256"] == plan_sha and choice["fit_sha256"] == sha(fit_path)
            and choice["selection_sha256"] == sha(work/"selection.json"), "Training or selection lock is broken")
    execution = work / "execution-lock.json"
    require(sha(execution) == fit["execution_lock_sha256"], "Training code lock is unbound")
    for file, pin in read(execution)["input_sha256"].items():
        require(sha(Path(file)) == pin, f"Changed execution code {file}")
    fit_input_path = work / "fit-input.json"
    used = read(fit_input_path)
    require(sha(fit_input_path) == fit["fit_input_sha256"]
            and sha(work/"joint-feasible-token.json") == used["joint_feasibility_token_sha256"]
            and sha(work/"fit-engineering.json") == used["engineering_sha256"], "Fit input is unbound")
    registry = read(work / "cohort" / "registry.json")["centers"]
    fit_rows = [c for c in registry if c["role"] == "fit"]
    axis_dir = work / "cohort" / "axes"
    joint_path = work / "joint-feasible-independent.json"
    joint = read(joint_path)
    token = read(work / "joint-feasible-token.json")
    require(token["fully_passed"] and token["independent_sha256"] == sha(joint_path)
            and token["result_sha256"] == sha(work/"joint-feasible.json")
            and token["input_sha256"] == sha(work/"cohort/feasible-input.json"), "Joint token is unbound")
    require(joint["fully_passed"] and joint["verified_centers"] == plan["cohort"]["total_centers"]
            and set(joint["centers"]) == {r["id"] for r in registry}, "Incomplete joint feasible audit")
    weak = fit["weak_axes"]
    require(len(weak) == len(set(weak)) == plan["joint_feasibility"]["weak_count"]
            and weak == joint["weak_axes"] == token["weak_axes"] == used["weak_axes"],
            "Model and joint audit used different weak masks")
    require(len(fit_rows) == plan["cohort"]["centers_per_role"], "Invalid fitting center denominator")
    states = load_states(work, fit, plan)
    require(used["fit_centers"] == [r["id"] for r in fit_rows]
            and used["fitting_draws"] == len(fit_rows)*plan["cohort"]["draws_per_center"],
            "Fit used wrong role or count")
    require(set(used["fit_panel_custody"]) == {r["id"] for r in fit_rows}, "Incomplete fit panel")
    for center, sources in used["fit_panel_custody"].items():
        panel = work / "panel" / f"{center}.json"
        require(sha(panel) == sources["panel_receipt_sha256"]
                and sha(panel.with_suffix(".npz")) == sources["panel_sha256"]
                and sources["axes_sha256"] == joint["centers"][center]["axis_sha256"],
                "Fit source payload changed")
    training = audit_training(work, fit, plan, fit_rows)
    with np.load(work.parent / "v193-step064" / "frames.npz", allow_pickle=False) as frame:
        axes = frame[plan["model"]["fixed_axis_key"]]
    orthogonality = float(np.max(abs(axes@axes.transpose(0, 2, 1)-np.eye(128))))
    require(axes.shape == (2, 128, 4740) and orthogonality <= 1e-10, "Axes lost orthogonality")
    outputs = {}
    for role in ROLES:
        rows = [row for row in registry if row["role"] == role]
        outcome = work / (role.replace("_", "-") + ".json")
        raw = read(outcome)
        require(raw["role"] == role and raw["fit_sha256"] == sha(fit_path) and raw["held"] == plan["held"],
                "Role receipt or hold policy differs")
        authorization = sha(choice_path if role == "independent_retest" else fit_path)
        panel_receipt = read(work / "panel" / (role + "-preparation.json"))
        require(raw["authorization_sha256"] == panel_receipt["authorization_sha256"] == authorization,
                "Physical model evaluation opened without predecessor lock")
        require([r["id"] for r in rows] == [r["id"] for r in raw["centers"]]
                and len(rows) == plan["cohort"]["centers_per_role"], "Incomplete role denominator")
        endpoints, regression = {}, {}
        for row, entry in zip(rows, raw["centers"], strict=True):
            center_id = row["id"]
            path = axis_dir / f"{center_id}-axes.npz"
            require(sha(path) == joint["centers"][center_id]["axis_sha256"], "Numerical coordinate changed")
            receipt = work / "panel" / f"{center_id}.json"
            custody = entry["custody"]
            require(sha(receipt) == custody["panel_receipt_sha256"] == panel_receipt["centers_sha256"][center_id]
                    and sha(receipt.with_suffix(".npz")) == custody["panel_sha256"]
                    and custody["axes_sha256"] == joint["centers"][center_id]["axis_sha256"],
                    "Physical panel changed")
            endpoints[center_id], regression[center_id] = audit_center(row, entry, states, weak, plan, path, axes)
        verdicts = role_gate(plan, rows, endpoints)
        closure = {arm: {str(seed): closure_gate(plan, rows, endpoints, joint["centers"], arm, seed)
                         for seed in plan["model"]["seeds"]} for arm in verdicts}
        verify_summary(verdicts, closure, raw["summary"])
        outputs[role] = dict(centers=len(rows), receipt_sha256=sha(outcome), gates=verdicts,
                             amplitude_closure=closure, normalization_and_head_derivative=regression)
    selection = outputs["selection"]["gates"]
    nominated = next((arm for arm in plan["training"]["selection_priority"] if selection[arm]["passes"]), None)
    require(nominated == choice["locked_candidate"] and choice["model_states"] == fit["model_states"],
            "Selection differs from frozen arm priority or model state")
    retest = outputs["independent_retest"]["gates"]
    promoted = nominated is not None and retest[nominated]["passes"]
    closed = promoted and all(block["passed"] for role in ROLES
                              for seed in outputs[role]["amplitude_closure"][nominated].values()
                              for block in seed.values())
    return dict(schema="tdcii-v1961-d3-followup-independent-audit-v1", protocol_sha256=plan_sha,
                fit_sha256=sha(fit_path), selection_lock_sha256=sha(choice_path),
                joint_feasible_independent_sha256=sha(joint_path), training=training,
                original_orthogonality_max=orthogonality, role_results=outputs,
                locked_candidate=nominated, promoted=promoted, amplitude_closed=closed,
                fixed_observation_covariance_derivative_certified=False,
                may_start_D4=False, held=plan["held"],
                D4_reason=("signed_independent_direction_attribution_pending" if closed else
                           "fixed_axis_calibration_gates_not_closed"))


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    result = audit(opts.work, opts.protocol)
    with opts.out.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print(json.dumps({k: result[k] for k in ("locked_candidate", "promoted", "amplitude_closed", "may_start_D4")}))


if __name__ == "__main__":
    main()
