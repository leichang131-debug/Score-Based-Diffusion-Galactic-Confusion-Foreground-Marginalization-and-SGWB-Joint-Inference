"""Reconstruct selected R6/R7 synthetic fixtures and inspect actual Adam/EMA."""
import argparse
from copy import deepcopy
import gzip
import hashlib
from itertools import permutations
import json
from pathlib import Path
import runpy
import statistics

import numpy as np
import torch

SCRIPTS = Path("scripts/research/route-b")
CONFIGS = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
ARCHIVES = {
    6: RESULTS / "v1961-first-parallel/d2/development.json.gz",
    7: RESULTS / "v1961-d2-round7/d2/development.json.gz",
}
PIN = "0b04ad434822615510b60dbab8bc8018246dbb67f9f54067ea59ef26217807b5"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(protocol, parent):
    require(digest(protocol) == PIN, "Archived diagnostic protocol changed")
    config = json.loads(protocol.read_bytes())
    require(digest(parent) == config["parent_protocol_sha256"], "Parent study protocol mismatch")
    for path, expected in config["archived_sha256"].items():
        require(digest(path) == expected, "Mismatch in archived input " + path)
    return config


def get_round(number):
    runner = runpy.run_path(str(SCRIPTS / f"run-tdcii-v1961-d2-round{number}.py"))
    base = runner if number == 6 else runner["R6"]
    r5 = base["r5"]
    source = r5["sources"]()
    config = deepcopy(base["bindings"]["inputs"]())
    if number == 6:
        calibration = lambda panel: (panel, base["match"](
            source, None, config, panel, base["ARMS"],
            bool(np.count_nonzero(panel.truth[:panel.readout.start, ...].reshape(
                panel.readout.start, -1)[:, panel.masks["weak"]]))
        ))
        updater = base["update"]
        update_source = source
    else:
        subprotocol = CONFIGS / "v1961-d2-round7/d2/protocol.json"
        spec = json.loads(subprotocol.read_bytes())
        config["streams"] = spec["streams"]
        rules = spec["loss"]
        ops = runner["make_ops"](source, rules)
        calibration = lambda panel: runner["record_weights"](source, config, rules, panel, ops)
        updater = ops[2]
        update_source = ops[1]
    # These are the exact original float tuples. The human-readable archived
    # cell string rounds pi/2, so parsing that string would change the fixture.
    tuples = {name: (cell, seed) for _, _, cell, _, name, seed
              in r5["episode_keys"](config, "development", 2)}
    with gzip.open(ARCHIVES[number], "rb") as stream:
        old = json.load(stream)["families"]
    return source, config, update_source, updater, r5["make_panel"], calibration, tuples, old


def pair_components(ema, panel, indices):
    hidden = torch.tanh(panel.features @ ema["hidden_in"] + ema["hidden_bias"])
    pi = torch.softmax(ema["output_bias"][:2] + hidden @ ema["hidden_out"][:, :2], -1)
    return {
        "hidden_activation": hidden,
        "weak_conditional_weights": ema["hidden_out"][:, indices + 2].clone(),
        "weak_output_bias": ema["output_bias"][indices + 2].clone(),
        "group_probability": pi,
    }


def sparse_snapshot(source, cfg, panel, state):
    model, _, ema = state
    engine, r3 = (source[k] for k in ("engine", "r3"))
    gram = panel.gram.numpy()
    truth_mass = panel.mass[panel.readout]
    target = truth_mass @ gram.T
    weak = panel.masks["weak"]
    target_weak = target[:, weak]
    denominator = np.maximum((target_weak**2).sum(axis=1), r3["FLOOR"])
    output = {}
    filtered = engine["Head"]({name: value.detach().numpy() for name, value in ema.items()})
    with torch.no_grad():
        for tag, head in (("adam", model), ("ema", filtered)):
            predicted, _, _ = r3["model_masses"](engine, head, panel, panel.readout, cfg["d2"])
            mass = predicted.numpy()
            residual = ((mass - truth_mass) @ gram.T)[:, weak]
            positive = np.maximum(residual, 0.)**2
            negative = np.minimum(residual, 0.)**2
            output[tag] = {
                "positive_risk": float(np.mean(positive.sum(axis=1) / denominator)),
                "negative_risk": float(np.mean(negative.sum(axis=1) / denominator)),
                "weak_total_mass": float(mass[:, weak].sum(axis=1).mean()),
                "weak_max_positive_projection": float(np.maximum(residual, 0.).max()),
                "mean_weak_signed_projection": float(residual.mean()),
            }
    return output


def replay_unit(context, row, arms, config, *, strong):
    source, cfg, update_source, update, make_panel, calibrate, keys, _ = context
    cell, key = keys[row["episode_id"]]
    require(key == row["episode_seed"], "Wrong archived key")
    panel = make_panel(source, cfg, cell, key)
    require(panel.fingerprint == row["paired_input_sha256"], "Reconstructed input mismatch")
    panel, cal = calibrate(panel)
    indices = np.flatnonzero(panel.masks["weak"])
    weak = panel.masks["weak"]
    probe = panel.weak_probes
    if strong:
        require(not np.any(probe[:, ~weak]) and not np.any(panel.mass[:, weak]),
                "Strong unit is not exactly null on this probe space")
    snapshots = {arm: {} for arm in arms}
    state_parts = {arm: {} for arm in arms}
    hashes = {}
    measurements = {}
    limits = config["acceptance"]
    chosen = config["chosen_ema_states"]
    for arm in arms:
        r3, engine, old, r2 = (source[k] for k in ("r3", "engine", "old", "r2"))
        state = r3["initialize"](engine, panel, cfg, old, r2)
        logs = row["arms"][arm]["guard_and_axis_block_trace"]
        require(len(logs) == 24, "Wrong original number of steps")
        for step in range(25):
            if step in chosen:
                if strong:
                    with torch.no_grad():
                        state_parts[arm][step] = pair_components(state[2], panel, indices)
                else:
                    snapshots[arm][step] = sparse_snapshot(source, cfg, panel, state)
            if step == 24:
                break
            replayed = update(update_source, cfg, panel, arm, cal[arm], state, step)
            require(replayed == logs[step], f"Archived Adam/EMA guard mismatch {row['episode_id']} {arm} {step}")
            require(replayed["reference_ok"] and replayed["max_adam_bound_overrun"] <= 0
                    and replayed["added_gradient_fraction"] <= limits["coherent_gradient_limit"]
                    and replayed["gradient_norm"] <= limits["gradient_norm_limit"],
                    "Archived optimization guard exceeded")
        model, opt, ema = state
        hashes[arm] = r2["parameter_digest"](model, ema, opt)
        require(hashes[arm] == row["arms"][arm]["terminal_sha256"], "Exact terminal fingerprint mismatch")
        retained = r3["readout"](engine, ema, panel, cfg)
        # Check the complete exact readout dictionary, including signed
        # risks, every weak probe maximum and axis-block mass at all rows.
        require(retained == row["arms"][arm]["endpoint_rows"], "Exact held-in-design readout mismatch")
        weak_coeff = cal[arm].get("blocks", {}).get("weak")
        observations = [
            entry["axis_gradient_norm_by_block"][0] / entry["coherent_norm"]
            for entry in logs if entry["axis_gradient_norm_by_block"] and entry["coherent_norm"] > 0.
        ]
        measurements[arm] = dict(
            static_scale=weak_coeff,
            observed_first_step=observations[0] if observations else None,
            median_observed_gradient_ratio=statistics.median(observations) if observations else None,
            median_adam_weak_mass_step=statistics.median(entry["mass_change"][0] for entry in logs),
            dynamic_cap_hits=sum(entry["clip"] < 1. for entry in logs),
        )
    return dict(
        context=panel, cfg=cfg, indices=indices, states=state_parts, snapshots=snapshots,
        measurements=measurements, final_hashes=hashes, trace_updates=len(arms) * 24,
    )


def probe_values(parts, indices, probe, cfg):
    logit = parts["weak_output_bias"] + parts["hidden_activation"] @ parts["weak_conditional_weights"]
    scale = 2. * cfg["d2"]["lambda"] * np.nextafter(cfg["d2"]["delta_cap"], 0.)**4
    group_mass = scale * parts["group_probability"][:, indices // 128]
    return (group_mass * torch.sigmoid(logit)).numpy() @ probe.T


def finite_substitution(before, after, eval_point, atol):
    components = dict.fromkeys(before, 0.)
    for order in permutations(before):
        current = before.copy()
        last = eval_point(current)
        for name in order:
            current[name] = after[name]
            next_value = eval_point(current)
            components[name] += (next_value - last) / 24
            last = next_value
    a, b = eval_point(before), eval_point(after)
    require(abs(b - a - sum(components.values())) <= atol, "Substitution decomposition failed closure")
    return dict(reference=a, candidate=b, difference=b-a, components=components)


def strong_case(context, case, protocol):
    old = context[-1]
    unit, = [x for x in old["strong"] if x["episode_id"] == case["episode"]]
    replay = replay_unit(context, unit, case["arms"], protocol, strong=True)
    panel, cfg, indices, states = (replay[k] for k in ("context", "cfg", "indices", "states"))
    probe = panel.weak_probes[:, panel.masks["weak"]]
    all_probes = lambda state: probe_values(state, indices, probe, cfg)
    candidate = case["candidate"]
    ref = case["reference"]
    fit = slice(0, panel.readout.start)
    final_candidate = all_probes(states[candidate][24])[panel.readout]
    center, angle = np.unravel_index(np.argmax(final_candidate), final_candidate.shape)
    limits = protocol["acceptance"]
    before = unit["arms"]["baseline"]["strong_null_probe"]
    after = unit["arms"][candidate]["strong_null_probe"]
    np.testing.assert_allclose(after, final_candidate[center, angle], rtol=limits["readout_rtol"],
                               atol=limits["readout_atol"])
    allowed = max(limits["strong_max_abs_allowance"], limits["strong_max_rel_allowance"] * before)
    require(after - before > allowed, "Archived counterexample is no longer a failure")
    # Keep the worst held row and fixed probe unchanged when progressing time.
    decompose = lambda a, b: finite_substitution(
        a, b, lambda v: float(all_probes(v)[panel.readout][center, angle]),
        limits["comparison_closure_atol"]
    )
    arms = {}
    for arm in case["arms"]:
        arms[arm] = []
        for step, parts in states[arm].items():
            table = all_probes(parts)
            if step == 24:
                target = unit["arms"][arm]["endpoint_rows"]["strong_null_probe"]
                np.testing.assert_allclose(table[panel.readout].max(axis=1), target,
                                           rtol=limits["readout_rtol"], atol=limits["readout_atol"])
            arms[arm].append(dict(
                step=step, fit_max=float(np.max(table[fit])),
                fixed_probe_fit_rows=table[fit, angle].tolist(),
                holdout_max=table[panel.readout].max(axis=1).tolist(),
                fixed_holdout=float(table[panel.readout][center, angle]),
            ))
    feat = panel.features.numpy()
    hold = feat[panel.readout][center]
    fmin, fmax = np.min(feat[fit], axis=0), np.max(feat[fit], axis=0)
    return dict(
        episode=case["episode"], round=case["round"],
        cell=unit["cell"], input_sha256=panel.fingerprint,
        fixed_tail_row=int(center), fixed_probe=int(angle),
        fit_feature_extrema=dict(lower=fmin.tolist(), upper=fmax.tolist(), held=hold.tolist(),
            out_of_range_zero_based=np.flatnonzero((hold < fmin) | (hold > fmax)).tolist()),
        original_criterion=dict(baseline=before, candidate=after, allowed_margin=allowed,
                                excess=after-before-allowed, passed=False),
        components_ref=ref, components_candidate=candidate,
        terminal_component_change=decompose(states[ref][24], states[candidate][24]),
        tracks=arms, exact_terminal_fingerprints=replay["final_hashes"],
        matched_update_rows=replay["trace_updates"], metrics=replay["measurements"],
    )


def sparse_cases(context, protocol):
    scope = protocol["sparse"]
    rows = context[-1][scope["family"]]
    out = {}
    summary = {}
    for h in scope["groups"]:
        roster = [r for r in rows if float(r["cell"].split("|")[1]) == h]
        require(len(roster) == scope["units_per_group"], "Incomplete sparse group")
        replayed = []
        for row in roster:
            replay = replay_unit(context, row, scope["arms"], protocol, strong=False)
            replayed.append(dict(episode=row["episode_id"], cell=row["cell"],
                input_sha256=row["paired_input_sha256"],
                exact_terminal_fingerprints=replay["final_hashes"], matched_update_rows=replay["trace_updates"],
                states=replay["snapshots"], metrics=replay["measurements"]))
        key = str(h)
        out[key] = replayed
        report = {}
        ref = statistics.mean(r["states"]["baseline"][24]["ema"]["positive_risk"] for r in replayed)
        for arm in scope["arms"]:
            tail = statistics.mean(r["states"][arm][24]["ema"]["positive_risk"] for r in replayed)
            raw_steps = {}
            for step in protocol["chosen_ema_states"]:
                data = [r["states"][arm][step] for r in replayed]
                raw_steps[str(step)] = {
                    state: {k: statistics.mean(x[state][k] for x in data) for k in data[0][state]}
                    for state in ("adam", "ema")
                }
            effects = [r["metrics"][arm] for r in replayed]
            static = [x["static_scale"] for x in effects if x["static_scale"]]
            receive = [a["matched_gradient_norm"] / a["desired_gradient_norm"] for a in static
                       if "matched_gradient_norm" in a and a["desired_gradient_norm"] > 0.]
            report[arm] = dict(
                curves=raw_steps, denominator=len(replayed), paired_terminal_effect=1.-tail/ref,
                median_first_step_requested_fraction=statistics.median(receive) if receive else None,
                static_cap_count=sum(x["cap_limited"] for x in static),
                dynamic_cap_hits=sum(x["dynamic_cap_hits"] for x in effects),
                median_unit_weak_mass_step=statistics.median(x["median_adam_weak_mass_step"] for x in effects),
            )
        summary[key] = report
    require(sum(map(len, out.values()))==len(rows)==24, "Wrong total sparse denominator")
    paired = {
        arm: statistics.mean(r["states"][arm][24]["ema"]["positive_risk"] for one in out.values() for r in one)
        for arm in scope["arms"]
    }
    return out, dict(
        groups=summary, endpoint_risks=paired,
        balanced_primary_effect=1. - paired["balanced"]/paired["baseline"],
        required_effect=protocol["acceptance"]["sparse_effect_required"],
        independent_units=len(rows), matched_update_rows=sum(r["matched_update_rows"] for group in out.values() for r in group),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = verify_inputs(args.protocol, args.parent)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old = {number: get_round(number) for number in (6, 7)}
    sparse, summary = sparse_cases(old[7], protocol)
    strong = [strong_case(old[c["round"]], c, protocol) for c in protocol["strong"]]
    total_updates = summary["matched_update_rows"] + sum(r["matched_update_rows"] for r in strong)
    require(total_updates == 1872, "Changed archived update count")
    args.out.mkdir(parents=True, exist_ok=True)
    trajectories = args.out / "trajectories.json.gz"
    with trajectories.open("xb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0
    ) as stream:
        stream.write((json.dumps({"sparse": sparse, "strong": strong}, separators=(",", ":"),
                                 allow_nan=False)+"\n").encode())
    with (args.out / "replay.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(
            protocol_sha256=PIN, base_git=protocol["parent_git"],
            parent_sha256=protocol["parent_protocol_sha256"],
            script_sha256=digest(__file__), trajectories_sha256=digest(trajectories),
            rerun_exact=True, archived_adam_ema_updates=total_updates,
            sparse=summary,
            strong=[{k: v for k, v in r.items() if k not in ("tracks", "metrics")} for r in strong],
            actual_new_candidates_opened=False, all_physical_streams_sealed=True,
        ), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
