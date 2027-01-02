#!/usr/bin/env python3
"""Train and evaluate the preregistered fixed-axis D3 mass-teacher controls."""

import argparse
import io
import math
from pathlib import Path
import runpy
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v1961_d3_tensor import label_arrays, load_center, require

SCRIPTS = Path("scripts/research/route-b")
WORK = Path("results/research/route-b/v1961-d3-teacher")
COHORT = WORK / "cohort"
PLAN = Path("configs/research/route-b/v1961-d3-teacher/protocol.json")
FOLLOWUP = SCRIPTS / "run-tdcii-v1961-d3-followup-fit.py"
ORIGINAL = SCRIPTS / "run-tdcii-v1961-d3-physical-fit.py"
TRAINER = SCRIPTS / "train-tdcii-v193-step064-grouped.py"
FRAMES = WORK.with_name("v193-step064") / "frames.npz"
FIT_SCHEMA = "tdcii-v1961-d3-teacher-fit-v1"
LOCK_SCHEMA = "tdcii-v1961-d3-teacher-selection-lock-v1"
TOKEN_SCHEMA = "tdcii-v1961-d3-teacher-feasible-token-v1"
ARMS = ("baseline", "existing", "mass", "bilateral", "combined")
PRIORITY = ("combined", "mass", "bilateral")
SEEDS = (19616101, 19616103)
ROLES = ("fit", "selection", "independent_retest")
COLUMNS = (
    "tensor", "double_trace", "clean_nll", "dsm", "weak_excess", "weak_low",
    "mass_loss", "bilateral_loss", "legacy_aux", "aux_loss", "total_loss",
    "base_gradient_norm", "sum_base_norms", "aux_gradient_norm", "aux_coefficient",
    "aux_ratio", "total_gradient_norm", "weak_bias_adam_step_norm",
    "other_bias_adam_step_norm", "weak_bias_ema_step_norm",
)
RISK_LIMIT = 1e-4
FLOOR = 1e-12


def auxiliary_terms(mass, labels, teachers, gram, weights, weak):
    residual = mass @ gram - labels
    old_aux = (residual.square() * weights).sum(dim=1).mean()
    weak_residual = residual[:, weak]
    weak_denom = labels[:, weak].square().sum(dim=1).clamp_min(FLOOR)
    r_plus = weak_residual.relu().square().sum(dim=1) / weak_denom
    r_minus = (-weak_residual).relu().square().sum(dim=1) / weak_denom
    bilateral = ((r_plus - RISK_LIMIT).relu() + (r_minus - RISK_LIMIT).relu()).mean()
    diff = mass - teachers
    mass_scale = ((teachers @ gram) * teachers).sum(dim=1).clamp_min(FLOOR)
    mass_loss = (((diff @ gram) * diff).sum(dim=1) / mass_scale).mean()
    return r_plus.mean(), r_minus.mean(), mass_loss, bilateral, old_aux


def train(engine, plan, arm, arrays, teachers, initial, schedule, weights, weak, split_at=None):
    cfg = plan["training"]
    opt = cfg["optimizer"]
    q, obs, labels, traces, gram, overlaps, positions = arrays
    model = engine["Head"](initial)
    opt_args = dict(lr=opt["lr"], betas=tuple(opt["betas"]), eps=opt["eps"], foreach=False)
    optimizer = torch.optim.Adam(model.parameters(), **opt_args)
    ema = {k: value.detach().clone() for k, value in model.named_parameters()}
    strong = np.setdiff1d(np.arange(256), weak)
    coeffs = engine["torch_value"]([cfg["base_loss"][name] for name in engine["LOSS_LABELS"]])
    cap = np.nextafter(plan["model"]["delta_cap"], 0.)
    lam = plan["model"]["lambda"]
    indices, times, alphas, sigmas, noise = schedule
    ledger = []
    wall, cpu = perf_counter(), process_time()
    for i, batch in enumerate(indices):
        optimizer.zero_grad(set_to_none=True)
        centers = positions[batch]
        alpha, sigma, eps = (engine["torch_value"](x[i]) for x in (alphas, sigmas, noise))
        loss = engine["grouped_losses"](model, q, obs[batch], centers, labels, traces, gram,
                                        overlaps, cap, lam, alpha, sigma, eps, overlaps.shape[-1])
        weighted = coeffs * loss
        base = weighted.sum()
        base_norm = float(np.linalg.norm(engine["gradient_vector"](base, model)))
        sum_norm = math.fsum(float(np.linalg.norm(engine["gradient_vector"](term, model))) for term in weighted)
        delta, log_pi = engine["evaluate_distribution"](model(q[centers]), (2, 128), cap)
        mass = (2 * lam * log_pi.exp()[..., None] * delta**4).flatten(1)
        r_plus, r_minus, mass_loss, bilateral, legacy = auxiliary_terms(
            mass, labels[centers].flatten(1), teachers[centers], gram, weights, weak)
        aux = {"baseline": legacy, "existing": legacy, "mass": mass_loss, "bilateral": bilateral,
               "combined": .5 * (mass_loss + bilateral)}[arm]
        aux_norm = float(np.linalg.norm(engine["gradient_vector"](aux, model)))
        coefficient = 0.
        if arm != "baseline":
            budget = cfg["aux_gradient_ratio_cap"] * sum_norm
            coefficient = min(1., budget / aux_norm) if aux_norm else 1.
            if coefficient * aux_norm > budget:
                coefficient = math.nextafter(coefficient, 0.)
        ratio = coefficient * aux_norm / sum_norm if sum_norm else 0.
        total = base + coefficient * aux
        total.backward()
        gradient = math.sqrt(math.fsum(float(p.grad.square().sum()) for p in model.parameters()))
        require(np.isfinite(gradient) and torch.isfinite(total).item() and gradient <= cfg["gradient_absolute_cap"]
                and ratio <= cfg["aux_gradient_ratio_cap"], f"Gradient safety limit failed at step {i+1}")
        with torch.no_grad():
            bias_before = model.output_bias[2:].clone()
            ema_before = ema["output_bias"][2:].clone()
            optimizer.step()
            for key, value in model.named_parameters():
                ema[key].lerp_(value, 1 - opt["ema_decay"])
            bias_step = (model.output_bias[2:] - bias_before).numpy()
            ema_step = (ema["output_bias"][2:] - ema_before).numpy()
        require(all(torch.isfinite(p).all().item() for p in model.parameters()), f"Nonfinite head at step {i+1}")
        aux_values = (r_plus, r_minus, mass_loss, bilateral, legacy, aux, total)
        ledger.append([*loss.detach().numpy(), *(float(v.detach()) for v in aux_values),
                       base_norm, sum_norm, aux_norm, coefficient, ratio, gradient, np.linalg.norm(bias_step[weak]),
                       np.linalg.norm(bias_step[strong]), np.linalg.norm(ema_step[weak])])
        if i + 1 == split_at:
            checkpoint = io.BytesIO()
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), ema=ema,
                            next_step=i+1), checkpoint)
            checkpoint.seek(0)
            saved = torch.load(checkpoint, weights_only=True)
            require(saved["next_step"] == i+1, "Wrong restored schedule cursor")
            model = engine["Head"](initial)
            model.load_state_dict(saved["model"])
            optimizer = torch.optim.Adam(model.parameters(), **opt_args)
            optimizer.load_state_dict(saved["optimizer"])
            ema = saved["ema"]
    state = {k: value.numpy().copy() for k, value in ema.items()}
    visits = np.bincount(positions[indices].ravel(), minlength=len(q))
    timing = dict(wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu, updates=len(indices),
                  batch_sha256=engine["hash_arrays"](indices), vp_sha256=engine["hash_arrays"](times, alphas, sigmas, noise),
                  initial_state_sha256=engine["hash_arrays"](*initial.values()), updates_per_center=visits.tolist(),
                  state_sha256=engine["hash_arrays"](*state.values()), parameter_count=sum(p.numel() for p in model.parameters()))
    return state, np.asarray(ledger), timing


def freeze_record(plan, old):
    cfg = plan["training"]
    model = plan["model"]
    require(plan["schema"] == "tdcii-v1961-d3-teacher-v1" and tuple(cfg["arms"]) == ARMS
            and tuple(cfg["selection_priority"]) == PRIORITY and tuple(model["seeds"]) == SEEDS,
            "Changed preregistered arm, seed or selection priority")
    require(cfg["updates"] == 192 and cfg["batch_size"] == cfg["draws_per_center"] == 16
            and cfg["aux_gradient_ratio_cap"] == .25 and cfg["teacher_risk_threshold"] == RISK_LIMIT
            and cfg["teacher_loss_floor"] == FLOOR and all(plan["held"].values())
            and not plan["historical_source_sha256_passed"], "Changed training limit or sealed scope")
    require(model["dimension"] == 4740 and model["groups"] == 2 and model["axes_per_group"] == 128
            and model["lambda"] == .5 and model["delta_cap"] == .97 and model["width"] == 16
            and "group_shift" not in model, "Changed normalized density")
    sha = old["sha"]
    for filename, pin in plan["input_sha256"].items():
        require(sha(filename) == pin, f"Changed frozen input {filename}")
    paths = (PLAN, SCRIPTS / Path(__file__).name, FOLLOWUP, ORIGINAL, TRAINER, FRAMES,
             SCRIPTS / "tdcii_v1961_d3_tensor.py", SCRIPTS / "tdcii_v1961_d3_feasible.py",
             Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py"))
    return {"schema": "tdcii-v1961-d3-teacher-execution-v1", "protocol_sha256": sha(PLAN),
            "input_sha256": {str(path): sha(path) for path in paths}, "held": plan["held"]}


def load_role(plan, old, role, authorization):
    root, panel = COHORT / role, WORK / "panel"
    sha, read = old["sha"], old["read"]
    registry = read(root / "registry.json")
    isolation = read(root / "isolation.json")
    axis_path = root / "axes" / "formal-axis-audit.json"
    audit = read(axis_path)
    numerics = read(root / "axes" / "independent-bounds.json")
    count = plan["cohort"]["centers_per_role"]
    rows = registry["centers"]
    require(len(rows) == count and all(row["role"] == role for row in rows)
            and len({row["id"] for row in rows}) == count, "Changed role denominator")
    require(isolation["passed"] and isolation["registry_sha256"] == sha(root / "registry.json")
            and audit["formal_axis_condition_passed"] and audit["axes_passed"] == count * 256
            and audit["registry_sha256"] == sha(root / "registry.json")
            and numerics["exact_rational_replay_passed"] and numerics["n_centers"] == count
            and numerics["n_axes"] == count * 256 and numerics["formal_axis_audit_sha256"] == sha(axis_path)
            and registry["protocol_sha256"] == audit["protocol_sha256"] == numerics["protocol_sha256"]
            == isolation["protocol_sha256"] == sha(PLAN), "Incomplete numerical or isolation handoff")
    preparation = read(panel / f"{role}-preparation.json")
    require(preparation["role"] == role and preparation["authorization_sha256"] == authorization
            and preparation["n_centers"] == count and preparation["n_G_P_pairs"] == 16 * count
            and preparation["held"] == plan["held"]
            and set(preparation["centers_sha256"]) == {row["id"] for row in rows}, "Incomplete role panel")
    token_path = root / "joint-feasible-token.json"
    token = read(token_path)
    require(token["schema"] == TOKEN_SCHEMA and token["role"] == role and token["fully_passed"]
            and token["verified_centers"] == token["passed_centers"] == count
            and token["input_sha256"] == sha(root / "feasible-input.json")
            and token["result_sha256"] == sha(root / "joint-feasible.json")
            and token["independent_sha256"] == sha(root / "joint-feasible-independent.json"),
            "Joint witnesses must be independently signed on this role")
    loaded = []
    for row in rows:
        name = row["id"]
        axis = axis_path.with_name(f"{name}-axes.npz")
        receipt, values = (panel / f"{name}.{ext}" for ext in ("json", "npz"))
        sidecar = read(receipt)
        axis_sha, panel_sha, receipt_sha = sha(axis), sha(values), sha(receipt)
        require(sidecar["center"] == row and sidecar["npz_sha256"] == panel_sha and sidecar["closed"]
                and sidecar["signed_axis_payload_sha256"] == axis_sha == audit["centers"][name]["axis_file_sha256"]
                and sidecar["authorization_sha256"] == authorization
                and sidecar["panel_lock_sha256"] == preparation["panel_lock_sha256"]
                and preparation["centers_sha256"][name] == receipt_sha, f"Changed model-facing panel {name}")
        with np.load(values, allow_pickle=False) as archive:
            extra = {key: archive[key] for key in (("active_GP", "H") if role == "fit" else archive.files)}
        require(extra["active_GP"].shape == (2, 16, 256) and np.isfinite(extra["active_GP"]).all()
                and np.isfinite(extra["H"]) and 0 < float(extra["H"]), f"Invalid model panel {name}")
        extra["custody"] = dict(panel_receipt_sha256=receipt_sha, panel_sha256=panel_sha, axes_sha256=axis_sha)
        loaded.append((row, load_center(axis), extra))
    return loaded, token, sha(token_path)


def load_fit_labels(old, token, values):
    path = COHORT / "fit" / "teacher-labels.json"
    labels = old["read"](path)
    require(token["fit_labels_sha256"] == old["sha"](path)
            and labels["schema"] == "tdcii-v1961-d3-teacher-labels-v1" and labels["role"] == "fit"
            and labels["input_sha256"] == token["input_sha256"] and labels["result_sha256"] == token["result_sha256"]
            and labels["independent_sha256"] == token["independent_sha256"] and labels["weak_axes"] == token["weak_axes"]
            and set(labels["centers"]) == {row["id"] for row, _, _ in values},
            "Fit teacher labels do not match the signed fit-only roster")
    witnesses, masses = {}, []
    for row, _, extra in values:
        proof = labels["centers"][row["id"]]
        require(proof["axis_sha256"] == extra["custody"]["axes_sha256"]
                and proof["upper"] < 0, "Unbound fit-role teacher")
        mass = np.asarray(proof["m"])
        require(mass.shape == (256,) and np.isfinite(mass).all() and (mass >= 0).all(),
                "Malformed physical mass target")
        witnesses[row["id"]] = proof
        masses.append(mass)
    return witnesses, np.asarray(masses), old["sha"](path)


def save_npz(old, path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return {"file": str(path.relative_to(WORK)), "sha256": old["sha"](path)}


def write_once(old, path, value):
    if path.exists():
        require(old["read"](path) == value, f"Changed immutable artifact {path}")
    else:
        old["write"](path, value)


def fit_arrays(plan, engine, old, followup, values, overlap):
    # The inherited initializer uses a pure, averaged fit-only feasible solution.
    # The newly certified teacher masses are only inputs to the supervised losses.
    return followup["fit_arrays"](plan, engine, old, values, overlap)


def mass_error(model_mass, teacher, gram):
    diff = model_mass - teacher
    numerator = float(diff @ gram @ diff)
    denominator = float(teacher @ gram @ teacher)
    return dict(point=numerator / max(FLOOR, denominator), numerator=numerator, teacher_norm_squared=denominator)


def predictions(plan, engine, old, model_states, axis, overlap, weak, values, pure, joint):
    row, packet, extra = values
    result = {}
    b, _ = label_arrays(packet)
    for key, state in model_states.items():
        value = old["evaluate_one"](plan, np.asarray(row["theta"]), packet, extra, axis, overlap, weak,
                                    state, pure, engine)
        metrics = value["metrics"]
        lo, hi = metrics["tensor"]["delta_interval"]
        metrics["gap_to_joint_feasible"] = [max(0., math.nextafter(lo-joint["upper"], -math.inf)),
                                            max(0., math.nextafter(hi-joint["lower"], math.inf))]
        model_mass = np.asarray(value["mass"])
        metrics["teacher_mass_error"] = mass_error(model_mass, np.asarray(joint["m"]), packet["gram"])
        metrics["in_joint_weak_domain"] = all(
            metrics["weak"][side]["interval"][1] <= RISK_LIMIT for side in ("excess", "undershoot"))
        residual = (packet["gram"] @ model_mass - b)[weak]
        metrics["weak_excess_numerator"] = float(np.maximum(residual, 0.) @ np.maximum(residual, 0.))
        metrics["weak_label_sum_squared"] = float(b[weak] @ b[weak])
        result[key] = value
    return {**{key: row[key] for key in ("id", "role", "layer", "theta")}, "models": result,
            "feasible": pure, "joint_feasible": joint, "custody": extra["custody"]}


def fit(plan, engine, old, followup, axis, overlap):
    sha, read, write = (old[name] for name in ("sha", "read", "write"))
    values, token, token_sha = load_role(plan, old, "fit", sha(PLAN))
    joint, teacher, label_sha = load_fit_labels(old, token, values)
    rows, pure, bias, weak, weights, arrays = fit_arrays(plan, engine, old, followup, values, overlap)
    require(token["weak_axes"] == weak.tolist(), "Fit-only weak mask differs from signed witnesses")
    teacher = engine["torch_value"](teacher)
    lock = {"schema": "tdcii-v1961-d3-teacher-fit-input-v1", "role": "fit", "protocol_sha256": sha(PLAN),
            "fit_centers": [row["id"] for row in rows], "joint_feasibility_token_sha256": token_sha,
            "teacher_labels_sha256": label_sha, "engineering_sha256": sha(WORK / "fit-engineering.json"),
            "fit_panel_custody": {row["id"]: extra["custody"] for row, _, extra in values},
            "weak_axes": weak.tolist(), "existing_loss_axis_weights": weights.numpy().tolist(),
            "fitting_draws": 16 * len(rows), "held": plan["held"]}
    input_path = WORK / "fit-input.json"
    write_once(old, input_path, lock)
    fit_input_sha, execution_sha = sha(input_path), sha(WORK / "execution-lock.json")
    models, states, records = {}, {}, {}
    model_dir = WORK / "models"
    model_dir.mkdir(exist_ok=True)
    for seed in SEEDS:
        initial = engine["initial_head"](seed, plan["model"]["width"], 258, bias)
        schedule = followup["fit_schedule"](engine, seed, plan["training"], rows)
        for arm in ARMS:
            key = f"{arm}_{seed}"
            model = model_dir / f"{key}.npz"
            trace = model_dir / f"{key}-training.npz"
            completion = model_dir / f"{key}-complete.json"
            if completion.exists():
                saved = read(completion)
                require(saved["fit_input_sha256"] == fit_input_sha and saved["execution_lock_sha256"] == execution_sha
                        and saved["state"]["sha256"] == sha(model) and saved["record"]["trajectory"]["sha256"] == sha(trace),
                        f"Corrupt completed arm {key}")
                models[key], records[key] = saved["state"], saved["record"]
            else:
                require(not model.exists() and not trace.exists(), f"Unreceipted partial arm {key}")
                state, ledger, timing = train(engine, plan, arm, arrays, teacher, initial, schedule, weights, weak)
                models[key] = save_npz(old, model, **state, axis_shape=np.asarray(axis.shape))
                records[key] = {**timing, "trajectory": save_npz(old, trace, trajectory=ledger)}
                write(completion, dict(fit_input_sha256=fit_input_sha, execution_lock_sha256=execution_sha,
                                       state=models[key], record=records[key]))
                print(f"{key} trained {timing['updates']} updates", flush=True)
            with np.load(model, allow_pickle=False) as artifact:
                states[key] = {name: artifact[name] for name in artifact.files}
    require(all(len({records[f"{arm}_{seed}"][field] for arm in ARMS}) == 1
                for seed in SEEDS for field in ("batch_sha256", "vp_sha256", "initial_state_sha256")),
            "Paired arms differ in initialization or schedule")
    bench = [predictions(plan, engine, old, states, axis, overlap, weak, value, p, joint[value[0]["id"]])
             for value, p in zip(values, pure, strict=True)]
    write(WORK / "fit.json", {"schema": FIT_SCHEMA, "role": "fit", "protocol_sha256": sha(PLAN),
          "fit_input_sha256": fit_input_sha, "execution_lock_sha256": execution_sha,
          "model_states": models, "records": records, "weak_axes": weak.tolist(),
          "feasible_fit_bounds": dict(zip(lock["fit_centers"], pure, strict=True)), "fit_center_metrics": bench,
          "trajectory_columns": list(COLUMNS), "paired_updates": len(ARMS) * len(SEEDS) * 192, "held": plan["held"]})


def read_fit(old):
    sha = old["sha"]
    receipt = old["read"](WORK / "fit.json")
    require(receipt["schema"] == FIT_SCHEMA and receipt["role"] == "fit"
            and receipt["protocol_sha256"] == sha(PLAN) and receipt["fit_input_sha256"] == sha(WORK / "fit-input.json")
            and receipt["execution_lock_sha256"] == sha(WORK / "execution-lock.json")
            and receipt["paired_updates"] == 192 * len(SEEDS) * len(ARMS)
            and set(receipt["model_states"]) == {f"{arm}_{seed}" for arm in ARMS for seed in SEEDS},
            "Frozen fit receipt changed")
    states = {}
    for key, record in receipt["model_states"].items():
        path = WORK / record["file"]
        require(path == WORK / "models" / f"{key}.npz" and sha(path) == record["sha256"], f"Changed model {key}")
        with np.load(path, allow_pickle=False) as artifact:
            states[key] = {name: artifact[name] for name in artifact.files}
    return receipt, states


def summarize(plan, followup, rows, arms):
    focal = plan["focal_layers"]
    cases = {"all": rows, "pressure": [r for r in rows if r["layer"] in plan["pressure_layers"]]}
    cases.update({layer: [r for r in rows if r["layer"] == layer] for layer in focal})
    require(all(cases.values()), "A preregistered stratum is missing")
    outcome = followup["outcome"]
    summary = {}
    for arm in arms:
        seeds = {}
        for seed in SEEDS:
            groups = {name: outcome(plan, subset, arm, seed) for name, subset in cases.items()}
            for name in ("all", "pressure"):
                groups[f"{name}_equal_centers"] = outcome(plan, cases[name], arm, seed, equal_strata=False)
            original = all(groups[name]["passed"] for name in ("all", "all_equal_centers"))
            original &= all(groups[name]["strict_tensor_improvement"] for name in ("pressure", "pressure_equal_centers"))
            local = all(groups[layer]["passed"] for layer in focal)
            amplitude = all(groups[name]["D4_amplitude_gap"]["passed"] for name in ("all", "all_equal_centers", *focal))
            seeds[str(seed)] = {"original_gates_passed": original, "focal_gates_passed": local,
                                "D4_amplitude_gates_passed": amplitude, "passed": original and local, "cohorts": groups}
        summary[arm] = {"seeds": seeds, "passed": all(row["passed"] for row in seeds.values()),
                        "D4_amplitude_gates_passed": all(row["D4_amplitude_gates_passed"] for row in seeds.values())}
    return summary


def qualified_lock(old, receipt):
    read, sha = old["read"], old["sha"]
    selection_path, lock_path = WORK / "selection.json", WORK / "selection-lock.json"
    selection = read(selection_path)
    lock = read(lock_path)
    first = next((arm for arm in PRIORITY if selection["summary"][arm]["passed"]), None)
    require(first is not None and first == lock["locked_candidate"] and lock["candidate_passed_both_seeds"]
            and lock["schema"] == LOCK_SCHEMA and lock["fit_sha256"] == sha(WORK / "fit.json")
            and lock["selection_sha256"] == sha(selection_path) and lock["model_states"] == receipt["model_states"],
            "Independent retest requires a qualified immutable dual-seed selection lock")
    return first, sha(lock_path)


def evaluate(plan, engine, old, followup, axis, overlap, role):
    read, sha, write = (old[name] for name in ("read", "sha", "write"))
    receipt, states = read_fit(old)
    fit_sha = sha(WORK / "fit.json")
    selection = role == "selection"
    candidate, authorization = (None, fit_sha) if selection else qualified_lock(old, receipt)
    arms = ARMS if selection else ("baseline", "existing", candidate)
    states = {key: state for key, state in states.items() if key.rsplit("_", 1)[0] in arms}
    values, token, token_sha = load_role(plan, old, role, authorization)
    weak = np.asarray(receipt["weak_axes"])
    require(token["weak_axes"] == weak.tolist(), "Evaluation weak mask differs from the fixed fit-only mask")
    witnesses = read(COHORT / role / "joint-feasible.json")["centers"]
    rows = []
    started = perf_counter()
    for value in values:
        row, packet, _ = value
        checked = witnesses[row["id"]]
        joint = {"lower": checked["lower"], "upper": checked["upper"], **checked["witness"]}
        rows.append(predictions(plan, engine, old, states, axis, overlap, weak, value, old["feasible"](packet), joint))
        print(role, row["id"], flush=True)
    summary = summarize(plan, followup, rows, arms)
    if selection:
        candidate = next((arm for arm in PRIORITY if summary[arm]["passed"]), None)
    result = {"schema": "tdcii-v1961-d3-teacher-role-v1", "role": role, "protocol_sha256": sha(PLAN),
              "fit_sha256": fit_sha, "authorization_sha256": authorization,
              "selection_lock_sha256": None if selection else authorization, "wall_seconds": perf_counter()-started,
              "centers": rows, "summary": summary, "locked_candidate": candidate,
              "joint_feasibility_token_sha256": token_sha,
              "passed": candidate is not None and summary[candidate]["passed"],
              "D4_amplitude_passed": candidate is not None and summary[candidate]["D4_amplitude_gates_passed"],
              "may_start_D4": False, "D4_directional_residual_confirmed": False, "held": plan["held"]}
    dest = WORK / ("selection.json" if selection else "independent-retest.json")
    write(dest, result)
    if selection:
        write(WORK / "selection-lock.json", {"schema": LOCK_SCHEMA, "protocol_sha256": sha(PLAN),
              "selection_sha256": sha(dest), "fit_sha256": fit_sha, "model_states": receipt["model_states"],
              "locked_candidate": candidate, "candidate_passed_both_seeds": candidate is not None,
              "independent_retest_authorized": candidate is not None, "locked_utc": old["utc"](), "held": plan["held"]})


def engineering(plan, engine, old, followup):
    rng = np.random.default_rng(1961637199)
    q = rng.uniform(-1, 1, (16, 10))
    obs = rng.standard_normal((16*16, 256))
    labels = rng.uniform(.001, .03, (16, 2, 128))
    gram = np.eye(256)
    traces = 1.5 * labels.sum(axis=(1, 2))
    overlap = gram.reshape(2, 128, 256)
    arrays = tuple(engine["torch_value"](x) for x in (q, obs, labels, traces, gram, overlap))
    arrays += (np.repeat(np.arange(16), 16),)
    teacher = engine["torch_value"](labels.reshape(16, 256))
    weighting = engine["torch_value"](np.ones(256) / 256)
    weak = np.arange(64)
    rows = [{"layer": f"case-{i%13}"} for i in range(16)]
    with torch.no_grad():
        sample = teacher[0:1]
        plus, minus, mass, gates, _ = auxiliary_terms(sample, sample, sample, arrays[4], weighting, weak)
        require(float(plus + minus + mass + gates) == 0., "Teacher equality gives nonzero loss")
        up, down = sample.clone(), sample.clone()
        up[:, weak] *= 1.1
        down[:, weak] *= .9
        up_metrics = auxiliary_terms(up, sample, sample, arrays[4], weighting, weak)
        down_metrics = auxiliary_terms(down, sample, sample, arrays[4], weighting, weak)
        require(max(abs(float(up_metrics[3])-.0099), abs(float(down_metrics[3])-.0099)) <= 1e-14
                and float(up_metrics[1] + down_metrics[0]) == 0., "Bilateral penalty is not sign symmetric")
        near = sample.clone()
        near[:, weak] *= 1.005
        require(float(auxiliary_terms(near, sample, sample, arrays[4], weighting, weak)[3]) == 0.,
                "Bilateral slack is penalized")
    results = {}
    bounds = np.asarray(plan["prior_bounds"])
    scaled = np.ptp(bounds, axis=1)
    theta = bounds[:, 0] + (q[0]+1) * scaled / 2
    directions = np.diag(scaled / 2)
    seed = SEEDS[0]
    initial = engine["initial_head"](seed, 16, 258, np.r_[np.zeros(2), np.full(256, -4.)])
    schedule = followup["fit_schedule"](engine, seed, plan["training"], rows)
    cap = plan["model"]["delta_cap"]
    for arm in ARMS:
        state, direct, metadata = train(engine, plan, arm, arrays, teacher, initial, schedule, weighting, weak)
        resumed, replayed, _ = train(engine, plan, arm, arrays, teacher, initial, schedule, weighting, weak, split_at=137)
        require(np.array_equal(direct, replayed) and all(np.array_equal(v, resumed[k]) for k, v in state.items()),
                f"Adam/EMA restart differs in {arm}")
        state["axis_shape"] = np.asarray((2, 128, 4740))
        head = engine["group_head"]
        _, _, d_delta, d_log_pi = head(theta, state, bounds, cap, directions)
        differences = []
        step = 1e-5
        for direction in directions:
            up = head(theta + step * direction, state, bounds, cap)
            down = head(theta - step * direction, state, bounds, cap)
            differences.append([(up[j]-down[j])/(2*step) for j in range(2)])
        delta_diff, group_diff = map(np.asarray, zip(*differences, strict=True))
        ed, eg = float(np.max(np.abs(delta_diff-d_delta))), float(np.max(np.abs(group_diff-d_log_pi)))
        require(max(ed, eg) <= 1e-6, f"Held-free head derivative differs in {arm}")
        results[arm] = {"exact_step_137_adam_ema_resume": True, "analytic_delta_derivative_max": ed,
                        "analytic_log_group_derivative_max": eg,
                        "max_aux_gradient_ratio": float(direct[:, COLUMNS.index("aux_ratio")].max()),
                        "parameter_count": metadata["parameter_count"]}
    return {"schema": "tdcii-v1961-d3-teacher-engineering-v1", "protocol_sha256": old["sha"](PLAN),
            "execution_lock_sha256": old["sha"](WORK / "execution-lock.json"),
            "scope": "Synthetic identity Gram with physical-layout axis and grouped head dimensions. No physical access.",
            "teacher_equality_loss_zero": True, "bilateral_threshold_and_sign_symmetry_pass": True,
            "arms": results, "passed": True, "held": plan["held"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "engineering", *ROLES))
    args = parser.parse_args()
    old = runpy.run_path(str(ORIGINAL))
    plan = old["read"](PLAN)
    lock_path = WORK / "execution-lock.json"
    frozen = freeze_record(plan, old)
    if args.stage == "freeze":
        WORK.mkdir(parents=True, exist_ok=True)
        write_once(old, lock_path, frozen)
        return
    require(old["read"](lock_path) == frozen, "Frozen training implementation changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    engine = runpy.run_path(str(TRAINER))
    followup = runpy.run_path(str(FOLLOWUP))
    tested = WORK / "fit-engineering.json"
    if args.stage == "engineering":
        write_once(old, tested, engineering(plan, engine, old, followup))
        return
    check = old["read"](tested)
    require(check["schema"] == "tdcii-v1961-d3-teacher-engineering-v1" and check["passed"]
            and check["execution_lock_sha256"] == old["sha"](lock_path) and check["protocol_sha256"] == old["sha"](PLAN)
            and check["held"] == plan["held"], "Synthetic engineering handoff missing")
    name = args.stage.replace("_", "-")
    require(not (WORK / f"{name}.json").exists(), "Refusing to overwrite completed stage")
    with np.load(FRAMES, allow_pickle=False) as frames:
        axis, overlap = frames["f395-0__axis"], frames["f395-0__overlap"]
    require(axis.shape == (2, 128, 4740) and overlap.shape == (2, 128, 256), "Fixed basis changed")
    if args.stage == "fit":
        fit(plan, engine, old, followup, axis, overlap)
    else:
        evaluate(plan, engine, old, followup, axis, overlap, args.stage)


if __name__ == "__main__":
    main()
