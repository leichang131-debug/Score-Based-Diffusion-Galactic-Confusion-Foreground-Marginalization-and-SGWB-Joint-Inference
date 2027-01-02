#!/usr/bin/env python3
"""Fit the fixed-axis D3 coverage crossover and replay the historical budget."""

import argparse
import io
import math
from pathlib import Path
import runpy
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v1961_d3_tensor import label_arrays, require

SCRIPTS = Path("scripts/research/route-b")
WORK = Path("results/research/route-b/v1961-d3-coverage")
COHORT = WORK / "cohort"
PLAN = Path("configs/research/route-b/v1961-d3-coverage/protocol.json")
TEACHER = SCRIPTS / "run-tdcii-v1961-d3-teacher-fit.py"
ORIGINAL = SCRIPTS / "run-tdcii-v1961-d3-physical-fit.py"
FOLLOWUP = SCRIPTS / "run-tdcii-v1961-d3-followup-fit.py"
TRAINER = SCRIPTS / "train-tdcii-v193-step064-grouped.py"
FRAMES = WORK.with_name("v193-step064") / "frames.npz"
HISTORY = WORK.with_name("v1961-d3-teacher")
HISTORY_PLAN = PLAN.parent.with_name("v1961-d3-teacher") / "protocol.json"
LAYOUTS = {"reference": "fit", "targeted": "fit_targeted"}
TREATMENTS = ("baseline", "mass", "split")
ARMS = tuple(f"{layout}_{arm}" for layout in LAYOUTS for arm in TREATMENTS)
SEEDS = (19616101, 19616103)
BUDGETS = (.125, .0625, .0625)
STEPS = (48, 96, 192, 384)
RESTART = 137
RISK_LIMIT = 1e-4
FLOOR = 1e-12
COLUMNS_EXTRA = (
    "weak_positive_hinge", "weak_negative_hinge", "mass_grad_norm", "positive_grad_norm",
    "negative_grad_norm", "mass_coefficient", "positive_coefficient", "negative_coefficient",
    "mass_effective_ratio", "positive_effective_ratio", "negative_effective_ratio",
    "sum_component_ratios", "applied_aux_value",
)


def coefficient(norm, budget):
    if norm == 0.:
        return 1.
    value = min(1., budget / norm)
    if value * norm > budget:
        return math.nextafter(value, 0.)
    return value


def frozen_schedule(followup, engine, seed, cfg, rows, suffix_keys):
    first = followup["fit_schedule"](engine, seed, cfg, rows)
    rest = followup["fit_schedule"](engine, seed, {**cfg, "random_keys": suffix_keys}, rows)
    return tuple(np.concatenate((prefix, suffix)) for prefix, suffix in zip(first, rest, strict=True))


def terms(teacher, mass, labels, targets, gram, weights, weak):
    # Keep historical operation order for the first twenty trajectory columns.
    r_plus, r_minus, mass_loss, bilateral, legacy = teacher["auxiliary_terms"](
        mass, labels, targets, gram, weights, weak)
    residual = (mass @ gram - labels)[:, weak]
    denominator = labels[:, weak].square().sum(dim=1).clamp_min(FLOOR)
    plus = (residual.relu().square().sum(dim=1) / denominator - RISK_LIMIT).relu().mean()
    minus = ((-residual).relu().square().sum(dim=1) / denominator - RISK_LIMIT).relu().mean()
    return r_plus, r_minus, mass_loss, bilateral, legacy, plus, minus


def train(engine, teacher, plan, arm, arrays, targets, initial, schedule, weights, weak,
          checkpoint_steps=(), restart=None):
    cfg = plan["training"]
    opt = cfg["optimizer"]
    q, obs, labels, traces, gram, overlaps, positions = arrays
    model = engine["Head"](initial)
    opts = dict(lr=opt["lr"], betas=tuple(opt["betas"]), eps=opt["eps"], foreach=False)
    optimizer = torch.optim.Adam(model.parameters(), **opts)
    ema = {key: value.detach().clone() for key, value in model.named_parameters()}
    strong = np.setdiff1d(np.arange(256), weak)
    base_weights = engine["torch_value"]([cfg["base_loss"][key] for key in engine["LOSS_LABELS"]])
    cap = np.nextafter(plan["model"]["delta_cap"], 0.)
    lam = plan["model"]["lambda"]
    indices, times, alphas, sigmas, noise = schedule
    checkpoints, ledger = {}, []
    started, cpu = perf_counter(), process_time()
    for i, batch in enumerate(indices):
        optimizer.zero_grad(set_to_none=True)
        centers = positions[batch]
        alpha, sigma, eps = (engine["torch_value"](x[i]) for x in (alphas, sigmas, noise))
        loss = engine["grouped_losses"](model, q, obs[batch], centers, labels, traces, gram,
                                        overlaps, cap, lam, alpha, sigma, eps, overlaps.shape[-1])
        weighted = base_weights * loss
        base = weighted.sum()
        base_norm = float(np.linalg.norm(engine["gradient_vector"](base, model)))
        sum_norm = math.fsum(float(np.linalg.norm(engine["gradient_vector"](item, model))) for item in weighted)
        delta, log_pi = engine["evaluate_distribution"](model(q[centers]), (2, 128), cap)
        mass = (2 * lam * log_pi.exp()[..., None] * delta**4).flatten(1)
        r_plus, r_minus, mass_loss, bilateral, legacy, plus, minus = terms(
            teacher, mass, labels[centers].flatten(1), targets[centers], gram, weights, weak)
        pieces = (mass_loss, plus, minus)
        grad_vectors = [engine["gradient_vector"](item, model) for item in pieces]
        piece_norms = [float(np.linalg.norm(g)) for g in grad_vectors]
        applied = [0., 0., 0.]
        if arm == "split":
            applied = [coefficient(norm, cap_piece * sum_norm)
                       for norm, cap_piece in zip(piece_norms, BUDGETS, strict=True)]
            value = sum(weight * term for weight, term in zip(applied, pieces, strict=True))
            effective = sum(weight * vec for weight, vec in zip(applied, grad_vectors, strict=True))
            aux_norm = float(np.linalg.norm(effective))
            aux, general_coefficient = value, 1.
        else:
            aux = mass_loss if arm == "mass" else legacy
            aux_norm = float(np.linalg.norm(engine["gradient_vector"](aux, model)))
            general_coefficient = coefficient(aux_norm, .25 * sum_norm) if arm == "mass" else 0.
            if arm == "mass":
                applied[0] = general_coefficient
            value = general_coefficient * aux
        ratios = [factor * norm / sum_norm if sum_norm else 0.
                  for factor, norm in zip(applied, piece_norms, strict=True)]
        aux_ratio = general_coefficient * aux_norm / sum_norm if sum_norm else 0.
        total = base + value
        total.backward()
        gradient = math.sqrt(math.fsum(float(p.grad.square().sum()) for p in model.parameters()))
        # Separate ratio limits are checked above in gradient units with the
        # coefficient rounded below budget. Allow only FP64 evaluation noise
        # while recomputing the independently combined vector and ratio.
        roundoff = 8 * np.finfo(float).eps
        allowed = BUDGETS if arm == "split" else (.25, 0., 0.)
        require(all(r <= bound+roundoff for r, bound in zip(ratios, allowed, strict=True))
                and math.fsum(ratios) <= .25+roundoff and aux_ratio <= .25+roundoff
                and np.isfinite(gradient) and torch.isfinite(total).item() and gradient <= cfg["gradient_absolute_cap"],
                f"Gradient safety limit failed at step {i+1}")
        with torch.no_grad():
            bias_before = model.output_bias[2:].clone()
            ema_before = ema["output_bias"][2:].clone()
            optimizer.step()
            for key, value_ema in model.named_parameters():
                ema[key].lerp_(value_ema, 1-opt["ema_decay"])
            bias_step = (model.output_bias[2:]-bias_before).numpy()
            ema_step = (ema["output_bias"][2:]-ema_before).numpy()
        require(all(torch.isfinite(p).all().item() for p in model.parameters()), f"Nonfinite head at step {i+1}")
        history = (r_plus, r_minus, mass_loss, bilateral, legacy, aux, total)
        ledger.append([*loss.detach().numpy(), *(float(val.detach()) for val in history),
                       base_norm, sum_norm, aux_norm, general_coefficient, aux_ratio, gradient,
                       np.linalg.norm(bias_step[weak]), np.linalg.norm(bias_step[strong]), np.linalg.norm(ema_step[weak]),
                       float(plus.detach()), float(minus.detach()), *piece_norms, *applied, *ratios,
                       math.fsum(ratios), float(value.detach())])
        step = i+1
        if step in checkpoint_steps:
            checkpoints[step] = (model.arrays(), {key: val.numpy().copy() for key, val in ema.items()})
        if step == restart:
            checkpoint = io.BytesIO()
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), ema=ema,
                            next_step=step), checkpoint)
            checkpoint.seek(0)
            saved = torch.load(checkpoint, weights_only=True)
            require(saved["next_step"] == step, "Wrong restored schedule cursor")
            model = engine["Head"](initial)
            model.load_state_dict(saved["model"])
            optimizer = torch.optim.Adam(model.parameters(), **opts)
            optimizer.load_state_dict(saved["optimizer"])
            ema = saved["ema"]
    state = {key: val.numpy().copy() for key, val in ema.items()}
    info = dict(wall_seconds=perf_counter()-started, cpu_seconds=process_time()-cpu, updates=len(indices),
                batch_sha256=engine["hash_arrays"](indices), vp_sha256=engine["hash_arrays"](times, alphas, sigmas, noise),
                initial_state_sha256=engine["hash_arrays"](*initial.values()), state_sha256=engine["hash_arrays"](*state.values()),
                updates_per_center=np.bincount(positions[indices].ravel(), minlength=len(q)).tolist(),
                parameter_count=sum(p.numel() for p in model.parameters()))
    return state, np.asarray(ledger), info, checkpoints


def save_npz(old, path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return {"file": str(path.relative_to(WORK)), "sha256": old["sha"](path)}


def match_archive(old, engine, historical_fit, key, ledger, ema, schedule, old_columns):
    sha = old["sha"]
    recorded = historical_fit["records"][key]
    old_trace = HISTORY / recorded["trajectory"]["file"]
    old_model = HISTORY / historical_fit["model_states"][key]["file"]
    require(sha(old_trace) == recorded["trajectory"]["sha256"]
            and sha(old_model) == historical_fit["model_states"][key]["sha256"],
            "Historical fit artifact changed")
    indices, times, alphas, sigmas, noise = (value[:192] for value in schedule)
    require(engine["hash_arrays"](indices) == recorded["batch_sha256"]
            and engine["hash_arrays"](times, alphas, sigmas, noise) == recorded["vp_sha256"],
            "The first 192 updates no longer use the historical paired panel and VP path")
    with np.load(old_trace, allow_pickle=False) as saved:
        prefix = ledger[:192, :old_columns]
        require(np.array_equal(prefix, saved["trajectory"]),
                f"Historical trajectory prefix differs for {key}: max abs {np.max(abs(prefix-saved['trajectory']))}")
    with np.load(old_model, allow_pickle=False) as saved:
        require(all(np.array_equal(value, saved[name]) for name, value in ema.items()),
                f"Historical EMA differs for {key}")
    return {"prefix_trace_bitwise_equal": True, "prefix_EMA_bitwise_equal": True,
            "old_trace_sha256": sha(old_trace), "old_EMA_sha256": sha(old_model),
            "prefix_batch_sha256": recorded["batch_sha256"], "prefix_vp_sha256": recorded["vp_sha256"]}


def historical_inputs(old, teacher, engine, followup, overlap):
    sha, read = old["sha"], old["read"]
    plan, prior_fit = read(HISTORY_PLAN), read(HISTORY / "fit.json")
    require(prior_fit["protocol_sha256"] == sha(HISTORY_PLAN)
            and prior_fit["fit_input_sha256"] == sha(HISTORY / "fit-input.json")
            and prior_fit["execution_lock_sha256"] == sha(HISTORY / "execution-lock.json"),
            "Historical training record does not bind the old fitting panel")
    values, token, _ = teacher["load_role"](plan, old, "fit", sha(HISTORY_PLAN))
    joint, targets, labels_sha = teacher["load_fit_labels"](old, token, values)
    rows, pure, bias, weak, weights, arrays = teacher["fit_arrays"](plan, engine, old, followup, values, overlap)
    historical_input = read(HISTORY / "fit-input.json")
    require(labels_sha == historical_input["teacher_labels_sha256"]
            and [row["id"] for row in rows] == historical_input["fit_centers"]
            and token["weak_axes"] == prior_fit["weak_axes"] == weak.tolist()
            and np.array_equal(weights.numpy(), historical_input["existing_loss_axis_weights"]),
            "Old initialization, targets, scale or weak-mask input changed")
    return plan, prior_fit, values, rows, pure, joint, bias, weak, weights, arrays, engine["torch_value"](targets)


def continuity(plan, old, teacher, engine, followup, axes, overlap):
    sha, write = old["sha"], old["write"]
    prior, archive, values, rows, pure, joint, bias, weak, weights, arrays, targets = historical_inputs(
        old, teacher, engine, followup, overlap)
    settings = plan["coverage"]["continuation"]
    folder = WORK / "continuity"
    folder.mkdir(exist_ok=True)
    records = {}
    for seed in SEEDS:
        initial = engine["initial_head"](seed, 16, 258, bias)
        schedule = frozen_schedule(followup, engine, seed, prior["training"], rows, settings["suffix_random_keys"])
        for arm in settings["arms"]:
            key = f"{arm}_{seed}"
            status = folder / f"{key}.json"
            if status.exists():
                prior_record = old["read"](status)
                require(prior_record["historical_fit_sha256"] == sha(HISTORY / "fit.json")
                        and prior_record["execution_lock_sha256"] == sha(WORK / "execution-lock.json")
                        and all(sha(WORK / item["file"]) == item["sha256"] for item in (
                            prior_record["trace"], prior_record["checkpoints"])),
                        "Partial continuity archive changed")
                records[key] = {"file": str(status.relative_to(WORK)), "sha256": sha(status)}
                continue
            state, ledger, info, checkpoints = train(engine, teacher, prior, arm, arrays, targets, initial,
                                                     schedule, weights, weak, STEPS)
            resumed, traced, _, resumed_states = train(engine, teacher, prior, arm, arrays, targets, initial,
                                                       schedule, weights, weak, STEPS, restart=RESTART)
            require(np.array_equal(ledger, traced) and all(np.array_equal(resumed[name], val) for name, val in state.items())
                    and all(np.array_equal(resumed_states[step][j][name], val)
                            for step in STEPS for j in (0, 1) for name, val in checkpoints[step][j].items()),
                    f"Restart at step 137 failed on the historical panel for {key}")
            replay = match_archive(old, engine, archive, key, ledger, checkpoints[192][1], schedule,
                                    len(teacher["COLUMNS"]))
            require(info["initial_state_sha256"] == archive["records"][key]["initial_state_sha256"],
                    "Archived starting head differs")
            at_steps, saved = {}, {}
            for step, pair in checkpoints.items():
                states = {}
                for j, label in enumerate(("raw", "ema")):
                    states[label] = {**pair[j], "axis_shape": np.asarray(axes.shape)}
                    saved.update({f"{step}_{label}_{name}": field for name, field in states[label].items()})
                at_steps[str(step)] = [teacher["predictions"](prior, engine, old, states, axes, overlap, weak,
                                                              value, proof, joint[value[0]["id"]])
                                       for value, proof in zip(values, pure, strict=True)]
            checkpoint_path = folder / f"{key}-weights.npz"
            trace_path = folder / f"{key}-training.npz"
            checkpoint_info = save_npz(old, checkpoint_path, **saved)
            trace_info = save_npz(old, trace_path, trajectory=ledger)
            write(status, dict(arm=arm, seed=seed, exact_step_137_resume=True,
                               historical_fit_sha256=sha(HISTORY / "fit.json"),
                               execution_lock_sha256=sha(WORK / "execution-lock.json"),
                               metadata=info, prefix=replay, checkpoints=checkpoint_info, trace=trace_info,
                               fixed_fit_centers=at_steps))
            records[key] = {"file": str(status.relative_to(WORK)), "sha256": sha(status)}
            print(f"{key}: exact historical prefix and step-137 resume. Replayed 384 steps", flush=True)
    write(WORK / "continuity.json",
          dict(schema="tdcii-v1961-d3-coverage-continuity-v1", protocol_sha256=sha(PLAN),
               historical_fit_sha256=sha(HISTORY / "fit.json"), execution_lock_sha256=sha(WORK/"execution-lock.json"),
               checkpoint_steps=list(STEPS), columns=[*teacher["COLUMNS"], *COLUMNS_EXTRA], records=records,
               original_192_all_bitwise=True, exact_step_137_resume_all=True,
               scope="Previously opened original teacher fit role only; no new observations or selection.",
               held=plan["held"]))


def run_role_fit_inputs(plan, old, engine, role, weak, overlap):
    sha, read = old["sha"], old["read"]
    # The prior loader implements the same numerical and isolation contracts.
    # Rebind its isolated runpy namespace for the new receipt paths.
    loader = runpy.run_path(str(TEACHER))["load_role"]
    loader.__globals__.update(WORK=WORK, COHORT=COHORT, PLAN=PLAN,
                              TOKEN_SCHEMA="tdcii-v1961-d3-coverage-feasible-token-v1")
    # The archival loader names the original fit role explicitly. Narrow its
    # role panel archive to the two admitted training arrays for either layout.
    from types import SimpleNamespace

    class FittingPanel:
        def __init__(self, archive):
            self.archive = archive
            self.files = ("active_GP", "H")

        def __enter__(self):
            self.archive.__enter__()
            return self

        def __exit__(self, *result):
            return self.archive.__exit__(*result)

        def __getitem__(self, key):
            require(key in self.files, "Training attempted to read diagnostic probes")
            return self.archive[key]

    loader.__globals__["np"] = SimpleNamespace(
        load=lambda filename, **options: FittingPanel(np.load(filename, **options)), isfinite=np.isfinite)
    values, token, token_sha = loader(plan, old, role, sha(PLAN))
    path = COHORT / role / "teacher-labels.json"
    labels = read(path)
    require(labels["schema"] == "tdcii-v1961-d3-coverage-labels-v1"
            and labels["role"] == role and token["weak_axes"] == labels["weak_axes"] == weak.tolist()
            and token["fit_labels_sha256"] == sha(path) and labels["input_sha256"] == token["input_sha256"]
            and labels["result_sha256"] == token["result_sha256"] and labels["independent_sha256"] == token["independent_sha256"]
            and set(labels["centers"]) == {row["id"] for row, _, _ in values},
            f"Uncertified fit-only target or common weak mask for {role}")
    witness, rows = labels["centers"], [row for row, _, _ in values]
    for row, _, extra in values:
        proof = witness[row["id"]]
        require(proof["axis_sha256"] == extra["custody"]["axes_sha256"] and proof["upper"] < 0,
                f"Teacher is not on the certified fitting chart {row['id']}")
    targets = np.array([witness[row["id"]]["m"] for row in rows], dtype=float)
    require(targets.shape == (len(rows), 256) and np.isfinite(targets).all() and (targets >= 0).all(),
            f"Invalid {role} mass target")
    label, radius = (np.asarray(data) for data in zip(*(label_arrays(pack) for _, pack, _ in values), strict=True))
    gram = values[0][1]["gram"]
    require(all(np.array_equal(pack["gram"], gram) for _, pack, _ in values), "Axis Gram varies across centers")
    weights = np.zeros(256)
    nonweak = np.setdiff1d(np.arange(256), weak)
    midpoint = np.median(label, axis=0)
    for group in (weak, nonweak):
        squared = midpoint[group] ** 2
        scale = np.maximum.reduce((squared, radius[:, group].max(axis=0) ** 2,
                                   np.full_like(squared, max(FLOOR, squared.mean()))))
        weights[group] = .5/(len(group)*scale)
    traces = np.asarray([float(extra["H"]) for _, _, extra in values])
    obs = np.concatenate([extra["active_GP"][1] for _, _, extra in values])
    features = engine["features"](np.asarray([row["theta"] for row in rows]), np.asarray(plan["prior_bounds"]))
    arrays = tuple(engine["torch_value"](value) for value in (
        features, obs, label.reshape(-1, 2, 128), traces, gram, overlap))
    arrays += (np.repeat(np.arange(len(rows)), 16),)
    evidence = dict(role=role, fit_centers=[row["id"] for row in rows], fitting_draws=len(obs),
                    fit_panel_custody={row["id"]: extra["custody"] for row, _, extra in values},
                    joint_feasibility_token_sha256=token_sha, teacher_labels_sha256=sha(path),
                    existing_loss_axis_weights=weights.tolist())
    return rows, values, witness, arrays, engine["torch_value"](targets), engine["torch_value"](weights), evidence


def fit(plan, old, teacher, engine, followup, axes, overlap):
    sha, read, write = (old[key] for key in ("sha", "read", "write"))
    history = historical_inputs(old, teacher, engine, followup, overlap)
    bias, weak = history[6:8]
    weak_source = Path(plan["coverage"]["common_weak_mask"])
    require(weak.tolist() == read(weak_source)["weak_axes"], "New fits must use the historical frozen weak mask")
    new_inputs = {layout: run_role_fit_inputs(plan, old, engine, role, weak, overlap)
                  for layout, role in LAYOUTS.items()}
    lock = {"schema": "tdcii-v1961-d3-coverage-fit-input-v1", "role": "fit", "protocol_sha256": sha(PLAN),
            "engineering_sha256": sha(WORK / "fit-engineering.json"), "continuity_sha256": sha(WORK / "continuity.json"),
            "weak_axes": weak.tolist(), "historical_initializer_fit_sha256": sha(HISTORY / "fit.json"),
            "historical_initializer_input_sha256": sha(HISTORY / "fit-input.json"),
            "weak_mask_source_sha256": sha(weak_source), "held": plan["held"],
            "layouts": {layout: item[-1] for layout, item in new_inputs.items()}}
    fit_input = WORK / "fit-input.json"
    teacher["write_once"](old, fit_input, lock)
    pin, fit_pin = sha(WORK/"execution-lock.json"), sha(fit_input)
    model_dir = WORK / "models"
    model_dir.mkdir(exist_ok=True)
    models, records, bench = {}, {}, {}
    for layout, (rows, values, witness, arrays, targets, weights, _) in new_inputs.items():
        states = {}
        for seed in SEEDS:
            initial = engine["initial_head"](seed, 16, 258, bias)
            schedule = followup["fit_schedule"](engine, seed, plan["training"], rows)
            for method in TREATMENTS:
                arm = f"{layout}_{method}"
                key = f"{arm}_{seed}"
                model, trace, status = (model_dir / f"{key}{suffix}"
                                         for suffix in (".npz", "-training.npz", "-complete.json"))
                if status.exists():
                    prior = read(status)
                    require(prior["fit_input_sha256"] == fit_pin and prior["execution_lock_sha256"] == pin
                            and prior["state"]["sha256"] == sha(model)
                            and prior["record"]["trajectory"]["sha256"] == sha(trace), f"Completed arm corrupted {key}")
                    models[key], records[key] = prior["state"], prior["record"]
                else:
                    require(not model.exists() and not trace.exists(), f"Unreceipted partial arm {key}")
                    state, trajectory, info, _ = train(engine, teacher, plan, method, arrays, targets, initial,
                                                       schedule, weights, weak)
                    require(info["initial_state_sha256"] == history[1]["records"][f"baseline_{seed}"]["initial_state_sha256"],
                            "Candidate initialization differs from historical shared start")
                    models[key] = save_npz(old, model, **state, axis_shape=np.asarray(axes.shape))
                    records[key] = {**info, "arm": arm, "layout": layout, "role": LAYOUTS[layout],
                                    "trajectory": save_npz(old, trace, trajectory=trajectory)}
                    write(status, {"fit_input_sha256": fit_pin, "execution_lock_sha256": pin,
                                   "state": models[key], "record": records[key]})
                    print(f"{key}: 192 paired updates finished", flush=True)
                with np.load(model, allow_pickle=False) as artifact:
                    states[key] = {name: artifact[name] for name in artifact.files}
            require(len({records[f"{layout}_{method}_{seed}"]["batch_sha256"] for method in TREATMENTS}) == 1
                    and len({records[f"{layout}_{method}_{seed}"]["vp_sha256"] for method in TREATMENTS}) == 1,
                    "Controls did not share schedule within their layout")
        bench[layout] = [teacher["predictions"](plan, engine, old, states, axes, overlap, weak, value,
                                                old["feasible"](value[1]), witness[value[0]["id"]]) for value in values]
    require(all(len({records[f"{arm}_{seed}"]["initial_state_sha256"] for arm in ARMS}) == 1 for seed in SEEDS),
            "Arms have different initial heads")
    write(WORK/"fit.json",
          dict(schema="tdcii-v1961-d3-coverage-fit-v1", role="fit", protocol_sha256=sha(PLAN),
               execution_lock_sha256=pin, fit_input_sha256=fit_pin, weak_axes=weak.tolist(),
               model_states=models, records=records, trajectory_columns=[*teacher["COLUMNS"], *COLUMNS_EXTRA],
               fit_center_metrics=bench, paired_updates=len(ARMS)*len(SEEDS)*192, held=plan["held"]))


def freeze(plan, old):
    sha = old["sha"]
    cfg = plan["training"]
    registered = plan["coverage"]
    require(plan["schema"] == "tdcii-v1961-d3-coverage-v1" and tuple(cfg["arms"]) == ARMS
            and tuple(plan["model"]["seeds"]) == SEEDS and registered["layouts"] == LAYOUTS,
            "Changed coverage arm, center layout, or seed")
    require(cfg["updates"] == 192 and cfg["batch_size"] == cfg["draws_per_center"] == 16
            and cfg["aux_gradient_ratio_cap"] == .25 and cfg["teacher_risk_threshold"] == RISK_LIMIT
            and cfg["teacher_loss_floor"] == FLOOR
            and cfg["split_gradient_caps"] == dict(zip(("mass", "positive", "negative"), BUDGETS, strict=True))
            and all(plan["held"].values()) and not plan["historical_source_sha256_passed"],
            "Changed training, numerical limit or held policy")
    expected = {"arms": ["baseline", "mass"], "prefix_steps": 192, "end_steps": 384, "checkpoints": list(STEPS),
                "restart_step": RESTART, "suffix_random_keys": {"initial": 1, "batch": 102, "vp": 103}}
    require(registered["continuation"] == expected and plan["cohort"]["centers_per_role"] == 22,
            "Changed fit-only continuity plan or layout size")
    for path, digest in plan["input_sha256"].items():
        require(sha(path) == digest, f"Changed frozen input {path}")
    pinned = (PLAN, SCRIPTS / Path(__file__).name, TEACHER, ORIGINAL, FOLLOWUP, TRAINER, FRAMES,
              SCRIPTS / "prepare-tdcii-v1961-d3-coverage-cohort.py",
              SCRIPTS / "run-tdcii-v1961-d3-coverage-feasible.py",
              SCRIPTS / "audit-tdcii-v1961-d3-coverage.py",
              SCRIPTS / "tdcii_v1961_d3_tensor.py", SCRIPTS / "tdcii_v1961_d3_feasible.py",
              SCRIPTS / "audit-tdcii-v1961-d3-physical-fit.py",
              SCRIPTS / "audit-tdcii-v1961-d3-teacher.py", SCRIPTS / "audit-tdcii-v1961-d3-followup.py",
              SCRIPTS / "verify-tdcii-v1961-d3-teacher-feasible.py",
              Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py"))
    return dict(schema="tdcii-v1961-d3-coverage-execution-v1", protocol_sha256=sha(PLAN),
                input_sha256={str(path): sha(path) for path in pinned}, held=plan["held"])


def engineering(plan, old, teacher, engine, followup):
    rng = np.random.default_rng(1961643199)
    q = rng.uniform(-1, 1, (22, 10))
    obs = rng.standard_normal((22*16, 256))
    label = rng.uniform(.001, .03, (22, 2, 128))
    gram = np.eye(256)
    traces = 1.5 * label.sum(axis=(1, 2))
    overlap = gram.reshape(2, 128, 256)
    arrays = tuple(engine["torch_value"](v) for v in (q, obs, label, traces, gram, overlap))
    arrays += (np.repeat(np.arange(22), 16),)
    targets = engine["torch_value"](label.reshape(22, 256))
    weak, weights = np.arange(64), engine["torch_value"](np.ones(256)/256)
    rows = [{"layer": f"case-{i % 13}"} for i in range(22)]
    with torch.no_grad():
        subject = targets[0:1]
        equal = terms(teacher, subject, subject, subject, arrays[4], weights, weak)
        for change in (1.10, .90):
            moved = subject.clone()
            moved[:, weak] *= change
            sign = terms(teacher, moved, subject, subject, arrays[4], weights, weak)
            plus, minus = (float(piece) for piece in sign[-2:])
            require(abs(plus+minus-.0099) < 1e-14 and min(plus, minus) == 0.,
                    "Positive and negative hinge cannot trade off")
        require(all(float(val) == 0. for val in equal), "Exact teacher match should give zero losses")
    initial = engine["initial_head"](SEEDS[0], 16, 258, np.r_[np.zeros(2), np.full(256, -4.)])
    schedule = followup["fit_schedule"](engine, SEEDS[0], plan["training"], rows)
    tests = {}
    for arm in TREATMENTS:
        states, direct, info, _ = train(engine, teacher, plan, arm, arrays, targets, initial, schedule, weights, weak)
        resumed, replay, _, _ = train(engine, teacher, plan, arm, arrays, targets, initial, schedule, weights, weak,
                                      restart=RESTART)
        require(np.array_equal(direct, replay) and all(np.array_equal(a, resumed[key]) for key, a in states.items()),
                f"Fresh {arm} fixture differs after step 137")
        named = dict(zip((*teacher["COLUMNS"], *COLUMNS_EXTRA), direct.T, strict=True))
        tests[arm] = dict(exact_step_137_resume=True, parameter_count=info["parameter_count"],
                          per_component_ratio_max=[float(max(named[f"{name}_effective_ratio"]))
                                                   for name in ("mass", "positive", "negative")],
                          combined_aux_ratio_max=float(max(named["aux_ratio"])))
    return dict(schema="tdcii-v1961-d3-coverage-engineering-v1", protocol_sha256=old["sha"](PLAN),
                execution_lock_sha256=old["sha"](WORK/"execution-lock.json"), arms=tests,
                both_signs_checked=True, scope="Synthetic fixture without physical access.", passed=True,
                held=plan["held"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "engineering", "continuity", "fit"))
    args = parser.parse_args()
    old = runpy.run_path(str(ORIGINAL))
    teacher = runpy.run_path(str(TEACHER))
    plan = old["read"](PLAN)
    lock_path = WORK/"execution-lock.json"
    frozen = freeze(plan, old)
    if args.stage == "freeze":
        WORK.mkdir(parents=True, exist_ok=True)
        teacher["write_once"](old, lock_path, frozen)
        return
    require(old["read"](lock_path) == frozen, "Frozen implementation changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    engine = runpy.run_path(str(TRAINER))
    followup = runpy.run_path(str(FOLLOWUP))
    receipt_path = WORK/"fit-engineering.json"
    if args.stage == "engineering":
        teacher["write_once"](old, receipt_path, engineering(plan, old, teacher, engine, followup))
        return
    receipt = old["read"](receipt_path)
    require(receipt["passed"] and receipt["execution_lock_sha256"] == old["sha"](lock_path)
            and receipt["protocol_sha256"] == old["sha"](PLAN), "Engineering receipt missing or changed")
    require(not (WORK / f"{args.stage}.json").exists(), "Refusing to overwrite completed stage")
    with np.load(FRAMES, allow_pickle=False) as data:
        axes, overlap = data["f395-0__axis"], data["f395-0__overlap"]
    require(axes.shape == (2, 128, 4740) and overlap.shape == (2, 128, 256), "Fixed frame changed")
    if args.stage == "continuity":
        continuity(plan, old, teacher, engine, followup, axes, overlap)
    else:
        replay = old["read"](WORK/"continuity.json")
        require(replay["original_192_all_bitwise"] and replay["exact_step_137_resume_all"]
                and replay["protocol_sha256"] == old["sha"](PLAN)
                and replay["execution_lock_sha256"] == old["sha"](lock_path),
                "Budget replay receipt missing or changed")
        fit(plan, old, teacher, engine, followup, axes, overlap)


if __name__ == "__main__":
    main()
