#!/usr/bin/env python3
"""Synthetic D2 fixed-frame tests through the original 06.4 Head, Adam and EMA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import runpy
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, softmax
import torch

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_v194_d2_axis_loss import axis_projection_loss
from tdcii_v194_d2_fixtures import build_fixtures
from tdcii_v194_d2_stability_common import (
    axis_weight_array,
    load_protocol,
    phase_rng,
    selection_for_phase,
)

ORIGINAL = Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
OLD_PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
FRAME = Path("results/research/route-b/v193-step064/frames.npz")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fp64(value):
    return torch.as_tensor(value, dtype=torch.float64)


def norm(tensors):
    return float(torch.linalg.vector_norm(torch.cat([v.detach().flatten() for v in tensors])))


def hash_arrays(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        x = np.ascontiguousarray(array)
        digest.update(str(x.shape).encode())
        digest.update(x.dtype.str.encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def random_seed(generator):
    return int(generator.integers(1, 2**31))


@dataclass
class Fixture:
    axes: np.ndarray
    target_axes: np.ndarray
    target_masses: np.ndarray
    probabilities: np.ndarray
    kind: str


@dataclass
class Panel:
    name: str
    kind: str
    axes: torch.Tensor
    b: torch.Tensor
    target_norm_sq: np.ndarray
    target_trace: torch.Tensor
    probes: np.ndarray
    true_probes: np.ndarray
    gram: torch.Tensor
    weights: torch.Tensor
    features: torch.Tensor
    fit_observations: torch.Tensor
    schedule: tuple
    shared_digest: str
    initialization_seed: int
    check_direction_seed: int


def make_fixtures(spec, stream, phase):
    options = dict(spec["d2"])
    options["root"] = random_seed(stream)
    if phase == "confirmation":
        options["overlap_rotation_radians"] = spec["followup"]["confirmation_rotations"][:2]
    fixtures = {}
    for name, row in build_fixtures(options).items():
        group = "strong"
        if name in ("exact_zero", "zero_or_near_zero_signal"):
            group = "weak"
        if not row.target_representable:
            group = "negative"
        fixtures[name] = Fixture(row.axes, row.target_axes, row.target_masses, row.pi, group)
    base = fixtures["cross_group_overlap"]
    varied = base.target_masses.copy()
    mask = varied != 0
    varied[mask] *= np.geomspace(1e-7, 1., int(mask.sum()))
    fixtures["wide_dynamic_range"] = Fixture(base.axes, base.target_axes, varied, base.probabilities, "strong")
    with np.load(FRAME, allow_pickle=False) as archive:
        axes = archive["f395-0__axis"]
    require(axes.shape == (2, 128, 4740), "Signed full frame has changed")
    typical = np.zeros((2, 128))
    typical[:, :4] = stream.uniform(.015, .045, (2, 4))
    fixtures["archived_frame_synthetic"] = Fixture(
        axes, axes.reshape(256, -1), typical.ravel(), np.array([.45, .55]), "strong",
    )
    return fixtures


def draw_normalized(fixture, masses, stream, count, lam):
    """Draw the exact synthetic law where representable, otherwise pure Gaussian stress."""
    dimension = fixture.axes.shape[-1]
    rows = stream.standard_normal((count, dimension))
    if fixture.kind == "negative":
        return rows
    rank = fixture.axes.shape[1]
    choice = stream.choice(3, size=count, p=np.r_[1-lam, lam*fixture.probabilities])
    for group, axes in enumerate(fixture.axes):
        mask = choice == group+1
        delta = (masses.reshape(2, rank)[group] / (2*lam*fixture.probabilities[group]))**.25
        standard = rows[mask] @ axes.T
        signs = stream.choice((-1., 1.), size=standard.shape)
        output = signs*delta + standard*np.sqrt(1.-delta**2)
        rows[mask] += (output-standard) @ axes
    return rows


def build_panel(name, fixture, stream, spec, old):
    # Fit and EMA probes use disjoint q rows and randomness. Each candidate sees identical inputs.
    features = stream.uniform(-1., 1., size=(7, 10))
    target_variation = .90 + .08*np.tanh(features[:, 0]+features[:, 1])
    target_masses = target_variation[:, None]*fixture.target_masses
    axes = fixture.axes
    flat = axes.reshape(-1, axes.shape[-1])
    cross = (flat @ fixture.target_axes.T)**4
    b = target_masses @ cross.T
    gram = (flat @ flat.T)**4
    target_gram = (fixture.target_axes @ fixture.target_axes.T)**4
    target_norm = ((target_masses @ target_gram)*target_masses).sum(axis=1)
    # The loss axes are excluded as verbatim probes. Combine target directions with an
    # independently sampled nuisance direction, then freeze the observed probe contractions.
    axis_support = np.flatnonzero(fixture.target_masses)
    if not len(axis_support):
        axis_support = np.arange(len(fixture.target_axes))
    chosen = stream.choice(axis_support, size=16, replace=True)
    probes = stream.normal(size=(16, flat.shape[-1]))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    probes = .75*fixture.target_axes[chosen] + .65*probes
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    true_probes = target_masses @ ((probes @ fixture.target_axes.T)**4).T
    lam = spec["d2"]["lambda"]
    # Small synthetic blocks use the original conditional likelihood and VP DSM loss.
    rows_per_fit = 16
    fit_y = np.concatenate([draw_normalized(fixture, row, stream, rows_per_fit, lam) for row in target_masses[:4]])
    options = spec["followup"]["adam"]
    train = old["training"]
    vp = VPSchedule(train["vp"]["beta_start"], train["vp"]["beta_end"])
    batches = stream.integers(len(fit_y), size=(options["updates"], options["batch_size"]), dtype=np.int64)
    times = stream.uniform(train["vp"]["t_min"], 1., size=batches.shape)
    coeff = [vp.coefficients(float(t)) for t in times.ravel()]
    alpha = np.asarray([c.alpha for c in coeff]).reshape(batches.shape)
    sigma = np.sqrt(np.asarray([c.noise_variance for c in coeff]).reshape(batches.shape))
    noise = stream.standard_normal((*batches.shape, fit_y.shape[-1]))
    centers = batches // rows_per_fit
    weight = axis_weight_array(b)
    initial_seed = random_seed(stream)
    fd_seed = random_seed(stream)
    digest = hash_arrays(axes, features, b, target_norm, target_masses.sum(axis=1), probes,
                         true_probes, fit_y, batches, times, alpha, sigma, noise, weight,
                         np.asarray([initial_seed, fd_seed], dtype=np.int64))
    return Panel(name, fixture.kind, fp64(axes), fp64(b.reshape(-1, 2, 128)), target_norm,
                 fp64(target_masses.sum(axis=1)), probes, true_probes, fp64(gram), fp64(weight),
                 fp64(features), fp64(fit_y), (batches, centers, alpha, sigma, noise), digest,
                 initial_seed, fd_seed)


def initialize(engine, panel, spec, old, pressure=False):
    options = spec["followup"]["adam"]
    groups, rank = panel.axes.shape[:2]
    models = old["models"]
    cap = np.nextafter(spec["d2"]["delta_cap"], 0.)
    if pressure:
        stream = np.random.default_rng(panel.initialization_seed)
        bias = np.r_[stream.normal(0, .4, groups), stream.normal(-3, .4, groups*rank)]
    else:
        proposed = np.clip((panel.b[:4].mean(dim=0).numpy()/(2*spec["d2"]["lambda"]))**.25,
                           *models["initial_delta_clip"])
        p = (proposed.ravel()/cap)**4
        bias = np.r_[np.zeros(groups), np.log(p)-np.log1p(-p)]
    initial = engine["initial_head"](panel.initialization_seed, models["head_hidden_width"], groups*(rank+1), bias)
    model = engine["Head"](initial)
    adam = torch.optim.Adam(model.parameters(), lr=options["learning_rate"], betas=tuple(options["betas"]),
                            eps=options["epsilon"], foreach=False)
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    return model, adam, ema


def objective(engine, panel, model, index, spec, eta, ridge, arm, *, scale_mode="bounded"):
    batch, centers, alpha, sigma, noise = (x[index] for x in panel.schedule)
    y = panel.fit_observations[batch]
    cap = np.nextafter(spec["d2"]["delta_cap"], 0.)
    lam = spec["d2"]["lambda"]
    original = engine["grouped_losses"](
        model, panel.features, y, centers, panel.b, panel.target_trace, panel.gram, panel.axes,
        cap, lam, fp64(alpha), fp64(sigma), fp64(noise), y.shape[-1],
    )
    logits = model(panel.features[centers])
    delta, log_pi = engine["evaluate_distribution"](logits, panel.axes.shape[:2], cap)
    masses = (2*lam*torch.exp(log_pi)[..., None]*delta**4).flatten(1)
    labels = panel.b[centers].flatten(1)
    weights = panel.weights[centers]
    if scale_mode == "legacy":
        weights = torch.reciprocal(torch.clamp(labels.square(), min=1e-12))
    if scale_mode == "uniform":
        center_scale = torch.clamp(labels.square().sum(dim=1, keepdim=True), min=1e-12)
        weights = (labels.shape[1]/center_scale).expand_as(labels)
    axis = axis_projection_loss(masses, labels, panel.gram, weights)
    shrinkage = masses.square().mean()
    arm_weights = fp64(spec["followup"]["train_weights"][arm])
    old_loss = arm_weights @ original
    penalty = eta*axis + ridge*shrinkage
    loss = old_loss if eta == ridge == 0. else old_loss + penalty
    return dict(loss=loss, old_loss=old_loss, original=original, arm_weights=arm_weights, penalty=penalty,
                axis=axis, shrinkage=shrinkage, masses=masses, labels=labels, weights=weights, logits=logits)


def grad(value, model):
    return torch.autograd.grad(value, tuple(model.parameters()), retain_graph=True)


def per_block(added, baseline):
    lhs = np.concatenate([p.detach().numpy().ravel() for p in added])
    rhs = np.concatenate([p.detach().numpy().ravel() for p in baseline])
    scale = np.linalg.norm(lhs)*np.linalg.norm(rhs)
    return float(np.dot(lhs, rhs)/scale) if scale else None


def check_absolute_equivalence(lhs, rhs, ceiling):
    abs_error = float(np.max(np.abs(lhs-rhs)))
    # Large deliberately off-solution gradients cannot generally meet an absolute FP64
    # subtraction threshold; the tolerance is explicitly recorded for those probes.
    envelope = ceiling+128*np.finfo(float).eps*float(np.max(np.abs(rhs)))
    return abs_error, envelope, abs_error <= envelope


def verify_gradient(engine, panel, spec, old, pressure, arm):
    d2 = spec["d2"]
    model, _, _ = initialize(engine, panel, spec, old, pressure=pressure)
    eta = 1.
    ridge = spec["followup"]["ridge_grid"][-1]
    state = objective(engine, panel, model, 0, spec, eta, ridge, arm)
    gm = panel.gram.numpy()
    b = state["labels"].numpy()
    w = state["weights"].numpy()
    logits = state["logits"].detach().numpy()
    groups, rank = panel.axes.shape[:2]

    p = expit(logits[:, groups:].reshape(-1, groups, rank))
    probs = softmax(logits[:, :groups], axis=1)
    scale = 2*d2["lambda"]*np.nextafter(d2["delta_cap"], 0.)**4
    m = (scale*probs[:, :, None]*p).reshape(-1, groups*rank)
    residual = m @ gm - b
    mass_axis_derivative = 2*(w*residual) @ gm.T
    center_scale = np.maximum(np.square(b).sum(axis=1, keepdims=True), 1e-12)
    mass_tensor_derivative = 2*m.shape[1]*residual/center_scale
    max_mass_bound_ratio = float(np.max(np.linalg.norm(mass_axis_derivative, axis=1) /
                                       np.maximum(np.linalg.norm(mass_tensor_derivative, axis=1), 1e-300)))
    derivative = ((eta*mass_axis_derivative+2*ridge*m) / m.size).reshape(p.shape)
    contribution = derivative*m.reshape(p.shape)
    group_gradient = contribution.sum(axis=2)
    group_gradient -= probs*group_gradient.sum(axis=1, keepdims=True)
    axis_gradient = contribution*(1.-p)
    expected = np.concatenate((group_gradient, axis_gradient.reshape(len(m), -1)), axis=1)

    def objective_increment(displacement):
        # Evaluate the exact loss difference without subtracting two large weighted losses.
        # expm1 expressions give stable sigmoid and softmax increments at both FD step sizes.
        s = np.expm1(displacement[:, groups:].reshape(p.shape))
        p_increment = p*(1.-p)*s/(1.+p*s)
        s_pi = np.expm1(displacement[:, :groups])
        normalizer_increment = (probs*s_pi).sum(axis=1, keepdims=True)
        pi_increment = probs*(s_pi-normalizer_increment)/(1.+normalizer_increment)
        dm = (scale*(probs[:, :, None]*p_increment + pi_increment[:, :, None]*(p+p_increment))).reshape(m.shape)
        dr = dm @ gm
        return float(np.mean(eta*w*dr*(2*residual+dr) + ridge*dm*(2*m+dm)))

    obtained, = torch.autograd.grad(state["penalty"], state["logits"], retain_graph=True)
    limit = d2["gradient_abs"]
    difference, envelope, close = check_absolute_equivalence(obtained.numpy(), expected, limit if pressure else 0.)
    if not pressure:
        close = difference <= limit
        envelope = limit
    stream = np.random.default_rng(panel.check_direction_seed)
    directions = stream.standard_normal((2, *logits.shape))
    directions /= np.linalg.norm(directions.reshape(len(directions), -1), axis=1)[:, None, None]
    errors = []
    for step in d2["gradient_steps"]:
        for direction in directions:
            samples = [objective_increment(offset*step*direction) for offset in (-2, -1, 1, 2)]
            finite_difference = math.fsum(a*b for a, b in zip((1, -8, 8, -1), samples))/(12*step)
            errors.append(abs(finite_difference-float((obtained.numpy()*direction).sum())))
    fd_max = max(errors)
    fd_limit = limit
    # Also compare analytical Jacobian contraction through the actual shared Head.
    shared_expected = torch.autograd.grad(state["logits"], tuple(model.parameters()),
                                          grad_outputs=fp64(expected), retain_graph=True)
    shared_obtained = grad(state["penalty"], model)
    analytic_error = max(float((x-y).abs().max()) for x, y in zip(shared_expected, shared_obtained))
    analytic_limit = limit + 128*np.finfo(float).eps*max(float(x.abs().max()) for x in shared_expected) if pressure else limit
    negative = objective(engine, panel, model, 0, spec, 1., 0., arm, scale_mode="legacy")
    uniform = objective(engine, panel, model, 0, spec, 1., 0., arm, scale_mode="uniform")
    baseline_gradient = grad(state["old_loss"], model)
    # At eta=0 and ridge=0, prove the objective path returns the original exactly.
    zero = objective(engine, panel, model, 0, spec, 0., 0., arm)
    zero_gradient = grad(zero["loss"], model)
    bitwise = torch.equal(state["old_loss"], zero["loss"]) and all(
        torch.equal(x, y) for x, y in zip(baseline_gradient, zero_gradient)
    )
    original_norm = norm(baseline_gradient)
    legacy_norm = norm(grad(negative["axis"], model))
    bounded_grad = grad(state["axis"], model)
    bounded_norm = norm(bounded_grad)
    uniform_norm = norm(grad(uniform["axis"], model))
    head_gradients = {
        name: {"original": norm([base]), "bounded_axis": norm([new]),
               "cosine": per_block((new,), (base,))}
        for (name, _), base, new in zip(model.named_parameters(), baseline_gradient, bounded_grad, strict=True)
    }
    return {"fixture": panel.name, "arm": arm, "pressure": pressure,
            "logit_analytic_error": difference, "logit_analytic_limit": envelope,
            "shared_analytic_error": analytic_error, "shared_analytic_limit": analytic_limit,
            "logit_finite_difference_error": fd_max, "logit_finite_difference_limit": fd_limit,
            "zero_coefficient_original_bitwise": bool(bitwise),
            "weighted_original_gradient_norm": original_norm, "legacy_axis_gradient_norm": legacy_norm,
            "bounded_axis_gradient_norm": bounded_norm, "uniform_axis_gradient_norm": uniform_norm,
            "mass_coordinate_bound_ratio_max": max_mass_bound_ratio,
            "head_gradient_blocks": head_gradients,
            "legacy_axis_over_original": legacy_norm/original_norm if original_norm else None,
            "bounded_axis_over_original": bounded_norm/original_norm if original_norm else None,
            "pressure_original_within_absolute_guard": original_norm <= spec["followup"]["acceptance"]["gradient_abs_norm_max"],
            "passed": bool(close and fd_max <= fd_limit and analytic_error <= analytic_limit and bitwise
                           and max_mass_bound_ratio <= 2.+1e-12
                           and original_norm <= spec["followup"]["acceptance"]["gradient_abs_norm_max"]
                           and all(math.isfinite(x) for x in (original_norm, legacy_norm, bounded_norm, uniform_norm)))}


def step_update(engine, panel, model, optimizer, ema, index, spec, eta, ridge, arm):
    optimizer.zero_grad(set_to_none=True)
    state = objective(engine, panel, model, index, spec, eta, ridge, arm)
    coherent = sum(norm(grad(state["arm_weights"][i]*state["original"][i], model)) for i in range(4)
                   if state["arm_weights"][i] != 0)
    base = grad(state["old_loss"], model)
    added = grad(state["penalty"], model)
    ratio = norm(added)/coherent if coherent else 0. if not norm(added) else math.inf
    state["loss"].backward()
    originals = [parameter.detach().clone() for parameter in model.parameters()]
    update_norm_before = norm([p.grad for p in model.parameters()])
    finite = all(torch.isfinite(value).all() for value in (state["loss"], *(p.grad for p in model.parameters())))
    require(bool(finite), f"Nonfinite gradient/update in {panel.name}/{index}")
    optimizer.step()
    with torch.no_grad():
        steps = [parameter-orig for parameter, orig in zip(model.parameters(), originals)]
        for name, field in model.named_parameters():
            ema[name].lerp_(field, 1.-spec["followup"]["adam"]["ema_decay"])
    max_step = max(float(step.abs().max()) for step in steps)
    changed = update_norm_before <= spec["followup"]["acceptance"]["gradient_abs_norm_max"]
    guarded = spec["followup"]["acceptance"]
    screen = {"gradient_absolute": bool(changed), "gradient_coherent_ratio": bool(ratio <= guarded["scaled_gradient_coherent_ratio_max"]),
              "adam_step_linf": bool(max_step <= guarded["adam_step_linf_max"])}
    passed = all(screen.values())
    return {"loss": float(state["loss"].detach()), "axis": float(state["axis"].detach()),
            "gradient_norm": update_norm_before, "added_gradient_norm": norm(added),
            "coherent_baseline_norm": coherent, "coherent_ratio": ratio,
            "actual_step_norm": norm(steps), "actual_step_linf": max_step, "gradient_cosine": per_block(added, base),
            "screen": screen, "passed": bool(passed)}


def readout(engine, panel, ema, spec, partition):
    model = engine["Head"]({key: value.detach().numpy() for key, value in ema.items()})
    cap = np.nextafter(spec["d2"]["delta_cap"], 0.)
    groups, rank = panel.axes.shape[:2]
    with torch.no_grad():
        d, lp = engine["evaluate_distribution"](model(panel.features[partition]), (groups, rank), cap)
        m = (2*spec["d2"]["lambda"]*torch.exp(lp)[..., None]*d**4).flatten(1).numpy()
    b = panel.b[partition].flatten(1).numpy()
    q = m @ panel.gram.numpy()
    probes = panel.probes
    fm = panel.axes.numpy().reshape(groups*rank,-1)
    model_probes = m @ ((probes @ fm.T)**4).T
    truth_probes = panel.true_probes[partition]
    target_norm = panel.target_norm_sq[partition]
    error_sq = ((q-2*b)*m).sum(axis=1)+target_norm
    require(np.min(error_sq) >= -1e-12, "Invalid full tensor square")
    return {
        "weak_excess": (np.square(np.maximum(q-b, 0.)).sum(axis=1)/np.maximum(np.square(b).sum(axis=1), 1e-12)).tolist(),
        "full_tensor_error": (np.maximum(error_sq, 0.)/np.maximum(target_norm, 1e-12)).tolist(),
        "independent_probe_error": (np.square(model_probes-truth_probes).sum(axis=1) /
                                    np.maximum(np.square(truth_probes).sum(axis=1), 1e-12)).tolist(),
        "double_trace_absolute_error": np.abs(m.sum(axis=1)-panel.target_trace[partition].numpy()).tolist(),
        "model_cap_fraction": float(np.max(d.numpy())/cap),
        "density_weights_sum_error": float(np.max(np.abs(np.exp(lp.numpy()).sum(axis=1)-1.))),
    }


def encode_state(model, optimizer, ema, trace, binding, cursor):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema,
            "trace": trace, "binding": binding, "cursor": cursor}


def restore_state(checkpoint, model, optimizer, ema, binding, cursor):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(state["binding"] == binding and state["cursor"] == cursor and len(state["trace"]) == cursor,
            "Synthetic checkpoint scope, candidate, schedule or cursor mismatch")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    require(ema.keys() == state["ema"].keys(), "Synthetic EMA shape mismatch")
    for name, value in state["ema"].items():
        require(value.shape == ema[name].shape and value.dtype == ema[name].dtype and torch.isfinite(value).all(),
                "Invalid synthetic EMA checkpoint state")
        ema[name].copy_(value)
    return state["trace"]


def hash_state(model, optimizer, ema):
    params = [*model.state_dict().values(), *ema.values()]
    for value in optimizer.state_dict()["state"].values():
        params.extend(value[name] for name in ("step", "exp_avg", "exp_avg_sq"))
    return hash_arrays(*(p.detach().numpy() for p in params))


def training_run(engine, panel, spec, old, eta, ridge, arm="B", *, checkpoint=None, resume=False, phase=None):
    options = spec["followup"]["adam"]
    cursor = options["interrupt_after"]
    require(0 < cursor < options["updates"], "Invalid interruption point")
    binding = dict(fixture=panel.name, phase=phase, data_and_schedule_sha256=panel.shared_digest,
                   eta=eta, ridge=ridge, arm=arm, protocol=spec["schema"])
    model, optimizer, ema = initialize(engine, panel, spec, old)
    trace = []
    if resume:
        trace = restore_state(checkpoint, model, optimizer, ema, binding, cursor)
    for i in range(len(trace), options["updates"]):
        trace.append(step_update(engine, panel, model, optimizer, ema, i, spec, eta, ridge, arm))
        if checkpoint is not None and not resume and i+1 == cursor:
            torch.save(encode_state(model, optimizer, ema, trace, binding, cursor), checkpoint)
    return {"state_sha256": hash_state(model, optimizer, ema), "trace": trace,
            "fit": readout(engine, panel, ema, spec, slice(0, 4)),
            "independent_readout": readout(engine, panel, ema, spec, slice(4, None)),
            "initialization_seed": panel.initialization_seed,
            "data_and_schedule_sha256": panel.shared_digest, "phase": phase, "arm": arm}


def pack_report(result):
    trace = result["trace"]
    summary = {key: value for key, value in result.items() if key != "trace"}
    summary["trace_rows"] = len(trace)
    summary["max_coherent_ratio"] = max(x["coherent_ratio"] for x in trace)
    summary["max_abs_gradient_norm"] = max(x["gradient_norm"] for x in trace)
    summary["max_adam_step_linf"] = max(x["actual_step_linf"] for x in trace)
    summary["max_adam_step_norm"] = max(x["actual_step_norm"] for x in trace)
    summary["first_update"] = trace[0]
    summary["last_update"] = trace[-1]
    summary["trace_sha256"] = hashlib.sha256(json.dumps(trace, allow_nan=False).encode()).hexdigest()
    summary["failure_count_by_gate"] = {
        key: sum(not row["screen"][key] for row in trace) for key in trace[0]["screen"]
    }
    summary["passed"] = all(x["passed"] for x in trace)
    return summary


def candidate_axes(case_results, panels, eta, ridge, gradient_pass):
    strong = {name: entry["independent_readout"] for name, entry in case_results.items() if panels[name].kind == "strong"}
    weak = [entry["independent_readout"]["weak_excess"] for name, entry in case_results.items() if panels[name].kind == "weak"]
    row = {"eta": eta, "ridge": ridge,
           "weak_excess_mean": float(np.mean(weak)),
           "strong_full_tensor_error_relative": {name: float(np.mean(v["full_tensor_error"])) for name, v in strong.items()},
           "strong_probe_error_relative": {name: float(np.mean(v["independent_probe_error"])) for name, v in strong.items()},
           "exact_recovery": False, "checks_passed": False,
           "gradient_checks_passed": bool(gradient_pass),
           "adam_screen_passed": all(v["passed"] for v in case_results.values()),
           "fixtures": case_results, "shared_restart_frame": "cross_group_overlap"}
    return row


def setup(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = load_protocol(args.protocol)
    old = json.loads(OLD_PROTOCOL.read_bytes())
    settings = spec["followup"]
    require(settings["train_weights"]["B"] == [old["training"]["loss"][key]
                                               for key in ("tensor","double_trace","clean_nll","dsm")],
            "Frozen B weights differ from original training")
    if args.phase == "development":
        require(args.selection is None, "Development must not read a selection lock")
        candidates = list(product(settings["eta_grid"], settings["ridge_grid"]))
    else:
        require(args.selection is not None, "Independent synthetic confirmation needs a lock")
        locked = selection_for_phase(args.selection, spec)
        selected = locked["candidate"]
        candidates = [(0., 0.)]
        if selected is not None and selected["eta"] != 0:
            candidates.append((selected["eta"], selected["ridge"]))
    engine = runpy.run_path(str(ORIGINAL))
    stream = phase_rng(spec, args.phase, settings["roles"]["optimizer"])
    fixtures = make_fixtures(spec, stream, args.phase)
    panels = {name: build_panel(name, fixture, stream, spec, old) for name, fixture in fixtures.items()}
    return engine, spec, old, candidates, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--phase", choices=["development", "confirmation"], required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-tail-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    engine, spec, old, candidates, panels = setup(args)
    options = spec["followup"]["adam"]
    restart_panel = panels["cross_group_overlap"]
    # Serialize in the first process, then reconstruct all immutable synthetic inputs and
    # continue the exact saved cursor in a fresh process.
    if args.resume_tail_worker is not None:
        recovered = [
            pack_report(training_run(engine, restart_panel, spec, old, eta, ridge, phase=args.phase,
                                     checkpoint=args.resume_tail_worker/f"case-{i}.pt", resume=True))
            for i, (eta, ridge) in enumerate(candidates)
        ]
        with args.out.open("x") as stream:
            json.dump(recovered, stream, indent=2, allow_nan=False)
        return
    gradient_rows = [
        verify_gradient(engine, panel, spec, old, pressure, "B")
        for panel in panels.values() for pressure in (False, True)
    ]
    gradient_rows.extend(verify_gradient(engine, restart_panel, spec, old, pressure, arm)
                         for arm in ("E_group", "B_noDSM") for pressure in (False, True))
    gradient_pass = all(entry["passed"] for entry in gradient_rows)
    receipt_rows = []
    with TemporaryDirectory(prefix="d2-synthetic-adam-") as scratch:
        workspace = Path(scratch)
        for i, (eta, ridge) in enumerate(candidates):
            case_results = {}
            for name, panel in panels.items():
                checkpoint = workspace/f"case-{i}.pt" if panel is restart_panel else None
                result = training_run(engine, panel, spec, old, eta, ridge,
                                      phase=args.phase, checkpoint=checkpoint)
                case_results[name] = pack_report(result)
            receipt_rows.append(candidate_axes(case_results, panels, eta, ridge, gradient_pass))
        recovered_path = workspace/"resumed.json"
        worker_args = [sys.executable, "-B", __file__, "--protocol", str(args.protocol),
                       "--phase", args.phase, "--out", str(recovered_path), "--resume-tail-worker", str(workspace)]
        if args.selection is not None:
            worker_args.extend(("--selection", str(args.selection)))
        subprocess.run(worker_args, check=True)
        recovered = json.loads(recovered_path.read_bytes())
        require(len(recovered) == len(receipt_rows), "Incomplete synthetic recovery records")
        for row, replay in zip(receipt_rows, recovered, strict=True):
            passed = row["fixtures"][restart_panel.name] == replay
            row["exact_recovery"] = passed
            row["checks_passed"] = passed and row["gradient_checks_passed"] and row["adam_screen_passed"]
        checkpoint = workspace/"case-0.pt"
        model, optimizer, ema = initialize(engine, restart_panel, spec, old)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        failures = {}
        for label, received_binding, cursor in (
            ("wrong_schedule_or_scope", {**state["binding"], "phase": "foreign"}, options["interrupt_after"]),
            ("wrong_cursor", state["binding"], options["interrupt_after"]+1),
        ):
            try:
                restore_state(checkpoint, model, optimizer, ema, received_binding, cursor)
            except ValueError:
                failures[label] = True
            else:
                failures[label] = False
        broken = workspace/"malformed.pt"
        broken.write_bytes(b"invalid synthetic checkpoint")
        try:
            restore_state(broken, model, optimizer, ema, state["binding"], options["interrupt_after"])
        except (ValueError, RuntimeError, OSError, EOFError, pickle.UnpicklingError):
            failures["malformed_checkpoint"] = True
        else:
            failures["malformed_checkpoint"] = False
    payload = {"scope": "synthetic_optimizer_only", "phase": args.phase, "implementation_sha256": sha(__file__),
               "protocol_sha256": sha(args.protocol), "selection_sha256": sha(args.selection) if args.selection else None,
               "optimizer_stream_key": [spec["followup"]["synthetic_root"], spec["followup"]["phase_keys"][args.phase],
                                        spec["followup"]["roles"]["optimizer"]],
               "frozen_adam": options, "original_train_weights": spec["followup"]["train_weights"],
               "recovery_restarts_fresh_process": True, "recovery_refusals": failures,
               "gradient_checks": gradient_rows, "candidates": receipt_rows, "held": spec["held"],
               "synthetic_same_schedule_across_candidates": True,
               "versions": {"torch": str(torch.__version__), "numpy": np.__version__}}
    with args.out.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
