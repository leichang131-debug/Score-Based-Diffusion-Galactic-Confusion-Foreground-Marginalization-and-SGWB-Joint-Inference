#!/usr/bin/env python3
"""Paired, clustered synthetic weak-signal screen through the original 06.4 Head."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import runpy

import numpy as np
import torch

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_v194_d2_axis_loss import axis_projection_loss
from tdcii_v194_d2_stability_common import axis_weight_array
from tdcii_v194_d2_r2_common import (
    adam_bounds, digest, load_protocol, read_json, rng_for, stream_key,
    validate_advance, validate_selection, write_json,
)


TRAINER = Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
ORIGINAL_PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
RANK = 128
DIMENSION = 2 * RANK
FLOOR = 1e-12
STRATA = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
WEAK_STRATA = ("sparse_weak", "mixed_weak")
OVERLAP_ANGLES = (math.pi / 2, 0.49, 0.20)
WEAK_H = (3e-7, 3e-6, 3e-5, 3e-4)
STRONG_H = (0.04, 0.09, 0.16, 0.24)
PROBES = 16


@dataclass(frozen=True)
class Episode:
    axes: torch.Tensor
    gram: torch.Tensor
    features: torch.Tensor
    truth: torch.Tensor
    mass: np.ndarray
    trace: torch.Tensor
    observations: torch.Tensor
    schedule: tuple
    axis_weights: torch.Tensor
    uniform_weights: torch.Tensor
    weak_mask: np.ndarray
    probe_kernel: np.ndarray
    readout: slice
    init_seed: int
    raw_fingerprint: str
    same_h_relative_spread: float
    allocation_frobenius_spread: float
    overlap_angle: float


def need(test, message):
    if not test:
        raise ValueError(message)


def f64(value):
    return torch.as_tensor(value, dtype=torch.float64)


def fingerprint(*items):
    digest = hashlib.sha256()
    for item in items:
        array = np.ascontiguousarray(item)
        digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def parameter_digest(model, ema, optimizer):
    adam = optimizer.state_dict()["state"]
    moments = [entry[key].detach().numpy() for entry in adam.values()
               for key in ("step", "exp_avg", "exp_avg_sq")]
    net = [value.detach().numpy() for value in model.parameters()]
    average = [value.numpy() for value in ema.values()]
    return fingerprint(*net, *average, *moments)


def frame(angle):
    basis = np.eye(DIMENSION)
    u, v = basis[:RANK], basis[RANK:]
    return np.stack((u, np.cos(angle) * u + np.sin(angle) * v))


def stable_allocations(features, support, total, rng):
    """Independently moving allocations with a fixed total, designed before readout."""
    sensitivity = rng.normal(0.0, 0.65, (features.shape[1], len(support)))
    bias = rng.normal(0.0, 0.5, len(support))
    logits = features @ sensitivity + bias
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return total * weights / weights.sum(axis=1, keepdims=True)


def exact_draws(axes, masses, pi, lam, count, rng):
    """Draw from the same normalized Gaussian/rank-128 group mixture as 06.4."""
    output = rng.standard_normal((count, DIMENSION))
    choice = rng.choice(3, size=count, p=np.r_[1.0 - lam, lam * pi])
    for group, basis in enumerate(axes):
        where = choice == group + 1
        if np.any(where):
            delta = (masses[group * RANK:(group + 1) * RANK] / (2 * lam * pi[group]))**0.25
            initial = output[where] @ basis.T
            signs = rng.choice((-1.0, 1.0), size=initial.shape)
            changed = signs * delta + initial * np.sqrt(1.0 - delta**2)
            output[where] += (changed - initial) @ basis
    return output


def make_episode(config, old, stratum, index, rng):
    weak = config["weak"]
    settings = config["adam"]
    family = config["d2"]
    nfit = weak["fit_centers_per_episode"]
    ntest = weak["test_centers_per_episode"]
    draws = weak["draws_per_fit_center"]
    overlaps = OVERLAP_ANGLES
    angle = overlaps[index % len(overlaps)]
    axes = frame(angle)
    np_axes = axes.reshape(DIMENSION, DIMENSION)
    gram = (np_axes @ np_axes.T)**4
    features = rng.uniform(-1.0, 1.0, (nfit + ntest, 10))
    pairs = rng.choice(RANK, size=12, replace=False)
    weak_pairs, strong_pairs = pairs[:8], pairs[8:]
    weak_support = weak_pairs + RANK * rng.integers(0, 2, len(weak_pairs))
    weak_mask = np.zeros(DIMENSION, dtype=bool)
    weak_mask[np.r_[weak_pairs, RANK + weak_pairs]] = True
    strong_support = np.r_[strong_pairs, RANK + strong_pairs]
    masses = np.zeros((len(features), DIMENSION))
    if stratum in WEAK_STRATA:
        scales = WEAK_H
        weak_total = scales[(index // len(overlaps)) % len(scales)]
        masses[:, weak_support] = stable_allocations(features, weak_support, weak_total, rng)
    if stratum in ("mixed_weak", "strong"):
        strong_total = STRONG_H[index % len(STRONG_H)]
        masses[:, strong_support] = stable_allocations(features, strong_support, strong_total, rng)
    trace = masses.sum(axis=1)
    labels = masses @ gram.T
    pi = np.array([0.45, 0.55])
    lam = family["lambda"]
    cap = np.nextafter(family["delta_cap"], 0.0)
    available = np.repeat(2 * lam * pi * cap**4, RANK)
    need(np.all((masses >= 0.0) & (masses < available)), "Infeasible synthetic label")
    trace_spread = float(np.ptp(trace) / max(float(trace.max()), 1e-300))
    allocations = np.diff(masses, axis=0)
    spread = math.sqrt(float(np.max((allocations @ gram * allocations).sum(axis=1))))
    need(trace_spread <= 1e-14 and (stratum == "exact_zero" or spread > 0.0),
         "Same-H allocation control lost its invariant")
    probe_support = np.r_[weak_support, strong_support]
    chosen = rng.choice(probe_support, size=PROBES, replace=True)
    nuisance = rng.standard_normal((PROBES, DIMENSION))
    nuisance /= np.linalg.norm(nuisance, axis=1, keepdims=True)
    probes = 0.75 * np_axes[chosen] + 0.65 * nuisance
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    probe_kernel = (probes @ np_axes.T)**4
    observations = np.concatenate([exact_draws(axes, row, pi, lam, draws, rng)
                                  for row in masses[:nfit]])
    batch = rng.integers(len(observations), size=(settings["updates"], settings["batch_size"]))
    centers = batch // draws
    training = old["training"]
    vp = VPSchedule(training["vp"]["beta_start"], training["vp"]["beta_end"])
    times = rng.uniform(training["vp"]["t_min"], 1.0, batch.shape)
    coefficients = [vp.coefficients(float(value)) for value in times.ravel()]
    alpha = np.array([value.alpha for value in coefficients]).reshape(batch.shape)
    sigma = np.sqrt(np.array([value.noise_variance for value in coefficients]).reshape(batch.shape))
    noise = rng.standard_normal((*batch.shape, DIMENSION))
    init_seed = int(rng.integers(1, 2**31))
    uniform = np.broadcast_to(np.reciprocal(np.maximum(np.square(labels).sum(axis=1, keepdims=True)
                                                       / DIMENSION, FLOOR)), labels.shape).copy()
    weights = axis_weight_array(labels)
    bound = fingerprint(axes, masses, labels, features, probes, observations, batch, centers, times,
                        alpha, sigma, noise, uniform, weights, np.array([init_seed]))
    return Episode(f64(axes), f64(gram), f64(features), f64(labels.reshape(-1, 2, RANK)),
                   masses, f64(trace), f64(observations),
                   (torch.as_tensor(batch), torch.as_tensor(centers), f64(alpha), f64(sigma), f64(noise)),
                   f64(weights), f64(uniform), weak_mask, probe_kernel,
                   slice(nfit, nfit + ntest), init_seed, bound, trace_spread, spread, angle)


def initialize(engine, settings, old, panel, config):
    lam = config["d2"]["lambda"]
    cap = np.nextafter(config["d2"]["delta_cap"], 0.0)
    nfit = config["weak"]["fit_centers_per_episode"]
    limits = old["models"]["initial_delta_clip"]
    delta = np.clip((panel.truth[:nfit].mean(dim=0).numpy() / (2 * lam))**0.25, *limits)
    probability = (delta.ravel() / cap)**4
    bias = np.r_[np.zeros(2), np.log(probability) - np.log1p(-probability)]
    initial = engine["initial_head"](panel.init_seed, old["models"]["head_hidden_width"], DIMENSION + 2, bias)
    head = engine["Head"](initial)
    adam = torch.optim.Adam(head.parameters(), lr=settings["learning_rate"], betas=tuple(settings["betas"]),
                            eps=settings["epsilon"], weight_decay=settings["weight_decay"],
                            amsgrad=settings["amsgrad"], maximize=settings["maximize"],
                            foreach=settings["foreach"], fused=settings["fused"])
    ema = {name: value.detach().clone() for name, value in head.named_parameters()}
    return head, adam, ema


def train_losses(engine, model, panel, step, config):
    batch, centers, alpha, sigma, noise = (field[step] for field in panel.schedule)
    cap = np.nextafter(config["d2"]["delta_cap"], 0.0)
    lam = config["d2"]["lambda"]
    original = engine["grouped_losses"](
        model, panel.features, panel.observations[batch], centers, panel.truth, panel.trace, panel.gram,
        panel.axes, cap, lam, alpha, sigma, noise, DIMENSION,
    )
    delta, log_pi = engine["evaluate_distribution"](model(panel.features[centers]), (2, RANK), cap)
    mass = (2 * lam * torch.exp(log_pi)[..., None] * delta**4).reshape(len(batch), DIMENSION)
    b = panel.truth[centers].reshape(len(batch), DIMENSION)
    bounded = axis_projection_loss(mass, b, panel.gram, panel.axis_weights[centers])
    uniform = axis_projection_loss(mass, b, panel.gram, panel.uniform_weights[centers])
    return original, bounded, uniform


def gradient_norm(value, parameters):
    parts = torch.autograd.grad(value, parameters, retain_graph=True)
    return float(torch.linalg.vector_norm(torch.cat([part.detach().flatten() for part in parts])))


def matching_factor(engine, panel, config, old):
    model, _, _ = initialize(engine, config["adam"], old, panel, config)
    parameters = tuple(model.parameters())
    _, bounded, uniform = train_losses(engine, model, panel, 0, config)
    bounded_norm = gradient_norm(bounded, parameters)
    uniform_norm = gradient_norm(uniform, parameters)
    factor = bounded_norm / uniform_norm if uniform_norm else 0.0
    need(math.isfinite(factor) and (uniform_norm > 0.0 or bounded_norm == 0.0),
         "Uniform comparator could not match initial gradient budget")
    return factor, bounded_norm, uniform_norm


def run_arm(engine, panel, config, old, name, eta, matching):
    settings = config["adam"]
    model, optimizer, ema = initialize(engine, settings, old, panel, config)
    coefficients = f64(config["weak"]["train_weights"])
    params = tuple(model.parameters())
    bounds = adam_bounds(settings)
    violations = {"gradient_norm": 0, "gradient_ratio": 0, "adam_bound": 0}
    largest_step = max_ratio = max_gradient = largest_overrun = 0.0
    max_param_blocks = {key: 0.0 for key in ema}
    for iteration in range(settings["updates"]):
        optimizer.zero_grad(set_to_none=True)
        original, bounded, uniform = train_losses(engine, model, panel, iteration, config)
        base = coefficients @ original
        penalty = None
        if name != "baseline":
            penalty = eta * bounded if name == "capped_relative" else eta * matching * uniform
        if penalty is None:
            loss = base
            ratio = 0.0
        else:
            coherent = sum(gradient_norm(a * term, params) for a, term in zip(coefficients, original, strict=True)
                           if a != 0)
            added = gradient_norm(penalty, params)
            need(coherent > 0 or added == 0.0, "Nonzero added gradient without a coherent reference")
            ratio = added / coherent if coherent else 0.0
            loss = base + penalty
        loss.backward()
        max_ratio = max(max_ratio, ratio)
        before = [param.detach().clone() for param in params]
        norm = float(torch.linalg.vector_norm(torch.cat([param.grad.detach().flatten() for param in params])))
        need(math.isfinite(norm) and torch.isfinite(loss).item(), "Nonfinite weak-synthetic objective")
        max_gradient = max(max_gradient, norm)
        violations["gradient_norm"] += norm > settings["gradient_abs_norm_max"]
        violations["gradient_ratio"] += ratio > settings["coherent_ratio_max"]
        optimizer.step()
        overrun = -math.inf
        with torch.no_grad():
            for (key, parameter), old_parameter in zip(model.named_parameters(), before, strict=True):
                t = int(optimizer.state[parameter]["step"].item())
                need(t == iteration + 1, "Unexpected actual Adam parameter counter")
                update = (parameter - old_parameter).abs()
                tolerance = settings["roundoff_multiplier"] * 2.0**-53 * torch.maximum(
                    torch.ones_like(parameter), torch.maximum(parameter.abs(), old_parameter.abs()),
                )
                need(torch.isfinite(parameter).all().item(), "Nonfinite Adam update")
                overrun = max(overrun, float((update - bounds[t] - tolerance).max()))
                largest_step = max(largest_step, float(update.max()))
                max_param_blocks[key] = max(max_param_blocks[key], float(torch.linalg.vector_norm(update)))
                ema[key].lerp_(parameter, 1.0 - settings["ema_decay"])
        largest_overrun = max(largest_overrun, overrun)
        violations["adam_bound"] += overrun > 0.0
    info = readout(engine, panel, ema, config)
    summary = {"excess": float(np.mean(info["weak_excess"])),
               "undershoot": float(np.mean(info["weak_under"])),
               "tensor": float(np.mean(info["full_risk"])), "probe": float(np.mean(info["probe_risk"])),
               "zero_tensor": max(info["absolute_tensor_frobenius"]),
               "zero_trace": max(info["absolute_double_trace_error"]),
               "zero_probe": max(info["absolute_probe_max"])}
    return {
        "arm": name, "eta": eta, "uniform_multiplier": matching if name == "gradient_matched_uniform" else None,
        **summary, "endpoint_rows": info, "guards_passed": not any(violations.values()), "violations": violations,
        "max_gradient_norm": max_gradient, "max_added_coherent_ratio": max_ratio,
        "max_adam_coordinate_step": largest_step, "max_adam_coordinate_excess_over_bound": largest_overrun,
        "max_parameter_block_l2_step": max_param_blocks, "updates": settings["updates"],
        "final_parameter_adam_and_ema_sha256": parameter_digest(model, ema, optimizer),
    }


def readout(engine, panel, ema, config):
    model = engine["Head"]({key: value.detach().numpy() for key, value in ema.items()})
    lam = config["d2"]["lambda"]
    cap = np.nextafter(config["d2"]["delta_cap"], 0.0)
    with torch.no_grad():
        delta, pi = engine["evaluate_distribution"](model(panel.features[panel.readout]), (2, RANK), cap)
        need((delta > 0).all().item() and (delta < config["d2"]["delta_cap"]).all().item(), "Invalid model displacements")
        need(float((torch.exp(pi).sum(dim=1) - 1.0).abs().max()) <= 1e-10, "Invalid group weight closure")
        m = (2 * lam * torch.exp(pi)[..., None] * delta**4).flatten(1).numpy()
    truth = panel.mass[panel.readout]
    residual = m - truth
    gram = panel.gram.numpy()
    b = truth @ gram
    weak_residual = (residual @ gram)[:, panel.weak_mask]
    weak_scale = np.maximum(np.square(b[:, panel.weak_mask]).sum(axis=1), FLOOR)
    tensor_error = np.maximum((residual @ gram * residual).sum(axis=1), 0.0)
    true_tensor = np.maximum((truth @ gram * truth).sum(axis=1), 0.0)
    probes_error = residual @ panel.probe_kernel.T
    true_probes = truth @ panel.probe_kernel.T
    trace_error = residual.sum(axis=1)
    return {
        "weak_excess": (np.square(np.maximum(weak_residual, 0.0)).sum(axis=1) / weak_scale).tolist(),
        "weak_under": (np.square(np.minimum(weak_residual, 0.0)).sum(axis=1) / weak_scale).tolist(),
        "full_risk": (tensor_error / np.maximum(true_tensor, FLOOR)).tolist(),
        "probe_risk": (np.square(probes_error).sum(axis=1)
                       / np.maximum(np.square(true_probes).sum(axis=1), FLOOR)).tolist(),
        "absolute_tensor_frobenius": np.sqrt(tensor_error).tolist(),
        "absolute_probe_max": np.abs(probes_error).max(axis=1).tolist(),
        "absolute_double_trace_error": np.abs(trace_error).tolist(),
    }


def phase_plan(config, phase, lock):
    rules = config["weak"]
    if phase == "development":
        return rules["episodes_per_family"], rules["eta_grid"][1:]
    candidate = lock["candidate"]
    return lock["confirmation_episodes_per_family"], [candidate["eta"]]


def paired_comparisons(engine, panel, config, old, eta_choices):
    factor, bounded, uniform = matching_factor(engine, panel, config, old)
    exact = factor * uniform
    matching_error = abs(exact - bounded)
    need(matching_error <= 4*np.finfo(float).eps*max(exact, bounded),
         "Uniform comparator missed the fit-only gradient match")
    arms = {"baseline": run_arm(engine, panel, config, old, "baseline", 0.0, factor)}
    for eta in eta_choices:
        arms[f"relative_{eta:.2f}"] = run_arm(engine, panel, config, old, "capped_relative", eta, factor)
        arms[f"uniform_{eta:.2f}"] = run_arm(engine, panel, config, old, "gradient_matched_uniform", eta, factor)
    return arms, {"absolute_difference": matching_error, "bounded_gradient_norm": bounded,
                  "scaled_uniform_gradient_norm": exact,
                  "raw_uniform_gradient_norm": uniform, "factor": factor}


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    protocol = load_protocol(args.protocol)
    validate_advance(args.advance, protocol, script_dir=Path(__file__).resolve().parent)
    if args.phase == "development":
        need(args.selection is None, "Development does not accept a candidate lock")
        signed = None
    else:
        need(args.selection is not None, "Confirmation needs a positive candidate lock")
        signed = validate_selection(args.selection, protocol, args.advance)
    count, eta_choices = phase_plan(protocol, args.phase, signed)
    need(count > 1 and all(eta in protocol["weak"]["eta_grid"][1:] for eta in eta_choices),
         "Unregistered number of episodes or eta values")
    engine = runpy.run_path(str(TRAINER))
    old = read_json(ORIGINAL_PROTOCOL)
    need(protocol["weak"]["families"] == list(STRATA) and protocol["weak"]["ridge"] == 0,
         "Round-two fixture or ridge plan changed")
    study_role = f"weak_{args.phase}"
    stream = rng_for(protocol, study_role)
    families = {}
    observed_seeds = set()
    for name in STRATA:
        records = []
        for index in range(count):
            episode_seed = int(stream.integers(0, 2**63, dtype=np.int64))
            need(episode_seed not in observed_seeds, "Repeated episode seed")
            observed_seeds.add(episode_seed)
            rng = np.random.Generator(np.random.PCG64(episode_seed))
            panel = make_episode(protocol, old, name, index, rng)
            arms, matching = paired_comparisons(engine, panel, protocol, old, eta_choices)
            records.append({
                "episode_id": f"{name}-{index:03d}", "episode_seed": episode_seed, "initialization_seed": panel.init_seed,
                "paired_input_sha256": panel.raw_fingerprint, "same_h_relative_span": panel.same_h_relative_spread,
                "allocation_frobenius_span": panel.allocation_frobenius_spread, "overlap_angle": panel.overlap_angle,
                "weak_axes": np.flatnonzero(panel.weak_mask).tolist(), "gradient_matching": matching, "arms": arms,
            })
        families[name] = records
    return {
        "schema": "tdcii-v194-d2-round2-weak-screen-v1", "phase": args.phase,
        "protocol_sha256": digest(args.protocol), "implementation_sha256": digest(__file__),
        "advance_sha256": digest(args.advance), "held": protocol["held"],
        "selection_sha256": digest(args.selection) if args.selection else None,
        "stream_key": stream_key(protocol, study_role),
        "families": families, "episodes_per_family": count, "fit_centers_per_episode": protocol["weak"]["fit_centers_per_episode"],
        "test_centers_per_episode": protocol["weak"]["test_centers_per_episode"],
        "update_count_per_arm": protocol["adam"]["updates"], "eta_choices": eta_choices,
        "design": {"overlap_angles": list(OVERLAP_ANGLES), "weak_H": list(WEAK_H),
                   "strong_H": list(STRONG_H), "probes": PROBES,
                   "same_H_per_episode": True, "gradient_matching_uses_fit_only_initial_batch": True,
                   "independent_unit": "episode with independently seeded fit/readout, observed arms paired"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--advance", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--phase", choices=("development", "confirmation"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    write_json(args.out, run(args))


if __name__ == "__main__":
    main()
