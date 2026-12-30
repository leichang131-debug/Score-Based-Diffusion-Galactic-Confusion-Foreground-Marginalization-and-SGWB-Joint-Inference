#!/usr/bin/env python3
"""Check fixed-frame axis supervision and its connection to the existing grouped head."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import runpy

import numpy as np
from scipy.special import expit, softmax
import torch

from tdcii_v194_d2_axis_loss import axis_projection_loss, axis_weights
from tdcii_v194_d2_fixtures import build_fixtures


PIN = "9b6545e01f80d06d103e5a4aac39a517b1e2b5885d90d68f41b2784a2e9c1802"
ORIGINAL = Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
ORIGINAL_PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
FRAME_RECEIPT = Path("results/research/route-b/v193-step064/panel-receipt.json")
FRAME = FRAME_RECEIPT.with_name("frames.npz")
FRAME_RECEIPT_PIN = "af9f19271e6d9d4c431788bf7ebd27a42b09af0dc54f0615a6547058a5f65403"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def t(value):
    return torch.tensor(value, dtype=torch.float64)


def fixture_arrays(fixture):
    gram = np.asarray(fixture.gram, dtype=float)
    b = np.asarray(fixture.b, dtype=float).ravel()
    w = np.asarray(fixture.axis_weights, dtype=float).ravel()
    return gram, b, w


def mass_and_torch_loss(engine, logits, b, w, gram, shape, lam, cap, floor, weight, regularizer):
    delta, logpi = engine["evaluate_distribution"](logits, shape, cap)
    mass = (2 * lam * torch.exp(logpi)[..., None] * delta.pow(4)).flatten(1)
    target = t(b).expand_as(mass)
    fixed_weight = t(w).expand_as(mass)
    axis = axis_projection_loss(mass, target, t(gram), fixed_weight)
    tensor = ((mass @ t(gram) * mass - 2 * mass * target).sum(dim=1)
              / torch.clamp(target.square().sum(dim=1), min=floor)).mean()
    reg = mass.square().mean()
    return mass, tensor, axis, tensor + weight * axis + regularizer * reg


def analytical(logits, b, w, gram, shape, lam, cap, floor, weight, regularizer):
    """Independent chain rule in the existing softmax and sigmoid coordinates."""
    group_count, rank = shape
    pi = softmax(logits[:group_count])
    p = expit(logits[group_count:].reshape(shape))
    normalizer = max(math.fsum(float(x) ** 2 for x in b), floor)
    mass = 2 * lam * cap**4 * pi[:, None] * p
    v = mass.ravel()
    residual = gram @ v - b
    derivative = (
        2 * residual / normalizer
        + 2 * weight * gram.T @ (w * residual) / len(v)
        + 2 * regularizer * v / len(v)
    ).reshape(shape)
    grouped = np.sum(derivative * mass, axis=1)
    wrt_group = grouped - pi * grouped.sum()
    wrt_amplitude = derivative * mass * (1 - p)
    objective = (np.dot(v, gram @ v - 2 * b) / normalizer
                 + weight * np.mean(w * residual**2) + regularizer * np.mean(v**2))
    return mass.ravel(), np.concatenate((wrt_group, wrt_amplitude.ravel())), float(objective)


def directional_fd(objective, x, v, h):
    return (
        -objective(x + 2 * h * v) + 8 * objective(x + h * v)
        - 8 * objective(x - h * v) + objective(x - 2 * h * v)
    ) / (12 * h)


def verify_one(engine, fixture, settings, rng):
    gram, b, w = fixture_arrays(fixture)
    shape = settings["groups"], settings["rank_per_group"]
    lam, cap, floor = settings["lambda"], np.nextafter(settings["delta_cap"], 0), settings["axis_scale_squared_floor"]
    require(np.array_equal(axis_weights(t(b), floor).numpy(), w), "Frozen axis scales disagree")
    # The central mass point stays feasible even when the target is below the weak-signal floor.
    # This probe concerns chain-rule arithmetic, including pressure faces of the logits.
    pi = np.array([.42, .58])
    scale = np.maximum(np.abs(b), math.sqrt(floor) / 2)
    sigmoid = np.clip((scale.reshape(shape) / (2 * lam * pi[:, None] * cap**4)) * .7, 1e-12, .82)
    x = np.concatenate((np.log(pi), (np.log(sigmoid) - np.log1p(-sigmoid)).ravel()))
    directions = rng.normal(size=(4, x.size))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    rows = []
    for axis_coefficient in settings["axis_loss_weights"]:
        for regularizer in settings["regularization_grid"]:
            logits = t(x[None]).requires_grad_(True)
            masses, tensor, axis, objective = mass_and_torch_loss(
                engine, logits, b, w, gram, shape, lam, cap, floor, axis_coefficient, regularizer,
            )
            (gradient,) = torch.autograd.grad(objective, logits)
            ideal_masses, independent_gradient, ideal = analytical(
                x, b, w, gram, shape, lam, cap, floor, axis_coefficient, regularizer,
            )
            max_mass_difference = float(np.max(np.abs(masses.detach().numpy()[0] - ideal_masses)))
            torch_gradient = gradient.numpy().ravel()
            gradient_difference = float(np.max(np.abs(torch_gradient - independent_gradient)))
            errors = [
                [abs(directional_fd(
                    lambda point: analytical(point, b, w, gram, shape, lam, cap, floor, axis_coefficient, regularizer)[2],
                    x, v, step,
                ) - float(np.dot(v, torch_gradient))) for v in directions]
                for step in settings["gradient_steps"]
            ]
            max_fd_difference = max(x for row in errors for x in row)
            require(max_mass_difference <= 1e-14 and abs(float(objective.detach()) - ideal) <= 1e-9
                    and max(gradient_difference, max_fd_difference) <= settings["gradient_abs"],
                    f"Head/tensor gradient mismatch at {fixture.label}: {gradient_difference}, {max_fd_difference}")
            rows.append({
                "axis_loss_coefficient": axis_coefficient,
                "regularizer_coefficient": regularizer,
                "differentiated_logits": len(x),
                "original_normalized_tensor_term": float(tensor.detach()),
                "axis_term": float(axis.detach()),
                "max_mass_abs_error": max_mass_difference,
                "max_torch_vs_analytic_gradient_abs": gradient_difference,
                "max_directional_fd_abs_by_step": [max(x) for x in errors],
            })
    return rows


def verify_existing_losses(engine, fixture, settings, rng):
    shape = settings["groups"], settings["rank_per_group"]
    gram, b, w = fixture_arrays(fixture)
    lam = settings["lambda"]
    cap = np.nextafter(settings["delta_cap"], 0)
    floor = settings["axis_scale_squared_floor"]
    logits = rng.normal(-3, .4, size=(2, shape[0]+b.size))
    logits[:, :shape[0]] += 3
    head_output = t(logits).requires_grad_(True)
    observations = t(rng.normal(size=(4, settings["synthetic_dimension"])))
    centers = torch.tensor([0, 1, 0, 1])
    features = torch.eye(2, dtype=torch.float64)
    directions = t(fixture.axes)
    b_repeated = t(np.stack((b, b))).reshape(2, *shape)
    fixed_trace = t([sum(fixture.target_masses)] * 2)
    old_terms = engine["grouped_losses"](
        lambda q: q @ head_output, features, observations, centers, b_repeated, fixed_trace,
        t(gram), directions, cap, lam, t([.35] * len(centers)), t([.8] * len(centers)),
        t(rng.normal(size=observations.shape)), settings["synthetic_dimension"],
    )
    mass, tensor, new_axis, _ = mass_and_torch_loss(
        engine, head_output[centers], b, w, gram, shape, lam, cap, floor, 1, 0,
    )
    require(torch.equal(old_terms[0], tensor), "Existing stage 06.4 tensor term changed")
    original_sum = old_terms.sum()
    switched_off = original_sum + 0.0 * new_axis
    before, = torch.autograd.grad(original_sum, head_output, retain_graph=True)
    zero, = torch.autograd.grad(switched_off, head_output, retain_graph=True)
    axis_gradient, = torch.autograd.grad(new_axis, head_output, retain_graph=True)
    after, = torch.autograd.grad(original_sum + new_axis, head_output)
    change = float(torch.max(torch.abs(after - before - axis_gradient)))
    require(torch.equal(before, zero) and torch.equal(original_sum, switched_off)
            and change <= settings["gradient_abs"],
            "Optional axis supervision changed the baseline or failed gradient additivity")
    return {
        "existing_original_loss_labels": list(engine["LOSS_LABELS"]),
        "unchanged_original_density_implementation": True,
        "zero_coefficient_objective_and_gradient_bitwise_equal": True,
        "axis_gradient_additivity_max_abs_error": change,
        "baseline_gradient_norm": float(torch.linalg.vector_norm(before)),
        "axis_gradient_norm": float(torch.linalg.vector_norm(axis_gradient)),
        "mass_rows_checked": len(mass),
        "optimizer_updates": 0,
    }


def refusal_controls():
    m = t([.1, .2]).requires_grad_(True)
    b = t([.2, .3]).requires_grad_(True)
    g = torch.eye(2, dtype=torch.float64).requires_grad_(True)
    w = axis_weights(b, 1e-12).requires_grad_(True)
    axis_projection_loss(m, b, g, w).backward()
    require(m.grad is not None and b.grad is None and g.grad is None and w.grad is None,
            "Frozen labels, weights or geometry received gradients")
    bad = {
        "wrong_denominator": lambda: axis_projection_loss(m, b[:1], g, w),
        "zero_weight": lambda: axis_projection_loss(m, b, g, w * 0),
        "nonfinite_label": lambda: axis_projection_loss(m, b * torch.inf, g, w),
        "invalid_floor": lambda: axis_weights(b, 0),
    }
    for key, call in bad.items():
        try:
            call()
        except ValueError:
            continue
        raise ValueError(f"Did not refuse invalid input: {key}")
    return {**dict.fromkeys(bad, True), "physical_labels_weights_and_gram_detached": True}


def archived_frame(engine, settings, rng):
    """Use the frozen 06.4 axes with entirely synthetic projected labels and y."""
    require(sha(FRAME_RECEIPT) == FRAME_RECEIPT_PIN, "Original 06.4 frame receipt changed")
    manifest = json.loads(FRAME_RECEIPT.read_bytes())
    require(manifest["protocol_sha256"] == sha(ORIGINAL_PROTOCOL)
            and manifest["frame_sha256"] == sha(FRAME), "Original 06.4 frame file changed")
    with np.load(FRAME, allow_pickle=False) as vectors:
        axes = vectors["f395-0__axis"]
    shape = (settings["groups"], settings["rank_per_group"], 4740)
    require(axes.shape == shape, f"Original full-band rank or dimension changed: {axes.shape}")
    original_fingerprint = hashlib.sha256(np.ascontiguousarray(axes, dtype="<f8")).hexdigest()
    require(original_fingerprint == manifest["frames"]["f395-0"]["axis_sha256"], "Signed axis frame differs")
    gram = (axes.reshape(-1, axes.shape[-1]) @ axes.reshape(-1, axes.shape[-1]).T)**4
    orth = float(np.max(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(shape[1]))))
    require(orth <= settings["orthogonality_abs"], "Original within-group orthogonality no longer satisfies 06.4")
    target_mass = np.zeros(shape[:2])
    target_mass[:, :4] = rng.uniform(.015, .045, size=(shape[0], 4))
    b = gram @ target_mass.ravel()
    w = axis_weights(t(b), settings["axis_scale_squared_floor"]).numpy()
    fixture = SimpleNamespace(axes=axes, gram=gram, b=b, axis_weights=w,
                              label="archived_06.4_frame_synthetic_labels", target_masses=target_mass.ravel())
    checks = verify_one(engine, fixture, settings, rng)
    connection = verify_existing_losses(engine, fixture, {**settings, "synthetic_dimension": 4740}, rng)
    require(hashlib.sha256(np.ascontiguousarray(axes, dtype="<f8")).hexdigest() == original_fingerprint,
            "The original signed axes were modified")
    return {
        "axis_shape": list(shape), "axis_sha256": original_fingerprint,
        "original_frame_file_sha256": manifest["frame_sha256"], "frame_receipt_sha256": FRAME_RECEIPT_PIN,
        "within_group_orthogonality_abs": orth, "synthetic_observations_and_labels_only": True,
        "gradient_checks": checks, "original_loss_connection": connection,
    }


def run(protocol):
    settings = protocol["d2"]
    engine = runpy.run_path(str(ORIGINAL))
    old = json.loads(ORIGINAL_PROTOCOL.read_bytes())["models"]
    require((old["groups"], old["ranks"]["f395-0"], old["lambda"], old["delta_cap"])
            == tuple(settings[k] for k in ("groups", "rank_per_group", "lambda", "delta_cap")),
            "The original model family differs from the frozen fixture")
    fixtures = build_fixtures(protocol)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([settings["root"], 904])))
    rows = {name: verify_one(engine, obj, settings, rng) for name, obj in fixtures.items()}
    main = next(ob for ob in fixtures.values() if ob.case == "cross_group_overlap")
    return {
        "scope": "fixed_axis_calculus_only",
        "protocol_sha256": PIN,
        "implementation_sha256": sha(Path(__file__)),
        "axis_loss_sha256": sha(Path(axis_projection_loss.__globals__["__file__"])),
        "synthetic_fixtures_sha256": sha(Path(build_fixtures.__globals__["__file__"])),
        "torch_version": torch.__version__,
        "gradient_check_frozen_claims": rows,
        "existing_trainer_connection": verify_existing_losses(engine, main, settings, rng),
        "archived_full_band_frame": archived_frame(engine, settings, rng),
        "refusals": refusal_controls(), "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(sha(args.protocol) == PIN, "Unrecognized frozen D2 protocol")
    protocol = json.loads(args.protocol.read_bytes())
    for name, digest in protocol["input_sha256"].items():
        require(sha(Path(name)) == digest, f"Frozen input changed: {name}")
    torch.set_num_threads(protocol["d2"]["max_threads"])
    report = run(protocol)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
