#!/usr/bin/env python3
"""Audit frozen two-group rank-128 density, white moments, and fixed-y tangents."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, roots_legendre
import torch

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import (
    GroupedNormalization,
    fourth_inner,
    grouped_torch,
)


PIN = "9b6545e01f80d06d103e5a4aac39a517b1e2b5885d90d68f41b2784a2e9c1802"
MODEL = Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py")
REGISTERED = Path("configs/research/route-b/v193-step064/protocol.json")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
LOG_2PI = math.log(2 * math.pi)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def array_sha(*values):
    h = sha256()
    for value in values:
        array = np.asarray(value, dtype="<f8", order="C")
        h.update(str(array.shape).encode("ascii"))
        h.update(array.tobytes())
    return h.hexdigest()


def maxabs(values):
    return float(np.max(np.abs(values)))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-300))


def read_protocol(path):
    raw = path.read_bytes()
    require(digest(raw) == PIN, "Changed D1/D2 protocol")
    protocol = json.loads(raw)
    require(protocol["scope"] == "archived_center_diagnosis_and_synthetic_fixed_axis_verification",
            "Unexpected authorisation")
    for name, expected in protocol["input_sha256"].items():
        require(digest(Path(name).read_bytes()) == expected, f"Changed frozen input: {name}")
    official = json.loads(REGISTERED.read_bytes())
    config = official["models"]
    d2 = protocol["d2"]
    require((config["ranks"]["f395-0"], config["groups"], config["lambda"], config["delta_cap"]) ==
            (d2["rank_per_group"], d2["groups"], d2["lambda"], d2["delta_cap"]),
            "Changed original rank, number of groups, strength, or cap")
    require(all(os.environ.get(name) == "1" for name in THREADS),
            "Freeze BLAS and OpenMP thread limits before launch")
    return protocol


def make_axes(rank, dimension, angle):
    # For all arms only the first 2D block is active in the quadrature fixture.
    # Extra rows are retained in every call to the genuine rank-128 evaluator.
    first = np.eye(dimension)[:rank]
    second = first.copy()
    c, s = math.cos(angle), math.sin(angle)
    second[:2, :2] = [[c, -s], [s, c]]
    rest = np.arange(2, rank)
    second[rest, rest], second[rest, rest + rank] = c, s
    return np.stack((first, second))


def make_parameters(spec):
    cap = np.nextafter(spec["delta_cap"], 0.)
    delta = np.zeros((spec["groups"], spec["rank_per_group"]))
    delta[:, :2] = [[cap, 0.44], [0.68, 0.74]]
    return delta, np.array([0.37, 0.63])


def explicit_components(model, alpha):
    """Independent reduced sign enumeration; all transverse dimensions are N(0,I)."""
    axes = model.directions[:, :2, :2]
    delta = alpha * model.deltas[:, :2]
    require(not np.any(model.deltas[:, 2:]), "Reduced oracle would discard a nonzero axis")
    require(not np.any(model.directions[:, :2, 2:]), "Reduced oracle would discard axis support")
    means, covs, probs = [np.zeros(2)], [np.eye(2)], [1. - model.strength]
    for u, d, w in zip(axes, delta, model.weights, strict=True):
        cov = np.eye(2) - u.T @ (d[:, None] ** 2 * u)
        for signs in product((-1., 1.), repeat=2):
            means.append((d * np.asarray(signs)) @ u)
            covs.append(cov)
            probs.append(model.strength * w / 4.)
    return np.asarray(means), np.asarray(covs), np.asarray(probs)


def explicit_ratio(model, points, alpha):
    """Density from multivariate Gaussian signs; never uses grouped-axis algebra."""
    means, covs, weights = explicit_components(model, alpha)
    terms = []
    y = points[:, :2]
    for m, cov, mixture in zip(means, covs, weights, strict=True):
        if mixture:
            q = np.einsum("ni,ij,nj->n", y - m, np.linalg.inv(cov), y - m)
            _, logdet = np.linalg.slogdet(cov)
            terms.append(np.log(mixture) - .5 * (q + logdet))
    return logsumexp(terms, axis=0) + .5 * np.sum(y ** 2, axis=1)


def tensor_from_sign_mixture(means, covs, weights):
    tensor = np.zeros((2, 2, 2, 2))
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    gaussian_pairs = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    for index in np.ndindex(tensor.shape):
        for m, cov, p in zip(means, covs, weights, strict=True):
            mean4 = np.prod([m[i] for i in index])
            cross = 0.
            for a, b in pairs:
                remaining = [t for t in range(4) if t not in (a, b)]
                cross += cov[index[a], index[b]] * m[index[remaining[0]]] * m[index[remaining[1]]]
            fourth = sum(cov[index[a], index[b]] * cov[index[c], index[d]]
                         for (a, b), (c, d) in gaussian_pairs)
            tensor[index] += p * (mean4 + cross + fourth)
        tensor[index] -= sum(float(index[a] == index[b] and index[c] == index[d])
                             for (a, b), (c, d) in gaussian_pairs)
    return tensor


def integrated_moments(model, nodes, alpha=1.):
    """Integrate the reduced production marginal in x-y coordinates with fixed quadrature."""
    grid, weight = roots_legendre(nodes)
    grid *= 12.
    weight *= 12.
    point = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)
    marginal = GroupedNormalization(model.directions[:, :2, :2], model.deltas[:, :2],
                                    model.weights, model.strength)
    require(not np.any(model.directions[:, :2, 2:]) and not np.any(model.deltas[:, 2:]),
            "Gaussian complement requirement violated")
    logp = marginal.evaluate(point, alpha=alpha).log_ratio - LOG_2PI - .5 * np.sum(point ** 2, axis=1)
    weighted = np.outer(weight, weight).ravel() * np.exp(logp)
    mean = weighted @ point
    second = point.T @ (weighted[:, None] * point)
    fourth = np.einsum("n,ni,nj,nk,nl->ijkl", weighted, point, point, point, point, optimize=True)
    ident = np.eye(2)
    pair = np.einsum("ij,kl->ijkl", ident, ident)
    cumulant = fourth - (pair + pair.transpose(0, 2, 1, 3) + pair.transpose(0, 2, 3, 1))
    return float(weighted.sum()), mean, second, cumulant


def dense_log_reference(model, points):
    # For dense activity expand each signed one-dimensional factor before
    # combining the group products. There is no 2**128 component enumeration.
    group = []
    for axes, delta, weight in zip(model.directions, model.deltas, model.weights, strict=True):
        x = points @ axes.T
        variance = 1. - delta ** 2
        both = np.stack((-0.5 * (np.square(x - delta) / variance + np.log(variance)),
                         -0.5 * (np.square(x + delta) / variance + np.log(variance))))
        log_ratio = logsumexp(both, axis=0) - math.log(2.) + 0.5 * x ** 2
        group.append(math.log(model.strength * weight) + log_ratio.sum(axis=1))
    group.append(np.full(len(points), math.log1p(-model.strength)))
    return logsumexp(group, axis=0)


def density_checks(model, dense_model, points):
    means, covs, probs = explicit_components(model, 1.)
    mass = float(probs.sum())
    explicit_mean = probs @ means
    explicit_cov = np.einsum("n,nij->ij", probs, covs) + means.T @ (probs[:, None] * means)
    centered = tensor_from_sign_mixture(means, covs, probs)
    active_atoms, signs = model.fourth_atoms()
    atom = active_atoms[:, :2]
    converted = np.einsum("n,ni,nj,nk,nl->ijkl", signs, atom, atom, atom, atom)
    reduced = GroupedNormalization(model.directions[:, :2, :2], model.deltas[:, :2],
                                   model.weights, model.strength)
    mass_medium, _, _, _ = integrated_moments(model, 192)
    mass_fine, mean_fine, second_fine, tensor_fine = integrated_moments(model, 256)
    projection_difference = []
    reduced_difference = []
    for alpha in (0., .37, 1.):
        measured = model.evaluate(points, alpha=alpha).log_ratio
        projection_difference.append(maxabs(measured - explicit_ratio(model, points, alpha)))
        reduced_difference.append(maxabs(measured - reduced.evaluate(points[:, :2], alpha=alpha).log_ratio))
    n = model.dimension
    group_spd_min = []
    dense_cov_errors = []
    for u, d in zip(dense_model.directions, dense_model.deltas, strict=True):
        # The passive projector and independent active Gaussian variances
        # reconstruct covariance independently of the signed mean calculation.
        sign_second = (u.T * d ** 2) @ u
        cov = (np.eye(n) - u.T @ u) + (u.T * (1. - d ** 2)) @ u
        group_spd_min.append(float(np.linalg.eigvalsh(cov)[0]))
        dense_cov_errors.append(maxabs(cov + sign_second - np.eye(n)))
    zeros = GroupedNormalization(model.directions, np.zeros_like(model.deltas), model.weights, model.strength)
    baseline = GroupedNormalization(model.directions, model.deltas, model.weights, 0.)
    zero_cases = (model.evaluate(points, alpha=0.), zeros.evaluate(points), baseline.evaluate(points),
                  dense_model.evaluate(points, alpha=0.))
    no_correction = max(maxabs(zero.log_ratio) for zero in zero_cases)
    no_score = max(maxabs(zero.white_score_correction) for zero in zero_cases)
    return {
        "quadrature_mass_abs": abs(mass_fine - 1.),
        "quadrature_refinement_abs": abs(mass_fine - mass_medium),
        "quadrature_mean_max_abs": maxabs(mean_fine),
        "quadrature_covariance_max_abs": maxabs(second_fine - np.eye(2)),
        "sign_mixture_mass_abs": abs(mass - 1.),
        "sign_mixture_mean_max_abs": maxabs(explicit_mean),
        "sign_mixture_covariance_max_abs": maxabs(explicit_cov - np.eye(2)),
        "dense_group_covariance_max_abs": max(dense_cov_errors),
        "active_fourth_cumulant_wick_relative": relative(centered, converted),
        "active_fourth_cumulant_quadrature_relative": relative(tensor_fine, centered),
        "complete_fourth_gram_wick_relative": relative(
            np.asarray(fourth_inner(active_atoms, signs, active_atoms, signs, block=71)),
            np.asarray(np.sum(centered ** 2)),
        ),
        "full_sparse_vs_explicit_log_ratio_nat": max(projection_difference),
        "full_sparse_vs_reduced_log_ratio_nat": max(reduced_difference),
        "full_dense_vs_independent_signed_log_ratio_nat": maxabs(
            dense_model.evaluate(points).log_ratio - dense_log_reference(dense_model, points)
        ),
        "zero_or_vp_terminal_log_ratio_abs_nat": no_correction,
        "zero_or_vp_terminal_white_score_abs": no_score,
    }, min(group_spd_min), len(probs)


def raw_path(axes, delta, weights, strength, factor, d_delta, d_weight, d_factor, u):
    step_delta = delta + np.einsum("p,pgr->gr", u, d_delta)
    step_weights = weights + u @ d_weight
    step_factor = factor + np.einsum("p,pij->ij", u, d_factor)
    return GroupedNormalization(axes, step_delta, step_weights, strength), step_factor


def raw_log_reference(model, y, lower):
    whitened = np.linalg.solve(lower, y.T).T
    _, logdet = np.linalg.slogdet(lower)
    return explicit_ratio(model, whitened, 1.) - .5 * (model.dimension * LOG_2PI
                                                       + np.sum(whitened ** 2, axis=1)) - logdet


def central(function, width, step):
    identity = np.eye(width)
    return np.stack([(function(step * u) - function(-step * u)) / (2 * step) for u in identity], axis=-1)


def torch_tension(model, observations, factor, d_delta, d_weight, d_factor):
    def convert(x):
        return torch.as_tensor(np.array(x, copy=True), dtype=torch.float64)
    axis = convert(model.directions)
    delta = convert(model.deltas)
    weights = convert(model.weights)
    y = convert(observations)
    scale = convert(factor)
    td = convert(d_delta)
    tw = convert(d_weight)
    tf = convert(d_factor)
    u = torch.zeros(len(td), dtype=torch.float64, requires_grad=True)

    def torch_raw(v):
        l = scale + torch.einsum("p,pij->ij", v, tf)
        z = torch.linalg.solve_triangular(l, y.T, upper=False).T
        d = delta + torch.einsum("p,pgr->gr", v, td)
        w = weights + v @ tw
        q, _, _ = grouped_torch(z, axis, d, torch.log(w), model.strength)
        return q - .5 * (model.dimension * LOG_2PI + z.square().sum(dim=1)) - torch.log(l.diagonal()).sum()

    autodiff = torch.autograd.functional.jacobian(torch_raw, u).detach().numpy()
    t = torch.linalg.solve_triangular(scale, y.T, upper=False).T.detach().requires_grad_(True)
    alpha = convert(np.linspace(0., 1., len(y)))
    r, _, score = grouped_torch(t, axis, delta, torch.log(weights), model.strength, alpha)
    auto_score = torch.autograd.grad(r.sum(), t)[0]
    reference = model.evaluate(t.detach().numpy(), alpha=alpha.numpy())
    return {
        "torch_raw_log_density": torch_raw(u).detach().numpy(),
        "torch_raw_parameter_tangents": autodiff,
        "vp_torch_np_density_max_abs_nat": maxabs(r.detach().numpy() - reference.log_ratio),
        "vp_torch_np_score_max_abs": maxabs(score.detach().numpy() - reference.white_score_correction),
        "vp_torch_score_autodiff_max_abs": maxabs(score.detach().numpy() - auto_score.detach().numpy()),
    }


def derivative_checks(model, points, steps, cap):
    n = model.dimension
    lower = np.diag(np.linspace(.76, 1.43, n))
    lower[1, 0], lower[7, 1], lower[-1, 0] = .12, -.17, .09
    d_lower = np.zeros((2, n, n))
    d_lower[0, 0, 0], d_lower[0, 1, 0], d_lower[0, -1, -1] = .11, -.13, .17
    d_lower[1, 1, 1], d_lower[1, 7, 1], d_lower[1, -1, 0] = -.14, .12, -.08
    d_delta = np.zeros((2, *model.deltas.shape))
    # The near-cap component is held fixed. Both two-sided stencils stay inside the registered cap.
    d_delta[0, 0, 1], d_delta[0, 1, 1] = .24, -.17
    d_delta[1, 0, 1], d_delta[1, 1, 0] = -.13, .14
    d_weight = np.array([[.09, -.09], [-.15, .15]])
    y = points @ lower.T
    y_sha = array_sha(y)
    candidate = model.evaluate_raw(y, lower, d_lower=d_lower, d_deltas=d_delta, d_weights=d_weight)

    def target(u):
        density, l = raw_path(model.directions, model.deltas, model.weights, model.strength, lower,
                              d_delta, d_weight, d_lower, u)
        require(array_sha(density.directions) == array_sha(model.directions), "Changed ordered axes")
        require(np.max(np.abs(density.deltas)) < cap, "Synthetic stencil left frozen cap")
        return raw_log_reference(density, y, l)

    coarse, fine = (central(target, 2, step) for step in steps)
    verify_torch = torch_tension(model, y, lower, d_delta, d_weight, d_lower)
    require(array_sha(y) == y_sha, "Fixed observations changed")
    return {
        "fixed_y_original_vs_independent_density_max_abs_nat": maxabs(candidate.logpdf - target(np.zeros(2))),
        "fixed_y_analytic_vs_coarse_gradient_max_abs": maxabs(candidate.parameter_logpdf_gradient - coarse),
        "fixed_y_analytic_vs_fine_gradient_max_abs": maxabs(candidate.parameter_logpdf_gradient - fine),
        "fixed_y_coarse_vs_fine_gradient_max_abs": maxabs(coarse - fine),
        "fixed_y_torch_vs_numpy_gradient_max_abs": maxabs(
            verify_torch["torch_raw_parameter_tangents"] - candidate.parameter_logpdf_gradient
        ),
        "fixed_y_torch_vs_independent_fine_gradient_max_abs": maxabs(
            verify_torch["torch_raw_parameter_tangents"] - fine
        ),
        "fixed_y_torch_vs_numpy_density_max_abs_nat": maxabs(verify_torch["torch_raw_log_density"] - candidate.logpdf),
        "vp_torch_np_density_max_abs_nat": verify_torch["vp_torch_np_density_max_abs_nat"],
        "vp_torch_np_score_max_abs": verify_torch["vp_torch_np_score_max_abs"],
        "vp_torch_score_autodiff_max_abs": verify_torch["vp_torch_score_autodiff_max_abs"],
    }, y_sha


def rejection_checks(model, points):
    bad_axes = model.directions.copy()
    bad_axes[0, 1] = bad_axes[0, 0]
    bad_delta = model.deltas.copy()
    bad_delta[0, 0] = 1.
    checks = {
        "intra_group_duplicate_axis": lambda: GroupedNormalization(
            bad_axes, model.deltas, model.weights, model.strength),
        "non_positive_component_variance": lambda: GroupedNormalization(
            model.directions, bad_delta, model.weights, model.strength),
        "misnormalised_group_weights": lambda: GroupedNormalization(
            model.directions, model.deltas, model.weights * .97, model.strength),
        "negative_group_weight": lambda: GroupedNormalization(
            model.directions, model.deltas, [-.1, 1.1], model.strength),
        "non_tangent_weight_change": lambda: model.evaluate(points, d_weights=np.array([[.1, .1]])),
        "invalid_vp_attenuation": lambda: model.evaluate(points, alpha=1.000001),
    }
    rejected = {}
    for name, attempt in checks.items():
        try:
            attempt()
        except ValueError:
            rejected[name] = True
        else:
            rejected[name] = False
    return rejected


def limits_for(metrics, spec):
    result = {}
    for name in metrics:
        if name.endswith("_relative"):
            limit = spec["tensor_relative"]
        elif "mass_abs" in name or "quadrature_refinement" in name:
            limit = spec["normalization_abs"]
        elif "mean_max_abs" in name or "covariance_max_abs" in name:
            limit = spec["mean_covariance_abs"]
        elif "density" in name or "log_ratio" in name:
            limit = spec["zero_correction_abs_nat"]
        else:
            limit = spec["gradient_abs"]
        result[name] = limit
    return result


def run(protocol):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = protocol["d2"]
    rank, n, strength = spec["rank_per_group"], spec["synthetic_dimension"], spec["lambda"]
    cap = np.nextafter(spec["delta_cap"], 0.)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([spec["root"], 140])))
    points = rng.normal(0., .74, size=(6, n))
    points[:3, :2] = [[0., 0.], [2.4, -1.6], [-1.35, .98]]
    delta, weights = make_parameters(spec)
    dense_delta = cap * rng.uniform(.04, .999, size=delta.shape)
    dense_delta[0, 0] = cap
    records = {}
    angles = dict(zip(("cross_group_overlap", "near_singular"), spec["overlap_rotation_radians"], strict=True))
    angles["duplicated_groups"] = 0.
    for name, angle in angles.items():
        axes = make_axes(rank, n, angle)
        fixture = GroupedNormalization(axes, delta, weights, strength)
        dense = GroupedNormalization(axes, dense_delta, weights, strength)
        marks = array_sha(fixture.directions, fixture.deltas, fixture.weights)
        cov, c_min, component_count = density_checks(fixture, dense, points)
        gradient, y_sha = derivative_checks(fixture, points, spec["gradient_steps"], spec["delta_cap"])
        errors = {**cov, **gradient}
        limits = limits_for(errors, spec)
        checks = {
            label: np.isfinite(errors[label]) and 0. <= errors[label] <= target
            for label, target in limits.items()
        }
        within_group = maxabs(axes @ axes.transpose(0, 2, 1) - np.eye(rank))
        state = array_sha(fixture.directions, fixture.deltas, fixture.weights)
        vectors = axes.reshape(2 * rank, n)
        min_gram = float(np.linalg.eigvalsh((vectors @ vectors.T) ** 4)[0])
        records[name] = {
            "rotation_radians": angle,
            "axes_sha256": array_sha(axes),
            "model_input_sha256_before": marks,
            "model_input_sha256_after": state,
            "fixed_observation_sha256": y_sha,
            "state_unchanged": bool(state == marks),
            "within_group_orthogonality_error": within_group,
            "maximum_cross_group_direction_overlap": maxabs(axes[0] @ axes[1].T),
            "active_pair_cross_group_direction_overlap": maxabs(axes[0, :2] @ axes[1, :2].T),
            "smallest_fourth_gram_eigenvalue": min_gram,
            "gaussian_sign_components_in_independent_reduced_oracle": component_count,
            "minimum_dense_conditional_covariance_eigenvalue": c_min,
            "maximum_displacement": float(np.max(dense.deltas)),
            "metrics": errors,
            "limits": limits,
            "passed": bool(all(checks.values()) and state == marks and c_min > 0.
                           and within_group <= spec["orthogonality_abs"]),
        }
    refused = rejection_checks(fixture, points)
    return {
        "scope": protocol["scope"],
        "schema": "tdcii-v194-step065a-d2-density-verification-v1",
        "protocol_sha256": PIN,
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "unchanged_density_implementation_sha256": digest(MODEL.read_bytes()),
        "rank_per_group": rank,
        "groups": spec["groups"],
        "dimension": n,
        "seed_role": "synthetic density audit only, PCG64 SeedSequence with role 140",
        "quadrature": {"active_dimensions": 2, "inactive_dimensions_analytic_standard_gaussian": n - 2,
                       "interval_each_active_dimension": [-12., 12.], "nodes_per_dimension": [192, 256]},
        "gradient_steps": spec["gradient_steps"],
        "cases": records,
        "rejection_checks": refused,
        "passed": all(case["passed"] for case in records.values()) and all(refused.values()),
        "held": protocol["held"],
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(read_protocol(args.protocol))
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    require(result["passed"], "Density verification did not pass")


if __name__ == "__main__":
    main()
