#!/usr/bin/env python3
"""Constrained fixed-axis synthetic oracle for fourth-tensor supervision."""

import argparse
from dataclasses import replace
from decimal import Decimal, localcontext
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path

import numpy as np

from tdcii_v194_d2_fixtures import build_fixtures


PROTOCOL_SHA256 = "9b6545e01f80d06d103e5a4aac39a517b1e2b5885d90d68f41b2784a2e9c1802"


def check(test, reason):
    if not test:
        raise ValueError(reason)


def digest_array(array):
    raw = np.asarray(array, dtype="<f8", order="C")
    return hashlib.sha256(raw.tobytes()).hexdigest()


def dec(value):
    return Decimal.from_float(float(value))


def solve_block(gram, b, weights, cap, axis_weight, regularization):
    """Enumerate interior/edge/vertex optima of a convex quadratic in two variables."""
    G = [[dec(x) for x in row] for row in gram]
    B, W, C = ([dec(x) for x in row] for row in (b, weights, cap))
    strength, ridge = dec(axis_weight), dec(regularization)
    H = [
        [
            G[i][j] + strength * sum(G[k][i] * W[k] * G[k][j] for k in (0, 1)) + ridge * (i == j)
            for j in (0, 1)
        ]
        for i in (0, 1)
    ]
    F = [B[i] + strength * sum(G[k][i] * W[k] * B[k] for k in (0, 1)) for i in (0, 1)]
    options = []
    for statuses in product(("lower", "free", "upper"), repeat=2):
        value = [
            Decimal(0) if status == "lower" else cap_value if status == "upper" else None
            for status, cap_value in zip(statuses, C, strict=True)
        ]
        free = [i for i in (0, 1) if value[i] is None]
        if len(free) == 1:
            i = free[0]
            j = 1 - i
            value[i] = (F[i] - H[i][j] * value[j]) / H[i][i]
        elif len(free) == 2:
            determinant = H[0][0] * H[1][1] - H[0][1] * H[1][0]
            if determinant == 0:
                # An interior-only minimizer cannot be unique on a singular face.
                # A feasible optimum of that affine set intersects an edge.
                continue
            value = [(H[1][1] * F[0] - H[0][1] * F[1]) / determinant,
                     (H[0][0] * F[1] - H[1][0] * F[0]) / determinant]
        if any(v < 0 or v > cap_value for v, cap_value in zip(value, C, strict=True)):
            continue
        score = sum(value[i] * (sum(H[i][j] * value[j] for j in (0, 1)) - 2 * F[i]) for i in (0, 1))
        options.append((score, value))
    check(options, "Box QP produced no feasible evaluations")
    _, mass = min(options, key=lambda item: item[0])
    gradient = [sum(H[i][j] * mass[j] for j in (0, 1)) - F[i] for i in (0, 1)]
    # This check is in the original scaling and uses no relative cap relaxation.
    tol = Decimal("1e-54") * max(Decimal(1), *map(abs, F), *(abs(x) for row in H for x in row))
    feasible = [
        grad >= -tol if m == 0 else grad <= tol if m == cap_value else abs(grad) <= tol
        for grad, m, cap_value in zip(gradient, mass, C, strict=True)
    ]
    check(all(feasible), "Box QP failed its high-precision first-order certificate")
    return np.array([float(x) for x in mass])


def fit_oracle(fixture, rank, weight, ridge):
    # All fixtures decompose into independent coordinate pairs. Check before using
    # this geometry, which is specific to the fixture and not the physical basis.
    pair_indices = np.column_stack((np.arange(rank), np.arange(rank, 2 * rank)))
    pair_id = np.tile(np.arange(rank), 2)
    check(np.count_nonzero(fixture.gram[pair_id[:, None] != pair_id]) == 0,
          "Fixture Gram does not have the registered block structure")
    masses = np.zeros(2 * rank)
    with localcontext() as ctx:
        ctx.prec = 90
        for idx in pair_indices:
            if np.count_nonzero(fixture.b[idx]) == 0:
                continue
            masses[idx] = solve_block(
                fixture.gram[np.ix_(idx, idx)], fixture.b[idx], fixture.axis_weights[idx],
                fixture.capacity[idx], weight, ridge,
            )
    return masses


def direct_tensor_checks(fixture, rank, masses):
    """Independently contract every two-coordinate rank-four sub-tensor."""
    modes = fixture.axes.reshape(2 * rank, 2 * rank)
    contraction = np.zeros(2 * rank)
    physical_contraction = np.zeros(2 * rank)
    norm, target_norm, inner, residual_norm = [], [], [], []
    for i in range(rank):
        positions = [i, i + rank]
        pair_axes = modes[np.ix_(positions, positions)]
        tgt = fixture.target_axes[:, positions]
        outside = np.delete(fixture.target_axes, positions, axis=1)
        mask = np.any(tgt != 0, axis=1)
        check(not any(np.any(row != 0) for row in outside[mask]), "Target is outside the independent oracle's block layout")
        a = np.einsum("n,na,nb,nc,nd->abcd", masses[positions],
                      pair_axes, pair_axes, pair_axes, pair_axes, optimize=False)
        t = np.einsum("n,na,nb,nc,nd->abcd", fixture.target_masses[mask],
                      tgt[mask], tgt[mask], tgt[mask], tgt[mask], optimize=False)
        contraction[positions] = np.einsum("abcd,na,nb,nc,nd->n",
                                           a, pair_axes, pair_axes, pair_axes, pair_axes, optimize=False)
        physical_contraction[positions] = np.einsum("abcd,na,nb,nc,nd->n",
                                                   t, pair_axes, pair_axes, pair_axes, pair_axes, optimize=False)
        norm.append(np.sum(a*a))
        target_norm.append(np.sum(t*t))
        inner.append(np.sum(a*t))
        residual_norm.append(np.sum((a-t)**2))
    return (contraction, physical_contraction, math.fsum(norm), math.fsum(target_norm),
            math.fsum(inner), math.fsum(residual_norm))


def compare_scalar(a, b, tolerance, label):
    check(abs(a - b) <= tolerance * max(abs(a), abs(b), 1e-100), label)


def geometry(fixture, protocol):
    d = protocol["d2"]
    rank = d["rank_per_group"]
    orthogonality = np.max(np.abs(fixture.axes @ fixture.axes.transpose(0, 2, 1) - np.eye(rank)))
    eigen = np.linalg.eigvalsh(fixture.gram)
    same_gram = np.array_equal(fixture.gram, fixture.gram.T)
    check(orthogonality <= d["orthogonality_abs"] and same_gram and eigen[0] >= -d["orthogonality_abs"],
          "Axis Gram no longer represents orthonormal groups and positive fourth tensors")
    check(np.isfinite(fixture.axis_weights).all() and min(fixture.axis_weights) > 0, "Invalid frozen axis weights")
    return {
        "axes_sha256": digest_array(fixture.axes),
        "targets_sha256": digest_array(fixture.target_axes),
        "physical_projections_sha256": digest_array(fixture.b),
        "axis_weights_sha256": digest_array(fixture.axis_weights),
        "maximum_within_group_orthogonality_error": float(orthogonality),
        "minimum_gram_eigenvalue": float(eigen[0]),
        "maximum_gram_eigenvalue": float(eigen[-1]),
        "gram_numeric_rank": int(np.sum(eigen > 1e-12)),
        "gram_condition_2": None if eigen[0] <= 0 else float(eigen[-1] / eigen[0]),
    }


def compact_masses(masses, caps):
    if np.array_equal(masses, caps):
        return {"representation": "all_upper_bounds", "masses_sha256": digest_array(masses)}
    return {
        "representation": "index_value_nonzero_else_zero",
        "masses_sha256": digest_array(masses),
        "nonzero": [[int(i), float(masses[i])] for i in np.flatnonzero(masses)],
    }


def metrics(fixture, masses, rank, d):
    measured, target_b, q, t, cross, residual_norm = direct_tensor_checks(fixture, rank, masses)
    predicted = fixture.gram @ masses
    check(np.allclose(predicted, measured, atol=0, rtol=d["tensor_relative"])
          and np.allclose(fixture.b, target_b, atol=0, rtol=d["tensor_relative"]),
          "Complete rank-four tensor axes differ from Gram and target contraction")
    compare_scalar(q, masses @ predicted, d["tensor_relative"], "Model norm differs from direct fourth tensor")
    compare_scalar(t, fixture.target_norm_squared, d["tensor_relative"], "Target norm differs from direct fourth tensor")
    compare_scalar(cross, fixture.b @ masses, d["tensor_relative"], "Cross term differs from direct fourth tensor")
    residual = predicted - fixture.b
    feat = float(np.dot(fixture.axis_weights, residual**2))
    cap_excess = max(0.0, float((masses - fixture.capacity).max()))
    check(cap_excess == 0 and masses.min() >= 0, "Oracle left the registered positive-density mass bounds")
    return {
        "constrained_masses": compact_masses(masses, fixture.capacity),
        "maximum_mass_over_cap": cap_excess,
        "active_masses": int(np.count_nonzero(masses)),
        "model_negative_double_trace": math.fsum(masses),
        "target_negative_double_trace": math.fsum(fixture.target_masses),
        "unweighted_axis_residual_linf": float(np.max(np.abs(residual))),
        "weighted_axis_square_residual": feat,
        "full_tensor_residual_squared": residual_norm,
        "full_tensor_risk_difference_vs_Gaussian": math.fsum((q, -2*cross)),
        "reference_mass_linf_gap": float(np.max(np.abs(masses - fixture.reference_masses))),
    }


def run(protocol_path):
    text = protocol_path.read_bytes()
    check(hashlib.sha256(text).hexdigest() == PROTOCOL_SHA256, "Frozen D1/D2 protocol changed")
    p = json.loads(text)
    check(p["scope"] == "archived_center_diagnosis_and_synthetic_fixed_axis_verification", "Fixture is synthetic-only")
    for path, expected in p["input_sha256"].items():
        check(hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, f"Frozen input changed: {path}")
    d = p["d2"]
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        check(os.environ.get(var) == str(d["max_threads"]), f"Set frozen single-thread switch {var}")
    fixtures = build_fixtures(p)
    rank = d["rank_per_group"]
    data = {}
    for label, f in fixtures.items():
        f_geometry = geometry(f, p)
        fits = []
        for weight, ridge in product(d["axis_loss_weights"], d["regularization_grid"]):
            m = fit_oracle(f, rank, weight, ridge)
            fit = metrics(f, m, rank, d)
            fit["axis_loss_weight"] = weight
            fit["regularization"] = ridge
            if f.target_representable and ridge == 0:
                check(fit["unweighted_axis_residual_linf"] <= d["fit_residual_abs"],
                      f"Matched moments failed in {label}")
                check(fit["full_tensor_residual_squared"] <= d["fit_residual_abs"]**2,
                      f"Matched fixed-basis tensor failed in {label}")
            fit["objective_from_independent_tensor"] = (
                fit["full_tensor_risk_difference_vs_Gaussian"] + weight*fit["weighted_axis_square_residual"]
                + ridge*float(m @ m)
            )
            fits.append(fit)
        data[label] = {
            "case": f.case,
            "geometry": f_geometry,
            "target_representable": f.target_representable,
            "reference_target_tensor_norm_squared": f.target_norm_squared,
            "weights_min_max": [float(f.axis_weights.min()), float(f.axis_weights.max())],
            "grid_fits": fits,
        }

    def unregularized(case):
        return next(row for row in data[case]["grid_fits"] if row["axis_loss_weight"] == 1. and row["regularization"] == 0.)

    weak = fixtures["zero_or_near_zero_signal"]
    unshrunk = metrics(weak, fixtures["cross_group_overlap"].reference_masses, rank, d)
    weak_fit = unregularized("zero_or_near_zero_signal")
    check(unshrunk["full_tensor_risk_difference_vs_Gaussian"] > 0 >
          weak_fit["full_tensor_risk_difference_vs_Gaussian"], "Weak-signal overcorrection oracle failed")
    zero_fits = data["exact_zero"]["grid_fits"]
    check(all(row["active_masses"] == 0 and row["full_tensor_risk_difference_vs_Gaussian"] == 0 for row in zero_fits),
          "Zero-signal oracle generated a nonzero fitted contribution")
    cross = fixtures["cross_group_overlap"]
    naive = metrics(cross, cross.b, rank, d)
    check(naive["unweighted_axis_residual_linf"] > 1e-3
          and unregularized("cross_group_overlap")["unweighted_axis_residual_linf"] <= d["fit_residual_abs"],
          "Overlapping groups no longer exhibit the registered naive double-count control")

    duplicate = fixtures["duplicated_groups"]
    duplicate_mass = fit_oracle(duplicate, rank, 1., 0.)
    physical_mass = duplicate.reference_masses
    check(np.max(np.abs(duplicate_mass-physical_mass)) > 1e-3
          and np.max(np.abs(duplicate.gram @ (duplicate_mass-physical_mass))) < 1e-12
          and data["duplicated_groups"]["geometry"]["gram_numeric_rank"] == rank,
          "Exact duplicate groups did not exhibit component non-identifiability")
    near = data["near_singular"]["geometry"]
    check(near["gram_condition_2"] is not None and near["gram_condition_2"] > 1e6 and near["gram_numeric_rank"] == 2*rank,
          "Nearly singular Gram control lacks the intended conditioning")

    near_case = fixtures["near_singular"]
    change_size = d["fit_residual_abs"] / 200
    perturbed = near_case.b.copy()
    perturbed[[0, rank]] += np.array([change_size, -change_size])
    perturbed_probe = replace(near_case, b=perturbed)
    sensitivity = []
    for weight, ridge in product(d["axis_loss_weights"], d["regularization_grid"]):
        before = fit_oracle(near_case, rank, weight, ridge)
        after = fit_oracle(perturbed_probe, rank, weight, ridge)
        sensitivity.append({
            "axis_loss_weight": weight,
            "regularization": ridge,
            "mass_shift_linf": float(np.max(np.abs(after-before))),
            "predicted_projection_shift_linf": float(np.max(np.abs(near_case.gram @ (after-before)))),
        })
    check(sensitivity[0]["mass_shift_linf"] > 1e-3
          and sensitivity[2]["mass_shift_linf"] < sensitivity[0]["mass_shift_linf"] / 100,
          "Near-singular regularization control lacks the registered directional perturbation signal")

    ext_fit = unregularized("outside_fixed_span_or_capacity")
    check(ext_fit["active_masses"] == 0 and ext_fit["unweighted_axis_residual_linf"] == 0
          and ext_fit["full_tensor_residual_squared"] > 1e-3,
          "Unobserved fixed-span target did not retain its hidden error")
    capacity = fixtures["capacity_limited"]
    capacity_fit = unregularized("capacity_limited")
    check(capacity_fit["model_negative_double_trace"] == math.fsum(capacity.capacity)
          and capacity_fit["target_negative_double_trace"] > capacity_fit["model_negative_double_trace"]
          and capacity_fit["full_tensor_residual_squared"] > 0.0,
          "Capacity-bounded oracle did not preserve unattainability")
    strict_delta = float(np.nextafter(d["delta_cap"], 0.))
    interior_cap = np.repeat(2*d["lambda"]*capacity.pi*strict_delta**4, rank)
    check(np.all(interior_cap < capacity.capacity), "Closed envelope must bound every admissible strict cap")
    strict_capacity_fit = metrics(capacity, interior_cap, rank, d)
    kernel = Path(__file__).with_name("tdcii_v194_d2_fixtures.py")
    return {
        "scope": "synthetic_fixed_axes_only_no_training",
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_implementation_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
        "ordered_geometry": [d["groups"], d["rank_per_group"], d["synthetic_dimension"]],
        "mixture_weights_frozen_only_for_amplitude_oracle": fixtures["well_conditioned"].pi.tolist(),
        "objective": "full Gram fourth-tensor risk difference + axis_loss_weight * sum((Gm-b)^2/max(b^2,floor)) + regularization*sum(m^2)",
        "axis_scale_squared_floor": d["axis_scale_squared_floor"],
        "oracle": "At fixed pi each fixture is decomposable into 128 independent two-axis boxes; Decimal precision 90 with interval feasible-face enumeration and projected first-order check. All recovered masses are compared against independent direct tensor contractions in each two-coordinate support.",
        "trace_cap_supremum": math.fsum(capacity.capacity),
        "trace_at_maximum_representable_delta_strictly_below_cap": strict_capacity_fit["model_negative_double_trace"],
        "strict_cap_delta": strict_delta,
        "fixtures": data,
        "near_singular_b_perturbation": {
            "scope": "Synthetic target sensitivity only. Alternating perturbation on the first group pair leaves original W fixed.",
            "magnitude": change_size,
            "fits": sensitivity,
        },
        "counterexamples": {
            "unshrunk_weak_signal_risk_vs_Gaussian": unshrunk["full_tensor_risk_difference_vs_Gaussian"],
            "matched_weak_signal_risk_vs_Gaussian": weak_fit["full_tensor_risk_difference_vs_Gaussian"],
            "naive_overlap_m_equals_b_axis_residual_linf": naive["unweighted_axis_residual_linf"],
            "matched_overlap_axis_residual_linf": unregularized("cross_group_overlap")["unweighted_axis_residual_linf"],
            "duplicate_groups_non_identifiable_mass_linf_gap": float(np.max(np.abs(duplicate_mass-physical_mass))),
            "missing_direction_axis_residual_linf": ext_fit["unweighted_axis_residual_linf"],
            "missing_direction_full_tensor_residual_squared": ext_fit["full_tensor_residual_squared"],
            "capacity_target_double_trace": capacity_fit["target_negative_double_trace"],
            "capacity_upper_double_trace": capacity_fit["model_negative_double_trace"],
            "capacity_full_tensor_residual_squared": capacity_fit["full_tensor_residual_squared"],
        },
        "all_frozen_controls_passed": True,
        "held": p["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.protocol)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
