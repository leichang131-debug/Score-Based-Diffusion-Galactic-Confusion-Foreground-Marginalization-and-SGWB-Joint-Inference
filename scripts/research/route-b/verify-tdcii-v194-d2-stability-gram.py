#!/usr/bin/env python3
"""Independent normalized fixed-pi oracle and singular-Gram stress check."""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_fixtures import build_fixtures
from tdcii_v194_d2_stability_common import (
    axis_weight_array,
    load_protocol,
    phase_rng,
    selection_for_phase,
)


OLD_ORACLE = Path("scripts/research/route-b/verify-tdcii-v194-d2-axis-oracle.py")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(array):
    return sha256(np.asarray(array, dtype="<f8", order="C").tobytes()).hexdigest()


def center_scale(b, followup):
    return max(float(b @ b), followup["tensor_floor_squared"])


def direct_pair_blocks(axes, rank):
    """Encode every rank-four block after checking the fixture's sparse support."""
    grouped = axes.reshape(len(axes), 2, rank).transpose(0, 2, 1)
    require(np.all(np.count_nonzero(np.any(grouped != 0, axis=-1), axis=-1) == 1),
            "Fixture directions do not occupy single two-coordinate blocks")
    return grouped


def tensor(directions, masses):
    return np.einsum("jri,jra,jrb,jrc,j->riabc", directions, directions, directions,
                     directions, masses, optimize=False)


def projections(directions, result):
    return np.einsum("jri,jra,jrb,jrc,riabc->j", directions, directions, directions,
                     directions, result, optimize=False)


def probe_directions(rng, width):
    """Generate external orientations with background and pair-local support."""
    probes = rng.standard_normal((24, width))
    rank = width // 2
    for i in range(12):
        pair = i % 4
        probes[i, :] = 0
        probes[i, [pair, pair + rank]] = rng.standard_normal(2)
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    return probes


def fit(gram, b, w, caps, eta, ridge, scale, old_solver, verify_tolerance):
    """Solve in the registered coordinates by factor-matched Decimal enumeration."""
    rank = b.size // 2
    masses = np.zeros_like(b)
    # Multiplication by the center scale preserves the constrained optimum.
    with localcontext() as decimal:
        decimal.prec = 90
        eta_oracle = Decimal.from_float(float(eta)) * Decimal.from_float(scale) / b.size
        ridge_oracle = Decimal.from_float(float(ridge)) * Decimal.from_float(scale) / b.size
        for i in range(rank):
            pair = [i, i + rank]
            bp = b[pair]
            if np.all(bp == 0):
                continue
            masses[pair] = old_solver(gram[np.ix_(pair, pair)], bp, w[pair], caps[pair],
                                      eta_oracle, ridge_oracle)
    projection = gram @ masses
    lhs = projection / scale + eta * (gram.T @ (w * projection)) / b.size + ridge * masses / b.size
    rhs = b / scale + eta * (gram.T @ (w * b)) / b.size
    derivative = lhs - rhs
    violation = np.where(masses == 0, np.minimum(derivative, 0),
                         np.where(masses == caps, np.maximum(derivative, 0), derivative))
    violation_norm = float(np.max(np.abs(violation) / np.maximum(1.0, np.maximum(abs(lhs), abs(rhs)))))
    require(np.all(masses >= 0) and np.all(masses <= caps), "Oracle exceeded positivity envelope")
    require(violation_norm <= verify_tolerance, "Stationarity under the normalized FP64 objective failed")
    return masses, violation_norm


def observe(gram, directions, masses, b, w, scale, eta, ridge, external, tol, target=None):
    model = tensor(directions, masses)
    inferred_b = gram @ masses
    explicit_b = projections(directions, model)
    a2 = float(model.ravel() @ model.ravel())
    q = float(masses @ inferred_b)
    require(abs(a2-q) <= tol*max(a2, q, 1e-100), "Independent rank-four norm disagrees with Gram")
    require(np.allclose(explicit_b, inferred_b, rtol=tol, atol=0),
            "Independent explicit four-tensor projection disagrees with Gram")
    loss0 = float((q - 2 * b @ masses) / scale)
    risk = None
    if target is not None:
        inner = float(target.ravel() @ model.ravel())
        direct_loss = (a2 - 2 * inner) / scale
        require(abs(direct_loss-loss0) <= tol*max(abs(direct_loss), abs(loss0), a2/scale, 1),
                "Independent explicit four-tensor objective disagrees with normal equations")
        risk = float(np.linalg.norm(model - target))
    return {
        "tensor": model,
        "probe_values": projections(external, model),
        "full_tensor_residual_frobenius": risk,
        "risk_difference_vs_Gaussian": float(q - 2*b @ masses),
        "normalized_objective": loss0 + eta * float(np.mean(w * (inferred_b - b)**2))
                                 + ridge * float(np.mean(masses**2)),
        "axis_residual_linf": float(np.max(abs(inferred_b - b))),
        "double_trace": math.fsum(masses),
    }


def run_case(fixture, keys, protocol, eta, ridge, probe_set, old_solver):
    followup = protocol["followup"]
    gates = followup["acceptance"]
    tol = protocol["d2"]["tensor_relative"]
    gram, b = fixture.gram, fixture.b
    rank = b.size // 2
    shapes = fixture.axes.reshape(2 * rank, -1)
    geom = direct_pair_blocks(shapes, rank)
    external = probe_set.reshape(len(probe_set), 2, rank).transpose(0, 2, 1)
    target = tensor(direct_pair_blocks(fixture.target_axes, rank), fixture.target_masses)
    target_probe = projections(external, target)
    target_norm = np.linalg.norm(target)
    require(np.allclose(b, projections(geom, target), rtol=tol, atol=0),
            "Projected labels and independent tensor target differ")
    clean_scale = center_scale(b, followup)
    w = axis_weight_array(b)
    caps = np.repeat(2 * protocol["d2"]["lambda"] * fixture.pi *
                     np.nextafter(protocol["d2"]["delta_cap"], 0.)**4, rank)
    oracle_m, kkt = fit(gram, b, w, caps, eta, ridge, clean_scale, old_solver, tol)
    model = observe(gram, geom, oracle_m, b, w, clean_scale, eta, ridge, external, tol, target)
    ref_m, _ = fit(gram, b, w, caps, eta, 0., clean_scale, old_solver, tol)
    clean_ref = observe(gram, geom, ref_m, b, w, clean_scale, eta, 0., external, tol, target)
    obs_limit = max(gates["gram_observable_absolute"], gates["gram_observable_relative"] * target_norm)
    bias = {
        "frobenius_error_increase": model["full_tensor_residual_frobenius"] -
                                    clean_ref["full_tensor_residual_frobenius"],
        "probe_error_increase": float(np.max(abs(model["probe_values"] - target_probe)) -
                                     np.max(abs(clean_ref["probe_values"] - target_probe))),
        "tolerance": obs_limit,
    }
    bias_pass = max(bias["frobenius_error_increase"], bias["probe_error_increase"]) <= obs_limit

    # The joint sign and group-label change preserves the analytic fourth tensor.
    rank_swap = np.r_[rank:2*rank, 0:rank]
    permuted_axes = geom[rank_swap].copy()
    permuted_axes[np.arange(len(b)) % 2 == 0] *= -1
    altered_m, permutation_kkt = fit(gram[np.ix_(rank_swap, rank_swap)], b[rank_swap], w[rank_swap],
                                      caps[rank_swap], eta, ridge, clean_scale, old_solver, tol)
    altered_t = tensor(permuted_axes, altered_m)
    equivariance = float(np.linalg.norm(altered_t - model["tensor"]))
    require(equivariance <= tol*max(target_norm, np.linalg.norm(model["tensor"]), 1e-100),
            "Group permutation and sign changes altered observable fourth tensor")

    # Keep the perturbed labels in the original chart. For exact duplicates,
    # the antisymmetric direction is infeasible and tests the unidentifiable contrast.
    tests = []
    if np.any(b != 0):
        move = gates["gram_probe_perturbation_abs"]
        idx = np.array([keys, keys+rank])
        require(np.all(b[idx] > move), "Perturbation escaped eligible active label pair")
        radius = np.zeros(b.shape)
        radius[idx] = move
        fixed_w = axis_weight_array(b, radius)
        for sign, weight_policy in product((-1, 1), ("fixed_W", "recomputed_W")):
            bp = b.copy()
            bp[idx] += sign * np.array([move, -move])
            wp = fixed_w if weight_policy == "fixed_W" else axis_weight_array(bp, radius)
            scale = center_scale(bp, followup)
            mp, perturbation_kkt = fit(gram, bp, wp, caps, eta, ridge, scale, old_solver, tol)
            changed = observe(gram, geom, mp, bp, wp, scale, eta, ridge, external, tol)
            shift = {
                "full_tensor_shift_frobenius": float(np.linalg.norm(changed["tensor"] - model["tensor"])),
                "independent_probe_shift_linf": float(np.max(abs(changed["probe_values"] - model["probe_values"]))),
                "axis_projection_shift_linf": float(np.max(abs(gram @ (mp - oracle_m)))),
            }
            tests.append({
                "sign": sign, "weight_policy": weight_policy, "fixed_weight_recomputes_tensor_scale": True,
                "absolute_label_radius": move,
                "relative_weight_max_change": float(np.max(abs(wp/fixed_w - 1))),
                "coefficient_shift_linf": float(np.max(abs(mp - oracle_m))), **shift,
                "max_relative_kkt_violation": perturbation_kkt,
                "checks_passed": bool(max(shift.values()) <= obs_limit),
            })

    exact_fit_pass = True
    if fixture.target_representable and ridge == 0.:
        exact_fit_pass = max(model["full_tensor_residual_frobenius"], model["axis_residual_linf"]) <= (
            protocol["d2"]["fit_residual_abs"])
    weak_sign_pass = True
    if fixture.label == "zero_or_near_zero_signal":
        weak_sign_pass = model["risk_difference_vs_Gaussian"] < 0
    duplicate_coordinates_unidentified = None
    if fixture.label == "duplicated_groups":
        contrast = np.zeros_like(b)
        contrast[keys] = .01
        contrast[keys + rank] = -.01
        joined = fixture.reference_masses
        require(np.all(joined + contrast >= 0) and np.all(joined + contrast <= caps),
                "Duplicate illustration left the box envelope")
        same_tensor = np.linalg.norm(tensor(geom, joined + contrast) - target)
        require(same_tensor <= tol*max(target_norm, 1e-100), "Duplicate contrast was observable")
        duplicate_coordinates_unidentified = {
            "explicit_feasible_mass_gap_linf": .01, "explicit_tensor_gap_frobenius": float(same_tensor),
        }
    negatives_pass = True
    if fixture.label == "outside_fixed_span_or_capacity":
        negatives_pass = (model["axis_residual_linf"] == 0 and
                          model["full_tensor_residual_frobenius"] >= .069)
    if fixture.label == "capacity_limited":
        negatives_pass = (model["double_trace"] <= math.fsum(caps) < math.fsum(fixture.target_masses)
                          and model["full_tensor_residual_frobenius"] > 0)
    gram_spectrum = np.linalg.eigvalsh(gram)
    norm_g = float(np.max(gram_spectrum))
    minimum = float(np.min(gram_spectrum))
    require(-tol <= minimum <= norm_g <= 2+tol, "Fixed-frame Gram violates its spectral envelope")
    hessian = gram/clean_scale + eta*(gram.T @ (w[:, None]*gram))/b.size + ridge*np.eye(b.size)/b.size
    eig_h = np.linalg.eigvalsh(hessian)
    g_value = None if minimum <= 0 else norm_g / minimum
    h_value = None if eig_h[0] <= 0 else float(eig_h[-1] / eig_h[0])
    check_gram = True
    if fixture.label == "near_singular":
        check_gram = g_value is not None and g_value > 1e6
    if fixture.label == "duplicated_groups":
        check_gram = int(np.sum(gram_spectrum > 1e-12)) == rank
    gates_checked = {
        "ridge_clean_tensor_and_independent_probe_noninferiority": bool(bias_pass),
        "representable_unregularized_known_answer": bool(exact_fit_pass),
        "weak_signal_risk_sign": bool(weak_sign_pass),
        "negative_control_detected_if_applicable": bool(negatives_pass),
        "gram_conditioning_control": bool(check_gram),
        "observable_perturbation_stability": all(t["checks_passed"] for t in tests),
    }
    return {
        "label_sha256": digest(b),
        "axes_sha256": digest(shapes),
        "independent_probe_sha256": digest(probe_set),
        "normalized_scale": clean_scale,
        "weights_range": [float(np.min(w)), float(np.max(w))],
        "rho_zero_reference_frobenius_error": clean_ref["full_tensor_residual_frobenius"],
        "full_tensor_residual_frobenius": model["full_tensor_residual_frobenius"],
        "full_tensor_risk_difference_vs_Gaussian": model["risk_difference_vs_Gaussian"],
        "normalized_objective": model["normalized_objective"],
        "fit_projection_residual_linf": model["axis_residual_linf"],
        "fit_double_trace": model["double_trace"],
        "capacity_supremum": math.fsum(fixture.capacity),
        "double_trace_target": math.fsum(fixture.target_masses),
        "gram_rank": int(np.sum(gram_spectrum > 1e-12)),
        "gram_spectrum_min_max": [minimum, norm_g],
        "gram_condition": g_value,
        "hessian_half_spectrum_min_max": [float(eig_h[0]), float(eig_h[-1])],
        "hessian_half_condition": h_value,
        "permutation_and_sign_observable_gap": equivariance,
        "max_relative_kkt_violation": max(kkt, permutation_kkt),
        "observables_stability_limit": obs_limit,
        "bias_from_rho": bias,
        "duplicate_coordinates_unidentified": duplicate_coordinates_unidentified,
        "perturbation_axis_indices": [keys, keys+rank] if tests else [],
        "perturbations": tests,
        "gate_results": gates_checked,
        "checks_passed": all(gates_checked.values()),
    }


def candidate_pairs(followup, phase, lock):
    if phase == "development":
        return list(product(followup["eta_grid"], followup["ridge_grid"]))
    selected = lock.get("candidate") or {"eta": 0, "ridge": 0}
    return list(dict.fromkeys([(0, 0), (selected["eta"], selected["ridge"])]))


def run(protocol, phase, lock):
    followup = protocol["followup"]
    rng = phase_rng(protocol, phase, followup["roles"]["gram"])
    fixture_def = {**protocol["d2"], "root": int(rng.integers(0, 2**63))}
    if phase == "confirmation":
        fixture_def["overlap_rotation_radians"] = followup["confirmation_rotations"][:2]
    fixtures = build_fixtures(fixture_def)
    pair = int(rng.integers(0, 4))
    all_probes = probe_directions(rng, fixture_def["synthetic_dimension"])
    solver = runpy.run_path(str(OLD_ORACLE))["solve_block"]
    output = []
    for eta, ridge in candidate_pairs(followup, phase, lock):
        cases = {key: run_case(fixture, pair, protocol, eta, ridge, all_probes, solver)
                 for key, fixture in fixtures.items()}
        output.append({
            "eta": eta, "ridge": ridge, "cases": cases,
            "checks_passed": all(case["checks_passed"] for case in cases.values()),
        })
    acceptable = {}
    for row in output:
        if row["checks_passed"]:
            key = str(row["eta"])
            acceptable[key] = min(row["ridge"], acceptable.get(key, math.inf))
    return {
        "scope": "synthetic_fixed_pi_normalized_oracle_and_observable_gram_perturbations",
        "phase": phase,
        "stream_key": [followup["synthetic_root"], followup["phase_keys"][phase], followup["roles"]["gram"]],
        "geometry_seed": fixture_def["root"],
        "angles": fixture_def["overlap_rotation_radians"],
        "rho_by_eta": acceptable,
        "candidates": output,
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--phase", choices=["development", "confirmation"], required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    require((args.phase == "confirmation") == (args.selection is not None), "Selection lock required for confirmation only")
    lock = selection_for_phase(args.selection, protocol) if args.selection is not None else None
    result = run(protocol, args.phase, lock)
    result["protocol_sha256"] = sha256(args.protocol.read_bytes()).hexdigest()
    result["selection_sha256"] = None if args.selection is None else sha256(args.selection.read_bytes()).hexdigest()
    result["implementation_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"phase": args.phase, "rho_by_eta": result["rho_by_eta"]}))


if __name__ == "__main__":
    main()
