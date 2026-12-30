#!/usr/bin/env python3
"""Certify compatible synthetic label errors and replay the prior weak Gram failure."""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_r2_common import digest, load_protocol, require, rng_for, stream_key, write_json
from tdcii_v194_d2_stability_common import axis_weight_array


OLD_GRAM = Path("scripts/research/route-b/verify-tdcii-v194-d2-stability-gram.py")
OLD_GRAM_SHA256 = "e63f24d1a234312c2287fb7435c5c67df8a6979ddfa15dfa7b956d7fe691236f"
OLD_ORACLE = Path("scripts/research/route-b/verify-tdcii-v194-d2-axis-oracle.py")
OLD_RECEIPT = Path("results/research/route-b/v194-step065a-d2-stability/gram-confirmation.json")
INDICES = tuple(product(range(2), repeat=4))
MODES = ("common", "contrast", "mixed", "second_pair")


def exact(value):
    return Fraction.from_float(float(value))


def atom(axis):
    return tuple(math.prod(axis[i] for i in index) for index in INDICES)


def inner(first, second):
    return sum((x*y for x, y in zip(first, second, strict=True)), Fraction())


def upper_root(square):
    """An outward FP64 upper bound for the square root of an exact rational."""
    require(square >= 0, "Negative squared norm in Gram certificate")
    if not square:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 96
        approximate = float((Decimal(square.numerator) / Decimal(square.denominator)).sqrt())
    while exact(approximate)**2 < square:
        approximate = np.nextafter(approximate, np.inf).item()
    return approximate


def lower_root(square):
    if not square:
        return 0.0
    approximate = upper_root(square)
    while exact(approximate)**2 > square:
        approximate = np.nextafter(approximate, 0.).item()
    return approximate


def block_atoms(angle):
    u, v = (1.0, 0.0), (math.cos(angle), math.sin(angle))
    return atom(tuple(map(exact, u))), atom(tuple(map(exact, v)))


def combo(atoms, masses):
    return tuple(masses[0]*u + masses[1]*v for u, v in zip(*atoms, strict=True))


def project(atoms, block):
    return tuple(inner(a, block) for a in atoms)


def source_witness(atoms, mode, tau, fraction, rng, sign):
    """Make explicit rank-four error blocks from a shared synthetic witness."""
    u, v = atoms
    zero = (Fraction(),) * len(u)
    if mode == "common":
        first, second = combo(atoms, (1, 1)), zero
    elif mode == "contrast":
        if u == v:
            # An off-axis tensor is a valid shared error. Its projection is
            # exactly zero onto this duplicated pair.
            first = atom((Fraction(), Fraction(1)))
        else:
            first = combo(atoms, (1, -1))
        second = zero
    elif mode == "mixed":
        a, b = (int(x) for x in rng.choice(np.arange(2, 10), size=2, replace=False))
        first = combo(atoms, (a, -b))
        second = combo(atoms, (b, -a))
    else:
        direction = tuple(map(exact, (math.cos(.71), math.sin(.71))))
        first, second = zero, atom(direction)
    norm = upper_root(inner(first, first) + inner(second, second))
    require(norm > 0., "Zero rank-four perturbation witness")
    # Rational scale from an outward norm keeps the declared radius valid.
    scale = sign * exact(tau) * exact(fraction) / exact(norm)
    return tuple(tuple(channel*scale for channel in block) for block in (first, second))


def labels_and_roundoff(atoms, clean, witness):
    # Use exact rational fourth contractions of the binary64 axis coordinates
    # and separately bound converting their sums to the solver's float inputs.
    a = []
    b = []
    errors = []
    for reference, perturbation in zip(clean, witness, strict=True):
        old = project(atoms, reference)
        shift = project(atoms, perturbation)
        new = tuple(r+q for r, q in zip(old, shift, strict=True))
        oa, nb = tuple(map(float, old)), tuple(map(float, new))
        a.append(oa)
        b.append(nb)
        errors.append(tuple(exact(y)-exact(x)-q for x, y, q in zip(oa, nb, shift, strict=True)))
    return a, b, errors


def projected_energy(atoms, label_errors):
    """Exact supported-space eᵀG⁺e, or reject a true duplicate's null component."""
    uu, uv, vv = inner(atoms[0], atoms[0]), inner(*atoms), inner(atoms[1], atoms[1])
    determinant = uu*vv-uv*uv
    result = Fraction()
    for a, b in label_errors:
        if determinant == 0:
            require(a == b, "Incompatible label contrast in exact duplicate Gram null space")
            result += a*a/uu
        else:
            require(determinant > 0, "Nonpositive Gram block determinant")
            result += (vv*a*a - 2*uv*a*b + uu*b*b)/determinant
    require(result >= 0, "Invalid label representer energy")
    return result


def guard_reference(atoms, witness, float_errors, fraction, roundoff_fraction, tau):
    source_norm = upper_root(sum((inner(h, h) for h in witness), Fraction()))
    source_budget = fraction * tau
    u = upper_root(projected_energy(atoms, float_errors))
    require(source_norm <= np.nextafter(source_budget, np.inf), "Shared label error exceeds synthesized source envelope")
    require(u <= roundoff_fraction*tau, "Label storage roundoff exceeds its separate audit budget")
    return source_norm, u


def make_frame(rank, angle):
    eye = np.eye(rank)
    axes = np.stack((np.concatenate((eye, np.zeros_like(eye)), axis=1),
                     np.concatenate((math.cos(angle)*eye, math.sin(angle)*eye), axis=1)))
    flat = axes.reshape(2*rank, 2*rank)
    gram = (flat @ flat.T)**4
    return axes, gram


def geometry_cases(rules):
    cases = []
    for label, angle in zip(("orthogonal", "overlap", "near_singular", "duplicate"), rules["angles"], strict=True):
        for scale in ("weak", "strong"):
            cases.append((f"{scale}_{label}", angle, scale, "interior"))
    cases.append(("weak_overlap_lower_face", rules["moderate_angle"], "weak", "lower"))
    cases.append(("strong_overlap_upper_face", rules["moderate_angle"], "strong", "upper"))
    return cases


def case_specs(source, face, clean_mass, cap):
    if source == "weak":
        clean_mass *= 1e-5
    if face == "lower":
        clean_mass[0, 0] = 0.0
    elif face == "upper":
        clean_mass[0, 0] = cap[0]
    require(np.all(clean_mass <= cap[:2]) and np.all(clean_mass >= 0.0),
            "Clean synthetic mass is outside fixed-pi box")
    return clean_mass


def to_solver_labels(rows, rank):
    result = np.zeros(2*rank)
    for pair, labels in enumerate(rows):
        result[[pair, pair+rank]] = labels
    return result


def analytic_historical_failure(rules):
    old = json.loads(OLD_RECEIPT.read_bytes())
    failure = old["candidates"][0]["cases"]["zero_or_near_zero_signal"]
    original = rules["historical_antisymmetric_per_axis"]
    angle = rules["moderate_angle"]
    c = math.cos(angle)**4
    analytic = math.sqrt(2.) * original/math.sqrt(1.0-c)
    maximum = max(q["full_tensor_shift_frobenius"] for q in failure["perturbations"])
    require(failure["observables_stability_limit"] == rules["abs_limit"],
            "Original weak Gram threshold changed")
    require(not failure["checks_passed"] and abs(maximum - analytic) <= 1e-20
            and all(not p["checks_passed"] for p in failure["perturbations"]),
            "Original weak overlap failure does not replay")
    admitted = analytic <= rules["reference_budget_fraction"] * rules["abs_limit"]
    require(not admitted, "Historical label box admitted under the new reference model")
    return {
        "old_receipt_sha256": digest(OLD_RECEIPT),
        "rotation_rad": angle,
        "axis_label_perturbation_abs": original,
        "old_observable_limit": failure["observables_stability_limit"],
        "old_original_gate_passed": False,
        "old_reported_tensor_shift": maximum,
        "analytic_tensor_shift": analytic,
        "admissible_under_certified_synthetic_label_model": admitted,
    }


def refusals(rules):
    tau = rules["abs_limit"]
    duplicate = block_atoms(rules["angles"][-1])
    orthogonal = block_atoms(rules["angles"][0])
    zero = (Fraction(),) * len(duplicate[0])
    discrepancy = exact(rules["historical_antisymmetric_per_axis"])
    def out_of_envelope():
        h = tuple(exact(2*tau)*value for value in orthogonal[0])
        return guard_reference(orthogonal, (h, zero), ((Fraction(), Fraction()),)*2,
                               rules["reference_budget_fraction"], rules["subspace_roundoff_fraction"], tau)
    def incompatible_nullspace():
        return projected_energy(duplicate, ((discrepancy, -discrepancy),))
    def inaccurate_storage():
        return guard_reference(orthogonal, (zero, zero), ((exact(tau), Fraction()),),
                               rules["reference_budget_fraction"], rules["subspace_roundoff_fraction"], tau)
    result = {}
    for name, check in (("shared_error_outside_envelope", out_of_envelope),
                        ("exact_duplicate_missing_common_witness", incompatible_nullspace),
                        ("label_roundoff_exceeds_registered_envelope", inaccurate_storage)):
        try:
            check()
        except ValueError as exc:
            result[name] = {"rejected": True, "reason": str(exc)}
        else:
            raise ValueError(f"Unexpectedly admitted incompatible Gram labels for {name}")
    return result


def bounded_fit(geometry, cap, rows, eta, w_reference, helpers, old_solver, d2):
    rank = d2["rank_per_group"]
    G, axes, probes = geometry
    b = to_solver_labels(rows, rank)
    scale = max(float(b @ b), 1e-12)
    w = w_reference if w_reference is not None else axis_weight_array(b)
    fit, kkt = helpers["fit"](G, b, w, cap, eta, 0.0, scale, old_solver,
                              d2["tensor_relative"])
    model = helpers["tensor"](axes, fit)
    projected = helpers["projections"](probes, model)
    direct_b = helpers["projections"](axes, model)
    gram_b = G @ fit
    gram_norm = float(fit @ gram_b)
    direct_norm = float(model.ravel() @ model.ravel())
    tensor_error = abs(gram_norm-direct_norm) / max(abs(direct_norm), 1e-300)
    b_error = float(np.max(np.abs(direct_b-gram_b))) / max(float(np.max(np.abs(direct_b))), 1e-300)
    require(max(tensor_error, b_error) <= d2["tensor_relative"],
            "FP64 model fourth-tensor closure differs from explicit contractions")
    return model, projected, fit, kkt, float(max(tensor_error, b_error))


def compare_branch(eta, perturbed, baseline, geometry, cap, source_norm, float_error,
                   rules, helpers, old_solver, d2, mode, target, tau):
    rank = d2["rank_per_group"]
    baseline_w = axis_weight_array(to_solver_labels(baseline, rank))
    changed_w = axis_weight_array(to_solver_labels(perturbed, rank))
    if mode == "fixed_W":
        changed_w = baseline_w
    else:
        require(mode == "recomputed_W", f"Unexpected weighting branch {mode}")
    base = bounded_fit(geometry, cap, baseline, eta, baseline_w, helpers, old_solver, d2)
    # For a perturbed fit the comparison baseline in the same metric must use
    # S_changed W_changed, because the scalar tensor normalizer also changes.
    b0 = to_solver_labels(baseline, rank)
    b1 = to_solver_labels(perturbed, rank)
    S0 = max(float(b0 @ b0), 1e-12)
    S1 = max(float(b1 @ b1), 1e-12)
    same_metric = bounded_fit(geometry, cap, baseline, eta, changed_w*(S1/S0),
                              helpers, old_solver, d2)
    changed = bounded_fit(geometry, cap, perturbed, eta, changed_w, helpers, old_solver, d2)
    norm = lambda arr: float(np.linalg.norm(arr))
    metric_difference = norm(same_metric[0]-base[0])
    clean_error = norm(base[0]-target)
    direct_shift = norm(changed[0]-base[0])
    projection_shift = float(np.max(np.abs(changed[1]-base[1])))
    actual_fixed_metric_shift = norm(changed[0]-same_metric[0])
    # For both objectives at the exact SAME metric A, projection of the
    # effective tensor target onto the fixed-pi box image is nonexpansive in A.
    # Record the metric-change term separately; never treat it as zero by assumption.
    gram_upper = float(np.max(np.sum(np.abs(geometry[0]), axis=1)))
    # Use the actually installed S1 W, including the fixed-old-W branch.
    weight_factor = S1*float(np.max(changed_w))/(2*rank)
    cap_multiplier = math.sqrt(1.+eta*gram_upper*weight_factor)
    certified_bound = cap_multiplier * (source_norm + float_error)
    solver_slack = rules["subspace_roundoff_fraction"]*tau
    checks = {
        "clean_reference_matches_tensor": clean_error <= min(tau, solver_slack),
        "within_same_metric_projection_bound": actual_fixed_metric_shift <= certified_bound + solver_slack,
        "certificate_plus_metric_change_within_original_budget": certified_bound + metric_difference + solver_slack <= tau,
        "observed_full_tensor_within_original_budget": direct_shift <= tau,
        "observed_independent_probe_within_original_budget": projection_shift <= tau,
    }
    return {
        "weight_policy": mode,
        "baseline_clean_tensor_error": clean_error,
        "full_tensor_shift": direct_shift,
        "independent_probe_shift_linf": projection_shift,
        "within_same_metric_shift": actual_fixed_metric_shift,
        "metric_change_tensor_shift": metric_difference,
        "mass_shift_linf_diagnostic_only": float(np.max(np.abs(changed[2]-base[2]))),
        "max_relative_kkt_residual": max(base[3], changed[3], same_metric[3]),
        "max_model_tensor_contraction_relative_error": max(base[4], changed[4], same_metric[4]),
        "active_box_mask_transition_count": int(np.count_nonzero(
            ((base[2] == 0.) | (base[2] == cap)) != ((changed[2] == 0.) | (changed[2] == cap)))),
        "cap_multiplier_for_installed_metric": cap_multiplier,
        "same_metric_bound": certified_bound,
        "observable_limit": tau,
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_case(rules, d2, name, angle, strength, face, rng, helpers, solver):
    rank = d2["rank_per_group"]
    cap_pair = np.array([.45, .55]) * 2*d2["lambda"] * np.nextafter(d2["delta_cap"], 0.)**4
    cap = np.repeat(cap_pair, rank)
    masses = case_specs(strength, face, rng.uniform(.015, .08, (2, 2)), cap_pair)
    atoms = block_atoms(angle)
    clean = tuple(combo(atoms, tuple(map(exact, mass))) for mass in masses)
    target_energy = sum((inner(block, block) for block in clean), Fraction())
    target_norm = upper_root(target_energy)
    # Floor the positive relative threshold to avoid a larger tolerance from
    # floating-point rounding of either the target norm or the product.
    relative_budget = np.nextafter(rules["relative_limit"]*lower_root(target_energy), 0.).item()
    tau = max(rules["abs_limit"], relative_budget)
    target = np.zeros((rank, 2, 2, 2, 2))
    target[:len(clean)] = np.array([[float(x) for x in block] for block in clean]).reshape(-1, 2, 2, 2, 2)
    axes, gram = make_frame(rank, angle)
    orthogonality = float(np.max(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(rank))))
    require(orthogonality <= d2["orthogonality_abs"], "Changed group orthogonality")
    modes_geometry = helpers["direct_pair_blocks"](axes.reshape(2*rank, -1), rank)
    probes = helpers["probe_directions"](rng, 2*rank).reshape(-1, 2, rank).transpose(0, 2, 1)
    geometry = gram, modes_geometry, probes
    tests = []
    for mode, sign in product(MODES, (-1, 1)):
        witness = source_witness(atoms, mode, tau, rules["reference_budget_fraction"], rng, sign)
        b, changed, roundoff = labels_and_roundoff(atoms, clean, witness)
        source_norm, float_error = guard_reference(atoms, witness, roundoff,
                                                   rules["reference_budget_fraction"],
                                                   rules["subspace_roundoff_fraction"], tau)
        reference_e = []
        for old, new in zip(b, changed, strict=True):
            reference_e.append(tuple(exact(q)-exact(p) for p, q in zip(old, new, strict=True)))
        actual_label_norm = upper_root(projected_energy(atoms, reference_e))
        require(actual_label_norm <= source_norm + float_error + 1e-12*tau,
                "Exact projected-label norm not enclosed by common witness")
        branches = []
        for eta, weights in product(rules["eta_grid"], rules["normal_equation_modes"]):
            branches.append({"eta": eta,
                **compare_branch(eta, changed, b, geometry, cap, source_norm, float_error,
                                 rules, helpers, solver, d2, weights, target, tau)})
        tests.append({
            "witness": mode,
            "witness_sign": sign,
            "source_tensor_witness_norm": source_norm,
            "joint_binary64_label_storage_error": float_error,
            "independent_exact_supported_label_representer_norm": actual_label_norm,
            "source_fraction": source_norm/tau,
            "branches": branches,
            "passed": all(b["passed"] for b in branches),
        })
    # Demonstrate exact duplicates admit multiple coefficients with one tensor.
    duplicated_null_tensor_shift = None
    if angle == 0.0:
        alternate = []
        for row in masses:
            a, b = map(exact, row)
            transferred = min(b, exact(cap_pair[0])-a) / 4
            require(transferred > 0, "Duplicate reference cannot show nonidentifiability")
            new_pair = a+transferred, b-transferred
            require(0 <= new_pair[0] <= exact(cap_pair[0]) and 0 <= new_pair[1] <= exact(cap_pair[1]),
                    "Duplicate representation left the fixed-pi box")
            alternate.append(combo(atoms, new_pair))
        duplicate = tuple(alternate)
        duplicated_null_tensor_shift = upper_root(sum((inner(tuple(a-b for a,b in zip(x,y,strict=True)),
                                                                  tuple(a-b for a,b in zip(x,y,strict=True)))
                                                     for x,y in zip(duplicate,clean,strict=True)), Fraction()))
        require(duplicated_null_tensor_shift == 0.0, "Exact duplicate changed full tensor")
    eig = np.linalg.eigvalsh(gram)
    return {"label": name, "rotation_rad": angle, "reference_strength": strength,
            "fixed_pi_mass_box_face": face, "reference_tensor_norm": target_norm,
            "observable_budget": tau, "within_group_orthogonality_abs": orthogonality,
            "gram_numeric_rank": int(np.sum(eig > 1e-12)),
            "gram_condition": None if eig[0] <= 0 else float(eig[-1]/eig[0]),
            "duplicated_null_tensor_shift": duplicated_null_tensor_shift,
            "witnesses": tests, "passed": all(t["passed"] for t in tests)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    rules = protocol["gram"]
    d2 = protocol["d2"]
    require(d2["rank_per_group"] == 128 and d2["groups"] == 2, "Gram fixture shape differs from original D2")
    require(rules["ridge"] == 0., "Nonzero ridge changes the certified projection")
    require(rules["angles"][1:3] == [rules["moderate_angle"], rules["near_angle"]],
            "Gram angle roster differs from the stress controls")
    rng = rng_for(protocol, "gram")
    require(digest(OLD_GRAM) == OLD_GRAM_SHA256, "Independent constrained-fit helper differs")
    helpers = runpy.run_path(str(OLD_GRAM))
    solver = runpy.run_path(str(OLD_ORACLE))["solve_block"]
    old = analytic_historical_failure(rules)
    rejects = refusals(rules)
    cases = [run_case(rules, d2, *case, rng, helpers, solver) for case in geometry_cases(rules)]
    result = {
        "scope": "synthetic_joint_label_envelope_fixed_pi_no_physical_certificate",
        "protocol_sha256": digest(args.protocol),
        "implementation_sha256": digest(Path(__file__)),
        "synthetic_stream": stream_key(protocol, "gram"),
        "old_historical_gate_passed": False,
        "historical_regression": old,
        "negative_controls": rejects,
        "cases": cases,
        "counts": {"cases": len(cases),
                   "perturbations": sum(len(c["witnesses"]) for c in cases),
                   "branches": sum(len(w["branches"]) for c in cases for w in c["witnesses"])},
        "passed": all(c["passed"] for c in cases),
        "held": protocol["held"],
    }
    write_json(args.out, result)


if __name__ == "__main__":
    main()
