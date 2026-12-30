#!/usr/bin/env python3
"""Audit D2 symmetric and one-sided Gram supervision on shared label witnesses."""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_r3_common import (
    digest, effective_weights, load_protocol, raw_weights, require, rng_for, stream_key, write_json,
)


ROUND2_GRAM = Path("scripts/research/route-b/verify-tdcii-v194-d2-r2-gram.py")
BLOCK_HELPERS = Path("scripts/research/route-b/verify-tdcii-v194-d2-stability-gram.py")
SYMMETRIC = "stratified_symmetric"
ONE_SIDED = "stratified_one_sided"


def decimal_float(value):
    return Decimal.from_float(float(value))


def pair_optimum(g, y, q, limits, hinge):
    """Enumerate hinge patterns and box KKT faces in 90-digit arithmetic.

    The gradients agree at a hinge's zero. A minimizer on that boundary
    therefore satisfies ordinary box KKT in at least one enumerated smooth
    piece. At an exact duplicate, only the observable tensor is unique.
    """
    with localcontext() as context:
        context.prec = 90
        G = tuple(tuple(map(decimal_float, row)) for row in g)
        b = tuple(map(decimal_float, y))
        penalty = tuple(map(decimal_float, q))
        cap = tuple(map(decimal_float, limits))
        eps = Decimal("1e-65") * max(Decimal(1), *map(abs, b), *cap)
        zero = Decimal(0)
        for signs in product(*[(False, True) if v else (True,) for v in hinge]):
            weights = tuple(w if positive else zero for w, positive in zip(penalty, signs, strict=True))
            H = tuple(tuple(G[i][j] + sum(G[k][i]*weights[k]*G[k][j] for k in range(2))
                            for j in range(2)) for i in range(2))
            F = tuple(b[i] + sum(G[k][i]*weights[k]*b[k] for k in range(2)) for i in range(2))
            for faces in product((0, 2, 1), repeat=2):
                values = [zero if side == 0 else cap[i] if side == 2 else None for i, side in enumerate(faces)]
                free = [i for i, x in enumerate(values) if x is None]
                if len(free) == 1:
                    i = free[0]
                    other = 1-i
                    values[i] = (F[i] - H[i][other]*values[other]) / H[i][i]
                elif len(free) == 2:
                    det = H[0][0]*H[1][1] - H[0][1]*H[1][0]
                    if det <= eps:
                        continue
                    values = [(F[0]*H[1][1]-F[1]*H[0][1])/det,
                              (F[1]*H[0][0]-F[0]*H[1][0])/det]
                if any(x < -eps or x > limit+eps for x, limit in zip(values, cap, strict=True)):
                    continue
                values = [max(zero, min(x, limit)) for x, limit in zip(values, cap, strict=True)]
                residual = tuple(sum(row[j]*values[j] for j in range(2))-b[i] for i, row in enumerate(G))
                if any((r < -eps if positive else r > eps)
                       for is_hinge, positive, r in zip(hinge, signs, residual, strict=True) if is_hinge):
                    continue
                weighted = tuple(q_a*(max(r, zero) if is_hinge else r)
                                 for q_a, r, is_hinge in zip(penalty, residual, hinge, strict=True))
                grad = tuple(r + sum(G[j][i]*weighted[j] for j in range(2)) for i, r in enumerate(residual))
                if any(not (grad[i] >= -eps if side == 0 else
                            grad[i] <= eps if side == 2 else abs(grad[i]) <= eps)
                       for i, side in enumerate(faces)):
                    continue
                return np.array(values, dtype=float)
        raise ValueError("No sign-consistent Decimal box KKT solution")


def fit(G, cap, b, q, hinge, geom, probes, helper, tolerance):
    rank = len(b)//2
    m = np.zeros(2*rank)
    for i in np.flatnonzero(np.any(b.reshape(2, rank) != 0., axis=0)):
        indices = (i, i+rank)
        m[list(indices)] = pair_optimum(G[np.ix_(indices, indices)], b[list(indices)],
                                       q[list(indices)], cap[list(indices)], hinge[list(indices)])
    r = G @ m - b
    direction = r + G.T @ (q * np.where(hinge, np.maximum(r, 0.), r))
    violation = np.where(m == 0., np.minimum(direction, 0.), np.where(m == cap, np.maximum(direction, 0.),
                                                                        direction))
    kkt = float(np.max(np.abs(violation))) / max(float(np.max(np.abs(b))), 1e-12)
    require(kkt <= tolerance and np.all((m >= 0.) & (m <= cap)), "FP64 KKT or box check failed")
    K = helper["tensor"](geom, m)
    direct = helper["projections"](geom, K)
    residual = float(np.max(np.abs(direct - G @ m))) / max(float(np.max(np.abs(direct))), 1e-300)
    require(residual <= tolerance, "Independent rank-four projections disagree with Gram")
    return K, helper["projections"](probes, K), m, r, {"relative_kkt": kkt, "relative_gram_closure": residual}


def mask_blocks(rank, strength):
    # Use whole synthetic two-axis blocks. The weak roster is present even
    # when its truth is identically zero in the strong-only fixture.
    weak = np.zeros(2*rank, dtype=bool)
    strong = weak.copy()
    for indices, mark in (({"weak": [0, 1], "mixed": [0, 3], "strong": [2, 3]}[strength], weak),
                          ({"weak": [], "mixed": [1], "strong": [0, 1]}[strength], strong)):
        for index in indices:
            mark[[index, rank+index]] = True
    return {"weak": weak, "strong": strong, "other": ~(weak | strong)}


def q_pair(protocol, b0, b1, masks, arm, mode):
    # Stress the allowed coefficient cap while matching the frozen training
    # policy: one multiplier is shared across label states. Only the raw
    # per-axis coefficient may differ in the recomputed-weight branch.
    training = protocol["training"]
    b0, b1 = b0[None], b1[None]
    raw0 = raw_weights(b0, masks, radius=None, training=training)[arm]
    require(mode in ("fixed_W", "recomputed_W"), "Unregistered Gram coefficient mode")
    raw1 = raw_weights(b1, masks, radius=None, training=training)[arm] if mode == "recomputed_W" else raw0
    requested = 1e12
    _, multiplier, cap_limit = effective_weights(np.concatenate((raw0, raw1)),
                                                  np.concatenate((b0, b1)), requested, training)
    require(multiplier == cap_limit, "Synthetic Gram fixture did not reach the configured cap")
    w0, _, _ = effective_weights(raw0, b0, multiplier, training)
    w1, _, _ = effective_weights(raw1, b1, multiplier, training)
    if mode == "fixed_W":
        require(np.array_equal(w0, w1), "Frozen axis coefficients changed with the label")
    scales = [max(float(x[0] @ x[0]), training["squared_floor"]) for x in (b0,b1)]
    return scales[0]*w0[0], scales[1]*w1[0], multiplier


def compare(protocol, g, cap, b0, b1, geom, probes, helper, target, tau, label_norm, roundoff, mode, arm, strength):
    rules = protocol["gram"]
    rank = len(b0)//2
    masks = mask_blocks(rank, strength)
    hinge = masks["weak"] if arm == ONE_SIDED else np.zeros(2*rank, dtype=bool)
    q0, q1, scale_multiplier = q_pair(protocol, b0, b1, masks, arm, mode)
    tol = protocol["d2"]["tensor_relative"]
    clean = fit(g, cap, b0, q0, hinge, geom, probes, helper, tol)
    same_metric = fit(g, cap, b0, q1, hinge, geom, probes, helper, tol)
    changed = fit(g, cap, b1, q1, hinge, geom, probes, helper, tol)
    size = lambda x: float(np.linalg.norm(x))
    metric_drift = size(same_metric[0]-clean[0])
    same_weight_change = size(changed[0]-same_metric[0])
    full_change = size(changed[0]-clean[0])
    probe_change = float(np.max(np.abs(changed[1]-clean[1])))
    bias = size(clean[0]-target)
    gram_norm = float(np.max(np.sum(np.abs(g), axis=1)))
    effective_cap = float(max(np.max(q0), np.max(q1)))
    # With fixed q, differences of positive-part derivatives are a diagonal
    # secant θ∈[0,1]. For two fixed-pi box minimizers the two variational
    # inequalities imply ||ΔK|| <= sqrt(1+||G||*max q)||ΔK_label||.
    same_weight_bound = math.sqrt(1. + gram_norm*effective_cap) * (label_norm+roundoff)
    slack = rules["subspace_roundoff_fraction"]*tau
    active_box = lambda m: (m == 0.) | (m == cap)
    switches = int(np.count_nonzero(active_box(clean[2]) != active_box(changed[2])))
    hinge_switches = int(np.count_nonzero(((clean[3] > 0.) != (changed[3] > 0.)) & hinge))
    checks = {
        "effective_coefficient_cap": effective_cap <= rules["objective_effective_cap"] * (1. + 8.*np.finfo(float).eps),
        "clean_tensor": bias <= slack,
        "joint_same_weight_bound": same_weight_change <= same_weight_bound + slack,
        "total_certificate": same_weight_bound + metric_drift + slack <= tau,
        "full_tensor": full_change <= tau,
        "independent_probes": probe_change <= tau,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {"arm": arm, "weight_policy": mode, "observable_limit": tau,
            "effective_coefficient_max_times_full_scale": effective_cap,
            "common_effective_cap_matching_multiplier": scale_multiplier,
            "full_tensor_change": full_change, "independent_probe_change_linf": probe_change,
            "same_weight_certificate": same_weight_bound, "observed_weight_drift": metric_drift,
            "certified_arithmetic_fraction": rules["subspace_roundoff_fraction"], "clean_tensor_error": bias,
            "box_face_switch_count": switches, "hinge_switch_count": hinge_switches,
            "max_relative_kkt": max(x[4]["relative_kkt"] for x in (clean, same_metric, changed)),
            "max_relative_gram_closure": max(x[4]["relative_gram_closure"] for x in (clean, same_metric, changed)),
            "checks": checks, "passed": all(checks.values())}


def run_case(protocol, name, angle, strength, face, rng, prior, helper):
    spec = protocol["d2"]
    rules = protocol["gram"]
    rank = spec["rank_per_group"]
    cap_pair = np.array([.45, .55]) * 2*spec["lambda"] * np.nextafter(spec["delta_cap"], 0.)**4
    cap = np.repeat(cap_pair, rank)
    values = rng.uniform(.015, .08, (2, 2))
    if strength == "weak":
        values *= 1e-5
    elif strength == "mixed":
        values[0] *= 1e-5
    if face == "lower":
        values[0, 0] = 0.
    elif face == "upper":
        values[0, 0] = cap_pair[0]
    require(np.all((values >= 0.) & (values <= cap_pair)), "Invalid synthetic Gram center")
    atoms = prior["block_atoms"](angle)
    exact = prior["exact"]
    inner = prior["inner"]
    clean = tuple(prior["combo"](atoms, tuple(map(exact, mass))) for mass in values)
    energy = sum((inner(z, z) for z in clean), Fraction())
    target_norm = prior["lower_root"](energy)
    tau = max(rules["abs_limit"], np.nextafter(rules["relative_limit"]*target_norm, 0.).item())
    target = np.zeros((rank, 2, 2, 2, 2))
    target[:len(clean)] = np.array([[float(x) for x in z] for z in clean]).reshape(-1, 2, 2, 2, 2)
    axes, gram = prior["make_frame"](rank, angle)
    require(float(np.max(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(rank)))) <= spec["orthogonality_abs"],
            "Fixed two-group Gram geometry changed")
    geom = helper["direct_pair_blocks"](axes.reshape(2*rank, -1), rank)
    probe = helper["probe_directions"](rng, 2*rank).reshape(-1, 2, rank).transpose(0, 2, 1)
    tests = []
    for mode, sign in product(prior["MODES"], (-1, 1)):
        witness = prior["source_witness"](atoms, mode, tau, rules["reference_budget_fraction"], rng, sign)
        b0, b1, errors = prior["labels_and_roundoff"](atoms, clean, witness)
        source_norm, roundoff = prior["guard_reference"](atoms, witness, errors, rules["reference_budget_fraction"],
                                                         rules["subspace_roundoff_fraction"], tau)
        projected = prior["upper_root"](prior["projected_energy"](atoms,
                    [tuple(exact(y)-exact(x) for x, y in zip(c, d, strict=True))
                     for c, d in zip(b0, b1, strict=True)]))
        require(projected <= source_norm + roundoff + 1e-12*tau, "Shared witness missed exact lifted label change")
        clean_b = prior["to_solver_labels"](b0, rank)
        changed_b = prior["to_solver_labels"](b1, rank)
        branches = [compare(protocol, gram, cap, clean_b, changed_b, geom, probe, helper,
                            target, tau, source_norm, roundoff, weights, arm, strength)
                    for weights, arm in product(rules["normal_equation_modes"], (SYMMETRIC, ONE_SIDED))]
        tests.append({"witness": mode, "sign": sign, "certified_error": source_norm, "label_roundoff": roundoff,
                      "lifted_label_norm": projected, "branches": branches,
                      "passed": all(branch["passed"] for branch in branches)})
    return {"case": name, "angle": angle, "strength": strength, "box_face": face,
            "target_tensor_norm_lower": target_norm, "observable_budget": tau,
            "witnesses": tests, "passed": all(test["passed"] for test in tests)}


def run(protocol):
    prior = runpy.run_path(str(ROUND2_GRAM))
    helper = runpy.run_path(str(BLOCK_HELPERS))
    rules = protocol["gram"]
    rng = rng_for(protocol, "gram")
    original = prior["analytic_historical_failure"](rules)
    controls = prior["refusals"](rules)
    cases = [(f"{strength}_{geometry}", angle, strength, "interior")
             for (geometry, angle), strength in product(
                 zip(("orthogonal", "overlap", "near_singular", "duplicate"), rules["angles"], strict=True),
                 ("weak", "mixed", "strong"))]
    cases += [("weak_overlap_lower_face", rules["moderate_angle"], "weak", "lower"),
              ("mixed_overlap_upper_face", rules["moderate_angle"], "mixed", "upper")]
    results = [run_case(protocol, *case, rng, prior, helper) for case in cases]
    branches = [x for r in results for test in r["witnesses"] for x in test["branches"]]
    faces = sum(r["box_face_switch_count"] > 0 for r in branches)
    hinges = sum(r["hinge_switch_count"] > 0 for r in branches)
    require(faces > 0 and hinges > 0, "Gram roster did not exercise box and hinge switches")
    return {"scope": "synthetic_fixed_pi_same_chart_common_label_witnesses_only",
            "old_historical_gate_passed": False, "historical_regression": original,
            "negative_controls": controls, "cases": results, "held": protocol["held"],
            "stream_key": stream_key(protocol, "gram"),
            "counts": {"cases": len(results), "witnesses": sum(len(r["witnesses"]) for r in results),
                       "branches": len(branches), "box_face_transition_branches": faces,
                       "hinge_transition_branches": hinges},
            "passed": all(r["passed"] for r in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    report = run(protocol)
    report["protocol_sha256"] = digest(args.protocol)
    report["implementation_sha256"] = digest(Path(__file__))
    write_json(args.out, report)


if __name__ == "__main__":
    main()
