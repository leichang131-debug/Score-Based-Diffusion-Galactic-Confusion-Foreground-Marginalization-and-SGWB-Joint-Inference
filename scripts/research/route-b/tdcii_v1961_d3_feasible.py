"""Enclose the best full fourth-tensor change under the fixed two-group density."""

from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import runpy

import numpy as np


CAP = Fraction(97, 100) ** 4
REFERENCE = Path("results/research/route-b/v196-first-parallel/capacity/reachability.py")


@lru_cache(maxsize=1)
def reference():
    return runpy.run_path(str(REFERENCE))


def check_inputs(gram, gram_radius, labels, label_radius):
    n = labels.size
    if (labels.shape != (n,) or n < 2 or n % 2 or label_radius.shape != (n,)
            or gram.shape != (n, n) or gram_radius.shape != (n, n)):
        raise ValueError("Expected two equally sized groups in the original chart")
    arrays = (gram, gram_radius, labels, label_radius)
    if any(not np.isfinite(array).all() or np.any(array < 0) for array in arrays):
        raise ValueError("Invalid fourth-cumulant contraction or numerical radius")
    if not np.array_equal(gram, gram.T) or not np.array_equal(gram_radius, gram_radius.T):
        raise ValueError("Gram coordinates or intervals are not symmetric")
    return n


def dyadic_vector(values):
    return [Fraction(float(value)) for value in values]


def dot_fraction(left, right):
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def rounded_bound(value, upper):
    result = float(value)
    exact_result = Fraction(result)
    if (upper and exact_result < value) or (not upper and exact_result > value):
        return math.nextafter(result, math.inf if upper else -math.inf)
    return result


def certify(gram, gram_radius, labels, label_radius, masses, pi_group0):
    """Recheck the witness and convex tangent with exact binary input arithmetic."""
    n = check_inputs(gram, gram_radius, labels, label_radius)
    m = dyadic_vector(masses)
    pi = Fraction(float(pi_group0))
    if (len(m) != n or not 0 <= pi <= 1 or
            any(not 0 <= x <= CAP * (pi if index < n // 2 else 1 - pi)
                for index, x in enumerate(m))):
        raise ValueError("Proposed mass is infeasible under shared group probabilities")
    b, br = dyadic_vector(labels), dyadic_vector(label_radius)
    gm = [dot_fraction(dyadic_vector(row), m) for row in gram]
    rm = [dot_fraction(dyadic_vector(row), m) for row in gram_radius]
    nominal = dot_fraction(m, gm) - 2 * dot_fraction(m, b)
    value_radius = dot_fraction(m, rm) + 2 * dot_fraction(m, br)
    grad = [2 * (a - z) for a, z in zip(gm, b, strict=True)]
    grad_radius = [2 * (a + z) for a, z in zip(rm, br, strict=True)]
    # The full Gram is PSD because it is a tensor Gram. Its unknown true tangent
    # is bounded using the signed midpoint gradient and the input radii.
    grad_change = dot_fraction(grad_radius, [max(x, CAP - x) for x in m])
    # For fixed pi_g, each negative coefficient takes the entire allowed
    # mass cap in that group. Minimizing the resulting linear expression
    # over the simplex chooses a group vertex. No optimizer dual is trusted.
    negative = [sum(min(Fraction(0), x) for x in group)
                for group in (grad[:n // 2], grad[n // 2:])]
    dual = CAP * min(negative)
    tangent = nominal - dot_fraction(grad, m) + dual - value_radius - grad_change
    upper = nominal + value_radius
    if tangent > upper:
        raise ValueError("Certified interval endpoints crossed")
    return {
        "lower": rounded_bound(tangent, False),
        "upper": rounded_bound(upper, True),
        "nominal": float(nominal),
        "value_input_radius": rounded_bound(value_radius, True),
        "tangent_gradient_input_radius": rounded_bound(grad_change, True),
        "linear_dual_support_lower": rounded_bound(dual, False),
        "linear_dual_active_group": 0 if negative[0] <= negative[1] else 1,
        "cap_fraction": str(CAP),
    }


def active_face_refinement(gram, labels, masses, pi, cap):
    """Refine the nominal QP on its suggested active face."""
    n = labels.size
    index = np.arange(n)
    ceilings = cap * np.repeat([pi, 1 - pi], n // 2)
    fixed_zero = masses <= 2e-8
    fixed_cap = (ceilings - masses <= 2e-8) & ~fixed_zero
    free = index[~(fixed_zero | fixed_cap)]
    base = np.where(fixed_cap, cap * (index >= n // 2), 0.)
    slope = np.where(fixed_cap, cap * np.where(index < n // 2, 1., -1.), 0.)
    if not np.any(fixed_cap) or pi <= 2e-8 or pi >= 1 - 2e-8:
        p = pi if not np.any(fixed_cap) else float(pi >= .5)
        base += p * slope
        parameterization = np.eye(n)[:, free]
    else:
        p = None
        parameterization = np.column_stack((np.eye(n)[:, free], slope))
    if parameterization.shape[1]:
        reduced = parameterization.T @ gram @ parameterization
        rhs = parameterization.T @ (labels - gram @ base)
        try:
            x = np.linalg.lstsq(reduced, rhs, rcond=1e-12)[0]
        except np.linalg.LinAlgError:
            return masses, pi
        refined = base + parameterization @ x
        if p is None:
            p = float(np.clip(x[-1], 0., 1.))
    else:
        refined = base
        if p is None:
            p = pi
    caps = cap * np.repeat([p, 1 - p], n // 2)
    return np.minimum(caps, np.maximum(0., refined)), p


def solve_bound(gram, gram_radius, labels, label_radius):
    """Return a feasible upper witness and an exact-arithmetic lower bound on delta R4."""
    g, gr, b, br = (np.asarray(x, dtype=np.float64) for x in (gram, gram_radius, labels, label_radius))
    check_inputs(g, gr, b, br)
    # Prior interval-QP candidate search uses a strictly inward cap. Certified
    # feasibility and stationarity below are independent of optimizer status.
    previous = reference()
    m, pi, diagnostics = previous["strict_witness"](g, b)
    trial, trial_pi = active_face_refinement(g, b, m, pi, previous["INNER_CAP"])
    initial = certify(g, gr, b, br, m, pi)
    refined = certify(g, gr, b, br, trial, trial_pi)
    use_refined = refined["upper"] - refined["lower"] < initial["upper"] - initial["lower"]
    proof = refined if use_refined else initial
    if use_refined:
        m, pi = trial, trial_pi
    lo, hi = proof["lower"], proof["upper"]
    proof.update(
        m=m.tolist(), pi_group0=float(pi), gap=hi-lo,
        status="strict_improvement_attainable" if hi < 0 else (
            "no_strict_improvement_certified" if lo >= 0 else "unresolved_sign"),
        iterations=diagnostics["iterations"], solver=diagnostics,
        used_active_face_refinement=use_refined,
        interpretation="Enclosure of the minimum Delta R4 relative to D over feasible fixed-axis masses. "
                       "The full physical tensor cancels from the difference. "
                       "The witness is a per-center diagnostic, never an inference-time target.",
    )
    return proof


def known_answer():
    gram = np.eye(4)
    radius = np.zeros_like(gram)
    b = np.array([.125, .0625, .16, .11])
    br = np.zeros_like(b)
    result = solve_bound(gram, radius, b, br)
    target = -sum(x*x for x in dyadic_vector(b))
    if not Fraction(result["lower"]) <= target <= Fraction(result["upper"]):
        raise ValueError("Interior exact third-party value escaped the certified bound")
    # Asymmetric group weights enforce the group simplex even when an individual
    # mass would lie inside its standalone [0, cap] interval.
    try:
        certify(gram, radius, b, br, [.6, 0., .6, 0.], .5)
    except ValueError:
        rejected = True
    else:
        raise ValueError("Infeasible independent-axis ceilings were accepted")
    # At large b the aggregate group cap is active and the exact optimum is at
    # its group-simplex face. Label uncertainty may widen the certified bracket.
    strong = np.full(4, .75)
    bounded = solve_bound(gram, radius, strong, br)
    constrained = CAP * CAP - 3 * CAP
    if not Fraction(bounded["lower"]) <= constrained <= Fraction(bounded["upper"]):
        raise ValueError("Active group cap known answer escaped the certified bound")
    return {
        "interior_exact_delta_r4": float(target),
        "interior_interval": [result["lower"], result["upper"]],
        "active_group_exact_delta_r4": float(constrained),
        "active_group_interval": [bounded["lower"], bounded["upper"]],
        "infeasible_independent_caps_rejected": rejected,
    }
