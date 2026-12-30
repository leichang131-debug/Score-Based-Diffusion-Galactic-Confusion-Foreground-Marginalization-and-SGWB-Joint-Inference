"""Outward bounds for a common left whitening-factor error.

The caller must verify the factor, covariance, probe, source and contraction
witnesses against the registered inputs. These routines certify the scalar
reduction once those witnesses are valid. All finite binary64 inputs are
treated as their exact dyadic values.
"""

import json
import math
from dataclasses import dataclass
from fractions import Fraction

SOURCE_BUDGET = Fraction(4e-11)
WHITENING_BUDGET = Fraction(2e-11)
ARITHMETIC_BUDGET = Fraction(4e-11)
TOTAL_BUDGET = Fraction(1e-10)


def _fraction(value):
    if isinstance(value, bool):
        raise ValueError("A boolean is not a numerical witness")
    try:
        return Fraction(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("A numerical witness must be finite") from exc


def sqrt_upper(value):
    """Return an exact dyadic square-root enclosure with 64 relative bits."""
    value = _fraction(value)
    if value < 0:
        raise ValueError("A square-root witness is negative")
    if value == 0:
        return Fraction(0)
    numerator, denominator = value.as_integer_ratio()
    shift = 64 - (numerator.bit_length() - denominator.bit_length()) // 2
    if shift >= 0:
        numerator <<= 2 * shift
    else:
        denominator <<= -2 * shift
    root = math.isqrt(numerator // denominator)
    if root * root * denominator < numerator:
        root += 1
    return Fraction(root, 1 << shift) if shift >= 0 else Fraction(root << -shift)


def float_upper(value):
    """Convert a nonnegative rational bound to binary64, rounding outward."""
    value = _fraction(value)
    if value < 0:
        raise ValueError("Cannot serialize a negative upper bound")
    try:
        rounded = float(value)
    except OverflowError as exc:
        raise ValueError("The upper bound does not fit in binary64") from exc
    if Fraction(rounded) < value:
        rounded = math.nextafter(rounded, math.inf)
    if not math.isfinite(rounded):
        raise ValueError("The upper bound does not fit in binary64")
    return rounded


@dataclass(frozen=True)
class ProbeGeometry:
    lambda_upper: Fraction
    norm_upper: tuple[Fraction, ...]


def probe_geometry(probes):
    """Compute the Gram row-sum bound and row norms from exact probe bytes."""
    rows = [tuple(map(_fraction, row)) for row in probes]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Probes must be a nonempty rectangular array")

    denominator = max(value.denominator for row in rows for value in row)
    if denominator & (denominator - 1) or any(
        denominator % value.denominator for row in rows for value in row
    ):
        raise ValueError("The probe array must have exact dyadic entries")
    integers = [
        tuple(value.numerator * (denominator // value.denominator) for value in row)
        for row in rows
    ]
    gram = [[0] * len(rows) for _ in rows]
    for i, row in enumerate(integers):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = sum(a * b for a, b in zip(row, integers[j], strict=True))
    return ProbeGeometry(
        lambda_upper=Fraction(max(sum(map(abs, row)) for row in gram), denominator**2),
        norm_upper=tuple(sqrt_upper(Fraction(row[i], denominator**2)) for i, row in enumerate(gram)),
    )


def endpoint_bound(
    geometry,
    *,
    epsilon,
    kappa,
    quartic_upper,
    model_upper,
    q_lower,
    solve_over_q,
    arithmetic_over_q,
    source_over_q,
):
    """Enclose a single directional endpoint.

    E=F_r^-1 F_*−I has ||E||_F ≤ epsilon, and HH^T/2 ≤ kappa F_*F_*^T.
    quartic_upper encloses the projected 3/8 sum of source squared amplitudes
    squared in the reference chart. model_upper encloses the magnitude of
    each corresponding model projection. The input error bounds ending in
    _over_q are already normalized by the same positive q_lower.
    """
    epsilon, kappa, q, solve, arithmetic, source = map(
        _fraction, (epsilon, kappa, q_lower, solve_over_q, arithmetic_over_q, source_over_q)
    )
    quartic_upper = tuple(map(_fraction, quartic_upper))
    model_upper = tuple(map(_fraction, model_upper))
    if not (0 <= epsilon < 1 and kappa > 0 and q > 0):
        raise ValueError("Invalid relative factor, dominance ratio, or normalization witness")
    if min(solve, arithmetic, source) < 0:
        raise ValueError("A numerical allocation witness is negative")
    if not len(quartic_upper) == len(model_upper) == len(geometry.norm_upper):
        raise ValueError("Inconsistent projection counts")
    if any(value < 0 for value in quartic_upper + model_upper):
        raise ValueError("A quartic or model projection upper bound is negative")

    factor_norm_scale = sqrt_upper(2 * kappa) * epsilon
    distance = [factor_norm_scale * n for n in geometry.norm_upper]
    amplitudes = [sqrt_upper(sqrt_upper(Fraction(8, 3) * quartic)) for quartic in quartic_upper]
    coefficients = [
        Fraction(3, 4) * m * (4 * h**3 + d * (6 * h**2 + d * (4 * h + d)))
        for m, h, d in zip(model_upper, amplitudes, distance, strict=True)
    ]
    l1 = sum(c * d for c, d in zip(coefficients, distance, strict=True)) / q
    squared_coefficient_norm = sum(c**2 for c in coefficients)
    joint = epsilon * sqrt_upper(2 * kappa * geometry.lambda_upper * squared_coefficient_norm) / q
    factor = min(l1, joint)
    whitening = factor + solve
    total = source + whitening + arithmetic
    return {
        "factor_l1_upper_over_q": float_upper(l1),
        "factor_joint_upper_over_q": float_upper(joint),
        "factor_upper_over_q": float_upper(factor),
        "whitening_upper_over_q": float_upper(whitening),
        "total_upper_over_q": float_upper(total),
        "source_pass": source <= SOURCE_BUDGET,
        "whitening_pass": whitening <= WHITENING_BUDGET,
        "arithmetic_pass": arithmetic <= ARITHMETIC_BUDGET,
        "total_pass": total <= TOTAL_BUDGET,
        "passed": (
            source <= SOURCE_BUDGET
            and whitening <= WHITENING_BUDGET
            and arithmetic <= ARITHMETIC_BUDGET
            and total <= TOTAL_BUDGET
        ),
    }


def self_check():
    """Compare exact toy covariance, solve and phase-integral answers."""
    cases = (
        ("zero", Fraction(0), [[1, 0], [0, 1]], 0, Fraction(1), 0),
        ("single", Fraction(1, 2**28), [[0, 1]], 0, Fraction(1), 0),
        ("duplicate", Fraction(-1, 2**28), [[0, 1], [0, 1]], 0, Fraction(1), 0),
        ("collinear", Fraction(1, 2**33), [[1, 1], [-2, -2], [1, 1]], 0, Fraction(1), 0),
        ("unequal_scale", Fraction(1, 2**35), [[2**20, 1], [Fraction(1, 2**20), -1]], 8, Fraction(1), 0),
        ("wide_range", Fraction(1, 2**35), [[2**-200, 2**-199]], 0, Fraction(1), 0),
        ("weak_denominator", Fraction(1, 2**35), [[0, 1]], 0, Fraction(1, 2**50), 0),
        ("subnormal", Fraction(1, 2**1300), [[0, 1], [1, 1]], 0, Fraction(1), 0),
        ("near_cancellation", Fraction(1, 2**35), [[1, 1], [-1, -1]], 0, Fraction(1), 1),
    )

    def require(condition, description):
        if not condition:
            raise ValueError(description)

    order_shift = Fraction(1, 2**35)
    left_error = abs(order_shift / 1)
    right_error = abs(order_shift / 2**20)
    require(right_error < left_error, "Right-relative factor defect falsely bounds left defect")
    require(sqrt_upper(Fraction(1, 2**2450)) == Fraction(1, 2**1225),
            "Subnormal exact root was lost")

    answers = {}
    for name, shift, probes, row_scale, q, cancellation in cases:
        # The exact and reference lower-triangular factors share the positive
        # diagonal (a,b), with subdiagonals c and c+shift respectively.
        a, b, c = Fraction(2), Fraction(1 << row_scale), Fraction(3, 8)
        source = ((Fraction(1), Fraction(3, 4)), (Fraction(1, 4), Fraction(-1, 2)))
        source_gram_00 = sum(row[0] ** 2 for row in source)
        source_gram_01 = sum(row[0] * row[1] for row in source)
        source_gram_11 = sum(row[1] ** 2 for row in source)

        def dominates(kappa):
            xx = 2 * kappa * a**2 - source_gram_00
            xy = 2 * kappa * a * c - source_gram_01
            yy = 2 * kappa * (c**2 + b**2) - source_gram_11
            return xx > 0 and xx * yy >= xy**2

        require(dominates(Fraction(1)), "Exact covariance fails dominance")
        require(not dominates(Fraction(1, 2**15)), "Invalid dominance accepted")
        left_epsilon = abs(shift / b)
        # A right relative error is shift/a, measured on a different matrix.
        if shift and b > a:
            require(abs(shift / a) > left_epsilon, "Wrong-order fixture is degenerate")

        def phase_moment(probe, offdiag):
            total = Fraction(0)
            transformed = [(x / a, (y - offdiag * x / a) / b) for x, y in source]
            amplitudes = [sum(Fraction(p) * t for p, t in zip(probe, vector, strict=True))
                          for vector in transformed]
            x, y = amplitudes
            # E[cos^4]=E[sin^4]=3/8, E[cos^2 sin^2]=1/8.
            total += (3*x**4 + 6*x*x*y*y + 3*y**4) / 8
            return total

        reference_moments = [phase_moment(p, c + shift) for p in probes]
        exact_moments = [phase_moment(p, c) for p in probes]
        signed_model = [Fraction(-1 if cancellation and i else 1, 3)
                        for i in range(len(probes))]
        if cancellation:
            signed_model[-1] += Fraction(1, 2**48)
        direct_gap = abs(2 * sum(
            m * (after - before)
            for m, after, before in zip(signed_model, exact_moments, reference_moments, strict=True)
        )) / q
        result = endpoint_bound(
            probe_geometry(probes), epsilon=left_epsilon, kappa=1,
            quartic_upper=reference_moments, model_upper=map(abs, signed_model), q_lower=q,
            solve_over_q=0, arithmetic_over_q=0, source_over_q=0,
        )
        require(Fraction(result["factor_upper_over_q"]) >= direct_gap,
                f"Direct exact moment difference escapes bound in {name}")
        if name == "zero":
            require(result["whitening_upper_over_q"] == 0, "Identity error is nonzero")
        if name == "weak_denominator":
            require(not result["whitening_pass"], "Weak denominator hid budget failure")
        if name == "near_cancellation":
            require(0 < direct_gap < Fraction(result["factor_upper_over_q"]) / 2**40,
                    "Near-cancellation fixture did not exercise a small nonzero difference")
        answers[name] = dict(realized_gap_upper=float_upper(direct_gap), **result)

    valid = dict(geometry=probe_geometry([[1]]), epsilon=0, kappa=1,
                 quartic_upper=[1], model_upper=[1], q_lower=1,
                 solve_over_q=0, arithmetic_over_q=0, source_over_q=0)
    invalid = (
        ("nonpositive_normalizer", {"q_lower": 0}),
        ("nonfinite_geometry", {"epsilon": float("nan")}),
        ("invalid_factor_witness", {"epsilon": 1}),
        ("invalid_dominance_ratio", {"kappa": 0}),
        ("negative_source_radius", {"source_over_q": -1}),
        ("negative_quartic_radius", {"quartic_upper": [-1]}),
        ("truncated_witness", {"model_upper": []}),
    )
    for name, changes in invalid:
        try:
            endpoint_bound(**(valid | changes))
        except ValueError:
            continue
        raise ValueError(f"Fail-closed check accepted {name}")
    require(endpoint_bound(**(valid | {"solve_over_q": WHITENING_BUDGET}))["passed"],
            "Exactly the original whitening limit should pass")
    require(not endpoint_bound(
        **(valid | {"solve_over_q": math.nextafter(float(WHITENING_BUDGET), math.inf)})
    )["passed"], "One ULP over the original whitening limit should fail")
    return {
        "exact_fixture_results": answers,
        "rejected_scalar_cases": [name for name, _ in invalid],
        "left_versus_right_order_checked": True,
        "understated_foreground_dominance_rejected": True,
        "budget_boundary_checked": True,
    }


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2, allow_nan=False))
