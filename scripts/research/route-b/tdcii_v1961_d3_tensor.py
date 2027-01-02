"""Complete fourth-cumulant comparisons in the certified D3 whitening charts."""

from fractions import Fraction
import math

import numpy as np

DIMENSION = 4740
GROUPS = 2
AXES_PER_GROUP = 128
DISPLACEMENT = Fraction(97, 100)
UNIT = 2.0 ** -53
TINY = float(np.nextafter(0.0, 1.0))


def require(valid, message):
    if not valid:
        raise ValueError(message)


def up(value, operations=8):
    """Enclose a nonnegative rounded computation with a subnormal guard."""
    return np.nextafter(np.asarray(value) / (1.0 - operations * UNIT) + 16 * TINY, np.inf)


def load_center(path):
    """Load an admission payload after the caller checks its receipt fingerprint."""
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    count = GROUPS * AXES_PER_GROUP
    for field in ("phase", "phase_arithmetic_radius", "phase_white_radius", "four_ray",
                  "four_ray_arithmetic_radius", "four_ray_white_radius"):
        verify_array(result[field], (count,), field)
    for field in ("gram", "gram_radius"):
        verify_array(result[field], (count, count), field)
    return result


def verify_array(value, shape, name):
    require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all()
            and (value >= 0).all(), f"Invalid or nonfinite D3 array: {name}")


def label_arrays(pack):
    """Return the primary phase labels and their joint arithmetic/white radius."""
    point = pack["phase"]
    radius = up(pack["phase_arithmetic_radius"] + pack["phase_white_radius"])
    require(np.all(point > radius), "An admission label lacks a positive lower bound")
    return point, radius


def interval(point, radius):
    return [float(np.nextafter(point - radius, -np.inf)), float(np.nextafter(point + radius, np.inf))]


def fourth_tensor_reference_bounds(gram, gram_radius, label, label_radius, dimension=DIMENSION):
    """Enclose the absolute physical tensor norm without forming a d**4 array.

    For A_s = a_s(c_s c_s^T + s_s s_s^T), 0 <= sum_s A_s <= 2I.
    The positive operator X = sum_s A_s tensor A_s obeys X <= 4I, and its
    trace is <= (max_s tr A_s)(sum_s tr A_s) <= 8d since each rank is <= 2.
    The physical negative fourth cumulant is the sum of three permutations
    of X divided by eight, so its squared Frobenius norm is <= 4.5d.
    The axis-analysis map has squared norm lambda_max(Gram), bounded by the
    symmetric Gram infinity norm. Thus ||label||^2 / ||Gram||_inf is a lower
    bound for the same complete physical tensor norm.
    """
    positive = np.maximum(0.0, np.nextafter(label - label_radius, -np.inf))
    numerator = math.fsum(np.maximum(0.0, np.nextafter(positive**2, -np.inf)))
    denominator = float(np.max(up(np.sum(up(gram + gram_radius), axis=1), 2 * len(label) + 16)))
    require(numerator > 0.0 and denominator > 0.0, "Physical tensor norm cannot be bounded away from zero")
    lo = float(np.nextafter(np.nextafter(numerator, -np.inf) / denominator, -np.inf))
    hi = 4.5 * dimension
    require(0 < lo <= hi, "Inconsistent complete physical tensor bounds")
    return lo, hi


def verify_mass(mass, pi_group0):
    """Verify group feasibility against the exact registered decimal cap."""
    require(mass.ndim == 1 and len(mass) % 2 == 0 and np.isfinite(mass).all() and (mass >= 0).all(),
            "Invalid physical arm masses")
    p = Fraction(float(pi_group0))
    require(0 <= p <= 1, "The group probability must lie in the unit interval")
    for group, probability in zip(np.split(mass, GROUPS), (p, 1 - p), strict=True):
        cap = probability * DISPLACEMENT ** 4
        require(Fraction(float(group.max())) <= cap, "A mass exceeds the shared group physical displacement cap")


def tensor_comparison(pack, mass, pi_group0, dimension=DIMENSION):
    """Compare complete K4 squared error with Gaussian D using its exact cancellation.

    The additive difference is evaluated directly without the unknown constant
    ||K_P||_F^2. The absolute and ratio fields are explicit intervals.
    """
    weight = np.asarray(mass, dtype=np.float64).reshape(-1)
    verify_mass(weight, pi_group0)
    b, br = label_arrays(pack)
    g, gr = pack["gram"], pack["gram_radius"]
    require(weight.shape == b.shape and g.shape == gr.shape == (len(b), len(b)), "Wrong tensor-basis geometry")
    quadratic = float(weight @ (g @ weight))
    cross = float(2.0 * (b @ weight))
    nominal_uncertainty = float(weight @ (gr @ weight) + 2.0 * (br @ weight))
    arithmetic = float(up((4 * len(b) + 48) * UNIT * (quadratic + cross + nominal_uncertainty)))
    radius = float(up(nominal_uncertainty + arithmetic, 4 * len(b) + 24))
    delta = interval(quadratic - cross, radius)
    q_low, q_high = fourth_tensor_reference_bounds(g, gr, b, br, dimension)
    # The sign of a Delta endpoint determines its conservative divisor.
    ratio_lo = np.nextafter(min(delta[0] / q_low, delta[0] / q_high), -np.inf)
    ratio_hi = np.nextafter(max(delta[1] / q_low, delta[1] / q_high), np.inf)
    ratio = [max(0.0, float(np.nextafter(1.0 + ratio_lo, -np.inf))),
             float(np.nextafter(1.0 + ratio_hi, np.inf))]
    return {
        "delta_point": quadratic - cross,
        "delta_interval": delta,
        "model_norm_squared_point": quadratic,
        "minus_two_cross_point": -cross,
        "joint_numerical_radius": radius,
        "reference_norm_squared_interval": [q_low, q_high],
        "squared_error_interval": [max(0.0, float(np.nextafter(q_low + delta[0], -np.inf))),
                                   float(np.nextafter(q_high + delta[1], np.inf))],
        "relative_squared_error_interval": ratio,
        "certified_vs_gaussian": "lower" if delta[1] < 0.0 else "higher" if delta[0] > 0.0 else "unresolved",
    }


def feasible_gap(comparison, feasible):
    """Bound head minus the independent constrained-center optimum."""
    lo, hi = comparison["delta_interval"]
    lower, upper = feasible["lower"], feasible["upper"]
    require(lower <= hi and upper is not None and lower <= upper,
            "Certified feasible and trained model comparisons disagree")
    return [max(0.0, float(np.nextafter(lo - upper, -np.inf))),
            float(np.nextafter(hi - lower, np.inf))]
