#!/usr/bin/env python3
"""Outward Loewner bounds for full, diagonal and strict mixed fourth endpoints.

E is the common error operator in the exact covariance chart:
    y_repaired = (I + E) y_exact,      ||E||_F <= epsilon.
All source rows include exactly the square root of the frozen band weight.
Their two quadrature outer products sum to at most 2*kappa*I.
"""

from fractions import Fraction as Q

import numpy as np


TINY = np.nextafter(0., 1.)
UNIT = 2.**-53
FAMILIES = ("full", "diagonal", "mixed")


def up(value, operations=8):
    return np.nextafter(np.asarray(value) / (1. - operations * UNIT), np.inf)


def phase_gap(root_base, root_step):
    """Quartic change bound with the common four-phase coefficient 3/8 folded in."""
    return up(.375 * root_step * (
        4. * root_base**3 + root_step * (6. * root_base**2 + root_step *
                                       (4. * root_base + root_step))) + 128*TINY, 24)


def model_caps(axes, masses, q, epsilon, kappa=1., *, base_roots=None):
    """Bound the change of each registered q−2c endpoint.

    The total/diagonal terms in the mixed contraction follow the previously
    frozen strict-upper convention. Optional tighter base roots must be
    independently certified and enclose the exact whitening chart moments.
    """
    axes, masses, q = map(lambda v: np.asarray(v, dtype=np.float64), (axes, masses, q))
    n, dim = axes.shape
    if (masses.ndim != 2 or masses.shape[1] != n or q.shape != (len(masses), 4)
            or not all(np.isfinite(x).all() for x in (axes, masses, q))
            or not np.all(masses >= 0) or not np.all(q > 0)
            or not np.isfinite(epsilon) or not 0 <= epsilon < 1
            or not np.isfinite(kappa) or not 0 < kappa <= 2.):
        raise ValueError("Invalid frozen endpoint or whitening enclosure")
    powers2 = up(axes**2 + 16*TINY)
    trace = up(np.sum(powers2, axis=1) + 16*dim*TINY, 2*dim+12)
    root_trace = up(np.sqrt(trace) + 8*TINY)
    root_opnorm = up(np.max(np.abs(axes), axis=1) + 8*TINY)
    col_mass = up(masses @ up(powers2**2 + 16*TINY) + 16*n*TINY, 2*n+12)
    twice_cone_root = up(np.sqrt(up(2.*kappa)) + 8*TINY)
    all_root = up(twice_cone_root * root_trace + 8*TINY)
    all_step_but_epsilon = up(twice_cone_root * root_opnorm + 8*TINY)
    if base_roots is None:
        roots = {"full": all_root, "diagonal": np.full(dim, twice_cone_root), "mixed": all_root}
    else:
        roots = {}
        expected = {"full": all_root, "diagonal": np.full(dim, twice_cone_root), "mixed": all_root}
        for family, original in expected.items():
            r = np.asarray(base_roots[family])
            if r.shape != original.shape or not np.isfinite(r).all() or np.any(r < 0):
                raise ValueError("Invalid independent base-root enclosure")
            roots[family] = np.minimum(original, r)
    full_rays = phase_gap(roots["full"], up(epsilon * all_root + 8*TINY))
    diagonal_rays = phase_gap(roots["diagonal"], up(epsilon * twice_cone_root + 8*TINY))
    mixed_ray_total = phase_gap(roots["mixed"], up(epsilon * all_step_but_epsilon + 8*TINY))
    full = up(masses @ full_rays + 16*n*TINY, 2*n+12)
    diagonal = up(col_mass @ diagonal_rays + 16*dim*TINY, 2*dim+12)
    mixed_total = up(masses @ mixed_ray_total + 16*n*TINY, 2*n+12)
    # Mixed endpoint uses strict-upper terms: c_m=(coordinate total−c_diag)/2.
    unnormalized = np.stack((up(2*full), up(2*diagonal), up(mixed_total+diagonal)), axis=1)
    normalized = up(unnormalized/q[:, (0, 2, 3)])
    if not np.isfinite(normalized).all():
        raise ValueError("Nonfinite endpoint enclosure")
    return {
        "family_order": list(FAMILIES),
        "factor_plus_solver_relative_operator_upper": float(epsilon),
        "foreground_covariance_cone_multiplier_upper": float(kappa),
        "normalized_endpoint_change_upper": normalized.tolist(),
        "unnormalized_endpoint_change_upper": unnormalized.tolist(),
        "full_rank_repetitions": n,
        "coordinate_dimension": dim,
    }


def known_answer():
    """Exact rational contractions with four rays and a signed common error."""
    rng_rational_sources = [
        ((Q(1, 9), Q(-2, 5), Q(1, 7)), (Q(-1, 11), Q(3, 8), Q(2, 7))),
        ((Q(2, 7), Q(-1, 8), Q(1, 3)), (Q(2, 9), Q(1, 6), Q(-3, 13))),
        ((Q(1, 4), Q(-1, 5), Q(-1, 6)), (Q(1, 11), Q(2, 13), Q(-1, 7))),
    ]
    rows = ((Q(3, 4), Q(1, 2), -Q(1, 4)),
            (-Q(1, 2), Q(1, 4), Q(3, 4)))
    masses = ((Q(1, 16), Q(1, 8)), (Q(1, 4), Q(1, 8)))
    qs = ((1, 1, 1, 1), (1, 1, 1, 1))
    phase = ((1, 0, Q(1, 4)), (0, 1, Q(1, 4)),
             (1, 1, Q(1, 16)), (1, -1, Q(1, 16)))

    def dot(a, b):
        return sum(x*y for x,y in zip(a, b, strict=True))

    def contractions(sources, mass):
        result = [Q(0), Q(0), Q(0)]
        for c, s in sources:
            for a, b, weight in phase:
                v = tuple(a*x + b*y for x, y in zip(c, s, strict=True))
                for f, m in zip(rows, mass, strict=True):
                    z = tuple(x*y for x, y in zip(f, v, strict=True))
                    result[0] += weight*m*dot(f, v)**4
                    result[1] += weight*m*sum(x**4 for x in z)
                    result[2] += weight*m*sum(z[i]**2*z[j]**2
                                              for i in range(len(v)) for j in range(i))
        return result

    # If the positive source covariance has trace <= 2*kappa then K<=kappa*I.
    # This small known-answer exercises equality and low components.
    kappa = .25
    trace = sum(dot(source, source) for pair in rng_rational_sources for source in pair)
    if trace > 2*Q(kappa):
        kappa = 1.
    if trace > 2*Q(kappa):
        raise ValueError("Known-answer cone is invalid")
    checks = 0
    for offset in (Q(1, 64), Q(-1, 128), Q(1, 2**50)):
        data = [(tuple(v + offset*c[0] if i == 1 else v for i, v in enumerate(c)),
                 tuple(v + offset*s[0] if i == 1 else v for i, v in enumerate(s)))
                for c, s in rng_rational_sources]
        bound = model_caps(rows, masses, qs, float(abs(offset)), kappa)
        for model, caps in zip(masses, bound["normalized_endpoint_change_upper"], strict=True):
            before = contractions(rng_rational_sources, model)
            after = contractions(data, model)
            for j in range(len(before)):
                if 2*abs(after[j]-before[j]) > Q(caps[j]):
                    raise ValueError("Loewner endpoint bound missed exact rational perturbation")
                checks += 1
    # Verify less conservative mixed gain for spread-out axes, independently.
    axes = np.full((1, 16), .25)
    result = model_caps(axes, [[1.]], [[1., 1., 1., 1.]], 2.**-28)
    v = result["normalized_endpoint_change_upper"][0]
    if not v[2] < v[0] or np.asarray(v).min() <= 0.:
        raise ValueError("Mixed trace/operator norm tightening was lost")
    return {"passed": True, "exact_rational_signed_endpoint_checks": checks,
            "phase_rays": len(phase), "cone_multiplier": kappa, "comparisons_include_mixed": True}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--kappa", type=float, default=1.)
    args = parser.parse_args()
    if args.chart:
        data = [np.load(args.chart / f"{k}.npy", allow_pickle=False) for k in ("axes", "masses", "q")]
        audit = model_caps(*data, args.epsilon, args.kappa)
    else:
        audit = known_answer()
    print(json.dumps(audit, indent=2, allow_nan=False))
