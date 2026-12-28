"""All-source phase-ray envelopes for diagonal and strict mixed contractions.

Apply the signed maps once to each source's cosine and sine quadratures.
Analytically sum an enclosure over the original four rays by their exact
fourth-moment identity and Hölder, with separate enclosures for each channel.
"""

import math

import numpy as np


def _norm(core, array):
    """Outward row norm, including a guard for subnormal squared components."""
    guard = math.sqrt(array.shape[-1] * core["TINY"]) * 4
    return core["upper"](core["norm"](array) + guard, 6)


def _magnitudes_squared(core, values, radius):
    """Enclose squares of the norm of the two cosine/sine output bounds."""
    up = core["upper"]
    count = len(values) // 2
    upper = up(np.abs(values) + radius, 6)
    return up(upper[:count] ** 2 + upper[count:] ** 2 + 8 * core["TINY"], 9)


def _quartic_sum(core, base_squared, step_squared):
    """Bound the positive quartic gap over the four registered phase rays."""
    up = core["upper"]
    p, d = (up(np.sqrt(squared), 5) for squared in (base_squared, step_squared))
    return up(.375 * core["LOCAL"]["positive_quartic_gap"](p, d)
              + 64 * core["TINY"], 16)


def _actions(core, c_and_s, cols, inv, inv_radius, inv_rows, maps, metrics):
    """Per-coordinate bounds from each measured signed quadrature action."""
    up, gamma, matmul, tiny = (core[x] for x in ("upper", "gamma", "matmul", "TINY"))
    rhs = np.concatenate([part[0] for part in c_and_s], axis=0)
    error = np.concatenate([part[1] for part in c_and_s], axis=0)
    ncols = len(cols)
    slack = 32 * ncols * tiny
    rhs_norm, error_norm = _norm(core, rhs), _norm(core, error)
    rhs_round = up(error_norm + gamma(2 * ncols + 4) * rhs_norm, 8)
    rhs_limit = up(rhs_norm + error_norm, 5)

    inv_support = np.ascontiguousarray(inv[:, cols])
    result = matmul(rhs, inv_support.T)
    radius = up(rhs_round[:, None] * _norm(core, inv_support)[None, :] + slack, 10)
    true_white_norm = up((_norm(core, result) + _norm(core, radius))
                         / core["down"](1. - inv_radius), 12)
    radius = up(radius + true_white_norm[:, None] * inv_rows[None, :], 8)
    base_squared = _magnitudes_squared(core, result, radius)
    del result, radius, inv_support

    for name, (step_map, step_error) in maps.items():
        m = metrics[name]
        support = np.ascontiguousarray(step_map[:, cols])
        support_error_norm = _norm(core, np.ascontiguousarray(step_error[:, cols]))
        result = matmul(rhs, support.T)
        remainder = up(m["nonlinear_action_operator_upper"]
                       + m["first_order_congruence_upper"] * inv_radius, 8)
        radius = up(rhs_round[:, None] * _norm(core, support)[None, :]
                    + rhs_limit[:, None] * support_error_norm[None, :]
                    + true_white_norm[:, None] * remainder + slack, 14)
        yield name, base_squared, _magnitudes_squared(core, result, radius)


def _coordinate_terms(core, base, step, weighted_base, masses, geometry):
    """Contract nonnegative ray gaps with the frozen model geometry."""
    up, matmul = (core[x] for x in ("upper", "matmul"))
    sum_positive = core["positive_sum"]
    ncols = base.shape[1]
    axis_squared = geometry["axes_sq"]
    diagonal_gaps = sum_positive(_quartic_sum(core, base, step), 0)
    diagonal = up(matmul(geometry["diag_model_upper"], diagonal_gaps[:, None])[:, 0],
                  2 * ncols + 8)
    weighted_step = up(matmul(step, axis_squared.T) + 8 * ncols * core["TINY"],
                       2 * ncols + 10)
    aggregate_gaps = sum_positive(_quartic_sum(core, weighted_base, weighted_step), 0)
    aggregate = up(matmul(masses, aggregate_gaps[:, None])[:, 0], 2 * len(axis_squared) + 8)
    mixed = up(.5 * (aggregate + diagonal), 8)
    return np.stack((diagonal, mixed), axis=1)


def coordinate_batch(core, c_and_s, cols, inv, inv_radius, inv_rows, maps, metrics, masses, geometry):
    """Return unnormalized upper bounds and the maximum change for one batch."""
    up, matmul, tiny = (core[x] for x in ("upper", "matmul", "TINY"))
    n = len(inv)
    result = {}
    weighted_base = None
    for name, base, step in _actions(core, c_and_s, cols, inv, inv_radius, inv_rows, maps, metrics):
        if weighted_base is None:
            weighted_base = up(matmul(base, geometry["axes_sq"].T) + 8 * n * tiny,
                               2 * n + 10)
        endpoints = _coordinate_terms(core, base, step, weighted_base, masses, geometry)
        peak = float(np.max(up(np.sqrt(up(2 * step, 5)), 5)))
        result[name] = endpoints, peak
    return result


def coordinate_source_endpoints(core, source, manifest, names, axes, probes, masses, q, scales,
                                weights, inv, inv_radius, inv_rows, maps, metrics):
    """Full-roster replay with the original coordinate endpoint normalizers."""
    expected_phases = ((1., 0., .25), (1., 1., .0625), (0., 1., .25), (1., -1., .0625))
    require, digest = core["require"], core["digest"]
    require(tuple(core["PHASES"]) == expected_phases, "Frozen phase quadrature changed")
    roster_path = source / manifest["source_ids_file"]["file"]
    require(digest(roster_path) == manifest["source_ids_file"]["sha256"], "Frozen source roster changed")
    ids = np.load(roster_path, allow_pickle=False)
    seen = np.zeros(len(ids), dtype=bool)
    geometry = core["LOCAL"]["model_geometry"](axes, probes, masses)
    require(len(manifest["coefficient_files"]) == 720 and len(ids) == 218_547,
            "Incomplete frozen source denominator")
    sums = {name: [] for name in maps}
    max_coord = {name: 0. for name in maps}
    for k, info in enumerate(manifest["coefficient_files"]):
        path = source / info["file"]
        require(digest(path) == info["sha256"], "Frozen coefficient bytes changed")
        with np.load(path, allow_pickle=False) as batch:
            rows, cols, c, s = (batch[name] for name in ("source_rows", "columns", "cosine", "sine"))
            require(len(rows) == info["count"] == len(np.unique(rows)) == len(batch["source_ids"])
                    and len(cols) == len(np.unique(cols)) and np.all((cols >= 0) & (cols < len(scales)))
                    and np.all((rows >= 0) & (rows < len(ids))) and not seen[rows].any()
                    and np.array_equal(ids[rows], batch["source_ids"])
                    and c.dtype.kind == s.dtype.kind == "f"
                    and c.shape == s.shape == (len(rows), len(cols))
                    and np.isfinite(c).all() and np.isfinite(s).all(), "Frozen source support changed")
        seen[rows] = True
        band = info["band_index"]
        require(0 <= band < len(weights), "Source band is out of bounds")
        parts = core["normalization"]((c, s), scales[cols], math.sqrt(weights[band]))
        results = coordinate_batch(core, parts, cols, inv, inv_radius, inv_rows, maps, metrics, masses, geometry)
        for name, (values, peak) in results.items():
            sums[name].append(values)
            max_coord[name] = max(max_coord[name], peak)
        if (k + 1) % 90 == 0:
            print(k + 1, "/720 coordinate ray batches", flush=True)
    require(seen.all() and len(ids) == 218_547 and all(len(v) == 720 for v in sums.values()),
            "Incomplete coordinate source denominator")
    output = {}
    for name, chunks in sums.items():
        scaled = core["upper"](2 * core["positive_sum"](np.asarray(chunks), 0) / q[:, 2:4], 12)
        output[name] = {
            "maximum_per_source_whitening_coordinate_absolute_upper": max_coord[name],
            "coefficient_batch_count": len(chunks),
            "source_count": len(ids),
            "phase_rays_each_source": len(expected_phases),
            "endpoints": {
                label: {
                    family: {
                        "positive_q_lower": float(q[i, j + 2]),
                        "conditional_whitening_upper_over_q_lower": float(scaled[i, j]),
                        "whitening_allocation_passed": bool(scaled[i, j] <= core["BUDGET"]),
                    }
                    for j, family in enumerate(("diagonal", "mixed"))
                }
                for i, label in enumerate(names)
            },
        }
    return output


def known_answer(core, native):
    """Exercise both output families on actual finite rays independently."""
    from fractions import Fraction

    import mpmath as mp
    from scipy.linalg import solve_triangular

    phases = ((1, 0, Fraction(1, 4)), (1, 1, Fraction(1, 16)),
              (0, 1, Fraction(1, 4)), (1, -1, Fraction(1, 16)))
    for c, s in ((Fraction(3, 7), Fraction(1, 11)), (Fraction(1, 9), Fraction(0))):
        quartic = sum(alpha * (a * c + b * s) ** 4 for a, b, alpha in phases)
        core["require"](quartic == Fraction(3, 8) * (c * c + s * s) ** 2,
                        "The scalar phase identity changed")

    cases = []
    cols = np.array([0, 2])
    c = np.array([[.7, 1.3], [-1., .02]])
    s = np.array([[-.4, .5], [.23, -.61]])
    axes = np.array([[1., 0., 0.], [.6, .8, 0.], [.3, -.4, .5]])
    probes = np.eye(3)
    masses = np.array([[.25, .75, .4], [.5, .2, .6]])
    geometry = core["LOCAL"]["model_geometry"](axes, probes, masses)
    for width in (1., 4e-6):
        L = np.array([[1., 0., 0.], [.3, width, 0.], [-.125, .2, 1.25]])
        scales = np.array([.3, .9, 1.4])
        weight = .75
        normal = core["normalization"]((c, s), scales[cols], weight)
        rounded = (L @ L.T) * (scales[:, None] * scales[None, :])
        tiny_diff = np.array([[6., -2., 3.], [-2., 5., 1.], [3., 1., 4.]]) * 1e-17
        operands = {"factor_only": (rounded, np.zeros_like(rounded), np.zeros_like(rounded)),
                    "combined": (rounded, tiny_diff, np.zeros_like(rounded))}
        hi, lo, e = core["factor_product"](L)
        inv = solve_triangular(L, np.eye(len(L)), lower=True, check_finite=False)
        inv_rows, inv_radius = core["inverse_residual"](L, inv)
        maps, props = {}, {}
        fac = core["DenseGaussian"](L, scales)
        for name, terms in operands.items():
            a, b = core["OLD"]["compensated_residual"](native, terms, fac, hi, lo, e)
            a, b = core["symmetrize"](a, b)
            g, radius, stats = core["congruence"](inv, inv_rows, inv_radius, a, b)
            left, right, metrics = core["make_operator"](inv, g, radius, stats["certified_congruence_frobenius"])
            maps[name], props[name] = (left, right), metrics
        estimates = coordinate_batch(core, normal, cols, inv, inv_radius, inv_rows, maps, props,
                                     masses, geometry)
        with mp.workdps(90):
            as_mp = lambda x: mp.mpf(float(x))
            model = [[as_mp(v) for v in row] for row in axes]
            weights = [[as_mp(v) for v in row] for row in masses]
            l_exact = mp.matrix(L.tolist())
            diag = [as_mp(x) for x in scales]
            for name, terms in operands.items():
                cov = mp.matrix([[
                    sum(as_mp(part[i, j]) for part in terms) / (diag[i] * diag[j])
                    for j in range(3)] for i in range(3)])
                ch = mp.cholesky(cov)
                actual = [[mp.mpf(0), mp.mpf(0)] for _ in masses]
                for ci, si in zip(c, s, strict=True):
                    for a, b, rational_weight in phases:
                        coeff = mp.matrix(3, 1)
                        for i, j in enumerate(cols):
                            coeff[int(j)] = (a * as_mp(ci[i]) + b * as_mp(si[i])) * as_mp(weight) / diag[j]
                        old = mp.lu_solve(l_exact, coeff)
                        new = mp.lu_solve(ch, coeff)
                        core["require"](max(abs(new[i] - old[i]) for i in range(3)) <= as_mp(estimates[name][1]),
                                        "Whitening change escaped the coordinate maximum")
                        alpha = mp.mpf(rational_weight.numerator) / rational_weight.denominator
                        for k, row in enumerate(weights):
                            d = sum(sum(m * m_col[i] ** 4 for m, m_col in zip(row, model, strict=True))
                                    * abs(new[i] ** 4 - old[i] ** 4) for i in range(3))
                            m = sum(sum(w * m_col[i] ** 2 * m_col[j] ** 2
                                        for w, m_col in zip(row, model, strict=True))
                                    * abs(new[i] ** 2 * new[j] ** 2 - old[i] ** 2 * old[j] ** 2)
                                    for i in range(3) for j in range(i + 1, 3))
                            actual[k][0] += alpha * d
                            actual[k][1] += alpha * m
                core["require"](all(actual[i][j] <= as_mp(estimates[name][0][i, j])
                                    for i in range(len(masses)) for j in range(2)),
                                "Exact ray contractions escaped the coordinate endpoint enclosure")
        cases.append({"balanced_factor_parameter": width, "phase_rays_per_source": 4,
                      "sources": len(c), "covariance_targets": len(operands),
                      "coordinate_maximum_checks": len(c) * 4 * len(operands),
                      "endpoint_upper_checks": len(masses) * 2 * len(operands),
                      "multiprecision_dps": 90})
    return {"passed": True, "exact_rational_phase_identities": 2, "cases": cases}
