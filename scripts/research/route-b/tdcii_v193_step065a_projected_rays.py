#!/usr/bin/env python3
"""Certified all-source full and directional fourth endpoints in projected basis."""

from pathlib import Path
import argparse
import math
import runpy

import numpy as np

_CORE = runpy.run_path(str(Path("scripts/research/route-b")
    / "audit-tdcii-v193-step065a-endpoint-cholesky.py"))
_LOCAL = _CORE["LOCAL"]
(matmul, upper, up, down, gamma, require, digest, normalization,
 positive_sum, families_all, PHASES, BUDGET, TINY) = (
    _CORE[key] for key in (
        "matmul", "upper", "up", "down", "gamma", "require", "digest",
        "normalization", "positive_sum", "FAMILIES", "PHASES", "BUDGET", "TINY"))
FAMILIES = ("full", "direction")


def positive_dot(a, b):
    """Upward nonnegative dot products, including an additive underflow guard."""
    n = a.shape[1]
    return upper(matmul(a, b) + (4 * n) * TINY, 2 * n + 8)


def safe_norms(x):
    """Scale first so the norm includes tiny decoded entries."""
    n = x.shape[-1]
    peak = np.max(np.abs(x), axis=-1)
    scaled = x / np.where(peak > 0, peak, 1.)[..., None]
    norm2 = np.sum(scaled ** 2, axis=-1)
    return upper(np.sqrt(upper(norm2, 2 * n + 6)) * peak + 4 * TINY, 10)


def project_operator(rows, signed, radius):
    """Store enclosed row-times-operator entries and their positive envelopes."""
    n = rows.shape[1]
    product = matmul(rows, signed)
    arithmetic = upper(gamma(2 * n + 4) * positive_dot(np.abs(rows), np.abs(signed))
                       + (8 * n) * TINY, 8)
    spread = arithmetic if radius is None else upper(
        arithmetic + positive_dot(np.abs(rows), radius), 8)
    require(np.isfinite(product).all() and np.isfinite(spread).all(),
            "Projected operator or radius overflowed")
    return product, spread


def input_project(part, fast_operator):
    """Apply an enclosed operator to an enclosed sparse normalized source."""
    value, radius = part
    op, op_rad, abs_op = fast_operator
    n = value.shape[1]
    projected = matmul(value, op)
    arithmetic = upper(gamma(2 * n + 4) * positive_dot(np.abs(value), abs_op)
                       + (8 * n) * TINY, 8)
    spread = upper(arithmetic + positive_dot(radius, abs_op)
                   + positive_dot(upper(np.abs(value) + radius, 5), op_rad), 8)
    return projected, spread


def sparse_operator(precomputed, columns):
    op, radius = (np.ascontiguousarray(a[:, columns].T) for a in precomputed)
    return op, radius, np.abs(op)


def phase_project(parts, a, b, abs_extra):
    """Join projected cosine and sine at the frozen ray, then add chart error."""
    if a == 0.:
        mid, radius = parts[1]
    elif b == 0.:
        mid, radius = parts[0]
    else:
        c, ec = parts[0]
        s, es = parts[1]
        mid = c + b * s
        # b is a frozen +/-1, so only the addition rounds.
        radius = upper(ec + es + gamma(3) * np.abs(mid) + 8 * TINY, 12)
    return mid, upper(radius + abs_extra, 8)


def sparse_inverse_norm(inv, columns):
    """Cheapest of two norm upper bounds on the inverse restricted to support."""
    block = np.abs(inv[:, columns])
    one = np.max(positive_sum(block, 0))
    inf = np.max(positive_sum(block, 1))
    induced = upper(np.sqrt(upper(one * inf + 8 * TINY, 8)), 8)
    frob = safe_norms(safe_norms(block)[None, :])[0]
    return float(min(induced, frob))


def quartic_bounds(base, delta, alpha):
    """Signed midpoint and numerical radius, plus original positive fourth gap."""
    p, ep = base
    d, ed = delta
    ap = upper(np.abs(p) + ep, 8)
    ad = upper(np.abs(d) + ed, 8)
    require(np.max(ap, initial=0.) < 1e10 and np.max(ad, initial=0.) < 1e10,
            "Quartic scale outside the certified underflow guard")
    underflow_guard = math.ldexp(float(TINY), 220)
    strict = upper(alpha * _LOCAL["positive_quartic_gap"](ap, ad) + underflow_guard, 8)
    # Mean value theorem on the rectangular interval for (p,d). Difference
    # polynomial form avoids subtracting nearly equal quartics.
    pp = p * p
    dd = d * d
    midpoint = alpha * d * (4 * pp * p + 6 * d * pp + 4 * dd * p + dd * d)
    slope_p = upper(4 * ad * (3 * ap ** 2 + 3 * ap * ad + ad ** 2) + 16 * TINY, 16)
    slope_d = upper(4 * upper(ap + ad, 8) ** 3 + 16 * TINY, 12)
    error = upper(alpha * (slope_p * ep + slope_d * ed)
                  + gamma(48) * strict + underflow_guard, 12)
    require(np.isfinite(midpoint).all() and np.isfinite(error).all() and
            np.isfinite(strict).all(), "Nonfinite quartic data")
    return midpoint, error, strict


def compose(rows, inv, inv_rad, inv_rows, maps, metrics):
    """Compose projected operators and contractive-inverse error coefficients."""
    row_norms = safe_norms(rows)
    inverse_row_factor = upper(row_norms * inv_rad + 8 * TINY, 8)
    projected_row_factor = positive_dot(np.abs(rows), inv_rows[:, None])[:, 0]
    b_coeff = np.minimum(inverse_row_factor, projected_row_factor)
    operators = {"base": project_operator(rows, inv, None)}
    limits = {"base": b_coeff}
    for name, (u, radius) in maps.items():
        operators[name] = project_operator(rows, u, radius)
        m = metrics[name]
        rem = upper(m["nonlinear_action_operator_upper"] +
                    m["first_order_congruence_upper"] * inv_rad, 8)
        limits[name] = upper(row_norms * rem + 8 * TINY, 8)
    return operators, limits


def phase_rhs_action_bound(parts, a, b, support_norm):
    """Bound exact normalized inverse-action norm through the short support."""
    value, error = _LOCAL["phase_value"](parts, a, b)
    return upper(support_norm * safe_norms(upper(np.abs(value) + error, 8))
                 + 8 * TINY, 12)


def project_model(rows, axis_count, axes, probes, masses, families):
    model = []
    if "full" in families:
        model.append(("full", slice(0, axis_count), masses, masses))
    if "direction" in families:
        # Same frozen nonnegative fourth bin and matrix-product enclosure used
        # by the original all-coordinate runner.
        magnitude, radius = project_operator(probes, axes.T, None)
        powers = upper(upper(np.abs(magnitude.T) + radius.T, 8) ** 4 + 8 * TINY, 12)
        model.append(("direction", slice(axis_count, len(rows)),
                      positive_dot(masses, powers),
                      matmul(masses, magnitude.T ** 4)))
    return model


def block_sums(signed, radius, positive):
    midpoint = np.sum(signed, axis=0)
    magnitude = positive_sum(np.abs(signed), 0)
    error = upper(positive_sum(radius, 0) + gamma(len(signed) + 4) * magnitude
                  + (8 * len(signed)) * TINY, 8)
    return midpoint, error, positive_sum(positive, 0)


def total_sums(blocks):
    midpoints, radii, positives = (np.asarray(v) for v in zip(*blocks, strict=True))
    signed, radius, positive = block_sums(midpoints, radii, positives)
    return upper(np.abs(signed) + radius, 8), positive, signed


def projected_source_endpoints(source, manifest, names, axes, probes, masses, q,
                               scales, weights, inv, inv_radius, inv_rows, maps, metrics,
                               *, families=FAMILIES, progress=True):
    """Evaluate all four rays over all registered sources, in projected basis."""
    require(bool(families) and len(set(families)) == len(families) and
            set(families).issubset(FAMILIES), "Projection families changed")
    require(0. <= inv_radius < 1., "Inverse residual is not contractive")
    require(np.all(np.isfinite(scales)) and np.all(scales > 0.) and
            np.all(np.isfinite(weights)) and np.all(weights >= 0.),
            "Invalid frozen scale or weight")
    require(np.all(np.isfinite(q)) and np.all(q > 0.) and
            np.all(np.isfinite(masses)) and np.all(masses >= 0.),
            "Invalid frozen masses or denominators")
    roster_path = source / manifest["source_ids_file"]["file"]
    require(digest(roster_path) == manifest["source_ids_file"]["sha256"],
            "Frozen source roster changed")
    ids = np.load(roster_path, allow_pickle=False)
    seen = np.zeros(len(ids), dtype=bool)
    axis_count = len(axes) if "full" in families else 0
    rows = np.concatenate(([axes] if axis_count else [])
                          + ([probes] if "direction" in families else []), axis=0)
    model = project_model(rows, axis_count, axes, probes, masses, families)
    ops, limits = compose(rows, inv, inv_radius, inv_rows, maps, metrics)
    accumulated = {name: [] for name in maps}
    batches = manifest["coefficient_files"]
    require(len(batches) == 720 and len(ids) == 218547 and len(PHASES) == 4,
            "Incomplete frozen source or phase denominator")
    cached = {}
    for k, info in enumerate(batches):
        path = source / info["file"]
        require(digest(path) == info["sha256"], "Frozen coefficient bytes changed")
        with np.load(path, allow_pickle=False) as batch:
            indices, cols, c, s = (batch[name] for name in
                                   ("source_rows", "columns", "cosine", "sine"))
            require(len(indices) == info["count"] == len(np.unique(indices))
                    and len(indices) == len(batch["source_ids"])
                    and len(cols) == len(np.unique(cols))
                    and np.all((cols >= 0) & (cols < len(scales)))
                    and np.all((indices >= 0) & (indices < len(ids)))
                    and not seen[indices].any()
                    and np.array_equal(ids[indices], batch["source_ids"]),
                    "Frozen source identity or support changed")
            require(c.dtype.kind == "f" and s.dtype.kind == "f" and
                    c.shape == s.shape == (len(indices), len(cols)),
                    "Frozen source quadrature shape changed")
        seen[indices] = True
        band = info["band_index"]
        require(0 <= band < len(weights), "Source band is out of bounds")
        parts = normalization((c, s), scales[cols], math.sqrt(weights[band]))
        key = cols.tobytes()
        if key not in cached:
            cached[key] = upper(sparse_inverse_norm(inv, cols) /
                                down(1. - inv_radius), 8)
        support = cached[key]
        actions = {
            name: [input_project(part, local_op) for part in parts]
            for name, op in ops.items() for local_op in (sparse_operator(op, cols),)
        }
        for a, b, alpha in PHASES:
            white_norm = phase_rhs_action_bound(parts, a, b, support)
            base = phase_project(actions["base"], a, b,
                                 upper(white_norm[:, None] * limits["base"][None, :], 8))
            for name in maps:
                change = phase_project(actions[name], a, b,
                                       upper(white_norm[:, None] * limits[name][None, :], 8))
                accumulated[name].append(block_sums(*quartic_bounds(base, change, alpha)))
        if progress and (k + 1) % 180 == 0:
            print(k + 1, "/720 projected all-source phase batches", flush=True)
    require(seen.all() and all(len(v) == 2880 for v in accumulated.values()),
            "Missing source or phase ray")
    results = {}
    for name, blocks in accumulated.items():
        signed, positive, nominal = total_sums(blocks)
        endpoints = {label: {} for label in names}
        for family, part, mass, nominal_mass in model:
            j = families_all.index(family)
            interval_bound = positive_dot(mass, signed[part, None])[:, 0]
            triangle_bound = positive_dot(mass, positive[part, None])[:, 0]
            local = upper(2 * np.minimum(interval_bound, triangle_bound) / q[:, j], 12)
            positive_bound = upper(2 * triangle_bound / q[:, j], 12)
            nominal_change = -2 * matmul(nominal_mass, nominal[part, None])[:, 0] / q[:, j]
            for i, label in enumerate(names):
                endpoints[label][family] = {
                    "positive_q_lower": float(q[i, j]),
                    "conditional_whitening_upper_over_q_lower": float(local[i]),
                    "positive_triangle_only_upper_over_q_lower": float(positive_bound[i]),
                    "nominal_signed_q_minus_2c_change_over_q_lower": float(nominal_change[i]),
                    "whitening_allocation_passed": bool(local[i] <= BUDGET),
                }
        results[name] = {
            "source_count": int(seen.sum()),
            "coefficient_batch_count": len(batches),
            "phase_rays_each_source": len(PHASES),
            "signed_ray_projection_count": len(rows),
            "endpoints": endpoints,
        }
    return results


def known_answer(native):
    """Independently check all four phases and both endpoint families at 90 digits."""
    import mpmath as mp

    c = np.array([[.27, -.31, .0], [.223, -.1, .0], [-.1, .05, .0]])
    s = np.array([[.123, -.03, .0], [.19, .2, .0], [.31, .11, .0]])
    axes = np.array([[.5, -.5, .1], [.6, .8, .2]])
    probes = np.array([[.7, -.7, .2], [.1, .8, .5], [.15, .12, .65]])
    rows = np.concatenate((axes, probes))
    masses = np.array([[.25, .75], [.5, .2]])
    model = project_model(rows, len(axes), axes, probes, masses, FAMILIES)
    scale = np.array([.3, .9, 1.4])
    # Exact represented sqrt makes the matrix reference unambiguous.
    weight = .625
    cols = np.array([0, 1])
    cases = []
    for width in (1., 4e-6):
        lower = np.array([[1., 0., 0.], [.3, width, 0.], [-.125, .2, 1.25]])
        addition = 1e-18 * np.array([[6., -2., 3.], [-2., 5., 1.], [3., 1., 4.]])
        rounded = (lower @ lower.T) * (scale[:, None] * scale[None, :])
        factor = _CORE["DenseGaussian"](lower, scale)
        parts = _CORE["factor_product"](lower)
        starts = (rounded, addition, np.zeros_like(rounded))
        residual, radius = _CORE["OLD"]["compensated_residual"](native, starts, factor, *parts)
        residual, radius = _CORE["symmetrize"](residual, radius)
        inverse = _CORE["solve_triangular"](lower, np.eye(3), lower=True, check_finite=False)
        inverse_rows, inverse_bound = _CORE["inverse_residual"](lower, inverse)
        g, ge, stats = _CORE["congruence"](inverse, inverse_rows, inverse_bound, residual, radius)
        u, ue, metric = _CORE["make_operator"](inverse, g, ge, stats["certified_congruence_frobenius"])
        ops, limits = compose(rows, inverse, inverse_bound, inverse_rows, {"target": (u, ue)},
                              {"target": metric})
        normal = normalization((c[:, cols], s[:, cols]), scale[cols], weight)
        op_action = {}
        for name, op in ops.items():
            sparse = sparse_operator(op, cols)
            op_action[name] = [input_project(part, sparse) for part in normal]
        support = upper(sparse_inverse_norm(inverse, cols) / down(1. - inverse_bound), 8)
        actual = []
        actual_strict = []
        computed = []
        with mp.workdps(90):
            exact_lower = mp.matrix(lower.tolist())
            target = mp.cholesky(mp.matrix([
                [(mp.mpf(float(rounded[i, j])) + mp.mpf(float(addition[i, j]))) /
                 (mp.mpf(float(scale[i])) * mp.mpf(float(scale[j]))) for j in range(3)]
                for i in range(3)
            ]))
            c_mp = [mp.matrix([mp.mpf(float(x)) / mp.mpf(float(d)) * mp.mpf(weight)
                              for x, d in zip(row, scale, strict=True)]) for row in c]
            s_mp = [mp.matrix([mp.mpf(float(x)) / mp.mpf(float(d)) * mp.mpf(weight)
                              for x, d in zip(row, scale, strict=True)]) for row in s]
            rows_mp = mp.matrix(rows.tolist())
            for a, b, alpha in PHASES:
                size = phase_rhs_action_bound(normal, a, b, support)
                box = {key: phase_project(action, a, b, upper(size[:, None] *
                       limits[key][None, :], 8)) for key, action in op_action.items()}
                quartic = quartic_bounds(box["base"], box["target"], alpha)
                computed.append(block_sums(*quartic))
                for i, (x, y) in enumerate(zip(c_mp, s_mp, strict=True)):
                    rhs = a*x + b*y
                    before = rows_mp * mp.lu_solve(exact_lower, rhs)
                    after = rows_mp * mp.lu_solve(target, rhs)
                    actual.append([mp.mpf(alpha)*(u1**4-u0**4)
                                   for u0, u1 in zip(before, after, strict=True)])
                    actual_strict.append([abs(v) for v in actual[-1]])
                    for j, (u0, u1) in enumerate(zip(before, after, strict=True)):
                        require(abs(u0 - box["base"][0][i, j]) <= box["base"][1][i, j] and
                                abs(u1-u0-box["target"][0][i, j]) <= box["target"][1][i, j],
                                "High-precision projected component exceeds its interval")
                        require(abs(actual[-1][j] - quartic[0][i, j]) <= quartic[1][i, j],
                                "High-precision signed quartic exceeds its interval")
            signed, strict, _ = total_sums(computed)
            exact_signed = [sum(v) for v in zip(*actual, strict=True)]
            exact_strict = [sum(v) for v in zip(*actual_strict, strict=True)]
            require(all(abs(v) <= b for v, b in zip(exact_signed, signed, strict=True)) and
                    all(v <= b for v, b in zip(exact_strict, strict, strict=True)),
                    "High-precision summed rays exceed their intervals")
            for family, sl, mass, _ in model:
                model_target = (mp.matrix(masses.tolist()) if family == "full" else
                                mp.matrix(masses.tolist()) *
                                (mp.matrix(axes.tolist()) * mp.matrix(probes.tolist()).T)
                                .apply(lambda x: x**4))
                true = model_target * mp.matrix(exact_signed[sl])
                pred = positive_dot(mass, signed[sl, None])[:, 0]
                require(all(abs(z) <= bound for z, bound in zip(true, pred, strict=True)),
                        "High-precision family contraction exceeds its interval")
        cases.append({"balanced_factor_parameter": width, "rays": len(PHASES),
                      "exact_projected_components": 2*len(PHASES)*len(c)*len(rows),
                      "exact_signed_quartics": len(PHASES)*len(c)*len(rows),
                      "exact_family_contractions": len(FAMILIES)*len(masses),
                      "multiprecision_dps": 90})
    return {"passed": True, "synthetic_cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-answer", type=Path, required=True)
    args = parser.parse_args()
    native, _ = _CORE["PART"]["native_engine"](
        _CORE["S"] / "tdcii_cov_eft.c", args.known_answer.with_suffix(".dylib"))
    _CORE["write"](args.known_answer, known_answer(native))
