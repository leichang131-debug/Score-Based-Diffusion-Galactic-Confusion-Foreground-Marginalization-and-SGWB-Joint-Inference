#!/usr/bin/env python3
"""Independent directional fourth contractions on the frozen phase-reduced roster."""

from ctypes import CDLL, c_size_t
from hashlib import file_digest
from pathlib import Path
import math
import subprocess
import sys
from time import perf_counter

import numpy as np

TINY = np.nextafter(0., 1.)
U = np.finfo(np.float64).eps * .5
POLY_PAD = math.ldexp(float(TINY), 220)
PHASES = ((1, 0, .25), (1, 1, .0625), (0, 1, .25), (1, -1, .0625))
BUDGET = 2e-11


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def outward(x, ops=6):
    # x is formed from nonnegative quantities using at most the stated
    # number of binary64 rounded operations.
    return np.nextafter(x / (1. - ops * U), np.inf)


def twosum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def difference_map(a, b):
    """Return a tight signed interval a−b, retaining both limbs."""
    ah, al, ar = (np.asarray(x, dtype=np.float64) for x in a)
    bh, bl, br = (np.asarray(x, dtype=np.float64) for x in b)
    h, e = twosum(ah, -bh)
    l, f = twosum(al, -bl)
    h, g = twosum(h, l)
    l, d1 = twosum(e, f)
    l, d2 = twosum(l, g)
    h, l = twosum(h, l)
    radius = outward(ar + br + np.abs(d1) + np.abs(d2) + 8 * TINY, 10)
    require(all(np.isfinite(x).all() for x in (h, l, radius)),
            "Nonfinite signed solve-map difference")
    return h, l, radius


def compile_native(output, source=None):
    path = Path(source) if source is not None else Path(__file__).with_name("tdcii_direction_eft.c")
    output = Path(output)
    require(not output.exists(), "Do not overwrite an existing native contraction artifact")
    flags = ["-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    subprocess.run(["clang", *flags, str(path), "-o", str(output)], check=True)
    lib = CDLL(str(output.resolve()))
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.tdcii_direction_dot.argtypes = [c_size_t] * 3 + [pointer] * 8
    lib.tdcii_direction_dot.restype = None
    lib.tdcii_direction_divide.argtypes = [c_size_t] + [pointer] * 8
    lib.tdcii_direction_divide.restype = None
    return lib, {"c_source_sha256": digest(path), "binary_sha256": digest(output), "flags": flags}


def equilibrate(lib, supplied, scales, shape):
    # Triangular solve produces L^(-T) probe in the balanced chart.
    parts = tuple(np.asarray(x, dtype=np.float64, order="C") for x in supplied)
    require(len(parts) == 3 and all(x.shape == shape and np.isfinite(x).all() for x in parts)
            and np.all(parts[2] >= 0), "Invalid solve-map interval")
    divisor = np.ascontiguousarray(np.broadcast_to(scales[:, None], shape))
    require(np.all(divisor > 0) and np.isfinite(divisor).all(), "Invalid equilibration scale")
    out = tuple(np.empty_like(divisor) for _ in range(4))
    lib.tdcii_direction_divide(divisor.size, *parts, divisor, *out)
    require(all(np.isfinite(x).all() for x in out), "Nonfinite equilibrated solve map")
    return out


def support_rows(parts, cols):
    return tuple(np.ascontiguousarray(x[cols].T) for x in parts)


def project(lib, raw, rows):
    v = np.asarray(raw, dtype=np.float64, order="C")
    nd, nk = rows[0].shape
    require(v.ndim == 2 and v.shape[1] == nk and np.isfinite(v).all(),
            "Incorrect source support or floating payload")
    p, e, r = (np.empty((len(v), nd)) for _ in range(3))
    lib.tdcii_direction_dot(len(v), nk, nd, v, *rows, p, e, r)
    require(all(np.isfinite(x).all() for x in (p, e, r)) and np.all(e >= 0) and np.all(r >= 0),
            "Nonfinite native dot interval")
    return p, e, r


def mul(left, right):
    a, ea, ua = left
    b, eb, ub = right
    p = a * b
    er = outward(np.abs(a) * eb + np.abs(b) * ea + ea * eb + 2 * U * np.abs(p) + POLY_PAD, 14)
    rr = outward((np.abs(a) + ea) * ub + (np.abs(b) + eb) * ua + ua * ub + POLY_PAD, 14)
    return p, er, rr


def add(left, right):
    a, ea, ua = left
    b, eb, ub = right
    p, dropped = twosum(a, b)
    return p, outward(ea + eb + np.abs(dropped) + POLY_PAD), outward(ua + ub + POLY_PAD)


def exact(x):
    return x, np.zeros_like(x), np.zeros_like(x)


def scaled(a, constant):
    return mul(a, exact(np.asarray(constant)))


def energy(cosine, sine):
    return add(mul(cosine, cosine), mul(sine, sine))


def quartic(cosine, sine, step_c=None, step_s=None, weight=1.):
    for part in (cosine, sine, step_c, step_s):
        if part is not None:
            require(all(np.max(np.abs(x), initial=0.) < 1e10 for x in part),
                    "Directional amplitude exceeds the arithmetic underflow envelope")
    a = energy(cosine, sine)
    if step_c is None:
        fourth = mul(a, a)
    else:
        b = add(scaled(add(mul(cosine, step_c), mul(sine, step_s)), 2.),
                energy(step_c, step_s))
        fourth = mul(b, add(scaled(a, 2.), b))
    # For a decoded positive band weight w, (sqrt(w))^4 equals w^2.
    weighted_fourth = mul(fourth, mul(exact(np.asarray(weight)), exact(np.asarray(weight))))
    return scaled(weighted_fourth, .375)


def bound_sum(values):
    """Use a faithfully rounded compensated binary64 sum and guard four ulps."""
    one = np.asarray(values).reshape(-1)
    mid = math.fsum(one)
    guard = 4. * math.ulp(mid) + 16. * TINY
    return mid, guard


def aggregate(parts):
    mid, arith, uncertain = parts
    m, e, r = [], [], []
    for val, er, rad in zip(mid.T, arith.T, uncertain.T, strict=True):
        a, ar = bound_sum(val)
        b, br = bound_sum(er)
        c, cr = bound_sum(rad)
        m.append(a)
        e.append(float(outward(ar + b + br)))
        r.append(float(outward(c + cr)))
    return np.asarray(m), np.asarray(e), np.asarray(r)


def sum_batches(chunks):
    return aggregate(tuple(np.asarray(x) for x in zip(*chunks, strict=True)))


def model_projection(lib, axes, probes, masses):
    # Probe convention and all six nonnegative mass models are frozen.
    z = np.zeros(probes.shape, dtype=np.float64)
    projected = project(lib, axes, (np.ascontiguousarray(probes), z, z, z))
    squared = mul(projected, projected)
    a = mul(squared, squared)
    output = []
    for mass in masses:
        output.append(aggregate(mul(exact(mass[:, None]), a)))
    return tuple(np.asarray(p) for p in zip(*output, strict=True))


def signed_endpoint(x, model, q):
    y = scaled(mul(x, model), -2.)
    m, e, r = (float(v) for v in aggregate(tuple(w[:, None] for w in y)))
    total = float(outward(e + r))
    lo = float(np.nextafter(m - total, -np.inf))
    hi = float(np.nextafter(m + total, np.inf))
    upper = float(outward(max(abs(lo), abs(hi)) / q, 8))
    lower = float(np.nextafter((min(abs(lo), abs(hi)) if lo > 0. or hi < 0. else 0.) / q, -np.inf))
    initial_absolute = float(outward(e / q, 8))
    return {
        "signed_center": m, "arithmetic_radius": e, "input_map_radius": r,
        "absolute_endpoint_interval": [lo, hi], "q_lower": float(q),
        "upper_abs_over_q_lower": upper,
        "lower_abs_over_same_q_lower_diagnostic": max(0., lower),
        "contraction_arithmetic_upper_over_q_lower": initial_absolute,
        "passes_whitening_budget": upper <= BUDGET,
        "interval_contains_zero": lo <= 0. <= hi,
    }


def evaluate_direction(lib, source, manifest, scales, weights, axes, probes, masses, q,
                       baseline, increments, names, *, progress=True):
    """Evaluate frozen directions with baseline and signed two-limb increments."""
    source = Path(source)
    started = perf_counter()
    dims, nprobes = len(scales), len(probes)
    require(dims == 4740 and nprobes == 24 and axes.shape == (256, dims)
            and probes.shape == (nprobes, dims) and masses.shape == (6, 256)
            and len(q) == len(names) == 6 and len(set(names)) == 6
            and np.all(np.isfinite(axes)) and np.all(np.abs(axes) < 2.)
            and np.all(np.isfinite(probes)) and np.all(np.abs(probes) < 2.)
            and np.all(np.isfinite(masses)) and np.all(masses >= 0)
            and np.all(np.isfinite(q)) and np.all(np.asarray(q) > 0)
            and len(weights) == 7 and np.all(np.isfinite(weights)) and np.all(np.asarray(weights) >= 0),
            "Frozen 4740x24 model or weight chart changed")
    require(increments and "baseline" not in increments, "Missing signed increment or repeated variable")
    ids_in = manifest["source_ids_file"]
    roster_path = source / ids_in["file"]
    require(digest(roster_path) == ids_in["sha256"], "Frozen roster fingerprint changed")
    roster = np.load(roster_path, allow_pickle=False)
    batches = manifest["coefficient_files"]
    require(len(roster) == 218547 and len(batches) == 720, "Frozen source denominator changed")
    weights, scales = map(np.asarray, (weights, scales))
    keys = {"baseline": baseline, **increments}
    equilibrated = {key: equilibrate(lib, value, scales, (dims, nprobes)) for key, value in keys.items()}
    models = model_projection(lib, axes, probes, masses)
    sums = {key: [] for key in keys}
    seen = np.zeros(len(roster), dtype=bool)
    for k, item in enumerate(batches):
        path = source / item["file"]
        require(digest(path) == item["sha256"], "Coefficient payload changed")
        with np.load(path, allow_pickle=False) as data:
            rows, cols, ids = (data[name] for name in ("source_rows", "columns", "source_ids"))
            cosine, sine = (data[name] for name in ("cosine", "sine"))
        require(len(rows) == len(ids) == len(np.unique(rows)) == item["count"]
                and np.all((rows >= 0) & (rows < len(roster))) and not np.any(seen[rows])
                and np.array_equal(ids, roster[rows]) and len(cols) == len(np.unique(cols))
                and np.all((cols >= 0) & (cols < dims))
                and cosine.dtype == sine.dtype == np.float64
                and cosine.shape == sine.shape == (len(rows), len(cols)), "Frozen cohort or support changed")
        seen[rows] = True
        band = item["band_index"]
        require(0 <= band < len(weights), "Unknown frozen band")
        ops = {key: support_rows(x, cols) for key, x in equilibrated.items()}
        base = tuple(project(lib, values, ops["baseline"]) for values in (cosine, sine))
        sums["baseline"].append(aggregate(quartic(*base, weight=weights[band])))
        for key in increments:
            step = tuple(project(lib, values, ops[key]) for values in (cosine, sine))
            sums[key].append(aggregate(quartic(*base, *step, weight=weights[band])))
        if progress and (k + 1) % 180 == 0:
            print(f"{k+1}/720 independent directional contraction batches", flush=True)
    require(seen.all() and all(len(x) == len(batches) for x in sums.values()),
            "Source traversal omitted a batch or source")
    result = {}
    for key, contributions in sums.items():
        projection = sum_batches(contributions)
        result[key] = {
            "endpoints": {name: signed_endpoint(projection, tuple(p[j] for p in models), q[j])
                          for j, name in enumerate(names)},
            "per_projection": {label: values.tolist() for label, values in
                              zip(("midpoint", "arithmetic_radius", "input_map_radius"), projection, strict=True)},
        }
    return {
        "source_count": int(seen.sum()), "coefficient_batches": len(batches),
        "phase_rays_each_source": len(PHASES),
        "independent_probe_count": nprobes, "directional_endpoint_count": len(names),
        "calculation": "For each decoded source use 3/8*(c^2+s^2)^2 with the same four rays. "
                       "Signed differences use b*(2a+b). Input map and arithmetic radii are propagated separately.",
        "stages": result, "wall_seconds": perf_counter()-started,
    }


def known_answer(lib):
    """Independently verify exact rational four-ray contractions and signed changes."""
    from fractions import Fraction as Q

    columns = np.asarray([0, 2])
    scale = np.asarray([.3, .9, 1.4])
    c = np.asarray([[.25, -.31], [.223, -.1], [-.1, .05], [1e-24, -1e-25]])
    s = np.asarray([[.123, -.03], [.19, .2], [.31, .11], [-.3e-24, 1e-25]])
    steps = np.asarray([[.75, .004], [.48, -.66], [-.37, 1.51]]) * 1e-13
    base_hi = np.asarray([[.75, .004], [.48, -.66], [-.4, 1.5]])
    base_lo = steps / (2. ** 30)
    zero = np.zeros_like(base_hi)
    raw_baseline = (base_hi, base_lo, zero)
    raw_change = (steps, -base_lo * .2, zero)
    delta_r = np.abs(steps) * .001
    raw_radius = steps, -base_lo * .2, delta_r
    mps = [.391, 1.79]
    frozen_mass = (np.asarray(mps), np.zeros(2), np.zeros(2))
    weight = .543
    dec = lambda z: Q(float(z))

    scale_a = np.ascontiguousarray(np.broadcast_to(scale[:, None], base_hi.shape))
    exact_count = 0
    for target in (raw_baseline, raw_change, raw_radius):
        eq = equilibrate(lib, target, scale, base_hi.shape)
        for i in range(len(scale)):
            for j in range(2):
                exact = (dec(target[0][i, j]) + dec(target[1][i, j])) / dec(scale_a[i, j])
                error = abs(exact - dec(eq[0][i, j]) - dec(eq[1][i, j]))
                require(error <= dec(eq[2][i, j])
                        and dec(eq[3][i, j]) >= dec(target[2][i, j]) / dec(scale_a[i, j]),
                        "Exact scale escaped")
                exact_count += 1

    def exact_dot(values, direction, maps, signs=False):
        return sum(dec(w) * (dec(maps[0][i, direction]) + dec(maps[1][i, direction])
                             + (dec(maps[2][i, direction]) if signs and i == 0 else -dec(maps[2][i, direction])
                                if signs else 0)) / dec(scale[i])
                   for w, i in zip(values, columns, strict=True))

    b, d = (support_rows(equilibrate(lib, m, scale, base_hi.shape), columns)
            for m in (raw_baseline, raw_radius))
    cb, sb = (project(lib, x, b) for x in (c, s))
    cd, sd = (project(lib, x, d) for x in (c, s))
    ref = [Q(0), Q(0)]
    ref_exact = [Q(0), Q(0)]
    raw = quartic(cb, sb, cd, sd, weight)
    checks = 0
    for i in range(len(c)):
        for p in range(2):
            x, y = exact_dot(c[i], p, raw_baseline), exact_dot(s[i], p, raw_baseline)
            dx, dy = exact_dot(c[i], p, raw_radius, True), exact_dot(s[i], p, raw_radius, True)
            d0x, d0y = exact_dot(c[i], p, raw_change), exact_dot(s[i], p, raw_change)
            for x0, term in ((x, cb), (y, sb), (d0x, cd), (d0y, sd)):
                require(abs(x0 - dec(term[0][i, p])) <= dec(term[1][i, p]),
                        "Exact dot escaped the arithmetic-only interval")
                checks += 1
            exact_delta = sum(dec(w) * ((a*(x+dx)+b*(y+dy))**4 - (a*x+b*y)**4)
                              for a,b,w in PHASES) * dec(weight)**2
            exact_no_input = sum(dec(w) * ((a*(x+d0x)+b*(y+d0y))**4 - (a*x+b*y)**4)
                                 for a,b,w in PHASES) * dec(weight)**2
            require(abs(exact_delta - dec(raw[0][i, p])) <= dec(raw[1][i, p]) + dec(raw[2][i, p])
                    and abs(exact_no_input - dec(raw[0][i, p])) <= dec(raw[1][i, p]),
                    "Exact four-ray score escaped its enrolled margin")
            checks += 2
            ref[p] += exact_delta
            ref_exact[p] += exact_no_input

    measured = signed_endpoint(aggregate(raw), frozen_mass, 1.)
    true_w_input = -2 * sum(dec(m) * z for m,z in zip(mps, ref, strict=True))
    true_without = -2 * sum(dec(m) * z for m,z in zip(mps, ref_exact, strict=True))
    lo, hi = map(dec, measured["absolute_endpoint_interval"])
    require(lo <= true_w_input <= hi
            and abs(true_without-dec(measured["signed_center"])) <= dec(measured["arithmetic_radius"]),
            "Exact signed model contraction escaped")
    reform = difference_map(raw_baseline, raw_radius)
    for i in range(3):
        for j in range(2):
            # The map represents the already-rounded decoded low limb exactly.
            truth = dec(base_hi[i,j]) + dec(base_lo[i,j]) - dec(raw_radius[0][i,j]) - dec(raw_radius[1][i,j])
            require(abs(truth-dec(reform[0][i,j])-dec(reform[1][i,j])) <= dec(reform[2][i,j]),
                    "Difference of two double-limb maps escaped the enclosure")
    return {
        "passed": True, "exact_scale_and_input_radius_checks": exact_count,
        "exact_rational_four_ray_and_dot_checks": checks,
        "signed_model_checks": 2, "exact_double_limb_difference_checks": 6,
        "small_amplitude_and_near_cancellation_fixture": True,
    }
