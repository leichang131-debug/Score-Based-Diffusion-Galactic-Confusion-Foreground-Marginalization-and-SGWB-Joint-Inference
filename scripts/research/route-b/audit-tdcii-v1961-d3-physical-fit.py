#!/usr/bin/env python3
"""Independently verify physical D3 predictions and their fixed-axis moment bounds."""

import argparse
from datetime import datetime
from fractions import Fraction
from hashlib import file_digest, sha256
import json
import math
import runpy
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit


ADMISSION = Path("results/research/route-b/v1961-d3-admission")
RUN = Path("results/research/route-b/v1961-d3-physical-fit")
PROTOCOL = Path("configs/research/route-b/v1961-d3-physical-fit/protocol.json")
AXES = 256
RANK = 128
DIMENSION = 4740
CAP = Fraction(97, 100) ** 4
FLOOR = Fraction(1, 10**12)
ARM_NAMES = ("baseline", "candidate")
ROLES = ("fit", "selection", "independent_retest")
METRICS = ("excess", "undershoot")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def array_sha(array):
    return sha256(np.asarray(array, dtype="<f8", order="C").tobytes()).hexdigest()


def exact(value):
    return Fraction(float(value))


def exact_vector(values):
    return [exact(value) for value in values]


def dot(left, right):
    return sum((x * y for x, y in zip(left, right, strict=True)), Fraction())


def enclosure(low, high):
    return [outward(low, False), outward(high, True)]


def outward(value, upper):
    rounded = float(value)
    dyadic = exact(rounded)
    if (upper and dyadic < value) or (not upper and dyadic > value):
        rounded = math.nextafter(rounded, math.inf if upper else -math.inf)
    return rounded


def mean(values):
    return sum(values, Fraction()) / len(values)


def mean_interval(intervals):
    low, high = zip(*intervals, strict=True)
    return mean(low), mean(high)


def checked_vector(array, size, label, nonnegative=True):
    array = np.asarray(array)
    require(array.shape == (size,) and array.dtype == np.float64 and np.isfinite(array).all(),
            f"Malformed {label}")
    if nonnegative:
        require((array >= 0).all(), f"Negative {label}")
    return array


def label_parts(pack):
    point = checked_vector(pack["phase"], AXES, "phase labels")
    rays = checked_vector(pack["four_ray"], AXES, "four-ray labels")
    point_parts = [checked_vector(pack[name], AXES, name)
                   for name in ("phase_arithmetic_radius", "phase_white_radius")]
    ray_arithmetic = checked_vector(pack["four_ray_arithmetic_radius"], AXES, "four-ray arithmetic radius")
    require(all(abs(x - y) <= a + b for x, y, a, b in zip(
        exact_vector(point), exact_vector(rays), exact_vector(point_parts[0]), exact_vector(ray_arithmetic),
        strict=True)), "The admission phase and four-ray arithmetic bounds separate")
    b = exact_vector(point)
    br = [a + c for a, c in zip(*map(exact_vector, point_parts), strict=True)]
    require(all(value > radius for value, radius in zip(b, br, strict=True)), "Unresolved admission label")
    return b, br


def load_center(row, signed, protocol):
    center = row["id"]
    name = ADMISSION / "axes" / f"{center}-axes.npz"
    source_receipt = name.with_suffix(".json")
    value = read(source_receipt)
    require(value["center"] == row and digest(source_receipt) == signed["axis_receipt_sha256"]
            and digest(name) == value["payload_sha256"] == signed["axis_file_sha256"]
            and value["axis_count"] == AXES and value["axes_passed"] == AXES
            and value["axes_payload_sha256"] == protocol["axes_payload_sha256"],
            f"Uncertified coordinates for {center}")
    with np.load(name, allow_pickle=False) as data:
        directory = dict(data)
    return directory


def arrays(pack):
    b, br = label_parts(pack)
    gram, radius = pack["gram"], pack["gram_radius"]
    for value in (gram, radius):
        require(value.dtype == np.float64 and value.shape == (AXES, AXES) and np.isfinite(value).all()
                and (value >= 0).all() and np.array_equal(value, value.T), "Invalid Gram or Gram enclosure")
    g, gr = ([exact_vector(row) for row in each] for each in (gram, radius))
    return g, gr, b, br


def projected(g, gr, m, b, br):
    gm = [dot(row, m) for row in g]
    grm = [dot(row, m) for row in gr]
    # True G is a symmetric Gram of fourth tensor-power axes, hence PSD.
    mid = dot(m, gm) - 2 * dot(m, b)
    e = dot(m, grm) + 2 * dot(m, br)
    return gm, grm, (mid - e, mid + e), mid


def weak_errors(ranges, b, br, weak):
    target_lo = sum((b[i] - br[i])**2 for i in weak)
    target_hi = sum((b[i] + br[i])**2 for i in weak)
    denominator = max(FLOOR, target_lo), max(FLOOR, target_hi)
    excess = [Fraction(), Fraction()]
    under = [Fraction(), Fraction()]
    for i in weak:
        lo, hi = ranges[i]
        excess[0] += max(0, lo)**2
        excess[1] += max(0, hi)**2
        under[0] += max(0, -hi)**2
        under[1] += max(0, -lo)**2
    return {"excess": (excess[0] / denominator[1], excess[1] / denominator[0]),
            "undershoot": (under[0] / denominator[1], under[1] / denominator[0])}


def reference_norm_bounds(g, gr, b, br):
    # For the tensor-analysis map A, ||b||² <= ||AA^T|| ||K_P||².
    # Foreground covariance dominance and the rank-two source cumulant give
    # ||K_P||² <= 4.5 * dimension without assembling a dimension**4 array.
    numerator = sum((v-r)**2 for v, r in zip(b, br, strict=True))
    denominator = max(sum(gg, Fraction()) + sum(rr, Fraction())
                      for gg, rr in zip(g, gr, strict=True))
    lo, hi = numerator / denominator, Fraction(9, 2) * DIMENSION
    require(0 < lo <= hi, "Physical fourth-tensor norm bounds contradict the admitted covariance")
    return lo, hi


def physical_metrics(g, gr, b, br, m, weak):
    gm, grm, delta, mid = projected(g, gr, m, b, br)
    residual = [(q-x-u-r, q-x+u+r) for q, x, u, r in zip(gm, b, grm, br, strict=True)]
    return {**weak_errors(residual, b, br, weak), "full_tensor_delta_vs_D": delta}, mid


def verify_caps(m, first_group):
    p = exact(first_group)
    require(0 <= p <= 1 and len(m) == AXES, "Infeasible axis count or first group probability")
    for index, mass in enumerate(m):
        require(0 <= mass <= CAP * (p if index < RANK else 1 - p), f"Axis {index} exceeds its group cap")


def feasible_bounds(proof, g, gr, b, br):
    m = exact_vector(checked_vector(proof["m"], AXES, "center witness mass"))
    verify_caps(m, proof["pi_group0"])
    gm, grm, delta, _ = projected(g, gr, m, b, br)
    # Minimize the midpoint tangent analytically over the common group weights.
    gradient = [2 * (x - y) for x, y in zip(gm, b, strict=True)]
    gradient_rad = [2 * (x + y) for x, y in zip(grm, br, strict=True)]
    linear = CAP * min(sum(min(0, p) for p in gradient[:RANK]),
                       sum(min(0, p) for p in gradient[RANK:]))
    lower = (delta[0] - dot(gradient, m) + linear
             - dot(gradient_rad, [max(x, CAP - x) for x in m]))
    reported_lo, reported_hi = exact(proof["lower"]), exact(proof["upper"])
    require(reported_lo <= lower <= delta[1] <= reported_hi, "Center optimum bounds escape independent certificate")
    return lower, delta[1], m


def load_model_states(receipts, results, expected_names, expected_width):
    require(set(receipts) == expected_names, "Incomplete model checkpoint scope")
    loaded = {}
    for key, meta in receipts.items():
        path = results / meta["file"]
        require(path.resolve().is_relative_to(results.resolve()) and digest(path) == meta["sha256"],
                f"Unreadable or altered EMA state {key}")
        with np.load(path, allow_pickle=False) as data:
            loaded[key] = {name: data[name] for name in
                           ("hidden_in", "hidden_bias", "hidden_out", "output_bias")}
            if "axis_shape" in data:
                require(tuple(data["axis_shape"]) == (2, RANK, DIMENSION), f"Head {key} changed the fixed frame")
            if "seed" in data:
                require(int(data["seed"]) == int(key.rsplit("_", 1)[1]), f"Head {key} changed its seed")
        payload = loaded[key]
        width = payload["hidden_bias"].size
        require(width == expected_width, f"Head {key} changed width")
        shapes = [(10, width), (width,), (width, AXES + 2), (AXES + 2,)]
        for value, shape in zip(payload.values(), shapes, strict=True):
            require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
                    f"Head {key} is not the shared conditioned amplitude layout")
    return loaded


def replay_forward(theta, state, prior, lam, cap):
    normalized = 2 * (theta - prior[:, 0]) / np.ptp(prior, axis=1) - 1
    hidden = np.tanh(normalized @ state["hidden_in"] + state["hidden_bias"])
    out = state["output_bias"] + hidden @ state["hidden_out"]
    weights = np.exp(out[:2] - np.max(out[:2]))
    weights /= weights.sum()
    delta = np.nextafter(cap, 0.0) * expit(out[2:]).reshape(2, RANK)**0.25
    return weights, delta, (2 * lam * weights[:, None] * delta**4).ravel()


def audit_model(entry, state, theta, prior, lam, cap):
    weight = checked_vector(entry["group_weights"], 2, "group weights")
    delta = np.asarray(entry["delta"], dtype=float)
    mass = checked_vector(entry["mass"], AXES, "reported mass")
    require(delta.shape == (2, RANK) and np.isfinite(delta).all() and (delta > 0).all()
            and (delta < cap).all() and abs(weight.sum()-1) <= 1e-10,
            "Invalid fitted displacement or mixture weights")
    replay = replay_forward(theta, state, prior, lam, cap)
    for claimed, independently_computed in zip((weight, delta, mass), replay, strict=True):
        require(np.allclose(claimed, independently_computed, rtol=5e-13, atol=2e-15),
                "Archived model prediction does not replay from the locked shared head")
    m = exact_vector(mass)
    verify_caps(m, weight[0])
    return m


def load_diagnostics(protocol, results, files, roles):
    panel = results / "panel"
    lock_path = panel / "preparation-lock.json"
    lock = read(lock_path)
    probe_path = panel / "probes.npy"
    probe_cfg = protocol["diagnostic_probes"]
    require(lock["plan_sha256"] == digest(files["protocol"]) and lock["panel_roles"] == protocol["role_centers"]
            and lock["probe_frame_file_sha256"] == digest(probe_path)
            and lock["probe_seed"] == probe_cfg["seed"], "Changed diagnostic probe registration")
    probes = np.load(probe_path, allow_pickle=False)
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence(probe_cfg["seed"]))).standard_normal(
        (probe_cfg["count"], probe_cfg["dimension"]))
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    require(np.array_equal(probes, expected) and array_sha(probes) == lock["probe_frame_array_sha256"],
            "Probe source key or normalization differs from the frozen recipe")
    frame = Path("results/research/route-b/v193-step064/frames.npz")
    require(digest(frame) == protocol["provenance"][str(frame)], "Changed original 06.4 frame")
    with np.load(frame, allow_pickle=False) as data:
        axes = data[protocol["model"]["fixed_axis_key"]].reshape(AXES, DIMENSION)
    overlaps = probes @ axes.T
    gram = overlaps**4
    all_rows = {}
    for role, rows in roles.items():
        prefix = panel / f"{role}-preparation.json"
        prep = read(prefix)
        authorization = {"fit": digest(files["protocol"]), "selection": digest(files["fit"]),
                         "independent_retest": digest(files["lock"])}[role]
        require(prep["role"] == role and prep["n_centers"] == 13 and prep["n_G_P_pairs"] == 208
                and prep["authorization_sha256"] == authorization and prep["panel_lock_sha256"] == digest(lock_path)
                and prep["held"] == protocol["held"] and set(prep["centers_sha256"]) == {row["id"] for row in rows},
                "A preparation read crosses a role gate or changes a physical center")
        for row in rows:
            center = row["id"]
            source = panel / f"{center}.json"
            receipt = read(source)
            record = panel / f"{center}.npz"
            require(digest(source) == prep["centers_sha256"][center] and receipt["center"] == row
                    and receipt["authorization_sha256"] == authorization and receipt["closed"]
                    and receipt["source_count"] == 218547 and receipt["batches"] == 720
                    and digest(record) == receipt["npz_sha256"] and receipt["panel_lock_sha256"] == digest(lock_path)
                    and receipt["held"] == protocol["held"], "Unbound same-chart diagnostic panel")
            with np.load(record, allow_pickle=False) as data:
                truth = checked_vector(data["probe_truth"], 24, f"{center} probe labels")
                alternate = checked_vector(data["probe_truth_other"], 24, f"{center} alternate labels")
                radius = checked_vector(data["probe_anchor_chart_radius"], 24, f"{center} probe chart radius")
                H = float(data["H"])
                active = data["active_GP"]
                require(active.dtype == np.float64 and active.shape == (2, 16, AXES) and np.isfinite(active).all()
                        and data["probe_gram"].shape == gram.shape
                        and np.allclose(data["probe_gram"], gram, atol=1e-18, rtol=1e-10)
                        and H == receipt["H"] and H > 0.0 and float(data["H_other"]) == receipt["H_other"],
                        "Prepared physical observations or fixed probe map differ")
                require(np.all(truth > 0) and np.max(np.abs(truth - alternate) / truth) <= 1e-10
                        and abs(H - receipt["H_other"]) / H <= 1e-10,
                        "Independent phase and ray diagnostics disagree")
                all_rows[center] = (truth, alternate, radius, H)
    geometry = {"count": len(probes), "fixed_axis_rank": AXES,
                "max_absolute_inner_product_with_any_fixed_axis": float(np.max(np.abs(overlaps))),
                "maximum_fraction_projection_into_axis_span": float(np.max(np.linalg.norm(
                    probes @ np.linalg.qr(axes.T, mode="reduced")[0], axis=1)**2))}
    return gram, all_rows, geometry


def diagnostic_readout(gram, panel, mass, trace, trace_radius):
    truth, alternate, radius, H = panel
    projected = np.sum(gram * np.array(mass, dtype=float), axis=1)
    # The panel audits an auxiliary nominal chart and keeps its chart-only
    # radius distinct from the exact admission-axis arithmetic intervals.
    residual = projected - truth
    denom = float(truth @ truth)
    raw = float(residual @ residual) / denom
    correction = float(projected @ (projected - 2 * truth)) / denom
    model_tensor_double_trace = dot(mass, exact_vector(trace))
    model_tensor_radius = dot(mass, exact_vector(trace_radius))
    return {"nominal_independent_probe_relative_squared_error": raw,
            "nominal_independent_probe_difference_vs_D": correction,
            "nominal_independent_probe_difference_vs_alternate": float(
                np.dot(projected - alternate, projected - alternate) / np.dot(alternate, alternate)) - raw,
            "chart_only_probe_max_relative_radius": float(np.max(radius / truth)),
            "physical_H_auxiliary": H,
            "model_H_interval": enclosure(model_tensor_double_trace - model_tensor_radius,
                                          model_tensor_double_trace + model_tensor_radius),
            "model_H_nominal_over_physical": float(model_tensor_double_trace)/H,
            "scope": "Registered non-axis probes on nominal auxiliary chart, for directional diagnosis only."}


def reported_intervals(metrics, recomputed, midpoint, diagnostic, oracle_diag):
    for key in METRICS:
        left, right = map(exact, metrics["weak"][key]["interval"])
        lo, hi = recomputed[key]
        require(left <= lo <= hi <= right, f"Reported {key} enclosure is too narrow")
    tensor = metrics["tensor"]
    low, high = map(exact, tensor["delta_interval"])
    lo, hi = recomputed["full_tensor_delta_vs_D"]
    require(low <= lo <= hi <= high and math.isclose(tensor["delta_point"], float(midpoint),
                                                    rel_tol=5e-12, abs_tol=2e-14),
            "Complete tensor change does not replay")
    require(metrics["H_target"] == diagnostic["physical_H_auxiliary"], "Changed physical H diagnostic")
    probe = metrics["independent_probe"]
    normalized = diagnostic["nominal_independent_probe_relative_squared_error"]
    oracle = oracle_diag["nominal_independent_probe_relative_squared_error"]
    require(math.isclose(probe["relative_squared_error"], normalized, rel_tol=1e-10, abs_tol=1e-12)
            and math.isclose(probe["oracle_relative_squared_error"], oracle, rel_tol=1e-10, abs_tol=1e-12),
            "Registered independent probe risk differs from raw projection replay")


def role_audit(raw, role, rows, signed, context):
    require(raw["role"] == role and len(raw["centers"]) == len(rows) == 13, f"Wrong {role} denominator")
    model_names = set(context["states"])
    scored = []
    for result, expected in zip(raw["centers"], rows, strict=True):
        center = result["id"]
        require(center == expected["id"] and result["role"] == role and result["layer"] == expected["layer"]
                and result["theta"] == expected["theta"]
                and array_sha(result["theta"]) == expected["theta_sha256"]
                and set(result["models"]) == model_names, f"Wrong {role} evidence at {center}")
        pack = load_center(expected, signed[center], context["admission_protocol"])
        g, gr, b, br = arrays(pack)
        lower, upper, oracle_mass = feasible_bounds(result["feasible"], g, gr, b, br)
        oracle, _ = physical_metrics(g, gr, b, br, oracle_mass, context["weak"])
        q_lo, q_hi = reference_norm_bounds(g, gr, b, br)
        trace = checked_vector(pack["double_trace_axis"], AXES, "model trace coefficients")
        trace_radius = checked_vector(pack["double_trace_axis_radius"], AXES, "model trace radii")
        row = {"id": center, "role": role, "layer": expected["layer"], "feasible_reference": enclosure(lower, upper),
               "feasible_strict_improvement": upper < 0, "reference_tensor_norm_squared": enclosure(q_lo, q_hi),
               "raw_feasible_interval": (lower, upper),
               "oracle_weak_diagnostic": {
                   key: enclosure(*oracle[key]) for key in METRICS}, "models": {}}
        row["oracle_diagnostics"] = diagnostic_readout(
            context["probe_gram"], context["panel"][center], oracle_mass, trace, trace_radius)
        for name, recipe in result["models"].items():
            mass = audit_model(recipe, context["states"][name], np.asarray(expected["theta"]),
                               context["prior"], context["lam"], context["cap"])
            scores, mid = physical_metrics(g, gr, b, br, mass, context["weak"])
            lo, hi = scores["full_tensor_delta_vs_D"]
            require(lower <= hi, "Reported head escaped the fixed-axis feasible space")
            gap = max(Fraction(), lo - upper), hi - lower
            scores["full_tensor_absolute_squared"] = (max(Fraction(), q_lo + lo), q_hi + hi)
            scores["full_tensor_relative_squared"] = (
                max(Fraction(), 1 + min(lo / q_lo, lo / q_hi)),
                1 + max(hi / q_lo, hi / q_hi))
            ratio = (gap[0] / -lower, gap[1] / -upper) if upper < 0 else None
            diagnostic = diagnostic_readout(context["probe_gram"], context["panel"][center], mass, trace, trace_radius)
            reported_intervals(recipe["metrics"], scores, mid, diagnostic, row["oracle_diagnostics"])
            row["models"][name] = {"raw_intervals": scores, "delta_point": float(mid), "gap": gap,
                                   "gap_fraction_of_attainable_gaussian_improvement": ratio,
                                   "diagnostics": diagnostic}
        scored.append(row)
    return scored


def summary(rows, seeds, pressure_layers):
    output = {}
    for seed in seeds:
        control, candidate = (f"{arm}_{seed}" for arm in ARM_NAMES)
        held = [(key, [r for r in rows if key == "all" or r["layer"] in pressure_layers])
                for key in ("all", "pressure")]
        result = {"full_tensor": {}, "weak_noninferiority": {},
                  "axis_capacity_and_head_gap": {}}
        for key, subset in held:
            for tag in (control, candidate):
                pair = mean_interval([x["models"][tag]["raw_intervals"]["full_tensor_delta_vs_D"] for x in subset])
                result["full_tensor"].setdefault(tag, {})[key] = {
                    "centers": len(subset), "mean_interval": enclosure(*pair),
                    "strict_improvement_vs_D": pair[1] < 0}
        for label in METRICS:
            base, curr = (mean_interval([x["models"][name]["raw_intervals"][label] for x in rows])
                          for name in (control, candidate))
            margin = max(base[0]/100, Fraction(1, 10000))
            result["weak_noninferiority"][label] = {
                "centers": len(rows), "baseline_mean_interval": enclosure(*base),
                "candidate_mean_interval": enclosure(*curr),
                "paired_mean_difference_interval": enclosure(curr[0]-base[1], curr[1]-base[0]),
                "margin_from_baseline_lower": outward(margin, False),
                "passed": curr[1] <= base[0] + margin,
            }
        oracle_count = sum(x["feasible_strict_improvement"] for x in rows)
        gaps = [x["models"][candidate]["gap"] for x in rows]
        fractions = [row["models"][candidate]["gap_fraction_of_attainable_gaussian_improvement"]
                     for row in rows if row["feasible_strict_improvement"]]
        oracle = mean_interval([row["raw_feasible_interval"] for row in rows])
        cumulative_gap = mean_interval(gaps)
        ratio_of_means = (cumulative_gap[0]/-oracle[0], cumulative_gap[1]/-oracle[1]) if oracle[1] < 0 else None
        result["axis_capacity_and_head_gap"] = {
            "centers_with_feasible_strict_improvement": oracle_count,
            "mean_gap_fraction_of_attainable_gaussian_improvement": (
                enclosure(*mean_interval(fractions)) if fractions else None),
            "ratio_of_mean_gap_to_mean_available_improvement": (
                enclosure(*ratio_of_means) if ratio_of_means else None),
            "mean_feasible_delta": enclosure(*oracle),
            "centers_with_certified_head_gap": sum(lo > 0 for lo, _ in gaps),
            "mean_head_gap": enclosure(*cumulative_gap),
            "biggest_head_gap_lower": outward(max(lo for lo, _ in gaps), False)
        }
        result["diagnostics"] = {
            tag: {key: math.fsum(z["models"][tag]["diagnostics"][key] for z in rows) / len(rows)
                  for key in ("nominal_independent_probe_relative_squared_error",
                              "nominal_independent_probe_difference_vs_D",
                              "model_H_nominal_over_physical")} for tag in (control, candidate)
        }
        result["passes_development_checks"] = (
            all(x["strict_improvement_vs_D"] for x in result["full_tensor"][candidate].values())
            and all(x["passed"] for x in result["weak_noninferiority"].values()))
        output[str(seed)] = result
    return {"seeds": output,
            "both_seeds_passed": all(row["passes_development_checks"] for row in output.values())}


def serialize_rows(rows):
    for row in rows:
        del row["raw_feasible_interval"]
        for data in row["models"].values():
            data["intervals"] = {key: enclosure(*interval) for key, interval in data.pop("raw_intervals").items()}
            data["gap"] = enclosure(*data["gap"])
            key = "gap_fraction_of_attainable_gaussian_improvement"
            if data[key] is not None:
                data[key] = enclosure(*data[key])
    return rows

def core_inputs(protocol):
    admission = read(ADMISSION / "closeout.json")
    axis_path = ADMISSION / "axes" / "formal-axis-audit.json"
    axis = read(axis_path)
    roster_file = ADMISSION / "registry.json"
    roster = read(roster_file)["centers"]
    admission_path = Path("configs/research/route-b/v1961-d3-admission/protocol.json")
    previous = read(admission_path)
    require(admission["gates_met"] == admission["gates_required"] == 4
            and admission["may_start_d3_physical_fit"]
            and admission["registered_centers"] == admission["audited_centers"] == len(roster) == 39
            and admission["axes_passed"] == admission["axes_required"] == len(roster) * AXES
            and admission["registry_sha256"] == digest(roster_file)
            and admission["protocol_sha256"] == digest(admission_path)
            and admission["input_receipts_sha256"][str(axis_path)] == digest(axis_path),
            "D3 qualification receipt is incomplete or changed")
    require(not admission["held"]["held_out_physical_confirmation_opened"]
            and all(admission["held"]["legacy_sampling"].values()), "Physical reserved scope changed")
    require(protocol["prior_bounds"] == previous["prior_bounds"]
            and previous["chart"]["axes_per_group"] == RANK
            and previous["chart"]["real_dimension"] == DIMENSION
            and previous["chart"]["groups"] == 2, "Physical prior or basis geometry changed")
    grouped = {role: [r for r in roster if r["role"] == role] for role in ROLES}
    ids = {r["id"] for r in roster}
    require(len(ids) == len(roster) and ids == set(axis["centers"]) and
            all(len(subset) == 13 and len({r["layer"] for r in subset}) == len(subset)
                for subset in grouped.values()) and set(protocol["pressure_layers"]) ==
            ({r["layer"] for r in roster} - {"interior_control"}), "Original role or pressure scope changed")
    return grouped, axis["centers"], previous["chart"]


def fit_only_mask(fit, fit_rows, signed, chart):
    panel = [load_center(row, signed[row["id"]], chart)["phase"] for row in fit_rows]
    # The registered center count is odd, so medians are existing label values.
    center_medians = [median(items) for items in zip(*panel, strict=True)]
    order = sorted(range(AXES), key=lambda index: (center_medians[index], index))[:64]
    weak = fit["weak_axes"]
    require(len(weak) == len(set(weak)) == 64 and set(weak) == set(order),
            "Weak mask was changed or was not reproduced from fit-only labels")
    return sorted(order)


def shaped_sha(*items):
    fingerprint = sha256()
    for value in items:
        data = np.ascontiguousarray(value)
        fingerprint.update(str(data.shape).encode())
        fingerprint.update(data.tobytes())
    return fingerprint.hexdigest()


def regenerate_training_keys(seed, training, rows, dimension):
    keys = training["random_keys"]
    rng = {name: np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key])))
           for name, key in keys.items()}
    batches, times, alpha, sigma, noise = [], [], [], [], []
    vp = training["vp"]
    beta, slope = vp["beta_start"], vp["beta_end"] - vp["beta_start"]
    for _ in range(training["updates"]):
        b = rng["batch"].integers(rows, size=training["batch_size"], dtype=np.int64)
        t = rng["vp"].uniform(vp["t_min"], 1.0, len(b))
        rates = [val * (beta + 0.5*slope*val) for val in t]
        batches.append(b)
        times.append(t)
        alpha.append([math.exp(-0.5*rate) for rate in rates])
        sigma.append(np.sqrt([-math.expm1(-rate) for rate in rates]))
        noise.append(rng["vp"].standard_normal((len(b), dimension)))
    draws = training["draws_per_center"]
    return (shaped_sha(np.asarray(batches)),
            shaped_sha(*(np.asarray(value) for value in (times, alpha, sigma, noise))),
            np.bincount(np.asarray(batches).ravel()//draws, minlength=rows//draws).tolist())


def verify_fitted_inputs(fit, training, used, fit_rows, signed, chart):
    weak = np.array(fit["weak_axes"], dtype=int)
    require(weak.shape == (64,) and len(set(weak.tolist())) == 64 and (weak >= 0).all()
            and (weak < AXES).all(), "Invalid frozen weak-axis mask")
    labels, radii, witnesses = [], [], []
    for row in fit_rows:
        center = row["id"]
        pack = load_center(row, signed[center], chart)
        g, gr, b, br = arrays(pack)
        proof = fit["feasible_fit_bounds"][center]
        low, high, masses = feasible_bounds(proof, g, gr, b, br)
        labels.append(pack["phase"])
        radii.append([outward(value, True) for value in br])
        witnesses.append((proof["pi_group0"], masses, enclosure(low, high)))
    med = np.median(labels, axis=0)
    max_radius = np.max(radii, axis=0)
    remain = np.array(sorted(set(range(AXES)) - set(weak)), dtype=int)
    expected_weights = np.empty(AXES)
    for indices in (weak, remain):
        block = [exact(med[i])**2 for i in indices]
        row_mean = mean(block)
        for idx, sq in zip(indices, block, strict=True):
            scale = max(sq, FLOOR, row_mean, exact(max_radius[idx])**2)
            expected_weights[idx] = float(Fraction(1, 2*len(indices))/scale)
    weights = checked_vector(used["axis_loss_weights"], AXES, "fit-only loss weights")
    require(np.allclose(weights, expected_weights, atol=0, rtol=4e-14),
            "Fit-only block weights cannot be recovered from fit labels and intervals")
    pi = np.mean([[p, 1-p] for p, _, _ in witnesses], axis=0)
    m = np.mean([list(map(float,y)) for _, y, _ in witnesses], axis=0).reshape(2, RANK)
    bias_delta = np.clip((m / pi[:, None])**0.25, *training["initial_delta_clip"])
    unit = (bias_delta.ravel()/np.nextafter(0.97, 0.0))**4
    bias = np.r_[np.log(pi), np.log(unit)-np.log1p(-unit)]
    return bias, {"weak_axes": weak.tolist(), "certified_fit_optima": {
        row["id"]: witness[2] for row, witness in zip(fit_rows, witnesses, strict=True)},
        "weight_relative_difference_max": float(np.max(np.abs(weights-expected_weights)/expected_weights))}


def audit_fit_ledger(fit, protocol, results, fit_rows, signed, chart):
    training = protocol["training"]
    execution_path = results / "execution-lock.json"
    input_path = results / "fit-input.json"
    replay_path = results / "fit-replay.json"
    execute, used, replay = read(execution_path), read(input_path), read(replay_path)
    same = replay["identical_model_and_update_evidence"]
    require(replay["fit_sha256"] == digest(results / "fit.json")
            and replay["fit_input_sha256"] == digest(input_path) and set(same) == set(fit["model_states"])
            and all(row["bitwise_equal"] and row["checkpoint_sha256"] == fit["model_states"][key]["sha256"]
                    and row["trajectory_sha256"] == fit["records"][key]["trajectory"]["sha256"]
                    for key, row in same.items()), "Deterministic fit replay does not match locked evidence")
    scope = protocol["role_centers"]["fit"]
    require(fit["role"] == used["role"] == "fit" and fit["fit_centers"] == used["fit_centers"] == scope
            and used["fitting_draws"] == 208 and fit["paired_updates"] == 4*training["updates"]
            and fit["held"] == protocol["held"] and execute["held"] == protocol["held"]
            and fit["protocol_sha256"] == used["protocol_sha256"] == execute["protocol_sha256"]
            and fit["execution_lock_sha256"] == digest(execution_path)
            and fit["fit_input_sha256"] == digest(input_path)
            and set(used["fit_panel_custody"]) == set(scope)
            and fit["weak_axes"] == used["weak_axes"], "Fitting input, denominator or execution provenance changed")
    require(datetime.fromisoformat(protocol["frozen_utc"]) <= datetime.fromisoformat(fit["started_utc"])
            <= datetime.fromisoformat(used["first_update_after_utc"]) <= datetime.fromisoformat(fit["completed_utc"]),
            "Fit timing is inconsistent with registration")
    for path, expected in execute["files_sha256"].items():
        require(digest(Path(path)) == expected, f"Fitting executable or source changed: {path}")
    for center, entry in used["fit_panel_custody"].items():
        path = results / "panel" / f"{center}.json"
        axis = ADMISSION / "axes" / f"{center}-axes.npz"
        require(digest(path) == entry["panel_receipt_sha256"]
                and digest(path.with_suffix(".npz")) == entry["panel_sha256"]
                and digest(axis) == entry["axes_sha256"], f"Fitted data fingerprint changed at {center}")
    fields = ["tensor", "double_trace", "clean_nll", "dsm", "axis_loss", "total_loss", "base_gradient_norm",
              "sum_base_norms", "aux_gradient_norm", "aux_coefficient", "aux_ratio", "total_gradient_norm"]
    require(fit["trajectory_columns"] == fields, "Optimizer trajectory fields changed")
    initial_bias, inputs = verify_fitted_inputs(fit, training, used, fit_rows, signed, chart)
    values = fit["records"]
    arms = {}
    for seed in protocol["model"]["seeds"]:
        left, right = (values[f"{arm}_{seed}"] for arm in ARM_NAMES)
        batch, vp, positions = regenerate_training_keys(seed, training, 208, AXES)
        initial_key = np.random.SeedSequence([seed, training["random_keys"]["initial"]])
        initial_rng = np.random.Generator(np.random.PCG64(initial_key))
        width = protocol["model"]["width"]
        raw_in = initial_rng.normal(0.0, 0.05, (10, width))
        raw_bias = initial_rng.normal(0.0, 0.01, width)
        raw_out = initial_rng.normal(0.0, 0.01, (width, AXES + 2))
        start = shaped_sha(raw_in, raw_bias, raw_out, initial_bias)
        require(left["initial_state_sha256"] == right["initial_state_sha256"] == start,
                "Paired arms used unequal or non-fit-only starts")
        for arm, desc in zip(ARM_NAMES, (left, right), strict=True):
            require(desc["updates"] == training["updates"] and desc["batch_sha256"] == batch
                    and desc["vp_sha256"] == vp and desc["updates_per_center"] == positions,
                    "Training batch or VP replay differs")
            ref = desc["trajectory"]
            path = results / ref["file"]
            require(path.resolve().is_relative_to(results.resolve()) and digest(path) == ref["sha256"],
                    "Optimizer trajectory is outside or changed in the fitted artifact")
            with np.load(path, allow_pickle=False) as bundle:
                arr = bundle["trajectory"]
            require(arr.shape == (training["updates"], len(fields)) and np.isfinite(arr).all(),
                    "Incomplete or nonfinite optimizer trajectory")
            coeff, ratio, grad = (arr[:,fields.index(key)] for key in
                                  ("aux_coefficient", "aux_ratio", "total_gradient_norm"))
            abs_aux, total_base = (arr[:,fields.index(key)] for key in ("aux_gradient_norm", "sum_base_norms"))
            independent_ratio = np.divide(coeff * abs_aux, total_base, where=total_base > 0, out=np.zeros_like(coeff))
            independent_coef = np.where(abs_aux == 0, 1.0, np.minimum(
                1.0, np.divide(training["aux_gradient_ratio_cap"] * total_base, abs_aux,
                               where=abs_aux > 0, out=np.zeros_like(coeff))))
            reference = np.zeros_like(coeff) if arm == "baseline" else independent_coef
            expected_loss = arr[:, :4] @ np.asarray([training["base_loss"][x] for x in fields[:4]]) + coeff*arr[:,4]
            require(np.allclose(independent_ratio, ratio, atol=1e-14, rtol=1e-13)
                    and np.allclose(reference, coeff, atol=1e-14, rtol=1e-13)
                    and np.allclose(expected_loss, arr[:,5], atol=1e-14, rtol=1e-13)
                    and (grad >= 0).all() and (grad <= training["gradient_absolute_cap"]).all()
                    and (ratio >= 0).all() and (ratio <= training["aux_gradient_ratio_cap"]).all(),
                    "Optimizer loss, or original auxiliary gradient budget changed")
            arms[f"{arm}_{seed}"] = {"updates": desc["updates"], "max_gradient_norm": float(grad.max()),
                                    "max_aux_ratio": float(ratio.max()), "fit_draws": sum(positions),
                                    "batch_fingerprint": batch, "vp_fingerprint": vp}
    return {"paired_arm_audits": arms, "fit_inputs": inputs, "used_future_roles": False,
            "exact_fit_replay_sha256": digest(replay_path),
            "fitted_center_count": len(scope), "update_count": fit["paired_updates"]}


def historical_fixed_y(states, protocol):
    # Use the previous qualified numerical stencil only as a regression for
    # the unchanged interface. This adds no new validation or selection rows.
    scripts = Path("scripts/research/route-b")
    engine_path = scripts / "train-tdcii-v193-step064-grouped.py"
    verifier = scripts / "verify-tdcii-v193-step064-fixed-y.py"
    cfg_path = Path("configs/research/route-b/v193-step064/protocol.json")
    original = Path("results/research/route-b/v193-step064")
    witness = original / "fixed-y-stencil-refined.npz"
    receipt = original / "fixed-y-stencil-refined.json"
    anchor = read(receipt)
    require(anchor["passed"] and digest(witness) == anchor["witness_sha256"],
            "Historical fixed-y witness bytes cannot be reproduced")
    cfg = read(cfg_path)
    head = runpy.run_path(str(engine_path))["group_head"]
    functions = runpy.run_path(str(verifier))
    with np.load(original / "frames.npz", allow_pickle=False) as pack:
        axes = pack[protocol["model"]["fixed_axis_key"]]
    rows = []
    limit = cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
    with np.load(witness, allow_pickle=False) as data:
        for arm, state in states.items():
            model = {**state, "axis": axes, "bounds": np.asarray(protocol["prior_bounds"]),
                     "lam": protocol["model"]["lambda"], "delta_cap": protocol["model"]["delta_cap"]}
            window = protocol["model"]["fixed_axis_key"].split("__")[0]
            for center in cfg["derivatives"]["physical_centers"]:
                for direction in cfg["derivatives"]["direction_labels"]:
                    tube = functions["unpack"](data, f"{center}__{window}__{direction}__")
                    errors, passed, _ = functions["score_row"](model, head, tube, limit)
                    rows.append({"arm": arm, "original_center": center, "direction": direction,
                                 "errors": errors, "passed": passed})
    return {"receipt_sha256": digest(receipt), "witness_sha256": digest(witness),
            "verifier_sha256": digest(verifier), "record_count": len(rows), "rows": rows,
            "absolute_error_limit_nat_per_normalized_coordinate": limit,
            "maximum_error": max(max(row["errors"].values()) for row in rows),
            "passed": all(row["passed"] for row in rows), "adds_new_validation_centers": False,
            "scope": "Supplemental unchanged-coordinate engineering regression on two original open 06.4 centers. "
                     "Neither a new D3 gate nor new-center acceptance of any structural change."}


def audit(protocol_path, results):
    protocol = read(protocol_path)
    sha = digest(protocol_path)
    pin = (results / "protocol.sha256").read_text().split()[0]
    require(sha == pin and protocol["schema"] == "tdcii-v1961-d3-physical-fit-v1",
            "Unregistered or changed D3 fitting protocol")
    for name, expected in protocol["provenance"].items():
        require(digest(Path(name)) == expected, f"Frozen input changed: {name}")
    roles, signed, chart = core_inputs(protocol)
    require(protocol["role_centers"] == {role: [row["id"] for row in rows] for role, rows in roles.items()}
            and protocol["held"] == {name: True for name in ("development_b", "confirmation_a", "confirmation_b",
                                     "LC5.9_formal_paused", "P6.6.6_original_paused")},
            "Frozen role access or physical reserved status changed")
    model = protocol["model"]
    seeds = model["seeds"]
    require(seeds == [19616101, 19616103]
            and model["lambda"] == .5 and model["delta_cap"] == .97,
            "Changed predeclared conditional head design")
    files = {key: results / value for key, value in (("fit", "fit.json"), ("selection", "selection.json"),
             ("lock", "selection-lock.json"), ("retest", "independent-retest.json"))}
    files["protocol"] = protocol_path
    fit = read(files["fit"])
    lock = read(files["lock"])
    selection = read(files["selection"])
    require(lock["model_states"] == fit["model_states"] and lock["selection_sha256"] == digest(files["selection"])
            and lock["fit_sha256"] == digest(files["fit"]) == selection["fit_sha256"]
            and lock["protocol_sha256"] == selection["protocol_sha256"] == sha
            and lock["held"] == selection["held"] == protocol["held"]
            and lock["independent_diagnostic_always_registered"] and selection["selection_lock_sha256"] is None
            and datetime.fromisoformat(fit["completed_utc"]) <= datetime.fromisoformat(selection["began_utc"])
            <= datetime.fromisoformat(selection["completed_utc"]) <= datetime.fromisoformat(lock["locked_utc"]),
            "Selection lock does not bind the trained states and selection evidence")
    expected = {f"{arm}_{seed}" for arm in ARM_NAMES for seed in seeds}
    fit_audit = audit_fit_ledger(fit, protocol, results, roles["fit"], signed, chart)
    states = load_model_states(fit["model_states"], results, expected, model["width"])
    probe_gram, panel, geometry = load_diagnostics(protocol, results, files, roles)
    context = {"weak": fit_only_mask(fit, roles["fit"], signed, chart), "admission_protocol": chart,
               "probe_gram": probe_gram, "panel": panel,
               "states": states, "prior": np.asarray(protocol["prior_bounds"], dtype=float),
               "lam": model["lambda"], "cap": model["delta_cap"]}
    selected_rows = role_audit(selection, "selection", roles["selection"], signed, context)
    selection_summary = summary(selected_rows, seeds, set(protocol["pressure_layers"]))
    passed_selection = selection_summary["both_seeds_passed"]
    require(lock["candidate_selection_passed"] == lock["promotion"] == selection["passed"] == passed_selection,
            "Locked candidate status differs from independently certified selection")
    retest = read(files["retest"])
    require(retest["fit_sha256"] == lock["fit_sha256"] and retest["selection_lock_sha256"] == digest(files["lock"])
            and retest["protocol_sha256"] == sha and retest["held"] == protocol["held"]
            and datetime.fromisoformat(lock["locked_utc"]) <= datetime.fromisoformat(retest["began_utc"])
            <= datetime.fromisoformat(retest["completed_utc"]), "Independent retest opening or role binding changed")
    retested_rows = role_audit(retest, "independent_retest", roles["independent_retest"], signed, context)
    retest_summary = summary(retested_rows, seeds, set(protocol["pressure_layers"]))
    passed_retest = retest_summary["both_seeds_passed"]
    require(retest["passed"] == passed_retest, "Independent retest was signed with a different threshold result")
    for raw, replay in ((selection, selection_summary), (retest, retest_summary)):
        for seed, gates in replay["seeds"].items():
            claimed = raw["summary"][seed]
            require(claimed["passed"] == gates["passes_development_checks"]
                    and all(claimed[x]["passed"] == gates["weak_noninferiority"][x]["passed"] for x in METRICS),
                    f"Archived acceptance conditions disagree for {raw['role']}, seed {seed}")
    any_certified_gap = any(
        seed["axis_capacity_and_head_gap"]["centers_with_certified_head_gap"] > 0
        for role_summary in (selection_summary, retest_summary) for seed in role_summary["seeds"].values())
    if not (passed_selection and passed_retest):
        disposition = "development_gates_failed"
    elif any_certified_gap:
        disposition = "amplitude_gaps_quantified_check_directional_evidence"
    else:
        disposition = "requires_registered_directional_residual_diagnostic"
    return {
        "schema": "tdcii-v1961-d3-physical-independent-audit-v1",
        "protocol_sha256": digest(protocol_path), "implementation_sha256": digest(Path(__file__)),
        "input_receipts_sha256": {str(path): digest(path) for path in files.values()},
        "model_state_sha256": {key: rec["sha256"] for key, rec in fit["model_states"].items()},
        "weak_axes": context["weak"],
        "diagnostic_probe_geometry": geometry,
        "fit_ledger": fit_audit,
        "historical_fixed_y_regression": historical_fixed_y(states, protocol),
        "denominators": {"fit": 13, "selection": 13, "independent_retest": 13, "axes_per_center": AXES},
        "measurement_unit": "Independent registered physical center; analytic fourth endpoints count once per center.",
        "risk_intervals": "Deterministic numerical envelopes. Population confidence intervals require new design.",
        "d4_note": "No threshold for exact convergence was imposed. Compare certified gap magnitude with available "
                   "fixed-axis improvement and independently registered residual diagnostics.",
        "selection": {**selection_summary, "centers": serialize_rows(selected_rows)},
        "independent_retest": {**retest_summary, "centers": serialize_rows(retested_rows)},
        "held_status": {"physical_reserved_streams_opened": False, "LC5.9_formal_paused": True,
                        "P6.6.6_original_paused": True},
        "decision": {"selection_passed": passed_selection, "independent_retest_passed": passed_retest,
                     "positive_fixed_axis_gap_certified": any_certified_gap,
                     "d4_disposition_from_fixed_axis_metrics": disposition},
    }


def known_answer():
    zero = Fraction()
    u = Fraction(1, 512)
    b = [u, 2*u] + [u] * (AXES-2)
    m = b.copy()
    m[0], m[1] = 2*u, u
    G = [[Fraction(i == j) for j in range(AXES)] for i in range(AXES)]
    Gr = [[zero] * AXES] * AXES
    br = [zero] * AXES
    metrics, _ = physical_metrics(G, Gr, b, br, m, [0, 1])
    require(metrics["excess"] == metrics["undershoot"] == (Fraction(1, 5), Fraction(1, 5)),
            "Known weak-signal signed error did not reproduce")
    value = -dot(b,b)
    model_result = {"m": list(map(float,b)), "pi_group0": .5, "lower": float(value), "upper": float(value)}
    lo, hi, _ = feasible_bounds(model_result, G, Gr, b, br)
    require(lo == hi == value, "Known identity Gram optimum did not reproduce")
    try:
        verify_caps([Fraction(1, 2)] + [zero] * (AXES-1), 0.5)
    except ValueError:
        pass
    else:
        raise ValueError("Infeasible shared group witness was accepted")
    return {"weak_risk": 0.2, "rational_feasible_optimum": float(value), "infeasible_group_rejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--results", type=Path, default=RUN)
    parser.add_argument("--output", "--out", type=Path)
    parser.add_argument("--known-answer", action="store_true")
    options = parser.parse_args()
    proof = known_answer()
    if options.known_answer:
        print(json.dumps(proof, indent=2, allow_nan=False))
        return
    result = audit(options.protocol, options.results)
    result["known_answer"] = proof
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if options.output is None:
        print(text, end="")
    else:
        with options.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
