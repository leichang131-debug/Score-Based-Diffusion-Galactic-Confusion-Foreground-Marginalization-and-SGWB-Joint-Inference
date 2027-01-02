#!/usr/bin/env python3
"""Certify the original 256 physical directions at independently registered new charts."""

import argparse
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import file_digest
import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065a_block_factor_product import dot_enclosure, known_answer as product_known_answer
from tdcii_v193_step065a_direction_contract import outward, quartic, sum_batches
from tdcii_v193_step065a_full_contraction_vector import row_norm


SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
PARENT = CONFIG / "v193-step065a/development-reference.json"
AXES = RESULTS / "v193-step064/frames.npz"
REFERENCE = RESULTS / "v196-first-parallel/capacity/reachability.py"
PREVIOUS = RESULTS / "v193-step065a/development-a-registry.json"
DIMENSION = 4_740
AXIS_COUNT = 256
BATCHES = 720
SOURCE_COUNT = 218_547
LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}
TINY = float(np.nextafter(0.0, 1.0))
LAYOUT = ("phase", "phase_arithmetic_radius", "phase_white_radius", "four_ray", "four_ray_arithmetic_radius",
          "four_ray_white_radius", "gram", "gram_radius", "double_trace_axis", "double_trace_axis_radius")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(x):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, values):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(values, indent=2, allow_nan=False) + "\n")


def method():
    spec = importlib.util.spec_from_file_location("original_fixed_axis_labels", REFERENCE)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


def frozen_bank(root):
    parent = read(PARENT)
    manifest_path, fine_path = root / "source-bank.json", root / "fine/receipt.json"
    require(sha(manifest_path) == parent["bank_manifest_sha256"] and sha(fine_path) == parent["fine_receipt_sha256"],
            "Input bank or fine Gram lineage changed")
    manifest, fine = read(manifest_path), read(fine_path)
    require(manifest["source_count"] == fine["sources"] == SOURCE_COUNT and fine["batches"] == BATCHES and
            len(manifest["coefficient_files"]) == BATCHES and len(manifest["moments"]) == len(fine["bands"]) == 7 and
            fine["known_answer"]["passed"] and fine["bank_manifest_sha256"] == sha(manifest_path),
            "Incomplete reconstructed source bank")
    for i, (value, row) in enumerate(zip(manifest["moments"], fine["bands"], strict=True)):
        require(value["band_index"] == row["band"] == i and value["sha256"] == row["stored_plane_sha256"] ==
                sha(root / value["file"]) and row["bundle_sha256"] == sha(root / f"fine/band-{i:02d}.npy"),
                f"Band {i} differs from the verified bank")
    return manifest, fine


def load_axes():
    receipt = read(RESULTS / "v193-step064/training-receipt.json")
    require(receipt["frame_file_sha256"] == sha(AXES), "Original 06.4 frame fingerprint changed")
    with np.load(AXES, allow_pickle=False) as pack:
        value = pack["f395-0__axis"]
    require(value.shape == (2, 128, DIMENSION) and value.dtype == np.float64 and np.isfinite(value).all(),
            "Original 06.4 axis dimension, order or matrix changed")
    return value.reshape(AXIS_COUNT, DIMENSION)


def covariance_and_map(root, manifest, fine, theta, scratch, expected):
    original = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step065a-repaired-chart-blocked.py"))
    inverse = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step065a-one-step-inverse.py"))
    engine, refinement = original["CORE"], original["FACTOR"]
    library, native = original["RAYS"]["native_library"](scratch / "native.json")
    known = {"factor": refinement["known_answer"](library), "products": product_known_answer(),
             "inverse": inverse["known_answer"]()}
    require(all(v["passed"] for v in known.values()), "Inherited factor or inverse known answer failed")
    t0 = perf_counter()
    grouped = engine["OLD"]["centered_stationary"](theta, manifest)
    stationary, weights = grouped
    stationary_sha = array_sha(stationary)
    weights_sha = array_sha(weights)
    if expected is not None:
        require(stationary_sha == expected["stationary_sha256"] and weights_sha == expected["foreground_weights_sha256"],
                "Same-parameter stationary term or seven decoded foreground weights differ from physical custody")
    del grouped
    print("  exact stationary matrix assembled", file=sys.stderr, flush=True)
    t1 = perf_counter()
    positive = original["STATIONARY"]["check_positive"](library, stationary)
    require(positive["positive_definite"] and positive["preconditioned_min_eigen_lower"] > 0,
            "Stationary positivity could not be certified")
    print("  stationary covariance positivity certified", file=sys.stderr, flush=True)
    t2 = perf_counter()
    rounded = stationary.copy()
    high = stationary
    low = np.zeros_like(high)
    radius = np.zeros_like(high)
    for index, value in enumerate(manifest["moments"]):
        raw = np.load(root / value["file"], allow_pickle=False, mmap_mode="r")
        proof = np.load(root / f"fine/band-{index:02d}.npy", allow_pickle=False, mmap_mode="r")
        require(raw.shape == (DIMENSION, DIMENSION) and proof.shape == (3, DIMENSION, DIMENSION),
                "Decoded foreground matrix has unexpected shape")
        rounded += float(weights[index]) * raw
        library.tdcii_cov_dense_add(DIMENSION**2, high, low, radius, *proof, float(weights[index]))
    anchor = DenseGaussian.factor((rounded + rounded.T) * .5)
    del rounded
    t3 = perf_counter()
    inv = solve_triangular(anchor.lower, np.eye(DIMENSION), lower=True, check_finite=False)
    inverse_rows, inverse_rho, inverse_mid, inverse_radius = original["block_inverse_certificate"](inv, anchor.lower)
    transposed = np.ascontiguousarray(anchor.lower.T)
    product = dot_enclosure(transposed, transposed, symmetric=True)
    del transposed
    print("  compensated factor anchor certified", file=sys.stderr, flush=True)
    t4 = perf_counter()
    high_factor, low_factor, correction, factor_proof = refinement["cholesky_reference"](
        (high, low, radius), anchor.scale, anchor.lower, inv, inverse_rows, inverse_rho, product, library)
    parts_sha = {key: array_sha(x) for key, x in (("decoded_high", high), ("decoded_low", low),
                                                ("decoded_radius", radius), ("factor_high", high_factor),
                                                ("factor_low", low_factor), ("scale", anchor.scale))}
    del high, low, radius, correction, product, inverse_rows
    print("  combined two-limb factor certified", file=sys.stderr, flush=True)
    t5 = perf_counter()
    hi, lo, inverse_proof = inverse["refine"](inv, high_factor, low_factor)
    del inv, high_factor, low_factor
    print("  two-limb inverse certified", file=sys.stderr, flush=True)
    parts_sha.update(inverse_high=array_sha(hi), inverse_low=array_sha(lo))
    eps = factor_proof["reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse_proof["left_defect_frobenius_upper"]
    require(0 <= eps < .01 and 0 <= rho < .01, "Factor or inverse proof outside the admitted local domain")
    eta = math.fsum((eps, rho, eps*rho))
    eta = float(outward(eta + 16*TINY, 12))
    action = float(outward(eta / np.nextafter(1 - eta, -np.inf), 12))
    # In exact white coordinates (1/2)∑ U_i ≤ I, with U_i PSD of rank at most two.
    # E||z_i||^4 ≤ 3 tr(U_i)^2/8, tr(U_i) ≤ 4 and ∑ tr(U_i) ≤ 2d.
    # The represented map differs from the exact map by eta in forward norm.
    trace_upper = float(outward((3 * DIMENSION) * float(outward(1.0 + eta, 8))**4, 24))
    return hi, lo, anchor.scale, weights, {
        "stationary_sha256": stationary_sha, "foreground_weights_sha256": weights_sha,
        "foreground_weights": weights.tolist(), "bank_manifest_sha256": sha(root / "source-bank.json"),
        "fine_gram_receipt_sha256": sha(root / "fine/receipt.json"),
        "fine_gram_bundle_sha256": [row["bundle_sha256"] for row in fine["bands"]],
        "stationary_positivity": positive, "native": native, "known_answers": known,
        "matrix_representation_sha256": parts_sha, "factor_proof": factor_proof, "inverse_proof": inverse_proof,
        "original_inverse_midpoint_frobenius_upper": inverse_mid,
        "original_inverse_radius_frobenius_upper": inverse_radius,
        "exact_to_represented_action_upper": eta, "represented_to_exact_action_upper": action,
        "represented_trace_fallback_upper": trace_upper,
        "timing_s": dict(stationary=t1-t0, stationary_positivity=t2-t1, covariance=t3-t2,
                         compensated_anchor=t4-t3, combined_factor=t5-t4, inverse=perf_counter()-t5),
    }


def axis_passes(arrays):
    require(set(arrays) == set(LAYOUT), "Wrong numeric axis payload")
    for key, value in arrays.items():
        shape = (AXIS_COUNT, AXIS_COUNT) if key in ("gram", "gram_radius") else (AXIS_COUNT,)
        require(value.shape == shape and np.isfinite(value).all() and (value >= 0).all(), f"Invalid payload {key}")
    results = []
    for index in range(AXIS_COUNT):
        intervals = []
        for family in ("phase", "four_ray"):
            label, arith, white = (Fraction(float(arrays[key][index])) for key in
                                  (family, family + "_arithmetic_radius", family + "_white_radius"))
            intervals.append((label, arith, white))
        overlap = abs(intervals[0][0]-intervals[1][0]) <= intervals[0][1] + intervals[1][1]
        values = {"axis": index, "group": index//128, "axis_within_group": index % 128,
                  "arithmetic_intervals_overlap": overlap}
        all_passed = overlap
        for family, (label, arith, white) in zip(("phase", "four_ray"), intervals, strict=True):
            lower = label-arith-white
            families = {"arithmetic": arith, "whitening": white, "source": Fraction(0), "total": arith+white}
            passed = lower > 0 and all(radius <= Fraction(str(LIMITS[key])) * lower for key, radius in families.items())
            all_passed &= passed
            values[family] = dict(estimate=float(label), positive_lower=float(lower),
                                  relative={key: float(radius/lower) if lower > 0 else None
                                            for key, radius in families.items()}, passed=passed)
        values["passed"] = all_passed
        results.append(values)
    return results


def source_axis_labels(root, manifest, axes, hi, lo, scales, weights, op_receipt, center):
    ref = method()
    gram_mid, gram_radius, trace_axis, trace_axis_radius = axis_geometry(ref, axes)
    operator, op_rad = ref.prepare_operator(axes, hi, lo, scales, True)
    roster_entry = manifest["source_ids_file"]
    roster = ref.verified(root / roster_entry["file"], roster_entry["sha256"], True)
    require(roster.shape == (SOURCE_COUNT,), "Original source IDs are incomplete")
    first, second, checked, independent_projection_count = [], [], 0, 0
    seen = np.zeros(len(roster), dtype=bool)
    axis_norms = row_norm(axes)
    basis = op_receipt["represented_trace_fallback_upper"]
    root_shift = outward(op_receipt["represented_to_exact_action_upper"] * axis_norms *
                         outward(np.sqrt(np.sqrt(basis)), 8), 12)
    for index, entry in enumerate(manifest["coefficient_files"]):
        cols, raw_c, raw_s = ref.checked_batch(root, entry, roster, seen, DIMENSION)
        support = np.ascontiguousarray(operator[:, cols].T)
        support_radius = np.ascontiguousarray(op_rad[:, cols].T)
        c, c_err = ref.project_axis(raw_c, support, support_radius, True)
        s, s_err = ref.project_axis(raw_s, support, support_radius, True)
        zeros = np.zeros_like(c)
        weight = float(weights[entry["band_index"]])
        first.append(ref.phase_reduce(quartic((c, c_err, zeros), (s, s_err, zeros), weight=weight)))
        second.append(ref.phase_reduce(ref.independent_quartic(c, s, c_err, s_err, zeros, zeros, weight)))
        checked += len(raw_c)
        if index % 90 == 0:
            for raw, coordinate, arithmetic in ((raw_c, c, c_err), (raw_s, s, s_err)):
                z, z_error = ref.whiten_bounds(raw[:1], cols, hi, lo, scales)
                independent, error = ref.project_axis(z, axes.T, np.zeros_like(axes.T))
                error = outward(error + row_norm(z_error)[:, None] * axis_norms[None, :] + 16*TINY)
                require(np.all(np.abs(independent-coordinate[:1]) <= outward(error+arithmetic[:1], 12)),
                        "Independent whiten-then-project disagrees with projected whitening")
                independent_projection_count += independent.size
        if (index + 1) % 180 == 0:
            print(f"{center}: {index+1}/{BATCHES} coefficient batches", file=sys.stderr, flush=True)
    require(checked == SOURCE_COUNT and np.all(seen) and independent_projection_count == 4096,
            "Wrong source census or sentinel count")
    phase, phase_ar, _ = sum_batches(first)
    rays, rays_ar, _ = sum_batches(reversed(second))

    def white_radius(point, arithmetic):
        x = outward(np.sqrt(np.sqrt(outward(point + arithmetic, 8))), 8)
        h = root_shift
        return outward(h * (4*x**3 + h*(6*x*x + h*(4*x+h))) + 32*TINY, 24)

    values = (phase, phase_ar, white_radius(phase, phase_ar), rays, rays_ar, white_radius(rays, rays_ar),
              gram_mid, gram_radius, trace_axis, trace_axis_radius)
    return dict(zip(LAYOUT, values, strict=True)), independent_projection_count


def axis_geometry(ref, axes):
    g, rad = ref.enclosing_gemm(axes, axes.T)
    orthogonality = max(float(np.max(np.abs(g[sl, sl]-np.eye(128)) + rad[sl, sl]))
                        for sl in (slice(0, 128), slice(128, 256)))
    require(orthogonality <= LIMITS["total"], "Frozen group axes lost orthonormality")
    upper = outward(np.abs(g)+rad)
    eps = 2.**-53
    diag_sq = np.diag(g)**2
    return (g**4, outward(4*upper**3 * rad + 18*eps*upper**4 + 32*TINY),
            diag_sq, outward(2*np.diag(upper)*np.diag(rad) + 16*eps*diag_sq+16*TINY))


D3_CONFIG = CONFIG / "v1961-d3-admission/protocol.json"
D3_RESULT = RESULTS / "v1961-d3-admission"
PIN = "40138472fe861263fe28ef8dc5cdccac77d6e1a2162a635179dd4c54531cb500"


def bind_protocol(path, axes):
    require(sha(path) == PIN, "D3 numerical scope was not frozen")
    policy = read(path)
    require(policy["schema"] == "tdcii-v1961-d3-admission-v1" and policy["total_centers"] == 39 and
            policy["draws_per_center"] == 16 and policy["chart"]["real_dimension"] == DIMENSION and
            policy["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"] and
            all(policy["numerical"][key] == value for key, value in LIMITS.items()) and
            policy["numerical"]["source_error"] == 0 and all(policy["held"]["legacy_sampling"].values()) and
            not policy["held"]["physical_fit_started"] and not policy["held"]["held_out_physical_confirmation_opened"],
            "Changed dimensions, role limits or numerical gates")
    require(all(sha(file) == value for file, value in policy["input_sha256"].items()), "A frozen D3 input changed")
    chart = policy["chart"]
    require(policy["input_sha256"][str(AXES)] == sha(AXES) and chart["axes_payload_sha256"] == array_sha(axes),
            "Registered fixed axes changed")
    return policy


def fixed_centers(registry_path, policy):
    registry = read(registry_path)
    require(registry["schema"] == "tdcii-v1961-d3-admission-registry-v1" and registry["protocol_sha256"] == PIN,
            "Unknown formal center registry")
    rows = registry["centers"]
    layers = [record["id"] for record in policy["center_layers"]]
    expected = [(role, layer) for role in policy["role_order"] for layer in layers]
    require(len(rows) == len(expected) == 39 and [(row["role"], row["layer"]) for row in rows] == expected and
            [row["ordinal"] for row in rows] == list(range(39)) and len({row["id"] for row in rows}) == 39 and
            len({row["theta_sha256"] for row in rows}) == 39,
            "D3 role-center denominator or ordering changed")
    for row in rows:
        theta = np.asarray(row["theta"], dtype=np.float64)
        require(theta.shape == (10,) and np.isfinite(theta).all() and array_sha(theta) == row["theta_sha256"],
                "Formal registry theta fingerprint changed")
    return {row["id"]: row for row in rows}


def registered_observations(receipt_path, row, axes):
    observations = read(receipt_path)
    custody = observations["custody"]
    require(observations["center"] == row and custody["axes_payload_sha256"] == array_sha(axes) and
            custody["frames_sha256"] == sha(AXES) and observations["witness_file"] == "observations.npz",
            "Observation receipt does not bind chart, axes and formal center")
    packet = receipt_path.parent / observations["witness_file"]
    require(sha(packet) == observations["witness_sha256"], "Raw G/P observation file differs from its receipt")
    with np.load(packet, allow_pickle=False) as pack:
        gp = pack["raw_GP"]
    require(gp.shape == (2, 16, DIMENSION) and gp.dtype == np.float64 and np.isfinite(gp).all() and
            array_sha(gp.transpose(0, 2, 1)) == observations["raw_GP_sha256"], "Raw G/P arrays differ from fixed XYZ2 schema")
    return observations


def build_center(args, axes, policy, row):
    started, cpu = perf_counter(), process_time()
    bank, gram = frozen_bank(args.bank)
    require(policy["bank"]["bank_manifest_sha256"] == sha(args.bank/"source-bank.json") and
            policy["bank"]["fine_receipt_sha256"] == sha(args.bank/"fine/receipt.json"), "Wrong formal bank")
    theta = np.asarray(row["theta"], dtype=np.float64)
    observation_path = args.cohort_work / "centers" / row["id"] / "receipt.json"
    # The deterministic axis work needs no G/P draw. If custody has not finished,
    # the correlation is verified during closeout against the immutable arrays.
    observations = registered_observations(observation_path, row, axes) if observation_path.is_file() else None
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    label_path = args.out / f"{row['id']}-axes.npz"
    receipt_path = args.out / f"{row['id']}-axes.json"
    require(not label_path.exists() and not receipt_path.exists(), "Formal axis receipt already exists")
    with TemporaryDirectory(dir=args.scratch, prefix=f"{row['id']}-axis-") as folder:
        hi, lo, scales, weights, numeric = covariance_and_map(args.bank, bank, gram, theta,
                                                               Path(folder), observations)
        axis_start = perf_counter()
        values, count = source_axis_labels(args.bank, bank, axes, hi, lo, scales, weights, numeric, row["id"])
    rows = axis_passes(values)
    with label_path.open("xb") as stream:
        np.savez_compressed(stream, **values)
    receipt = dict(schema="tdcii-v1961-d3-formal-axis-center-v1", protocol_sha256=PIN,
                   implementation_sha256=sha(__file__), registry_sha256=sha(args.cohort), center=row,
                   frames_sha256=sha(AXES), axes_payload_sha256=array_sha(axes),
                   bank_manifest_sha256=sha(args.bank / "source-bank.json"), coefficient_batches=BATCHES,
                   source_count=SOURCE_COUNT, independent_projection_agreements=count,
                   source_relative_error=0, original_historical_source_equivalence_passed=False,
                   numerical=numeric, axis_count=len(rows), each_budget=LIMITS,
                   axes_passed=sum(axis["passed"] for axis in rows), payload_sha256=sha(label_path),
                   observation_receipt_sha256=sha(observation_path) if observations is not None else None,
                   observation_raw_gp_sha256=observations["raw_GP_sha256"] if observations is not None else None,
                   generated_observations=0, physical_fit_started=False,
                   axis_seconds=perf_counter()-axis_start, spent_cpu_seconds=process_time()-cpu,
                   wall_seconds=perf_counter()-started)
    write(receipt_path, receipt)
    print(f"{row['id']}: {receipt['axes_passed']}/{AXIS_COUNT} axes passed with original gates", flush=True)


def known_answers():
    ref = method()
    c = np.array([[3/8, -1/2], [-1/4, 1/4]])
    s = np.array([[-1/8, 1/4], [3/4, 1/2]])
    zero = np.zeros_like(c)
    phase = ref.phase_reduce(quartic((c, zero, zero), (s, zero, zero), weight=.75))
    rays = ref.phase_reduce(ref.independent_quartic(c, s, zero, zero, zero, zero, .75))
    for index in range(c.shape[1]):
        target = Fraction(27, 128) * sum((Fraction(float(a))**2 + Fraction(float(b))**2)**2
                                         for a, b in zip(c[:, index], s[:, index], strict=True))
        for value, arith, _ in (phase, rays):
            require(abs(target - Fraction(float(value[index]))) <= Fraction(float(arith[index])),
                    "Quartic arithmetic fixture escaped the numerical interval")
    values = {key: np.ones((AXIS_COUNT, AXIS_COUNT) if key in ("gram", "gram_radius") else AXIS_COUNT)
              for key in LAYOUT}
    for key in values:
        if key.endswith("radius"):
            values[key] *= 1e-12
    require(all(row["passed"] for row in axis_passes(values)), "Known endpoint should pass")
    values["phase_white_radius"][0] = 2.1e-11
    values["four_ray"][1] *= 2
    values["four_ray_arithmetic_radius"][2] = 4.1e-11
    values["four_ray"][3] = 0
    require([row["axis"] for row in axis_passes(values) if not row["passed"]] == [0, 1, 2, 3],
            "A threshold or positivity failure escaped the exact endpoint auditor")
    return {"exact_phase_targets": c.shape[1], "rejects": ["whitening_allocation", "arithmetic_nonoverlap",
                                                          "arithmetic_allocation", "nonpositive_endpoint"]}


def aggregate(args, axes, registry):
    import csv

    known = known_answers()
    declared = set(registry)
    found = {p.name.removesuffix("-axes.json") for p in args.out.glob("*-axes.json")}
    require(found <= declared, "Extra axis receipt with absent registered center")
    closed, rows = {}, []
    for center, row in registry.items():
        if center not in found:
            continue
        path = args.out / f"{center}-axes.json"
        receipt = read(path)
        array_file = args.out / f"{center}-axes.npz"
        require(receipt["schema"] == "tdcii-v1961-d3-formal-axis-center-v1" and
                receipt["protocol_sha256"] == PIN and receipt["registry_sha256"] == sha(args.cohort) and
                receipt["implementation_sha256"] == sha(__file__) and receipt["center"] == row and
                receipt["payload_sha256"] == sha(array_file) and receipt["axes_payload_sha256"] == array_sha(axes) and
                receipt["axis_count"] == 256 and receipt["source_count"] == SOURCE_COUNT and
                receipt["coefficient_batches"] == BATCHES and receipt["independent_projection_agreements"] == 4096 and
                receipt["source_relative_error"] == 0 and receipt["each_budget"] == LIMITS and
                receipt["generated_observations"] == 0 and not receipt["physical_fit_started"], "Wrong axis receipt scope")
        observation_path = args.cohort_work / "centers" / center / "receipt.json"
        observations = registered_observations(observation_path, row, axes)
        for key in ("stationary_sha256", "foreground_weights_sha256", "foreground_weights"):
            require(observations[key] == receipt["numerical"][key], "Axis covariance differs from raw G/P custody")
        if receipt["observation_receipt_sha256"] is not None:
            require(receipt["observation_receipt_sha256"] == sha(observation_path) and
                    receipt["observation_raw_gp_sha256"] == observations["raw_GP_sha256"], "Raw G/P identity changed")
        with np.load(array_file, allow_pickle=False) as payload:
            proof = axis_passes(dict(payload))
        passed = sum(axis["passed"] for axis in proof)
        require(passed == receipt["axes_passed"], "Axis status differs under rational verification")
        for axis in proof:
            one = {"center": center, "role": row["role"], "layer": row["layer"],
                   "axis": axis["axis"], "group": axis["group"], "axis_within_group": axis["axis_within_group"],
                   "arithmetic_intervals_overlap": axis["arithmetic_intervals_overlap"], "passed": axis["passed"]}
            for method_name in ("phase", "four_ray"):
                item = axis[method_name]
                one.update({f"{method_name}_estimate": item["estimate"], f"{method_name}_lower": item["positive_lower"]})
                one.update({f"{method_name}_{key}_relative": value for key, value in item["relative"].items()})
            rows.append(one)
        closed[center] = dict(role=row["role"], layer=row["layer"], axes_passed=passed,
                              observation_receipt_sha256=sha(observation_path), raw_gp_sha256=observations["raw_GP_sha256"],
                              axis_file_sha256=receipt["payload_sha256"], axis_receipt_sha256=sha(path),
                              white_chart=dict(covariance=receipt["numerical"]["stationary_sha256"],
                                               weights=receipt["numerical"]["foreground_weights_sha256"],
                                               axes=receipt["axes_payload_sha256"],
                                               limbs=receipt["numerical"]["matrix_representation_sha256"]),
                              wall_seconds=receipt["wall_seconds"], cpu_seconds=receipt["spent_cpu_seconds"])
    require(rows, "No independently reviewed formal axes yet")
    with (args.out / "axis-bounds.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    axis_passed = sum(one["passed"] for one in rows)
    passed_all = set(closed) == declared and axis_passed == len(declared) * AXIS_COUNT
    write(args.out / "formal-axis-audit.json", dict(
        schema="tdcii-v1961-d3-formal-axis-audit-v1", protocol_sha256=PIN, registry_sha256=sha(args.cohort),
        verifier_sha256=sha(__file__), expected_centers=len(declared), terminal_centers=len(closed),
        expected_axis_count=len(declared)*AXIS_COUNT, audited_axis_count=len(rows), axes_passed=axis_passed,
        missing_centers=sorted(declared - set(closed)), limits=LIMITS, centers=closed, known_answers=known,
        axis_csv_sha256=sha(args.out/"axis-bounds.csv"), formal_axis_condition_passed=passed_all,
        physical_fit_started=False, original_sha256_failure_preserved=True, any_held_prior_stream_opened=False,
        completed_node_seconds=math.fsum(x["wall_seconds"] for x in closed.values()),
    ))
    print(f"Formal D3 axis evidence: {axis_passed}/{len(declared)*AXIS_COUNT} axes in {len(closed)}/39 centers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run-center", "aggregate", "known-answers"))
    parser.add_argument("--protocol", type=Path, default=D3_CONFIG)
    parser.add_argument("--cohort", type=Path, default=D3_RESULT / "registry.json")
    parser.add_argument("--cohort-work", type=Path, default=D3_RESULT)
    parser.add_argument("--out", type=Path, default=D3_RESULT / "axes")
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--center")
    args = parser.parse_args()
    if args.mode == "known-answers":
        print(json.dumps(known_answers(), indent=2))
        return
    axes = load_axes()
    policy = bind_protocol(args.protocol, axes)
    registry = fixed_centers(args.cohort, policy)
    if args.mode == "run-center":
        require(args.center in registry and args.bank is not None, "Unknown center or absent frozen source bank")
        build_center(args, axes, policy, registry[args.center])
    else:
        aggregate(args, axes, registry)


if __name__ == "__main__":
    main()
