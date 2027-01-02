#!/usr/bin/env python3
"""Prepare original D3 double-trace supervision and union observations by role."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_solve

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_physical import array_sha, digest, read, require, rng, walk_sources
from tdcii_v193_step065a_full_contraction_vector import matmul
from tdcii_v1961_d3_tensor import load_center, label_arrays


SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v1961-d3-physical-fit/protocol.json")
PLAN_SHA = "3f55d735b8a60235cee7466828c3144d8a32bdcf5e6afeea1ebb6c7ba83f8294"
ADMISSION = Path("results/research/route-b/v1961-d3-admission")
OUT = Path("results/research/route-b/v1961-d3-physical-fit/panel")
FRAMES = ADMISSION.parent / "v193-step064/frames.npz"
STATIONARY = SCRIPTS / "audit-tdcii-v193-step065a-cholesky-rounding.py"
COHORT_GENERATOR = SCRIPTS / "run-tdcii-v1961-d3-cohort.py"
SOURCE_CUSTODY = ADMISSION.parent / "v193-step065a-development-reference/bank-custody.json"
DIMENSION = 4740
ROLES = ("fit", "selection", "independent_retest")


def registration(plan, bank, panel):
    require(digest(PLAN) == PLAN_SHA, "D3 fit protocol changed")
    for file, sha in plan["provenance"].items():
        require(digest(file) == sha, f"Changed admitted input {file}")
    decision = read(ADMISSION / "closeout.json")
    require(decision["may_start_d3_physical_fit"] and decision["gates_met"] == 4
            and all(plan["held"].values()), "D3 admission or sealed stream policy changed")
    manifest = bank / "source-bank.json"
    require(digest(manifest) == plan["physical_data"]["bank_manifest_sha256"], "Unexpected rebuilt source bank")
    bank_receipt = read(SOURCE_CUSTODY)
    require(bank_receipt["historical_source_sha256_failed"]
            if "historical_source_sha256_failed" in bank_receipt
            else bank_receipt["original_sha256_gate_passed"] is False,
            "Historical SHA-256 failure must be preserved")
    require(bank_receipt["primary_and_backup_verified"] and bank_receipt["files"] == 738,
            "Missing rebuilt archive custody")
    runner = runpy.run_path(str(COHORT_GENERATOR))
    require(len(read(manifest)["coefficient_files"]) == 720, "Changed number of coefficient batches")
    diagnostic = plan["diagnostic_probes"]
    require(diagnostic["seed"] == 19616131 and diagnostic["count"] == 24
            and diagnostic["dimension"] == DIMENSION, "Probe rule differs from frozen D3 protocol")
    q = rng(diagnostic["seed"]).standard_normal((24, DIMENSION))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    role_policy = read(ADMISSION / "registry.json")
    for role in ROLES:
        require(plan["role_centers"][role] == [row["id"] for row in role_policy["centers"] if row["role"] == role],
                f"{role} roster differs from admission")
    panel.mkdir(parents=True, exist_ok=True)
    probes = panel / "probes.npy"
    receipt_path = panel / "preparation-lock.json"
    lock = dict(
        schema="tdcii-v1961-d3-physical-panel-lock-v1", plan_sha256=PLAN_SHA,
        preparer_sha256=digest(Path(__file__)), admission_sha256=digest(ADMISSION/"closeout.json"),
        registry_sha256=digest(ADMISSION/"registry.json"),
        stationary_sha256=digest(STATIONARY), gram_sha256=digest(FRAMES),
        cohort_generator_sha256=digest(COHORT_GENERATOR),
        bank_manifest_sha256=digest(manifest), source_custody_sha256=digest(SOURCE_CUSTODY),
        source_batch_count=720, sources=218547, panel_roles=plan["role_centers"],
        probe_seed=19616131, probe_frame_array_sha256=array_sha(q),
        covariance_rule="Binary64 original .064 balanced anchor, assembled as in the signed admission. "
                        "Center H/probe diagnostics have separate arithmetic and chart uncertainty.",
        H_rule="All-source precision-support contraction. Analytic fourth phase and independently weighted "
               "four-ray norm-polynomial closure must agree to 1e-10 relative in the represented chart.",
        D3_endpoint_rule="Use the signed two-route label intervals for complete tensor and original "
                         "directional admission gates. Panel H/probe values are auxiliary.",
        bank_sha256_verified_artifacts=738, legacy_and_held=plan["held"],
    )
    if receipt_path.exists():
        archived = read(receipt_path)
        require(archived["probe_frame_file_sha256"] == digest(probes), "Frozen probe payload altered")
        with probes.open("rb") as handle:
            stored = np.load(handle, allow_pickle=False)
        dtype_ok = stored.dtype == np.float64
        require(dtype_ok and np.array_equal(stored, q), "Probe realization changed")
        archived = {key: value for key, value in archived.items() if key not in ("frozen_utc", "probe_frame_file_sha256")}
        require(archived == lock, "Frozen D3 panel preparation changed")
    else:
        runner["bank_check"](bank, read(Path("configs/research/route-b/v1961-d3-admission/protocol.json")))
        with probes.open("xb") as handle:
            np.save(handle, q, allow_pickle=False)
        lock.update(frozen_utc=datetime.now(timezone.utc).isoformat(), probe_frame_file_sha256=digest(probes))
        runner["write"](receipt_path, lock)
    return q, role_policy, digest(receipt_path)


def role_authorization(role, out):
    if role == "fit":
        require(not (out.parent / "fit.json").exists(), "Fit role is already locked")
        return PLAN_SHA
    fit = out.parent / "fit.json"
    require(fit.is_file() and read(fit)["role"] == "fit", "Immutable fit receipt required before opening selection")
    if role == "selection":
        return digest(fit)
    selection = out.parent / "selection-lock.json"
    require(selection.is_file(), "Independent retest requires an immutable selection lock")
    lock = read(selection)
    require(lock["schema"] == "tdcii-v1961-d3-selection-lock-v1" and lock["fit_sha256"] == digest(fit),
            "Independent retest selection is inconsistent with frozen fit")
    require(lock["selection_sha256"] == digest(out.parent/"selection.json"), "Selection receipt cannot be replayed")
    return digest(selection)


def prepare_one(job):
    row, bank, out, probe, panel_pin, authorization = job
    center = row["id"]
    separate = out / f"{center}.json"
    output = out / f"{center}.npz"
    if separate.exists():
        receipt = read(separate)
        require(receipt["center"] == row and receipt["authorization_sha256"] == authorization
                and receipt["panel_lock_sha256"] == panel_pin and receipt["npz_sha256"] == digest(output),
                "Unexpected existing D3 center payload")
        return center, receipt["wall_seconds"]
    require(not output.exists(), "Unreceipted D3 panel artifact already exists")
    started, cpu = perf_counter(), process_time()
    observation_path = ADMISSION / "centers" / center / "receipt.json"
    source_path = observation_path.with_name("observations.npz")
    axis_receipt_path = ADMISSION / "axes" / f"{center}-axes.json"
    axis_packet_path = axis_receipt_path.with_suffix(".npz")
    custody = read(observation_path)
    checked = read(axis_receipt_path)
    isolation = read(ADMISSION / "isolation.json")["centers"][center]
    require(custody["center"] == checked["center"] == row and checked["axes_passed"] == 256
            and checked["payload_sha256"] == digest(axis_packet_path)
            and checked["observation_raw_gp_sha256"] == custody["raw_GP_sha256"]
            and isolation["receipt_sha256"] == digest(observation_path)
            and isolation["witness_sha256"] == custody["witness_sha256"] == digest(source_path),
            "Invalid observation/axis certificate or cross-role provenance")
    registered, register_radius = label_arrays(load_center(axis_packet_path))
    require(checked["numerical"]["stationary_positivity"]["positive_definite"], "No stationary dominance proof")
    with np.load(FRAMES, allow_pickle=False) as data:
        axes = data["f395-0__axis"].reshape(256, DIMENSION)
        union = data["f395-0__union"]
        overlap = data["f395-0__overlap"].reshape(256, 256)
    require(array_sha(axes) == checked["axes_payload_sha256"], "Admitted fixed axes changed")
    with np.load(source_path, allow_pickle=False) as data:
        raw = data["raw_GP"]
    require(raw.shape == (2, 16, DIMENSION) and array_sha(raw.transpose(0, 2, 1)) == custody["raw_GP_sha256"],
            "Raw observation chart changed")
    manifest = read(bank / "source-bank.json")
    source_roster = bank / manifest["source_ids_file"]["file"]
    require(digest(source_roster) == manifest["source_ids_file"]["sha256"], "Foreground ID set changed")
    roster = np.load(source_roster, allow_pickle=False)
    stationary = runpy.run_path(str(STATIONARY))["centered_stationary"]
    rounded, weights = stationary(row["theta"], manifest)
    require(array_sha(weights) == custody["foreground_weights_sha256"]
            and array_sha(rounded) == custody["stationary_sha256"], "Changed stationary chart or spectral weights")
    for weight, band in zip(weights, manifest["moments"], strict=True):
        target = bank / band["file"]
        require(digest(target) == band["sha256"], "Foreground band covariance changed")
        rounded += weight * np.load(target, mmap_mode="r", allow_pickle=False)
    covariance = (rounded + rounded.T) * 0.5
    raw_matrix_digest = array_sha(covariance)
    del rounded
    factor = DenseGaussian.factor(covariance)
    del covariance
    input_anchor_scale = array_sha(factor.scale)
    require(input_anchor_scale == checked["numerical"]["matrix_representation_sha256"]["scale"],
            "Original balanced chart scale changed")
    raw_flat = raw.reshape(32, DIMENSION)
    native_white = factor.whiten(raw_flat.T).T
    active = matmul(native_white, union.T)
    projected = matmul(raw_flat, factor.whiten_adjoint(union.T))
    direct_native = matmul(native_white, axes.T)
    axis_projection = matmul(active, overlap.T)
    active_error = relative(active, projected)
    reconstructed_axis = relative(direct_native, axis_projection)
    require(max(active_error, reconstructed_axis) <= 1e-10, "Raw and dual active projections disagree")
    directions = np.vstack((axes, probe))
    dual = factor.whiten_adjoint(directions.T)
    # Balanced precision avoids very large physical units in the products.
    precision = cho_solve((factor.lower, True), np.eye(DIMENSION), check_finite=False)
    precision = (precision + precision.T) * 0.5
    asymmetry = relative(matmul(factor.lower.T, matmul(precision, factor.lower)), np.eye(DIMENSION))
    require(asymmetry <= 1e-7, "Numerically unstable precision action in the auxiliary H chart")
    conditional_error = checked["numerical"]["factor_proof"][
        "inverse_congruence_initial_cholesky_displacement_frobenius_upper"]
    require(np.isfinite(conditional_error) and 0 <= conditional_error < 1e-4,
            "Admitted anchor positivity/action bound unavailable")
    context = SimpleNamespace(source_dir=bank, source=manifest, roster=roster, cache=None)
    local_precision = np.empty((0, 0))
    prior_support = None
    sums, rays, probes, alternate = [], [], [], []
    count, batches = 0, 0
    for index, _, columns, rows, c, s in walk_sources(context, weights):
        if prior_support is None or not np.array_equal(prior_support, columns):
            local_precision = np.ascontiguousarray(precision[np.ix_(columns, columns)])
            prior_support = columns
        count += len(rows)
        batches = index+1
        x, y = c/factor.scale[columns], s/factor.scale[columns]
        px, py = matmul(x, local_precision), matmul(y, local_precision)
        aa, bb = np.einsum("ij,ij->i", x, px), np.einsum("ij,ij->i", y, py)
        ab0, ab1 = np.einsum("ij,ij->i", x, py), np.einsum("ij,ij->i", y, px)
        require(np.all(aa >= 0) and np.all(bb >= 0), "Negative whitened source norm in H")
        cross = (ab0 + ab1)*0.5
        terms = (3.0*(aa**2+bb**2) + 2.0*aa*bb + 4.0*cross**2)*0.125
        ray_norm_plus = aa + bb + 2.0*ab0
        ray_norm_minus = aa + bb - 2.0*ab1
        terms_other = 0.25*(aa**2+bb**2) + 0.0625*(ray_norm_plus**2 + ray_norm_minus**2)
        sums.append(math.fsum(terms))
        rays.append(math.fsum(terms_other))
        lhs, rhs = matmul(c, dual[columns]), matmul(s, dual[columns])
        probes.append(np.sum(0.375 * (lhs**2 + rhs**2)**2, axis=0))
        alternate.append(np.sum(0.25*(lhs**4+rhs**4)+0.0625*((lhs+rhs)**4+(lhs-rhs)**4), axis=0))
    require(batches == 720 and count == 218547, "All-source H/diagnostic traversal is incomplete")
    total = math.fsum(sums)
    total_other = math.fsum(rays)
    probe_values = np.sum(probes, axis=0)
    probe_alt = np.sum(alternate, axis=0)
    require(total > 0 and total_other > 0 and np.all(probe_values > 0), "No positive all-source moments")
    trace_closure = abs(total-total_other)/total
    probe_closure = float(np.max(np.abs(probe_values-probe_alt)/probe_values))
    require(max(trace_closure, probe_closure) <= 1e-10, "Quadrature and direct phase moments disagree")
    # Compare moment signs and actual differences with the admitted axial labels.
    # The nominal balanced factor lacks their two-limb correction. Its analytic
    # anchor-to-exact error and the measured precision/projection closure are
    # exported as auxiliary diagnostics, with the upper side audited below.
    distance = float(np.max(np.abs(probe_values[:256]-registered)/registered))
    require(distance <= 1e-6, "Nominal H/diagnostic chart differs from certified admission axes")
    projected_error = conditional_error/(1.0-conditional_error)
    white_observation = float(np.max(np.linalg.norm(native_white, axis=1))) * projected_error
    # Phase L4 mean for an approximate anchor's unit action is bounded using
    # the exact-chart source covariance and rank-two fourth moment inequality.
    # This is the chart component only. The represented arithmetic is checked
    # with positive noncanceling formulas separately, without a certified FP64
    # precision-solve radius claim.
    delta_root = (1.5**0.25)*conditional_error
    b = probe_values[256:]
    h = b**0.25
    radius_chart = np.nextafter(delta_root*(4*h**3 + delta_root*(6*h*h + delta_root*(4*h+delta_root))), np.inf)
    gram = (probe @ axes.T)**4
    with TemporaryDirectory(dir=out, prefix=f".{center}-") as scratch:
        candidate = Path(scratch) / output.name
        np.savez_compressed(
            candidate, H=total, H_other=total_other, active_GP=active.reshape(2, 16, 256),
            probe_truth=b, probe_truth_other=probe_alt[256:], probe_gram=gram,
            probe_anchor_chart_radius=radius_chart,
        )
        import os
        os.link(candidate, output)
    from_run = runpy.run_path(str(COHORT_GENERATOR))
    receipt = dict(
        schema="tdcii-v1961-d3-physical-panel-center-v1", center=row, panel_lock_sha256=panel_pin,
        authorization_sha256=authorization, npz_sha256=digest(output), file_sha256=digest(output),
        observation_receipt_sha256=digest(observation_path), observation_file_sha256=digest(source_path),
        axis_receipt_sha256=digest(axis_receipt_path), signed_axis_payload_sha256=digest(axis_packet_path),
        source_count=count, batches=batches, raw_covariance_sha256=raw_matrix_digest,
        H=total, H_other=total_other, H_relative_quadrature_difference=trace_closure,
        max_probe_relative_quadrature_difference=probe_closure, probe_count=24,
        source_whitening_anchor_distance_frobenius_upper=conditional_error,
        normalized_precision_action_relative=asymmetry,
        represented_active_dual_relative=active_error, represented_axes_reprojected_relative=reconstructed_axis,
        nominal_to_signed_axis_max_relative=distance, nominal_active_anchor_action_abs_upper=white_observation,
        prior_exact_axis_radius_max=float(register_radius.max()),
        H_and_probe_scope="Auxiliary nominal FP64 chart, two algebraically independent phase contractions. "
                          "No full-dimensional source or arithmetic certificate is inferred from their agreement.",
        closed=True, held=read(PLAN)["held"],
        wall_seconds=perf_counter()-started, cpu_seconds=process_time()-cpu,
    )
    from_run["write"](separate, receipt)
    return center, receipt["wall_seconds"]


def relative(left, right):
    return float(np.linalg.norm(left-right) / np.linalg.norm(right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    plan = read(PLAN)
    probe, registry, panel_pin = registration(plan, args.bank, args.out)
    if args.freeze_only:
        print(f"Frozen D3 observation and moment preprocessing: {panel_pin}", flush=True)
        return
    lock_pin = role_authorization(args.role, args.out)
    rows = [row for row in registry["centers"] if row["role"] == args.role]
    require([row["id"] for row in rows] == plan["role_centers"][args.role] and len(rows) == 13,
            "Physical preprocessing role or denominator changed")
    jobs = [(row, args.bank, args.out, probe, panel_pin, lock_pin) for row in rows]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for center, wall in pool.map(prepare_one, jobs):
            print(f"{args.role} {center} prepared in {wall:.2f}s", flush=True)
    final = args.out / f"{args.role}-preparation.json"
    require(not final.exists(), "Role preparation receipt already exists")
    all_receipts = {row["id"]: digest(args.out / f"{row['id']}.json") for row in rows}
    result = dict(schema="tdcii-v1961-d3-physical-panel-role-v1", role=args.role,
                  panel_lock_sha256=panel_pin, authorization_sha256=lock_pin, centers_sha256=all_receipts,
                  n_centers=len(rows), n_G_P_pairs=16*len(rows), wall_seconds=perf_counter()-start,
                  held=plan["held"])
    runpy.run_path(str(COHORT_GENERATOR))["write"](final, result)


if __name__ == "__main__":
    main()
