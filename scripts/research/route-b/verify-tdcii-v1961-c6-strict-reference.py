#!/usr/bin/env python3
"""Audit immutable current-library receipts using exact stored-endpoint arithmetic."""

import argparse
from decimal import Decimal, localcontext
from hashlib import file_digest
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


RESULTS = Path("results/research/route-b")
OLD = RESULTS / "v1961-d2-variance-pilot/c6-current"
HISTORY = OLD.parent / "c6-history/verification.json"
ORIGINAL = Path("configs/research/route-b/v193-step062/protocol.json")
WITNESS = RESULTS / "v193-step062/solver-witness.npz"
PIN = "04e5ee49c96672638e3512746e90d13b7ed60599a49009644bf50e1c42ba3e3b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def array(value, shape):
    a = np.asarray(value, dtype=np.float64)
    require(a.shape == shape and np.isfinite(a).all(), f"Invalid {shape} evidence array")
    return a


def decimal(value):
    return Decimal.from_float(float(value))


def difference(column, stencil):
    return sum(weight * column[node] for node, weight in stencil)


def row_metrics(row, old, original_verdict, limits, n):
    """Verify reference normalization and geometry without the numerical runner."""
    gaussian, quad = array(row["gaussian"], (3, n)), array(row["quad"], (3, n))
    logdet = array(row["logdet"], (3,))
    rho = array(row["ratio"], (2, 2, n))
    require(np.min(quad) >= 0, "Negative quadratic")
    explicit = (1580 * math.log(6.0) - .5 *
                (4740 * math.log(2 * math.pi) + logdet[:, None] + quad))
    values = np.empty((3, 3, n))
    values[:, 0, :] = gaussian
    values[0, 1:, :] = gaussian[0] + rho[0]
    values[1, 1:, :] = gaussian[1] + rho[1]
    values[2, 1:, :] = gaussian[2] + rho[1]
    candidate = np.vstack((array(old["candidate"]["D"], (n,)), array(old["candidate"]["B"], (2, n))))
    independent_ratio = array(old["independent_candidate"]["ratio"], (2, n))
    report = {
        "normalization_abs": float(np.abs(explicit - gaussian).max()),
        "white_relative": float(array(row["white_relative"], (n,)).max()),
        "projection_absolute": float(array(row["projection_abs"], (2, n)).max()),
        "candidate_original_algebra": max(original_verdict["maxima"]["algebra"][key] for key in
                                         ("native", "raw_blas", "raw_compensated")),
        "candidate_white_relative": original_verdict["maxima"]["white_relative"],
        "alternate_vs_primary_density": float(np.abs(values[1] - values[0]).max()),
        "lu_vs_primary_density": float(np.abs(values[2] - values[0]).max()),
        "alternate_vs_primary_ratio": float(np.abs(rho[1] - rho[0]).max()),
        "candidate_vs_primary_density": float(np.abs(candidate - values[0]).max()),
        "original_scalar_vs_archived_density": float(np.abs(gaussian[0] - old["direct_cholesky"]["D"]).max()),
        "oracle_ratio_vs_old": float(np.abs(rho[0] - old["direct_cholesky"]["ratio"]).max()),
    }
    metric_limits = {
        "normalization_abs": limits["zero_correction_absolute_nat_max"],
        "white_relative": limits["per_rhs_white_relative"],
        "projection_absolute": limits["projection_absolute"],
        "candidate_original_algebra": limits["original_algebra_relative"],
        "candidate_white_relative": limits["per_rhs_white_relative"],
        "alternate_vs_primary_density": limits["density_absolute_nat"],
        "lu_vs_primary_density": limits["density_absolute_nat"],
        "alternate_vs_primary_ratio": limits["logratio_absolute_nat"],
        "candidate_vs_primary_density": limits["density_absolute_nat"],
        "original_scalar_vs_archived_density": limits["density_absolute_nat"],
        "oracle_ratio_vs_old": limits["logratio_absolute_nat"],
    }
    require(original_verdict["accepted"] and original_verdict["node"] == row["index"], "Unapproved candidate node")
    require(row["passed"] and set(row["metrics"]) == {
        "white_relative", "projection_abs", "formula_ratio_abs", "dual_density_abs",
        "candidate_density_abs", "zero_correction_abs"}, "Missing runner gate")
    for key, value in row["metrics"].items():
        require(math.isfinite(value) and value >= 0, f"Invalid metric {key}")
    require(row["metrics"]["formula_ratio_abs"] <= limits["logratio_absolute_nat"] and
            row["metrics"]["zero_correction_abs"] == 0, "Ratio or zero-correction identity failed")
    require(all(value <= metric_limits[key] for key, value in report.items()), "Reference node exceeded a limit")
    return np.concatenate((values, candidate[None]), axis=0), independent_ratio, report


def budgets(values, candidate_ratio, independent_ratio, pairs, stencils, steps):
    """Apply each signed endpoint formula before constructing additive absolute bounds."""
    target_count, _, columns = values.shape[1:]
    pair_errors = np.empty((3, target_count, len(pairs), columns))
    pair_allowance = np.empty((target_count, len(pairs), columns))
    scores = np.empty((target_count, 3, 3, columns))
    scaled_curves = np.empty_like(scores)
    scores_signed = np.empty((3, *scores.shape))
    curves_signed = np.empty_like(scores_signed)
    with localcontext() as ctx:
        ctx.prec = 85
        for target in range(target_count):
            for obs in range(columns):
                levels = [[decimal(value) for value in row] for row in values[:, target, :, obs]]
                primary, other = levels[0], [levels[3], levels[1], levels[2]]
                errors = [[a - b for a, b in zip(path, primary, strict=True)] for path in other]
                uncertainty = [Decimal(0)] * len(primary) if target == 0 else [
                    abs(decimal(a) - decimal(b)) for a, b in zip(candidate_ratio[target-1, :, obs],
                                                                 independent_ratio[target-1, :, obs], strict=True)]
                for index, (left, right) in enumerate(pairs):
                    pair_errors[:, target, index, obs] = [float(row[right] - row[left]) for row in errors]
                    pair_allowance[target, index, obs] = float(uncertainty[right] + uncertainty[left])
                for direction, direction_nodes in enumerate(stencils):
                    for index, (left, right) in enumerate(direction_nodes):
                        h = decimal(steps[index])
                        weights = ((int(left), -1), (int(right), 1))
                        curve = ((int(left), 1), (0, -2), (int(right), 1))
                        ref_curvature = difference(primary, curve) / (h*h)
                        scaled = max(Decimal(1), abs(ref_curvature))
                        signed_score = [difference(row, weights) / (2*h) for row in errors]
                        signed_curve = [difference(row, curve) / (h*h) for row in errors]
                        allowance = (uncertainty[left] + uncertainty[right]) / (2*h)
                        curve_allowance = (uncertainty[left] + 2*uncertainty[0] + uncertainty[right]) / (h*h)
                        loc = (target, direction, index, obs)
                        scores_signed[(slice(None), *loc)] = list(map(float, signed_score))
                        curves_signed[(slice(None), *loc)] = list(map(float, signed_curve))
                        scores[loc] = float(sum(map(abs, signed_score)) + allowance)
                        scaled_curves[loc] = float((sum(map(abs, signed_curve)) + curve_allowance) / scaled)
    return dict(signed_pair=pair_errors, pair_ratio_allowance=pair_allowance,
                total_pair=np.abs(pair_errors).sum(axis=0) + pair_allowance,
                signed_score=scores_signed, signed_curvature=curves_signed,
                total_score=scores, scaled_total_curvature=scaled_curves)



def known_answer():
    """A dyadic fixture distinguishes signed error from cancellation and scales curvature."""
    center_values = np.square(np.arange(4, dtype=np.float64))
    values = np.broadcast_to(center_values[None, None, :, None], (4, 3, 4, 2)).copy()
    values[3, :, 1] += 0.25
    values[1, :, 1] -= 0.125
    values[2, :, 1] += 0.0625
    rho0 = np.zeros((2, 4, 2))
    rho1 = np.zeros_like(rho0)
    rho1[:, 1] = 0.03125
    pairs = np.array(list(combinations(range(4), 2)))
    stencils = np.tile([1, 2], (3, 3, 1))
    report = budgets(values, rho0, rho1, pairs, stencils, np.array([.5, .25, .125]))
    require(np.all(report["signed_pair"][:, :, 0, 0] == np.array([.25, -.125, .0625])[:, None]),
            "Synthetic signed pair does not match its known answer")
    expected = np.array([.4375, .46875, .46875])[:, None]
    require(np.array_equal(report["total_pair"][:, 0], np.broadcast_to(expected, (3, 2))) and
            np.array_equal(report["total_score"][:, 0, 0], np.broadcast_to(expected, (3, 2))) and
            np.allclose(report["scaled_total_curvature"][:, 0, 0], expected / 5, rtol=0, atol=2e-17),
            "Synthetic total budget or scaled curvature does not match its known answer")
    return dict(passed=True, pair_cases=6, stencil_cases=9, targets=3, observations=2)


def report_metrics(data, e0, pairs, near, boundaries, groups, targets, limits):
    total, signed = data["total_pair"], data["signed_pair"]
    index_far, = np.flatnonzero(np.all(pairs == [21, 25], axis=1))
    require(not near[index_far], "Changed far anchor pair")
    output = {}
    for target, label in enumerate(targets):
        results = {}
        for group, (a, b) in groups.items():
            part = slice(a, b)
            e0_group = float(np.sqrt(np.mean(np.square(e0[:, part]))))
            require(e0_group > 0, "Missing positive matched-to-reference E0")
            score = data["total_score"][target, :, :, part]
            curvature = data["scaled_total_curvature"][target, :, :, part]
            extreme = np.unravel_index(np.argmax(curvature), curvature.shape)
            metrics = {
                "pair_rmse": float(np.sqrt(np.mean(np.square(total[target, :, part])))),
                "near_peak": float(total[target, near, part].max()),
                "far_peak": float(total[target, ~near, part].max()),
                "dual_reference_pair_peak": float(np.abs(signed[1:, target, :, part]).max()),
                "direction_peak": float(score.max()), "scaled_curvature_peak": float(curvature.max()),
            }
            thresholds = {
                "pair_rmse": min(limits["pair_rmse_absolute_nat_cap"], limits["pair_rmse_fraction_e0_cap"] * e0_group),
                "near_peak": limits["near_and_far_peak_nat"], "far_peak": limits["near_and_far_peak_nat"],
                "dual_reference_pair_peak": limits["dual_reference_nat"], "direction_peak": limits["direction_nat"],
                "scaled_curvature_peak": limits["curvature"],
            }
            verdict = {k: math.isfinite(metrics[k]) and metrics[k] <= v for k, v in thresholds.items()}
            results[group] = dict(pair_denominator=len(pairs)*(b-a), stencil_denominator=9*(b-a), E0=e0_group,
                                  metrics=metrics, limits=thresholds, gates=verdict, passed=all(verdict.values()),
                                  registered_far_21_25=float(total[target, index_far, part].max()),
                                  worst_curvature=[*map(int, extreme[:2]), int(extreme[2]+a)],
                                  worst_curvature_nodes=boundaries[extreme[:2]].tolist())
        output[label] = results
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "runner", "raw", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    fixture = known_answer()
    require(sha(args.protocol) == PIN, "Changed registered protocol")
    cfg = read(args.protocol)
    require(all(sha(Path(path)) == value for path, value in cfg["pinned_inputs_sha256"].items()), "Frozen file differs")
    context_file = args.raw / "context.json"
    context = read(context_file)
    old_context = read(OLD / "raw/context.json")
    require(context["protocol_sha256"] == PIN and context["runner_sha256"] == sha(args.runner) and
            context["bank"] == cfg["pinned_bank_inputs_sha256"] and context["sealed"] == cfg["sealed"] and
            context["rhs_sha256"] == old_context["rhs_sha256"] and
            context["eligible_preflight_sha256"] == cfg["pinned_inputs_sha256"][str(OLD / "verification.json")],
            "Receipt context is inconsistent")
    history = read(HISTORY)
    require(not history["formal_history_gate_issued"] and history["byte_identical_originals_recovered"] == 0,
            "History seal differs")
    archived = read(OLD / "verification.json")
    require(archived["current_bank_pass"] and not archived["formal_c62a_issued"], "Candidate source is not eligible")
    panel = read(ORIGINAL)["panel"]
    with np.load(WITNESS, allow_pickle=False) as witness:
        theta, pairs, near, stencils, steps, matched = (witness[k] for k in (
            "theta", "pair_indices", "pair_is_near", "near", "steps", "f395-0__matched__logpdf"))
    require(np.array_equal(theta[:26], panel["theta"]) and np.array_equal(pairs, list(combinations(range(26), 2))) and
            np.array_equal(near, panel["pair_is_near"]) and int(near.sum()) == 171 and
            np.array_equal(stencils, panel["near"]) and np.array_equal(steps, [1/128, 1/256, 1/512]),
            "A parameter pair, stencil or input node changed")
    nodes = [args.raw / f"node-{index:02}.json" for index in range(30)]
    require(sorted(args.raw.glob("node-*.json")) == nodes, "Missing, duplicate or extra immutable receipt")
    densities, candidate_ratio, independent_ratio, reports = [], [], [], []
    for index, path in enumerate(nodes):
        raw, old = read(path), read(OLD / "raw" / path.name)
        require(raw["index"] == index and np.array_equal(raw["theta"], theta[index]) and
                raw["context_sha256"] == sha(context_file) and
                raw["archived_node_sha256"] == cfg["pinned_inputs_sha256"][str(OLD / "raw" / path.name)] and
                raw["covariance_sha256"] == old["artifact_sha256"]["covariance"] and
                raw["lower_sha256"] == old["artifact_sha256"]["native_lower"] and
                raw["lower_white_sha256"] == old["direct_cholesky"]["white_sha256"], "Reference identity differs")
        rows, ratio, summary = row_metrics(raw, old, archived["nodes"][index], cfg["limits"], 66)
        densities.append(rows)
        candidate_ratio.append(old["candidate"]["ratio"])
        independent_ratio.append(ratio)
        times = raw["elapsed_s"]
        require(all(math.isfinite(value) and value >= 0 for value in times.values()), "Invalid timing")
        reports.append(dict(node=index, **summary, elapsed_s=times))
    values = np.stack(densities, axis=2)
    data = budgets(values, np.stack(candidate_ratio, axis=1), np.stack(independent_ratio, axis=1), pairs, stencils, steps)
    left, right = pairs.T
    e0 = (matched[right] - matched[left]) - (values[0, 0, right] - values[0, 0, left])
    groups = report_metrics(data, e0, pairs, near, stencils, cfg["groups"], cfg["targets"], cfg["limits"])
    passed = all(group["passed"] for target in groups.values() for group in target.values())
    args.out.mkdir(exist_ok=False, parents=True)
    archive = args.out / "contrasts.npz"
    np.savez_compressed(archive, pairs=pairs, near=near, stencils=stencils, steps=steps, baseline_e0=e0, **data)
    report = dict(
        schema="tdcii-v1961-c62a-current-reference-receipt-v1", protocol_sha256=PIN,
        verifier_sha256=sha(Path(__file__)), runner_sha256=context["runner_sha256"],
        context_sha256=sha(context_file), raw_receipts_sha256={p.name: sha(p) for p in nodes},
        contrasts_sha256=sha(archive), independent_reduction_known_answer=fixture,
        positive_reference_orientation="lower triangular XYZ2",
        reference_methods=["lower Cholesky with scalar reduction", "BLAS DTRSM on original lower chart with scalar reduction",
                           "pivoted LU with scalar reduction and DTRSM B chart"],
        signed_error_order=["candidate-primary", "DTRSM-primary", "LU-primary"],
        denominators=cfg["denominators"], nodes=reports, groups=groups,
        node_maxima={key: max(row[key] for row in reports) for key in reports[0] if key not in ("node", "elapsed_s")},
        total_node_elapsed_s=sum(sum(row["elapsed_s"].values()) for row in reports),
        independent_current_reference_passed=passed, historical_acceptance_changed=False,
        formal_c62a_issued=False, production_timing_issued=False, new_physical_observations=0,
        seal=cfg["sealed"],
    )
    (args.out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("denominators", "node_maxima", "groups",
                                               "independent_current_reference_passed")}, indent=2))
    require(passed, "Independent current-library reference failed an original signed-difference budget")


if __name__ == "__main__":
    main()
