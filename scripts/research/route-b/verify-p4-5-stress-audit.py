#!/usr/bin/env python3
"""Recheck the original P4.5 stress probes on identical covariance blocks."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import runpy
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowSettings, evaluate_corrected_likelihood, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/p4.5-stress-audit.json"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_paths(root, entries):
    paths = {key: root / item["path"] for key, item in entries.items()}
    for key, path in paths.items():
        if digest(path) != entries[key]["sha256"]:
            raise ValueError(f"Pinned input changed: {path}")
    return paths


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def canonical_blocks(covariance):
    scale = np.max(np.abs(covariance), axis=(-2, -1))
    scaled = covariance / scale[..., None, None]
    return scale, 0.5 * (scaled + scaled.swapaxes(-1, -2))


def decimal_logpdf(delta, blocks, scale, logdet, digits):
    """Direct high-precision Cholesky on the exact float64 input blocks."""
    dimension = delta.shape[-1]
    convert = Decimal.from_float
    with localcontext() as context:
        context.prec = digits
        contribution = Decimal(0)
        for x, c, s in zip(delta.reshape(-1, dimension), blocks.reshape(-1, dimension, dimension),
                           scale.ravel(), strict=True):
            chol = [[Decimal(0)] * dimension for _ in range(dimension)]
            whitened = []
            whitening_scale = convert(float(s)).sqrt()
            for i in range(dimension):
                for j in range(i + 1):
                    entry = convert(float(c[i, j])) - sum(chol[i][k] * chol[j][k] for k in range(j))
                    chol[i][j] = entry.sqrt() if i == j else entry / chol[j][j]
                residual = convert(float(x[i])) / whitening_scale
                whitened.append((residual - sum(chol[i][k] * whitened[k] for k in range(i))) / chol[i][i])
            contribution += (2 * sum(chol[i][i].ln() for i in range(dimension))
                             + dimension * convert(float(s)).ln()
                             + sum(value**2 for value in whitened))
        normalizer = convert(float(np.log(2 * np.pi))) * delta.size
        return float(-0.5 * float(normalizer + contribution) + logdet)


def metric(rows, anchor, exact_count):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["variant"], row["sample"], row["control"])
        errors = groups[key]
        point = row["point"]
        error = float(row["signed_error"])
        if point in errors or not np.isfinite(error):
            raise ValueError(f"Invalid duplicate or nonfinite result for {key}/{point}")
        errors[point] = error
    result = {}
    for (variant, sample, control), errors in groups.items():
        if len(errors) != exact_count or anchor not in errors:
            raise ValueError(f"Incomplete candidate scan for {variant}/{sample}/{control}")
        worst = max(errors, key=lambda point: abs(errors[point] - errors[anchor]))
        result.setdefault(variant, {})[f"{sample}/{control}"] = {
            "points": len(errors), "maximum_absolute_error": max(map(abs, errors.values())),
            "maximum_anchored_delta_error": abs(errors[worst] - errors[anchor]),
            "maximum_pairwise_delta_error": max(errors.values()) - min(errors.values()),
            "worst_anchored_point": worst,
        }
    return result


def evaluate_stress(spec, base, inputs, p4_5, helpers, schedule, chosen):
    strict = FlowSettings(terminal_time=chosen["terminal_time"], **base["reference_solver"])
    solver_order = base["combined_selection_order"]
    rows, diagnostic = [], []
    # Reuse physical input and candidate assembly with only the old mean-shift definition.
    cases_config = {**base, "observations": {name: "matched_null" for name in spec["observations"]},
                    "shift_controls": []}
    tally = defaultdict(int)
    for case in p4_5["pilot_cases"](cases_config, inputs, helpers, schedule):
        tally[case.sample] += 1
        x, covariance = case.x, case.covariance
        sign = np.where(np.arange(x.size).reshape(x.shape) % 2 == 0, 1., -1.)
        shift = (spec["stress_marginal_sd_fraction"] * sign
                 * np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1)))
        mean = case.mean + shift
        target = GaussianVPReference(mean, covariance, schedule)
        field = CorrectedScore(case.reference, GaussianScoreDifference(case.reference, target))
        scale, sym = canonical_blocks(covariance)
        direct = (helpers["direct_block_evaluation"]((x - mean) / np.sqrt(scale)[..., None], sym)[2]
                  - 0.5 * x.shape[-1] * np.log(scale).sum() + case.log_abs_det)
        strict_result = evaluate_corrected_likelihood(
            x, case.reference, field, schedule, lambda state, time: target.evaluate(state, time).logpdf,
            strict, log_abs_det=case.log_abs_det,
        )
        if abs(strict_result.log_b - direct) >= base["gates"]["strict_absolute"]:
            raise ValueError(f"Strict stress reference failed for {case.sample}/{case.point}")
        row = {"sample": case.sample, "control": "original_marginal_axis_shift", "point": case.point}
        for label in solver_order:
            settings = FlowSettings(terminal_time=chosen["terminal_time"], **base["fast_solvers"][label])
            # Exercise the actual public likelihood with the selected terminal,
            # instead of substituting an offset into a previously solved result.
            actual = evaluate_corrected_likelihood(
                x, case.reference, field, schedule, standard_normal_logpdf, settings,
                log_abs_det=case.log_abs_det,
            )
            rows.append({**row, "variant": label, "log_density": actual.log_b,
                         "reference_log_density": strict_result.log_b,
                         "signed_error": actual.log_b - strict_result.log_b, "nfe": actual.flow.nfe})
        rows.append({**row, "variant": "strict_vs_direct", "log_density": strict_result.log_b,
                     "reference_log_density": direct, "signed_error": strict_result.log_b - direct,
                     "nfe": strict_result.flow.nfe})
        if case.point == spec["high_precision_point"]:
            high = decimal_logpdf(x - mean, sym, scale, case.log_abs_det, spec["decimal_digits"])
            old = helpers["direct_block_evaluation"](x - mean, covariance)[2] + case.log_abs_det
            represented = target.evaluate(x, 0.0).logpdf + case.log_abs_det
            strict_gate = base["gates"]["strict_absolute"]
            error = max(abs(high - direct), abs(high - represented), abs(high - strict_result.log_b))
            if error >= strict_gate:
                raise ValueError(f"Decimal reference gate failed for {case.sample}: {error:g} >= {strict_gate:g}")
            diagnostic.append({"sample": case.sample, "point": case.point,
                               "tested_block_condition": target.max_block_condition,
                               "old_direct_logpdf": old, "canonical_decimal_logpdf": high,
                               "canonical_float64_cholesky_logpdf": direct,
                               "canonical_spectral_logpdf": represented, "strict_ode_logpdf": strict_result.log_b,
                               "old_to_canonical_delta": old - high,
                               "canonical_ode_absolute_error": abs(strict_result.log_b - high)})
    if set(tally) != set(spec["observations"]) or len(diagnostic) != len(tally):
        raise ValueError("Missing original stress probes")
    return rows, diagnostic, dict(tally)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load(args.config)
    paths = checked_paths(ROOT, spec["inputs"])
    base, prior = load(paths["p4_5_config"]), load(paths["p4_5_report"])
    if prior["status"] != "pass_p4_5_engineering_error_budget":
        raise ValueError("Missing accepted P4.5 report")
    old = read_csv(paths["initial_stress"])
    if {row["sample"] for row in old} != set(spec["observations"]) or any(
        row["point"] != spec["high_precision_point"] for row in old
    ):
        raise ValueError("Stress audit does not match the original failures")
    tables = checked_paths(paths["p4_5_report"].parent, {
        name: {"path": name, "sha256": sha} for name, sha in prior["table_sha256"].items()
    })
    p4_5 = runpy.run_path(str(paths["p4_5_verifier"]))
    inputs = checked_paths(ROOT, base["inputs"])
    helpers = runpy.run_path(str(inputs["p4_2_verifier"]))
    p4_2 = load(inputs["p4_2_config"])
    candidates = load(checked_paths(ROOT, p4_2["inputs"])["candidate_points"])
    exact_count, anchor = len(candidates["points"]), candidates["anchor"]
    baseline = metric(read_csv(tables["combined-scan.csv"]), anchor, exact_count)
    jax.config.update("jax_enable_x64", True)
    rows, diagnostic, tally = evaluate_stress(
        spec, base, inputs, p4_5, helpers, VPSchedule(**p4_2["schedule"]), prior["selected"],
    )
    if set(tally.values()) != {exact_count}:
        raise ValueError("Original stress coverage differs from the fixed matrix")
    for row in diagnostic:
        previous = next(item for item in old if item["sample"] == row["sample"] and float(item["rtol"]) == 1e-11)
        np.testing.assert_allclose(row["old_direct_logpdf"], float(previous["reference_log_density"]),
                                   atol=1e-5, rtol=0)
        np.testing.assert_allclose(row["strict_ode_logpdf"], float(previous["log_density"]),
                                   atol=1e-5, rtol=0)
    stress = metric(rows, anchor, exact_count)
    pooled = {
        label: max(
            row["maximum_pairwise_delta_error"]
            for table in (baseline, stress) for row in table[label].values()
        )
        for label in base["combined_selection_order"]
    }
    passing = [label for label in base["combined_selection_order"]
               if pooled[label] < base["gates"]["delta_loglike_absolute"]]
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "original-stress-scan.csv"
    p4_5["write_csv"](output, rows)
    if not passing:
        raise RuntimeError(f"All registered solver options fail the extended pairwise gate: {pooled}")
    label = passing[0]
    report = {
        "status": "pass_p4_5_original_stress_and_pairwise_audit",
        "source_revision": spec["source_revision"], "config_sha256": digest(args.config),
        "verifier_sha256": digest(Path(__file__)), "stress_counts_by_sample": tally,
        "stress_csv_sha256": digest(output), "reference_diagnosis": diagnostic,
        "precision_digits": spec["decimal_digits"], "anchoring": anchor,
        "pairwise_gate": base["gates"]["delta_loglike_absolute"],
        "published_p4_5_pairwise_checks": baseline, "original_stress_checks": stress,
        "pooled_maximum_pairwise_error": pooled, "eligible_solver_labels": passing,
        "selected": {**prior["selected"], "label": label, **base["fast_solvers"][label]},
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], label, flush=True)


if __name__ == "__main__":
    main()
