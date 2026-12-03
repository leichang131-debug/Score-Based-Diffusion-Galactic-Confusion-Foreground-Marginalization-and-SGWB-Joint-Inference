#!/usr/bin/env python3
"""Compare the registered fast physical flow with archived strict results."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy

import jax
import numpy as np

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import load_inference
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

STRICT = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-p5-strict-ode.py")))
ROOT, RESULTS, MATRIX, HANDOFF, PARAMETERS, digest = (
    STRICT[k] for k in ("ROOT", "RESULTS", "MATRIX", "HANDOFF", "PARAMETERS", "digest"))
CONFIG = ROOT / "configs/research/route-b/tdcii-p5-error-separation.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining-matrix", action="store_true",
                        help="Compare fast, strict and tighter settings on every remaining validation pair")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    config = json.loads(CONFIG.read_text())
    matrix = json.loads(MATRIX.read_text())
    reference_path = RESULTS / "p5-tdcii-strict-ode/verification.json"
    reference_sha = digest(reference_path, config["strict_reference_sha256"])
    strict = json.loads(reference_path.read_text())
    matrix_sha = digest(MATRIX, strict["matrix_sha256"])
    digest(PARAMETERS, strict["parameters_sha256"])
    digest(args.cohort / "fit-manifest.json", matrix["fit_manifest_sha256"])
    white_path = args.cohort / "whitening-frequency.npz"
    digest(white_path, matrix["whitening_file_sha256"])
    white = FixedWhitening.load(white_path)
    if white.fingerprint != matrix["whitening_fingerprint"] or strict["status"] != "passed":
        raise ValueError("Unqualified strict input")
    handoff = json.loads(HANDOFF.read_text())["observation"]
    paths = [ROOT / handoff["paths"][k] for k in ("matrix", "engineering_fixture", "band_cache")]
    pair, = [r for r in matrix["observations"] if r["smoke"]]
    if strict["realization_id"] != pair["id"] or strict["archive_sha256"] != pair["sha256"]:
        raise ValueError("Strict output belongs to a different observation")
    solver = matrix["protocol"]["solver"]
    settings = FlowSettings(start_time=solver["start_time"], terminal_time=solver["terminal_time"],
                            **solver["candidate_fast"])
    limit = matrix["protocol"]["gates"]["fast_pair_max_abs_nat_lt"]
    models = {"A-matched": lambda _: zero_residual}
    for name, spec in matrix["models"].items():
        path = ROOT / spec["path"]
        digest(path, spec["sha256"])
        m, w = load_inference(path, spec["training_identity"], whitening=white)
        def bind(condition, model=m, weights=w, evaluate=jax.jit(m.evaluate)):
            return model.bind(weights, condition, evaluator=evaluate)
        models[name] = bind

    precise = replace(settings, **solver["strict"])
    tighter = replace(settings, **solver["strict_comparison"])
    results = {}
    selected = [row for row in matrix["observations"] if not row["smoke"]] if args.remaining_matrix else [pair]
    for current in selected:
        groups = {}
        for law in matrix["protocol"]["laws"]:
            groups[law] = {}
            for name, bind in models.items():
                target = RouteBTarget.from_tdcii_paired(
                    *paths, args.cohort / current["archive"], current["id"], law, whitening=white,
                    parameters=ParameterContract.load(PARAMETERS), schedule=VPSchedule(**matrix["vp_schedule"]),
                    settings=settings, bind_residual=bind, terminal_logpdf=lambda _, x, t: standard_normal_logpdf(x, t),
                    expected_observation_sha256=current["sha256"], expected_role="validation",
                    expected_seed_namespace=matrix["validation_seed_namespace"], **handoff["fingerprints"])
                rows = []
                strict_rows = (strict["observations"][law][name]["rows"] if current["smoke"]
                               else [None] * len(current["points"]))
                precise_target = replace(target, settings=precise)
                tighter_target = replace(target, settings=tighter)
                for point, archived in zip(current["points"], strict_rows, strict=True):
                    if archived is not None and point["label"] != archived["label"]:
                        raise ValueError("Strict candidate ordering differs from matrix")
                    r = target.evaluate(point["theta_code"])
                    if archived is None:
                        p0 = precise_target.evaluate(point["theta_code"])
                        p1 = tighter_target.evaluate(point["theta_code"])
                        ref = {"log_g": p1.log_g, "log_r": p1.log_r}
                        check = {"strict_minus_tighter_nat": p0.log_r - p1.log_r,
                                 "strict_nfe": p0.flow.nfe, "tighter_nfe": p1.flow.nfe}
                    else:
                        ref = archived["strict_comparison"]
                        check = {}
                    if abs(r.log_g - ref["log_g"]) > 1e-8:
                        raise ValueError("Gaussian reference differs between runs")
                    rows.append({"label": point["label"], "log_g": r.log_g, "log_b": r.log_b, "log_r": r.log_r,
                                 "strict_log_r": ref["log_r"], "fast_minus_strict_nat": r.log_r-ref["log_r"],
                                 "nfe": r.flow.nfe, "elapsed_seconds": r.elapsed_seconds} | check)
                errors = [r["fast_minus_strict_nat"] for r in rows]
                span = float(np.ptp(errors))
                groups[law][name] = {"max_pair_error_nat": span, "max_absolute_error_nat": max(map(abs, errors)),
                                      "passed": span < limit, "rows": rows}
                if not current["smoke"]:
                    strict_errors = [r["strict_minus_tighter_nat"] for r in rows]
                    strict_limit = matrix["protocol"]["gates"]["strict_pair_max_abs_nat_lt"]
                    numbers = groups[law][name]
                    numbers["strict_pair_max_nat"] = float(np.ptp(strict_errors)) if len(rows) > 1 else None
                    numbers["strict_absolute_max_nat"] = max(map(abs, strict_errors))
                    if len(rows) == 1:
                        numbers["max_pair_error_nat"] = None
                    numbers["passed"] = (span < limit and numbers["strict_absolute_max_nat"] < strict_limit
                                         and (numbers["strict_pair_max_nat"] or 0.) < strict_limit)
                    if len(rows) == 1:
                        numbers["passed"] = numbers["passed"] and numbers["max_absolute_error_nat"] < limit
                print(current["id"], law, name, span, flush=True)
        results[current["id"]] = groups
    report = {"status": "passed" if all(x["passed"] for pair_cases in results.values()
                                        for models_by_law in pair_cases.values()
                                        for x in models_by_law.values()) else "failed",
              "matrix_sha256": matrix_sha, "strict_report_sha256": reference_sha, "config_sha256": digest(CONFIG),
              "runner_sha256": digest(Path(__file__)), "fast_settings": solver["candidate_fast"],
              "limit_nat": limit, "backend": jax.default_backend(), "locked_test_accessed": False}
    report["pairs" if args.remaining_matrix else "observations"] = results if args.remaining_matrix else results[pair["id"]]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
