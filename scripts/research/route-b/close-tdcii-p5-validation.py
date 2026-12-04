#!/usr/bin/env python3
"""Qualify selected physical EMAs and run the same-basis linear ablation."""
import argparse
from dataclasses import replace
from pathlib import Path
import runpy

import jax
import numpy as np

from sgwb_diffusion.likelihoods.probability_flow import evaluate_corrected_likelihood, standard_normal_logpdf
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.models.conditional_affine import VPLinearControl

HERE = Path(__file__).resolve()
PILOT = runpy.run_path(str(HERE.with_name("run-tdcii-p5-validation-timing.py")))
STRICT = runpy.run_path(str(HERE.with_name("verify-tdcii-p5-strict-ode.py")))
Validation, read, digest, save, interval = (PILOT[k] for k in ("Validation", "read", "digest", "save", "interval"))
ROOT = PILOT["ROOT"]
EVIDENCE = ROOT / "results/research/route-b/p5-tdcii-validation-timing"
LINEAR = "B-affine-VP+same-basis-linear"


def qualify(v, original):
    strict_spec = v.matrix["protocol"]["solver"]
    earlier = replace(v.tight, terminal_time=strict_spec["terminal_sensitivity_time"])
    gate = read(ROOT/"results/research/route-b/p5-tdcii-strict-ode/verification.json")["checks"]
    trace_limit = gate["full_trace_absolute_lt"]
    start_limit = gate["split_absolute_nat_lt"]
    terminal_limit = v.matrix["protocol"]["gates"]["physical_terminal_pair_sensitivity_max_abs_nat_lt"]
    smoke, = [row for row in v.obs if row["smoke"]]
    records = {}
    for model_name, chosen in original["selected"].items():
        path = EVIDENCE/chosen["path"]
        if digest(path) != chosen["weights_sha256"]:
            raise ValueError("Selected EMA is different")
        model, weights = PILOT["PILOT"]["load_inference"](path, chosen["identity"], whitening=v.white)
        evaluator = jax.jit(model.evaluate)
        records[model_name] = {"identity": chosen["identity"], "weights_sha256": digest(path), "laws": {}}
        for law in ("G", "P"):
            target = v.target(smoke, law)
            rows = []
            for point in smoke["points"]:
                if point["label"] not in ("injection", "log_fp_minus"):
                    continue
                theta = point["theta_code"]
                condition = target.parameters.code_to_network(theta)
                ref = target.prepare_reference(theta)
                state = target.initial_state
                jac = v.white.log_abs_det
                field = CorrectedScore(ref, model.bind(weights, condition, evaluator=evaluator))
                controls = {}
                for name, settings in (("tight", v.tight), ("earlier_terminal", earlier)):
                    r = evaluate_corrected_likelihood(state, ref, field, v.schedule, standard_normal_logpdf,
                                                      settings, log_abs_det=jac, check_integral_identity=True)
                    controls[name] = STRICT["record"](r, jac)
                start = STRICT["check_start"](state, ref, field, v.schedule, v.tight, jac,
                                              controls["tight"]["log_b"], standard_normal_logpdf)
                trace = [STRICT["trace_check"](model, weights, state, condition, t) for t in (0., .1, 1.)]
                rows.append({"label": point["label"], "controls": controls, "start": start, "trace": trace})
            if len(rows) != 2:
                raise ValueError("Expected injection and peak-frequency perturbation")
            terminal_pair = float(np.ptp([r["controls"]["earlier_terminal"]["log_r"] -
                                         r["controls"]["tight"]["log_r"] for r in rows]))
            max_trace = max(t["absolute_error"] for r in rows for t in r["trace"])
            max_start = max(r["start"]["split_vs_direct_abs_nat"] for r in rows)
            records[model_name]["laws"][law] = {
                "terminal_pair_error_nat": terminal_pair, "trace_max_absolute": max_trace,
                "split_start_max_absolute_nat": max_start, "rows": rows,
                "passed": terminal_pair < terminal_limit and max_trace < trace_limit and max_start < start_limit,
            }
    return {"status": "passed" if all(row["passed"] for model in records.values()
                                      for row in model["laws"].values()) else "failed",
            "source_selection_sha256": digest(EVIDENCE/"validation.json"),
            "runner_sha256": digest(HERE), "pair_id": smoke["id"], "locked_test_accessed": False,
            "limits": {"terminal_pair_nat": terminal_limit, "trace": trace_limit, "start_nat": start_limit},
            "models": records}


def compare(original, linear):
    archived = {(r["model"], r["seed"], r["step"]): r for r in original["runs"]}
    rows = []
    for run in linear["runs"]:
        for model in original["selected"]:
            base = archived[model, run["seed"], run["step"]]
            if base["stream_sha256"] != run["stream_sha256"] or base["scores"].keys() != run["scores"].keys():
                raise ValueError("Unmatched architecture comparison")
            differences = {law: np.asarray([score[law]-base["scores"][key][law]
                                            for key, score in run["scores"].items()]) for law in ("G", "P")}
            rows.append({"control_minus": model, "seed": run["seed"], "updates": run["step"],
                         "stream_sha256": run["stream_sha256"], "G": interval(differences["G"]),
                         "P": interval(differences["P"]), "P_minus_G": interval(differences["P"]-differences["G"])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("linear", "qualify"), required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    v = Validation(args.cohort)
    original = read(EVIDENCE/"validation.json")
    if original["matrix_sha256"] != digest(PILOT["MATRIX"]) or original["locked_test_accessed"]:
        raise ValueError("Wrong physical selection evidence")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    if args.mode == "qualify":
        result = qualify(v, original)
        save(args.run_dir/"selected-ema.json", result)
        if result["status"] != "passed":
            raise SystemExit("Selected EMA verification failed")
    else:
        PILOT["train_and_validate"](v, args.run_dir, models={LINEAR: VPLinearControl})
        linear = read(args.run_dir/"validation.json")
        save(args.run_dir/"paired-contrasts.json", {
            "source_selection_sha256": digest(EVIDENCE/"validation.json"), "linear_report_sha256":
            digest(args.run_dir/"validation.json"), "runner_sha256": digest(HERE), "comparisons": compare(original, linear),
            "locked_test_accessed": False,
        })


if __name__ == "__main__":
    main()
