#!/usr/bin/env python3
"""Refine the solver on the first fixed state of each learned oracle condition."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy

import jax
import numpy as np

ORACLE = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-p5-learning-error.py")))
CONFIG, MATRIX, HANDOFF, STRICT = (ORACLE[k] for k in ("CONFIG", "MATRIX", "HANDOFF", "STRICT"))
digest = ORACLE["TRAIN"]["file_sha"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    raw = args.oracle_dir / "verification.json"
    config, matrix, handoff, report = map(ORACLE["TRAIN"]["read"], (CONFIG, MATRIX, HANDOFF, raw))
    if (report["status"] != "completed" or report["config_sha256"] != digest(CONFIG)
            or report["matrix_sha256"] != digest(MATRIX)
            or report["runner_sha256"] != digest(Path(__file__).with_name("verify-tdcii-p5-learning-error.py"))):
        raise ValueError("Expected completed registered oracle runs")
    schedule = ORACLE["VPSchedule"](**matrix["vp_schedule"])
    refined = replace(STRICT, rtol=1e-13, state_atol=1e-15, integral_atol=1e-15)
    results = {}
    for case, source in report["cases"].items():
        key = "gaussian" if case == "tdcii_correlated" else "mixture"
        shape = tuple(source["shape"])
        _, moments = ORACLE["probe_builder"](config[key], handoff) if key == "gaussian" else (shape, None)
        states = np.asarray(source["fixed_states"][:1])
        q = config["training"]["evaluation_q"]
        conditions = np.zeros((len(q), 10))
        conditions[:, 2] = q
        laws = [ORACLE["law"](case, shape, config[key], condition, moments) for condition in q]
        results[case] = {}
        types = {"affine": "VPConditionalAffineResidual", "same_basis_linear": "VPLinearControl",
                 "hybrid": "VPNonlinearAffineResidual"}
        for name, trials in source["models"].items():
            model = ORACLE[types[name]](shape, beta_start=schedule.beta_start, beta_end=schedule.beta_end)
            evaluator = jax.jit(model.evaluate)
            entries = results[case][name] = []
            for trial in trials:
                seed = trial["seed_index"]
                artifact = args.oracle_dir / f"{case}-{name}-{seed}.npz"
                if digest(artifact) != trial["weights_sha256"]:
                    raise ValueError("Learned oracle weights changed")
                with np.load(artifact, allow_pickle=False) as data:
                    weights = data["weights"]
                values, nfe = [], []
                for (_, covariance, _, _), condition in zip(laws, conditions, strict=True):
                    gaussian = ORACLE["GaussianVPReference"](np.zeros(states.shape[1]), covariance, schedule)
                    residual = model.bind(weights, condition, evaluator=evaluator)

                    def field(x, time):
                        g = gaussian.evaluate(x, time)
                        r = residual(x.reshape(shape), time)
                        return ORACLE["ScoreEvaluation"](g.score+r.score.ravel(), g.divergence+r.divergence)

                    evaluation = ORACLE["evaluate_corrected_likelihood"](
                        states[0], gaussian, field, schedule, ORACLE["standard_normal_logpdf"], refined)
                    nfe.append(evaluation.flow.nfe)
                    values.append(evaluation.log_r)
                difference = np.asarray(values) - np.asarray(trial["learned_log_r"])[:, 0]
                entries.append({"seed_index": seed, "log_r_refined": values, "nfe": nfe,
                                "max_absolute_difference_nat": float(np.max(np.abs(difference))),
                                "max_pair_difference_nat": float(np.ptp(difference))})
    maximum = max(item["max_pair_difference_nat"] for case in results.values()
                  for runs in case.values() for item in runs)
    args.output.write_text(json.dumps({
        "oracle_report_sha256": digest(raw), "runner_sha256": digest(Path(__file__)),
        "scipy_tolerance": {"rtol": refined.rtol, "state_atol": refined.state_atol,
                            "integral_atol": refined.integral_atol},
        "scope": "first of 24 fixed heldout states, all conditions, all runs",
        "max_pair_difference_nat": maximum, "results": results,
    }, indent=2, allow_nan=False) + "\n")
    print("Max representative pair change:", maximum, flush=True)


if __name__ == "__main__":
    main()
