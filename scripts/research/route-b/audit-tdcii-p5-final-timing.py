#!/usr/bin/env python3
"""Measure direct Gaussian likelihood and separate compilation, execution and transfer."""
import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import jax
import numpy as np

CORE = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p5-validation-timing.py")))
Validation, digest, resources = (CORE[k] for k in ("Validation", "digest", "resources"))


def measure(call, repeats):
    samples = []
    for _ in range(repeats):
        begin = perf_counter()
        call()
        samples.append(perf_counter()-begin)
    return {"count": repeats, "median_s": float(np.median(samples)),
            "p95_s": float(np.quantile(samples, .95)), "samples_s": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != args.backend:
        raise ValueError("Requested backend is unavailable")
    v = Validation(args.cohort)
    selection_path = args.evidence/"validation.json"
    selection = json.loads(selection_path.read_text())
    if selection["matrix_sha256"] != digest(CORE["MATRIX"]):
        raise ValueError("Wrong validation matrix")
    smoke, = [r for r in v.obs if r["smoke"]]
    targets = {law: v.target(smoke, law) for law in v.proto["timing"]["laws"]}
    points = {r["label"]: r["theta_code"] for r in smoke["points"]}
    workload = [(law, label) for law in targets for label in v.proto["timing"]["cases"]]

    def direct(target, theta):
        ref = target.prepare_reference(theta)
        return ref.evaluate(target.initial_state, 0.).logpdf + target.whitening.log_abs_det

    paired = []
    for law, label in workload:
        target, theta = targets[law], points[label]
        exact = direct(target, theta)
        ode = target.evaluate(theta)
        paired.append({"law": law, "label": label, "direct": exact, "ode": ode.log_b,
                       "direct_minus_ode_nat": exact-ode.log_b})
    if max(abs(row["direct_minus_ode_nat"]) for row in paired) >= 1e-4:
        raise ValueError("Direct Gaussian and ODE disagree")
    calls = iter(workload*20)
    def timed_direct():
        law, label = next(calls)
        return direct(targets[law], points[label])

    report = {"backend": args.backend, "devices": [str(device) for device in jax.devices()],
              "runner_sha256": digest(Path(__file__)), "selection_sha256": digest(selection_path),
              "gpu_begin": resources(), "direct": measure(timed_direct, len(workload)*20),
              "direct_vs_ode": paired, "kernel": {}}
    for name, chosen in selection["selected"].items():
        path = args.evidence/chosen["path"]
        if digest(path) != chosen["weights_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        model, weights = CORE["PILOT"]["load_inference"](path, chosen["identity"], whitening=v.white)
        target = targets["P"]
        condition = target.parameters.code_to_network(points["injection"])
        state = np.asarray(target.initial_state)
        time = np.float64(.01)
        w, x, t, q = jax.device_put((weights, state, time, condition))
        start = perf_counter()
        lowered = jax.jit(model.evaluate).lower(w, x, t, q)
        lowering = perf_counter()-start
        start = perf_counter()
        executable = lowered.compile()
        compilation = perf_counter()-start

        def resident():
            return jax.block_until_ready(executable(w, x, t, q))

        def roundtrip():
            return jax.device_get(executable(w, jax.device_put(state), t, q))

        result = jax.device_get(resident())
        np.testing.assert_allclose(result[0], roundtrip()[0], rtol=0, atol=1e-12)
        device_output = resident()
        report["kernel"][name] = {
            "lowering_s": lowering, "compile_s": compilation,
            "resident_score_and_trace": measure(resident, 80),
            "host_roundtrip_score_and_trace": measure(roundtrip, 80),
            "host_to_device_state": measure(lambda: jax.block_until_ready(jax.device_put(state)), 80),
            "device_to_host_output": measure(lambda: jax.device_get(device_output), 80),
        }
    report["gpu_end"] = resources()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
