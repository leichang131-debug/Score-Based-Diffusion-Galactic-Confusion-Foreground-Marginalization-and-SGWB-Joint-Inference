#!/usr/bin/env python3
"""Compare P5.6 physical training budgets and benchmark the chosen EMA weights."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import runpy
import subprocess
from time import perf_counter

import jax
import numpy as np
from scipy.stats import t as student

from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf
from sgwb_diffusion.models.conditional_affine import VPConditionalAffineResidual, VPNonlinearAffineResidual
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import export_inference
from sgwb_diffusion.physics.parameters import ParameterContract

HERE = Path(__file__).resolve()
PILOT = runpy.run_path(str(HERE.with_name("train-tdcii-p5-physical-smoke.py")))
ROOT, read, digest, save = (PILOT[k] for k in ("ROOT", "read", "sha256", "record"))
RESULTS = ROOT / "results/research/route-b"
MATRIX = RESULTS / "p5-tdcii-likelihood-matrix/matrix.json"
PROTOCOL = ROOT / "configs/research/route-b/tdcii-p5-validation-timing.json"
PARAMETERS = ROOT / "configs/research/shared/parameters.json"
MODELS = {"B-affine-VP": VPConditionalAffineResidual, "B-affine-VP+nonlinear": VPNonlinearAffineResidual}


def resources():
    command = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=4).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def interval(values):
    values = np.asarray(values)
    mean = values.mean()
    radius = student.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    return {"mean": float(mean), "interval95": [float(mean-radius), float(mean+radius)], "n": len(values)}


class Validation:
    def __init__(self, cohort):
        self.cohort = cohort
        self.matrix = read(MATRIX)
        self.proto = read(PROTOCOL)
        self.cfg, self.handoff = read(PILOT["CONFIG"]), read(PILOT["HANDOFF"])
        self.schedule = PILOT["VPSchedule"](**self.matrix["vp_schedule"])
        path = cohort / "whitening-frequency.npz"
        if (digest(path) != self.matrix["whitening_file_sha256"]
                or digest(cohort / "fit-manifest.json") != self.matrix["fit_manifest_sha256"]):
            raise ValueError("Unexpected frozen fit files")
        self.white = PILOT["FixedWhitening"].load(path)
        if self.white.fingerprint != self.matrix["whitening_fingerprint"]:
            raise ValueError("Unexpected whitening fingerprint")
        context = self.handoff["observation"]
        self.paths = [ROOT / context["paths"][k] for k in ("matrix", "engineering_fixture", "band_cache")]
        self.hashes = context["fingerprints"]
        self.params = ParameterContract.load(PARAMETERS)
        solver = self.matrix["protocol"]["solver"]
        self.fast = FlowSettings(**solver["candidate_fast"])
        self.tight = FlowSettings(**solver["strict_comparison"])
        self.obs = self.matrix["observations"]

    def target(self, row, law):
        return RouteBTarget.from_tdcii_paired(
            *self.paths, self.cohort / row["archive"], row["id"], law,
            whitening=self.white, parameters=self.params, schedule=self.schedule, settings=self.fast,
            bind_residual=lambda _: zero_residual, terminal_logpdf=lambda _, x, t: standard_normal_logpdf(x, t),
            expected_observation_sha256=row["sha256"], expected_role="validation",
            expected_seed_namespace=self.matrix["validation_seed_namespace"], **self.hashes)

    def bind(self, weights_path, identity):
        model, weights = PILOT["load_inference"](weights_path, identity, whitening=self.white)
        evaluator = jax.jit(model.evaluate)
        return lambda theta: model.bind(weights, theta, evaluator=evaluator)


def train_and_validate(v, output, *, models=MODELS):
    groups = PILOT["prepare_records"](v.cohort, v.cohort / "fit-manifest.json", v.cfg,
                                       v.schedule, v.white, v.handoff)
    targets = {(r["id"], law): v.target(r, law) for r in v.obs for law in ("G", "P")}
    report = {"protocol_sha256": digest(PROTOCOL), "matrix_sha256": digest(MATRIX),
              "runner_sha256": digest(HERE), "trainer_sha256": digest(HERE.with_name(
                  "train-tdcii-p5-physical-smoke.py")), "backend": jax.default_backend(),
              "locked_test_accessed": False, "runs": [], "selected": {}, "status": "running"}
    for name, constructor in models.items():
        model = constructor(v.white.shape, 32, v.schedule.beta_start, v.schedule.beta_end)
        for init_seed, data_seed in v.proto["train_seed_pairs"]:
            run = output / name / str(init_seed)
            run.mkdir(parents=True)
            cfg = v.cfg | {"initialization_seed": init_seed, "train_pcg64_seed": data_seed,
                           "updates": max(v.proto["checkpoints"])}
            base_identity = {"case": "P5.6 physical validation", "whitening_sha256": v.white.fingerprint,
                             "protocol_sha256": digest(PROTOCOL), "config_sha256": digest(PROTOCOL),
                             "fit_manifest_sha256": v.matrix["fit_manifest_sha256"], "matrix_sha256": digest(MATRIX),
                             "model": name, "seed": init_seed, "data_seed": data_seed}
            start = perf_counter()
            def checkpoint(state):
                if state.step in v.proto["checkpoints"]:
                    identity = base_identity | {"updates": state.step}
                    path = run / f"ema-{state.step}.npz"
                    export_inference(path, model, state, identity)
                    save(run / f"time-{state.step}.json", {"elapsed_seconds": perf_counter()-start})
            stream = sha256()
            losses = PILOT["train"](groups["train"], model, cfg, v.schedule, run, base_identity,
                                    batch_digest=stream, checkpoint_callback=checkpoint)
            for step in v.proto["checkpoints"]:
                identity = base_identity | {"updates": step}
                path = run / f"ema-{step}.npz"
                bind = v.bind(path, identity)
                scores = {}
                for r in v.obs:
                    injection = r["points"][0]["theta_code"]
                    scores[r["id"]] = {law: replace(targets[r["id"], law], bind_residual=bind).evaluate(
                        injection).log_r for law in ("G", "P")}
                summary = {law: interval([v[law] for v in scores.values()]) for law in ("G", "P")}
                summary["P_minus_G"] = interval([v["P"]-v["G"] for v in scores.values()])
                report["runs"].append({"model": name, "seed": init_seed, "step": step, "identity": identity,
                                       "scores": scores, "summary": summary, "weights_sha256": digest(path),
                                       "path": str(path.relative_to(output)), "stream_sha256": stream.hexdigest(),
                                       "training_elapsed_seconds": read(run/f"time-{step}.json")["elapsed_seconds"],
                                       "training_windows": [item for item in losses if item["step"] <= step]})
                save(output/"validation.json", report)
                print("Validation", name, init_seed, step, summary, flush=True)
    for init_seed, _ in v.proto["train_seed_pairs"]:
        streams = {r["stream_sha256"] for r in report["runs"] if r["seed"] == init_seed}
        if len(streams) != 1:
            raise ValueError("Physical models used different training batches")
    for name in models:
        runs = [r for r in report["runs"] if r["model"] == name]
        means = {step: float(np.mean([r["summary"]["P"]["mean"] for r in runs if r["step"] == step]))
                 for step in v.proto["checkpoints"]}
        chosen_step = max(means, key=means.get)
        chosen = min((r for r in runs if r["step"] == chosen_step), key=lambda r: r["summary"]["P"]["mean"])
        bind = v.bind(output/chosen["path"], chosen["identity"])
        scan = {}
        smoke, = [r for r in v.obs if r["smoke"]]
        for row in (r for r in v.obs if len(r["points"]) > 1):
            for law in ("G", "P"):
                target = replace(targets[row["id"], law], bind_residual=bind)
                results = []
                for point in row["points"]:
                    theta = point["theta_code"]
                    a = target.evaluate(theta)
                    b = replace(target, settings=v.tight).evaluate(theta) if row is smoke else None
                    results.append({"label": point["label"], "log_g": a.log_g, "log_r": a.log_r,
                                    "fast_minus_tight_nat": a.log_r-b.log_r if b is not None else None})
                scan[f'{row["id"]}/{law}'] = results
        error = max(float(np.ptp([r["fast_minus_tight_nat"] for r in rows]))
                    for rows in scan.values() if rows[0]["fast_minus_tight_nat"] is not None)
        report["selected"][name] = {key: chosen[key] for key in ("identity", "weights_sha256", "path", "seed", "step")}
        report["selected"][name] |= {"score_means_by_budget": means, "parameter_scans": scan,
                                     "maximum_pair_solver_error_nat": error,
                                     "solver_passed": error < v.matrix["protocol"]["gates"]["fast_pair_max_abs_nat_lt"]}
        save(output/"validation.json", report)
    report["status"] = "completed"
    save(output/"validation.json", report)


def benchmark(v, manifest, output, backend):
    if jax.default_backend() != backend:
        raise ValueError(f"Expected backend {backend}, got {jax.default_backend()}")
    chosen = read(manifest)
    if chosen["matrix_sha256"] != digest(MATRIX) or chosen["status"] != "completed":
        raise ValueError("Timing requires a completed selection on the frozen matrix")
    models = {"A-matched": lambda _: zero_residual}
    for name, model in chosen["selected"].items():
        path = manifest.parent/model["path"]
        if digest(path) != model["weights_sha256"] or not model["solver_passed"]:
            raise ValueError("Model failed solver preflight or weight fingerprint")
        models[name] = v.bind(path, model["identity"])
    timing = v.proto["timing"]
    smoke, = [r for r in v.obs if r["smoke"]]
    cases = {r["label"]: r["theta_code"] for r in smoke["points"]}
    report = {"matrix_sha256": digest(MATRIX), "selection_sha256": digest(manifest),
              "runner_sha256": digest(HERE), "backend": backend, "platform": platform.platform(),
              "devices": [str(device) for device in jax.devices()], "x64": jax.config.jax_enable_x64,
              "gpu_before": resources(), "models": {}, "failures": []}
    for name, bind in models.items():
        rows = []
        start = perf_counter()
        targets = {law: replace(v.target(smoke, law), bind_residual=bind) for law in timing["laws"]}
        preparation = perf_counter()-start
        workload = [(law, label) for law in timing["laws"] for label in timing["cases"]]
        count = timing["cold_calls"] + timing["warmup_calls"] + timing["measured_calls"]
        for i in range(count):
            law, label = workload[i % len(workload)]
            start = perf_counter()
            result = targets[law].evaluate(cases[label])
            elapsed = perf_counter()-start
            rows.append({"law": law, "label": label, "seconds": elapsed,
                         "flow_likelihood_seconds": result.elapsed_seconds,
                         "nfe": result.flow.nfe, "log_g": result.log_g, "log_r": result.log_r})
        measured = rows[-timing["measured_calls"]:]
        report["models"][name] = {"prepare_seconds": preparation, "rows": rows,
                                  "median_seconds": float(np.median([r["seconds"] for r in measured])),
                                  "p95_seconds": float(np.quantile([r["seconds"] for r in measured], .95))}
    report["gpu_after"] = resources()
    if backend == "gpu":
        report["gpu_allocator"] = [
            {"device": str(device), "bytes": {
                key: int(value) for key, value in (device.memory_stats() or {}).items()
                if key in ("peak_bytes_in_use", "peak_pool_bytes", "bytes_in_use", "pool_bytes")
            }}
            for device in jax.devices()
        ]
    save(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--benchmark-selection", type=Path)
    parser.add_argument("--benchmark-output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    validation = Validation(args.cohort)
    if args.run_dir:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        train_and_validate(validation, args.run_dir)
    elif args.benchmark_selection and args.benchmark_output:
        benchmark(validation, args.benchmark_selection, args.benchmark_output, args.backend)
    else:
        parser.error("Supply a run directory or both benchmark arguments")


if __name__ == "__main__":
    main()
