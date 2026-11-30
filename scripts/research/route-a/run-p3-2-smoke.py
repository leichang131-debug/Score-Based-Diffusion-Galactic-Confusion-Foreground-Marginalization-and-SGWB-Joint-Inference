#!/usr/bin/env python3
"""Run the frozen Route A G/restart/P sampling smoke checks on JAX CPU."""

import argparse
from datetime import timedelta
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import bilby
from bilby.core.sampler.dynesty import Dynesty
import dill
import jax
import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike


ROUTE = ROOT / "configs/research/route-a"
CONFIG = ROUTE / "p3.2-sampling-smoke.json"
MATRIX = ROUTE / "p3.1-experiment-matrix.json"
EVIDENCE = ROOT / "results/research/route-a/p3.1-experiment-matrix/verification.json"


class PackedLikelihood(bilby.Likelihood):
    def __init__(self, evaluate, names, injection):
        super().__init__(parameters=dict(zip(names, injection, strict=True)))
        self.evaluate = evaluate
        self.names = names

    def log_likelihood(self):
        return float(self.evaluate([self.parameters[name] for name in self.names]))


class StopAfterCheckpoint(Dynesty):
    """Exit at a Bilby checkpoint boundary before adding the live points."""

    @property
    def external_sampler_name(self):
        return "dynesty"

    def write_current_state(self):
        super().write_current_state()
        require(Path(self.resume_file).stat().st_size > 0, "Checkpoint was not saved")
        require(not self.sampler.added_live and self.sampler.it > 1, "Expected active nested state")
        print(f"P3.2 controlled exit: iteration={self.sampler.it} ncall={self.sampler.ncall}", flush=True)
        raise SystemExit(self.exit_code)


def worker(stage, out, config, matrix):
    case = "P" if stage == "p-start" else "G"
    label = case.lower()
    paths = {name: ROOT / entry["path"] for name, entry in matrix["inputs"].items()}
    with np.load(paths["handoff_archive"], allow_pickle=False) as data:
        names = data["parameter_names"].tolist()
        injection = data["injection_code"]
        bounds = data["prior_bounds_code"]
        arrays = {"frequency": data["frequency_hz"],
                  "data/obs_csd_star": data[matrix["observations"][case]["archive_key"]]}
        for key in ("response", "acc_transfer", "oms_transfer"):
            arrays[f"tables/{key}"] = data[key]
        evaluate = make_gaussian_loglike(arrays, float(data["likelihood_factor"]), float(data["hubble_s_inv"]))

    require(jax.default_backend() == "cpu" and jax.config.jax_enable_x64, "Expected JAX CPU float64")
    points = read_json(paths["handoff_verification"])["points"][case]
    start = perf_counter()
    truth_value = float(evaluate(injection))
    first_call = perf_counter() - start
    np.testing.assert_allclose(truth_value, points["paper_injection"]["shared_loglike"], rtol=0, atol=1e-5)
    test_points = [row["theta_code"] for row in points.values()]
    reference = np.asarray([row["shared_loglike"] for row in points.values()])
    live_values = np.asarray([float(evaluate(point)) for point in test_points])
    np.testing.assert_allclose(live_values, reference, rtol=0, atol=1e-5)
    count = config["benchmark_calls_per_batch"]
    timings = []
    for _ in range(config["benchmark_batches"]):
        start = perf_counter()
        values = [float(evaluate(test_points[i % len(test_points)])) for i in range(count)]
        timings.append(perf_counter() - start)
        require(np.isfinite(values).all(), "Nonfinite likelihood during timing")
    (out / f"{stage}-timing.json").write_text(json.dumps({
        "pid": os.getpid(), "first_synchronized_call_seconds": first_call,
        "truth_loglike": truth_value, "p2_7_max_abs_loglike_error": float(np.max(np.abs(live_values - reference))),
        "calls_per_batch": count, "batch_seconds": timings,
        "median_calls_per_second": count / float(np.median(timings)),
    }) + "\n")

    priors = bilby.prior.PriorDict({
        name: bilby.prior.Uniform(lo, hi, name=name) for name, (lo, hi) in zip(names, bounds, strict=True)
    })
    seed = matrix["sampling"]["diagnostic_seed"]
    np.random.seed(seed)
    bilby.core.utils.random.seed(seed)
    likelihood = PackedLikelihood(evaluate, names, injection)
    sampler_cls = StopAfterCheckpoint if stage == "g-stop" else Dynesty
    settings = config["sampler"].copy()
    if stage != "g-stop":
        settings["check_point_delta_t"] = config["continuation_checkpoint_seconds"]
    sampler = sampler_cls(likelihood, priors, outdir=str(out), label=label, resume=stage == "g-resume",
                          exit_code=config["checkpoint_exit_code"], check_point_plot=False,
                          print_progress=False, rstate=np.random.default_rng(seed), **settings)
    bilby.run_sampler(likelihood=likelihood, priors=priors, sampler=sampler, outdir=str(out), label=label)


def execute(stage, out, config):
    log_path = out / f"{stage}.log"
    started = perf_counter()
    with log_path.open("w") as log:
        child = subprocess.run([sys.executable, __file__, "--output", str(out), "--worker", stage],
                               stdout=log, stderr=subprocess.STDOUT, timeout=config["process_timeout_seconds"])
    wall = perf_counter() - started
    expected = config["checkpoint_exit_code"] if stage == "g-stop" else 0
    require(child.returncode == expected, f"{stage} exited {child.returncode}; see {log_path}")
    return {"process_wall_seconds": wall, "exit_code": child.returncode,
            **read_json(out / f"{stage}-timing.json")}


def state(out, filename):
    # Read only checkpoints and products written by this run in its new output directory.
    with (out / filename).open("rb") as stream:
        return dill.load(stream)


def products(out, label, names, bounds, dlogz):
    raw = state(out, f"{label}_dynesty.pickle")
    result = bilby.result.read_in_result(filename=str(out / f"{label}_result.json"))
    final_state = state(out, f"{label}_resume.pickle")
    samples, logl = np.asarray(raw.samples), np.asarray(raw.logl)
    weights = np.exp(raw.logwt - raw.logz[-1])
    posterior = result.posterior[names].to_numpy()
    require(samples.shape == (len(weights), len(names)) and posterior.ndim == 2
            and posterior.shape[1] == len(names) and len(posterior), "Invalid sample shapes")
    require(all(np.isfinite(a).all() for a in (samples, logl, weights, posterior, raw.logz, raw.logzerr))
            and np.all(weights >= 0), "Invalid nested result")
    require(np.all(samples >= bounds[:, 0]) and np.all(samples <= bounds[:, 1]), "Posterior outside prior")
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.nested_samples[names].to_numpy(), samples, atol=0, rtol=1e-15)
    np.testing.assert_allclose(result.nested_samples["weights"], weights, atol=0, rtol=1e-15)
    np.testing.assert_equal(result.num_likelihood_evaluations, final_state.ncall)
    np.testing.assert_equal(result.log_evidence, raw.logz[-1])
    last_dead = int(raw.niter) - 1
    delta_logz = float(np.logaddexp(0, final_state.live_logl.max() + raw.logvol[last_dead] - raw.logz[last_dead]))
    require(delta_logz < dlogz, f"{label} did not meet the smoke dlogz target")
    sampling_time = result.sampling_time
    if isinstance(sampling_time, timedelta):
        sampling_time = sampling_time.total_seconds()
    stats = {
        "termination": "dlogz smoke threshold reached", "pre_live_delta_logz": delta_logz,
        "nested_iterations": int(raw.niter), "sampler_likelihood_calls": int(final_state.ncall),
        "recorded_sample_calls_sum": int(np.sum(raw.ncall)),
        "cumulative_sampler_seconds": float(sampling_time),
        "weighted_posterior_ess": float(1 / np.sum(weights**2)),
        "posterior_rows": len(posterior), "log_evidence": float(raw.logz[-1]),
        "log_evidence_error": float(raw.logzerr[-1]), "added_live_points": bool(final_state.added_live),
    }
    require(stats["added_live_points"], "Missing finalized live points")
    return stats, {"samples": samples, "log_likelihood": logl, "weights": weights, "posterior": posterior,
                   "log_evidence": raw.logz, "log_evidence_error": raw.logzerr}


def run(out, config, matrix):
    require(digest(MATRIX) == read_json(EVIDENCE)["matrix_sha256"], "P3.1 matrix hash changed")
    verifier = ROOT / "scripts/research/route-a/verify-p3-1-matrix.py"
    checked = subprocess.check_output([sys.executable, str(verifier)], text=True)
    require(json.loads(checked) == read_json(EVIDENCE), "Frozen P3.1 verification differs")
    out.mkdir(parents=True, exist_ok=False)
    stages = {"g-stop": execute("g-stop", out, config)}
    require(not (out / "g_result.json").exists(), "G unexpectedly finished before restart")
    shutil.copyfile(out / "g_resume.pickle", out / "g_interrupted_resume.pickle")
    interrupted = state(out, "g_interrupted_resume.pickle")
    stages["g-resume"] = execute("g-resume", out, config)
    require("Resume file successfully loaded." in (out / "g-resume.log").read_text(), "Resume was not loaded")
    require(stages["g-stop"]["pid"] != stages["g-resume"]["pid"], "Expected a fresh process on restart")
    stages["p-start"] = execute("p-start", out, config)
    contract = read_json(EVIDENCE)
    names = contract["parameter_order"]
    bounds = np.asarray(contract["prior_bounds_code"])
    dlogz = config["sampler"]["dlogz"]
    g_stats, g = products(out, "g", names, bounds, dlogz)
    p_stats, p = products(out, "p", names, bounds, dlogz)
    old_samples = np.asarray(interrupted.saved_run["v"])
    old_logl = np.asarray(interrupted.saved_run["logl"])
    np.testing.assert_array_equal(g["samples"][:len(old_samples)], old_samples)
    np.testing.assert_array_equal(g["log_likelihood"][:len(old_logl)], old_logl)
    require(g_stats["nested_iterations"] > interrupted.it - 1
            and g_stats["sampler_likelihood_calls"] > interrupted.ncall, "G did not advance after restart")

    archive = out / "smoke-samples.npz"
    np.savez_compressed(archive, parameter_names=np.asarray(names), g_checkpoint_samples=old_samples,
                        g_checkpoint_log_likelihood=old_logl,
                        **{f"{case}_{key}": arr for case, data in (("g", g), ("p", p)) for key, arr in data.items()})
    event_log = out / "sampling-events.txt"
    event_markers = ("Generating initial points", "Written checkpoint", "controlled exit",
                     "Reading resume file", "Resume file successfully loaded", "Sampling time:",
                     "Rejection sampling nested samples", "Summary of results")
    log_sections = []
    for stage in stages:
        lines = (out / f"{stage}.log").read_text().splitlines()
        events = [line.replace(str(ROOT), "<repo>") for line in lines if any(m in line for m in event_markers)]
        log_sections.append("\n".join([f"[{stage}]", *events]))
    event_log.write_text("\n\n".join(log_sections) + "\n")
    files = ("smoke-samples.npz", "sampling-events.txt", "g-stop.log", "g-resume.log", "p-start.log",
             "g_interrupted_resume.pickle", "g_resume.pickle", "p_resume.pickle",
             "g_dynesty.pickle", "p_dynesty.pickle", "g_result.json", "p_result.json")
    report = {
        "status": "pass_p3_2_short_sampling_and_restart", "matrix_revision": config["matrix_revision"],
        "config_sha256": digest(CONFIG), "implementation_sha256": digest(Path(__file__).resolve()),
        "matrix_sha256": digest(MATRIX), "p3_1_verification_sha256": digest(EVIDENCE),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "jax_backend": "cpu", "likelihood_dtype": "float64",
                        "versions": {name: importlib.metadata.version(name)
                                     for name in ("bilby", "dynesty", "jax", "jaxlib", "numpy", "scipy", "dill")}},
        "stages": stages, "sampler": config["sampler"],
        "continuation_checkpoint_seconds": config["continuation_checkpoint_seconds"], "diagnostic_seed": matrix["sampling"]["diagnostic_seed"],
        "resume": {"saved_nested_iterations": int(interrupted.it - 1), "saved_likelihood_calls": int(interrupted.ncall),
                   "exact_preserved_sample_and_logl_prefix_rows": len(old_samples)},
        "E1": g_stats, "E2": p_stats,
        "artifacts": {name: {"bytes": (out / name).stat().st_size, "sha256": digest(out / name)} for name in files},
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out / 'verification.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("g-stop", "g-resume", "p-start"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    config, matrix = read_json(CONFIG), read_json(MATRIX)
    if args.worker:
        worker(args.worker, args.output.resolve(), config, matrix)
    else:
        run(args.output.resolve(), config, matrix)


if __name__ == "__main__":
    main()
