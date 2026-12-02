#!/usr/bin/env python3
"""Run the frozen TDC II A-original pair and restart E1 after SIGTERM."""

import argparse
from datetime import timedelta
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from time import perf_counter, sleep

import bilby
from bilby.core.sampler.dynesty import Dynesty
import dill
import jax
import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment, log_uniform_prior
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike

CONFIGS = ROOT / "configs/research/route-a"
CONFIG = CONFIGS / "tdcii-p3-sampling-smoke.json"
MATRIX = CONFIGS / "tdcii-p3-experiment-matrix.json"
EVIDENCE = ROOT / "results/research/route-a"
MATRIX_EVIDENCE = EVIDENCE / "p3-tdcii-experiment-matrix/verification.json"
HANDOFF = EVIDENCE / "p2-tdcii-handoff/verification.json"
STAGES = {"e1-stop": "E1", "e1-resume": "E1", "e2-start": "E2"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class PhysicalLikelihood(bilby.Likelihood):
    def __init__(self, evaluate, names, truth, bounds):
        super().__init__(parameters=dict(zip(names, truth, strict=True)))
        self.evaluate = evaluate
        self.names = names
        self.bounds = bounds

    def log_likelihood(self):
        theta = [self.parameters[name] for name in self.names]
        if not np.isfinite(log_uniform_prior(theta, self.bounds)):
            return -np.inf
        return float(self.evaluate(theta))


class InterruptibleDynesty(Dynesty):
    """Allow the parent to interrupt at a written, active Bilby checkpoint."""

    @property
    def external_sampler_name(self):
        return "dynesty"

    def write_current_state(self):
        super().write_current_state()
        require(Path(self.resume_file).stat().st_size > 0, "Bilby did not save the checkpoint")
        require(not self.sampler.added_live and self.sampler.it > 1, "No active nested state to resume")
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        print(f"Checkpoint ready for SIGTERM: it={self.sampler.it} ncall={self.sampler.ncall}", flush=True)
        while True:
            signal.pause()


def direct_loglike(case, theta, h0, *, condition_number=False):
    tables = [case[f"tables/{name}"] for name in ("response", "acc_transfer", "oms_transfer")]
    raw_covariance = case["fft_psd_factor"] * covariance_xyz(case["frequency"], theta, *tables, h0)
    factor = np.linalg.cholesky(raw_covariance)
    fft = case["data/fft_xyz"]
    solved = np.linalg.solve(factor, fft.conj()[..., None])
    logdet = 2 * np.log(np.diagonal(factor, axis1=-2, axis2=-1).real).sum()
    value = float(-np.square(np.abs(solved)).sum() - fft.shape[0] * logdet - fft.size * np.log(np.pi))
    if condition_number:
        return value, float(np.linalg.cond(raw_covariance).max())
    return value


def check_domain(case, likelihood, truth, bounds, h0, atol, zero_oms_rtol):
    rows = []
    for idx, name in enumerate(likelihood.names):
        for edge, toward in ((0, -np.inf), (1, np.inf)):
            boundary = bounds[idx, edge]
            theta = truth.copy()
            theta[idx] = np.nextafter(boundary, toward)
            likelihood.parameters.update(zip(likelihood.names, theta, strict=True))
            require(likelihood.log_likelihood() == -np.inf, f"Outside prior accepted: {name}")
            rtol = zero_oms_rtol if name == "delta_x_amp" and boundary == 0 else 0
            for kind, value in (("boundary", boundary), ("adjacent_inside", np.nextafter(boundary, truth[idx]))):
                theta[idx] = value
                likelihood.parameters.update(zip(likelihood.names, theta, strict=True))
                live = likelihood.log_likelihood()
                expected, max_condition = direct_loglike(case, theta, h0, condition_number=True)
                require(np.isfinite([live, expected]).all() and np.isclose(live, expected, atol=atol, rtol=rtol),
                        f"Numerical likelihood mismatch: {name}, {kind}, JAX={live}, NumPy={expected}")
                rows.append({"parameter": name, "edge": ("lower", "upper")[edge], "point": kind,
                             "jax": live, "numpy": expected, "absolute_error": abs(live - expected),
                             "max_covariance_condition_number": max_condition, "relative_tolerance": rtol})
    likelihood.parameters.update(zip(likelihood.names, truth, strict=True))
    return rows


def worker(stage, out, archive, config):
    experiment_id = STAGES[stage]
    registered = load_experiment(MATRIX, archive, experiment_id)
    case, bounds = registered["case"], registered["prior_bounds_code"]
    require(registered["experiment"]["likelihood"] == "A-original", "Wrong likelihood")
    names, truth = case["parameter_names"].tolist(), case["parameters_true"]
    require(np.all((bounds[:, 0] < truth) & (truth < bounds[:, 1])), "Injection is not interior")
    with np.load(archive, allow_pickle=False) as bundle:
        h0 = bundle["hubble_si"].item()
    evaluate = make_gaussian_loglike(case, case["fft_psd_factor"], h0)
    require(jax.default_backend() == "cpu" and jax.config.jax_enable_x64, "Expected JAX CPU x64")
    likelihood = PhysicalLikelihood(evaluate, names, truth, bounds)
    start = perf_counter()
    truth_logl = likelihood.log_likelihood()
    first_call = perf_counter() - start
    reference = direct_loglike(case, truth, h0)
    tolerance = config["likelihood_absolute_tolerance"]
    np.testing.assert_allclose(truth_logl, reference, rtol=0, atol=tolerance)
    domain = check_domain(case, likelihood, truth, bounds, h0, tolerance,
                          config["zero_oms_boundary_relative_tolerance"])
    count = config["timing_calls_per_batch"]
    seed = read_json(MATRIX)["sampling"]["smoke_seed"]
    rng = np.random.default_rng(seed)
    timing_points = rng.uniform(bounds[:, 0], bounds[:, 1], (count, len(names)))
    batches = []
    for _ in range(config["timing_batches"]):
        start = perf_counter()
        values = [float(evaluate(point)) for point in timing_points]
        batches.append(perf_counter() - start)
        require(np.isfinite(values).all(), "Nonfinite in-domain benchmark likelihood")
    write_json(out / f"{stage}-timing.json", {
        "pid": os.getpid(), "experiment": experiment_id, "observation": registered["observation"],
        "law": registered["experiment"]["law"], "truth_code": truth.tolist(), "truth_log_likelihood": truth_logl,
        "truth_numpy_log_likelihood": reference, "boundary_checks": domain,
        "adjacent_exterior_points_rejected": 2 * len(names), "first_call_seconds": first_call,
        "stable_batch_seconds": batches, "calls_per_batch": count,
        "median_stable_calls_per_second": count / float(np.median(batches)),
    })
    priors = bilby.prior.PriorDict({
        name: bilby.prior.Uniform(lo, hi, name=name) for name, (lo, hi) in zip(names, bounds, strict=True)
    })
    np.random.seed(seed)
    bilby.core.utils.random.seed(seed)
    stopping = stage == "e1-stop"
    sampler_class = InterruptibleDynesty if stopping else Dynesty
    label = experiment_id.lower()
    sampler = sampler_class(
        likelihood, priors, outdir=str(out), label=label, resume=stage == "e1-resume",
        check_point_delta_t=0 if stopping else config["continuation_checkpoint_seconds"],
        check_point_plot=False, print_progress=False, rstate=np.random.default_rng(seed), **config["sampler"],
    )
    bilby.run_sampler(likelihood=likelihood, priors=priors, sampler=sampler, outdir=str(out), label=label)


def execute(stage, out, archive, timeout):
    log_path = out / f"{stage}.log"
    started = perf_counter()
    command = [sys.executable, __file__, "--output", str(out), "--archive", str(archive), "--worker", stage]
    with log_path.open("w") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
        try:
            if stage == "e1-stop":
                while child.poll() is None and "Checkpoint ready for SIGTERM" not in log_path.read_text():
                    require(perf_counter() - started < timeout, f"Checkpoint timed out: {log_path}")
                    sleep(0.05)
                require(child.poll() is None, f"Worker exited before SIGTERM: {log_path}")
                child.terminate()
            code = child.wait(timeout=max(1.0, timeout - (perf_counter() - started)))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    expected = -signal.SIGTERM if stage == "e1-stop" else 0
    require(code == expected, f"{stage} exited {code}; see {log_path}")
    return {**read_json(out / f"{stage}-timing.json"), "process_wall_seconds": perf_counter() - started,
            "exit_code": code}


def load_artifact(out, file):
    # Only unpickle artifacts generated in this invocation's new output directory.
    with (out / file).open("rb") as stream:
        return dill.load(stream)


def check_products(out, label, names, bounds, threshold):
    raw = load_artifact(out, f"{label}_dynesty.pickle")
    state = load_artifact(out, f"{label}_resume.pickle")
    result = bilby.result.read_in_result(filename=str(out / f"{label}_result.json"))
    weights = np.exp(raw.logwt - raw.logz[-1])
    posterior = result.posterior[names].to_numpy()
    require(raw.samples.shape == (len(weights), len(names)) and posterior.shape[1] == len(names)
            and len(posterior), "Invalid final sample shapes")
    require(all(np.isfinite(a).all() for a in (raw.samples, raw.logl, raw.logz, raw.logzerr, weights, posterior)),
            "Nonfinite nested or posterior products")
    for rows in (raw.samples, posterior):
        require(np.all((bounds[:, 0] <= rows) & (rows <= bounds[:, 1])), "Sample outside prior")
    np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.nested_samples[names], raw.samples, rtol=1e-15, atol=0)
    np.testing.assert_allclose(result.nested_samples["weights"], weights, rtol=1e-15, atol=0)
    np.testing.assert_equal(result.num_likelihood_evaluations, state.ncall)
    np.testing.assert_equal(result.log_evidence, raw.logz[-1])
    last_dead = raw.niter - 1
    delta_logz = float(np.logaddexp(0, state.live_logl.max() + raw.logvol[last_dead] - raw.logz[last_dead]))
    require(state.added_live and delta_logz <= threshold, f"{label} did not finalize at the requested dlogz")
    duration = result.sampling_time
    if isinstance(duration, timedelta):
        duration = duration.total_seconds()
    stats = {
        "nested_iterations": int(raw.niter), "sampler_likelihood_calls": int(state.ncall),
        "pre_live_delta_logz": delta_logz, "added_live_points": bool(state.added_live),
        "log_evidence": float(raw.logz[-1]), "log_evidence_error": float(raw.logzerr[-1]),
        "weighted_posterior_ess": float(1 / np.sum(weights**2)), "posterior_rows": len(posterior),
        "cumulative_sampler_seconds": float(duration),
    }
    arrays = {"samples": raw.samples, "log_likelihood": raw.logl, "weights": weights, "posterior": posterior}
    return stats, arrays


def run(out, archive, config):
    contract = read_json(MATRIX_EVIDENCE)
    require(digest(MATRIX) == contract["config_sha256"] == config["matrix_sha256"], "Matrix changed")
    require(digest(archive) == contract["fixture_sha256"], "Frozen input digest differs")
    for file, expected in contract["pinned_dependency_sha256"].items():
        require(digest(ROOT / file) == expected, f"P3.1 dependency changed: {file}")
    out.mkdir(parents=True, exist_ok=False)
    p2_report = out / "p2-likelihood-replay.json"
    subprocess.run([sys.executable, str(Path(__file__).with_name("check-tdcii-p3-handoff.py")),
                    "--archive", str(archive), "--manifest", str(HANDOFF), "--output", str(p2_report)], check=True)
    replay = read_json(p2_report)
    require(len(replay["cases"]) == 12 and replay["max_abs_jax_numpy_difference"]
            <= config["likelihood_absolute_tolerance"], "P2 density replay failed")
    stages = {"e1-stop": execute("e1-stop", out, archive, config["process_timeout_seconds"])}
    require(not (out / "e1_result.json").exists(), "E1 finalized before the interrupt")
    shutil.copyfile(out / "e1_resume.pickle", out / "e1_interrupted_resume.pickle")
    interrupted = load_artifact(out, "e1_interrupted_resume.pickle")
    stages["e1-resume"] = execute("e1-resume", out, archive, config["process_timeout_seconds"])
    require("Resume file successfully loaded." in (out / "e1-resume.log").read_text(), "Bilby did not load resume file")
    require(stages["e1-stop"]["pid"] != stages["e1-resume"]["pid"], "Expected a new process")
    stages["e2-start"] = execute("e2-start", out, archive, config["process_timeout_seconds"])
    for field in ("observation", "truth_code"):
        require(stages["e1-resume"][field] == stages["e2-start"][field], f"Unpaired {field}")
    case = load_experiment(MATRIX, archive, "E1")
    names, bounds = case["case"]["parameter_names"].tolist(), case["prior_bounds_code"]
    threshold = config["sampler"]["dlogz"]
    e1, g = check_products(out, "e1", names, bounds, threshold)
    e2, p = check_products(out, "e2", names, bounds, threshold)
    prefix, prefix_logl = np.asarray(interrupted.saved_run["v"]), np.asarray(interrupted.saved_run["logl"])
    require(len(prefix) > 0 and not interrupted.added_live and e1["nested_iterations"] > interrupted.it - 1
            and e1["sampler_likelihood_calls"] > interrupted.ncall, "E1 did not progress from its active checkpoint")
    np.testing.assert_array_equal(g["samples"][:len(prefix)], prefix)
    np.testing.assert_array_equal(g["log_likelihood"][:len(prefix)], prefix_logl)
    np.savez_compressed(out / "smoke-samples.npz", parameter_names=names, truth=case["case"]["parameters_true"],
                        prior_bounds=bounds, e1_checkpoint_samples=prefix, e1_checkpoint_log_likelihood=prefix_logl,
                        **{f"{label}_{key}": arr for label, arrays in (("e1", g), ("e2", p)) for key, arr in arrays.items()})
    markers = ("Generating initial points", "Written checkpoint file", "Checkpoint ready for SIGTERM",
               "Reading resume file", "Resume file successfully loaded", "Sampling time:", "Summary of results")
    events = []
    for stage in stages:
        events.append(f"[{stage}] pid={stages[stage]['pid']} exit_code={stages[stage]['exit_code']}")
        events.extend(line.replace(str(ROOT), "<repo>") for line in (out / f"{stage}.log").read_text().splitlines()
                      if any(marker in line for marker in markers))
    (out / "sampling-events.txt").write_text("\n".join(events) + "\n")

    report = {
        "status": "pass_tdcii_a_original_short_sampling_and_sigterm_restart",
        "matrix_revision": config["matrix_revision"], "matrix_sha256": digest(MATRIX),
        "config_sha256": digest(CONFIG), "runner_sha256": digest(Path(__file__)),
        "fixture_sha256": replay["archive_sha256"], "scope": contract["scope"], "sampler": config["sampler"],
        "seed": read_json(MATRIX)["sampling"]["smoke_seed"],
        "continuation_checkpoint_seconds": config["continuation_checkpoint_seconds"],
        "tolerances": {"absolute": config["likelihood_absolute_tolerance"],
                       "zero_oms_boundary_relative": config["zero_oms_boundary_relative_tolerance"]},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "jax_backend": "cpu", "jax_x64": True,
                        "versions": {name: importlib.metadata.version(name)
                                     for name in ("bilby", "dynesty", "jax", "jaxlib", "numpy", "scipy", "dill")}},
        "p2_replay": {"cases": len(replay["cases"]), "max_absolute_difference": replay["max_abs_jax_numpy_difference"]},
        "stages": stages, "E1": e1, "E2": e2,
        "restart": {"saved_nested_iterations": int(interrupted.it - 1), "saved_likelihood_calls": int(interrupted.ncall),
                    "exact_preserved_sample_and_log_likelihood_rows": len(prefix), "signal": signal.SIGTERM.name},
        "artifacts": {path.name: {"sha256": digest(path), "bytes": path.stat().st_size}
                      for path in sorted(out.iterdir()) if path.is_file()},
    }
    write_json(out / "verification.json", report)
    print(f"PASS: {out / 'verification.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--worker", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = read_json(CONFIG)
    if args.worker:
        worker(args.worker, args.output.resolve(), args.archive.resolve(), config)
    else:
        run(args.output.resolve(), args.archive.resolve(), config)


if __name__ == "__main__":
    main()
