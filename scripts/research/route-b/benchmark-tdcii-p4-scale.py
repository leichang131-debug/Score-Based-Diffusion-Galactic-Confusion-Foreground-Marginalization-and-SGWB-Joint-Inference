#!/usr/bin/env python3
"""Benchmark TDC II analytic likelihoods at the registered window sizes."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import platform
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import h5py
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowError, FlowSettings, integrate_probability_flow, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import (
    CHANNEL_BASIS, CHANNEL_LOGDET, SquareRootVPReference, load_tdcii_route_b_reference,
)
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = Path("configs/research/route-b/tdcii-p4-scale-benchmark.json")
BUDGET = Path("results/research/route-b/p4-tdcii-error-budget")
BUDGET_CFG = Path("configs/research/route-b/tdcii-p4-error-budget.json")
VP_CFG = Path("configs/research/route-b/tdcii-p4-vp-reference.json")
VP_REPORT = Path("results/research/route-b/p4-tdcii-vp-reference/verification.json")
VP_DRIVER = Path("scripts/research/route-b/verify-tdcii-p4-vp-reference.py")
BUDGET_DRIVER = Path("scripts/research/route-b/verify-tdcii-p4-error-budget.py")
P4_1 = Path("results/research/route-b/p4-tdcii-analytic-controls")
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
WINDOWS = Path("configs/research/shared/tdcii-observation-windows.json")
WINDOW_REPORT = Path("results/research/shared/p1-tdcii-observation-windows/verification.json")
OBS = Path("configs/research/shared/observation.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")
RELEASE = Path("results/research/shared/tdcii-training-inputs/manifest.json")
RELEASE_PATH = Path("data/raw/tdcii-training/TDCII2.8_EQ.h5")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checksum(a, dtype):
    return sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else 1024 * value)


def layouts(cfg, windows, observation):
    output = {}
    for name, item in cfg["windows"].items():
        contract = {**windows, "presets": {**windows["presets"]}}
        if "narrow_from" in item:
            pivot = contract["presets"][item["preset"]]
            band = contract["presets"][item["narrow_from"]]["band_hz"]
            contract["presets"][item["preset"]] = {**pivot, "band_hz": band}
        output[name] = tdcii_window(contract, item["preset"], observation["nominal_arm_length_m"],
                                     observation["speed_of_light_m_per_s"])
    return output


def audit_release(all_layouts, cfg, evidence, expected, digest):
    path = ROOT / RELEASE_PATH
    entry = expected["files"][path.name]
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError("Official equal-arm file differs from verified release")
    reports = {}
    first = {}
    with h5py.File(path, "r") as f:
        for name, layout in all_layouts.items():
            starts, bins = layout["raw_start_indices"], layout["rfft_bin_indices"]
            n = layout["raw_samples_per_segment"]
            times = (starts[:, None] + np.arange(n)) * layout["cadence_s"]
            for i, a in enumerate(starts):
                np.testing.assert_array_equal(f["data/time"][a:a + n], times[i])
            arrays = []
            for component in ("XYZ", "foreground", "noise", "sgwb"):
                raw = np.stack([f[f"data/{component}"][:, a:a + n].T for a in starts])
                spec = tdcii_spectra(raw, layout)
                arrays.append(spec.fft_xyz)
            total, *parts = arrays
            error = float(np.max(abs(total - sum(parts))) / np.max(abs(total)))
            if error >= cfg["gates"]["official_fft_closure_relative"]:
                raise ValueError(f"Official FFT closure failed for {name}")
            peak = evidence["sound_wave_injected_peak_hz"]
            n_days, n_features = len(starts), len(bins)
            mask_hash = checksum(bins, "<i8")
            t_hash = checksum(starts, "<i8")
            if "narrow_from" not in cfg["windows"][name]:
                expected_axes = evidence["td_presets"][cfg["windows"][name]["preset"]]
                if (mask_hash != expected_axes["retained_rfft_bin_indices_sha256"]
                        or t_hash != expected_axes["raw_starts_sha256"]):
                    raise ValueError(f"Unexpected frozen P1 mask or TCB starts for {name}")
            else:
                np.testing.assert_array_equal(bins, all_layouts["four_day"]["rfft_bin_indices"])
                np.testing.assert_array_equal(starts, all_layouts["eight_day_wide"]["raw_start_indices"])
            for old_name, old in first.items():
                old_bins = all_layouts[old_name]["rfft_bin_indices"]
                common_days = min(len(old), n_days)
                common, fi, fj = np.intersect1d(old_bins, bins, return_indices=True)
                if common.size:
                    np.testing.assert_array_equal(old[:common_days, fi], total[:common_days, fj])
            first[name] = total
            reports[name] = {
                "role": "official_equal_arm_release_input_audit",
                "days": n_days, "bins": n_features, "real_dimension": n_days * n_features * 6,
                "cadence_seconds": layout["cadence_s"], "fft_samples": layout["fft_samples"],
                "first_last_raw_tcb_s": [int(times[0, 0]), int(times[-1, -1])],
                "frequency_hz_bounds": [float(spec.frequency[0]), float(spec.frequency[-1])],
                "bins_above_registered_peak": int(np.sum(spec.frequency > peak)),
                "peak_hz": peak, "fft_psd_factor": spec.fft_psd_factor,
                "mask_index_sha256": mask_hash, "raw_start_sha256": t_hash,
                "official_fft_sha256": checksum(total, "<c16"),
                "official_relative_fft_component_closure": error,
                "physical_covariance_for_this_release": "not_used_for_benchmark",
            }
    return {"release_sha256": entry["sha256"], "release_file": path.name, "windows": reports}


def load_inputs(cfg, helper):
    digest = helper["digest"]
    pinned = helper["pinned"]
    evidence = (BUDGET / "verification.json", BUDGET / "replay.json", VP_CFG, VP_REPORT,
                P4_1 / "candidate-registry.json", HANDOFF, MATRIX, WINDOWS, WINDOW_REPORT, OBS, RELEASE,
                BUDGET_CFG)
    values = {p: pinned(p, cfg["source_revision"]) for p in evidence}
    budget = values[BUDGET / "verification.json"]
    vp = values[VP_REPORT]
    if (budget["status"] != "pass_tdcii_p4_5_error_budget_and_fast_solver"
            or digest(ROOT / BUDGET / "verification.json") !=
               values[BUDGET / "replay.json"]["byte_identical_outputs_sha256"]["verification.json"]
            or digest(ROOT / BUDGET / "solver-scan.csv") != budget["outputs_sha256"]["solver-scan.csv"]
            or budget["selected"]["label"] != "precise"):
        raise ValueError("P4.5 solver acceptance was not verified")
    cfg_p4 = values[VP_CFG]
    scope = vp["scope"]
    if not scope == budget["scope"]:
        raise ValueError("Inconsistent two-day upstream scope")
    return values, budget, cfg_p4, evidence


def fields(cfg, helper, driver, values, budget, vp_cfg, window, fixture):
    handoff = values[HANDOFF]
    if helper["digest"](fixture) != budget["fixture_sha256"]:
        raise ValueError("Benchmark fixture hash differs from P4.5")
    registered = values[P4_1 / "candidate-registry.json"]
    paths = (ROOT / MATRIX, fixture, ROOT / CACHE)
    expected = {k: handoff["fixture_and_cache_hashes"][k] for k in
                ("expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    entry, donor = load_tdcii_route_b_reference(*paths, cfg["physical_experiment"],
                                                cfg["physical_selection"], **expected)
    anchor = np.asarray(registered["candidates"][registered["anchor"]])
    all_layouts = layouts(cfg, values[WINDOWS], values[OBS])
    dimensions = all_layouts[window]
    shape = (len(dimensions["raw_start_indices"]), len(dimensions["rfft_bin_indices"]), 6)
    base_bins = all_layouts["two_day"]["rfft_bin_indices"]
    wide = all_layouts["eight_day_wide"]
    wide_bins = wide["rfft_bin_indices"]
    mask = dimensions["rfft_bin_indices"]
    if (np.any(np.diff(base_bins) != 1) or np.any(np.diff(wide_bins) != 1)
            or not np.array_equal(base_bins, wide_bins[:len(base_bins)])):
        raise ValueError("Scale-control reuse requires contiguous, nested frequency bins")
    source_columns = (mask - base_bins[0]) % len(base_bins)
    source_days = np.arange(shape[0]) % donor.data_shape[0]

    def covariance(theta):
        return donor.conditioned_covariance(theta)[source_days[:, None], source_columns]

    anchor_cov = covariance(anchor)
    white = helper["affine_for_mode"]("day_frequency",
                                       anchor_cov, shape, vp_cfg)
    if window == "two_day":
        packed = entry["case"]["data/packed_xyz"]
        np.testing.assert_array_equal(entry["case"]["frequency"], dimensions["frequency_grid_hz"][mask])
    else:
        noise = np.random.default_rng(cfg["synthetic_seed"]).standard_normal(
            (len(wide["raw_start_indices"]), len(wide_bins), 6))
        z = noise[:shape[0], mask - wide_bins[0]]
        root = np.linalg.cholesky(anchor_cov)
        y = np.linalg.solve(CHANNEL_BASIS, root @ z[..., None])[..., 0]
        packed = np.moveaxis(y, -1, 0)
    x = white.apply(packed)
    log_jac = white.log_abs_det
    mean = -(white.matrix @ white.center[..., None])[..., 0]
    lift = np.linalg.solve(CHANNEL_BASIS.T, white.matrix.swapaxes(-2, -1)).swapaxes(-2, -1)
    undo = CHANNEL_BASIS @ np.linalg.inv(white.matrix)
    source = {
        "input": cfg["windows"][window]["input"], "shape": list(shape),
        "conditioned_anchor_covariance_sha256": checksum(anchor_cov, "<f8"),
        "packed_observation_sha256": checksum(packed, "<f8"),
        "donor_native_bin_assignment_sha256": checksum(base_bins[source_columns], "<i8"),
        "donor_day_assignment": source_days.tolist(),
    }
    coefficients = values[VP_REPORT]["coefficients"]
    schedule = VPSchedule(coefficients["0.0"]["beta"], coefficients["1.0"]["beta"])
    return registered, covariance, white, x, mean, lift, undo, log_jac, schedule, source


def timed(theta, cov_at, white, x, mean, lift, undo, log_jac, schedule, shift_scale, method, solver, driver):
    start = perf_counter()
    part = start
    cov = cov_at(theta)
    covariance_seconds = perf_counter() - part
    part = perf_counter()
    if method == "direct" or np.any(shift_scale):
        root = np.linalg.cholesky(cov)
        shift = shift_scale * np.sqrt(np.sum((lift @ root)**2, axis=-1))
    score_seconds = terminal_seconds = 0.
    flow_seconds = 0.
    nfe = steps = 0
    status = "ok"
    if method == "direct":
        conditioned_delta = undo @ (x - mean - shift)[..., None]
        z = np.linalg.solve(root, conditioned_delta)
        logdet = 2 * np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum()
        logpdf = -.5 * (x.size * np.log(2 * np.pi) + logdet + np.sum(z**2))
        logpdf += int(np.prod(x.shape[:2])) * CHANNEL_LOGDET
        preparation_seconds = perf_counter() - part
    else:
        gaussian = SquareRootVPReference(mean, cov, white, schedule)
        target = driver["ShiftedReference"](gaussian, schedule, shift) if np.any(shift_scale) else gaussian
        residual = GaussianScoreDifference(gaussian, target) if target is not gaussian else zero_residual
        corrected = CorrectedScore(gaussian, residual)
        preparation_seconds = perf_counter() - part

        def field(state, t):
            nonlocal score_seconds
            before = perf_counter()
            result = corrected(state, t)
            score_seconds += perf_counter() - before
            return result

        def terminal(state, t):
            nonlocal terminal_seconds
            before = perf_counter()
            result = (target.evaluate(state, t).logpdf if method == "strict"
                      else standard_normal_logpdf(state, t))
            terminal_seconds += perf_counter() - before
            return result

        part = perf_counter()
        try:
            flow = integrate_probability_flow(x, field, schedule, terminal, solver)
        except FlowError as exc:
            status = exc.status
            logpdf = None
            nfe = exc.nfe
        else:
            logpdf = flow.model_logpdf + log_jac
            nfe, steps = flow.nfe, flow.accepted_steps
        flow_seconds = perf_counter() - part
    wall = perf_counter() - start
    return dict(status=status, logpdf=None if logpdf is None else float(logpdf), nfe=nfe, accepted_steps=steps,
                wall_seconds=wall, covariance_seconds=covariance_seconds,
                reference_preparation_seconds=preparation_seconds, flow_seconds=flow_seconds,
                score_divergence_seconds=score_seconds, terminal_seconds=terminal_seconds,
                flow_other_seconds=max(0., flow_seconds - score_seconds - terminal_seconds))


def worker(args, cfg, helper, driver, values, budget, vp_cfg):
    window, method, control = args.worker
    start = perf_counter()
    registry, cov_at, white, x, mean, lift, undo, log_jac, schedule, source = fields(
        cfg, helper, driver, values, budget, vp_cfg, window, args.fixture)
    shift = np.asarray(values[BUDGET_CFG]["mean_shift_in_marginal_sd"] if control == "known_mean_shift" else np.zeros(6))
    solvers = {
        "strict": budget["reference"]["strict_settings"] if window == "two_day"
                  else budget["reference"]["refined_settings"],
        **{k: v["settings"] for k, v in budget["trial_solvers"].items()},
        **cfg["fallback_solvers"],
    }
    solver = None if method == "direct" else FlowSettings(terminal_time=budget["selected"]["terminal_time"],
                                                           **solvers[method])
    order = cfg["candidates"]
    points = {k: np.asarray(registry["candidates"][k]) for k in order}
    setup = perf_counter() - start
    rss_before = peak_rss()
    rows = []
    for phase, count in (("cold", 1), ("warmup", cfg["warmup_passes"]), ("steady", cfg["steady_passes"])):
        for repeat in range(count):
            names = [registry["anchor"]] if phase == "cold" else order[repeat:] + order[:repeat]
            for name in names:
                row = timed(points[name], cov_at, white, x, mean, lift, undo, log_jac, schedule, shift,
                            method, solver, driver)
                rows.append(dict(window=window, method=method, control=control, phase=phase,
                                 repeat=repeat, candidate=name, **row))
    rss_after = peak_rss()
    # Independent QR oracle outside the measured calls, on the same coordinates.
    expected = {}
    if method == "direct":
        for name, theta in points.items():
            root = lift @ np.linalg.cholesky(cov_at(theta))
            expected[name] = helper["oracle"](x - mean - shift * np.sqrt(np.sum(root**2, axis=-1)),
                                              root, 1., 0.)[2] + log_jac
    write(args.output, {
        "window": window, "method": method, "control": control, "source": source,
        "setup_seconds": setup, "rss_before_calls_bytes": rss_before,
        "peak_rss_after_calls_bytes": rss_after, "rows": rows, "direct_oracle": expected,
        "solver": None if solver is None else vars(solver),
    })


def pair_error(estimate, truth, pairs):
    values = [(abs((estimate[a] - estimate[b]) - (truth[a] - truth[b])), a, b) for a, b in pairs]
    error, a, b = max(values)
    return {"maximum_absolute_error": error, "worst_pair": [a, b], "pairs": len(values)}


def quantiles(vals):
    return {name: float(value) for name, value in zip(("p10", "median", "p90"), np.quantile(vals, (.1, .5, .9)))}


def summarize(record, order, cfg):
    cold = next(r for r in record["rows"] if r["phase"] == "cold")
    steady = [r for r in record["rows"] if r["phase"] == "steady" and r["status"] == "ok"]
    failures = [r for r in record["rows"] if r["status"] != "ok"]
    output = {
        "window": record["window"], "method": record["method"], "control": record["control"],
        "setup_seconds": record["setup_seconds"], "rss_before_calls_bytes": record["rss_before_calls_bytes"],
        "peak_rss_after_calls_bytes": record["peak_rss_after_calls_bytes"],
        "solver": record["solver"], "cold_wall_seconds": cold["wall_seconds"], "cold_nfe": cold["nfe"],
        "total_calls": len(record["rows"]), "steady_successes": len(steady),
        "failures": [{k: row[k] for k in ("phase", "candidate", "status", "nfe")} for row in failures],
        "steady_wall_seconds": quantiles([r["wall_seconds"] for r in steady]) if steady else None,
        "steady_nfe": quantiles([r["nfe"] for r in steady]) if steady else None,
        "steady_component_medians": {
            k: float(np.median([r[k] for r in steady])) for k in (
                "covariance_seconds", "reference_preparation_seconds", "flow_seconds",
                "score_divergence_seconds", "terminal_seconds", "flow_other_seconds")
        } if steady else None,
    }
    if failures:
        return output, None
    ref = {r["candidate"]: r["logpdf"] for r in steady if r["repeat"] == 0}
    if (list(ref) != order or len(steady) != len(order) * cfg["steady_passes"]):
        raise ValueError("Incomplete benchmark candidate set")
    repeat_max = max(abs(r["logpdf"] - ref[r["candidate"]]) for r in record["rows"])
    if repeat_max > cfg["gates"]["repeat_absolute"]:
        raise ValueError(f"Numerical replay varied within the isolated worker: {repeat_max}")
    output["repeat_max_absolute_error"] = repeat_max
    return output, ref


def execute(args, cfg, helper, values, budget, evidence):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    release = audit_release(layouts(cfg, values[WINDOWS], values[OBS]), cfg, values[WINDOW_REPORT],
                            values[RELEASE], helper["digest"])
    write(out / "input-audit.json", release)
    hardware = {"architecture": platform.machine()}
    if sys.platform == "darwin":
        hw = subprocess.check_output(["system_profiler", "SPHardwareDataType"], text=True)
        hardware.update({name: val.strip() for line in hw.splitlines() if ":" in line
                         for name, val in [line.strip().split(":", 1)] if name in ("Model Name", "Chip", "Memory")})
    order = cfg["candidates"]
    pairs = list(combinations(order, 2))
    numerics, timings, sources, groups, selected = [], [], {}, [], {}
    budget_rows = {}
    with (ROOT / BUDGET / "solver-scan.csv").open() as f:
        for row in csv.DictReader(f):
            if row["observation"] == f"{cfg['physical_selection']}/{cfg['physical_experiment']}":
                budget_rows[row["control"], row["solver"], row["candidate"]] = float(row["combined_logpdf"])
    for window in cfg["windows"]:
        current = []
        methods = [*cfg["methods"], *cfg["additional_methods"].get(window, [])]
        for control in cfg["controls"]:
            reference = {}
            for method in methods:
                path = out / f"worker-{window}-{control}-{method}.json"
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--fixture", str(args.fixture),
                                "--output", str(path), "--worker", window, method, control], cwd=ROOT, check=True)
                record = read(path)
                if window in sources and sources[window] != record["source"]:
                    raise ValueError("Workers disagreed about the frozen benchmark input")
                sources[window] = record["source"]
                result, ref = summarize(record, order, cfg)
                for row in record["rows"]:
                    timing_fields = {k for k in row if k.endswith("_seconds")}
                    timings.append(row)
                    numerics.append({k: v for k, v in row.items() if k not in timing_fields})
                if method == "direct":
                    direct = record["direct_oracle"]
                    error = max(abs(ref[k] - direct[k]) for k in order)
                    if error >= cfg["gates"]["clean_direct_absolute"]:
                        raise ValueError(f"Direct Gaussian disagreeing with QR: {window}/{control}/{error}")
                    result["direct_qr_absolute_error"] = error
                    reference["direct"] = direct
                elif ref is not None:
                    direct = reference["direct"]
                    result["pair_vs_direct"] = pair_error(ref, direct, pairs)
                    if method == "strict":
                        if (max(abs(ref[k] - direct[k]) for k in order) >= cfg["gates"]["strict_absolute"]
                                or result["pair_vs_direct"]["maximum_absolute_error"] >= cfg["gates"]["strict_pair_absolute"]):
                            raise ValueError(f"Strict accuracy failed: {window}/{control}/{result}")
                        result["absolute_vs_direct"] = max(abs(ref[k] - direct[k]) for k in order)
                        reference["strict"] = ref
                    else:
                        result["pair_vs_strict"] = pair_error(ref, reference["strict"], pairs)
                        result["passed_pair_gate"] = max(result[field]["maximum_absolute_error"] for field in
                            ("pair_vs_direct", "pair_vs_strict")) < cfg["gates"]["fast_pair_absolute"]
                        if window == "two_day" and method in budget["trial_solvers"]:
                            delta = max(abs(ref[k] - budget_rows[control, method, k]) for k in order)
                            if delta > cfg["gates"]["clean_direct_absolute"]:
                                raise ValueError(f"Two-day fast likelihood disagrees with P4.5: {method}/{delta}")
                            result["absolute_vs_p4_5"] = delta
                if method in ("direct", "strict") and ref is None:
                    raise ValueError(f"Reference solver failed: {window}/{control}/{method}")
                current.append(result)
            print(f"Scale benchmark completed {window}/{control}", flush=True)
        names = [method for method in methods if method not in ("direct", "strict")]
        def qualifies(method):
            rows = [r for r in current if r["method"] == method]
            return len(rows) == len(cfg["controls"]) and all(r.get("passed_pair_gate") for r in rows)
        if not any(qualifies(m) for m in names):
            raise ValueError(f"No registered solver met the pairwise gate for {window}")
        selected[window] = next(m for m in names if qualifies(m))
        groups.extend(current)

    for name, rows in (("numeric-cases.csv", numerics), ("timings.csv", timings)):
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    digest = helper["digest"]
    report = {
        "status": "pass_tdcii_p4_6_actual_two_day_and_synthetic_scale_benchmark",
        "source_revision": cfg["source_revision"], "hardware": hardware,
        "runtime": {"system": platform.system(), "machine": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__,
                    "scipy": version("scipy"), "jax": jax.__version__,
                    "backend": jax.default_backend(), "jax_x64": jax.config.x64_enabled},
        "gates": cfg["gates"], "candidate_order": order, "candidate_pairs_per_group": len(pairs),
        "input_sha256": {str(p): digest(ROOT / p) for p in (*evidence, CONFIG, CACHE, BUDGET / "solver-scan.csv")},
        "fixture_sha256": digest(args.fixture),
        "code_sha256": {str(p): digest(ROOT / p) for p in (
            Path(__file__).resolve().relative_to(ROOT), VP_DRIVER, BUDGET_DRIVER,
            Path("src/sgwb_diffusion/likelihoods/probability_flow.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"),
            Path("src/sgwb_diffusion/data/tdcii_preprocessing.py"),
            Path("src/sgwb_diffusion/data/tdcii_windows.py"))},
        "window_sources": sources, "selected_by_window": selected,
        "benchmark_groups": groups, "total_calls": len(timings),
        "outputs_sha256": {name: digest(out / name) for name in (
            "input-audit.json", "numeric-cases.csv", "timings.csv")},
    }
    write(out / "verification.json", report)
    print(report["status"], flush=True)


def main(args):
    if not jax.config.x64_enabled:
        raise ValueError("JAX_ENABLE_X64=1 is required")
    helper = runpy.run_path(str(ROOT / VP_DRIVER))
    driver = runpy.run_path(str(ROOT / BUDGET_DRIVER))
    cfg = read(ROOT / CONFIG)
    values, budget, vp_cfg, evidence = load_inputs(cfg, helper)
    if args.worker:
        worker(args, cfg, helper, driver, values, budget, vp_cfg)
    else:
        execute(args, cfg, helper, values, budget, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    main(parser.parse_args())
