#!/usr/bin/env python3
"""Measure registered TDC II likelihoods on the A800 host's FP64 CPU path."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy


ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
PROTOCOL = CONFIG / "v193-step0608/protocol.json"
FULL_PLAN = CONFIG / "v193-step0605/protocol.json"
FULL_REFERENCE = ROOT / "v193-step0604/raw-reference.npz"
HISTORY = ROOT / "p66-tdcii-lc54/known-answer.npz"
OBS_FULL = ROOT / "v193-step0604/density-conservation.npz"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
PROJECTED = ("D60", "B1-60", "B2-60")
STRATA = ("center", "tail", "stress")
FP64 = "<f8"
GIB = 1024**3


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_hash(value):
    return sha256(np.ascontiguousarray(value, dtype=FP64)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, document):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(document, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def rss_bytes():
    scale = 1 if sys.platform == "darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)


def node_available_bytes():
    if not sys.platform.startswith("linux"):
        return None
    available = next((int(x.split()[1]) * 1024 for x in Path("/proc/meminfo").read_text().splitlines()
                      if x.startswith("MemAvailable:")), None)
    # On a configured cgroup v2 container the mount may already expose the
    # assigned group, as on the experiment host. A missing limit is logged as such.
    root = Path("/sys/fs/cgroup")
    try:
        limit = int((root / "memory.max").read_text())
        current = int((root / "memory.current").read_text())
        group = max(0, limit - current)
    except (OSError, ValueError):
        group = None
    return min(x for x in (available, group) if x is not None) if any(
        x is not None for x in (available, group)) else None


def device_log(out, smoke):
    query = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
             "--format=csv,noheader"]
    try:
        call = subprocess.run(query, text=True, capture_output=True, timeout=15, check=False)
        stdout, stderr = call.stdout, call.stderr
        qualified = (sys.platform == "linux" and call.returncode == 0 and "A800" in stdout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        stdout, stderr, qualified = "", type(exc).__name__, False
    log = out / "gpu-device.log"
    with log.open("a") as stream:
        stream.write(stdout)
        if stderr:
            stream.write(stderr.rstrip() + "\n")
    return {
        "server_qualified": bool(qualified and not smoke), "linux": sys.platform == "linux",
        "gpu_inventory_sha256": digest(log), "path": "CPU FP64; CUDA kernels not used by this target",
        "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "threads": {v: os.environ.get(v) for v in THREAD_VARIABLES},
        "cpu_available_bytes": node_available_bytes(), "scratch_free_bytes": shutil.disk_usage(out).free,
    }


def protocol(path):
    cfg = read(path)
    for relative, expected in cfg["pinned_sha256"].items():
        require(digest(relative) == expected, "Frozen input changed: " + relative)
    parent = read(cfg["parent_decision"])
    require(parent["eligible_for_06_0_8"]
            and parent["sampler_selected"] == "delayed_acceptance", "Missing 06.0.7 admission")
    controls = cfg["physical"]
    require(controls["warmup_per_stratum"] == 5 and controls["unique_calls_per_stratum"] == 100
            and controls["repeated_calls_per_stratum"] == 10 and tuple(controls["strata"]) == STRATA
            and tuple(controls["targets"]) == (*PROJECTED, "D4740")
            and tuple(controls["laws"]) == ("G", "P"), "Unexpected frozen physical panel")
    require(cfg["legacy_sampling"] == {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
            "Legacy pause contract changed")
    return cfg


def verify_layout_plan(full_plan):
    """Verify every pinned reference artifact used by the 4,740D likelihood."""
    for path, expected in full_plan["pinned_sha256"].items():
        require(digest(path) == expected, "06.0.5 exact-reference input changed: " + path)
    design = full_plan["layout"]
    require(design["days"] == 2 and design["full_real_dimension"] == 4740,
            "Full Gaussian loader requires the qualified two-day physical geometry")


def point_panel(controls, target_cfg, truth, count):
    """Use the common registered deterministic point construction across methods and laws."""
    bounds = np.asarray(target_cfg["prior_bounds"], dtype=float)
    lower, upper = bounds.T
    width = upper - lower
    origin = (truth - lower) / width
    stress = np.asarray(read(CONFIG / "v193-step0607/protocol.json")["physical"]["support_panel"]["stress_physical"])
    stress_scaled = (stress - lower) / width
    result = {}
    for j, name in enumerate(STRATA):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([controls["root"], 2, j])))
        if name == "center":
            unit = origin + rng.uniform(-.06, .06, (count, len(origin)))
        elif name == "tail":
            unit = origin + rng.uniform(-.08, .08, (count, len(origin)))
            axes = np.array([0, 4, 5, 6, 7, 8, 9])
            for i in range(count):
                axis = axes[i % len(axes)]
                edge = rng.uniform(.005, .05)
                unit[i, axis] = edge if (i // len(axes)) % 2 == 0 else 1 - edge
        else:
            unit = stress_scaled[np.arange(count) % len(stress)] + rng.uniform(-.004, .004, (count, len(origin)))
        result[name] = lower + np.clip(unit, 1e-8, 1 - 1e-8) * width
    joined = np.concatenate(list(result.values()))
    require(np.isfinite(joined).all() and (joined > lower).all() and (joined < upper).all()
            and len(np.unique(joined, axis=0)) == len(joined), "Physical panel is not finite, unique and inside support")
    return result


class Projected:
    """Call exactly the dense D or archived learned B with all ten coordinates."""

    def __init__(self, target_cfg, target, law):
        from tdcii_item05_target import Target
        from tdcii_v193_step0601 import DenseTarget

        seed = target_cfg["B2"]["seed"] if target == "B2-60" else target_cfg["seed"]
        self.target = DenseTarget(target_cfg, law) if target == "D60" else Target({**target_cfg, "seed": seed}, law)
        self.truth = self.target.truth
        self.latest_sections = {}
        self.dimension = self.target.y.size
        self.model = target
        self.seed_index = PROJECTED.index(target)
        self.binding = {"observation_sha256": self.target.observation_sha256,
                        "measure": "Original 06.0.1 stable XYZ and frozen scale",
                        "weights_seed": None if target == "D60" else seed,
                        "extra_cache": "Per-call covariance and density are recomputed"}

    def values(self, point):
        if self.model == "D60":
            value = self.target.loglike(point)
        else:
            value = self.target.model.clean_log_likelihood(self.target.y, point)[0, 1]
        return np.array([value])

    def witness(self, points, tolerance):
        from tdcii_item04_grid import independent_density

        strict = independent_density()
        picked = [self.truth, *(p[i] for p in points.values() for i in sorted({0, len(p)//2, len(p)-1}))]
        errors = [abs(self.values(theta)[0] - strict.at(theta, self.target.y)[0, self.seed_index])
                  for theta in picked]
        maximum = float(max(errors))
        return {"passed": bool(np.isfinite(maximum) and maximum <= tolerance),
                "abs_max_nat": maximum, "gate_nat": tolerance, "reference_count": len(picked),
                "oracle": "Independent 06.0.1/06.0.6 projected full Gaussian or signed mixture"}


class FullGaussian:
    """Two-day exact full D with fixed source IDs and qualified natural measure."""

    def __init__(self, fixed, design, lease):
        from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import FrequencyGaussianLayout

        self.plan = read(FULL_PLAN)
        verify_layout_plan(self.plan)
        self.geometry = self.plan["layout"]
        self.days = self.geometry["days"]
        self.bins = np.arange(self.geometry["full_fft_bin_inclusive"][0],
                              self.geometry["full_fft_bin_inclusive"][1] + 1)
        self.layout = FrequencyGaussianLayout.from_window(self.geometry["fft_samples"], self.days, self.bins)
        with np.load(self.plan["window_archive"], allow_pickle=False) as f:
            np.testing.assert_array_equal(self.bins, f["bins"])
            historic_jacobian = -3 * self.days * sum(
                np.log(np.diag(f[key])).sum() for key in ("cosine_lower", "sine_lower"))
            self.window_jacobian_drift = float(abs(self.layout.window.logabsdet - historic_jacobian))
            # Exact factorizations on another BLAS can differ in low bits.
            # Numerical witnesses below independently verify both measures.
        require(self.window_jacobian_drift <= 1e-7, "Fixed Hann Jacobian changed")
        archive_manifest = read(self.plan["physical_cache_manifest"])
        for filename, fingerprint in archive_manifest["pinned_input_sha256"].items():
            require(digest(filename) == fingerprint, "Full covariance input changed: " + filename)
        density_manifest = read(OBS_FULL.with_suffix(".json"))
        require(density_manifest["passed"] and digest(OBS_FULL) == density_manifest["density_arrays_sha256"],
                "Detached full-band G/P published witness changed")
        self.records = archive_manifest["matrices"]
        self.truth = np.array(self.records[0]["theta"])
        self.dimension = self.geometry["full_real_dimension"]
        with np.load(OBS_FULL, allow_pickle=False) as obs:
            self.observations = obs["new_gp_paired_observations"]
            self.pair_reference = obs["new_gp_raw_density"]
        with np.load(HISTORY, allow_pickle=False) as hist:
            self.history_y = hist["G_observations"]
            np.testing.assert_array_equal(hist["theta"], [v["theta"] for v in self.records[1:]])
        with np.load(FULL_REFERENCE, allow_pickle=False) as hist:
            self.history_reference = hist["full_absolute_direct"]
        self.binding = {"observation_sha256": {law: array_hash(y)
                                               for law, y in zip(("G","P"), self.observations, strict=True)},
                        "measure": "Raw XYZ; stable XYZ channel determinant counted once",
                        "window_fingerprint": self.layout.window.fingerprint,
                        "frequency_bins": [int(self.bins[0]), int(self.bins[-1])],
                        "leaf_max_bins": self.plan["tree"]["leaf_max_bins"], "rank_truncation": False,
                        "design": design, "frozen_source_ids": True}
        self.mode = design
        self.latest_sections = {}
        self.check_memory = lease
        self._cache = {}
        if design == "cached":
            require(fixed is not None and fixed.is_dir(), "Supply --covariance-cache with the 06.0.4 archive")
            self.cache_root = fixed
            for row in self.records:
                path = fixed / row["file"]
                require(digest(path) == row["sha256"], "Cached covariance changed: " + row["file"])
                self._cache[tuple(row["theta"])] = path
        else:
            self.check_memory()
            builder = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step0604-physical.py"))
            context, old, kernel, dim, bins, positions, ids, layout, reference = builder["layout_setup"]()
            self.moments, _, checks = builder["coherent_moments"](context, old, kernel, dim, positions, ids)
            self.kernel = kernel
            self.covariance_builder = reference["dense_band_periodic"]
            self.spectra = builder["load"](builder["SPECTRA"])
            self.hubble = self.spectra["hubble_si"].item()
            source_id = sha256(np.ascontiguousarray(ids, dtype="<i8")).hexdigest()
            stored = read(self.plan["physical_cache_manifest"])
            require(source_id == stored["source_ids_sha256"] and len(ids) == stored["source_count"],
                    "Fixed roster changed")
            self.binding.update(source_checks=checks, source_ids_sha256=source_id,
                                source_count=len(ids), source_moment_bytes=self.moments.nbytes)
            self.check_memory()

    def covariance(self, point):
        if self.mode == "cached":
            return np.load(self._cache[tuple(point)], mmap_mode="r", allow_pickle=False)
        from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
        from sgwb_diffusion.physics.foreground import target_band_power

        g = self.geometry
        k = self.kernel
        dt = g["cadence_s"]
        parts = stationary_component_psds(self.spectra, point, self.hubble)
        stationary = sum(parts.values())
        cov = self.covariance_builder(stationary.conj()/(2 * dt), g["raw_samples_per_day"],
                                      g["fft_samples"], self.bins)
        ratio = target_band_power(k["band_edges_hz"], point[None, 2:6], self.hubble,
                                  k["reference_frequency_hz"].item(),
                                  order=k["quadrature_order"].item())[0, k["populated_band_indices"]]
        ratio = ratio / k["uncut_catalogue_power"]
        cov += np.einsum("b,bij->ij", ratio, self.moments)
        return (cov + cov.T) / 2

    def factor(self, cov):
        from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import TDCIIFrequencyGaussian

        root = TDCIIFrequencyGaussian.factor(self.layout, cov,
                                            leaf_width=self.binding["leaf_max_bins"], rank=None)
        require(root.tree.relative_covariance_error_bound == 0,
                "Only the audited non-truncated full Gaussian solver is registered")
        return root

    def values(self, point):
        start = perf_counter()
        covariance = self.covariance(point)
        covariance_done = perf_counter()
        factor = self.factor(covariance)
        factor_done = perf_counter()
        likelihood = factor.logpdf(self.observations.T, raw_xyz_measure=True)
        self.latest_sections = {"covariance_seconds": covariance_done - start,
                                "factor_seconds": factor_done - covariance_done,
                                "density_action_seconds": perf_counter() - factor_done}
        return likelihood

    def witness(self, panel, smoke):
        from scipy.linalg import cholesky, solve_triangular

        # Reproduce every archived physical node first. Validate the new support
        # and observation measure with an independent natural-coordinate factor.
        expected_xyz = (self.dimension//3) * np.log(6.)
        group = self.plan["full_matrix"]
        selected_gp = group["development_G_P_control_nodes"]
        cfg = self.plan["error_budget"]
        selected = [0, 19, 25] if smoke else group["parameter_nodes"]
        historical, direct, pair_law = [], [], []
        for i in selected:
            point = np.asarray(self.records[i+1]["theta"])
            covariance = self.covariance(point)
            factor = self.factor(covariance)
            data = self.history_y
            fitted = factor.logpdf(data.T, raw_xyz_measure=True)
            historical.append(np.max(np.abs(fitted - self.history_reference[i])))
            if i in selected_gp:
                local = selected_gp.index(i)
                exact_pair = self.pair_reference[local] + expected_xyz
                reproduced = factor.logpdf(self.observations.T, raw_xyz_measure=True)
                pair_law.append(np.max(np.abs(reproduced - exact_pair)))
            self.check_memory()
        if self.mode == "rebuild":
            for group_points in panel.values():
                for i in sorted({0, len(group_points)//2, len(group_points)-1}):
                    covariance = self.covariance(group_points[i])
                    diagonal = np.sqrt(np.diag(covariance))
                    matrix = covariance/diagonal[:, None]/diagonal[None, :]
                    root = cholesky((matrix + matrix.T)*.5, lower=True, check_finite=False)
                    white = solve_triangular(root, self.observations.T/diagonal[:, None],
                                             lower=True, check_finite=False)
                    logdet = 2*(np.log(diagonal).sum() + np.log(root.diagonal()).sum())
                    oracle = -.5*(self.dimension*np.log(2*np.pi) + logdet + (white*white).sum(axis=0))
                    fitted = self.factor(covariance).logpdf(self.observations.T, raw_xyz_measure=True)
                    direct.append(np.max(np.abs(fitted - (oracle + expected_xyz))))
                    self.check_memory()
        inherited = cfg["full_direct_reference_absolute_nat_max"]
        historical_max, pair_max = map(lambda x: float(max(x)), (historical, pair_law))
        direct_max = float(max(direct)) if direct else None
        passed = max(historical_max, pair_max) <= inherited and (direct_max is None or direct_max <= 1e-7)
        return {"passed": bool(passed), "archived_parameter_nodes": len(selected),
                "hist_abs_max_nat": historical_max, "paired_abs_max_nat": pair_max,
                "inherited_archived_abs_gate_nat": inherited, "same_matrix_abs_max_nat": direct_max,
                "new_same_matrix_nodes": len(direct), "same_matrix_gate_nat": 1e-7,
                "prior_all_node_acceptance": ROOT.joinpath("v193-step0605/decision.json").as_posix(),
                "window_jacobian_drift": self.window_jacobian_drift}


def summaries(rows):
    result = {}
    for stratum in (*STRATA, "archive", "cold"):
        measured = [r for r in rows if r["stratum"] == stratum]
        if not measured:
            continue
        result[stratum] = {}
        for phase in sorted({r["phase"] for r in measured}):
            subset = [r["seconds"] for r in measured if r["phase"] == phase]
            result[stratum][phase] = {
                "count": len(subset), "mean_seconds": float(np.mean(subset)),
                "median_seconds": float(np.median(subset)), "p95_seconds": float(np.quantile(subset, .95)),
            }
    return result


def run(args, cfg):
    start = perf_counter()
    settings = cfg["physical"]
    budget = cfg["budgets"]
    target_cfg = read(settings["target_config"])
    is_full = args.target == "D4740"
    cached = is_full and args.full_reference == "cached"
    laws = ["G", "P"] if is_full else [args.law]
    status = {"target": args.target, "laws": laws, "protocol_sha256": digest(args.protocol),
              "benchmark_code_sha256": digest(__file__), "passed": False, "call_budget_passed": False,
              "complete_timing_panel": False, "numerical_witness": {"passed": False},
              "design": "two-day_eq_fixed_IDs", "admitted_sampler_scope": "no_full_band_chain" if is_full else "verified_60D",
              "legacy_sampling": cfg["legacy_sampling"], "physical_confirmation_opened": False,
              "production_chain_started": False}
    rows = []
    record = args.out / "physical-calls.json"
    status["machine"] = device_log(args.out, args.smoke)
    status["server_qualified"] = status["machine"]["server_qualified"]
    status["scope"] = ("cached_covariance_factor_and_density" if cached else
                       "complete_parameter_dependent_covariance_and_density")
    caps = budget["job_cpu_rss_gib_max"] * GIB
    wall_cap = budget["first_budget_wall_hours_max"] * 3600

    def check_resources():
        if rss_bytes() > caps or perf_counter() - start > wall_cap:
            raise MemoryError("Measured process RSS or elapsed allocation exceeds the frozen host budget")
        available = node_available_bytes()
        if is_full and available is not None and available < 3 * GIB:
            raise MemoryError("Insufficient live CPU memory for an untrimmed full-domain factor")

    def measure(stratum, phase, i, theta, evaluator):
        check_resources()
        begin = perf_counter()
        value = evaluator(theta)
        seconds = perf_counter() - begin
        require(value.shape == (len(laws),) and np.isfinite(value).all(), "Non-finite or incomplete density")
        row = {"stratum": stratum, "phase": phase, "index": i, "theta_sha256": array_hash(theta),
               "theta_json": json.dumps(theta.tolist(), separators=(",", ":")),
               "seconds": seconds, "peak_rss_bytes": rss_bytes()}
        if evaluator == target.values:
            row.update(target.latest_sections)
        row.update((f"log_likelihood_{law}", float(v)) for law, v in zip(laws, value, strict=True))
        rows.append(row)
        writer.writerow(row)
        log.flush()
        check_resources()
        return value

    csv_path = args.out / "physical-calls.csv"
    try:
        require(args.smoke or status["server_qualified"],
                "No verified A800-host inventory. No acceptance timing attempted")
        require(all(os.environ.get(v) == "1" for v in THREAD_VARIABLES),
                "Use one CPU thread via all registered thread environment variables")
        if is_full and not cached:
            available = status["machine"]["cpu_available_bytes"]
            require(available is None or available >= 8 * GIB,
                    "Insufficient live CPU memory for verified full covariance and coherent moments")
        check_resources()
        with csv_path.open("x", newline="") as log:
            writer = csv.DictWriter(log, lineterminator="\n", fieldnames=("stratum", "phase", "index", "theta_sha256",
                                                    "theta_json", "seconds", "peak_rss_bytes",
                                                    "covariance_seconds", "factor_seconds",
                                                    "density_action_seconds",
                                                    *(f"log_likelihood_{law}" for law in laws)))
            writer.writeheader()
            then = perf_counter()
            target = (FullGaussian(args.covariance_cache, args.full_reference, check_resources) if is_full
                      else Projected(target_cfg, args.target, args.law))
            status["construction_seconds"] = perf_counter() - then
            status["binding"] = target.binding
            status["real_dimension"] = target.dimension
            check_resources()
            measure("cold", "density_uncached", 0, target.truth, target.values)
            count = 1 if args.smoke else settings["unique_calls_per_stratum"]
            warm = 1 if args.smoke else settings["warmup_per_stratum"]
            repeated = 1 if args.smoke else settings["repeated_calls_per_stratum"]
            panel = point_panel(settings, target_cfg, target.truth, count + warm)
            measured_panel = {k: p[warm:] for k,p in panel.items()}
            then = perf_counter()
            if is_full:
                status["numerical_witness"] = target.witness(measured_panel, args.smoke)
            else:
                status["numerical_witness"] = target.witness(
                    measured_panel, settings["gates"]["projected_abs_max_nat"])
            status["numerical_witness_seconds"] = perf_counter() - then
            require(status["numerical_witness"]["passed"], "Numerical witness failed before target timing")
            if cached:
                selected = target.records[1:4] if args.smoke else target.records[1:]
                for i,row in enumerate(selected):
                    measure("archive", "archived_covariance_refactor_and_density", i,
                            np.asarray(row["theta"]), target.values)
                then = perf_counter()
                factor = target.factor(target.covariance(target.truth))
                status["prior_fixed_factor_construction_seconds"] = perf_counter() - then
                values = lambda _: factor.logpdf(target.observations.T, raw_xyz_measure=True)
                for i in range(repeated):
                    measure("archive", "fixed_factor_only_density", i, target.truth, values)
            else:
                for stratum, points in panel.items():
                    for i, theta in enumerate(points[:warm]):
                        measure(stratum, "warmup", i, theta, target.values)
                    for i, theta in enumerate(points[warm:]):
                        measure(stratum, "unique_full_evaluation", i, theta, target.values)
                    theta = points[warm]
                    for i in range(repeated):
                        measure(stratum, "repeated_same_parameter_without_memoization",
                                i, theta, target.values)
                    begin = perf_counter()
                    key = np.ascontiguousarray(theta, dtype=FP64).tobytes()
                    if is_full:
                        factor = target.factor(target.covariance(theta))
                        def cached_value(candidate):
                            require(np.ascontiguousarray(candidate, dtype=FP64).tobytes() == key,
                                    "Cached repeat attempted at another parameter")
                            return factor.logpdf(target.observations.T, raw_xyz_measure=True)
                    else:
                        held = target.values(theta)
                        def cached_value(candidate):
                            require(np.ascontiguousarray(candidate, dtype=FP64).tobytes() == key,
                                    "Cached repeat attempted at another parameter")
                            return held
                    status.setdefault("repeat_cache_construction_seconds", {})[stratum] = perf_counter() - begin
                    phase = ("same_parameter_reused_factor_density" if is_full else
                             "same_parameter_known_value_cache_hit")
                    for i in range(repeated):
                        measure(stratum, phase, i, theta, cached_value)
                    print(f"{args.target} {','.join(laws)} {stratum} measured {count} unique calls", flush=True)
        status["result_status"] = "engineering_smoke" if args.smoke else "component_only" if cached else "panel_completed"
    except (ImportError, OSError, RuntimeError, ValueError, ArithmeticError, MemoryError, np.linalg.LinAlgError) as exc:
        status["result_status"] = "resource_or_precondition_blocked"
        status["exception"] = {"type": type(exc).__name__, "message": str(exc)}
    status["summary_by_stratum"] = summaries(rows)
    status["raw_csv_sha256"] = digest(csv_path) if csv_path.is_file() else None
    status["peak_rss_bytes"] = rss_bytes()
    status["scratch_free_bytes_after"] = shutil.disk_usage(args.out).free
    status["wall_seconds"] = perf_counter() - start
    status["csv_bytes"] = csv_path.stat().st_size if csv_path.is_file() else 0
    status["resource_caps_passed"] = (rss_bytes() <= caps and status["wall_seconds"] <= wall_cap
                                      and status["csv_bytes"] <= budget["disk_gib_max"] * GIB)
    limits = status["summary_by_stratum"]
    metric = "D_median_seconds_max" if args.target in ("D60", "D4740") else "B_median_seconds_max"
    complete = all(limits.get(k,{}).get("unique_full_evaluation",{}).get("count") ==
                   settings["unique_calls_per_stratum"] for k in STRATA)
    status["complete_timing_panel"] = bool(complete)
    status["call_median_gate_seconds"] = budget[metric]
    status["call_budget_passed"] = complete and all(
        limits[k]["unique_full_evaluation"]["median_seconds"] <= budget[metric] for k in STRATA)
    status["passed"] = bool(status["server_qualified"] and status["call_budget_passed"]
                            and status["numerical_witness"]["passed"] and status["resource_caps_passed"])
    if status["result_status"] == "panel_completed":
        status["result_status"] = "passed" if status["passed"] else "budget_or_precision_failed"
    write(record, status)
    print(json.dumps({"target": args.target, "output": str(record), "passed": status["passed"],
                      "status": status["result_status"]}, allow_nan=False))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--target", choices=(*PROJECTED, "D4740"), required=True)
    parser.add_argument("--law", choices=("G", "P"))
    parser.add_argument("--full-reference", choices=("rebuild", "cached"))
    parser.add_argument("--covariance-cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Tiny local engineering panel. Never acceptance.")
    args = parser.parse_args()
    is_full = args.target == "D4740"
    if is_full and (args.full_reference is None or args.law is not None):
        parser.error("D4740 measures both observed laws. Choose --full-reference")
    if not is_full and (args.law is None or args.full_reference is not None or args.covariance_cache is not None):
        parser.error("Projected sensors require one --law without the full-band options")
    if is_full and (args.full_reference == "cached") != (args.covariance_cache is not None):
        parser.error("Only cached D4740 requires an explicit --covariance-cache")
    cfg = protocol(args.protocol)
    args.out.mkdir(parents=True, exist_ok=False)
    results = run(args, cfg)
    if results["result_status"] == "resource_or_precondition_blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
