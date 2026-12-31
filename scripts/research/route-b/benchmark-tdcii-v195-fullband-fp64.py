#!/usr/bin/env python3
"""Time exact FP64 factors on signed-off two-day archived parameter points."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
import scipy
from tdcii_v193_step062_gaussian import (
    DenseGaussian, ExactHannGaussian, fixed_hann_layout,
    independent_lu_parts, native_algebra_probes,
)

AUDIT = Path("docs/research-plan/route-ab/v1.9.5-audit/benchmark.py")
DENSE, HANN, TREE = "original_dense", "fixed_hann_dense", "exact_hann_tree"


def sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def peaks():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def density(quad, logdet, dimension):
    return -.5*(dimension*np.log(2*np.pi) + logdet + quad) + (dimension//3)*np.log(6.)


def bench_factor(method, matrix, observations, layout, probes):
    chart_start = perf_counter()
    chart = layout.covariance(matrix) if method == HANN else matrix
    factor_start = perf_counter()
    if method == TREE:
        factor = ExactHannGaussian.factor(layout, matrix, leaf_width=32, rank=None)
        require(factor.tree.relative_covariance_error_bound == 0, "Truncated tree")
    else:
        factor = DenseGaussian.factor(chart)
    action_start = perf_counter()
    rhs = layout.to_frequency(observations) if method == HANN else observations
    determinant = factor.logdet - (2*layout.window.logabsdet if method == HANN else 0.)
    quad = factor.quad(rhs)
    logpdf = density(quad, determinant, len(rhs))
    end = perf_counter()
    require(np.isfinite(logpdf).all(), "Nonfinite density")
    elapsed = dict(chart_seconds=factor_start-chart_start, factor_seconds=action_start-factor_start,
                   action_seconds=end-action_start, component_seconds=end-chart_start)
    algebra = native_algebra_probes(factor, chart, probes)
    return {"quad": quad.tolist(), "logdet": determinant, "raw_xyz_logpdf": logpdf.tolist(),
            "native_algebra": algebra}, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.protocol)
    for member, digest in plan["sha256"].items():
        require(sha(member) == digest, "Changed frozen input or code: " + member)
    require(sha(Path(__file__)) == plan["runner_sha256"], "Changed frozen runner")
    original = read(plan["reference_protocol"])
    resources = read(plan["resource_protocol"])["budgets"]
    ctxmod = runpy.run_path(str(AUDIT))
    ctx = ctxmod["Context"](args.bank)
    with np.load(plan["solver_witness"], allow_pickle=False) as controls:
        theta = controls["theta"]
        require(theta.shape == (30, 10) and np.array_equal(theta[:26], original["panel"]["theta"]),
                "Invalid registered parameter panel")
    spec = original["inputs"]["historical_g"]
    history = ctxmod["field"](ctxmod["checked"](Path(spec["archive"]), spec["sha256"]), spec["key"])
    observations = np.concatenate((history, ctx.y), axis=0).T.copy()
    require(observations.shape == (4740, 66), "Unexpected observation denominator")
    layout = fixed_hann_layout(17214, np.arange(87, 482))
    grid = np.arange(1, 4741, dtype=float)
    probes = np.stack([np.sin(grid/j)/np.sqrt(len(grid)) for j in (1, 3, 7, 11)], axis=1)
    cols = ("node", "method", "assembly_seconds", "chart_seconds", "factor_seconds",
            "action_seconds", "component_seconds", "peak_rss_bytes")
    args.out.mkdir(exist_ok=False)
    start = perf_counter()
    rows = {}
    timing_count = 0
    with (args.out/"timings.csv").open("x", newline="") as stream:
        recorder = csv.DictWriter(stream, cols, lineterminator="\n")
        recorder.writeheader()
        for index, point in enumerate(theta):
            tic = perf_counter()
            covariance = ctx.direct(point)
            assembly = perf_counter() - tic
            require(covariance.shape == (4740, 4740) and covariance.dtype == np.float64,
                    "Assembly changed matrix shape or precision")
            order = [DENSE, HANN] if index%2 == 0 else [HANN, DENSE]
            if index in plan["tree_control_nodes"]:
                order.append(TREE)
            raw = {}
            for method in order:
                raw[method], elapsed = bench_factor(method, covariance, observations, layout, probes)
                recorder.writerow(dict(node=index, method=method, assembly_seconds=assembly,
                                       peak_rss_bytes=peaks(), **elapsed))
                timing_count += 1
                stream.flush()
            quad, logdet = independent_lu_parts(covariance, observations)
            raw["same_matrix_pivoted_lu"] = {"quad": quad.tolist(), "logdet": logdet,
                "raw_xyz_logpdf": density(quad, logdet, len(observations)).tolist()}
            rows[str(index)] = raw
            (args.out/"nodes.partial.json").write_text(json.dumps(rows, allow_nan=False))
            print(f"FP64 {index+1}/{len(theta)} assembly={assembly:.3f}s", flush=True)
            require(peaks() <= resources["job_cpu_rss_gib_max"]*1024**3, "RSS exceeds original cap")
            del covariance
    (args.out/"nodes.partial.json").rename(args.out/"nodes.json")
    report = {"schema": "tdcii-v195-fp64-fullband-timing-v1", "protocol_sha256": sha(args.protocol),
              "platform": platform.platform(), "python": platform.python_version(),
              "numpy": np.__version__, "scipy": scipy.__version__, "precision": "FP64",
              "local_cpu_only": True, "timing_rows": timing_count, "wall_seconds": perf_counter()-start,
              "peak_rss_bytes": peaks(), "nodes_sha256": sha(args.out/"nodes.json"),
              "timings_sha256": sha(args.out/"timings.csv"),
              "new_observations": 0, "chain_started": False, "held_streams_opened": False}
    (args.out/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

