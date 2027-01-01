#!/usr/bin/env python3
"""Evaluate fixed node-local C6.2a whitening on the five open archive nodes."""

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes


RUNS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
ARCHIVE = RESULTS / "v1961-first-parallel/cache"
R7_CACHE = RESULTS / "v1961-d2-round7/cache"
PIN = "d126098a9f3eda77183dceb9955622c4900bb8b97e7a895d0a0114490ccc4da0"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check_file(path, expected):
    require(digest(path) == expected, f"Fingerprint or order mismatch at {path}")


def array_digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def relative_columns(current, reference):
    return np.linalg.norm(current - reference, axis=0) / np.linalg.norm(reference, axis=0)


def triangular(factor, value, dual=False):
    return solve_triangular(factor, value, trans="T" if dual else "N",
                            lower=True, check_finite=False)


def audit_action(raw_matrix, factor, probes, dot):
    """Apply the original unsymmetrized covariance to each registered probe."""
    action = {}

    def refined_solve(value, dual=False):
        first = triangular(factor, value, dual)
        triangular_matrix = factor.T if dual else factor
        residual, _ = dot(triangular_matrix, first.T, -value)
        return first - triangular(factor, residual, dual)

    goal = factor @ probes
    for label, solve in (("ordinary", lambda v, dual=False: triangular(factor, v, dual)),
                         ("one_refinement", refined_solve)):
        for name, white in (("white_congruence", probes), ("solve_residual", solve(goal))):
            right = solve(white, dual=True)
            evaluated, radius = dot(raw_matrix, right.T)
            original_blas = raw_matrix @ right
            projected = solve(evaluated)
            action[f"{label}_{name}"] = {
                "compensated_relative": relative_columns(projected, white).tolist(),
                "original_blas_relative": relative_columns(solve(original_blas), white).tolist(),
                "action_roundoff_relative": relative_columns(solve(original_blas), projected).tolist(),
                "compensated_dot_radius_max": float(radius.max()),
            }
    return action


def evaluate_node(work, node, rhs, spec, models, head, oracle, theta, prior, dot):
    start = perf_counter()
    witness = read(ARCHIVE / f"input-{node:02}.json")
    require(witness["node"] == node and set(witness["artifacts"]) == {
        f"{name}-{node:02}.npy" for name in ("cov", "original", "refined")
    }, "Changed node input list")
    files = {}
    for filename, expected in witness["artifacts"].items():
        path = work / filename
        check_file(path, expected)
        files[filename] = np.load(path, mmap_mode="r", allow_pickle=False)
    cov, original, improved = (files[f"{key}-{node:02}.npy"]
                               for key in ("cov", "original", "refined"))
    dimension = spec["dimension"]
    require(all(x.shape == (dimension, dimension) and x.dtype == np.dtype("float64")
                for x in files.values()), "Changed covariance or factor coordinates")
    scale = np.sqrt(cov.diagonal())
    native = DenseGaussian(original, scale)
    factor = DenseGaussian(original + spec["damping_fraction"] * (improved - original), scale)
    require(np.isfinite(factor.lower).all() and np.all(factor.lower.diagonal() > 0)
            and np.array_equal(np.tril(factor.lower), factor.lower),
            "Expected a finite positive lower triangular map")

    white0 = native.whiten(rhs)
    reference = prior["reference"]
    require(node == prior["index"] and array_digest(white0) == reference["white_sha256"]
            == witness["white_sha256"], f"Changed frozen 66-RHS whitening at node {node}")
    z = factor.whiten(rhs)
    d = factor.logpdf(rhs, raw_xyz_measure=True)
    rho = head(models, theta, z.T)
    b = d + rho
    logdet_scalar = 2 * math.fsum(np.log(factor.lower.diagonal())) + 2 * math.fsum(np.log(scale))
    normalization = dimension // 3 * math.log(6.0) - 0.5 * (
        dimension * math.log(2 * math.pi) + logdet_scalar
    )
    independent_d = np.array([normalization - 0.5 * math.fsum(column**2) for column in z.T])
    independent_ratio = np.array([oracle(theta, z.T, m) for m in models])
    per_seed_projection = np.array([
        np.max(abs(m["axis"] @ z - m["axis"] @ white0), axis=(0, 1)) for m in models
    ])
    zero_ratio = [factor.logpdf(rhs, raw_xyz_measure=True)
                  + np.zeros_like(d) for _ in models]
    metrics = dict(
        white_relative=relative_columns(z, white0).tolist(),
        D_nat=(d - reference["D"]).tolist(),
        B_nat=(b - reference["B"]).tolist(),
        ratio_nat=(rho - reference["rho"]).tolist(),
        projection_absolute=per_seed_projection.tolist(),
        independent_D_nat=(d - independent_d).tolist(),
        independent_ratio_nat=(rho - independent_ratio).tolist(),
        independent_B_nat=(b - (independent_d + independent_ratio)).tolist(),
        zero_correction_nat=(zero_ratio - d).tolist(),
    )
    raw = cov / scale[:, None] / scale[None, :]
    grid = np.arange(1, dimension+1, dtype=float)
    probe_suites = {
        "original_sin": np.sin(grid[:, None]/spec["old_probe_divisors"])/math.sqrt(dimension),
        "r7_cos": np.cos(grid[:, None]/spec["r7_probe_divisors"])/math.sqrt(dimension),
    }
    probes = {
        name: {
            "vectors_sha256": array_digest(vectors),
            "native": native_algebra_probes(factor, cov, vectors),
            "actions": audit_action(raw, factor.lower, vectors, dot),
        }
        for name, vectors in probe_suites.items()
    }
    return dict(node=node, covariance_and_factors=witness["artifacts"],
                white_reference_sha256=array_digest(white0), white_candidate_sha256=array_digest(z),
                column_errors=metrics, probes=probes, normalized_D=d.tolist(),
                normalized_B=b.tolist(), normalized_log_ratio=rho.tolist(),
                logdet=factor.logdet, scalar_logdet=logdet_scalar, seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "parent", "work", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    check_file(args.protocol, PIN)
    protocol = read(args.protocol)
    check_file(args.parent, protocol["parent_protocol_sha256"])
    for path, expected in protocol["governing_protocols"].items():
        check_file(path, expected)
    spec, limits = protocol["engineering"], protocol["original_thresholds"]

    prior_r7 = runpy.run_path(str(RUNS / "audit-tdcii-v1961-r7-c6.py"))
    history = prior_r7["historical_identity"](args.work, protocol["historical"])
    require(len(history["rows"]) == 6 and all(r["prior_reconstruction_rehashed"]
                                             for r in history["rows"]),
            "Missing historical comparison file")
    curvature = runpy.run_path(str(RUNS / "verify-tdcii-v1961-r7-c6.py"))
    historical_budget = curvature["original_templates"](limits["curvature"])
    require(historical_budget == read(R7_CACHE / "verification.json")["original_historical_templates"],
            "Historical curvature result shifted")

    independent = runpy.run_path(str(RUNS / "run-tdcii-v196-c6-1-exact-cache.py"))["REFERENCE"]
    source = read(ARCHIVE / "source.json")
    check_file(args.work / "rhs.npy", source["rhs"])
    rhs = np.load(args.work / "rhs.npy", allow_pickle=False)
    require(rhs.shape == (spec["dimension"], spec["observations"]) and rhs.dtype == np.dtype("float64")
            and np.isfinite(rhs).all(), "Changed or non-finite ordered observation panel")
    with np.load(RESULTS / "v193-step062/solver-witness.npz", allow_pickle=False) as witness:
        theta = witness["theta"]
    targets = [json.loads(line) for line in
               (RESULTS / "v196-first-parallel/cache/raw/nodes.jsonl").read_text().splitlines()]
    model_module = runpy.run_path("docs/research-plan/route-ab/v1.9.5-audit/benchmark.py")
    models = model_module["load_models"]()
    controls = prior_r7["controls"](dict(control_tolerance=limits["original_algebra_relative"],
                                        numerical_integral_tolerance=limits["projection_absolute"]))

    old = runpy.run_path(str(RUNS / "audit-tdcii-v196-c6-1-algebra.py"))
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "dot.dylib"
        subprocess.run(["clang", *protocol["compiler_flags"], str(old["SRC"]), "-o", str(library)],
                       check=True)
        dot = old["OLD"]["CompensatedProduct"](library)
        known = old["OLD"]["known_answer"](dot)
        rows = []
        for node in spec["nodes"]:
            entry = evaluate_node(args.work, node, rhs, spec, models, model_module["head"],
                                  independent["ratio_oracle"], theta[node], targets[node], dot)
            rows.append(entry)
            print(f"C6.2a node {node:02}, {entry['seconds']:.2f} s", flush=True)

    # These ten open-node pairs are diagnostics. The original 325-pair gate is wider.
    pairs = []
    for left, right in combinations(rows, 2):
        terms = {}
        for metric in ("D_nat", "B_nat"):
            gap = (np.array(left["column_errors"][metric])
                   - np.array(right["column_errors"][metric]))
            terms[metric] = {"maximum": float(np.abs(gap).max()),
                             "rmse": float(np.sqrt(np.mean(np.square(gap))))}
        pairs.append({"nodes": [left["node"], right["node"]], **terms})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(schema="tdcii-v1961-r8-c6-numerical-v1", protocol_sha256=PIN,
                       parent_protocol_sha256=protocol["parent_protocol_sha256"],
                       runner_sha256=digest(__file__), source_rhs_sha256=source["rhs"],
                       original_historical_templates=historical_budget,
                       historical_identity=history, analytic_controls=controls,
                       compensated_known_answer=known, nodes=rows, open_pair_diagnostics=pairs,
                       scalar_centered_reference_used_as_production_density=False,
                       formal_c6_2a_issued=False, full_panel_started=False,
                       held_streams_opened=False, seconds=perf_counter()-start),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
